//! `PK1b`: a conversation folder a live process already holds is refused.
//!
//! Neither Python nor the engine takes a lock on `--conversation-cache-dir`
//! and the store removes "block and state files nobody refers to ...
//! between writes" (`basalt @ 0db0a4faa, src/core/conversation_store.cpp`
//! 14): two engines on one folder - or on a folder and its child, the
//! per-card suffix the Python pools add (`basalt @ 0db0a4faa,
//! serve/server.py` 178-180: `<dir>/gpu-N`) - delete each other's files.
//! The guard is `folders::live_folder_holder` (the /proc scan) and
//! `folders::refuse_live_folder` (its text), called from
//! `backend::start` right before `ensure_conversation_dir`. The refusal fires
//! only with a disk tier (`folders::disk_tier`); the fake trees pin the scan
//! itself as budget-blind.
//!
//! The fake proc trees pin the scan's rules (same / child / parent /
//! sibling folders, the last word, own pid, descendants, no flag); the
//! real-holder test reparents a `sh` past this process so the check meets
//! a holder that is NOT its descendant; the dead-process and
//! "creates nothing" tests pin the rest; the start test pins that the
//! refusal lands before the folder is made. Every child is killed by its
//! exact pid (never by name, never pkill) through an identity-checked
//! guard.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::io::BufRead;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::folders::{live_folder_holder, refuse_live_folder};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::process::tree;

/// The bound of the one await: a refused start answers at once.
const WAIT: Duration = Duration::from_secs(25);

/// One await under [`WAIT`]: a test that outlives it fails instead of
/// hanging.
macro_rules! bounded {
    ($wait:expr) => {
        match tokio::time::timeout(WAIT, $wait).await {
            Ok(outcome) => outcome,
            Err(_) => panic!("the test stayed inside its bound"),
        }
    };
}

/// A scratch dir of one test under `logs/tmp/` (no `/tmp`; `logs/` is
/// git-ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_pk1b_live_folder")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap_or_else(|why| panic!("the scratch dir creates under logs/tmp: {why}"));
    dir
}

/// The engine words naming one conversation folder.
fn words(dir: &Path) -> Vec<String> {
    vec!["--conversation-cache-dir".to_string(), dir.display().to_string()]
}

/// The same folder with the disk tier on, as `folders::disk_tier` requires
/// before `refuse_live_folder` scans for a holder.
fn tier_words(dir: &Path) -> Vec<String> {
    let mut out = vec!["--conversation-cache-disk-mib".to_string(), "100".to_string()];
    out.extend(words(dir));
    out
}

/// One fake /proc entry: `<root>/<pid>/cmdline` (NUL-separated, trailing
/// NUL, the kernel's own shape) and `<root>/<pid>/status` carrying
/// `PPid:\t<ppid>`.
fn fake_proc(root: &Path, pid: u32, argv: &[&str], parent: u32) {
    let dir = root.join(pid.to_string());
    std::fs::create_dir_all(&dir).unwrap_or_else(|why| panic!("the fake pid dir creates: {why}"));
    let mut cmdline = Vec::new();
    for word in argv {
        cmdline.extend_from_slice(word.as_bytes());
        cmdline.push(0);
    }
    std::fs::write(dir.join("cmdline"), cmdline).unwrap_or_else(|why| panic!("the cmdline writes: {why}"));
    std::fs::write(dir.join("status"), format!("Name:\tstub\nState:\tS\nPPid:\t{parent}\n"))
        .unwrap_or_else(|why| panic!("the status writes: {why}"));
}

/// Base offset of a fake pid: a fake tree entry named with THIS process's
/// own pid would be skipped as "ours" and silently empty the test.
const FAKE_PID_BASE: u32 = 4_000_000;

/// A fake pid derived from this process's pid: our pid plus a large offset
/// (wrapping), asserted never to equal our pid - a fixed literal could
/// collide with the real one on a busy box.
fn fake_pid(slot: u32) -> u32 {
    let pid = std::process::id().wrapping_add(FAKE_PID_BASE + slot);
    assert_ne!(pid, std::process::id(), "the fake pid offset never lands on our pid");
    pid
}

/// The cwd of one fake /proc entry: `<root>/<pid>/cwd`, a symlink to
/// `target` - the shape /proc gives (the kernel makes `<pid>/cwd` a
/// symlink to the process's working directory). Call after `fake_proc`.
fn fake_cwd(root: &Path, pid: u32, target: &Path) {
    std::os::unix::fs::symlink(target, root.join(pid.to_string()).join("cwd"))
        .unwrap_or_else(|why| panic!("the cwd symlink creates: {why}"));
}

/// The sorted recursive listing of `root` (paths relative to it): the
/// "creates nothing" snapshot.
fn listing(root: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries =
            std::fs::read_dir(&dir).unwrap_or_else(|why| panic!("the listing of {} reads: {why}", dir.display()));
        for entry in entries {
            let entry = entry.unwrap_or_else(|why| panic!("the listing reads: {why}"));
            let path = entry.path();
            out.push(path.strip_prefix(root).unwrap().display().to_string());
            if path.is_dir() {
                stack.push(path);
            }
        }
    }
    out.sort();
    out
}

/// The fifo the holder's stdin is: created here, so `spawn_holder` can
/// hand it to the holder.
fn holder_fifo(root: &Path) -> PathBuf {
    let fifo = root.join("holder.stdin");
    let status = Command::new("mkfifo")
        .arg(&fifo)
        .status()
        .unwrap_or_else(|why| panic!("mkfifo runs: {why}"));
    assert!(status.success(), "mkfifo creates the holder's stdin fifo");
    fifo
}

/// A real holder of `conv` that is NOT this process's descendant: an outer
/// `sh` starts `sh -c 'read x' pk1b-holder --conversation-cache-dir <conv>`
/// in the background, echoes the holder's pid and exits at once, so the
/// holder reparents (its `PPid:` chain no longer reaches this process).
///
/// The holder's stdin is a fifo it opens itself: a shell hands a
/// backgrounded job an stdin at EOF (its `read` would fail at once), while
/// a fifo the test holds open for reading AND writing never ends the
/// holder's `read` - and an `O_RDWR` open never blocks on a fifo, so the
/// holder's own open-for-read returns at once too. The holder spawns no
/// child of its own (nothing to leak). Returns the holder's pid and the
/// fifo handle that keeps it blocked; the caller guards both (kill by the
/// exact pid, never by name).
fn spawn_holder(conv: &Path, fifo: &Path) -> (u32, std::fs::File) {
    // The fifo's read+write handle first: its presence is what lets the
    // holder's open-for-read return at once, and it is the write side the
    // holder's `read` blocks on until the guard kills it.
    let stdin = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(fifo)
        .unwrap_or_else(|why| panic!("the holder's stdin fifo opens: {why}"));
    let script = format!(
        "sh -c 'read x' pk1b-holder --conversation-cache-dir \"$0\" <{} & echo $!",
        fifo.display()
    );
    let mut outer = Command::new("sh")
        .arg("-c")
        .arg(script)
        .arg(conv)
        .stdout(Stdio::piped())
        .spawn()
        .unwrap_or_else(|why| panic!("the outer shell spawns: {why}"));
    // One line, no EOF wait: the holder inherits the outer's stdout (the
    // pipe's write side), so the pipe only closes when the holder dies.
    let mut echoed = String::new();
    std::io::BufReader::new(
        outer
            .stdout
            .take()
            .unwrap_or_else(|| panic!("the outer shell has a stdout")),
    )
    .read_line(&mut echoed)
    .unwrap_or_else(|why| panic!("the echoed pid reads: {why}"));
    outer
        .wait()
        .unwrap_or_else(|why| panic!("the outer shell is reaped: {why}"));
    let pid: u32 = echoed
        .trim()
        .parse()
        .unwrap_or_else(|why| panic!("the holder's pid parses from {echoed:?}: {why}"));
    // The holder is up only once the inner shell has exec'ed: until then
    // its cmdline still carries the outer's words (the flag's value "$0",
    // never the folder). The outer is reaped, so the kernel already
    // reparented the holder - only the exec can still be in flight.
    let conv_s = conv.display().to_string();
    let until = Instant::now() + Duration::from_secs(10);
    while !holder_ready(pid, &conv_s) {
        assert!(
            Instant::now() < until,
            "the holder pid {pid} never carries the flag and the folder"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    (pid, stdin)
}

/// True once `<proc>/<pid>/cmdline` carries `--conversation-cache-dir`
/// whose next word is `conv` - the shape `flag_value` reads - and not the
/// outer shell's words still in flight during the fork.
fn holder_ready(pid: u32, conv: &str) -> bool {
    let Ok(raw) = std::fs::read(Path::new("/proc").join(pid.to_string()).join("cmdline")) else {
        return false;
    };
    let words: Vec<&str> = raw
        .split(|byte| *byte == 0)
        .filter_map(|word| std::str::from_utf8(word).ok())
        .collect();
    words
        .windows(2)
        .any(|pair| pair[0] == "--conversation-cache-dir" && pair[1] == conv)
}

/// The drop guard every real holder gets: an assertion failing below still
/// ends the holder on unwind, and the kill names the exact pid - never a
/// name, never pkill - and only while that pid is still the process it was.
/// The stdin handle rides along: dropping it would end the holder's `read`
/// on its own, before the kill has happened.
struct HolderGuard {
    pid: u32,
    identity: Option<(u64, u32)>,
    // Held, never read: dropping it would end the holder's `read` on its
    // own, before the kill has happened.
    _stdin: Option<std::fs::File>,
}

impl HolderGuard {
    fn new(pid: u32, stdin: Option<std::fs::File>) -> Self {
        Self {
            pid,
            identity: tree::identity(pid),
            _stdin: stdin,
        }
    }
}

impl Drop for HolderGuard {
    fn drop(&mut self) {
        if self.identity.is_some_and(|id| tree::identity(self.pid) == Some(id)) {
            let _ = Command::new("kill").args(["-9", &self.pid.to_string()]).status();
        }
    }
}

/// The spawn report: the [`Spawned`] it was handed, as a channel the test
/// reads once `start` returns.
fn spawn_report() -> (SpawnReportIn, std::sync::mpsc::Receiver<Spawned>) {
    let (tx, rx) = std::sync::mpsc::channel();
    (SpawnReportIn(tx), rx)
}

struct SpawnReportIn(std::sync::mpsc::Sender<Spawned>);

impl SpawnReportIn {
    fn into_report(self) -> SpawnReport {
        Box::new(move |spawned| {
            let _ = self.0.send(spawned);
        })
    }
}

/// The fake tree, same folder: a live process (`PPid` 1, not this one) whose
/// cmdline names the very folder `words` names is the holder.
#[test]
fn the_same_folder_names_a_live_holder() {
    let root = scratch("same");
    let conv = root.join("conv");
    let conv_s = conv.display().to_string();
    let holder = fake_pid(0);
    fake_proc(
        &root,
        holder,
        &["basalt-engine", "--conversation-cache-dir", &conv_s],
        1,
    );
    let (pid, theirs) = live_folder_holder(&words(&conv), &root)
        .unwrap_or_else(|| panic!("a live process on the very folder is the holder"));
    assert_eq!(pid, holder, "the holder is the pid the fake tree names");
    assert_eq!(
        theirs,
        std::fs::canonicalize(&root).unwrap().join("conv"),
        "the holder's folder comes back canonical (the missing tail appended)"
    );
}

/// The fake tree, child folder: a process holding `<conv>/gpu-0` - the
/// Python pools' per-card suffix - is found: the store's sweep deletes the
/// child's files too.
#[test]
fn a_child_folder_names_a_live_holder() {
    let root = scratch("child");
    let conv = root.join("conv");
    let gpu = conv.join("gpu-0");
    let gpu_s = gpu.display().to_string();
    let holder = fake_pid(0);
    fake_proc(&root, holder, &["basalt-engine", "--conversation-cache-dir", &gpu_s], 1);
    let (pid, theirs) = live_folder_holder(&words(&conv), &root)
        .unwrap_or_else(|| panic!("the per-card child folder is held: it is refused too"));
    assert_eq!(pid, holder, "the holder is the pid the fake tree names");
    assert_eq!(theirs, std::fs::canonicalize(&root).unwrap().join("conv/gpu-0"));
}

/// The fake tree, parent folder: a process holding the very parent of
/// `words`' folder is found - one is a parent or a child of the other.
#[test]
fn a_parent_folder_names_a_live_holder() {
    let root = scratch("parent");
    let conv = root.join("conv");
    let root_s = root.display().to_string();
    let holder = fake_pid(0);
    fake_proc(
        &root,
        holder,
        &["basalt-engine", "--conversation-cache-dir", &root_s],
        1,
    );
    let (pid, theirs) = live_folder_holder(&words(&conv), &root)
        .unwrap_or_else(|| panic!("a process on the very parent of the folder is refused too"));
    assert_eq!(pid, holder, "the holder is the pid the fake tree names");
    assert_eq!(theirs, std::fs::canonicalize(&root).unwrap());
}

/// The fake tree, siblings: `<conv>-other` and `<conv>2` are NO holders -
/// the compare is path components, never a string prefix (the string
/// `<conv>-other` does start with `<conv>`).
#[test]
fn sibling_folders_name_no_holder() {
    let root = scratch("sibling");
    let conv = root.join("conv");
    let conv_s = conv.display().to_string();
    fake_proc(
        &root,
        fake_pid(0),
        &["basalt-engine", "--conversation-cache-dir", &format!("{conv_s}-other")],
        1,
    );
    fake_proc(
        &root,
        fake_pid(1),
        &["basalt-engine", "--conversation-cache-dir", &format!("{conv_s}2")],
        1,
    );
    assert!(
        live_folder_holder(&words(&conv), &root).is_none(),
        "`{conv_s}-other` and `{conv_s}2` are siblings: path components, never a string prefix"
    );
}

/// A holder's RELATIVE folder means <ITS cwd>/<folder>: a holder under a
/// DIFFERENT cwd with the same relative name is NOT a holder of our folder
/// - the false refusal of bare names resolving against the wrong cwd.
#[test]
fn a_relative_holder_under_another_cwd_is_no_holder() {
    let root = scratch("rel_other");
    let holder_cwd = root.join("holder_cwd");
    std::fs::create_dir_all(&holder_cwd).unwrap_or_else(|why| panic!("the holder's cwd creates: {why}"));
    let pid = fake_pid(0);
    fake_proc(&root, pid, &["basalt-engine", "--conversation-cache-dir", "conv"], 1);
    fake_cwd(&root, pid, &holder_cwd);
    // Ours is the bare relative name too: without the holder's cwd the
    // two bare names compare equal and the refusal is false.
    let ours = vec!["--conversation-cache-dir".to_string(), "conv".to_string()];
    assert!(
        live_folder_holder(&ours, &root).is_none(),
        "the holder's `conv` is <its cwd>/conv, not <our cwd>/conv: no refusal"
    );
}

/// A relative holder whose cwd + name equals our ABSOLUTE folder IS a
/// holder - the missed refusal of `<its cwd>/conv` when we name the same
/// folder absolutely.
#[test]
fn a_relative_holder_whose_cwd_names_our_folder_is_a_holder() {
    let root = scratch("rel_cwd");
    let holder_cwd = root.join("holder_cwd");
    std::fs::create_dir_all(&holder_cwd).unwrap_or_else(|why| panic!("the holder's cwd creates: {why}"));
    let pid = fake_pid(0);
    fake_proc(&root, pid, &["basalt-engine", "--conversation-cache-dir", "conv"], 1);
    fake_cwd(&root, pid, &holder_cwd);
    let ours = words(&holder_cwd.join("conv"));
    let (found, theirs) = live_folder_holder(&ours, &root)
        .unwrap_or_else(|| panic!("the holder's <cwd>/conv IS our folder: the holder stands"));
    assert_eq!(found, pid, "the holder is the pid the fake tree names");
    assert_eq!(
        theirs,
        std::fs::canonicalize(&holder_cwd).unwrap().join("conv"),
        "the holder's folder comes back canonical"
    );
}

/// `..` in the missing tail is applied as text onto the canonical
/// ancestor: `<root>/new/../conv` with `new` missing IS `<root>/conv`, so
/// the holder on `<root>/conv` stands.
#[test]
fn a_missing_tail_with_dotdot_resolves_to_the_same_folder() {
    let root = scratch("dotdot");
    let conv = root.join("conv");
    let conv_s = conv.display().to_string();
    let pid = fake_pid(0);
    fake_proc(&root, pid, &["basalt-engine", "--conversation-cache-dir", &conv_s], 1);
    let ours = vec![
        "--conversation-cache-dir".to_string(),
        root.join("new").join("..").join("conv").display().to_string(),
    ];
    let (found, theirs) = live_folder_holder(&ours, &root)
        .unwrap_or_else(|| panic!("`new/../conv` with `new` missing is `<root>/conv`: the holder stands"));
    assert_eq!(found, pid, "the holder is the pid the fake tree names");
    assert_eq!(theirs, std::fs::canonicalize(&root).unwrap().join("conv"));
}

/// `<root>/x/..` with `x` missing IS `<root>`: `..` pops the component it
/// follows, so the holder on `<root>` stands.
#[test]
fn a_missing_tail_dotdot_pops_to_the_ancestor() {
    let root = scratch("dotdot_pop");
    let root_s = root.display().to_string();
    let pid = fake_pid(0);
    fake_proc(&root, pid, &["basalt-engine", "--conversation-cache-dir", &root_s], 1);
    let ours = vec![
        "--conversation-cache-dir".to_string(),
        root.join("x").join("..").display().to_string(),
    ];
    let (found, theirs) = live_folder_holder(&ours, &root)
        .unwrap_or_else(|| panic!("`x/..` with `x` missing is `<root>`: the holder stands"));
    assert_eq!(found, pid, "the holder is the pid the fake tree names");
    assert_eq!(theirs, std::fs::canonicalize(&root).unwrap());
}

/// The flag's LAST word wins on both sides (`argv::flag_value`'s rule, the
/// engine parser's): a first word elsewhere never counts.
#[test]
fn the_flag_last_word_wins() {
    let root = scratch("last_word");
    let conv = root.join("conv");
    let other = root.join("unrelated");
    let conv_s = conv.display().to_string();
    let other_s = other.display().to_string();
    fake_proc(
        &root,
        fake_pid(0),
        &[
            "basalt-engine",
            "--conversation-cache-dir",
            &other_s,
            "--conversation-cache-dir",
            &conv_s,
        ],
        1,
    );
    assert!(
        live_folder_holder(&words(&conv), &root).is_some(),
        "the holder's LAST `--conversation-cache-dir` word names our folder: it holds it"
    );
    assert!(
        live_folder_holder(
            &[
                "--conversation-cache-dir".to_string(),
                other_s.clone(),
                "--conversation-cache-dir".to_string(),
                conv_s.clone()
            ],
            &root
        )
        .is_some(),
        "our words' LAST `--conversation-cache-dir` names the held folder"
    );
    let root2 = scratch("last_word_reverse");
    let conv2 = root2.join("conv");
    let rev_s = conv2.display().to_string();
    fake_proc(
        &root2,
        fake_pid(0),
        &[
            "basalt-engine",
            "--conversation-cache-dir",
            &rev_s,
            "--conversation-cache-dir",
            &other_s,
        ],
        1,
    );
    assert!(
        live_folder_holder(&words(&conv2), &root2).is_none(),
        "a first word on our folder with a last word elsewhere holds nothing"
    );
}

/// This process's own /proc entry is never a holder: its own words name
/// the folder, it cannot refuse itself.
#[test]
fn our_own_pid_is_not_a_holder() {
    let root = scratch("own_pid");
    let conv = root.join("conv");
    let conv_s = conv.display().to_string();
    fake_proc(
        &root,
        std::process::id(),
        &["flowtilla", "--conversation-cache-dir", &conv_s],
        1,
    );
    assert!(
        live_folder_holder(&words(&conv), &root).is_none(),
        "this process's own entry never refuses its own folder"
    );
}

/// A descendant of this process is not a holder either: a replica's own
/// previous engine is LA4's business, not this check's.
#[test]
fn our_descendant_is_not_a_holder() {
    let root = scratch("descendant");
    let conv = root.join("conv");
    let conv_s = conv.display().to_string();
    fake_proc(
        &root,
        fake_pid(0),
        &["basalt-engine", "--conversation-cache-dir", &conv_s],
        std::process::id(),
    );
    assert!(
        live_folder_holder(&words(&conv), &root).is_none(),
        "a descendant's folder is this process's own business, never a refusal"
    );
}

/// A grandchild is skipped too: the `PPid` walk follows the chain (holder ->
/// parent -> our pid), not just the direct parent.
#[test]
fn our_grandchild_is_not_a_holder() {
    let root = scratch("grandchild");
    let conv = root.join("conv");
    let conv_s = conv.display().to_string();
    let parent = fake_pid(1);
    let holder = fake_pid(2);
    fake_proc(&root, parent, &["parent"], std::process::id());
    fake_proc(
        &root,
        holder,
        &["basalt-engine", "--conversation-cache-dir", &conv_s],
        parent,
    );
    assert!(
        live_folder_holder(&words(&conv), &root).is_none(),
        "a grandchild's folder is this process's own business, never a refusal"
    );
}

/// A `PPid` cycle (two fake pids naming each other) ends the walk at its cap:
/// neither is ours, so the flag-carrying one is still a holder.
#[test]
fn a_ppid_cycle_ends_the_walk_and_keeps_the_holder() {
    let root = scratch("cycle");
    let conv = root.join("conv");
    let conv_s = conv.display().to_string();
    let a = fake_pid(3);
    let b = fake_pid(4);
    fake_proc(&root, a, &["basalt-engine", "--conversation-cache-dir", &conv_s], b);
    fake_proc(&root, b, &["other"], a);
    let (found, _) = live_folder_holder(&words(&conv), &root)
        .unwrap_or_else(|| panic!("a cycle names no ancestor of ours: the holder stands"));
    assert_eq!(found, a, "the holder is the cycle member carrying the flag");
}

/// No flag, no folder: a process without `--conversation-cache-dir` holds
/// nothing, and words naming no non-empty folder compare nothing.
#[test]
fn a_process_without_the_flag_is_no_holder() {
    let root = scratch("no_flag");
    let conv = root.join("conv");
    fake_proc(&root, fake_pid(0), &["basalt-engine", "--serve"], 1);
    assert!(
        live_folder_holder(&words(&conv), &root).is_none(),
        "a process without `--conversation-cache-dir` holds nothing"
    );
    assert!(
        live_folder_holder(&[], &root).is_none(),
        "words naming no folder: nothing to compare"
    );
    assert!(
        live_folder_holder(&words(Path::new("")), &root).is_none(),
        "an empty folder value names nothing"
    );
}

/// A real holder that is NOT this process's descendant: reparented past
/// it, it is refused with the brief's exact text naming the folder and the
/// holder's pid.
#[test]
fn a_real_holder_that_is_not_our_descendant_is_refused() {
    let root = scratch("real_holder");
    let conv = root.join("conv");
    let fifo = holder_fifo(&root);
    let (pid, stdin) = spawn_holder(&conv, &fifo);
    eprintln!("pk1b: the real holder pid {pid} holds {}", conv.display());
    let guard = HolderGuard::new(pid, Some(stdin));
    let err = refuse_live_folder(&tier_words(&conv))
        .err()
        .unwrap_or_else(|| panic!("the reparented holder pid {pid} is refused"));
    let canonical_conv = std::fs::canonicalize(&root).unwrap().join("conv");
    assert_eq!(
        err,
        format!(
            "the conversation folder {} is in use by process {pid} ({}); give this model its own --conversation-cache-dir",
            conv.display(),
            canonical_conv.display()
        ),
        "the refusal is the brief's exact text"
    );
    drop(guard);
}

/// P4.7: a named folder with a zero or missing disk budget is never refused
/// by `folders::refuse_live_folder`; `serve/server.py::check_models` counts
/// such a folder only when `folders::disk_tier` holds.
#[test]
fn a_folder_without_a_disk_tier_is_never_refused() {
    let root = scratch("no_tier");
    let conv = root.join("conv");
    let fifo = holder_fifo(&root);
    let (pid, stdin) = spawn_holder(&conv, &fifo);
    eprintln!("pk1b: the no-tier holder pid {pid} holds {}", conv.display());
    let guard = HolderGuard::new(pid, Some(stdin));
    let zero = vec![
        "--conversation-cache-disk-mib".to_string(),
        "0".to_string(),
        "--conversation-cache-dir".to_string(),
        conv.display().to_string(),
    ];
    assert!(
        refuse_live_folder(&zero).is_ok(),
        "a zero budget names no disk tier: a held folder is not refused"
    );
    assert!(
        refuse_live_folder(&words(&conv)).is_ok(),
        "a missing budget reads as \"0\": a held folder is not refused"
    );
    drop(guard);
}

/// A dead process is no holder: spawned with the flag, killed by its exact
/// pid and waited (reaped), it refuses nothing.
#[test]
fn a_dead_process_is_no_holder() {
    let root = scratch("dead");
    let conv = root.join("dead");
    let conv_s = conv.display().to_string();
    let mut child = Command::new("sh")
        .arg("-c")
        .arg("read x")
        .arg("pk1b-dead")
        .arg("--conversation-cache-dir")
        .arg(&conv_s)
        .stdin(Stdio::piped())
        .spawn()
        .unwrap_or_else(|why| panic!("the dead candidate spawns: {why}"));
    // The stdin the candidate's `read` blocks on: held until after the
    // kill, and the candidate spawns no child of its own (nothing leaks).
    let stdin = child
        .stdin
        .take()
        .unwrap_or_else(|| panic!("the candidate has a stdin"));
    let pid = child.id();
    let until = Instant::now() + Duration::from_secs(10);
    while !holder_ready(pid, &conv_s) {
        assert!(
            Instant::now() < until,
            "the dead candidate pid {pid} never carries the flag and the folder"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    Command::new("kill")
        .args(["-9", &pid.to_string()])
        .status()
        .unwrap_or_else(|why| panic!("the kill by the exact pid runs: {why}"));
    let _ = child.wait();
    drop(stdin);
    assert!(
        refuse_live_folder(&tier_words(&conv)).is_ok(),
        "a dead process holds no folder"
    );
}

/// The check creates nothing: the temp dir's listing is identical before
/// and after every call - the scan reads, the guard never writes.
#[test]
fn the_check_creates_nothing() {
    let root = scratch("creates_nothing");
    let conv = root.join("conv");
    let conv_s = conv.display().to_string();
    fake_proc(
        &root,
        fake_pid(0),
        &["basalt-engine", "--conversation-cache-dir", &conv_s],
        1,
    );
    fake_proc(&root, fake_pid(1), &["basalt-engine", "--serve"], 1);

    let before = listing(&root);
    let found = live_folder_holder(&words(&conv), &root);
    assert!(found.is_some(), "the tree's holder is found");
    assert_eq!(listing(&root), before, "the scan that finds a holder creates nothing");

    let before = listing(&root);
    let none = live_folder_holder(&[], &root);
    assert!(none.is_none(), "words naming no folder: nothing to compare");
    assert_eq!(
        listing(&root),
        before,
        "the scan that finds none creates nothing either"
    );

    let before = listing(&root);
    let refused = refuse_live_folder(&tier_words(&conv));
    assert!(
        refused.is_ok(),
        "nothing on the real /proc names this scratch folder: {refused:?}"
    );
    assert_eq!(listing(&root), before, "the refusal creates nothing in the temp dir");
}

/// The refusal lands BEFORE `ensure_conversation_dir`: a start over a held
/// folder is refused and the folder is never created (a check running
/// after the ensure would heal - create - the folder first).
#[tokio::test]
async fn the_refusal_lands_before_the_folder_is_made() {
    let root = scratch("order");
    let conv = root.join("conv");
    let fifo = holder_fifo(&root);
    let (pid, stdin) = spawn_holder(&conv, &fifo);
    let guard = HolderGuard::new(pid, Some(stdin));

    let opts = BasaltOptions {
        grammar: false,
        more_samplers: false,
        gbnf_grammar: false,
        debug: false,
        vision: Vision::Off,
        cache_dir: root.join("cache"),
    };
    let stub = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/basalt_la4/stub_engine.sh")
        .display()
        .to_string();
    let (backend, _inbox) = BasaltBackend::new(stub, root.join("m"), "engine", None, opts);
    let spec = LaunchSpec::new("A", "/packs/A.basalt").with_engine_words(vec![
        "--conversation-cache-disk-mib".to_string(),
        "100".to_string(),
        "--conversation-cache-dir".to_string(),
        conv.display().to_string(),
    ]);
    let (report, seen) = spawn_report();
    match bounded!(backend.start(&spec, Generation(1), report.into_report())) {
        Err(EngineError::Start(note)) => {
            assert!(
                note.contains(&conv.display().to_string()),
                "the start error names the folder: {note}"
            );
            assert!(
                note.contains(&pid.to_string()),
                "the start error names the holder's pid {pid}: {note}"
            );
        }
        Err(other) => panic!("a folder a live process holds ends the start with Start, not {other:?}"),
        Ok(_ready) => {
            if let Ok(spawned) = seen.try_recv() {
                let _stray = HolderGuard::new(spawned.pids[0], None);
            }
            panic!("a folder a live process holds must end the start");
        }
    }
    assert!(
        !conv.exists(),
        "the refusal lands before ensure_conversation_dir: a refused start never creates the folder"
    );
    drop(guard);
}

/// A symlink reached AFTER a `..` in the missing tail is resolved, as the
/// kernel and `ensure_conversation_dir` resolve it: `<root>/new/../link/conv`
/// with `new` missing and `<root>/link` -> `<root>/data/convs` IS
/// `<root>/data/convs/conv`, so the holder on that folder stands.
#[test]
fn a_symlink_after_dotdot_in_the_missing_tail_is_resolved() {
    let root = scratch("dotdot_link");
    let target = root.join("data").join("convs");
    std::fs::create_dir_all(&target).unwrap();
    std::os::unix::fs::symlink(&target, root.join("link")).unwrap();
    let held = target.join("conv");
    let held_s = held.display().to_string();
    let pid = fake_pid(0);
    fake_proc(&root, pid, &["basalt-engine", "--conversation-cache-dir", &held_s], 1);
    let ours = vec![
        "--conversation-cache-dir".to_string(),
        root.join("new")
            .join("..")
            .join("link")
            .join("conv")
            .display()
            .to_string(),
    ];
    let (found, theirs) = live_folder_holder(&ours, &root)
        .unwrap_or_else(|| panic!("`new/../link/conv` resolves through the symlink: the holder stands"));
    assert_eq!(found, pid, "the holder is the pid the fake tree names");
    assert_eq!(theirs, std::fs::canonicalize(&target).unwrap().join("conv"));
}

/// Two starts in ONE cwd naming the same MISSING relative folder: our folder
/// is anchored on our own cwd as the holder's is on its `/proc/<pid>/cwd`, so
/// the second start sees the first as a holder (the engine is spawned with
/// `cwd: None`, so a relative folder is the router's cwd).
#[test]
fn a_missing_relative_folder_in_the_same_cwd_is_a_holder() {
    let root = scratch("relative_same_cwd");
    let cwd = std::env::current_dir().unwrap();
    let relative = format!("pk1b_absent_{}/conv", std::process::id());
    assert!(
        !cwd.join(&relative).exists(),
        "the relative folder is missing in our cwd"
    );
    let pid = fake_pid(0);
    fake_proc(&root, pid, &["basalt-engine", "--conversation-cache-dir", &relative], 1);
    fake_cwd(&root, pid, &cwd);
    let ours = vec!["--conversation-cache-dir".to_string(), relative.clone()];
    let (found, theirs) = live_folder_holder(&ours, &root)
        .unwrap_or_else(|| panic!("the same missing relative folder in the same cwd is held"));
    assert_eq!(found, pid, "the holder is the pid the fake tree names");
    assert_eq!(theirs, std::fs::canonicalize(&cwd).unwrap().join(&relative));
    assert!(!cwd.join(&relative).exists(), "the check created nothing");
}

/// A word that is not UTF-8 keeps its place: a holder whose folder value is
/// not UTF-8 names no folder, and the word AFTER it is never read as the value
/// (Python's `flag_value` reads the word after the last flag, flags.py 10-13).
#[test]
fn a_non_utf8_value_does_not_shift_the_next_word_into_the_folder() {
    let root = scratch("non_utf8");
    let conv = root.join("conv");
    let pid = fake_pid(0);
    fake_proc(&root, pid, &["basalt-engine"], 1);
    let mut cmdline = b"basalt-engine\0--conversation-cache-dir\0\xff\xfe\0".to_vec();
    cmdline.extend_from_slice(conv.display().to_string().as_bytes());
    cmdline.push(0);
    std::fs::write(root.join(pid.to_string()).join("cmdline"), cmdline).unwrap();
    assert_eq!(
        live_folder_holder(&words(&conv), &root),
        None,
        "the non-UTF-8 value names no folder; the next word is not the value"
    );
}

/// The `--conversation-cache-dir=<dir>` form is not read, as Python's
/// `flag_value` does not read it (flags.py 5-13 compare whole words).
#[test]
fn the_equals_form_is_not_read_as_python_does_not() {
    let root = scratch("equals_form");
    let conv = root.join("conv");
    let pid = fake_pid(0);
    let joined = format!("--conversation-cache-dir={}", conv.display());
    fake_proc(&root, pid, &["basalt-engine", &joined], 1);
    assert_eq!(
        live_folder_holder(&words(&conv), &root),
        None,
        "the equals form names no folder"
    );
}
