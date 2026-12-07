//! The spawn half of the process supervisor (plan §6 P1): a new process
//! group, the parent-death-signal argv, `CUDA_VISIBLE_DEVICES` from the
//! cards in CUDA order, the caller's env, stdout+stderr to the per-replica
//! log file - all against the scripted shell children under
//! `tests/process_p1/`, never a real engine.
//!
//! Python: `ProcessEngine.__init__` (`serve/engine/process.py` L297-366)
//! and `lifeline.popen`/`_child_setup` (`serve/engine/lifeline.py` L71-82,
//! L126-134), cited per test.

// A test may expect: the children it starts are its own scripted shells,
// and a child that will not start is a bug in the test, not a case to
// answer for.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use flowtilla_engine::process::spawn::{
    pdeathsig_argv, setpriv_available, spawn, start_argv, SpawnRequest, NO_PDEATHSIG_WARNING,
};
use flowtilla_engine::process::tree::read_tree;

/// The scratch root: `logs/tmp/process_p1` (the task rule: no /tmp, no
/// /dev/null; `logs/` is git-ignored).
fn scratch_dir(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/process_p1")
        .join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// The absolute path of a test child script under `tests/process_p1/`.
/// Tests start ONLY these scripts, never a real engine (plan §6 P1).
fn script(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/process_p1")
        .join(name)
}

/// The process group of `pid`, from `/proc/<pid>/stat`: after the pid and
/// the comm (which may hold spaces and parentheses, so the last `)`
/// anchors) come the state, the ppid and the process group id.
fn process_group(pid: u32) -> Option<u32> {
    let stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let close = stat.rfind(')')?;
    let mut fields = stat[close + 1..].split_whitespace();
    fields.next()?;
    fields.next()?;
    fields.next()?.parse().ok()
}

/// The child runs in a group of its own (`CommandExt::process_group(0)`,
/// `docs/design.md` §5.1 "Process guard": a terminal Ctrl+C reaches the
/// server only), its pid is the group's id, and the log holds what the
/// spawn handed it.
#[test]
fn the_child_runs_in_its_own_process_group_with_its_log() {
    let dir = scratch_dir("spawn_group");
    let mut req = SpawnRequest::new(
        vec![script("echo_env.sh").to_string_lossy().into_owned()],
        dir.join("logs"),
        "replica-0",
    );
    req.cuda_order = vec![3, 1];
    let mut child = spawn(&req).expect("the scripted child spawns");
    let pid = child.pid();

    // The new process group: the child's group id is its own pid
    // (lifeline.py L74: `os.setpgid(0, 0)`).
    assert_eq!(
        process_group(pid),
        Some(pid),
        "the child must run in a process group of its own"
    );

    let status = child
        .wait_bounded(Duration::from_secs(10))
        .expect("the wait is bounded")
        .expect("the scripted child exits on its own");
    assert!(status.success(), "the scripted child exits 0");

    // The log file under the caller-given dir (plan §6 P1).
    let log = fs::read_to_string(child.log_path()).expect("the log is readable");
    assert!(
        log.contains("CUDA_VISIBLE_DEVICES=3,1"),
        "the cards in CUDA order reach the child: {log}"
    );
    assert!(log.contains("ARGC=0"), "the argv reaches the child: {log}");

    // Every child a test starts is ended by the test: the final pid-tree
    // read holds the root and nothing else.
    let tree = read_tree(pid).expect("the tree reads");
    assert_eq!(tree, vec![pid], "the child left no descendants: {tree:?}");
}

/// No cards: no `CUDA_VISIBLE_DEVICES` - the engine chooses
/// (`docs/design.md` §5.1: "when cards are chosen").
#[test]
fn the_cards_env_is_unset_without_cards() {
    let dir = scratch_dir("spawn_nocards");
    let req = SpawnRequest::new(
        vec![script("echo_env.sh").to_string_lossy().into_owned()],
        dir.join("logs"),
        "replica-0",
    );
    let mut child = spawn(&req).expect("the scripted child spawns");
    let pid = child.pid();
    child
        .wait_bounded(Duration::from_secs(10))
        .expect("the wait is bounded")
        .expect("the scripted child exits on its own");
    let log = fs::read_to_string(child.log_path()).expect("the log is readable");
    assert!(
        log.contains("CUDA_VISIBLE_DEVICES=<unset>"),
        "no cards means no CUDA_VISIBLE_DEVICES: {log}"
    );
    let tree = read_tree(pid).expect("the tree reads");
    assert_eq!(tree, vec![pid], "the child left no descendants: {tree:?}");
}

/// The caller's env rides along, and `CUDA_VISIBLE_DEVICES` is the
/// supervisor's on top (plan §6 P1: "plus the caller's env").
#[test]
fn the_callers_env_rides_along() {
    let dir = scratch_dir("spawn_env");
    let mut req = SpawnRequest::new(
        vec![
            script("echo_env.sh").to_string_lossy().into_owned(),
            "alpha".to_string(),
        ],
        dir.join("logs"),
        "replica-0",
    );
    req.env = vec![("FLOWTILLA_TEST_WORD".to_string(), "yes".to_string())];
    req.cuda_order = vec![0];
    let mut child = spawn(&req).expect("the scripted child spawns");
    let pid = child.pid();
    child
        .wait_bounded(Duration::from_secs(10))
        .expect("the wait is bounded")
        .expect("the scripted child exits on its own");
    let log = fs::read_to_string(child.log_path()).expect("the log is readable");
    assert!(
        log.contains("WORD=yes"),
        "the caller's env word reaches the child: {log}"
    );
    assert!(log.contains("ARG1=alpha"), "the argv reaches the child: {log}");
    let tree = read_tree(pid).expect("the tree reads");
    assert_eq!(tree, vec![pid], "the child left no descendants: {tree:?}");
}

/// stdout and stderr both land in the per-replica log file (plan §6 P1:
/// "stdout+stderr to a per-replica log file under a caller-given dir";
/// Python: the log is the child's stdout and stderr home, `process.py`
/// L352-354).
#[test]
fn stdout_and_stderr_both_land_in_the_log() {
    let dir = scratch_dir("spawn_streams");
    let req = SpawnRequest::new(
        vec![script("both_streams.sh").to_string_lossy().into_owned()],
        dir.join("logs"),
        "replica-0",
    );
    let mut child = spawn(&req).expect("the scripted child spawns");
    let pid = child.pid();
    child
        .wait_bounded(Duration::from_secs(10))
        .expect("the wait is bounded")
        .expect("the scripted child exits on its own");
    let log = fs::read_to_string(child.log_path()).expect("the log is readable");
    assert!(log.contains("to stdout"), "stdout lands in the log: {log}");
    assert!(log.contains("to stderr"), "stderr lands in the log: {log}");
    let tree = read_tree(pid).expect("the tree reads");
    assert_eq!(tree, vec![pid], "the child left no descendants: {tree:?}");
}

/// The parent-death-signal argv: `setpriv --pdeathsig TERM --` in front of
/// the launch (plan §6 P1), and the one warning of a start without it -
/// "never fail the start for it".
#[test]
fn the_pdeathsig_argv_is_built_and_its_missing_warning_is_one_line() {
    let argv = vec!["bin/basalt".to_string(), "--serve".to_string()];
    assert_eq!(
        pdeathsig_argv(&argv),
        vec![
            "setpriv".to_string(),
            "--pdeathsig".to_string(),
            "TERM".to_string(),
            "--".to_string(),
            "bin/basalt".to_string(),
            "--serve".to_string(),
        ],
        "the prefix goes in front, `--` ends setpriv's own options"
    );

    let (with, warnings) = start_argv(&argv, true);
    assert_eq!(with, pdeathsig_argv(&argv));
    assert!(warnings.is_empty(), "a present setpriv warns nothing");

    let (without, warnings) = start_argv(&argv, false);
    assert_eq!(without, argv, "without setpriv the argv runs as given");
    assert_eq!(warnings.len(), 1, "exactly one warning (plan §6 P1)");
    assert!(warnings[0].contains("setpriv"), "the warning names the tool");
    assert!(
        warnings[0] == NO_PDEATHSIG_WARNING,
        "the warning is the one the module states"
    );

    // This machine has util-linux (the repo's own checks run its `choom`),
    // so the spawn takes the prefix and carries no warning.
    assert!(
        setpriv_available(),
        "setpriv is on the PATH: util-linux ships it beside choom"
    );
}

/// The spawn carries the start's warnings to the caller: none when
/// `setpriv` is there (this machine), one when it is not.
#[test]
fn the_spawn_carries_the_start_warnings() {
    let dir = scratch_dir("spawn_warnings");
    let req = SpawnRequest::new(
        vec![script("echo_env.sh").to_string_lossy().into_owned()],
        dir.join("logs"),
        "replica-0",
    );
    let mut child = spawn(&req).expect("the scripted child spawns");
    let pid = child.pid();
    assert_eq!(
        child.warnings().is_empty(),
        setpriv_available(),
        "the warnings answer setpriv's presence"
    );
    child
        .wait_bounded(Duration::from_secs(10))
        .expect("the wait is bounded")
        .expect("the scripted child exits on its own");
    let tree = read_tree(pid).expect("the tree reads");
    assert_eq!(tree, vec![pid], "the child left no descendants: {tree:?}");
}

/// An empty argv is a start error before anything runs (Python: the
/// `EngineStartError` of a program that could not be started,
/// `process.py` L357-365).
#[test]
fn an_empty_argv_fails_the_start() {
    let dir = scratch_dir("spawn_empty");
    let req = SpawnRequest::new(Vec::new(), dir.join("logs"), "replica-0");
    let err = spawn(&req).expect_err("an empty argv runs nothing");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
}

/// The child starts in the requested working directory (LB4 H1:
/// `SpawnRequest::cwd`, applied with `Command::current_dir`): the scripted
/// child runs `pwd` and its log holds that directory, not the router's own
/// cwd (Maya runs `python maya.py` from its checkout, `docs/design.md` §5.6
/// — the profile's `cwd` is what carries it down here).
#[test]
fn the_child_starts_in_the_requested_working_directory() {
    let dir = scratch_dir("spawn_cwd");
    let work = dir.join("workdir");
    fs::create_dir_all(&work).expect("the working dir creates under logs/tmp");
    let mut req = SpawnRequest::new(
        vec!["sh".to_string(), "-c".to_string(), "pwd".to_string()],
        dir.join("logs"),
        "replica-0",
    );
    req.cwd = Some(work.clone());
    let mut child = spawn(&req).expect("the scripted child spawns");
    let status = child
        .wait_bounded(Duration::from_secs(10))
        .expect("the wait is bounded")
        .expect("the scripted child exits on its own");
    assert!(status.success(), "the scripted child exits 0");
    let log = fs::read_to_string(child.log_path()).expect("the log is readable");
    // `pwd` prints the fully resolved directory; the scratch dir itself is
    // what the request handed the spawn, resolved the same way.
    let want = fs::canonicalize(&work).expect("the working dir canonicalizes");
    assert_eq!(
        log.trim(),
        want.to_string_lossy(),
        "the child's pwd is the requested cwd, and never the router's cwd"
    );
}

/// A working directory that does not exist is spawn's own io error naming
/// the path, checked before the fork — no child, no panic (LB4 H1).
#[test]
fn a_missing_working_directory_fails_the_start_naming_the_path() {
    let dir = scratch_dir("spawn_cwd_missing");
    let missing = dir.join("no-such-workdir");
    let mut req = SpawnRequest::new(
        vec![script("echo_env.sh").to_string_lossy().into_owned()],
        dir.join("logs"),
        "replica-0",
    );
    req.cwd = Some(missing.clone());
    let err = spawn(&req).expect_err("a missing cwd refuses the spawn");
    assert_eq!(err.kind(), std::io::ErrorKind::NotFound, "the kind: {err}");
    assert!(
        err.to_string().contains("no-such-workdir"),
        "the error names the path: {err}"
    );
}

/// A cwd that IS there but is no directory (a file where Maya's checkout was
/// meant to be) says so and still names the path — a missing directory and a
/// plain file are two different mistakes for whoever writes the profile.
#[test]
fn a_working_directory_that_is_a_file_says_it_is_not_a_directory() {
    let dir = scratch_dir("spawn_cwd_file");
    let file = dir.join("not-a-workdir");
    fs::write(&file, b"no directory here").expect("the file creates under logs/tmp");
    let mut req = SpawnRequest::new(vec!["true".to_string()], dir.join("logs"), "replica-0");
    req.cwd = Some(file);
    let err = spawn(&req).expect_err("a file is no working directory");
    assert_eq!(err.kind(), std::io::ErrorKind::NotADirectory, "the kind: {err}");
    assert!(err.to_string().contains("is not a directory"), "the words: {err}");
}
