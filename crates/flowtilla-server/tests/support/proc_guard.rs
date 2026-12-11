//! Tree guards for the boot tests: the test process is a child subreaper,
//! so every process a test spawns - and every orphan of one - stays in the
//! test process's own tree, and a drop ends exactly that tree.
//!
//! nextest runs each test in its own process, so "our tree" is this one
//! test's processes and nothing else. Nothing here records a pid for later,
//! sweeps by port or name, or signals a process outside our own tree.
//!
//! That safety rests on one test per process: [`become_subreaper`] and
//! [`reap_tree`] refuse (panic) unless nextest runs this test in its own
//! process (`NEXTEST_EXECUTION_MODE=process-per-test`). In a shared process
//! (plain `cargo test`) `reap_tree` would kill and reap other tests' servers.
//! Within one test, `reap_tree` kills and reaps EVERY child of the process:
//! call it (or [`end_tree`]) only from a `Boot`'s `Drop` at the test's end. A
//! test that holds its own `std::process::Child` for something else must be
//! done with it by then - after the reap that child is gone, and its
//! `try_wait` answers an error.
//!
//! A tree that cannot be ended is a failure, never a quiet log: [`end_tree`]
//! panics naming what is left (or the `/proc` read that failed), unless the
//! test is already panicking - then it only logs, so the first failure stays
//! the one reported and a second panic in a drop cannot abort the process.

use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::Path;
use std::time::{Duration, Instant};

use rustix::process::{getpid, kill_process, set_child_subreaper, wait, Pid, Signal, WaitOptions};

/// The bound a `Boot`'s drop gives [`end_tree`]: kill and reap until the tree
/// is empty or this passes.
pub const REAP_WAIT: Duration = Duration::from_secs(10);

/// The nextest execution mode this module's safety needs.
const PROCESS_PER_TEST: &str = "process-per-test";

/// Refuse to run unless nextest runs this test in its own process (see the
/// module doc): panics, naming what it found, otherwise.
fn require_process_per_test() {
    let mode = std::env::var("NEXTEST_EXECUTION_MODE").ok();
    assert!(
        mode.as_deref() == Some(PROCESS_PER_TEST),
        "proc_guard needs one test per process (cargo nextest, NEXTEST_EXECUTION_MODE={PROCESS_PER_TEST}), \
         found {mode:?}: in a shared process reap_tree would kill and reap other tests' children"
    );
}

/// This test process's pid.
#[must_use]
pub fn own_pid() -> u32 {
    getpid().as_raw_pid().unsigned_abs()
}

/// Make this process a child subreaper (`prctl(PR_SET_CHILD_SUBREAPER)`
/// through rustix's safe wrapper; any non-zero argument sets it): an
/// orphaned descendant then reparents to this process instead of to init or
/// another subreaper, so it stays in our tree for [`reap_tree`]. Idempotent.
pub fn become_subreaper() {
    require_process_per_test();
    set_child_subreaper(Some(getpid())).expect("prctl(PR_SET_CHILD_SUBREAPER) sets this process as subreaper");
}

/// The parent pid of `pid` from `/proc/<pid>/stat` (the field after the
/// state, behind the comm); `None` once the pid is gone.
#[must_use]
pub fn ppid_of(pid: u32) -> Option<u32> {
    let stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let after_comm = &stat[stat.rfind(')')? + 1..];
    after_comm.split_whitespace().nth(1)?.parse().ok()
}

/// One snapshot of the process table under `proc` (`/proc` itself, or a
/// path a test names): every listed pid and its parent. A `proc` that cannot
/// be listed is an error, never an empty table - an empty table would read
/// as "no process left" and hide a leaked tree (ds-tg1d-r6 LOW 3). A pid
/// whose stat is gone by the time it is read has ended and is left out.
///
/// # Errors
///
/// The `read_dir` error of `proc`.
pub fn parents_in(proc: &Path) -> io::Result<HashMap<u32, u32>> {
    let mut parent_of = HashMap::new();
    for entry in fs::read_dir(proc)? {
        let Ok(pid) = entry?.file_name().to_string_lossy().parse::<u32>() else {
            continue;
        };
        if let Some(ppid) = ppid_of(pid) {
            parent_of.insert(pid, ppid);
        }
    }
    Ok(parent_of)
}

/// [`parents_in`] of `/proc`.
fn parents() -> io::Result<HashMap<u32, u32>> {
    parents_in(Path::new("/proc"))
}

/// Every process whose parent chain leads to `root` (live or zombie), from
/// one table snapshot.
fn tree_in(parent_of: &HashMap<u32, u32>, root: u32) -> Vec<u32> {
    let mut found = Vec::new();
    for &pid in parent_of.keys() {
        let mut at = pid;
        // A chain is never longer than the snapshot: the bound ends a loop a
        // racing snapshot could form.
        for _ in 0..parent_of.len() {
            let Some(&up) = parent_of.get(&at) else { break };
            if up == root {
                found.push(pid);
                break;
            }
            at = up;
        }
    }
    found
}

/// Every process whose parent chain leads to `root` (live or zombie), from
/// one `/proc` snapshot.
///
/// # Panics
///
/// When `/proc` cannot be listed: an unreadable table is no answer, and an
/// empty one would pass every "the tree is gone" check.
#[must_use]
pub fn descendants(root: u32) -> Vec<u32> {
    let parent_of = parents().expect("/proc lists the processes of this test's tree");
    tree_in(&parent_of, root)
}

/// `pid (comm)` for each pid, for a failure message; `?` for a comm already
/// gone.
fn named(pids: &[u32]) -> String {
    let names: Vec<String> = pids
        .iter()
        .map(|pid| {
            let comm = fs::read_to_string(format!("/proc/{pid}/comm")).unwrap_or_else(|_| "?".to_string());
            format!("{pid} ({})", comm.trim())
        })
        .collect();
    names.join(", ")
}

/// End this process's whole tree within `bound`: each pass SIGKILLs our
/// DIRECT children only - unreaped children of ours, whose pids cannot be
/// reused before we reap them - then reaps every child that ended
/// (`waitpid(-1, WNOHANG)`, rustix's `wait`: its `waitpid(None)` is pid 0, our
/// own process group only, and an engine that leads its own group would stay
/// a zombie). A killed child's own children reparent to us (we are a
/// subreaper), so the next pass reaches them. Passes repeat until no
/// descendant is left or `bound` passes.
///
/// # Errors
///
/// The descendants still left when `bound` passed, named with their comm, or
/// the `/proc` read that failed.
pub fn reap_tree(bound: Duration) -> Result<(), String> {
    require_process_per_test();
    let me = own_pid();
    let deadline = Instant::now() + bound;
    loop {
        let parent_of = parents().map_err(|err| format!("reap_tree cannot list /proc: {err}"))?;
        for (&pid, &parent) in &parent_of {
            if parent != me {
                continue;
            }
            if let Some(pid) = i32::try_from(pid).ok().and_then(Pid::from_raw) {
                let _ = kill_process(pid, Signal::KILL);
            }
        }
        while let Ok(Some(_)) = wait(WaitOptions::NOHANG) {}
        let parent_of = parents().map_err(|err| format!("reap_tree cannot list /proc: {err}"))?;
        let left = tree_in(&parent_of, me);
        if left.is_empty() {
            return Ok(());
        }
        if Instant::now() >= deadline {
            return Err(format!(
                "descendants outlived the {} ms reap: {}",
                bound.as_millis(),
                named(&left)
            ));
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// A `Boot`'s drop: [`reap_tree`] within `bound`, and a tree it could not end
/// fails the test - a panic naming what is left (ds-tg1d-r6 MEDIUM: a drop
/// that only logged let a test that never checks the tree pass with a leaked
/// one). While the test is already panicking it only logs: the first failure
/// stays the one reported, and a second panic in a drop would abort the
/// process.
///
/// # Panics
///
/// When the tree could not be ended and the thread is not already panicking.
pub fn end_tree(bound: Duration) {
    if let Err(left) = reap_tree(bound) {
        if std::thread::panicking() {
            eprintln!("Boot drop (while panicking): {left}");
        } else {
            panic!("Boot drop: {left}");
        }
    }
}
