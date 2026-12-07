//! The signals the supervisor sends and the existence checks it reads: TERM
//! and KILL to the child's process group and to the members of the pid tree,
//! and the signal-0 polls that answer whether either is still there.
//!
//! Both halves go through rustix's safe wrappers (`kill_process`,
//! `kill_process_group`, `test_kill_process`, `test_kill_process_group`): the
//! crate forbids unsafe code (`#![forbid(unsafe_code)]`) and carries no libc
//! of its own (`crates/flowtilla-engine/src/process/mod.rs`).
//!
//! Review B5, the "group already gone" guard of the stop ladder: `kill(2)` on
//! a group or a pid that is gone answers **ESRCH**, and `std` maps ESRCH to
//! `io::ErrorKind::Uncategorized` - only ENOENT is `NotFound` (`man 2 kill`,
//! `man 3 errno`). A guard written on the kind therefore never matches, and
//! the ladder answered `Err` for an engine that had already ended instead of
//! its exit status. rustix's [`Errno`] names the errno itself, so the guard
//! here compares against [`Errno::SRCH`]; the ladder reaches it whenever the
//! leader is reaped before the group is signalled (review B1).

use std::io;

use rustix::io::Errno;
use rustix::process::{kill_process, kill_process_group, test_kill_process, test_kill_process_group, Pid, Signal};

/// TERM, QUIT or KILL to `pid`'s process group.
///
/// A group that is already gone is not an error: the bounded wait that
/// follows reaps the child and answers its status, as the Python's
/// `except OSError` around the signal steps does (`serve/engine/process.py`
/// L2205, L2214). A pid that cannot name a process group here (`0`, or one
/// that does not fit an `i32`) signals nothing and answers `Ok`.
///
/// # Errors
/// The signal was refused for a reason other than "no such process" - a
/// permission problem, which the ladder cannot answer for.
pub fn to_group(pid: u32, signal: Signal) -> io::Result<()> {
    let Some(group) = as_pid(pid) else {
        return Ok(());
    };
    match kill_process_group(group, signal) {
        Ok(()) => Ok(()),
        Err(errno) if is_gone(errno) => Ok(()),
        Err(errno) => Err(errno.into()),
    }
}

/// TERM, QUIT or KILL to one process: a member of the pid tree that left the
/// child's group (`setsid`, as a `vLLM` or `SGLang` worker may) is reached
/// only this way.
///
/// # Errors
/// As [`to_group`].
pub fn to_process(pid: u32, signal: Signal) -> io::Result<()> {
    let Some(target) = as_pid(pid) else {
        return Ok(());
    };
    match kill_process(target, signal) {
        Ok(()) => Ok(()),
        Err(errno) if is_gone(errno) => Ok(()),
        Err(errno) => Err(errno.into()),
    }
}

/// True while `pid`'s process group still has a member: `kill(-pgid, 0)`.
///
/// The group is the child's own (the spawn puts it there,
/// [`process_group(0)`](std::os::unix::process::CommandExt::process_group)),
/// so this is the ladder's question after the leader ends: a forked worker
/// that is still in CUDA teardown keeps the group alive even when the
/// leader is reaped (review B1). A group that cannot be checked for a reason
/// other than "no such process" counts as alive - the ladder cannot end it
/// either, and `EngineStuck` is the honest answer.
#[must_use]
pub fn group_alive(pid: u32) -> bool {
    alive(as_pid(pid), test_kill_process_group)
}

/// True while `pid` still exists: `kill(pid, 0)`.
///
/// The pid-tree check of the ladder, for a member that read the tree before
/// the first signal and is no longer in the group (review B1). As
/// [`group_alive`], an unchecked pid counts as alive.
#[must_use]
pub fn process_alive(pid: u32) -> bool {
    alive(as_pid(pid), test_kill_process)
}

/// The pid as rustix's `Pid`, or `None` when it cannot name a process: `0`,
/// or one that does not fit an `i32`.
fn as_pid(pid: u32) -> Option<Pid> {
    i32::try_from(pid).ok().and_then(Pid::from_raw)
}

/// One signal-0 check: gone is `false`, refused or alive is `true`.
fn alive(pid: Option<Pid>, check: impl FnOnce(Pid) -> rustix::io::Result<()>) -> bool {
    let Some(pid) = pid else {
        return false;
    };
    match check(pid) {
        Err(errno) if is_gone(errno) => false,
        // Alive, or refused for a reason the ladder cannot answer for: the
        // process is there and the ladder cannot end it either, so `Stuck` is
        // the honest answer.
        Ok(()) | Err(_) => true,
    }
}

/// True when `errno` is "no such process": the group or the pid is already
/// gone, which for the ladder is an answer rather than a failure.
fn is_gone(errno: Errno) -> bool {
    errno == Errno::SRCH
}
