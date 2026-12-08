//! The signals the supervisor sends: QUIT, TERM and KILL to the child's
//! process group, to the child itself through the pidfd pinned to it, and to
//! the members of the pid tree - plus the one place, [`rung`], where a rung's
//! signals are put together.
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
//!
//! Review R3, the wrong kill: a pid and a process group id are numbers, and
//! the kernel hands them out again. Once the leader has been reaped - and
//! [`Supervised::reap`](crate::process::spawn::Supervised::reap) is also the
//! liveness poll, so "reaped" arrives early - a ladder that signals the
//! numbers it remembers signals a stranger. Two things keep it honest, and
//! both live here so the ladder and the handle's `Drop` cannot drift apart:
//!
//! - the leader is signalled through a **pidfd** ([`open`], [`to_pidfd`]),
//!   which names the process and not the number, and through its pid only
//!   while it has not been reaped;
//! - the process group is signalled only while the leader is unreaped - its
//!   pid, and with it the group id, cannot be recycled then - and every
//!   member of the pid snapshot only while its recorded start time still
//!   matches ([`tree::Member::still_there`]). Once the leader is reaped the
//!   group signal is never sent (review R3-REM): the snapshot's members,
//!   verified and most of them pinned, carry the engine's workers.
//!
//! [`rung`] is the one place a rung's signals are sent.

use std::io;

use rustix::fd::OwnedFd;
use rustix::io::Errno;
use rustix::process::{kill_process, kill_process_group, pidfd_send_signal, Pid, Signal};

use crate::process::tree;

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

/// A descriptor pinned to one process: `pidfd_open` (review R3).
///
/// A pidfd names the process and not the number, so a pid the kernel recycled
/// cannot turn a signal meant for the engine into a signal for a stranger -
/// which is what a ladder does when it signals the pid of a leader it has
/// already reaped.
///
/// # Errors
/// The kernel refused: a pid that names no process, or a kernel without
/// `pidfd_open` (Linux 5.1 and later; the supervisor is Linux-only, plan §1).
pub fn open(pid: u32) -> io::Result<OwnedFd> {
    tree::open_pidfd(pid)
}

/// A signal to the process a pidfd names: `pidfd_send_signal`. A process that
/// is already gone is not an error, as [`to_group`].
///
/// # Errors
/// As [`to_group`].
pub fn to_pidfd(pidfd: &OwnedFd, signal: Signal) -> io::Result<()> {
    match pidfd_send_signal(pidfd, signal) {
        Ok(()) => Ok(()),
        Err(errno) if is_gone(errno) => Ok(()),
        Err(errno) => Err(errno.into()),
    }
}

/// One rung's signal to the engine (review R3, R7).
///
/// - the **leader** through its pidfd when the supervisor opened one, so a
///   recycled pid cannot take the signal, and through its pid only while it
///   has not been reaped - after that the number may belong to a stranger;
/// - the **process group** only while the leader is unreaped: its pid, and
///   with it the group id, cannot be recycled while the zombie or live
///   leader holds it. Once the leader is reaped no group signal goes at all
///   (the id may name a stranger's group by the time `kill(-pgid)` lands),
///   and the snapshot's members carry the engine's workers instead
///   (review R3-REM);
/// - every **member of the snapshot** whose start time still matches - and
///   through its pidfd when it has one, so a pid the kernel recycled between
///   that reading and the signal cannot take it either (review F3).
///
/// Answers the pids that refused the signal. A refusal is recorded and not
/// fatal: one worker the kernel will not signal is no reason to leave the
/// others holding the cards, and the caller's own liveness check answers
/// `EngineStuck` for whatever is left (review R7). A process that is already
/// gone is not a refusal at all - ESRCH is the answer the ladder wants.
#[must_use]
pub fn rung(pidfd: Option<&OwnedFd>, pid: u32, reaped: bool, members: &[tree::Member], signal: Signal) -> Vec<u32> {
    let mut refused = Vec::new();
    match pidfd {
        Some(pidfd) => {
            if to_pidfd(pidfd, signal).is_err() {
                refused.push(pid);
            }
        }
        // Reaped and no pidfd: the number may be a stranger's, and the
        // process is gone anyway.
        None if reaped => {}
        None => {
            if to_process(pid, signal).is_err() {
                refused.push(pid);
            }
        }
    }
    // The group, only while the leader is unreaped (review R3-REM).
    if group_is_ours(reaped, members, pid) && to_group(pid, signal).is_err() {
        refused.push(pid);
    }
    // Every member the snapshot verified: a worker that left the group with
    // `setsid` is reached only this way (review B1). The signal goes through
    // the member's pidfd when it has one (review F3): the descriptor names
    // the process and not the number, so a pid the kernel recycled between
    // the liveness reading and this signal cannot take it - a descriptor
    // whose process is gone answers ESRCH, "gone", not a stranger's inbox.
    // A member recorded where the kernel gave no descriptor keeps the
    // by-number path.
    for member in members {
        if !member.still_there() {
            continue;
        }
        let signalled = match &member.pidfd {
            Some(pidfd) => to_pidfd(pidfd, signal),
            None => to_process(member.pid, signal),
        };
        if signalled.is_err() {
            refused.push(member.pid);
        }
    }
    refused
}

/// True while the child's process group is still the engine's (review R3,
/// R3-REM): only while the leader is unreaped - the zombie or live leader
/// holds its pid, and with it the group id, so `-pgid` cannot name a
/// stranger's group. Once the leader is reaped the answer is `false`
/// whatever the snapshot holds, and [`rung`] sends no group signal at all:
/// a member that still carries the group pins its id only until it is reaped
/// itself, and between that reading and `kill(-pgid)` the last pinner can go
/// and the id can be recycled - the signal would hit a stranger. The
/// engine's workers are reached through the snapshot instead ([`rung`]'s
/// member loop: each member verified by its start time, most of them through
/// a pidfd). The members and the group id are no longer consulted: the rule
/// needs no reading to answer, and a reading made here could be stale by
/// the time the signal lands.
fn group_is_ours(reaped: bool, _members: &[tree::Member], _pgid: u32) -> bool {
    !reaped
}

/// The pid as rustix's `Pid`, or `None` when it cannot name a process: `0`,
/// or one that does not fit an `i32`.
fn as_pid(pid: u32) -> Option<Pid> {
    i32::try_from(pid).ok().and_then(Pid::from_raw)
}

/// True when `errno` is "no such process": the group or the pid is already
/// gone, which for the ladder is an answer rather than a failure.
fn is_gone(errno: Errno) -> bool {
    errno == Errno::SRCH
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    /// Review R3-REM: once the leader is reaped, [`rung`] sends no group
    /// signal at all - even while a snapshot member still pins the group id,
    /// which is what the old rule read (a zombie member pins its pgid) - and
    /// the engine's workers are reached through the snapshot instead: the
    /// last pinner can be reaped between the check and `kill(-pgid)`, and
    /// the group id can be a stranger's by then. While the leader is
    /// unreaped the zombie or live leader pins the group id, and the group
    /// signal is the engine's.
    #[test]
    fn a_reaped_leader_signals_no_group_even_while_a_member_still_pins_it() {
        // The member: a real process, so `still_in` can verify it live -
        // the premise of the test is that the member really does carry the
        // group, which is what made the old rule signal it after the reap.
        let mut member_process = match Command::new("sleep").arg("300").spawn() {
            Ok(child) => child,
            Err(e) => panic!("the member spawns: {e}"),
        };
        let pid = member_process.id();
        let Some((starttime, group)) = tree::identity(pid) else {
            let _ = member_process.kill();
            let _ = member_process.wait();
            panic!("the member has an identity");
        };
        let member = tree::Member {
            pid,
            starttime,
            pgid: group,
            pidfd: None,
        };
        let members = std::slice::from_ref(&member);
        // The readings are taken while the member is alive, and the member
        // is ended before any assertion answers: a failing assertion - the
        // plant - still leaves no child behind.
        let carries_the_group = member.still_in(group);
        // Reaped: no group signal at all, even while the member still pins
        // the group id.
        let after_the_reap = group_is_ours(true, members, group);
        // Unreaped: the zombie or live leader pins the group id, and the
        // group signal is the engine's - with a member in the group or
        // without one.
        let before_the_reap = group_is_ours(false, members, group);
        let before_the_reap_no_member = group_is_ours(false, &[], group);
        assert!(member_process.kill().is_ok(), "the member is killed");
        assert!(member_process.wait().is_ok(), "the member is reaped");
        assert!(carries_the_group, "the member still carries its group");
        assert!(
            !after_the_reap,
            "a reaped leader signals no group: the pgid may be a stranger's \
             by the time the signal lands (review R3-REM)"
        );
        assert!(
            before_the_reap,
            "the unreaped leader pins its group, so the group signal goes"
        );
        assert!(
            before_the_reap_no_member,
            "the unreaped leader pins the group even with no member recorded"
        );
    }
}
