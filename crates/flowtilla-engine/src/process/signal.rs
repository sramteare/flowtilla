//! The signals the supervisor sends: QUIT, TERM and KILL to the child's
//! process group, to the child itself through the pidfd pinned to it, and to
//! the members of the pid tree - plus the one place, [`rung`], where a rung's
//! signals are put together and its pure decision, [`targets`].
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
//!   while it has not been reaped; [`open_target`] is the pidfd form for a
//!   caller that still has a question to answer about the number it was given
//! - the process group is signalled only while the leader is unreaped - its
//!   pid, and with it the group id, cannot be recycled then - and every
//!   member of the pid snapshot only while its recorded start time still
//!   matches ([`tree::Member::still_there`]). Once the leader is reaped the
//!   group signal is never sent (review R3-REM): the snapshot's members,
//!   verified and most of them pinned, carry the engine's workers.
//!
//! Plan P1-F1: each rung signals a process at most once. While the group is
//! ours a non-KILL signal goes to the group alone, which carries it to the
//! leader and every worker that shares the group, plus the `setsid` members
//! that left it; once the group is gone the leader's pidfd and the other
//! members carry it instead. KILL keeps its earlier sends: a repeated KILL
//! is harmless and the last rung must reach every recorded member.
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
/// L2205, L2214). A pid [`signal_target`] refuses (`0`, `1`, this process'
/// own pid or process group, or one that does not fit an `i32`) signals
/// nothing and answers `Ok` - `kill(-1)` and `kill(-own_group)` are exactly
/// what must never be sent.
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
/// The signal goes by NUMBER, so the caller must have no identity question
/// left to answer between "is this pid the process I mean?" and this call -
/// the number can be recycled in that window. A caller that does have such a
/// question ([`open_target`] in `flowtilla-server`'s startup kill hook, review
/// M1) opens the pidfd first, checks, and signals through [`to_pidfd`].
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

/// [`open`] for a caller that got its pid from somewhere it does not trust:
/// the pidfd pinned to `pid`, or `Ok(None)` when [`signal_target`] refuses the
/// number - the same refusal [`to_process`] and [`to_group`] make.
///
/// The refusal runs BEFORE the syscall, because `pidfd_open` is not `kill(2)`:
/// the number `0` there names THIS process - the opener, the server itself -
/// and `1` pins init, so both would hand out a descriptor a later
/// [`to_pidfd`] could point at the wrong process. A refused number opens
/// nothing.
///
/// Opening first is what makes a check-then-kill honest. A pidfd holds a
/// reference to the process, and the kernel gives its number back out only
/// when the last reference is gone - so from the moment [`open`] returns, the
/// number names exactly one process: the one the descriptor names, or none at
/// all. A check made after it (a `/proc` walk, a start-time reading) and the
/// [`to_pidfd`] that follows therefore name the process the check named, where
/// the same check followed by a signal by number can have a recycled number
/// handed to a stranger in between (review M1).
///
/// # Errors
/// As [`open`].
pub fn open_target(pid: u32) -> io::Result<Option<OwnedFd>> {
    if as_pid(pid).is_none() {
        return Ok(None);
    }
    open(pid).map(Some)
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

/// One destination of a rung: the group, the leader through its pidfd or its
/// pid, or a snapshot member whose pidfd-or-pid choice and liveness check the
/// send keeps.
#[derive(Debug)]
enum Target<'a> {
    Group(u32),
    Pidfd(u32, &'a OwnedFd),
    Process(u32),
    Member(&'a tree::Member),
}

/// The pure decision behind [`rung`] (plan P1-F1): which targets a rung
/// sends, before any process is read or signalled.
///
/// A non-KILL signal goes to the group alone while the group is ours - the
/// group carries it to the leader and every worker that shares the group -
/// plus the `setsid` members that left it. When the group is not ours (the
/// leader was reaped), the leader's pidfd when there is one and the other
/// members carry the signal instead, and no group signal goes. KILL keeps
/// its earlier targets: the leader (its pidfd, or its pid while unreaped),
/// the group while it is ours, and every snapshot member.
///
/// A member target is still gated by [`tree::Member::still_there`] when
/// [`rung`] sends it; `targets` itself only decides which sends are tried.
/// Snapshot records are coalesced by process identity (`pid`, `starttime`) to
/// the latest recorded group, so a worker that left the group after an
/// earlier snapshot is targeted as a member and not left to the group signal.
#[must_use]
fn targets<'a>(
    pidfd: Option<&'a OwnedFd>,
    pid: u32,
    reaped: bool,
    members: &'a [tree::Member],
    signal: Signal,
) -> Vec<Target<'a>> {
    let group_ours = group_is_ours(reaped, members, pid);
    let mut targets = Vec::new();
    if signal == Signal::KILL {
        match pidfd {
            Some(pidfd) => targets.push(Target::Pidfd(pid, pidfd)),
            None if reaped => {}
            None => targets.push(Target::Process(pid)),
        }
        if group_ours {
            targets.push(Target::Group(pid));
        }
        targets.extend(members.iter().map(Target::Member));
        return targets;
    }
    let latest = latest_members(members);
    if group_ours {
        targets.push(Target::Group(pid));
        for member in latest {
            if member.pid == pid || member.pgid == pid {
                continue;
            }
            targets.push(Target::Member(member));
        }
        return targets;
    }
    if let Some(pidfd) = pidfd {
        targets.push(Target::Pidfd(pid, pidfd));
    }
    for member in latest {
        if member.pid == pid {
            continue;
        }
        targets.push(Target::Member(member));
    }
    targets
}

/// One record per process identity (`pid`, `starttime`), the latest snapshot
/// record winning: a worker whose group changed between snapshots keeps both
/// records (`tree::Member::eq` includes the group), and the newer one was
/// appended later by the snapshot merge.
fn latest_members<'a>(members: &'a [tree::Member]) -> Vec<&'a tree::Member> {
    let mut latest: Vec<&'a tree::Member> = Vec::new();
    for member in members {
        if let Some(existing) = latest
            .iter_mut()
            .find(|seen| seen.pid == member.pid && seen.starttime == member.starttime)
        {
            *existing = member;
        } else {
            latest.push(member);
        }
    }
    latest
}

/// One rung's signal to the engine (review R3, R7).
///
/// [`targets`] chooses the sends (plan P1-F1). For a non-KILL signal each
/// process is signalled at most once: while the group is ours the group
/// alone carries it to the leader and every worker that shares the group,
/// and the `setsid` members are signalled individually; once the leader is
/// reaped the group is no longer ours, so the leader's pidfd (or its pid
/// while unreaped) and the other members carry it instead. KILL keeps its
/// earlier sends: the leader, the group while it is ours, and every snapshot
/// member.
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
    for target in targets(pidfd, pid, reaped, members, signal) {
        let (target_pid, signalled) = match target {
            Target::Group(group) => (group, to_group(group, signal)),
            Target::Pidfd(pid, pidfd) => (pid, to_pidfd(pidfd, signal)),
            Target::Process(target) => (target, to_process(target, signal)),
            Target::Member(member) => {
                if !member.still_there() {
                    continue;
                }
                // The signal goes through the member's pidfd when it has one
                // (review F3): the descriptor names the process and not the
                // number, so a pid the kernel recycled between the liveness
                // reading and this signal cannot take it - a descriptor whose
                // process is gone answers ESRCH, "gone", not a stranger's
                // inbox. A member recorded where the kernel gave no descriptor
                // keeps the by-number path.
                let signalled = match &member.pidfd {
                    Some(pidfd) => to_pidfd(pidfd, signal),
                    None => to_process(member.pid, signal),
                };
                (member.pid, signalled)
            }
        };
        if signalled.is_err() {
            refused.push(target_pid);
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

/// The pid as a signal target, or `None` when signalling it could reach
/// anything other than exactly that one process - answered purely, before
/// any syscall, with the caller's own pid and process group passed in.
///
/// `None` - signal nothing - is the answer for:
///
/// - `0`: `kill(0, sig)` means "every process the caller may signal", and
///   the group form `kill(-0)` is the very same call - the server's own
///   process group;
/// - `1`: init itself, and through [`to_group`]'s `kill(-pgid)` the
///   `kill(-1, SIGKILL)` that signals every process of the user the server
///   runs as - the session that runs the server included;
/// - `own_pid`: a SIGKILL to the server's own pid ends it mid-ladder;
/// - `own_group`: [`to_group`] would turn it into `kill(-own_group)` - a
///   group SIGKILL that includes the server itself;
/// - anything that does not fit a positive `i32`: no rustix `Pid` names it.
///
/// The callers already treat `None` as "nothing to signal, `Ok`". A pid the
/// kernel recycled to a stranger is not this guard's question: [`rung`]
/// answers that through pidfds and the start-time-verified snapshot.
fn signal_target(pid: u32, own_pid: u32, own_group: u32) -> Option<Pid> {
    if pid == 0 || pid == 1 || pid == own_pid || pid == own_group {
        return None;
    }
    i32::try_from(pid).ok().and_then(Pid::from_raw)
}

/// The pid as rustix's `Pid` - the target [`to_group`] and [`to_process`]
/// may signal - or `None` when it must not be signalled at all. This is
/// where [`signal_target`] gets the real own pid and own process group; a
/// `rustix::Pid` is positive, so the only way the conversions fail is a
/// kernel id that fits no `u32`, which then reads `0` - refused anyway.
fn as_pid(pid: u32) -> Option<Pid> {
    signal_target(
        pid,
        u32::try_from(rustix::process::getpid().as_raw_pid()).unwrap_or(0),
        u32::try_from(rustix::process::getpgrp().as_raw_pid()).unwrap_or(0),
    )
}

/// True when `errno` is "no such process": the group or the pid is already
/// gone, which for the ladder is an answer rather than a failure.
fn is_gone(errno: Errno) -> bool {
    errno == Errno::SRCH
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::process::{CommandExt, ExitStatusExt};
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

    /// Review H2: `signal_target` is a PURE guard - it answers before any
    /// syscall - so the refusals are driven with fake own pid / own group
    /// values and no signal can ever leave this test. `0` would signal every
    /// process the caller may signal, `1` turns `to_group` into
    /// `kill(-1, SIGKILL)` on every process of this user, the server's own
    /// pid or group would SIGKILL the signaler itself, and `u32::MAX` cannot
    /// name a positive `i32` pid. A plain child pid passes.
    #[test]
    fn signal_target_refuses_zero_one_our_pid_and_our_group() {
        let own_pid = 4242;
        let own_group = 4243;
        for refused in [0_u32, 1, own_pid, own_group, u32::MAX] {
            assert!(
                signal_target(refused, own_pid, own_group).is_none(),
                "{refused} must signal nothing: 0 is \"every process of the \
                 caller's permission\", 1 is kill(-1) over every process this \
                 user owns, the own pid or own group would signal the server \
                 itself, and u32::MAX names no positive i32 pid"
            );
        }
        assert_eq!(
            signal_target(7, own_pid, own_group),
            Pid::from_raw(7),
            "a plain child pid is a plain target"
        );
    }

    /// Review M1: [`open_target`] answers [`signal_target`]'s refusals BEFORE
    /// the syscall, so `pidfd_open` is never reached for them - `pidfd_open(0)`
    /// would pin THIS process (the opener), not "every process of my
    /// permission", and `1` would pin init. No signal is sent anywhere in this
    /// test: it only reads the answer, and a refused number opens nothing.
    #[test]
    fn open_target_refuses_before_any_syscall() {
        let own_pid = u32::try_from(rustix::process::getpid().as_raw_pid()).unwrap_or(0);
        let own_group = u32::try_from(rustix::process::getpgrp().as_raw_pid()).unwrap_or(0);
        for refused in [0_u32, 1, own_pid, own_group, u32::MAX] {
            assert!(
                matches!(open_target(refused), Ok(None)),
                "{refused} opens no pidfd: 0 would be this very process to \
                 pidfd_open, 1 is init, the own pid and own group are the \
                 server itself, and u32::MAX names no positive i32 pid"
            );
        }
    }

    /// The child of THIS test - `sleep 30` in a process group of its own - is
    /// reached through the new path: [`open_target`] pins it, and the signal
    /// goes to that descriptor. Nothing else on the machine is named here: the
    /// only pid ever handed over is the one this test spawned, and it dies by
    /// signal 9.
    #[test]
    fn a_child_dies_through_the_pidfd_open_target_pins() {
        let mut sleeper = match Command::new("sleep").arg("30").process_group(0).spawn() {
            Ok(child) => child,
            Err(e) => panic!("`sleep 30` spawns: {e}"),
        };
        let pid = sleeper.id();
        let pin = match open_target(pid) {
            Ok(Some(pin)) => pin,
            other => {
                let _ = sleeper.kill();
                let _ = sleeper.wait();
                panic!("the child we just spawned gets a pidfd: {other:?}");
            }
        };
        let signalled = to_pidfd(&pin, Signal::KILL);
        // The kill and the reap happen before any assertion answers, so a
        // failing assertion - the plant - still leaves no child behind.
        let status = match sleeper.wait() {
            Ok(status) => status,
            Err(e) => panic!("the sleeper is waited for: {e}"),
        };
        assert!(signalled.is_ok(), "the pinned child takes the signal");
        assert_eq!(status.signal(), Some(9), "SIGKILL must end it");
    }

    fn tree_member(pid: u32, group: u32) -> tree::Member {
        tree::Member {
            pid,
            pgid: group,
            starttime: 1,
            pidfd: None,
        }
    }

    fn target_pids(sent: &[Target<'_>]) -> Vec<u32> {
        sent.iter()
            .map(|target| match target {
                Target::Group(pid) | Target::Pidfd(pid, _) | Target::Process(pid) => *pid,
                Target::Member(member) => member.pid,
            })
            .collect()
    }

    fn assert_unique_targets(sent: &[Target<'_>]) {
        let mut seen = Vec::new();
        for target in sent {
            let pid = match target {
                Target::Group(pid) | Target::Pidfd(pid, _) | Target::Process(pid) => *pid,
                Target::Member(member) => member.pid,
            };
            assert!(!seen.contains(&pid), "pid {pid} is targeted twice");
            seen.push(pid);
        }
    }

    fn own_pidfd() -> OwnedFd {
        match open(std::process::id()) {
            Ok(pidfd) => pidfd,
            Err(e) => panic!("opening the own pidfd: {e}"),
        }
    }

    /// A stop rung snapshots a member once while it still shares the
    /// leader's group and again after it became a setsid member (pgid change).
    /// Since the snapshot keeps both records for the same pid/starttime, the
    /// latest record's group wins: the group signal only reaches the leader
    /// and the group, so the setsid member must be added once to reach it.
    #[test]
    fn non_kill_targets_use_the_latest_group_for_a_member_that_changed_group() {
        let leader = 4400;
        let worker = 4401;
        let members = [
            tree::Member {
                pid: leader,
                starttime: 1,
                pgid: leader,
                pidfd: None,
            },
            tree::Member {
                pid: worker,
                starttime: 7,
                pgid: leader,
                pidfd: None,
            },
            tree::Member {
                pid: worker,
                starttime: 7,
                pgid: worker,
                pidfd: None,
            },
        ];
        let sent = targets(None, leader, false, &members, Signal::TERM);
        assert_eq!(target_pids(&sent), vec![leader, worker]);
        assert!(matches!(&sent[0], Target::Group(pid) if *pid == leader));
        assert!(
            matches!(&sent[1], Target::Member(member) if member.pid == worker && member.pgid == worker),
            "the current snapshot's setsid record is the one sent"
        );
        assert_eq!(
            sent.iter()
                .filter(|target| matches!(target, Target::Member(member) if member.pid == worker))
                .count(),
            1,
            "the member gets exactly one TERM"
        );
    }

    /// Plan P1-F1: while the group is ours a TERM goes to the group and the
    /// setsid member alone. The leader's pidfd and the member loop do not
    /// repeat it; a plant restoring the triple send fails here.
    #[test]
    fn non_kill_targets_signal_each_pid_once_while_group_is_ours() {
        let pid = 4100;
        let worker = 4101;
        let setsid = 4102;
        let members = [
            tree_member(pid, pid),
            tree_member(worker, pid),
            tree_member(setsid, setsid),
        ];
        let pidfd = own_pidfd();
        let sent = targets(Some(&pidfd), pid, false, &members, Signal::TERM);
        assert_eq!(target_pids(&sent), vec![pid, setsid]);
        assert!(matches!(&sent[0], Target::Group(group) if *group == pid));
        assert!(matches!(&sent[1], Target::Member(member) if member.pid == setsid));
        assert!(sent
            .iter()
            .all(|target| !matches!(target, Target::Pidfd(..) | Target::Process(_))));
        assert_unique_targets(&sent);
    }

    /// Plan P1-F1: once the leader is reaped the group is not ours, so TERM
    /// goes to the leader's pidfd and every other member once - by number
    /// only for members without a pidfd, and not at all for a reaped leader
    /// with no pidfd.
    #[test]
    fn non_kill_targets_signal_each_pid_once_without_ours_group() {
        let pid = 4200;
        let worker = 4201;
        let setsid = 4202;
        let members = [
            tree_member(pid, pid),
            tree_member(worker, pid),
            tree_member(setsid, setsid),
        ];
        let pidfd = own_pidfd();
        let with_pidfd = targets(Some(&pidfd), pid, true, &members, Signal::TERM);
        assert_eq!(target_pids(&with_pidfd), vec![pid, worker, setsid]);
        assert!(matches!(&with_pidfd[0], Target::Pidfd(target, _) if *target == pid));
        assert!(with_pidfd.iter().all(|target| !matches!(target, Target::Group(_))));
        assert_unique_targets(&with_pidfd);
        let without_pidfd = targets(None, pid, true, &members, Signal::TERM);
        assert_eq!(target_pids(&without_pidfd), vec![worker, setsid]);
        assert!(without_pidfd.iter().all(|target| matches!(target, Target::Member(_))));
        assert_unique_targets(&without_pidfd);
    }

    /// Plan P1-F1: KILL keeps the earlier sends - the leader, the group while
    /// it is ours, and every snapshot member - while TERM is deduplicated.
    #[test]
    fn kill_targets_keep_the_earlier_sends() {
        let pid = 4300;
        let worker = 4301;
        let setsid = 4302;
        let members = [
            tree_member(pid, pid),
            tree_member(worker, pid),
            tree_member(setsid, setsid),
        ];
        let pidfd = own_pidfd();
        let kept = targets(Some(&pidfd), pid, false, &members, Signal::KILL);
        assert_eq!(target_pids(&kept), vec![pid, pid, pid, worker, setsid]);
        assert!(matches!(&kept[0], Target::Pidfd(target, _) if *target == pid));
        assert!(matches!(&kept[1], Target::Group(group) if *group == pid));
        assert_eq!(kept.len(), 5);
        let reaped = targets(Some(&pidfd), pid, true, &members, Signal::KILL);
        assert_eq!(target_pids(&reaped), vec![pid, pid, worker, setsid]);
        assert!(matches!(&reaped[0], Target::Pidfd(target, _) if *target == pid));
        assert!(reaped.iter().all(|target| !matches!(target, Target::Group(_))));
    }
}
