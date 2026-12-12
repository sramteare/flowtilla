//! The stop ladder: QUIT (optional - Basalt reads it on stdin, the generic
//! HTTP child has none), then TERM to the process GROUP, then KILL to the
//! group and to the members of the pid tree, each bounded; the engine's
//! forked workers die with the engine.
//!
//! Python: `ProcessEngine.close` (`serve/engine/process.py` L2185-2233:
//! QUIT on stdin and EOF on it (L2201-2203), wait `quit_s` (L2204),
//! terminate and wait 20 s (L2206-2207), kill and wait 20 s (L2209-2211),
//! then `EngineStuck("the engine is still releasing GPU/RAM; retry
//! unloading after it exits")` (L2213) - the message of
//! [`EngineError::Stuck`](crate::outcome::EngineError::Stuck)). The bounds
//! are [`bounds::QUIT_S`](crate::bounds::QUIT_S),
//! [`bounds::TERM_S`](crate::bounds::TERM_S) and
//! [`bounds::KILL_S`](crate::bounds::KILL_S), and Basalt's disk conversation
//! cache raises the QUIT rung to
//! [`bounds::QUIT_DISK_S`](crate::bounds::QUIT_DISK_S) (`process.py` L301).
//!
//! The Python signals the child process; this signals the child's whole
//! process group, because `vLLM` and `SGLang` fork VRAM-holding workers that
//! must end with the engine (plan §6 P1), and the spawn puts every child in
//! a group of its own ([`spawn`](crate::process::spawn)). The group alone is
//! not enough, and the ladder does not treat the group leader's death as the
//! engine's (review B1):
//!
//! - the pid tree is read **before the first signal**, because once the
//!   leader is reaped its workers reparent and the ppid link is lost, so a
//!   tree read afterwards misses exactly the workers the ladder exists to
//!   end ([`tree::read_members`]);
//! - the TERM grace belongs to the leader, not to its workers: when the
//!   leader exits, [`Supervised::reap`](crate::process::spawn::Supervised::reap)
//!   ends its process group at once, because a worker outliving its leader is
//!   an orphan holding VRAM (`vLLM`/`SGLang` normally end their workers
//!   before the leader exits, so that `KILL` mostly finds an empty group);
//!   what no group signal reaches - a worker that left the group (`setsid`) -
//!   is reached through the verified snapshot and gets the rest of the rung's
//!   bound, and only when the snapshot is empty does the ladder answer
//!   [`StopOutcome::Exited`] or [`StopOutcome::Killed`] (`Killed` also when
//!   the leader's exit found its group still occupied);
//! - the KILL rung signals the group **and** every tree member, because a
//!   worker that called `setsid` left the group and a group signal cannot
//!   reach it;
//! - a group or pid that is already gone answers ESRCH, which
//!   [`signal`](crate::process::signal) treats as "gone" rather than as an
//!   error (review B5).
//!
//! Review R3, the wrong kill: a pid and a group id are numbers the kernel
//! hands out again, and [`Supervised::reap`] - the liveness poll - reaps the
//! leader early. So the ladder never signals a number taken from a reaped
//! leader: the leader goes through its pidfd, the group only while the group
//! is still the engine's, and every tree member only while the start time
//! recorded in the snapshot still matches. [`crate::process::signal::rung`]
//! is where that is decided, so the ladder and the handle's `Drop` cannot
//! drift apart.
//!
//! Review R7: a member that refuses a signal is recorded and the ladder goes
//! on with the rest - one worker the kernel will not signal is no reason to
//! leave the others holding the cards - and a recorded refusal answers
//! [`StopOutcome::Stuck`], because the ladder could not end what it was asked
//! to end.
//!
//! Signals go through [`signal`](crate::process::signal), rustix's safe
//! wrappers: the crate forbids unsafe code.
//!
//! Two windows this ladder and the registry kill leave open, the engine-tree
//! reaper ([`crate::process::reaper`]) closes: a tree member that left the
//! group after the last tree read - a worker double-forked and reparented to
//! the server - and a kill that lands after the leader was reaped and so is in
//! no snapshot. Plan §6 P1's "the engine's forked workers die with the engine"
//! is a spec for those two windows, not a port: the Python stops only the
//! direct child (`serve/engine/process.py` L2192-2216), so the sweep that ends
//! them has no counterpart there.

use std::io;
use std::process::ExitStatus;
use std::time::{Duration, Instant};

use rustix::process::Signal;

use crate::process::exit::ExitSummary;
use crate::process::{deadline, spawn::Supervised, tree};

/// How long a wait checks the group and the tree between polls: every wait
/// has a bound (plan §7.5), and a poll every 25 ms keeps them without a
/// thread.
const POLL: Duration = Duration::from_millis(25);

/// The bounds of one stop ladder run: how long each rung waits before the
/// next. `quit` is `None` for an engine without a QUIT word - the generic
/// HTTP child has none (plan §6 P1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StopBounds {
    /// The QUIT rung's bound; `None` skips the rung. Basalt's disk
    /// conversation cache raises it to
    /// [`bounds::QUIT_DISK_S`](crate::bounds::QUIT_DISK_S) (`process.py`
    /// L301).
    pub quit: Option<Duration>,
    /// The TERM rung's bound: [`bounds::TERM_S`](crate::bounds::TERM_S).
    pub term: Duration,
    /// The KILL rung's bound: [`bounds::KILL_S`](crate::bounds::KILL_S);
    /// past it the engine is `EngineStuck`.
    pub kill: Duration,
}

impl StopBounds {
    /// The bounds the engine's stop ladder runs with:
    /// [`bounds::QUIT_S`](crate::bounds::QUIT_S) /
    /// [`bounds::TERM_S`](crate::bounds::TERM_S) /
    /// [`bounds::KILL_S`](crate::bounds::KILL_S) - the close ladder of
    /// `process.py` L2185-2233 with its 20 s waits.
    #[must_use]
    pub fn from_bounds() -> Self {
        Self {
            quit: Some(Duration::from_secs(crate::bounds::QUIT_S)),
            term: Duration::from_secs(crate::bounds::TERM_S),
            kill: Duration::from_secs(crate::bounds::KILL_S),
        }
    }
}

/// How a stop ladder ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopOutcome {
    /// The process ended on QUIT or TERM (or had already ended): the status
    /// it left.
    Exited {
        /// The exit status the process left.
        status: ExitSummary,
    },
    /// The process ignored TERM and ended on KILL: the status it left.
    Killed {
        /// The exit status the process left.
        status: ExitSummary,
    },
    /// The process survived QUIT, TERM and KILL: the replica is
    /// [`EngineError::Stuck`](crate::outcome::EngineError::Stuck) - the
    /// Python's `EngineStuck("the engine is still releasing GPU/RAM; retry
    /// unloading after it exits")` (`process.py` L2213). The process is
    /// still the caller's to reap: the handle keeps it, as the Python's
    /// `reap` keeps the child for `death_note` (`process.py` L2176-2183).
    Stuck {
        /// The pid that will not end.
        pid: u32,
    },
}

/// The stop ladder (plan §6 P1): optional QUIT, then TERM to the process
/// group, then KILL to the group and to the pid tree, each bounded by
/// [`StopBounds`]; answers how the engine ended - exited, killed, or still
/// running (`EngineStuck`).
///
/// Python: `ProcessEngine.close` (`process.py` L2185-2233). The QUIT rung
/// writes `QUIT\n` to the child's stdin and closes it - "the engine must see
/// EOF before shutdown" (L2203); an engine without a stdin answers the rung
/// skipped and falls to TERM, as the Python's write failure falls to
/// `terminate()` (L2205-2206).
///
/// The answer describes the leader, the replica the router tracks: `Exited`
/// when it ended on QUIT, TERM or before the ladder started, `Killed` when
/// only KILL ended it - or when the leader's exit found its process group
/// still occupied and [`Supervised::reap`](crate::process::spawn::Supervised::reap)
/// ended the group with it ([`Supervised::group_killed_on_exit`]). A forked
/// worker that outlived the leader is ended by the same ladder and is gone
/// before the ladder answers (review B1); the worker's own status is not the
/// replica's.
///
/// This blocks the calling thread for up to `bounds.quit + bounds.term +
/// bounds.kill`. An async caller runs it through [`stop_async`].
///
/// # Errors
/// The child's waitpid fails. A signal that is refused is not an error: it is
/// recorded, the ladder goes on with the rest, and the refusal answers
/// [`StopOutcome::Stuck`] (review R7).
pub fn stop(child: &mut Supervised, bounds: &StopBounds) -> io::Result<StopOutcome> {
    // The tree BEFORE the first signal (review B1): once the leader is reaped
    // its workers reparent and the ppid link is lost. Each member carries the
    // start time that proves its pid before a signal goes to it (review R3).
    // The read seeds the snapshot; every liveness decision below reads the
    // handle's CURRENT members, not this read's copy (review S1): the exit
    // scan harvests and the polls' tree reads add to the snapshot INSIDE the
    // `reap`/`wait_bounded` calls that follow.
    child.refresh_tree();
    let mut leader = child.reap()?;
    let mut by_kill = false;
    // Review R7: a pid that refuses a signal is recorded, not fatal.
    let mut refused: Vec<u32> = Vec::new();

    // QUIT: Basalt reads it on stdin and closes with EOF (process.py
    // L2201-2204); the HTTP child has none and the rung is skipped.
    if leader.is_none() {
        if let Some(quit_s) = bounds.quit {
            if child.write_quit() {
                leader = child.wait_bounded(quit_s)?;
            }
        }
    }

    // TERM to the group: the TERM grace belongs to the leader. A leader
    // that ended on QUIT no longer leaves its workers a TERM of their own:
    // the reap that found the leader's exit ended the group at once
    // (workers outliving their leader are orphans and hold VRAM). What can
    // still be waiting here is a worker that left the group, reached as a
    // verified snapshot member (review B1).
    if !gone(child, leader.is_some()) {
        refused.extend(child.rung(Signal::TERM));
        let until = deadline(Instant::now(), bounds.term);
        if leader.is_none() {
            leader = child.wait_bounded(bounds.term)?;
        }
        // What may still be waiting is a worker outside the group: a worker
        // stuck in CUDA teardown ignores TERM, and it gets the rest of the
        // rung's bound before the KILL (review B1). Workers inside the group
        // are gone with the leader's exit, and `vLLM`/`SGLang` normally end
        // their workers before the leader exits, so that KILL mostly finds
        // an empty group.
        wait_gone(child, leader.is_some(), until);
    }

    // KILL to the group and to every member that left it: the last rung. The
    // group is signalled only while it is still the engine's, and every
    // member only while the start time recorded in the snapshot still matches
    // (review R3).
    if !gone(child, leader.is_some()) {
        refused.extend(child.rung(Signal::KILL));
        if leader.is_none() {
            by_kill = true;
        }
        let until = deadline(Instant::now(), bounds.kill);
        if leader.is_none() {
            leader = child.wait_bounded(bounds.kill)?;
        }
        wait_gone(child, leader.is_some(), until);
    }

    if !gone(child, leader.is_some()) || !refused.is_empty() {
        return Ok(StopOutcome::Stuck { pid: child.pid() });
    }
    // A leader that ended while the group was being waited for still
    // answers its status.
    if leader.is_none() {
        leader = child.reap()?;
    }
    // The exit `KILL` of `reap` reaching the group is a KILL the leader did
    // not survive either: the ladder answers Killed (decision A).
    Ok(outcome(leader, by_kill || child.group_killed_on_exit()))
}

/// The bare KILL: no QUIT, no TERM, the last rung alone - Python's `discard`
/// (`proc.kill()`, `proc.wait(20)`, `process.py` P691-702), which ends a
/// process the checkpoint driver froze where it sleeps: it reads neither
/// QUIT nor TERM, and a TERM left pending would kill whatever it wakes into.
///
/// The rungs [`stop`] runs before the KILL are simply not run here; the
/// KILL, the bounded wait and the `Stuck` verdict are the same code the last
/// rung uses.
///
/// Deliberate divergence from the Python, the same one [`stop`] documents
/// (plan §6 P1): `_kill_silent` (`proc.kill()`, `proc.wait(timeout=20)`, the
/// `OSError`/`TimeoutExpired` swallowed, P2177-2179) and `discard` (the same
/// kill and wait, then `unload()`, P697-702) KILL the LEADER ALONE and leave
/// its forked workers alive as orphans holding VRAM; `kill_bounded` reads
/// the tree first and lets the KILL rung fall on the whole group and the
/// verified members with it - stronger, and it leaves no orphans. And where
/// the Python swallows a `TimeoutExpired` and unloads a still-running engine
/// anyway, a process that outlives the bound answers `Ok(StopOutcome::Stuck)`,
/// never `Err`.
///
/// # Errors
/// Only the child's failed waitpid, as in [`stop`]: a process that outlives
/// the bound is an answer, not an error (the Python's swallowed
/// `TimeoutExpired`). A refused signal is not an error either and answers
/// [`StopOutcome::Stuck`] the same way.
pub fn kill_bounded(child: &mut Supervised, kill: Duration) -> io::Result<StopOutcome> {
    child.refresh_tree();
    let mut leader = child.reap()?;
    let mut by_kill = false;
    let mut refused: Vec<u32> = Vec::new();
    if !gone(child, leader.is_some()) {
        refused.extend(child.rung(Signal::KILL));
        if leader.is_none() {
            by_kill = true;
        }
        let until = deadline(Instant::now(), kill);
        if leader.is_none() {
            leader = child.wait_bounded(kill)?;
        }
        wait_gone(child, leader.is_some(), until);
    }
    if !gone(child, leader.is_some()) || !refused.is_empty() {
        return Ok(StopOutcome::Stuck { pid: child.pid() });
    }
    if leader.is_none() {
        leader = child.reap()?;
    }
    Ok(outcome(leader, by_kill || child.group_killed_on_exit()))
}

/// The stop ladder for an async caller (review B8).
///
/// One ladder run blocks its thread for up to `bounds.quit + bounds.term +
/// bounds.kill` - 60 s at [`StopBounds::from_bounds`], 340 s with
/// [`bounds::QUIT_DISK_S`](crate::bounds::QUIT_DISK_S) - and `Backend::unload`
/// is a future, so calling [`stop`] from it holds a tokio worker for that
/// long: two replicas unloading at once on a two-worker runtime stall every
/// request and every health probe. This runs the same ladder on a
/// blocking-pool thread and hands the handle back with the answer, which the
/// caller still owes the death note (`process.py` L2176-2183's `reap`).
///
/// The Python's `close` blocks its caller too; this keeps the blocking off
/// the runtime's workers rather than removing it.
///
/// # Errors
/// As [`stop`], or the ladder task could not be run or joined. A ladder that
/// panics drops its handle, and [`Drop`](Supervised::drop) ends the engine
/// rather than leaving it holding the cards.
pub async fn stop_async(mut child: Supervised, bounds: StopBounds) -> io::Result<(Supervised, StopOutcome)> {
    tokio::task::spawn_blocking(move || stop(&mut child, &bounds).map(|outcome| (child, outcome)))
        .await
        .map_err(|e| io::Error::other(format!("the stop ladder could not run: {e}")))?
}

/// How the ladder answered: the leader's status, and whether only KILL ended
/// it.
fn outcome(leader: Option<ExitStatus>, by_kill: bool) -> StopOutcome {
    match leader {
        Some(status) if by_kill => StopOutcome::Killed {
            status: ExitSummary::of(&status),
        },
        Some(status) => StopOutcome::Exited {
            status: ExitSummary::of(&status),
        },
        // Gone, but never polled to a status here: the engine ended and no
        // exit code or signal is known - the death note's "no exit status".
        None => StopOutcome::Exited {
            status: ExitSummary {
                code: None,
                signal: None,
            },
        },
    }
}

/// True when the engine is gone: its leader has been reaped and no member of
/// the snapshot - verified by the start time recorded for it, so a pid the
/// kernel recycled does not count (review R3) - is still running. A zombie
/// member does not count either (review E1): it has already exited and holds
/// nothing, and where no init reaps them, the group `KILL` at the leader's
/// exit leaves the engine's workers exactly as such zombies - counting them
/// would hold the ladder for its whole TERM and KILL bounds and answer
/// `Stuck` for an engine that is gone.
///
/// The members are read from the handle's live list on every check (review
/// S1), never from one copy taken before the first signal: the leader's exit
/// path - the scan that harvests the group's members into the snapshot
/// (review E2-SNAP) - and the tree read inside the polls run within the
/// ladder's own `reap` and `wait_bounded` calls, so the members they add are
/// in the list only from then on. A copy taken once would never see them:
/// `gone` would answer true for a reaped leader whose worker was added while
/// it waited, no rung would run, and `stop` would answer `Exited` with the
/// worker alive.
///
/// The group is not asked here. Its id is the leader's pid, and once the
/// leader is reaped that number may belong to a stranger's group; the
/// members the snapshot holds are the engine's, verified.
fn gone(child: &Supervised, reaped: bool) -> bool {
    reaped && !child.members().iter().any(tree::Member::still_there)
}

/// Waits for [`gone`] up to `until`: the leader's death is not the engine's,
/// so the snapshot's members get the rest of the rung's bound (review B1).
/// The live list is re-read on every poll (review S1): a member added while
/// the wait runs - the exit scan's harvest, a tree read of the leader's
/// still-living descendants - is waited for too.
fn wait_gone(child: &Supervised, reaped: bool, until: Instant) {
    loop {
        if gone(child, reaped) {
            return;
        }
        let now = Instant::now();
        if now >= until {
            return;
        }
        std::thread::sleep(POLL.min(until - now));
    }
}
