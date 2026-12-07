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
//!   end ([`tree::read_tree`]);
//! - the leader's exit is not the answer: the group and the tree get the
//!   rest of the rung's bound, and only when both are empty does the ladder
//!   answer [`StopOutcome::Exited`] or [`StopOutcome::Killed`];
//! - the KILL rung signals the group **and** every tree member, because a
//!   worker that called `setsid` left the group and a group signal cannot
//!   reach it;
//! - a group or pid that is already gone answers ESRCH, which
//!   [`signal`] treats as "gone" rather than as an error (review B5).
//!
//! Signals go through [`signal`], rustix's safe wrappers: the crate forbids
//! unsafe code.

use std::io;
use std::process::ExitStatus;
use std::time::{Duration, Instant};

use rustix::process::Signal;

use crate::process::exit::ExitSummary;
use crate::process::{signal, spawn::Supervised, tree};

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
/// only KILL ended it. A forked worker that outlived the leader is ended by
/// the same ladder and is gone before the ladder answers (review B1); the
/// worker's own status is not the replica's.
///
/// This blocks the calling thread for up to `bounds.quit + bounds.term +
/// bounds.kill`. An async caller runs it through [`stop_async`].
///
/// # Errors
/// A signal is refused for a reason other than "no such process" (a group
/// that is already gone is not an error: the wait that follows answers a
/// process that is gone), or the child's waitpid fails.
pub fn stop(child: &mut Supervised, bounds: &StopBounds) -> io::Result<StopOutcome> {
    // The tree BEFORE the first signal (review B1): once the leader is reaped
    // its workers reparent and the ppid link is lost. A tree that cannot be
    // read answers the root alone - the group is still signalled and still
    // checked.
    let group_tree = tree::read_tree(child.pid()).unwrap_or_else(|_| vec![child.pid()]);
    let mut leader = child.reap()?;
    let mut by_kill = false;

    // QUIT: Basalt reads it on stdin and closes with EOF (process.py
    // L2201-2204); the HTTP child has none and the rung is skipped.
    if leader.is_none() {
        if let Some(quit_s) = bounds.quit {
            if child.write_quit() {
                leader = child.wait_bounded(quit_s)?;
            }
        }
    }

    // TERM to the group: the forked workers end with the engine. The rung
    // runs while the engine is not gone, so a leader that ended on QUIT
    // still leaves its workers a TERM of their own (review B1).
    if !gone(child.pid(), &group_tree) {
        signal::to_group(child.pid(), Signal::TERM)?;
        let deadline = Instant::now() + bounds.term;
        if leader.is_none() {
            leader = child.wait_bounded(bounds.term)?;
        }
        // The leader's death is not the engine's: a worker stuck in CUDA
        // teardown ignores TERM, and it gets the rest of the rung's bound
        // before the KILL (review B1).
        wait_gone(child.pid(), &group_tree, deadline);
    }

    // KILL to the group and to every tree member that left it: the last
    // rung. The group is signalled even when its leader is already reaped -
    // the workers are still in it, and a group that is gone answers ESRCH,
    // which is not a failure (review B5).
    if !gone(child.pid(), &group_tree) {
        signal::to_group(child.pid(), Signal::KILL)?;
        for pid in &group_tree {
            signal::to_process(*pid, Signal::KILL)?;
        }
        if leader.is_none() {
            by_kill = true;
        }
        let deadline = Instant::now() + bounds.kill;
        if leader.is_none() {
            leader = child.wait_bounded(bounds.kill)?;
        }
        wait_gone(child.pid(), &group_tree, deadline);
    }

    if !gone(child.pid(), &group_tree) {
        return Ok(StopOutcome::Stuck { pid: child.pid() });
    }
    // A leader that ended while the group was being waited for still
    // answers its status.
    if leader.is_none() {
        leader = child.reap()?;
    }
    Ok(outcome(leader, by_kill))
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

/// True when the engine is gone: its group has no member and no pid of the
/// tree read before the first signal is still there (review B1).
fn gone(pid: u32, group_tree: &[u32]) -> bool {
    !signal::group_alive(pid) && !group_tree.iter().copied().any(signal::process_alive)
}

/// Waits for [`gone`] up to `deadline`: the leader's death is not the
/// engine's, so the group and the tree get the rest of the rung's bound
/// (review B1).
fn wait_gone(pid: u32, group_tree: &[u32], deadline: Instant) {
    loop {
        if gone(pid, group_tree) {
            return;
        }
        let now = Instant::now();
        if now >= deadline {
            return;
        }
        std::thread::sleep(POLL.min(deadline - now));
    }
}
