//! The stop ladder: QUIT (optional - Basalt reads it on stdin, the generic
//! HTTP child has none), then TERM to the process GROUP, then KILL to the
//! group, each bounded; the engine's forked workers die with the group.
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
//! a group of its own ([`spawn`](crate::process::spawn)). Signals go through
//! rustix's safe wrappers: the crate forbids unsafe code.

use std::io;
use std::time::Duration;

use rustix::process::{kill_process_group, Pid, Signal};

use crate::process::exit::ExitSummary;
use crate::process::spawn::Supervised;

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
/// group, then KILL to the group, each bounded by [`StopBounds`]; answers
/// how the engine ended - exited, killed, or still running (`EngineStuck`).
///
/// Python: `ProcessEngine.close` (`process.py` L2185-2233). The QUIT rung
/// writes `QUIT\n` to the child's stdin and closes it - "the engine must see
/// EOF before shutdown" (L2203); an engine without a stdin answers the rung
/// skipped and falls to TERM, as the Python's write failure falls to
/// `terminate()` (L2205-2206).
///
/// # Errors
/// A signal to the group is refused for a reason other than "no such
/// process" (the wait that follows answers a process that is already gone),
/// or the child's waitpid fails.
pub fn stop(child: &mut Supervised, bounds: &StopBounds) -> io::Result<StopOutcome> {
    // Already gone: nothing to signal, the status is the answer.
    if let Some(status) = child.reap()? {
        return Ok(StopOutcome::Exited {
            status: ExitSummary::of(&status),
        });
    }
    // QUIT: Basalt reads it on stdin and closes with EOF (process.py
    // L2201-2204); the HTTP child has none and the rung is skipped.
    if let Some(quit_s) = bounds.quit {
        if child.write_quit() {
            if let Some(status) = child.wait_bounded(quit_s)? {
                return Ok(StopOutcome::Exited {
                    status: ExitSummary::of(&status),
                });
            }
        }
    }
    // TERM to the group: the forked workers end with the engine.
    signal_group(child.pid(), Signal::TERM)?;
    if let Some(status) = child.wait_bounded(bounds.term)? {
        return Ok(StopOutcome::Exited {
            status: ExitSummary::of(&status),
        });
    }
    // KILL to the group: the last rung.
    signal_group(child.pid(), Signal::KILL)?;
    if let Some(status) = child.wait_bounded(bounds.kill)? {
        return Ok(StopOutcome::Killed {
            status: ExitSummary::of(&status),
        });
    }
    Ok(StopOutcome::Stuck { pid: child.pid() })
}

/// TERM or KILL to the process group. A group that is already gone
/// (no such process) is not an error: the bounded wait that follows reaps
/// the child and answers its status, as the Python's `except OSError`
/// around the signal steps does (`process.py` L2205, L2214).
fn signal_group(pid: u32, signal: Signal) -> io::Result<()> {
    let Ok(raw) = i32::try_from(pid) else {
        // A pid that does not fit an i32 cannot name a process group here.
        return Ok(());
    };
    let Some(group) = Pid::from_raw(raw) else {
        return Ok(());
    };
    match kill_process_group(group, signal) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.into()),
    }
}
