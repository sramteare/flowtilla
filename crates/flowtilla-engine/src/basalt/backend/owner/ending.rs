//! The ends one owner thread runs: the rung choice, the child's end, the
//! reap tick, and the `Exited` publish with its death note.
//!
//! Split out of [`owner`](super) in fix run la4-fa3 (the file grew past 400
//! lines); everything here is the same code that ran there before. The
//! death note is [`crate::basalt::backend::facts::death_note_of`]
//! (`basalt @ 0db0a4faa, serve/engine/process.py` P627-672): the silent note
//! first (P629-630), the exit status with the reader's trailing `ERR`
//! (`last_err`, P577-578, P657-658), then the words from the log tail.

use std::path::Path;

use tokio::sync::oneshot;
use tokio::sync::watch;

use crate::backend::{Exit, Generation};
use crate::process::exit::ExitSummary;
use crate::process::reaper::{sweep, Scope};
use crate::process::spawn::Supervised;
use crate::process::stop::{kill_bounded, stop, StopBounds, StopOutcome};

use crate::basalt::backend::facts;
use crate::basalt::backend::state::RunState;

use super::owner_stdin::WriteSide;

/// What the owner thread publishes when the child ends: the replica the
/// `Exited` names and the state watch it goes to, and the one stop ladder
/// this child runs on.
pub(super) struct Ending<'a> {
    /// The pid the exit reports.
    pub pid: u32,
    /// The generation this process was started under.
    pub generation: Generation,
    /// The child's log file, for the death note.
    pub log_path: &'a Path,
    /// Where lifecycle states go.
    pub run: &'a watch::Sender<RunState>,
    /// The stop ladder's bounds this child runs on.
    pub bounds: &'a StopBounds,
    /// The wire profile of this child: cleared when the child ends.
    pub wire_profile: &'a watch::Sender<Option<crate::basalt::wire_profile::WireProfile>>,
    /// The wire tap for this child, `None` when untapped: the full
    /// stop ladder records its `QUIT` here, as `process::stop`
    /// writes it through `Supervised::write_quit`, bypassing the
    /// writer thread and its tap.
    pub wire_tap: Option<std::sync::Arc<super::super::wire_tap::WireTap>>,
}

/// Which rungs an end runs: the whole close ladder (`Full`), the FATAL
/// branch's TERM then KILL with no QUIT (`TermKill`, P552), or the bare KILL
/// of a process that reads no command (`Kill`, P2178, P697).
#[derive(Clone, Copy)]
pub(super) enum Rung {
    Full,
    TermKill,
    Kill,
}

/// Send the stop answer and say whether the child is gone - the owner
/// thread's way out.
pub(super) fn answer_end(
    answer: oneshot::Sender<Result<StopOutcome, String>>,
    outcome: &Result<StopOutcome, String>,
) -> bool {
    let ended = matches!(outcome, Ok(StopOutcome::Exited { .. } | StopOutcome::Killed { .. }));
    let _ = answer.send(match outcome {
        Ok(outcome) => Ok(outcome.clone()),
        Err(note) => Err(note.clone()),
    });
    ended
}

/// The shape every end of this thread shares: store the silent note BEFORE
/// the kill (R6: P2172, P549) so the `Exited` published by the rungs and
/// `death_note` both read it, close the writer's half of the stdin when the
/// QUIT ladder will run (the EOF the engine must see before shutdown,
/// P2203 - neither the bare kill nor the FATAL terminate touches the stdin,
/// as neither of Python's does), and run the rungs.
pub(super) fn end_child(
    child: &mut Supervised,
    ending: &Ending<'_>,
    rung: Rung,
    side: &WriteSide,
    silent: &watch::Sender<Option<String>>,
    note: Option<String>,
    last_err: Option<&str>,
) -> Result<StopOutcome, String> {
    if let Some(note) = note {
        silent.send(Some(note)).ok();
    }
    // The slot read once: the ladder must not hold the watch borrow.
    let slot = silent.borrow().clone();
    if matches!(rung, Rung::Full) {
        side.close();
    }
    stop_owned(child, ending, rung, side, slot.as_deref(), last_err)
}

/// The reap tick: the child's own death, noticed within [`super::REAP_POLL`] of it,
/// answered as the `Exit` to publish - the silent note holds first even here
/// (P629): the kill the slot promises is on its way to a process already
/// gone. `last_err` is the reader's trailing `ERR` (`self.last_err`,
/// P577-578): the exit gets "after it reported: ..." while it holds
/// (P657-658). `None` while the child still runs.
pub(super) fn reap_tick(
    child: &mut Supervised,
    log_path: &Path,
    silent: &watch::Sender<Option<String>>,
    last_err: Option<&str>,
    pid: u32,
    generation: Generation,
) -> Option<Exit> {
    let slot = silent.borrow().clone();
    let ended = match child.reap() {
        Ok(Some(status)) => {
            let note = facts::death_note_of(log_path, &ExitSummary::of(&status), slot.as_deref(), last_err);
            let _ = sweep(&Scope::Engine(child.marker().to_string()));
            Some(note)
        }
        Ok(None) => None,
        Err(e) => Some(format!("the engine could not be waited for: {e}")),
    };
    ended.map(|note| Exit { pid, generation, note })
}

/// End the child on the owner thread with the rungs `rung` names, publish
/// `Exited` (`by_request: true`) when it ended, and answer how it ended. The
/// silent note of the slot (`silent`, stored before this runs, P2172) is the
/// death note while it holds (P629-630), else the reader's trailing `ERR`
/// (`last_err`, P577-578, P657-658); a child that survives its rungs
/// (`Stuck`) keeps its `Running` state.
///
/// With a write still on its way to the engine ([`WriteSide::busy`]) the
/// QUIT rung of the full ladder is skipped: the QUIT could not overtake the
/// body already filling the pipe, and where the Python's `close` would
/// simply block on that write (P2208) this ladder falls to TERM, exactly as
/// it does for a QUIT write that fails (P2212-2213).
pub(super) fn stop_owned(
    child: &mut Supervised,
    ending: &Ending<'_>,
    rung: Rung,
    side: &WriteSide,
    silent: Option<&str>,
    last_err: Option<&str>,
) -> Result<StopOutcome, String> {
    let outcome = match rung {
        Rung::Kill => kill_bounded(child, ending.bounds.kill),
        Rung::TermKill => stop(
            child,
            &StopBounds {
                quit: None,
                ..*ending.bounds
            },
        ),
        Rung::Full => {
            let mut bounds = *ending.bounds;
            if side.busy() {
                bounds.quit = None;
            }
            // The only ladder whose first rung writes QUIT: record it
            // immediately before the ladder runs, and only when the
            // QUIT rung is enabled (not disabled by a busy writer).
            if bounds.quit.is_some() {
                if let Some(tap) = &ending.wire_tap {
                    tap.stdin(b"QUIT\n");
                }
            }
            stop(child, &bounds)
        }
    }
    .map_err(|e| format!("stopping the engine failed: {e}"))?;
    // A child the ladder ended publishes `Exited` (by request); one that
    // survived it (`Stuck`) keeps its `Running` state.
    let status = match &outcome {
        StopOutcome::Exited { status } | StopOutcome::Killed { status } => Some(status),
        StopOutcome::Stuck { .. } => None,
    };
    if let Some(status) = status {
        let note = facts::death_note_of(ending.log_path, status, silent, last_err);
        // The child is gone: its wire profile is no longer live.
        ending.wire_profile.send(None).ok();
        ending
            .run
            .send(RunState::Exited {
                exit: Exit {
                    pid: ending.pid,
                    generation: ending.generation,
                    note,
                },
                by_request: true,
            })
            .ok();
        let _ = sweep(&Scope::Engine(child.marker().to_string()));
    }
    Ok(outcome)
}
