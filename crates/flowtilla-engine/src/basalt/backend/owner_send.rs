//! The send half of the owner thread's door (R6 split of [`owner`], the
//! 400-line rule): every way the async world asks the owner to write the
//! engine's stdin or end its child, each bounded, and the silent-note
//! variants of the end. The writes themselves run on the owner's writer
//! thread ([`WriteSide`](super::owner::owner_stdin::WriteSide)), never on
//! the owner thread that runs the stop ladder.
//!
//! Python: the calls that end the engine - `_kill_silent`'s `proc.kill()`
//! with the `silent_note` stored first (P2165-2180), the pump's FATAL branch
//! (`silent_note`, then terminate, P546-554), `close`'s ladder (P2185-2233)
//! and `discard`'s bare `proc.kill()` (P691-702). [`Command::Stop`] carries
//! the note and the bare flag; the owner thread stores the note BEFORE the
//! kill, so the `Exited` it publishes and `death_note` both read it (P629).

use std::sync::mpsc::Sender;
use std::time::Duration;

use tokio::sync::oneshot;

use crate::outcome::EngineError;
use crate::process::stop::{StopBounds, StopOutcome};

use super::owner::Command;

/// Slack added to a stop ladder's own bound when waiting for its answer: the
/// ladder bounds the rungs, the slack covers the owner thread's scheduling,
/// so no wait here is unbounded.
const STOP_SLACK: Duration = Duration::from_secs(5);

/// Send [`Command::Stop`] to the live owner thread and wait for its answer,
/// bounded by the stop ladder plus [`STOP_SLACK`]. `None` when the owner is
/// gone (nothing left to stop, it stops its child on its way out) or never
/// answered.
pub(crate) async fn request_stop(tx: &Sender<Command>, stop_bounds: StopBounds) -> Option<Result<StopOutcome, String>> {
    let (reply, answered) = oneshot::channel();
    // The channel is unbounded, so handing the command over is not a wait at
    // all: only the ladder's answer is awaited, under the ladder's bound.
    if tx
        .send(Command::Stop {
            reply,
            bare: false,
            silent: None,
        })
        .is_err()
    {
        // The owner thread ended: it stopped the child on its way out.
        return None;
    }
    let ladder = stop_bounds.quit.unwrap_or(Duration::ZERO) + stop_bounds.term + stop_bounds.kill;
    // The owner died mid-ladder or never answered: the ladder's own bound
    // was spent (plus the slack), so nothing more is owed to the caller.
    tokio::time::timeout(ladder + STOP_SLACK, answered)
        .await
        .ok()
        .and_then(Result::ok)
}

/// Send one line to the engine's stdin and wait, bounded, for the writer
/// thread's wrote-or-not answer (the owner thread only hands the bytes on,
/// so this is the one wait a wedged engine can make - and it is a bound).
/// `false` when nobody wrote (stdin closed, owner gone, answer lost): like
/// the Python's STATS write, a failure here is not an error, only an answer
/// (process.py:485-491).
pub(crate) async fn request_write(tx: &Sender<Command>, text: &str) -> bool {
    request_write_bytes(tx, text.as_bytes()).await
}

/// [`request_write`] for a command whose body is bytes: the header line with
/// its `\n` and the raw prompt bytes behind it, exactly as
/// [`Command::to_parts`](crate::basalt::wire::Command::to_parts) renders them
/// (process.py:1877-1878, 2026-2027).
pub(crate) async fn request_write_bytes(tx: &Sender<Command>, bytes: &[u8]) -> bool {
    let (reply, answered) = oneshot::channel();
    if tx
        .send(Command::WriteLine {
            bytes: bytes.to_vec(),
            reply,
        })
        .is_err()
    {
        return false;
    }
    matches!(tokio::time::timeout(STOP_SLACK, answered).await, Ok(Ok(true)))
}

/// The fire-and-forget stop on a control command that cannot be answered:
/// the ladder runs on the owner thread and publishes `Exited`; the sender
/// owes no answer to anyone.
pub(crate) fn stop_now(tx: &Sender<Command>) {
    let (reply, _unread) = oneshot::channel();
    let _ = tx.send(Command::Stop {
        reply,
        bare: false,
        silent: None,
    });
}

/// The fire-and-forget end of a process the server marks silent, through the
/// BARE KILL: store `note`, then `proc.kill()` - no QUIT (the engine that
/// lost step reads no command, and the one the driver froze could never
/// read one), no TERM (it could never run one). Python's `_mark_silent` +
/// `_kill_silent` (P2165-2180) and `discard` (P691-702).
pub(crate) fn kill_silent(tx: &Sender<Command>, note: String) {
    let (reply, _unread) = oneshot::channel();
    let _ = tx.send(Command::Stop {
        reply,
        bare: true,
        silent: Some(note),
    });
}

/// The pump's FATAL branch (process.py P547-555): store the
/// `"unrecoverable verification failure: "` note, then end the engine with
/// TERM, then KILL - no QUIT. Python's `proc.terminate()` (P552) is a BARE
/// SIGTERM: the pump writes nothing to stdin, and its `ended = True` (P550)
/// marks the engine gone at once; the KILL rung is this port's bound on a
/// process that would ignore the TERM.
pub(crate) fn stop_fatal(tx: &Sender<Command>, note: String) {
    let (reply, _unread) = oneshot::channel();
    let _ = tx.send(Command::StopTermKill {
        reply,
        silent: Some(note),
    });
}

/// The bare KILL of a sleeping engine: [`kill_silent`] without a note (the
/// server asked for this end, so it is not a silent death), bounded by the
/// KILL rung plus [`STOP_SLACK`], and `None` when the owner is gone or never
/// answered.
pub(crate) async fn request_kill(tx: &Sender<Command>, kill: Duration) -> Option<Result<StopOutcome, String>> {
    let (reply, answered) = oneshot::channel();
    if tx
        .send(Command::Stop {
            reply,
            bare: true,
            silent: None,
        })
        .is_err()
    {
        return None;
    }
    tokio::time::timeout(kill + STOP_SLACK, answered)
        .await
        .ok()
        .and_then(Result::ok)
}

/// Map the owner thread's stop answer onto the adapter's error vocabulary
/// (F): an unknown outcome (`None`) is a timeout, a ladder that could not
/// run is `Failed` with kind `unload` - not `Start`, which is only for ends
/// that never began - and a child that survived the ladder is
/// [`EngineError::Stuck`].
pub(crate) fn end_outcome_to_result(
    outcome: Option<Result<StopOutcome, String>>,
    stop_after_s: u64,
) -> Result<(), EngineError> {
    use EngineError::{Failed, Stuck, TimedOut};
    match outcome {
        Some(Ok(StopOutcome::Exited { .. } | StopOutcome::Killed { .. })) => Ok(()),
        Some(Ok(StopOutcome::Stuck { pid })) => Err(Stuck { pid }),
        Some(Err(note)) => Err(Failed {
            status: None,
            kind: "unload".to_string(),
            message: note,
        }),
        None => Err(TimedOut {
            op: "unload",
            after_s: stop_after_s,
        }),
    }
}

/// The armed state of (M1): a `start` future that was cancelled after the
/// fork and before the READY handshake ended its child through the owner
/// thread. Fire and forget - the owner stops the child and publishes the
/// `Exited` state; the receiver of the answer is dropped unread.
pub(crate) struct StopOnDrop {
    /// The owner thread's command channel.
    pub tx: Sender<Command>,
    /// Whether dropping still owes a stop.
    pub armed: bool,
}

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        if self.armed {
            stop_now(&self.tx);
        }
    }
}
