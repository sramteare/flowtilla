//! The one owner of a Basalt engine process: a dedicated, named `std`
//! thread that forked the child, reaps it on a 100 ms tick, takes stop and
//! stdin-write commands, and ends the child on its way out.
//!
//! Ported from `openai_child/backend.rs` (the same `Owner`/`StopOnDrop`
//! shape, plan §6 P1 and LB4): `PR_SET_PDEATHSIG` follows the THREAD that
//! forked, a tokio blocking-pool thread retires after ~10 s idle, so the
//! adapter keeps one named thread per process, exactly the anchor thread the
//! Python keeps (`serve/engine/process.py` spawns from one such thread too).
//!
//! The Basalt difference from the generic child: the engine reads commands
//! on stdin and speaks its protocol on stdout, so the owner runs with
//! `Stdin::Piped` (its `write_quit` and R3's commands go through
//! [`Command::WriteLine`]) and `Stdout::Piped`: the spawn answer carries the
//! stdout pipe to the backend, whose reader thread reads the protocol.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ChildStdout;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::time::Duration;

use tokio::sync::oneshot;
use tokio::sync::watch;

use crate::backend::{Exit, Generation};
use crate::outcome::EngineError;
use crate::process::exit::ExitSummary;
use crate::process::logs::death_note_of;
use crate::process::spawn::{spawn, SpawnRequest, Supervised};
use crate::process::stop::{stop, StopBounds, StopOutcome};
use crate::process::tree::read_tree;

use super::state::RunState;

/// How often the owner thread ticks: [`std::sync::mpsc::Receiver::recv_timeout`]
/// doubles as the reap poll (a `try_wait`, free while the child runs), so a
/// process that died on its own is reported within this interval.
const REAP_POLL: Duration = Duration::from_millis(100);

/// Slack added to a stop ladder's own bound when waiting for its answer: the
/// ladder bounds the rungs, the slack covers the owner thread's scheduling,
/// so no wait here is unbounded.
const STOP_SLACK: Duration = Duration::from_secs(5);

/// The bound of the wait for the owner thread to report its fork/exec. The
/// thread runs `spawn` and one `/proc` scan itself and waits on no other
/// process; on the bound no pid is known, and no child is orphaned: the
/// owner holds the `Supervised` from the moment of the fork and stops the
/// child when this backend's command sender goes away.
pub(crate) const SPAWN_REPLY: Duration = Duration::from_secs(30);

/// The owner thread's spawn answer: the pid, its tree and the piped
/// stdout, or the words of the failure.
pub(crate) type SpawnReply = Result<(u32, Vec<u32>, ChildStdout), String>;

/// The commands the owner thread takes for the child it owns.
pub(crate) enum Command {
    /// End the child through the stop ladder and report how it ended.
    Stop {
        /// Where the outcome goes: `Err` only when the ladder itself failed.
        reply: oneshot::Sender<Result<StopOutcome, String>>,
        /// Skip to the KILL rung: a process frozen by the checkpoint driver
        /// reads neither QUIT nor TERM, so only KILL ends it (Python's
        /// `proc.kill()` of `discard`, process.py P691-702).
        kill_only: bool,
    },
    /// One write to the engine's stdin, the sole writer being this thread
    /// (R1 sends `STATS`; R3's stdin commands follow the same door). Raw
    /// bytes because a `GENT`/`PROMPT` body is bytes and carries no trailing
    /// newline of its own (process.py:1877-1878). The answer is whether the
    /// write happened - a closed stdin is not an error (Python's `except
    /// OSError: pass`, process.py:490-491).
    WriteLine {
        /// The bytes to write, header newline included when there is a header.
        bytes: Vec<u8>,
        /// Where the wrote-or-not answer goes.
        reply: oneshot::Sender<bool>,
    },
}

/// The one owner of a child process: the sole holder of its [`Supervised`]
/// handle, one of the writers of the [`RunState`] (publishes `Running` right
/// after the fork and `Exited` when the child is gone), and the only thread
/// that may signal it or write its stdin.
pub(crate) struct Owner {
    /// The commands for this child; disconnected means the backend is gone.
    pub rx: Receiver<Command>,
    /// Where the spawn answer goes: the pid tree and the stdout pipe, or
    /// the spawn error.
    pub reply: oneshot::Sender<SpawnReply>,
    /// Where lifecycle states go.
    pub run: watch::Sender<RunState>,
    /// What to fork.
    pub request: SpawnRequest,
    /// The generation this process was started under.
    pub generation: Generation,
    /// The stop ladder's bounds this child runs on.
    pub stop_bounds: StopBounds,
    /// The child's log file, for the death note.
    pub log_path: PathBuf,
}

impl Owner {
    /// Fork, report, then serve until the child is gone. Every step runs
    /// inline on this thread - `spawn`, `read_tree`, the `try_wait` reap
    /// tick and the stop ladder are all plain syscalls, and it is exactly
    /// this thread that the child's `PR_SET_PDEATHSIG` follows, so it lives
    /// as long as the child must. The thread ends only after its child was
    /// reaped or stopped.
    pub fn run(self) {
        let Owner {
            rx,
            reply,
            run,
            request,
            generation,
            stop_bounds,
            log_path,
        } = self;
        let mut child = match spawn(&request) {
            Ok(child) => child,
            Err(e) => {
                // No process ever existed: the state goes Down, and the
                // error is the start's `Start`.
                run.send(RunState::Down).ok();
                let _ = reply.send(Err(format!("the engine did not start: {e}")));
                return;
            }
        };
        let pid = child.pid();
        // The piped stdout goes to the reader thread; a spawn built without
        // `Stdout::Piped` would answer `None` here, which is a bug in this
        // backend, not in the child - report it as a start error and let
        // the handle's Drop end the child.
        let Some(stdout) = child.take_stdout() else {
            // A spawn built without `Stdout::Piped` is a bug in this
            // backend, not in the child: report a start error and let the
            // handle's Drop end the child.
            run.send(RunState::Down).ok();
            let _ = reply.send(Err("the engine was spawned without a piped stdout".to_string()));
            return;
        };
        // The tree: the engine plus the children it forked, so the report
        // covers them and the ladder signals the whole group.
        let pids = read_tree(pid).unwrap_or_else(|_| vec![pid]);
        // The owner is the writer of this process's `Running` - published
        // before the answer below, so a child that died at once is already
        // `Exited` by the time `start` resumes, and can never be covered
        // back over.
        run.send(RunState::Running {
            pid,
            pids: pids.clone(),
            generation,
        })
        .ok();
        let _ = reply.send(Ok((pid, pids, stdout)));
        loop {
            // The 100 ms receive timeout doubles as the reap tick: a process
            // that died on its own is noticed within it, and the poll is a
            // `try_wait`, so it costs nothing while the child runs.
            match rx.recv_timeout(REAP_POLL) {
                Ok(Command::Stop {
                    reply: answer,
                    kill_only,
                }) => {
                    // Killed where it sleeps: QUIT and TERM reach a process the
                    // driver froze, so the ladder drops to its last rung.
                    let ladder = if kill_only {
                        StopBounds {
                            quit: None,
                            term: Duration::ZERO,
                            kill: stop_bounds.kill,
                        }
                    } else {
                        stop_bounds
                    };
                    let outcome = stop_owned(&mut child, pid, generation, &ladder, &log_path, &run);
                    let ended = matches!(outcome, Ok(StopOutcome::Exited { .. } | StopOutcome::Killed { .. }));
                    let _ = answer.send(match &outcome {
                        Ok(outcome) => Ok(outcome.clone()),
                        Err(note) => Err(note.clone()),
                    });
                    if ended {
                        return;
                    }
                }
                Ok(Command::WriteLine { bytes, reply: answer }) => {
                    let written = child
                        .stdin_mut()
                        .is_some_and(|stdin| stdin.write_all(&bytes).and_then(|()| stdin.flush()).is_ok());
                    let _ = answer.send(written);
                }
                Err(RecvTimeoutError::Timeout) => {
                    // Ended on its own: the death note is this backend's to
                    // give, and the thread ends with the reap.
                    let ended = match child.reap() {
                        Ok(status) => status.map(|status| death_note_of(&log_path, &ExitSummary::of(&status))),
                        Err(e) => Some(format!("the engine could not be waited for: {e}")),
                    };
                    let Some(note) = ended else {
                        continue;
                    };
                    run.send(RunState::Exited {
                        exit: Exit { pid, generation, note },
                        by_request: false,
                    })
                    .ok();
                    return;
                }
                Err(RecvTimeoutError::Disconnected) => {
                    // The backend is gone: leave nothing running behind it.
                    // A `std` thread is immune to the runtime's shutdown -
                    // this is the path that makes the drop clean.
                    let _ = stop_owned(&mut child, pid, generation, &stop_bounds, &log_path, &run);
                    return;
                }
            }
        }
    }
}

/// The owner thread for one child: its spawn error is a `Start` error, never
/// a panic.
pub(crate) fn spawn_owner(name: String, owner: Owner) -> Result<(), String> {
    std::thread::Builder::new()
        .name(name)
        .spawn(move || owner.run())
        .map(|_| ())
        .map_err(|e| format!("the engine's owner thread could not start: {e}"))
}

/// Run the stop ladder inline on the owner thread, publish `Exited`
/// (`by_request: true`) when the child ended, and answer how it ended. A
/// child that survives the ladder (`Stuck`) keeps its `Running` state.
fn stop_owned(
    child: &mut Supervised,
    pid: u32,
    generation: Generation,
    bounds: &StopBounds,
    log_path: &Path,
    run: &watch::Sender<RunState>,
) -> Result<StopOutcome, String> {
    let outcome = stop(child, bounds).map_err(|e| format!("stopping the engine failed: {e}"))?;
    // A child the ladder ended publishes `Exited` (by request); one that
    // survived it (`Stuck`) keeps its `Running` state.
    let status = match &outcome {
        StopOutcome::Exited { status } | StopOutcome::Killed { status } => Some(status),
        StopOutcome::Stuck { .. } => None,
    };
    if let Some(status) = status {
        let note = death_note_of(log_path, status);
        run.send(RunState::Exited {
            exit: Exit { pid, generation, note },
            by_request: true,
        })
        .ok();
    }
    Ok(outcome)
}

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
            kill_only: false,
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

/// Send one line to the engine's stdin and wait, bounded, for the owner
/// thread's wrote-or-not answer. `false` when nobody wrote (stdin closed,
/// owner gone, answer lost): like the Python's STATS write, a failure here
/// is not an error, only an answer (process.py:485-491).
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

/// The fire-and-forget stop the reader thread sends on a `FATAL` line
/// (`_pump`'s `proc.terminate()` and break, process.py:549-554): the ladder
/// runs on the owner thread and publishes `Exited`; the reader owes no
/// answer to anyone.
pub(crate) fn stop_now(tx: &Sender<Command>) {
    let (reply, _unread) = oneshot::channel();
    let _ = tx.send(Command::Stop {
        reply,
        kill_only: false,
    });
}

/// The same door with only the KILL rung: end a process frozen by the
/// checkpoint driver, which reads neither QUIT nor TERM (Python's
/// `proc.kill()` of `discard`, process.py P691-702). Bounded by the KILL
/// rung plus [`STOP_SLACK`], and `None` when the owner is gone or never
/// answered.
pub(crate) async fn request_kill(tx: &Sender<Command>, kill: Duration) -> Option<Result<StopOutcome, String>> {
    let (reply, answered) = oneshot::channel();
    if tx.send(Command::Stop { reply, kill_only: true }).is_err() {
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
