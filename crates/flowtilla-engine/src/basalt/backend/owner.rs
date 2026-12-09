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
//!
//! The `WriteLine` bytes do not run on this thread: the owner hands every
//! body to the writer thread of [`owner_stdin`], because an engine that
//! stopped reading parks a big write on the full pipe. Python never lets an
//! end wait behind a write: `close` writes QUIT on the caller's thread and a
//! failed write falls to `terminate()` (`basalt @ 0db0a4faa,
//! serve/engine/process.py` P2208-2213), and `_kill_silent`'s `proc.kill()`
//! (P2178) is a plain call that takes no writer lock. Here the stop ladder,
//! the bare kill and the reap tick run on this thread - with the writes on
//! their own thread they never wait on one.

pub(crate) mod owner_stdin;

use std::path::{Path, PathBuf};
use std::process::ChildStdout;
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::Duration;

use tokio::sync::oneshot;
use tokio::sync::watch;

use crate::backend::{Exit, Generation};
use crate::process::exit::ExitSummary;
use crate::process::spawn::{spawn, SpawnRequest, Supervised};
use crate::process::stop::{kill_bounded, stop, StopBounds, StopOutcome};
use crate::process::tree::read_tree;

use super::facts;
use super::state::RunState;

use owner_stdin::WriteSide;

/// How often the owner thread ticks: [`std::sync::mpsc::Receiver::recv_timeout`]
/// doubles as the reap poll (a `try_wait`, free while the child runs), so a
/// process that died on its own is reported within this interval.
const REAP_POLL: Duration = Duration::from_millis(100);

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
        /// The BARE KILL: no QUIT, no TERM, the last rung only - a process
        /// frozen by the checkpoint driver reads neither one, so only KILL
        /// ends it (Python's `proc.kill()` of `discard`, P691-702, and of
        /// `_kill_silent`, P2177-2179).
        bare: bool,
        /// The silent note to store before the kill (R6): `_mark_silent`'s
        /// `silent_note` (P2165-2173) and the pump's FATAL note (P546-549) -
        /// `Some` makes the end a silent one and its death note this text
        /// (P629-630).
        silent: Option<String>,
    },
    /// The pump's FATAL branch (P547-555): store the note, then TERM, then
    /// KILL. Python's `proc.terminate()` (P552) is a BARE SIGTERM and no
    /// QUIT is ever written for a FATAL line - the engine that wrote one is
    /// already going down, and Python does not ask it (its `ended = True`,
    /// P550, marks it gone at once).
    StopTermKill {
        /// Where the outcome goes: `Err` only when the rungs failed.
        reply: oneshot::Sender<Result<StopOutcome, String>>,
        /// The FATAL note to store before the end (P549).
        silent: Option<String>,
    },
    /// One write to the engine's stdin, carried out by the owner's writer
    /// thread ([`WriteSide`]) - this thread never writes stdin, so a body
    /// the engine will not read parks the writer and never the owner. Raw
    /// bytes because a `GENT`/`PROMPT` body is bytes and carries no trailing
    /// newline of its own (process.py:1877-1878). The answer is whether the
    /// write happened - a closed stdin is not an error (Python's `except
    /// OSError: pass`, process.py:490-491) - and it goes out from the writer
    /// thread, or `false` from here when no writer is left to take it.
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
/// that may signal it - its stdin writes run on the writer thread the fork
/// starts, so they can never park the commands served here.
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
    /// The silent-note slot of this process (R6): a `Stop` carries its note
    /// in, this thread stores it BEFORE the kill, and both death notes -
    /// the reaped one and the stopped one - are it while it holds (P629-630).
    /// A new start clears it (Python's `self.silent_note = None`, P328).
    pub silent: watch::Sender<Option<String>>,
}

impl Owner {
    /// Fork, report, then serve until the child is gone. Every step runs
    /// inline on this thread - `spawn`, `read_tree`, the `try_wait` reap
    /// tick and the stop ladder are all plain syscalls, and it is exactly
    /// this thread that the child's `PR_SET_PDEATHSIG` follows, so it lives
    /// as long as the child must. The stdin writes do not: they run on the
    /// `writer_name` thread, so no write can park the commands served here.
    /// The thread ends only after its child was reaped or stopped.
    pub fn run(self, writer_name: String) {
        let Owner {
            rx,
            reply,
            run,
            request,
            generation,
            stop_bounds,
            log_path,
            silent,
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
            run.send(RunState::Down).ok();
            let _ = reply.send(Err("the engine was spawned without a piped stdout".to_string()));
            return;
        };
        // The writer thread (H2): it carries every `WriteLine` over its own
        // handle to the engine's stdin, so the Python's caller-thread writes
        // (P2208) can never park the thread that runs the ladder, the bare
        // kill and the reap tick here.
        let side = WriteSide::start(&mut child, writer_name);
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
        let ending = Ending {
            pid,
            generation,
            log_path: &log_path,
            run: &run,
        };
        loop {
            // The 100 ms receive timeout doubles as the reap tick: a process
            // that died on its own is noticed within it, and the poll is a
            // `try_wait`, so it costs nothing while the child runs.
            match rx.recv_timeout(REAP_POLL) {
                Ok(Command::Stop {
                    reply: answer,
                    bare,
                    silent: note,
                }) => {
                    let rung = if bare { Rung::Kill } else { Rung::Full };
                    let outcome = end_child(&mut child, &ending, &stop_bounds, rung, &side, &silent, note);
                    if answer_end(answer, &outcome) {
                        return;
                    }
                }
                Ok(Command::StopTermKill {
                    reply: answer,
                    silent: note,
                }) => {
                    let outcome = end_child(&mut child, &ending, &stop_bounds, Rung::TermKill, &side, &silent, note);
                    if answer_end(answer, &outcome) {
                        return;
                    }
                }
                Ok(Command::WriteLine { bytes, reply: answer }) => side.forward(bytes, answer),
                Err(RecvTimeoutError::Timeout) => {
                    if let Some(exit) = reap_tick(&mut child, &log_path, &silent, pid, generation) {
                        run.send(RunState::Exited {
                            exit,
                            by_request: false,
                        })
                        .ok();
                        return;
                    }
                }
                Err(RecvTimeoutError::Disconnected) => {
                    // The backend is gone: leave nothing running behind it.
                    // A `std` thread is immune to the runtime's shutdown -
                    // this is the path that makes the drop clean.
                    let _ = end_child(&mut child, &ending, &stop_bounds, Rung::Full, &side, &silent, None);
                    return;
                }
            }
        }
    }
}

/// The owner thread for one child: its spawn error is a `Start` error, never
/// a panic. The child's stdin gets a writer thread of its own, named after
/// the owner's thread.
pub(crate) fn spawn_owner(name: String, owner: Owner) -> Result<(), String> {
    let writer_name = format!("{name}-stdin");
    std::thread::Builder::new()
        .name(name)
        .spawn(move || owner.run(writer_name))
        .map(|_| ())
        .map_err(|e| format!("the engine's owner thread could not start: {e}"))
}

/// What the owner thread publishes when the child ends: the replica the
/// `Exited` names and the state watch it goes to.
struct Ending<'a> {
    /// The pid the exit reports.
    pid: u32,
    /// The generation this process was started under.
    generation: Generation,
    /// The child's log file, for the death note.
    log_path: &'a Path,
    /// Where lifecycle states go.
    run: &'a watch::Sender<RunState>,
}

/// Which rungs an end runs: the whole close ladder (`Full`), the FATAL
/// branch's TERM then KILL with no QUIT (`TermKill`, P552), or the bare KILL
/// of a process that reads no command (`Kill`, P2178, P697).
#[derive(Clone, Copy)]
enum Rung {
    Full,
    TermKill,
    Kill,
}

/// Send the stop answer and say whether the child is gone - the owner
/// thread's way out.
fn answer_end(answer: oneshot::Sender<Result<StopOutcome, String>>, outcome: &Result<StopOutcome, String>) -> bool {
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
fn end_child(
    child: &mut Supervised,
    ending: &Ending<'_>,
    bounds: &StopBounds,
    rung: Rung,
    side: &WriteSide,
    silent: &watch::Sender<Option<String>>,
    note: Option<String>,
) -> Result<StopOutcome, String> {
    if let Some(note) = note {
        silent.send(Some(note)).ok();
    }
    // The slot read once: the ladder must not hold the watch borrow.
    let slot = silent.borrow().clone();
    if matches!(rung, Rung::Full) {
        side.close();
    }
    stop_owned(child, ending, bounds, rung, side, slot.as_deref())
}

/// The reap tick: the child's own death, noticed within [`REAP_POLL`] of it,
/// answered as the `Exit` to publish - the silent note holds first even here
/// (P629): the kill the slot promises is on its way to a process already
/// gone. `None` while the child still runs.
fn reap_tick(
    child: &mut Supervised,
    log_path: &Path,
    silent: &watch::Sender<Option<String>>,
    pid: u32,
    generation: Generation,
) -> Option<Exit> {
    let slot = silent.borrow().clone();
    let ended = match child.reap() {
        Ok(status) => {
            status.map(|status| facts::death_note_of(log_path, &ExitSummary::of(&status), slot.as_deref(), None))
        }
        Err(e) => Some(format!("the engine could not be waited for: {e}")),
    };
    ended.map(|note| Exit { pid, generation, note })
}

/// End the child on the owner thread with the rungs `rung` names, publish
/// `Exited` (`by_request: true`) when it ended, and answer how it ended. The
/// silent note of the slot (`silent`, stored before this runs, P2172) is the
/// death note while it holds (P629-630); a child that survives its rungs
/// (`Stuck`) keeps its `Running` state.
///
/// With a write still on its way to the engine ([`WriteSide::busy`]) the
/// QUIT rung of the full ladder is skipped: the QUIT could not overtake the
/// body already filling the pipe, and where the Python's `close` would
/// simply block on that write (P2208) this ladder falls to TERM, exactly as
/// it does for a QUIT write that fails (P2212-2213).
fn stop_owned(
    child: &mut Supervised,
    ending: &Ending<'_>,
    bounds: &StopBounds,
    rung: Rung,
    side: &WriteSide,
    silent: Option<&str>,
) -> Result<StopOutcome, String> {
    let outcome = match rung {
        Rung::Kill => kill_bounded(child, bounds.kill),
        Rung::TermKill => stop(child, &StopBounds { quit: None, ..*bounds }),
        Rung::Full => {
            let mut bounds = *bounds;
            if side.busy() {
                bounds.quit = None;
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
        let note = facts::death_note_of(ending.log_path, status, silent, None);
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
    }
    Ok(outcome)
}
