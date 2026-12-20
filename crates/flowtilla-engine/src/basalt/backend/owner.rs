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
//!
//! The ends themselves (rungs, reap tick, death notes) live in [`ending`]
//! and the log lines a failed start owes in [`startfail`] - split out in
//! fix run la4-fa3 when this file grew past 400 lines.

pub(crate) mod ending;
pub(crate) mod owner_stdin;
pub(crate) mod startfail;

use std::path::PathBuf;
use std::process::ChildStdout;
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::Duration;

use tokio::sync::oneshot;
use tokio::sync::watch;

use crate::backend::Generation;
use crate::process::spawn::{spawn, SpawnRequest, Supervised};
use crate::process::stop::{StopBounds, StopOutcome};
use crate::process::tree::read_tree;

use super::state::RunState;

use ending::{answer_end, end_child, reap_tick, Ending, Rung};
use owner_stdin::WriteSide;

/// How often the owner thread ticks: [`std::sync::mpsc::Receiver::recv_timeout`]
/// doubles as the reap poll (a `try_wait`, free while the child runs), so a
/// process that died on its own is reported within this interval.
const REAP_POLL: Duration = Duration::from_millis(100);

/// The bound of the wait for the owner thread to report its fork/exec. The
/// thread runs `spawn` and one `/proc` scan itself and waits on no other
/// process; on the bound no pid is known, and no child is orphaned: the
/// owner holds the [`crate::process::spawn::Supervised`] from the moment of
/// the fork and stops the child when this backend's command sender goes away.
pub(crate) const SPAWN_REPLY: Duration = Duration::from_secs(30);

/// The owner thread's spawn answer: the pid, its tree and the piped
/// stdout, or the words of the failure.
pub(crate) type SpawnReply = Result<
    (
        u32,
        Vec<u32>,
        ChildStdout,
        Option<std::sync::Arc<super::wire_tap::WireTap>>,
    ),
    String,
>;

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
    /// `_pump`'s `log_unparsed` (P520-521, the write half of P141-151): an
    /// engine stdout line the reader does not parse, appended to the child's
    /// log as it came. The pump thread holds no log path; this thread is the
    /// log's other writer, so it takes the line.
    LogUnparsed {
        /// The framed-off line text, written with a trailing newline.
        line: String,
    },
    /// `_pump`'s finally (P575-578): the trailing `ERR` line's text,
    /// Python's `self.last_err` - why the engine exited when no request
    /// read it. The owner thread hands it to every death note it writes
    /// (P657-658: "{status} after it reported: ..."). A new process is a
    /// new owner thread, so a new start clears it (Python's
    /// `self.last_err = None`, P329).
    LastErr {
        /// The `ERR` line's text after its `ERR` header, trimmed.
        text: String,
    },
}

/// The one owner of a child process: the sole holder of its
/// [`crate::process::spawn::Supervised`] handle, one of the writers of the
/// [`RunState`] (publishes `Forked` right after the fork and `Exited` when
/// the child is gone), and the only thread that may signal it - its stdin
/// writes run on the writer thread the fork starts, so they can never park
/// the commands served here.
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
    /// The wire-tap directory for this process, `None` when untapped.
    pub wire_tap_dir: Option<PathBuf>,
    /// The model alias for the wire-tap file name.
    pub wire_tap_alias: String,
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
    /// The wire profile of this child: cleared when the child ends, so
    /// `engine_view` never shows a dead engine's profile.
    pub wire_profile: watch::Sender<Option<crate::basalt::wire_profile::WireProfile>>,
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
            wire_profile,
            wire_tap_dir,
            wire_tap_alias,
        } = self;
        let Some((mut child, side, pid, wire_tap)) = start_child(
            &request,
            reply,
            &run,
            generation,
            writer_name,
            wire_tap_dir.as_deref(),
            &wire_tap_alias,
        ) else {
            return;
        };
        let ending = Ending {
            pid,
            generation,
            log_path: &log_path,
            run: &run,
            bounds: &stop_bounds,
            wire_profile: &wire_profile,
            wire_tap,
        };
        // The reader's trailing `ERR` (`last_err`, P577-578): this thread's
        // own slot, fed by the pump's `LastErr` command over the same FIFO
        // that carries the stops, so a note composed here reads the reason
        // the pump had already seen. A fresh process starts without one
        // (Python's `self.last_err = None`, P329).
        let mut last_err: Option<String> = None;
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
                    let outcome = end_child(&mut child, &ending, rung, &side, &silent, note, last_err.as_deref());
                    if answer_end(answer, &outcome) {
                        return;
                    }
                }
                Ok(Command::StopTermKill {
                    reply: answer,
                    silent: note,
                }) => {
                    let outcome = end_child(
                        &mut child,
                        &ending,
                        Rung::TermKill,
                        &side,
                        &silent,
                        note,
                        last_err.as_deref(),
                    );
                    if answer_end(answer, &outcome) {
                        return;
                    }
                }
                Ok(Command::WriteLine { bytes, reply: answer }) => side.forward(bytes, answer),
                // EU2 fix 2: the line goes to the engine log as it came;
                // counting it is the pump's, once per post-READY line.
                Ok(Command::LogUnparsed { line }) => startfail::append_unparsed(&log_path, &line),
                Ok(Command::LastErr { text }) => last_err = Some(text),
                Err(RecvTimeoutError::Timeout) => {
                    if let Some(exit) = reap_tick(&mut child, &log_path, &silent, last_err.as_deref(), pid, generation)
                    {
                        run.send(RunState::Exited {
                            exit,
                            by_request: false,
                        })
                        .ok();
                        // The child is gone: its wire profile is no longer live.
                        wire_profile.send(None).ok();
                        return;
                    }
                }
                Err(RecvTimeoutError::Disconnected) => {
                    // The backend is gone: leave nothing running behind it.
                    // A `std` thread is immune to the runtime's shutdown -
                    // this is the path that makes the drop clean.
                    let _ = end_child(
                        &mut child,
                        &ending,
                        Rung::Full,
                        &side,
                        &silent,
                        None,
                        last_err.as_deref(),
                    );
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

/// The fork half of [`Owner::run`]: the child, its writer thread, the
/// `Forked` publish and the spawn answer. `None` means this thread is
/// done: the failure states went to `run` and the failure answers to
/// `reply` here, exactly like the branches they come from.
fn start_child(
    request: &SpawnRequest,
    reply: oneshot::Sender<SpawnReply>,
    run: &watch::Sender<RunState>,
    generation: Generation,
    writer_name: String,
    wire_tap_dir: Option<&std::path::Path>,
    wire_tap_alias: &str,
) -> Option<(
    Supervised,
    WriteSide,
    u32,
    Option<std::sync::Arc<super::wire_tap::WireTap>>,
)> {
    let mut child = match spawn(request) {
        Ok(child) => child,
        Err(e) => {
            // No process ever existed: the state goes Down, and the
            // error is the start's `Start`.
            run.send(RunState::Down).ok();
            let _ = reply.send(Err(format!("the engine did not start: {e}")));
            return None;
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
        return None;
    };
    // The writer thread (H2): it carries every `WriteLine` over its own
    // handle to the engine's stdin, so the Python's caller-thread writes
    // (P2208) can never park the thread that runs the ladder, the bare
    // kill and the reap tick here.
    let wire_tap = super::wire_tap::WireTap::open(wire_tap_dir, wire_tap_alias, generation.0);
    let side = WriteSide::start(&mut child, writer_name, wire_tap.clone());
    // The tree: the engine plus the children it forked, so the report
    // covers them and the ladder signals the whole group.
    let pids = read_tree(pid).unwrap_or_else(|_| vec![pid]);
    // The owner is the writer of this process's `Forked` - published
    // before the answer below, so a child that died at once is already
    // `Exited` by the time `start` resumes, and can never be covered
    // back over. The fork-to-READY window is a load from here on:
    // `health_of` reads `Forked` as `Loading`, the pid is known (kill,
    // `held_mib`), and only start's after-READY step promotes to
    // `Running`. Python: `ended` stays True until READY (basalt @
    // 0db0a4faa serve/engine/process.py 311, 336, 440).
    run.send(RunState::Forked {
        pid,
        pids: pids.clone(),
        generation,
    })
    .ok();
    let _ = reply.send(Ok((pid, pids, stdout, wire_tap.clone())));
    Some((child, side, pid, wire_tap))
}
