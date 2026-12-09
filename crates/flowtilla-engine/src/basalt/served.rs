//! The production Basalt backend: a [`BasaltBackend`] that attaches its session task on every
//! successful start.
//!
//! Until now only the tests did this by hand (`tests/basalt_la4_solo.rs` 156-180,
//! `tests/basalt_la4_wake.rs` 133-156): `start`, then `inbox.try_recv()` for the process's
//! [`Lines`], then [`BasaltBackend::spawn_session`]. [`ServedBasalt`] does the same on every
//! successful start, so a production `generate` reaches a live session task instead of answering
//! `NOT_SENT`.
//!
//! Python: `ProcessEngine.restart` builds ONE queue set per process
//! (`basalt @ 0db0a4faa, serve/engine/process.py` P441-457) and the service's `generate` always
//! reads the queues of the live process; there is no caller that starts an engine without wiring
//! its queues.

use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use crate::backend::{
    Backend, Exit, Generation, Health, LaunchSpec, Metrics, ParkCheck, ParkOutcome, Ready, SlotRow, SpawnReport,
};
use crate::capabilities::Capabilities;
use crate::generate::{GenRequest, GenStream, Lease};
use crate::outcome::{EngineError, EngineResult};

use super::backend::life::BasaltBackend;
use super::backend::lines::{Lines, LinesInbox};
use super::backend::session_task::SinkMaker;

/// A [`BasaltBackend`] that attaches its session task on every successful start.
///
/// [`Backend::start`] is the only method with behaviour of its own: after the wrapped start
/// answers `Ok`, the [`Lines`] of ITS OWN generation go to [`BasaltBackend::spawn_session`] once
/// (`spawn_session` itself drops a `Lines` of another generation and answers `None`,
/// `session_wiring.rs` 96-140 - one queue set, one process,
/// `basalt @ 0db0a4faa, serve/engine/process.py` P441-457), and the attach never awaits - see
/// [`ServedBasalt::start_attached`]. Every other method delegates to the wrapped backend
/// unchanged.
pub struct ServedBasalt {
    /// The engine behind the wiring (tests and the wiring read its state through [`Self::backend`]).
    backend: BasaltBackend,
    /// The thread-kept [`LinesInbox`] (see [`InboxKeeper`] for why the inbox cannot be a field).
    keeper: InboxKeeper,
    /// The replica whose leases the attached session serves (the `replica` of the LA4 wiring).
    replica: u64,
    /// The sink maker handed to every attached session (integrator decision 4: one sink per request).
    sinks: SinkMaker,
}

impl ServedBasalt {
    /// Wrap a backend and the [`LinesInbox`] its `BasaltBackend::new` answered beside it: from now
    /// on every successful start attaches the started process's [`Lines`] to a session task on
    /// `replica` with `sinks`.
    #[must_use]
    pub fn new(backend: BasaltBackend, inbox: LinesInbox, replica: u64, sinks: SinkMaker) -> Self {
        Self {
            backend,
            keeper: InboxKeeper::new(inbox),
            replica,
            sinks,
        }
    }

    /// The wrapped backend (tests and the wiring read its state through it).
    #[must_use]
    pub fn backend(&self) -> &BasaltBackend {
        &self.backend
    }

    /// The body of [`Backend::start`]: the wrapped start, then the attach - the [`Lines`] of THIS
    /// generation the keeper hands over go to [`BasaltBackend::spawn_session`], once
    /// (`spawn_session` itself drops a `Lines` of another generation and answers `None`,
    /// `session_wiring.rs` 96-140 - one queue set, one process,
    /// `basalt @ 0db0a4faa, serve/engine/process.py` P441-457). When the keeper DID answer with
    /// this generation's `Lines`, the answer is `Ok(ready)` in every case, also when none
    /// attached - the process can die between READY and here (the `Exited` the owner published
    /// makes `spawn_session` answer `None`) - and then the backend's own [`Backend::exited`] and
    /// [`Backend::health`] report the death; refusing the start the second time would hide the
    /// exit the router is already armed for. A keeper whose thread never spawned answers
    /// `Err(EngineError::Start(..))` FIRST, before the wrapped start: with no inbox thread every
    /// later start would answer `Ok(ready)` with no session, the engine would look Ready and every
    /// generate would answer `NOT_SENT` - so no engine is forked.
    ///
    /// NO `.await` after the inner start: `BasaltBackend::start` disarms its stop guard as its last
    /// act (`start.rs` 365-381, its M1 rule), so a `start` future dropped after that point leaves a
    /// `Running` engine nobody will stop - and an attach that could be cancelled there (a timeout,
    /// a `select!`) would leave that engine with no session forever: every generate `NOT_SENT`,
    /// every later start refused "already running" (`start.rs` 78). Hence [`InboxKeeper::take`] is
    /// a plain blocking call under [`TAKE_WAIT`], never a future.
    ///
    /// On a timeout of that wait (or a dead keeper thread) AFTER the inner start answered `Ok`,
    /// the engine is `Running` with nobody to attach it - LE2 r4 item 1: this must STOP it, the
    /// only `.await` this method runs after the inner start and only on that failure path:
    /// [`Backend::unload`] (the QUIT/TERM/KILL ladder, whose own result is ignored), then
    /// `Err(EngineError::Start(..))`. Leaving it running would be the same wound as a cancelled
    /// attach: every generate `NOT_SENT`, every later start refused "already running".
    async fn start_attached(
        &self,
        spec: &LaunchSpec,
        generation: Generation,
        on_spawn: SpawnReport,
    ) -> EngineResult<Ready> {
        if let Err(e) = &self.keeper.requests {
            return Err(EngineError::Start(format!(
                "the Basalt session wiring could not start its inbox thread: {e}"
            )));
        }
        let ready = self.backend.start(spec, generation, on_spawn).await?;
        match attach_answer(self.keeper.take(generation.0)) {
            AttachAnswer::Attach(lines) => {
                let _attached = self
                    .backend
                    .spawn_session(lines, &ready, self.replica, Arc::clone(&self.sinks));
                Ok(ready)
            }
            AttachAnswer::Stop => {
                let _ = self.backend.unload().await;
                Err(EngineError::Start(format!(
                    "the Basalt session wiring did not answer within {} s; the engine was stopped",
                    TAKE_WAIT.as_secs()
                )))
            }
        }
    }
}

impl Backend for ServedBasalt {
    /// The only method with behaviour of its own: see [`ServedBasalt::start_attached`].
    fn start(
        &self,
        spec: &LaunchSpec,
        generation: Generation,
        on_spawn: SpawnReport,
    ) -> impl Future<Output = EngineResult<Ready>> + Send {
        self.start_attached(spec, generation, on_spawn)
    }

    /// Delegates to [`BasaltBackend`]'s `unload` (the trait method): QUIT, TERM, KILL.
    fn unload(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.backend.unload()
    }

    /// Delegates to [`BasaltBackend`]'s `park` (the trait method): the sleep family's park half.
    fn park(&self, fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        self.backend.park(fits)
    }

    /// Delegates to [`BasaltBackend`]'s `wake` (the trait method): the parked engine's wake.
    fn wake(&self, free_mib: &[(u32, u64)]) -> impl Future<Output = EngineResult<()>> + Send {
        self.backend.wake(free_mib)
    }

    /// Delegates to [`BasaltBackend`]'s `evict` (the trait method): Python's `discard`.
    fn evict(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.backend.evict()
    }

    /// Delegates to [`BasaltBackend`]'s `sleep` (the trait method): idle or external sleep.
    fn sleep(&self, fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        self.backend.sleep(fits)
    }

    /// Delegates to [`BasaltBackend`]'s `wake_from_sleep` (the trait method): the slept engine's
    /// wake; the session task the start attached serves the woken engine.
    fn wake_from_sleep(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.backend.wake_from_sleep()
    }

    /// Delegates to [`BasaltBackend`]'s `vram` (the trait method): the `VRAM <mib>` word.
    fn vram(&self, reserve_mib: u64) -> impl Future<Output = EngineResult<()>> + Send {
        self.backend.vram(reserve_mib)
    }

    /// Delegates to [`BasaltBackend`]'s `health` (the trait method): the `RunState` read.
    fn health(&self) -> impl Future<Output = EngineResult<Health>> + Send {
        self.backend.health()
    }

    /// Delegates to [`BasaltBackend`]'s `slots` (the trait method): the session task's board read.
    fn slots(&self) -> impl Future<Output = EngineResult<Vec<SlotRow>>> + Send {
        self.backend.slots()
    }

    /// Delegates, as a default body would, but to [`BasaltBackend`]'s implementation wherever it
    /// has one; `metrics` is the trait's `Unsupported` default. Delegating here is what keeps a
    /// future override visible: a default body in [`ServedBasalt`] would hide it.
    fn metrics(&self) -> impl Future<Output = EngineResult<Metrics>> + Send {
        self.backend.metrics()
    }

    /// Delegates to the backend's `tokenize` (the trait's `Unsupported` default today).
    fn tokenize(&self, text: &str) -> impl Future<Output = EngineResult<Vec<u32>>> + Send {
        self.backend.tokenize(text)
    }

    /// Delegates to the backend's `detokenize` (the trait's `Unsupported` default today).
    fn detokenize(&self, tokens: &[u32]) -> impl Future<Output = EngineResult<String>> + Send {
        self.backend.detokenize(tokens)
    }

    /// Delegates to the backend's `answer_now` (the trait's `Unsupported` default today).
    fn answer_now(&self, lease: Lease) -> impl Future<Output = EngineResult<()>> + Send {
        self.backend.answer_now(lease)
    }

    /// Delegates to the backend's `wrap_up` (the trait's `Unsupported` default today).
    fn wrap_up(&self, lease: Lease) -> impl Future<Output = EngineResult<()>> + Send {
        self.backend.wrap_up(lease)
    }

    /// Delegates to [`BasaltBackend`]'s `exited` (the trait method): the next exit, reported once.
    fn exited(&self) -> impl Future<Output = Exit> + Send {
        self.backend.exited()
    }

    /// Delegates to [`BasaltBackend`]'s `generate` (the trait method): the attached session task
    /// is what makes it answer something other than the `NOT_SENT` the `Exited`/no-session states
    /// give.
    fn generate(&self, lease: Lease, request: GenRequest) -> impl Future<Output = EngineResult<GenStream>> + Send {
        self.backend.generate(lease, request)
    }

    /// Delegates to [`BasaltBackend`]'s `capabilities` (the trait method).
    fn capabilities(&self) -> Capabilities {
        self.backend.capabilities()
    }

    /// Delegates to [`BasaltBackend`]'s `death_note` (the trait method).
    fn death_note(&self) -> Option<String> {
        self.backend.death_note()
    }

    /// Delegates to [`BasaltBackend`]'s `weights_bytes` (the trait method).
    fn weights_bytes(&self) -> Option<u64> {
        self.backend.weights_bytes()
    }

    /// Delegates to [`BasaltBackend`]'s `launch_fingerprint` (the trait method).
    fn launch_fingerprint(&self) -> String {
        self.backend.launch_fingerprint()
    }
}

/// The bound of [`InboxKeeper::take`]'s wait - the bound of the keeper round trip (LE2 r3 finding
/// 1): the keeper thread does no I/O - only `try_recv` on an in-memory channel and a `Vec` - so its
/// answer comes in microseconds, and the bound only guards a keeper thread that died. On a timeout
/// (or a dead keeper thread) after the inner start answered `Ok`, the engine is `Running` with
/// nobody to attach it, so [`ServedBasalt::start_attached`] stops it (`unload`) and answers
/// `Err(EngineError::Start(..))` (LE2 r4 item 1).
const TAKE_WAIT: Duration = Duration::from_secs(5);

/// What the keeper round trip of [`ServedBasalt::start_attached`] decided from the answer:
/// `Some` `Lines` attach (even if the process then dies and `spawn_session` answers `None`, which
/// [`Backend::exited`] reports); `None` - a wait over [`TAKE_WAIT`], a dead keeper thread, a closed
/// channel - means the just-started engine has nobody to attach, so it must be stopped and the
/// start refused (LE2 r4 item 1).
enum AttachAnswer {
    Attach(Lines),
    Stop,
}

fn attach_answer(lines: Option<Lines>) -> AttachAnswer {
    match lines {
        Some(lines) => AttachAnswer::Attach(lines),
        None => AttachAnswer::Stop,
    }
}

/// The [`InboxKeeper`] thread's selection out of what it holds: answer the [`Lines`] of exactly
/// `generation`, drop every held set OLDER than the ask (its start is over - it will never ask
/// again, and attaching it to a live engine would hand that engine dead queues, `session_wiring.rs`
/// 96-140) and keep every NEWER one (a newer start has not reached its own take yet).
///
/// Why this is not `spawn_session`'s own generation check: `spawn_session` drops what is not the
/// live generation, so on its own it cannot tell an over start's `Lines` from a newer start's ones
/// the older `start_attached` must not steal (LE2 r3 finding 2).
fn pick(held: &mut Vec<Lines>, generation: u64) -> Option<Lines> {
    held.retain(|lines| lines.generation >= generation);
    let at = held.iter().position(|lines| lines.generation == generation)?;
    Some(held.remove(at))
}

/// One request to the [`InboxKeeper`] thread: the asking start's generation and the answer channel
/// its [`Lines`] go back on (`None` when nothing of that generation is held).
type Ask = (u64, std::sync::mpsc::Sender<Option<Lines>>);

/// The [`LinesInbox`] kept off `ServedBasalt`'s fields, in a thread of its own.
///
/// Why: [`Backend`] is `Send + Sync` (`backend.rs` 435), but [`LinesInbox`] wraps a
/// `std::sync::mpsc::Receiver` (`lines.rs` 216), which is NOT `Sync`, and the workspace bans every
/// `Mutex`/`RwLock` (`clippy.toml`). `std::sync::mpsc::Sender` IS `Sync`, so `ServedBasalt` holds
/// only the request `Sender` and one named thread owns the inbox; dropping the `ServedBasalt`
/// drops its sender, the request channel closes and the thread ends.
struct InboxKeeper {
    /// The way in to the inbox thread; `Err` only when the thread could not spawn, and it carries
    /// the spawn error text - [`ServedBasalt::start_attached`] refuses the start on it, and every
    /// [`InboxKeeper::take`] answers `None` (a closed request channel).
    requests: Result<std::sync::mpsc::Sender<Ask>, String>,
}

impl InboxKeeper {
    /// Hand the inbox to a thread named `basalt-inbox` and keep the request sender. The loop: keep
    /// a `held` list; for each request drain `inbox.try_recv()` into it and answer it with
    /// [`pick`], which drops the over starts' sets and keeps the newer ones for their own start;
    /// the thread ends when the request channel closes.
    fn new(inbox: LinesInbox) -> Self {
        let (requests, waiting) = std::sync::mpsc::channel::<Ask>();
        let spawned = std::thread::Builder::new()
            .name("basalt-inbox".to_owned())
            .spawn(move || {
                let mut held: Vec<Lines> = Vec::new();
                for (generation, answer) in waiting {
                    while let Ok(lines) = inbox.try_recv() {
                        held.push(lines);
                    }
                    let _ = answer.send(pick(&mut held, generation));
                }
            });
        match spawned {
            Ok(_) => Self { requests: Ok(requests) },
            Err(e) => Self {
                requests: Err(e.to_string()),
            },
        }
    }

    /// Ask the inbox thread for the [`Lines`] of `generation` and WAIT for the answer on a plain
    /// blocking channel: the wait is not an `.await`, so the caller cannot be cancelled inside the
    /// round trip (LE2 r3 finding 1, [`ServedBasalt::start_attached`]). `None` when no set of that
    /// generation is held - the start that has not reached its hand-off yet, a closed request
    /// channel, a dropped answer (the thread died with the inbox) and a wait over [`TAKE_WAIT`]
    /// (a dead keeper thread) all answer `None`.
    fn take(&self, generation: u64) -> Option<Lines> {
        let Ok(requests) = &self.requests else {
            return None;
        };
        let (answer, waiting) = std::sync::mpsc::channel();
        if requests.send((generation, answer)).is_err() {
            return None;
        }
        waiting.recv_timeout(TAKE_WAIT).ok().flatten()
    }
}

#[cfg(test)]
mod tests;
