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
/// answers `Ok`, every [`Lines`] the keeper still holds goes to [`BasaltBackend::spawn_session`]
/// and the loop stops at the first task that attached (`spawn_session` itself drops a `Lines`
/// of another generation and answers `None`, `session_wiring.rs` 96-140 - one queue set, one
/// process, `basalt @ 0db0a4faa, serve/engine/process.py` P441-457). Every other method
/// delegates to the wrapped backend unchanged.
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

    /// The body of [`Backend::start`]: the wrapped start, then the attach - every [`Lines`] the
    /// keeper hands over goes to [`BasaltBackend::spawn_session`] until one attaches
    /// (`spawn_session` itself drops a `Lines` of another generation and answers `None`,
    /// `session_wiring.rs` 96-140 - one queue set, one process,
    /// `basalt @ 0db0a4faa, serve/engine/process.py` P441-457). The answer is `Ok(ready)` in every
    /// case, also when no `Lines` attached - the process can die between READY and here (the
    /// `Exited` the owner published makes `spawn_session` answer `None`) - and then the backend's
    /// own [`Backend::exited`] and [`Backend::health`] report the death; refusing the start the
    /// second time would hide the exit the router is already armed for. A keeper whose thread
    /// never spawned answers `Err(EngineError::Start(..))` FIRST, before the wrapped start: with
    /// no inbox thread every later start would answer `Ok(ready)` with no session, the engine
    /// would look Ready and every generate would answer `NOT_SENT` - so no engine is forked.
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
        for lines in self.keeper.take().await {
            if self
                .backend
                .spawn_session(lines, &ready, self.replica, Arc::clone(&self.sinks))
                .is_some()
            {
                break;
            }
        }
        Ok(ready)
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

/// The answer a request of [`InboxKeeper`] gets: every [`Lines`] drained at that moment, oldest
/// first (the inbox is a FIFO, so the drain order is the birth order).
type Reply = tokio::sync::oneshot::Sender<Vec<Lines>>;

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
    /// [`InboxKeeper::take`] answers the empty `Vec` (a closed request channel).
    requests: Result<std::sync::mpsc::Sender<Reply>, String>,
}

impl InboxKeeper {
    /// Hand the inbox to a thread named `basalt-inbox` and keep the request sender. The loop:
    /// for each request, drain `inbox.try_recv()` until it is not `Ok` and answer every [`Lines`]
    /// it got, oldest first; the thread ends when the request channel closes.
    fn new(inbox: LinesInbox) -> Self {
        let (requests, waiting) = std::sync::mpsc::channel::<Reply>();
        let spawned = std::thread::Builder::new()
            .name("basalt-inbox".to_owned())
            .spawn(move || {
                for reply in waiting {
                    let mut lines = Vec::new();
                    while let Ok(held) = inbox.try_recv() {
                        lines.push(held);
                    }
                    let _ = reply.send(lines);
                }
            });
        match spawned {
            Ok(_) => Self { requests: Ok(requests) },
            Err(e) => Self {
                requests: Err(e.to_string()),
            },
        }
    }

    /// Ask the inbox thread for every [`Lines`] it holds: the drain of a start that has not
    /// reached its hand-off yet answers empty, and so do a closed request channel and a dropped
    /// answer (the thread died with the inbox).
    async fn take(&self) -> Vec<Lines> {
        let Ok(requests) = &self.requests else {
            return Vec::new();
        };
        let (reply, answer) = tokio::sync::oneshot::channel();
        if requests.send(reply).is_err() {
            return Vec::new();
        }
        answer.await.unwrap_or_default()
    }
}
