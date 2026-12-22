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
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use crate::backend::{
    Backend, EngineView, Exit, Generation, Health, LaunchSpec, Metrics, ParkCheck, ParkOutcome, Ready, SlotRow,
    SlotTable, SpawnReport,
};
use crate::capabilities::Capabilities;
use crate::generate::{GenRequest, GenStream, Lease};
use crate::outcome::{EngineError, EngineResult};

use super::backend::life::BasaltBackend;
use super::backend::lines::{Lines, LinesInbox};
use super::backend::session_task::SinkMaker;
use super::backend::state::RunState;
use super::render::RenderModel;

/// A [`BasaltBackend`] that attaches its session task on every successful start.
///
/// [`Backend::start`] is the only method with behaviour of its own: after the wrapped start
/// answers `Ok`, the [`Lines`] of ITS OWN generation go to [`BasaltBackend::spawn_session`] once
/// (`spawn_session` itself drops a `Lines` of another generation and answers `None`,
/// `session_wiring.rs` 96-145 - one queue set, one process,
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
    /// The model's chat render (Python `Service.prepare`'s TEXT path, basalt @ 0db0a4faa
    /// serve/service.py 1487-1504): a `Prompt::Messages` request is rendered in the session before
    /// it goes out. `None` keeps a message list refused (`session_map.rs`).
    render: Option<Arc<RenderModel>>,
    /// How many session tasks this wrapper attached: one per started process, never one per wake.
    attached: AtomicU64,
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
            render: None,
            attached: AtomicU64::new(0),
        }
    }

    /// The same served backend with the model's chat render (see the field).
    #[must_use]
    pub fn with_render(mut self, render: Arc<RenderModel>) -> Self {
        self.render = Some(render);
        self
    }

    /// The wrapped backend (tests and the wiring read its state through it).
    #[must_use]
    pub fn backend(&self) -> &BasaltBackend {
        &self.backend
    }

    /// The known `--list-flags` set the wrapped backend was built with.
    #[must_use]
    pub fn known_flags(&self) -> Option<&std::collections::BTreeSet<String>> {
        self.backend.known_flags()
    }

    /// How many session tasks this wrapper has attached: one per started process. A sleep and its
    /// wake keep the process and its session, so they never add one (review finding 2 observes it).
    #[must_use]
    pub fn attached_sessions(&self) -> u64 {
        self.attached.load(Ordering::SeqCst)
    }

    /// The body of [`Backend::start`]: the wrapped start, then the attach - the [`Lines`] of THIS
    /// generation the keeper hands over go to [`BasaltBackend::spawn_session`], once
    /// (`spawn_session` drops a `Lines` that is not the live process's and answers `None`,
    /// `session_wiring.rs` 96-145 - one queue set, one process,
    /// `basalt @ 0db0a4faa, serve/engine/process.py` P441-457). A keeper whose thread never spawned
    /// answers `Err(EngineError::Start(..))` FIRST, before the wrapped start: with no inbox thread
    /// no start could ever attach, so no engine is forked.
    ///
    /// NO `.await` after the inner start on the success path: `BasaltBackend::start` disarms its
    /// stop guard as its last act (`start.rs` 365-381, its M1 rule), so a `start` future dropped
    /// after that point leaves a `Running` engine nobody will stop - and an attach that could be
    /// cancelled there (a timeout, a `select!`) would leave that engine with no session forever:
    /// every generate `NOT_SENT`, every later start refused "already running" (`start.rs` 78).
    /// Hence [`InboxKeeper::take`] is a plain blocking call under [`TAKE_WAIT`], never a future.
    ///
    /// The start answers `Ok(ready)` only when THIS generation's session attached. The other ends:
    /// - `spawn_session` refused the `Lines` (review finding 2): the start fails, as a
    ///   start whose process ended before READY does; a death is reported by [`Backend::exited`]
    ///   as any death is.
    /// - the keeper did not answer within [`TAKE_WAIT`] (a stuck keeper thread).
    ///
    /// In both, an engine of this generation that still runs is stopped
    /// ([`ServedBasalt::stop_unattached`]) - the only `.await` after the inner start, on these
    /// failure paths only.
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
        let Some(lines) = self.keeper.take(generation.0) else {
            let why = format!(
                "the Basalt session wiring handed over no queues for generation {} within {} s",
                generation.0,
                TAKE_WAIT.as_secs()
            );
            return Err(self.stop_unattached(generation, &why).await);
        };
        if self
            .backend
            .spawn_session_rendered(
                lines,
                &ready,
                self.replica,
                Arc::clone(&self.sinks),
                self.render.clone(),
            )
            .is_some()
        {
            self.attached.fetch_add(1, Ordering::SeqCst);
            return Ok(ready);
        }
        // Refused: the process of this generation ended after READY (the usual case - then
        // nothing of it runs and nothing is stopped), or it still runs with no way in for a session
        // (no stdin door): then it is stopped too, never left running without a session.
        Err(self
            .stop_unattached(generation, "the engine's session could not attach")
            .await)
    }

    /// A start that could not attach its session: stop the engine THIS start launched - and only
    /// that one. When the running process is no longer this start's generation (it died, and a
    /// newer start may already run its own engine and serve requests), nothing is stopped
    /// (review finding 1). A stop that fails (the engine survives QUIT, TERM and KILL:
    /// `EngineError::Stuck`) is the answer itself, so the router sees an engine that is still
    /// there rather than a plain start failure (finding 3).
    async fn stop_unattached(&self, generation: Generation, why: &str) -> EngineError {
        if !runs_generation(&self.backend.state(), generation) {
            return EngineError::Start(format!(
                "{why}; generation {} is no longer the running engine, so nothing was stopped",
                generation.0
            ));
        }
        match self.backend.unload().await {
            Ok(()) => EngineError::Start(format!("{why}; the engine was stopped")),
            Err(stop) => stop,
        }
    }
}

/// Whether `state` is the running process of `generation` - the one engine a failed attach of
/// that generation may stop. `Forked` counts too (LA4-FA2b), defensively: a failed attach runs
/// only after `start` answered, and `start` promotes its `Forked` to `Running` before it
/// answers, so no attach sees `Forked` today; if one ever did, the process it names is this
/// generation's and is stopped like any other.
fn runs_generation(state: &RunState, generation: Generation) -> bool {
    matches!(
        state,
        RunState::Running { generation: running, .. } | RunState::Forked { generation: running, .. }
            if *running == generation
    )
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
    fn vram(&self, reserve_mib: Option<u64>) -> impl Future<Output = EngineResult<()>> + Send {
        self.backend.vram(reserve_mib)
    }

    fn clear_cache(&self) -> impl Future<Output = EngineResult<crate::backend::CacheFigures>> + Send {
        self.backend.clear_cache()
    }

    fn trace(&self) -> impl Future<Output = EngineResult<crate::backend::TraceDump>> + Send {
        self.backend.trace()
    }

    /// Delegates to [`BasaltBackend`]'s `health` (the trait method): the `RunState` read.
    fn health(&self) -> impl Future<Output = EngineResult<Health>> + Send {
        self.backend.health()
    }

    /// Delegates to [`BasaltBackend`]'s `slots` (the trait method): the session task's board read.
    fn slots(&self) -> impl Future<Output = EngineResult<Vec<SlotRow>>> + Send {
        self.backend.slots()
    }

    /// Delegates to [`BasaltBackend`]'s `slot_table`: the same board read with
    /// its queue depth (TG1b-1).
    fn slot_table(&self) -> impl Future<Output = EngineResult<SlotTable>> + Send {
        self.backend.slot_table()
    }

    /// Delegates, as a default body would, but to [`BasaltBackend`]'s implementation -
    /// which it has: `metrics` is TM9's (the figures the session task tallies, read by
    /// another task). Delegating here is what keeps that implementation visible: a
    /// default body in [`ServedBasalt`] would hide it.
    fn metrics(&self) -> impl Future<Output = EngineResult<Metrics>> + Send {
        self.backend.metrics()
    }

    /// Delegates, as a default body would, but to [`BasaltBackend`]'s implementation -
    /// which it has: `engine_info` is TM9's (the INFO word map, `Unsupported` before
    /// the first INFO word - the backend's own gate). Delegating here is what keeps
    /// that implementation visible: a default body in [`ServedBasalt`] would hide it.
    fn engine_info(&self) -> impl Future<Output = EngineResult<serde_json::Map<String, serde_json::Value>>> + Send {
        self.backend.engine_info()
    }

    /// Delegates to [`BasaltBackend`]'s `engine_view` (TM10b-1, G1), for the same reason
    /// as `engine_info`: a default body here would hide the backend's own figures.
    fn engine_view(&self) -> impl Future<Output = EngineResult<EngineView>> + Send {
        self.backend.engine_view()
    }

    /// Delegates to [`BasaltBackend`]'s `live_facts` (ENGINE-FACTS H1), for the same
    /// reason as `engine_info`: a default body here would hide the backend's watch.
    fn live_facts(&self) -> Option<tokio::sync::watch::Receiver<crate::backend::LiveFacts>> {
        self.backend.live_facts()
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

    /// Delegates to [`BasaltBackend`]'s inherent `log_path`: the child's log file.
    fn log_path(&self) -> Option<std::path::PathBuf> {
        Some(self.backend.log_path())
    }
}

/// The bound of [`InboxKeeper::take`]'s wait - the bound of the keeper round trip (LE2 r3 finding
/// 1): the keeper thread does no I/O - only `try_recv` on an in-memory channel and a `Vec` - so its
/// answer comes in microseconds, and the bound only matters for a keeper thread that is alive
/// but stuck (a dead one is seen at once: the send fails or the answer channel closes). On a
/// timeout after the inner start answered `Ok`, the engine runs with nobody to attach it, so
/// [`ServedBasalt::stop_unattached`] stops it - when it is still this start's generation.
const TAKE_WAIT: Duration = Duration::from_secs(5);

/// The [`InboxKeeper`] thread's selection out of what it holds: answer the [`Lines`] of exactly
/// `generation`, drop every held set OLDER than the ask (its start is over - it will never ask
/// again, and attaching it to a live engine would hand that engine dead queues, `session_wiring.rs`
/// 96-145) and keep every NEWER one (a newer start has not reached its own take yet).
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
