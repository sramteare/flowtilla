//! `BasaltBackend` itself: the shared state and its readers, `exited`, and
//! unload (QUIT -> TERM -> KILL).
//!
//! Python: the life half of `ProcessEngine` (`serve/engine/process.py`):
//! `close` (P2192-2240) behind `unload`, `discard`/`evict`. The start half
//! lives in [`start`](super::start); the vocabulary (bounds, state) in
//! [`state`](super::state). The Python's other state (load narration,
//! admission, slot bookkeeping) belongs to the session task (R3); what the
//! life cycle owes the future is the [`Lines`] hand-off.
//!
//! The process itself is owned by one dedicated `std` thread (the `Owner`
//! of [`owner`](super::owner)), exactly the anchor thread the Python spawns
//! from, so `PR_SET_PDEATHSIG` outlives any runtime shutdown; the state
//! lives in a `tokio::sync::watch` and every reader `borrow()`s and clones
//! before any `.await` (the workspace bans `Mutex`/`RwLock`).

use std::collections::BTreeSet;
use std::future::Future;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::watch;

use crate::backend::{
    Backend, CacheFigures, EngineView, Exit, Generation, Health, LaunchSpec, LiveFacts, Metrics, NotUnderstood,
    ParkCheck, ParkOutcome, Ready, SlotRow, SlotTable, SpawnReport, TraceDump,
};
use crate::basalt::backend::session_task::SessionHandle;
use crate::basalt::metrics_agg::{new_cell, Tm9Cell};
use crate::bounds;
use crate::capabilities::Capabilities;
use crate::generate::{GenRequest, GenStream, Lease};
use crate::outcome::{EngineError, EngineResult};
use crate::process::stop::StopBounds;

use super::lines::{self, Lines, LinesInbox};
use super::owner::Command;
use super::sleep_book::SuspendBook;
use super::state::{Bounds, Launch, RunState};
use super::{conv::ConvFiguresCell, facts};
use crate::basalt::argv::{BasaltOptions, Vision};

/// One replica's Basalt engine process and its life cycle.
///
/// One instance is one engine: `start` spawns, `unload`/`evict` end it,
/// `exited` watches it. `start` answers [`Ready`] and puts that process's
/// [`Lines`] into the inbox `new` handed out: the session task (R3) reads
/// the engine through them; the READY handshake alone has read the control
/// channel's head by then.
pub struct BasaltBackend {
    /// The engine binary `argv::launch` puts at `argv[0]`.
    pub(super) engine_bin: String,
    /// The engine's known `--list-flags` words (LA2's probe), `None` when
    /// unprobed: `argv::launch` then adds no grammar/debug words.
    pub(super) known: Option<BTreeSet<String>>,
    /// The server's own switches the argv is built with.
    pub(super) opts: BasaltOptions,
    /// The directory the per-replica log file goes under.
    pub(super) log_dir: PathBuf,
    /// The replica's name: the log file's stem and the thread names' tail.
    pub(super) log_name: String,
    /// Bounds a test injected; `None` runs on [`Bounds::production`] of
    /// each launch's own argv.
    pub(super) bounds: Option<Bounds>,
    /// EU10 step A: the model's `wire-tap` directory, `None` (off) by
    /// default and set through
    /// [`with_wire_tap`](Self::with_wire_tap). When set, every engine
    /// process of the model writes one transcript under it.
    pub(super) wire_tap: Option<PathBuf>,
    /// EU2 step A: the model's `allow-unverified-engine` switch, off by
    /// default and set through
    /// [`with_allow_unverified_engine`](Self::with_allow_unverified_engine).
    /// The READY handshake's version gate (against the verified ranges in
    /// [`crate::basalt::wire_profile::RANGES`]) lets an engine newer than
    /// every range start only when it is on.
    pub(super) allow_unverified_engine: bool,
    /// The child's lifecycle state.
    pub(super) run: watch::Sender<RunState>,
    /// The command channel to the owner thread of the current child; its
    /// sender going away is how a dropped backend ends its child.
    pub(super) ctl: watch::Sender<Option<Sender<Command>>>,
    /// The stop ladder the current child was started with (its argv decides
    /// the QUIT rung), kept for `unload`.
    pub(super) stop: watch::Sender<Option<StopBounds>>,
    /// What the last launch named itself.
    pub(super) launch: watch::Sender<Option<Launch>>,
    /// The engine's `VIDEO ` line (process.py:380, kept since READY).
    pub(super) video: watch::Sender<Option<String>>,
    /// The backend's vision cache (`MV1b` slice 6): Python's `Service.vision`
    /// (basalt @ 0db0a4faa serve/service.py 224) - the LRU, the pins and the
    /// waiting budgets every request's media pipeline spends, alive across the
    /// engine's restarts. Claimed on first use (the first session attaches);
    /// its scratch directory dies with the backend.
    pub(super) vision: std::sync::OnceLock<Arc<crate::basalt::vision::cache::VisionCache>>,
    /// The external vision sidecar (plan §5 phase 4): Python's `Service.vision`
    /// when the model's `--vision` is `cpu` or a GPU number (basalt @ 0db0a4faa
    /// serve/server.py 448-453 - the `Vision` half, as opposed to `dynamic`'s
    /// `EngineVision`). Claimed on the first start that resolves to a sidecar
    /// and alive across the engine's restarts, like the cache; the encoder
    /// process itself ends with the backend ([`drop`](super::drop)) and goes
    /// down with the engine's unload. `None` for a model that runs no sidecar.
    pub(super) sidecar: std::sync::OnceLock<Arc<crate::basalt::vision::sidecar::SidecarVision>>,
    /// The RESOLVED vision kind of the last start (phase 4): the spec's own
    /// `--vision` over the model-wide [`BasaltOptions::vision`], the same
    /// resolution [`argv::launch`](crate::basalt::argv::launch) makes, stored
    /// as a [`u8`](Vision::as_u8) so the session's gates read the kind the
    /// engine actually launched with - a placement that overrides the model's
    /// vision reaches the session through it (the model-wide option alone
    /// cannot answer that).
    pub(super) resolved_vision: std::sync::atomic::AtomicU8,
    /// The session task of the live process, once the wiring started one (R3):
    /// [`attach_session`](super::session_task::BasaltBackend::attach_session)
    /// publishes it and [`Backend::generate`](crate::backend::Backend::generate)
    /// reads it. A handle of a generation that is no longer running is invisible
    /// to the request path - the running generation is asked first - so an end
    /// needs no clear (and a restart's task replaces it).
    pub(super) session: watch::Sender<Option<SessionHandle>>,
    /// Python's `cache_lock`: one CACHE CLEAR at a time, not tied to a session generation, so it survives a restart.
    #[allow(clippy::disallowed_types)]
    pub(super) cache_lock: tokio::sync::Mutex<()>,
    /// Python's `trace_lock`: one TRACE dump at a time, independent of the CACHE CLEAR lock and
    /// of any session generation.
    #[allow(clippy::disallowed_types)]
    pub(super) trace_lock: tokio::sync::Mutex<()>,
    /// The silent note of the live process (R6): Python's `self.silent_note`
    /// (P216) - the `KillEngine` and FATAL paths store it before the kill,
    /// the owner thread reports it in the `Exited` note, and
    /// [`Backend::death_note`](crate::backend::Backend::death_note) reads it
    /// first (P629-630). A new start clears it (Python's P328).
    pub(super) silent: watch::Sender<Option<String>>,
    /// The engine's live figures (ENGINE-FACTS P1): Python's
    /// `ProcessEngine.max_context`, `known_ctx` and `batch`
    /// (`LiveFacts`), published on a watch
    /// [`Backend::live_facts`](crate::backend::Backend::live_facts) hands out.
    /// Written at the claim (P351, `start`) and once at READY (P399, P436,
    /// P447, `after_ready`).
    ///
    /// `new` seeds it with [`LiveFacts::default`], i.e. `(0, 0, 0)`, because
    /// `BasaltBackend::new` is handed no argv (the launch argv arrives with each
    /// [`LaunchSpec`]). Python seeds `max_context` from the `--max-context` flag
    /// when the engine object is built (basalt @ 0db0a4faa serve/engine/process.py
    /// P317), so golden G1 reads `(8192, 0, 0)` there: that figure now arrives
    /// through [`Self::with_configured_context`], the builder the server calls with
    /// the model's own words, and `new` keeps its constructor's contract.
    pub(super) facts: watch::Sender<LiveFacts>,
    /// The highest generation [`Backend::exited`] already returned, 0 when
    /// none: a watcher armed before a restart waits for the NEW process.
    last_reported: AtomicU64,
    /// The highest generation handed to a successful claim.
    pub(super) last_generation: AtomicU64,
    /// The inbox the per-process [`Lines`] are handed out through.
    pub(super) lines_tx: Sender<Lines>,
    /// The sleep family's book (R4): driver, reader, bound, asleep state, figures.
    pub(super) suspend: SuspendBook,
    pub(super) conv_figures: ConvFiguresCell, // R5a: CONV figures, fed by the side drain (P532-541)
    /// EU2 step B: the two engine-reply figures of this model (`malformed`, `unknown_word`),
    /// written by the session task and by the owner thread of the live process, read by
    /// [`Backend::engine_view`](crate::backend::Backend::engine_view). Never reset by a
    /// restart: the figures belong to the model, not to one engine process.
    pub(super) not_understood: super::not_understood::Cell,
    /// The wire profile of the live engine process (EU2 PR2), picked at READY
    /// and cleared (`None`) when a spawn starts, when the engine exits, and
    /// when a start is refused; read by [`Backend::engine_view`](crate::backend::Backend::engine_view).
    pub(super) wire_profile: watch::Sender<Option<crate::basalt::wire_profile::WireProfile>>,
    /// TM9 (lane F, telemetry): the INFO words and the metrics counters of the live
    /// process (`metrics_agg.rs`) - the side task feeds the words after READY, the
    /// session task the counters, `engine_info`/`metrics` read them; reset every spawn.
    pub(super) tm9: Tm9Cell,
    /// Receivers held so the watches stay writable (a `watch` fails every
    /// `send` once its last receiver is gone). Held, never read.
    _run_seen: watch::Receiver<RunState>,
    /// See [`Self::_run_seen`].
    _ctl_seen: watch::Receiver<Option<Sender<Command>>>,
    /// See [`Self::_run_seen`].
    _stop_seen: watch::Receiver<Option<StopBounds>>,
    /// See [`Self::_run_seen`].
    _launch_seen: watch::Receiver<Option<Launch>>,
    /// See [`Self::_run_seen`].
    _video_seen: watch::Receiver<Option<String>>,
    /// See [`Self::_run_seen`].
    _session_seen: watch::Receiver<Option<SessionHandle>>,
    /// See [`Self::_run_seen`].
    _silent_seen: watch::Receiver<Option<String>>,
    /// See [`Self::_run_seen`].
    _wire_profile_seen: watch::Receiver<Option<crate::basalt::wire_profile::WireProfile>>,
}

impl BasaltBackend {
    /// The known `--list-flags` set `new` was handed, `None` when unprobed.
    #[must_use]
    pub fn known_flags(&self) -> Option<&BTreeSet<String>> {
        self.known.as_ref()
    }

    /// A backend for one Basalt engine binary logging to
    /// `<log_dir>/<log_name>.log`, and the inbox that will carry each
    /// started process's [`Lines`] to the session task.
    #[must_use]
    #[allow(clippy::disallowed_types)]
    pub fn new(
        engine_bin: impl Into<String>,
        log_dir: PathBuf,
        log_name: impl Into<String>,
        known: Option<BTreeSet<String>>,
        opts: BasaltOptions,
    ) -> (Self, LinesInbox) {
        let (run, keep_run) = watch::channel(RunState::Down);
        let (ctl, keep_ctl) = watch::channel(None);
        let (stop, keep_stop) = watch::channel(None);
        let (launch, keep_launch) = watch::channel(None);
        let (video, keep_video) = watch::channel(None);
        let (session, keep_session) = watch::channel(None);
        let (silent, keep_silent) = watch::channel(None);
        let (wire_profile, keep_wire_profile) = watch::channel(None);
        // The engine's live figures start at the default: P317's `--max-context`
        // seed has no argv to read here, it arrives through
        // [`BasaltBackend::with_configured_context`] (see [`BasaltBackend::facts`]).
        let (facts, _) = watch::channel(LiveFacts::default());
        let (inbox, lines_tx) = lines::inbox_channel();
        // Phase 4: the resolved vision kind starts at the model-wide option; the
        // first start records the spec's own resolution over it. Read before
        // `opts` moves into the struct.
        let resolved_vision = opts.vision.as_u8();
        (
            Self {
                engine_bin: engine_bin.into(),
                known,
                opts,
                log_dir,
                log_name: log_name.into(),
                bounds: None,
                wire_tap: None,
                allow_unverified_engine: false,
                run,
                ctl,
                stop,
                launch,
                video,
                session,
                cache_lock: tokio::sync::Mutex::new(()),
                trace_lock: tokio::sync::Mutex::new(()),
                silent,
                facts,
                last_reported: AtomicU64::new(0),
                last_generation: AtomicU64::new(0),
                lines_tx,
                suspend: SuspendBook::default(),
                conv_figures: super::conv::new_cell(),
                not_understood: super::not_understood::new_cell(),
                wire_profile,
                tm9: new_cell(),
                vision: std::sync::OnceLock::new(),
                sidecar: std::sync::OnceLock::new(),
                resolved_vision: AtomicU8::new(resolved_vision),
                _run_seen: keep_run,
                _ctl_seen: keep_ctl,
                _stop_seen: keep_stop,
                _launch_seen: keep_launch,
                _video_seen: keep_video,
                _session_seen: keep_session,
                _silent_seen: keep_silent,
                _wire_profile_seen: keep_wire_profile,
            },
            inbox,
        )
    }

    /// A backend whose deadlines are `bounds` instead of the production
    /// constants (tests shrink them; the disk-tier rule is overridden too).
    #[must_use]
    pub fn with_bounds(mut self, bounds: Bounds) -> Self {
        self.bounds = Some(bounds);
        self
    }

    /// The model's wire-tap directory: when set, every engine process
    /// of the model writes one transcript under it; `None` (the
    /// default) taps nothing.
    #[must_use]
    pub fn with_wire_tap(mut self, dir: Option<PathBuf>) -> Self {
        self.wire_tap = dir;
        self
    }

    /// The model's allow-unverified-engine switch: the version gate at READY
    /// lets a newer engine start only when it is on.
    #[must_use]
    pub fn with_allow_unverified_engine(mut self, on: bool) -> Self {
        self.allow_unverified_engine = on;
        self
    }

    /// A backend whose live facts already carry the context its engine is
    /// launched with: `max_context` becomes `max_context`, while `known_ctx` and
    /// `batch` stay 0 - nothing has run yet. Python reads the `--max-context`
    /// word when it builds the engine object
    /// (basalt @ 0db0a4faa serve/engine/process.py P317), so golden G1's lazy
    /// engine with `--max-context 8192` reads `(8192, 0, 0)`; a start still
    /// zeroes `max_context` at the claim (P351), so the seed lives only until
    /// the first spawn.
    #[must_use]
    pub fn with_configured_context(self, max_context: u64) -> Self {
        self.facts.send_modify(|facts| facts.max_context = max_context);
        self
    }

    /// A snapshot of the lifecycle state (borrow dropped here, so a caller
    /// never holds it across an `.await`).
    #[must_use]
    pub fn state(&self) -> RunState {
        self.run.borrow().clone()
    }

    /// The engine's `VIDEO ` line since the last READY (process.py:380).
    #[must_use]
    pub fn video(&self) -> Option<String> {
        self.video.borrow().clone()
    }

    /// The `VIDEO ` line state as a watch (`MV1b` slice 1): the live read behind
    /// [`video`](Self::video), for a caller that must follow the line across
    /// restarts instead of sampling it once. Python's counterpart is the
    /// `Service`'s hold on the vision sidecar's `video_state()`
    /// (basalt @ 0db0a4faa `serve/service.py` 1443, 1467), which the engine's
    /// `VIDEO ` line keeps (`serve/engine/process.py` 380-394); the start-up
    /// wiring hands a receiver to the server's facts table
    /// (`flowtilla-server`'s `EngineFacts`), whose media check answers the
    /// encoder's state per request (`serve/service.py` 1466-1470
    /// `_video_state_check`). `None` until the engine says: the watch starts
    /// empty and the READY capture fills it (`ready.rs`'s `VIDEO ` branch).
    #[must_use]
    pub fn video_watch(&self) -> watch::Receiver<Option<String>> {
        self.video.subscribe()
    }

    /// The backend's vision cache (`MV1b` slice 6): the session task's media
    /// pipelines spend it (Python's `Service.vision`, basalt @ 0db0a4faa
    /// serve/service.py 224, 1546-1587). Claimed on first call - the scratch
    /// directory is Python's `vision.py` 651's `_vision_dir`, claimed once and
    /// removed with the backend (`VisionDir`'s `Drop`, 642, 684).
    ///
    /// # Errors
    /// [`EngineError::Failed`] with the 500 when the temp directory cannot be
    /// claimed - the `OSError` Python's start-up propagates, answered here as
    /// the server error a request would carry.
    pub fn vision(&self) -> EngineResult<&Arc<crate::basalt::vision::cache::VisionCache>> {
        if let Some(cache) = self.vision.get() {
            return Ok(cache);
        }
        let cache =
            Arc::new(
                crate::basalt::vision::cache::VisionCache::new().map_err(|error| EngineError::Failed {
                    status: Some(500),
                    kind: "server_error".to_string(),
                    message: format!("the vision scratch directory could not be claimed: {error}"),
                })?,
            );
        // Another caller may have claimed it between the `get` and the `set`;
        // the one that stays is the one every holder spends.
        let _ = self.vision.set(cache);
        self.vision.get().ok_or_else(|| EngineError::Failed {
            status: Some(500),
            kind: "server_error".to_string(),
            message: "the vision cache vanished after it was claimed".to_string(),
        })
    }

    /// The RESOLVED vision kind of the last start (phase 4): the spec's own
    /// `--vision` over the model-wide option, the resolution
    /// [`argv::launch`](crate::basalt::argv::launch) makes. The session's gates
    /// read it, so a placement that overrides the model's vision reaches them.
    #[must_use]
    pub(crate) fn resolved_vision(&self) -> Vision {
        Vision::from_u8(self.resolved_vision.load(Ordering::Acquire))
    }

    /// The backend's sidecar encoder, when one is claimed (phase 4): `None` for
    /// a model that runs no sidecar. The session's media pipeline spends it
    /// through the [`Encoder`](crate::basalt::vision::cache::Encoder) seam.
    #[must_use]
    pub(crate) fn sidecar(&self) -> Option<Arc<crate::basalt::vision::sidecar::SidecarVision>> {
        self.sidecar.get().cloned()
    }

    /// Phase 4, the start's vision half: resolve the launch's vision kind the
    /// way [`argv::launch`](crate::basalt::argv::launch) does, record it for the
    /// session's gates, and - when the kind is a sidecar - claim the encoder and
    /// bring it up BEFORE the engine forks, as the service does ("first: a GPU
    /// encoder takes its VRAM before the engine sizes its cache", basalt @
    /// 0db0a4faa serve/service.py 520-522). A model with no sidecar kind answers
    /// `Ok(())` without touching the encoder.
    ///
    /// # Errors
    /// [`EngineError::Start`] when the sidecar's program is missing (the
    /// `modelfile.py` 79-80 refusal) or its start failed the handshake; the
    /// caller gives the claimed start back.
    pub(super) async fn begin_start(&self, spec: &LaunchSpec) -> EngineResult<()> {
        let vision = spec
            .vision
            .as_deref()
            .map_or(self.opts.vision, crate::basalt::argv::vision_of_mode);
        self.resolved_vision.store(vision.as_u8(), Ordering::Release);
        if vision != Vision::Sidecar {
            return Ok(());
        }
        let sidecar = self.claim_sidecar(spec)?;
        // `start` blocks on the handshake (a cold encoder load is not a hang,
        // `vision.py` 22-24): a blocking task carries it off the runtime.
        match tokio::task::spawn_blocking(move || sidecar.start()).await {
            Ok(Ok(())) => Ok(()),
            Ok(Err(error)) => Err(EngineError::Start(error.to_string())),
            Err(join) => Err(EngineError::Start(format!(
                "the vision sidecar could not be started ({join})"
            ))),
        }
    }

    /// Claim the sidecar encoder for this launch (`modelfile.py` 72-81
    /// `vision_config`): the config off the engine binary, the pack and the
    /// mode, claimed ONCE per backend and alive across the engine's restarts
    /// like the vision cache. A missing sidecar program refuses the start with
    /// the Python's own words.
    ///
    /// # Errors
    /// [`EngineError::Start`] with the `modelfile.py` 79-80 text when the
    /// program is not a file, or when the claim vanished after it was set.
    fn claim_sidecar(&self, spec: &LaunchSpec) -> EngineResult<Arc<crate::basalt::vision::sidecar::SidecarVision>> {
        if let Some(sidecar) = self.sidecar.get() {
            return Ok(Arc::clone(sidecar));
        }
        // The mode text: the spec's own `--vision` (a placement's), falling back
        // to `cpu` when the model-wide kind is a sidecar but the spec carries no
        // mode - the server always writes one for a sidecar model, so this is
        // the never-case's safe answer (no `--gpu`, the engine's env inherited).
        let mode = spec.vision.as_deref().unwrap_or("cpu");
        let cards: Vec<String> = spec.cards.iter().map(ToString::to_string).collect();
        let engine_env = crate::basalt::argv::child_env(&cards);
        let config =
            crate::basalt::vision::sidecar::sidecar_config(&self.engine_bin, &spec.model_path, mode, &engine_env);
        // `modelfile.py` 79-80: the sidecar program is the engine's sibling
        // `basalt-vision`; a model whose file has no projector, or whose sidecar
        // was not built, is refused here with the Python's own words.
        if !config.vision_bin.is_file() {
            return Err(EngineError::Start(format!(
                "{} not found (build the vision sidecar), or drop --vision",
                config.vision_bin.display()
            )));
        }
        let sidecar = Arc::new(crate::basalt::vision::sidecar::SidecarVision::new(
            config,
            Some(self.log_path()),
        ));
        // Another caller may have claimed it between the `get` and the `set`;
        // the one that stays is the one every holder spends.
        let _ = self.sidecar.set(Arc::clone(&sidecar));
        self.sidecar
            .get()
            .cloned()
            .ok_or_else(|| EngineError::Start("the vision sidecar vanished after it was claimed".to_string()))
    }

    /// End the sidecar with the engine (phase 4; Python's `vision.unload()`
    /// after the engine's end, basalt @ 0db0a4faa serve/service.py 771-772,
    /// 816-817): best effort, and the encoded images stay cached on disk (the
    /// cache is not here). A sidecar that was never claimed owes nothing.
    pub(super) fn sidecar_end(&self) {
        if let Some(sidecar) = self.sidecar.get() {
            sidecar.end();
        }
    }

    /// `close_engine` then the sidecar on success, as one future: the trait's
    /// `unload` stays a delegation like [`start`](Backend::start), and the
    /// sidecar only goes down once the engine is actually down - a `Stuck`
    /// engine keeps its encoder, as Python's exception skips `vision.unload()`
    /// (serve/service.py 771-772).
    pub(super) async fn unload_with_sidecar(&self) -> EngineResult<()> {
        let outcome = self.close_engine().await;
        if outcome.is_ok() {
            self.sidecar_end();
        }
        outcome
    }

    /// `evict_engine` then the sidecar on success (serve/service.py 816-817):
    /// the same order and the same "only once the process is really down" rule
    /// as [`unload_with_sidecar`](Self::unload_with_sidecar).
    pub(super) async fn evict_with_sidecar(&self) -> EngineResult<()> {
        let outcome = self.evict_engine().await;
        if outcome.is_ok() {
            self.sidecar_end();
        }
        outcome
    }

    /// The child's log file: `<log_dir>/<log_name>.log`.
    #[must_use]
    pub fn log_path(&self) -> PathBuf {
        self.log_dir.join(format!("{}.log", self.log_name))
    }

    /// EU2 step B: the engine-reply figures this model has counted - the pair
    /// [`Backend::engine_view`](crate::backend::Backend::engine_view) exposes, read
    /// directly. Zeros at server start, and KEPT across an engine restart: the
    /// figures belong to the model, so a promoted engine that keeps failing shows a
    /// rising number.
    #[must_use]
    pub fn not_understood(&self) -> NotUnderstood {
        self.not_understood.snapshot()
    }

    /// The command sender of the live owner thread, when a child runs or a
    /// start claimed this backend.
    pub(super) fn commands(&self) -> Option<Sender<Command>> {
        match self.state() {
            RunState::Running { .. } | RunState::Forked { .. } | RunState::Starting { .. } => self.ctl.borrow().clone(),
            RunState::Down | RunState::Exited { .. } => None,
        }
    }

    /// The trait's health read of the current [`RunState`]
    /// ([`facts::health_of`]): `Loading` before READY, `Ready` while the
    /// engine runs, `Failed` (the death note) after it ended.
    #[must_use]
    pub(super) fn health_of(&self) -> Health {
        facts::health_of(&self.state())
    }

    /// Held MiB of the running engine (`RssAnon` + `RssShmem` from its
    /// `/proc/<pid>/status`), `None` when none runs or `/proc` is unreadable.
    /// The value R4's park measures with before it holds the state.
    #[must_use]
    pub fn held_mib(&self) -> Option<u64> {
        facts::held_mib_of(&self.state())
    }

    /// The body of [`Backend::exited`]: the next exit not yet reported,
    /// never one already returned (`openai_child`'s (H1) floor logic).
    async fn exited_engine(&self) -> Exit {
        let mut rx = self.run.subscribe();
        loop {
            // The floor is re-read every round: a watcher armed before a
            // restart's `start` ignores the old process's `Exited` and
            // waits for the new one. The one unbounded wait by design.
            let floor = self.last_reported.load(Ordering::SeqCst);
            if rx
                .wait_for(|state| matches!(state, RunState::Exited { exit, .. } if exit.generation.0 > floor))
                .await
                .is_err()
            {
                break;
            }
            if let RunState::Exited { exit, .. } = rx.borrow_and_update().clone() {
                // Only the caller that raised `last_reported` past this
                // generation reports it; a co-watcher waits for a newer
                // death.
                let seen = self.last_reported.fetch_max(exit.generation.0, Ordering::SeqCst);
                if exit.generation.0 > seen {
                    return exit;
                }
            }
        }
        // The sender is gone (the backend was dropped): report what the
        // state holds. Cloned out first - no borrow across an await.
        let (pid, generation, note) = match rx.borrow_and_update().clone() {
            RunState::Exited { exit, .. } => (exit.pid, exit.generation, exit.note),
            RunState::Running { pid, generation, .. } => (
                pid,
                generation,
                "the backend went away with the engine still running".to_string(),
            ),
            RunState::Forked { pid, generation, .. } => (
                pid,
                generation,
                "the backend went away with the engine still starting".to_string(),
            ),
            RunState::Starting { generation } => (
                0,
                generation,
                "the backend went away while a start was in flight".to_string(),
            ),
            RunState::Down => (
                0,
                Generation(0),
                "the backend went away without ever starting an engine".to_string(),
            ),
        };
        Exit { pid, generation, note }
    }
}

impl Backend for BasaltBackend {
    /// Start one engine: claim, fork on the owner thread, `on_spawn` once
    /// the pid exists, the READY handshake (auto flags skipped, INFO
    /// merged, VIDEO kept, `READY <ctx> [stop]`) bounded by `ready_s`, then
    /// `STATS`. A future dropped after the fork stops its child.
    fn start(
        &self,
        spec: &LaunchSpec,
        generation: Generation,
        on_spawn: SpawnReport,
    ) -> impl Future<Output = EngineResult<Ready>> + Send {
        self.start_engine(spec, generation, on_spawn)
    }

    /// End the engine: `close` resumes a sleeping engine first, killing it when that
    /// fails (P2196-2205), then the ladder: QUIT, TERM, KILL - `Stuck` if it survives.
    /// The sidecar encoder goes down with it (phase 4; Python's `vision.unload()`
    /// after `engine.unload()`, serve/service.py 771-772 - and only after it: a
    /// `Stuck` engine keeps its encoder, as Python's exception skips the unload).
    fn unload(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.unload_with_sidecar()
    }

    /// End the process without a GPU-state promise: a sleeping engine is killed
    /// where it sleeps (Python's `discard`, P691-702), then unloaded, and the
    /// sidecar encoder goes down with it (phase 4; serve/service.py 816-817).
    fn evict(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.evict_with_sidecar()
    }

    /// Park: `SLEEP`, the fits check over the measurement, then `suspend` (P788-805).
    fn park(&self, fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        self.sleep_engine(fits, true)
    }

    /// Wake a parked engine: the VRAM check, `resume`, `WAKE` (P807-827).
    fn wake(&self, free_mib: &[(u32, u64)]) -> impl Future<Output = EngineResult<()>> + Send {
        self.wake_engine(Some(free_mib.to_vec()))
    }

    /// Sleep: the park's mechanism without the parked measurement in the outcome.
    fn sleep(&self, fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        self.sleep_engine(fits, false)
    }

    /// Wake a slept engine: no free figures, so no VRAM check (Python's `None`).
    fn wake_from_sleep(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.wake_engine(None)
    }

    /// The machine's VRAM reserve: `VRAM <mib>` through the session task (P778-781).
    fn vram(&self, reserve_mib: Option<u64>) -> impl Future<Output = EngineResult<()>> + Send {
        self.vram_engine(reserve_mib)
    }

    fn clear_cache(&self) -> impl Future<Output = EngineResult<CacheFigures>> + Send {
        self.clear_cache_engine(Duration::from_secs(bounds::CACHE_CLEAR_S))
    }

    fn trace(&self) -> impl Future<Output = EngineResult<TraceDump>> + Send {
        self.trace_engine(Duration::from_secs(bounds::TRACE_S))
    }

    /// Resolves with the next exit not yet reported; each exit is reported
    /// ONCE. The one unbounded wait by design.
    fn exited(&self) -> impl Future<Output = Exit> + Send {
        self.exited_engine()
    }

    /// R3a (generate): the request path. The lease is checked here, as the trait
    /// asks - a lease of a generation this engine has left or has not reached, or
    /// one naming another replica, is refused before the engine is touched - and a
    /// request of the running generation goes to the session task of the live
    /// process. The stream's cancel reaches the core as `Input::Cancel` and
    /// dropping the stream as `Input::ConsumerLeft` (R3b, `session_run_watch`).
    fn generate(&self, lease: Lease, request: GenRequest) -> impl Future<Output = EngineResult<GenStream>> + Send {
        std::future::ready(self.generate_engine(lease, request))
    }

    /// The engine's running health: `Loading` before READY, `Ready` while it
    /// runs, `Failed` (the death note) after it ended - the `RunState` read of
    /// [`facts::health_of`](super::facts::health_of), no probe to wait on.
    fn health(&self) -> impl Future<Output = EngineResult<Health>> + Send {
        std::future::ready(Ok(self.health_of()))
    }

    /// The engine's last `INFO` words (TM9): Python's `ProcessEngine.info` dict
    /// (basalt @ 0db0a4faa serve/engine/process.py 110-121, 381, 523-526), and
    /// `Unsupported` before the first INFO word arrives - the BUILD.json `version` seed
    /// is not an INFO word.
    fn engine_info(&self) -> impl Future<Output = EngineResult<serde_json::Map<String, serde_json::Value>>> + Send {
        std::future::ready(match self.tm9.info.borrow().snapshot() {
            Some(words) => Ok(words),
            None => Err(EngineError::Unsupported("engine_info")),
        })
    }

    /// The engine's whole face (TM10b-1, G1a): the INFO words, the
    /// conversation-cache figures and their restore totals - Python's
    /// `ProcessEngine.info` holds the `version` seed `__init__` writes right
    /// after `self.info = {}` (basalt @ 0db0a4faa serve/engine/process.py
    /// 322, 330-333: `null` where the engine's folder has no BUILD.json), so
    /// it is NEVER `{}` once the engine object exists; the words merge per
    /// INFO line (P525-526), `conversation` (P324, merged per CONV line
    /// P532-535) and `conversation_totals` (P325, summed per `restored` line
    /// P536-541); the engine block spreads all three (serve/service.py
    /// 1229-1235, 1250, 1257-1262). Where [`Backend::engine_info`] owes
    /// `Unsupported` before the first INFO word (TM9's gate), this answers
    /// the whole word map - seed included - with `Ok`: the conversation
    /// figures still show. `console_prom_totals` and `prefill_tok_s_mean`
    /// stay `None`: the console port and the read-rate figure are later
    /// runs'.
    fn engine_view(&self) -> impl Future<Output = EngineResult<EngineView>> + Send {
        let (conversation, conversation_totals) =
            super::conv_read::engine_view_figures(&self.conversation(), self.conversation_totals());
        let info = self.tm9.info.borrow().map().clone();
        std::future::ready(Ok(EngineView {
            info,
            conversation,
            conversation_totals,
            console_prom_totals: None,
            prefill_tok_s_mean: None,
            not_understood: self.not_understood.snapshot(),
            wire_profile: self.wire_profile.borrow().clone(),
            allow_unverified_engine: self.allow_unverified_engine,
        }))
    }

    /// The engine's counters (TM9): the finished requests' figures the session task
    /// tallied (basalt @ 0db0a4faa serve/engine/process.py 748-756; serve/service.py
    /// 1280, 2304-2309) and the live request count. `kv_used_frac` is `None`: Basalt
    /// reports no KV share.
    fn metrics(&self) -> impl Future<Output = EngineResult<Metrics>> + Send {
        std::future::ready(Ok(self.tm9.metrics_snapshot()))
    }

    /// The engine's live figures (ENGINE-FACTS P1): the watch
    /// [`BasaltBackend::facts`] publishes on - Python's
    /// `ProcessEngine.max_context` / `known_ctx` / `batch`, reset to 0 at the
    /// claim (basalt @ 0db0a4faa serve/engine/process.py P351) and set from the
    /// READY line and `INFO batch_slots` at the end of a successful start
    /// (P399, P436, P447). Every call answers a NEW receiver of the SAME watch,
    /// so the router may take it once, at booking, and keep reading it.
    fn live_facts(&self) -> Option<watch::Receiver<LiveFacts>> {
        Some(self.facts.subscribe())
    }

    /// The engine's static face: always unloadable (the ladder ends any process)
    /// and VRAM-capable (the `VRAM` word is the engine protocol's); its sleep
    /// family is as capable as the checkpoint driver injected (`suspend.available()`).
    fn capabilities(&self) -> Capabilities {
        let checkpoint = self.suspend.driver.available();
        Capabilities::new()
            .with_can_unload(true)
            .with_can_park(checkpoint)
            .with_can_sleep(checkpoint)
            .with_can_vram(true)
    }

    /// Why the process last ended - and only if it died ON ITS OWN (the
    /// trait's words, as in `openai_child`) - unless the server marked the
    /// death silent: then the slot's text is the whole story (P629-630),
    /// whatever ended the process and whoever asked for it.
    fn death_note(&self) -> Option<String> {
        if let Some(note) = self.silent.borrow().clone() {
            return Some(note);
        }
        if let RunState::Exited {
            exit,
            by_request: false,
        } = self.state()
        {
            return Some(exit.note);
        }
        None
    }

    /// The engine's slot table (R6): the session task's [`SlotBoard`] read
    /// back over its channel - one row per slot it opened, the `/slots`
    /// view's figures the board keeps.
    fn slots(&self) -> impl Future<Output = EngineResult<Vec<SlotRow>>> + Send {
        let table = self.slots_engine();
        async move { table.await.map(|table| table.rows) }
    }

    /// The slot table with the board's queue depth (TG1b-1): the same board
    /// read as `slots`, one snapshot.
    fn slot_table(&self) -> impl Future<Output = EngineResult<SlotTable>> + Send {
        self.slots_engine()
    }

    /// The size of the weights file the last start was given, when it is a
    /// readable file.
    fn weights_bytes(&self) -> Option<u64> {
        let path = self.launch.borrow().as_ref().map(|launch| launch.model_path.clone())?;
        let meta = std::fs::metadata(&path).ok()?;
        meta.is_file().then_some(meta.len())
    }

    /// The rendered argv + env of the last start, kept across the child's
    /// end; before any start the model arrives with the spec.
    fn launch_fingerprint(&self) -> String {
        self.launch.borrow().as_ref().map_or_else(
            || "basalt: never started (the model and its words arrive with the launch spec)".to_string(),
            |launch| launch.fingerprint.clone(),
        )
    }
}

// The `BasaltBackend is Send + Sync` witness moved to [`sleep`](super::sleep) (R6) and
// `impl Drop for BasaltBackend` to [`drop`](super::drop) (fa4): the 400-line rule.
