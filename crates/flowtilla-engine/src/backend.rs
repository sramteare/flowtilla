//! The `Backend` trait: launching, health, readiness, load/unload, park/sleep and
//! the request/response types the router talks engines through (`docs/plan.md` §3).
//!
//! One `Backend` instance is one replica (`docs/design.md` §4.1): the router's
//! actor runs each effect against its replica's backend and reports the result
//! as an event; it never sees the engine's internals.
//!
//! Python: the `ProcessEngine` of `serve/engine/process.py` behind
//! `serve/service.py` — the only object-level view the router ever had of an
//! engine (`alive()`, `restart()`, `unload()`, `sleep()`, `wake()`, `discard()`,
//! `death_note()`, `held_mib()`).

use std::collections::BTreeMap;
use std::future::Future;

use crate::capabilities::Capabilities;
use crate::outcome::EngineResult;

/// What a launch needs: which model, where its weights are, which cards and
/// the extra engine flags.
///
/// Python: the spawn config `ProcessEngine` is built with — the model path
/// (`engine.model_path` of `serve/tests/test_router.py`), the device choice of
/// the placement (`serve/router.py`) and `serve/engine/flags.py` values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchSpec {
    /// The model this backend was configured to run (the `name` of the Python
    /// test engines).
    pub model: String,
    /// The pack file to load (Python `engine.model_path`, e.g. `/packs/A.basalt`).
    pub model_path: String,
    /// The cards to launch across, empty = let the engine choose one.
    pub cards: Vec<u32>,
    /// Extra engine flags (Python `serve/engine/flags.py` values).
    pub flags: Vec<String>,
}

/// What exists as soon as the engine process exists, before it says READY.
///
/// Python: `ProcessEngine.restart` reporting the child pid right after spawn;
/// the generation is Rust-only (`docs/design.md` §4.1: ops carry
/// never-reused ids, a stale completion is ignored).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Spawned {
    /// The process id of the spawned engine.
    pub pid: u32,
    /// The launch generation: incremented per spawn of this replica, so a
    /// report of a replaced process is recognised as stale.
    pub generation: u64,
}

/// The callback a backend calls as soon as the process exists, before
/// readiness; the actor turns its argument into the spawned event.
///
/// Python: the pid reporting inside `ProcessEngine.restart` before the READY
/// read (`serve/engine/process.py`).
pub type SpawnReport = Box<dyn FnOnce(Spawned) + Send>;

/// The engine is up: READY answered and the engine can take requests.
///
/// Python: what `ProcessEngine.restart` returns to by having read READY — the
/// context size (`READY <ctx>`, `docs/design.md` §"engine protocol") and the
/// `INFO` map (`engine.info`, `serve/tests/test_router.py::SwapEngine`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ready {
    /// The slots the engine opened (rows of `serve/engine/slots.py`, `/slots`).
    pub slots: u32,
    /// The context size the engine reported (Python `engine.max_context`).
    pub max_context: u32,
    /// The engine's `INFO` key/values (Python `engine.info`, e.g. `eos_ids`).
    pub info: BTreeMap<String, String>,
}

/// What parking measured: the RAM the now-asleep process holds and the VRAM
/// per card it gave back.
///
/// Python: `ProcessEngine.parked` (`vram.process_by_gpu`, per-card MiB) and
/// `Service.held_mib`/`park_need_mib` (`serve/service.py`). `ram_mib` is
/// `None` for an engine whose held RAM is unreadable — the unmeasured engine
/// of `serve/tests/test_parking.py` (a park of it keeps no RAM number, so no
/// RAM-room figure is guessed for it).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Parked {
    /// The RAM the sleeping process holds, MiB; `None` when unmeasurable
    /// (Python `held_mib()` answering `None`).
    pub ram_mib: Option<u64>,
    /// The VRAM each card gave back, `(card, mib)` — the state a wake needs
    /// returned (Python `engine.parked`, `vram.process_by_gpu`).
    pub footprint_mib: Vec<(u32, u64)>,
}

/// One replica's engine: the only surface the router's actor sees of it
/// (`docs/design.md` §4.1). Every method maps one Python `ProcessEngine`
/// operation; each future must be `Send` (the actor runs them on workers).
pub trait Backend: Send + Sync + 'static {
    /// Start the engine: spawn it, report the pid through `on_spawn` as soon
    /// as it exists, then wait for readiness up to
    /// [`bounds::ENGINE_READY_S`](crate::bounds::ENGINE_READY_S).
    ///
    /// Python: `ProcessEngine.restart` (`serve/engine/process.py`); a start
    /// that fails after the spawn is `UpThenFail`/`StuckEngine` of
    /// `serve/tests/test_router.py`.
    fn start(&self, spec: &LaunchSpec, on_spawn: SpawnReport) -> impl Future<Output = EngineResult<Ready>> + Send;

    /// End the engine and release its GPU/RAM, keeping the launch config.
    /// Only when [`Capabilities::can_unload`]; an engine without it makes a
    /// hold over it fail "stuck" (Python `NoUnload`,
    /// `serve/tests/test_router.py`).
    ///
    /// Python: `ProcessEngine.unload` -> `close`: QUIT, TERM, KILL
    /// ([`bounds::QUIT_S`]/[`bounds::TERM_S`]/[`bounds::KILL_S`]),
    /// `EngineStuck` when it still runs.
    fn unload(&self) -> impl Future<Output = EngineResult<()>> + Send;

    /// Park: give the VRAM back with the engine's state kept in RAM, and
    /// report what it holds. Only when [`Capabilities::can_park`].
    ///
    /// Python: `Service.park` -> `ProcessEngine.sleep`
    /// (`serve/engine/process.py`, `serve/service.py`); the parkable engines
    /// are `ParkEngine`/`ParkedEngine` of the Python tests.
    fn park(&self) -> impl Future<Output = EngineResult<Parked>> + Send;

    /// Wake a parked engine, given the free MiB per card the wake may use.
    /// `free_mib` entries are `(card, mib)`.
    /// [`EngineError::WakeBlocked`](crate::outcome::EngineError::WakeBlocked)
    /// means nothing changed and the replica stays parked.
    ///
    /// Python: `ProcessEngine.wake` (`vram_check` first, `WakeBlocked` then
    /// the engine untouched).
    fn wake(&self, free_mib: &[(u32, u64)]) -> impl Future<Output = EngineResult<()>> + Send;

    /// End a parked or asleep process without giving its GPU state back: the
    /// VRAM it left is in use by another model.
    ///
    /// Python: `ProcessEngine.discard` (`serve/engine/process.py`), the
    /// `("evict", name)` event of `ParkEngine.discard` in the tests.
    fn evict(&self) -> impl Future<Output = EngineResult<()>> + Send;

    /// Sleep: idle or external sleep, same mechanism as [`Backend::park`] but
    /// without the cache measurement. Only when [`Capabilities::can_sleep`].
    ///
    /// Python: `Service.sleep` -> `ProcessEngine.sleep`; "unsupported" when
    /// `engine.can_sleep()` is false (`SwapEngine.can_sleep` in
    /// `serve/tests/test_router.py`).
    fn sleep(&self) -> impl Future<Output = EngineResult<()>> + Send;

    /// Wake an engine that was put to sleep by [`Backend::sleep`].
    ///
    /// Python: `Service.wake` -> `ProcessEngine.wake`.
    fn wake_from_sleep(&self) -> impl Future<Output = EngineResult<()>> + Send;

    /// What this backend can do; asked once per replica.
    ///
    /// Python: the capability questions `serve/service.py` asks the engine.
    fn capabilities(&self) -> Capabilities;

    /// Why the engine's process last ended, if it ever died on its own.
    ///
    /// Python: `ProcessEngine.death_note` (`serve/engine/process.py`).
    fn death_note(&self) -> Option<String>;

    /// The size of the weights file in bytes, when known: what a load will
    /// read and the RAM-needs table is keyed by.
    ///
    /// Python: `os.path.getsize` of the pack the load progress reports
    /// (`Service.load_status` "gib", `serve/service.py`).
    fn weights_bytes(&self) -> Option<u64>;

    /// A stable fingerprint of the launch configuration (flags, cards, build):
    /// a resident may only be reused for a request whose launch matches.
    ///
    /// Python: the launch config identity the router keeps per replica
    /// (`replica.spawn` compared before reusing a resident, `serve/router.py`).
    fn launch_fingerprint(&self) -> String;
}
