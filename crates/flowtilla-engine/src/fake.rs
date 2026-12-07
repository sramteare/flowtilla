//! `FakeBackend` production behaviours: gated load/unload/park/sleep/wake,
//! failures, `EngineStuck`/`WakeBlocked`, pid trees and death notes
//! (`docs/plan.md` §3, task 4b).
//!
//! Python: one configurable twin of every fake engine the router tests use —
//! `SwapEngine`, `UpThenFail`, `StuckEngine`, `NoUnload`, `ParkEngine`
//! (`serve/tests/test_parking.py`), `ParkedEngine`, `GatedEngine`
//! (`serve/tests/test_loading.py`) and `ControlledEngine`
//! (`serve/tests/test_sleep_control.py`) — driven by the builder switches
//! documented on [`FakeBackendBuilder`] and the test API of
//! [`crate::fake_api`].

// plan §7.4 puts the shared-lock ban on the router; this fixture reproduces
// the Python fakes' shared, mutable machinery, which is shared by its nature
// (see the same note in `crate::fake_api`).
#![allow(clippy::disallowed_types)]

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use crate::backend::{Backend, LaunchSpec, Parked, Ready, SpawnReport, Spawned};
use crate::capabilities::Capabilities;
use crate::fake_api::{FakeLog, FaultInjector, FaultOp, Gate, LogEvent, GATE_WAIT_S};
use crate::outcome::{EngineError, EngineResult};

/// The configured behaviours of one [`FakeBackend`].
#[derive(Debug)]
struct Config {
    model: String,
    slots: u32,
    max_context: u32,
    info: BTreeMap<String, String>,
    capabilities: Capabilities,
    weights_bytes: Option<u64>,
    fingerprint: String,
    death: Option<String>,
    fail_start: Option<String>,
    fail_start_after_spawn: Option<String>,
    unload_stuck: bool,
    wake_blocked: bool,
    ram: Option<u64>,
    footprint: Vec<(u32, u64)>,
    evict_ends: bool,
}

// The four bools are the Python fake engine's own flags (`up`, `asleep`,
// `wake_ok`) plus the cache bookkeeping; they do not form states.
#[allow(clippy::struct_excessive_bools)]
/// The lifecycle state of one [`FakeBackend`].
#[derive(Debug, Default)]
struct State {
    up: bool,
    parked: bool,
    asleep: bool,
    wake_blocked: bool,
    pid: Option<u32>,
    generation: u64,
}

/// The operation counters and live-request count, visible to tests.
#[derive(Debug, Default)]
struct Counters {
    starts: usize,
    unloads: usize,
    parks: usize,
    wakes: usize,
    evicts: usize,
    sleeps: usize,
}

/// The gates of one [`FakeBackend`], one per held operation.
#[derive(Debug, Default)]
struct Gates {
    start: Option<Arc<Gate>>,
    unload: Option<Arc<Gate>>,
    park: Option<Arc<Gate>>,
    wake: Option<Arc<Gate>>,
}

/// The mutable core, shared so the returned futures own their access.
#[derive(Debug)]
struct Shared {
    state: Mutex<State>,
    counters: Mutex<Counters>,
    generating: AtomicUsize,
}

/// A test backend: one replica, every behaviour of the Python fake engines
/// behind builder switches.
///
/// Python: `SwapEngine` of `serve/tests/test_router.py` in all its shapes
/// (`fail`, `hold_start`/`gate`, `UpThenFail`, `ParkedEngine`, `StuckEngine`,
/// `NoUnload`), the `ParkEngine` of `serve/tests/test_parking.py`, the
/// `GatedEngine` of `serve/tests/test_loading.py` and the `ControlledEngine`
/// of `serve/tests/test_sleep_control.py`.
#[derive(Debug)]
pub struct FakeBackend {
    cfg: Arc<Config>,
    log: Arc<FakeLog>,
    faults: Option<Arc<FaultInjector>>,
    gates: Arc<Gates>,
    gate_wait: Duration,
    shared: Arc<Shared>,
}

impl FakeBackend {
    /// A builder for a backend running model `model`, with the plain
    /// capabilities of a `ProcessEngine`: startable, endable, no park, no
    /// sleep, context 4096 like the Python fakes.
    #[must_use]
    pub fn builder(model: &str) -> FakeBackendBuilder {
        FakeBackendBuilder {
            cfg: Config {
                model: model.to_string(),
                slots: 1,
                max_context: 4096,
                info: BTreeMap::new(),
                capabilities: Capabilities {
                    can_unload: true,
                    can_park: false,
                    can_sleep: false,
                    vision: false,
                    memory_model: crate::capabilities::MemoryModel::Anonymous,
                    multi_card: Vec::new(),
                },
                weights_bytes: None,
                fingerprint: format!("fake/{model}"),
                death: None,
                fail_start: None,
                fail_start_after_spawn: None,
                unload_stuck: false,
                wake_blocked: false,
                ram: None,
                footprint: Vec::new(),
                evict_ends: true,
            },
            log: None,
            faults: None,
            gates: Gates::default(),
            gate_wait: Duration::from_secs(GATE_WAIT_S),
        }
    }

    /// The event log this backend writes to (shared by every fake of a test).
    #[must_use]
    pub fn log(&self) -> Arc<FakeLog> {
        Arc::clone(&self.log)
    }

    /// Whether the engine is up (`SwapEngine.alive()`).
    #[must_use]
    pub fn is_up(&self) -> bool {
        self.lock_state().up
    }

    /// Whether the engine is parked (`ParkEngine`: `asleep` and in the cache).
    #[must_use]
    pub fn is_parked(&self) -> bool {
        self.lock_state().parked
    }

    /// Whether the engine is asleep (`ProcessEngine.asleep`).
    #[must_use]
    pub fn is_asleep(&self) -> bool {
        self.lock_state().asleep
    }

    /// The pid of the current process, if one exists (`ProcessEngine.proc.pid`).
    #[must_use]
    pub fn pid(&self) -> Option<u32> {
        self.lock_state().pid
    }

    /// The generation of the last spawn.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.lock_state().generation
    }

    /// How many starts were attempted (`SwapEngine` restarts).
    #[must_use]
    pub fn starts(&self) -> usize {
        self.lock_counters().starts
    }

    /// How many unloads completed (`unload`/`close`).
    #[must_use]
    pub fn unloads(&self) -> usize {
        self.lock_counters().unloads
    }

    /// How many parks completed.
    #[must_use]
    pub fn parks(&self) -> usize {
        self.lock_counters().parks
    }

    /// How many wakes completed (`ParkEngine.wake`, `ControlledEngine.wakes`).
    #[must_use]
    pub fn wakes(&self) -> usize {
        self.lock_counters().wakes
    }

    /// How many evicts completed (`ControlledEngine.discards`).
    #[must_use]
    pub fn evicts(&self) -> usize {
        self.lock_counters().evicts
    }

    /// How many sleeps completed (`ControlledEngine.sleeps`).
    #[must_use]
    pub fn sleeps(&self) -> usize {
        self.lock_counters().sleeps
    }

    /// The requests inside the engine (`SwapEngine.generating`).
    #[must_use]
    pub fn generating(&self) -> usize {
        self.shared.generating.load(Ordering::SeqCst)
    }

    /// A request reaches the engine: counts up and records `("gen", model)`
    /// (Python `SwapEngine.generate`).
    pub fn begin_generate(&self) {
        self.shared.generating.fetch_add(1, Ordering::SeqCst);
        self.log.push(LogEvent::Gen {
            model: self.cfg.model.clone(),
        });
    }

    /// A request leaves the engine: counts down and records `("done", model)`
    /// (Python `SwapEngine.generate`'s `finally`).
    pub fn end_generate(&self) {
        self.shared.generating.fetch_sub(1, Ordering::SeqCst);
        self.log.push(LogEvent::Done {
            model: self.cfg.model.clone(),
        });
    }

    /// Set `wake_ok`: a `ParkedEngine` whose wake is blocked wakes now
    /// (`serve/tests/test_router.py::ParkedEngine.wake_ok`).
    pub fn release_wake(&self) {
        self.lock_state().wake_blocked = false;
    }

    fn lock_state(&self) -> MutexGuard<'_, State> {
        lock(&self.shared.state)
    }

    fn lock_counters(&self) -> MutexGuard<'_, Counters> {
        lock(&self.shared.counters)
    }
}

/// Recover a poisoned lock: a panicking test must not poison the next one.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    match m.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

impl Backend for FakeBackend {
    /// Python: `SwapEngine.restart` — records `("start", name)`, waits for
    /// `gate` when `hold_start`, then raises `fail` as `EngineStartError`;
    /// `UpThenFail`/`StuckEngine` stay up while raising.
    fn start(&self, spec: &LaunchSpec, on_spawn: SpawnReport) -> impl Future<Output = EngineResult<Ready>> + Send {
        let cfg = Arc::clone(&self.cfg);
        let log = Arc::clone(&self.log);
        let faults = self.faults.as_ref().map(Arc::clone);
        let gates = Arc::clone(&self.gates);
        let shared = Arc::clone(&self.shared);
        let gate_wait = self.gate_wait;
        let cards = spec.cards.clone();
        async move {
            if let Some(gate) = &gates.start {
                gate.wait_within(gate_wait).await;
            }
            log.push(LogEvent::Start {
                model: cfg.model.clone(),
                cards,
            });
            lock(&shared.counters).starts += 1;
            let spawned = {
                let mut state = lock(&shared.state);
                state.generation += 1;
                let pid = log.next_pid();
                state.pid = Some(pid);
                Spawned {
                    pid,
                    generation: state.generation,
                }
            };
            on_spawn(spawned);
            if let Some(err) = faults.as_ref().and_then(|f| f.take(FaultOp::Start)) {
                return Err(err);
            }
            if let Some(msg) = &cfg.fail_start {
                return Err(EngineError::Start(msg.clone()));
            }
            if let Some(msg) = &cfg.fail_start_after_spawn {
                lock(&shared.state).up = true;
                return Err(EngineError::Start(msg.clone()));
            }
            lock(&shared.state).up = true;
            Ok(Ready {
                slots: cfg.slots,
                max_context: cfg.max_context,
                info: cfg.info.clone(),
            })
        }
    }

    /// Python: `SwapEngine.unload` — records `("end", name)` and is down;
    /// `StuckEngine.unload` raises `EngineStuck`; `NoUnload` has none, so a
    /// hold over it fails "stuck".
    fn unload(&self) -> impl Future<Output = EngineResult<()>> + Send {
        let cfg = Arc::clone(&self.cfg);
        let log = Arc::clone(&self.log);
        let faults = self.faults.as_ref().map(Arc::clone);
        let gates = Arc::clone(&self.gates);
        let shared = Arc::clone(&self.shared);
        let gate_wait = self.gate_wait;
        async move {
            if let Some(gate) = &gates.unload {
                gate.wait_within(gate_wait).await;
            }
            if let Some(err) = faults.as_ref().and_then(|f| f.take(FaultOp::Unload)) {
                return Err(err);
            }
            let stuck = {
                let state = lock(&shared.state);
                state.pid.unwrap_or(0)
            };
            if !cfg.capabilities.can_unload || cfg.unload_stuck {
                return Err(EngineError::Stuck { pid: stuck });
            }
            {
                let mut state = lock(&shared.state);
                state.up = false;
                state.parked = false;
                state.asleep = false;
            }
            lock(&shared.counters).unloads += 1;
            log.push(LogEvent::End {
                model: cfg.model.clone(),
            });
            Ok(())
        }
    }

    /// Python: `ParkEngine.sleep` — records `("sleep", name)`; the figures
    /// here are what `Service.park_need_mib`/`held_mib` would read
    /// (`serve/tests/test_parking.py`). A `SwapEngine` cannot: "unsupported".
    fn park(&self) -> impl Future<Output = EngineResult<Parked>> + Send {
        let cfg = Arc::clone(&self.cfg);
        let log = Arc::clone(&self.log);
        let faults = self.faults.as_ref().map(Arc::clone);
        let gates = Arc::clone(&self.gates);
        let shared = Arc::clone(&self.shared);
        let gate_wait = self.gate_wait;
        async move {
            if let Some(gate) = &gates.park {
                gate.wait_within(gate_wait).await;
            }
            if !cfg.capabilities.can_park {
                return Err(EngineError::Unsupported("park"));
            }
            if let Some(err) = faults.as_ref().and_then(|f| f.take(FaultOp::Park)) {
                return Err(err);
            }
            {
                let mut state = lock(&shared.state);
                if !state.up {
                    return Err(EngineError::Died { note: note(&cfg) });
                }
                state.parked = true;
                state.asleep = true;
            }
            lock(&shared.counters).parks += 1;
            log.push(LogEvent::Park {
                model: cfg.model.clone(),
            });
            Ok(Parked {
                ram_mib: cfg.ram,
                footprint_mib: cfg.footprint.clone(),
            })
        }
    }

    /// Python: `ParkedEngine.wake` — raises `WakeBlocked` until `wake_ok`,
    /// the engine untouched and still asleep; then records `("wake", name)`.
    fn wake(&self, free_mib: &[(u32, u64)]) -> impl Future<Output = EngineResult<()>> + Send {
        let cfg = Arc::clone(&self.cfg);
        let log = Arc::clone(&self.log);
        let faults = self.faults.as_ref().map(Arc::clone);
        let gates = Arc::clone(&self.gates);
        let shared = Arc::clone(&self.shared);
        let gate_wait = self.gate_wait;
        let free = free_mib.to_vec();
        async move {
            if let Some(gate) = &gates.wake {
                gate.wait_within(gate_wait).await;
            }
            if !cfg.capabilities.can_park {
                return Err(EngineError::Unsupported("wake"));
            }
            if let Some(err) = faults.as_ref().and_then(|f| f.take(FaultOp::Wake)) {
                return Err(err);
            }
            let (parked, blocked) = {
                let state = lock(&shared.state);
                (state.parked, state.wake_blocked)
            };
            if !parked {
                return Err(EngineError::Unsupported("wake"));
            }
            if blocked {
                let card = cfg.footprint.first().map_or(0, |(card, _)| *card);
                let need = cfg
                    .footprint
                    .iter()
                    .find(|(c, _)| *c == card)
                    .map_or(cfg.ram.unwrap_or(0), |(_, m)| *m);
                let free_on = free.iter().find(|(c, _)| *c == card).map_or(0, |(_, m)| *m);
                return Err(EngineError::WakeBlocked {
                    card,
                    need_mib: need,
                    free_mib: free_on,
                });
            }
            {
                let mut state = lock(&shared.state);
                state.parked = false;
                state.asleep = false;
            }
            lock(&shared.counters).wakes += 1;
            log.push(LogEvent::Wake {
                model: cfg.model.clone(),
            });
            Ok(())
        }
    }

    /// Python: `ProcessEngine.discard` — `ParkedEngine.discard` records
    /// `("evict", name)` then ends; `ParkEngine.discard` only records.
    fn evict(&self) -> impl Future<Output = EngineResult<()>> + Send {
        let cfg = Arc::clone(&self.cfg);
        let log = Arc::clone(&self.log);
        let faults = self.faults.as_ref().map(Arc::clone);
        let shared = Arc::clone(&self.shared);
        async move {
            if let Some(err) = faults.as_ref().and_then(|f| f.take(FaultOp::Evict)) {
                return Err(err);
            }
            {
                let mut state = lock(&shared.state);
                state.parked = false;
                state.asleep = false;
                if cfg.evict_ends {
                    state.up = false;
                }
            }
            lock(&shared.counters).evicts += 1;
            log.push(LogEvent::Evict {
                model: cfg.model.clone(),
            });
            if cfg.evict_ends {
                log.push(LogEvent::End {
                    model: cfg.model.clone(),
                });
            }
            Ok(())
        }
    }

    /// Python: `SleepyEngine.sleep` (`serve/tests/test_sleep.py`) counts and
    /// sleeps; `SwapEngine.can_sleep()` is False: "unsupported".
    fn sleep(&self) -> impl Future<Output = EngineResult<()>> + Send {
        let cfg = Arc::clone(&self.cfg);
        let log = Arc::clone(&self.log);
        let faults = self.faults.as_ref().map(Arc::clone);
        let shared = Arc::clone(&self.shared);
        async move {
            if !cfg.capabilities.can_sleep {
                return Err(EngineError::Unsupported("sleep"));
            }
            if let Some(err) = faults.as_ref().and_then(|f| f.take(FaultOp::Sleep)) {
                return Err(err);
            }
            {
                let mut state = lock(&shared.state);
                if !state.up {
                    return Err(EngineError::Died { note: note(&cfg) });
                }
                state.asleep = true;
            }
            lock(&shared.counters).sleeps += 1;
            log.push(LogEvent::Sleep {
                model: cfg.model.clone(),
            });
            Ok(())
        }
    }

    /// Python: `SleepyEngine.wake` — an engine that was put to sleep wakes.
    fn wake_from_sleep(&self) -> impl Future<Output = EngineResult<()>> + Send {
        let cfg = Arc::clone(&self.cfg);
        let log = Arc::clone(&self.log);
        let faults = self.faults.as_ref().map(Arc::clone);
        let gates = Arc::clone(&self.gates);
        let shared = Arc::clone(&self.shared);
        let gate_wait = self.gate_wait;
        async move {
            if let Some(gate) = &gates.wake {
                gate.wait_within(gate_wait).await;
            }
            if let Some(err) = faults.as_ref().and_then(|f| f.take(FaultOp::Wake)) {
                return Err(err);
            }
            let (asleep, blocked) = {
                let state = lock(&shared.state);
                (state.asleep, state.wake_blocked)
            };
            if !asleep {
                return Err(EngineError::Unsupported("wake"));
            }
            if blocked {
                return Err(EngineError::WakeBlocked {
                    card: cfg.footprint.first().map_or(0, |(c, _)| *c),
                    need_mib: cfg.ram.unwrap_or(0),
                    free_mib: 0,
                });
            }
            lock(&shared.state).asleep = false;
            lock(&shared.counters).wakes += 1;
            log.push(LogEvent::Wake {
                model: cfg.model.clone(),
            });
            Ok(())
        }
    }

    fn capabilities(&self) -> Capabilities {
        self.cfg.capabilities.clone()
    }

    fn death_note(&self) -> Option<String> {
        self.cfg.death.clone()
    }

    fn weights_bytes(&self) -> Option<u64> {
        self.cfg.weights_bytes
    }

    fn launch_fingerprint(&self) -> String {
        self.cfg.fingerprint.clone()
    }
}

/// The death note of an engine found down (Python's `death_note()` fallback).
fn note(cfg: &Config) -> String {
    cfg.death
        .clone()
        .unwrap_or_else(|| "the engine is not running".to_string())
}

/// Builder switches of a [`FakeBackend`]; each is the switch that turns the
/// backend into one of the Python fake engines.
#[derive(Debug)]
pub struct FakeBackendBuilder {
    cfg: Config,
    log: Option<Arc<FakeLog>>,
    faults: Option<Arc<FaultInjector>>,
    gates: Gates,
    gate_wait: Duration,
}

impl FakeBackendBuilder {
    /// Share one event log across a test's fakes (Python's `self.events`).
    #[must_use]
    pub fn log(mut self, log: Arc<FakeLog>) -> Self {
        self.log = Some(log);
        self
    }

    /// Attach the one-shot fault injector (`mock.Mock(side_effect=..)`).
    #[must_use]
    pub fn faults(mut self, faults: Arc<FaultInjector>) -> Self {
        self.faults = Some(faults);
        self
    }

    /// `restart` holds on this gate until released (`SwapEngine.hold_start` +
    /// `gate`, `GatedEngine.go`).
    #[must_use]
    pub fn gate_start(mut self, gate: Arc<Gate>) -> Self {
        self.gates.start = Some(gate);
        self
    }

    /// `unload` holds on this gate until released (the held end of
    /// `serve/tests/test_router.py:1351`).
    #[must_use]
    pub fn gate_unload(mut self, gate: Arc<Gate>) -> Self {
        self.gates.unload = Some(gate);
        self
    }

    /// `park` holds on this gate until released (a RAM-room test inspects the
    /// books while the sleep runs, `serve/tests/test_parking.py`).
    #[must_use]
    pub fn gate_park(mut self, gate: Arc<Gate>) -> Self {
        self.gates.park = Some(gate);
        self
    }

    /// `wake`/`wake_from_sleep` hold on this gate until released
    /// (`GatedEngine.wake`).
    #[must_use]
    pub fn gate_wake(mut self, gate: Arc<Gate>) -> Self {
        self.gates.wake = Some(gate);
        self
    }

    /// Override the bounded gate wait (only for testing the bound itself).
    #[must_use]
    pub fn gate_wait(mut self, wait: Duration) -> Self {
        self.gate_wait = wait;
        self
    }

    /// `fail`: the start records and raises `EngineStartError` without coming
    /// up (`SwapEngine.fail`).
    #[must_use]
    pub fn fail_start(mut self, msg: &str) -> Self {
        self.cfg.fail_start = Some(msg.to_string());
        self
    }

    /// `UpThenFail`/`StuckEngine`: the process is running when the start
    /// raises.
    #[must_use]
    pub fn fail_start_after_spawn(mut self, msg: &str) -> Self {
        self.cfg.fail_start_after_spawn = Some(msg.to_string());
        self
    }

    /// `StuckEngine.unload`: raises `EngineStuck` every time.
    #[must_use]
    pub fn unload_stuck(mut self) -> Self {
        self.cfg.unload_stuck = true;
        self
    }

    /// `NoUnload`: no `unload` at all — a hold over it fails "stuck".
    #[must_use]
    pub fn can_unload(mut self, yes: bool) -> Self {
        self.cfg.capabilities.can_unload = yes;
        self
    }

    /// `ParkEngine`/`ParkedEngine`: the engine can be parked.
    #[must_use]
    pub fn can_park(mut self, yes: bool) -> Self {
        self.cfg.capabilities.can_park = yes;
        self
    }

    /// `SleepyEngine.can_sleep()` (`SwapEngine.can_sleep()` is False).
    #[must_use]
    pub fn can_sleep(mut self, yes: bool) -> Self {
        self.cfg.capabilities.can_sleep = yes;
        self
    }

    /// The model has a vision sidecar (`FakeEncoder`,
    /// `serve/tests/test_router.py`).
    #[must_use]
    pub fn vision(mut self, yes: bool) -> Self {
        self.cfg.capabilities.vision = yes;
        self
    }

    /// The slots the READY answers carry (`serve/engine/slots.py`).
    #[must_use]
    pub fn slots(mut self, slots: u32) -> Self {
        self.cfg.slots = slots;
        self
    }

    /// The context size the READY answers carry (`SwapEngine.max_context`).
    #[must_use]
    pub fn max_context(mut self, ctx: u32) -> Self {
        self.cfg.max_context = ctx;
        self
    }

    /// The `INFO` map (Python `engine.info`).
    #[must_use]
    pub fn info(mut self, info: BTreeMap<String, String>) -> Self {
        self.cfg.info = info;
        self
    }

    /// The weights size in bytes, or `None` when unknown.
    #[must_use]
    pub fn weights_bytes(mut self, bytes: impl Into<Option<u64>>) -> Self {
        self.cfg.weights_bytes = bytes.into();
        self
    }

    /// The launch fingerprint (Python's `replica.spawn` identity).
    #[must_use]
    pub fn launch_fingerprint(mut self, fp: impl Into<String>) -> Self {
        self.cfg.fingerprint = fp.into();
        self
    }

    /// The `death_note()`, or `None` (`ProcessEngine.death_note`).
    #[must_use]
    pub fn death_note(mut self, note: impl Into<Option<&'static str>>) -> Self {
        self.cfg.death = note.into().map(str::to_string);
        self
    }

    /// The RAM a parked engine holds, `None` for the unmeasured engine of
    /// `serve/tests/test_parking.py` (`held_mib()` answering `None`).
    #[must_use]
    pub fn ram_mib(mut self, mib: impl Into<Option<u64>>) -> Self {
        self.cfg.ram = mib.into();
        self
    }

    /// The per-card VRAM a parked engine gave back (`engine.parked`,
    /// `vram.process_by_gpu`).
    #[must_use]
    pub fn footprint(mut self, footprint: Vec<(u32, u64)>) -> Self {
        self.cfg.footprint = footprint;
        self
    }

    /// `ParkedEngine.discard` ends after the evict; `ParkEngine.discard`
    /// only records (this switch is `false` there).
    #[must_use]
    pub fn evict_ends(mut self, yes: bool) -> Self {
        self.cfg.evict_ends = yes;
        self
    }

    /// `ParkedEngine.wake_ok` starts `False`: every wake raises `WakeBlocked`
    /// until [`FakeBackend::release_wake`].
    #[must_use]
    pub fn wake_blocked(mut self, yes: bool) -> Self {
        self.cfg.wake_blocked = yes;
        self
    }

    /// Replace the whole capability set.
    #[must_use]
    pub fn capabilities(mut self, caps: Capabilities) -> Self {
        self.cfg.capabilities = caps;
        self
    }

    /// Build the backend.
    #[must_use]
    pub fn build(self) -> FakeBackend {
        let wake_blocked = self.cfg.wake_blocked;
        FakeBackend {
            cfg: Arc::new(self.cfg),
            log: self.log.unwrap_or_else(FakeLog::new),
            faults: self.faults,
            gates: Arc::new(self.gates),
            gate_wait: self.gate_wait,
            shared: Arc::new(Shared {
                state: Mutex::new(State {
                    wake_blocked,
                    ..State::default()
                }),
                counters: Mutex::new(Counters::default()),
                generating: AtomicUsize::new(0),
            }),
        }
    }
}
