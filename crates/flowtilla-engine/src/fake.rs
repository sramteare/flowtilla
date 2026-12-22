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

// The fake's whole job is state shared between a test's tasks (a router test
// reads the counters while an operation is in flight), so it needs locks the
// shipped code may not use. The workspace-wide ban of `clippy.toml` targets
// the router's state ownership (plan §7.4); the fake is test support.
#![allow(clippy::disallowed_types)]

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use tokio::sync::Notify;

use crate::backend::{
    Backend, CacheFigures, Exit, Generation, Health, LaunchSpec, ParkCheck, ParkOutcome, Parked, Ready, SlotRow,
    SlotTable, SpawnReport, Spawned, TraceDump,
};
use crate::basalt::wire::CacheValue;
use crate::capabilities::Capabilities;
use crate::fake_api::{FakeLog, FaultInjector, FaultOp, Gate, LogEvent, GATE_WAIT_S};
use crate::generate::{channel, FinishReason, GenRequest, GenStream, Lease, Producer, Prompt, Timings, Usage};
use crate::outcome::{EngineError, EngineResult, ShortCard};
use crate::shaping::CTX_SLACK;

/// The configured behaviours of one [`FakeBackend`].
// The bools are the switches that select a Python fake engine (`up` flags of
// `SwapEngine`, `NoUnload`, `ParkEngine`, `ParkedEngine`); they do not form
// states.
#[allow(clippy::struct_excessive_bools)]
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
    wake_holders: Vec<String>,
    ram: Option<u64>,
    footprint: Vec<(u32, u64)>,
    evict_ends: bool,
    sidecar: Option<u32>,
    die_after_ready: bool,
    vram_used: Vec<(u32, u64)>,
    load_status: BTreeMap<String, String>,
    /// The scripted reply a generation answers with, token by token.
    reply: Vec<String>,
    /// What the generations say about the prompt count (IR-11).
    count: FakeCount,
    /// The scripted answer of `Backend::slots` (TG1b-1 round 2, hook 2).
    slots_answer: FakeSlots,
    /// The queue depth `Backend::slot_table` reports (TG1b-1 round 4).
    queue_depth: Option<u32>,
    /// The scripted answer of `Backend::trace` (P4.11); `None` keeps the
    /// trait default (`Unsupported("trace")`).
    trace_answer: Option<FakeTrace>,
    /// The scripted answer of `Backend::clear_cache`; `None` keeps the trait
    /// default (`Unsupported("clear_cache")`).
    cache_answer: Option<FakeCache>,
    /// The scripted answer of `Backend::forward`; `None` keeps the trait
    /// default (`Unsupported("forward")`).
    forward: Option<FakeForward>,
}

/// What the fake answers when the router forwards an operation to it
/// (P6.10 slice 2a, beyond parity).
#[derive(Clone, Debug)]
pub enum FakeForward {
    /// Answer with this status and body, unchanged.
    Reply { status: u16, body: Vec<u8> },
    /// Answer with this status, `Content-Type` and body, unchanged (P6.10 slice 2b).
    ReplyTyped {
        status: u16,
        content_type: String,
        body: Vec<u8>,
    },
    /// Fail the forwarded operation as a dead engine, with this note.
    Dies(String),
}

/// What the fake's `Backend::slots` answers (TG1b-1 round 2, hook 2): the
/// scripted slot table a test drives the `/slots` read with.
#[derive(Clone, Debug)]
pub enum FakeSlots {
    /// The engine has no slot table: `EngineError::Unsupported("slots")`,
    /// exactly the trait default, so every existing test keeps its behaviour.
    Unsupported,
    /// The engine answers these rows.
    Rows(Vec<SlotRow>),
    /// The engine answers the read with an error: `EngineError::Failed` (the
    /// variant a failed engine read uses - the engine is alive and answered
    /// *this* read with an error), carrying the message.
    Fail(String),
    /// The engine has no standing session: `EngineError::Died` carrying the
    /// note - the answer of a backend whose session task is not running, the
    /// cold/loading/exited replica (`BasaltBackend::slots_engine` answers
    /// `NOT_SENT` for it, `crates/flowtilla-engine/src/basalt/backend/session_wiring.rs`).
    Died(String),
    /// The read never resolves (`std::future::pending()`): a hung engine.
    Hang,
}

/// IR-11: what the fake's generations say about the prompt count, before any token.
///
/// Python: `primed` (`basalt @ 0db0a4faa`, `serve/prompt.py` 136-162) - the stream
/// waits for the engine's prompt count, and the count can refuse the request.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum FakeCount {
    /// Say nothing (an engine that cannot tell) - the default, today's behaviour.
    #[default]
    Skip,
    /// Send `Counted { prompt_tokens }` before the first token.
    Sent(u32),
    /// Refuse at the count: `Error(Failed { status: Some(400), kind: "invalid_request_error", .. })` with
    /// Python's `overflow_error` message (`basalt @ 0db0a4faa, serve/prompt.py 22-29`) carrying the
    /// request's own prompt length and cap, no Counted, no token.
    Refuse,
}

/// What the fake's `Backend::trace` answers (P4.11): the flight-recorder
/// dump a test drives `POST /v1/trace` with. Unset (the builder's default)
/// keeps the trait default, `Unsupported("trace")`.
#[derive(Clone, Debug)]
pub enum FakeTrace {
    /// The engine writes the dump at `path`.
    Path(String),
    /// The engine refuses the dump with `message` (`TRACE ERR <why>`).
    Refused(String),
    /// The dump never resolves (`std::future::pending()`): a hung engine.
    Hang,
    /// The dump answers with this engine error verbatim.
    Error(EngineError),
}

/// What the fake's `Backend::clear_cache` answers: the conversation-cache
/// figures a test drives the cache-clear operation with. Unset (the builder's
/// default) keeps the trait default, `Unsupported("clear_cache")`.
#[derive(Clone, Debug)]
pub enum FakeCache {
    /// The engine returns these cache figures.
    Figures(Vec<(String, CacheValue)>),
    /// The engine refuses the clear with `message` (`CACHE ERR <why>`).
    Refused(String),
    /// The answer never resolves (`std::future::pending()`): a hung engine.
    Hang,
    /// The answer is this engine error verbatim.
    Error(EngineError),
}

/// The lifecycle state of one [`FakeBackend`].
// The bools are the Python fake engine's own flags (`up`, `asleep`, `wake_ok`,
// `ended`) plus the cache bookkeeping; they do not form states.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Default)]
struct State {
    up: bool,
    parked: bool,
    asleep: bool,
    wake_blocked: bool,
    dead: bool,
    pid: Option<u32>,
    generation: Generation,
    load_status: BTreeMap<String, String>,
    /// The last VRAM reserve the engine was asked to keep free (task A10: the
    /// figure a router test reads back, in the place of the Python's mock call).
    #[allow(clippy::option_option)] // None: never asked; Some(None): bare VRAM; Some(Some): a figure.
    vram_reserve: Option<Option<u64>>,
    /// The last request this engine accepted: the request copy a test reads
    /// back to check the request's fields reach the engine whole (P0a round 3:
    /// `Sampling` carries every sampling word the Python service forwards).
    last_request: Option<GenRequest>,
    /// The last forwarded operation: its path, content type and body
    /// (P6.10 slice 2a, beyond parity).
    last_forward: Option<(String, String, Vec<u8>)>,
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
    vrams: usize,
}

/// The gates of one [`FakeBackend`], one per held operation.
#[derive(Debug, Default)]
struct Gates {
    start: Option<Arc<Gate>>,
    unload: Option<Arc<Gate>>,
    park: Option<Arc<Gate>>,
    wake: Option<Arc<Gate>>,
    /// A generation holds here before its first token: the Python's
    /// `SwapEngine.release` event, which holds every reply until a test sets it
    /// (`serve/tests/test_router.py` L60-64, L82-88).
    generate: Option<Arc<Gate>>,
}

/// The mutable core, shared so the returned futures own their access.
#[derive(Debug)]
struct Shared {
    state: Mutex<State>,
    counters: Mutex<Counters>,
    generating: AtomicUsize,
    death: Notify,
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
                capabilities: Capabilities::new().with_can_unload(true),
                weights_bytes: None,
                fingerprint: format!("fake/{model}"),
                death: None,
                fail_start: None,
                fail_start_after_spawn: None,
                unload_stuck: false,
                wake_blocked: false,
                wake_holders: vec!["another program".to_string()],
                ram: None,
                footprint: Vec::new(),
                evict_ends: true,
                sidecar: None,
                die_after_ready: false,
                vram_used: Vec::new(),
                load_status: BTreeMap::new(),
                reply: default_reply(model),
                count: FakeCount::default(),
                slots_answer: FakeSlots::Unsupported,
                queue_depth: None,
                trace_answer: None,
                cache_answer: None,
                forward: None,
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

    /// The generation of the last start, as the router gave it.
    #[must_use]
    pub fn generation(&self) -> Generation {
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

    /// The last VRAM reserve the engine was asked to keep free, MiB (task A10:
    /// what `Backend::vram` applied, in the place of the Python's
    /// `engine.vram` mock call). `None` where none was applied.
    #[must_use]
    pub fn vram_reserve_applied(&self) -> Option<Option<u64>> {
        self.lock_state().vram_reserve
    }

    /// How many `vram` calls the engine took (`Backend::vram`).
    #[must_use]
    pub fn vram_calls(&self) -> usize {
        self.lock_counters().vrams
    }

    /// The requests inside the engine (`SwapEngine.generating`).
    #[must_use]
    pub fn generating(&self) -> usize {
        self.shared.generating.load(Ordering::SeqCst)
    }

    /// The last request this engine accepted, as it reached the engine: the
    /// copy a test reads back to check the request's fields ride whole (P0a
    /// round 3: `Sampling`'s `top_k`, `seed`, `penalty_last_n` and `extra`).
    /// `None` before the first accepted request.
    #[must_use]
    pub fn last_request(&self) -> Option<GenRequest> {
        self.lock_state().last_request.clone()
    }

    /// The last forwarded operation's path, content type and body, as it
    /// reached the engine; `None` before the first forwarded operation.
    #[must_use]
    pub fn last_forward(&self) -> Option<(String, String, Vec<u8>)> {
        self.lock_state().last_forward.clone()
    }

    /// A request reaches the engine: counts up and records `("gen", model)`
    /// (Python `SwapEngine.generate`).
    pub fn begin_generate(&self) {
        note_gen(&self.shared, &self.cfg, &self.log);
    }

    /// A request leaves the engine: counts down and records `("done", model)`
    /// (Python `SwapEngine.generate`'s `finally`).
    pub fn end_generate(&self) {
        note_done(&self.shared, &self.cfg, &self.log);
    }

    /// The VRAM this engine's process uses per card while it is loaded —
    /// what the router's card checks see (Python `vram.process_mib(pid)`).
    /// Empty while the engine is down.
    #[must_use]
    pub fn vram_used(&self) -> Vec<(u32, u64)> {
        if self.is_up() {
            self.cfg.vram_used.clone()
        } else {
            Vec::new()
        }
    }

    /// The load's progress figures (`{"percent": "42", "gib": "12.3"}`,
    /// Python `Service.load_status`, `SwapEngine.load_status`).
    #[must_use]
    pub fn load_status(&self) -> BTreeMap<String, String> {
        self.lock_state().load_status.clone()
    }

    /// Set the load's progress figures mid-load (a test drives the load's
    /// steps between its checks).
    pub fn set_load_status(&self, status: BTreeMap<String, String>) {
        self.lock_state().load_status = status;
    }

    /// End the process now, as a kill would: `exited` resolves and the death
    /// note applies (Python killing a stuck or retired engine).
    pub fn kill_now(&self) {
        die_now(&self.shared, &self.cfg, &self.log);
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
    /// `UpThenFail`/`StuckEngine` stay up while raising. The generation is
    /// the router's and is echoed; the pid tree lists the sidecar like
    /// `Router._own_pids` (`serve/router.py` L277-287).
    fn start(
        &self,
        spec: &LaunchSpec,
        generation: Generation,
        mut on_spawn: SpawnReport,
    ) -> impl Future<Output = EngineResult<Ready>> + Send {
        let cfg = Arc::clone(&self.cfg);
        let log = Arc::clone(&self.log);
        let faults = self.faults.as_ref().map(Arc::clone);
        let gates = Arc::clone(&self.gates);
        let shared = Arc::clone(&self.shared);
        let gate_wait = self.gate_wait;
        let cards = spec.cards.clone();
        async move {
            if let Some(gate) = &gates.start {
                if gate.wait_within(gate_wait).await.is_err() {
                    return Err(EngineError::TimedOut {
                        op: "start",
                        after_s: gate_wait.as_secs(),
                    });
                }
            }
            log.push(LogEvent::Start {
                model: cfg.model.clone(),
                cards,
            });
            lock(&shared.counters).starts += 1;
            let spawned = {
                let mut state = lock(&shared.state);
                state.generation = generation;
                state.dead = false;
                let main = log.next_pid();
                let mut pids = vec![main];
                if let Some(side) = cfg.sidecar {
                    pids.push(side);
                }
                state.pid = Some(main);
                Spawned { pids, generation }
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
            if cfg.die_after_ready {
                die_now(&shared, &cfg, &log);
                return Ok(Ready {
                    slots: cfg.slots,
                    max_context: cfg.max_context,
                    info: cfg.info.clone(),
                    capabilities: None,
                });
            }
            Ok(Ready {
                slots: cfg.slots,
                max_context: cfg.max_context,
                info: cfg.info.clone(),
                capabilities: None,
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
                if gate.wait_within(gate_wait).await.is_err() {
                    return Err(EngineError::TimedOut {
                        op: "unload",
                        after_s: gate_wait.as_secs(),
                    });
                }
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
                state.dead = true;
            }
            shared.death.notify_waiters();
            lock(&shared.counters).unloads += 1;
            log.push(LogEvent::End {
                model: cfg.model.clone(),
            });
            Ok(())
        }
    }

    /// Python: `ParkEngine.sleep` (`serve/tests/test_parking.py`) records the
    /// sleep; the RAM check between the cache coming down and the checkpoint
    /// can refuse, and then the VRAM goes back and the engine is as it was
    /// (`serve/engine/process.py` L793-800). A `SwapEngine` cannot park at
    /// all: "unsupported".
    fn park(&self, fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        let cfg = Arc::clone(&self.cfg);
        let log = Arc::clone(&self.log);
        let faults = self.faults.as_ref().map(Arc::clone);
        let gates = Arc::clone(&self.gates);
        let shared = Arc::clone(&self.shared);
        let gate_wait = self.gate_wait;
        async move {
            if let Some(gate) = &gates.park {
                if gate.wait_within(gate_wait).await.is_err() {
                    return Err(EngineError::TimedOut {
                        op: "park",
                        after_s: gate_wait.as_secs(),
                    });
                }
            }
            if !cfg.capabilities.can_park {
                return Err(EngineError::Unsupported("park"));
            }
            if let Some(err) = faults.as_ref().and_then(|f| f.take(FaultOp::Park)) {
                return Err(err);
            }
            {
                let state = lock(&shared.state);
                if !state.up {
                    return Err(EngineError::Died { note: exit_note(&cfg) });
                }
            }
            let parked = Parked {
                ram_mib: cfg.ram,
                footprint_mib: cfg.footprint.clone(),
            };
            if !fits(parked.clone()) {
                log.push(LogEvent::ParkRefused {
                    model: cfg.model.clone(),
                });
                return Ok(ParkOutcome::Refused);
            }
            {
                let mut state = lock(&shared.state);
                state.parked = true;
                state.asleep = true;
            }
            lock(&shared.counters).parks += 1;
            log.push(LogEvent::Park {
                model: cfg.model.clone(),
            });
            Ok(ParkOutcome::Parked(parked))
        }
    }

    /// Python: `ParkedEngine.wake` — raises `WakeBlocked` naming every short
    /// card until `wake_ok` (`Service._wake_vram_check`,
    /// `serve/service.py` L814-832), the engine untouched and still asleep;
    /// then records `("wake", name)`.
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
                if gate.wait_within(gate_wait).await.is_err() {
                    return Err(EngineError::TimedOut {
                        op: "wake",
                        after_s: gate_wait.as_secs(),
                    });
                }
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
                return Err(EngineError::WakeBlocked {
                    short: short_cards(&cfg, &cfg.wake_holders.clone(), &free),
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
                    state.dead = true;
                }
            }
            if cfg.evict_ends {
                shared.death.notify_waiters();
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
    /// sleeps, its `fits` able to answer "no RAM" (`serve/service.py`);
    /// `SwapEngine.can_sleep()` is False: "unsupported".
    fn sleep(&self, fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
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
                let state = lock(&shared.state);
                if !state.up {
                    return Err(EngineError::Died { note: exit_note(&cfg) });
                }
            }
            let measured = Parked {
                ram_mib: cfg.ram,
                footprint_mib: cfg.footprint.clone(),
            };
            if !fits(measured) {
                log.push(LogEvent::ParkRefused {
                    model: cfg.model.clone(),
                });
                return Ok(ParkOutcome::Refused);
            }
            {
                let mut state = lock(&shared.state);
                state.asleep = true;
            }
            lock(&shared.counters).sleeps += 1;
            log.push(LogEvent::Sleep {
                model: cfg.model.clone(),
            });
            Ok(ParkOutcome::Slept)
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
                if gate.wait_within(gate_wait).await.is_err() {
                    return Err(EngineError::TimedOut {
                        op: "wake",
                        after_s: gate_wait.as_secs(),
                    });
                }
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
                    short: short_cards(&cfg, &cfg.wake_holders.clone(), &[]),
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

    /// Python: `ProcessEngine.vram` (`serve/engine/process.py` L778-781) - the
    /// `VRAM [mib]` command resizes the expert cache; the fake records the
    /// figure so a router test can read it back (task A10, in the place of the
    /// Python's `engine.vram` mock call). The `_vram_command` `alive()` check
    /// (L831-833) is the `up` gate below, and an engine without the capability
    /// is the Python's engine without the method, which `serve/service.py`
    /// skips (L523, L534, L806).
    fn vram(&self, reserve_mib: Option<u64>) -> impl Future<Output = EngineResult<()>> + Send {
        let cfg = Arc::clone(&self.cfg);
        let shared = Arc::clone(&self.shared);
        async move {
            if !cfg.capabilities.can_vram {
                return Err(EngineError::Unsupported("vram"));
            }
            {
                let state = lock(&shared.state);
                if !state.up {
                    return Err(EngineError::Died { note: exit_note(&cfg) });
                }
            }
            lock(&shared.state).vram_reserve = Some(reserve_mib);
            lock(&shared.counters).vrams += 1;
            Ok(())
        }
    }

    /// The scripted flight-recorder dump (P4.11): [`FakeTrace`] says what
    /// `Backend::trace` answers. Unset keeps the trait default
    /// (`Unsupported("trace")`) - the Python's `hasattr` check first - and a
    /// scripted answer on an engine that is not up is the Python's
    /// `alive()` check: `Died` with "the engine is not running".
    fn trace(&self) -> impl Future<Output = EngineResult<TraceDump>> + Send {
        let cfg = Arc::clone(&self.cfg);
        let shared = Arc::clone(&self.shared);
        async move {
            let Some(answer) = &cfg.trace_answer else {
                return Err(EngineError::Unsupported("trace"));
            };
            if !lock(&shared.state).up {
                return Err(EngineError::Died {
                    note: "the engine is not running".to_string(),
                });
            }
            match answer {
                FakeTrace::Path(path) => Ok(TraceDump { path: path.clone() }),
                FakeTrace::Refused(message) => Err(EngineError::Failed {
                    status: None,
                    kind: "invalid_request_error".to_string(),
                    message: message.clone(),
                }),
                FakeTrace::Hang => std::future::pending().await,
                FakeTrace::Error(err) => Err(err.clone()),
            }
        }
    }

    /// The scripted conversation-cache answer: [`FakeCache`] says what
    /// `Backend::clear_cache` answers. Unset keeps the trait default
    /// (`Unsupported("clear_cache")`) - the Python's `hasattr` check first - and a
    /// scripted answer on an engine that is not up is the Python's
    /// `alive()` check: `Died` with "the engine is not running".
    fn clear_cache(&self) -> impl Future<Output = EngineResult<CacheFigures>> + Send {
        let cfg = Arc::clone(&self.cfg);
        let shared = Arc::clone(&self.shared);
        async move {
            let Some(answer) = &cfg.cache_answer else {
                return Err(EngineError::Unsupported("clear_cache"));
            };
            if !lock(&shared.state).up {
                return Err(EngineError::Died {
                    note: "the engine is not running".to_string(),
                });
            }
            match answer {
                FakeCache::Figures(fields) => Ok(CacheFigures { fields: fields.clone() }),
                FakeCache::Refused(message) => Err(EngineError::Failed {
                    status: None,
                    kind: "invalid_request_error".to_string(),
                    message: message.clone(),
                }),
                FakeCache::Hang => std::future::pending().await,
                FakeCache::Error(err) => Err(err.clone()),
            }
        }
    }

    /// The fake's health: `Ready` while it is up, `Failed` with its death note
    /// once it has died, `Loading` before its first start (a fake has no
    /// starting state of its own: `start` either comes up or fails).
    fn health(&self) -> impl Future<Output = EngineResult<Health>> + Send {
        let cfg = Arc::clone(&self.cfg);
        let shared = Arc::clone(&self.shared);
        async move {
            let state = lock(&shared.state);
            if state.up {
                Ok(Health::Ready)
            } else if state.dead {
                Ok(Health::Failed(exit_note(&cfg)))
            } else {
                Ok(Health::Loading)
            }
        }
    }

    /// The fake tokenizes by bytes: each byte of the text is one token id
    /// (the mock's byte tokenizer, `docs/design.md` §5.5).
    fn tokenize(&self, text: &str) -> impl Future<Output = EngineResult<Vec<u32>>> + Send {
        let ids: Vec<u32> = text.bytes().map(u32::from).collect();
        std::future::ready(Ok(ids))
    }

    /// The fake detokenizes the inverse way: each id is one byte (an id past a
    /// byte is NUL), and the bytes are the text with replacement, as the
    /// engine's pipe is (`docs/design.md` §5.1).
    fn detokenize(&self, tokens: &[u32]) -> impl Future<Output = EngineResult<String>> + Send {
        let bytes: Vec<u8> = tokens.iter().map(|id| u8::try_from(*id).unwrap_or(0)).collect();
        std::future::ready(Ok(String::from_utf8_lossy(&bytes).into_owned()))
    }

    /// Forward an operation to the scripted answer (P6.10 slice 2a, beyond
    /// parity), recording the request exactly as it arrived.
    fn forward(
        &self,
        _lease: crate::generate::Lease,
        path: &str,
        content_type: &str,
        body: Vec<u8>,
    ) -> impl Future<Output = EngineResult<crate::backend::Forwarded>> + Send {
        self.lock_state().last_forward = Some((path.to_string(), content_type.to_string(), body));
        let answer = self.cfg.forward.clone();
        std::future::ready(match answer {
            Some(FakeForward::Reply { status, body }) => Ok(crate::backend::Forwarded {
                status,
                content_type: None,
                body,
            }),
            Some(FakeForward::ReplyTyped {
                status,
                content_type,
                body,
            }) => Ok(crate::backend::Forwarded {
                status,
                content_type: Some(content_type),
                body,
            }),
            Some(FakeForward::Dies(note)) => Err(EngineError::Died { note }),
            None => Err(EngineError::Unsupported("forward")),
        })
    }

    /// The scripted slot table (TG1b-1 round 2, hook 2): [`FakeSlots`] says
    /// what the engine answers [`Backend::slots`] with. The default
    /// [`FakeSlots::Unsupported`] is exactly the trait default, so a fake a
    /// test never scripts keeps answering `Err(Unsupported("slots"))`.
    fn slots(&self) -> impl Future<Output = EngineResult<Vec<SlotRow>>> + Send {
        let cfg = Arc::clone(&self.cfg);
        async move {
            match &cfg.slots_answer {
                FakeSlots::Unsupported => Err(EngineError::Unsupported("slots")),
                FakeSlots::Rows(rows) => Ok(rows.clone()),
                FakeSlots::Fail(message) => Err(EngineError::Failed {
                    status: None,
                    kind: "slots".to_string(),
                    message: message.clone(),
                }),
                FakeSlots::Died(note) => Err(EngineError::Died { note: note.clone() }),
                FakeSlots::Hang => std::future::pending().await,
            }
        }
    }

    /// The scripted slot table (TG1b-1 round 4): the rows `slots` answers,
    /// with the builder's queue depth.
    fn slot_table(&self) -> impl Future<Output = EngineResult<SlotTable>> + Send {
        let queue_depth = self.cfg.queue_depth;
        let rows = self.slots();
        async move { rows.await.map(|rows| SlotTable { rows, queue_depth }) }
    }

    /// Python: the worker's wait for its child: the fake's `exited` resolves
    /// as soon as the process is gone (died by itself, killed, or ended),
    /// once per process; a new start makes the next call wait again.
    fn exited(&self) -> impl Future<Output = Exit> + Send {
        let cfg = Arc::clone(&self.cfg);
        let shared = Arc::clone(&self.shared);
        async move {
            loop {
                let gone = {
                    let state = lock(&shared.state);
                    state.dead.then(|| Exit {
                        pid: state.pid.unwrap_or(0),
                        generation: state.generation,
                        note: exit_note(&cfg),
                    })
                };
                if let Some(exit) = gone {
                    return exit;
                }
                let _ = tokio::time::timeout(Duration::from_millis(10), shared.death.notified()).await;
            }
        }
    }

    /// Python: `SwapEngine.generate` (`serve/tests/test_router.py` L74-88) —
    /// records `("gen", name)`, counts the request, holds on the `release` gate
    /// and then yields the reply's tokens; the `finally` records
    /// `("done", name)` and drops the count.
    ///
    /// The lease is checked here and not by the caller: a lease of an older
    /// generation than the one this engine runs under is refused
    /// (`docs/design.md` §3.2: "a session refuses a lease of an older
    /// generation"), as is one for an engine that is not up.
    fn generate(&self, lease: Lease, request: GenRequest) -> impl Future<Output = EngineResult<GenStream>> + Send {
        let cfg = Arc::clone(&self.cfg);
        let log = Arc::clone(&self.log);
        let gates = Arc::clone(&self.gates);
        let shared = Arc::clone(&self.shared);
        let gate_wait = self.gate_wait;
        async move {
            {
                let mut state = lock(&shared.state);
                if !state.up {
                    return Err(EngineError::Died { note: exit_note(&cfg) });
                }
                if lease.generation < state.generation.0 {
                    return Err(EngineError::Died {
                        note: format!(
                            "the request's lease names generation {}, which this engine has left: it runs {}",
                            lease.generation, state.generation.0
                        ),
                    });
                }
                // The request copy a test reads back (`last_request`): every
                // field the request carries reaches the engine whole.
                state.last_request = Some(request.clone());
            }
            // Python: `self.events.append(("gen", self.name)); self.generating += 1`
            // happen before the `release` wait, so a held reply still counts as a
            // request inside the engine.
            note_gen(&shared, &cfg, &log);
            let (stream, producer) = channel();
            let tokens = cfg.reply.clone();
            let count = cfg.count.clone();
            let running = Arc::clone(&shared);
            let running_cfg = Arc::clone(&cfg);
            let running_log = Arc::clone(&log);
            let held = gates.generate.clone();
            tokio::spawn(async move {
                if let Some(gate) = &held {
                    if gate.wait_within(gate_wait).await.is_err() {
                        producer.error(EngineError::TimedOut {
                            op: "generate",
                            after_s: gate_wait.as_secs(),
                        });
                        note_done(&running, &running_cfg, &running_log);
                        producer.end();
                        return;
                    }
                }
                // IR-11: the count comes before any token, as `primed` reads
                // the engine's count before a stream's headers go out
                // (`serve/prompt.py` 136-162).
                if speak_of_the_count(&producer, &count, &request, running_cfg.max_context) {
                    note_done(&running, &running_cfg, &running_log);
                    producer.end();
                    return;
                }
                let mut capped = false;
                let mut stopped = false;
                // The tokens the `Done` reports as `completion_tokens` (the
                // Python's `DONE` line answers its own `generated` count,
                // `serve/engine/process.py` L750).
                let mut sent_tokens = 0_u32;
                for (count, token) in tokens.iter().enumerate() {
                    if producer.cancelled() {
                        stopped = true;
                        break;
                    }
                    // The decode step's scheduling point: a producer that never
                    // awaits hogs the runtime worker and outruns every reader on
                    // it, so the bounded channel would fill on replies longer
                    // than its capacity no matter how eager the reader is. The
                    // real engine decodes between tokens; this yields between
                    // tokens - which is what lets a test read a reply slower
                    // than it is produced, and a long reply be read whole.
                    tokio::task::yield_now().await;
                    let sent = u32::try_from(count).unwrap_or(u32::MAX);
                    if request.max_new > 0 && sent >= request.max_new {
                        capped = true;
                        break;
                    }
                    if producer.token(token).is_err() {
                        stopped = true;
                        break;
                    }
                    sent_tokens += 1;
                }
                let reason = if stopped {
                    FinishReason::Cancel
                } else if capped {
                    FinishReason::Length
                } else {
                    FinishReason::Stop
                };
                // The fake reports no prompt tokens (it never counts a prompt)
                // and no timings: the zeros of `Usage`/`Timings` stand for
                // what an engine has not measured.
                producer.done(
                    reason,
                    Usage {
                        prompt_tokens: 0,
                        completion_tokens: sent_tokens,
                        cached_tokens: 0,
                        // IR-2: no thinking here - the fake's reply is one block.
                        reasoning_tokens: 0,
                    },
                    Timings::default(),
                );
                // Python: the generator's `finally`, which runs for every way
                // out — the reply finished, the client went away, a `STOP`.
                note_done(&running, &running_cfg, &running_log);
                producer.end();
            });
            Ok(stream)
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

/// IR-11: what a generation says about the prompt count before its first
/// token, per the [`FakeCount`] knob. `true` means the request ended at the
/// count - a refusal - and no token follows.
fn speak_of_the_count(producer: &Producer, count: &FakeCount, request: &GenRequest, max_context: u32) -> bool {
    match count {
        FakeCount::Skip => false,
        FakeCount::Sent(prompt_tokens) => {
            let _ = producer.counted(*prompt_tokens);
            false
        }
        FakeCount::Refuse => {
            // F1: the words are Python's `overflow_error` (basalt @
            // 0db0a4faa, serve/prompt.py 22-29) with the request's own prompt
            // length and cap; `room` is Python's `ctx - CTX_SLACK - n` floored
            // at 0 (`max(0, room)`, serve/prompt.py 23, 26).
            let prompt_tokens = fake_prompt_len(&request.input);
            let max_new = request.max_new;
            let room = (i64::from(max_context) - CTX_SLACK - i64::from(prompt_tokens)).max(0);
            producer.error(EngineError::Failed {
                status: Some(400),
                kind: "invalid_request_error".to_string(),
                message: format!(
                    "request exceeds the context window: prompt ({prompt_tokens} tokens) + max tokens \
                     ({max_new}) exceeds the context ({max_context}); requests are never truncated. Send a \
                     smaller max_tokens (at most {room} here), or start the server with --fit-max-tokens \
                     (or set \"fit-max-tokens\": true in the \"engine\" section or a model entry of the \
                     --config file) to shorten it to the room left"
                ),
            });
            true
        }
    }
}

/// The prompt's length in the tokens the fake counts: ids count themselves
/// (Python settles on `len(ids)` for an ids prompt, `serve/prompt.py`
/// 115-117), text counts one token per UTF-8 byte (the `ByteTokenizer`
/// convention, "ids 0..=255 are single UTF-8 bytes",
/// `flowtilla_models::byte_tok`), and messages the fake cannot render count
/// as nothing - the same honesty as the `Done`'s `prompt_tokens: 0`.
fn fake_prompt_len(input: &Prompt) -> u32 {
    match input {
        Prompt::Tokens(ids) => u32::try_from(ids.len()).unwrap_or(u32::MAX),
        Prompt::Text(text) => u32::try_from(text.len()).unwrap_or(u32::MAX),
        Prompt::Messages(_) => 0,
    }
}

/// A request reaches the engine: count it and record `("gen", model)`
/// (Python `SwapEngine.generate`), from a future that owns its access.
fn note_gen(shared: &Arc<Shared>, cfg: &Arc<Config>, log: &Arc<FakeLog>) {
    shared.generating.fetch_add(1, Ordering::SeqCst);
    log.push(LogEvent::Gen {
        model: cfg.model.clone(),
    });
}

/// A request leaves the engine: uncount it and record `("done", model)`
/// (Python `SwapEngine.generate`'s `finally`), from a future that owns its
/// access.
fn note_done(shared: &Arc<Shared>, cfg: &Arc<Config>, log: &Arc<FakeLog>) {
    shared.generating.fetch_sub(1, Ordering::SeqCst);
    log.push(LogEvent::Done {
        model: cfg.model.clone(),
    });
}

/// The reply a [`FakeBackend`] answers a generation with when a test scripts
/// none: a fixed text in a few tokens, so the router tests can read the answer
/// back without a real engine.
///
/// Python: `SwapEngine`'s `MockEngine(tok, reply or f"Thinking.</think>answer of {name}")`
/// (`serve/tests/test_router.py` L44) — the fake's own words, in the shape the
/// router tests assert on (`answer of A`).
fn default_reply(model: &str) -> Vec<String> {
    vec![
        "Thinking.".to_string(),
        "</think>".to_string(),
        "answer of ".to_string(),
        model.to_string(),
    ]
}

/// End the process once, record it and wake any `exited` waiter (the `die`
/// half, usable from an associated future that owns its access).
fn die_now(shared: &Arc<Shared>, cfg: &Arc<Config>, log: &Arc<FakeLog>) {
    let first = {
        let mut state = lock(&shared.state);
        if state.dead {
            false
        } else {
            state.dead = true;
            state.up = false;
            state.parked = false;
            state.asleep = false;
            true
        }
    };
    if first {
        log.push(LogEvent::Died {
            model: cfg.model.clone(),
        });
        shared.death.notify_waiters();
    }
}

/// The death note of an engine found down (Python's `death_note()` fallback).
fn exit_note(cfg: &Config) -> String {
    cfg.death
        .clone()
        .unwrap_or_else(|| "the engine is not running".to_string())
}

/// The cards of `cfg.footprint` with less free than the parked state needs
/// (Python's `short` map, `serve/service.py` L814-832).
fn short_cards(cfg: &Config, holders: &[String], free_mib: &[(u32, u64)]) -> Vec<ShortCard> {
    cfg.footprint
        .iter()
        .filter_map(|(card, need)| {
            let free = free_mib.iter().find(|(c, _)| c == card).map_or(0, |(_, f)| *f);
            if free < *need {
                Some(ShortCard {
                    card: *card,
                    need_mib: *need,
                    free_mib: free,
                    holders: holders.to_vec(),
                })
            } else {
                None
            }
        })
        .collect()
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

    /// A generation holds on this gate before its first token, until released:
    /// the `SwapEngine.release` event of `serve/tests/test_router.py`, which
    /// holds every reply open so a router test can watch a turn run
    /// (`run_with_a_running_request`, L499-507).
    #[must_use]
    pub fn gate_generate(mut self, gate: Arc<Gate>) -> Self {
        self.gates.generate = Some(gate);
        self
    }

    /// The tokens a generation answers with, in order; the default is
    /// [`default_reply`]'s fixed text. A test scripts the reply to assert on
    /// the answer it reads back over HTTP.
    #[must_use]
    pub fn reply(mut self, tokens: Vec<String>) -> Self {
        self.cfg.reply = tokens;
        self
    }

    /// IR-11: what the fake's generations say about the prompt count, before
    /// any token. The default is [`FakeCount::Skip`]: today's behaviour.
    #[must_use]
    pub fn count(mut self, count: FakeCount) -> Self {
        self.cfg.count = count;
        self
    }

    /// The scripted answer of `Backend::slots` (TG1b-1 round 2, hook 2): the
    /// slot table a `/slots` read of this engine answers with. The default is
    /// [`FakeSlots::Unsupported`]: the trait default, so every existing test
    /// keeps its behaviour.
    #[must_use]
    pub fn slots_answer(mut self, answer: FakeSlots) -> Self {
        self.cfg.slots_answer = answer;
        self
    }

    /// The queue depth `Backend::slot_table` reports beside the scripted
    /// rows (TG1b-1 round 4). The default is `None`: an engine that reports
    /// no queue depth.
    #[must_use]
    pub fn queue_depth(mut self, depth: Option<u32>) -> Self {
        self.cfg.queue_depth = depth;
        self
    }

    /// The scripted answer of `Backend::trace` (P4.11): the flight-recorder
    /// dump `POST /v1/trace` reads. The default is unset: the trait default,
    /// `Unsupported("trace")`.
    #[must_use]
    pub fn trace(mut self, answer: FakeTrace) -> Self {
        self.cfg.trace_answer = Some(answer);
        self
    }

    /// The scripted answer of `Backend::clear_cache`: the conversation-cache
    /// figures the cache-clear operation reads. The default is unset: the trait
    /// default, `Unsupported("clear_cache")`.
    #[must_use]
    pub fn clear_cache(mut self, answer: FakeCache) -> Self {
        self.cfg.cache_answer = Some(answer);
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

    /// The engine takes the machine's VRAM reserve live (`Backend::vram`,
    /// task A10): the Python's engines with a `vram` method
    /// (`hasattr(engine, "vram")`, `serve/service.py` L523, L534, L806); the
    /// default is off, as `SwapEngine` has no such method.
    #[must_use]
    pub fn can_vram(mut self, yes: bool) -> Self {
        self.cfg.capabilities.can_vram = yes;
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

    /// Who holds the short cards of a blocked wake (Python `vram.holders`;
    /// default: "another program").
    #[must_use]
    pub fn wake_holders(mut self, holders: Vec<String>) -> Self {
        self.cfg.wake_holders = holders;
        self
    }

    /// The engine has a vision sidecar process: `Spawned.pids` reports it
    /// after the main pid, as `Router._own_pids` counts it
    /// (`serve/router.py` L277-287, `serve/engine/vision.py`).
    #[must_use]
    pub fn sidecar_pid(mut self, pid: u32) -> Self {
        self.cfg.sidecar = Some(pid);
        self
    }

    /// The engine ends by itself right after READY: `exited` resolves and the
    /// log records the death (an engine that crashes once loaded).
    #[must_use]
    pub fn die_after_ready(mut self) -> Self {
        self.cfg.die_after_ready = true;
        self
    }

    /// The VRAM the process uses per card while loaded — what the router's
    /// card checks read (Python `vram.process_mib(pid)`).
    #[must_use]
    pub fn vram_used(mut self, used: Vec<(u32, u64)>) -> Self {
        self.cfg.vram_used = used;
        self
    }

    /// The load's progress figures (`Service.load_status`,
    /// `SwapEngine.load_status = {"percent": 42, "gib": 12.3}`).
    #[must_use]
    pub fn load_status(mut self, status: BTreeMap<String, String>) -> Self {
        self.cfg.load_status = status;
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
        let load_status = self.cfg.load_status.clone();
        FakeBackend {
            cfg: Arc::new(self.cfg),
            log: self.log.unwrap_or_else(FakeLog::new),
            faults: self.faults,
            gates: Arc::new(self.gates),
            gate_wait: self.gate_wait,
            shared: Arc::new(Shared {
                state: Mutex::new(State {
                    wake_blocked,
                    load_status,
                    ..State::default()
                }),
                counters: Mutex::new(Counters::default()),
                generating: AtomicUsize::new(0),
                death: Notify::new(),
            }),
        }
    }
}

impl FakeBackendBuilder {
    /// Script the answer of `Backend::forward` (P6.10 slice 2a, beyond
    /// parity).
    #[must_use]
    pub fn forward(mut self, answer: FakeForward) -> Self {
        self.cfg.forward = Some(answer);
        self
    }
}

#[cfg(test)]
mod trace_default_tests {
    use super::*;
    use crate::backend::{CacheFigures, TraceDump};
    use crate::basalt::wire::CacheValue;
    use crate::generate::GenRequest;

    /// A backend that forwards every required method to a fake but does
    /// not override `trace`: it keeps the trait default, as the Basalt and
    /// `openai_child` backends do.
    struct Delegating(FakeBackend);

    impl Backend for Delegating {
        fn start(
            &self,
            spec: &LaunchSpec,
            generation: Generation,
            on_spawn: SpawnReport,
        ) -> impl Future<Output = EngineResult<Ready>> + Send {
            self.0.start(spec, generation, on_spawn)
        }
        fn unload(&self) -> impl Future<Output = EngineResult<()>> + Send {
            self.0.unload()
        }
        fn park(&self, fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
            self.0.park(fits)
        }
        fn wake(&self, free_mib: &[(u32, u64)]) -> impl Future<Output = EngineResult<()>> + Send {
            self.0.wake(free_mib)
        }
        fn evict(&self) -> impl Future<Output = EngineResult<()>> + Send {
            self.0.evict()
        }
        fn sleep(&self, fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
            self.0.sleep(fits)
        }
        fn wake_from_sleep(&self) -> impl Future<Output = EngineResult<()>> + Send {
            self.0.wake_from_sleep()
        }
        fn exited(&self) -> impl Future<Output = Exit> + Send {
            self.0.exited()
        }
        fn generate(&self, lease: Lease, request: GenRequest) -> impl Future<Output = EngineResult<GenStream>> + Send {
            self.0.generate(lease, request)
        }
        fn capabilities(&self) -> Capabilities {
            self.0.capabilities()
        }
        fn death_note(&self) -> Option<String> {
            self.0.death_note()
        }
        fn weights_bytes(&self) -> Option<u64> {
            self.0.weights_bytes()
        }
        fn launch_fingerprint(&self) -> String {
            self.0.launch_fingerprint()
        }
    }

    #[tokio::test]
    async fn trace_default_answers_unsupported() {
        let backend = Delegating(FakeBackend::builder("basalt").build());
        let answer: EngineResult<TraceDump> = backend.trace().await;
        assert_eq!(answer, Err(EngineError::Unsupported("trace")));
    }

    #[tokio::test]
    async fn fake_trace_unset_answers_unsupported() {
        let backend = FakeBackend::builder("basalt").build();
        assert_eq!(backend.trace().await, Err(EngineError::Unsupported("trace")));
    }

    #[tokio::test]
    async fn clear_cache_default_answers_unsupported() {
        let backend = Delegating(FakeBackend::builder("basalt").build());
        let answer: EngineResult<CacheFigures> = backend.clear_cache().await;
        assert_eq!(answer, Err(EngineError::Unsupported("clear_cache")));
    }

    #[tokio::test]
    async fn fake_clear_cache_unset_answers_unsupported() {
        let backend = FakeBackend::builder("basalt").build();
        assert_eq!(
            backend.clear_cache().await,
            Err(EngineError::Unsupported("clear_cache"))
        );
    }

    fn running_cache_backend(answer: FakeCache) -> FakeBackend {
        let backend = FakeBackend::builder("basalt").clear_cache(answer).build();
        lock(&backend.shared.state).up = true;
        backend
    }

    #[tokio::test]
    async fn fake_clear_cache_returns_figures() {
        let fields = vec![
            ("conversations".to_string(), CacheValue::Int(3)),
            ("ram_mib".to_string(), CacheValue::Int(120)),
            ("disk_conversations".to_string(), CacheValue::Int(2)),
            ("disk_mib".to_string(), CacheValue::Int(900)),
        ];
        let backend = running_cache_backend(FakeCache::Figures(fields.clone()));
        assert_eq!(backend.clear_cache().await, Ok(CacheFigures { fields }));
    }

    #[tokio::test]
    async fn fake_clear_cache_refusal_is_failed() {
        let backend = running_cache_backend(FakeCache::Refused("the cache is off".to_string()));
        assert_eq!(
            backend.clear_cache().await,
            Err(EngineError::Failed {
                status: None,
                kind: "invalid_request_error".to_string(),
                message: "the cache is off".to_string(),
            })
        );
    }

    #[tokio::test]
    async fn fake_clear_cache_not_up_is_died() {
        let backend = FakeBackend::builder("basalt")
            .clear_cache(FakeCache::Figures(Vec::new()))
            .build();
        assert_eq!(
            backend.clear_cache().await,
            Err(EngineError::Died {
                note: "the engine is not running".to_string(),
            })
        );
    }
}
