//! Every engine end lets Basalt write its conversations first: `QUIT` and
//! wait, as `serve/engine/process.py::ProcessEngine.close` does, before any
//! kill of its pids. The fake backend's `unload` / `evict` sleeps on the
//! paused tokio clock past the old 60 s `OP_DRAIN_WAIT` bound. A shared
//! sequence counter stamps each engine call and each kill as it happens,
//! so a test can tell the graceful end started before any kill without
//! ordering timestamps from different threads.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::manual_async_fn,
    clippy::too_many_lines,
    clippy::unwrap_used,
    clippy::unchecked_time_subtraction
)]

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use flowtilla_engine::backend::{
    Backend, Exit, Generation as EngineGeneration, LaunchSpec, ParkCheck, ParkOutcome, Ready, SpawnReport, Spawned,
};
use flowtilla_engine::capabilities::Capabilities;
use flowtilla_engine::outcome::{EngineError, EngineResult};
use flowtilla_hw::hardware::Snapshot;

use flowtilla_router::actor::{Hooks, KillHook, ReplicaBackend, Router};
use flowtilla_router::api::Setup;
use flowtilla_router::core::state::{Config, Core, Placement};
use flowtilla_router::core::types::{
    Card, Effect, ModelId, OpKind, OpResult, Outcome, PlacementId, ReplicaId, ReplicaState, Reply, TurnState,
};
use flowtilla_router::driver::Driver;

mod common;

use common::{cold_replica, drive, end_turn, hold_on_card, registered_model, reserve, reserved, settle, started_ops};

/// Longer than the old `OP_DRAIN_WAIT` (60 s) and shorter than the
/// disk-tier ladder (340 s) and the op deadline (30 min).
const SLOW: Duration = Duration::from_secs(70);

/// One shared ordering counter: each stamp is the next number, in call
/// order.
#[derive(Default)]
struct Seq(AtomicUsize);

impl Seq {
    fn stamp(&self) -> usize {
        self.0.fetch_add(1, Ordering::SeqCst) + 1
    }
}

/// When one fake engine was asked for each end, 0 for never.
#[derive(Default)]
struct EngineRecord {
    start: AtomicUsize,
    unload: AtomicUsize,
    unload_done: AtomicUsize,
    evict: AtomicUsize,
    evict_done: AtomicUsize,
}

impl EngineRecord {
    fn stamp(field: &AtomicUsize, seq: &Seq) {
        field.store(seq.stamp(), Ordering::SeqCst);
    }
    fn start(&self) -> usize {
        self.start.load(Ordering::SeqCst)
    }
    fn unload(&self) -> usize {
        self.unload.load(Ordering::SeqCst)
    }
    fn unload_done(&self) -> usize {
        self.unload_done.load(Ordering::SeqCst)
    }
    fn evict(&self) -> usize {
        self.evict.load(Ordering::SeqCst)
    }
    fn evict_done(&self) -> usize {
        self.evict_done.load(Ordering::SeqCst)
    }
}

/// The kills the hook recorded.
struct KillRecord {
    seq: Arc<Seq>,
    times: AtomicUsize,
    last_pid: AtomicUsize,
    kill_at: AtomicUsize,
}

impl KillRecord {
    fn new(seq: Arc<Seq>) -> Self {
        Self {
            seq,
            times: AtomicUsize::new(0),
            last_pid: AtomicUsize::new(0),
            kill_at: AtomicUsize::new(0),
        }
    }
    fn times(&self) -> usize {
        self.times.load(Ordering::SeqCst)
    }
    fn kill_at(&self) -> usize {
        self.kill_at.load(Ordering::SeqCst)
    }
    fn assert_none(&self) {
        assert_eq!(self.times(), 0, "no kill was recorded");
    }
    fn assert_after(&self, graceful_at: usize, what: &str) {
        assert_ne!(graceful_at, 0, "{what} never started");
        assert!(
            self.times() == 0 || graceful_at < self.kill_at(),
            "{what} (at {graceful_at}) did not precede the kill (at {})",
            self.kill_at()
        );
    }
}

struct SlowEngine {
    pid: u32,
    seq: Arc<Seq>,
    record: Arc<EngineRecord>,
    unload_delay: Duration,
    evict_delay: Duration,
}

impl SlowEngine {
    fn new(pid: u32, seq: Arc<Seq>, record: Arc<EngineRecord>) -> Self {
        Self {
            pid,
            seq,
            record,
            unload_delay: SLOW,
            evict_delay: SLOW,
        }
    }
    fn quick_evict(mut self, delay: Duration) -> Self {
        self.evict_delay = delay;
        self
    }
    fn quick_unload(mut self, delay: Duration) -> Self {
        self.unload_delay = delay;
        self
    }
}

impl Backend for SlowEngine {
    fn start(
        &self,
        _spec: &LaunchSpec,
        generation: EngineGeneration,
        mut on_spawn: SpawnReport,
    ) -> impl Future<Output = EngineResult<Ready>> + Send {
        let pid = self.pid;
        let seq = Arc::clone(&self.seq);
        let record = Arc::clone(&self.record);
        async move {
            EngineRecord::stamp(&record.start, &seq);
            on_spawn(Spawned {
                pids: vec![pid],
                generation,
            });
            Ok(Ready {
                slots: 1,
                max_context: 4096,
                info: BTreeMap::new(),
                capabilities: None,
            })
        }
    }

    fn unload(&self) -> impl Future<Output = EngineResult<()>> + Send {
        let seq = Arc::clone(&self.seq);
        let record = Arc::clone(&self.record);
        let delay = self.unload_delay;
        async move {
            EngineRecord::stamp(&record.unload, &seq);
            tokio::time::sleep(delay).await;
            EngineRecord::stamp(&record.unload_done, &seq);
            Ok(())
        }
    }

    fn park(&self, _fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        async { Err(EngineError::Unsupported("no park in this test")) }
    }

    fn wake(&self, _free_mib: &[(u32, u64)]) -> impl Future<Output = EngineResult<()>> + Send {
        async { Ok(()) }
    }

    fn evict(&self) -> impl Future<Output = EngineResult<()>> + Send {
        let seq = Arc::clone(&self.seq);
        let record = Arc::clone(&self.record);
        let delay = self.evict_delay;
        async move {
            EngineRecord::stamp(&record.evict, &seq);
            tokio::time::sleep(delay).await;
            EngineRecord::stamp(&record.evict_done, &seq);
            Ok(())
        }
    }

    fn sleep(&self, _fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        async { Err(EngineError::Unsupported("no sleep in this test")) }
    }

    fn wake_from_sleep(&self) -> impl Future<Output = EngineResult<()>> + Send {
        async { Ok(()) }
    }

    fn exited(&self) -> impl Future<Output = Exit> + Send {
        std::future::pending::<Exit>()
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities::new().with_can_unload(true)
    }

    fn death_note(&self) -> Option<String> {
        None
    }

    fn weights_bytes(&self) -> Option<u64> {
        None
    }

    fn launch_fingerprint(&self) -> String {
        "end-with-flush".to_string()
    }
}

struct RecordingKill {
    record: Arc<KillRecord>,
}

impl KillHook for RecordingKill {
    fn kill(&self, pid: u32) {
        self.record.times.fetch_add(1, Ordering::SeqCst);
        self.record.last_pid.store(pid as usize, Ordering::SeqCst);
        self.record.kill_at.store(self.record.seq.stamp(), Ordering::SeqCst);
    }
}

fn hooks(kill: &Arc<KillRecord>) -> Hooks {
    let logging = Hooks::logging();
    Hooks {
        kill: Arc::new(RecordingKill {
            record: Arc::clone(kill),
        }),
        persist: logging.persist,
        accounting: logging.accounting,
    }
}

fn backends(entries: Vec<(ReplicaId, Arc<dyn ReplicaBackend>)>) -> BTreeMap<ReplicaId, Arc<dyn ReplicaBackend>> {
    entries.into_iter().collect()
}

fn cold_model(core: &mut Core, name: &str) -> (ModelId, ReplicaId) {
    let model = core.next_model();
    let replica = cold_replica(core, model, None);
    registered_model(core, name, model, vec![replica], Vec::new());
    (model, replica)
}

fn resident_model(core: &mut Core, name: &str, pid: u32) -> (ModelId, ReplicaId) {
    let (model, replica) = cold_model(core, name);
    let generation = core.next_generation();
    core.replicas.get_mut(&replica).expect("replica").state = ReplicaState::Resident {
        placement: None,
        generation,
        pid: Some(pid),
        draining: None,
        drain_deadline: None,
    };
    core.residents.push(model);
    core.current = Some(model);
    (model, replica)
}

fn parked_model(core: &mut Core, name: &str, pid: u32) -> (ModelId, ReplicaId) {
    let (model, replica) = cold_model(core, name);
    let generation = core.next_generation();
    core.replicas.get_mut(&replica).expect("replica").state = ReplicaState::Parked {
        placement: None,
        generation,
        held_mib: 2048,
    };
    // The parked engine's pid tree, as R1.2 keeps it while it lives.
    core.pids.insert(replica, vec![pid]);
    core.residents.push(model);
    (model, replica)
}

fn asleep_model(core: &mut Core, name: &str, pid: u32, external: bool) -> (ModelId, ReplicaId) {
    let (model, replica) = cold_model(core, name);
    let generation = core.next_generation();
    core.replicas.get_mut(&replica).expect("replica").state = ReplicaState::Asleep {
        external,
        placement: None,
        generation,
        held_mib: 1024,
    };
    core.pids.insert(replica, vec![pid]);
    (model, replica)
}

/// A model with placements `sets` (groups 0, 1, ...), resident on the
/// LAST placement, with `last_request_at` set to `age` ago.
fn placed_resident(
    core: &mut Core,
    name: &str,
    sets: &[&[Card]],
    pid: u32,
    age: Duration,
) -> (ModelId, ReplicaId, Vec<PlacementId>) {
    let model = core.next_model();
    let mut placements = Vec::new();
    for (index, set) in sets.iter().enumerate() {
        let placement = core.next_placement();
        core.placements.insert(
            placement,
            Placement {
                group: index,
                cards: Some(set.iter().copied().collect()),
                gpu_mode: None,
            },
        );
        placements.push(placement);
    }
    let replica = cold_replica(core, model, None);
    registered_model(core, name, model, vec![replica], placements.clone());
    let generation = core.next_generation();
    let standing = *placements.last().expect("a placement");
    core.replicas.get_mut(&replica).expect("replica").state = ReplicaState::Resident {
        placement: Some(standing),
        generation,
        pid: Some(pid),
        draining: None,
        drain_deadline: None,
    };
    core.replicas.get_mut(&replica).expect("replica").cards =
        Some(sets.last().expect("a set").iter().copied().collect());
    if let Some(entry) = core.models.get_mut(&model) {
        entry.active = Some(standing);
        entry.last_request_at = Some(Instant::now() - age);
    }
    core.residents.push(model);
    core.current = Some(model);
    (model, replica, placements)
}

// ------------------------------------------------------------------ stop

#[tokio::test(start_paused = true)]
async fn router_stop_waits_for_a_disk_tier_resident_before_any_kill() {
    let seq = Arc::new(Seq::default());
    let record = Arc::new(EngineRecord::default());
    let kill = Arc::new(KillRecord::new(Arc::clone(&seq)));
    let mut setup = Setup::new(Config::default());
    let (model, replica, _gen) = setup.resident("A", 0, 4242);
    setup.launch_spec(
        model,
        LaunchSpec::new("A", "/packs/A.basalt")
            .with_engine_words(vec!["--conversation-cache-disk-mib".to_string(), "1024".to_string()]),
    );
    let engine: Arc<dyn ReplicaBackend> = Arc::new(SlowEngine::new(4242, Arc::clone(&seq), Arc::clone(&record)));
    let handle = setup.spawn(backends(vec![(replica, engine)]), None, hooks(&kill));
    let at = tokio::time::Instant::now();
    let _stopped = handle.stop().await.expect("the actor stops");
    let waited = at.elapsed();
    assert_ne!(record.unload(), 0, "the resident's unload was asked for");
    assert_ne!(record.unload_done(), 0, "the unload ran to completion");
    kill.assert_after(record.unload(), "unload");
    assert!(
        waited >= SLOW,
        "the stop waited past the old 60 s bound for the disk-tier end: {waited:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn router_stop_closes_a_parked_engine_through_unload_without_killing_it() {
    let seq = Arc::new(Seq::default());
    let record = Arc::new(EngineRecord::default());
    let kill = Arc::new(KillRecord::new(Arc::clone(&seq)));
    let mut core = Core::new(Config::default());
    let (_model, replica) = parked_model(&mut core, "B", 4343);
    let engine: Arc<dyn ReplicaBackend> =
        Arc::new(SlowEngine::new(4343, Arc::clone(&seq), Arc::clone(&record)).quick_unload(Duration::from_secs(5)));
    let handle = Router::spawn(core, backends(vec![(replica, engine)]), None, hooks(&kill));
    let _stopped = handle.stop().await.expect("the actor stops");
    assert_ne!(record.unload(), 0, "the parked engine's unload was asked for");
    assert_ne!(record.unload_done(), 0, "the unload ran to completion");
    assert_eq!(record.evict(), 0, "the parked engine is closed, never evicted");
    kill.assert_none();
}

/// Python's `serve/router.py::Router.stop` kills nothing; the actor
/// closes the engines through their backends on the stop path of
/// `serve/server.py::main`. On stop the actor asks EVERY resident's
/// backend to unload, not only the current one's.
#[tokio::test(start_paused = true)]
async fn stop_asks_every_resident_backend_to_unload() {
    let seq = Arc::new(Seq::default());
    let first_record = Arc::new(EngineRecord::default());
    let second_record = Arc::new(EngineRecord::default());
    let kill = Arc::new(KillRecord::new(Arc::clone(&seq)));
    let mut core = Core::new(Config::default());
    let (_first, first_replica) = resident_model(&mut core, "A", 4242);
    let (_second, second_replica) = resident_model(&mut core, "B", 4343);
    let first_engine: Arc<dyn ReplicaBackend> = Arc::new(
        SlowEngine::new(4242, Arc::clone(&seq), Arc::clone(&first_record)).quick_unload(Duration::from_secs(5)),
    );
    let second_engine: Arc<dyn ReplicaBackend> = Arc::new(
        SlowEngine::new(4343, Arc::clone(&seq), Arc::clone(&second_record)).quick_unload(Duration::from_secs(5)),
    );
    let handle = Router::spawn(
        core,
        backends(vec![(first_replica, first_engine), (second_replica, second_engine)]),
        None,
        hooks(&kill),
    );
    let _stopped = handle.stop().await.expect("the actor stops");
    assert_ne!(first_record.unload(), 0, "the first resident's unload was asked for");
    assert_ne!(second_record.unload(), 0, "the second resident's unload was asked for");
    assert_ne!(
        first_record.unload_done(),
        0,
        "the first resident's unload ran to completion"
    );
    assert_ne!(
        second_record.unload_done(),
        0,
        "the second resident's unload ran to completion"
    );
    kill.assert_none();
}

/// The stop order is Python's: `serve/router.py::Router.stop` closes the
/// loaded replicas first and the parked ones after, on the stop path of
/// `serve/server.py::main`. With the model cache on, the resident's
/// `unload` is recorded before the parked one's `unload` (the parked
/// engine is closed through `unload`, never `evict`) - one shared
/// sequence counter stamps each fake call in causal order.
#[tokio::test(start_paused = true)]
async fn stop_closes_the_resident_before_the_parked_engine() {
    let seq = Arc::new(Seq::default());
    let resident_record = Arc::new(EngineRecord::default());
    let parked_record = Arc::new(EngineRecord::default());
    let kill = Arc::new(KillRecord::new(Arc::clone(&seq)));
    let mut core = Core::new(Config {
        cache_mib: 10_000,
        ..Config::default()
    });
    let (_resident, resident_replica) = resident_model(&mut core, "A", 4242);
    let (_parked, parked_replica) = parked_model(&mut core, "B", 4343);
    core.cache.entries.push((parked_replica, 2048));
    let resident_engine: Arc<dyn ReplicaBackend> = Arc::new(
        SlowEngine::new(4242, Arc::clone(&seq), Arc::clone(&resident_record)).quick_unload(Duration::from_secs(5)),
    );
    let parked_engine: Arc<dyn ReplicaBackend> = Arc::new(
        SlowEngine::new(4343, Arc::clone(&seq), Arc::clone(&parked_record)).quick_unload(Duration::from_secs(5)),
    );
    let handle = Router::spawn(
        core,
        backends(vec![
            (resident_replica, resident_engine),
            (parked_replica, parked_engine),
        ]),
        None,
        hooks(&kill),
    );
    let _stopped = handle.stop().await.expect("the actor stops");
    assert_ne!(resident_record.unload(), 0, "the resident's unload was asked for");
    assert_ne!(parked_record.unload(), 0, "the parked engine's unload was asked for");
    assert_eq!(parked_record.evict(), 0, "the parked engine is closed, never evicted");
    assert_ne!(
        resident_record.unload_done(),
        0,
        "the resident's unload ran to completion"
    );
    assert_ne!(
        parked_record.unload_done(),
        0,
        "the parked engine's unload ran to completion"
    );
    assert!(
        resident_record.unload() < parked_record.unload(),
        "the resident's unload (at {}) was recorded before the parked engine's unload (at {})",
        resident_record.unload(),
        parked_record.unload()
    );
    kill.assert_none();
}

/// A resident with no backend registered cannot be closed through a
/// backend, so the stop kills its pid from `core.pids` instead of
/// leaving the process outliving the router.
#[tokio::test(start_paused = true)]
async fn stop_kills_a_resident_with_no_backend() {
    let seq = Arc::new(Seq::default());
    let kill = Arc::new(KillRecord::new(Arc::clone(&seq)));
    let mut core = Core::new(Config::default());
    let (_model, replica) = resident_model(&mut core, "A", 4242);
    core.pids.insert(replica, vec![4242]);
    let handle = Router::spawn(core, backends(Vec::new()), None, hooks(&kill));
    let _stopped = handle.stop().await.expect("the actor stops");
    assert_eq!(kill.times(), 1, "the no-backend resident's pid is killed on stop");
    assert_eq!(
        kill.last_pid.load(Ordering::SeqCst),
        4242,
        "the kill names the resident's pid"
    );
}

/// Core level: `on_stop` emits no kill in any state - Python's
/// `serve/router.py::Router.stop` kills nothing; the actor closes every
/// engine and kills only as a last resort.
#[test]
fn on_stop_emits_no_kill_in_any_state() {
    let mut core = Core::new(Config::default());
    let (_resident, _resident_replica) = resident_model(&mut core, "R", 1001);
    let (_parked, _parked_replica) = parked_model(&mut core, "P", 1002);
    let asleep_model = core.next_model();
    let asleep_replica = cold_replica(&mut core, asleep_model, None);
    registered_model(&mut core, "S", asleep_model, vec![asleep_replica], Vec::new());
    core.replicas.get_mut(&asleep_replica).expect("replica").state = ReplicaState::Asleep {
        external: false,
        placement: None,
        generation: core.next_generation(),
        held_mib: 1024,
    };
    core.pids.insert(asleep_replica, vec![1003]);
    let (mid, mid_replica) = cold_model(&mut core, "M");
    let op = core.next_op();
    core.replicas.get_mut(&mid_replica).expect("replica").state = ReplicaState::Loading {
        op,
        placement: None,
        generation: core.next_generation(),
        pid: Some(1004),
        kind: flowtilla_router::core::types::LoadKind::Weights,
    };
    core.residents.push(mid);
    let (_unloading, unloading_replica) = cold_model(&mut core, "U");
    let unloading_op = core.next_op();
    core.replicas.get_mut(&unloading_replica).expect("replica").state = ReplicaState::Unloading {
        op: unloading_op,
        placement: None,
        generation: core.next_generation(),
        pid: Some(1005),
    };
    let effects = flowtilla_router::schedule::on_stop(&mut core, Instant::now());
    let killed: Vec<u32> = effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::Kill { pid } => Some(*pid),
            Effect::Reply(_)
            | Effect::StartOp { .. }
            | Effect::PersistRamNeeds
            | Effect::ReadRam
            | Effect::PidProbe { .. }
            | Effect::ApplyVramReserve { .. }
            | Effect::RequestAccounted { .. }
            | Effect::TotalsReset { .. }
            | Effect::Log { .. }
            | Effect::SwapNote(_) => None,
        })
        .collect();
    assert!(
        killed.is_empty(),
        "on_stop killed an engine in some state (Resident 1001, Parked 1002, Asleep 1003, Loading 1004, Unloading 1005): {killed:?}"
    );
}

// ---------------------------------------------------------------- unload

/// A disk-tier engine's `Unload` op is in flight and slow (past 60 s)
/// when the stop arrives: the drain waits the disk-tier ladder, not the
/// plain 60 s, so the unload completes and nothing is killed.
#[tokio::test(start_paused = true)]
async fn stop_waits_for_a_disk_tier_unload_in_flight_past_sixty_seconds() {
    let seq = Arc::new(Seq::default());
    let record = Arc::new(EngineRecord::default());
    let kill = Arc::new(KillRecord::new(Arc::clone(&seq)));
    let mut setup = Setup::new(Config::default());
    let (model, replica, _gen) = setup.resident("A", 0, 4242);
    setup.launch_spec(
        model,
        LaunchSpec::new("A", "/packs/A.basalt")
            .with_engine_words(vec!["--conversation-cache-disk-mib".to_string(), "1024".to_string()]),
    );
    let engine: Arc<dyn ReplicaBackend> = Arc::new(SlowEngine::new(4242, Arc::clone(&seq), Arc::clone(&record)));
    let handle = setup.spawn(backends(vec![(replica, engine)]), None, hooks(&kill));
    let at = tokio::time::Instant::now();
    let _unload_waiter = handle
        .unload(model, None, None, None)
        .expect("room on the bounded channel");
    drive().await;
    assert_ne!(record.unload(), 0, "the unload op reached the backend before the stop");
    let _stopped = handle.stop().await.expect("the actor stops");
    assert!(
        at.elapsed() >= SLOW,
        "the stop waited past the old 60 s bound for the in-flight disk-tier unload: {:?}",
        at.elapsed()
    );
    assert_ne!(record.unload_done(), 0, "the in-flight unload ran to completion");
    kill.assert_none();
}

/// An `Asleep` engine an external owner put to sleep is discarded on
/// stop (`serve/router.py::Router.stop`: `external_sleep` -> `discard`):
/// `evict`, never `unload`, never a kill.
#[tokio::test(start_paused = true)]
async fn stop_evicts_an_externally_asleep_engine() {
    let seq = Arc::new(Seq::default());
    let record = Arc::new(EngineRecord::default());
    let kill = Arc::new(KillRecord::new(Arc::clone(&seq)));
    let mut core = Core::new(Config::default());
    let (_model, replica) = asleep_model(&mut core, "S", 4343, true);
    let engine: Arc<dyn ReplicaBackend> =
        Arc::new(SlowEngine::new(4343, Arc::clone(&seq), Arc::clone(&record)).quick_evict(Duration::from_secs(5)));
    let handle = Router::spawn(core, backends(vec![(replica, engine)]), None, hooks(&kill));
    let _stopped = handle.stop().await.expect("the actor stops");
    assert_ne!(record.evict(), 0, "the externally asleep engine's evict was asked for");
    assert_ne!(record.evict_done(), 0, "the evict ran to completion");
    assert_eq!(
        record.unload(),
        0,
        "the externally asleep engine is discarded, never unloaded"
    );
    kill.assert_none();
}

/// An `Asleep` engine the router itself put to sleep is closed on stop
/// through `unload` (`serve/engine/process.py::ProcessEngine.close`:
/// resume, then `QUIT`), never `evict`, never a kill.
#[tokio::test(start_paused = true)]
async fn stop_closes_an_internally_asleep_engine_through_unload() {
    let seq = Arc::new(Seq::default());
    let record = Arc::new(EngineRecord::default());
    let kill = Arc::new(KillRecord::new(Arc::clone(&seq)));
    let mut core = Core::new(Config::default());
    let (_model, replica) = asleep_model(&mut core, "S", 4343, false);
    let engine: Arc<dyn ReplicaBackend> =
        Arc::new(SlowEngine::new(4343, Arc::clone(&seq), Arc::clone(&record)).quick_unload(Duration::from_secs(5)));
    let handle = Router::spawn(core, backends(vec![(replica, engine)]), None, hooks(&kill));
    let _stopped = handle.stop().await.expect("the actor stops");
    assert_ne!(record.unload(), 0, "the asleep engine's unload was asked for");
    assert_ne!(record.unload_done(), 0, "the unload ran to completion");
    assert_eq!(record.evict(), 0, "the asleep engine is closed, never evicted");
    kill.assert_none();
}

/// Loaded engines end first, then the parked ones, and within each group
/// in `crate::park::evict::stop_order`'s order (the residents order),
/// not in replica-map order: the replicas are booked in one order and
/// the residents list is reversed, so map order and `stop_order` differ.
#[tokio::test(start_paused = true)]
async fn stop_follows_stop_order_within_loaded_and_parked_groups() {
    let seq = Arc::new(Seq::default());
    let kill = Arc::new(KillRecord::new(Arc::clone(&seq)));
    let mut core = Core::new(Config::default());
    let (res_first_model, res_first_replica) = resident_model(&mut core, "R1", 4242);
    let (res_second_model, res_second_replica) = resident_model(&mut core, "R2", 4343);
    let (park_first_model, park_first_replica) = parked_model(&mut core, "P1", 4444);
    let (park_second_model, park_second_replica) = parked_model(&mut core, "P2", 4545);
    core.residents = vec![res_second_model, res_first_model, park_second_model, park_first_model];
    let records: Vec<Arc<EngineRecord>> = (0..4).map(|_| Arc::new(EngineRecord::default())).collect();
    let engine_for = |pid: u32, record: &Arc<EngineRecord>| -> Arc<dyn ReplicaBackend> {
        Arc::new(SlowEngine::new(pid, Arc::clone(&seq), Arc::clone(record)).quick_unload(Duration::from_secs(5)))
    };
    let handle = Router::spawn(
        core,
        backends(vec![
            (res_first_replica, engine_for(4242, &records[0])),
            (res_second_replica, engine_for(4343, &records[1])),
            (park_first_replica, engine_for(4444, &records[2])),
            (park_second_replica, engine_for(4545, &records[3])),
        ]),
        None,
        hooks(&kill),
    );
    let _stopped = handle.stop().await.expect("the actor stops");
    for record in &records {
        assert_ne!(record.unload_done(), 0, "every engine's unload ran to completion");
        assert_eq!(record.evict(), 0, "no engine is evicted on stop");
    }
    assert!(
        records[1].unload() < records[0].unload(),
        "the second resident (stop_order first) unloaded at {} before the first (at {})",
        records[1].unload(),
        records[0].unload()
    );
    assert!(
        records[0].unload() < records[3].unload(),
        "the loaded engines ended before the parked ones: resident at {}, parked at {}",
        records[0].unload(),
        records[3].unload()
    );
    assert!(
        records[3].unload() < records[2].unload(),
        "the second parked engine (stop_order first) unloaded at {} before the first (at {})",
        records[3].unload(),
        records[2].unload()
    );
    kill.assert_none();
}

#[test]
fn end_wait_adds_five_seconds_slack_and_stop_wait_for_sums_it() {
    use flowtilla_router::bounds::{end_wait, stop_wait_for, DISK_END_WAIT, END_WAIT_SLACK, OP_DRAIN_WAIT};
    assert_eq!(END_WAIT_SLACK, Duration::from_secs(5));
    assert_eq!(end_wait(false), OP_DRAIN_WAIT + END_WAIT_SLACK);
    assert_eq!(end_wait(true), DISK_END_WAIT + END_WAIT_SLACK);
    assert_eq!(stop_wait_for(0), end_wait(true) + Duration::from_secs(10));
    assert_eq!(
        stop_wait_for(2),
        end_wait(true) + end_wait(true) * 2 + Duration::from_secs(10)
    );
}

#[tokio::test(start_paused = true)]
async fn v1_unload_waits_for_a_slow_end_before_any_kill() {
    let seq = Arc::new(Seq::default());
    let record = Arc::new(EngineRecord::default());
    let kill = Arc::new(KillRecord::new(Arc::clone(&seq)));
    let mut core = Core::new(Config::default());
    let (model, replica) = resident_model(&mut core, "A", 4242);
    let engine: Arc<dyn ReplicaBackend> = Arc::new(SlowEngine::new(4242, Arc::clone(&seq), Arc::clone(&record)));
    let handle = Router::spawn(core, backends(vec![(replica, engine)]), None, hooks(&kill));
    let waiter = handle
        .unload(model, None, None, None)
        .expect("room on the bounded channel");
    drive().await;
    assert_ne!(record.unload(), 0, "the unload op reached the backend");
    tokio::time::advance(Duration::from_secs(61)).await;
    drive().await;
    assert_eq!(record.unload_done(), 0, "the end must not be done before its slow exit");
    kill.assert_none();
    tokio::time::advance(SLOW).await;
    drive().await;
    let reply = settle(waiter).await.expect("the unload answers");
    assert!(
        matches!(reply, Reply::Unloaded { .. }),
        "the unload answered: {reply:?}"
    );
    assert_ne!(record.unload_done(), 0, "the slow end finished");
    kill.assert_after(record.unload(), "unload");
    let _stopped = handle.stop().await.expect("the actor stops");
}

// ------------------------------------------------------------------ swap

#[tokio::test(start_paused = true)]
async fn swap_unload_waits_for_a_slow_end_before_any_kill() {
    let seq = Arc::new(Seq::default());
    let first_record = Arc::new(EngineRecord::default());
    let second_record = Arc::new(EngineRecord::default());
    let kill = Arc::new(KillRecord::new(Arc::clone(&seq)));
    let mut core = Core::new(Config::default());
    let (_first, first_replica) = resident_model(&mut core, "A", 4242);
    let (second, second_replica) = cold_model(&mut core, "B");
    let first_engine: Arc<dyn ReplicaBackend> =
        Arc::new(SlowEngine::new(4242, Arc::clone(&seq), Arc::clone(&first_record)));
    let second_engine: Arc<dyn ReplicaBackend> =
        Arc::new(SlowEngine::new(4343, Arc::clone(&seq), Arc::clone(&second_record)));
    let handle = Router::spawn(
        core,
        backends(vec![(first_replica, first_engine), (second_replica, second_engine)]),
        None,
        hooks(&kill),
    );
    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, second, true, false, None, String::new())
        .expect("room on the bounded channel");
    drive().await;
    assert_ne!(first_record.unload(), 0, "the swap opened the old's unload");
    tokio::time::advance(Duration::from_secs(61)).await;
    drive().await;
    assert_eq!(
        first_record.unload_done(),
        0,
        "the old's end is still running past 60 s"
    );
    kill.assert_none();
    assert_eq!(
        second_record.start(),
        0,
        "the new model's load starts only after the old ends"
    );
    tokio::time::advance(SLOW).await;
    drive().await;
    let reply = settle(waiter).await.expect("the request is answered after the swap");
    assert!(
        matches!(reply, Reply::Granted { .. }),
        "the request is granted once the swap loads: {reply:?}"
    );
    assert_ne!(first_record.unload_done(), 0, "the slow end finished");
    kill.assert_after(first_record.unload(), "unload");
    let _stopped = handle.stop().await.expect("the actor stops");
}

// -------------------------------------------------------------- re-place

#[tokio::test(start_paused = true)]
async fn replace_grow_waits_for_a_slow_end_before_any_kill() {
    let seq = Arc::new(Seq::default());
    let record = Arc::new(EngineRecord::default());
    let kill = Arc::new(KillRecord::new(Arc::clone(&seq)));
    let mut core = Core::new(Config {
        co_resident: true,
        replace_grace: Some(Duration::from_secs(60)),
        ..Config::default()
    });
    let (model, replica, placements) =
        placed_resident(&mut core, "M", &[&[0, 1], &[1]], 4242, Duration::from_secs(120));
    let engine: Arc<dyn ReplicaBackend> = Arc::new(SlowEngine::new(4242, Arc::clone(&seq), Arc::clone(&record)));
    let handle = Router::spawn(core, backends(vec![(replica, engine)]), None, hooks(&kill));
    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, model, true, false, None, String::new())
        .expect("room on the bounded channel");
    drive().await;
    let _reply = settle(waiter).await.expect("the request is granted");
    handle.leave(turn).expect("the leave is taken");
    drive().await;
    tokio::time::advance(Duration::from_secs(61)).await;
    drive().await;
    assert_ne!(record.unload(), 0, "the grow opened the ending");
    tokio::time::advance(Duration::from_secs(61)).await;
    drive().await;
    assert_eq!(record.unload_done(), 0, "the grow's end is still running past 60 s");
    kill.assert_none();
    tokio::time::advance(Duration::from_secs(20)).await;
    drive().await;
    assert_ne!(record.unload_done(), 0, "the slow end finished");
    // The grow's end, before the reload's start, and no kill up to here.
    // (The stop below ends the reloaded engine again; that second end is
    // the shutdown's own, not the grow's.)
    kill.assert_none();
    assert!(
        record.start() > record.unload_done(),
        "the reload started only after the old end"
    );
    let stopped = handle.stop().await.expect("the actor stops");
    assert_eq!(
        stopped.models.get(&model).and_then(|entry| entry.active),
        Some(placements[0]),
        "the reload landed on the preferred placement"
    );
    assert!(
        stopped.residents.contains(&model),
        "the model is resident again after the reload"
    );
}

// ------------------------------------------------------------ idle unload

#[tokio::test(start_paused = true)]
async fn idle_unload_waits_for_a_slow_end_before_any_kill() {
    let seq = Arc::new(Seq::default());
    let record = Arc::new(EngineRecord::default());
    let kill = Arc::new(KillRecord::new(Arc::clone(&seq)));
    let mut core = Core::new(Config {
        idle_unload: Some(Duration::from_secs(10)),
        ..Config::default()
    });
    let (model, replica) = resident_model(&mut core, "A", 4242);
    core.models.get_mut(&model).expect("model").last_request_at = Some(Instant::now() - Duration::from_secs(120));
    let engine: Arc<dyn ReplicaBackend> = Arc::new(SlowEngine::new(4242, Arc::clone(&seq), Arc::clone(&record)));
    let handle = Router::spawn(core, backends(vec![(replica, engine)]), None, hooks(&kill));
    let view = handle
        .views(flowtilla_router::core::types::Views::Metrics)
        .expect("room");
    let _ = settle(view).await;
    tokio::time::advance(Duration::from_secs(20)).await;
    drive().await;
    assert_ne!(record.unload(), 0, "the idle unload opened the ending");
    tokio::time::advance(Duration::from_secs(61)).await;
    drive().await;
    assert_eq!(record.unload_done(), 0, "the idle end is still running past 60 s");
    kill.assert_none();
    tokio::time::advance(SLOW).await;
    drive().await;
    assert_ne!(record.unload_done(), 0, "the slow end finished");
    kill.assert_after(record.unload(), "unload");
    let stopped = handle.stop().await.expect("the actor stops");
    assert!(
        !stopped.residents.contains(&model),
        "the idle-unloaded model left the residents"
    );
}

// ------------------------------------------------------------- RAM guard

#[tokio::test(start_paused = true)]
async fn ram_guard_evict_of_a_parked_not_asleep_engine_waits_before_any_kill() {
    let seq = Arc::new(Seq::default());
    let record = Arc::new(EngineRecord::default());
    let kill = Arc::new(KillRecord::new(Arc::clone(&seq)));
    let mut core = Core::new(Config {
        cache_mib: 10_000,
        ..Config::default()
    });
    // Parked (in the cache), not Asleep: the guard's victim.
    let (_model, replica) = parked_model(&mut core, "B", 4343);
    core.cache.entries.push((replica, 2048));
    core.next_deadline = Some(Instant::now() + Duration::from_secs(1));
    let engine: Arc<dyn ReplicaBackend> = Arc::new(SlowEngine::new(4343, Arc::clone(&seq), Arc::clone(&record)));
    let handle = Router::spawn(core, backends(vec![(replica, engine)]), None, hooks(&kill));
    handle
        .hw(Snapshot {
            taken_at: Instant::now(),
            cards: Vec::new(),
            available_ram_mib: Some(100),
        })
        .expect("the reading is taken");
    drive().await;
    tokio::time::advance(Duration::from_secs(3)).await;
    drive().await;
    assert_ne!(record.evict(), 0, "the RAM guard opened the evict");
    tokio::time::advance(Duration::from_secs(61)).await;
    drive().await;
    assert_eq!(record.evict_done(), 0, "the evict is still running past 60 s");
    kill.assert_none();
    tokio::time::advance(SLOW).await;
    drive().await;
    assert_ne!(record.evict_done(), 0, "the slow evict finished");
    kill.assert_after(record.evict(), "evict");
    let stopped = handle.stop().await.expect("the actor stops");
    assert!(
        matches!(
            stopped.replicas.get(&replica).map(|entry| &entry.state),
            Some(ReplicaState::Cold)
        ),
        "the evicted replica is Cold: {:?}",
        stopped.replicas.get(&replica).map(|entry| &entry.state)
    );
}

/// A running request on a `Resident` engine, then the router stop: the
/// actor closes the engine through its backend's `unload` (the `QUIT`
/// end) and the stop does not kill it, and a request still queued at the
/// stop is answered with the stopping error. The core does not fail a
/// running turn itself - it stays `Running` in the stopped core, for the
/// engine's end to answer it (task 6) - so the running turn is observed
/// here through the stopped core and the queued turn through its waiter,
/// as `failed_loads.rs` and `actor_supervision.rs` observe a request's
/// end.
#[tokio::test(start_paused = true)]
async fn stop_unloads_a_resident_and_answers_a_queued_request_with_the_stopping_error() {
    let seq = Arc::new(Seq::default());
    let resident_record = Arc::new(EngineRecord::default());
    let cold_record = Arc::new(EngineRecord::default());
    let kill = Arc::new(KillRecord::new(Arc::clone(&seq)));
    let mut core = Core::new(Config::default());
    let (resident, resident_replica) = resident_model(&mut core, "A", 4242);
    let (cold, cold_replica) = cold_model(&mut core, "B");
    let resident_engine: Arc<dyn ReplicaBackend> = Arc::new(
        SlowEngine::new(4242, Arc::clone(&seq), Arc::clone(&resident_record)).quick_unload(Duration::from_secs(5)),
    );
    let cold_engine: Arc<dyn ReplicaBackend> = Arc::new(
        SlowEngine::new(4343, Arc::clone(&seq), Arc::clone(&cold_record)).quick_unload(Duration::from_secs(5)),
    );
    let handle = Router::spawn(
        core,
        backends(vec![(resident_replica, resident_engine), (cold_replica, cold_engine)]),
        None,
        hooks(&kill),
    );
    // The running request: granted at once on the resident engine.
    let running_turn = handle.ids().next_turn();
    let reply = settle(
        handle
            .join(running_turn, resident, true, false, None, String::new())
            .expect("room on the bounded channel"),
    )
    .await
    .expect("the request is granted");
    assert!(
        matches!(reply, Reply::Granted { turn, replica } if turn == running_turn && replica == resident_replica),
        "the request runs on the resident engine: {reply:?}"
    );
    // A second request, for a cold model, queues behind the running
    // turn: the resident cannot be swapped out under a running turn, so
    // no `unload` has been opened for it before the stop.
    let queued_turn = handle.ids().next_turn();
    let queued_waiter = handle
        .join(queued_turn, cold, true, false, None, String::new())
        .expect("room on the bounded channel");
    drive().await;
    assert_eq!(resident_record.unload(), 0, "no unload was opened before the stop");
    let stopped = handle.stop().await.expect("the actor stops");
    let queued = settle(queued_waiter).await.expect("the queued request is answered");
    assert!(
        matches!(
            queued,
            Reply::Failed {
                turn,
                error: Outcome::EngineDied { ref message },
            } if turn == queued_turn && message == "the server is stopping"
        ),
        "the queued request is answered with the stopping error: {queued:?}"
    );
    assert_ne!(
        resident_record.unload_done(),
        0,
        "the stop unloaded the resident through its backend"
    );
    assert_eq!(
        cold_record.unload(),
        0,
        "the cold model never loaded, so its backend was never unloaded"
    );
    kill.assert_none();
    assert!(
        matches!(
            stopped.turns.get(&running_turn).map(|turn| &turn.state),
            Some(TurnState::Running { replica, .. }) if *replica == resident_replica
        ),
        "the running turn is left Running for the engine's end: {:?}",
        stopped.turns.get(&running_turn).map(|turn| &turn.state)
    );
    assert!(stopped.stopping, "the stopped core is stopping");
}

// ------------------------------------------------------------ use_placement

#[test]
fn use_placement_on_a_resident_opens_an_unload_instead_of_a_kill() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, placements) = {
        let core = driver.core_mut();
        let (model, replica, placements) = placed_resident(core, "C", &[&[0, 1], &[1]], 4242, Duration::ZERO);
        // The sidecar of the tree, as a placed engine's tree carries it.
        core.pids.insert(replica, vec![4242, 4343]);
        (model, replica, placements)
    };
    let now = driver.now();
    let effects = flowtilla_router::placements::use_placement(driver.core_mut(), model, placements[1], now);
    assert!(
        !effects.iter().any(|effect| matches!(effect, Effect::Kill { .. })),
        "a Resident replica's placement move must not kill: {effects:?}"
    );
    let started: Vec<(ReplicaId, OpKind)> = effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::StartOp { replica, kind, .. } => Some((*replica, *kind)),
            Effect::Reply(_)
            | Effect::Kill { .. }
            | Effect::PersistRamNeeds
            | Effect::ReadRam
            | Effect::PidProbe { .. }
            | Effect::ApplyVramReserve { .. }
            | Effect::RequestAccounted { .. }
            | Effect::TotalsReset { .. }
            | Effect::Log { .. }
            | Effect::SwapNote(_) => None,
        })
        .collect();
    assert_eq!(
        started,
        vec![(replica, OpKind::Unload)],
        "the ending opens as an Unload op: {effects:?}"
    );
    assert!(
        matches!(
            driver.core().replicas.get(&replica).map(|entry| &entry.state),
            Some(ReplicaState::Unloading { .. })
        ),
        "the replica carries the ending op: {:?}",
        driver.core().replicas.get(&replica).map(|entry| &entry.state)
    );
    assert_eq!(
        driver.core().models.get(&model).and_then(|entry| entry.active),
        Some(placements[1]),
        "the active placement moves now, as before"
    );
    assert_eq!(
        driver.core().replicas.get(&replica).expect("replica").cards,
        Some(std::collections::BTreeSet::from([1])),
        "the replica's cards join the new placement"
    );
    // The ending's answer moves the replica Cold, with no kill.
    let op = match driver.core().replicas.get(&replica).map(|entry| &entry.state) {
        Some(ReplicaState::Unloading { op, .. }) => *op,
        other => panic!("expected Unloading, got {other:?}"),
    };
    let answered = driver.complete_op(op, Ok(flowtilla_router::core::types::OpResult::Done));
    assert!(
        !answered.iter().any(|effect| matches!(effect, Effect::Kill { .. })),
        "the ending's answer kills nothing: {answered:?}"
    );
    assert!(
        matches!(
            driver.core().replicas.get(&replica).map(|entry| &entry.state),
            Some(ReplicaState::Cold)
        ),
        "the ended replica is Cold"
    );
    driver.assert_invariants();
}

#[test]
fn use_placement_on_a_non_resident_keeps_killing_its_tree() {
    let mut driver = Driver::new(Config::default());
    let (model, _replica, placements) = {
        let core = driver.core_mut();
        let model = core.next_model();
        let mut placements = Vec::new();
        for (index, set) in [&[0, 1][..], &[1][..]].iter().enumerate() {
            let placement = core.next_placement();
            core.placements.insert(
                placement,
                Placement {
                    group: index,
                    cards: Some(set.iter().copied().collect()),
                    gpu_mode: None,
                },
            );
            placements.push(placement);
        }
        let replica = cold_replica(core, model, None);
        registered_model(core, "C", model, vec![replica], placements.clone());
        core.pids.insert(replica, vec![4242, 4343]);
        (model, replica, placements)
    };
    let now = driver.now();
    let effects = flowtilla_router::placements::use_placement(driver.core_mut(), model, placements[1], now);
    assert_eq!(
        effects,
        vec![Effect::Kill { pid: 4242 }, Effect::Kill { pid: 4343 }],
        "a non-Resident replica keeps today's tree kill: {effects:?}"
    );
    driver.assert_invariants();
}

// ------------------------------------------------------------ placement moves

/// A placement move's graceful end keeps the old card taken: until the
/// `Unload` answers, `active` and the replica's `cards` stand on the
/// placement the engine is ending from, so a second model whose only
/// placement is that card does not load beside; once it answers, it may.
#[test]
fn a_move_in_flight_keeps_the_old_card_taken_until_its_end_answers() {
    let mut driver = Driver::new(Config {
        co_resident: true,
        ..Config::default()
    });
    let (mover, mover_replica, placements) = {
        let core = driver.core_mut();
        // Resident on the second placement, card 0; the move goes to card 1.
        placed_resident(core, "A", &[&[1], &[0]], 4242, Duration::ZERO)
    };
    let (beside, beside_replica) = {
        let core = driver.core_mut();
        let model = core.next_model();
        let placement = core.next_placement();
        core.placements.insert(
            placement,
            Placement {
                group: 0,
                cards: Some(std::collections::BTreeSet::from([0])),
                gpu_mode: None,
            },
        );
        let replica = cold_replica(core, model, None);
        registered_model(core, "B", model, vec![replica], vec![placement]);
        (model, replica)
    };
    let now = driver.now();
    let effects = flowtilla_router::placements::use_placement(driver.core_mut(), mover, placements[0], now);
    assert!(
        matches!(&effects[..], [Effect::StartOp { replica, kind: OpKind::Unload, .. }] if *replica == mover_replica),
        "the move opens as an Unload op: {effects:?}"
    );
    assert_eq!(driver.core().moving.get(&mover_replica), Some(&placements[0]));
    assert_eq!(
        driver.core().models.get(&mover).and_then(|entry| entry.active),
        Some(placements[1])
    );
    assert_eq!(
        driver.core().replicas.get(&mover_replica).expect("replica").cards,
        Some(std::collections::BTreeSet::from([0])),
        "the old card is still the replica's until the end answers"
    );
    // The second model's turn queues, but its load does not start beside.
    let mark = driver.mark();
    let _turn = driver.join(beside);
    let during = driver.effects_since(mark).to_vec();
    assert!(
        !during.iter().any(|effect| matches!(
            effect,
            Effect::StartOp { replica, kind: OpKind::Load, .. } if *replica == beside_replica
        )),
        "the old card still reads as taken, so the second model does not load beside: {during:?}"
    );
    assert_eq!(
        driver.core().moving.get(&mover_replica),
        Some(&placements[0]),
        "the move is still in flight"
    );
    // The end answers: the books move, the model stays resident, and the
    // waiting model loads on the freed card.
    let op = match driver.core().replicas.get(&mover_replica).map(|entry| &entry.state) {
        Some(ReplicaState::Unloading { op, .. }) => *op,
        other => panic!("expected Unloading, got {other:?}"),
    };
    let answered = driver.complete_op(op, Ok(OpResult::Done));
    assert!(
        answered.iter().any(|effect| matches!(
            effect,
            Effect::StartOp { replica, kind: OpKind::Load, .. } if *replica == beside_replica
        )),
        "after the end answers the second model may load: {answered:?}"
    );
    assert_eq!(
        driver.core().replicas.get(&mover_replica).map(|entry| &entry.state),
        Some(&ReplicaState::Cold)
    );
    assert_eq!(
        driver.core().models.get(&mover).and_then(|entry| entry.active),
        Some(placements[0])
    );
    assert_eq!(
        driver.core().replicas.get(&mover_replica).expect("replica").cards,
        Some(std::collections::BTreeSet::from([1]))
    );
    assert!(driver.core().moving.is_empty(), "the move is answered");
    assert!(driver.core().residents.contains(&mover), "the model stays resident");
    assert_eq!(driver.core().current, Some(mover));
    driver.assert_invariants();
}

/// A failed end of a placement move keeps the engine where it was:
/// `active` and the replica's `cards` stand on the old placement, the
/// replica is resident again, and the `moving` entry is gone.
#[test]
fn a_failed_move_end_keeps_the_engine_on_the_old_placement() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, placements) = {
        let core = driver.core_mut();
        placed_resident(core, "A", &[&[1], &[0]], 4242, Duration::ZERO)
    };
    let now = driver.now();
    let effects = flowtilla_router::placements::use_placement(driver.core_mut(), model, placements[0], now);
    assert!(
        matches!(&effects[..], [Effect::StartOp { replica: at, kind: OpKind::Unload, .. }] if *at == replica),
        "the move opens as an Unload op: {effects:?}"
    );
    assert_eq!(driver.core().moving.get(&replica), Some(&placements[0]));
    let op = match driver.core().replicas.get(&replica).map(|entry| &entry.state) {
        Some(ReplicaState::Unloading { op, .. }) => *op,
        other => panic!("expected Unloading, got {other:?}"),
    };
    driver.complete_op(
        op,
        Err(Outcome::EngineStuck {
            message: "the engine could not be ended".to_string(),
        }),
    );
    assert!(driver.core().moving.is_empty(), "the failed move is answered");
    assert_eq!(
        driver.core().models.get(&model).and_then(|entry| entry.active),
        Some(placements[1])
    );
    assert_eq!(
        driver.core().replicas.get(&replica).expect("replica").cards,
        Some(std::collections::BTreeSet::from([0])),
        "the cards stay on the old placement"
    );
    assert!(
        matches!(
            driver.core().replicas.get(&replica).map(|entry| &entry.state),
            Some(ReplicaState::Resident { .. })
        ),
        "the engine that did not end is resident again: {:?}",
        driver.core().replicas.get(&replica).map(|entry| &entry.state)
    );
    assert!(driver.core().residents.contains(&model));
    assert_eq!(driver.core().current, Some(model));
    assert!(!driver.core().ops.contains_key(&op), "the op leaves the table");
    driver.assert_invariants();
}

/// A resident head whose pick moves inside a swap (co-resident on):
/// `use_placement` ends its engine gracefully instead of loading over
/// it, and once the end answers its turn loads it on the new placement,
/// with the books consistent throughout.
#[test]
fn a_resident_head_moved_in_a_swap_loads_on_the_new_placement_after_its_end_answers() {
    let mut driver = Driver::new(Config {
        co_resident: true,
        ..Config::default()
    });
    let (_standing, _standing_replica, _standing_placements) = {
        let core = driver.core_mut();
        placed_resident(core, "A", &[&[0]], 4242, Duration::ZERO)
    };
    let (head, head_replica, head_placements) = {
        let core = driver.core_mut();
        let model = core.next_model();
        let mut placements = Vec::new();
        for (index, set) in [&[0][..], &[1][..]].iter().enumerate() {
            let placement = core.next_placement();
            core.placements.insert(
                placement,
                Placement {
                    group: index,
                    cards: Some(set.iter().copied().collect()),
                    gpu_mode: None,
                },
            );
            placements.push(placement);
        }
        let replica = cold_replica(core, model, None);
        registered_model(core, "B", model, vec![replica], placements.clone());
        // The engine is resident on card 0, but the model has no pick yet:
        // the swap's place is what moves it, to the free card 1.
        let generation = core.next_generation();
        core.replicas.get_mut(&replica).expect("replica").state = ReplicaState::Resident {
            placement: Some(placements[0]),
            generation,
            pid: Some(4343),
            draining: None,
            drain_deadline: None,
        };
        core.replicas.get_mut(&replica).expect("replica").cards = Some(std::collections::BTreeSet::from([0]));
        (model, replica, placements)
    };
    // A stands resident on card 0, so card 1 is the free pick for B.
    // The head's join is the first event: the pick moves inside it, and
    // the ending it opens is what accounts for the resident replica.
    let mark = driver.mark();
    let head_turn = driver.join(head);
    let during = driver.effects_since(mark).to_vec();
    assert!(
        during.iter().any(|effect| matches!(
            effect,
            Effect::StartOp { replica, kind: OpKind::Unload, .. } if *replica == head_replica
        )),
        "the moved head's engine ends gracefully, not over: {during:?}"
    );
    assert!(
        !during.iter().any(|effect| matches!(
            effect,
            Effect::StartOp { replica, kind: OpKind::Load, .. } if *replica == head_replica
        )),
        "no load starts over the ending engine: {during:?}"
    );
    assert_eq!(driver.core().moving.get(&head_replica), Some(&head_placements[1]));
    assert_eq!(
        driver.core().replicas.get(&head_replica).expect("replica").cards,
        Some(std::collections::BTreeSet::from([0])),
        "the cards wait for the end"
    );
    // The end answers: the head loads on the new placement.
    let op = match driver.core().replicas.get(&head_replica).map(|entry| &entry.state) {
        Some(ReplicaState::Unloading { op, .. }) => *op,
        other => panic!("expected Unloading, got {other:?}"),
    };
    let answered = driver.complete_op(op, Ok(OpResult::Done));
    let load_op = answered.iter().find_map(|effect| match effect {
        Effect::StartOp {
            replica,
            kind: OpKind::Load,
            op,
            ..
        } if *replica == head_replica => Some(*op),
        Effect::Reply(_)
        | Effect::StartOp { .. }
        | Effect::Kill { .. }
        | Effect::PersistRamNeeds
        | Effect::ReadRam
        | Effect::PidProbe { .. }
        | Effect::ApplyVramReserve { .. }
        | Effect::RequestAccounted { .. }
        | Effect::TotalsReset { .. }
        | Effect::Log { .. }
        | Effect::SwapNote(_) => None,
    });
    let Some(load_op) = load_op else {
        panic!("after the end answers, the head loads on the new placement: {answered:?}");
    };
    assert!(driver.core().moving.is_empty(), "the move is answered");
    assert_eq!(
        driver.core().models.get(&head).and_then(|entry| entry.active),
        Some(head_placements[1])
    );
    assert_eq!(
        driver.core().replicas.get(&head_replica).expect("replica").cards,
        Some(std::collections::BTreeSet::from([1]))
    );
    driver.complete_op(load_op, Ok(OpResult::Loaded { measured_mib: None }));
    assert!(
        matches!(
            driver.core().replicas.get(&head_replica).map(|entry| &entry.state),
            Some(ReplicaState::Resident { .. })
        ),
        "the head is resident on the new placement: {:?}",
        driver.core().replicas.get(&head_replica).map(|entry| &entry.state)
    );
    assert!(driver.core().residents.contains(&head));
    assert!(
        !driver
            .core()
            .turns
            .get(&head_turn)
            .is_some_and(|turn| matches!(turn.state, TurnState::Failed)),
        "the head's turn was not refused"
    );
    driver.assert_invariants();
}

// ------------------------------------------------- live resident on a held card

#[test]
fn place_keeps_a_resident_with_a_stale_pick_whose_active_card_is_held() {
    use flowtilla_router::bounds::{QUEUE_DEADLINE, WORKER_BACKOFF_S};
    use flowtilla_router::core::types::{Hold, HoldState, Turn, TurnKind, TurnState};
    let mut driver = Driver::new(Config::default());
    let (model, replica, placements) = {
        let core = driver.core_mut();
        // Resident on card 0 (`placements[1]`); the stale pick is card 1.
        placed_resident(core, "R", &[&[1], &[0]], 4242, Duration::ZERO)
    };
    driver.core_mut().choice.insert(model, placements[0]);
    // A booked hold on card 0: the active placement is held (rule R1.1).
    {
        let now = driver.now();
        let core = driver.core_mut();
        let hold_model = core.next_model();
        let turn = core.next_turn();
        core.turns.insert(
            turn,
            Turn {
                model: hold_model,
                kind: TurnKind::HoldTurn,
                holds: true,
                own_generation: false,
                state: TurnState::Queued {
                    at: now,
                    deadline: now + QUEUE_DEADLINE,
                },
                error: None,
                session: None,
                prefix: String::new(),
                live: None,
            },
        );
        core.queue.push_back(turn);
        if core.next_deadline.is_none() {
            core.next_deadline = Some(now + WORKER_BACKOFF_S);
        }
        let hold = core.next_hold();
        core.holds.insert(
            hold,
            Hold {
                model: hold_model,
                holder: "outside".to_string(),
                pid: None,
                cards: std::collections::BTreeSet::from([0]),
                state: HoldState::Booked,
                reason: None,
                turn,
                drain: None,
                until: None,
            },
        );
    }
    let effects = flowtilla_router::choice::place(driver.core_mut(), model, &[]);
    assert!(effects.is_empty(), "a live resident is not re-placed: {effects:?}");
    assert_eq!(
        driver.core().models.get(&model).and_then(|entry| entry.active),
        Some(placements[1]),
        "active is unchanged"
    );
    assert_eq!(
        driver.core().choice.get(&model),
        Some(&placements[0]),
        "place sets nothing, not even the stale pick"
    );
    let now = driver.now();
    let effects = flowtilla_router::placements::place(driver.core_mut(), model, now);
    assert!(
        effects.is_empty(),
        "no placement line and no use_placement effect (no Kill, no StartOp): {effects:?}"
    );
    assert_eq!(
        driver.core().models.get(&model).and_then(|entry| entry.active),
        Some(placements[1])
    );
    // Parked on the same placement is live too.
    {
        let generation = driver.core_mut().next_generation();
        driver.core_mut().replicas.get_mut(&replica).expect("replica").state = ReplicaState::Parked {
            placement: Some(placements[1]),
            generation,
            held_mib: 2048,
        };
    }
    let effects = flowtilla_router::choice::place(driver.core_mut(), model, &[]);
    assert!(effects.is_empty(), "a parked resident is not re-placed: {effects:?}");
    assert_eq!(
        driver.core().models.get(&model).and_then(|entry| entry.active),
        Some(placements[1])
    );
    // Cold is not live: the stale pick re-picks off the held card.
    driver.core_mut().replicas.get_mut(&replica).expect("replica").state = ReplicaState::Cold;
    let effects = flowtilla_router::choice::place(driver.core_mut(), model, &[]);
    assert_eq!(
        driver.core().models.get(&model).and_then(|entry| entry.active),
        Some(placements[0]),
        "a cold model still picks again"
    );
    assert!(
        effects.iter().any(|effect| matches!(
            effect,
            Effect::Log { line } if line.contains("R on cards [1]")
        )),
        "the cold re-pick says its line: {effects:?}"
    );
}

#[test]
fn a_held_card_resident_is_drained_by_the_hold_and_then_picks_another_card() {
    use flowtilla_router::bounds::OP_DEADLINE;
    use flowtilla_router::core::types::{HoldState, OpId, ReserveAnswer};
    let mut driver = Driver::new(Config {
        co_resident: true,
        ..Config::default()
    });
    let (model, replica, placements) = {
        let core = driver.core_mut();
        // Resident on card 0 (`placements[1]`); card 1 is the free escape.
        placed_resident(core, "R", &[&[1], &[0]], 4242, Duration::ZERO)
    };
    driver.core_mut().choice.insert(model, placements[0]);
    let run = driver.join(model);
    assert!(
        matches!(
            driver.core().turns.get(&run).map(|turn| &turn.state),
            Some(TurnState::Running { .. })
        ),
        "the running turn holds the drain back"
    );
    let effects = reserve(&mut driver, &[0], "outside", None);
    let booked = hold_on_card(&driver, 0);
    assert!(reserved(&effects).is_empty(), "the reserve waits for the hold");
    assert!(
        !started_ops(driver.effects())
            .iter()
            .any(|(at, kind)| *at == replica && *kind == OpKind::Unload),
        "no unload is opened behind the running turn"
    );
    // `place` must not move the live resident before the drain runs.
    let mark = driver.mark();
    let now = driver.now();
    let effects = flowtilla_router::placements::place(driver.core_mut(), model, now);
    assert!(
        effects.is_empty(),
        "place moves nothing for a live resident: {effects:?}"
    );
    assert_eq!(
        driver.core().models.get(&model).and_then(|entry| entry.active),
        Some(placements[1])
    );
    end_turn(&mut driver, run);
    assert_eq!(
        driver.core().holds.get(&booked).expect("the hold").state,
        HoldState::Draining
    );
    let unloads: Vec<OpId> = driver
        .core()
        .ops
        .iter()
        .filter(|(_, record)| record.target == replica && record.kind == OpKind::Unload)
        .map(|(id, _)| *id)
        .collect();
    assert_eq!(unloads.len(), 1, "the drain opens one graceful unload");
    let op = unloads[0];
    assert_eq!(
        driver.core().ops.get(&op).expect("the unload op").deadline,
        driver.now() + OP_DEADLINE,
        "the drain's own bound"
    );
    assert!(
        !driver
            .effects_since(mark)
            .iter()
            .any(|effect| matches!(effect, Effect::Kill { .. })),
        "the drain ends gracefully, not with a kill: {:?}",
        driver.effects_since(mark)
    );
    driver.complete_op(op, Ok(OpResult::Done));
    assert_eq!(
        driver.core().holds.get(&booked).expect("the hold").state,
        HoldState::Resident,
        "the hold gets card 0 once the unload answers"
    );
    assert!(
        reserved(driver.effects())
            .iter()
            .any(|(hold, answer)| *hold == booked && *answer == ReserveAnswer::Ok),
        "the reserve is answered ok: {:?}",
        reserved(driver.effects())
    );
    assert!(
        !driver.core().residents.contains(&model),
        "R left the card for the hold"
    );
    // R's next request picks the free card 1, never the held card 0.
    let mark = driver.mark();
    let _turn = driver.join(model);
    let during = driver.effects_since(mark).to_vec();
    assert_eq!(
        driver.core().models.get(&model).and_then(|entry| entry.active),
        Some(placements[0]),
        "R picks the free placement"
    );
    assert!(
        during.iter().any(|effect| matches!(
            effect,
            Effect::StartOp { replica: at, kind: OpKind::Load, .. } if *at == replica
        )),
        "R loads on the free placement: {during:?}"
    );
    assert!(
        !during.iter().any(|effect| matches!(effect, Effect::Kill { .. })),
        "no kill on the reload: {during:?}"
    );
    let load_op = during.iter().find_map(|effect| match effect {
        Effect::StartOp {
            replica: at,
            kind: OpKind::Load,
            op,
            ..
        } if *at == replica => Some(*op),
        Effect::Reply(_)
        | Effect::StartOp { .. }
        | Effect::Kill { .. }
        | Effect::PersistRamNeeds
        | Effect::ReadRam
        | Effect::PidProbe { .. }
        | Effect::ApplyVramReserve { .. }
        | Effect::RequestAccounted { .. }
        | Effect::TotalsReset { .. }
        | Effect::Log { .. }
        | Effect::SwapNote(_) => None,
    });
    if let Some(load_op) = load_op {
        driver.complete_op(load_op, Ok(OpResult::Loaded { measured_mib: None }));
    }
    assert!(
        matches!(
            driver.core().replicas.get(&replica).map(|entry| &entry.state),
            Some(ReplicaState::Resident { placement: Some(at), .. }) if *at == placements[0]
        ),
        "R is resident on card 1, not on the held card 0"
    );
    driver.assert_invariants();
}

#[test]
fn a_second_use_placement_while_a_move_is_in_flight_updates_the_destination_only() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, placements) = {
        let core = driver.core_mut();
        // Resident on card 0 (`placements[2]`).
        placed_resident(core, "A", &[&[1], &[2], &[0]], 4242, Duration::ZERO)
    };
    let now = driver.now();
    let first = flowtilla_router::placements::use_placement(driver.core_mut(), model, placements[0], now);
    assert!(
        matches!(&first[..], [Effect::StartOp { replica: at, kind: OpKind::Unload, .. }] if *at == replica),
        "the first move opens one Unload op: {first:?}"
    );
    let op = match driver.core().replicas.get(&replica).map(|entry| &entry.state) {
        Some(ReplicaState::Unloading { op, .. }) => *op,
        other => panic!("expected Unloading, got {other:?}"),
    };
    assert_eq!(driver.core().moving.get(&replica), Some(&placements[0]));
    let second = flowtilla_router::placements::use_placement(driver.core_mut(), model, placements[1], now);
    assert!(second.is_empty(), "no kill and no second unload: {second:?}");
    assert_eq!(
        driver.core().moving.get(&replica),
        Some(&placements[1]),
        "the recorded destination is updated"
    );
    assert_eq!(
        driver.core().models.get(&model).and_then(|entry| entry.active),
        Some(placements[2]),
        "the books still stand on the old placement"
    );
    assert_eq!(
        driver.core().replicas.get(&replica).expect("replica").cards,
        Some(std::collections::BTreeSet::from([0])),
        "the old card is still the replica's"
    );
    assert!(
        matches!(
            driver.core().replicas.get(&replica).map(|entry| &entry.state),
            Some(ReplicaState::Unloading { op: at, .. }) if *at == op
        ),
        "the same end is still in flight"
    );
    let all = first.iter().chain(second.iter()).collect::<Vec<_>>();
    assert_eq!(
        all.iter()
            .filter(|effect| matches!(
                effect,
                Effect::StartOp {
                    kind: OpKind::Unload,
                    ..
                }
            ))
            .count(),
        1,
        "one unload only"
    );
    assert!(
        !all.iter().any(|effect| matches!(effect, Effect::Kill { .. })),
        "no kill for a move in flight"
    );
    driver.complete_op(op, Ok(OpResult::Done));
    assert!(driver.core().moving.is_empty(), "the move is answered");
    assert_eq!(
        driver.core().models.get(&model).and_then(|entry| entry.active),
        Some(placements[1]),
        "the end lands on the updated destination"
    );
    assert_eq!(
        driver.core().replicas.get(&replica).expect("replica").cards,
        Some(std::collections::BTreeSet::from([2]))
    );
    driver.assert_invariants();
}
