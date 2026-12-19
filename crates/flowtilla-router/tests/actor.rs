//! The router actor (task 12a, `docs/plan.md` §6): one task that owns the
//! `Core` and is its only writer, fed by two channels — unbounded for what
//! reports or ends, bounded for new work — and driven by the core's own
//! `next_deadline`. These tests drive it the way the HTTP layer will: through
//! a `RouterHandle`, awaiting the answers that come back on the reply waiters
//! and reading the resulting `Core` out of `stop`. Time is the tokio mock
//! clock (`start_paused`), so a wait the actor never answers fails instead of
//! hanging.
//!
//! The rules these pin (design.md §3): the grant reaches its waiter through
//! the handle (§3.2); new work meets back-pressure at the bounded channel
//! instead of growing memory (§3.3); a `Stop` and a `Leave` on the unbounded
//! channel are seen before the work queued behind them on the bounded one
//! (§3.1/§3.4, the biased order that makes a `Leave` a tombstone its joins
//! hit); every effect runs as its own task bounded by the op deadline, so an
//! engine that never answers is failed and the actor goes on (§3.4); the
//! spawned and exited engine events reach the core through the actor (§4.1); a
//! `Tick` fires at `next_deadline` with no other event (§3.1); and `Stop` ends
//! the task and answers every pending oneshot (§3.3).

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
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{
    Backend, Exit, Generation as EngineGeneration, LaunchSpec, ParkCheck, ParkOutcome, Ready, SpawnReport, Spawned,
};
use flowtilla_engine::capabilities::Capabilities;
use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::outcome::{EngineError, EngineResult};

use flowtilla_router::actor::{Hooks, ReplicaBackend, Router, RouterError, RouterHandle};
use flowtilla_router::bounds;
use flowtilla_router::bounds::WORK_QUEUE_CAPACITY;
use flowtilla_router::core::state::{Config, Core};
use flowtilla_router::core::types::{ModelId, Outcome, ReplicaId, ReplicaState, Reply, Views};
use flowtilla_router::registry::{Checked, Registry, StartupView};
use tokio::sync::watch;

mod common;

use common::{cold_replica, drive, registered_model, settle};

/// A core with one model registered and cold: the state the start-up registry
/// leaves a model that has not loaded (T12, P1). Returns the model and its
/// primary replica.
fn cold_model(core: &mut Core, name: &str) -> (ModelId, ReplicaId) {
    let model = core.next_model();
    let replica = cold_replica(core, model, None);
    registered_model(core, name, model, vec![replica], Vec::new());
    (model, replica)
}

/// A core whose one model is loaded: resident, `current`, with a running
/// engine (T12, P1; rule T13 step 9). The state a finished load leaves behind
/// and that a request to it is granted against at once.
fn loaded_model(core: &mut Core, name: &str) -> (ModelId, ReplicaId) {
    let (model, replica) = cold_model(core, name);
    let generation = core.next_generation();
    core.replicas.get_mut(&replica).expect("the engine").state = ReplicaState::Resident {
        placement: None,
        generation,
        pid: Some(4242),
        draining: None,
        drain_deadline: None,
    };
    core.residents.push(model);
    core.current = Some(model);
    (model, replica)
}

/// An engine that spawns and then never answers readiness: the `start` future
/// reports its pid tree and then waits forever, and a live guard counts it
/// down only when the future is *dropped*. A test can therefore tell the
/// actor's deadline-abort (the guard runs, the count falls) from a mere
/// unanswered start (the count holds).
struct HangingBackend {
    pid: u32,
    live: Arc<AtomicUsize>,
}

impl HangingBackend {
    fn new(pid: u32) -> Self {
        Self {
            pid,
            live: Arc::new(AtomicUsize::new(0)),
        }
    }
}

/// Counts one running start future, up on entry and down on drop.
struct LiveGuard(Arc<AtomicUsize>);

impl LiveGuard {
    fn new(live: Arc<AtomicUsize>) -> Self {
        live.fetch_add(1, Ordering::SeqCst);
        Self(live)
    }
}

impl Drop for LiveGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Backend for HangingBackend {
    fn start(
        &self,
        _spec: &LaunchSpec,
        generation: EngineGeneration,
        mut on_spawn: SpawnReport,
    ) -> impl Future<Output = EngineResult<Ready>> + Send {
        let live = Arc::clone(&self.live);
        let pid = self.pid;
        async move {
            on_spawn(Spawned {
                pids: vec![pid],
                generation,
            });
            let _guard = LiveGuard::new(live);
            std::future::pending::<EngineResult<Ready>>().await
        }
    }

    fn unload(&self) -> impl Future<Output = EngineResult<()>> + Send {
        async { Err(EngineError::Unsupported("the hanging backend never unloads")) }
    }

    fn park(&self, _fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        async { Err(EngineError::Unsupported("the hanging backend never parks")) }
    }

    fn wake(&self, _free_mib: &[(u32, u64)]) -> impl Future<Output = EngineResult<()>> + Send {
        async { Err(EngineError::Unsupported("the hanging backend never wakes")) }
    }

    fn evict(&self) -> impl Future<Output = EngineResult<()>> + Send {
        async { Err(EngineError::Unsupported("the hanging backend never evicts")) }
    }

    fn sleep(&self, _fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        async { Err(EngineError::Unsupported("the hanging backend never sleeps")) }
    }

    fn wake_from_sleep(&self) -> impl Future<Output = EngineResult<()>> + Send {
        async { Err(EngineError::Unsupported("the hanging backend never wakes from sleep")) }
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
        "hanging".to_string()
    }
}

/// An engine whose one start reports TWO trees under the same generation (the
/// BP2 relaunch: the failed attempt then the live child) and whose later death
/// is driven by the test; `exited` resolves only with that final death.
struct RetryingBackend {
    old_pid: u32,
    live_pid: u32,
    generation: AtomicU64,
    died: watch::Sender<Option<Exit>>,
}

impl RetryingBackend {
    fn new(old_pid: u32, live_pid: u32) -> Self {
        let (died, _keep) = watch::channel(None);
        Self {
            old_pid,
            live_pid,
            generation: AtomicU64::new(0),
            died,
        }
    }

    /// End the live relaunched child: `exited` resolves with its death.
    fn die(&self) {
        self.died.send_replace(Some(Exit {
            pid: self.live_pid,
            generation: EngineGeneration(self.generation.load(Ordering::SeqCst)),
            note: "killed by SIGKILL".to_string(),
        }));
    }
}

impl Backend for RetryingBackend {
    fn start(
        &self,
        _spec: &LaunchSpec,
        generation: EngineGeneration,
        mut on_spawn: SpawnReport,
    ) -> impl Future<Output = EngineResult<Ready>> + Send {
        let old = self.old_pid;
        let live = self.live_pid;
        self.generation.store(generation.0, Ordering::SeqCst);
        async move {
            on_spawn(Spawned {
                pids: vec![old],
                generation,
            });
            on_spawn(Spawned {
                pids: vec![live],
                generation,
            });
            Ok(Ready {
                slots: 1,
                max_context: 0,
                info: BTreeMap::new(),
                capabilities: None,
            })
        }
    }

    fn unload(&self) -> impl Future<Output = EngineResult<()>> + Send {
        async { Err(EngineError::Unsupported("the retrying backend never unloads")) }
    }

    fn park(&self, _fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        async { Err(EngineError::Unsupported("the retrying backend never parks")) }
    }

    fn wake(&self, _free_mib: &[(u32, u64)]) -> impl Future<Output = EngineResult<()>> + Send {
        async { Err(EngineError::Unsupported("the retrying backend never wakes")) }
    }

    fn evict(&self) -> impl Future<Output = EngineResult<()>> + Send {
        async { Err(EngineError::Unsupported("the retrying backend never evicts")) }
    }

    fn sleep(&self, _fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        async { Err(EngineError::Unsupported("the retrying backend never sleeps")) }
    }

    fn wake_from_sleep(&self) -> impl Future<Output = EngineResult<()>> + Send {
        async { Err(EngineError::Unsupported("the retrying backend never wakes from sleep")) }
    }

    fn exited(&self) -> impl Future<Output = Exit> + Send {
        let mut rx = self.died.subscribe();
        async move {
            loop {
                if let Some(exit) = rx.borrow_and_update().clone() {
                    return exit;
                }
                if rx.changed().await.is_err() {
                    std::future::pending::<Exit>().await;
                }
            }
        }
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
        "retrying".to_string()
    }
}

/// The map the actor is spawned with, over one shared engine.
fn one_backend(replica: ReplicaId, engine: Arc<dyn ReplicaBackend>) -> BTreeMap<ReplicaId, Arc<dyn ReplicaBackend>> {
    let mut backends = BTreeMap::new();
    backends.insert(replica, engine);
    backends
}

/// A loaded model answers its request with a grant naming the replica, through
/// the handle's reply waiter (design.md §3.2, rule T7/T10).
#[tokio::test(start_paused = true)]
async fn a_join_of_a_loaded_model_is_granted_through_the_handle() {
    let mut core = Core::new(Config::default());
    let (model, replica) = loaded_model(&mut core, "A");
    let handle = Router::spawn(core, BTreeMap::new(), None, Hooks::logging());

    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, model, true, false, None, String::new())
        .expect("a loaded model has room on the bounded channel");
    drive().await;

    assert_eq!(
        settle(waiter).await.expect("a grant is an answer"),
        Reply::Granted { turn, replica }
    );

    let stopped = handle.stop().await.expect("the actor stops on request");
    assert!(
        stopped.turns.contains_key(&turn),
        "the granted turn is the core's to keep until it ends"
    );
}

/// New work past the bounded channel's depth answers back-pressure at the
/// caller instead of growing memory (design.md §3.3). The fill loop never
/// yields, so the actor is never scheduled to drain a slot while it fills.
#[tokio::test(start_paused = true)]
async fn new_work_past_the_bounded_channel_answers_busy() {
    let mut core = Core::new(Config::default());
    let (model, _) = cold_model(&mut core, "A");
    let handle = Router::spawn(core, BTreeMap::new(), None, Hooks::logging());

    let mut waiters = Vec::with_capacity(WORK_QUEUE_CAPACITY);
    for _ in 0..WORK_QUEUE_CAPACITY {
        let turn = handle.ids().next_turn();
        let waiter = handle
            .load(turn, model)
            .unwrap_or_else(|err| panic!("work {err:?} inside the channel's depth must be accepted"));
        waiters.push(waiter);
    }

    let over = handle.ids().next_turn();
    assert!(
        matches!(handle.load(over, model), Err(RouterError::Busy)),
        "work past the bounded channel's depth answers busy, it is not queued and does not block"
    );

    // An ending report rides the unbounded channel and never answers busy.
    let ended = handle.ids().next_turn();
    handle.leave(ended).expect("a leave always has room");

    handle.stop().await.expect("the actor stops on request");
    for waiter in waiters {
        // The queued loads are answered once the actor drains them at stop: a
        // grant, a refusal, or a closed channel — never a hang.
        let _ = settle(waiter).await;
    }
}

/// Because the actor drains the unbounded channel first (biased select), a
/// `Leave` sent before its `Join` is already a tombstone when that join is
/// handled, and no request to it is ever granted (design.md §3.1/§3.4).
#[tokio::test(start_paused = true)]
async fn a_leave_before_its_grant_learns_the_tombstone_path() {
    let mut core = Core::new(Config::default());
    let (model, _) = loaded_model(&mut core, "A");
    let handle = Router::spawn(core, BTreeMap::new(), None, Hooks::logging());

    // Twenty leave/join pairs on the same turns, all sent before the actor
    // runs: the leaves queue unbounded, the joins bounded, and the actor sees
    // every leave before any join.
    let rounds = 20;
    let mut waiters = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let turn = handle.ids().next_turn();
        handle.leave(turn).expect("a leave always has room");
        let waiter = handle
            .join(turn, model, true, false, None, String::new())
            .expect("the bounded channel has room for a handful");
        waiters.push((turn, waiter));
    }
    drive().await;

    let stopped = handle.stop().await.expect("the actor stops on request");
    assert!(
        stopped.turns.is_empty(),
        "no left turn survives: the tombstone path granted none of them"
    );
    for (turn, waiter) in waiters {
        // A left turn is answered, never granted: the reply is a refusal or a
        // closed channel, and if the bias were gone some join would have been
        // handled before its leave and returned `Granted`.
        if let Ok(Reply::Granted { turn: granted, .. }) = settle(waiter).await {
            panic!("turn {turn:?} was left before its join yet was granted as {granted:?}");
        }
    }
}

/// An engine that spawns and never answers readiness is failed at the op
/// deadline: its task is aborted (not merely unanswered), the op is taken off
/// the replica, and the actor goes on and still answers `Stop` (design.md
/// §3.4; rule "an op the engine never answers").
#[tokio::test(start_paused = true)]
async fn an_op_that_never_answers_is_failed_at_its_deadline_and_the_actor_goes_on() {
    let mut core = Core::new(Config::default());
    let (model, replica) = cold_model(&mut core, "A");
    let engine = Arc::new(HangingBackend::new(4711));
    let live = Arc::clone(&engine.live);
    let backends = one_backend(replica, engine);
    let handle = Router::spawn(core, backends, None, Hooks::logging());

    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, model, true, false, None, String::new())
        .expect("the swap's load goes on the bounded channel");
    drive().await;

    // The load started and reported its pid tree; its readiness never comes.
    assert_eq!(live.load(Ordering::SeqCst), 1, "the hanging start is running");

    // Pass the op deadline; the actor's own bound drops the task and the
    // deadline sweep takes the op off the replica.
    tokio::time::advance(bounds::OP_DEADLINE + Duration::from_secs(1)).await;
    drive().await;

    assert_eq!(
        live.load(Ordering::SeqCst),
        0,
        "the op task was aborted, not just unanswered"
    );

    // The actor goes on: it still answers a stop, and the stop drains and
    // answers the request the dead load was serving (it never got a grant, so
    // the waiter is closed, but it is answered — not hung).
    let stopped = handle.stop().await.expect("the actor goes on after a dead op");
    assert!(
        !matches!(
            stopped.replicas.get(&replica).map(|entry| &entry.state),
            Some(ReplicaState::Loading { .. })
        ),
        "the dead op was taken off the replica by its deadline, not left hanging"
    );
    let _ = settle(waiter).await;
}

/// The pid tree an engine reports on spawn reaches the core through the actor
/// as `Event::Spawned` (design.md §4.1).
#[tokio::test(start_paused = true)]
async fn a_spawned_engine_reaches_the_core_as_spawned() {
    let mut core = Core::new(Config::default());
    let (model, replica) = cold_model(&mut core, "A");
    let engine = Arc::new(FakeBackend::builder("A").build());
    let backends = one_backend(replica, engine);
    let handle = Router::spawn(core, backends, None, Hooks::logging());

    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, model, true, false, None, String::new())
        .expect("the swap's load goes on the bounded channel");
    drive().await;

    let stopped = handle.stop().await.expect("the actor stops on request");
    let _ = settle(waiter).await;
    // The spawn the engine reported was booked against a replica.
    assert!(
        stopped.pids.values().any(|tree| !tree.is_empty()),
        "the spawned pid tree reached the core's pid books"
    );
}

/// An engine whose process ends reaches the core through the actor as
/// `Event::ProcessExited` (design.md §4.1).
#[tokio::test(start_paused = true)]
async fn an_exited_engine_reaches_the_core_as_process_exited() {
    let mut core = Core::new(Config::default());
    let (model, replica) = cold_model(&mut core, "A");
    let engine = Arc::new(FakeBackend::builder("A").build());
    let log = engine.log();
    let backends = one_backend(replica, Arc::clone(&engine) as Arc<dyn ReplicaBackend>);
    let handle = Router::spawn(core, backends, None, Hooks::logging());

    // A request opens the swap's load, whose engine the actor watches.
    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, model, true, false, None, String::new())
        .expect("the swap's load goes on the bounded channel");
    drive().await;

    // End the process; the actor's exit watcher turns it into a death event.
    engine.kill_now();
    drive().await;

    let stopped = handle.stop().await.expect("the actor stops on request");
    let _ = settle(waiter).await;
    assert!(
        log.tuples().iter().any(|(kind, _)| kind == "died"),
        "the engine's exit was recorded (ProcessExited reached the core)"
    );
    assert!(
        stopped.pids.values().all(Vec::is_empty),
        "the dead engine's pid tree left the core's pid books"
    );
}

/// BP2 review HIGH: a load whose start relaunches its child under the same
/// generation, then succeeds, reports its LATER death too — the router's one
/// `exited()` watcher must resolve for the live child and `ProcessExited` must
/// remove its pid tree from the core's registry.
#[tokio::test(start_paused = true)]
async fn a_retried_load_that_dies_later_reports_process_exited_and_clears_the_tree() {
    let mut core = Core::new(Config::default());
    let (model, replica) = cold_model(&mut core, "A");
    let engine = Arc::new(RetryingBackend::new(4711, 4722));
    let backends = one_backend(replica, Arc::clone(&engine) as Arc<dyn ReplicaBackend>);
    let handle = Router::spawn(core, backends, None, Hooks::logging());

    // A request opens the swap's load; the backend reports both attempt trees
    // under generation 1 and answers ready.
    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, model, true, false, None, String::new())
        .expect("the swap's load goes on the bounded channel");
    drive().await;
    let reply = settle(waiter).await.expect("the load answers its waiting request");
    assert!(
        matches!(reply, Reply::Granted { turn: granted, replica: got } if granted == turn && got == replica),
        "the load became resident and granted the request: {reply:?}"
    );

    // The relaunched child dies after the load succeeded: the actor's one
    // exit watcher must report this death (not the earlier failed attempt).
    engine.die();
    drive().await;

    let stopped = handle.stop().await.expect("the actor stops on request");
    assert!(
        stopped.pids.values().all(Vec::is_empty),
        "ProcessExited removed the relaunched child's tree from the registry: {:?}",
        stopped.pids
    );
}

/// The actor arms the core's `next_deadline`, sleeps until it, and sends a
/// `Tick` that does the core's deadline work — with no command or report sent
/// between the request and the deadline to prompt it (design.md §3.1). The one
/// deadline the core acts on at the `Tick` today is an overran op, so the load
/// hangs and its own deadline is what the clock brings.
#[tokio::test(start_paused = true)]
async fn the_tick_fires_at_the_next_deadline_without_other_events() {
    let mut core = Core::new(Config::default());
    let (model, replica) = cold_model(&mut core, "A");
    let backends = one_backend(replica, Arc::new(HangingBackend::new(4711)));
    let handle = Router::spawn(core, backends, None, Hooks::logging());

    // One request opens the swap's load, which hangs; the core arms the op's
    // deadline as `next_deadline`.
    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, model, true, false, None, String::new())
        .expect("the swap's load goes on the bounded channel");
    drive().await;

    // Nothing is sent now: only the actor's own timer can wake it. Advancing to
    // past the op deadline makes it fire a `Tick` that sweeps the op.
    tokio::time::advance(bounds::OP_DEADLINE + Duration::from_secs(1)).await;
    drive().await;

    // The sweep ran though no event was sent: the replica no longer carries the
    // load the deadline took. (The task 5e batch-failure of the queued turn is
    // not in the core yet, so the stop is what answers the request.)
    let stopped = handle.stop().await.expect("the actor stopped");
    assert!(
        !matches!(
            stopped.replicas.get(&replica).map(|entry| &entry.state),
            Some(ReplicaState::Loading { .. })
        ),
        "the actor's own Tick swept the op whose deadline it armed"
    );
    let _ = settle(waiter).await;
}

/// `Stop` ends the task and answers every pending oneshot — none is left
/// hanging (design.md §3.3).
#[tokio::test(start_paused = true)]
async fn stop_ends_the_task_and_answers_every_pending_oneshot() {
    let mut core = Core::new(Config::default());
    let (model, _) = loaded_model(&mut core, "A");
    let handle = Router::spawn(core, BTreeMap::new(), None, Hooks::logging());

    // Three requests, a preload, a release and a reserve — every waiter must
    // be answered by the stop.
    let mut waiters = Vec::new();
    for _ in 0..3 {
        let turn = handle.ids().next_turn();
        waiters.push(
            handle
                .join(turn, model, true, false, None, String::new())
                .expect("room on the bounded channel"),
        );
    }
    let preload_turn = handle.ids().next_turn();
    waiters.push(handle.preload(preload_turn, model).expect("room"));
    waiters.push(handle.release(Vec::new(), None).expect("room"));
    let reserve_turn = handle.ids().next_turn();
    waiters.push(
        handle
            .reserve(reserve_turn, Vec::new(), "holder".to_string(), None)
            .expect("room"),
    );
    drive().await;

    let _stopped = handle.stop().await.expect("the actor stops on request");

    for waiter in waiters {
        // The invariant: `stop` answers every pending oneshot, so each waiter
        // resolves — with a reply or with the channel closing — rather than
        // hanging past the watchdog.
        let _ = settle(waiter).await;
    }

    // The task ended: with the actor gone its channels are closed, so a command
    // sent after the stop cannot be delivered.
    drive().await;
    let after = handle.ids().next_turn();
    assert!(
        matches!(handle.leave(after), Err(RouterError::Closed)),
        "the actor task is ended, so nothing accepts a command after the stop"
    );
}

/// F11's `stopping` (rule F11, the Python's `router.stopping`, set first thing
/// in `Router.stop`): false while the router serves, true once a `Stop` has
/// been filed with the actor, and never back - the flag the HTTP layer reads to
/// know the server is going down.
#[tokio::test(start_paused = true)]
async fn stopping_turns_true_once_the_stop_is_filed() {
    let mut core = Core::new(Config::default());
    let (_model, _) = loaded_model(&mut core, "A");
    let handle = Router::spawn(core, BTreeMap::new(), None, Hooks::logging());

    assert!(!handle.stopping(), "a router that has not stopped is not stopping");

    let _stopped = handle.stop().await.expect("the actor stops on request");

    assert!(handle.stopping(), "the filed stop is published for the HTTP layer");
}

// ------------------------------------------------- the start-up registry ----

/// The two configured models (task 12c's `Up.names`, as the server config
/// names them): the alias and the model file's name.
const UP_NAMES: [(&str, &str); 2] = [("Alpha", "a.basalt"), ("Beta", "b.basalt")];

/// A router started with the start-up registry (task 12c's wiring, rule 12c):
/// every slot of `names` stands `starting`, the registration reports come in
/// through [`RouterHandle::registry`], and the core's books hold only what the
/// test filled before the spawn - a `Join` for a model that is not in them
/// stands at the registry's gate.
fn spawn_starting(core: Core, names: &[(&str, &str)]) -> RouterHandle {
    let registry = Registry::new(core.ids(), names.iter().copied());
    Router::spawn_with_registry(core, Some(registry), BTreeMap::new(), None, Hooks::logging())
}

/// The registry's published state as the HTTP layer reads it.
fn startup_view(handle: &RouterHandle) -> StartupView {
    handle
        .startup()
        .expect("this router was started with the registry")
        .borrow_and_update()
        .clone()
}

/// A round trip through the work channel: when the read is back, every
/// command sent before it has been read by the loop - one that the gate holds
/// included, so the published view says the truth about who stands waiting.
async fn synced(handle: &RouterHandle) {
    let waiter = handle.views(Views::Slots).expect("the actor takes the read");
    settle(waiter).await.expect("the views read always answers");
}

/// Wait for the next republished start-up state, bounded (the actor publishes
/// on every registry move).
async fn moved(startup: &mut watch::Receiver<StartupView>) -> StartupView {
    tokio::time::timeout(Duration::from_secs(10), startup.changed())
        .await
        .expect("the registration republishes")
        .expect("the actor still publishes");
    startup.borrow_and_update().clone()
}

/// Python: tests/test_startup.py::Loading::test_the_page_and_the_model_list_answer_before_any_model_exists
/// (adapted to the published view: it is the state the HTTP layer reads over
/// the `Router` there - the names resolve and the start-up text says how far
/// the checks got before any model exists).
#[tokio::test(start_paused = true)]
async fn the_page_and_the_model_list_answer_before_any_model_exists() {
    let handle = spawn_starting(Core::new(Config::default()), &UP_NAMES);
    let mut startup = handle.startup().expect("started with the registry");
    let view = startup.borrow_and_update().clone();
    assert!(
        view.registering() && !view.done(),
        "the server listens with every check running"
    );
    assert_eq!(view.shown(), None, "nothing stands to be shown");
    assert_eq!(view.fatal(), None);
    assert_eq!(
        view.starting_text(),
        "the server is starting: 0 of 2 models checked; try again shortly"
    );
    let beta = view.slots[1].model;
    assert_eq!(
        view.model_of("Beta"),
        Some(beta),
        "the alias answers before the Service was read"
    );
    assert_eq!(
        view.model_of("b.basalt"),
        Some(beta),
        "and so does the model file's name"
    );
    assert_eq!(view.lookup("Gamma"), None);
}

/// Python: tests/test_startup.py::Waiting::test_a_request_waits_for_its_model_to_register
/// (adapted: the request is a `Join` on the handle and the wait is the gate -
/// the command never reaches the core's books while its slot stands; the
/// registration wakes it and the core takes the turn).
#[tokio::test(start_paused = true)]
async fn a_request_waits_for_its_model_to_register() {
    let handle = spawn_starting(Core::new(Config::default()), &UP_NAMES);
    let beta = startup_view(&handle).slots[1].model;
    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, beta, true, false, None, String::new())
        .expect("room on the bounded channel");
    synced(&handle).await;
    let view = startup_view(&handle);
    assert_eq!(view.waiting, 1, "the join for Beta stands in the registry");
    // `Up.register`: the slots come up, and the parked request wakes.
    handle
        .registry()
        .ready(0, Checked::served("Alpha"))
        .expect("the report stands");
    handle
        .registry()
        .ready(1, Checked::served("Beta"))
        .expect("the report stands");
    handle.registry().finish().expect("the report stands");
    synced(&handle).await;
    let stopped = handle.stop().await.expect("the actor stops");
    assert_eq!(
        stopped.models.get(&beta).expect("Beta registered").name,
        "Beta",
        "the registration took the model into the core's books"
    );
    assert!(
        stopped.turns.contains_key(&turn),
        "the woken `Join` reached the core - its turn is in the books"
    );
    drop(waiter); // the request now lives or dies by the scheduler's word, not the gate's
}

/// Python: tests/test_startup.py::Waiting::test_a_model_that_is_up_does_not_wait_for_the_others
/// (adapted: the model already in the core's books goes through the gate at
/// once - its request is granted while the other slot still stands `starting`).
#[tokio::test(start_paused = true)]
async fn a_model_that_is_up_does_not_wait_for_the_others() {
    let mut core = Core::new(Config::default());
    let (alpha, replica) = loaded_model(&mut core, "Alpha");
    let registry = Registry::new(core.ids(), UP_NAMES.iter().copied());
    let handle = Router::spawn_with_registry(core, Some(registry), BTreeMap::new(), None, Hooks::logging());
    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, alpha, true, false, None, String::new())
        .expect("room on the bounded channel");
    assert_eq!(
        settle(waiter).await.expect("the loaded model answers at once"),
        Reply::Granted { turn, replica },
        "Beta's check still running holds nothing Alpha owes"
    );
    assert_eq!(startup_view(&handle).waiting, 0, "the gate never held the request");
}

/// Python: tests/test_startup.py::Waiting::test_the_wait_is_bounded_and_ends_in_503_with_retry_after
/// (adapted to the actor: the wait runs out at `REGISTER_WAIT_S` with the
/// Python's start-up text as the 503's body; the `Retry-After` header is the
/// HTTP layer's reading of the same answer, pinned in the server tests).
#[tokio::test(start_paused = true)]
async fn the_wait_is_bounded_and_ends_in_503_with_retry_after() {
    let handle = spawn_starting(Core::new(Config::default()), &UP_NAMES);
    let beta = startup_view(&handle).slots[1].model;
    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, beta, true, false, None, String::new())
        .expect("room on the bounded channel");
    synced(&handle).await;
    assert_eq!(startup_view(&handle).waiting, 1);
    // Nothing is left to do but wait for the deadline, so the mock clock runs
    // it out; the answer is the start-up 503, the Python's text as it stands.
    let reply = tokio::time::timeout(Duration::from_secs(120), waiter)
        .await
        .expect("the bound answers the standing request")
        .expect("the answer travels on the waiter's own channel");
    let Reply::Error {
        error: Outcome::ModelUnavailable { message },
    } = reply
    else {
        panic!("the wait ran out without the start-up answer: {reply:?}");
    };
    assert_eq!(
        message,
        "the server is starting: 0 of 2 models checked; try again shortly"
    );
    assert_eq!(startup_view(&handle).waiting, 0, "nothing stands after its bound");
}

/// Python: tests/test_startup.py::Waiting::test_a_model_whose_checks_failed_answers_with_the_reason
/// (adapted: the refused model's request is answered at the gate with
/// `ModelUnavailable` carrying the Python's `f"{name} did not start: {error}"`
/// text, and it never stands waiting).
#[tokio::test(start_paused = true)]
async fn a_model_whose_checks_failed_answers_with_the_reason() {
    let handle = spawn_starting(Core::new(Config::default()), &UP_NAMES);
    handle
        .registry()
        .failed(1, "the file was unreadable")
        .expect("the report stands");
    synced(&handle).await;
    let beta = startup_view(&handle).slots[1].model;
    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, beta, true, false, None, String::new())
        .expect("room on the bounded channel");
    let reply = settle(waiter).await.expect("the refused model answers at once");
    let Reply::Error {
        error: Outcome::ModelUnavailable { message },
    } = reply
    else {
        panic!("the refused model answered something else: {reply:?}");
    };
    assert_eq!(message, "Beta did not start: the file was unreadable");
    assert_eq!(startup_view(&handle).waiting, 0);
}

/// design.md §3.3's "every waiter answered": a stop ends the requests standing
/// in the registry too - their channels close, which the HTTP layer answers as
/// the 503 every gone-router command gets.
#[tokio::test(start_paused = true)]
async fn a_stop_answers_the_request_standing_in_the_registry() {
    let handle = spawn_starting(Core::new(Config::default()), &UP_NAMES);
    let beta = startup_view(&handle).slots[1].model;
    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, beta, true, false, None, String::new())
        .expect("room on the bounded channel");
    synced(&handle).await;
    assert_eq!(startup_view(&handle).waiting, 1);
    handle.stop().await.expect("the actor stops");
    assert!(
        matches!(settle(waiter).await, Err(RouterError::Closed)),
        "the standing request is answered by the shutdown, not left hanging"
    );
}

/// A whole-start failure is the registry's fatal, published like every other
/// move (rule 12c, `give_up` -> `Registry.abort`; the server ends with it -
/// here the published state is the actor's half of that word).
#[tokio::test(start_paused = true)]
async fn the_abort_publishes_the_fatal_start() {
    let handle = spawn_starting(Core::new(Config::default()), &UP_NAMES);
    let mut startup = handle.startup().expect("started with the registry");
    handle
        .registry()
        .abort("no gpu on this machine")
        .expect("the report stands");
    let view = moved(&mut startup).await;
    assert_eq!(view.fatal(), Some("no gpu on this machine"));
    assert!(view.done(), "the start is over");
    // A request after the abort's finish answers at once: `done` closes the
    // wait, and the still-`starting` slot reads the start-up answer (rule 12c,
    // `Registry.wait` over `fatal`).
    let beta = view.slots[1].model;
    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, beta, true, false, None, String::new())
        .expect("room on the bounded channel");
    let reply = settle(waiter).await.expect("the finished start answers at once");
    assert!(
        matches!(
            reply,
            Reply::Error {
                error: Outcome::ModelUnavailable { .. }
            }
        ),
        "the aborted start answers its requests the start-up way: {reply:?}"
    );
}
