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
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{
    Backend, Exit, Generation as EngineGeneration, LaunchSpec, ParkCheck, ParkOutcome, Ready, SpawnReport, Spawned,
};
use flowtilla_engine::capabilities::{Capabilities, MemoryModel};
use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::outcome::{EngineError, EngineResult};

use flowtilla_router::actor::{Hooks, ReplicaBackend, ReplyWaiter, Router, RouterError};
use flowtilla_router::bounds;
use flowtilla_router::bounds::WORK_QUEUE_CAPACITY;
use flowtilla_router::core::state::{Config, Core};
use flowtilla_router::core::types::{ModelId, ReplicaId, ReplicaState, Reply};

mod common;

use common::{cold_replica, registered_model};

/// How long [`settle`] waits on the mock clock before calling a routed reply
/// lost. On the paused clock a channel-driven answer arrives on the actor's
/// first scheduling pass and a timer-driven one after the clock auto-advances,
/// both far inside this; a reply the actor never routes leaves nothing to wake
/// the waiter, so the paused clock runs straight to this watchdog and the test
/// fails on `Elapsed` rather than hanging.
const ANSWER_WAIT: Duration = Duration::from_secs(60);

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

/// Drive the runtime a few scheduling passes so every command already in a
/// channel and every spawned effect task runs to its parked state.
async fn drive() {
    for _ in 0..16 {
        tokio::task::yield_now().await;
    }
}

/// Await a reply waiter, failing (not hanging) if the actor never answers it.
async fn settle(waiter: ReplyWaiter) -> Result<Reply, RouterError> {
    tokio::time::timeout(ANSWER_WAIT, waiter)
        .await
        .unwrap_or_else(|_| panic!("the actor never answered the waiter"))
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
        on_spawn: SpawnReport,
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
        Capabilities {
            can_unload: true,
            can_park: false,
            can_sleep: false,
            vision: false,
            memory_model: MemoryModel::Anonymous,
            multi_card: Vec::new(),
        }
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
