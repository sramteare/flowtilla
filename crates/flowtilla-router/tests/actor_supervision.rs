//! The actor's supervision and its shutdown (task 12b, `docs/plan.md` §6;
//! `docs/design.md` §3.3, rule F11) and the router halves of the Python's
//! `serve/tests/test_loading.py`.
//!
//! Supervision, `docs/design.md` §3.3, is four rules and this file pins each
//! one where it can be seen: an effect task that panics is reported as a
//! failed `OpDone` and the actor goes on; an op past its deadline has its task
//! stopped where it stands and is reported failed; a completion the core no
//! longer has - swept by its deadline or of an older generation - is logged and
//! ignored, never applied and never a panic; and the end of the task is the
//! shutdown order: no new work, every waiter answered, then the engines in the
//! Python's order, the loaded model before the parked ones, each with a bounded
//! wait.
//!
//! The load-path rows are the same tests' router halves: the Python's
//! `GatedEngine` is here an engine whose start parks on a `go` notice, so a
//! test can see the state a load holds requests in and let it end. Their engine
//! halves are phase 2, listed at the bottom of this comment.
//!
//! Time is tokio's paused clock (`start_paused`), so a wait the actor never
//! answers fails at the test's own watchdog instead of hanging, and a deadline
//! is something the test brings with `tokio::time::advance`.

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
use flowtilla_engine::outcome::{EngineError, EngineResult};
use tokio::sync::Notify;

use flowtilla_router::actor::{Hooks, KillHook, ReplicaBackend, ReplyWaiter, Router, RouterError};
use flowtilla_router::bounds::{self, OP_DEADLINE, OP_DRAIN_WAIT, STOP_WAIT};
use flowtilla_router::core::state::{Config, Core};
use flowtilla_router::core::types::{
    Effect, Event, Generation, LoadKind, ModelId, Op, OpId, OpKind, OpResult, ReplicaId, ReplicaState, Reply, Views,
};
use flowtilla_router::driver::Driver;

mod common;

use common::{cold_replica, registered_model};

/// Watchdog of "this waiter is answered": on the paused clock an answer that
/// comes arrives on the actor's next scheduling pass, so a waiter still waiting
/// after this one never will.
const HELD_WAIT: Duration = Duration::from_secs(1);

/// How long [`settle`] waits before calling a routed reply lost (the watchdog
/// `tests/actor.rs` uses under the same name).
const ANSWER_WAIT: Duration = Duration::from_secs(60);

/// Drive the runtime a few scheduling passes so everything already in a channel
/// and every spawned effect task runs to its parked state.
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

/// Whether the waiter is still waiting: the Rust shape of the Python's
/// `self.assertTrue(t.is_alive())` - held, not answered. The waiter is borrowed,
/// so a test can look at the same request again after the load ends.
async fn held(waiter: &mut ReplyWaiter) -> bool {
    tokio::time::timeout(HELD_WAIT, waiter).await.is_err()
}

/// The reply a waiter has already been given, waiting no longer than the
/// watchdog of a held request: `None` says it is still waiting, and anything
/// else is the answer that came.
async fn reply_now(waiter: &mut ReplyWaiter) -> Option<Reply> {
    tokio::time::timeout(HELD_WAIT, &mut *waiter)
        .await
        .ok()
        .and_then(Result::ok)
}

/// [`settle`] over a waiter the test keeps.
async fn served(waiter: &mut ReplyWaiter) -> Result<Reply, RouterError> {
    tokio::time::timeout(ANSWER_WAIT, waiter)
        .await
        .unwrap_or_else(|_| panic!("the actor never answered the waiter"))
}

/// A core with one model registered and cold: what the start-up registry leaves
/// a model that has not loaded (T12, P1).
fn cold_model(core: &mut Core, name: &str) -> (ModelId, ReplicaId) {
    let model = core.next_model();
    let replica = cold_replica(core, model, None);
    registered_model(core, name, model, vec![replica], Vec::new());
    (model, replica)
}

/// A core whose one model is loaded and resident with a running engine (T12,
/// T13 step 9): the state a request is granted against at once and that an
/// idle unload ends.
fn resident_model(core: &mut Core, name: &str, pid: u32) -> (ModelId, ReplicaId) {
    let (model, replica) = cold_model(core, name);
    let generation = core.next_generation();
    core.replicas.get_mut(&replica).expect("the engine").state = ReplicaState::Resident {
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

/// The same model with its engine asleep in the model cache: the state a parked
/// replica stands in (R3.1) and that a shutdown ends after the loaded one.
fn parked_replica(core: &mut Core, name: &str) -> (ModelId, ReplicaId) {
    let (model, replica) = cold_model(core, name);
    let generation = core.next_generation();
    core.replicas.get_mut(&replica).expect("the engine").state = ReplicaState::Parked {
        placement: None,
        generation,
        held_mib: 2048,
    };
    core.residents.push(model);
    (model, replica)
}

/// The map the actor is spawned with, over one engine per replica.
fn backends(entries: Vec<(ReplicaId, Arc<dyn ReplicaBackend>)>) -> BTreeMap<ReplicaId, Arc<dyn ReplicaBackend>> {
    entries.into_iter().collect()
}

/// The answer a start that got its weights back hands the actor.
fn ready() -> Ready {
    Ready {
        slots: 1,
        max_context: 4096,
        info: BTreeMap::new(),
    }
}

/// Counts one running op future, up on entry and down when it is dropped: a
/// test reads it to tell an op the actor *stopped* from one that is merely
/// still running.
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

/// What one engine does when its load is asked for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Start {
    /// `GatedEngine.restart`: report the spawn, then wait for `go`.
    Gated,
    /// An engine that spawns and never answers readiness.
    Hangs,
    /// An op future that panics on the spot: design.md §3.3's caught panic.
    Panics,
    /// Answers at once.
    Answers,
}

/// The Python's `GatedEngine` (`serve/tests/test_loading.py` L27) in Rust: the
/// load reports its spawn, parks on the `go` notice and can fail there, and
/// every engine call is counted on the shutdown's ordering clock so a test can
/// read the order they happened in.
struct Engine {
    mode: Start,
    pid: u32,
    /// `GatedEngine.go`: the test's word that the load may end.
    go: Arc<Notify>,
    /// `GatedEngine.entered`: the load reached the engine.
    entered: Arc<Notify>,
    /// Why the start fails once `go` comes (`GatedEngine.fail`).
    fail: Option<&'static str>,
    /// An engine that answers no ending call: what the shutdown's bound is for.
    hangs_end: bool,
    /// How many starts this engine was asked for (`GatedEngine.restarts`).
    starts: AtomicUsize,
    /// The op futures running on it right now.
    live: Arc<AtomicUsize>,
    /// The shutdown's ordering clock, shared by every engine of a test.
    seq: Arc<AtomicUsize>,
    /// Where that clock stood when this engine was unloaded / evicted / woken;
    /// 0 says never.
    unload_at: AtomicUsize,
    evict_at: AtomicUsize,
    wake_at: AtomicUsize,
}

impl Engine {
    fn new(mode: Start, pid: u32) -> Self {
        Self::over(mode, pid, Arc::new(AtomicUsize::new(0)))
    }

    /// The same engine, ending nothing: the shutdown's bound is what it tests.
    fn wedged(mode: Start, pid: u32) -> Self {
        let mut engine = Self::new(mode, pid);
        engine.hangs_end = true;
        engine
    }

    fn over(mode: Start, pid: u32, seq: Arc<AtomicUsize>) -> Self {
        Self {
            mode,
            pid,
            go: Arc::new(Notify::new()),
            entered: Arc::new(Notify::new()),
            fail: None,
            hangs_end: false,
            starts: AtomicUsize::new(0),
            live: Arc::new(AtomicUsize::new(0)),
            seq,
            unload_at: AtomicUsize::new(0),
            evict_at: AtomicUsize::new(0),
            wake_at: AtomicUsize::new(0),
        }
    }

    /// Let the load (or the wake) end.
    fn go(&self) {
        self.go.notify_one();
    }

    /// The next stamp of the shared shutdown clock.
    fn stamp(&self) -> usize {
        self.seq.fetch_add(1, Ordering::SeqCst) + 1
    }

    fn started(&self) -> usize {
        self.starts.load(Ordering::SeqCst)
    }

    /// The op future of a start: the spawn report first (so the core can book
    /// the pid tree and the load's own pid), then the gate, then the answer.
    fn start_op(
        &self,
        generation: EngineGeneration,
        on_spawn: SpawnReport,
    ) -> impl Future<Output = EngineResult<Ready>> + Send {
        self.starts.fetch_add(1, Ordering::SeqCst);
        let mode = self.mode;
        let pid = self.pid;
        let go = Arc::clone(&self.go);
        let entered = Arc::clone(&self.entered);
        let live = Arc::clone(&self.live);
        let fail = self.fail;
        async move {
            assert!(mode != Start::Panics, "the engine's start future panicked");
            on_spawn(Spawned {
                pids: vec![pid],
                generation,
            });
            entered.notify_one();
            let _guard = LiveGuard::new(live);
            if mode == Start::Hangs {
                std::future::pending::<()>().await;
            }
            go.notified().await;
            match fail {
                Some(why) => Err(EngineError::Start(why.to_string())),
                None => Ok(ready()),
            }
        }
    }
}

impl Backend for Engine {
    fn start(
        &self,
        _spec: &LaunchSpec,
        generation: EngineGeneration,
        on_spawn: SpawnReport,
    ) -> impl Future<Output = EngineResult<Ready>> + Send {
        self.start_op(generation, on_spawn)
    }

    fn unload(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.unload_at.store(self.stamp(), Ordering::SeqCst);
        let hang = self.hangs_end;
        async move {
            if hang {
                std::future::pending::<()>().await;
            }
            Ok(())
        }
    }

    fn park(&self, _fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        async { Err(EngineError::Unsupported("this engine does not park")) }
    }

    fn wake(&self, _free_mib: &[(u32, u64)]) -> impl Future<Output = EngineResult<()>> + Send {
        self.wake_at.store(self.stamp(), Ordering::SeqCst);
        let go = Arc::clone(&self.go);
        let live = Arc::clone(&self.live);
        async move {
            let _guard = LiveGuard::new(live);
            go.notified().await;
            Ok(())
        }
    }

    fn evict(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.evict_at.store(self.stamp(), Ordering::SeqCst);
        let hang = self.hangs_end;
        async move {
            if hang {
                std::future::pending::<()>().await;
            }
            Ok(())
        }
    }

    fn sleep(&self, _fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        async { Err(EngineError::Unsupported("this engine does not sleep")) }
    }

    fn wake_from_sleep(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.wake_at.store(self.stamp(), Ordering::SeqCst);
        let go = Arc::clone(&self.go);
        let live = Arc::clone(&self.live);
        async move {
            let _guard = LiveGuard::new(live);
            go.notified().await;
            Ok(())
        }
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
        "supervision".to_string()
    }
}

/// The kill seam of the supervision rows: it only records what the core asked
/// the actor to end (design.md §4.1: "only the actor kills").
#[derive(Default)]
struct Killed {
    times: AtomicUsize,
    last_pid: AtomicUsize,
}

impl KillHook for Killed {
    fn kill(&self, pid: u32) {
        self.times.fetch_add(1, Ordering::SeqCst);
        self.last_pid.store(pid as usize, Ordering::SeqCst);
    }
}

/// Hooks whose kill seam records and whose persist seam only logs.
fn hooks(kill: Arc<Killed>) -> Hooks {
    Hooks {
        kill,
        persist: Hooks::logging().persist,
    }
}

/// The pid the replica's own state names.
fn pid_of(driver: &Driver, replica: ReplicaId) -> Option<u32> {
    driver
        .core()
        .replicas
        .get(&replica)
        .map(|entry| flowtilla_router::core::transitions::replica_pid(&entry.state))
        .unwrap_or_default()
}

// --------------------------------------------------------------------------------
// The five supervision rows
// --------------------------------------------------------------------------------

/// An effect task that panics is caught and reported as a failed `OpDone`, and
/// the actor goes on (design.md §3.3): the core's op state machine takes its
/// failure transition - here F1's transaction (task 5e) runs on the panicking
/// load: the swap's record goes, the batch it was opening is failed once with
/// the op's outcome, and the raw failure stands on the model - and the actor
/// still answers a stop. Without the catch the completion is simply lost: the
/// swap stands at `Loading` forever and the only thing that ends it is the op's
/// 30 min bound.
#[tokio::test(start_paused = true)]
async fn a_panicking_op_is_reported_failed_and_the_actor_goes_on() {
    // The default hook would print the panic for a test that only wants its
    // books; the panic is a value the actor catches.
    std::panic::set_hook(Box::new(|_| {}));
    let mut core = Core::new(Config::default());
    let (model, replica) = cold_model(&mut core, "A");
    let engine = Arc::new(Engine::new(Start::Panics, 4711));
    let backends = backends(vec![(replica, engine)]);
    let handle = Router::spawn(core, backends, None, Hooks::logging());

    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, model, true, false, None, String::new())
        .expect("the swap's load goes on the bounded channel");
    drive().await;

    let stopped = handle.stop().await.expect("the actor goes on after a panic");
    let reply = settle(waiter).await.expect("the panicking load's batch is answered");
    // F1 (task 5e): the failed swap's record goes - it does not stay at a
    // `Failing` phase - and the batch it was opening is failed once with the
    // op's outcome, the panic carried through `load_failure` (F2), while the
    // raw failure stands on the model (F3).
    assert!(
        stopped.swap.is_none(),
        "F1: the panicking load's swap is gone, not left standing: {:?}",
        stopped.swap
    );
    match reply {
        Reply::Failed { error, .. } => assert!(
            error.to_string().contains("panicked"),
            "the batch was failed with the panic as its error, not with anything else: {error}"
        ),
        other @ (Reply::Granted { .. }
        | Reply::Turn { .. }
        | Reply::Preloaded { .. }
        | Reply::Unloaded { .. }
        | Reply::Reserved { .. }
        | Reply::Released { .. }
        | Reply::Slept { .. }
        | Reply::Cards(_)
        | Reply::Slots(_)
        | Reply::Metrics(_)
        | Reply::Stopped
        | Reply::Error { .. }) => {
            panic!("the panicking load answered its waiter with {other:?}, not with the failure")
        }
    }
    assert!(
        stopped
            .errors
            .get(&model)
            .is_some_and(|error| error.contains("panicked")),
        "F3: the raw failure stands on the model: {:?}",
        stopped.errors.get(&model)
    );
    assert!(
        stopped.ops.is_empty(),
        "F1: the op goes with the swap - nothing is waiting on it any more"
    );
    let _ = std::panic::take_hook();
}

/// An op past its deadline is aborted, not merely unanswered, and reported
/// failed (design.md §3.3): the start future is dropped where it stands (its
/// live guard runs down), the failure transaction (F1, task 5e) takes the swap
/// gone with the overrun kept as the model's failure, and the replica no
/// longer carries the dead load.
#[tokio::test(start_paused = true)]
async fn a_timed_out_op_is_aborted_and_reported_failed() {
    let mut core = Core::new(Config::default());
    let (model, replica) = cold_model(&mut core, "A");
    let engine = Arc::new(Engine::new(Start::Hangs, 4711));
    let live = Arc::clone(&engine.live);
    let backends = backends(vec![(replica, engine)]);
    let handle = Router::spawn(core, backends, None, Hooks::logging());

    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, model, true, false, None, String::new())
        .expect("the swap's load goes on the bounded channel");
    drive().await;
    assert_eq!(live.load(Ordering::SeqCst), 1, "the load is running");

    tokio::time::advance(OP_DEADLINE + Duration::from_secs(1)).await;
    drive().await;

    assert_eq!(
        live.load(Ordering::SeqCst),
        0,
        "the timed-out op was stopped where it stood, not left running"
    );
    let stopped = handle.stop().await.expect("the actor stops on request");
    // The waiting request is answered with a failure. Which bound's failure it
    // is - the queue's own deadline or the op's overrun - is the queue rule's
    // business: the two bounds are the same 30 min here and one `Tick` folds
    // the queue's first, so this row pins that the op's own outcome was
    // reported and kept rather than the text the waiter reads.
    let answer = settle(waiter).await.expect("the timed-out load's waiter is answered");
    assert!(
        matches!(answer, Reply::Failed { .. }),
        "the timed-out load's waiter was answered with {answer:?}, not with a failure"
    );
    // F1 (task 5e): the failed swap's record goes - it does not stay at a
    // `Failing` phase - and the overrun the op was reported failed with stands
    // on the model (F3).
    assert!(
        stopped.swap.is_none(),
        "F1: the timed-out load's swap is gone, not left standing: {:?}",
        stopped.swap
    );
    assert!(
        stopped
            .errors
            .get(&model)
            .is_some_and(|error| error.contains("deadline")),
        "F3: the overrun the timed-out op was reported with stands on the model: {:?}",
        stopped.errors.get(&model)
    );
}

/// A completion of an op the core no longer has is stale and is ignored with a
/// log (design.md §4.1: ids are never reused "so a stale completion is logged
/// and ignored"): the core answers it with exactly one `Effect::Log` and moves
/// no book, so a report of a swept or superseded op can neither fail a turn the
/// core already settled nor restart an engine it already left.
#[test]
fn a_stale_opdone_is_ignored_with_a_log_and_moves_no_book() {
    let mut driver = Driver::new(Config::default());
    let (model, replica) = {
        let core = driver.core_mut();
        cold_model(core, "A")
    };
    let before = format!("{:?}", driver.core().replicas.get(&replica).map(|entry| &entry.state));

    // An op id the table never had, and one it no longer holds: the same shape
    // for the core, and the shape a swept load's late answer and an old
    // generation's answer both arrive in.
    for op in [OpId(9_999), OpId(0)] {
        let effects = driver.step(Event::OpDone {
            op,
            result: Ok(OpResult::Loaded { measured_mib: None }),
        });
        assert_eq!(
            effects.len(),
            1,
            "a stale completion of op {op:?} moves nothing but a log line"
        );
        match &effects[0] {
            Effect::Log { line } => assert!(line.contains("gone"), "the log names what happened to the op: {line}"),
            other @ (Effect::Reply(_)
            | Effect::StartOp { .. }
            | Effect::Kill { .. }
            | Effect::PersistRamNeeds
            | Effect::ReadRam) => {
                panic!("a stale completion answered with {other:?}, not with a log")
            }
        }
    }
    assert_eq!(
        format!("{:?}", driver.core().replicas.get(&replica).map(|entry| &entry.state)),
        before,
        "the stale load's answer did not move the replica it named"
    );
    assert!(
        driver.core().residents.is_empty(),
        "and it made nothing resident: {model:?} is still what the registry left it"
    );
    driver.assert_invariants();
}

/// The same rule end to end: the actor's own deadline report for a load the
/// core's sweep has already taken is a stale completion, and the shutdown's
/// books are the sweep's - a `Stuck` replica and a kill - not the late answer's
/// (design.md §3.3: the overrun is reported by the deadline timer *and* swept,
/// so one of the two is always late).
#[tokio::test(start_paused = true)]
async fn a_late_report_after_the_sweep_leaves_the_books_and_the_actor_alone() {
    let mut core = Core::new(Config::default());
    let (model, replica) = cold_model(&mut core, "A");
    let engine = Arc::new(Engine::new(Start::Hangs, 4711));
    let killed = Arc::new(Killed::default());
    let handle = Router::spawn(
        core,
        backends(vec![(replica, engine)]),
        None,
        hooks(Arc::clone(&killed)),
    );

    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, model, true, false, None, String::new())
        .expect("the swap's load goes on the bounded channel");
    drive().await;

    tokio::time::advance(OP_DEADLINE + Duration::from_secs(1)).await;
    drive().await;

    let stopped = handle
        .stop()
        .await
        .expect("a late completion does not take the actor down");
    let _ = settle(waiter).await;

    assert!(
        stopped.ops.is_empty(),
        "the swept op is out of the table and a late answer does not put it back"
    );
    assert_eq!(
        killed.times.load(Ordering::SeqCst),
        1,
        "the hung load was ended once, by the sweep that took its op"
    );
    assert!(matches!(
        stopped.replicas.get(&replica).map(|entry| &entry.state),
        Some(ReplicaState::Stuck { pid: 4711, .. })
    ));
}

/// A spawn of a generation the replica has already left books nothing (rule
/// M5's shape: an older generation is refused; design.md §4.1: "the pid tree is
/// the part the card choice reads"): the tree of the load that is running now
/// stays the tree the core owns, and the late report is logged. This is also
/// the half of the hung-load rule that the sweep needs - see
/// [`a_spawned_load_books_its_pid_on_the_load_and_a_stale_one_books_nothing`].
#[test]
fn a_spawned_load_books_its_pid_on_the_load_and_a_stale_one_books_nothing() {
    let mut driver = Driver::new(Config::default());
    let (_model, replica) = {
        let core = driver.core_mut();
        cold_model(core, "A")
    };
    let running = driver.core_mut().next_generation();
    driver.core_mut().replicas.get_mut(&replica).expect("the engine").state = ReplicaState::Loading {
        op: OpId(7),
        placement: None,
        generation: running,
        pid: None,
        kind: LoadKind::Weights,
    };
    let op_deadline = driver.now() + bounds::OP_DEADLINE;
    driver.core_mut().ops.insert(
        OpId(7),
        Op {
            target: replica,
            kind: OpKind::Load,
            deadline: op_deadline,
        },
    );

    let effects = driver.step(Event::Spawned {
        replica,
        generation: Generation(running.0 - 1),
        pids: vec![111],
    });
    assert_eq!(
        pid_of(&driver, replica),
        None,
        "a spawn of an older generation books no pid on the load that is running"
    );
    assert!(
        matches!(effects.as_slice(), [Effect::Log { .. }]),
        "and it answers with a log: {effects:?}"
    );

    let effects = driver.step(Event::Spawned {
        replica,
        generation: running,
        pids: vec![222, 223],
    });
    assert!(effects.is_empty(), "the load's own spawn moves no book but the pid");
    assert_eq!(
        pid_of(&driver, replica),
        Some(222),
        "the load's own pid is booked on the state that carries it, so its \
         deadline sweep sees a process and ends it"
    );
    assert_eq!(
        driver.core().pids.get(&replica).cloned().unwrap_or_default(),
        vec![222, 223],
        "and the tree is the router's own"
    );
    driver.assert_invariants();
}

/// A load that hangs *after* it was spawned is swept to `Stuck` and killed
/// (design.md §4.5: a state whose overrun names a process ends by a hard kill,
/// never by being forgotten): the spawn books its pid on the load, so the
/// deadline sweep finds the process and asks the actor - the one killer - to
/// end it. Before the pid was booked the sweep read a replica with no process
/// and sent it to `Cold`, leaving the engine the router started holding its
/// memory forever.
#[tokio::test(start_paused = true)]
async fn a_load_that_hangs_after_its_spawn_is_swept_stuck_and_killed() {
    let mut core = Core::new(Config::default());
    let (model, replica) = cold_model(&mut core, "A");
    let engine = Arc::new(Engine::new(Start::Hangs, 4711));
    let gate = Arc::clone(&engine);
    let killed = Arc::new(Killed::default());
    let handle = Router::spawn(
        core,
        backends(vec![(replica, engine)]),
        None,
        hooks(Arc::clone(&killed)),
    );

    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, model, true, false, None, String::new())
        .expect("the swap's load goes on the bounded channel");
    drive().await;
    assert_eq!(gate.started(), 1, "the load reached the engine and reported its spawn");

    tokio::time::advance(OP_DEADLINE + Duration::from_secs(1)).await;
    drive().await;

    assert_eq!(
        killed.times.load(Ordering::SeqCst),
        1,
        "the core asked the actor to end the process the hung load left running"
    );
    assert_eq!(killed.last_pid.load(Ordering::SeqCst), 4711);
    let stopped = handle.stop().await.expect("the actor stops on request");
    let _ = settle(waiter).await;
    assert!(
        matches!(
            stopped.replicas.get(&replica).map(|entry| &entry.state),
            Some(ReplicaState::Stuck { pid: 4711, .. })
        ),
        "the replica a hung load left is Stuck with the process it names, not Cold"
    );
}

// --------------------------------------------------------------------------------
// The shutdown order
// --------------------------------------------------------------------------------

/// `stop()` is F11's order made bounded: no new work is taken, every waiter is
/// answered, the running effects end within the drain bound, and the whole
/// shutdown ends inside the bound the caller waits with - so a wedged engine can
/// delay the end but never hang it (design.md §3.3).
#[tokio::test(start_paused = true)]
async fn stop_answers_every_waiter_and_ends_within_its_bound() {
    let mut core = Core::new(Config::default());
    let (model, replica) = cold_model(&mut core, "A");
    let engine = Arc::new(Engine::new(Start::Hangs, 4711));
    let handle = Router::spawn(core, backends(vec![(replica, engine)]), None, Hooks::logging());

    // A load that never ends, and waiters queued behind it: every one of them
    // must be answered by the stop, none may hang past the watchdog.
    let mut waiters = Vec::new();
    let load_turn = handle.ids().next_turn();
    waiters.push(
        handle
            .join(load_turn, model, true, false, None, String::new())
            .expect("room on the bounded channel"),
    );
    for _ in 0..3 {
        let turn = handle.ids().next_turn();
        waiters.push(
            handle
                .join(turn, model, true, false, None, String::new())
                .expect("room"),
        );
    }
    waiters.push(handle.views(Views::Metrics).expect("room"));
    drive().await;

    let at = tokio::time::Instant::now();
    let stopped = handle.stop().await.expect("the actor ends within the stop bound");
    let waited = at.elapsed();
    assert!(
        waited >= OP_DRAIN_WAIT,
        "the drain waited for the op task it held: {waited:?}"
    );
    assert!(
        waited <= STOP_WAIT,
        "the shutdown of a router with one wedged op ended within the bound its caller waits with: {waited:?}"
    );
    for waiter in waiters {
        let _ = settle(waiter).await;
    }
    assert!(
        !stopped.turns.is_empty(),
        "the stop left the core's books to the caller"
    );
}

/// The first word of the shutdown is the Python's `stopping = True`
/// (`serve/router.py` L757): from there the actor takes no new work. What its
/// queue already held is still taken and answered - each command becomes the turn
/// it took in the `Core` the shutdown hands back, and its waiter is answered, so
/// the books do not lose a request that arrived before the stop - and the door
/// then closes, so a command sent after the stop is refused there instead of
/// queued behind a shutdown that would never run it.
///
/// adapted: once task 5e's `crate::schedule::on_stop` sets `Core::stopping`, the
/// same drain answers these turns with F11's own error, "the server is stopping"
/// (`crate::schedule::on_join`, rule T2: later joins fail at once); until then it
/// answers them by the closing of the actor's channels, which is a refusal and
/// never a hang.
#[tokio::test(start_paused = true)]
async fn a_stop_takes_no_new_work_and_answers_what_the_queue_held() {
    let mut core = Core::new(Config::default());
    let (model, replica) = cold_model(&mut core, "A");
    let engine = Arc::new(Engine::new(Start::Hangs, 4711));
    let handle = Router::spawn(core, backends(vec![(replica, engine)]), None, Hooks::logging());

    // The work queue filled to its depth and then refused: nothing yields to the
    // runtime while it is sent, so the actor has taken none of it and the whole
    // backlog is still there when the stop is handled.
    let mut queued = Vec::new();
    loop {
        let turn = handle.ids().next_turn();
        match handle.join(turn, model, true, false, None, String::new()) {
            Ok(waiter) => queued.push((turn, waiter)),
            Err(RouterError::Busy) => break,
            Err(other) => panic!("the work queue refused its own depth with {other:?}"),
        }
    }
    let backlog = queued.len();
    assert!(
        backlog >= 4,
        "a queue that still holds {backlog} commands is a queue a stop can catch"
    );

    // Ask for the stop without giving the actor a pass before it: `Timeout`
    // polls the future it wraps first, and that future's first step is the send
    // of the `Stop`, so the stop stands in the actor's report queue while the
    // backlog still stands in its work queue. The zero bound drops the wait, not
    // the request; the `stop()` below waits the shutdown out.
    let asked = tokio::time::timeout(Duration::ZERO, handle.stop()).await;
    assert!(asked.is_err(), "the stop is asked for and its wait left running");
    let late = handle.ids().next_turn();
    let stopped = handle
        .stop()
        .await
        .expect("the actor ends within its bound, wedged load and all");

    for (turn, mut waiter) in queued.drain(..) {
        let answer = tokio::time::timeout(ANSWER_WAIT, &mut waiter)
            .await
            .expect("a command the queue held is answered, never hung");
        match answer {
            // Task 5e's `Core::stopping` will make this the whole answer: F11's
            // own error, "the server is stopping".
            Ok(reply) => assert!(
                matches!(reply, Reply::Failed { .. } | Reply::Turn { .. }),
                "the command the queue held was answered {reply:?}, not refused: {turn:?}"
            ),
            // The actor ended and its channels with it: a refusal the waiter
            // sees at once, which is the answer design.md §3.3 promises.
            Err(RouterError::Closed) => {}
            Err(other) => panic!("the queued turn {turn:?} was answered {other:?}"),
        }
        assert!(
            stopped.turns.contains_key(&turn),
            "the request that arrived before the stop is a turn the stopping server still accounts for"
        );
    }
    assert!(
        matches!(
            handle.join(late, model, true, false, None, String::new()),
            Err(RouterError::Closed)
        ),
        "a command sent after the stop is refused at the door, not queued behind the shutdown"
    );
}

/// The engines end in the Python's order: F11 closes the replicas of the
/// residents and only then the parked ones, because - the Python's own comment,
/// `serve/router.py` L776 - "the loaded model ends first: a parked one gets its
/// VRAM back to exit". And the shutdown of engines that answer is prompt: the
/// bound is what a wedged engine costs, not what every shutdown pays.
#[tokio::test(start_paused = true)]
async fn a_shutdown_ends_the_loaded_model_before_the_parked_one() {
    let mut core = Core::new(Config::default());
    let seq = Arc::new(AtomicUsize::new(0));
    let (loaded_model_id, loaded_replica) = resident_model(&mut core, "A", 4242);
    let (_parked_model_id, parked_replica) = parked_replica(&mut core, "B");
    let loaded = Arc::new(Engine::over(Start::Answers, 4242, Arc::clone(&seq)));
    let parked = Arc::new(Engine::over(Start::Answers, 4343, Arc::clone(&seq)));
    let loaded_unload = Arc::clone(&loaded);
    let parked_evict = Arc::clone(&parked);
    let handle = Router::spawn(
        core,
        backends(vec![
            (loaded_replica, loaded as Arc<dyn ReplicaBackend>),
            (parked_replica, parked as Arc<dyn ReplicaBackend>),
        ]),
        None,
        Hooks::logging(),
    );
    let at = tokio::time::Instant::now();
    let stopped = handle.stop().await.expect("the actor stops on request");
    let waited = at.elapsed();

    let unloaded = loaded_unload.unload_at.load(Ordering::SeqCst);
    let evicted = parked_evict.evict_at.load(Ordering::SeqCst);
    assert_ne!(unloaded, 0, "the loaded model's engine was ended");
    assert_ne!(evicted, 0, "the parked model's engine was thrown away");
    assert!(
        unloaded < evicted,
        "the loaded model ended first ({unloaded}) and the parked one after it ({evicted}): \
         a parked model gets its VRAM back to exit"
    );
    assert!(
        waited < OP_DRAIN_WAIT,
        "engines that answer cost the shutdown nothing but the calls: {waited:?}"
    );
    assert!(stopped.residents.contains(&loaded_model_id));
}

/// An engine that answers no ending call is waited for no longer than its own
/// shutdown ladder and then left (design.md §3.1: every wait has a deadline;
/// rule F11 closes every engine, so one that cannot end is a loud record and a
/// bounded delay, never a hang), and the shutdown still ends inside the bound
/// its caller waits with.
#[tokio::test(start_paused = true)]
async fn a_shutdown_waits_an_engine_out_no_longer_than_its_ladder() {
    let mut core = Core::new(Config::default());
    let (model, replica) = resident_model(&mut core, "A", 4242);
    let engine = Arc::new(Engine::wedged(Start::Answers, 4242));
    let ended = Arc::clone(&engine);
    let handle = Router::spawn(core, backends(vec![(replica, engine)]), None, Hooks::logging());

    let at = tokio::time::Instant::now();
    let stopped = handle
        .stop()
        .await
        .expect("a wedged engine delays the end but cannot hang it");
    let waited = at.elapsed();
    assert_ne!(ended.unload_at.load(Ordering::SeqCst), 0, "the end was asked for");
    assert!(
        waited >= OP_DRAIN_WAIT && waited <= STOP_WAIT,
        "one wedged engine costs exactly its ladder, inside the caller's bound: {waited:?}"
    );
    assert!(stopped.residents.contains(&model));
}

// --------------------------------------------------------------------------------
// The router halves of serve/tests/test_loading.py
// --------------------------------------------------------------------------------

/// Python: tests/test_loading.py::Loading::test_start_up_load_serves_the_page_and_holds_requests_until_loaded
///
/// The router half of the wait: a request that arrives while its model loads is
/// held - its waiter gets no answer at all - while the read-only views keep
/// answering, which is the Python's "the page is up, the request is held, not
/// answered". The answer the held request gets after the load, and what the
/// page shows while loading, are the engine and HTTP halves below.
#[tokio::test(start_paused = true)]
async fn a_request_that_arrives_while_its_model_loads_is_held_not_answered() {
    let mut core = Core::new(Config::default());
    let (model, replica) = cold_model(&mut core, "A");
    let engine = Arc::new(Engine::new(Start::Gated, 4711));
    let handle = Router::spawn(core, backends(vec![(replica, engine)]), None, Hooks::logging());

    let turn = handle.ids().next_turn();
    let mut waiter = handle
        .join(turn, model, true, false, None, String::new())
        .expect("the request that makes it load is taken");
    drive().await;

    assert!(
        held(&mut waiter).await,
        "the request that arrived mid-load is held, not answered"
    );
    // The page and the views answer while the load holds the model.
    let view = handle
        .views(Views::Metrics)
        .expect("a view is new work, and there is room");
    assert!(
        settle(view).await.is_ok(),
        "the read-only views answer while a load holds the model"
    );
    handle.stop().await.expect("the actor stops on request");
}

/// Python: tests/test_loading.py::Loading::test_lazy_first_request_loads_through_the_same_state
/// Python: tests/test_loading.py::Loading::test_start_up_load_streams_after_the_wait
///
/// The held request is served when the load ends: the same turn the load was
/// waiting for is granted once the weights are back (T13 step 9), and the one
/// load the first request started is the only start the engine saw.
#[tokio::test(start_paused = true)]
async fn a_request_held_by_a_load_is_granted_when_the_load_ends() {
    let mut core = Core::new(Config::default());
    let (model, replica) = cold_model(&mut core, "A");
    let engine = Arc::new(Engine::new(Start::Gated, 4711));
    let gate = Arc::clone(&engine);
    let handle = Router::spawn(core, backends(vec![(replica, engine)]), None, Hooks::logging());

    let turn = handle.ids().next_turn();
    let mut waiter = handle
        .join(turn, model, true, false, None, String::new())
        .expect("the first request takes its turn");
    drive().await;
    assert_eq!(gate.started(), 1, "the request started the load");
    assert!(held(&mut waiter).await, "and is held by it");

    gate.go();
    drive().await;

    let reply = served(&mut waiter).await.expect("the held request is answered");
    assert_eq!(reply, Reply::Granted { turn, replica }, "served after the wait");
    let stopped = handle.stop().await.expect("the actor stops on request");
    assert!(
        matches!(
            stopped.replicas.get(&replica).map(|entry| &entry.state),
            Some(ReplicaState::Resident { .. })
        ),
        "the load left its engine resident"
    );
    assert_eq!(gate.started(), 1, "waiters did not start it again");
}

/// Python: tests/test_loading.py::Loading::test_props_and_v1_load_sent_mid_load_wait_for_it
///
/// adapted: the router's half of it - a second request that arrives while the
/// model loads waits in exactly the state the first one is held in: it is held,
/// it starts no second engine, and it is answered when the one load ends. The
/// Python's `POST /v1/load` and `/props` answer from that same state; that is
/// rule F9, whose `crate::placements::on_load` is task 8b's yet, and the HTTP
/// shape of an answer is phase 2.
#[tokio::test(start_paused = true)]
async fn a_request_sent_mid_load_waits_in_the_same_state() {
    let mut core = Core::new(Config::default());
    let (model, replica) = cold_model(&mut core, "A");
    let engine = Arc::new(Engine::new(Start::Gated, 4711));
    let gate = Arc::clone(&engine);
    let handle = Router::spawn(core, backends(vec![(replica, engine)]), None, Hooks::logging());

    let first = handle.ids().next_turn();
    let mut waiter = handle
        .join(first, model, true, false, None, String::new())
        .expect("the request that made it load is taken");
    let second = handle.ids().next_turn();
    let mut mid_load = handle
        .join(second, model, true, false, None, String::new())
        .expect("the request sent mid-load is taken");
    drive().await;

    assert!(held(&mut waiter).await, "the request that made it load is held");
    assert!(
        held(&mut mid_load).await,
        "the request sent mid-load waits in the same state"
    );
    assert_eq!(gate.started(), 1, "a request mid-load starts no second engine");

    gate.go();
    drive().await;

    assert!(
        matches!(served(&mut waiter).await.expect("answered"), Reply::Granted { .. }),
        "the request that made it load is served by the load it waited for"
    );
    assert!(
        served(&mut mid_load).await.is_ok(),
        "the request sent mid-load is answered"
    );
    assert_eq!(gate.started(), 1, "and it started no second engine either");
    handle.stop().await.expect("the actor stops on request");
}

/// Python: tests/test_loading.py::Loading::test_a_load_waits_for_a_turn_the_drain_bound_would_have_given_up_on
///
/// adapted: R7c's router half - the drain bound is the drain path's, not the
/// request path's. A request that arrived while the model loads waits through a
/// whole engine drain bound (`DRAIN_FIFO_S`; the Python patches it to 0.2 s and
/// lets 0.6 s pass under a load that takes longer) and is neither refused nor
/// given up on with a stuck engine; when the load ends it is served. What the
/// Python holds meanwhile is the model's fifo, which belongs to the engine
/// session and to phase 2, so the wait ported here is the queue's - and the
/// grant of a second turn beside a running one is the engine's slot story, not
/// the router's.
#[tokio::test(start_paused = true)]
async fn a_request_queued_behind_a_load_outlives_the_drain_bound() {
    let mut core = Core::new(Config::default());
    let (model, replica) = cold_model(&mut core, "A");
    let engine = Arc::new(Engine::new(Start::Gated, 4711));
    let gate = Arc::clone(&engine);
    let handle = Router::spawn(core, backends(vec![(replica, engine)]), None, Hooks::logging());

    let first = handle.ids().next_turn();
    let mut load_turn = handle
        .join(first, model, true, false, None, String::new())
        .expect("the request that made it load is taken");
    let waiting = handle.ids().next_turn();
    let mut waiter = handle
        .join(waiting, model, true, false, None, String::new())
        .expect("the request behind it is taken");
    drive().await;

    let past_the_drain_bound = Duration::from_secs(flowtilla_engine::bounds::DRAIN_FIFO_S) + Duration::from_secs(1);
    tokio::time::advance(past_the_drain_bound).await;
    drive().await;

    assert_eq!(
        reply_now(&mut waiter).await,
        None,
        "the drain bound is not the request path's: the waiting request is still waiting, \
         neither refused nor given up on with a stuck engine"
    );
    assert_eq!(gate.started(), 1, "and the waiting request started no second load");

    gate.go();
    drive().await;
    assert!(
        matches!(served(&mut waiter).await.expect("answered"), Reply::Granted { .. }),
        "the request that waited through the bound is served by the load it waited for"
    );
    let _ = served(&mut load_turn).await;
    handle.stop().await.expect("the actor stops on request");
}

// --------------------------------------------------------------------------------
// test_loading.py's halves this task does not port
// --------------------------------------------------------------------------------
//
// The engine and HTTP halves, phase 2 (they need the engine's own loading
// report, the HTTP layer's shapes, or the browser):
//
// * `Loading.test_start_up_load_serves_the_page_and_holds_requests_until_loaded`
//   - what the page and `/metrics` show while loading (`live.state`,
//     `live.load.percent`, `live.load.gib` from the engine's log line) and the
//     answer the held request is then served with: HTTP and engine.
// * `Loading.test_open_waits_for_the_load_and_fires_once`,
//   `Loading.test_open_does_not_fire_when_the_load_fails`,
//   `Loading.test_open_is_immediate_without_a_start_up_load` -
//   `serve.server.open_when_ready`: the browser opened once the model is up.
// * `Loading.test_start_up_load_streams_after_the_wait` - the streamed tokens
//   themselves (`data: [DONE]`, `finish_reason`). Its wait half is ported above
//   as [`a_request_held_by_a_load_is_granted_when_the_load_ends`].
// * `Loading.test_failed_start_up_load_answers_waiting_requests_in_each_apis_shape`
//   - the OpenAI, Anthropic and Responses shapes of a failed load. Its router
//   half - every waiting request answered with the load's error - is F1's batch
//   failure, which task 5e has landed and the two failure rows above pin at the
//   actor's level; what remains unported is the API shapes, phase 2.
// * `Loading.test_props_sent_mid_load_gets_the_failed_loads_503` - the 503 of a
//   waiting `/props`: the API shape, phase 2, over that same landed failure.
// * `Loading.test_wake_from_sleep_loads_through_the_same_state` - showing a wake
//   as the loading state (`live.load.kind == "wake"`). Its router half, a request
//   for a sleeping engine that wakes it with no swap, is already ported at the
//   Core level as `tests/swap.rs::a_request_for_a_sleeping_engine_wakes_it_with_no_swap`.
// * `Loading.test_post_load_waits_in_the_same_state` - the `POST /load` command
//   itself waits in the loading state: rule F9, whose
//   `crate::placements::on_load` is task 8b's.
// * `Loading.test_reload_after_idle_unload_loads_through_the_same_state` - the
//   idle unload that makes the reload necessary: rule F10, whose
//   `crate::schedule::on_unload` is tasks 5a and 5d's. The reload's own wait is
//   the state [`a_request_held_by_a_load_is_granted_when_the_load_ends`] ports.
// * `Loading.test_ui_shows_the_loading_text` - `serve/web/app.js` and its CSS.
//
// One row of the file has no router half to port at all: the second turn beside
// a running one is admitted by the engine's slots, not by the queue
// (`crate::schedule::grant::admit`), so
// `Loading.test_a_load_waits_for_a_turn_the_drain_bound_would_have_given_up_on`
// is ported above only as far as the queue's own wait.
