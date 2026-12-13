//! Mutation-test hardening for `flowtilla-router` (task mut-m4): one focused
//! test per surviving mutant, each naming its mutant(s) as
//! `<file>:<line>:<col>`. Core-level rows drive the pure `Driver`; the actor
//! rows drive the real actor on tokio's paused clock, as `tests/rv_exit.rs`
//! and `tests/actor_supervision.rs` do.

#![allow(
    clippy::doc_markdown,
    clippy::duration_suboptimal_units,
    clippy::expect_used,
    clippy::missing_docs_in_private_items,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::fake_api::{FakeLog, Gate};

use flowtilla_router::actor::{Hooks, KillHook, ReplicaBackend, Router};
use flowtilla_router::api::{Setup, SlotEntry};
use flowtilla_router::bounds::OP_DEADLINE;
use flowtilla_router::core::state::{Config, Core};
use flowtilla_router::core::types::{
    Effect, Event, Generation, Join, ModelId, OpId, OpKind, Outcome, ReplicaId, ReplicaState, Reply, TurnId, TurnState,
};
use flowtilla_router::driver::Driver;
use flowtilla_router::park::evict;

mod common;

use common::{cards, cold_replica, drive, granted, registered_model, resident_generation, resident_with_pid, settle};

// ------------------------------------------------------------ the local fixtures ----

/// A replica that is up on `pid` (T12): resident, and the registry's book says
/// so (`tests/rv_exit.rs`'s fixture of the same shape).
fn up(driver: &mut Driver, replica: ReplicaId, pid: u32) {
    let generation = driver.core_mut().next_generation();
    driver.core_mut().replicas.get_mut(&replica).expect("the engine").state = ReplicaState::Resident {
        placement: None,
        generation,
        pid: Some(pid),
        draining: None,
        drain_deadline: None,
    };
    driver.core_mut().pids.insert(replica, vec![pid]);
}

/// A pool of `count` engines, each on its own card, all up (P1).
fn pool_of(driver: &mut Driver, name: &str, count: usize) -> (ModelId, Vec<ReplicaId>) {
    let model = driver.core().next_model();
    let replicas: Vec<ReplicaId> = (0..count)
        .map(|index| {
            let card = u32::try_from(index).expect("a small card");
            cold_replica(driver.core_mut(), model, cards(&[card]))
        })
        .collect();
    registered_model(driver.core_mut(), name, model, replicas.clone(), Vec::new());
    driver.core_mut().models.get_mut(&model).expect("the model").pool = true;
    driver.core_mut().residents.push(model);
    driver.core_mut().current = Some(model);
    (model, replicas)
}

/// The replica a granted turn runs on.
fn running_on_of(d: &Driver, turn: TurnId) -> ReplicaId {
    let TurnState::Running { replica, .. } = d.core().turns[&turn].state else {
        panic!("turn {turn:?} is not running: {:?}", d.core().turns[&turn].state);
    };
    replica
}

/// A generation turn of a pool (`tests/rv_exit.rs`'s join of the same shape).
fn join_with_session(d: &mut Driver, model: ModelId, session: Option<[u8; 16]>) -> TurnId {
    let turn = d.core_mut().next_turn();
    d.step(Event::Join(Join {
        turn,
        model,
        holds: true,
        own_generation: true,
        session,
        prefix: String::new(),
    }));
    turn
}

/// The (one) `StartOp` of `kind` an effect list started.
fn one_of(effects: &[Effect], kind: OpKind) -> OpId {
    effects
        .iter()
        .find_map(|effect| {
            if let Effect::StartOp { op, kind: started, .. } = effect {
                (*started == kind).then_some(*op)
            } else {
                None
            }
        })
        .expect("the op of this kind is started")
}

/// The kill seam: records only what the core asked the actor to end.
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

fn hooks(kill: Arc<Killed>) -> Hooks {
    Hooks {
        kill,
        persist: Hooks::logging().persist,
        accounting: Hooks::logging().accounting,
    }
}

// -------------------------------------------------------------- registry.rs ----

/// `registry.rs:171:13: replace && with || in on_process_exited` and
/// `registry.rs:193:5: replace turn_running_on -> bool with true`. Only a
/// tree's LEADER is ever reported gone - the owner thread waits its own child
/// and reports that one pid (`flowtilla-engine/src/openai_child/backend.rs`
/// 1143, 1190, 1225) - so a report can only name the process the replica's own
/// state names. A report at the generation that state carries is therefore no
/// test of them: with no turn running `placements::on_process_exited` ends the
/// replica `Cold` and takes the tree out (`schedule::fail::end_corpse`) over
/// whatever the registry booked, and with a turn running the three readings all
/// leave the same empty "exited, not yet ended" mark (the row's second half
/// pins it). What does tell them apart is the report the tree answers to and the
/// state denies - a process id reused, the replaced start's report arriving late
/// (rule M5, the case `placements` refuses): the original books the pid out of
/// the tree and leaves the engine `Resident` and serving, while both mutants
/// read the death as a turn's and stamp the LIVING engine with the empty mark -
/// which `schedule::grant::engine_lives` reads as a corpse the grant refuses for
/// good. The row rules that mark off a living engine and pins the serving;
/// whether the reported pid stays in the books is a design question reported
/// separately, so the row does not pin it.
#[test]
fn a_stale_report_of_a_reused_pid_leaves_the_living_engine_serving() {
    let mut d = Driver::new(Config::default());
    let (a, replica) = resident_with_pid(&mut d, "a", 4243);
    let generation = resident_generation(d.core(), replica);
    // The engine's own process first, then its sidecars (rule R1.2).
    d.core_mut().pids.insert(replica, vec![4243, 4244]);

    // The late report of the start that was replaced, naming the pid the
    // running start reused: the tree names it, the state's generation does not.
    let older = Generation(generation.0 - 1);
    let exited = d.step(Event::ProcessExited {
        pid: 4243,
        generation: older,
    });
    assert!(exited.is_empty(), "the exit report books itself: {exited:?}");
    assert!(
        d.core().pids.get(&replica).is_none_or(|tree| !tree.is_empty()),
        "a death the replica's own generation denies stamps no 'exited, not yet ended' mark: {:?}",
        d.core().pids
    );
    assert!(
        matches!(d.core().replicas[&replica].state, ReplicaState::Resident { .. }),
        "the report of an older generation owns this process no more than its state does: {:?}",
        d.core().replicas[&replica].state
    );
    d.assert_invariants();

    // The engine the books still count is the one the next request runs on.
    // The mutants have no grant to answer here: the mark they stamped reads as
    // an engine with nothing under it, so the request is never served again.
    let mark = d.mark();
    let turn = d.join(a);
    assert_eq!(
        granted(d.effects_since(mark)),
        vec![turn],
        "the living engine goes on serving"
    );
    assert!(
        matches!(d.core().turns[&turn].state, TurnState::Running { .. }),
        "the engine a stale report named still serves: {:?}",
        d.core().turns[&turn].state
    );
    d.assert_invariants();

    // The mark's home, for the reading to be seen beside it: the same leader
    // report at the generation the state DOES carry, under a turn running on it
    // - the one case `RunningTurnNotResident` holds, and the case the mutants
    // and the original read alike (which is why this half stands no test of
    // them). The tree is left empty, the state stays `Resident`, and the corpse
    // is what the grant reads; the pool row
    // `a_pool_grant_skips_the_session_replica_whose_engine_died` pins where such
    // a request goes instead.
    let mut d = Driver::new(Config::default());
    let (a, replica) = resident_with_pid(&mut d, "a", 4343);
    let generation = resident_generation(d.core(), replica);
    d.core_mut().pids.insert(replica, vec![4343, 4344]);
    let turn = d.join(a);
    assert!(
        matches!(d.core().turns[&turn].state, TurnState::Running { .. }),
        "the turn runs on the engine that goes under it"
    );

    d.step(Event::ProcessExited { pid: 4343, generation });
    assert_eq!(
        d.core().pids.get(&replica).map(Vec::as_slice),
        Some([].as_slice()),
        "the death under a turn leaves the empty mark the turn's leave ends: {:?}",
        d.core().pids
    );
    assert!(
        matches!(d.core().replicas[&replica].state, ReplicaState::Resident { .. }),
        "the running turn keeps the replica Resident: {:?}",
        d.core().replicas[&replica].state
    );
    d.assert_invariants();
}

// ------------------------------------------------------------ placements.rs ----

/// `placements.rs:259:49: replace && with || in on_process_exited`. A report
/// naming the replica's CURRENT process with an OLDER generation is stale
/// (rule M5): the start that runs now owns that process and the replica
/// stands where it is. `||` matches on the pid alone and ends the living
/// engine as a corpse.
#[test]
fn a_report_naming_an_older_generation_moves_nothing() {
    let mut d = Driver::new(Config::default());
    let (_a, replica) = resident_with_pid(&mut d, "a", 4243);
    let generation = resident_generation(d.core(), replica);
    d.core_mut().pids.insert(replica, vec![4243]);
    let older = Generation(generation.0 - 1);

    d.step(Event::ProcessExited {
        pid: 4243,
        generation: older,
    });
    assert!(
        matches!(d.core().replicas[&replica].state, ReplicaState::Resident { .. }),
        "the report of an older generation owns this process no more than its state does: {:?}",
        d.core().replicas[&replica].state
    );
    d.assert_invariants();
}

// ------------------------------------------------------------ schedule/grant.rs ----

/// `schedule/grant.rs:215:63: replace && with || in grantable_replica`. A
/// pool's session-pinned replica whose engine died under its own turn is a
/// corpse: `Resident` (the turn's invariant) with an empty tree. The pick
/// still names it, and only `engine_lives` tells the grant away from it -
/// `||` grants on the corpse instead of on the sibling that is up.
#[test]
fn a_pool_grant_skips_the_session_replica_whose_engine_died() {
    let mut d = Driver::new(Config::default());
    let (a, engines) = pool_of(&mut d, "A", 2);
    let (r1, r2) = (engines[0], engines[1]);
    up(&mut d, r1, 4242);
    up(&mut d, r2, 4343);
    let generation = resident_generation(d.core(), r1);

    // The session's first turn lands on R1 and is remembered there (P2).
    let session = Some([7u8; 16]);
    let first = join_with_session(&mut d, a, session);
    assert_eq!(running_on_of(&d, first), r1, "the session's turn runs on R1");

    // R1's engine dies under that turn: the replica stays Resident (the turn's
    // invariant) and its tree goes empty - "exited, not yet ended".
    d.step(Event::ProcessExited { pid: 4242, generation });
    d.assert_invariants();
    assert!(
        matches!(d.core().replicas[&r1].state, ReplicaState::Resident { .. }),
        "the running turn keeps R1 Resident"
    );

    // The same session's next turn picks R1 again (P2's memory) - and must be
    // granted on the sibling, not on the corpse.
    let second = join_with_session(&mut d, a, session);
    assert_eq!(
        running_on_of(&d, second),
        r2,
        "the sibling that is up serves it, not the corpse the pick names"
    );
    d.assert_invariants();
}

// ------------------------------------------------------------ park/evict.rs ----

/// `park/evict.rs:107:35: replace && with || in answered`. An evict that
/// reports its ending failed before the op's bound is this handler's: the op
/// leaves the table and the copy's replica goes `Cold`, the warning logged.
/// `||` reads the error alone as an overrun and leaves both the op and the
/// state for a sweep that never comes.
#[test]
fn an_evict_that_fails_early_leaves_the_op_table_and_goes_cold() {
    let mut d = Driver::new(Config {
        cache_mib: 10_000,
        ..Config::default()
    });
    let (_m, replica, _placements) = common::parked_model(&mut d, "p", 0, 3_000, &[1]);
    d.core_mut().pids.insert(replica, vec![4343]);

    let mut effects = Vec::new();
    let now = d.now();
    evict::evict(d.core_mut(), replica, "the test", now, &mut effects);
    let evict_op = one_of(&effects, OpKind::Evict);

    // The engine answers the ending with a failure, well before the bound.
    let effects = d.complete_op(
        evict_op,
        Err(Outcome::EngineDied {
            message: "the ending failed".to_string(),
        }),
    );
    assert!(
        d.core().ops.is_empty(),
        "a failure before the bound is the handler's, not the sweep's: {:?}",
        d.core().ops
    );
    assert!(
        matches!(d.core().replicas[&replica].state, ReplicaState::Cold),
        "the copy is out of the books and the replica is Cold: {:?}",
        d.core().replicas[&replica].state
    );
    assert!(
        common::logs(&effects).contains("ending parked p failed"),
        "the failed ending is the warning: {effects:?}"
    );
    d.assert_invariants();
}

// ---------------------------------------------------------- actor/core_task.rs ----

/// The paused-clock body of the row below, run on its own thread there.
async fn registration_wait_body() {
    let mut setup = Setup::new(Config::default());
    let registry = setup.startup([SlotEntry::new("Gamma", "g.basalt", 4096)]);
    let (model_a, replica_a, _generation) = setup.resident("A", 0, 4242);
    let gate = Gate::new();
    let engine = Arc::new(FakeBackend::builder("A").gate_unload(Arc::clone(&gate)).build());
    let killed = Arc::new(Killed::default());
    let handle = setup.spawn_with_registry(
        registry,
        BTreeMap::from([(replica_a, engine as Arc<dyn ReplicaBackend>)]),
        None,
        hooks(Arc::clone(&killed)),
    );

    // The swept unload: its Tick runs, the op leaves the table, the deadline
    // stays in the past and the queue is empty - the actor parks.
    let unload_waiter = handle
        .unload(model_a, Some(replica_a), None, None)
        .expect("the unload goes on the bounded channel");
    drive().await;
    tokio::time::advance(OP_DEADLINE + Duration::from_secs(1)).await;
    drive().await;
    assert_eq!(killed.times.load(Ordering::SeqCst), 1);
    let _ = settle(unload_waiter).await.expect("the timed-out unload is answered");

    // A request for the slot that still registers: it waits on the
    // registration's bound, which the actor's loop owns and must come back
    // for. No explicit `advance`: the parked actor lets the paused clock
    // reach the wait's own bound.
    let slot_model = handle.startup().expect("the start-up registry").borrow().slots[0].model;
    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, slot_model, true, false, None, String::new())
        .expect("the join goes on the bounded channel");
    let answer = tokio::time::timeout(
        flowtilla_router::bounds::REGISTER_WAIT_S + Duration::from_secs(30),
        waiter,
    )
    .await
    .expect("the registration wait is rung at its bound")
    .expect("the wait answers");
    assert!(
        matches!(
            answer,
            Reply::Error {
                error: Outcome::ModelUnavailable { .. }
            }
        ),
        "the wait that ran out answers its start-up 503: {answer:?}"
    );
    gate.release();
    let _ = handle.stop().await;
}

/// How long the row below waits on its own thread's channel before it calls the
/// actor spun: a hung-run guard and not a timing assertion - the row's note says
/// what the original really takes and why the bound is load-sensitive.
const SPIN_WATCHDOG: Duration = Duration::from_secs(60);

/// `actor/core_task.rs:231:39: replace the match guard with false`. With the
/// state the sweep of an overrunning op leaves behind - the op table empty, the
/// queue empty, and `next_deadline` still naming a deadline in the past - the
/// actor parks, and every later event re-arms what it needs. Never parking
/// leaves the actor spinning a zero wait at the past deadline: the clock of a
/// paused-clock runtime never moves again, and the registration wait the loop
/// also owns - the one thing that must end on its bound - is never rung. The
/// body runs on its own std::thread over a paused-clock current-thread runtime
/// and this row waits a real-time [`SPIN_WATCHDOG`] on a channel for it, so the
/// mutant FAILS at the bound ("the actor spun: the registration wait was never
/// rung") instead of hanging the run.
///
/// On that timeout the spun thread is left behind: a thread spinning inside a
/// `block_on` cannot be joined (its future never completes) and cannot be
/// aborted (Rust has no forced unwinding of another thread), so the row records
/// nothing else and lets go of it. The leak is bounded and known:
///
/// * the gate runs these rows under `nextest`, one process per test, so the
///   leaked thread ends with that process;
/// * under a plain `cargo test` the spinning thread lives - and burns one core
///   - until the test binary exits; by then this row has already failed, and it
///     owns its runtime, its `Setup` and its engines, so no later assertion
///     reads anything the spinner touches;
/// * the bound is load-sensitive, since the original's own pass is waited on by
///   the wall clock: the original needs no measurable real time (three runs were
///   measured at 0 ms each - every wait inside it is the paused clock's virtual
///   time), so the bound stands at 60 s rather than the 20 s this row first
///   carried, far above the original and far below a run anyone would call hung.
#[test]
fn a_held_registration_wait_is_rung_after_the_swept_deadline_parked_the_actor() {
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .start_paused(true)
            .build()
            .expect("the paused-clock runtime of this row");
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            runtime.block_on(registration_wait_body());
        }));
        let _ = done_tx.send(outcome);
    });
    match done_rx.recv_timeout(SPIN_WATCHDOG) {
        Ok(Ok(())) => {}
        Ok(Err(payload)) => std::panic::resume_unwind(payload),
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
            panic!("the actor spun: the registration wait was never rung");
        }
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
            panic!("the row's own thread died before it answered");
        }
    }
}

/// `actor/core_task.rs:231:39 (guard -> true)`, `:231:68: replace && with ||`:
/// a core deadline still in the future while the queue is empty is the
/// actor's timer - the op table's armed bound is the first `Tick` that lets
/// the idle check run at all, and the check keeps its own deadline chain
/// from there. Dropping a future deadline parks the actor: the idle check
/// never runs and the engine idle past its bound is never slept.
#[tokio::test(start_paused = true)]
async fn an_idle_engine_sleeps_at_the_core_deadline_the_actor_kept() {
    let mut core = Core::new(Config {
        co_resident: true,
        idle_sleep: Some(Duration::from_secs(60)),
        ..Config::default()
    });
    let a = core.next_model();
    let replica_a = cold_replica(&mut core, a, Some(BTreeSet::from([0])));
    registered_model(&mut core, "A", a, vec![replica_a], Vec::new());
    let b = core.next_model();
    let replica_b = cold_replica(&mut core, b, Some(BTreeSet::from([1])));
    registered_model(&mut core, "B", b, vec![replica_b], Vec::new());
    let log = FakeLog::new();
    let engine_a = Arc::new(FakeBackend::builder("A").can_sleep(true).log(Arc::clone(&log)).build());
    let engine_b = Arc::new(FakeBackend::builder("B").log(Arc::clone(&log)).build());
    let handle = Router::spawn(
        core,
        BTreeMap::from([
            (replica_a, engine_a.clone() as Arc<dyn ReplicaBackend>),
            (replica_b, engine_b.clone() as Arc<dyn ReplicaBackend>),
        ]),
        None,
        Hooks::logging(),
    );

    // A request for the resident model stamps its idle clock (rule T7).
    let first = handle.ids().next_turn();
    let waiter = handle
        .join(first, a, true, false, None, String::new())
        .expect("the join goes on the bounded channel");
    drive().await;
    assert!(
        matches!(
            settle(waiter).await.expect("the resident serves"),
            Reply::Granted { .. }
        ),
        "the resident model grants"
    );
    handle.leave(first).expect("the leave goes on the channel");
    drive().await;

    // The co-resident load of B is an op: its table entry arms the core's
    // deadline. Once B is up and granted the table and the queue are empty -
    // the armed bound is all the core holds, and the actor keeps it as the
    // timer the idle check runs on.
    let second = handle.ids().next_turn();
    let waiter = handle
        .join(second, b, true, false, None, String::new())
        .expect("the co-resident load goes on the bounded channel");
    drive().await;
    assert!(
        matches!(
            settle(waiter).await.expect("the loaded model serves"),
            Reply::Granted { .. }
        ),
        "B loads co-resident and grants"
    );
    handle.leave(second).expect("the leave goes on the channel");
    drive().await;

    // Nothing is sent now: only the core's armed deadline can wake the actor.
    tokio::time::advance(OP_DEADLINE + Duration::from_secs(1)).await;
    drive().await;

    let stopped = handle.stop().await.expect("the actor stopped");
    assert_eq!(
        engine_a.sleeps(),
        1,
        "the idle check ran on the Tick the kept deadline brought, past the 60 s bound"
    );
    assert!(
        matches!(
            stopped.replicas[&replica_a].state,
            ReplicaState::Asleep { external: false, .. }
        ),
        "the idle engine is asleep: {:?}",
        stopped.replicas[&replica_a].state
    );
}
