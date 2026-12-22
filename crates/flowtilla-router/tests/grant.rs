//! The grant rule at Core level (task 5a): a request takes a turn and is
//! granted when its model is current and nothing holds it back, queued in
//! arrival order otherwise; a leave frees its place and grants the next queued
//! request of the current model; when the current model has nothing running or
//! queued and another model waits, the swap to the first waiting model starts;
//! a turn the client never submitted loses its place; and a report for a turn
//! that no longer exists hits a tombstone instead of panicking.
//!
//! Python: `serve/tests/test_router.py` classes `Routing`, `Turns`,
//! `OneModel`, `ThirdModel` and `Residents`, ported without HTTP. A request is
//! an `Event::Join`, its answer the `Reply` effect, "the engine finished
//! loading" an `Event::OpDone` the test sends, and time passes by the driver's
//! clock jump. The swap's own phases (rule S1) are task 5b's, so a test that
//! needs one past "the swap starts" stops there.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unchecked_time_subtraction,
    clippy::unwrap_used
)]

use std::time::Duration;

use flowtilla_router::bounds;
use flowtilla_router::core::state::Config;
use flowtilla_router::core::types::{
    Effect, Event, Join, LoadKind, ModelId, OpKind, Outcome, ReplicaId, ReplicaState, Reply, SwapPhase, TurnId,
    TurnState,
};
use flowtilla_router::driver::Driver;

mod common;

use common::{cold_replica, registered_model};

/// A driver over a new core: the router's own defaults, co-resident off (T3).
fn driver() -> Driver {
    Driver::new(Config::default())
}

/// A model with one engine, registered and cold (T12, P1): what the start-up
/// registry leaves a model that has not loaded.
fn cold(driver: &mut Driver, name: &str) -> ModelId {
    let model = driver.core_mut().next_model();
    let replica = cold_replica(driver.core_mut(), model, None);
    registered_model(driver.core_mut(), name, model, vec![replica], Vec::new())
}

/// A model whose engine is loaded and that is `current` and resident (T12):
/// what a finished load leaves behind, rule T13 step 9 and task 5b's.
fn loaded(driver: &mut Driver, name: &str) -> ModelId {
    let model = cold(driver, name);
    let replica = engine(driver, model);
    let generation = driver.core_mut().next_generation();
    let entry = driver.core_mut().replicas.get_mut(&replica).expect("the engine");
    entry.state = ReplicaState::Resident {
        placement: None,
        generation,
        pid: Some(4242),
        draining: None,
        drain_deadline: None,
    };
    driver.core_mut().residents.push(model);
    driver.core_mut().current = Some(model);
    model
}

/// The model's first engine, the primary (P1).
fn engine(driver: &Driver, model: ModelId) -> ReplicaId {
    driver
        .core()
        .models
        .get(&model)
        .and_then(|entry| entry.replicas.first().copied())
        .expect("the model has an engine")
}

/// The models of the queued turns, in queue order (T1).
fn queued(driver: &Driver) -> Vec<ModelId> {
    driver
        .core()
        .queue
        .iter()
        .filter_map(|id| driver.core().turns.get(id).map(|turn| turn.model))
        .collect()
}

/// A request the engine has released: the event that takes its turn out of the
/// running set, naming the replica and the generation the request ran on
/// (design.md §3.2, rule T11).
fn ended(driver: &mut Driver, turn: TurnId) -> Vec<Effect> {
    let state = driver
        .core()
        .turns
        .get(&turn)
        .map(|entry| entry.state.clone())
        .expect("the turn exists");
    let (replica, generation) = match &state {
        TurnState::Running { replica, generation } => (*replica, *generation),
        TurnState::Queued { .. } | TurnState::Failed | TurnState::Left => {
            panic!("turn {turn:?} is not running: {state:?}")
        }
    };
    driver.step(Event::RequestEnded {
        turn,
        replica,
        generation,
        summary: None,
    })
}

/// The ops the core asked the actor to start, as (replica, kind).
fn ops(effects: &[Effect]) -> Vec<(ReplicaId, OpKind)> {
    effects.iter().filter_map(op_of).collect()
}

/// One `Effect::StartOp`, or `None` for any other effect.
fn op_of(effect: &Effect) -> Option<(ReplicaId, OpKind)> {
    match effect {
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
    }
}

/// The grants, as (turn, replica), in the order the core emitted them (T7).
fn grants(effects: &[Effect]) -> Vec<(TurnId, ReplicaId)> {
    effects.iter().filter_map(grant_of).collect()
}

/// One `Reply::Granted`, or `None` for any other effect.
fn grant_of(effect: &Effect) -> Option<(TurnId, ReplicaId)> {
    match effect {
        Effect::Reply(Reply::Granted { turn, replica }) => Some((*turn, *replica)),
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
    }
}

/// The refusals, as (turn, outcome) (T2, T10).
fn fails(effects: &[Effect]) -> Vec<(TurnId, Outcome)> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::Reply(Reply::Failed { turn, error }) => Some((*turn, error.clone())),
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
        })
        .collect()
}

/// The log lines, in order.
fn logs(effects: &[Effect]) -> Vec<String> {
    effects.iter().filter_map(log_of).collect()
}

/// One `Effect::Log`'s line, or `None` for any other effect.
fn log_of(effect: &Effect) -> Option<String> {
    match effect {
        Effect::Log { line } => Some(line.clone()),
        Effect::Reply(_)
        | Effect::StartOp { .. }
        | Effect::Kill { .. }
        | Effect::PersistRamNeeds
        | Effect::ReadRam
        | Effect::PidProbe { .. }
        | Effect::ApplyVramReserve { .. }
        | Effect::RequestAccounted { .. }
        | Effect::TotalsReset { .. }
        | Effect::SwapNote(_) => None,
    }
}

/// Python: tests/test_router.py::Routing::test_every_api_routes_by_name
///
/// adapted: the route table is the HTTP layer's (task 6), and by the time a
/// turn exists the handler has resolved the name; what is ported is that a turn
/// is taken for the model it names and answered on that model's engine.
#[test]
fn a_join_is_answered_on_the_model_it_names() {
    let mut driver = driver();
    let a = loaded(&mut driver, "A");
    let b = cold(&mut driver, "B");

    let mark = driver.mark();
    let first = driver.join(a);
    let second = driver.join(b);
    let effects = driver.effects_since(mark);

    assert_eq!(driver.core().turns.get(&first).map(|t| t.model), Some(a));
    assert_eq!(driver.core().turns.get(&second).map(|t| t.model), Some(b));
    assert_eq!(
        grants(effects),
        vec![(first, engine(&driver, a))],
        "the served name must be the model the request named"
    );
    assert_eq!(queued(&driver), vec![b], "B is not current, so it waits");
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Routing::test_a_refused_request_causes_no_swap
///
/// adapted: Python's refusals are body validations the handler answers before
/// any turn exists; the Core-level refusal is T2's sleep gate, and the rule the
/// two share is that a refused request starts no engine.
#[test]
fn a_refused_request_starts_no_engine() {
    let mut driver = driver();
    let a = loaded(&mut driver, "A");
    let b = cold(&mut driver, "B");
    driver.core_mut().sleep.external_sleep = Some(b);

    let held = Outcome::GpuBusy {
        message: "GPU control is held; POST /wake before using the model".to_string(),
        engine_refused: false,
    };
    let mark = driver.mark();
    let first = driver.join(a);
    let second = driver.join(b);
    let effects = driver.effects_since(mark);

    assert_eq!(fails(effects), vec![(first, held.clone()), (second, held)]);
    assert!(ops(effects).is_empty(), "a refused request started an engine");
    assert!(driver.core().queue.is_empty());
    assert!(driver.core().swap.is_none());
    assert_eq!(driver.core().running, 0);
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Routing::test_a_wrong_name_is_the_normal_error_with_no_swap
///
/// adapted: the 404 is the handler's (task 6) and the name is resolved before
/// this event exists; what the core owes is the other half - a join for a model
/// it does not know takes no turn and starts no engine, so the queue stays
/// empty and invariant I1 holds.
#[test]
fn a_join_for_an_unknown_model_takes_no_turn_and_starts_no_engine() {
    let mut driver = driver();
    let a = loaded(&mut driver, "A");
    let stranger = driver.core_mut().next_model();

    let mark = driver.mark();
    let turn = driver.join(stranger);
    let effects = driver.effects_since(mark);

    assert_eq!(effects.len(), 0, "{effects:?}");
    assert!(!driver.core().turns.contains_key(&turn));
    assert!(driver.core().queue.is_empty());
    assert!(driver.core().swap.is_none());
    assert_eq!(driver.core().current, Some(a), "the swap was started for it");
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Turns::test_running_requests_finish_before_a_swap
///
/// adapted: the held reply is a turn still `Running` and the engine events the
/// Python orders (`done`, `end`, `start`) are task 5b's swap phases; what is
/// ported is the order the core decides them in - nothing starts while a
/// request runs, and the swap to B begins when it ends.
#[test]
fn a_swap_waits_for_the_running_requests() {
    let mut driver = driver();
    let a = loaded(&mut driver, "A");
    let b = cold(&mut driver, "B");

    let first = driver.join(a);
    assert_eq!(grants(driver.effects()), vec![(first, engine(&driver, a))]);
    let waiting = driver.join(b);
    assert_eq!(queued(&driver), vec![b]);

    let mark = driver.mark();
    driver.advance(Duration::from_millis(150));
    assert!(
        ops(driver.effects_since(mark)).is_empty(),
        "a swap started while a request was running"
    );
    assert!(driver.core().swap.is_none());

    ended(&mut driver, first);
    let swap = driver
        .core()
        .swap
        .as_ref()
        .expect("the swap to B did not start when the request ended");
    assert_eq!(swap.target, b);
    assert_eq!(swap.olds, vec![a]);
    assert_eq!(swap.from, Some(a));
    assert_eq!(swap.phase, SwapPhase::Unloading);
    assert_eq!(swap.waiting, 1);
    assert_eq!(
        ops(driver.effects()),
        vec![(engine(&driver, a), OpKind::Unload)],
        "the swap's opening effect"
    );
    assert!(driver.core().queue.contains(&waiting));
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Turns::test_arrivals_for_the_loaded_model_do_not_overtake_a_waiting_swap
///
/// adapted: the queue order and the swap's target are the core's; the engine
/// order the Python asserts (`end A, start B, end B, start A` and the four
/// `gen`s) is task 5b's swap, so it is left there.
#[test]
fn arrivals_do_not_overtake_a_waiting_swap() {
    let mut driver = driver();
    let a = loaded(&mut driver, "A");
    let b = cold(&mut driver, "B");

    let first = driver.join(a);
    let _b1 = driver.join(b);
    let a2 = driver.join(a);
    let _b2 = driver.join(b);

    assert_eq!(queued(&driver), vec![b, a, b], "every arrival queues behind");
    assert!(driver.core().swap.is_none(), "the running request holds the swap");
    assert!(
        !matches!(
            driver.core().turns.get(&a2).map(|t| &t.state),
            Some(TurnState::Running { .. })
        ),
        "an arrival for the loaded model overtook the waiting swap"
    );

    ended(&mut driver, first);
    assert_eq!(
        driver.core().swap.as_ref().map(|swap| swap.target),
        Some(b),
        "the swap goes to the head, which is B"
    );
    assert_eq!(queued(&driver), vec![b, a, b], "the queue waits for the swap");
    assert_eq!(driver.core().running, 0);
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Turns::test_a_stream_of_one_model_cannot_starve_another
///
/// adapted: the Python runs two threads for five seconds and times B's answer;
/// the same rule (S4) at Core level is the queue's head deciding, so with A's
/// requests running the swap goes to B and not back to A.
#[test]
fn a_stream_of_one_model_cannot_starve_another() {
    let mut driver = driver();
    let a = loaded(&mut driver, "A");
    let b = cold(&mut driver, "B");

    let first = driver.join(a);
    let wanted = driver.join(b);
    for _ in 0..6 {
        driver.join(a);
    }
    assert_eq!(queued(&driver).first(), Some(&b), "B is the head, ahead of A's stream");
    assert_eq!(queued(&driver).len(), 7);

    ended(&mut driver, first);
    assert_eq!(
        driver.core().swap.as_ref().map(|swap| swap.target),
        Some(b),
        "B was starved by A's stream"
    );
    assert!(driver.core().queue.contains(&wanted));
    assert_eq!(driver.core().running, 0);
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Turns::test_mixed_traffic_is_served_in_batches_without_ping_pong
///
/// adapted: thirty-six threaded requests, "each engine runs alone" and
/// `swaps < 36` need the swap phases (task 5b); what is ported is T8's
/// batching - when the head is the current model every queued turn of it goes
/// at once, the ones queued behind another model included.
#[test]
fn a_batch_goes_in_one_pass() {
    let mut driver = driver();
    let a = loaded(&mut driver, "A");
    let b = cold(&mut driver, "B");

    let _running = driver.join(a);
    let b_turn = driver.join(b);
    let a1 = driver.join(a);
    let a2 = driver.join(a);
    assert_eq!(queued(&driver), vec![b, a, a]);

    let effects = driver.step(Event::Unsubmitted(b_turn));
    assert_eq!(
        grants(&effects),
        vec![(a1, engine(&driver, a)), (a2, engine(&driver, a))],
        "the batch goes in one pass, in queue order"
    );
    assert!(ops(&effects).is_empty(), "a batch must not swap");
    assert!(driver.core().queue.is_empty());
    assert_eq!(driver.core().running, 3, "the held request plus the batch");
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Turns::test_a_client_that_leaves_gives_its_place_up
///
/// adapted: the Python closes the socket and waits for the queue to empty, then
/// chats again; at Core level the client going away is `Event::Unsubmitted`,
/// and "no swap happened on its behalf" is "no `StartOp` was emitted".
#[test]
fn a_client_that_leaves_gives_its_place_up() {
    let mut driver = driver();
    let a = loaded(&mut driver, "A");
    let b = cold(&mut driver, "B");

    let running = driver.join(a);
    let b_turn = driver.join(b);
    assert_eq!(queued(&driver), vec![b]);

    let mark = driver.mark();
    driver.step(Event::Unsubmitted(b_turn));
    assert!(driver.core().queue.is_empty(), "the place went");
    assert!(
        ops(driver.effects_since(mark)).is_empty(),
        "a swap happened for a turn that left"
    );
    assert!(driver.core().swap.is_none());
    assert_eq!(driver.core().running, 1, "a queued turn counts in nothing");

    let again = driver.join(a);
    assert!(
        grants(driver.effects_since(mark)).contains(&(again, engine(&driver, a))),
        "the model still serves its own requests"
    );

    ended(&mut driver, running);
    assert!(driver.core().queue.is_empty());
    assert!(driver.core().swap.is_none());
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Turns::test_stopping_answers_the_waiting
///
/// adapted: the queued turns are failed by `stop()` (rule F11, task 5e); what
/// task 5a owns is T2 step 1 - a join that arrives during a stop is refused at
/// once with the stopping error, which task 6 maps to a 503.
#[test]
fn a_join_during_a_stop_is_refused_at_once() {
    let mut driver = driver();
    let a = loaded(&mut driver, "A");
    driver.core_mut().stopping = true;

    let stopping = Outcome::EngineDied {
        message: "the server is stopping".to_string(),
    };
    let mark = driver.mark();
    let turn = driver.join(a);
    let effects = driver.effects_since(mark);

    assert_eq!(fails(effects), vec![(turn, stopping)]);
    assert_eq!(
        driver.core().turns.get(&turn).map(|t| &t.state),
        Some(&TurnState::Failed)
    );
    assert!(driver.core().queue.is_empty());
    assert!(ops(effects).is_empty(), "a refused request started an engine");
    driver.assert_invariants();
}

/// Python: tests/test_router.py::OneModel::test_a_lone_service_never_queues
///
/// adapted: the Python builds a `Router` with one `Service` and asserts
/// `wait(turn, 0)`, `worker is None` and `not multi`; at Core level the lone
/// service is the one resident model T12's init makes current, "never queues"
/// is the grant at once, and "no worker" is no op started and an empty queue.
#[test]
fn a_lone_service_never_queues() {
    let mut driver = driver();
    let only = loaded(&mut driver, "M");

    let mark = driver.mark();
    let turn = driver.join(only);
    let effects = driver.effects_since(mark);

    assert_eq!(grants(effects), vec![(turn, engine(&driver, only))]);
    assert!(driver.core().queue.is_empty(), "a lone service never queues");
    assert!(ops(effects).is_empty(), "a lone service started a worker");
    assert!(driver.core().swap.is_none());
    assert_eq!(driver.core().running, 1);

    driver.step(Event::Leave(turn));
    assert_eq!(driver.core().running, 0);
    assert!(driver.core().queue.is_empty());
    driver.assert_invariants();
}

/// Python: tests/test_router.py::ThirdModel::test_a_third_entry_needs_nothing_more
///
/// adapted: the Python chats C, A, B, C over HTTP and reads `/v1/models`; at
/// Core level the same four joins take turns by the one rule, in arrival order,
/// and the swap goes to the head. The `/v1/models` row is task 13's.
#[test]
fn a_third_entry_needs_nothing_more() {
    let mut driver = driver();
    let a = loaded(&mut driver, "A");
    let b = cold(&mut driver, "B");
    let c = cold(&mut driver, "C");

    let turns: Vec<TurnId> = [c, a, b, c].iter().map(|model| driver.join(*model)).collect();
    assert_eq!(turns.len(), 4);
    assert_eq!(queued(&driver), vec![c, a, b, c], "arrival order, three models");

    let swap = driver.core().swap.as_ref().expect("the swap to the head did not start");
    assert_eq!(swap.target, c);
    assert_eq!(swap.olds, vec![a]);
    assert_eq!(swap.waiting, 1, "the queue held one turn when the swap started");
    assert_eq!(ops(driver.effects()), vec![(engine(&driver, a), OpKind::Unload)]);
    assert_eq!(driver.core().running, 0);
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Residents::test_residents_follow_current_and_running_by_follows_running
///
/// adapted: `running` and `running_by` follow the grants and the leaves, which
/// is task 5a's; `residents` moves when a swap finishes (rule T13 step 9), so
/// the test hands B over the way 5b will and ports the counters either side.
#[test]
fn running_by_follows_the_turns() {
    let mut driver = driver();
    let a = loaded(&mut driver, "A");
    let b = cold(&mut driver, "B");

    assert_eq!(driver.core().running, 0);
    assert!(driver.core().running_by.is_empty());

    let first = driver.join(a);
    assert_eq!(driver.core().running, 1);
    assert_eq!(driver.core().running_by.get(&a), Some(&1));

    ended(&mut driver, first);
    assert_eq!(driver.core().running, 0);
    assert_eq!(driver.core().running_by.get(&a), Some(&0), "the counter keeps its key");

    // B takes over the way a finished swap leaves it (T13 step 9, task 5b's): A
    // is out - a finished unload leaves its engine `Cold` - and B stands as the
    // one resident and current, its engine loaded.
    let old = engine(&driver, a);
    let replica = engine(&driver, b);
    let generation = driver.core_mut().next_generation();
    driver.core_mut().residents.retain(|model| *model != a);
    driver.core_mut().residents.push(b);
    driver.core_mut().current = Some(b);
    driver.core_mut().replicas.get_mut(&old).expect("the old engine").state = ReplicaState::Cold;
    let entry = driver.core_mut().replicas.get_mut(&replica).expect("the engine");
    entry.state = ReplicaState::Resident {
        placement: None,
        generation,
        pid: Some(4343),
        draining: None,
        drain_deadline: None,
    };

    let held = driver.join(b);
    assert_eq!(driver.core().running, 1);
    assert_eq!(driver.core().running_by.get(&b), Some(&1));
    assert_eq!(driver.core().running_by.get(&a), Some(&0));

    ended(&mut driver, held);
    assert_eq!(driver.core().running, 0);
    assert_eq!(driver.core().running_by.get(&b), Some(&0));
    assert_eq!(driver.core().residents, vec![b]);
    assert_eq!(driver.core().current, Some(b));
    driver.assert_invariants();
}

/// Python: adapted: `docs/design.md` §3.2 - `Leave` travels on the unbounded
/// channel and `Join` on the bounded one, so a leave can overtake its join; the
/// id is spent, and the join that arrives later consumes the tombstone instead
/// of taking a turn for a request that is gone.
#[test]
fn a_leave_that_overtakes_its_join_leaves_a_tombstone() {
    let mut driver = driver();
    let a = loaded(&mut driver, "A");
    let turn = driver.core_mut().next_turn();

    let effects = driver.step(Event::Leave(turn));
    assert_eq!(logs(&effects).len(), 1, "{effects:?}");
    assert!(driver.core().tombstones.contains_key(&turn));
    assert!(!driver.core().turns.contains_key(&turn));

    let mark = driver.mark();
    driver.step(Event::Join(Join {
        turn,
        model: a,
        holds: true,
        own_generation: false,
        session: None,
        prefix: String::new(),
    }));
    let effects = driver.effects_since(mark);
    assert!(grants(effects).is_empty(), "{effects:?}");
    assert!(!driver.core().turns.contains_key(&turn), "the turn was taken anyway");
    assert!(
        !driver.core().tombstones.contains_key(&turn),
        "the join did not consume the tombstone"
    );
    assert!(driver.core().queue.is_empty());
    driver.assert_invariants();
}

/// Python: adapted: `docs/design.md` §4.1 - a report for a request that no
/// longer exists hits a tombstone and is logged and ignored, never a panic; the
/// Python's equivalent is the handler's `finally` leaving a turn the router
/// already spent.
#[test]
fn a_late_report_hits_its_tombstone_and_is_logged() {
    let mut driver = driver();
    let a = loaded(&mut driver, "A");
    let turn = driver.join(a);

    ended(&mut driver, turn);
    assert!(driver.core().tombstones.contains_key(&turn));

    let mark = driver.mark();
    let first = driver.step(Event::Leave(turn));
    let second = driver.step(Event::Unsubmitted(turn));
    assert_eq!(logs(&first).len(), 1, "{first:?}");
    assert_eq!(logs(&second).len(), 1, "{second:?}");
    assert_eq!(driver.core().running, 0);
    assert_eq!(driver.core().turns.get(&turn).map(|t| &t.state), Some(&TurnState::Left));
    assert!(
        ops(driver.effects_since(mark)).is_empty(),
        "{:?}",
        driver.effects_since(mark)
    );
    driver.assert_invariants();
}

/// Python: adapted: the handler sends `Unsubmitted` when the client went away
/// before its grant; a turn that was granted anyway is spent like a `Leave`
/// (rule T11), so the running totals drop and the worker re-decides.
#[test]
fn an_unsubmitted_granted_turn_acts_as_a_leave() {
    let mut driver = driver();
    let a = loaded(&mut driver, "A");
    let b = cold(&mut driver, "B");

    let granted = driver.join(a);
    let waiting = driver.join(b);
    assert_eq!(driver.core().running, 1);
    assert_eq!(queued(&driver), vec![b]);

    let effects = driver.step(Event::Unsubmitted(granted));
    assert_eq!(driver.core().running, 0, "the slot was freed");
    assert_eq!(driver.core().running_by.get(&a), Some(&0));
    assert_eq!(
        driver.core().turns.get(&granted).map(|t| &t.state),
        Some(&TurnState::Left)
    );
    assert!(matches!(
        driver.core().turns.get(&waiting).map(|t| &t.state),
        Some(TurnState::Queued { .. })
    ));

    assert_eq!(
        driver.core().swap.as_ref().map(|swap| swap.target),
        Some(b),
        "the freed slot let the waiting model's swap start"
    );
    assert_eq!(ops(&effects), vec![(engine(&driver, a), OpKind::Unload)]);
    driver.assert_invariants();
}

/// Python: adapted: `now` is the core's only time (`docs/design.md` §4.1), so a
/// queued turn's `at` is the `now` its `Join` was handled at, its deadline is
/// that `now` plus the queue bound (`QUEUE_DEADLINE`, design.md §8), and the
/// queue's order is arrival order, never a clock reading of its own.
#[test]
fn a_queued_turn_is_stamped_with_the_now_it_took_its_place_at() {
    let mut driver = driver();
    let a = loaded(&mut driver, "A");
    let b = cold(&mut driver, "B");

    driver.join(a);
    driver.advance(Duration::from_secs(3));
    let before = driver.now();
    let turn = driver.join(b);
    assert_eq!(
        driver.core().turns.get(&turn).map(|t| t.state.clone()),
        Some(TurnState::Queued {
            at: before,
            deadline: before + bounds::QUEUE_DEADLINE,
        })
    );
    driver.assert_invariants();
}

/// Python: adapted: `Router.running` and `Router.running_by` (`serve/router.py`
/// L220-221) are the two counters T7 raises and T11 lowers; this pins that a
/// grant and its leave are exact inverses, however many go at once.
#[test]
fn a_grant_and_its_leave_are_exact_inverses() {
    let mut driver = driver();
    let a = loaded(&mut driver, "A");

    let first = driver.join(a);
    let second = driver.join(a);
    assert_eq!(driver.core().running, 2, "the current model serves both at once");
    assert_eq!(driver.core().running_by.get(&a), Some(&2));

    ended(&mut driver, first);
    assert_eq!(driver.core().running, 1);

    driver.step(Event::Leave(second));
    assert_eq!(driver.core().running, 0);
    assert_eq!(driver.core().running_by.get(&a), Some(&0));
    assert!(driver.core().queue.is_empty());
    driver.assert_invariants();
}

/// Python: adapted: `docs/design.md` §4.2 #6 and R4.6 step 3 - the wake credit
/// is per replica and rides with the weights-start event. A swap that opens on
/// a parked replica (nothing current, so there is no old to end) carries the
/// RAM its wake will free, and the replica is claimed for the load as a wake,
/// not a weights load (S1 step 3).
#[test]
fn a_swap_opening_on_a_parked_replica_carries_its_wake_credit() {
    let mut driver = driver();
    let b = cold(&mut driver, "B");
    let replica = engine(&driver, b);
    let generation = driver.core_mut().next_generation();
    driver.core_mut().replicas.get_mut(&replica).expect("the engine").state = ReplicaState::Parked {
        placement: None,
        generation,
        held_mib: 2048,
    };
    // Nothing is current, so the join queues and the swap to B opens with the
    // load (S2: no old to end).

    let mark = driver.mark();
    driver.join(b);
    let effects = driver.effects_since(mark);

    assert_eq!(
        ops(effects),
        vec![(replica, OpKind::Load)],
        "the swap opens with a load on B"
    );
    let credit = effects.iter().find_map(|effect| match effect {
        Effect::StartOp { credit_mib, .. } => Some(*credit_mib),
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
    });
    assert_eq!(credit, Some(2048), "the load carries the wake credit");
    assert!(
        matches!(
            driver.core().replicas.get(&replica).expect("the engine").state,
            ReplicaState::Loading {
                kind: LoadKind::Wake,
                ..
            }
        ),
        "a parked replica is woken, not weights-loaded"
    );
    driver.assert_invariants();
}

/// Python: adapted: `docs/design.md` §4.1 - ops carry never-reused ids and
/// deadlines. The swap's opening op joins the core's op table with its deadline
/// (`OP_DEADLINE`), and the old's engine moves to the state that carries it.
#[test]
fn the_swaps_opening_op_is_registered_with_its_deadline() {
    let mut driver = driver();
    let a = loaded(&mut driver, "A");
    let b = cold(&mut driver, "B");

    let first = driver.join(a);
    let _waiting = driver.join(b);
    let at = driver.now();
    ended(&mut driver, first);

    let swap = driver.core().swap.as_ref().expect("the swap");
    let op = swap.op.expect("the swap's opening op");
    let record = driver.core().ops.get(&op).expect("the op is registered");
    assert_eq!(record.target, engine(&driver, a));
    assert_eq!(record.kind, OpKind::Unload);
    assert_eq!(record.deadline, at + bounds::OP_DEADLINE);
    assert!(
        matches!(
            driver.core().replicas.get(&engine(&driver, a)).expect("the engine").state,
            ReplicaState::Unloading { op: carried, .. } if carried == op
        ),
        "the old's engine carries the opening op"
    );
    driver.assert_invariants();
}

/// N1: an op that ran out its bound is delivered to its owner as a failed
/// `OpDone`, so the swap's failure transaction runs and the swap is gone with it,
/// instead of the sweep leaving the swap pointing at a target that is no longer
/// standing (design.md §3.3: an overrun is `OpDone { Err(TimedOut) }` and "the
/// model goes to a state whose exit is a hard kill"; rule S2's invariant
/// `SwapTargetUnknown`).
///
/// Python: adapted: the swap's exception path (`serve/router.py` L1497-1523),
/// which at Core level is reached by the op's deadline running out rather than by
/// an error the engine raised. F1 (`docs/design-rules-scheduling.md` §4,
/// `serve/router.py` L1391-1397) ends that path with `swap = None`, so what the
/// sweep leaves behind is no record at all - and the batch that was waiting for
/// the load is failed once with the outcome the op was swept with.
#[test]
fn an_op_that_ran_out_its_deadline_fails_the_swap_it_belongs_to() {
    let mut driver = driver();
    let a = loaded(&mut driver, "A");
    let b = cold(&mut driver, "B");
    let first = driver.join(a);
    let waiting = driver.join(b);
    ended(&mut driver, first);
    let swap = driver.core().swap.as_ref().expect("the swap");
    assert_eq!(swap.target, b, "the swap is to B");
    assert_eq!(swap.olds, vec![a], "A is the old being ended");
    assert!(!driver.core().ops.is_empty(), "the swap opened ops");
    // The actor never answers: every op the swap opened runs out its bound.
    let passed = driver.now() - Duration::from_secs(1);
    for record in driver.core_mut().ops.values_mut() {
        record.deadline = passed;
    }
    let mark = driver.mark();
    driver.advance_to_next_deadline();
    assert!(
        driver.core().swap.is_none(),
        "F1: the failed swap's record is gone, not left failing: {:?}",
        driver.core().swap
    );
    assert_eq!(driver.core().ops.len(), 0, "the ops ran out and were swept");
    // The batch that waited for the load is failed once, with the outcome the sweep
    // delivered (F2 keeps an `EngineStuck`'s type and names the model).
    let refused = fails(driver.effects_since(mark));
    assert_eq!(
        refused,
        vec![(
            waiting,
            Outcome::EngineStuck {
                message: "B did not load: the engine did not answer before its operation ran out its deadline"
                    .to_string()
            }
        )],
        "{refused:?}"
    );
    assert_eq!(
        driver.core().errors.get(&b).map(String::as_str),
        Some("the engine did not answer before its operation ran out its deadline"),
        "F3: the swept outcome stands on the model"
    );
    driver.assert_invariants();
}

/// N2: an event that makes no decision still leaves the worker promised a wake
/// -up. A report arriving between the beat and its `Tick` used to leave the core
/// holding a deadline that had already passed and nothing to re-arm it, which
/// the clock-bound invariant reads as a worker that will never be woken again
/// (I7, `docs/design-rules-cards-ram.md` §6: "not stopping and queue non-empty
/// ⇒ the worker is alive").
///
/// Python: adapted: the timer vs channel race of design.md §3.3 - the actor's
/// deadline timer and the unbounded report channel are two paths into the actor,
/// and a report can be handled before the tick the timer already fired.
#[test]
fn n2_a_report_between_the_beat_and_its_tick_leaves_no_stale_deadline() {
    let mut driver = driver();
    let a = loaded(&mut driver, "A");
    let b = cold(&mut driver, "B");
    let _running = driver.join(a);
    let _waiting = driver.join(b);
    assert_eq!(queued(&driver), vec![b], "B's turn waits on a running A");
    assert!(
        driver.core().swap.is_none() && driver.core().ops.is_empty(),
        "nothing is under way, so the clock-bound invariant is watching"
    );
    // The clock runs past the beat before the beat's Tick is delivered.
    driver.core_mut().next_deadline = Some(driver.now() - Duration::from_secs(1));
    // A `PersistFailed` makes no decision (R4.4), so the pass does not run for
    // it and nothing re-arms the beat but the event itself.
    driver.step(Event::PersistFailed {
        reason: "the ledger will not write".to_string(),
    });
    driver.assert_invariants();
}

/// N3: the queue deadline is the core's own bound on a turn that never takes its
/// place (design.md §8, M6: "A queue deadline (30 min default) where the Python
/// waits until the client leaves"). It joins the beat as the soonest thing the
/// core waits for, so the actor is promised the `Tick` that falls on it, and
/// that `Tick` fails the turn instead of leaving it `Queued` for ever.
///
/// Python: adapted: there is no queue deadline to port - `wait(turn, timeout)`
/// (`serve/router.py` L732-738) returns without an error and the handler loops
/// until the client hangs up - so the outcome is the one the API already answers
/// a turn it cannot serve with: `GpuBusy`, 503 `server_error`
/// (`handler.py:872-873`), the same refusal the scheduler answers at once with
/// where a load cannot start (R1.10/F6).
#[test]
fn n3_a_queued_turn_that_ran_out_its_deadline_is_failed_by_a_tick() {
    let mut driver = driver();
    let a = loaded(&mut driver, "A");
    let b = cold(&mut driver, "B");
    let _running = driver.join(a);
    let waiting = driver.join(b);
    assert_eq!(queued(&driver), vec![b], "B's turn waits on a running A");
    // The turn gives up sooner than the beat, so the queue deadline is the
    // soonest thing the core is waiting for.
    let sooner = driver.now() + Duration::from_millis(10);
    {
        let turn = driver.core_mut().turns.get_mut(&waiting).expect("the turn");
        if let TurnState::Queued { deadline, .. } = &mut turn.state {
            *deadline = sooner;
        }
    }
    // A Tick before it runs out expires nothing and arms the soonest deadline.
    driver.step(Event::Tick);
    assert_eq!(
        driver.core().next_deadline,
        Some(sooner),
        "the queue deadline is the one the core promises"
    );
    // The Tick that falls on it fails the turn and takes it out of the queue.
    let effects = driver.advance_to_next_deadline();
    assert!(
        matches!(
            driver.core().turns.get(&waiting).map(|turn| &turn.state),
            Some(TurnState::Failed)
        ),
        "the turn gave up its place: {:?}",
        driver.core().turns.get(&waiting)
    );
    assert!(queued(&driver).is_empty(), "and it left the queue");
    let failed = fails(&effects);
    assert_eq!(failed.len(), 1, "{effects:?}");
    assert_eq!(failed[0].0, waiting, "the turn that gave up is answered");
    assert!(
        matches!(failed[0].1, Outcome::GpuBusy { .. }),
        "a turn the router could not serve is answered 503: {:?}",
        failed[0].1
    );
    driver.assert_invariants();
}

/// Python: adapted: `docs/plan.md` §13 - tombstones expire. A spent id is
/// spent only while its tombstone stands; the pass lets it go after
/// `TOMBSTONE_TTL`, and within the bound it still answers a late report.
#[test]
fn a_tombstone_expires_after_its_bound() {
    let mut driver = driver();
    let _a = loaded(&mut driver, "A");
    let turn = driver.core_mut().next_turn();

    // A leave for an unknown turn leaves a tombstone (design.md §3.2).
    driver.step(Event::Leave(turn));
    assert!(driver.core().tombstones.contains_key(&turn));

    // Within the bound the tombstone stands.
    driver.advance(bounds::TOMBSTONE_TTL / 2);
    assert!(
        driver.core().tombstones.contains_key(&turn),
        "the tombstone expired too early"
    );

    // Past the bound the pass lets it go.
    driver.advance(bounds::TOMBSTONE_TTL);
    assert!(
        !driver.core().tombstones.contains_key(&turn),
        "the tombstone outlived its bound"
    );
    driver.assert_invariants();
}

/// Python: adapted: rule F10 reads `Model.last_request_at` for the idle bound
/// (`last_request_at or started_at`); the grant stamps it - the request came
/// when it was granted.
#[test]
fn a_grant_stamps_the_models_last_request() {
    let mut driver = driver();
    let a = loaded(&mut driver, "A");
    assert!(driver
        .core()
        .models
        .get(&a)
        .expect("the model")
        .last_request_at
        .is_none());

    let at = driver.now();
    driver.join(a);
    assert_eq!(
        driver.core().models.get(&a).expect("the model").last_request_at,
        Some(at),
        "the grant did not stamp the model"
    );
    driver.assert_invariants();
}

/// Python: adapted: `docs/design.md` §3.2 - `Event::RequestEnded` names the
/// replica and the generation the request ran on. A lease of an older
/// generation is refused (logged, the turn keeps running); the one of its own
/// generation ends it (rule T11). The lease check is the handler's own now.
#[test]
fn a_request_ended_on_an_older_generation_is_refused() {
    let mut driver = driver();
    let a = loaded(&mut driver, "A");
    let turn = driver.join(a);
    let (replica, generation) = match &driver.core().turns.get(&turn).expect("the turn").state {
        TurnState::Running { replica, generation } => (*replica, *generation),
        TurnState::Queued { .. } | TurnState::Failed | TurnState::Left => {
            panic!("the turn is not running")
        }
    };
    let stale = driver.core_mut().next_generation();

    let mark = driver.mark();
    driver.step(Event::RequestEnded {
        turn,
        replica,
        generation: stale,
        summary: None,
    });
    assert_eq!(logs(driver.effects_since(mark)).len(), 1, "the stale lease is logged");
    assert!(
        matches!(
            driver.core().turns.get(&turn).map(|t| &t.state),
            Some(TurnState::Running { .. })
        ),
        "the stale lease ended the turn"
    );

    let mark = driver.mark();
    driver.step(Event::RequestEnded {
        turn,
        replica,
        generation,
        summary: None,
    });
    assert!(logs(driver.effects_since(mark)).is_empty(), "{:?}", driver.effects());
    assert_eq!(driver.core().turns.get(&turn).map(|t| &t.state), Some(&TurnState::Left));
    assert_eq!(driver.core().running, 0);
    driver.assert_invariants();
}

/// Python: adapted: P2 step 5 - a generation request is counted in `in_flight`
/// while it runs (the invariant checks the counter against the granted turns,
/// M9), and the leave takes it back (T11).
#[test]
fn a_generation_request_counts_in_flight_while_it_runs() {
    let mut driver = driver();
    let a = loaded(&mut driver, "A");
    let replica = engine(&driver, a);
    let turn = driver.core_mut().next_turn();

    driver.step(Event::Join(Join {
        turn,
        model: a,
        holds: true,
        own_generation: true,
        session: None,
        prefix: String::new(),
    }));
    assert!(matches!(
        driver.core().turns.get(&turn).map(|t| &t.state),
        Some(TurnState::Running { .. })
    ));
    assert_eq!(
        driver.core().in_flight.get(&replica),
        Some(&1),
        "the grant did not count the generation request"
    );

    ended(&mut driver, turn);
    assert_eq!(
        driver.core().in_flight.get(&replica),
        Some(&0),
        "the leave did not take the count back"
    );
    driver.assert_invariants();
}
