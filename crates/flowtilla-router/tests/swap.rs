//! The swap at Core level (task 5b): the olds end one at a time and the new
//! model's load starts only once every one of them has (S1), the swap record
//! carries the phase, the model it replaces, the olds and what was waiting when
//! it opened (S2), an arrival for the model being swapped out takes its place
//! behind the swap and not ahead of it (S3, T3), the queue's head alone decides
//! the next model so a stream of one cannot starve another and mixed traffic
//! swaps once per batch (S4), and a request for a resident asleep engine wakes it
//! with no swap (F10's idle sleep).
//!
//! Python: `serve/tests/test_router.py` class `Swap`, ported without HTTP. A
//! request is an `Event::Join`, its answer the `Reply` effect, "the engine
//! finished loading" an `Event::OpDone` the test sends, the engine's event log
//! (`("start", name)` / `("end", name)`) the `Effect::StartOp` the core emits,
//! and time passes by the driver's clock jump. The load's progress percent is the
//! engine's own (task 12d) and the views that show it (`/health`, `/metrics`,
//! `/v1/status`) are task 13's, so those two assertions stay where they belong
//! and the state they read is ported here.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unchecked_time_subtraction,
    clippy::unwrap_used
)]

use std::collections::BTreeSet;

use flowtilla_router::core::state::{Config, OutsideReading};
use flowtilla_router::core::types::{
    Card, Effect, Event, ModelId, OpId, OpKind, OpResult, ReplicaId, ReplicaState, SwapPhase, TurnId, TurnState,
};
use flowtilla_router::driver::Driver;

mod common;

use common::{cold_replica, registered_model, resident_generation, resident_with_pid};

/// A driver over a new core: the router's own defaults, co-resident off (T3).
fn driver() -> Driver {
    Driver::new(Config::default())
}

/// A model with one engine, registered and cold (T12, P1).
fn cold(driver: &mut Driver, name: &str) -> ModelId {
    let model = driver.core_mut().next_model();
    let replica = cold_replica(driver.core_mut(), model, None);
    registered_model(driver.core_mut(), name, model, vec![replica], Vec::new())
}

/// A model with one engine pinned to `cards` and no placements (P1, S6): what a
/// fixed-card model reads as, judged on its own cards and not on a placement.
fn pinned(driver: &mut Driver, name: &str, cards: Card) -> ModelId {
    let model = driver.core_mut().next_model();
    let replica = cold_replica(driver.core_mut(), model, Some(BTreeSet::from([cards])));
    registered_model(driver.core_mut(), name, model, vec![replica], Vec::new())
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

/// Every op the core started, as (replica, kind), in order (design.md §4.1): the
/// engine's `("start", name)` and `("end", name)` events, which is what the
/// Python's `order()` reads.
fn ops(effects: &[Effect]) -> Vec<(ReplicaId, OpKind)> {
    effects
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
        .collect()
}

/// The op the core started of `kind` in `effects`, or `None` (design.md §4.1).
fn op_of(effects: &[Effect], kind: OpKind) -> Option<OpId> {
    effects.iter().find_map(|effect| match effect {
        Effect::StartOp { op, kind: at, .. } if *at == kind => Some(*op),
        Effect::StartOp { .. }
        | Effect::Reply(_)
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
}

/// A request the engine has released: the event that takes its turn out of the
/// running set, naming the replica and the generation it ran on (rule T11).
fn released(driver: &mut Driver, turn: TurnId) {
    let (replica, generation) = match &driver.core().turns.get(&turn).expect("the turn").state {
        TurnState::Running { replica, generation } => (*replica, *generation),
        TurnState::Queued { .. } | TurnState::Failed | TurnState::Left => {
            panic!("turn {turn:?} is not running")
        }
    };
    driver.step(Event::RequestEnded {
        turn,
        replica,
        generation,
        summary: None,
    });
}

/// Carry the swap under way to its end: the old's engine ends (S1 step 5) and
/// only then does the new model's load start (S1 step 7) and finish (T13 step 9).
/// `mark` is where the swap's own effects begin.
fn finish_swap(driver: &mut Driver, mark: usize) {
    let ending = op_of(driver.effects_since(mark), OpKind::Unload).expect("the swap opened an ending");
    driver.complete_op(ending, Ok(OpResult::Done));
    let load = op_of(driver.effects_since(mark), OpKind::Load).expect("the load follows the ending");
    driver.complete_op(load, Ok(OpResult::Loaded { measured_mib: None }));
}

/// Bring `model` up through the core: its join queues, the swap to it opens
/// (T13 step 8, S2) - on the old's ending when one is current (S1 step 5) - and
/// the load's answer makes it resident and `current` (T13 step 9), after which
/// the pass serves the turn that made it load (T8). Returns that turn, still
/// running: what a chat request leaves behind.
fn load(driver: &mut Driver, model: ModelId) -> TurnId {
    let mark = driver.mark();
    let turn = driver.join(model);
    if op_of(driver.effects_since(mark), OpKind::Unload).is_some() {
        finish_swap(driver, mark);
    } else {
        let op = op_of(driver.effects_since(mark), OpKind::Load).expect("the swap opened a load");
        driver.complete_op(op, Ok(OpResult::Loaded { measured_mib: None }));
    }
    turn
}

/// Put a model's engine to sleep outside the cache (F10's idle sleep: the model
/// stays resident asleep and the next request wakes it without a swap). Its
/// turns must have ended: a running request is on a `Resident` engine (M9).
fn asleep(driver: &mut Driver, model: ModelId) {
    let replica = engine(driver, model);
    let generation = driver.core_mut().next_generation();
    let entry = driver.core_mut().replicas.get_mut(&replica).expect("the engine");
    entry.state = ReplicaState::Asleep {
        external: false,
        placement: None,
        generation,
        held_mib: 0,
    };
}

/// True where the turn is granted and running (T7).
fn running(driver: &Driver, turn: TurnId) -> bool {
    matches!(
        driver.core().turns.get(&turn).map(|entry| &entry.state),
        Some(TurnState::Running { .. })
    )
}

/// Python: tests/test_router.py::Swap::test_a_swap_ends_one_engine_before_it_starts_the_next
#[test]
fn a_swap_ends_one_engine_before_it_starts_the_next() {
    let mut driver = driver();
    let a = cold(&mut driver, "A");
    let b = cold(&mut driver, "B");

    // The first chat loads A: with nothing current the swap opens on the load
    // itself (T13 step 8), and its answer makes A resident and `current`.
    let mark = driver.mark();
    let first = driver.join(a);
    let load_a = op_of(driver.effects_since(mark), OpKind::Load).expect("A's load opened");
    driver.complete_op(load_a, Ok(OpResult::Loaded { measured_mib: None }));
    assert_eq!(driver.core().current, Some(a), "the load made A current");
    assert!(running(&driver, first));

    // The second chat is B's: A is current, so B queues, and the swap to it
    // opens when the request ends (T13 step 7).
    let waiting = driver.join(b);
    let mark = driver.mark();
    released(&mut driver, first);
    let swap = driver.core().swap.as_ref().expect("the swap to B did not start");
    assert_eq!(swap.target, b);
    assert_eq!(swap.from, Some(a));
    assert_eq!(swap.olds, vec![a]);
    assert_eq!(swap.phase, SwapPhase::Unloading);

    // S1 step 5 then step 7: A's engine ends first, and B's load - claimed when
    // the swap opened (S1 step 3) - starts only on that answer.
    let opened = driver.effects_since(mark);
    assert_eq!(
        ops(opened),
        vec![(engine(&driver, a), OpKind::Unload)],
        "the swap opens with the old's ending and nothing else"
    );
    let unload = op_of(opened, OpKind::Unload).expect("the ending");
    driver.complete_op(unload, Ok(OpResult::Done));
    let started = driver.effects_since(mark);
    assert_eq!(
        ops(started),
        vec![(engine(&driver, a), OpKind::Unload), (engine(&driver, b), OpKind::Load)],
        "B's load starts on A's answer, and not before it"
    );
    let load_b = op_of(started, OpKind::Load).expect("B's load");

    // T13 step 9: B is resident and `current`, the swap is counted, its record
    // goes and the turn that made it load is served.
    driver.complete_op(load_b, Ok(OpResult::Loaded { measured_mib: None }));
    assert!(driver.core().swap.is_none(), "the swap's record outlived the swap");
    assert_eq!(driver.core().current, Some(b));
    assert_eq!(
        driver.core().residents,
        vec![b],
        "co-resident OFF keeps at most one resident (T12)"
    );
    assert_eq!(driver.core().swaps, 2, "the Python counts both loads as swaps");
    assert!(
        !matches!(
            driver
                .core()
                .replicas
                .get(&engine(&driver, a))
                .map(|entry| &entry.state),
            Some(ReplicaState::Resident { .. })
        ),
        "A is still up"
    );
    assert!(
        matches!(
            driver
                .core()
                .replicas
                .get(&engine(&driver, b))
                .map(|entry| &entry.state),
            Some(ReplicaState::Resident { .. })
        ),
        "B is not up"
    );
    assert!(running(&driver, waiting), "the turn that made B load was not served");
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Swap::test_the_same_model_does_not_swap
#[test]
fn the_same_model_does_not_swap() {
    let mut driver = driver();
    let a = cold(&mut driver, "A");
    let mut turn = load(&mut driver, a);
    released(&mut driver, turn);

    for _ in 0..2 {
        let mark = driver.mark();
        turn = driver.join(a);
        assert!(
            ops(driver.effects_since(mark)).is_empty(),
            "a request for the current model started an engine"
        );
        assert!(running(&driver, turn), "the current model served it at once (T3)");
        released(&mut driver, turn);
    }

    assert_eq!(
        ops(driver.effects()),
        vec![(engine(&driver, a), OpKind::Load)],
        "three chats of one model: one start and no end"
    );
    assert_eq!(driver.core().swaps, 1);
    assert!(driver.core().queue.is_empty());
    driver.assert_invariants();
}

/// The restart of a resident whose engine died counts no swap. T13 step 7's
/// `head is current` branch goes to `_grant_batch` and never opens a swap, and
/// the engine restart is `Service.load`'s own `ensure_loaded`
/// (`serve/service.py` L718-728 -> L441-460): the worker's `_swap` does not run,
/// so `self.swaps += 1` (`serve/router.py` L1409, on the `_swap` success alone)
/// is not reached. The core shapes the restart as the swap with no olds (round
/// 2's item 1, `schedule::restart_dead_engine`), so the count is what has to
/// give: it belongs to the load that made the model a resident, not to the one
/// that put its engine back.
///
/// Python: adapted - the counter is the router's own and no Python test reads it
/// across a restart (`tests/test_router.py::Swap` counts the swaps of loads).
#[test]
fn a_restart_of_a_dead_engine_counts_no_swap() {
    let mut driver = driver();
    let (a, ra) = resident_with_pid(&mut driver, "A", 4242);
    let generation = resident_generation(driver.core(), ra);
    assert_eq!(driver.core().swaps, 0, "the fixture built a resident, it loaded none");

    // The engine exits while idle: the model stays resident and `current` (F7)
    // and its engine goes Cold.
    driver.step(Event::ProcessExited { pid: 4242, generation });
    assert_eq!(
        driver.core().replicas[&ra].state,
        ReplicaState::Cold,
        "the engine is gone"
    );
    assert_eq!(driver.core().residents, vec![a], "the model stays resident (F7)");
    assert_eq!(driver.core().swaps, 0, "an exit is not a swap");

    // Its request restarts the engine through the swap with no olds, and the
    // restart is not a swap the Python counts.
    let mark = driver.mark();
    let turn = driver.join(a);
    let load = op_of(driver.effects_since(mark), OpKind::Load).expect("the dead engine restarts");
    driver.complete_op(load, Ok(OpResult::Loaded { measured_mib: None }));
    assert!(
        running(&driver, turn),
        "the batch that made it load is served (T13 step 9)"
    );
    assert_eq!(
        driver.core().swaps,
        0,
        "the Python's ensure_loaded restart counts no swap"
    );
    driver.assert_invariants();

    // And a load that makes the model a resident still counts: B is no resident.
    released(&mut driver, turn);
    let b = cold(&mut driver, "B");
    let back = driver.mark();
    let b1 = driver.join(b);
    finish_swap(&mut driver, back);
    assert!(running(&driver, b1), "B serves");
    assert_eq!(
        driver.core().swaps,
        1,
        "a load that made the model a resident is a swap"
    );
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Swap::test_progress_is_visible_during_a_swap
///
/// adapted: the HTTP half is task 13's (`/health`, `/metrics`, `/v1/status`) and
/// the load's percent is the engine's own (task 12d), so what is ported is the
/// state those views read: the record's `from`, `to` and `phase` while the new
/// model loads, the target's engine marked loading, and the record gone once the
/// swap is over.
#[test]
fn progress_is_visible_during_a_swap() {
    let mut driver = driver();
    let a = cold(&mut driver, "A");
    let b = cold(&mut driver, "B");
    let first = load(&mut driver, a);

    let mark = driver.mark();
    let waiting = driver.join(b);
    released(&mut driver, first);
    let unload = op_of(driver.effects_since(mark), OpKind::Unload).expect("the swap opened");

    // S2's record while the old ends, which `swap_status()` answers.
    let swap = driver.core().swap.as_ref().expect("the swap is under way");
    assert_eq!(swap.from, Some(a), "the record does not name the model it replaces");
    assert_eq!(swap.target, b);
    assert_eq!(swap.phase, SwapPhase::Unloading);
    assert_eq!(swap.waiting, 1, "the queue held one turn when the swap opened");

    // The Python reads `/health` while B's start is held back: the phase is
    // `loading` and B's engine is the one marked loading.
    driver.complete_op(unload, Ok(OpResult::Done));
    let swap = driver.core().swap.as_ref().expect("the swap is under way");
    assert_eq!(
        swap.phase,
        SwapPhase::Loading,
        "the phase did not flip with the last old"
    );
    assert_eq!(swap.from, Some(a), "the record lost the model it replaces");
    assert_eq!(swap.target, b);
    assert!(
        matches!(
            driver
                .core()
                .replicas
                .get(&engine(&driver, b))
                .map(|entry| &entry.state),
            Some(ReplicaState::Loading { .. })
        ),
        "the target is not marked loading while it loads"
    );

    let started = driver.effects_since(mark);
    assert_eq!(
        ops(started),
        vec![(engine(&driver, a), OpKind::Unload), (engine(&driver, b), OpKind::Load)],
        "the load follows the ending"
    );
    let load_b = op_of(started, OpKind::Load).expect("B's load");
    driver.complete_op(load_b, Ok(OpResult::Loaded { measured_mib: None }));
    assert!(
        driver.core().swap.is_none(),
        "the record is cleared when the swap is over"
    );
    assert!(running(&driver, waiting));
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Swap::test_a_swap_does_not_show_the_last_load_percent
///
/// adapted: the percent is the engine's own load status (task 12d) and `/health`
/// is task 13's, so what is ported is the phase the view reads while the old's
/// end is held back - `unloading`, with the old still resident and the target
/// claimed for its load but not started.
#[test]
fn a_swap_does_not_show_the_last_load_percent() {
    let mut driver = driver();
    let a = cold(&mut driver, "A");
    let b = cold(&mut driver, "B");
    let first = load(&mut driver, a);
    released(&mut driver, first);
    let second = load(&mut driver, b);
    released(&mut driver, second);

    let mark = driver.mark();
    let waiting = driver.join(a);
    let effects = driver.effects_since(mark);
    assert_eq!(ops(effects), vec![(engine(&driver, b), OpKind::Unload)]);
    let swap = driver.core().swap.as_ref().expect("the swap to A opened");
    assert_eq!(swap.phase, SwapPhase::Unloading, "the old is still ending");
    assert_eq!(swap.from, Some(b));
    assert!(
        driver.core().residents.contains(&b),
        "an old stays resident until its engine has ended (S1 step 5)"
    );
    assert!(
        matches!(
            driver
                .core()
                .replicas
                .get(&engine(&driver, a))
                .map(|entry| &entry.state),
            Some(ReplicaState::Loading { .. })
        ),
        "the target is not claimed for its load"
    );

    // The old's end lands and the phase flips (S1 step 6), then the load does.
    let unload = op_of(effects, OpKind::Unload).expect("the ending");
    driver.complete_op(unload, Ok(OpResult::Done));
    assert_eq!(
        driver.core().swap.as_ref().map(|swap| &swap.phase),
        Some(&SwapPhase::Loading),
        "the phase did not flip when the last old ended"
    );
    assert!(!driver.core().residents.contains(&b), "the old is still resident");
    let started = driver.effects_since(mark);
    assert_eq!(
        ops(started),
        vec![(engine(&driver, b), OpKind::Unload), (engine(&driver, a), OpKind::Load)],
        "the load follows the ending"
    );
    let load_a = op_of(started, OpKind::Load).expect("A's load");
    driver.complete_op(load_a, Ok(OpResult::Loaded { measured_mib: None }));
    assert_eq!(driver.core().residents, vec![a]);
    assert!(running(&driver, waiting));
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Swap::test_a_sleeping_engine_is_ended_without_a_wake
#[test]
fn a_sleeping_engine_is_ended_without_a_wake() {
    let mut driver = driver();
    let a = cold(&mut driver, "A");
    let b = cold(&mut driver, "B");
    let first = load(&mut driver, a);
    released(&mut driver, first);
    asleep(&mut driver, a);

    let mark = driver.mark();
    let _waiting = driver.join(b);
    let effects = driver.effects_since(mark);
    assert_eq!(
        ops(effects),
        vec![(engine(&driver, a), OpKind::Unload)],
        "a sleeping engine is ended, not woken (S1 step 5)"
    );
    assert!(
        op_of(effects, OpKind::WakeFromSleep).is_none(),
        "the swap woke the engine it is ending"
    );

    let unload = op_of(effects, OpKind::Unload).expect("the ending");
    driver.complete_op(unload, Ok(OpResult::Done));
    assert_eq!(
        ops(driver.effects_since(mark)),
        vec![(engine(&driver, a), OpKind::Unload), (engine(&driver, b), OpKind::Load)],
        "the load follows the ending: end A, start B"
    );
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Swap::test_a_request_for_a_sleeping_engine_wakes_it_with_no_swap
///
/// adapted: the Python's `wake` is the engine's and its `("wake", "A")` event the
/// effect; what is ported is that a request for a resident asleep engine starts a
/// wake and no swap (F10's idle sleep: "the next request wakes it without a
/// swap"). The wake is the sleep module's and starts on the worker's beat, as the
/// idle-sleep tests pin (`crate::sleep`'s `wake_for_the_queue_head`): the join
/// takes the turn's place and opens neither a swap nor the wake. The grant that
/// follows the wake is task 11c's, which owns a `WakeFromSleep`'s `OpDone`, so
/// the turn is still queued here.
#[test]
fn a_request_for_a_sleeping_engine_wakes_it_with_no_swap() {
    let mut driver = driver();
    let a = cold(&mut driver, "A");
    let first = load(&mut driver, a);
    released(&mut driver, first);
    asleep(&mut driver, a);

    let mark = driver.mark();
    let turn = driver.join(a);
    // The request takes its place and the pass decides nothing for it: no swap
    // (the engine it asks for is not the one a swap would end) and no wake yet -
    // the worker's beat starts that.
    assert!(driver.core().swap.is_none(), "a wake is not a swap");
    assert!(
        matches!(
            driver.core().turns.get(&turn).map(|entry| &entry.state),
            Some(TurnState::Queued { .. })
        ),
        "the turn is not waiting for its wake"
    );
    assert_eq!(
        ops(driver.effects_since(mark)),
        Vec::<(ReplicaId, OpKind)>::new(),
        "the join opened no swap and no wake"
    );
    let effects = driver.advance_to_next_deadline();
    assert_eq!(
        ops(&effects),
        vec![(engine(&driver, a), OpKind::WakeFromSleep)],
        "the request woke it on the beat, and woke it with no swap"
    );
    assert!(driver.core().swap.is_none(), "the wake opened no swap");
    assert_eq!(
        ops(driver.effects()),
        vec![
            (engine(&driver, a), OpKind::Load),
            (engine(&driver, a), OpKind::WakeFromSleep)
        ],
        "the only starts are the load that made it resident and this wake"
    );
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Swap::test_a_fixed_card_model_loads_on_a_taken_card
///
/// adapted: FIX-12 G - the outside reading steers the choice between placements
/// and holds only, so a model with no placements is never refused because of an
/// outside process, in swap mode as in co-resident. The refusal itself is R1.10's
/// (`choice::nowhere`, task 7b) and the reading is `Event::Hw`'s (task 3); what
/// 5b adds is the swap that then opens and finishes for it, and the Python's
/// `assertIn(svcs["B"], residents)`.
#[test]
fn a_fixed_card_model_loads_on_a_taken_card() {
    let mut driver = driver();
    let b = pinned(&mut driver, "B", 1);
    // Card 1 is taken by a process the router did not start, over the bound.
    let at = driver.now();
    driver.core_mut().outside.insert(
        1,
        OutsideReading {
            at,
            procs: vec![(4242, 20_000 * 1024)],
        },
    );

    let mark = driver.mark();
    let turn = driver.join(b);
    let effects = driver.effects_since(mark);
    assert!(
        !matches!(
            driver.core().turns.get(&turn).map(|entry| &entry.state),
            Some(TurnState::Failed)
        ),
        "a model with no placements was refused for a card an outside process holds"
    );
    let op = op_of(effects, OpKind::Load).expect("the swap opened B's load");
    driver.complete_op(op, Ok(OpResult::Loaded { measured_mib: None }));
    assert!(driver.core().residents.contains(&b), "B did not become a resident");
    assert_eq!(driver.core().current, Some(b));
    driver.assert_invariants();
}

/// Python: adapted: the engine order
/// tests/test_router.py::Turns::test_arrivals_for_the_loaded_model_do_not_overtake_a_waiting_swap
/// asserts (`end A, start B, end B, start A`). Task 5a ports the queue order and
/// "the swap goes to the head"; the order is the swap's, so it is ported here
/// with S3's half - an arrival for the model being swapped out takes its place
/// behind the swap and is served by the swap after it.
#[test]
fn arrivals_for_the_loaded_model_do_not_overtake_a_waiting_swap() {
    let mut driver = driver();
    let a = cold(&mut driver, "A");
    let b = cold(&mut driver, "B");
    let first = load(&mut driver, a);

    let b1 = driver.join(b);
    let a2 = driver.join(a);
    let b2 = driver.join(b);
    assert_eq!(queued(&driver), vec![b, a, b], "every arrival queues behind");
    assert!(driver.core().swap.is_none(), "the running request holds the swap");

    let swap_mark = driver.mark();
    released(&mut driver, first);
    assert_eq!(driver.core().swap.as_ref().map(|swap| swap.target), Some(b));

    // S3 / T3: an arrival for the model being swapped out does not overtake it.
    let mark = driver.mark();
    let a3 = driver.join(a);
    assert_eq!(queued(&driver), vec![b, a, b, a], "it took its place behind the swap");
    assert!(
        !running(&driver, a3),
        "an arrival for the old model overtook the waiting swap"
    );
    assert!(driver.core().swap.is_some(), "the swap is still under way");
    assert!(
        ops(driver.effects_since(mark)).is_empty(),
        "{:?}",
        driver.effects_since(mark)
    );

    finish_swap(&mut driver, swap_mark);
    assert!(
        running(&driver, b1) && running(&driver, b2),
        "the batch of B did not go"
    );
    assert_eq!(
        queued(&driver),
        vec![a, a],
        "the old model's turns wait for the next swap"
    );

    let back = driver.mark();
    released(&mut driver, b1);
    released(&mut driver, b2);
    finish_swap(&mut driver, back);
    assert!(running(&driver, a2) && running(&driver, a3), "A's batch did not go");
    assert_eq!(
        ops(driver.effects()),
        vec![
            (engine(&driver, a), OpKind::Load),
            (engine(&driver, a), OpKind::Unload),
            (engine(&driver, b), OpKind::Load),
            (engine(&driver, b), OpKind::Unload),
            (engine(&driver, a), OpKind::Load),
        ],
        "the order the Python asserts: start A, end A, start B, end B, start A"
    );
    driver.assert_invariants();
}

/// Python: adapted: the second half of
/// tests/test_router.py::Turns::test_a_stream_of_one_model_cannot_starve_another,
/// which task 5a ports up to "the swap goes to B": S4's bound is that B is
/// *served* under a constant load of A, so this carries the swap to its end and
/// reads the grant.
#[test]
fn a_starved_model_is_served_under_a_stream_of_another() {
    let mut driver = driver();
    let a = cold(&mut driver, "A");
    let b = cold(&mut driver, "B");
    let first = load(&mut driver, a);

    let wanted = driver.join(b);
    for _ in 0..6 {
        driver.join(a);
    }
    assert_eq!(queued(&driver).first(), Some(&b), "B is the head, ahead of A's stream");

    let mark = driver.mark();
    released(&mut driver, first);
    finish_swap(&mut driver, mark);
    assert!(
        running(&driver, wanted),
        "B was starved by A's stream: it waited past its swap"
    );
    assert_eq!(
        queued(&driver),
        vec![a, a, a, a, a, a],
        "A's stream waits for the next swap, which its own head will take"
    );
    assert_eq!(driver.core().current, Some(b));
    driver.assert_invariants();
}

/// Python: adapted: tests/test_router.py::Turns::test_mixed_traffic_is_served_in_batches_without_ping_pong
/// (thirty-six threaded requests, "each engine runs alone", `swaps < 36`): S4's
/// batching is that mixed traffic swaps once per batch and not once per request,
/// so five requests over two models swap twice here.
#[test]
fn mixed_traffic_is_served_in_batches_without_ping_pong() {
    let mut driver = driver();
    let a = cold(&mut driver, "A");
    let b = cold(&mut driver, "B");
    let first = load(&mut driver, a);

    let b_turn = driver.join(b);
    let a1 = driver.join(a);
    let a2 = driver.join(a);
    assert_eq!(queued(&driver), vec![b, a, a]);

    let mark = driver.mark();
    released(&mut driver, first);
    finish_swap(&mut driver, mark);
    assert!(running(&driver, b_turn), "the head's batch did not go");
    assert_eq!(queued(&driver), vec![a, a], "the batch behind it waits");

    let back = driver.mark();
    released(&mut driver, b_turn);
    finish_swap(&mut driver, back);
    assert!(
        running(&driver, a1) && running(&driver, a2),
        "A's batch did not go at once"
    );
    assert_eq!(
        driver.core().swaps,
        3,
        "five requests over two models: the load that made A current and one swap \
         each way, not one per request"
    );
    driver.assert_invariants();
}
