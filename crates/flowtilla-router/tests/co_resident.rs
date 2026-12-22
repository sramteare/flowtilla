//! Co-resident mode at the Core level (task 5c): the admission rule with
//! `co-resident` on (T4), the one rule that admits a turn beside the residents
//! (T5), the models queued before a turn (T6), the batch of the residents' turns
//! a pass serves (T9), the worker pass's co-resident steps (T13 steps 5-6), the
//! model that loads beside the residents (T14) and the olds a head swaps out
//! (S5).
//!
//! Python: `serve/tests/test_router.py` classes `CoResident`, `CoResidentOff`
//! and `CoResidentOption`, ported without HTTP. A request is an `Event::Join`,
//! its answer the `Reply` effect, "the engine finished loading" an
//! `Event::OpDone` the test sends, the engine's event log (`("start", name)` /
//! `("end", name)`) the `Effect::StartOp` the core emits, and time passes by the
//! driver's clock jump. `Base.chat` is `chat` below and `Base.chat_later` a bare
//! `Driver::join`, so a test's ORDER of starts, ends and grants is the order of
//! the driver's events.
//!
//! ## Deferred, with the reason
//!
//! - `Placements::test_a_model_on_card_zero_it_loads_its_second_placement_beside_it`
//!   (rule T14 cites it): it is the `Placements` class's, and its half that is
//!   this task's - `choice::place` reading T6's list - is what
//!   `tests/card_choice.rs` already pins.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::collections::BTreeSet;

use flowtilla_router::core::state::{Config, OutsideReading, Placement};
use flowtilla_router::core::types::{
    Card, Effect, Event, ModelId, OpId, OpKind, OpResult, Outcome, ReplicaId, TurnId, TurnState,
};
use flowtilla_router::driver::Driver;

mod common;

use common::{cold_replica, failed_turns, registered_model};

/// The five models `CoResident.make_router` builds, under the letters it gives
/// them.
struct Table {
    /// `gpu_indices = [0]`.
    a: ModelId,
    /// `gpu_indices = [1]`.
    b: ModelId,
    /// No `gpu_indices` at all, which S6 reads as conflicting with everything.
    c: ModelId,
    /// `gpu_indices = [1]`.
    d: ModelId,
    /// `gpu_indices = [0]`.
    e: ModelId,
}

/// `CoResident.make_router`: the five models above and `co_resident=True` (T4).
fn table() -> (Driver, Table) {
    let mut driver = Driver::new(Config {
        co_resident: true,
        ..Config::default()
    });
    let a = model_on(&mut driver, "A", Some(BTreeSet::from([0])));
    let b = model_on(&mut driver, "B", Some(BTreeSet::from([1])));
    let c = model_on(&mut driver, "C", None);
    let d = model_on(&mut driver, "D", Some(BTreeSet::from([1])));
    let e = model_on(&mut driver, "E", Some(BTreeSet::from([0])));
    (driver, Table { a, b, c, d, e })
}

/// A model with one engine on `cards` and no placements (P1, S6): what a
/// `gpu_indices` list reads as, judged on its own cards and not on a placement,
/// and `None` for a model that names no card at all.
fn model_on(driver: &mut Driver, name: &str, cards: Option<BTreeSet<Card>>) -> ModelId {
    let core = driver.core_mut();
    let model = core.next_model();
    let replica = cold_replica(core, model, cards);
    registered_model(core, name, model, vec![replica], Vec::new())
}

/// A model with one placement over `cards` (R1.7): what a written `"gpu"` list
/// reads as, and the shape R1.10 judges one placement at a time.
fn placed_on(driver: &mut Driver, name: &str, cards: &[Card]) -> ModelId {
    let core = driver.core_mut();
    let model = core.next_model();
    let replica = cold_replica(core, model, None);
    let placement = core.next_placement();
    let standing: BTreeSet<Card> = cards.iter().copied().collect();
    core.placements.insert(
        placement,
        Placement {
            group: 0,
            cards: Some(standing),
            gpu_mode: None,
        },
    );
    registered_model(core, name, model, vec![replica], vec![placement])
}

/// Pin a model's engine to `cards` (S6): what a test's `gpu_indices = [...]` or
/// `vision_gpu = ...` line does, and a placed model's cards are read off its
/// placement instead (`tests/card_choice.rs` owns those).
fn pin(driver: &mut Driver, model: ModelId, cards: Option<BTreeSet<Card>>) {
    let replica = engine(driver, model);
    driver.core_mut().replicas.get_mut(&replica).expect("the engine").cards = cards;
}

/// The model's first engine, the primary (P1).
fn engine(driver: &Driver, model: ModelId) -> ReplicaId {
    driver.core().models[&model].replicas[0]
}

/// The models of the queued turns, in queue order (T1): the Python's `queued()`.
fn queued(driver: &Driver) -> Vec<ModelId> {
    driver
        .core()
        .queue
        .iter()
        .map(|turn| driver.core().turns[turn].model)
        .collect()
}

/// True where the turn is granted and running (T7): the Python's `state == GRANTED`.
fn granted(driver: &Driver, turn: TurnId) -> bool {
    let state = &driver.core().turns[&turn].state;
    !matches!(state, TurnState::Queued { .. } | TurnState::Failed | TurnState::Left)
}

/// The ending the engine cannot end: answered `EngineStuck`, it fails the turn
/// that asked for the swap, and the failure keeps the error's type (F2's 503).
fn stuck_ending(driver: &mut Driver, ending: OpId, c_turn: TurnId) {
    let failed = driver.complete_op(
        ending,
        Err(Outcome::EngineStuck {
            message: "still releasing".to_string(),
        }),
    );
    assert_eq!(
        failed_turns(&failed),
        vec![(
            c_turn,
            Outcome::EngineStuck {
                message: "C did not load: still releasing".to_string()
            }
        )],
        "F2: an EngineStuck keeps its type, answered 503"
    );
}

/// The turns the core granted, in the order it did (T7): the Python's `granted`
/// list, which `CoResident` builds by wrapping `Router._grant`.
fn granted_turns(driver: &Driver) -> Vec<TurnId> {
    common::granted(driver.effects())
}

/// The engine's event log as the Python keeps it (S1: a load starts an engine and
/// an ending ends it), one line per event, which is what `Base.order()` reads.
fn engine_events(driver: &Driver) -> Vec<String> {
    let core = driver.core();
    driver
        .effects()
        .iter()
        .filter_map(|effect| match effect {
            Effect::StartOp { replica, kind, .. } => {
                let model = core.replicas.get(replica)?.model;
                let name = core.models.get(&model)?.name.as_str();
                Some(event_line(engine_word(*kind)?, name))
            }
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

/// The word the engine's own log uses for an op; `None` for the kinds no engine
/// log carries (a park, an evict and a sleep are the router's, not the engine's).
fn engine_word(kind: OpKind) -> Option<&'static str> {
    match kind {
        OpKind::Load => Some("start"),
        OpKind::Unload => Some("end"),
        OpKind::Park | OpKind::Evict | OpKind::Sleep | OpKind::WakeFromSleep => None,
    }
}

/// One line of that log: the Python's `("start", name)` / `("end", name)` pair.
fn event_line(word: &str, name: &str) -> String {
    format!("{word} {name}")
}

/// Whether the log carries that engine event: the Python's `in self.events`.
fn saw(order: &[String], word: &str, name: &str) -> bool {
    order.iter().any(|line| line == &event_line(word, name))
}

/// Where an engine event falls in the log: the Python's `self.events.index(...)`.
fn at_order(order: &[String], word: &str, name: &str) -> usize {
    order
        .iter()
        .position(|line| line == &event_line(word, name))
        .expect("the engine event is in the log")
}

/// The op the core has open on `model`'s engine, or `None` (design.md §4.1).
fn op_on(driver: &Driver, model: ModelId) -> Option<OpId> {
    let replica = engine(driver, model);
    driver
        .core()
        .ops
        .iter()
        .find(|(_, record)| record.target == replica)
        .map(|(op, _)| *op)
}

/// Answer every op the core has started and not answered yet, in the order it
/// started them: an old's ending (S1 step 5) and then the load (T13 step 9),
/// each one answered before the next is started.
fn answer_open(driver: &mut Driver) {
    loop {
        let Some((op, kind)) = started_op(driver) else { return };
        let result = match kind {
            OpKind::Unload => Ok(OpResult::Done),
            OpKind::Load => Ok(OpResult::Loaded { measured_mib: None }),
            OpKind::Park | OpKind::Evict | OpKind::Sleep | OpKind::WakeFromSleep => {
                panic!("the pass opened {kind:?}, which no rule of this task answers")
            }
        };
        driver.complete_op(op, result);
    }
}

/// The op the core has started and not answered yet, in the order it started
/// them (design.md §4.1): the `Effect::StartOp` log is the actor's own order, and
/// a swap claims its load's op before the olds end (S1 step 3) without starting
/// it, so an op with no `StartOp` is not one the actor is running.
fn started_op(driver: &Driver) -> Option<(OpId, OpKind)> {
    let core = driver.core();
    driver
        .effects()
        .iter()
        .filter_map(|effect| match effect {
            Effect::StartOp { op, kind, .. } => Some((*op, *kind)),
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
        .find(|(op, _)| core.ops.contains_key(op))
}

/// One chat request end to end (Python: `Base.chat`, which answers once the reply
/// is out): the join takes its turn, the pass opens the swap to the model (T13
/// step 8), the load answers (T13 step 9) and the turn that made it load is
/// served (T8, or T9 with co-resident on). Returns the turn, granted and running.
fn chat(driver: &mut Driver, model: ModelId) -> TurnId {
    let turn = driver.join(model);
    answer_open(driver);
    turn
}

/// The engine released a running request (rule T11): the event that takes its
/// turn out of the running set, naming the replica and the generation it ran on.
fn request_ended(driver: &mut Driver, turn: TurnId) {
    let TurnState::Running { replica, generation } = driver.core().turns[&turn].state else {
        panic!("turn {turn:?} is not running");
    };
    driver.step(Event::RequestEnded {
        turn,
        replica,
        generation,
        summary: None,
    });
}

/// A client that goes away (rule T11, Python's `Router.leave`): a queued turn
/// loses its place and the worker re-decides on that wake.
fn leave(driver: &mut Driver, turn: TurnId) {
    driver.step(Event::Leave(turn));
}

/// A's reply ends and C's swap takes its place (T13 step 5d): A ends before C
/// starts, and C's turn is served once the load answers (T13 step 9, T9).
fn a_ends_and_c_loads(driver: &mut Driver, run: TurnId, held: TurnId) {
    request_ended(driver, run);
    answer_open(driver);
    let order = engine_events(driver);
    assert!(
        at_order(&order, "end", "A") < at_order(&order, "start", "C"),
        "A did not end before C started: {order:?}"
    );
    assert!(granted(driver, held), "C is served once A is out");
}

/// The whole log is A's start, A's end and B's start, in that order: the swap
/// ends one engine before it starts the next (S1), which is what `Base.order()`
/// reads in the two tests that assert it.
fn start_a_end_a_start_b(driver: &Driver, why: &str) {
    assert_eq!(
        engine_events(driver),
        vec![
            event_line("start", "A"),
            event_line("end", "A"),
            event_line("start", "B"),
        ],
        "{why}"
    );
}

/// Python: tests/test_router.py::CoResident::test_a_model_loads_beside_one_on_other_cards
#[test]
fn a_model_loads_beside_one_on_other_cards() {
    let (mut driver, Table { a, b, .. }) = table();

    // A's first chat loads A and is out; the second is held (`release` cleared),
    // so A is resident with a request running on it.
    let first = chat(&mut driver, a);
    request_ended(&mut driver, first);
    let run = driver.join(a);
    assert!(
        granted(&driver, run),
        "A is resident, so its own request goes at once (T4)"
    );

    // B's request queues, and B's cards are apart from A's: it loads beside (T14).
    let beside = driver.join(b);
    let order = engine_events(&driver);
    assert!(saw(&order, "start", "B"), "B did not load beside A: {order:?}");
    assert_eq!(queued(&driver), vec![b], "B's own turn waits for its load");

    answer_open(&mut driver);
    request_ended(&mut driver, run);

    let order = engine_events(&driver);
    assert!(!saw(&order, "end", "A"), "A ended for B: {order:?}");
    assert_eq!(driver.core().residents, vec![a, b], "both are resident (T12)");
    assert!(granted(&driver, beside), "the request that made B load was served (T9)");
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CoResident::test_a_model_that_shares_a_card_waits_for_the_running_reply_then_swaps
///
/// adapted: the Python's `("done", "A")` is the generation finishing, which at
/// the Core level is the `Event::RequestEnded` the test sends; what the log can
/// show is that A's ending and C's start fall in that order and nothing else.
#[test]
fn a_model_that_shares_a_card_waits_for_the_running_reply_then_swaps() {
    let (mut driver, Table { a, c, .. }) = table();
    pin(&mut driver, c, Some(BTreeSet::from([0, 1])));

    let first = chat(&mut driver, a);
    request_ended(&mut driver, first);
    let run = driver.join(a);
    assert!(granted(&driver, run), "A serves its own request at once (T4)");

    // C shares card 0 with A, and A has a request running: C waits for the reply
    // to end first (T13 step 5d), and no model loads beside it (T14).
    let waiting = driver.join(c);
    let order = engine_events(&driver);
    assert!(!saw(&order, "end", "A"), "the running reply ends A first: {order:?}");
    assert!(!saw(&order, "start", "C"), "C started before A ended: {order:?}");
    assert_eq!(queued(&driver), vec![c]);

    a_ends_and_c_loads(&mut driver, run, waiting);
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CoResident::test_a_queued_model_conflicting_with_two_residents_blocks_their_new_requests
///
/// This is the admission half of S5's test (rule S5, `docs/design-rules-scheduling.md`):
/// a queued model that conflicts with two residents blocks their new requests
/// (T4, T5), the swap starts only once neither old has a running turn (T13 step
/// 5d), and the old that the swap ends has to load again for the turn queued
/// behind it (S5's last clause).
#[test]
fn a_queued_model_conflicting_with_two_residents_blocks_their_new_requests() {
    let (mut driver, Table { a, b, c, .. }) = table();
    pin(&mut driver, c, Some(BTreeSet::from([0, 1])));

    let first_a = chat(&mut driver, a);
    request_ended(&mut driver, first_a);
    let first_b = chat(&mut driver, b);
    request_ended(&mut driver, first_b);
    assert_eq!(driver.core().residents, vec![a, b], "B loaded beside A (T14)");

    // Both residents hold a request (`release` cleared on both engines).
    let run_a = driver.join(a);
    let run_b = driver.join(b);
    assert!(granted(&driver, run_a) && granted(&driver, run_b));

    // C conflicts with both of them, so it queues (T5) and so does a new request
    // for A: a model queued before it holds the card it needs (T4).
    let held = driver.join(c);
    let newer = driver.join(a);
    assert_eq!(queued(&driver), vec![c, a], "a-new queued behind C, not granted (T4)");
    assert!(
        !saw(&engine_events(&driver), "start", "C"),
        "C started while the residents ran"
    );

    // A's reply ends first, and B still runs, so C waits (T13 step 5e finds no
    // model that can load beside).
    request_ended(&mut driver, run_a);
    assert!(
        !saw(&engine_events(&driver), "start", "C"),
        "C started while B still runs"
    );
    request_ended(&mut driver, run_b);
    answer_open(&mut driver);

    let order = engine_events(&driver);
    assert!(
        at_order(&order, "end", "A") < at_order(&order, "start", "C"),
        "{order:?}"
    );
    assert!(
        at_order(&order, "end", "B") < at_order(&order, "start", "C"),
        "{order:?}"
    );
    assert!(granted(&driver, held), "C is served after A and B ended");
    assert!(
        !granted(&driver, newer),
        "a-new waits: A is not resident any more, so it has to load again (S5)"
    );

    // C's request is out, and the worker opens the swap back to A for a-new.
    request_ended(&mut driver, held);
    answer_open(&mut driver);
    assert!(granted(&driver, newer), "a-new only after C (S5)");
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CoResident::test_a_resident_keeps_answering_while_another_loads
#[test]
fn a_resident_keeps_answering_while_another_loads() {
    let (mut driver, Table { a, d, .. }) = table();

    let first = chat(&mut driver, a);
    request_ended(&mut driver, first);
    let run = driver.join(a);
    assert!(granted(&driver, run), "A serves its own request at once (T4)");

    // D's cards are apart from A's, so D loads beside while A's request runs; its
    // start is held (`hold_start`), so D is not resident yet.
    let loading = driver.join(d);
    let order = engine_events(&driver);
    assert!(saw(&order, "start", "D"), "D's load did not start: {order:?}");

    // A new request for A goes at once: only D waits (T4, T5).
    let newer = driver.join(a);
    assert!(granted(&driver, newer), "a-new was granted while D loads (T4)");
    assert_eq!(queued(&driver), vec![d], "only D waits");

    request_ended(&mut driver, run);
    answer_open(&mut driver);

    assert!(granted(&driver, loading), "D's request was served after its load");
    let order = engine_events(&driver);
    assert!(!saw(&order, "end", "A"), "A ended while D loaded: {order:?}");
    assert_eq!(driver.core().residents, vec![a, d], "both are resident (T12)");
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CoResident::test_a_vision_card_on_the_loaded_models_card_makes_it_conflict
///
/// adapted: `gpu_indices = [1]` with `vision_gpu = 0` is one engine whose cards
/// are the union (S6 `_placement_cards`), so the pin below names both.
#[test]
fn a_vision_card_on_the_loaded_models_card_makes_it_conflict() {
    let (mut driver, Table { a, b, .. }) = table();
    pin(&mut driver, b, Some(BTreeSet::from([0, 1])));

    let first = chat(&mut driver, a);
    request_ended(&mut driver, first);
    let second = chat(&mut driver, b);

    start_a_end_a_start_b(&driver, "B's vision card is on A's card, so A ended for it (S5, S6)");
    assert_eq!(driver.core().residents, vec![b], "A ended for B");
    assert!(granted(&driver, second));
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CoResident::test_unknown_cards_conflict_with_everything
#[test]
fn unknown_cards_conflict_with_everything() {
    let (mut driver, Table { a, c, .. }) = table();

    let first = chat(&mut driver, a);
    request_ended(&mut driver, first);
    let run = driver.join(a);
    assert!(granted(&driver, run));

    // C names no card at all, which S6 reads as conflicting with everything: it
    // waits for A, and no model loads beside it either (T14).
    let held = driver.join(c);
    assert_eq!(queued(&driver), vec![c]);
    let order = engine_events(&driver);
    assert!(!saw(&order, "start", "C"), "C started while A ran: {order:?}");

    a_ends_and_c_loads(&mut driver, run, held);
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CoResident::test_a_model_with_free_cards_loads_while_another_waits_for_a_busy_one
#[test]
fn a_model_with_free_cards_loads_while_another_waits_for_a_busy_one() {
    let (mut driver, Table { a, b, c, .. }) = table();
    pin(&mut driver, c, Some(BTreeSet::from([0])));

    let first = chat(&mut driver, a);
    request_ended(&mut driver, first);
    let run = driver.join(a);
    let held = driver.join(c);
    assert_eq!(queued(&driver), vec![c], "C waits for A's card (T5)");

    // B's card 1 is free, so B loads beside while C keeps its place (T14).
    let beside = driver.join(b);
    let order = engine_events(&driver);
    assert!(saw(&order, "start", "B"), "B did not load beside: {order:?}");
    assert_eq!(queued(&driver).first(), Some(&c), "C keeps its place");
    assert!(!saw(&order, "end", "A"), "A ended for B: {order:?}");

    answer_open(&mut driver);
    assert!(granted(&driver, beside), "B's own request was served (T9)");
    assert_eq!(queued(&driver), vec![c]);

    a_ends_and_c_loads(&mut driver, run, held);
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CoResident::test_a_model_that_loaded_beside_serves_the_request_that_made_it_load
#[test]
fn a_model_that_loaded_beside_serves_the_request_that_made_it_load() {
    let (mut driver, Table { a, b, c, .. }) = table();
    pin(&mut driver, c, Some(BTreeSet::from([0])));

    let first = chat(&mut driver, a);
    request_ended(&mut driver, first);
    let run = driver.join(a);
    let held = driver.join(c);
    assert_eq!(queued(&driver), vec![c], "C waits for A (T5)");

    // B loads beside and its own queued request is served while A is held (T9).
    let beside = driver.join(b);
    answer_open(&mut driver);
    assert!(granted(&driver, beside), "B's own request generates");
    request_ended(&mut driver, beside);

    assert_eq!(queued(&driver), vec![c], "C still waits, ahead of it");
    let order = engine_events(&driver);
    assert!(!saw(&order, "end", "A"), "A ended while B ran: {order:?}");

    a_ends_and_c_loads(&mut driver, run, held);
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CoResident::test_a_held_turn_goes_once_the_model_blocking_it_leaves_the_queue
#[test]
fn a_held_turn_goes_once_the_model_blocking_it_leaves_the_queue() {
    let (mut driver, Table { a, b, d, e, .. }) = table();

    let first = chat(&mut driver, a);
    request_ended(&mut driver, first);
    let second = chat(&mut driver, b);
    request_ended(&mut driver, second);
    assert_eq!(driver.core().residents, vec![a, b], "B is resident beside A (T14)");

    let ta = driver.join(a);
    let tb = driver.join(b);
    assert!(granted(&driver, ta) && granted(&driver, tb));

    // D shares B's card and E shares A's, and neither is resident: all three turn
    // up queued, in arrival order (T4).
    let td = driver.join(d);
    let te = driver.join(e);
    let held = driver.join(b);
    assert_eq!(queued(&driver), vec![d, e, b]);

    // D's client goes away, and the turn behind it goes on that wake (T9, T11).
    leave(&mut driver, td);
    assert_eq!(queued(&driver), vec![e], "the turn behind D did not go");
    assert!(granted(&driver, held), "the held turn of B did not go");
    let newer = driver.join(b);
    assert!(granted(&driver, newer), "and so does a new turn for B (T4)");
    assert!(!granted(&driver, te), "E is still waiting for a card of its own (T5)");
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CoResident::test_a_model_being_unloaded_gets_no_turn_when_a_load_beside_ends
///
/// adapted: `Event::Unload` is task 5a/5d's (`schedule::on_unload` is a stub), so
/// the unload the Python starts on a thread is the `Core::unloading` field the
/// test sets, which is the state that command leaves behind.
#[test]
fn a_model_being_unloaded_gets_no_turn_when_a_load_beside_ends() {
    let (mut driver, Table { a, b, d, .. }) = table();
    pin(&mut driver, d, Some(BTreeSet::from([2])));

    let first = chat(&mut driver, a);
    request_ended(&mut driver, first);
    let second = chat(&mut driver, b);
    request_ended(&mut driver, second);
    assert_eq!(driver.core().residents, vec![a, b]);

    // D's load is held at its start (`hold_start`), and A is being unloaded.
    let loading = driver.join(d);
    assert!(saw(&engine_events(&driver), "start", "D"));
    driver.core_mut().unloading = Some(a);

    let ending = driver.join(a);
    assert!(!granted(&driver, ending), "A is being unloaded (T5)");

    answer_open(&mut driver);
    assert!(
        granted(&driver, loading),
        "the load beside ended and its turn went (T9)"
    );
    assert!(!granted(&driver, ending), "and still no turn for A (T5)");
    driver.core_mut().unloading = None;
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CoResident::test_a_turn_held_behind_a_waiting_model_is_not_granted_by_a_load_beside
#[test]
fn a_turn_held_behind_a_waiting_model_is_not_granted_by_a_load_beside() {
    let (mut driver, Table { a, b, d, .. }) = table();

    let first = chat(&mut driver, a);
    request_ended(&mut driver, first);
    assert_eq!(driver.core().residents, vec![a]);

    // B's load is held at its start, and D - which shares B's card - and a second
    // turn of B queue behind it (T4).
    let first_b = driver.join(b);
    driver.join(d);
    let last_b = driver.join(b);
    assert_eq!(queued(&driver), vec![b, d, b]);
    assert!(saw(&engine_events(&driver), "start", "B"), "B loads beside (T14)");

    answer_open(&mut driver);
    assert!(granted(&driver, first_b), "the turn ahead of D went (T9)");
    assert_eq!(queued(&driver), vec![d, b], "the one behind D stayed queued (T9)");
    assert!(!granted(&driver, last_b), "D's card holds B back (T5)");
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CoResident::test_a_new_turn_does_not_pass_the_one_already_queued_for_its_model
#[test]
fn a_new_turn_does_not_pass_the_one_already_queued_for_its_model() {
    let (mut driver, Table { a, c, e, .. }) = table();
    pin(&mut driver, c, Some(BTreeSet::from([2])));

    let first = chat(&mut driver, a);
    request_ended(&mut driver, first);
    let run = driver.join(a);
    assert!(granted(&driver, run), "A serves its own request at once (T4)");

    // E shares A's card, so it waits for A; a request for A queues behind it
    // (T4, T5).
    let gone = driver.join(e);
    let old = driver.join(a);
    assert_eq!(queued(&driver), vec![e, a]);

    // C's cards are apart, so C loads beside A with its start held (`hold_start`).
    driver.join(c);
    let order = engine_events(&driver);
    assert!(saw(&order, "start", "C"), "C did not load beside A: {order:?}");
    leave(&mut driver, gone);

    // A new request for A does not pass `old`, which is already queued for it (T4).
    let newer = driver.join(a);
    assert_eq!(queued(&driver), vec![a, c, a]);
    assert!(!granted(&driver, old), "`old` is still waiting");
    assert!(!granted(&driver, newer), "it does not pass `old` (T4)");

    answer_open(&mut driver);
    assert!(granted(&driver, old), "once the worker is free `old` goes (T9)");
    assert!(granted(&driver, newer), "and so does `new`");
    let grants = granted_turns(&driver);
    let before = grants.iter().position(|turn| *turn == old).expect("`old` was granted");
    let after = grants
        .iter()
        .position(|turn| *turn == newer)
        .expect("`new` was granted");
    assert!(before < after, "`old` was granted before `new` (T9 walks the queue)");
    request_ended(&mut driver, run);
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CoResident::test_a_model_does_not_load_beside_onto_a_card_an_earlier_waiter_needs
#[test]
fn a_model_does_not_load_beside_onto_a_card_an_earlier_waiter_needs() {
    let (mut driver, Table { a, b, c, .. }) = table();
    pin(&mut driver, c, Some(BTreeSet::from([0, 1])));

    let first = chat(&mut driver, a);
    request_ended(&mut driver, first);
    let run = driver.join(a);
    let held = driver.join(c);
    assert_eq!(queued(&driver), vec![c], "C waits for A (T5)");

    // B wants card 1, which is the one C waits for: it does not load beside (T14).
    let beside = driver.join(b);
    assert_eq!(queued(&driver), vec![c, b]);
    let order = engine_events(&driver);
    assert!(
        !saw(&order, "start", "B"),
        "B loaded onto a card an earlier waiter needs: {order:?}"
    );

    a_ends_and_c_loads(&mut driver, run, held);

    request_ended(&mut driver, held);
    answer_open(&mut driver);
    let order = engine_events(&driver);
    assert!(
        at_order(&order, "start", "C") < at_order(&order, "start", "B"),
        "{order:?}"
    );
    assert!(granted(&driver, beside), "and B is served after C");
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CoResident::test_a_new_turn_for_an_outgoing_model_is_not_granted_while_it_ends
///
/// adapted: the Python clears `Router.queue` to make the request that opened the
/// swap leave while its model is being ended; at the Core level that is
/// `Event::Leave` (rule T11), and the swap still completes on its own (S1). The
/// Python then waits for `swap is None`, which the worker does not hold for long -
/// the turn still queued opens the swap back - so what is asserted here is the
/// residents the swap left.
#[test]
fn a_new_turn_for_an_outgoing_model_is_not_granted_while_it_ends() {
    let (mut driver, Table { a, c, .. }) = table();
    pin(&mut driver, c, Some(BTreeSet::from([0])));

    let first = chat(&mut driver, a);
    request_ended(&mut driver, first);

    // C's request opens the swap that ends A (S5), and its engine's ending is
    // held (`unload` waits on a gate the test does not raise until after the
    // assertion below).
    let outgoing = driver.join(c);
    let olds = driver.core().swap.as_ref().expect("the swap to C opened").olds.clone();
    assert_eq!(olds, vec![a], "A is the old (S5)");
    leave(&mut driver, outgoing);

    // A request for A while A is being ended gets no turn (T5).
    let held = driver.join(a);
    assert!(!granted(&driver, held), "A is outgoing, so its new turn waits (T5)");

    let ending = op_on(&driver, a).expect("the old's ending");
    driver.complete_op(ending, Ok(OpResult::Done));
    let load = op_on(&driver, c).expect("the target's load");
    driver.complete_op(load, Ok(OpResult::Loaded { measured_mib: None }));

    assert!(
        !driver.core().residents.contains(&a),
        "the swap still completed and A is out: {:?}",
        driver.core().residents
    );
    assert_eq!(driver.core().residents, vec![c]);
    driver.assert_invariants();
}

/// adapted: rule T14's `_nowhere` skip in the beside walk has no Python test of
/// its own - the four T14 tests the rule cites hold no card - so this pins it at
/// the Core level: a queued model with nowhere to load is not a load-beside
/// candidate, and the worker waits for the old's reply instead (R1.10, R1.2).
#[test]
fn a_model_with_nowhere_to_load_is_not_a_load_beside_candidate() {
    let (mut driver, Table { a, c, .. }) = table();
    pin(&mut driver, c, Some(BTreeSet::from([0])));
    let f = placed_on(&mut driver, "F", &[1]);
    // Card 1 is held by an outside process over the bound (R1.1(b), R1.2), and F
    // is placed, so R1.10 reads it one placement at a time and says nowhere.
    let at = driver.now();
    driver.core_mut().outside.insert(
        1,
        OutsideReading {
            at,
            procs: vec![(4242, 10 * 1024)],
        },
    );

    let first = chat(&mut driver, a);
    request_ended(&mut driver, first);
    let run = driver.join(a);
    assert!(granted(&driver, run), "A serves its own request at once (T4)");

    let held = driver.join(c);
    assert_eq!(queued(&driver), vec![c], "C waits for A's card (T5)");
    driver.join(f);
    assert_eq!(queued(&driver), vec![c, f]);

    let order = engine_events(&driver);
    assert!(!saw(&order, "start", "F"), "F loaded onto a held card: {order:?}");
    assert!(
        driver.core().swap.is_none(),
        "the worker waits for the reply that ends A (T13 step 5e)"
    );
    assert!(!granted(&driver, held), "C is still waiting for A");
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CoResident::test_an_old_model_whose_end_fails_stays_resident
/// adapted: the Python's 503 is the refused turn (F2 keeps the `EngineStuck`
/// type, which the HTTP layer answers 503).
#[test]
fn an_old_model_whose_end_fails_stays_resident() {
    let (mut driver, Table { a, c, .. }) = table();
    pin(&mut driver, c, Some(BTreeSet::from([0])));
    let first = chat(&mut driver, a);
    request_ended(&mut driver, first);

    // The swap to C opens on A's ending, and that ending cannot end the engine.
    let c_turn = driver.join(c);
    let (ending, kind) = started_op(&driver).expect("the swap opened an ending");
    assert_eq!(kind, OpKind::Unload, "the swap ends A before it starts C");
    stuck_ending(&mut driver, ending, c_turn);
    assert!(
        driver.core().residents.contains(&a),
        "the old that cannot end stays resident"
    );
    assert_eq!(driver.core().current, Some(a), "and it stays current");
    assert!(driver.core().swap.is_none(), "F1: the failed swap is cleared");
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CoResident::test_an_old_that_cannot_end_leaves_the_ones_that_did_end
/// adapted: the Python's 503 is the refused turn; the order the two olds end
/// in is the core's own (resident order), which matches the Python's.
#[test]
fn an_old_that_cannot_end_leaves_the_ones_that_did_end() {
    let (mut driver, Table { a, b, c, .. }) = table();
    pin(&mut driver, c, Some(BTreeSet::from([0, 1])));
    let first = chat(&mut driver, a);
    request_ended(&mut driver, first);
    let second = chat(&mut driver, b);
    request_ended(&mut driver, second);
    assert_eq!(driver.core().residents, vec![a, b], "B loaded beside A (T12)");

    // C needs both cards: the swap ends the olds, A first. Its ending lands...
    let c_turn = driver.join(c);
    let (a_ending, kind) = started_op(&driver).expect("the swap opened A's ending");
    assert_eq!(kind, OpKind::Unload);
    driver.complete_op(a_ending, Ok(OpResult::Done));

    // ...and B's ending cannot end the engine.
    let (b_ending, kind) = started_op(&driver).expect("the swap opened B's ending");
    assert_eq!(kind, OpKind::Unload);
    stuck_ending(&mut driver, b_ending, c_turn);
    assert!(
        !driver.core().residents.contains(&a),
        "A ended for C: it is out of the residents"
    );
    assert!(
        driver.core().residents.contains(&b),
        "B's end failed: it is still there"
    );
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CoResidentOff::test_b_ends_a_as_today
#[test]
fn b_ends_a_as_today() {
    let mut driver = Driver::new(Config::default());
    let a = model_on(&mut driver, "A", Some(BTreeSet::from([0])));
    let b = model_on(&mut driver, "B", Some(BTreeSet::from([1])));

    let first = chat(&mut driver, a);
    request_ended(&mut driver, first);
    let second = chat(&mut driver, b);

    start_a_end_a_start_b(&driver, "separate cards still take turns with the option off (T3, S6)");
    assert_eq!(driver.core().residents, vec![b], "one resident at a time (T12)");
    assert!(granted(&driver, second));
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CoResidentOption::test_the_flag_is_off_by_default_and_on_from_the_command_line
///
/// adapted: the flag's parsing is `flowtilla-config`'s - the command line and the
/// config file's "server" section - and the Core reads `Config::co_resident`.
/// What is the Core's is the default, which is what "co-resident OFF behaves
/// exactly as today" rests on; the parsing half is config's own test.
#[test]
fn the_flag_is_off_by_default() {
    assert!(!Config::default().co_resident, "the option is off by default (T3)");
}
