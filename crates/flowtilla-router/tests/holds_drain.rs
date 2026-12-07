//! The hold drain at Core level (task 9b, rules R2.3/R2.4): a booked hold's
//! preload turn waits in the queue like a model's, the drain starts when it
//! reaches the head and no old turn runs, the parked copies on its cards end
//! first (R3.6, `park::evict::end_parked_on`), the residents on them end one at a
//! time through the swap's own ending (S1, as olds), and the hold lands
//! `Resident` once they are out - or is released `Failed` with the reason when one
//! cannot be ended, which is the 409 the reserve's POST answers.
//!
//! Python: `serve/tests/test_router.py` classes `CardHoldReview` and
//! `CardReserve`, the drain half of them - the exact name is on each test. A
//! reserve is an `Event::Reserve` and its answer the `Reply::Reserved` effect (the
//! Python's 200 `ok` is `ReserveAnswer::Ok`, its 202 `pending` is
//! `ReserveAnswer::Pending`, its 409 is `Failed`/`Released`); the worker's drain
//! is the pass `crate::core::dispatch` runs at the end of the event, so an ending
//! the drain opens is an `Effect::StartOp` the test answers with
//! `Driver::complete_op`; the engine without `unload` of the Python is a replica
//! in `ReplicaState::Stuck`, the one state that says the engine cannot be ended;
//! and `DRAIN_FIFO_S` is the engine's own bound (`bounds.rs` keeps it there), so
//! the drain's bound at Core level is the op's deadline, which the actor's sweep
//! reports as a failed `OpDone`.
//!
//! The R3.7 seam 9c and 9d reported is ported last: a pick standing on a placement
//! nothing of the model stands on, once the Evict that ended its parked copy
//! answers, is the invariant `ChoiceWithoutWork` (I5).

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unnecessary_wraps,
    clippy::unwrap_used
)]

use std::collections::BTreeSet;

use flowtilla_router::bounds::OP_DEADLINE;
use flowtilla_router::core::state::{Model, Replica};
use flowtilla_router::core::types::{
    Card, Event, HoldState, ModelId, Need, OpId, OpKind, OpResult, Outcome, ReplicaId, ReplicaState, ReserveAnswer,
    TurnId, TurnState,
};
use flowtilla_router::driver::Driver;

mod common;

use common::{
    all_started, cards, cards_view, driver_cache, driver_co, end_turn, engine_state, hold_on_card, logs, parked_model,
    release, reserved, reserved_by, resident, started_ops, WINDOW,
};

/// The held RAM a parked fixture copy claims, as `Parking`'s fixture figures it.
const HELD: u64 = 3000;

/// A pool of one engine per card (the Python's `CardHoldReview::pool`): every
/// replica resident on its OWN card, the model a resident.
fn pool(driver: &mut Driver, name: &str, held: &[Card]) -> (ModelId, Vec<ReplicaId>) {
    let model = driver.core().next_model();
    let mut replicas = Vec::new();
    for card in held {
        let replica = cold_of(driver, model, *card);
        replicas.push(replica);
    }
    let mut entry = Model::new(name.to_string(), replicas.clone(), Vec::new());
    entry.pool = held.len() > 1;
    driver.core_mut().models.insert(model, entry);
    driver.core_mut().residents.push(model);
    driver.core_mut().current = Some(model);
    (model, replicas)
}

/// One engine of `model`, resident on `card` and judged on that card alone (R3.6,
/// M8): a pool replica's own `gpu_indices`.
fn cold_of(driver: &mut Driver, model: ModelId, card: Card) -> ReplicaId {
    let replica = driver.core().next_replica();
    let generation = driver.core().next_generation();
    driver.core_mut().replicas.insert(
        replica,
        Replica {
            model,
            state: ReplicaState::Resident {
                placement: None,
                generation,
                // two engines may not claim one pid (invariant): one per replica.
                pid: Some(u32::try_from(replica.0).expect("a small pid").saturating_add(2000)),
                draining: None,
                drain_deadline: None,
            },
            ram_need: Need::Unmeasured,
            size_bytes: None,
            cards: Some(BTreeSet::from([card])),
        },
    );
    replica
}

/// The same pool with every replica parked and booked (R3.1): what a reserve of
/// one of its cards ends one copy of and leaves the other (R3.6).
fn parked_pool(driver: &mut Driver, name: &str, held: &[Card]) -> (ModelId, Vec<ReplicaId>) {
    let (model, replicas) = pool(driver, name, held);
    let generation = driver.core().next_generation();
    for replica in &replicas {
        driver.core_mut().cache.entries.push((*replica, HELD));
        engine_state(
            driver,
            *replica,
            ReplicaState::Parked {
                placement: None,
                generation,
                held_mib: HELD,
            },
        );
    }
    // A parked model is not a resident (T12), and the pool's copies are what the
    // drain's step 1 reads.
    driver.core_mut().residents.retain(|kept| *kept != model);
    driver.core_mut().current = None;
    (model, replicas)
}

/// The op the drain opened on `replica`, when it opened one.
fn drain_op(driver: &Driver, replica: ReplicaId, kind: OpKind) -> Option<OpId> {
    driver
        .core()
        .ops
        .iter()
        .find(|(_, record)| record.target == replica && record.kind == kind)
        .map(|(id, _)| *id)
}

/// The engine operation the drain opened on `replica`; the test fails where the
/// drain opened nothing it should have.
fn ended_with(driver: &Driver, replica: ReplicaId, kind: OpKind) -> OpId {
    drain_op(driver, replica, kind).expect("the drain opened the ending")
}

/// The `last_error` a `GET /v1/cards` row carries for `card` (R2.9, R2.1's
/// `card_errors`: a failed hold's reason lives there and in no `errors` entry).
fn last_error(driver: &mut Driver, card: Card) -> Option<String> {
    cards_view(driver)
        .into_iter()
        .find(|row| row.card == card)
        .and_then(|row| row.last_error)
}

/// A running turn on `model` (T7): the grant needs a resident engine, which
/// `common::resident` leaves one of.
fn running(driver: &mut Driver, model: ModelId) -> TurnId {
    driver.join(model)
}

/// The engine of a replica that cannot be ended: the Python's `NoUnload`, which
/// at Core level is the one state that says the engine survived every means of
/// ending it (`holds::booking::replica_cannot_end`).
fn unendable(driver: &mut Driver, replica: ReplicaId) {
    let (generation, pid) = match driver.core().replicas.get(&replica).map(|entry| &entry.state) {
        Some(state) => (
            flowtilla_router::core::transitions::replica_generation(state).unwrap_or_default(),
            flowtilla_router::core::transitions::replica_pid(state),
        ),
        None => (flowtilla_router::core::types::Generation(0), None),
    };
    let pid = pid.unwrap_or_else(|| u32::try_from(replica.0).expect("a small pid").saturating_add(3000));
    engine_state(driver, replica, ReplicaState::Stuck { pid, generation });
}

// ------------------------------------------------- the drain's own path (R2.4) ----

/// Python: tests/test_router.py::CardReserve::test_a_running_turn_holds_the_reserve_back
/// adapted: a running turn holds the reserve back - 202 `pending`, the model still
/// on the card - and once the turn ends the drain ends it for the hold, which is
/// the Python's `wait_until(state()[1]["residents"] == [])` with its
/// `("end", "B")`.
#[test]
fn a_running_turn_holds_the_reserve_back() {
    let mut driver = driver_co();
    let (b, b_replica) = resident(driver.core_mut(), "B", cards(&[1]));
    let run = running(&mut driver, b);
    let effects = common::reserve(&mut driver, &[1], "seedvr2", None);
    let booked = hold_on_card(&driver, 1);
    assert!(reserved(&effects).is_empty(), "the answer waits for the hold (R2.5)");
    let effects = driver.advance(WINDOW);
    assert_eq!(
        reserved(&effects),
        vec![(booked, ReserveAnswer::Pending)],
        "202 pending: the turn is still running on B"
    );
    assert!(driver.core().residents.contains(&b), "the turn is still running on it");
    assert!(
        drain_op(&driver, b_replica, OpKind::Unload).is_none(),
        "no old turn runs, so nothing was opened behind it (R2.3)"
    );
    end_turn(&mut driver, run);
    // R2.4 step 2: the turn is over, so the drain ends B for the hold.
    assert_eq!(
        driver.core().holds.get(&booked).expect("the hold").state,
        HoldState::Draining,
        "the worker committed to the drain (R2.3)"
    );
    let op = ended_with(&driver, b_replica, OpKind::Unload);
    driver.complete_op(op, Ok(OpResult::Done));
    assert!(!driver.core().residents.contains(&b), "unloaded once the turn ended");
    assert_eq!(
        driver.core().holds.get(&booked).expect("the hold").state,
        HoldState::Resident,
        "the hold holds its cards (R2.4 step 3); the POST already answered 202"
    );
    assert!(
        started_ops(driver.effects())
            .iter()
            .any(|(replica, kind)| *replica == b_replica && *kind == OpKind::Unload),
        "the Python's `(\"end\", \"B\")`"
    );
}

/// Python: tests/test_router.py::CardHoldReview::test_a_reserve_behind_a_running_turn_answers_202
/// is `holds_review.rs::a_reserve_behind_a_running_turn_answers_pending`; the drain
/// half of the same probe is the next test.
///
/// Python: tests/test_router.py::CardHoldReview::test_a_release_during_the_holds_load_leaves_the_router_serving
/// adapted: a hold released while its drain runs leaves the cards free and the
/// models servable - the cancelled drain loads nothing for it, and the model whose
/// ending was under way is the router's again once it answers.
#[test]
fn a_release_during_the_holds_load_leaves_the_router_serving() {
    let mut driver = driver_co();
    let (b, b_replica) = resident(driver.core_mut(), "B", cards(&[1]));
    common::reserve(&mut driver, &[1], "x", None);
    let op = ended_with(&driver, b_replica, OpKind::Unload);
    let booked = hold_on_card(&driver, 1);
    assert_eq!(
        driver.core().holds.get(&booked).expect("the hold").state,
        HoldState::Draining,
        "the hold is draining while its old ends"
    );
    // The release lands mid-drain: R2.4 step 3's "already terminal -> nothing, the
    // olds stay out", and R2.5's 409 released.
    let effects = release(&mut driver, &[1], None);
    let answers = reserved(&effects);
    assert!(
        answers.contains(&(booked, ReserveAnswer::Released("released".to_string()))),
        "the POST answers 409 released, and the release answers its own cards: {answers:?}"
    );
    assert!(driver.core().holds.is_empty(), "released during the drain");
    assert_eq!(reserved_by(&driver, 1), None);
    // The ending the cancelled drain opened still answers, and the router serves:
    // B is off the card and a request for it is taken again.
    driver.complete_op(op, Ok(OpResult::Done));
    assert!(!driver.core().residents.contains(&b), "B is off the card");
    let turn = driver.join(b);
    assert!(driver.core().queue.contains(&turn), "the router serves on");
    let load = ended_with(&driver, b_replica, OpKind::Load);
    driver.complete_op(load, Ok(OpResult::Loaded { measured_mib: None }));
    assert!(driver.core().residents.contains(&b), "and B loads again");
}

/// Python: tests/test_router.py::CardHoldReview::test_a_release_during_the_holds_drain_leaves_it_released_and_never_resident
/// adapted: R2's probe - the hold is `draining` while its drain runs, a release
/// then ends it `released`, it is never resident, and the reserve's POST answers
/// 409 released.
#[test]
fn a_release_during_the_holds_drain_leaves_it_released_and_never_resident() {
    let mut driver = driver_co();
    let (b, b_replica) = resident(driver.core_mut(), "B", cards(&[1]));
    common::reserve(&mut driver, &[1], "x", None);
    let booked = hold_on_card(&driver, 1);
    let stand_in = driver.core().holds.get(&booked).expect("the hold").model;
    let op = ended_with(&driver, b_replica, OpKind::Unload);
    assert_eq!(
        driver.core().holds.get(&booked).expect("the hold").state,
        HoldState::Draining
    );
    release(&mut driver, &[1], None);
    let answers = reserved(driver.effects());
    assert!(
        answers.contains(&(booked, ReserveAnswer::Released("released".to_string()))),
        "the POST answers 409 released: {answers:?}"
    );
    assert_eq!(
        driver.core().holds.get(&booked).map(|hold| hold.state.clone()),
        None,
        "the hold left the books, terminal first"
    );
    driver.complete_op(op, Ok(OpResult::Done));
    assert!(
        !driver.core().residents.contains(&stand_in),
        "it was never resident (R2.1: `residents` only at `resident`)"
    );
    assert!(!driver.core().residents.contains(&b), "and the old stayed out");
    assert_eq!(driver.core().current, None, "nothing is current");
}

// ------------------------------------------------ a drain that cannot end (R2.4) ----

/// Python: tests/test_router.py::CardHoldReview::test_a_hold_whose_drain_cannot_end_its_model_is_released_and_shows_why
/// adapted: finding 1 of the review - a drain whose old engine raises as it is
/// ended fails the hold; the hold and its reservation go the way a release takes
/// them, the reason stands on the card in `GET /v1/cards`, and the model that could
/// not be ended stays on the card it was on. The Python's `EngineStuck` raised by
/// `unload` is the failed `OpDone` the actor reports for the ending.
#[test]
fn a_hold_whose_drain_cannot_end_its_model_is_released_and_shows_why() {
    let mut driver = driver_co();
    let (b, b_replica) = resident(driver.core_mut(), "B", cards(&[1]));
    common::reserve(&mut driver, &[1], "x", None);
    let booked = hold_on_card(&driver, 1);
    let op = ended_with(&driver, b_replica, OpKind::Unload);
    // The POST waits out its second while the drain is held: 202 `pending`.
    let effects = driver.advance(WINDOW);
    assert_eq!(
        reserved(&effects),
        vec![(booked, ReserveAnswer::Pending)],
        "the drain is held: the POST waits out its second"
    );
    driver.complete_op(
        op,
        Err(Outcome::EngineStuck {
            message: "the engine will not answer a QUIT".to_string(),
        }),
    );
    // The POST had already answered 202 inside the window, so the failure lands on
    // the books and on the card, not on a reply (`test_a_reserve_whose_drain_fails_
    // at_once_answers_409_with_the_reason` is the one inside the window).
    assert!(
        !driver.core().holds.contains_key(&booked),
        "the hold and its reservation went the way a release takes them"
    );
    assert_eq!(reserved_by(&driver, 1), None, "the card is not reserved");
    assert!(
        driver.core().residents.contains(&b),
        "it could not be ended: it is still on the card"
    );
    let why = last_error(&mut driver, 1).expect("the card says why");
    assert!(
        why.contains("hold x: B could not be ended"),
        "the reason stands on the card: {why}"
    );
    assert!(
        driver.core().errors.is_empty(),
        "a failed hold records no error of its own (FIX-10 B)"
    );
}

/// Python: tests/test_router.py::CardHoldReview::test_a_reserve_whose_drain_fails_at_once_answers_409_with_the_reason
/// adapted: FIX-10 A - a drain that raises within the answer window fails the hold
/// and the POST answers 409 with the reason, not 200 `ok`; the card is not reserved
/// and the model that could not be ended keeps it. At Core level "within the
/// window" is the ending's own `OpDone`, which the test answers at once.
#[test]
fn a_reserve_whose_drain_fails_at_once_answers_409_with_the_reason() {
    let mut driver = driver_co();
    let (b, b_replica) = resident(driver.core_mut(), "B", cards(&[1]));
    common::reserve(&mut driver, &[1], "x", None);
    let op = ended_with(&driver, b_replica, OpKind::Unload);
    driver.complete_op(
        op,
        Err(Outcome::EngineStuck {
            message: "still releasing".to_string(),
        }),
    );
    let answers = reserved(driver.effects());
    assert!(
        answers
            .iter()
            .any(|(_, answer)| matches!(answer, ReserveAnswer::Failed(reason) if reason.contains("still releasing"))),
        "409 with the reason, not 200 ok: {answers:?}"
    );
    assert_eq!(reserved_by(&driver, 1), None, "the card is not reserved");
    assert!(driver.core().holds.is_empty(), "and the hold is gone");
    assert!(driver.core().residents.contains(&b), "it keeps the card");
    let why = last_error(&mut driver, 1).expect("the card says why");
    assert!(why.contains("hold x: B could not be ended"), "{why}");
}

/// Python: tests/test_router.py::CardHoldReview::test_a_hold_is_released_when_an_old_it_should_end_has_no_unload
/// adapted: finding 2 of the review - a model the router cannot end keeps its card:
/// the hold is released with its reason and never loads beside the running engine.
/// The Python's B is loading while the reserve books and lands after it; at Core
/// level the same shape is a running turn holding the drain back (R2.3), which is
/// the window in which the engine becomes un-endable.
#[test]
fn a_hold_is_released_when_an_old_it_should_end_has_no_unload() {
    let mut driver = driver_co();
    let (b, b_replica) = resident(driver.core_mut(), "B", cards(&[1]));
    let run = running(&mut driver, b);
    common::reserve(&mut driver, &[1], "x", None);
    let booked = hold_on_card(&driver, 1);
    let effects = driver.advance(WINDOW);
    assert_eq!(
        reserved(&effects),
        vec![(booked, ReserveAnswer::Pending)],
        "the booking check sees an endable model: it books"
    );
    // From now on the router cannot end B (the Python's `NoUnload`).
    unendable(&mut driver, b_replica);
    end_turn(&mut driver, run);
    assert!(
        !driver.core().holds.contains_key(&booked),
        "the hold is released over it"
    );
    assert!(
        driver.core().residents.contains(&b),
        "B stays resident: its engine was never ended"
    );
    assert!(
        drain_op(&driver, b_replica, OpKind::Unload).is_none(),
        "the guard runs before the ending is opened"
    );
    assert_eq!(reserved_by(&driver, 1), None, "and the card is not reserved");
    let why = last_error(&mut driver, 1).expect("the card says why");
    assert!(why.contains("hold x: B cannot be ended (no unload)"), "{why}");
}

/// Python: tests/test_router.py::CardHoldReview::test_a_reserve_whose_swap_meets_a_no_unload_model_answers_409
/// adapted: FIX-10 A's other half - the hold's swap meets a model with no unload
/// and `_swap`'s early return fails it at once, inside the answer window: the POST
/// answers 409 with the reason, not 200 `ok`.
#[test]
fn a_reserve_whose_swap_meets_a_no_unload_model_answers_409() {
    let mut driver = driver_co();
    let (b, b_replica) = resident(driver.core_mut(), "B", cards(&[1]));
    let run = running(&mut driver, b);
    common::reserve(&mut driver, &[1], "x", None);
    unendable(&mut driver, b_replica);
    end_turn(&mut driver, run);
    let answers = reserved(driver.effects());
    assert!(
        answers
            .iter()
            .any(|(_, answer)| matches!(answer, ReserveAnswer::Failed(reason) if reason.contains("cannot be ended (no unload)"))),
        "409 with the reason: {answers:?}"
    );
    assert_eq!(reserved_by(&driver, 1), None);
    assert!(driver.core().residents.contains(&b), "B stays resident");
    let why = last_error(&mut driver, 1).expect("the card says why");
    assert!(why.contains("hold x: B cannot be ended (no unload)"), "{why}");
    assert!(
        driver.core().errors.is_empty(),
        "a hold's failure lives in `card_errors`, not in `errors` (FIX-10 B)"
    );
}

/// Python: tests/test_router.py::CardHoldReview::test_a_failing_hold_ends_no_parked_copy
/// adapted: FIX-10 C - a hold that will fail over an old it cannot end ends no
/// parked copy: the no-unload check runs before `_end_parked_on`, so the parked
/// copy on the card is still in the cache when the hold fails.
#[test]
fn a_failing_hold_ends_no_parked_copy() {
    let mut driver = driver_cache();
    let (_d, d_replica, _placements) = parked_model(&mut driver, "D", 1, HELD, &[0]);
    let (b, b_replica) = resident(driver.core_mut(), "B", cards(&[1]));
    let run = running(&mut driver, b);
    assert!(driver.core().cache.contains(&d_replica), "D is parked on the card");
    common::reserve(&mut driver, &[1], "x", None);
    let booked = hold_on_card(&driver, 1);
    let effects = driver.advance(WINDOW);
    assert_eq!(
        reserved(&effects),
        vec![(booked, ReserveAnswer::Pending)],
        "B's running turn holds the reserve back"
    );
    unendable(&mut driver, b_replica);
    end_turn(&mut driver, run);
    assert!(!driver.core().holds.contains_key(&booked), "the hold failed over B");
    assert!(
        driver.core().cache.contains(&d_replica),
        "the parked copy is still in the cache"
    );
    assert!(
        !all_started(&driver)
            .iter()
            .any(|(replica, kind)| *replica == d_replica && *kind == OpKind::Evict),
        "it was never ended for the hold: {:?}",
        all_started(&driver)
    );
    assert_eq!(reserved_by(&driver, 1), None);
    let why = last_error(&mut driver, 1).expect("the card says why");
    assert!(why.contains("hold x: B cannot be ended (no unload)"), "{why}");
}

/// Python: tests/test_router.py::CardHoldReview::test_a_pool_replica_that_cannot_be_ended_after_the_reserve_fails_the_hold
/// adapted: B2 / R5 - the reserve's precheck passed, but by the time the hold's
/// drain runs the card-1 replica cannot be ended. `_cannot_end` reads every
/// replica of a pool and not only the primary's engine, so the hold fails over it
/// instead of loading resident over an engine it did not end.
#[test]
fn a_pool_replica_that_cannot_be_ended_after_the_reserve_fails_the_hold() {
    let mut driver = driver_co();
    let (e, replicas) = pool(&mut driver, "E", &[0, 1]);
    let card_one = replicas[1];
    let run = running(&mut driver, e);
    common::reserve(&mut driver, &[1], "x", None);
    let booked = hold_on_card(&driver, 1);
    let effects = driver.advance(WINDOW);
    assert_eq!(
        reserved(&effects),
        vec![(booked, ReserveAnswer::Pending)],
        "the precheck sees no un-endable replica"
    );
    // From now on the router cannot end the replica on card 1.
    unendable(&mut driver, card_one);
    end_turn(&mut driver, run);
    assert!(
        !driver.core().holds.contains_key(&booked),
        "the hold failed over the replica"
    );
    assert!(driver.core().residents.contains(&e), "E was not drained for the hold");
    assert_eq!(reserved_by(&driver, 1), None, "card 1 is not reserved");
    let why = last_error(&mut driver, 1).expect("the card says why");
    assert!(why.contains("E cannot be ended"), "{why}");
}

/// Python: tests/test_router.py::CardHoldReview::test_a_reserve_behind_a_turn_that_will_not_end_fails_the_hold
/// adapted: R7b - the drain's wait is bounded, so a request that never comes back
/// fails the hold instead of holding it for the life of the server, the worker
/// lives on and another model is still served. The Python patches `DRAIN_FIFO_S`
/// to 0.3 s and reads the reason off the POST; at Core level the bound is the op's
/// own deadline (`bounds.rs` keeps `DRAIN_FIFO_S` on the engine's side - "Values
/// that belong to an engine"), and what runs out is reported by the actor's sweep
/// as a failed `OpDone` carrying `EngineStuck`. This test reads the bound off the
/// op and then delivers that report; a clock jump of `OP_DEADLINE` would run the
/// queue's own 30-minute deadline (`design.md` §8, M6) first, and that one answers
/// a request whose client gave up - which a hold's preload turn has none of.
#[test]
fn a_reserve_behind_a_turn_that_will_not_end_fails_the_hold() {
    let mut driver = driver_co();
    let (d, d_replica) = resident(driver.core_mut(), "D", cards(&[0]));
    let run = running(&mut driver, d);
    common::reserve(&mut driver, &[0], "x", None);
    let booked = hold_on_card(&driver, 0);
    let effects = driver.advance(WINDOW);
    assert_eq!(
        reserved(&effects),
        vec![(booked, ReserveAnswer::Pending)],
        "the turn that never ends holds the drain back"
    );
    assert!(driver.core().residents.contains(&d), "D was never ended for it");
    end_turn(&mut driver, run);
    let op = ended_with(&driver, d_replica, OpKind::Unload);
    // The bound, read off the books: the ending the drain opened carries a
    // deadline and the core's next deadline arms at it, so the actor is promised
    // the Tick that sweeps it.
    let deadline = driver.core().ops.get(&op).expect("the op").deadline;
    assert_eq!(deadline, driver.now() + OP_DEADLINE, "the drain is bounded");
    // The ending never answers, so the actor reports the bound as a failure.
    driver.complete_op(
        op,
        Err(Outcome::EngineStuck {
            message: "the engine did not answer before its operation ran out its deadline".to_string(),
        }),
    );
    assert!(
        !driver.core().holds.contains_key(&booked),
        "the hold failed, it is not waiting"
    );
    assert!(!driver.core().stopping, "the worker lives on");
    let why = last_error(&mut driver, 0).expect("the card says why");
    assert!(why.contains("D could not be ended"), "{why}");
    assert!(
        driver.core().residents.contains(&d),
        "D was never ended: its turn never came back"
    );
    assert_eq!(reserved_by(&driver, 0), None, "card 0 is the router's again");
    // Another model is still served: the Python's `self.chat("B")[0] == 200`, which
    // at Core level is the grant - B shares no card with D, so its request goes at
    // once (T4).
    let (b, _b_replica) = resident(driver.core_mut(), "B", cards(&[1]));
    let turn = driver.join(b);
    assert!(
        matches!(
            driver.core().turns.get(&turn).map(|entry| &entry.state),
            Some(TurnState::Running { .. })
        ),
        "another model is served"
    );
}

// ------------------------------------------- parked copies on the held cards (R3.6) ----

/// Python: tests/test_router.py::CardHoldReview::test_a_reserve_ends_only_the_parked_pool_replica_on_its_card
/// adapted: F7 - a parked replica on the reserved card is ended alone and the
/// pool's other replica keeps its parked copy. R3.6's `_end_parked_on` runs as the
/// drain's step 1 (rule R2.3: "pre-existing parked copies on the cards are ended
/// at step 1"), judged on each copy's OWN cards.
#[test]
fn a_reserve_ends_only_the_parked_pool_replica_on_its_card() {
    let mut driver = driver_cache();
    let (_e, replicas) = parked_pool(&mut driver, "E", &[0, 1]);
    let (on_zero, on_one) = (replicas[0], replicas[1]);
    assert_eq!(driver.core().cache.entries.len(), 2, "both replicas are parked");
    let effects = common::reserve(&mut driver, &[0], "x", None);
    let booked = hold_on_card(&driver, 0);
    assert_eq!(
        reserved(&effects),
        vec![(booked, ReserveAnswer::Ok)],
        "the Python's 200 ok: nothing stood on the card but the parked copy"
    );
    let evicted = started_ops(&effects);
    assert_eq!(
        evicted,
        vec![(on_zero, OpKind::Evict)],
        "the replica on the reserved card is ended ... the one on card 1 keeps its parked copy"
    );
    assert!(!driver.core().cache.contains(&on_zero), "it left the cache");
    assert!(driver.core().cache.contains(&on_one), "and the other did not");
    assert!(
        logs(&effects).contains("unparked E: the cards are held"),
        "{}",
        logs(&effects)
    );
}

/// Python: tests/test_router.py::CardHoldReview::test_a_reserve_over_one_card_leaves_the_pools_other_replica_parked
/// adapted: F8-4 - a pool's primary is a parked copy like any other: reserving
/// card 1 ends the copy on card 1 alone, though a pool's `_cards` reads every
/// replica's cards.
#[test]
fn a_reserve_over_one_card_leaves_the_pools_other_replica_parked() {
    let mut driver = driver_cache();
    let (_e, replicas) = parked_pool(&mut driver, "E", &[0, 1]);
    let (on_zero, on_one) = (replicas[0], replicas[1]);
    let effects = common::reserve(&mut driver, &[1], "x", None);
    let booked = hold_on_card(&driver, 1);
    assert_eq!(reserved(&effects), vec![(booked, ReserveAnswer::Ok)]);
    assert_eq!(
        started_ops(&effects),
        vec![(on_one, OpKind::Evict)],
        "the replica on the reserved card is ended ... the one on card 0 keeps its parked copy"
    );
    assert!(driver.core().cache.contains(&on_zero), "it is still parked");
    assert!(!driver.core().cache.contains(&on_one), "and the other left");
}

/// Python: tests/test_router.py::CardReserve::test_a_reserve_whose_card_was_given_back_while_it_waited_answers_released
/// adapted: R9 B - the answer was made from the holds' states alone, so a reserve
/// whose card an operator gave back while it waited answered 200 `ok` with the
/// same response's card view showing that card free. The hold lands here (the
/// drain ended B once the running turn ended), and R2.5's resident half reads the
/// cards the holder's resident holds stand for: card 0 is not among them, so the
/// answer is 409 `released` naming it.
#[test]
fn a_reserve_whose_card_was_given_back_while_it_waited_answers_released() {
    let mut driver = driver_co();
    let (b, b_replica) = resident(driver.core_mut(), "B", cards(&[1]));
    let run = running(&mut driver, b);
    common::reserve(&mut driver, &[0, 1], "x", None);
    let booked = hold_on_card(&driver, 1);
    // Booked on [0, 1] and waiting on that turn: the POST is still waiting when
    // the operator gives card 0 back, which is the whole of R9 B (the Python's
    // `_await_hold` polls through the release, so no clock jump may run its window
    // out first).
    assert!(!driver.core().pending.is_empty(), "the POST waits on the hold (R2.5)");
    assert_eq!(reserved_by(&driver, 0).as_deref(), Some("x"));
    let effects = release(&mut driver, &[0], None);
    assert_eq!(reserved(&effects), vec![], "the release answers its own cards");
    assert_eq!(reserved_by(&driver, 0), None);
    assert_eq!(reserved_by(&driver, 1).as_deref(), Some("x"));
    end_turn(&mut driver, run);
    let op = ended_with(&driver, b_replica, OpKind::Unload);
    driver.complete_op(op, Ok(OpResult::Done));
    let answers = reserved(driver.effects());
    assert!(
        answers.contains(&(
            booked,
            ReserveAnswer::Released("a requested card was released".to_string())
        )),
        "not a success: card 0 is the router's again: {answers:?}"
    );
    assert!(driver.core().holds.is_empty(), "the hold that answered 409 is gone");
    assert_eq!(reserved_by(&driver, 1), None);
}

// --------------------------------------------------- the R3.7 seam (I5, R3.7) ----

/// Python: adapted: R3.7's Rust shape - "the worker step emits X `Evict` then
/// re-runs placement on E `EvictDone`" - and the seam 9c and 9d reported. A model
/// whose parked copy stands on a card the router may not use is placed again by
/// `_pick` (R3.7: "it never wakes on a held card"), so its pick names a placement
/// nothing of it stands on while the copy is still parked; the drain's step 1 (or
/// `place()`'s `_end_held_parked`) ends that copy, and once the Evict answers the
/// model is Cold with a pick and no work of its own - the invariant
/// `ChoiceWithoutWork` (I5). The Evict's hand-back ends the pick with the copy
/// that stood on it (R1.9: the next pick chooses again), and the model is placed
/// again by the `_pick` of its next turn.
///
/// The state is stood up by hand because the worker step that re-places a held
/// parked copy is T13 step 5b, task 11a's: `_end_held_parked` has its second call
/// site there, and until then the re-place is what the test writes down.
#[test]
fn an_ended_parked_copy_ends_the_pick_that_stood_on_it() {
    let mut driver = driver_cache();
    let (d, d_replica, [_held, free]) = parked_model(&mut driver, "D", 0, HELD, &[1, 2]);
    // R3.7's re-place: D is placed off the held card, its copy still parked on it.
    driver.core_mut().choice.insert(d, free);
    driver.core_mut().models.get_mut(&d).expect("the model").active = Some(free);
    common::reserve(&mut driver, &[0], "x", None);
    let op = ended_with(&driver, d_replica, OpKind::Evict);
    assert_eq!(
        driver.core().choice.get(&d),
        Some(&free),
        "the pick stands while the ending runs"
    );
    // Before the fix this is where the invariant checker panics:
    // `ChoiceWithoutWork { model: D }`.
    driver.complete_op(op, Ok(OpResult::Done));
    assert_eq!(
        driver.core().choice.get(&d),
        None,
        "the pick ended with the copy that stood on it (R1.9)"
    );
    assert!(
        matches!(
            driver.core().replicas.get(&d_replica).map(|entry| &entry.state),
            Some(ReplicaState::Cold)
        ),
        "the copy is gone"
    );
    assert!(!driver.core().cache.contains(&d_replica), "and out of the books");
    driver.assert_invariants();
}

// --------------------------------------------- the dead resident the drain ends ----

/// The fuzz found this (seed 373, shrunk): a resident whose engine exited still
/// stands on its card when a hold books over it. `Event::ProcessExited` moves the
/// replica to `Cold`, but the model stays in `residents` (and `current`) - a dead
/// resident - and the hold's drain lands over it, tripping the invariant
/// `ResidentOnHeldCard` (I4). The reserve ends the dead resident at once: it
/// leaves `residents`, its placement ends, and the hold lands (the answer ok).
///
/// Rule R2.4 / I4: a hold's cards are the holder's, and a resident with no engine
/// running on them is ended for the hold - an engine that is already dead ends at
/// once, with no kill and no unload. Python: `serve/router.py` L985-992 (the
/// reserve's `wanted`), and the drain that ends each old - a dead old needs no
/// ending op.
#[test]
fn a_reserve_ends_a_resident_whose_engine_is_gone() {
    let mut driver = driver_co();
    let (a, replica) = resident(driver.core_mut(), "A", cards(&[1]));
    // The engine exits: the replica goes Cold, but the model stays a resident.
    let (pid, generation) = match driver.core().replicas.get(&replica).map(|entry| &entry.state) {
        Some(ReplicaState::Resident { pid, generation, .. }) => (pid.expect("the fixture's engine"), *generation),
        other => panic!("the fixture left the engine {other:?}"),
    };
    driver.step(Event::ProcessExited { pid, generation });
    assert!(
        matches!(
            driver.core().replicas.get(&replica).map(|entry| &entry.state),
            Some(ReplicaState::Cold)
        ),
        "the engine is gone"
    );
    assert!(
        driver.core().residents.contains(&a),
        "before the reserve the dead resident still stands (the bug)"
    );
    // A reserve of the card the dead resident stands on: the hold books and its
    // drain ends the dead resident at once, so the hold lands and answers ok.
    let effects = common::reserve(&mut driver, &[1], "h", None);
    let hold = hold_on_card(&driver, 1);
    assert_eq!(
        reserved(&effects),
        vec![(hold, ReserveAnswer::Ok)],
        "the dead resident is ended for the hold, so it lands at once"
    );
    assert!(
        !driver.core().residents.contains(&a),
        "the dead resident left `residents` for the hold"
    );
    driver.assert_invariants();
}
