//! The task 15b parity sweep of the `test_router.py` rows in
//! `docs/parity/router.csv` that are not HTTP: the reserve and drain shapes of
//! `CardReserve` and `CardHoldReview`, the two `CoResidentRoutes` controls, the
//! start-up floor, and `test_sleep_control.py`'s failed restore.
//!
//! The driving style is the one `holds_drain.rs` and `sleep_control.rs`
//! established: a reserve is an `Event::Reserve` with its answer on the
//! `Reply::Reserved` (200 `ok` is `ReserveAnswer::Ok`, 202 `pending` is
//! `Pending`), the worker's drain is the pass `dispatch` runs at the end of the
//! event, an ending is an `Effect::StartOp` the test answers with
//! `Driver::complete_op`, and a 503 refusal is the `Reply::Failed` a join
//! answers - the HTTP shapes belong to the server.
//!
//! ## Deferred, with the reason
//!
//! - `Setting::test_a_setting_that_cannot_work_stops_the_start` and
//!   `::test_unset_is_off_and_prints_nothing`: `check_model_cache` and
//!   `model_cache_plan` are the binary's start-up check of the model-cache
//!   setting, reading `suspend.available` and `/proc/meminfo` - machine reads
//!   the start-up wiring owns, not the core (phase 2).
//! - `Swap::test_a_reserve_applies_to_the_models_loaded_later`: the VRAM
//!   reserve is applied by an engine call at every start; the `Backend` trait
//!   has no `vram` session yet (phase 2).
//! - `Swap::test_a_sidecar_runs_only_with_its_model`: the vision sidecar is the
//!   engine's encoder process, owned by the adapter (phase 2).
//! - `SleepControl::test_sidecar_is_released_and_failure_stays_latched`: the
//!   sidecar unload is the engine's encoder call, owned by the adapter
//!   (phase 2).

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unnecessary_wraps,
    clippy::unwrap_used
)]

use flowtilla_hw::hardware::PidIdentity;
use flowtilla_router::core::state::{Config, Core, Model, Replica};
use flowtilla_router::core::types::{
    Card, Effect, Event, HoldState, ModelId, Need, OpId, OpKind, OpResult, Outcome, ReplicaId, ReplicaState, Reply,
    ReserveAnswer, SleepControl, SleepResult, TurnId, TurnState,
};
use flowtilla_router::driver::Driver;
use flowtilla_router::holds::hold_to;

mod common;

use common::{
    cards, cards_view, driver_cache, driver_co, end_turn, hold_on_card, parked_model, release, reserved, reserved_by,
    resident, started_ops, WINDOW,
};

/// The held RAM a parked fixture copy claims, as `holds_drain` figures it.
const HELD: u64 = 3000;

// ------------------------------------------------------------ the fixtures ----

/// A registered model with one cold engine on `card` and no placements (the
/// Python's plain `gpu: N` model).
fn plain(driver: &mut Driver, name: &str, card: Card) -> (ModelId, ReplicaId) {
    let model = driver.core().next_model();
    let replica = driver.core().next_replica();
    driver
        .core_mut()
        .models
        .insert(model, Model::new(name.to_string(), vec![replica], Vec::new()));
    driver.core_mut().replicas.insert(
        replica,
        Replica {
            model,
            state: ReplicaState::Cold,
            ram_need: Need::Unmeasured,
            size_bytes: None,
            cards: cards(&[card]),
        },
    );
    (model, replica)
}

/// A pool of one engine per card, every replica resident on its own card (the
/// Python's `CardReserve` model E).
fn pool(driver: &mut Driver, name: &str, held: &[Card]) -> (ModelId, Vec<ReplicaId>) {
    let model = driver.core().next_model();
    let mut replicas = Vec::new();
    for card in held {
        let replica = driver.core().next_replica();
        let generation = driver.core().next_generation();
        driver.core_mut().replicas.insert(
            replica,
            Replica {
                model,
                state: ReplicaState::Resident {
                    placement: None,
                    generation,
                    pid: Some(u32::try_from(replica.0).expect("a small pid").saturating_add(2000)),
                    draining: None,
                    drain_deadline: None,
                },
                ram_need: Need::Unmeasured,
                size_bytes: None,
                cards: cards(&[*card]),
            },
        );
        replicas.push(replica);
    }
    let mut entry = Model::new(name.to_string(), replicas.clone(), Vec::new());
    entry.pool = held.len() > 1;
    driver.core_mut().models.insert(model, entry);
    driver.core_mut().residents.push(model);
    driver.core_mut().current = Some(model);
    (model, replicas)
}

/// The standing operation of `kind` on `replica`, the drain's ending or the
/// load: the test fails where none stands.
fn op_on(driver: &Driver, replica: ReplicaId, kind: OpKind) -> OpId {
    driver
        .core()
        .ops
        .iter()
        .find(|(_, record)| record.target == replica && record.kind == kind)
        .map(|(id, _)| *id)
        .expect("the operation is standing")
}

/// The standing operation of `kind` on `replica`, where one may stand.
fn drain_op_opt(driver: &Driver, replica: ReplicaId, kind: OpKind) -> Option<OpId> {
    driver
        .core()
        .ops
        .iter()
        .find(|(_, record)| record.target == replica && record.kind == kind)
        .map(|(id, _)| *id)
}

/// The failed turns among the effects, as (turn, error).
fn failed(effects: &[Effect]) -> Vec<(TurnId, Outcome)> {
    effects
        .iter()
        .filter_map(|effect| {
            let Effect::Reply(Reply::Failed { turn, error }) = effect else {
                return None;
            };
            Some((*turn, error.clone()))
        })
        .collect()
}

/// A pid liveness reading (R2.2 step 6): the actor's `PidProbe` answer.
fn liveness(driver: &mut Driver, pid: u32, start_time_ticks: u64, alive: bool) -> Vec<Effect> {
    driver.step(Event::PidLiveness {
        identity: PidIdentity { pid, start_time_ticks },
        alive,
    })
}

/// The running turn on the core, the test's `wait_until(generating)`.
fn running_turn(driver: &Driver) -> TurnId {
    driver
        .core()
        .turns
        .iter()
        .find(|(_, entry)| matches!(entry.state, TurnState::Running { .. }))
        .map(|(id, _)| *id)
        .expect("a turn runs")
}

// -------------------------------------------------- the refused-on-held-card ----

/// Python: tests/test_router.py::CardReserve::test_a_model_pinned_to_a_reserved_card_is_refused_at_once
/// adapted: the chat is a `Join` and its 503 a `Reply::Failed`: a model pinned
/// to a reserved card is refused at once, the message naming the card and the
/// holder.
#[test]
fn a_model_pinned_to_a_reserved_card_is_refused_at_once() {
    let mut driver = driver_co();
    let (d, _replica, _placements) = common::placed(&mut driver, "D", &[&[1]]);
    common::reserve(&mut driver, &[1], "seedvr2", None);
    assert_eq!(reserved_by(&driver, 1).as_deref(), Some("seedvr2"));
    let mark = driver.mark();
    let turn = driver.join(d);
    let refused = failed(driver.effects_since(mark));
    assert_eq!(refused.len(), 1, "the join is refused at once");
    let message = refused[0].1.to_string();
    assert!(message.contains("card 1"), "{message}");
    assert!(message.contains("seedvr2"), "{message}");
    assert!(
        matches!(
            driver.core().turns.get(&turn).map(|entry| &entry.state),
            Some(TurnState::Failed)
        ),
        "the turn is refused"
    );
}

/// Python: tests/test_router.py::CardReserve::test_a_plain_model_on_a_reserved_card_is_refused_at_once
/// adapted: the reserve drained the plain resident (the Python's `("end",
/// "A")` is the `Unload` op) and the model that lived on that card cannot load
/// on it again: its next request is the 503 naming the card and the holder.
#[test]
fn a_plain_model_on_a_reserved_card_is_refused_at_once() {
    let mut driver = driver_co();
    let (a, a_replica) = resident(&mut driver, "A", cards(&[0]));
    common::reserve(&mut driver, &[0], "seedvr2", None);
    let end = op_on(&driver, a_replica, OpKind::Unload);
    driver.complete_op(end, Ok(OpResult::Done));
    assert!(!driver.core().residents.contains(&a), "the reserve drained it");
    let mark = driver.mark();
    driver.join(a);
    let refused = failed(driver.effects_since(mark));
    assert_eq!(refused.len(), 1, "it cannot load on the card again");
    let message = refused[0].1.to_string();
    assert!(message.contains("card 0"), "{message}");
    assert!(message.contains("seedvr2"), "{message}");
}

/// Python: tests/test_router.py::CardReserve::test_a_pool_on_a_reserved_card_is_refused_at_once
/// adapted: a pool loads all its cards or none: with card 1 held, the pool is
/// drained for the hold and its next request is refused, naming the held card
/// and the holder.
#[test]
fn a_pool_on_a_reserved_card_is_refused_at_once() {
    let mut driver = driver_co();
    let (e, _replicas) = pool(&mut driver, "E", &[0, 1]);
    common::reserve(&mut driver, &[1], "seedvr2", None);
    loop {
        let next = driver
            .core()
            .ops
            .iter()
            .find(|(_, record)| record.kind == OpKind::Unload)
            .map(|(id, _)| *id);
        let Some(op) = next else { break };
        driver.complete_op(op, Ok(OpResult::Done));
    }
    assert!(!driver.core().residents.contains(&e), "the pool is off the cards");
    let mark = driver.mark();
    driver.join(e);
    let refused = failed(driver.effects_since(mark));
    assert_eq!(refused.len(), 1, "the pool is refused at once");
    let message = refused[0].1.to_string();
    assert!(message.contains("card 1"), "{message}");
    assert!(message.contains("seedvr2"), "{message}");
}

// --------------------------------------------------------- the avoided card ----

/// Python: tests/test_router.py::CardReserve::test_an_any_model_goes_to_the_card_that_is_left
/// adapted: the "any" model takes the card that is left: with card 1 held its
/// load lands on the placement of card 0.
#[test]
fn an_any_model_goes_to_the_card_that_is_left() {
    let mut driver = driver_co();
    let (c, _replica, placements) = common::placed(&mut driver, "C", &[&[0], &[1]]);
    common::reserve(&mut driver, &[1], "seedvr2", None);
    driver.join(c);
    let load = driver
        .core()
        .ops
        .iter()
        .find(|(_, record)| record.kind == OpKind::Load)
        .map(|(id, _)| *id)
        .expect("the model loads on the card that is left");
    driver.complete_op(load, Ok(OpResult::Loaded { measured_mib: None }));
    assert_eq!(
        driver.core().models.get(&c).expect("the model").active,
        Some(placements[0]),
        "active is the placement on the card that is left"
    );
}

/// Python: tests/test_router.py::CardReserve::test_a_failed_load_lets_the_next_choice_avoid_a_reserved_card
/// adapted: the failed load leaves the model cold and its pick gone; the card
/// is then reserved, and the next choice avoids it: the pick names the
/// placement of the card that is left.
#[test]
fn a_failed_load_lets_the_next_choice_avoid_a_reserved_card() {
    let mut driver = driver_co();
    let (c, _replica, placements) = common::placed(&mut driver, "C", &[&[0], &[1]]);
    driver.join(c);
    let load = driver
        .core()
        .ops
        .iter()
        .find(|(_, record)| record.kind == OpKind::Load)
        .map(|(id, _)| *id)
        .expect("the first load starts");
    driver.complete_op(
        load,
        Err(Outcome::EngineDied {
            message: "boom".to_string(),
        }),
    );
    common::reserve(&mut driver, &[0], "seedvr2", None);
    assert_eq!(reserved_by(&driver, 0).as_deref(), Some("seedvr2"));
    driver.join(c);
    assert_eq!(
        driver.core().choice.get(&c),
        Some(&placements[1]),
        "card 0 is reserved: it picks again, on the card that is left"
    );
    driver.assert_invariants();
}

// ------------------------------------------------- reserves against a load ----

/// Python: tests/test_router.py::CardReserve::test_a_reserve_during_a_load_is_pending_until_the_model_is_off_the_card
/// adapted: the loading model is on its card as far as the reserve cares: 202
/// `pending`; when the load answers the turn runs, and once it ends the drain
/// takes the model off the card - the Python's `wait_until` and `("end",
/// "B")` - leaving the card's row without residents.
#[test]
fn a_reserve_during_a_load_is_pending_until_the_model_is_off_the_card() {
    let mut driver = driver_co();
    let (b, b_replica) = plain(&mut driver, "B", 1);
    driver.join(b);
    let load = op_on(&driver, b_replica, OpKind::Load);
    common::reserve(&mut driver, &[1], "seedvr2", None);
    let booked = hold_on_card(&driver, 1);
    let effects = driver.advance(WINDOW);
    assert_eq!(
        reserved(&effects),
        vec![(booked, ReserveAnswer::Pending)],
        "B lands on card 1: the card is not clear"
    );
    driver.complete_op(load, Ok(OpResult::Loaded { measured_mib: None }));
    let run = running_turn(&driver);
    end_turn(&mut driver, run);
    let end = op_on(&driver, b_replica, OpKind::Unload);
    driver.complete_op(end, Ok(OpResult::Done));
    assert!(!driver.core().residents.contains(&b), "the model is off the card");
    let row = cards_view(&mut driver)
        .into_iter()
        .find(|entry| entry.card == 1)
        .expect("the card row");
    assert!(row.residents.is_empty(), "the card has no residents: {row:?}");
    assert_eq!(reserved_by(&driver, 1).as_deref(), Some("seedvr2"));
}

/// Python: tests/test_router.py::CardReserve::test_reserve_during_a_load_is_pending_until_the_holder_takes_the_card
/// adapted: the "any" model picks the card being reserved because the other
/// one stands under a resident; the reserve is 202 `pending` while the model
/// is on the card, and the holder takes the card once the model is off it -
/// the Python's `wait_until` and `("end", "C on 1")` - while the model on
/// card 0 is left alone.
#[test]
fn a_reserve_during_a_load_is_pending_until_the_holder_takes_the_card() {
    let mut driver = driver_co();
    let (a, _a_replica) = resident(&mut driver, "A", cards(&[0]));
    let (c, c_replica, placements) = common::placed(&mut driver, "C", &[&[0], &[1]]);
    driver.join(c);
    assert_eq!(
        driver.core().choice.get(&c),
        Some(&placements[1]),
        "C is placed on the card being reserved"
    );
    let load = op_on(&driver, c_replica, OpKind::Load);
    common::reserve(&mut driver, &[1], "x", None);
    let booked = hold_on_card(&driver, 1);
    let effects = driver.advance(WINDOW);
    assert_eq!(
        reserved(&effects),
        vec![(booked, ReserveAnswer::Pending)],
        "the card is not clear until C is off it"
    );
    driver.complete_op(load, Ok(OpResult::Loaded { measured_mib: None }));
    let run = running_turn(&driver);
    end_turn(&mut driver, run);
    let end = op_on(&driver, c_replica, OpKind::Unload);
    driver.complete_op(end, Ok(OpResult::Done));
    assert!(!driver.core().residents.contains(&c), "the holder took the card");
    assert_eq!(reserved_by(&driver, 1).as_deref(), Some("x"));
    assert!(driver.core().residents.contains(&a), "A keeps card 0");
    let hold = driver.core().holds.get(&booked).expect("the hold");
    assert_eq!(hold.cards.iter().copied().collect::<Vec<_>>(), vec![1]);
    assert_eq!(hold.state, HoldState::Resident, "the hold stands for card 1");
}

// ----------------------------------------------------- overlapping reserves ----

/// Python: tests/test_router.py::CardReserve::test_overlapping_reserves_each_keep_their_cards
/// adapted: the newest tree that carries the reserves (`basalt-card-choice`,
/// `serve/router.py` L999: "all or nothing, and a 409 books nothing") replaced
/// the `basalt-slots-live` split of two overlapping reserves - a covering hold
/// of another holder now refuses the second reserve with 409 `held` naming
/// that holder, and books nothing. The first reserve keeps its card alone:
/// the drain takes card 0 once A's turn ends, and B on card 1 is left alone.
#[test]
fn overlapping_reserves_each_keep_their_cards() {
    let mut driver = driver_co();
    let (a, a_replica) = resident(&mut driver, "A", cards(&[0]));
    let (b, b_replica) = resident(&mut driver, "B", cards(&[1]));
    let run = driver.join(a);
    common::reserve(&mut driver, &[0], "x", None);
    let effects = driver.advance(WINDOW);
    assert_eq!(
        reserved(&effects),
        vec![(hold_on_card(&driver, 0), ReserveAnswer::Pending)],
        "A's turn runs: x's hold cannot drain yet"
    );
    let refused = common::reserve(&mut driver, &[0, 1], "y", None);
    assert_eq!(
        reserved(&refused),
        vec![(
            flowtilla_router::core::types::HoldId(0),
            ReserveAnswer::Held("x".to_string())
        )],
        "a card of the reserve is another holder's: 409 held, naming them"
    );
    assert_eq!(driver.core().holds.len(), 1, "the refused reserve books nothing");
    assert_eq!(reserved_by(&driver, 1), None, "card 1 stayed the router's");
    end_turn(&mut driver, run);
    let end_a = op_on(&driver, a_replica, OpKind::Unload);
    driver.complete_op(end_a, Ok(OpResult::Done));
    assert!(!driver.core().residents.contains(&a), "A gave the card up");
    assert_eq!(reserved_by(&driver, 0).as_deref(), Some("x"));
    assert_eq!(reserved_by(&driver, 1), None, "y never stood for it");
    assert!(
        driver.core().residents.contains(&b) || driver.core().cache.contains(&b_replica),
        "B was never drained for the refused reserve"
    );
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CardReserve::test_release_wakes_queued_turns_at_once
/// adapted: the model queued behind the hold's preload turn is granted the
/// moment the cards are released, while the other model's turn still runs.
#[test]
fn release_wakes_queued_turns_at_once() {
    let mut driver = driver_co();
    let (a, _a_replica) = resident(&mut driver, "A", cards(&[0]));
    let (b, _b_replica) = resident(&mut driver, "B", cards(&[1]));
    let b_turn = driver.join(b);
    common::reserve(&mut driver, &[0, 1], "x", None);
    let _ = driver.advance(WINDOW);
    let a_turn = driver.join(a);
    assert!(
        matches!(
            driver.core().turns.get(&a_turn).map(|entry| &entry.state),
            Some(TurnState::Queued { .. })
        ),
        "A's turn waits behind the hold"
    );
    let queue: Vec<TurnId> = driver.core().queue.iter().copied().collect();
    let held_turn = driver
        .core()
        .holds
        .values()
        .map(|hold| hold.turn)
        .next()
        .expect("the hold stands with its turn");
    assert_eq!(queue.len(), 2, "the hold's turn, then A: {queue:?}");
    assert_eq!(queue[0], held_turn, "A's turn waits behind the hold");
    assert_eq!(queue[1], a_turn);
    let effects = release(&mut driver, &[0, 1], None);
    assert!(
        effects.iter().any(|effect| matches!(
            effect,
            Effect::Reply(Reply::Granted { turn, .. }) if *turn == a_turn
        )),
        "the release wakes the queued turn at once"
    );
    assert!(
        matches!(
            driver.core().turns.get(&a_turn).map(|entry| &entry.state),
            Some(TurnState::Running { .. })
        ),
        "answered at once: B's turn still runs"
    );
    assert!(
        matches!(
            driver.core().turns.get(&b_turn).map(|entry| &entry.state),
            Some(TurnState::Running { .. })
        ),
        "B's turn was not interrupted"
    );
}

// ------------------------------------------------------------ parked and held ----

/// Python: tests/test_router.py::CardReserve::test_a_parked_any_model_wakes_on_the_card_that_is_left
/// adapted: the reserve ends the parked copy (the Python's `("evict",
/// "C on 0")` is the `Evict` op) instead of leaving it to be woken on a held
/// card, and the next request places the model on the card that is left: its
/// load names the other placement and no wake ever starts.
#[test]
fn a_parked_any_model_wakes_on_the_card_that_is_left() {
    let mut driver = driver_cache();
    let (c, c_replica, [_held, free]) = parked_model(&mut driver, "C", 0, HELD, &[1]);
    let (a, a_replica) = resident(&mut driver, "A", cards(&[0]));
    let effects = common::reserve(&mut driver, &[0], "seedvr2", None);
    assert!(
        started_ops(&effects).contains(&(c_replica, OpKind::Evict)),
        "the reserve ended its parked copy: {:?}",
        started_ops(&effects)
    );
    let evict = op_on(&driver, c_replica, OpKind::Evict);
    driver.complete_op(evict, Ok(OpResult::Done));
    assert!(!driver.core().cache.contains(&c_replica), "the copy is gone");
    // The cache stands: the drain parks A off the held card (the Python's
    // engine keeps its parked copy, so `close` was never its ending).
    if let Some(park) = drain_op_opt(&driver, a_replica, OpKind::Park) {
        driver.complete_op(park, Ok(OpResult::Parked { held_mib: HELD }));
        // A parked copy may not stand on a held card (R2.3 step 1): the hold's
        // load ends it too, so the card ends clear either way.
        if let Some(end) = drain_op_opt(&driver, a_replica, OpKind::Unload) {
            driver.complete_op(end, Ok(OpResult::Done));
        }
        assert!(!driver.core().residents.contains(&a), "A is off the card");
    }
    driver.join(c);
    let load = driver
        .core()
        .ops
        .iter()
        .find(|(_, record)| record.kind == OpKind::Load)
        .map(|(id, _)| *id)
        .expect("C loads on the card that is left");
    driver.complete_op(load, Ok(OpResult::Loaded { measured_mib: None }));
    assert_eq!(
        driver.core().models.get(&c).expect("the model").active,
        Some(free),
        "on the card that is left, not woken on the reserved one"
    );
    let wakes: Vec<OpKind> = started_ops(driver.effects())
        .into_iter()
        .filter(|(_, kind)| matches!(kind, OpKind::Wake | OpKind::WakeFromSleep))
        .map(|(_, kind)| kind)
        .collect();
    assert!(wakes.is_empty(), "not woken on the reserved card");
}

// ------------------------------------------------------- holds review (R2) ----

/// Python: tests/test_router.py::CardHoldReview::test_a_release_and_a_reap_racing_leave_one_terminal_state
/// adapted: R2's probe at Core level: the pid reading and the release race on
/// one hold - the first terminal move wins and ends the books, the losing
/// move is a no-op returning `false`, not an error, and the hold stands in the
/// state the winner gave it.
#[test]
fn a_release_and_a_reap_racing_leave_one_terminal_state() {
    let mut driver = driver_co();
    common::reserve(&mut driver, &[1], "x", Some(4242));
    let read = liveness(&mut driver, 4242, 7, true);
    assert!(
        !reserved(&read).is_empty(),
        "the liveness reading answers the waiting reserve"
    );
    let booked = hold_on_card(&driver, 1);
    // The holder exits: the reap is terminal and wins the race (the Python's
    // `alive = False` before the release's cv block reaps it first).
    let reaped = liveness(&mut driver, 4242, 7, false);
    assert!(
        !driver.core().holds.contains_key(&booked),
        "the reap is terminal: {reaped:?}"
    );
    assert_eq!(reserved_by(&driver, 1), None, "the card is the router's again");
    // The release that raced it books nothing more, and the losing move on
    // the terminal hold is a no-op, not an error.
    let effects = release(&mut driver, &[1], None);
    let answers = reserved(&effects);
    assert!(
        !answers.iter().any(|(id, _)| *id == booked),
        "the terminal hold answers nothing more: {answers:?}"
    );
    let mut replies: Vec<Effect> = Vec::new();
    let losing = hold_to(driver.core_mut(), booked, HoldState::Released, None, &mut replies);
    assert_eq!(losing, Ok(false), "the losing move: a no-op, no error");
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CardHoldReview::test_start_worker_restarts_a_dead_thread
/// adapted: the drain's worker thread is the actor's task in Flowtilla; the
/// B1 rule - a dead worker is never kept - is at actor level that an ended
/// actor is never reused: every command on the handle of an ended task is
/// refused `Closed` instead of hanging for the life of the server, which the
/// Python's kept-dead-thread bug is exactly the opposite of.
#[tokio::test]
async fn start_worker_restarts_a_dead_thread() {
    use flowtilla_router::actor::{Hooks, Router, RouterError};

    let core = Core::new(Config::default());
    let handle = Router::spawn(core, std::collections::BTreeMap::new(), None, Hooks::logging());
    handle.stop().await.expect("the actor stops on request");
    let turn = handle.ids().next_turn();
    let model = handle.ids().next_model();
    assert!(
        matches!(
            handle.join(turn, model, true, false, None, String::new()),
            Err(RouterError::Closed)
        ),
        "an ended actor is never kept: a command on it is refused, not queued into the dead"
    );
}

// ----------------------------------------------------- the two co-res routes ----

/// Python: tests/test_router.py::CoResidentRoutes::test_sleep_control_is_busy_with_two_residents
/// E1's busy rule: one sleep control walks one model's engines; with two
/// residents on the machine the control is busy and touches nothing.
#[test]
fn sleep_control_is_busy_with_two_residents() {
    let mut driver = driver_co();
    resident(&mut driver, "A", cards(&[0]));
    resident(&mut driver, "B", cards(&[1]));
    let effects = driver.step(Event::SleepControl(SleepControl { wake: false }));
    assert_eq!(
        effects,
        vec![Effect::Reply(Reply::Slept {
            result: SleepResult::Busy
        })],
        "two residents: the control is busy"
    );
    assert!(driver.core().sleep.external_sleep.is_none(), "and holds no claim");
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CoResidentRoutes::test_stop_closes_every_resident
/// adapted: closing a resident's engine is the `Effect::Kill` of its process:
/// the stop must name every resident's pid, not only the current one's.
#[test]
fn stop_closes_every_resident() {
    let mut driver = driver_co();
    let (_a, a_replica) = resident(&mut driver, "A", cards(&[0]));
    let (_b, b_replica) = resident(&mut driver, "B", cards(&[1]));
    let pid_of = |driver: &Driver, replica: ReplicaId| match &driver.core().replicas[&replica].state {
        ReplicaState::Resident { pid, .. } => *pid,
        ReplicaState::Cold
        | ReplicaState::Loading { .. }
        | ReplicaState::Parked { .. }
        | ReplicaState::Asleep { .. }
        | ReplicaState::Waking { .. }
        | ReplicaState::Parking { .. }
        | ReplicaState::Sleeping { .. }
        | ReplicaState::Unloading { .. }
        | ReplicaState::Exiting { .. }
        | ReplicaState::Killing { .. }
        | ReplicaState::Stuck { .. } => None,
    };
    let a_pid = pid_of(&driver, a_replica).expect("A's process");
    let b_pid = pid_of(&driver, b_replica).expect("B's process");
    let effects = driver.step(Event::Stop);
    let killed: Vec<u32> = effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::Kill { pid } => Some(*pid),
            Effect::Reply(_)
            | Effect::StartOp { .. }
            | Effect::PersistRamNeeds
            | Effect::ReadRam
            | Effect::Log { .. } => None,
        })
        .collect();
    assert!(killed.contains(&a_pid), "A's engine is closed: {killed:?}");
    assert!(killed.contains(&b_pid), "B's engine is closed: {killed:?}");
    assert!(driver.core().stopping);
}

// --------------------------------------------------------- start-up floor ----

/// Python: tests/test_router.py::Startup::test_the_floor_reaches_the_router_with_the_cache_off
/// adapted: `run_main` builds the router with `floor_of` over the model
/// reserves; the cache-off floor the router carries is the core's config
/// default, one source with `ram::floor_of` over no reserve.
#[test]
fn the_floor_reaches_the_router_with_the_cache_off() {
    let floor = flowtilla_router::ram::floor_of(&[None]);
    assert_eq!(floor, 3_072, "the default reserve and the margin, cache off");
    assert_eq!(
        Config::default().ram_floor_mib,
        floor,
        "the floor reaches the router as the same figure"
    );
}

// ------------------------------------------------------ sleep control (E1) ----

/// Python: tests/test_sleep_control.py::SleepControl::test_failed_restore_and_reload_leave_the_hold_in_place
/// adapted: the failed restore is the wake op answered `EngineDied`: the
/// engine is gone - the reload that would also die leaves it so - the control
/// keeps the recorded sleep (the hold in place), the next load stays refused
/// (E2), and the second wake answers: nothing is left to restore, the latch
/// lifts and the model may start again.
#[test]
fn failed_restore_and_reload_leave_the_hold_in_place() {
    let mut driver = Driver::new(Config::default());
    let m = sleep_loaded(&mut driver, "m");
    let e = sleep_control(&mut driver, false);
    let sleep_op = first_op(&e, OpKind::Sleep);
    driver.complete_op(sleep_op, Ok(OpResult::Done));
    assert!(latched(&driver, m), "the sleep stands");

    let e = sleep_control(&mut driver, true);
    assert!(is_awake(&e), "the wake is accepted: {e:?}");
    let wake_op = first_op(&e, OpKind::WakeFromSleep);
    driver.complete_op(
        wake_op,
        Err(Outcome::EngineDied {
            message: "driver restore failed".to_string(),
        }),
    );
    // The failed restore ends the engine and the hold stays in place (E1);
    // a load over the held control is refused (E2, the Python's 503).
    assert!(latched(&driver, m), "the hold stays in place");
    assert!(
        matches!(sleep_state_of(&driver, m), ReplicaState::Cold),
        "the failed restore ended the engine"
    );
    let mark = driver.mark();
    driver.join(m);
    let refused = failed(driver.effects_since(mark));
    assert_eq!(refused.len(), 1, "the load is refused while the control is held");
    assert!(matches!(refused[0].1, Outcome::GpuBusy { .. }), "{}", refused[0].1);

    // The second wake (the Python's 200): nothing is asleep to restore, the
    // chain ends, the latch lifts - and the model may start again.
    let e = sleep_control(&mut driver, true);
    assert!(is_awake(&e), "the second wake answers: {e:?}");
    assert!(!latched(&driver, m), "the latch is lifted");
    let mark = driver.mark();
    driver.join(m);
    assert!(failed(driver.effects_since(mark)).is_empty(), "not refused");
    driver.assert_invariants();
}

// ------------------------------------------------ sleep control (E1) helpers ----

/// The Python's one-model sleep-control fixture: loaded, resident, current.
fn sleep_loaded(driver: &mut Driver, name: &str) -> ModelId {
    let model = driver.core().next_model();
    let replica = driver.core().next_replica();
    let generation = driver.core().next_generation();
    driver
        .core_mut()
        .models
        .insert(model, Model::new(name.to_string(), vec![replica], Vec::new()));
    driver.core_mut().replicas.insert(
        replica,
        Replica {
            model,
            state: ReplicaState::Resident {
                placement: None,
                generation,
                pid: Some(4242),
                draining: None,
                drain_deadline: None,
            },
            ram_need: Need::Unmeasured,
            size_bytes: None,
            cards: None,
        },
    );
    driver.core_mut().current = Some(model);
    driver.core_mut().residents.push(model);
    model
}

fn sleep_state_of(driver: &Driver, model: ModelId) -> ReplicaState {
    let replica = driver.core().models[&model].replicas[0];
    driver.core().replicas[&replica].state.clone()
}

fn latched(driver: &Driver, model: ModelId) -> bool {
    driver.core().sleep.external_sleep == Some(model)
        && driver
            .core()
            .models
            .get(&model)
            .is_some_and(|entry| entry.external_sleep)
}

fn sleep_control(driver: &mut Driver, wake: bool) -> Vec<Effect> {
    driver.step(Event::SleepControl(SleepControl { wake }))
}

fn is_awake(effects: &[Effect]) -> bool {
    effects.iter().any(|effect| {
        matches!(
            effect,
            Effect::Reply(Reply::Slept {
                result: SleepResult::Awake
            })
        )
    })
}

fn first_op(effects: &[Effect], kind: OpKind) -> OpId {
    effects
        .iter()
        .find_map(|effect| match effect {
            Effect::StartOp { op, kind: started, .. } if *started == kind => Some(*op),
            Effect::Reply(_)
            | Effect::StartOp { .. }
            | Effect::Kill { .. }
            | Effect::PersistRamNeeds
            | Effect::ReadRam
            | Effect::Log { .. } => None,
        })
        .expect("the transition starts")
}
