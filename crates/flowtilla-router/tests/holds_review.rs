//! Card holds after the booking (task 9c + 9d) at Core level: the awaited
//! answers of a booked hold (rule R2.5: the `pending` at the end of the
//! `HOLD_ANSWER_S` window, answered early by the first hold transition),
//! overlapping reserves and repeats (R2.2 steps 9-11), the reap of a hold
//! whose holder's process is gone (R2.7, `Event::HolderExited` and
//! [`Event::PidLiveness`] with its start time: a reused pid is a different
//! process), the shutdown that releases every hold (R2.8) and the parked
//! copies on held cards (R3.7, `park::evict::end_held_parked`).
//!
//! Python: `serve/tests/test_router.py` classes `CardHoldReview` and
//! `CardHoldParked`, plus the `CardReserve` tests 9a left to the reap:
//! `test_a_reservation_ends_with_its_holder`,
//! `test_a_dead_holder_lets_its_card_go_before_the_next_request`,
//! `test_a_dead_holder_lets_its_hold_go`,
//! `test_a_reserve_whose_holder_exits_while_it_waits_answers_409`,
//! `test_an_extending_reserve_that_answers_409_books_nothing` and
//! `test_a_hold_waits_for_a_turn_that_never_ends_until_it_is_released`.
//! A reserve is a `Join`-shaped `Event::Reserve`, its answer the
//! `Reply::Reserved` effect (202 is `pending`, 409 is `failed`/`released`);
//! a release answers `Reply::Released`; the holder's `psutil` readings arrive
//! as `Event::PidLiveness` and `Event::HolderExited`, and `self.state()`'s
//! reap is the same event; the worker's `HOLD_BEAT_S` reap is the actor's
//! watcher, so a ported test sends the exit the watcher would report. Time
//! passes by the driver's clock jump; `HOLD_ANSWER_S` bounds the wait.
//!
//! The drain (rule R2.4) landed with task 9b, so the answers 9c and 9d deferred
//! to it are here as ports of their own and the drain's own tests live in
//! `tests/holds_drain.rs`: a hold with nothing standing on its cards lands
//! `Resident` in the pass that booked it, and its POST answers the 200 `ok` the
//! Python asserts - `test_a_reserve_answers_while_an_unrelated_model_runs` and
//! `test_a_reservation_ends_with_its_holder` among them, which the Python
//! answers `(200, "ok")` and `200` respectively. A hold whose cards a model
//! stands on still waits, so `pending` is what the window answers there.
//!
//! `CardHoldParked::test_a_parked_model_on_a_held_card_is_placed_again_without_a_deadlock`
//! is ported below as the worker path it guards (T13 step 5b, task 11a's,
//! where `end_held_parked` gets its second call site); its guard thread is
//! Python's lock order, which the pure Core cannot deadlock.
//! `CardReserve::test_the_get_shows_every_card_with_its_residents_and_free_vram`
//! (R2.9) is ported in `tests/views.rs`.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unnecessary_wraps,
    clippy::unwrap_used
)]

use std::collections::BTreeSet;
use std::time::Duration;

use flowtilla_hw::hardware::{CardReading, GpuProcess, PidIdentity, Snapshot};
use flowtilla_router::bounds::{HOLD_ANSWER_S, OP_DEADLINE};
use flowtilla_router::core::state::{Config, Model, Placement, Replica};
use flowtilla_router::core::types::{
    Card, CardRow, Cards, Effect, Event, Generation, HoldId, HoldState, Load, ModelId, Need, Op, OpKind, OpResult,
    PlacementId, Release, ReplicaId, ReplicaState, Reply, Reserve, ReserveAnswer, TurnId, Unload as UnloadCommand,
    Views,
};
use flowtilla_router::driver::Driver;
use flowtilla_router::holds::hold_to;

mod common;

use common::{cold_replica, registered_model};

/// The parked copy's held RAM, as `Parking`'s fixture figures it.
const HELD: u64 = 3000;

/// A driver over a co-resident core (R2.2 step 5 needs it on).
fn driver_co() -> Driver {
    Driver::new(Config {
        co_resident: true,
        ..Config::default()
    })
}

/// A co-resident driver with the model cache on, as `CardHoldParked`'s
/// `set_cache(10_000, 0)`.
fn driver_cache() -> Driver {
    Driver::new(Config {
        co_resident: true,
        cache_mib: 10_000,
        ..Config::default()
    })
}

/// The holder standing for `card` on the hold records, as the GET would show
/// it (R2.9's `reserved_by` read from `Core::holds`).
fn reserved_by(driver: &Driver, card: Card) -> Option<String> {
    driver
        .core()
        .holds
        .values()
        .find(|hold| hold.cards.contains(&card))
        .map(|hold| hold.holder.clone())
}

/// The `Reply::Reserved`s an effect list carries, in order (R2.5).
fn reserved(effects: &[Effect]) -> Vec<(HoldId, ReserveAnswer)> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::Reply(Reply::Reserved { hold, answer, .. }) => Some((*hold, answer.clone())),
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

/// The engine operations an effect list starts, in order (nothing was drained
/// when it is empty).
fn started_ops(effects: &[Effect]) -> Vec<(ReplicaId, OpKind)> {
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

/// Every effect the driver has logged so far.
fn all_started(driver: &Driver) -> Vec<(ReplicaId, OpKind)> {
    started_ops(driver.effects())
}

/// Every log line, joined (the Python's `self.out.getvalue()`).
fn logs(effects: &[Effect]) -> String {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::Log { line } => Some(line.as_str()),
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
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// A POST /v1/cards reserve (R2.2): the event the handler sends, with the turn
/// id it took from the core's counter.
fn reserve(driver: &mut Driver, cards: &[Card], holder: &str, pid: Option<u32>) -> Vec<Effect> {
    let turn = driver.core().next_turn();
    driver.step(Event::Reserve(Reserve {
        cards: cards.to_vec(),
        holder: holder.to_string(),
        pid,
        turn,
    }))
}

/// A pid liveness reading (R2.2 step 6, R2.7): the actor's `PidProbe` answer,
/// with the start time the probe read.
fn liveness(driver: &mut Driver, pid: u32, start_time_ticks: u64, alive: bool) -> Vec<Effect> {
    driver.step(Event::PidLiveness {
        identity: PidIdentity { pid, start_time_ticks },
        alive,
    })
}

/// The watcher's report that the holder's process is gone (R2.7): the event
/// `holds::on_holder_exited` reaps from, with the identity it died under.
fn holder_exited(driver: &mut Driver, pid: u32, start_time_ticks: u64) -> Vec<Effect> {
    driver.step(Event::HolderExited {
        identity: PidIdentity { pid, start_time_ticks },
    })
}

/// A POST /v1/cards release (R2.6).
fn release(driver: &mut Driver, cards: &[Card], holder: Option<&str>) -> Vec<Effect> {
    driver.step(Event::Release(Release {
        cards: cards.to_vec(),
        holder: holder.map(str::to_string),
    }))
}

/// The `GET /v1/cards` rows (R2.9).
fn cards_view(driver: &mut Driver) -> Vec<CardRow> {
    let effects = driver.step(Event::Views(Views::Cards));
    effects
        .iter()
        .find_map(|effect| match effect {
            Effect::Reply(Reply::Cards(rows)) => Some(rows.clone()),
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
        .expect("the GET answers its rows")
}

/// The id of the (one) hold standing for `card`, when one does.
fn hold_on_card(driver: &Driver, card: Card) -> HoldId {
    *driver
        .core()
        .holds
        .iter()
        .find(|(_, hold)| hold.cards.contains(&card))
        .expect("the card is held")
        .0
}

/// A model resident on `cards` with one engine (T12): what a finished load
/// leaves behind, so a reserve can be booked beside it.
fn resident(driver: &mut Driver, name: &str, cards: Cards) -> (ModelId, ReplicaId) {
    let model = driver.core().next_model();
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
                pid: Some(u32::try_from(replica.0).expect("a small pid").saturating_add(1000)),
                draining: None,
                drain_deadline: None,
            },
            ram_need: Need::Unmeasured,
            size_bytes: None,
            cards,
        },
    );
    driver
        .core_mut()
        .models
        .insert(model, Model::new(name.to_string(), vec![replica], Vec::new()));
    driver.core_mut().residents.push(model);
    driver.core_mut().current = Some(model);
    (model, replica)
}

/// The state of `replica`'s engine, set by hand: a `ReplicaState::Stuck` one
/// is the Core-level engine that cannot be ended (the Python's `NoUnload`).
fn engine_state(driver: &mut Driver, replica: ReplicaId, state: ReplicaState) {
    driver.core_mut().replicas.get_mut(&replica).expect("the engine").state = state;
}

/// The Python's `cards([c, ..])`: the cards of a replica or placement.
fn cards(list: &[Card]) -> Cards {
    Some(BTreeSet::from_iter(list.iter().copied()))
}

/// A running turn on the resident `model` (the Python's `chat_later` whose
/// engine `release` is cleared): the turn is granted and stays granted.
fn running_turn(driver: &mut Driver, model: ModelId) -> TurnId {
    driver.join(model)
}

/// A model registered with one engine and the named placements (R1.7): the
/// Python's `self.placed(name, cards)`.
fn placed(driver: &mut Driver, name: &str, card_sets: &[&[Card]]) -> (ModelId, ReplicaId, Vec<PlacementId>) {
    let model = driver.core().next_model();
    let mut placements = Vec::new();
    for cards in card_sets {
        let placement = driver.core().next_placement();
        driver.core_mut().placements.insert(
            placement,
            Placement {
                group: 0,
                cards: Some(cards.iter().copied().collect()),
                gpu_mode: None,
            },
        );
        placements.push(placement);
    }
    let replica = cold_replica(
        driver.core_mut(),
        model,
        card_sets.first().map(|cards| cards.iter().copied().collect()),
    );
    registered_model(driver.core_mut(), name, model, vec![replica], placements.clone());
    (model, replica, placements)
}

/// A model parked on `card` with a second placement free on the other cards
/// (the Python's parkable `D` after `A` took its card): a `Parked` engine, its
/// book in the cache, and `card` its active placement.
fn parked_model(driver: &mut Driver, name: &str, card: Card, other: &[Card]) -> (ModelId, ReplicaId, [PlacementId; 2]) {
    let model = driver.core().next_model();
    let held = driver.core().next_placement();
    let free = driver.core().next_placement();
    driver.core_mut().placements.insert(
        held,
        Placement {
            group: 0,
            cards: Some(BTreeSet::from([card])),
            gpu_mode: None,
        },
    );
    driver.core_mut().placements.insert(
        free,
        Placement {
            group: 0,
            cards: Some(other.iter().copied().collect()),
            gpu_mode: None,
        },
    );
    let generation = driver.core().next_generation();
    let replica = driver.core().next_replica();
    driver.core_mut().replicas.insert(
        replica,
        Replica {
            model,
            state: ReplicaState::Parked {
                placement: Some(held),
                generation,
                held_mib: HELD,
            },
            ram_need: Need::Unmeasured,
            size_bytes: None,
            cards: Some(BTreeSet::from([card])),
        },
    );
    let mut entry = Model::new(name.to_string(), vec![replica], vec![held, free]);
    entry.active = Some(held);
    driver.core_mut().models.insert(model, entry);
    driver.core_mut().cache.entries.push((replica, HELD));
    (model, replica, [held, free])
}

/// The request ended and the engine released it (T11): the running turn goes.
fn end_turn(driver: &mut Driver, turn: flowtilla_router::core::types::TurnId) {
    let (replica, generation) = match &driver.core().turns.get(&turn).expect("the turn").state {
        flowtilla_router::core::types::TurnState::Running { replica, generation } => (*replica, *generation),
        flowtilla_router::core::types::TurnState::Queued { .. }
        | flowtilla_router::core::types::TurnState::Failed
        | flowtilla_router::core::types::TurnState::Left => panic!("turn {turn:?} is not running"),
    };
    driver.step(Event::RequestEnded {
        turn,
        replica,
        generation,
        summary: None,
    });
}

/// The answer window of R2.5 as a clock jump.
const WINDOW: Duration = HOLD_ANSWER_S;

// --------------------------------------------------------- the awaited answer (R2.5) ----

/// Python: tests/test_router.py::CardHoldReview::test_a_reserve_behind_a_running_turn_answers_202
/// adapted: the 202 is `pending`; the model staying on the card is read as
/// `residents` unchanged and nothing drained for the hold.
#[test]
fn a_reserve_behind_a_running_turn_answers_pending() {
    let mut driver = driver_co();
    let (b, b_replica) = resident(&mut driver, "B", cards(&[1]));
    let run = running_turn(&mut driver, b);
    reserve(&mut driver, &[1], "x", None);
    // A Tick before the window ran out answers nothing: the wait is bounded by
    // `HOLD_ANSWER_S`, not by the running turn (R2.5).
    driver.advance(Duration::ZERO);
    assert!(reserved(driver.effects()).is_empty(), "the window has not run out");
    let effects = driver.advance(WINDOW);
    let booked = hold_on_card(&driver, 1);
    assert_eq!(
        reserved(&effects),
        vec![(booked, ReserveAnswer::Pending)],
        "202 pending: the hold waits behind the running turn (R2.5)"
    );
    assert!(driver.core().residents.contains(&b), "the model stays on its card");
    assert!(
        all_started(&driver).iter().all(|(replica, _)| *replica != b_replica),
        "nothing was drained behind a running turn"
    );
    end_turn(&mut driver, run);
}

/// Python: tests/test_router.py::CardHoldReview::test_a_reserve_answers_within_a_second_behind_a_queued_model
/// adapted: the answer must not wait for what the hold waits behind (F4): at
/// Core level it comes exactly at the end of `HOLD_ANSWER_S`, and it is
/// `pending` because the drain that would land the hold is task 9b's.
#[test]
fn a_reserve_answers_within_a_second_behind_a_queued_model() {
    let mut driver = driver_co();
    let (a, _a_replica) = resident(&mut driver, "A", cards(&[0]));
    let _b = resident(&mut driver, "B", cards(&[1]));
    let run = running_turn(&mut driver, a);
    // C is pinned to the busy card 0: it queues behind the running turn.
    let (c, _c_replica, _placements) = placed(&mut driver, "C", &[&[0]]);
    let c_turn = driver.join(c);
    assert!(
        driver.core().queue.contains(&c_turn),
        "C queues behind the running turn, as in the Python"
    );
    reserve(&mut driver, &[1], "x", None);
    driver.advance(Duration::ZERO);
    assert!(reserved(driver.effects()).is_empty(), "not before the window ran out");
    let effects = driver.advance(WINDOW);
    let booked = hold_on_card(&driver, 1);
    assert_eq!(
        reserved(&effects),
        vec![(booked, ReserveAnswer::Pending)],
        "the reserve answers within the window whatever the hold waits behind (F4)"
    );
    assert!(driver.core().queue.contains(&c_turn), "C is still queued");
    end_turn(&mut driver, run);
}

/// Python: tests/test_router.py::CardHoldReview::test_a_reserve_answers_while_an_unrelated_model_runs
/// adapted: an unrelated running turn must not hold the answer back. The Python
/// takes `(200, "ok")` or `202 pending` - the worker may or may not have landed
/// the hold inside the POST's second - and at Core level the drain runs in the
/// pass the reserve's own event ends with, so the answer is the 200 `ok` and it
/// comes at once: nothing stands on card 1.
#[test]
fn a_reserve_answers_while_an_unrelated_model_runs() {
    let mut driver = driver_co();
    let (a, _a_replica) = resident(&mut driver, "A", cards(&[0]));
    let run = running_turn(&mut driver, a);
    let effects = reserve(&mut driver, &[1], "x", None);
    let booked = hold_on_card(&driver, 1);
    assert_eq!(
        reserved(&effects),
        vec![(booked, ReserveAnswer::Ok)],
        "the answer comes while the unrelated model runs, within the window"
    );
    assert_eq!(
        driver.core().holds.get(&booked).expect("the hold").state,
        HoldState::Resident,
        "the drain landed it: card 1 was clear (R2.4 step 3)"
    );
    assert_eq!(driver.core().running, 1, "the unrelated turn is still running");
    end_turn(&mut driver, run);
}

/// Python: tests/test_router.py::CardHoldReview::test_an_overlapping_reserve_is_refused_and_a_repeat_returns_its_status
#[test]
fn an_overlapping_reserve_is_refused_and_a_repeat_returns_its_status() {
    let mut driver = driver_co();
    let (b, _b_replica) = resident(&mut driver, "B", cards(&[1]));
    let run = running_turn(&mut driver, b);
    reserve(&mut driver, &[1], "x", None);
    let booked = hold_on_card(&driver, 1);
    let effects = driver.advance(WINDOW);
    assert_eq!(
        reserved(&effects),
        vec![(booked, ReserveAnswer::Pending)],
        "the first reserve answers pending while its hold waits behind the turn"
    );
    // y is refused: card 1 stands reserved for x, and nothing is booked for y.
    let effects = reserve(&mut driver, &[1], "y", Some(4242));
    assert_eq!(
        reserved(&effects),
        vec![(HoldId(0), ReserveAnswer::Held("x".to_string()))],
        "409 naming x: a card another holder stands for is refused (F5)"
    );
    assert_eq!(
        driver
            .core()
            .holds
            .values()
            .map(|hold| hold.holder.as_str())
            .collect::<Vec<_>>(),
        vec!["x"],
        "nothing was booked for y"
    );
    assert_eq!(
        driver.core().holds.get(&booked).expect("the hold").pid,
        None,
        "x's hold still carries no pid"
    );
    // The same holder's repeat parks for its pid's reading, takes the pid onto
    // the hold it stands on, and answers with its status once the reading is in.
    let effects = reserve(&mut driver, &[1], "x", Some(4242));
    assert!(
        reserved(&effects).is_empty(),
        "the repeat waits for its pid's reading (R2.2 step 6)"
    );
    assert_eq!(
        driver.core().holds.get(&booked).expect("the hold").pid,
        Some(PidIdentity {
            pid: 4242,
            start_time_ticks: 0
        }),
        "the repeat takes the pid onto the hold it stands on"
    );
    // The reading answers the repeat and verifies the stamped pid; another
    // one's repeat is 409 with it.
    let effects = liveness(&mut driver, 4242, 5, true);
    assert_eq!(
        reserved(&effects),
        vec![(booked, ReserveAnswer::Pending)],
        "the repeat returns the hold's status (F5)"
    );
    let effects = reserve(&mut driver, &[1], "x", Some(999));
    assert_eq!(
        reserved(&effects),
        vec![(HoldId(0), ReserveAnswer::HeldPid(4242))],
        "a repeat with a different pid names the pid that holds it (R2.2 step 9)"
    );
    assert_eq!(driver.core().holds.len(), 1, "still only x's hold stands");
    end_turn(&mut driver, run);
}

/// Python: tests/test_router.py::CardReserve::test_a_reserve_that_cannot_end_its_model_keeps_answering_409
/// adapted: the engine without `unload` is again a `Stuck` replica (9a's
/// reading); the `GET`'s reserved_by is the holds' books (R2.9).
#[test]
fn a_reserve_that_cannot_end_its_model_keeps_answering_409() {
    let mut driver = driver_co();
    let (_b, b_replica) = resident(&mut driver, "B", cards(&[1]));
    engine_state(
        &mut driver,
        b_replica,
        ReplicaState::Stuck {
            pid: 9999,
            generation: Generation(1),
        },
    );
    for _ in 0..2 {
        let effects = reserve(&mut driver, &[1], "x", None);
        assert_eq!(
            reserved(&effects),
            vec![(HoldId(0), ReserveAnswer::Stuck(vec!["B".to_string()]))],
            "every reserve answers 409 naming B (F8-3)"
        );
    }
    assert!(driver.core().holds.is_empty(), "neither 409 left a hold in the books");
    let rows = cards_view(&mut driver);
    assert_eq!(
        rows.iter().find(|row| row.card == 1).expect("card 1").reserved_by,
        None,
        "the GET shows the card free of reservations"
    );
}

// ---------------------------------------------------------------- the reap (R2.7) ----

/// Python: tests/test_router.py::CardReserve::test_a_reservation_ends_with_its_holder
/// adapted: the worker's wake and A loading on the freed card are the choice
/// tree's; what is ported is the reap with its log line and the card going. The
/// reading that confirms the pid is what lets the booking stand (R2.2 step 6),
/// and the pass it ends with drains the hold - nothing stands on card 0 - so the
/// POST gets the 200 `ok` the Python asserts and the reap is the next report.
#[test]
fn a_reservation_ends_with_its_holder() {
    let mut driver = driver_co();
    reserve(&mut driver, &[0], "seedvr2", Some(100));
    let effects = liveness(&mut driver, 100, 7, true);
    let booked = hold_on_card(&driver, 0);
    assert_eq!(
        reserved(&effects),
        vec![(booked, ReserveAnswer::Ok)],
        "the drain landed it once the pid was read"
    );
    assert_eq!(
        reserved_by(&driver, 0).as_deref(),
        Some("seedvr2"),
        "it is running: the card stays reserved"
    );
    let effects = holder_exited(&mut driver, 100, 7);
    assert!(
        logs(&effects).contains("card 0 released: holder seedvr2 (pid 100) has exited"),
        "the reap logs every card the way the Python does (R2.7): {}",
        logs(&effects)
    );
    assert!(driver.core().holds.is_empty(), "the reservation ended with its holder");
    assert_eq!(reserved_by(&driver, 0), None);
}

/// Python: tests/test_router.py::CardReserve::test_a_dead_holder_lets_its_card_go_before_the_next_request
/// adapted: the reaper's beat is the watcher's `HolderExited` at Core level;
/// D being placed on the freed card is the choice tree's - what is ported is
/// that the next request is no longer refused with the dead holder's card.
#[test]
fn a_dead_holder_lets_its_card_go_before_the_next_request() {
    let mut driver = driver_co();
    reserve(&mut driver, &[1], "seedvr2", Some(100));
    liveness(&mut driver, 100, 3, true);
    holder_exited(&mut driver, 100, 3);
    assert_eq!(
        reserved_by(&driver, 1),
        None,
        "the dead holder's card went before the next request"
    );
    // The next request takes the card: no `held` refusal, the booking stands, and
    // the drain lands it in the same pass - the dead holder took its cards with it,
    // so nothing stands on card 1 any more.
    let effects = reserve(&mut driver, &[1], "next", None);
    assert_eq!(reserved_by(&driver, 1).as_deref(), Some("next"));
    let booked = hold_on_card(&driver, 1);
    assert_eq!(
        reserved(&effects),
        vec![(booked, ReserveAnswer::Ok)],
        "nothing refused it: the card was the router's again"
    );
}

/// Python: tests/test_router.py::CardReserve::test_a_dead_holder_lets_its_hold_go
#[test]
fn a_dead_holder_lets_its_hold_go() {
    let mut driver = driver_co();
    let (b, b_replica) = resident(&mut driver, "B", cards(&[1]));
    let run = running_turn(&mut driver, b);
    reserve(&mut driver, &[1], "x", Some(100));
    liveness(&mut driver, 100, 9, true);
    let booked = hold_on_card(&driver, 1);
    let effects = driver.advance(WINDOW);
    assert_eq!(reserved(&effects), vec![(booked, ReserveAnswer::Pending)]);
    let effects = holder_exited(&mut driver, 100, 9);
    assert!(driver.core().holds.is_empty(), "the hold went with its holder");
    assert_eq!(
        reserved(&effects).len(),
        0,
        "the answer was already given: the reap owes no second one"
    );
    assert!(
        driver.core().residents.contains(&b),
        "B was never taken for the dead holder"
    );
    assert!(
        all_started(&driver).iter().all(|(replica, _)| *replica != b_replica),
        "nothing was drained for the dead holder's hold"
    );
    end_turn(&mut driver, run);
}

/// Python: tests/test_router.py::CardReserve::test_a_reserve_whose_holder_exits_while_it_waits_answers_409
/// adapted: the GET that reaps is the watcher's exit report; the 409 is the
/// `released` answer naming the reaping (R2.5).
#[test]
fn a_reserve_whose_holder_exits_while_it_waits_answers_released() {
    let mut driver = driver_co();
    let (b, _b_replica) = resident(&mut driver, "B", cards(&[1]));
    let run = running_turn(&mut driver, b);
    reserve(&mut driver, &[1], "seedvr2", Some(100));
    liveness(&mut driver, 100, 5, true);
    let booked = hold_on_card(&driver, 1);
    // The hold's pid goes while the reserve still waits: not a success.
    let effects = holder_exited(&mut driver, 100, 5);
    assert_eq!(
        reserved(&effects),
        vec![(booked, ReserveAnswer::Released("reaped".to_string()))],
        "409 released naming the reaping (FIX-12 A)"
    );
    assert_eq!(reserved_by(&driver, 1), None, "the card is free");
    assert!(driver.core().residents.contains(&b), "B stands on its card");
    end_turn(&mut driver, run);
}

/// Python: tests/test_router.py::CardReserve::test_an_extending_reserve_that_answers_409_books_nothing
#[test]
fn an_extending_reserve_that_answers_409_books_nothing() {
    let mut driver = driver_co();
    let (b, _b_replica) = resident(&mut driver, "B", cards(&[1]));
    let run = running_turn(&mut driver, b);
    // The first reserve books card 1 for job and answers pending behind the turn.
    reserve(&mut driver, &[1], "job", Some(100));
    liveness(&mut driver, 100, 4, true);
    let first = hold_on_card(&driver, 1);
    let effects = driver.advance(WINDOW);
    assert_eq!(reserved(&effects), vec![(first, ReserveAnswer::Pending)]);
    // The extension books card 0 and waits on both holds.
    reserve(&mut driver, &[0, 1], "job", None);
    let second = driver
        .core()
        .holds
        .iter()
        .find(|(_, hold)| hold.cards.contains(&0))
        .expect("the extension booked card 0")
        .0
        .to_owned();
    assert_eq!(
        driver.core().holds.len(),
        2,
        "the extension is booked and waiting on both"
    );
    // The holder exits while the extension waits: the covering hold is reaped.
    let effects = holder_exited(&mut driver, 100, 4);
    assert_eq!(
        reserved(&effects),
        vec![(second, ReserveAnswer::Released("reaped".to_string()))],
        "the covering hold was reaped: the extension answers 409 naming it (R9 A)"
    );
    assert!(
        driver.core().holds.is_empty(),
        "a reserve that answers 409 books nothing: card 0 is the router's again"
    );
    assert_eq!(reserved_by(&driver, 0), None);
    assert_eq!(reserved_by(&driver, 1), None);
    end_turn(&mut driver, run);
}

/// Python: tests/test_router.py::CardReserve::test_a_hold_waits_for_a_turn_that_never_ends_until_it_is_released
/// adapted: "until it is released" - the release cancels the waiting hold;
/// B was never ended for it, which reads as no operation on its engine.
#[test]
fn a_hold_waits_for_a_turn_that_never_ends_until_it_is_released() {
    let mut driver = driver_co();
    let (b, b_replica) = resident(&mut driver, "B", cards(&[1]));
    let run = running_turn(&mut driver, b);
    reserve(&mut driver, &[1], "seedvr2", None);
    let booked = hold_on_card(&driver, 1);
    let effects = driver.advance(WINDOW);
    assert_eq!(reserved(&effects), vec![(booked, ReserveAnswer::Pending)]);
    assert_eq!(hold_on_card(&driver, 1), booked, "the hold waits for the turn");
    let effects = release(&mut driver, &[1], None);
    assert_eq!(
        effects
            .iter()
            .filter(|effect| matches!(effect, Effect::Reply(Reply::Released { .. })))
            .count(),
        1
    );
    assert!(
        driver.core().holds.values().all(|hold| !hold.cards.contains(&1)),
        "released: the hold is gone"
    );
    assert!(driver.core().residents.contains(&b), "B was never ended for it");
    assert!(
        all_started(&driver).iter().all(|(replica, _)| *replica != b_replica),
        "nothing was drained for the hold that waited"
    );
    end_turn(&mut driver, run);
}

/// Python: tests/test_router.py::CardReserve::test_a_hold_that_failed_after_its_release_leaves_a_newer_hold_alone
/// adapted: the drain whose failure lands after the release (FIX-11 A) is a
/// late `Failed` move on a hold the books no longer carry; a resident y and
/// its 200 ok are task 9b's, so y stands `booked` here.
#[test]
fn a_hold_that_failed_after_its_release_leaves_a_newer_hold_alone() {
    let mut driver = driver_co();
    let (b, _b_replica) = resident(&mut driver, "B", cards(&[1]));
    let run = running_turn(&mut driver, b);
    reserve(&mut driver, &[1], "x", None);
    let x = hold_on_card(&driver, 1);
    release(&mut driver, &[1], None);
    // y books before x's late failure lands.
    reserve(&mut driver, &[1], "y", None);
    let y = hold_on_card(&driver, 1);
    // x's drain fails now - x is gone, and the failure may touch neither y nor
    // the card's error.
    let mut replies = Vec::new();
    assert_eq!(
        hold_to(
            driver.core_mut(),
            x,
            HoldState::Failed {
                reason: "B could not be ended".to_string()
            },
            Some("hold x: B could not be ended".to_string()),
            &mut replies,
        ),
        Ok(false),
        "a terminal move on a hold the books no longer carry is a no-op"
    );
    assert_eq!(
        driver.core().card_errors.get(&1),
        None,
        "the card carries no error from x"
    );
    assert_eq!(driver.core().holds.len(), 1, "y's hold is still booked");
    assert_eq!(
        driver.core().holds.get(&y).expect("y's hold").state,
        HoldState::Booked,
        "y is untouched by x's late failure"
    );
    assert_eq!(reserved_by(&driver, 1).as_deref(), Some("y"));
    end_turn(&mut driver, run);
}

/// Python: adapted: no `test_router.py` test reaps across a pid reuse (`_reap_holds`
/// asks psutil by pid alone); rule R2.7 and `Hold::pid`'s identity (M2) do:
/// the reading and the death report must carry the start time the hold was
/// stamped with, or it names a different process.
///
/// The hold waits behind a running turn on the card (R2.3), so the reserve is
/// still pending when the readings come: that is what makes the reap's answer the
/// POST's, and what keeps the drain from landing the hold before them.
#[test]
fn a_reused_pid_is_a_different_process() {
    let mut driver = driver_co();
    let (b, _b_replica) = resident(&mut driver, "B", cards(&[1]));
    let run = running_turn(&mut driver, b);
    reserve(&mut driver, &[1], "x", Some(100));
    let effects = liveness(&mut driver, 100, 5, true);
    let booked = hold_on_card(&driver, 1);
    assert!(
        reserved(&effects).is_empty(),
        "the reading confirms the pid and the drain waits behind the turn"
    );
    assert_eq!(
        driver.core().holds.get(&booked).expect("the hold").pid,
        Some(PidIdentity {
            pid: 100,
            start_time_ticks: 5
        }),
        "the reading confirms the identity the hold carries"
    );
    // The same pid, another start time: another process died, x's lives on.
    holder_exited(&mut driver, 100, 9);
    assert!(
        driver.core().holds.contains_key(&booked),
        "a reused pid is a different process (R2.7)"
    );
    liveness(&mut driver, 100, 9, false);
    assert!(
        driver.core().holds.contains_key(&booked),
        "a death reading of the reused pid reaps nothing"
    );
    // The identity the hold was stamped with: now the reap goes through, and
    // the waiting reserve answers 409 released.
    let effects = liveness(&mut driver, 100, 5, false);
    assert_eq!(
        reserved(&effects),
        vec![(booked, ReserveAnswer::Released("reaped".to_string()))],
        "the reaped hold answers the waiting reserve"
    );
    assert!(driver.core().holds.is_empty());
    end_turn(&mut driver, run);
}

/// Python: tests/test_router.py::CardHoldReview::test_a_holder_exiting_during_load_beside_leaves_the_worker_alive
/// adapted: F2's "reaping inside a walk must not break the walk" reads at Core
/// level as: a reap that arrives while a load's op is in flight takes the hold
/// out, every invariant stands, and the load lands - the worker stays alive.
/// `_holder_alive`'s stack inspection is Python's own machinery.
#[test]
fn a_holder_exiting_during_load_beside_leaves_the_worker_alive() {
    let mut driver = driver_co();
    let (b, _b_replica) = resident(&mut driver, "B", cards(&[1]));
    // A's load beside B is in flight.
    let (a, _a_replica, _placements) = placed(&mut driver, "A", &[&[0]]);
    let mark = driver.mark();
    driver.join(a);
    let since = driver.effects_since(mark);
    let started = started_ops(since);
    assert_eq!(started.len(), 1, "the load beside started exactly one engine op");
    let op = since
        .iter()
        .find_map(|effect| match effect {
            Effect::StartOp { op, .. } => Some(*op),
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
        .expect("the load beside started its op");
    assert!(driver.core().swap.is_some(), "the swap under way stands");
    // A hold with a pid books while the load walks the queue; its holder exits
    // inside the walk (F2).
    reserve(&mut driver, &[1], "x", Some(100));
    liveness(&mut driver, 100, 6, true);
    let booked = hold_on_card(&driver, 1);
    let effects = holder_exited(&mut driver, 100, 6);
    assert!(!driver.core().holds.contains_key(&booked), "the hold went mid-walk");
    assert_eq!(
        reserved(&effects),
        vec![(booked, ReserveAnswer::Released("reaped".to_string()))],
        "its reserve answers with the reap"
    );
    assert!(
        driver.core().swap.is_some(),
        "the walk the reap rode is still under way"
    );
    driver.complete_op(op, Ok(OpResult::Loaded { measured_mib: None }));
    assert!(
        driver.core().residents.contains(&a) && driver.core().residents.contains(&b),
        "the load landed and the worker stands: residents {:?}",
        driver.core().residents
    );
}

// ---------------------------------------------------------------- shutdown (R2.8) ----

/// Python: tests/test_router.py::CardHoldReview::test_a_shutdown_releases_the_hold_a_running_turn_left_booked
/// adapted: the hold leaving `booked` reads at Core level as the books being
/// empty - the terminal move took the hold out with the server (R2.8).
#[test]
fn a_shutdown_releases_the_hold_a_running_turn_left_booked() {
    let mut driver = driver_co();
    let (b, _b_replica) = resident(&mut driver, "B", cards(&[1]));
    let run = running_turn(&mut driver, b);
    reserve(&mut driver, &[1], "x", None);
    let booked = hold_on_card(&driver, 1);
    let effects = driver.advance(WINDOW);
    assert_eq!(reserved(&effects), vec![(booked, ReserveAnswer::Pending)]);
    assert_eq!(
        driver.core().holds.get(&booked).expect("the hold").state,
        HoldState::Booked,
        "the hold is booked when the stop comes"
    );
    driver.step(Event::Stop);
    assert!(
        driver.core().holds.is_empty(),
        "the hold left with the server, not behind it (R2.8)"
    );
    assert!(
        driver.core().pending.is_empty(),
        "no reserve is left waiting on nothing"
    );
    end_turn(&mut driver, run);
}

/// Python: tests/test_router.py::CardHoldReview::test_a_shutdown_drops_a_pick_whose_turn_is_over
#[test]
fn a_shutdown_drops_a_pick_whose_turn_is_over() {
    let mut driver = driver_co();
    let (a, _a_replica) = resident(&mut driver, "A", cards(&[0]));
    let _run = running_turn(&mut driver, a);
    // C queues behind the running turn and the worker picked card 0 for it.
    let (c, _c_replica, _placements) = placed(&mut driver, "C", &[&[0]]);
    let c_turn = driver.join(c);
    assert!(
        driver.core().queue.contains(&c_turn),
        "C queues behind the running turn"
    );
    assert!(driver.core().choice.contains_key(&c), "the worker picked C's card");
    driver.step(Event::Stop);
    assert!(driver.core().choice.is_empty(), "the pick went with the queue (R9 F)");
}

// ---------------------------------------------------------- parked copies on held cards (R3.7) ----

/// Python: tests/test_router.py::CardHoldParked::test_a_parked_model_whose_card_is_reserved_is_dropped_and_re_placed
/// adapted: the reserve's own drain ends the parked copy - R3.6's `_end_parked_on`
/// as rule R2.4 step 1 ("pre-existing parked copies on the cards are ended at step
/// 1"), which is the Python's `("evict", "D on {card}")` - and its POST answers
/// the 200 `ok` the Python asserts. D then comes back through `/v1/load` and is
/// placed off the reserved card (R3.7: it never wakes onto it).
#[test]
fn a_parked_model_whose_card_is_reserved_is_dropped_and_re_placed() {
    let mut driver = driver_cache();
    let (d, d_replica, [held, free]) = parked_model(&mut driver, "D", 0, &[1, 2]);
    let effects = reserve(&mut driver, &[0], "x", None);
    let booked = hold_on_card(&driver, 0);
    assert_eq!(
        reserved(&effects),
        vec![(booked, ReserveAnswer::Ok)],
        "the Python's 200 ok: nothing stood on the card but the parked copy"
    );
    assert!(
        started_ops(&effects)
            .iter()
            .any(|(replica, kind)| *replica == d_replica && *kind == OpKind::Evict)
            && logs(&effects).contains("unparked D: the cards are held"),
        "the drain's step 1 ended the parked copy on the held card: {}",
        logs(&effects)
    );
    assert!(!driver.core().cache.contains(&d_replica), "the copy left the cache");
    // D comes back: `/v1/load` places it, and it is placed off the reserved card
    // (R3.7's `_pick`: it never wakes onto a card the router may not use).
    let turn = driver.core().next_turn();
    driver.step(Event::Load(Load { turn, model: d }));
    assert_eq!(
        driver.core().choice.get(&d),
        Some(&free),
        "D is placed off the reserved card"
    );
    assert_ne!(driver.core().choice.get(&d), Some(&held));
    // The hold the reserve booked stands the whole way (the Python's
    // `[h.gpu_indices for h in r.holds] == [[card]]`).
    assert_eq!(
        driver
            .core()
            .holds
            .get(&booked)
            .expect("the hold")
            .cards
            .iter()
            .copied()
            .collect::<Vec<_>>(),
        vec![0]
    );
}

/// Python: tests/test_router.py::CardHoldParked::test_a_parked_model_on_a_held_card_is_placed_again_without_a_deadlock
/// adapted: the child process and the guard thread pin Python's `park_lock`/`cv`
/// lock order, which the pure Core has no counterpart of (one worker, no locks:
/// it cannot deadlock). What is ported is the path they guard: the worker pass
/// reaches a parked copy on a card the router may not use, ends it outside the
/// pick (T13 step 5b - R3.7's `end_held_parked` in `place`, its second call
/// site) and places the model off the card, so the turn is never left waiting
/// on a copy that must go. The card is held here by a process the router did
/// not start; the hold's own half of the rule is
/// [`a_parked_model_whose_card_is_reserved_is_dropped_and_re_placed`].
#[test]
fn a_parked_model_on_a_held_card_is_placed_again_without_a_deadlock() {
    let mut driver = driver_cache();
    let (d, d_replica, [_held_card_placement, free]) = parked_model(&mut driver, "D", 0, &[1, 2]);

    // The parked card becomes one the router may not use: an outside process
    // takes it (rule R1.1).
    let gib = 1024u64;
    let taken_at = driver.now();
    let readings = (0..3)
        .map(|card| CardReading {
            cuda_index: Some(card),
            free_mib: Some(70 * gib),
            nvml_index: card,
            processes: Some(
                (card == 0)
                    .then(|| GpuProcess {
                        pid: 4242,
                        used_mib: Some(20 * gib),
                    })
                    .into_iter()
                    .collect(),
            ),
            total_mib: Some(80 * gib),
        })
        .collect();
    driver.step(Event::Hw(Snapshot {
        available_ram_mib: Some(64 * 1024),
        cards: readings,
        taken_at,
    }));

    // The turn comes: the worker reaches the parked copy, ends it, and places
    // D off the held card - and answers, because there is no lock to wait on.
    let turn = driver.join(d);
    let effects = driver.effects();
    assert!(
        started_ops(effects)
            .iter()
            .any(|(replica, kind)| *replica == d_replica && *kind == OpKind::Evict),
        "the worker ended the parked copy on the held card: {effects:?}"
    );
    assert!(
        logs(effects).contains("cards are held"),
        "it says why: {}",
        logs(effects)
    );

    // Carry the ending and the load to their answers, as the settle does.
    for _ in 0..12 {
        let Some((op, kind)) = driver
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
            .find(|(op, _)| driver.core().ops.contains_key(op))
        else {
            break;
        };
        let result = match kind {
            OpKind::Evict | OpKind::Unload => Ok(OpResult::Done),
            OpKind::Load => Ok(OpResult::Loaded { measured_mib: None }),
            OpKind::Park | OpKind::Sleep | OpKind::WakeFromSleep => {
                panic!("the pass opened {kind:?} for a held-card park")
            }
        };
        driver.complete_op(op, result);
    }

    // The copy is out of the books, D stands on the placement off the held
    // card and serves - the placement below is what keeps it off the card it
    // must not use (a wake is a `Load` under `LoadKind::Wake` now, task A9).
    assert!(!driver.core().cache.contains(&d_replica), "the copy left the cache");
    assert_eq!(
        driver.core().models[&d].active,
        Some(free),
        "D is placed off the held card"
    );
    assert!(
        matches!(
            driver.core().turns[&turn].state,
            flowtilla_router::core::types::TurnState::Running { .. }
        ),
        "the turn is placed and loaded: {:?}",
        driver.core().turns[&turn].state
    );
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CardHoldReview::test_a_reserve_during_an_idle_unload_does_not_deadlock
/// adapted: F1's deadlock is Python's `park_lock`/`cv` order, which the pure
/// Core cannot have; what is ported is the interleaving - the idle unload's
/// prune and a reserve's booking end one another's way without damage.
#[test]
fn a_reserve_during_an_idle_unload_does_not_deadlock() {
    let mut driver = driver_cache();
    let (d, d_replica, _placements) = parked_model(&mut driver, "D", 0, &[1]);
    let effects = driver.step(Event::Unload(UnloadCommand {
        model: d,
        replica: None,
        idle_for: None,
        started_at: None,
    }));
    assert!(
        started_ops(&effects)
            .iter()
            .any(|(replica, kind)| *replica == d_replica && *kind == OpKind::Evict),
        "the idle unload's prune ended the parked copy: {effects:?}"
    );
    // The reserve answers while the ending is under way: card 1 stands on nothing,
    // so the drain lands the hold in the pass the reserve's event ends with and the
    // POST gets its 200 `ok` at once (R2.4 step 3).
    let effects = reserve(&mut driver, &[1], "x", None);
    let booked = hold_on_card(&driver, 1);
    assert_eq!(
        reserved_by(&driver, 1).as_deref(),
        Some("x"),
        "the reserve booked its card"
    );
    assert_eq!(
        reserved(&effects),
        vec![(booked, ReserveAnswer::Ok)],
        "and answered: the idle unload's ending is on card 0, which the hold does not stand for"
    );
}

/// Python: tests/test_router.py::CardHoldReview::test_a_loading_model_keeps_its_active_placement_when_its_card_is_held
/// adapted: `_placement_of` reads the active placement while the model loads
/// or the swap is for it; at Core level the active placement is `Model::active`
/// (the swap's own books are the scheduling run's, S2), and what is ported is
/// the rule's half: a hold on the card ends the pick (R1.9) but cannot move a
/// loading model's active placement.
#[test]
fn a_loading_model_keeps_its_active_placement_when_its_card_is_held() {
    let mut driver = driver_co();
    let (d, d_replica, placements) = placed(&mut driver, "D", &[&[0], &[1]]);
    let held = placements[0];
    let generation = driver.core().next_generation();
    let op = driver.core().next_op();
    // D is loading on its active placement: op in flight, choice standing.
    let deadline = driver.now() + OP_DEADLINE;
    driver.core_mut().ops.insert(
        op,
        Op {
            target: d_replica,
            kind: OpKind::Load,
            deadline,
        },
    );
    engine_state(
        &mut driver,
        d_replica,
        ReplicaState::Loading {
            op,
            placement: Some(held),
            generation,
            pid: None,
            kind: flowtilla_router::core::types::LoadKind::Weights,
        },
    );
    driver.core_mut().models.get_mut(&d).expect("the model").active = Some(held);
    driver.core_mut().choice.insert(d, held);
    // The card gets reserved under the load. The drain waits for it (R2.3: an
    // engine loading on one of the hold's cards holds the drain back - landing
    // over it would put a resident on a card that is no longer the router's,
    // invariant I4), so the hold stands `booked` and the placement is kept.
    reserve(&mut driver, &[0], "x", None);
    let booked = hold_on_card(&driver, 0);
    assert_eq!(
        driver.core().models.get(&d).expect("the model").active,
        Some(held),
        "a loading model keeps its active placement while its card is held (F6)"
    );
    assert_eq!(
        driver.core().holds.get(&booked).expect("the hold").state,
        HoldState::Booked,
        "the drain waited for the load under way"
    );
    // The load lands on the placement it stood on - and the pass that answer ends
    // with is the drain's: D is now a resident on a card the hold holds, so R2.4
    // step 2 ends it for the hold, on the placement the load landed on.
    driver.complete_op(op, Ok(OpResult::Loaded { measured_mib: None }));
    match driver.core().replicas.get(&d_replica).map(|entry| &entry.state) {
        Some(ReplicaState::Unloading { placement, .. }) => {
            assert_eq!(*placement, Some(held), "the drain ended D where its load landed");
        }
        other => panic!("the load did not land on the placement it stood on: {other:?}"),
    }
    assert_eq!(
        driver.core().holds.get(&booked).expect("the hold").state,
        HoldState::Draining,
        "the hold is draining the resident its card took (R2.4)"
    );
}
