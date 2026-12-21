//! Card holds, the booking half at Core level (task 9a): the reserve checks in
//! the Python's order (rule R2.2), the booking of a hold and its preload turn
//! (R2.3, only as far as booking), the held answer window (R2.5) and the release
//! (R2.6).
//!
//! Python: `serve/tests/test_router.py` classes `CardReserve` and
//! `ReserveNonCoResident`, ported without HTTP. A reserve is an
//! `Event::Reserve`, its answer the `Reply::Reserved` effect; a release is an
//! `Event::Release` answered by `Reply::Released`; a pid's liveness arrives as
//! `Event::PidLiveness`; time passes by the driver's clock jump.
//!
//! The drain (task 9b, rule R2.4) is ported in `tests/holds_drain.rs`, and it
//! changes what the booking half answers: a hold with nothing standing on its
//! cards lands `Resident` in the pass the reserve's event ends with, so its POST
//! gets the 200 `ok` the Python asserts, while a hold whose cards a model stands
//! on waits behind that model's running turn and answers `pending` at the
//! window's end. A hold the booking's own checks refuse books nothing, as before,
//! and one whose pid has not been read is not drained yet (R2.2 step 6: the
//! reading comes before the booking stands). The engine without `unload` of the
//! Python is at Core level a replica in `ReplicaState::Stuck`, the one state
//! that says the engine cannot be ended (the capability bit is not a Core
//! field yet).

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::collections::BTreeSet;

use flowtilla_hw::hardware::PidIdentity;
use flowtilla_router::bounds::{HOLD_ANSWER_S, QUEUE_DEADLINE};
use flowtilla_router::core::state::{Config, Model, Placement, Replica};
use flowtilla_router::core::types::{
    Card, Cards, Effect, Event, Generation, Hold, HoldId, HoldState, ModelId, Need, OpId, OpResult, Release, ReplicaId,
    ReplicaState, Reply, Reserve, ReserveAnswer, Turn, TurnId, TurnKind, TurnState,
};
use flowtilla_router::driver::Driver;
use flowtilla_router::holds::{hold_to, IllegalHoldMove};

/// A driver over a co-resident core (R2.2 step 5 needs it on).
fn driver_co() -> Driver {
    Driver::new(Config {
        co_resident: true,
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

/// The `Reply::Released`s an effect list carries, in order (R2.6).
fn released(effects: &[Effect]) -> Vec<(Vec<Card>, Option<String>)> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::Reply(Reply::Released { cards, held_by }) => Some((cards.clone(), held_by.clone())),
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

/// Whether any effect started an engine operation: a refused or a released
/// reserve must have drained nothing.
fn started_any_op(effects: &[Effect]) -> bool {
    effects.iter().any(|effect| matches!(effect, Effect::StartOp { .. }))
}

/// The id of the (one) hold standing for `card`, when one does.
fn hold_on(driver: &Driver, card: Card) -> HoldId {
    *driver
        .core()
        .holds
        .iter()
        .find(|(_, hold)| hold.cards.contains(&card))
        .expect("the card is held")
        .0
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

/// A pid liveness reading (R2.2 step 6): the actor's `PidProbe` answer.
fn liveness(driver: &mut Driver, pid: u32, start_time_ticks: u64, alive: bool) -> Vec<Effect> {
    driver.step(Event::PidLiveness {
        identity: PidIdentity { pid, start_time_ticks },
        alive,
    })
}

/// A POST /v1/cards release (R2.6).
fn release(driver: &mut Driver, cards: &[Card], holder: Option<&str>) -> Vec<Effect> {
    driver.step(Event::Release(Release {
        cards: cards.to_vec(),
        holder: holder.map(str::to_string),
    }))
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
    let core = driver.core_mut();
    core.models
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

/// A second engine for `model` on `cards` (P1): what a pool's replica is.
fn extra_replica(driver: &mut Driver, model: ModelId, cards: Cards, state: ReplicaState) -> ReplicaId {
    let replica = driver.core().next_replica();
    driver.core_mut().replicas.insert(
        replica,
        Replica {
            model,
            state,
            ram_need: Need::Unmeasured,
            size_bytes: None,
            cards,
        },
    );
    driver
        .core_mut()
        .models
        .get_mut(&model)
        .expect("the model")
        .replicas
        .push(replica);
    replica
}

/// A hold standing for `cards` in `state`, with its preload turn queued (H1,
/// R2.1, R2.3): what a booking leaves, for the tests that start from it.
fn hand_hold(driver: &mut Driver, cards: &[Card], holder: &str, state: HoldState) -> HoldId {
    let id = driver.core().next_hold();
    let model = driver.core().next_model();
    let turn = driver.core().next_turn();
    let now = driver.now();
    let deadline = now + QUEUE_DEADLINE;
    let held = Turn {
        model,
        kind: TurnKind::HoldTurn,
        holds: false,
        own_generation: false,
        state: TurnState::Queued { at: now, deadline },
        error: None,
        session: None,
        prefix: String::new(),
        live: None,
    };
    driver.core_mut().turns.insert(turn, held);
    driver.core_mut().queue.push_back(turn);
    driver.core_mut().holds.insert(
        id,
        Hold {
            model,
            holder: holder.to_string(),
            pid: None,
            cards: cards.iter().copied().collect(),
            state,
            reason: None,
            turn,
            drain: None,
            until: None,
        },
    );
    id
}

/// The request-ended lease helper (T11): the engine released the request, so
/// its turn leaves.
fn end_turn(driver: &mut Driver, turn: TurnId) -> Vec<Effect> {
    let (replica, generation) = match &driver.core().turns.get(&turn).expect("the turn").state {
        TurnState::Running { replica, generation } => (*replica, *generation),
        TurnState::Queued { .. } | TurnState::Failed | TurnState::Left => panic!("turn {turn:?} is not running"),
    };
    driver.step(Event::RequestEnded {
        turn,
        replica,
        generation,
        summary: None,
    })
}

/// The reserve unloads the model on the card: the drain ends B's engine (R2.4
/// step 2), the hold lands `Resident` once it is out (step 3), and the POST
/// answers the 200 `ok` the Python asserts.
///
/// Python: tests/test_router.py::CardReserve::test_reserve_unloads_the_model_on_the_card
/// adapted: the Python's `("end", "B")` is the `Unload` the drain opens and the
/// `OpDone` that answers it, and `state()[1]["residents"] == []` reads as B out
/// of `residents` with the hold standing for the card. A card nothing stands on
/// takes the same path with no olds, and lands in the pass the reserve ends with.
#[test]
fn a_reserve_unloads_the_model_on_the_card() {
    let mut driver = driver_co();
    let (b, b_replica) = resident(&mut driver, "B", Some(BTreeSet::from([1])));
    let effects = reserve(&mut driver, &[1], "seedvr2", None);
    // R2.2 step 10: the hold and its preload turn, queued like any model's (R2.3).
    assert_eq!(driver.core().holds.len(), 1);
    let hold = *driver
        .core()
        .holds
        .iter()
        .find(|(_, hold)| hold.cards.contains(&1))
        .expect("the booked hold")
        .0;
    let booked = driver.core().holds.get(&hold).expect("the hold");
    assert_eq!(booked.holder, "seedvr2");
    assert_eq!(booked.cards, BTreeSet::from([1]));
    assert_eq!(
        booked.state,
        HoldState::Draining,
        "the worker committed to the drain (R2.3)"
    );
    let turn = booked.turn;
    assert!(
        driver.core().queue.contains(&turn),
        "its preload turn waits in the queue (R2.3)"
    );
    let entry = driver.core().turns.get(&turn).expect("the turn");
    assert_eq!(entry.kind, TurnKind::HoldTurn);
    assert!(!entry.holds);
    assert_eq!(reserved_by(&driver, 1).as_deref(), Some("seedvr2"));
    // R2.4 step 2: B's engine is being ended for the hold, and the POST waits.
    assert!(started_any_op(&effects), "the drain opened B's ending");
    assert!(reserved(&effects).is_empty(), "the answer waits for the hold (R2.5)");
    let op = *driver
        .core()
        .ops
        .iter()
        .find(|(_, record)| record.target == b_replica)
        .expect("the ending is booked")
        .0;
    driver.complete_op(op, Ok(OpResult::Done));
    // Step 3: B is out, so the hold holds its cards and the POST answers 200 ok.
    assert!(!driver.core().residents.contains(&b), "B is off the card");
    assert_eq!(
        driver.core().holds.get(&hold).expect("the hold").state,
        HoldState::Resident
    );
    assert_eq!(
        reserved(driver.effects()),
        vec![(hold, ReserveAnswer::Ok)],
        "the Python's 200 ok"
    );
    assert_eq!(reserved_by(&driver, 1).as_deref(), Some("seedvr2"));
}

/// A resident whose cards are unknown is an old the hold ends: `_clash` answers
/// `True` when either side is unknown, so the drain opens its ending and waits.
///
/// Python: `Router._swap` picks its olds with `_conflict` (`serve/router.py`
/// L1520-1521, a hold itself never an old), and `_conflict` is `_clash`
/// (L553-555, L100-102): two sets of cards cannot be held together when they
/// intersect **or when either is unknown**. Against a hold on `frozenset({1})` the
/// goldens are unknown `True`, `{1}` `True`, `{0, 1}` `True`, `{0}` `False`, `{}`
/// `False`; the `{0}` row is `a_reserve_leaves_a_resident_beside_the_card_alone` and
/// the `{1}` row is `a_reserve_unloads_the_model_on_the_card`. `_holds` (L1330-1333: unknown =
/// on no card) is a DIFFERENT rule - Python reads it only for `_cannot_end` and the
/// parked copies' `_holds_own`, never for the drain's olds.
#[test]
fn a_reserve_drains_a_resident_whose_cards_are_unknown() {
    let mut driver = driver_co();
    let (b, b_replica) = resident(&mut driver, "B", None);
    let effects = reserve(&mut driver, &[1], "seedvr2", None);
    let hold = hold_on(&driver, 1);
    assert!(
        started_any_op(&effects),
        "unknown cards clash with the hold, so the drain opened B's ending"
    );
    assert!(reserved(&effects).is_empty(), "the answer waits for the hold (R2.5)");
    let op = *driver
        .core()
        .ops
        .iter()
        .find(|(_, record)| record.target == b_replica)
        .expect("the ending is booked")
        .0;
    driver.complete_op(op, Ok(OpResult::Done));
    assert!(!driver.core().residents.contains(&b), "B is out: `_clash` ended it");
    assert_eq!(
        driver.core().holds.get(&hold).expect("the hold").state,
        HoldState::Resident
    );
    assert_eq!(
        reserved(driver.effects()),
        vec![(hold, ReserveAnswer::Ok)],
        "the Python's 200 ok"
    );
}

/// A resident beside the card is left alone: `{0}` does not meet `{1}` and neither
/// side is unknown, so `_clash` is `False` and the hold lands in the same pass.
///
/// Python: `Router._swap`'s olds (`serve/router.py` L1520-1521) through `_conflict`
/// and `_clash` (L553-555, L100-102) - the `{0}` row of the golden table in
/// `a_reserve_drains_a_resident_whose_cards_are_unknown`.
#[test]
fn a_reserve_leaves_a_resident_beside_the_card_alone() {
    let mut driver = driver_co();
    let (b, _b_replica) = resident(&mut driver, "B", Some(BTreeSet::from([0])));
    let effects = reserve(&mut driver, &[1], "seedvr2", None);
    let hold = hold_on(&driver, 1);
    assert!(
        !started_any_op(&effects),
        "no old stands on card 1, so nothing is ended"
    );
    assert_eq!(
        driver.core().holds.get(&hold).expect("the hold").state,
        HoldState::Resident,
        "the hold landed in the pass the reserve's event ends with"
    );
    assert!(driver.core().residents.contains(&b), "B keeps its card");
    assert_eq!(
        reserved(&effects),
        vec![(hold, ReserveAnswer::Ok)],
        "the Python's 200 ok"
    );
}

/// A holder that has already exited keeps no cards: the reserve is refused and
/// nothing is booked, and the card is still free for the next reserve.
///
/// Python: tests/test_router.py::CardReserve::test_a_reserve_with_a_pid_that_has_exited_is_400
#[test]
fn a_reserve_with_a_pid_that_has_exited_answers_invalid_and_books_nothing() {
    let mut driver = driver_co();
    let effects = reserve(&mut driver, &[1], "seedvr2", Some(4242));
    assert!(
        reserved(&effects).is_empty(),
        "the answer waits for the liveness reading"
    );
    let effects = liveness(&mut driver, 4242, 7, false);
    let answers = reserved(&effects);
    assert_eq!(answers.len(), 1, "the POST answers once the probe is in: {effects:?}");
    assert_eq!(
        answers[0].1,
        ReserveAnswer::Invalid {
            message: "pid 4242 is not running".to_string()
        }
    );
    assert!(driver.core().holds.is_empty(), "a 400 books nothing");
    assert!(driver.core().queue.is_empty(), "and leaves no turn behind");
    assert!(driver.core().pending.is_empty());
    assert_eq!(reserved_by(&driver, 1), None);
    // the card is still free: a later reserve takes it (Python: 200 ok, here pending: 9b)
    reserve(&mut driver, &[1], "seedvr2", None);
    assert_eq!(driver.core().holds.len(), 1);
    assert_eq!(reserved_by(&driver, 1).as_deref(), Some("seedvr2"));
}

/// A pid the probe says is gone is refused before anything is booked.
///
/// Python: tests/test_router.py::CardReserve::test_a_reserve_with_a_pid_psutil_says_is_not_running_is_400
/// adapted: at Core level `psutil.pid_exists` says gone and the process exited
/// are the one liveness input, so this is the same path as the exited pid.
#[test]
fn a_reserve_with_a_pid_the_probe_cannot_see_answers_invalid() {
    let mut driver = driver_co();
    reserve(&mut driver, &[1], "seedvr2", Some(4321));
    let effects = liveness(&mut driver, 4321, 1, false);
    let answers = reserved(&effects);
    assert_eq!(answers.len(), 1);
    assert_eq!(
        answers[0].1,
        ReserveAnswer::Invalid {
            message: "pid 4321 is not running".to_string()
        }
    );
    assert!(driver.core().holds.is_empty(), "nothing booked (FIX-11 D)");
    assert_eq!(reserved_by(&driver, 1), None);
}

/// A pid that is not a positive whole number is a 400 and books nothing.
///
/// Python: tests/test_router.py::CardReserve::test_a_bad_pid_is_400
/// adapted: the body-shape refusals (`"4242"`, 1.5, true, null, negative) are
/// the HTTP layer's (6b); the one bad pid the typed `Reserve` event can carry
/// is 0, which is no process.
#[test]
fn a_reserve_with_a_zero_pid_is_refused() {
    let mut driver = driver_co();
    let effects = reserve(&mut driver, &[1], "seedvr2", Some(0));
    let answers = reserved(&effects);
    assert_eq!(answers.len(), 1);
    assert!(
        matches!(&answers[0].1, ReserveAnswer::Invalid { message } if message.contains("pid")),
        "{:?}",
        answers[0].1
    );
    assert!(driver.core().holds.is_empty());
    assert!(driver.core().pending.is_empty());
    assert_eq!(reserved_by(&driver, 1), None);
}

/// While the server's own sleep control is active a reserve answers 409 and
/// books nothing; the gate sits before the stuck scan (the Python raises
/// `ModelBusy` before it computes `stuck`).
///
/// Python: tests/test_router.py::CardReserve::test_a_reserve_during_the_server_s_sleep_control_answers_409
#[test]
fn a_reserve_during_the_sleep_control_answers_model_busy() {
    let mut driver = driver_co();
    // a model that cannot be ended stands on card 1 too: the sleep answer wins.
    let (_model, replica) = resident(&mut driver, "B", Some(BTreeSet::from([1])));
    engine_state(
        &mut driver,
        replica,
        ReplicaState::Stuck {
            pid: 99,
            generation: Generation(7),
        },
    );
    driver.core_mut().sleep.op = Some(OpId(999)); // the ownership transition is under way (E1)
    let effects = reserve(&mut driver, &[1], "seedvr2", None);
    let answers = reserved(&effects);
    assert_eq!(answers.len(), 1);
    assert_eq!(
        answers[0].1,
        ReserveAnswer::ModelBusy {
            message: "GPU control is held; POST /wake before reserving cards".to_string()
        }
    );
    assert!(driver.core().holds.is_empty(), "a 409 books nothing (FIX-11 E)");
    assert_eq!(reserved_by(&driver, 1), None);
    assert_eq!(driver.core().residents.len(), 1, "the model keeps its card");
}

/// The sleep gate sits right before the booking: an ownership transition that
/// starts while the reserve is in flight (past the pid check) is seen and the
/// reserve books nothing.
///
/// Python: tests/test_router.py::CardReserve::test_a_reserve_racing_a_sleep_control_transition_books_nothing
#[test]
fn a_reserve_racing_a_sleep_control_transition_books_nothing() {
    let mut driver = driver_co();
    let effects = reserve(&mut driver, &[1], "seedvr2", Some(5));
    assert!(reserved(&effects).is_empty(), "the reserve waits behind the pid check");
    // the transition starts under the loop, the way the probe flip does,
    // and then the probe says the holder runs.
    driver.core_mut().sleep.op = Some(OpId(999));
    let effects = liveness(&mut driver, 5, 1, true);
    let answers = reserved(&effects);
    assert_eq!(answers.len(), 1);
    assert!(
        matches!(&answers[0].1, ReserveAnswer::ModelBusy { .. }),
        "{:?}",
        answers[0].1
    );
    assert!(driver.core().holds.is_empty(), "nothing booked (FIX-12 D)");
    assert!(driver.core().queue.is_empty());
    assert!(driver.core().pending.is_empty());
    assert_eq!(reserved_by(&driver, 1), None);
}

/// Reserved cards need the co-resident server option: with it off the reserve
/// is a 400, before the pid and every other check.
///
/// Python: tests/test_router.py::ReserveNonCoResident::test_a_reserve_with_co_resident_off_is_400
#[test]
fn a_reserve_with_co_resident_off_is_refused() {
    let mut driver = Driver::new(Config::default()); // co-resident off
    let effects = reserve(&mut driver, &[1], "seedvr2", Some(4242));
    let answers = reserved(&effects);
    assert_eq!(answers.len(), 1);
    assert_eq!(
        answers[0].1,
        ReserveAnswer::Invalid {
            message: "reserved cards need the co-resident server option".to_string()
        },
        "step 5 before step 6: not even the pid is probed"
    );
    assert!(driver.core().holds.is_empty());
    assert!(driver.core().pending.is_empty());
    assert_eq!(reserved_by(&driver, 1), None);
}

/// A reserve on the card a model runs on, with co-resident off, is a 400 and
/// changes nothing: the model keeps its card and the server serves on.
///
/// Python: tests/test_router.py::ReserveNonCoResident::test_a_reserve_on_the_card_a_model_runs_on_is_400_and_changes_nothing
#[test]
fn a_reserve_on_a_non_co_resident_server_changes_nothing() {
    let mut driver = Driver::new(Config::default());
    let (model, _replica) = resident(&mut driver, "B", Some(BTreeSet::from([1])));
    let turn = driver.join(model); // the chat: granted at once, B is current (T3)
    let effects = reserve(&mut driver, &[1], "seedvr2", None);
    let answers = reserved(&effects);
    assert_eq!(answers.len(), 1);
    assert!(
        matches!(&answers[0].1, ReserveAnswer::Invalid { message } if message.contains("co-resident")),
        "{:?}",
        answers[0].1
    );
    assert!(driver.core().holds.is_empty());
    assert!(driver.core().residents.contains(&model), "B keeps the card");
    let next = driver.join(model); // and the server serves on
    assert!(
        matches!(
            driver.core().turns.get(&next).expect("the turn").state,
            TurnState::Running { .. }
        ),
        "the next request of the current model is served"
    );
    end_turn(&mut driver, next);
    end_turn(&mut driver, turn);
}

/// A refused reserve does not hang the server: the turn that runs stays
/// running, the next request is answered, and nothing waits.
///
/// Python: tests/test_router.py::ReserveNonCoResident::test_a_refused_reserve_does_not_hang_the_server
#[test]
fn a_refused_reserve_does_not_hang_the_server() {
    let mut driver = Driver::new(Config::default());
    let (model, _replica) = resident(&mut driver, "B", Some(BTreeSet::from([1])));
    let running = driver.join(model); // the engine is held on this request
    let effects = reserve(&mut driver, &[1], "x", None);
    let answers = reserved(&effects);
    assert_eq!(answers.len(), 1);
    assert!(matches!(&answers[0].1, ReserveAnswer::Invalid { .. }));
    let second = driver.join(model); // B's next turn goes in behind the running one
    assert!(
        matches!(
            driver.core().turns.get(&second).expect("turn").state,
            TurnState::Running { .. }
        ),
        "the second request is answered at once, never hung"
    );
    assert!(driver.core().pending.is_empty());
    end_turn(&mut driver, second);
    end_turn(&mut driver, running);
}

/// A reserve is all or nothing: one card another holder stands for refuses the
/// whole reserve and books nothing for the new holder.
///
/// Python: tests/test_router.py::CardReserve::test_a_reserve_over_another_holder_s_card_books_nothing
/// adapted: x's first reserve answers the 200 `ok` the Python asserts - nothing
/// stood on card 1, so the drain landed the hold in the pass the reserve's event
/// ends with - and the refusal half is as written.
#[test]
fn an_overlapping_reserve_of_another_holder_books_nothing() {
    let mut driver = driver_co();
    let effects = reserve(&mut driver, &[1], "x", None);
    let x = hold_on(&driver, 1);
    assert_eq!(
        reserved(&effects),
        vec![(x, ReserveAnswer::Ok)],
        "x takes card 1: the Python's 200 ok"
    );
    let effects = reserve(&mut driver, &[0, 1], "y", None);
    let answers = reserved(&effects);
    assert_eq!(answers.len(), 1);
    assert_eq!(answers[0].1, ReserveAnswer::Held("x".to_string()));
    let holds: Vec<(String, Vec<Card>)> = driver
        .core()
        .holds
        .values()
        .map(|hold| (hold.holder.clone(), hold.cards.iter().copied().collect()))
        .collect();
    assert_eq!(holds, vec![("x".to_string(), vec![1])], "nothing booked for y");
    assert_eq!(reserved_by(&driver, 0), None);
    assert_eq!(reserved_by(&driver, 1).as_deref(), Some("x"));
}

/// The same holder reserving cards it already holds with a pid: every covering
/// hold takes the pid, so the older cards do not outlive the job.
///
/// Python: tests/test_router.py::CardReserve::test_a_reserve_that_extends_its_own_cards_takes_the_pid_to_all_of_them
/// adapted: the reaping when the holder exits is 9d; here the extension
/// stands for both cards and every covering hold carries the pid.
#[test]
fn an_extending_reserve_takes_the_pid_to_all_its_holds() {
    let mut driver = driver_co();
    let effects = reserve(&mut driver, &[1], "job", None);
    let first = hold_on(&driver, 1);
    assert_eq!(
        reserved(&effects),
        vec![(first, ReserveAnswer::Ok)],
        "card 1: no pid yet, and nothing stood on it, so the drain landed it"
    );
    reserve(&mut driver, &[0, 1], "job", Some(7)); // extended: both cards for the job
    let mut stamped: Vec<Option<u32>> = driver
        .core()
        .holds
        .values()
        .map(|hold| hold.pid.map(|identity| identity.pid))
        .collect();
    stamped.sort();
    assert_eq!(
        stamped,
        vec![Some(7), Some(7)],
        "every covering hold takes the pid at the booking, before the reading (R2.2 step 10, FIX-10 E)"
    );
    liveness(&mut driver, 7, 3, true);
    let mut taken: Vec<(Vec<Card>, Option<u32>)> = driver
        .core()
        .holds
        .values()
        .map(|hold| {
            (
                hold.cards.iter().copied().collect(),
                hold.pid.map(|identity| identity.pid),
            )
        })
        .collect();
    taken.sort();
    assert_eq!(
        taken,
        vec![(vec![0], Some(7)), (vec![1], Some(7))],
        "both holds take the pid (FIX-10 E)"
    );
    assert_eq!(reserved_by(&driver, 0).as_deref(), Some("job"));
    assert_eq!(reserved_by(&driver, 1).as_deref(), Some("job"));
}

/// A repeat of a resident hold's own cards takes the pid and answers at once;
/// the idle worker's pid watching and the reap are 9d's.
///
/// Python: tests/test_router.py::CardReserve::test_a_repeat_reserve_with_a_pid_wakes_the_idle_worker
/// adapted: the hold is hand-built `resident` (its load is 9b's); the repeat
/// answers `ok` because all covering holds are resident.
#[test]
fn a_repeat_reserve_takes_the_pid_and_answers_ok() {
    let mut driver = driver_co();
    let id = hand_hold(&mut driver, &[1], "job", HoldState::Resident);
    let model = driver.core().holds.get(&id).expect("the hold").model;
    driver.core_mut().residents.push(model);
    let effects = reserve(&mut driver, &[1], "job", Some(7));
    assert!(
        reserved(&effects).is_empty(),
        "the repeat waits for its pid's reading (R2.2 step 6)"
    );
    let taken = driver.core().holds.get(&id).expect("the hold").pid;
    assert_eq!(
        taken.map(|identity| identity.pid),
        Some(7),
        "the same hold takes the pid"
    );
    let effects = liveness(&mut driver, 7, 3, true);
    let answers = reserved(&effects);
    assert_eq!(answers.len(), 1);
    assert_eq!(
        answers[0].1,
        ReserveAnswer::Ok,
        "all covering holds are resident (R2.2 step 11)"
    );
    assert_eq!(answers[0].0, id, "the answer names the covering hold");
    assert_eq!(
        driver.core().holds.get(&id).expect("the hold").pid,
        Some(PidIdentity {
            pid: 7,
            start_time_ticks: 3
        }),
        "the liveness reading makes it the hold's identity"
    );
}

/// A reserve's pid goes only on the hold it books: two jobs of one holder keep
/// their own pids.
///
/// Python: tests/test_router.py::CardReserve::test_a_pid_goes_only_on_the_hold_it_belongs_to
/// adapted: the reaping of the exited job is 9d; here each hold keeps its own
/// pid and the second reserve touches neither the first hold nor its pid.
#[test]
fn a_pid_goes_only_on_the_hold_it_belongs_to() {
    let mut driver = driver_co();
    reserve(&mut driver, &[0], "bench", Some(111));
    liveness(&mut driver, 111, 1, true);
    reserve(&mut driver, &[1], "bench", Some(222));
    liveness(&mut driver, 222, 2, true);
    let mut pids: Vec<(Vec<Card>, u32)> = driver
        .core()
        .holds
        .values()
        .map(|hold| (hold.cards.iter().copied().collect(), hold.pid.expect("a pid").pid))
        .collect();
    pids.sort();
    assert_eq!(
        pids,
        vec![(vec![0], 111), (vec![1], 222)],
        "each job keeps its own pid (FIX-12 B)"
    );
    assert_eq!(reserved_by(&driver, 0).as_deref(), Some("bench"));
    assert_eq!(reserved_by(&driver, 1).as_deref(), Some("bench"));
}

/// A repeat that gives a different pid for a hold that already has a live one
/// is refused, naming the pid that holds it, and books nothing.
///
/// Python: tests/test_router.py::CardReserve::test_a_repeat_with_a_different_pid_answers_409
/// adapted: the first reserve answers the 200 `ok` the Python asserts, at the
/// reading that confirms its pid - the booking stands only then (R2.2 step 6),
/// and the pass that reading ends with drains the hold.
#[test]
fn a_repeat_with_a_different_pid_names_the_pid_that_holds_it() {
    let mut driver = driver_co();
    reserve(&mut driver, &[1], "bench", Some(111));
    let effects = liveness(&mut driver, 111, 1, true);
    let hold = hold_on(&driver, 1);
    assert_eq!(
        reserved(&effects),
        vec![(hold, ReserveAnswer::Ok)],
        "card 1: job 111 holds it (the Python's 200 ok)"
    );
    let effects = reserve(&mut driver, &[1], "bench", Some(222));
    let answers = reserved(&effects);
    assert_eq!(answers.len(), 1);
    assert_eq!(
        answers[0].1,
        ReserveAnswer::HeldPid(111),
        "refused, naming the live pid"
    );
    let holds: Vec<(String, u32)> = driver
        .core()
        .holds
        .values()
        .map(|hold| (hold.holder.clone(), hold.pid.expect("a pid").pid))
        .collect();
    assert_eq!(
        holds,
        vec![("bench".to_string(), 111)],
        "nothing booked, the old pid stays"
    );
    assert_eq!(reserved_by(&driver, 1).as_deref(), Some("bench"));
}

/// A model whose engine cannot be ended keeps its card: the answer is `stuck`
/// naming it, and the 409 books nothing.
///
/// Python: tests/test_router.py::CardReserve::test_a_reserve_that_cannot_end_a_model_answers_409_naming_it
/// adapted: the Python engine without `unload` is at Core level a replica in
/// `ReplicaState::Stuck`, the state that says the engine cannot be ended (the
/// capability bit is not a Core field yet).
#[test]
fn a_reserve_over_a_model_that_cannot_be_ended_answers_stuck() {
    let mut driver = driver_co();
    let (_model, replica) = resident(&mut driver, "B", Some(BTreeSet::from([1])));
    engine_state(
        &mut driver,
        replica,
        ReplicaState::Stuck {
            pid: 99,
            generation: Generation(7),
        },
    );
    let effects = reserve(&mut driver, &[1], "seedvr2", None);
    let answers = reserved(&effects);
    assert_eq!(answers.len(), 1);
    assert_eq!(
        answers[0].1,
        ReserveAnswer::Stuck(vec!["B".to_string()]),
        "the answer names the model (F8-3)"
    );
    assert!(driver.core().holds.is_empty(), "a 409 books nothing");
    assert_eq!(reserved_by(&driver, 1), None);
    assert_eq!(driver.core().residents.len(), 1, "the model is still on the card");
}

/// The stuck pre-check reads every replica of a pool, not only the primary's.
///
/// Python: tests/test_router.py::CardReserve::test_a_reserve_over_a_pool_replica_without_unload_answers_stuck
/// adapted: the replica without `unload` is again a `Stuck` one (see the
/// single-model port); here it is the replica on the reserved card, not the
/// primary.
#[test]
fn a_stuck_pool_replica_that_is_not_the_primary_answers_stuck() {
    let mut driver = driver_co();
    let (model, _primary) = resident(&mut driver, "E", Some(BTreeSet::from([0])));
    extra_replica(
        &mut driver,
        model,
        Some(BTreeSet::from([1])),
        ReplicaState::Stuck {
            pid: 98,
            generation: Generation(7),
        },
    );
    let effects = reserve(&mut driver, &[1], "seedvr2", None);
    let answers = reserved(&effects);
    assert_eq!(answers.len(), 1);
    assert_eq!(
        answers[0].1,
        ReserveAnswer::Stuck(vec!["E".to_string()]),
        "the pool is named (FIX-12 E)"
    );
    assert!(driver.core().holds.is_empty(), "the 409 books nothing");
    assert_eq!(reserved_by(&driver, 1), None);
}

/// A release gives the card back: the hold goes and the card is the router's
/// again.
///
/// Python: tests/test_router.py::CardReserve::test_release_gives_the_card_back
/// adapted: the model re-placement halves are the scheduling run's; at Core
/// level: book, then release, and no hold stands for the card. The reserve
/// answers the 200 `ok` the Python asserts - nothing stood on card 1.
#[test]
fn a_release_gives_the_card_back() {
    let mut driver = driver_co();
    let effects = reserve(&mut driver, &[1], "seedvr2", None);
    let hold = hold_on(&driver, 1);
    assert_eq!(
        reserved(&effects),
        vec![(hold, ReserveAnswer::Ok)],
        "the Python's 200 ok"
    );
    assert_eq!(reserved_by(&driver, 1).as_deref(), Some("seedvr2"));
    let effects = release(&mut driver, &[1], None);
    assert_eq!(released(&effects), vec![(vec![1], None)]);
    assert!(driver.core().holds.is_empty());
    assert_eq!(reserved_by(&driver, 1), None);
}

/// A release cancels a pending reservation and drains nothing: the model whose
/// card was being waited for keeps running.
///
/// Python: tests/test_router.py::CardReserve::test_a_release_cancels_a_pending_reservation
#[test]
fn a_release_cancels_a_pending_reservation() {
    let mut driver = driver_co();
    let (model, _replica) = resident(&mut driver, "B", Some(BTreeSet::from([1])));
    let turn = driver.join(model); // a running turn holds the hold back
    let _ = driver.advance(HOLD_ANSWER_S); // the POST answered 202 pending
    let effects = release(&mut driver, &[1], None);
    assert_eq!(released(&effects), vec![(vec![1], None)]);
    let holds: Vec<&str> = driver
        .core()
        .holds
        .values()
        .filter(|hold| hold.cards.contains(&1))
        .map(|hold| hold.holder.as_str())
        .collect();
    assert!(holds.is_empty(), "the reservation is over: no hold stands for card 1");
    assert!(
        driver.core().residents.contains(&model),
        "B was not unloaded for a free card"
    );
    assert!(!started_any_op(driver.effects()), "nothing drained (R2.6)");
    end_turn(&mut driver, turn);
}

/// A partial release of a multi-card hold leaves it on the card it keeps and
/// drains nothing for the card that went.
///
/// Python: tests/test_router.py::CardReserve::test_a_partial_release_keeps_the_other_card_held_and_drains_nothing
/// adapted: the running turn is on the current model B, so the reserve is held
/// back behind it (R2.3) and answers `pending`. The release drains nothing for
/// the card that went - B's engine is never touched - and the hold it keeps is
/// now draining the card it kept: A stands on card 0 and has no running turn, so
/// R2.4 step 2 opens A's ending. The Python's last wait is A out of `residents`
/// once that drain runs.
#[test]
fn a_partial_release_keeps_the_other_card_held() {
    let mut driver = driver_co();
    let (_a, _ra) = resident(&mut driver, "A", Some(BTreeSet::from([0])));
    let (b, rb) = resident(&mut driver, "B", Some(BTreeSet::from([1])));
    let _running = driver.join(b); // a turn runs on the held card, as in the Python
    reserve(&mut driver, &[0, 1], "x", None);
    let effects = driver.advance(HOLD_ANSWER_S);
    assert_eq!(reserved(&effects)[0].1, ReserveAnswer::Pending);
    let effects = release(&mut driver, &[1], None);
    assert_eq!(released(&effects), vec![(vec![1], None)]);
    let holds: Vec<(Vec<Card>, &HoldState)> = driver
        .core()
        .holds
        .values()
        .map(|hold| (hold.cards.iter().copied().collect(), &hold.state))
        .collect();
    assert_eq!(holds, vec![(vec![0], &HoldState::Draining)], "the hold keeps card 0");
    assert_eq!(reserved_by(&driver, 0).as_deref(), Some("x"));
    assert_eq!(reserved_by(&driver, 1), None);
    assert!(
        !driver.core().ops.values().any(|record| record.target == rb),
        "B was never drained for the freed card"
    );
    assert!(driver.core().residents.contains(&b), "B is still on its card");
}

/// A release that names a holder frees only holds of that holder: a named card
/// held by another holder answers held, naming them, and frees nothing.
///
/// Python: tests/test_router.py::CardReserve::test_a_release_naming_a_holder_refuses_a_card_of_another
/// adapted: the `reserved_by` field of the 409 is the `held_by` of the Reply
/// (the HTTP body is 6b's).
#[test]
fn a_release_naming_a_holder_refuses_another_holder_s_card() {
    let mut driver = driver_co();
    reserve(&mut driver, &[0], "seedvr2", None);
    let effects = release(&mut driver, &[0], Some("someone-else"));
    assert_eq!(
        released(&effects),
        vec![(vec![0], Some("seedvr2".to_string()))],
        "the 409 names the holder that stands for the card (FIX-12 C)"
    );
    assert_eq!(reserved_by(&driver, 0).as_deref(), Some("seedvr2"), "nothing was freed");
    let holds: Vec<(String, Vec<Card>)> = driver
        .core()
        .holds
        .values()
        .map(|hold| (hold.holder.clone(), hold.cards.iter().copied().collect()))
        .collect();
    assert_eq!(holds, vec![("seedvr2".to_string(), vec![0])]);
}

/// A release with no holder field is the operator's and frees any hold.
///
/// Python: tests/test_router.py::CardReserve::test_a_release_without_a_holder_frees_any_hold
/// adapted: the holder-that-is-not-a-name 400s are the HTTP layer's (6b): the
/// Core event's holder field is typed.
#[test]
fn a_release_without_a_holder_frees_any_hold() {
    let mut driver = driver_co();
    reserve(&mut driver, &[0], "seedvr2", None);
    let effects = release(&mut driver, &[0], None);
    assert_eq!(released(&effects), vec![(vec![0], None)]);
    assert!(driver.core().holds.is_empty());
    assert_eq!(reserved_by(&driver, 0), None);
}

/// A hold released while its reserve waits is not a success: the reserve
/// answers released, and the card is free.
///
/// Python: tests/test_router.py::CardReserve::test_a_reserve_whose_hold_is_released_while_it_waits_answers_409
#[test]
fn a_reserve_released_while_it_waits_answers_released() {
    let mut driver = driver_co();
    let (model, _replica) = resident(&mut driver, "B", Some(BTreeSet::from([1])));
    let turn = driver.join(model); // a running turn holds the hold back
    reserve(&mut driver, &[1], "seedvr2", None); // booked: it waits, the answer is still owed
    let effects = release(&mut driver, &[1], Some("seedvr2"));
    let answers = reserved(&effects);
    assert_eq!(answers.len(), 1, "the waiting reserve answers once its hold goes");
    assert_eq!(answers[0].1, ReserveAnswer::Released("released".to_string()));
    assert_eq!(released(&effects), vec![(vec![1], None)]);
    assert_eq!(reserved_by(&driver, 1), None, "the card is free (FIX-12 A)");
    end_turn(&mut driver, turn);
}

/// A reserve clears the picks whose placement touches its fresh cards: a card
/// of the pick is held, so the model picks again.
///
/// Python: tests/test_router.py::CardReserve::test_a_chosen_placement_does_not_outlive_the_card_it_was_chosen_on
/// adapted: the booking half only (R2.2 step 10): the re-pick behind
/// `_placement_of` is the scheduling run's.
#[test]
fn a_reserve_ends_the_picks_touching_its_cards() {
    let mut driver = driver_co();
    let (a, _ra) = resident(&mut driver, "A", Some(BTreeSet::from([1])));
    let running = driver.join(a); // a running turn keeps the pass from swapping to C
                                  // C is chosen onto card 0 with a turn of its own queued (F7, R1.9).
    let c = driver.core().next_model();
    let c_replica = driver.core().next_replica();
    let placement = driver.core().next_placement();
    driver.core_mut().placements.insert(
        placement,
        Placement {
            group: 0,
            cards: Some(BTreeSet::from([0])),
            gpu_mode: None,
        },
    );
    driver.core_mut().replicas.insert(
        c_replica,
        Replica {
            model: c,
            state: ReplicaState::Cold,
            ram_need: Need::Unmeasured,
            size_bytes: None,
            cards: None,
        },
    );
    let core = driver.core_mut();
    core.models
        .insert(c, Model::new("C".to_string(), vec![c_replica], vec![placement]));
    driver.core_mut().choice.insert(c, placement);
    let now = driver.now();
    let c_turn = driver.core().next_turn();
    driver.core_mut().turns.insert(
        c_turn,
        Turn {
            model: c,
            kind: TurnKind::Request,
            holds: true,
            own_generation: false,
            state: TurnState::Queued {
                at: now,
                deadline: now + QUEUE_DEADLINE,
            },
            error: None,
            session: None,
            prefix: String::new(),
            live: None,
        },
    );
    driver.core_mut().queue.push_back(c_turn);
    // card 0 is reserved: C's pick must not outlive it.
    reserve(&mut driver, &[0], "seedvr2", None);
    assert!(
        !driver.core().choice.contains_key(&c),
        "the pick on the held card is gone"
    );
    assert_eq!(reserved_by(&driver, 0).as_deref(), Some("seedvr2"));
    end_turn(&mut driver, running);
}

/// The one setter of a hold's state: a move out of the allowed table is an
/// error, the first terminal wins the race, and a terminal move takes the
/// books with it in the same step.
///
/// Python: tests/test_router.py::CardHoldReview::test_an_illegal_hold_move_asserts
/// adapted: the `AssertionError` is the `Err` the setter returns and the
/// queue/residents/`card_errors` books are read on the Core's records; the
/// racing terminal move is `test_a_release_and_a_reap_racing_leave_one_terminal_state`.
#[test]
fn an_illegal_hold_move_is_refused_and_the_first_terminal_wins() {
    let mut driver = driver_co();
    let id = hand_hold(&mut driver, &[1], "x", HoldState::Booked);
    let mut replies: Vec<Effect> = Vec::new();
    // booked -> resident is not in the table: the move is refused, state kept.
    let moved = hold_to(driver.core_mut(), id, HoldState::Resident, None, &mut replies);
    assert!(
        matches!(moved, Err(IllegalHoldMove { .. })),
        "an illegal move is an error (R2.1)"
    );
    assert_eq!(driver.core().holds.get(&id).expect("the hold").state, HoldState::Booked);
    // booked -> draining is allowed and is not terminal: the books stay.
    assert_eq!(
        hold_to(driver.core_mut(), id, HoldState::Draining, None, &mut replies),
        Ok(true)
    );
    assert_eq!(
        driver.core().holds.get(&id).expect("the hold").state,
        HoldState::Draining
    );
    // the first terminal wins; the second is a no-op, not an error.
    let turn = driver.core().holds.get(&id).expect("the hold").turn;
    assert_eq!(
        hold_to(driver.core_mut(), id, HoldState::Released, None, &mut replies),
        Ok(true)
    );
    assert!(driver.core().holds.is_empty(), "a terminal hold leaves holds");
    assert!(!driver.core().queue.contains(&turn), "and its turn leaves the queue");
    assert_eq!(
        driver.core().turns.get(&turn).expect("the turn").state,
        TurnState::Left,
        "its turn is LEFT (R2.1)"
    );
    assert_eq!(
        hold_to(driver.core_mut(), id, HoldState::Reaped, None, &mut replies),
        Ok(false)
    );
    // a failed move stands its reason on its cards.
    let other = hand_hold(&mut driver, &[0, 1], "y", HoldState::Booked);
    assert_eq!(
        hold_to(
            driver.core_mut(),
            other,
            HoldState::Failed {
                reason: "no unload".to_string()
            },
            Some("no unload".to_string()),
            &mut replies
        ),
        Ok(true)
    );
    assert_eq!(driver.core().card_errors.get(&0).map(String::as_str), Some("no unload"));
    assert_eq!(driver.core().card_errors.get(&1).map(String::as_str), Some("no unload"));
    // a released resident fixes `current` with it.
    let res = hand_hold(&mut driver, &[1], "z", HoldState::Resident);
    let model = driver.core().holds.get(&res).expect("the hold").model;
    driver.core_mut().residents.push(model);
    driver.core_mut().current = Some(model);
    assert_eq!(
        hold_to(driver.core_mut(), res, HoldState::Released, None, &mut replies),
        Ok(true)
    );
    assert!(driver.core().residents.is_empty(), "the hold left the residents");
    assert_eq!(driver.core().current, None);
    assert!(replies.is_empty(), "a move with nothing waiting owes no answer");
}
