//! The turn books are reclaimed (review A1-1): a turn that has ended for good
//! (T1's terminal pair, `TurnState::Failed` and `TurnState::Left`,
//! `core/types.rs`) leaves `Core::turns` once its tombstone's bound has run
//! out, and a `Queued` or a `Running` turn is never removed.
//!
//! Every terminal path of the list the fix round worked from gets one test:
//! the turns are driven to that end through the [`Driver`], the clock is
//! advanced past `TOMBSTONE_TTL` (and past the reclaim bound the existing
//! queue-deadline tests pin - `failure_paths` reads a failed turn 90 s and
//! 120 s after it ended, so the reclaim bound is three bounds and these tests
//! advance past four), and `Core::turns` must hold none of them - 0 with
//! nothing queued or running. A late report for a removed turn is answered the
//! way the tombstones answer one, and the turn is never recreated.
//!
//! Each test fails on the old code with the removal planted back out (the
//! plant command in `logs/turns-plan.md`): with no removal the turns stand in
//! `Core::turns` past their bound and the absence assertions fail.
//!
//! The terminal paths, and the book that ends the turn (the fix round's list
//! (c)):
//!
//! 1. `on_leave` - a queued turn left (`schedule.rs`, `Left` + tombstone);
//! 2. `on_leave` via `RequestEnded` - a granted turn the engine released
//!    (`schedule.rs`, `Left` + tombstone);
//! 3. `on_unsubmitted` - a turn the handler never submitted (same path as 1);
//! 4. `on_stop` - every queued turn at a stop (`schedule.rs`, `Failed` +
//!    tombstone);
//! 5. `on_tick` - the queue deadline's expiry (`schedule.rs`, `Failed` +
//!    tombstone);
//! 6. `on_tick`'s hold branch - a hold's turn expiring takes the hold with it
//!    (`holds/state.rs`'s `finalize`, `Left`; the tombstone is `on_tick`'s);
//! 7. `fail_batch` - a failed batch (`schedule/fail.rs`, `Failed`);
//! 8. `fail_load_turns` - a failed `/v1/load` (`schedule/fail.rs`, `Failed`);
//! 9. `refused` - a join refused at the door (`schedule/grant.rs`, inserted
//!    `Failed`);
//! 10. the grant's load path - a `/v1/load` turn granted over an engine that is
//!     up (`schedule/grant.rs`, `Left`);
//! 11. the drain's landing - the hold lands and its turn leaves with it
//!     (`holds/drain.rs`, `Left`);
//! 12. a released hold's terminal move (`holds/state.rs`'s `finalize`, `Left`);
//! 13. a failed hold's terminal move (same `finalize`, `Left`);
//! 14. `fail_model_turns` - a wake the cards refuse (`sleep/fold.rs`,
//!     `Failed`);
//! 15. the late report itself: within the spent window the tombstone answers
//!     it, past the reclaim the removed turn is taken as a spent id - logged,
//!     ignored, never a panic, never recreated.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unnecessary_wraps,
    clippy::unwrap_used
)]

use std::time::Duration;

use flowtilla_router::bounds::TOMBSTONE_TTL;
use flowtilla_router::core::state::{Config, Model, Replica};
use flowtilla_router::core::types::{
    Card, Effect, Event, Load, ModelId, Need, OpId, OpKind, OpResult, Outcome, ReplicaId, ReplicaState, TurnId,
    TurnState,
};
use flowtilla_router::driver::Driver;

mod common;

use common::{cards, cold_replica, driver_co, end_turn, hold_on_card, registered_model, release, reserve, resident};

/// How many turns each terminal path is driven with.
const N: usize = 3;

/// Past the reclaim bound of a turn's tombstone (three `TOMBSTONE_TTL`s, the
/// bound `schedule`'s sweep reads for a turn's tombstone) and past every
/// window the existing tests pin a turn in: four bounds is 240 s, well past
/// the 120 s `failure_paths`'s queue-deadline test reads a failed turn at, and
/// past `TOMBSTONE_TTL` itself, which is what the fix round's test shape asks
/// for.
fn reclaim() -> Duration {
    TOMBSTONE_TTL * 4
}

/// A registered model with one cold engine on `own` (T12, P1): a request for
/// it queues behind whatever runs (T2 step 4) and nothing else.
fn cold_model(driver: &mut Driver, name: &str, own: Card) -> ModelId {
    let model = driver.core().next_model();
    let replica = cold_replica(driver.core_mut(), model, cards(&[own]));
    registered_model(driver.core_mut(), name, model, vec![replica], Vec::new());
    model
}

/// A registered model whose engine is up: `Resident`, `current` and
/// resident-listed (T12) - what a finished load leaves behind.
fn loaded_model(driver: &mut Driver, name: &str, own: Card, pid: u32) -> ModelId {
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
                pid: Some(pid),
                draining: None,
                drain_deadline: None,
            },
            ram_need: Need::Unmeasured,
            size_bytes: None,
            cards: cards(&[own]),
        },
    );
    driver
        .core_mut()
        .models
        .insert(model, Model::new(name.to_string(), vec![replica], Vec::new()));
    driver.core_mut().residents.push(model);
    driver.core_mut().current = Some(model);
    model
}

/// A queued turn's deadline is moved to the next 10 ms, as the queue-deadline
/// test does: the `Tick` that falls on it is the one that expires it.
fn expire_soon(driver: &mut Driver, turn: TurnId) {
    let sooner = driver.now() + Duration::from_millis(10);
    let entry = driver.core_mut().turns.get_mut(&turn).expect("the turn");
    if let TurnState::Queued { deadline, .. } = &mut entry.state {
        *deadline = sooner;
    }
}

/// The `StartOp` effects among `effects`, as (op, replica, kind).
fn started(effects: &[Effect]) -> Vec<(OpId, ReplicaId, OpKind)> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::StartOp { op, replica, kind, .. } => Some((*op, *replica, *kind)),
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

/// The turns a reply failed, in order.
fn failed(effects: &[Effect]) -> Vec<TurnId> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::Reply(flowtilla_router::core::types::Reply::Failed { turn, .. }) => Some(*turn),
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

/// The log lines among `effects`.
fn logs(effects: &[Effect]) -> Vec<String> {
    effects
        .iter()
        .filter_map(|effect| match effect {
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
        })
        .collect()
}

/// Every turn of `turns` has left the books, and the books hold nothing else:
/// 0 turns with nothing queued or running (the fix round's test shape).
fn assert_reclaimed(driver: &Driver, turns: &[TurnId]) {
    for turn in turns {
        assert!(
            !driver.core().turns.contains_key(turn),
            "turn {turn:?} outlived its tombstone: {:?}",
            driver.core().turns.get(turn).map(|entry| &entry.state)
        );
    }
    assert!(
        driver.core().turns.is_empty(),
        "core.turns still holds {:?}",
        driver
            .core()
            .turns
            .iter()
            .map(|(turn, entry)| (*turn, format!("{:?}", entry.state)))
            .collect::<Vec<_>>()
    );
    assert!(
        driver.core().queue.is_empty(),
        "the queue holds {:?}, but nothing is queued",
        driver.core().queue
    );
    assert_eq!(driver.core().running, 0, "requests still run");
    driver.assert_invariants();
}

/// Every turn of `turns` stands in the books in a terminal state, with its
/// tombstone standing: the clock that reclaims it runs (the "before" half of
/// each test, and the half that makes the plant fail loudly).
fn assert_ended(driver: &Driver, turns: &[TurnId]) {
    for turn in turns {
        let entry = driver
            .core()
            .turns
            .get(turn)
            .unwrap_or_else(|| panic!("turn {turn:?} is not in the books"));
        assert!(
            flowtilla_router::core::transitions::turn_is_terminal(&entry.state),
            "turn {turn:?} has not ended: {:?}",
            entry.state
        );
        assert!(
            driver.core().tombstones.contains_key(turn),
            "turn {turn:?} ended with no tombstone to reclaim it"
        );
    }
}

// ------------------------------------------------------- 1-3: the leave path ----

/// Terminal path 1: A queued turn that leaves (`on_leave`, T11): `Left` at the point where
/// it ends, its tombstone written there with it, and the turn's book gone once
/// the bound runs out.
#[test]
fn a_queued_turn_that_leaves_leaves_the_books_once_its_tombstone_runs_out() {
    let mut driver = Driver::new(Config::default());
    let a = cold_model(&mut driver, "a", 0);
    let turns: Vec<TurnId> = (0..N).map(|_| driver.join(a)).collect();
    for turn in &turns {
        assert!(
            matches!(driver.core().turns[turn].state, TurnState::Queued { .. }),
            "the request for a model that has not loaded waits (T2)"
        );
    }
    for turn in &turns {
        driver.step(Event::Leave(*turn));
    }
    assert_ended(&driver, &turns);
    driver.advance(reclaim());
    assert_reclaimed(&driver, &turns);
}

/// Terminal path 2: A granted turn the engine released (`on_request_ended` -> `on_leave`,
/// T11): the record stays with its model (F3), the turn leaves `Left`, and its
/// book is reclaimed like every ended turn's.
#[test]
fn a_released_turn_leaves_the_books_once_its_tombstone_runs_out() {
    let mut driver = Driver::new(Config::default());
    let (a, _replica) = resident(driver.core_mut(), "a", cards(&[0]));
    let turns: Vec<TurnId> = (0..N).map(|_| driver.join(a)).collect();
    for turn in &turns {
        assert!(
            matches!(driver.core().turns[turn].state, TurnState::Running { .. }),
            "the resident's request is granted at once (T7)"
        );
    }
    for turn in &turns {
        end_turn(&mut driver, *turn);
    }
    assert_ended(&driver, &turns);
    driver.advance(reclaim());
    assert_reclaimed(&driver, &turns);
}

/// Terminal path 3: A turn the handler never submitted (`on_unsubmitted`, task 5a): the one
/// path a queued turn takes when the client went away - the same `on_leave`
/// books, reclaimed the same way.
#[test]
fn an_unsubmitted_turn_leaves_the_books_once_its_tombstone_runs_out() {
    let mut driver = Driver::new(Config::default());
    let a = cold_model(&mut driver, "a", 0);
    let turns: Vec<TurnId> = (0..N).map(|_| driver.join(a)).collect();
    for turn in &turns {
        driver.step(Event::Unsubmitted(*turn));
    }
    assert_ended(&driver, &turns);
    driver.advance(reclaim());
    assert_reclaimed(&driver, &turns);
}

// ------------------------------------------------------------- 4: the stop ----

/// Terminal path 4: The stop (`on_stop`, F11): every queued turn fails with the stopping
/// error at the point where the stop ends it, its tombstone written there with
/// it, and the books are reclaimed once the bound runs out.
#[test]
fn a_stop_fails_its_queued_turns_and_they_leave_the_books() {
    let mut driver = Driver::new(Config::default());
    let a = cold_model(&mut driver, "a", 0);
    let turns: Vec<TurnId> = (0..N).map(|_| driver.join(a)).collect();
    let effects = driver.step(Event::Stop);
    assert_eq!(
        failed(&effects),
        turns,
        "every queued turn is answered once with the stopping error (F11)"
    );
    assert_ended(&driver, &turns);
    driver.advance(reclaim());
    assert_reclaimed(&driver, &turns);
}

// ------------------------------------------------- 5: the queue deadline ----

/// Terminal path 5: The queue deadline's expiry (`on_tick`, design.md §8 M6): a turn that
/// gave up its place is `Failed` at the `Tick` that falls on it, answered 503,
/// its tombstone written there with it - and the books are reclaimed once the
/// bound runs out. A running turn of the resident holds the pass back, as the
/// existing queue-deadline test stands it.
#[test]
fn an_expired_turn_leaves_the_books_once_its_tombstone_runs_out() {
    let mut driver = Driver::new(Config::default());
    let (a, _replica) = resident(driver.core_mut(), "a", cards(&[0]));
    let running = driver.join(a);
    let b = cold_model(&mut driver, "b", 1);
    let turns: Vec<TurnId> = (0..N).map(|_| driver.join(b)).collect();
    for turn in &turns {
        expire_soon(&mut driver, *turn);
    }
    let effects = driver.advance_to_next_deadline();
    assert_eq!(
        failed(&effects).len(),
        N,
        "the ticks that fell on the deadlines answer them"
    );
    assert_ended(&driver, &turns);
    end_turn(&mut driver, running);
    driver.advance(reclaim());
    let mut all = turns.clone();
    all.push(running);
    assert_reclaimed(&driver, &all);
}

// ------------------------------------------------- 6: the hold's expiry ----

/// Terminal path 6: A hold's turn expiring takes the hold with it (`on_tick`'s hold branch
/// -> `holds/state.rs`'s `finalize`, R2.1/R2.3): the hold's turn leaves `Left`
/// with the hold's tombstone written at the point where `on_tick` ends it, and
/// the books are reclaimed once the bound runs out.
#[test]
fn an_expired_hold_turn_leaves_the_books_once_its_tombstone_runs_out() {
    let mut driver = driver_co();
    let (a, _replica) = resident(driver.core_mut(), "a", cards(&[0]));
    let running = driver.join(a);
    reserve(&mut driver, &[0], "h", None);
    let hold = hold_on_card(&driver, 0);
    let hold_turn = driver.core().holds[&hold].turn;
    // The drain waits for the running turn, so the hold's turn waits in the
    // queue past its deadline (the existing hold-expiry test's standing).
    expire_soon(&mut driver, hold_turn);
    driver.advance_to_next_deadline();
    assert!(
        driver.core().holds.is_empty(),
        "the hold went terminal with its turn (R2.1)"
    );
    assert_ended(&driver, std::slice::from_ref(&hold_turn));
    end_turn(&mut driver, running);
    driver.advance(reclaim());
    let mut all = vec![hold_turn, running];
    all.sort();
    assert_reclaimed(&driver, &all);
}

// ---------------------------------------------- 7-8: the failure owner ----

/// Terminal path 7: A failed batch (`schedule/fail.rs`'s `fail_batch`, F1/F4): a swap whose
/// load fails fails every queued turn of its head with the model-naming error
/// at the point where the batch fails - the turn's book leaves once the bound
/// runs out, whether or not the book that ended it can be reached from the
/// files this round edits (the pass stamps the tombstone).
#[test]
fn a_failed_batchs_turns_leave_the_books_once_their_tombstones_run_out() {
    let mut driver = Driver::new(Config::default());
    let p = cold_model(&mut driver, "p", 0);
    let turns: Vec<TurnId> = (0..N).map(|_| driver.join(p)).collect();
    // The first join opened the swap and its load (S1 step 7 with no olds);
    // the turns behind it wait for the batch (T8).
    let load = started(driver.effects())
        .iter()
        .find(|(_, _, kind)| *kind == OpKind::Load)
        .map(|(op, _, _)| *op)
        .expect("the swap's load starts");
    let effects = driver.complete_op(
        load,
        Err(Outcome::GpuBusy {
            message: "no card".to_string(),
            engine_refused: false,
        }),
    );
    assert_eq!(failed(&effects), turns, "the batch is failed once with the error (F1)");
    assert_ended(&driver, &turns);
    driver.advance(reclaim());
    assert_reclaimed(&driver, &turns);
}

/// Terminal path 8: A failed `/v1/load` (`schedule/fail.rs`'s `fail_load_turns`, F9): every
/// waiting load turn fails with the model-naming error at the point where the
/// load's failure answers it, and the books are reclaimed once the bound runs
/// out.
#[test]
fn a_failed_loads_turns_leave_the_books_once_their_tombstones_run_out() {
    let mut driver = Driver::new(Config::default());
    let c = cold_model(&mut driver, "c", 0);
    // Resident in the books already, so the load command's turn is the head of
    // a load the F9 hook starts on the current model's engine (F9).
    driver.core_mut().residents.push(c);
    driver.core_mut().current = Some(c);
    let mut turns = Vec::with_capacity(N);
    for _ in 0..N {
        let turn = driver.core().next_turn();
        driver.step(Event::Load(Load { turn, model: c }));
        turns.push(turn);
    }
    let load = started(driver.effects())
        .iter()
        .find(|(_, _, kind)| *kind == OpKind::Load)
        .map(|(op, _, _)| *op)
        .expect("the load command's engine starts");
    let effects = driver.complete_op(
        load,
        Err(Outcome::EngineDied {
            message: "boom".to_string(),
        }),
    );
    assert_eq!(
        failed(&effects),
        turns,
        "every waiting load turn is answered with F2's text"
    );
    assert_ended(&driver, &turns);
    driver.advance(reclaim());
    assert_reclaimed(&driver, &turns);
}

// ------------------------------------------------- 9: the join refusal ----

/// Terminal path 9: A join refused at the door (`schedule/grant.rs`'s `refused`, T2 steps
/// 1-2): the turn is `Failed` from the birth it is given, answered once, and
/// its book leaves once the bound runs out - a refused turn is no more the
/// core's to keep than any other ended turn's.
#[test]
fn a_refused_join_turn_leaves_the_books_once_its_tombstone_runs_out() {
    let mut driver = Driver::new(Config::default());
    let a = cold_model(&mut driver, "a", 0);
    driver.step(Event::Stop);
    let turns: Vec<TurnId> = (0..N).map(|_| driver.join(a)).collect();
    for turn in &turns {
        assert!(
            matches!(driver.core().turns[turn].state, TurnState::Failed),
            "the refusal books the turn failed: {:?}",
            driver.core().turns[turn].state
        );
    }
    assert_ended(&driver, &turns);
    driver.advance(reclaim());
    assert_reclaimed(&driver, &turns);
}

// ------------------------------------------- 10: the load's own grant ----

/// Terminal path 10: The grant's load path (`schedule/grant.rs`, F9): a `/v1/load` turn of
/// a model whose engine is up needs no load, so the turn leaves `Left` with
/// the answer in the same breath - and its book leaves once the bound runs
/// out.
#[test]
fn a_load_answered_at_once_leaves_the_books_once_its_tombstone_runs_out() {
    let mut driver = Driver::new(Config::default());
    let a = loaded_model(&mut driver, "a", 0, 4242);
    let mut turns = Vec::with_capacity(N);
    for _ in 0..N {
        let turn = driver.core().next_turn();
        let effects = driver.step(Event::Load(Load { turn, model: a }));
        assert!(
            effects.iter().any(|effect| matches!(
                effect,
                Effect::Reply(flowtilla_router::core::types::Reply::Turn { turn: at }) if *at == turn
            )),
            "the command is answered with the turn it took: {effects:?}"
        );
        turns.push(turn);
    }
    assert_ended(&driver, &turns);
    driver.advance(reclaim());
    assert_reclaimed(&driver, &turns);
}

// ------------------------------------------------- 11-13: the holds ----

/// Terminal path 11: The drain's landing (`holds/drain.rs`'s `land`, R2.4 step 3): the hold
/// lands `Resident` once its olds are out, its preload turn leaves `Left` with
/// it - and the turn's book leaves once the bound runs out.
#[test]
fn a_landed_holds_turn_leaves_the_books_once_its_tombstone_runs_out() {
    let mut driver = driver_co();
    let (b, b_replica) = resident(driver.core_mut(), "b", cards(&[1]));
    let running = driver.join(b);
    reserve(&mut driver, &[1], "seed", None);
    let hold = hold_on_card(&driver, 1);
    let hold_turn = driver.core().holds[&hold].turn;
    // The reserve waits for the hold (R2.5); once the running turn is over the
    // drain ends the old and lands.
    let effects = driver.advance(common::WINDOW);
    assert_eq!(
        common::reserved(&effects).len(),
        1,
        "202 pending while the turn runs: {effects:?}"
    );
    end_turn(&mut driver, running);
    let unload = started(driver.effects())
        .iter()
        .find(|(_, replica, kind)| *replica == b_replica && *kind == OpKind::Unload)
        .map(|(op, _, _)| *op)
        .expect("the drain ends the old for the hold");
    driver.complete_op(unload, Ok(OpResult::Done));
    assert_eq!(
        driver.core().holds[&hold].state,
        flowtilla_router::core::types::HoldState::Resident,
        "the hold holds its cards (R2.4 step 3)"
    );
    assert_ended(&driver, std::slice::from_ref(&hold_turn));
    driver.advance(reclaim());
    let mut all = vec![hold_turn, running];
    all.sort();
    assert_reclaimed(&driver, &all);
}

/// Terminal path 12: A released hold's terminal move (`holds/state.rs`'s `finalize`, R2.1):
/// the hold leaves the books and its preload turn leaves `Left` with it - and
/// the turn's book leaves once the bound runs out.
#[test]
fn a_released_holds_turn_leaves_the_books_once_its_tombstone_runs_out() {
    let mut driver = driver_co();
    let (b, _replica) = resident(driver.core_mut(), "b", cards(&[1]));
    let running = driver.join(b);
    reserve(&mut driver, &[1], "h", None);
    let hold = hold_on_card(&driver, 1);
    let hold_turn = driver.core().holds[&hold].turn;
    release(&mut driver, &[1], Some("h"));
    assert!(driver.core().holds.is_empty(), "the hold left the books (R2.6)");
    assert_ended(&driver, std::slice::from_ref(&hold_turn));
    end_turn(&mut driver, running);
    driver.advance(reclaim());
    let mut all = vec![hold_turn, running];
    all.sort();
    assert_reclaimed(&driver, &all);
}

/// Terminal path 13: A failed hold's terminal move (`holds/state.rs`'s `finalize`, R2.1/R2.4
/// step 3): the drain's ending fails, the hold goes the way a release takes it
/// and its preload turn leaves `Left` with it, the reason stands on the cards -
/// and the turn's book leaves once the bound runs out.
#[test]
fn a_failed_holds_turn_leaves_the_books_once_its_tombstone_runs_out() {
    let mut driver = driver_co();
    let (b, b_replica) = resident(driver.core_mut(), "b", cards(&[1]));
    reserve(&mut driver, &[1], "h", None);
    let hold = hold_on_card(&driver, 1);
    let hold_turn = driver.core().holds[&hold].turn;
    // The drain opens the old's ending (R2.4 step 2); the ending fails, so the
    // hold fails with it.
    let op = started(driver.effects())
        .iter()
        .find(|(_, replica, kind)| *replica == b_replica && *kind == OpKind::Unload)
        .map(|(op, _, _)| *op)
        .expect("the drain ends the old for the hold");
    driver.complete_op(
        op,
        Err(Outcome::EngineStuck {
            message: "still releasing".to_string(),
        }),
    );
    assert!(
        driver.core().holds.is_empty(),
        "the hold went terminal with its turn (R2.4 step 3)"
    );
    assert!(
        driver.core().card_errors.contains_key(&1),
        "the reason stands on the card it held"
    );
    assert_ended(&driver, std::slice::from_ref(&hold_turn));
    driver.advance(reclaim());
    assert_reclaimed(&driver, std::slice::from_ref(&hold_turn));
    let _ = b;
}

// ------------------------------------------------ 14: the refused wake ----

/// Terminal path 14: A wake the cards refuse (`sleep/fold.rs`'s `fail_model_turns`, F10/E1):
/// the engine stays asleep and every queued turn of the model fails with who
/// holds the card - and the turns' books leave once the bounds run out.
#[test]
fn a_refused_wakes_turns_leave_the_books_once_their_tombstones_run_out() {
    let mut driver = Driver::new(Config::default());
    let m = loaded_model(&mut driver, "m", 0, 4242);
    let served = driver.join(m);
    end_turn(&mut driver, served);
    // The engine falls asleep outside the cache (F10), as an idle sleep leaves
    // it.
    let replica = driver.core().models[&m].replicas[0];
    let generation = match &driver.core().replicas[&replica].state {
        ReplicaState::Resident { generation, .. } => *generation,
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
        | ReplicaState::Stuck { .. } => panic!("the engine is not resident"),
    };
    driver.core_mut().replicas.get_mut(&replica).expect("the engine").state = ReplicaState::Asleep {
        external: false,
        placement: None,
        generation,
        held_mib: 0,
    };
    let turns: Vec<TurnId> = (0..N).map(|_| driver.join(m)).collect();
    let effects = driver.advance_to_next_deadline();
    let wake = started(&effects)
        .iter()
        .find(|(_, _, kind)| *kind == OpKind::WakeFromSleep)
        .map(|(op, _, _)| *op)
        .expect("the tick wakes the engine for the queued request");
    let effects = driver.complete_op(
        wake,
        Err(Outcome::GpuBusy {
            message: "GPU 0 is full".to_string(),
            engine_refused: false,
        }),
    );
    assert_eq!(
        failed(&effects),
        turns,
        "the waiting requests are answered with who holds the card"
    );
    assert_ended(&driver, &turns);
    driver.advance(reclaim());
    let mut all = turns.clone();
    all.push(served);
    all.sort();
    assert_reclaimed(&driver, &all);
}

// --------------------------------------------- 15: the late report ----

/// Terminal path 15: The late report (design.md §3.2/§4.1): within the spent window the
/// tombstone answers it - logged and ignored, exactly as before the reclaim -
/// and past the reclaim the removed turn is taken as a spent id: logged and
/// ignored, never a panic, never recreated, and the id is tombstoned again.
#[test]
fn a_late_report_for_a_removed_turn_is_answered_and_the_turn_never_returns() {
    let mut driver = Driver::new(Config::default());
    let a = cold_model(&mut driver, "a", 0);
    let turn = driver.join(a);
    driver.step(Event::Leave(turn));
    assert!(driver.core().tombstones.contains_key(&turn));
    assert!(driver.core().turns.contains_key(&turn));

    // Within the spent window: the tombstone answers the late report, as it
    // always has.
    let first = driver.step(Event::Leave(turn));
    assert_eq!(
        logs(&first).len(),
        1,
        "the late report is logged and ignored: {first:?}"
    );
    assert!(
        driver.core().turns.contains_key(&turn),
        "inside the window the turn still stands"
    );

    // Past the reclaim: the turn's book is gone with its tombstone.
    driver.advance(reclaim());
    assert!(!driver.core().turns.contains_key(&turn));
    assert!(!driver.core().tombstones.contains_key(&turn));

    // A late report for the removed turn: the spent-id path answers it -
    // logged and ignored, never a panic - and the turn is not recreated.
    let second = driver.step(Event::Leave(turn));
    assert_eq!(
        logs(&second).len(),
        1,
        "the removed turn's report is logged: {second:?}"
    );
    assert!(!driver.core().turns.contains_key(&turn), "the removed turn came back");
    assert!(
        driver.core().tombstones.contains_key(&turn),
        "the spent-id path tombstones the id again"
    );
    driver.assert_invariants();
}

/// Review round 2's MEDIUM: the handler's expected leave after a failure.
/// `/v1/chat`'s PreGrantGuard (`crates/flowtilla-server/src/routes/chat.rs`
/// L285, L763-771) sends `leave(turn)` after any `Reply::Failed` - the guard
/// stays armed and its `Drop` leaves the turn on every exit without a grant -
/// so a turn the queue deadline failed, and a turn the stop failed, arrive
/// here `Failed` with their tombstone standing, and the leave is the answer's
/// own finally, not a late report: the turn moves to `Left` quietly (no spent
/// line, no WARN), the tombstone and its `at` stand as the failure wrote them,
/// and the book is reclaimed after the bound like every ended turn's.
#[test]
fn an_expected_leave_after_a_failure_is_quiet_and_still_reclaimed() {
    // The queue-deadline route: the turns failed by the `Tick` that fell on
    // their deadlines, then the handler's leave for each of them.
    let mut driver = Driver::new(Config::default());
    let (a, _replica) = resident(driver.core_mut(), "a", cards(&[0]));
    let running = driver.join(a);
    let b = cold_model(&mut driver, "b", 1);
    let failed: Vec<TurnId> = (0..N).map(|_| driver.join(b)).collect();
    for turn in &failed {
        expire_soon(&mut driver, *turn);
    }
    driver.advance_to_next_deadline();
    for turn in &failed {
        assert!(
            matches!(driver.core().turns[turn].state, TurnState::Failed),
            "the turn gave up its place: {:?}",
            driver.core().turns[turn].state
        );
    }
    for turn in &failed {
        let effects = driver.step(Event::Leave(*turn));
        assert!(
            !logs(&effects).iter().any(|line| line.contains("after it had left")),
            "the expected leave is not a late report: {effects:?}"
        );
        assert!(
            matches!(driver.core().turns[turn].state, TurnState::Left),
            "the expected leave moves the turn to Left: {:?}",
            driver.core().turns[turn].state
        );
    }
    end_turn(&mut driver, running);
    driver.advance(reclaim());
    let mut all = failed.clone();
    all.push(running);
    assert_reclaimed(&driver, &all);

    // The stop route: the turns the stop failed, then the handler's leave for
    // each of them - the same quiet move and the same reclaim.
    let mut driver = Driver::new(Config::default());
    let a = cold_model(&mut driver, "a", 0);
    let failed: Vec<TurnId> = (0..N).map(|_| driver.join(a)).collect();
    driver.step(Event::Stop);
    for turn in &failed {
        assert!(
            matches!(driver.core().turns[turn].state, TurnState::Failed),
            "the stop failed the turn: {:?}",
            driver.core().turns[turn].state
        );
    }
    for turn in &failed {
        let effects = driver.step(Event::Leave(*turn));
        assert!(
            !logs(&effects).iter().any(|line| line.contains("after it had left")),
            "the expected leave is not a late report: {effects:?}"
        );
        assert!(
            matches!(driver.core().turns[turn].state, TurnState::Left),
            "the expected leave moves the turn to Left: {:?}",
            driver.core().turns[turn].state
        );
    }
    driver.advance(reclaim());
    assert_reclaimed(&driver, &failed);
}
