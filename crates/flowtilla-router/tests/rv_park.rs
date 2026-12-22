//! The pre-PR review's three router-core findings, one test each (`pr-review/
//! a-router.md` rows A-H3, A-M1 and A-M3): a park that fails ends the swap the
//! way Python's `_swap` exception path ends it instead of being opened again on
//! the same engine; an op that runs out its bound is swept to the state that
//! names the process that survived and killed whatever the answer handler did
//! with the op; and a wake that found the engine dead leaves the model's turns
//! queued for the weights load that follows.
//!
//! Python: `serve/router.py::_swap`'s old loop and its exception handler
//! (L1473-1483, L1497-1523), `serve/service.py::_wake` (L793-803), and the
//! deadline sweep `docs/design.md` §3.3 and §4.1 name ("an overrun is
//! `OpDone { Err(TimedOut) }` and the model goes to a state whose exit is a hard
//! kill").
//!
//! The overrun tests read the bound off the op and then move the clock past it,
//! as `tests/grant.rs::an_op_that_ran_out_its_deadline_fails_the_swap_it_belongs_to`
//! and `tests/holds_drain.rs::a_reserve_behind_a_turn_that_will_not_end_fails_the_hold`
//! do: `OP_DEADLINE` is the core's 30-minute wait bound, the same figure as the
//! queue's, so a clock jump of it would run the queue deadline first and answer
//! the request rather than sweep the op.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::time::Duration;

use flowtilla_router::core::state::{Config, Model, Replica};
use flowtilla_router::core::types::{
    Card, Effect, Event, LoadKind, ModelId, Need, OpId, OpKind, OpResult, Outcome, ReplicaId, ReplicaState, Reply,
    ReserveAnswer, TurnId, TurnState,
};
use flowtilla_router::driver::Driver;
use flowtilla_router::park::evict;
use flowtilla_router::sleep::{self, IdleBounds};

mod common;

use common::{cards, hold_on_card, killed, reserve, reserved, reserved_by, resident};

/// The model cache's budget the parking fixture uses (`tests/parking.rs`'s
/// `BUDGET`, `serve/tests/test_parking.py` L112-116).
const BUDGET: u64 = 10_000;

/// A driver over a new core: the router's own defaults, co-resident off (T3).
fn driver() -> Driver {
    Driver::new(Config::default())
}

/// A driver with the model cache on, as S7's park needs it (`Config::cache_mib`).
fn driver_cache() -> Driver {
    Driver::new(Config {
        cache_mib: BUDGET,
        ..Config::default()
    })
}

/// Registers one model with one engine (T12, P1): cold, or - when `pid` names
/// the process a finished load left running - resident, `current` and
/// resident-listed.
fn register(driver: &mut Driver, name: &str, pid: Option<u32>) -> ModelId {
    let model = driver.core_mut().next_model();
    let replica = driver.core_mut().next_replica();
    let state = match pid {
        Some(pid) => ReplicaState::Resident {
            placement: None,
            generation: driver.core_mut().next_generation(),
            pid: Some(pid),
            draining: None,
            drain_deadline: None,
        },
        None => ReplicaState::Cold,
    };
    driver
        .core_mut()
        .models
        .insert(model, Model::new(name.to_string(), vec![replica], Vec::new()));
    driver.core_mut().replicas.insert(
        replica,
        Replica {
            model,
            state,
            ram_need: Need::Unmeasured,
            size_bytes: None,
            cards: None,
        },
    );
    if pid.is_some() {
        driver.core_mut().residents.push(model);
        driver.core_mut().current = Some(model);
    }
    model
}

/// A registered model that has not loaded (T12).
fn cold(driver: &mut Driver, name: &str) -> ModelId {
    register(driver, name, None)
}

/// The model's first engine, the primary (P1).
fn engine(driver: &Driver, model: ModelId) -> ReplicaId {
    let entry = driver.core().models.get(&model).expect("the model");
    entry.replicas.first().copied().expect("the model has an engine")
}

/// The state of the model's first engine.
fn replica_state(driver: &Driver, model: ModelId) -> ReplicaState {
    let replica = engine(driver, model);
    driver.core().replicas.get(&replica).expect("the engine").state.clone()
}

/// The state of one replica, by id.
fn state_of(driver: &Driver, replica: ReplicaId) -> ReplicaState {
    driver.core().replicas.get(&replica).expect("the engine").state.clone()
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

/// The ops of one kind among the effects, by id.
fn started_of(effects: &[Effect], kind: OpKind) -> Vec<OpId> {
    started(effects)
        .into_iter()
        .filter(|(_, _, k)| *k == kind)
        .map(|(op, _, _)| op)
        .collect()
}

/// The failed-turn replies among the effects, as (turn, error).
fn failed(effects: &[Effect]) -> Vec<(TurnId, Outcome)> {
    let mut out = Vec::new();
    for effect in effects {
        if let Effect::Reply(Reply::Failed { turn, error }) = effect {
            out.push((*turn, error.clone()));
        }
    }
    out
}

/// A request the engine has released (rule T11).
fn ended(driver: &mut Driver, turn: TurnId) {
    let (replica, generation) = match driver.core().turns.get(&turn) {
        Some(entry) if matches!(entry.state, TurnState::Running { .. }) => match entry.state {
            TurnState::Running { replica, generation } => (replica, generation),
            TurnState::Queued { .. } | TurnState::Failed | TurnState::Left => unreachable!("checked"),
        },
        Some(_) | None => panic!("turn {turn:?} is not running"),
    };
    driver.step(Event::RequestEnded {
        turn,
        replica,
        generation,
        summary: None,
    });
}

/// A request for `name` that loads it and is then released, so the next request
/// opens a swap over it (`tests/parking.rs`'s `Rig::chat`).
fn chat(driver: &mut Driver, name: ModelId) -> TurnId {
    let mark = driver.mark();
    let turn = driver.join(name);
    settle(driver, mark);
    ended(driver, turn);
    turn
}

/// Carry every op the effects since `mark` started to its answer: a load loads
/// and a park parks. The Python's `chat` waits for the request; this waits for
/// the engines.
fn settle(driver: &mut Driver, mark: usize) {
    for _ in 0..12 {
        let Some((op, kind)) = pending(driver, mark) else {
            return;
        };
        let result = match kind {
            OpKind::Park => Ok(OpResult::Parked { held_mib: 3_000 }),
            OpKind::Load => Ok(OpResult::Loaded { measured_mib: None }),
            OpKind::Unload | OpKind::Evict | OpKind::Sleep | OpKind::WakeFromSleep => Ok(OpResult::Done),
        };
        driver.complete_op(op, result);
        driver.assert_invariants();
    }
    panic!("the request did not settle");
}

/// The first op of the effects since `mark` the core is still waiting on.
fn pending(driver: &Driver, mark: usize) -> Option<(OpId, OpKind)> {
    let core = driver.core();
    started(driver.effects_since(mark))
        .into_iter()
        .find_map(|(op, _, kind)| core.ops.get(&op).map(|_| (op, kind)))
}

/// The one op of one kind among the effects, or the test's mistake.
fn one_of(effects: &[Effect], kind: OpKind) -> OpId {
    let found = started_of(effects, kind);
    assert_eq!(found.len(), 1, "exactly one {kind:?} among {effects:?}");
    found[0]
}

// ------------------------------------------------------- A-H3: the park that fails ----

/// A-H3 (`pr-review/a-router.md`): a park that fails ends the swap the way
/// Python's `_swap` exception path ends it - the old stays the resident it is and
/// the target's batch is failed once with F2's text - and is **not** opened again
/// on the same engine.
///
/// Before the fix the `Err` arm put the old back to `Resident` and failed
/// nothing, so the pass that ran after it found the old resident with no op and
/// opened a second park on it: with an engine that answers every park with an
/// error that loops at op latency, and the target's turns wait for their queue
/// deadline instead of being answered.
///
/// Python: `serve/router.py` L1473-1483 (the old loop's `except`, which for a
/// `CardHold` target raises `EngineStuck("{old} could not be ended: {e}")` and
/// otherwise re-raises) into L1497-1523 (`_swap`'s handler: F1's transaction,
/// `return e`).
#[test]
fn a_park_that_fails_ends_the_swap_instead_of_being_opened_again() {
    let mut d = driver_cache();
    let a = cold(&mut d, "A");
    let b = cold(&mut d, "B");
    chat(&mut d, a);
    assert!(
        matches!(replica_state(&d, a), ReplicaState::Resident { .. }),
        "A is loaded and the old the swap parks: {:?}",
        replica_state(&d, a)
    );

    // B's request opens the swap A -> B, whose S7 step is the park on A.
    let mark = d.mark();
    let turn_b = d.join(b);
    let park = one_of(d.effects_since(mark), OpKind::Park);

    // The engine raised on the park: `Service.sleep`'s exception, which Python
    // lets reach `_swap`'s handler.
    let effects = d.complete_op(
        park,
        Err(Outcome::EngineStuck {
            message: "the engine would not sleep".to_string(),
        }),
    );

    assert!(
        started_of(&effects, OpKind::Park).is_empty(),
        "the failed park is not opened again on the same engine: {:?}",
        started(&effects)
    );
    let refused = failed(&effects);
    assert!(
        refused.iter().any(|(turn, why)| *turn == turn_b
            && matches!(why, Outcome::EngineStuck { message } if message.starts_with("B did not load:"))),
        "F1/F2: the swap's target's batch is failed once with the model-naming error: {refused:?}"
    );
    assert!(
        d.core().swap.is_none(),
        "the swap is gone once its transaction ran: {:?}",
        d.core().swap
    );
    assert!(
        matches!(replica_state(&d, a), ReplicaState::Resident { .. }),
        "the old stays the resident it is (serve/router.py L1502-1505): {:?}",
        replica_state(&d, a)
    );
    assert_eq!(d.core().current, Some(a), "and it is still current");
    d.assert_invariants();
}

/// A-H3's drain half (`pr-review/a-router.md`): a park that fails inside its bound
/// on an old a hold's drain is ending fails the **hold** with the Python's
/// `EngineStuck("{old} could not be ended: {e}")` - which is what the reserve's
/// POST answers 409 with - and is not opened again on the same engine.
///
/// A drain is not a `Core::swap` (`holds::drain`'s own doc, and the invariant
/// `SwapTargetUnknown` refuses a target that is neither resident nor loading), so
/// `park::old`'s `swapped_from` answers `None` for its olds and the failure goes
/// through the other door, `schedule::fail::fail_drain_old`.
///
/// Before the fix the old went back to `Resident` with nothing failed, so the pass
/// that followed found it resident with no op and `holds::drain`'s `next_ending`
/// opened another park on it - for ever, while the reserve never got its 409.
///
/// Python: `serve/router.py` L1473-1484 - the old loop's `except`, which for a
/// `CardHold` target raises `EngineStuck(f"{old.model} could not be ended: {e}")`
/// and otherwise re-raises into `_swap`'s handler; rule R2.4 step 2.
#[test]
fn a_hold_drain_whose_park_fails_answers_the_reserve_and_opens_no_second_park() {
    let mut d = common::driver_cache();
    let (old, replica) = resident(d.core_mut(), "D", cards(&[0]));
    // A pid-less reserve on card 0 books, and its drain runs in the same event:
    // with the model cache on the old is parked, not ended (S7 under R2.4 step 2).
    let effects = reserve(&mut d, &[0], "job", None);
    let booked = hold_on_card(&d, 0);
    let park = one_of(&effects, OpKind::Park);
    assert!(
        matches!(state_of(&d, replica), ReplicaState::Parking { .. }),
        "the old is parked, not ended: {:?}",
        state_of(&d, replica)
    );

    // The engine raised on the park, inside its bound.
    let effects = d.complete_op(
        park,
        Err(Outcome::EngineStuck {
            message: "the engine would not sleep".to_string(),
        }),
    );

    assert!(
        started_of(&effects, OpKind::Park).is_empty(),
        "the failed park is not opened again on the same engine: {:?}",
        started(&effects)
    );
    let answered = reserved(&effects);
    assert!(
        answered.iter().any(|(hold, answer)| *hold == booked
            && matches!(answer, ReserveAnswer::Failed(why)
                if why.contains("D could not be ended") && why.contains("the engine would not sleep"))),
        "R2.5: the reserve is answered with the hold's failure: {answered:?}"
    );
    assert!(
        !d.core().holds.contains_key(&booked),
        "the hold is not waiting any more: {:?}",
        d.core().holds
    );
    let why = card_error(&mut d, 0).expect("the card says why");
    assert!(why.contains("D could not be ended"), "{why}");
    assert!(
        matches!(state_of(&d, replica), ReplicaState::Resident { .. }),
        "the old stays the resident it is (serve/router.py L1502-1505): {:?}",
        state_of(&d, replica)
    );
    assert!(d.core().residents.contains(&old), "and it is still counted");
    assert_eq!(reserved_by(&d, 0), None, "card 0 is the router's again");
    d.assert_invariants();
}

// ------------------------------------------------- A-M1: the op that overran ----

/// The `last_error` a `GET /v1/cards` row carries for `card` (R2.9, R2.1's
/// `card_errors`: a failed hold's reason lives there and in no `errors` entry),
/// as `tests/holds_drain.rs`'s own copy reads it.
fn card_error(driver: &mut Driver, card: Card) -> Option<String> {
    common::cards_view(driver)
        .into_iter()
        .find(|row| row.card == card)
        .and_then(|row| row.last_error)
}

/// A-M1 (`pr-review/a-router.md`), the sleep half: an idle sleep whose engine
/// never answers is swept - the replica goes to the state that names the process
/// that survived and the kill goes out - instead of the answer handler taking the
/// op out from under the sweep and leaving a hung engine `Resident` for the next
/// request.
///
/// Before the fix `fold_sleep` removed the op unconditionally, so
/// `sweep_op_deadlines`'s `core.ops.remove(&op)` found nothing, skipped the
/// `Stuck` state and the `Kill`, and the hung engine served the next request.
///
/// Python: adapted - the Python bounds no engine op, so there is no overrun to
/// fold; `docs/design.md` §3.3 and §4.1 are the source ("an overrun is
/// `OpDone { Err(TimedOut) }` and the model goes to a state whose exit is a hard
/// kill").
#[test]
fn a_hung_sleep_is_swept_stuck_and_killed() {
    let mut d = driver();
    let m = loaded_and_used(&mut d, "m");
    let replica = engine(&d, m);
    // The actor's book of the engine's process (rule R1.2), which lives on while
    // the engine sleeps: the `Sleeping` state carries no pid of its own.
    d.core_mut().pids.insert(replica, vec![4242]);

    let bound = IdleBounds::sleep_after(Duration::from_secs(3600));
    d.advance(Duration::from_secs(3600));
    let now = d.now();
    let effects = sleep::idle_check(d.core_mut(), &bound, now);
    d.assert_invariants();
    let sleep_op = one_of(&effects, OpKind::Sleep);
    assert!(
        matches!(state_of(&d, replica), ReplicaState::Sleeping { .. }),
        "the engine is asleep: {:?}",
        state_of(&d, replica)
    );

    // The engine never answers, so its bound runs out: the sweep is what owns it.
    overrun(&mut d, sleep_op);
    let effects = d.advance(Duration::from_secs(2));

    assert_eq!(
        killed(&effects),
        vec![4242],
        "the process that survived the bound is killed: {effects:?}"
    );
    assert!(
        matches!(state_of(&d, replica), ReplicaState::Stuck { pid, .. } if pid == 4242),
        "the replica is the state that names it, not one that serves the next request: {:?}",
        state_of(&d, replica)
    );
    assert!(d.core().ops.is_empty(), "the swept op left the table");
    d.assert_invariants();
}

/// A-M1 (`pr-review/a-router.md`), the evict half: an ending of a parked copy
/// whose engine never answers is swept to `Stuck` and killed instead of going
/// `Cold` with the process still up - the leak the row names.
///
/// Before the fix `evict::answered` removed the op and set `Cold` whatever the
/// answer was, so the sweep found no op and sent no kill: a parked copy whose
/// engine would not end kept its RAM for the life of the server.
#[test]
fn a_hung_evict_is_swept_stuck_and_killed() {
    let mut d = driver_cache();
    let (m, replica, _placements) = common::parked_model(&mut d, "p", 0, 3_000, &[1]);
    d.core_mut().pids.insert(replica, vec![4343]);

    let mut effects = Vec::new();
    let now = d.now();
    evict::evict(d.core_mut(), replica, "the test", now, &mut effects);
    let evict_op = one_of(&effects, OpKind::Evict);
    assert!(
        matches!(state_of(&d, replica), ReplicaState::Unloading { .. }),
        "the copy's engine is being ended: {:?}",
        state_of(&d, replica)
    );

    overrun(&mut d, evict_op);
    let effects = d.advance(Duration::from_secs(2));

    assert_eq!(
        killed(&effects),
        vec![4343],
        "the process that survived the bound is killed, not left holding RAM: {effects:?}"
    );
    assert!(
        matches!(state_of(&d, replica), ReplicaState::Stuck { pid, .. } if pid == 4343),
        "and the replica names it: {:?}",
        state_of(&d, replica)
    );
    assert!(
        !d.core().cache.contains(&replica),
        "the book is gone with the copy: {:?}",
        d.core().cache.keys()
    );
    assert!(d.core().ops.is_empty(), "the swept op left the table");
    let _ = m;
    d.assert_invariants();
}

/// A-M1 (`pr-review/a-router.md`), the wake half: the same rule for the fourth
/// kind - a wake whose engine never answers is swept to `Stuck` and killed, so
/// the next head of the queue does not wake the hung engine again and hang again.
#[test]
fn a_hung_wake_is_swept_stuck_and_killed() {
    let mut d = driver();
    let m = loaded_and_used(&mut d, "m");
    let replica = engine(&d, m);
    d.core_mut().pids.insert(replica, vec![4444]);

    let bound = IdleBounds::sleep_after(Duration::from_secs(3600));
    d.advance(Duration::from_secs(3600));
    let now = d.now();
    let effects = sleep::idle_check(d.core_mut(), &bound, now);
    d.assert_invariants();
    let sleep_op = one_of(&effects, OpKind::Sleep);
    d.complete_op(sleep_op, Ok(OpResult::Done));

    let turn = d.join(m);
    let effects = d.advance_to_next_deadline();
    let wake_op = one_of(&effects, OpKind::WakeFromSleep);

    overrun(&mut d, wake_op);
    let effects = d.advance(Duration::from_secs(2));

    assert_eq!(
        killed(&effects),
        vec![4444],
        "the process that survived the bound is killed: {effects:?}"
    );
    assert!(
        matches!(state_of(&d, replica), ReplicaState::Stuck { pid, .. } if pid == 4444),
        "the replica is not `Asleep` for the next head to wake again: {:?}",
        state_of(&d, replica)
    );
    assert!(
        matches!(
            d.core().turns.get(&turn).map(|entry| &entry.state),
            Some(TurnState::Queued { .. })
        ),
        "and the turn waits rather than being granted on the hung engine: {:?}",
        d.core().turns.get(&turn).map(|entry| &entry.state)
    );
    assert!(d.core().ops.is_empty(), "the swept op left the table");
    d.assert_invariants();
}

// ------------------------------------------------- A-M3: the wake that failed ----

/// A-M3 (`pr-review/a-router.md`): a wake that found the engine dead ends the
/// sleeping replica and leaves the model's turns queued, for the weights load the
/// next pass starts - not answered `EngineDied` while Python falls back to a
/// load.
///
/// Before the fix `fold_wake` failed every queued turn of the model whatever the
/// error was, so a request behind a dead engine's wake got 503 where the Python
/// reloads the model and serves it.
///
/// Python: `serve/service.py::_wake` L793-803 - `except (ValueError, EngineDied)`
/// prints "waking the model failed ({e}); loading it again" and returns, and
/// `_ensure_loaded` (L462-466) then starts the engine with weights. `docs/
/// design.md` §8 bullet 1 assumes that fallback ("A failed wake that falls back
/// to a weights load goes through the RAM guard").
#[test]
fn a_wake_that_found_the_engine_dead_leaves_the_turns_queued_and_loads_from_weights() {
    let mut d = driver();
    let m = loaded_and_used(&mut d, "m");
    let replica = engine(&d, m);

    let bound = IdleBounds::sleep_after(Duration::from_secs(3600));
    d.advance(Duration::from_secs(3600));
    let now = d.now();
    let effects = sleep::idle_check(d.core_mut(), &bound, now);
    d.assert_invariants();
    let sleep_op = one_of(&effects, OpKind::Sleep);
    d.complete_op(sleep_op, Ok(OpResult::Done));
    assert!(
        matches!(state_of(&d, replica), ReplicaState::Asleep { .. }),
        "the engine slept: {:?}",
        state_of(&d, replica)
    );

    let turn = d.join(m);
    let effects = d.advance_to_next_deadline();
    let wake_op = one_of(&effects, OpKind::WakeFromSleep);
    let effects = d.complete_op(
        wake_op,
        Err(Outcome::EngineDied {
            message: "the engine died while it slept".to_string(),
        }),
    );

    assert!(
        failed(&effects).is_empty(),
        "the dead engine's wake fails nobody: Python loads it again: {effects:?}"
    );
    assert!(
        matches!(
            d.core().turns.get(&turn).map(|entry| &entry.state),
            Some(TurnState::Queued { .. })
        ),
        "the turn stays queued for the engine that follows: {:?}",
        d.core().turns.get(&turn).map(|entry| &entry.state)
    );
    let load = one_of(&effects, OpKind::Load);
    assert!(
        matches!(
            state_of(&d, replica),
            ReplicaState::Loading {
                op,
                kind: LoadKind::Weights,
                ..
            } if op == load
        ),
        "and the model loads from weights through the normal load path: {:?}",
        state_of(&d, replica)
    );
    d.assert_invariants();
}

/// A wake the **live engine** refused (`EngineError::Failed`, which
/// `actor::backend::map_engine_error` maps to [`Outcome::GpuBusy`] with
/// `engine_refused`) is the failed start Python's `_wake` catches, not the
/// `GpuBusy` the cards' refusal is: it ends the engine through the one door for
/// an unload and leaves the turns queued, so the pass that follows starts the
/// model again with weights. Failing them here - what `WakeBlocked` does - answered
/// every request behind a refused wake 503 where the Python reloads the model and
/// serves them (the review's A-M3, the refusal half; the dead-engine half is the
/// test above).
///
/// Python: `serve/service.py::_wake` L793-803 catches the failed start, prints
/// "waking the model failed ({e}); loading it again" and returns, and
/// `_ensure_loaded` (L462-466) then starts the engine with weights.
#[test]
fn a_wake_the_live_engine_refused_ends_it_and_loads_from_weights() {
    let mut d = driver();
    let m = loaded_and_used(&mut d, "m");
    let replica = engine(&d, m);

    let bound = IdleBounds::sleep_after(Duration::from_secs(3600));
    d.advance(Duration::from_secs(3600));
    let now = d.now();
    let effects = sleep::idle_check(d.core_mut(), &bound, now);
    d.assert_invariants();
    let sleep_op = one_of(&effects, OpKind::Sleep);
    d.complete_op(sleep_op, Ok(OpResult::Done));
    assert!(
        matches!(state_of(&d, replica), ReplicaState::Asleep { .. }),
        "the engine slept: {:?}",
        state_of(&d, replica)
    );

    let turn = d.join(m);
    let effects = d.advance_to_next_deadline();
    let wake_op = one_of(&effects, OpKind::WakeFromSleep);
    let effects = d.complete_op(
        wake_op,
        Err(Outcome::GpuBusy {
            message: "the engine refused the request: its KV cache is full".to_string(),
            engine_refused: true,
        }),
    );

    assert!(
        failed(&effects).is_empty(),
        "the refused wake fails nobody: Python loads it again: {effects:?}"
    );
    assert!(
        matches!(
            d.core().turns.get(&turn).map(|entry| &entry.state),
            Some(TurnState::Queued { .. })
        ),
        "the turn stays queued for the engine that follows: {:?}",
        d.core().turns.get(&turn).map(|entry| &entry.state)
    );
    let unload = one_of(&effects, OpKind::Unload);
    assert!(
        matches!(
            state_of(&d, replica),
            ReplicaState::Unloading { op, .. } if op == unload
        ),
        "the refusal ends the engine through the one door for an unload: {:?}",
        state_of(&d, replica)
    );
    assert!(
        killed(&effects).is_empty(),
        "a refusal is not a death: nothing is killed: {effects:?}"
    );
    d.assert_invariants();

    // The ending answers, and the pass that follows starts the engine again with
    // weights - the same route the dead engine takes (`Driver::step` dispatches
    // the answer and runs the worker pass, so both happen in this one call).
    let effects = d.complete_op(unload, Ok(OpResult::Done));
    let load = one_of(&effects, OpKind::Load);
    assert!(
        matches!(
            state_of(&d, replica),
            ReplicaState::Loading {
                op,
                kind: LoadKind::Weights,
                ..
            } if op == load
        ),
        "and the model loads from weights through the normal load path: {:?}",
        state_of(&d, replica)
    );
    d.assert_invariants();
}

// ------------------------------------------------------------------ fixtures ----

/// A loaded model whose engine has just served, idle-past no bound yet
/// (`tests/idle_sleep.rs`'s helper).
fn loaded_and_used(driver: &mut Driver, name: &str) -> ModelId {
    let model = register(driver, name, Some(4242));
    let turn = driver.join(model);
    let mark = driver.mark();
    settle(driver, mark);
    ended(driver, turn);
    model
}

/// Let one op's bound run out, as the actor's deadline timer does when it does:
/// the bound moves a second ahead of the clock and the clock moves past it, so
/// the op is still in the table and the core's next deadline still arms the `Tick`
/// that owns it. A jump of `OP_DEADLINE` itself would not do - it is the core's
/// 30-minute wait bound, the same figure as the queue's, so the queue deadline
/// runs first and answers the request rather than sweeping the op
/// (`tests/holds_drain.rs`'s overrun test pushes the turns' deadlines for the
/// same reason, and `tests/grant.rs`'s moves every bound into the past).
fn overrun(driver: &mut Driver, op: OpId) {
    let at = driver.now() + Duration::from_secs(1);
    driver
        .core_mut()
        .ops
        .get_mut(&op)
        .unwrap_or_else(|| panic!("op {op:?} is not in the table"))
        .deadline = at;
}
