//! PR p2/pr2-preload: a granted `Preload` turn ENDS at its grant (morning
//! question 11 option (b), the Python's shape, approved by the integrator).
//!
//! Python: `Router.preload` (`serve/router.py` L882-889 @ basalt 0db0a4faa)
//! makes a `Turn(svc, holds=False)`: once granted the preload holds nothing
//! and blocks nothing. The server preloads its first entry at start-up
//! (`serve/server.py` L824-834 @ basalt 0db0a4faa), so a Rust preload that
//! stayed `TurnState::Running` on its engine forever would hold the unload's
//! busy gate - option (a)'s `may_end_model` reading, kept exactly as it is to
//! guard real requests - and `/v1/unload` would answer `model_busy` forever.
//!
//! The fix ends the turn at its grant through the one leave rule (T11): the
//! worker pass in `schedule` hands every `Grant::Preloaded` to `on_leave`
//! after the grant's own bookkeeping, so the tombstones, the drain, the pick
//! cleanup and the gates see the end exactly as a normal leave. The turn's
//! answer stays the `Reply::Preloaded` its command took (F8).

#![allow(clippy::doc_markdown, clippy::expect_used, clippy::unwrap_used)]

use flowtilla_router::core::state::Config;
use flowtilla_router::core::types::{
    Effect, Event, ModelId, OpId, OpKind, OpResult, Preload, ReplicaId, ReplicaState, Reply, TurnId, TurnState, Unload,
};
use flowtilla_router::driver::Driver;

mod common;

use common::{cold_replica, registered_model};

/// A driver over the router's own defaults: co-resident off, no cache (T3, R3.1).
fn driver() -> Driver {
    Driver::new(Config::default())
}

/// A model with one engine, registered and cold (T12, P1).
fn cold(driver: &mut Driver, name: &str) -> ModelId {
    let model = driver.core_mut().next_model();
    let replica = cold_replica(driver.core_mut(), model, None);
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

/// The first op of `kind` the step started.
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

/// The `Reply::Unloaded` answer of a step, if it carried one (F10).
fn unload_result(effects: &[Effect]) -> Option<OpResult> {
    effects.iter().find_map(|effect| match effect {
        Effect::Reply(Reply::Unloaded { result, .. }) => Some(result.clone()),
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
}

/// The state of `turn` in the books.
fn state(driver: &Driver, turn: TurnId) -> Option<TurnState> {
    driver.core().turns.get(&turn).map(|entry| entry.state.clone())
}

/// Preload the cold model and drive its load to ready the way the existing
/// preload tests do (`Event::Preload`, then the `Load`'s `OpDone`): the
/// preload opens the load through the queue (F8) and the load's end makes the
/// model resident and `current` and serves the batch (T13 step 9, T8).
fn preload_loaded(driver: &mut Driver, model: ModelId, turn: TurnId) {
    let effects = driver.step(Event::Preload(Preload { turn, model }));
    assert!(
        effects.contains(&Effect::Reply(Reply::Preloaded { model })),
        "the preload's whole answer is the `Preloaded` its command took (F8): {effects:?}"
    );
    let op = op_of(&effects, OpKind::Load).expect("the preload opens the load through the queue (F8)");
    driver.assert_invariants();
    driver.complete_op(op, Ok(OpResult::Loaded { measured_mib: None }));
    driver.assert_invariants();
    assert!(
        driver.core().residents.contains(&model),
        "the load's end makes the model resident"
    );
}

/// Morning question 11 (b), the bug's whole point: a model the server pre-load
/// ed at start-up can be unloaded again. The preload ends at its grant, so
/// once its load has finished nothing runs on the engine and `/v1/unload`
/// (rule F10) goes through instead of answering `Busy` forever.
///
/// Red before the fix: the granted preload turn stood `Running` on the engine
/// and option (a)'s `may_end_model` gate answered the unload `Busy`.
#[test]
fn a_preloaded_model_can_be_unloaded_once_its_load_has_finished() {
    let mut driver = driver();
    let a = cold(&mut driver, "A");
    let replica = engine(&driver, a);
    let turn = driver.core().next_turn();
    preload_loaded(&mut driver, a, turn);

    // `/v1/unload` for the model: no request ever ran on it, and its preload
    // turn ended at its grant, so its engine may be ended.
    let effects = driver.step(Event::Unload(Unload {
        model: a,
        replica: None,
        idle_for: None,
        started_at: None,
    }));
    assert_eq!(
        unload_result(&effects),
        Some(OpResult::Done),
        "a model only its preload ever touched is not busy: {effects:?}"
    );
    let ending = op_of(&effects, OpKind::Unload).expect("the unload ends the resident's engine");
    driver.assert_invariants();
    driver.complete_op(ending, Ok(OpResult::Done));
    assert!(!driver.core().residents.contains(&a), "the model is out");
    assert!(driver.core().unloading.is_none(), "and the claim is cleared");
    assert!(
        matches!(
            driver.core().replicas.get(&replica).map(|entry| &entry.state),
            Some(ReplicaState::Cold)
        ),
        "the replica goes cold"
    );
    driver.assert_invariants();
}

/// Morning question 11 (b): after the preload's grant the turn is `Left` in
/// the books - tombstoned as every leave is, out of the queue and of every
/// running total - and the invariant checker holds after every step. The
/// answer stays the `Reply::Preloaded` the command took; the batch that
/// served it answers no second `Reply::Granted` (F8).
#[test]
fn a_granted_preload_turn_ends_at_its_grant() {
    let mut driver = driver();
    let a = cold(&mut driver, "A");
    let turn = driver.core().next_turn();
    let effects = driver.step(Event::Preload(Preload { turn, model: a }));
    assert!(
        matches!(state(&driver, turn), Some(TurnState::Queued { .. })),
        "the queued preload waits for its engine (T12): {effects:?}"
    );
    driver.assert_invariants();
    let op = op_of(&effects, OpKind::Load).expect("the preload opens the load");
    let served = driver.complete_op(op, Ok(OpResult::Loaded { measured_mib: None }));
    driver.assert_invariants();

    // The batch (T8) just granted the turn - and with the grant it ENDED
    // (morning question 11 (b)): `Left`, like a normal leave (T11), not
    // `Running` on the engine.
    assert_eq!(
        state(&driver, turn),
        Some(TurnState::Left),
        "the pass that granted the preload left it"
    );
    assert!(
        driver.core().tombstones.contains_key(&turn),
        "the leave tombstones it as every T11 leave does"
    );
    assert!(
        driver.core().queue.iter().all(|queued| *queued != turn),
        "the granted turn left the queue"
    );
    // Counted in no running total: it never entered one (T1: a preload holds
    // nothing) and the leave took nothing back it had not given.
    assert_eq!(driver.core().running, 0, "no running total counts it");
    assert_eq!(
        driver.core().running_by.get(&a).copied().unwrap_or(0),
        0,
        "the model's running total counts it nowhere"
    );
    assert_eq!(
        driver.core().in_flight.values().sum::<u64>(),
        0,
        "and no replica's generation counter either"
    );
    // F8: no second answer for it - the batch serves the turn no `Granted`.
    assert!(
        !served
            .iter()
            .any(|effect| matches!(effect, Effect::Reply(Reply::Granted { turn: at, .. }) if *at == turn)),
        "a preload is answered once, by its own `Preloaded`: {served:?}"
    );
    driver.assert_invariants();
}

/// Option (a)'s unload gate, kept exactly as it is: it still guards REAL
/// requests. A request granted on the pre-loaded model runs, holds the gate -
/// the unload answers `Busy` while it runs - and the gate opens with its
/// leave, when the unload goes through.
#[test]
fn a_request_on_the_preloaded_model_still_holds_the_unload_gate() {
    let mut driver = driver();
    let a = cold(&mut driver, "A");
    let replica = engine(&driver, a);
    let preload = driver.core().next_turn();
    preload_loaded(&mut driver, a, preload);

    // A real request for the pre-loaded model: its model is `current` with an
    // empty queue, so the join's admit (T3) grants it at once.
    let request = driver.join(a);
    assert!(
        matches!(state(&driver, request), Some(TurnState::Running { .. })),
        "the request runs on the pre-loaded engine"
    );
    assert_eq!(
        driver.core().running_by.get(&a).copied().unwrap_or(0),
        1,
        "and it counts in the running total, as a preload never did (T1)"
    );
    driver.assert_invariants();

    // Option (a) stays: a running request is the busy the unload answers.
    let effects = driver.step(Event::Unload(Unload {
        model: a,
        replica: None,
        idle_for: None,
        started_at: None,
    }));
    assert_eq!(
        unload_result(&effects),
        Some(OpResult::Busy),
        "F10 answers busy while a real request runs on the model: {effects:?}"
    );
    assert!(
        op_of(&effects, OpKind::Unload).is_none(),
        "no engine op goes out under the running request"
    );
    assert!(driver.core().unloading.is_none(), "and nothing is claimed");
    driver.assert_invariants();

    // The request's leave opens the gate (T11): the unload then goes through.
    let (at, generation) = match state(&driver, request) {
        Some(TurnState::Running { replica, generation }) => (replica, generation),
        other => panic!("the request should run, found {other:?}"),
    };
    driver.step(Event::RequestEnded {
        turn: request,
        replica: at,
        generation,
        summary: None,
    });
    driver.assert_invariants();
    let effects = driver.step(Event::Unload(Unload {
        model: a,
        replica: None,
        idle_for: None,
        started_at: None,
    }));
    assert_eq!(
        unload_result(&effects),
        Some(OpResult::Done),
        "the unload goes through once the request has left: {effects:?}"
    );
    let ending = op_of(&effects, OpKind::Unload).expect("the resident's engine ends");
    driver.complete_op(ending, Ok(OpResult::Done));
    assert!(!driver.core().residents.contains(&a), "and the model is out");
    assert!(
        matches!(
            driver.core().replicas.get(&replica).map(|entry| &entry.state),
            Some(ReplicaState::Cold)
        ),
        "the replica goes cold"
    );
    driver.assert_invariants();
}
