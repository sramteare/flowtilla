//! External sleep control at Core level (task 11c): `sleep_control(wake)`
//! answers busy while a transition or a turn holds the control, sleeps or
//! wakes the current model's engines, records the external sleep (rule E1),
//! and the recorded sleep blocks new turns (rule E2).
//!
//! Python: `serve/tests/test_sleep_control.py`, ported without HTTP. A
//! request is an `Event::Join`, the control is `Event::SleepControl` and its
//! answer the `Reply::Slept` effect, "the engine finished sleeping or waking"
//! an `Event::OpDone` the test sends. Python's `/sleep` answers when the
//! engine call returns; the core answers the control when it accepts it (the
//! order the answers arrive in is the HTTP layer's, task 6b), so the tests
//! assert the accepted answer and the state the completion leaves behind.
//!
//! The idle-supervisor half (which model an idle check may sleep) is task
//! 11b's `tests/idle_sleep.rs`; this file is the external control only.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::time::Duration;

use flowtilla_router::core::state::{Config, Model, Replica};
use flowtilla_router::core::types::{
    Effect, Event, ModelId, Need, OpId, OpKind, OpResult, Outcome, Preload, ReplicaId, ReplicaState, Reply,
    SleepControl, SleepResult, Swap, SwapPhase, TurnId, TurnState,
};
use flowtilla_router::driver::Driver;

/// A driver over a new core: the router's own defaults, co-resident off (T3).
fn driver() -> Driver {
    Driver::new(Config::default())
}

/// Registers one model with one cold engine (T12, P1), its id and replica
/// returned; [`loaded`] then stands the engine up and makes the model
/// `current` - what a finished load leaves behind (task 5b's end state).
fn register(driver: &mut Driver, name: &str) -> (ModelId, ReplicaId) {
    let model = driver.core_mut().next_model();
    let replica = driver.core_mut().next_replica();
    driver
        .core_mut()
        .models
        .insert(model, Model::new(name.to_string(), vec![replica], Vec::new()));
    driver.core_mut().replicas.insert(
        replica,
        Replica {
            cards: None,
            model,
            ram_need: Need::Unmeasured,
            size_bytes: None,
            state: ReplicaState::Cold,
        },
    );
    (model, replica)
}

/// A registered model that has not loaded (T12).
fn cold(driver: &mut Driver, name: &str) -> ModelId {
    register(driver, name).0
}

/// The cold engine stands up: resident at a fresh generation, `current` and
/// resident-listed (T12).
fn loaded(driver: &mut Driver, name: &str) -> ModelId {
    let model = cold(driver, name);
    let up = ReplicaState::Resident {
        placement: None,
        generation: driver.core_mut().next_generation(),
        pid: Some(4242),
        draining: None,
        drain_deadline: None,
    };
    let replica = engine(driver, model);
    driver.core_mut().replicas.get_mut(&replica).expect("the engine").state = up;
    driver.core_mut().current = Some(model);
    driver.core_mut().residents.push(model);
    model
}

/// The model's first engine, the primary (P1).
fn engine(driver: &Driver, model: ModelId) -> ReplicaId {
    let entry = driver.core().models.get(&model).expect("the model");
    entry.replicas.first().copied().expect("the model has an engine")
}

/// A request taking a turn, with the effects it produced.
fn join(driver: &mut Driver, model: ModelId) -> (TurnId, Vec<Effect>) {
    let mark = driver.mark();
    let turn = driver.join(model);
    (turn, driver.effects_since(mark).to_vec())
}

/// A request ended and the engine released it (rule T11): the event names the
/// replica and generation the turn actually runs on.
fn ended(driver: &mut Driver, turn: TurnId) {
    let lease = driver.core().turns.get(&turn).map(|entry| match entry.state {
        TurnState::Running { replica, generation } => Some((replica, generation)),
        TurnState::Queued { .. } | TurnState::Failed | TurnState::Left => None,
    });
    let Some(Some((replica, generation))) = lease else {
        panic!("turn {turn:?} is not running");
    };
    driver.step(Event::RequestEnded {
        turn,
        replica,
        generation,
        summary: None,
    });
}

/// The state of the model's first replica.
fn state_of(driver: &Driver, model: ModelId) -> ReplicaState {
    driver.core().replicas[&engine(driver, model)].state.clone()
}

/// Whether the model and the sleep-control state both record the external
/// sleep (E1: the flag `v1_status.external_sleep` reads).
fn externally_asleep(driver: &Driver, model: ModelId) -> bool {
    driver.core().sleep.external_sleep == Some(model)
        && driver
            .core()
            .models
            .get(&model)
            .is_some_and(|entry| entry.external_sleep)
}

/// The `StartOp` effects among `effects`, as (op, replica, kind).
fn started(effects: &[Effect]) -> Vec<(OpId, ReplicaId, OpKind)> {
    let mut out = Vec::new();
    for effect in effects {
        if let Effect::StartOp { op, replica, kind, .. } = effect {
            out.push((*op, *replica, *kind));
        }
    }
    out
}

/// The started transitions of one kind, by id.
fn ops_of(effects: &[Effect], kind: OpKind) -> Vec<OpId> {
    started(effects)
        .into_iter()
        .filter(|(_, _, started_kind)| *started_kind == kind)
        .map(|(op, _, _)| op)
        .collect()
}

/// The replies among the effects, cloned out of their wrapper.
fn replies(effects: &[Effect]) -> Vec<Reply> {
    let mut out = Vec::new();
    for effect in effects {
        if let Effect::Reply(reply) = effect {
            out.push(reply.clone());
        }
    }
    out
}

/// The refused turns among the effects, as (turn, error).
fn failed(effects: &[Effect]) -> Vec<(TurnId, Outcome)> {
    replies(effects)
        .into_iter()
        .filter_map(|reply| {
            let Reply::Failed { turn, error } = reply else {
                return None;
            };
            Some((turn, error))
        })
        .collect()
}

/// The admitted turns among the effects.
fn granted(effects: &[Effect]) -> Vec<TurnId> {
    replies(effects)
        .into_iter()
        .filter_map(|reply| {
            let Reply::Granted { turn, .. } = reply else {
                return None;
            };
            Some(turn)
        })
        .collect()
}

/// The sleep-control answers among the effects (E1).
fn slept(effects: &[Effect]) -> Vec<SleepResult> {
    let mut out = Vec::new();
    for effect in effects {
        if let Effect::Reply(Reply::Slept { result }) = effect {
            out.push(result.clone());
        }
    }
    out
}

/// An external sleep or wake (rule E1): the event and its answer.
fn control(driver: &mut Driver, wake: bool) -> Vec<Effect> {
    driver.step(Event::SleepControl(SleepControl { wake }))
}

/// The accepted answers must not have granted anything yet either (E2: the
/// control never runs a turn, and wake loads before its model serves).
fn no_grant(effects: &[Effect]) {
    assert!(granted(effects).is_empty(), "a control grants no turn");
    // A swap wake is a `Load` under `LoadKind::Wake` now (task A9), so this one
    // check covers "a control starts no swap wake" as well.
    assert!(ops_of(effects, OpKind::Load).is_empty(), "a control starts no load");
}

/// The external sleep refuses new requests, and the explicit wake loads the
/// engine before its model serves again.
///
/// Python: adapted: `SleepControlTests`'
/// `test_new_turn_during_checkpoint_is_refused_and_cannot_wake` (the refused
/// request wakes nothing) and `test_idempotence_and_explicit_wake` (the sleep
/// answers 503s and the wake loads once) of `test_sleep_control.py` - the 503
/// `/load` half is the preload gate, which lives in `schedule::on_preload`
/// (not this task's file); the wake's load is the `WakeFromSleep` op, which
/// must start before the model serves again.
#[test]
fn sleep_blocks_new_requests_and_wake_loads_first() {
    let mut d = driver();
    let m = loaded(&mut d, "m");

    let e = control(&mut d, false);
    assert_eq!(slept(&e), vec![SleepResult::Asleep]);
    let sleep_op = ops_of(&e, OpKind::Sleep).pop().expect("the sleep starts");
    assert_eq!(started(&e)[0].1, engine(&d, m));
    d.complete_op(sleep_op, Ok(OpResult::Done));
    assert!(matches!(state_of(&d, m), ReplicaState::Asleep { external: true, .. }));
    assert!(externally_asleep(&d, m));

    // The request is refused while the model is externally asleep (E2).
    let (_, e) = join(&mut d, m);
    assert_eq!(failed(&e).len(), 1, "the request is refused");
    assert!(matches!(failed(&e)[0].1, Outcome::GpuBusy { .. }));
    assert_eq!(
        ops_of(&e, OpKind::WakeFromSleep),
        Vec::new(),
        "a refused request wakes nothing"
    );

    // The explicit wake: the transition starts now, and only the pass that
    // follows its completion lets the model serve again (E1: wake every
    // resident; the load answers before any grant).
    let mark = d.mark();
    let e = control(&mut d, true);
    assert_eq!(slept(&e), vec![SleepResult::Awake]);
    let wake_op = ops_of(&e, OpKind::WakeFromSleep).pop().expect("the wake starts");
    no_grant(&e);
    let wake_ops_before = ops_of(d.effects_since(mark), OpKind::WakeFromSleep);
    assert_eq!(wake_ops_before.len(), 1);

    d.complete_op(wake_op, Ok(OpResult::Done));
    assert!(matches!(state_of(&d, m), ReplicaState::Resident { .. }));
    assert!(!externally_asleep(&d, m));
    let (_, e) = join(&mut d, m);
    assert_eq!(granted(&e).len(), 1, "the request is admitted again");
    assert!(failed(&e).is_empty(), "and not refused");
}

/// The Python's `test_other_models_cannot_swap_while_external_owner_holds_gpu`
/// preload half (F8's sleep gate, E2): while the external owner holds the GPU,
/// a preload of another model is refused `GpuBusy` and starts no swap.
///
/// Python: tests/test_sleep_control.py::SleepControlTests::test_other_models_cannot_swap_while_external_owner_holds_gpu
/// adapted: a preload is a turn-less command, so the refusal is a `Reply::Error`
/// (M4) rather than a failed turn; that test's join half is the E2 refusal
/// `sleep_blocks_new_requests_and_wake_loads_first` pins.
#[test]
fn a_preload_is_refused_while_the_external_owner_holds_the_gpu() {
    let mut d = driver();
    let m = loaded(&mut d, "m");
    let other = cold(&mut d, "other");

    // The external sleep takes the GPU control and finishes (E1).
    let e = control(&mut d, false);
    let sleep_op = ops_of(&e, OpKind::Sleep).pop().expect("the sleep starts");
    d.complete_op(sleep_op, Ok(OpResult::Done));
    assert!(externally_asleep(&d, m));

    // A preload of another model is refused while the control is held (E2):
    // the turn-less `GpuBusy` (M4), and no engine, no turn, no swap.
    let turn = d.core().next_turn();
    let effects = d.step(Event::Preload(Preload { turn, model: other }));
    assert_eq!(
        replies(&effects),
        vec![Reply::Error {
            error: Outcome::GpuBusy {
                message: "GPU control is held; POST /wake before loading a model".to_string(),
                engine_refused: false,
            },
        }],
        "the preload must be refused with the GPU-control message"
    );
    assert!(started(&effects).is_empty(), "a refused preload starts no engine");
    assert!(d.core().queue.is_empty(), "the refusal books no turn");
    assert!(!d.core().turns.contains_key(&turn), "the refusal books no turn");
    assert!(d.core().swap.is_none(), "the refusal starts no swap");
    d.assert_invariants();
}

/// The Python's `test_idempotence_and_explicit_wake`: both controls are
/// idempotent - a second sleep asks the engine once, a second wake wakes it
/// once - and the recorded external sleep is gone after the wake.
///
/// Python: tests/test_sleep_control.py::SleepControlTests::test_idempotence_and_explicit_wake
/// adapted: `/load` and chat both arrive here as `Event::Join`, and the
/// `v1_status` reads are the core's state.
#[test]
fn idempotence_and_explicit_wake() {
    let mut d = driver();
    let m = loaded(&mut d, "m");

    // The second sleep while the first is under way: the same answer, no
    // second engine transition (the Python counts `engine.sleeps == 1`).
    let e = control(&mut d, false);
    assert_eq!(slept(&e), vec![SleepResult::Asleep]);
    let sleep_op = ops_of(&e, OpKind::Sleep).pop().expect("one sleep");
    let e = control(&mut d, false);
    assert_eq!(slept(&e), vec![SleepResult::Asleep], "a sleep under way answers asleep");
    assert_eq!(started(&e), Vec::new(), "and starts nothing");
    d.complete_op(sleep_op, Ok(OpResult::Done));
    assert!(externally_asleep(&d, m));

    // The second sleep after the first ended: `asleep` again, still one.
    let e = control(&mut d, false);
    assert_eq!(slept(&e), vec![SleepResult::Asleep]);
    assert_eq!(started(&e), Vec::new(), "the engine is asked once");
    assert!(d.core().sleep.external_sleep.is_some(), "the flag stays recorded");
    assert!(d.core().models.get(&m).is_some_and(|entry| entry.external_sleep));

    // New requests are refused, and the refusal wakes nothing.
    let (_, e) = join(&mut d, m);
    assert_eq!(failed(&e).len(), 1);
    assert_eq!(ops_of(&e, OpKind::WakeFromSleep), Vec::new());

    // The wake is idempotent the same way: while it runs it replays `awake`,
    // and once the engine is awake a further wake starts nothing.
    let e = control(&mut d, true);
    assert_eq!(slept(&e), vec![SleepResult::Awake]);
    let wake_op = ops_of(&e, OpKind::WakeFromSleep).pop().expect("one wake");
    let e = control(&mut d, true);
    assert_eq!(slept(&e), vec![SleepResult::Awake], "a wake under way answers awake");
    assert_eq!(started(&e), Vec::new(), "and starts nothing");
    d.complete_op(wake_op, Ok(OpResult::Done));

    let e = control(&mut d, true);
    assert_eq!(slept(&e), vec![SleepResult::Awake], "already awake answers awake");
    assert_eq!(started(&e), Vec::new(), "and wakes nothing again");
    assert!(d.core().sleep.external_sleep.is_none(), "the flag is gone");
    assert!(!d.core().models.get(&m).is_some_and(|entry| entry.external_sleep));
}

/// The Python's `test_busy_does_not_sleep_or_hold_ownership`: a running turn
/// answers busy, and the refused control neither sleeps the engine nor takes
/// the external-sleep ownership.
///
/// Python: tests/test_sleep_control.py::SleepControlTests::test_busy_does_not_sleep_or_hold_ownership
#[test]
fn busy_does_not_sleep_or_hold_ownership() {
    let mut d = driver();
    let m = loaded(&mut d, "m");
    let turn = d.join(m);
    assert_eq!(granted(d.effects_since(0)).len(), 1, "the turn runs");

    let e = control(&mut d, false);
    assert_eq!(slept(&e), vec![SleepResult::Busy]);
    assert_eq!(started(&e), Vec::new(), "the engine is not slept");
    assert!(d.core().sleep.external_sleep.is_none(), "no ownership is taken");
    assert!(d.core().sleep.op.is_none());
    assert!(!d.core().models.get(&m).is_some_and(|entry| entry.external_sleep));

    ended(&mut d, turn);
}

/// The Python's `test_sleep_checks_service_queue_and_control_lock`: a queued
/// turn answers busy, and so does another transition holding the control;
/// neither sleeps the engine.
///
/// Python: tests/test_sleep_control.py::SleepControlTests::test_sleep_checks_service_queue_and_control_lock
/// adapted: the engine's `ctl` lock - another transition holding the engine -
/// is at Core level the swap claim, the busy guard E1 names.
#[test]
fn sleep_checks_service_queue_and_control_lock() {
    let mut d = driver();
    let m = cold(&mut d, "m");

    // A queued turn (the Python's `status["queued"] = 1`).
    let turn = d.join(m);
    let e = control(&mut d, false);
    assert_eq!(slept(&e), vec![SleepResult::Busy], "a queued turn answers busy");
    assert_eq!(started(&e), Vec::new());
    d.step(Event::Unsubmitted(turn));

    // The control lock: a swap under way.
    let m = loaded(&mut d, "n");
    d.core_mut().swap = Some(Swap {
        op: None,
        target: m,
        from: None,
        olds: Vec::new(),
        phase: SwapPhase::Unloading,
        since: d.now(),
        waiting: 0,
        waking: Vec::new(),
    });
    let e = control(&mut d, false);
    assert_eq!(slept(&e), vec![SleepResult::Busy], "a held control answers busy");
    assert_eq!(started(&e), Vec::new(), "the engine is not slept");
    d.core_mut().swap = None;
}

/// The Python's `test_ram_unsupported_and_dead_engine_are_not_success`: a
/// dead engine is `not loaded` and takes no ownership, and an engine that
/// cannot sleep stays awake with the refused control leaving no flag behind.
///
/// Python: tests/test_sleep_control.py::SleepControlTests::test_ram_unsupported_and_dead_engine_are_not_success
/// adapted: the `_sleep_fits` RAM check reads the server's RAM accounting
/// before the Python claims, and the core's admission answer for it is the
/// integration's (the report); the engine's `can_sleep` is only learned from
/// its answer, so `Unsupported` arrives as the op's completion.
#[test]
fn ram_unsupported_and_dead_engine_are_not_success() {
    let mut d = driver();

    // Nothing loaded: not loaded, no ownership (the Python's `engine.up =
    // False` and `router.external_sleep is None`).
    let e = control(&mut d, false);
    assert_eq!(slept(&e), vec![SleepResult::NotLoaded]);
    assert_eq!(started(&e), Vec::new());
    assert!(d.core().sleep.external_sleep.is_none());

    // A model that is `current` whose engine died: the same answer.
    let m = loaded(&mut d, "m");
    let r = engine(&d, m);
    d.core_mut().replicas.get_mut(&r).expect("the engine").state = ReplicaState::Cold;
    let e = control(&mut d, false);
    assert_eq!(slept(&e), vec![SleepResult::NotLoaded]);
    assert_eq!(started(&e), Vec::new());
    assert!(d.core().sleep.external_sleep.is_none());

    // An engine that cannot sleep: it stays awake and the refused control
    // leaves no external sleep behind (the Python's 501 `unsupported`). The
    // Python's fixture has the one service: the dead `m` is out of the books
    // before `u` stands up, or the E1 two-residents busy rule would answer
    // the control over both of them.
    d.core_mut().residents.clear();
    d.core_mut().current = None;
    let m = loaded(&mut d, "u");
    let e = control(&mut d, false);
    assert_eq!(slept(&e), vec![SleepResult::Asleep]);
    let sleep_op = ops_of(&e, OpKind::Sleep).pop().expect("the sleep starts");
    let e = d.complete_op(sleep_op, Ok(OpResult::Unsupported));
    assert!(
        matches!(state_of(&d, m), ReplicaState::Resident { .. }),
        "it stays awake"
    );
    assert_eq!(slept(&e), Vec::new(), "the answer was given at the accept");
    assert!(
        d.core().sleep.external_sleep.is_none(),
        "a refused sleep holds no ownership"
    );
    assert!(!d.core().models.get(&m).is_some_and(|entry| entry.external_sleep));
}

/// The Python's `test_failed_wake_keeps_automatic_admission_blocked`: a wake
/// the memory refuses leaves the model asleep and still blocked, and a later
/// wake succeeds.
///
/// Python: tests/test_sleep_control.py::SleepControlTests::test_failed_wake_keeps_automatic_admission_blocked
#[test]
fn failed_wake_keeps_automatic_admission_blocked() {
    let mut d = driver();
    let m = loaded(&mut d, "m");
    let e = control(&mut d, false);
    let sleep_op = ops_of(&e, OpKind::Sleep).pop().expect("the sleep starts");
    d.complete_op(sleep_op, Ok(OpResult::Done));

    let mark = d.mark();
    let e = control(&mut d, true);
    assert_eq!(slept(&e), vec![SleepResult::Awake]);
    let wake_op = ops_of(&e, OpKind::WakeFromSleep).pop().expect("the wake starts");
    // The wake is refused for memory: the engine stays asleep (the Python's
    // `engine.asleep` and `svc.external_sleep`).
    d.complete_op(
        wake_op,
        Err(Outcome::GpuBusy {
            message: "another process".to_string(),
            engine_refused: false,
        }),
    );
    assert!(
        matches!(state_of(&d, m), ReplicaState::Asleep { external: true, .. }),
        "it stays asleep"
    );
    assert!(externally_asleep(&d, m), "and stays blocked");
    assert_eq!(
        ops_of(d.effects_since(mark), OpKind::WakeFromSleep).len(),
        1,
        "the refused wake woke nothing more"
    );

    // Automatic admission stays blocked.
    let (_, e) = join(&mut d, m);
    assert_eq!(failed(&e).len(), 1, "the request is refused again");

    // The memory free now: the control wakes it and the model serves.
    let e = control(&mut d, true);
    assert_eq!(slept(&e), vec![SleepResult::Awake]);
    let wake_op = ops_of(&e, OpKind::WakeFromSleep).pop().expect("the second wake starts");
    d.complete_op(wake_op, Ok(OpResult::Done));
    assert!(matches!(state_of(&d, m), ReplicaState::Resident { .. }));
    let (_, e) = join(&mut d, m);
    assert_eq!(failed(&e), Vec::new(), "admission is open again");
    assert_eq!(granted(&e).len(), 1);
}

/// The Python's `test_failed_sleep_does_not_report_release`: a sleep the
/// engine dies on reports no release - the model keeps neither the asleep
/// state nor the external-sleep flag.
///
/// Python: tests/test_sleep_control.py::SleepControlTests::test_failed_sleep_does_not_report_release
/// adapted: the 503 is the HTTP shape of the refused control; the core
/// answers at the accept and the death arrives as the op's completion.
#[test]
fn failed_sleep_does_not_report_release() {
    let mut d = driver();
    let m = loaded(&mut d, "m");
    let e = control(&mut d, false);
    assert_eq!(slept(&e), vec![SleepResult::Asleep]);
    let sleep_op = ops_of(&e, OpKind::Sleep).pop().expect("the sleep starts");
    d.complete_op(
        sleep_op,
        Err(Outcome::EngineDied {
            message: "checkpoint failed".to_string(),
        }),
    );

    assert!(!externally_asleep(&d, m), "no external sleep is reported");
    assert!(
        !d.core().models.get(&m).is_some_and(|entry| entry.external_sleep),
        "svc.external_sleep is false"
    );
    assert!(
        d.core().sleep.target.is_none() && d.core().sleep.op.is_none(),
        "nothing is under way"
    );
    // The engine died: it is gone, and the next request starts it again (E1's
    // `not loaded`), so no flag may block the model.
    let (_, e) = join(&mut d, m);
    assert_eq!(failed(&e), Vec::new(), "the model is not blocked");
}

/// The Python's `test_sidecar_is_released_and_failure_stays_latched`: a sleep
/// whose engine checkpoint landed leaves the engine asleep and the recorded
/// external sleep latched even when the vision sidecar's release fails after
/// it - the model stays blocked until an explicit wake.
///
/// Python: tests/test_sleep_control.py::SleepControlTests::test_sidecar_is_released_and_failure_stays_latched
/// adapted: the `Backend` has no sleep op that checkpoints the engine and the
/// sidecar together (task 6b-3), so the sidecar's failed `unload` is no
/// completion the core can be handed. What the core owns is the shape the
/// raise leaves behind, and that is the checkpoint's landing: `Service.sleep`
/// latches `external_sleep` before the encoder's unload, and the ported
/// completion is the one that carries the landing - the latch then stays, as
/// the accept's record says, where [`failed_sleep_does_not_report_release`]
/// backs it out for the checkpoint's own failure; the next request is refused
/// as the Python's `/load` answers 503. The 503 `/sleep` is the HTTP shape
/// (task 6b): the core answers the control at the accept.
#[test]
fn sidecar_release_failure_keeps_the_latch() {
    let mut d = driver();
    let m = loaded(&mut d, "m");
    let e = control(&mut d, false);
    assert_eq!(slept(&e), vec![SleepResult::Asleep]);
    let sleep_op = ops_of(&e, OpKind::Sleep).pop().expect("the sleep starts");
    // The checkpoint landed - the state `Service.sleep` is in when the
    // encoder's `unload` raises, its `external_sleep` set before the raise.
    d.complete_op(sleep_op, Ok(OpResult::Done));

    assert!(
        matches!(state_of(&d, m), ReplicaState::Asleep { external: true, .. }),
        "the engine is asleep: {:?}",
        state_of(&d, m)
    );
    assert!(
        externally_asleep(&d, m),
        "svc.external_sleep stays set and the router's recorded sleep is this model's"
    );
    // The model stays blocked: the next request is refused as the Python's
    // `/load` answers 503, and the repeat control answers already-asleep.
    let (turn, e) = join(&mut d, m);
    let refusals = failed(&e);
    assert_eq!(refusals.len(), 1, "the latched sleep blocks the turn (E2)");
    assert!(
        matches!(&refusals[0].1, Outcome::GpuBusy { message, .. } if message.contains("GPU control is held")),
        "{:?}",
        refusals[0].1
    );
    assert_eq!(d.core().turns[&turn].state, TurnState::Failed);
    let e = control(&mut d, false);
    assert_eq!(slept(&e), vec![SleepResult::Asleep], "already asleep");
    d.assert_invariants();
}

/// The Python's `test_unload_and_shutdown_never_restore_external_gpu_state`:
/// neither the unload nor the shutdown wakes an externally asleep engine or
/// clears the recorded sleep.
///
/// Python: tests/test_sleep_control.py::SleepControlTests::test_unload_and_shutdown_never_restore_external_gpu_state
/// The Python's order is the one ported here: the `/wake` (L141) comes **before**
/// `router.stop()` (L144), and after the stop a control answers `busy`
/// (`Router.sleep_control`, `serve/router.py` L791: `if self.stopping … return
/// "busy"`). What is checked is that neither the wake nor the shutdown restores the
/// external GPU state: the engine is discarded, never woken, and the recorded sleep
/// outlives the stop request.
#[test]
fn unload_and_shutdown_never_restore_external_gpu_state() {
    let mut d = driver();
    let m = loaded(&mut d, "m");
    let e = control(&mut d, false);
    let sleep_op = ops_of(&e, OpKind::Sleep).pop().expect("the sleep starts");
    d.complete_op(sleep_op, Ok(OpResult::Done));
    assert!(externally_asleep(&d, m));

    // The explicit wake before the stop: it answers and wakes the engine
    // (`serve/service.py`'s `wake_from_sleep`), which is the Python's L141.
    let e = control(&mut d, true);
    assert_eq!(slept(&e), vec![SleepResult::Awake]);
    let wake_op = ops_of(&e, OpKind::WakeFromSleep).pop().expect("the wake starts");
    d.complete_op(wake_op, Ok(OpResult::Done));
    assert!(!externally_asleep(&d, m), "the wake gave the GPU back");

    // Put it back to sleep, the way the Python does before it stops (L143).
    let e = control(&mut d, false);
    let sleep_op = ops_of(&e, OpKind::Sleep).pop().expect("the sleep starts");
    d.complete_op(sleep_op, Ok(OpResult::Done));
    assert!(externally_asleep(&d, m));

    // The shutdown: it never wakes the engine (the Python's `wakes == 0`) and
    // never clears the recorded sleep on the way out.
    let mark = d.mark();
    d.step(Event::Stop);
    assert_eq!(
        ops_of(d.effects_since(mark), OpKind::WakeFromSleep),
        Vec::new(),
        "the shutdown wakes nothing"
    );
    assert!(externally_asleep(&d, m), "the sleep outlives the stop request");

    // After the stop a request is refused and a control answers busy: no swap or
    // external owner may overlap a shutdown (`serve/router.py` L791).
    let (_, e) = join(&mut d, m);
    assert_eq!(failed(&e).len(), 1);
    let e = control(&mut d, true);
    assert_eq!(slept(&e), vec![SleepResult::Busy], "the stop holds the control");
    assert!(ops_of(&e, OpKind::WakeFromSleep).is_empty(), "and wakes nothing");
}

/// The Python's `test_new_turn_during_checkpoint_is_refused_and_cannot_wake`:
/// while the sleep transition runs, a new turn is refused and a wake is
/// busy - the transition finishes as a sleep, unwoken.
///
/// Python: tests/test_sleep_control.py::SleepControlTests::test_new_turn_during_checkpoint_is_refused_and_cannot_wake
#[test]
fn new_turn_during_checkpoint_is_refused_and_cannot_wake() {
    let mut d = driver();
    let m = loaded(&mut d, "m");
    let e = control(&mut d, false);
    assert_eq!(slept(&e), vec![SleepResult::Asleep]);
    let sleep_op = ops_of(&e, OpKind::Sleep).pop().expect("the sleep starts");

    // The turn that arrives mid-checkpoint is refused (E2, and the Python's
    // `GpuBusy`), and the wake is busy: the sleep holds the control.
    let (_, e) = join(&mut d, m);
    assert_eq!(failed(&e).len(), 1, "the new turn is refused");
    assert!(matches!(failed(&e)[0].1, Outcome::GpuBusy { .. }));
    let turn = failed(&e)[0].0;
    let e = control(&mut d, true);
    assert_eq!(slept(&e), vec![SleepResult::Busy], "the wake is busy");
    assert_eq!(ops_of(&e, OpKind::WakeFromSleep), Vec::new(), "and wakes nothing");
    d.step(Event::Leave(turn));

    // The transition finishes as a sleep, with no wake in sight (the
    // Python's `(200, asleep)` and `wakes == 0`), and only then may it wake.
    d.complete_op(sleep_op, Ok(OpResult::Done));
    assert!(matches!(state_of(&d, m), ReplicaState::Asleep { external: true, .. }));
    let all_wakes: Vec<OpId> = d
        .effects()
        .iter()
        .filter_map(|effect| {
            let Effect::StartOp { op, kind, .. } = effect else {
                return None;
            };
            (*kind == OpKind::WakeFromSleep).then_some(*op)
        })
        .collect();
    assert!(all_wakes.is_empty(), "nothing woke during the checkpoint");
    let e = control(&mut d, true);
    assert_eq!(slept(&e), vec![SleepResult::Awake]);
    assert_eq!(ops_of(&e, OpKind::WakeFromSleep).len(), 1);
}

/// The Python's `test_a_disconnected_controller_does_not_abandon_the
/// _transition`: losing the requester does not cancel a transition - it
/// finishes and records its state - and the lost control is safely retried.
///
/// Python: tests/test_sleep_control.py::SleepControlTests::test_a_disconnected_controller_does_not_abandon_the_transition
/// adapted: the disconnected HTTP client has no core shape (task 6b); what
/// is portable is that the core has no way to cancel a transition and that
/// the retried control answers idempotently.
#[test]
fn disconnected_controller_does_not_abandon_the_transition() {
    let mut d = driver();
    let m = loaded(&mut d, "m");

    // The sleep's transition: nothing the controller can do now stops it;
    // it finishes and the external sleep stands.
    let e = control(&mut d, false);
    let sleep_op = ops_of(&e, OpKind::Sleep).pop().expect("the sleep starts");
    d.complete_op(sleep_op, Ok(OpResult::Done));
    assert!(externally_asleep(&d, m), "the lost answer does not undo the sleep");
    let e = control(&mut d, false);
    assert_eq!(slept(&e), vec![SleepResult::Asleep], "the retry answers asleep");
    assert_eq!(started(&e), Vec::new(), "and starts nothing");

    // The wake's transition the same way.
    let e = control(&mut d, true);
    let wake_op = ops_of(&e, OpKind::WakeFromSleep).pop().expect("the wake starts");
    d.complete_op(wake_op, Ok(OpResult::Done));
    assert!(!externally_asleep(&d, m), "the wake stands");
    let e = control(&mut d, true);
    assert_eq!(slept(&e), vec![SleepResult::Awake], "the retry answers awake");
    assert_eq!(started(&e), Vec::new(), "and starts nothing");
}

/// The clock never runs during a control: `Tick` while a transition is under
/// way neither starts a second one nor wakes the sleeping model for a queued
/// head, because the queue cannot fill up (E2) - a control is a claim (E1).
///
/// Python: adapted: the idle supervisor's gates (`test_sleep.py::IdleSleep`)
/// are 11b's; this pins the E1 claim against the core's deadline only.
#[test]
fn a_control_claim_holds_the_idle_check() {
    let mut d = driver();
    let m = loaded(&mut d, "m");
    let e = control(&mut d, false);
    let sleep_op = ops_of(&e, OpKind::Sleep).pop().expect("the sleep starts");
    d.complete_op(sleep_op, Ok(OpResult::Done));

    // Asleep and claimed: the idle check, driven by the deadline, changes
    // nothing (11b's `idle_blocked` on the E1/E2 state).
    let now = d.now();
    let e = flowtilla_router::sleep::idle_check(
        d.core_mut(),
        &flowtilla_router::sleep::IdleBounds::sleep_after(Duration::from_secs(1)),
        now,
    );
    d.assert_invariants();
    assert_eq!(started(&e), Vec::new(), "the check does not touch a claimed model");
    assert!(externally_asleep(&d, m));
}

/// The review's M3: a successful wake restores the replica's process identity.
/// The `Asleep` and `Waking` states carry no pid (the enum gives them none), so
/// the fold reads it back from the core's pid tree - the actor's own knowledge
/// of the engine, which lives on while the engine sleeps (rule R1.2, as the
/// sleep fold's "stays awake" branch already does). Leaving it `None` makes the
/// engine's later `ProcessExited` unmatchable
/// (`placements::on_process_exited` requires `replica_pid == Some(pid)`) and
/// the replica stays `Resident` over a dead engine; an `Unload` opened from it
/// would carry `pid: None` too, so an overrun could not kill the corpse.
///
/// Python: wake does not change the service's process identity.
#[test]
fn a_wake_restores_the_replicas_pid() {
    let mut d = driver();
    let m = loaded(&mut d, "m");
    let replica = engine(&d, m);
    // The engine's process is the router's (rule R1.2): the tree lives on while
    // the engine sleeps.
    d.core_mut().pids.insert(replica, vec![4242]);

    let e = control(&mut d, false);
    let sleep_op = ops_of(&e, OpKind::Sleep).pop().expect("one sleep");
    d.complete_op(sleep_op, Ok(OpResult::Done));
    assert!(externally_asleep(&d, m));

    let e = control(&mut d, true);
    let wake_op = ops_of(&e, OpKind::WakeFromSleep).pop().expect("one wake");
    d.complete_op(wake_op, Ok(OpResult::Done));
    assert!(matches!(state_of(&d, m), ReplicaState::Resident { .. }));
    assert!(
        matches!(state_of(&d, m), ReplicaState::Resident { pid: Some(4242), .. }),
        "the wake restored the pid: {:?}",
        state_of(&d, m)
    );

    // The engine's process exits: the report names the pid and the generation
    // the replica is at, and the placement fold takes the dead engine to Cold.
    let ReplicaState::Resident { generation, .. } = state_of(&d, m) else {
        panic!("the engine is not resident: {:?}", state_of(&d, m));
    };
    d.step(Event::ProcessExited { pid: 4242, generation });
    assert_eq!(
        state_of(&d, m),
        ReplicaState::Cold,
        "the dead engine is not left resident over its corpse"
    );
    d.assert_invariants();
}
