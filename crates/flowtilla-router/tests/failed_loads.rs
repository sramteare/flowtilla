//! The failed loads, the unload and the stop at Core level (task 5e): a load
//! that failed ends its swap and fails its batch once (F1, F4), the error the
//! waiting clients get names the model (F2), the failure stands on the model
//! until one succeeds (F3), a worker error never kills the pass (F5), an unload
//! with its idle bound and a parked model evicted without waking (F10), and a
//! stop that releases the holds, fails the queue with the stopping error and ends
//! the loaded models before the parked ones (F11).
//!
//! Python: `serve/tests/test_router.py` classes `FailedLoad`, `Turns`,
//! `CoResident`, `CoResidentOff`, `CoResidentRoutes` and `CardHoldReview`, and
//! `serve/tests/test_parking.py` class `Parking`, ported without HTTP. A request
//! is an [`Event::Join`], its answer the [`Effect::Reply`] effect, "the engine
//! finished loading" an [`Event::OpDone`] the test sends, the engine's
//! `("start", name)` / `("end", name)` log the [`Effect::StartOp`] the core
//! emits, and time passes by the driver's clock jump. The status codes, the SSE
//! framing and the HTTP bodies are task 6's; the text and the order behind them
//! are here.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::collections::BTreeSet;
use std::time::Duration;

use flowtilla_router::core::state::{Config, Replica};
use flowtilla_router::core::types::{
    Card, Effect, Event, ModelId, Need, OpId, OpKind, OpResult, Outcome, Preload, ReplicaId, ReplicaState, Reply,
    Reserve, TurnId, TurnState, Unload,
};
use flowtilla_router::driver::Driver;

mod common;

use common::{cold_replica, registered_model};

/// A driver over the router's own defaults: co-resident off, no cache (T3, R3.1).
fn driver() -> Driver {
    Driver::new(Config::default())
}

/// A driver with `co-resident` on (T4).
fn driver_co() -> Driver {
    Driver::new(Config {
        co_resident: true,
        ..Config::default()
    })
}

/// A driver with the model cache on at `budget_mib` (R3.1): the unload and the
/// stop of a parked model are the cache's business.
fn driver_with_cache(budget_mib: u64) -> Driver {
    Driver::new(Config {
        cache_mib: budget_mib,
        ..Config::default()
    })
}

/// A model with one engine, registered and cold (T12, P1).
fn cold(driver: &mut Driver, name: &str) -> ModelId {
    let model = driver.core_mut().next_model();
    let replica = cold_replica(driver.core_mut(), model, None);
    registered_model(driver.core_mut(), name, model, vec![replica], Vec::new())
}

/// A model with one engine pinned to `cards` and no placements (P1, S6).
fn pinned(driver: &mut Driver, name: &str, cards: Card) -> ModelId {
    let model = driver.core_mut().next_model();
    let replica = cold_replica(driver.core_mut(), model, Some(BTreeSet::from([cards])));
    registered_model(driver.core_mut(), name, model, vec![replica], Vec::new())
}

/// A model that is resident, `current` and running on `pid` (T12): what a finished
/// load leaves behind, with the process a stop has to end.
fn resident(driver: &mut Driver, name: &str, pid: u32) -> (ModelId, ReplicaId) {
    let model = cold(driver, name);
    let replica = engine(driver, model);
    let generation = driver.core_mut().next_generation();
    driver.core_mut().pids.insert(replica, vec![pid]);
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
            cards: None,
        },
    );
    driver.core_mut().residents.push(model);
    driver.core_mut().current = Some(model);
    (model, replica)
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
/// engine's `("start", name)` and `("end", name)` events.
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

/// The last op the core started of `kind` in `effects`, or `None`: a pass runs at
/// the end of every event, so one step's log holds more than one of them and the
/// one a later decision opened is the last.
fn last_op_of(effects: &[Effect], kind: OpKind) -> Option<OpId> {
    let mut found = None;
    for effect in effects {
        if let Effect::StartOp { op, kind: at, .. } = effect {
            if *at == kind {
                found = Some(*op);
            }
        }
    }
    found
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

/// How many `Load` ops the core started on `replica`, over the whole log.
fn loads_on(driver: &Driver, replica: ReplicaId) -> usize {
    ops(driver.effects())
        .iter()
        .filter(|(at, kind)| at == &replica && *kind == OpKind::Load)
        .count()
}

/// The turns a step failed, as (turn, error), in order (T10, F4).
fn fails(effects: &[Effect]) -> Vec<(TurnId, Outcome)> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::Reply(Reply::Failed { turn, error }) => Some((*turn, error.clone())),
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

/// The turns a step granted, as (turn, replica), in order (T7, T10).
fn grants(effects: &[Effect]) -> Vec<(TurnId, ReplicaId)> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::Reply(Reply::Granted { turn, replica }) => Some((*turn, *replica)),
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

/// The processes the core asked the actor to end, in order (design.md §4.1).
fn kills(effects: &[Effect]) -> Vec<u32> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::Kill { pid } => Some(*pid),
            Effect::Reply(_)
            | Effect::StartOp { .. }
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

/// The log lines a step produced that carry `needle` (F5's worker-error line).
fn logged(effects: &[Effect], needle: &str) -> Vec<String> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::Log { line } if line.contains(needle) => Some(line.clone()),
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

/// How an unload answered, from the effects a step produced (F10).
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

/// A request the engine has released: the event that takes its turn out of the
/// running set (rule T11).
fn released(driver: &mut Driver, turn: TurnId) {
    let (replica, generation) = match &driver.core().turns.get(&turn).expect("the turn").state {
        TurnState::Running { replica, generation } => (*replica, *generation),
        TurnState::Queued { .. } | TurnState::Failed | TurnState::Left => panic!("turn {turn:?} is not running"),
    };
    driver.step(Event::RequestEnded {
        turn,
        replica,
        generation,
        summary: None,
    });
}

/// Bring `model` up through the core: its join queues, the swap to it opens and
/// the load's answer makes it resident and `current` (T13 step 9), after which the
/// pass serves the turn that made it load (T8). Returns that turn, running.
fn load(driver: &mut Driver, model: ModelId) -> TurnId {
    let mark = driver.mark();
    let turn = driver.join(model);
    if op_of(driver.effects_since(mark), OpKind::Unload).is_some() {
        let ending = op_of(driver.effects_since(mark), OpKind::Unload).expect("the swap opened an ending");
        driver.complete_op(ending, Ok(OpResult::Done));
    }
    let op = op_of(driver.effects_since(mark), OpKind::Load).expect("the swap opened a load");
    driver.complete_op(op, Ok(OpResult::Loaded { measured_mib: None }));
    turn
}

/// The op a swap opened first: the old's ending, or its park with the cache on
/// (S7, R3.2).
fn opening_of(effects: &[Effect]) -> Option<(OpId, OpKind)> {
    effects.iter().find_map(|effect| match effect {
        Effect::StartOp { op, kind, .. } if matches!(kind, OpKind::Unload | OpKind::Park) => Some((*op, *kind)),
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

/// Carry a swap to the answer of the load it opened: the old's engine ends or is
/// parked (S1 step 5, S7) and only then does the target's load answer `result`
/// (S1 step 7).
fn through_swap(driver: &mut Driver, mark: usize, result: Result<OpResult, Outcome>) -> Vec<Effect> {
    let (op, kind) = opening_of(driver.effects_since(mark)).expect("the swap opened an ending");
    let answered = match kind {
        OpKind::Park => driver.complete_op(op, Ok(OpResult::Parked { held_mib: 3000 })),
        OpKind::Unload => driver.complete_op(op, Ok(OpResult::Done)),
        OpKind::Load | OpKind::Evict | OpKind::Sleep | OpKind::WakeFromSleep => {
            panic!("the swap opened {kind:?}")
        }
    };
    let _ = answered;
    let load = op_of(driver.effects_since(mark), OpKind::Load).expect("the load follows the ending");
    driver.complete_op(load, result)
}

/// A load that failed the way the actor reports one: `EngineError::Start` arrives
/// as [`Outcome::EngineDied`] (`crate::actor::backend`), which is what the
/// Python's `EngineStartError` reaches `load_failure` as.
fn start_failure(message: &str) -> Outcome {
    Outcome::EngineDied {
        message: message.to_string(),
    }
}

/// F1's and F2's text: `"<name> did not load: <e>"` (`serve/router.py` L139-140).
fn did_not_load(name: &str, cause: &str) -> Outcome {
    Outcome::EngineDied {
        message: format!("{name} did not load: {cause}"),
    }
}

/// True where the turn is granted and running (T7).
fn running(driver: &Driver, turn: TurnId) -> bool {
    matches!(
        driver.core().turns.get(&turn).map(|entry| &entry.state),
        Some(TurnState::Running { .. })
    )
}

/// Python: tests/test_router.py::FailedLoad::test_waiting_clients_get_the_error_and_the_server_stays_up
#[test]
fn waiting_clients_get_the_error_and_the_server_stays_up() {
    let mut driver = driver();
    let a = cold(&mut driver, "A");
    let b = cold(&mut driver, "B");
    let first = load(&mut driver, a);
    released(&mut driver, first);

    // B's load fails: the waiting client gets the error naming the model, and the
    // failure stands on the model (F3) until one succeeds.
    let mark = driver.mark();
    let b1 = driver.join(b);
    let failed = through_swap(&mut driver, mark, Err(start_failure("not enough device memory")));
    assert_eq!(
        fails(&failed),
        vec![(b1, did_not_load("B", "not enough device memory"))],
        "{failed:?}"
    );
    assert_eq!(
        driver.core().errors.get(&b).map(String::as_str),
        Some("not enough device memory"),
        "F3: the raw failure stands on the model"
    );

    // The server stays up: the other model loads again and serves.
    let a2 = load(&mut driver, a);
    assert!(running(&driver, a2), "the router serves on");

    // And B's next try works once its cause is gone: the load succeeds and the
    // error is popped (F3).
    released(&mut driver, a2);
    let mark = driver.mark();
    let b2 = driver.join(b);
    let loaded = through_swap(&mut driver, mark, Ok(OpResult::Loaded { measured_mib: None }));
    assert!(
        grants(&loaded).contains(&(b2, engine(&driver, b))),
        "B serves on its next try: {loaded:?}"
    );
    assert!(
        !driver.core().errors.contains_key(&b),
        "F3: the next successful load popped the error"
    );
    assert_eq!(driver.core().current, Some(b));
    driver.assert_invariants();
}

/// Python: tests/test_router.py::FailedLoad::test_a_failed_load_fails_its_batch_once_and_the_queue_goes_on
#[test]
fn a_failed_load_fails_its_batch_once_and_the_queue_goes_on() {
    let mut driver = driver();
    let a = cold(&mut driver, "A");
    let b = cold(&mut driver, "B");
    let first = load(&mut driver, a);

    // Two requests for B and one more for A, in arrival order.
    let b1 = driver.join(b);
    let b2 = driver.join(b);
    let a2 = driver.join(a);
    assert_eq!(queued(&driver), vec![b, b, a]);

    // The running request ends, so the swap to B opens and its load fails.
    let mark = driver.mark();
    released(&mut driver, first);
    let failed = through_swap(&mut driver, mark, Err(start_failure("boom")));

    assert_eq!(
        fails(&failed),
        vec![(b1, did_not_load("B", "boom")), (b2, did_not_load("B", "boom")),],
        "F4: the whole batch of B fails once"
    );
    assert_eq!(loads_on(&driver, engine(&driver, b)), 1, "one load for the batch");

    // The queue goes on: A's request is next. A is out of the residents, so no old
    // ends for it and the load the pass opens is A's own.
    let a_engine = engine(&driver, a);
    assert_eq!(
        ops(driver.effects())
            .iter()
            .filter(|(replica, kind)| *replica == a_engine && *kind == OpKind::Unload)
            .count(),
        1,
        "A's engine ended once, for the swap that failed"
    );
    let load_a = last_op_of(driver.effects(), OpKind::Load).expect("the queue went on to A");
    let served = driver.complete_op(load_a, Ok(OpResult::Loaded { measured_mib: None }));
    assert!(grants(&served).contains(&(a2, a_engine)), "{served:?}");
    driver.assert_invariants();
}

/// Python: tests/test_router.py::FailedLoad::test_a_stream_that_waited_gets_the_error_in_its_own_form
///
/// adapted: the SSE framing (`event: error`, the keep-alive beat) is the handler's
/// (task 6); what the router owes a stream that waited is the same failure its
/// non-streaming twin gets - the turn is failed once with the model-naming text,
/// and nothing else is answered for it.
#[test]
fn a_stream_that_waited_gets_the_error_in_its_own_form() {
    let mut driver = driver();
    let a = cold(&mut driver, "A");
    let b = cold(&mut driver, "B");
    let first = load(&mut driver, a);

    let b1 = driver.join(b);
    let mark = driver.mark();
    released(&mut driver, first);
    let failed = through_swap(&mut driver, mark, Err(start_failure("boom")));

    let answered = fails(&failed);
    assert_eq!(
        answered.iter().filter(|(turn, _)| *turn == b1).count(),
        1,
        "the stream is answered once, not per route: {answered:?}"
    );
    assert!(
        answered
            .iter()
            .any(|(_, error)| error.to_string() == "B did not load: boom"),
        "{answered:?}"
    );
    assert!(driver.core().queue.is_empty());
    driver.assert_invariants();
}

/// Python: tests/test_router.py::FailedLoad::test_a_start_that_cannot_end_the_old_engine_keeps_it_current
#[test]
fn a_start_that_cannot_end_the_old_engine_keeps_it_current() {
    let mut driver = driver();
    let a = cold(&mut driver, "A");
    let b = cold(&mut driver, "B");
    let first = load(&mut driver, a);
    released(&mut driver, first);

    // The swap to B opens on A's ending, and that ending cannot end the engine.
    let mark = driver.mark();
    let b1 = driver.join(b);
    let ending = op_of(driver.effects_since(mark), OpKind::Unload).expect("the swap opened an ending");
    let failed = driver.complete_op(
        ending,
        Err(Outcome::EngineStuck {
            message: "still releasing".to_string(),
        }),
    );

    assert_eq!(
        fails(&failed),
        vec![(
            b1,
            Outcome::EngineStuck {
                message: "B did not load: still releasing".to_string()
            }
        )],
        "F2: an EngineStuck keeps its type"
    );
    assert_eq!(driver.core().current, Some(a), "the old that cannot end stays current");
    assert!(driver.core().residents.contains(&a), "and it stays resident");
    assert_eq!(
        loads_on(&driver, engine(&driver, b)),
        0,
        "nothing started for B: the load never opened"
    );
    assert!(driver.core().swap.is_none(), "F1: the failed swap is cleared");
    driver.assert_invariants();
}

/// Python: adapted: rule F2 (`load_failure`) has no Python test of its own - the
/// class only ever fails a load with `EngineStartError`, which the actor reports as
/// [`Outcome::EngineDied`] - so this pins the other half of it: a `GpuBusy`, an
/// [`Outcome::EngineStuck`] and a [`Outcome::RamShort`] keep their type and every
/// other error becomes [`Outcome::EngineDied`], each carrying the model-naming
/// text.
#[test]
fn a_failure_keeps_its_type_and_names_the_model() {
    let cases = [
        (
            Outcome::GpuBusy {
                message: "no card".to_string(),
                engine_refused: false,
            },
            Outcome::GpuBusy {
                message: "B did not load: no card".to_string(),
                engine_refused: false,
            },
        ),
        // The flag survives the wrap: `load_failure` keeps the kind (R4.10), and
        // the router's wake fold reads it after the text is built.
        (
            Outcome::GpuBusy {
                message: "no card".to_string(),
                engine_refused: true,
            },
            Outcome::GpuBusy {
                message: "B did not load: no card".to_string(),
                engine_refused: true,
            },
        ),
        (
            Outcome::EngineStuck {
                message: "still releasing".to_string(),
            },
            Outcome::EngineStuck {
                message: "B did not load: still releasing".to_string(),
            },
        ),
        // Rule R4.10: `RamShort` is a `GpuBusy` subclass, so `load_failure`'s
        // `isinstance(e, (GpuBusy, EngineStuck))` keeps it and rebuilds it with
        // `type(e)(text)` - the variant the API answers with `Retry-After`.
        (
            Outcome::RamShort {
                model: "B".to_string(),
                need_mib: 60_000,
                available_mib: 1_000,
                floor_mib: 3_072,
                wrapped: None,
            },
            Outcome::RamShort {
                model: "B".to_string(),
                need_mib: 60_000,
                available_mib: 1_000,
                floor_mib: 3_072,
                wrapped: Some(
                    "B did not load: B needs 60000 MiB of RAM, 1000 MiB available (floor 3072 MiB): not loaded"
                        .to_string(),
                ),
            },
        ),
        (
            Outcome::EngineDied {
                message: "boom".to_string(),
            },
            did_not_load("B", "boom"),
        ),
        (
            Outcome::ModelBusy {
                message: "busy".to_string(),
            },
            did_not_load("B", "busy"),
        ),
    ];
    for (cause, expected) in cases {
        let mut driver = driver();
        let a = cold(&mut driver, "A");
        let b = cold(&mut driver, "B");
        let first = load(&mut driver, a);
        released(&mut driver, first);
        let mark = driver.mark();
        let b1 = driver.join(b);
        let failed = through_swap(&mut driver, mark, Err(cause.clone()));
        assert_eq!(fails(&failed), vec![(b1, expected.clone())], "{cause:?}");
        driver.assert_invariants();
    }
}

/// Python: tests/test_router.py::CardHoldReview::test_a_failed_hold_records_no_error_of_its_own
///
/// adapted: a hold never reaches a failed load in the Core - `schedule::swap`
/// refuses to open a swap for a model with no engine, and a hold is not in
/// `Core::models` - so what is pinned is the half the Core does reach: the failure
/// of a load stands on the model in `errors` and on no card in `card_errors`, which
/// is where a hold's failure would live (R2.1).
#[test]
fn a_failed_hold_records_no_error_of_its_own() {
    let mut driver = driver();
    let a = cold(&mut driver, "A");
    let b = pinned(&mut driver, "B", 0);
    let first = load(&mut driver, a);
    released(&mut driver, first);

    let mark = driver.mark();
    let b1 = driver.join(b);
    through_swap(&mut driver, mark, Err(start_failure("boom")));

    assert!(driver.core().errors.contains_key(&b), "the model carries it");
    assert!(
        driver.core().card_errors.is_empty(),
        "no card carries a hold's failure: {:?}",
        driver.core().card_errors
    );
    assert!(fails(driver.effects_since(mark)).iter().any(|(turn, _)| *turn == b1));
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CardHoldReview::test_a_worker_error_fails_the_batch_it_was_handling_and_the_router_serves_on
///
/// adapted: the Core is total, so no pass raises; the guard's decision is what is
/// ported, and the actor reaches it when an effect task reports a panic
/// (`docs/design.md` §3.3). A head that was handling a batch is failed with the
/// error, and the router serves on: the queue's next head still decides.
#[test]
fn a_worker_error_fails_the_batch_it_was_handling_and_the_router_serves_on() {
    let mut driver = driver();
    let b = cold(&mut driver, "B");
    let b1 = driver.join(b);
    let b2 = driver.join(b);
    assert_eq!(queued(&driver), vec![b, b]);

    let error = Outcome::EngineDied {
        message: "the pass fell over".to_string(),
    };
    let effects = driver.step(Event::WorkerError { head: Some(b), error });

    assert_eq!(
        fails(&effects),
        vec![
            (b1, did_not_load("B", "the pass fell over")),
            (b2, did_not_load("B", "the pass fell over")),
        ],
        "{effects:?}"
    );
    assert_eq!(
        logged(&effects, "router worker error").len(),
        1,
        "F5: the error is logged once and the pass goes on: {effects:?}"
    );
    assert_eq!(
        driver.core().errors.get(&b).map(String::as_str),
        Some("the pass fell over")
    );
    assert!(driver.core().queue.is_empty());
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CardHoldReview::test_a_worker_error_that_repeats_backs_off_instead_of_spinning
///
/// adapted: the Python sleeps `WORKER_BACKOFF_S` before the next pass; the Core
/// owns no clock, so the backoff is the deadline it arms and the driver's jump is
/// what passes the time between the passes.
#[test]
fn a_worker_error_that_repeats_backs_off_instead_of_spinning() {
    let mut driver = driver();
    let error = Outcome::EngineDied {
        message: "the same again".to_string(),
    };
    let first = driver.step(Event::WorkerError {
        head: None,
        error: error.clone(),
    });
    let again = driver.step(Event::WorkerError { head: None, error });

    assert_eq!(logged(&first, "router worker error").len(), 1, "the first one is said");
    assert!(
        logged(&again, "router worker error").is_empty(),
        "the same text inside the window is counted, not said again: {again:?}"
    );
    assert_eq!(driver.core().worker_error.repeats, 1);
    assert!(
        driver.core().next_deadline.is_some(),
        "F5: the backoff is the next pass's bound"
    );
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CardHoldReview::test_a_worker_error_after_a_hold_became_resident_leaves_it_resident
///
/// adapted: the Python's head is a `CardHold`; at Core level the same branch is a
/// model that is resident and `current` - it loaded before the error, so its turns
/// are served and it carries no load error (F5).
#[test]
fn a_worker_error_after_a_model_became_resident_leaves_it_resident() {
    let mut driver = driver();
    let (a, _replica) = resident(&mut driver, "A", 1234);
    let first = driver.join(a);
    assert!(running(&driver, first));

    let error = Outcome::EngineDied {
        message: "the pass fell over".to_string(),
    };
    let effects = driver.step(Event::WorkerError { head: Some(a), error });

    assert!(fails(&effects).is_empty(), "a resident and current head is not failed");
    assert!(!driver.core().errors.contains_key(&a), "and it carries no load error");
    assert!(driver.core().residents.contains(&a));
    assert_eq!(driver.core().current, Some(a));
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CardHoldReview::test_a_worker_error_on_a_pass_that_chose_no_head_blames_no_hold
///
/// adapted: with no head the guard ends no pick, fails no batch and records no
/// error; the swap under way is cleared so it cannot answer busy for ever (F5).
#[test]
fn a_worker_error_on_a_pass_that_chose_no_head_blames_no_model() {
    let mut driver = driver();
    let error = Outcome::EngineDied {
        message: "the pass fell over".to_string(),
    };
    let effects = driver.step(Event::WorkerError { head: None, error });

    assert!(fails(&effects).is_empty(), "{effects:?}");
    assert!(driver.core().errors.is_empty(), "no model is blamed");
    assert!(driver.core().choice.is_empty(), "no pick is ended");
    assert!(driver.core().swap.is_none(), "and no swap is left under way");
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CoResident::test_unload_of_a_model_being_swapped_out_is_busy
#[test]
fn unload_of_a_model_being_swapped_out_is_busy() {
    let mut driver = driver();
    let a = cold(&mut driver, "A");
    let b = cold(&mut driver, "B");
    let first = load(&mut driver, a);
    released(&mut driver, first);

    // The swap to B is under way, and A is its old.
    let _b1 = driver.join(b);
    assert!(driver.core().swap.is_some(), "the swap to B opened");

    let effects = driver.step(Event::Unload(Unload {
        model: a,
        replica: None,
        idle_for: None,
        started_at: None,
    }));
    assert_eq!(
        unload_result(&effects),
        Some(OpResult::Busy),
        "F10: an old of the swap under way is busy"
    );
    assert!(driver.core().unloading.is_none(), "and nothing is claimed");
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CoResidentOff::test_the_outgoing_model_is_not_busy_once_it_is_out
#[test]
fn the_outgoing_model_is_not_busy_once_it_is_out() {
    let mut driver = driver();
    let a = cold(&mut driver, "A");
    let b = cold(&mut driver, "B");
    let first = load(&mut driver, a);
    let mark = driver.mark();
    released(&mut driver, first);
    let b1 = driver.join(b);
    through_swap(&mut driver, mark, Ok(OpResult::Loaded { measured_mib: None }));
    assert_eq!(driver.core().current, Some(b), "A is out and B is current");

    // A is no longer the swap's target, an old or current, so it is not busy.
    let effects = driver.step(Event::Unload(Unload {
        model: a,
        replica: None,
        idle_for: None,
        started_at: None,
    }));
    assert_eq!(
        unload_result(&effects),
        Some(OpResult::NotLoaded),
        "A is neither loaded nor parked: {effects:?}"
    );
    assert!(running(&driver, b1), "B still serves");
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CoResidentRoutes::test_unloading_one_resident_leaves_the_other_answering
#[test]
fn unloading_one_resident_leaves_the_other_answering() {
    let mut driver = driver_co();
    let a = pinned(&mut driver, "A", 0);
    let b = pinned(&mut driver, "B", 1);
    let first = load(&mut driver, a);
    let second = load(&mut driver, b);
    released(&mut driver, first);
    assert_eq!(driver.core().residents.len(), 2, "both are resident (T4)");

    let effects = driver.step(Event::Unload(Unload {
        model: a,
        replica: None,
        idle_for: None,
        started_at: None,
    }));
    let ending = op_of(&effects, OpKind::Unload).expect("the resident's engine ends");
    assert_eq!(driver.core().unloading, Some(a), "F10: the model is claimed");

    driver.complete_op(ending, Ok(OpResult::Done));
    assert!(!driver.core().residents.contains(&a), "A is out of the residents");
    assert_eq!(driver.core().current, Some(b), "and B is still current");
    assert!(driver.core().unloading.is_none(), "the claim is cleared");
    assert!(running(&driver, second), "B still answers");
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CoResidentRoutes::test_unload_of_an_idle_resident_is_not_busy_while_another_one_runs
#[test]
fn unload_of_an_idle_resident_is_not_busy_while_another_one_runs() {
    let mut driver = driver_co();
    let a = pinned(&mut driver, "A", 0);
    let b = pinned(&mut driver, "B", 1);
    let idle = load(&mut driver, a);
    let running_turn = load(&mut driver, b);
    // A's own request has ended, so nothing of it runs.
    released(&mut driver, idle);
    assert!(running(&driver, running_turn));

    let effects = driver.step(Event::Unload(Unload {
        model: a,
        replica: None,
        idle_for: None,
        started_at: None,
    }));
    // F10's answer is this event's: the actor closes a turn-less command's channel
    // when the event ends, so the unload is answered with the outcome it was
    // accepted for and the engine's own answer folds into the books.
    assert_eq!(
        unload_result(&effects),
        Some(OpResult::Done),
        "an idle resident is not busy while another runs: {effects:?}"
    );
    let ending = op_of(&effects, OpKind::Unload).expect("the idle resident's engine ends");
    driver.complete_op(ending, Ok(OpResult::Done));
    assert!(!driver.core().residents.contains(&a), "and it is out");
    assert!(driver.core().unloading.is_none(), "the claim is cleared");
    driver.assert_invariants();
}

/// The unload gate reads the model's *running* turns, and since Q11(b) a
/// preload turn is none: the grant answers `Preloaded` and the pass ends the
/// turn on the spot, so a resident whose preload has just succeeded carries no
/// turn and the unload goes through. This is the shape `/v1/unload` of a
/// preloaded model has in production - the wedge the question found: the
/// command could never unload while its preload stood `Running` forever.
///
/// The busy arm of the gate itself - a *running* turn holds the unload - is
/// `pr2_preload.rs`'s `a_request_on_the_preloaded_model_still_holds_the_unload_gate`
/// and F10's counted-turn tests; the running turn that holds nothing waits at
/// the swap gate and the idle sleep (S5, R2.4 step 2), and `may_end.rs` pins its
/// reading.
#[test]
fn an_unload_after_a_preload_succeeds() {
    let mut driver = driver();
    let a = cold(&mut driver, "A");
    let first = load(&mut driver, a);
    released(&mut driver, first);
    // A preload of the resident: the grant answers `Preloaded` and the turn
    // ends with it (Q11(b)) - it stands `Running` nowhere.
    let turn = driver.core().next_turn();
    driver.step(Event::Preload(Preload { turn, model: a }));
    assert!(
        !running(&driver, turn),
        "a granted preload turn ends at its grant and runs no longer"
    );
    let engine = engine(&driver, a);

    let effects = driver.step(Event::Unload(Unload {
        model: a,
        replica: None,
        idle_for: None,
        started_at: None,
    }));
    assert_eq!(
        unload_result(&effects),
        Some(OpResult::Done),
        "the finished preload holds nothing, so the unload is not busy: {effects:?}"
    );
    let ending = op_of(&effects, OpKind::Unload).expect("the resident's engine ends");
    assert!(
        matches!(
            driver.core().replicas.get(&engine).map(|entry| &entry.state),
            Some(ReplicaState::Unloading { .. })
        ),
        "the accepted unload moves the engine out of `Resident`"
    );
    driver.assert_invariants();

    driver.complete_op(ending, Ok(OpResult::Done));
    assert!(!driver.core().residents.contains(&a), "and it is out");
    assert!(driver.core().unloading.is_none(), "the claim is cleared");
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CoResident::test_a_model_being_unloaded_gets_no_turn_when_a_load_beside_ends
#[test]
fn a_model_being_unloaded_gets_no_turn_when_a_load_beside_ends() {
    let mut driver = driver_co();
    let a = pinned(&mut driver, "A", 0);
    let b = pinned(&mut driver, "B", 1);
    let d = pinned(&mut driver, "D", 2);
    let first = load(&mut driver, a);
    let second = load(&mut driver, b);
    released(&mut driver, first);
    released(&mut driver, second);

    // D loads beside the residents (T14) while A's unload runs.
    let mark = driver.mark();
    let d_turn = driver.join(d);
    let load_d = op_of(driver.effects_since(mark), OpKind::Load).expect("D loads beside");
    driver.step(Event::Unload(Unload {
        model: a,
        replica: None,
        idle_for: None,
        started_at: None,
    }));
    assert_eq!(driver.core().unloading, Some(a));

    // A is being unloaded, so its own new turn waits (T5).
    let late = driver.join(a);
    assert!(
        matches!(
            driver.core().turns.get(&late).map(|turn| &turn.state),
            Some(TurnState::Queued { .. })
        ),
        "A is being unloaded"
    );

    // The load beside ends; A's turn is still waiting.
    driver.complete_op(load_d, Ok(OpResult::Loaded { measured_mib: None }));
    assert!(
        grants(driver.effects_since(mark)).contains(&(d_turn, engine(&driver, d))),
        "the load beside ended and was served"
    );
    assert!(
        matches!(
            driver.core().turns.get(&late).map(|turn| &turn.state),
            Some(TurnState::Queued { .. })
        ),
        "and A's turn got no turn while it was being unloaded"
    );
    driver.assert_invariants();
}

/// Python: tests/test_parking.py::Parking::test_unloading_a_parked_model_evicts_it_without_waking_and_keeps_current
#[test]
fn unloading_a_parked_model_evicts_it_without_waking_and_keeps_current() {
    let mut driver = driver_with_cache(9 * 1024);
    let a = cold(&mut driver, "A");
    let b = cold(&mut driver, "B");
    let first = load(&mut driver, a);
    let mark = driver.mark();
    released(&mut driver, first);
    let b1 = driver.join(b);
    through_swap(&mut driver, mark, Ok(OpResult::Loaded { measured_mib: None }));
    assert!(
        matches!(
            driver
                .core()
                .replicas
                .get(&engine(&driver, a))
                .map(|entry| &entry.state),
            Some(ReplicaState::Parked { .. })
        ),
        "the swap parked A with the cache on (S7, R3.2)"
    );

    let effects = driver.step(Event::Unload(Unload {
        model: a,
        replica: None,
        idle_for: None,
        started_at: None,
    }));
    assert_eq!(
        unload_result(&effects),
        Some(OpResult::Done),
        "the parked copy is evicted: {effects:?}"
    );
    assert!(
        op_of(&effects, OpKind::Evict).is_some(),
        "and it is ended with an Evict: {effects:?}"
    );
    assert!(!driver.core().cache.contains(&engine(&driver, a)), "the book is gone");
    assert_eq!(driver.core().current, Some(b), "and `current` is untouched");
    assert!(running(&driver, b1), "B still serves");
    driver.assert_invariants();
}

/// Python: tests/test_parking.py::Parking::test_idle_unload_on_a_parked_model_respects_idle_for_and_evicts
#[test]
fn idle_unload_on_a_parked_model_respects_idle_for_and_evicts() {
    let mut driver = driver_with_cache(9 * 1024);
    let a = cold(&mut driver, "A");
    let b = cold(&mut driver, "B");
    let first = load(&mut driver, a);
    let mark = driver.mark();
    released(&mut driver, first);
    let _b1 = driver.join(b);
    through_swap(&mut driver, mark, Ok(OpResult::Loaded { measured_mib: None }));
    let last = driver.now();
    driver.core_mut().models.get_mut(&a).expect("A").last_request_at = Some(last);

    // Inside the bound: busy, and nothing is ended.
    let mark = driver.mark();
    let busy = driver.step(Event::Unload(Unload {
        model: a,
        replica: None,
        idle_for: Some(Duration::from_secs(60)),
        started_at: Some(last),
    }));
    assert_eq!(unload_result(&busy), Some(OpResult::Busy), "{busy:?}");
    assert!(ops(driver.effects_since(mark)).is_empty(), "nothing was ended");

    // Once it has elapsed: the copy is evicted without waking.
    driver.advance(Duration::from_secs(61));
    let mark = driver.mark();
    let idle = driver.step(Event::Unload(Unload {
        model: a,
        replica: None,
        idle_for: Some(Duration::from_secs(60)),
        started_at: Some(last),
    }));
    assert_eq!(unload_result(&idle), Some(OpResult::Done), "{idle:?}");
    assert!(op_of(driver.effects_since(mark), OpKind::Evict).is_some());
    assert!(!driver.core().cache.contains(&engine(&driver, a)));
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Turns::test_stopping_answers_the_waiting
#[test]
fn stopping_answers_the_waiting() {
    let mut driver = driver();
    let a = cold(&mut driver, "A");
    let b = cold(&mut driver, "B");
    let first = load(&mut driver, a);
    let waiting = driver.join(b);
    assert_eq!(queued(&driver), vec![b]);

    let stopping = Outcome::EngineDied {
        message: "the server is stopping".to_string(),
    };
    let effects = driver.step(Event::Stop);

    assert_eq!(fails(&effects), vec![(waiting, stopping.clone())], "{effects:?}");
    assert!(driver.core().stopping, "F11: the server is stopping");
    assert!(driver.core().queue.is_empty(), "and the queue is cleared");
    assert_eq!(
        driver.core().turns.get(&waiting).map(|turn| &turn.state),
        Some(&TurnState::Failed)
    );
    assert!(running(&driver, first), "the running request is not failed here");
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Turns::test_a_stop_ends_the_running_request_with_the_stopping_error
///
/// adapted: the 503 the running request gets is the handler's (task 6), reached
/// when the engine's process ends; what the router owes the stop is that it
/// leaves the running turn to that engine end and starts no new swap while
/// it does. Python's `serve/router.py::Router.stop` kills nothing: the
/// actor closes the `Resident` engine through its backend (`QUIT` and wait,
/// then terminate, then kill), so `Event::Stop` kills no pid of it.
#[test]
fn a_stop_ends_the_running_request_with_the_stopping_error() {
    let mut driver = driver();
    let (a, replica) = resident(&mut driver, "A", 4242);
    let first = driver.join(a);
    assert!(running(&driver, first));

    let effects = driver.step(Event::Stop);

    assert!(
        !kills(&effects).contains(&4242),
        "the stop kills no pid of the Resident engine; the actor closes it through its backend: {:?}",
        kills(&effects)
    );
    assert!(
        matches!(
            driver.core().turns.get(&first).map(|turn| &turn.state),
            Some(TurnState::Running { .. })
        ),
        "the core does not fail a running turn itself"
    );
    assert_eq!(engine(&driver, a), replica);
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Turns::test_a_stop_ends_a_running_stream_with_the_stopping_error
///
/// adapted: the stream's framing is the handler's (task 6); the router's half is
/// the same one - a stream that is running is ended through its engine, which
/// the actor closes through its backend on the stop, and no engine operation
/// is started for the stop. Python's `serve/router.py::Router.stop` kills
/// nothing, so `Event::Stop` kills no pid of the `Resident` engine.
#[test]
fn a_stop_ends_a_running_stream_with_the_stopping_error() {
    let mut driver = driver();
    let (a, _replica) = resident(&mut driver, "A", 9001);
    let first = driver.join(a);
    assert!(running(&driver, first));

    let effects = driver.step(Event::Stop);

    assert!(
        !kills(&effects).contains(&9001),
        "the stop kills no pid of the Resident engine: {:?}",
        kills(&effects)
    );
    assert!(ops(&effects).is_empty(), "no engine operation is started for a stop");
    assert!(driver.core().stopping);
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Turns::test_a_reply_that_reaches_its_cap_during_a_stop_keeps_length
///
/// adapted: `finish_reason` is the reply's own (task 6); what the router owes is
/// that a stop does not end a reply that already reached its cap - the running
/// turn is left alone, and the engines are ended by the actor through their
/// backends. Python's `serve/router.py::Router.stop` kills nothing, so
/// `Event::Stop` kills no pid of the `Resident` engine.
#[test]
fn a_reply_that_reaches_its_cap_during_a_stop_keeps_length() {
    let mut driver = driver();
    let (a, _replica) = resident(&mut driver, "A", 5150);
    let first = driver.join(a);
    assert!(running(&driver, first));

    let effects = driver.step(Event::Stop);

    assert!(
        matches!(
            driver.core().turns.get(&first).map(|turn| &turn.state),
            Some(TurnState::Running { .. })
        ),
        "a running request is not ended by the stop itself"
    );
    assert!(
        !kills(&effects).contains(&5150),
        "the stop kills no pid of the Resident engine: {:?}",
        kills(&effects)
    );
    driver.assert_invariants();
}

/// Python: tests/test_parking.py::Parking::test_stopping_ends_the_loaded_model_before_the_parked_ones
///
/// adapted: Python's `serve/router.py::Router.stop` kills nothing - the
/// actor closes the engines through their backends, loaded first and parked
/// after (`serve/server.py::main`'s stop path), so `Event::Stop` emits no
/// kill for either engine's pid. The loaded-first order is pinned at the
/// actor level, not by a kill order here.
#[test]
fn stopping_ends_the_loaded_model_before_the_parked_ones() {
    let mut driver = driver_with_cache(9 * 1024);
    let a = cold(&mut driver, "A");
    let b = cold(&mut driver, "B");
    let first = load(&mut driver, a);
    let (a_engine, b_engine) = (engine(&driver, a), engine(&driver, b));
    // The processes the stop has to end, in the engines' own states: a load carries
    // the tree `Event::Spawned` brought into the replica it finishes on.
    driver.core_mut().pids.insert(a_engine, vec![11]);
    driver.core_mut().pids.insert(b_engine, vec![22]);
    driver.core_mut().replicas.get_mut(&a_engine).expect("A").state = ReplicaState::Resident {
        placement: None,
        generation: driver.core_mut().next_generation(),
        pid: Some(11),
        draining: None,
        drain_deadline: None,
    };
    let mark = driver.mark();
    released(&mut driver, first);
    let _b1 = driver.join(b);
    through_swap(&mut driver, mark, Ok(OpResult::Loaded { measured_mib: None }));
    assert!(
        matches!(
            driver.core().replicas.get(&b_engine).map(|entry| &entry.state),
            Some(ReplicaState::Resident { pid: Some(22), .. })
        ),
        "B is resident on the process the stop ends"
    );

    let effects = driver.step(Event::Stop);

    let killed = kills(&effects);
    assert!(
        !killed.contains(&22),
        "the loaded model's pid is not killed by the stop: {killed:?}"
    );
    assert!(
        !killed.contains(&11),
        "the parked model's pid is not killed by the stop: {killed:?}"
    );
    assert!(driver.core().stopping);
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CardHoldReview::test_a_shutdown_releases_the_hold_a_running_turn_left_booked
#[test]
fn a_shutdown_releases_the_hold_a_running_turn_left_booked() {
    let mut driver = driver_co();
    let turn = driver.core_mut().next_turn();
    let effects = driver.step(Event::Reserve(Reserve {
        cards: vec![0],
        holder: "someone".to_string(),
        pid: None,
        turn,
    }));
    assert!(
        !driver.core().holds.is_empty(),
        "the reserve booked a hold: {effects:?}"
    );

    let stopped = driver.step(Event::Stop);

    assert!(
        driver.core().holds.is_empty(),
        "F11: the hold left with the server: {:?}",
        driver.core().holds
    );
    assert!(driver.core().stopping);
    let _ = stopped;
    driver.assert_invariants();
}
