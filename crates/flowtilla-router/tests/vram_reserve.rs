//! Task A10 (phase-1 closing): the per-model VRAM reserve from `POST /v1/vram`
//! reaches an engine. The core keeps the figure in `Core::vram_reserve` (the
//! `Event::VramReserve` of `schedule::on_vram_reserve`), and every start,
//! restart and wake that says the reserve line now carries
//! `Effect::ApplyVramReserve` with it too, which the actor runs by calling
//! `Backend::vram` on that replica's backend once the engine is up.
//!
//! Python: `Router.vram` (`serve/router.py` L916-927: `active.vram(reserve_mib)`
//! for the shown model's engine at once, the figure kept for every other
//! service), `Service._apply_vram` (`serve/service.py` L557-615: applied at
//! once when the engine is loaded, kept when it is not loaded or asleep,
//! L581-586), the re-apply after a restart (L523-527) and after a wake
//! (L806-810) - both of which log a failure and go on. The row that pins the
//! later-start half is `Swap::test_a_reserve_applies_to_the_models_loaded_later`
//! (`serve/tests/test_router.py`).
//!
//! The tests: (a) the reserve event gives every replica of the shown model the
//! effect; (b) a later start, restart and wake of a replica carries it; (c) at
//! actor level the fake backend records the figure; (d) a wake from sleep -
//! the control's or the queue head's - carries it too (`serve/service.py`
//! L806-810 re-applies it after every successful wake); (e) a failed load
//! leaves the reserve off the engine: the actor's pending figure is dropped
//! where the replica left for a state a load cannot open on.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::fake_api::{FaultInjector, FaultOp, Gate};
use flowtilla_engine::outcome::EngineError;

use flowtilla_router::actor::{Hooks, ReplicaBackend, Router};
use flowtilla_router::core::state::{Config, Core, Model};
use flowtilla_router::core::types::{
    Card, Effect, Event, ModelId, OpId, OpKind, OpResult, ReplicaId, ReplicaState, Reply, SleepControl, TurnState,
    VramStatus,
};
use flowtilla_router::driver::Driver;
use flowtilla_router::sleep::{idle_check, IdleBounds};

mod common;

use common::{cards, cold_replica, drive, driver_co, engine_state, registered_model, resident, settle, started_op_of};

/// The reserve the tests post (`--vram-reserve-mib`-sized figures).
const RESERVE: u64 = 2048;

/// The RAM a parked fixture copy claims (`Parking`'s figure).
const HELD: u64 = 3000;

// ------------------------------------------------------------ the fixtures ----

/// A driver with the model cache on and co-resident off (the `Parking`
/// fixture's router): a swapped-away model parks instead of ending, and its
/// wake is the load of a parked replica.
fn driver_cache() -> Driver {
    Driver::new(Config {
        cache_mib: 10_000,
        ..Config::default()
    })
}

/// A registered model with one cold engine alone on `card`.
fn cold(driver: &mut Driver, name: &str, card: Card) -> ModelId {
    let model = driver.core().next_model();
    let replica = cold_replica(driver.core_mut(), model, cards(&[card]));
    registered_model(driver.core_mut(), name, model, vec![replica], Vec::new());
    model
}

/// The model's first engine.
fn engine(driver: &Driver, model: ModelId) -> ReplicaId {
    driver.core().models[&model].replicas[0]
}

/// A chat request end to end over a swap with no old: the join, the load it
/// opens, and the load's answer.
fn chat(driver: &mut Driver, model: ModelId) {
    driver.join(model);
    let load = pending_op(driver, OpKind::Load).expect("the join opened a load");
    driver.complete_op(load, Ok(OpResult::Loaded { measured_mib: None }));
}

/// A chat request that settles every op the swap opened, in order: a swap with
/// an old runs the old's ending first and the target's load on its answer (S1
/// steps 5-7), so the wake's effects only come out once the old has settled.
/// The granted turn is released at the end, so the next chat finds no running
/// turn standing on the old (the `Rig`'s `release`). Returns every effect the
/// settles produced.
fn chat_settled(driver: &mut Driver, model: ModelId) -> Vec<Effect> {
    let turn = driver.join(model);
    let mut effects = Vec::new();
    for _ in 0..12 {
        let Some(op) = pending_op(driver, OpKind::Park).or_else(|| pending_op(driver, OpKind::Load)) else {
            break;
        };
        let result = if driver
            .core()
            .ops
            .get(&op)
            .is_some_and(|record| record.kind == OpKind::Park)
        {
            Ok(OpResult::Parked { held_mib: HELD })
        } else {
            Ok(OpResult::Loaded { measured_mib: None })
        };
        effects.extend(driver.complete_op(op, result));
    }
    common::end_turn(driver, turn);
    effects
}

/// The first op of `kind` the core is still waiting on: the op table's own
/// read, oldest first (ops carry never-reused ids).
fn pending_op(driver: &Driver, kind: OpKind) -> Option<OpId> {
    driver
        .core()
        .ops
        .iter()
        .find(|(_, record)| record.kind == kind)
        .map(|(op, _)| *op)
}

/// The log lines among `effects` that mention the VRAM reserve.
fn reserve_lines(effects: &[Effect]) -> Vec<String> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::Log { line } if line.contains("VRAM reserve") => Some(line.clone()),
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

/// The index of the first effect equal to `want`.
fn position_of(effects: &[Effect], want: &Effect) -> Option<usize> {
    effects.iter().position(|effect| effect == want)
}

/// The index of the first `StartOp { kind: Load, .. }` on `replica`.
fn position_of_load(effects: &[Effect], replica: ReplicaId) -> Option<usize> {
    effects.iter().position(|effect| {
        matches!(
            effect,
            Effect::StartOp {
                replica: at,
                kind: OpKind::Load,
                ..
            } if *at == replica
        )
    })
}

/// The index of the first `StartOp { kind: WakeFromSleep, .. }` on `replica`.
fn position_of_wake(effects: &[Effect], replica: ReplicaId) -> Option<usize> {
    effects.iter().position(|effect| {
        matches!(
            effect,
            Effect::StartOp {
                replica: at,
                kind: OpKind::WakeFromSleep,
                ..
            } if *at == replica
        )
    })
}

// ------------------------------------------------------------------- (a) ----

/// Python: tests/test_router.py::Swap::test_a_reserve_applies_to_the_models_loaded_later
/// (the `active.vram(reserve_mib)` half): `POST /v1/vram` gives the shown
/// model's engine the figure at once - here, every replica of the shown model,
/// a pool's replicas included (`serve/router.py` L924-926 applies it to each
/// replica of a pool) - as `Effect::ApplyVramReserve`, with the log line the
/// engine start says beside it.
#[test]
fn the_reserve_event_reaches_every_replica_of_the_shown_model() {
    let mut driver = driver_co();
    // A pool of two engines, both resident: the shown model (`current`).
    let model = driver.core().next_model();
    let first = cold_replica(driver.core_mut(), model, cards(&[0]));
    let second = cold_replica(driver.core_mut(), model, cards(&[1]));
    for (replica, pid) in [(first, 101), (second, 102)] {
        let generation = driver.core().next_generation();
        engine_state(
            &mut driver,
            replica,
            ReplicaState::Resident {
                placement: None,
                generation,
                pid: Some(pid),
                draining: None,
                drain_deadline: None,
            },
        );
    }
    let mut entry = Model::new("A".to_string(), vec![first, second], Vec::new());
    entry.pool = true;
    driver.core_mut().models.insert(model, entry);
    driver.core_mut().residents.push(model);
    driver.core_mut().current = Some(model);

    let effects = driver.step(Event::VramReserve {
        reserve_mib: Some(RESERVE),
        skip: Vec::new(),
    });

    for replica in [first, second] {
        let want = Effect::ApplyVramReserve {
            replica,
            reserve_mib: Some(RESERVE),
        };
        assert!(
            effects.contains(&want),
            "the shown model's replica {replica:?} gets the reserve as an effect: {effects:?}"
        );
    }
    assert_eq!(
        reserve_lines(&effects).len(),
        2,
        "the log line goes with each replica's effect: {effects:?}"
    );
    assert_eq!(
        driver.core().vram_reserve.get(&first),
        Some(&RESERVE),
        "the figure is kept on every replica"
    );
    driver.assert_invariants();
}

// ------------------------------------------------------------------- (b) ----

/// Python: tests/test_router.py::Swap::test_a_reserve_applies_to_the_models_loaded_later
/// (the later-start half): the reserve belongs to the machine, so a model
/// loaded after the `POST` carries it on its start - `Effect::ApplyVramReserve`
/// after the `StartOp` it goes with (`serve/service.py` L523-527 re-applies it
/// with every start).
#[test]
fn a_later_start_of_a_replica_carries_the_reserve() {
    let mut driver = driver_co();
    let a = cold(&mut driver, "A", 0);
    let b = cold(&mut driver, "B", 1);
    chat(&mut driver, a);
    driver.step(Event::VramReserve {
        reserve_mib: Some(RESERVE),
        skip: Vec::new(),
    });

    let mark = driver.mark();
    chat(&mut driver, b);
    let started = driver.effects_since(mark);
    let replica = engine(&driver, b);
    let want = Effect::ApplyVramReserve {
        replica,
        reserve_mib: Some(RESERVE),
    };
    let at = position_of(started, &want).unwrap_or_else(|| panic!("B's start carries the reserve: {started:?}"));
    let op = position_of_load(started, replica).expect("B's engine started");
    assert!(
        op < at,
        "the reserve effect comes after the start it goes with: {started:?}"
    );
    assert!(
        reserve_lines(started)
            .iter()
            .any(|line| line == &format!("applying the {RESERVE} MiB VRAM reserve of B")),
        "the line every start says: {started:?}"
    );
    driver.assert_invariants();
}

/// Python: `serve/service.py` L523-527's re-apply on a restart, reached from
/// `Service._ensure_loaded` after `engine.restart` returned: a start that exited
/// before its READY line is retried, and the retry carries the reserve again
/// (`RESTART_TRIES`, task 12d's restart path).
#[test]
fn a_restart_carries_the_reserve_again() {
    let mut driver = driver_co();
    let a = cold(&mut driver, "A", 0);
    let replica = engine(&driver, a);
    // The machine's figure, kept before the first start (the `POST /v1/vram`
    // route is the server's; the figure in the books is what a start reads).
    driver.step(Event::VramReserve {
        reserve_mib: Some(RESERVE),
        skip: Vec::new(),
    });

    driver.join(a);
    let op = pending_op(&driver, OpKind::Load).expect("the join opened a load");
    // The spawn is reported under the generation the load opened under - the one
    // the actor's `StartOp` runs the start with - so `registry::on_spawned` books
    // the pid into the `Loading` state (rule R1.2), the evidence the restart
    // retries on (B6).
    let generation = match driver.core().replicas.get(&replica).map(|entry| &entry.state) {
        Some(ReplicaState::Loading { generation, .. }) => *generation,
        other => panic!("the join did not open a load: {other:?}"),
    };
    driver.step(Event::Spawned {
        replica,
        generation,
        pids: vec![77],
    });

    // A start that exited before READY is retried; the retry is a start, and a
    // start carries the reserve the replica keeps.
    let retry = driver.complete_op(op, Err(common::exited_before_ready()));
    let want = Effect::ApplyVramReserve {
        replica,
        reserve_mib: Some(RESERVE),
    };
    let at = position_of(&retry, &want).unwrap_or_else(|| panic!("the restart carries the reserve: {retry:?}"));
    assert!(
        reserve_lines(&retry)
            .iter()
            .any(|line| line == &format!("re-applying the {RESERVE} MiB VRAM reserve of A")),
        "the restart says it re-applies: {retry:?}"
    );
    assert!(
        position_of_load(&retry, replica).is_some_and(|start| start < at),
        "the reserve effect comes after the restart's start: {retry:?}"
    );
    driver.assert_invariants();
}

/// Python: `serve/service.py` L806-810's re-apply after a wake ("a POST
/// /v1/vram that came while it slept"): the wake of a parked replica - the load
/// the swap opens on it, S1 step 3's `load_kind = "wake"` - carries the reserve
/// too, after the start it goes with.
#[test]
fn a_wake_of_a_parked_replica_carries_the_reserve() {
    let mut driver = driver_cache();
    let a = cold(&mut driver, "A", 0);
    let b = cold(&mut driver, "B", 1);
    chat_settled(&mut driver, a);
    chat_settled(&mut driver, b);
    let replica = engine(&driver, a);
    assert!(
        matches!(
            driver.core().replicas.get(&replica).map(|entry| &entry.state),
            Some(ReplicaState::Parked { .. })
        ),
        "A is parked while B is the resident"
    );
    driver.step(Event::VramReserve {
        reserve_mib: Some(RESERVE),
        skip: Vec::new(),
    });

    // A's next request wakes it: the old (B) parks, and A's wake is a load.
    let effects = chat_settled(&mut driver, a);
    let want = Effect::ApplyVramReserve {
        replica,
        reserve_mib: Some(RESERVE),
    };
    let at = position_of(&effects, &want).unwrap_or_else(|| panic!("the wake carries the reserve: {effects:?}"));
    let wake = position_of_load(&effects, replica).expect("the wake is a load on A");
    assert!(
        wake < at,
        "the reserve effect comes after the wake's start: {effects:?}"
    );
    driver.assert_invariants();
}

/// Python: `serve/service.py` L806-810's re-apply after a wake - `Service._wake`
/// re-applies the reserve once the engine answered the wake (`if self.vram_reserve
/// and hasattr(engine, "vram"): engine.vram(self.vram_reserve)`, a failure logged
/// and gone over) - reached from the external sleep control: a model the control
/// slept and the control wakes again carries the reserve on its `WakeFromSleep`
/// start, after the start it goes with. The wake is not a load (the process was
/// only suspended), so this is the start the swap's parked wake does not cover.
#[test]
fn the_control_wake_of_a_sleeping_replica_carries_the_reserve() {
    let mut driver = Driver::new(Config::default());
    let (_model, replica) = resident(driver.core_mut(), "A", None);
    driver.step(Event::VramReserve {
        reserve_mib: Some(RESERVE),
        skip: Vec::new(),
    });

    // The control sleeps the model's engine, and the engine answers.
    let effects = driver.step(Event::SleepControl(SleepControl { wake: false }));
    let sleep_op = started_op_of(&effects, OpKind::Sleep).expect("the control sleeps it");
    driver.complete_op(sleep_op, Ok(OpResult::Done));
    assert!(
        matches!(
            driver.core().replicas.get(&replica).map(|entry| &entry.state),
            Some(ReplicaState::Asleep { external: true, .. })
        ),
        "the engine is asleep under the control"
    );

    // The control's wake: the transition starts, and the wake carries the
    // reserve the replica keeps - after the start it goes with, and the line
    // the wake says is the re-apply's (the engine had the reserve before).
    let effects = driver.step(Event::SleepControl(SleepControl { wake: true }));
    let want = Effect::ApplyVramReserve {
        replica,
        reserve_mib: Some(RESERVE),
    };
    let at = position_of(&effects, &want).unwrap_or_else(|| panic!("the wake carries the reserve: {effects:?}"));
    let wake = position_of_wake(&effects, replica).expect("the wake starts");
    assert!(
        wake < at,
        "the reserve effect comes after the wake's start: {effects:?}"
    );
    assert!(
        reserve_lines(&effects)
            .iter()
            .any(|line| line == &format!("re-applying the {RESERVE} MiB VRAM reserve of A")),
        "the wake says it re-applies: {effects:?}"
    );
    driver.assert_invariants();
}

/// The same re-apply on the other wake start: the idle-slept model the queue's
/// head waits for is woken on the worker's beat (`sleep.rs`
/// `wake_for_the_queue_head`), and that `WakeFromSleep` start carries the
/// reserve too - Python re-applies it after every successful wake, whichever
/// start the wake was (`serve/service.py` L806-810).
#[test]
fn the_queue_heads_wake_of_an_idle_slept_replica_carries_the_reserve() {
    let mut driver = Driver::new(Config::default());
    let model = driver.core().next_model();
    let replica = cold_replica(driver.core_mut(), model, cards(&[0]));
    registered_model(driver.core_mut(), "A", model, vec![replica], Vec::new());
    driver.step(Event::VramReserve {
        reserve_mib: Some(RESERVE),
        skip: Vec::new(),
    });

    // A chat request end to end: the load, the grant, the turn's end - the
    // model is resident, and the grant stamped the idle measurement on.
    let turn = driver.join(model);
    let load = pending_op(&driver, OpKind::Load).expect("the join opened a load");
    driver.complete_op(load, Ok(OpResult::Loaded { measured_mib: None }));
    common::end_turn(&mut driver, turn);

    // Idle past the bound: the idle check sleeps it, and the engine answers.
    driver.advance(Duration::from_secs(3600));
    let now = driver.now();
    let effects = idle_check(
        driver.core_mut(),
        &IdleBounds::sleep_after(Duration::from_secs(3600)),
        now,
    );
    let sleep_op = started_op_of(&effects, OpKind::Sleep).expect("the idle check sleeps it");
    driver.complete_op(sleep_op, Ok(OpResult::Done));
    assert!(
        matches!(
            driver.core().replicas.get(&replica).map(|entry| &entry.state),
            Some(ReplicaState::Asleep { external: false, .. })
        ),
        "the engine idle-slept"
    );

    // The next request wakes it on the worker's beat, and the wake carries the
    // reserve - after the start it goes with.
    let _turn = driver.join(model);
    let effects = driver.advance_to_next_deadline();
    let want = Effect::ApplyVramReserve {
        replica,
        reserve_mib: Some(RESERVE),
    };
    let at = position_of(&effects, &want).unwrap_or_else(|| panic!("the wake carries the reserve: {effects:?}"));
    let wake = position_of_wake(&effects, replica).expect("the wake starts");
    assert!(
        wake < at,
        "the reserve effect comes after the wake's start: {effects:?}"
    );
    assert!(
        reserve_lines(&effects)
            .iter()
            .any(|line| line == &format!("re-applying the {RESERVE} MiB VRAM reserve of A")),
        "the wake says it re-applies: {effects:?}"
    );
    driver.assert_invariants();
}

// ------------------------------------------------------------------- (c) ----

/// Python: the mock call the row counts
/// (`Swap::test_a_reserve_applies_to_the_models_loaded_later`'s
/// `engine.vram.assert_called_once_with(reserve)`), at actor level: the reserve
/// the core keeps goes with the load's start to the actor, and the actor puts it
/// on the engine once the engine is up - `Backend::vram` on the replica's
/// backend, the fake recording the figure (task A10). The engine is up before
/// the call because Python applies the reserve once the engine is up
/// (`serve/service.py` L523-527 after `engine.restart` returned, L806-810 after
/// `engine.wake` succeeded); a reserve that arrived while the engine was not up
/// waits for the load that brings it up (L581-586: "applied when the model
/// loads").
#[tokio::test(start_paused = true)]
async fn the_actor_puts_the_reserve_on_the_engine_when_it_is_up() {
    let mut core = Core::new(Config::default());
    let model = core.next_model();
    let replica = cold_replica(&mut core, model, None);
    registered_model(&mut core, "A", model, vec![replica], Vec::new());
    // The machine's figure, as `POST /v1/vram` keeps it (`Event::VramReserve`'s
    // effects are pinned at Core level above; the route itself is the server's,
    // task 6b-3).
    core.vram_reserve.insert(replica, RESERVE);
    let engine = Arc::new(FakeBackend::builder("A").can_vram(true).build());
    let mut backends = BTreeMap::new();
    backends.insert(replica, Arc::clone(&engine) as Arc<dyn ReplicaBackend>);
    let handle = Router::spawn(core, backends, None, Hooks::logging());

    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, model, true, false, None, String::new())
        .expect("the swap's load goes on the bounded channel");
    drive().await;
    let reply = settle(waiter).await.expect("the load is answered");
    assert!(
        matches!(reply, Reply::Granted { .. }),
        "the request the load serves is granted: {reply:?}"
    );
    drive().await;

    assert_eq!(
        engine.vram_reserve_applied(),
        Some(Some(RESERVE)),
        "the engine the load brought up carries the machine's reserve"
    );
    assert_eq!(engine.vram_calls(), 1, "and it was asked once");

    let stopped = handle.stop().await.expect("the actor stops on request");
    assert!(
        matches!(
            stopped.replicas.get(&replica).map(|entry| &entry.state),
            Some(ReplicaState::Resident { .. })
        ),
        "the engine stays resident"
    );
}

/// The same run for an engine that cannot resize: the actor logs and goes on -
/// an `Unsupported` answer is never fatal and never a core event (Python logs
/// the failed re-apply and carries on, `serve/service.py` L526-527, L809-810).
#[tokio::test(start_paused = true)]
async fn an_engine_without_the_capability_is_logged_and_gone_over() {
    let mut core = Core::new(Config::default());
    let model = core.next_model();
    let replica = cold_replica(&mut core, model, None);
    registered_model(&mut core, "A", model, vec![replica], Vec::new());
    core.vram_reserve.insert(replica, RESERVE);
    // No `can_vram`: the fake's `vram` answers `Unsupported`, as a backend
    // without the capability does.
    let engine = Arc::new(FakeBackend::builder("A").build());
    let mut backends = BTreeMap::new();
    backends.insert(replica, Arc::clone(&engine) as Arc<dyn ReplicaBackend>);
    let handle = Router::spawn(core, backends, None, Hooks::logging());

    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, model, true, false, None, String::new())
        .expect("the swap's load goes on the bounded channel");
    drive().await;
    let _reply = settle(waiter).await.expect("the load is answered");
    drive().await;

    assert_eq!(
        engine.vram_reserve_applied(),
        None,
        "an unsupported reserve is not applied"
    );
    // The router goes on: the engine is resident and the request is served.
    let stopped = handle.stop().await.expect("the actor stops on request");
    assert!(
        matches!(
            stopped.replicas.get(&replica).map(|entry| &entry.state),
            Some(ReplicaState::Resident { .. })
        ),
        "the engine stays resident: the reserve's failure was no one's business"
    );
}

/// Python: `serve/service.py` L806-810's re-apply after a wake, end to end
/// through the actor: the engine sleeps under the external control and the
/// control wakes it, and the wake's `ApplyVramReserve` - which the core puts on
/// the `WakeFromSleep` start - reaches the engine once the wake folded the
/// replica `Resident` (the actor holds the figure while the replica is `Waking`,
/// Python applies it after `engine.wake` succeeded). The fake counts the call:
/// one for the load that brought the engine up, one for the wake.
#[tokio::test(start_paused = true)]
async fn the_wake_re_applies_the_reserve_on_the_engine() {
    let mut core = Core::new(Config::default());
    let model = core.next_model();
    let replica = cold_replica(&mut core, model, None);
    registered_model(&mut core, "A", model, vec![replica], Vec::new());
    core.vram_reserve.insert(replica, RESERVE);
    let engine = Arc::new(FakeBackend::builder("A").can_vram(true).can_sleep(true).build());
    let mut backends = BTreeMap::new();
    backends.insert(replica, Arc::clone(&engine) as Arc<dyn ReplicaBackend>);
    let handle = Router::spawn(core, backends, None, Hooks::logging());

    // The load brings the engine up, and the engine carries the reserve.
    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, model, true, false, None, String::new())
        .expect("the swap's load goes on the bounded channel");
    drive().await;
    let reply = settle(waiter).await.expect("the load is answered");
    assert!(
        matches!(reply, Reply::Granted { .. }),
        "the request the load serves is granted: {reply:?}"
    );
    drive().await;
    assert_eq!(
        engine.vram_calls(),
        1,
        "the load's engine carries the machine's reserve"
    );

    // The turn ends, so the sleep control is not busy with a running one.
    let generation = handle.engine(replica).expect("the engine").generation;
    handle
        .request_ended(turn, replica, generation, None)
        .expect("an ending report always has room");
    drive().await;

    // The control sleeps the model's engine.
    let slept = handle.sleep_control(false).expect("the control goes on the channel");
    drive().await;
    let reply = settle(slept).await.expect("the control answers");
    assert!(matches!(reply, Reply::Slept { .. }), "the sleep is accepted: {reply:?}");
    drive().await;

    // The control wakes it: the wake carries the reserve, and the engine takes
    // it again once the wake folded the replica `Resident`.
    let woke = handle.sleep_control(true).expect("the control goes on the channel");
    drive().await;
    let reply = settle(woke).await.expect("the control answers");
    assert!(matches!(reply, Reply::Slept { .. }), "the wake is accepted: {reply:?}");
    drive().await;

    assert_eq!(engine.vram_calls(), 2, "the wake re-applies the reserve on the engine");
    assert_eq!(
        engine.vram_reserve_applied(),
        Some(Some(RESERVE)),
        "and the figure the engine keeps is the machine's"
    );

    let stopped = handle.stop().await.expect("the actor stops on request");
    assert!(
        matches!(
            stopped.replicas.get(&replica).map(|entry| &entry.state),
            Some(ReplicaState::Resident { .. })
        ),
        "the engine is resident again"
    );
}

/// The other half of the actor's pending figure (task A10): a reserve that rode
/// a start whose engine never came up must not ride a later event - the replica
/// left for a state a load cannot open on (a failed load's `Cold`, or the dying
/// `Exiting`/`Killing`/`Stuck`), so `flush_pending_reserve` drops the entry
/// instead of waiting for a `Resident` that a failed load never brings, and the
/// later start that does bring an engine up emits its own `ApplyVramReserve`.
/// A failed load therefore leaves the engine with no reserve call at all.
///
/// Python: the re-apply rides a start that succeeded (`serve/service.py`
/// L523-527 runs after `engine.restart` returned); a start that failed has no
/// engine to apply to, and no figure is kept for a load that never happened.
#[tokio::test(start_paused = true)]
async fn a_failed_load_leaves_the_reserve_off_the_engine() {
    let mut core = Core::new(Config::default());
    let model = core.next_model();
    let replica = cold_replica(&mut core, model, None);
    registered_model(&mut core, "A", model, vec![replica], Vec::new());
    core.vram_reserve.insert(replica, RESERVE);
    // The start fails in a way the restart does not retry (an `EngineStuck`,
    // not an `EngineDied`): the load fails once, and the replica leaves for the
    // state a failed start leaves it in.
    let faults = Arc::new(FaultInjector::new());
    faults.fail_next(FaultOp::Start, EngineError::Stuck { pid: 4242 });
    let engine = Arc::new(FakeBackend::builder("A").can_vram(true).faults(faults).build());
    let mut backends = BTreeMap::new();
    backends.insert(replica, Arc::clone(&engine) as Arc<dyn ReplicaBackend>);
    let handle = Router::spawn(core, backends, None, Hooks::logging());

    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, model, true, false, None, String::new())
        .expect("the swap's load goes on the bounded channel");
    drive().await;
    let reply = settle(waiter).await.expect("the load is answered");
    drive().await;
    assert!(
        matches!(reply, Reply::Failed { .. }),
        "the failed load's turn fails: {reply:?}"
    );
    assert_eq!(
        engine.vram_calls(),
        0,
        "the failed load's reserve never reaches an engine"
    );

    let stopped = handle.stop().await.expect("the actor stops on request");
    assert!(
        !matches!(
            stopped.replicas.get(&replica).map(|entry| &entry.state),
            Some(ReplicaState::Resident { .. })
        ),
        "no engine came up on the failed load"
    );
}

// ------------------------------------------------- P4.9 step A: queue ----

/// The `Reply::Vram` an effect list carries.
fn vram_reply(
    effects: &[Effect],
) -> (
    flowtilla_router::core::types::VramAnswer,
    Vec<(String, flowtilla_router::core::types::VramAnswer)>,
) {
    effects
        .iter()
        .find_map(|effect| {
            if let Effect::Reply(Reply::Vram { shown, models }) = effect {
                Some((shown.clone(), models.clone()))
            } else {
                None
            }
        })
        .expect("a Reply::Vram")
}

/// End a running turn, returning the effects (the leave and the pass).
fn end_turn_effects(driver: &mut Driver, turn: flowtilla_router::core::types::TurnId) -> Vec<Effect> {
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

/// A resident model on `card`, shown (current) when `shown` is true.
fn loaded_model(driver: &mut Driver, name: &str, card: Card, shown: bool) -> (ModelId, ReplicaId) {
    let model = driver.core().next_model();
    let replica = cold_replica(driver.core_mut(), model, cards(&[card]));
    let generation = driver.core().next_generation();
    engine_state(
        driver,
        replica,
        ReplicaState::Resident {
            placement: None,
            generation,
            pid: Some(u32::try_from(2000 + replica.0).expect("a small pid")),
            draining: None,
            drain_deadline: None,
        },
    );
    registered_model(driver.core_mut(), name, model, vec![replica], Vec::new());
    if !driver.core().residents.contains(&model) {
        driver.core_mut().residents.push(model);
    }
    if shown {
        driver.core_mut().current = Some(model);
    }
    (model, replica)
}

#[test]
fn idle_shown_model_applies_at_once_with_768() {
    let mut driver = Driver::new(Config::default());
    let (_model, replica) = loaded_model(&mut driver, "A", 0, true);
    let effects = driver.step(Event::VramReserve {
        reserve_mib: Some(768),
        skip: Vec::new(),
    });
    let (shown, models) = vram_reply(&effects);
    assert_eq!(shown.status, VramStatus::Ok);
    assert_eq!(shown.reserve_mib, Some(768));
    assert_eq!(models.len(), 0);
    assert!(effects.contains(&Effect::ApplyVramReserve {
        replica,
        reserve_mib: Some(768)
    }));
    assert_eq!(driver.core().vram_reserve.get(&replica), Some(&768));
    driver.assert_invariants();
}

#[test]
fn busy_model_queues_then_applies_on_leave() {
    let mut driver = Driver::new(Config::default());
    let (model, replica) = loaded_model(&mut driver, "A", 0, true);
    let turn = driver.join(model);
    assert!(matches!(driver.core().turns[&turn].state, TurnState::Running { .. }));
    let effects = driver.step(Event::VramReserve {
        reserve_mib: Some(512),
        skip: Vec::new(),
    });
    let (shown, _) = vram_reply(&effects);
    assert_eq!(shown.status, VramStatus::Pending { replaced: false });
    assert_eq!(shown.reserve_mib, Some(512));
    assert!(!effects.iter().any(|e| matches!(e, Effect::ApplyVramReserve { .. })));
    assert_eq!(driver.core().vram_queued.get(&model), Some(&Some(512)));
    let effects = end_turn_effects(&mut driver, turn);
    assert!(effects.contains(&Effect::ApplyVramReserve {
        replica,
        reserve_mib: Some(512)
    }));
    assert!(!driver.core().vram_queued.contains_key(&model));
    driver.assert_invariants();
}

#[test]
fn a_second_reserve_while_queued_replaces_the_first() {
    let mut driver = Driver::new(Config::default());
    let (model, replica) = loaded_model(&mut driver, "A", 0, true);
    let turn = driver.join(model);
    let (first, _) = vram_reply(&driver.step(Event::VramReserve {
        reserve_mib: Some(512),
        skip: Vec::new(),
    }));
    assert_eq!(first.status, VramStatus::Pending { replaced: false });
    let (second, _) = vram_reply(&driver.step(Event::VramReserve {
        reserve_mib: Some(1024),
        skip: Vec::new(),
    }));
    assert_eq!(second.status, VramStatus::Pending { replaced: true });
    let effects = end_turn_effects(&mut driver, turn);
    let applies: Vec<_> = effects
        .iter()
        .filter(|e| matches!(e, Effect::ApplyVramReserve { .. }))
        .collect();
    assert_eq!(applies.len(), 1, "one apply: {effects:?}");
    assert!(effects.contains(&Effect::ApplyVramReserve {
        replica,
        reserve_mib: Some(1024)
    }));
    assert!(!effects.contains(&Effect::ApplyVramReserve {
        replica,
        reserve_mib: Some(512)
    }));
    driver.assert_invariants();
}

#[test]
fn a_turn_joining_while_queued_waits_until_the_apply() {
    let mut driver = Driver::new(Config::default());
    let (model, replica) = loaded_model(&mut driver, "A", 0, true);
    let first = driver.join(model);
    driver.step(Event::VramReserve {
        reserve_mib: Some(512),
        skip: Vec::new(),
    });
    let second = driver.join(model);
    assert!(
        matches!(driver.core().turns[&second].state, TurnState::Queued { .. }),
        "the join queued: {:?}",
        driver.core().turns[&second].state
    );
    let effects = end_turn_effects(&mut driver, first);
    assert!(effects.contains(&Effect::ApplyVramReserve {
        replica,
        reserve_mib: Some(512)
    }));
    assert!(
        !effects
            .iter()
            .any(|e| matches!(e, Effect::Reply(Reply::Granted { turn, .. }) if *turn == second)),
        "not granted until the engine answers: {effects:?}"
    );
    assert!(matches!(driver.core().turns[&second].state, TurnState::Queued { .. }));
    assert!(driver.core().vram_applying.contains_key(&model));
    let effects = driver.step(Event::VramApplied { replica });
    assert!(
        effects
            .iter()
            .any(|e| matches!(e, Effect::Reply(Reply::Granted { turn, .. }) if *turn == second)),
        "granted after VramApplied: {effects:?}"
    );
    assert!(matches!(driver.core().turns[&second].state, TurnState::Running { .. }));
    assert!(!driver.core().vram_applying.contains_key(&model));
    driver.assert_invariants();
}

#[test]
fn asleep_and_cold_shown_models_keep_the_figure() {
    let mut driver = Driver::new(Config::default());
    let (_model, replica) = loaded_model(&mut driver, "A", 0, true);
    let generation = driver.core().next_generation();
    engine_state(
        &mut driver,
        replica,
        ReplicaState::Asleep {
            external: false,
            placement: None,
            generation,
            held_mib: 100,
        },
    );
    let effects = driver.step(Event::VramReserve {
        reserve_mib: Some(512),
        skip: Vec::new(),
    });
    let (shown, _) = vram_reply(&effects);
    assert_eq!(shown.status, VramStatus::Asleep);
    assert!(!effects.iter().any(|e| matches!(e, Effect::ApplyVramReserve { .. })));
    assert_eq!(driver.core().vram_reserve.get(&replica), Some(&512));

    // No shown model at all (current None), cold model: NotLoaded, figure
    // stored, applied at its load.
    let mut driver2 = Driver::new(Config::default());
    let cold = cold(&mut driver2, "B", 1);
    assert_eq!(driver2.core().current, None);
    let effects = driver2.step(Event::VramReserve {
        reserve_mib: Some(512),
        skip: Vec::new(),
    });
    let (shown, _) = vram_reply(&effects);
    assert_eq!(shown.status, VramStatus::NotLoaded);
    let replica2 = engine(&driver2, cold);
    assert_eq!(driver2.core().vram_reserve.get(&replica2), Some(&512));
    let mark = driver2.mark();
    chat(&mut driver2, cold);
    assert!(driver2.effects_since(mark).contains(&Effect::ApplyVramReserve {
        replica: replica2,
        reserve_mib: Some(512)
    }));
    driver2.assert_invariants();
}

#[test]
fn none_reserve_applies_bare_and_clears_the_stored_figure() {
    let mut driver = Driver::new(Config::default());
    let (_model, replica) = loaded_model(&mut driver, "A", 0, true);
    driver.step(Event::VramReserve {
        reserve_mib: Some(512),
        skip: Vec::new(),
    });
    assert_eq!(driver.core().vram_reserve.get(&replica), Some(&512));
    let effects = driver.step(Event::VramReserve {
        reserve_mib: None,
        skip: Vec::new(),
    });
    let (shown, _) = vram_reply(&effects);
    assert_eq!(shown.status, VramStatus::Ok);
    assert_eq!(shown.reserve_mib, None);
    assert!(effects.contains(&Effect::ApplyVramReserve {
        replica,
        reserve_mib: None
    }));
    assert!(!driver.core().vram_reserve.contains_key(&replica));
    driver.assert_invariants();
}

#[test]
fn co_resident_models_all_apply_shown_first_and_cold_keeps_the_figure() {
    let mut driver = driver_co();
    let (a, replica_a) = loaded_model(&mut driver, "A", 0, false);
    let (_b, replica_b) = loaded_model(&mut driver, "B", 1, true);
    let c = cold(&mut driver, "C", 2);
    let replica_c = engine(&driver, c);
    let effects = driver.step(Event::VramReserve {
        reserve_mib: Some(512),
        skip: Vec::new(),
    });
    let (shown, models) = vram_reply(&effects);
    assert_eq!(shown.status, VramStatus::Ok);
    assert_eq!(models.len(), 2);
    assert_eq!(models[0].0, "B");
    assert_eq!(models[0].1.status, VramStatus::Ok);
    assert_eq!(models[1].0, "A");
    assert_eq!(models[1].1.status, VramStatus::Ok);
    assert!(effects.contains(&Effect::ApplyVramReserve {
        replica: replica_b,
        reserve_mib: Some(512)
    }));
    assert!(effects.contains(&Effect::ApplyVramReserve {
        replica: replica_a,
        reserve_mib: Some(512)
    }));
    assert!(!effects.contains(&Effect::ApplyVramReserve {
        replica: replica_c,
        reserve_mib: Some(512)
    }));
    assert_eq!(driver.core().vram_reserve.get(&replica_c), Some(&512));
    let _ = a;
    driver.assert_invariants();
}

#[test]
fn on_stop_clears_the_queue() {
    let mut driver = Driver::new(Config::default());
    let (model, _replica) = loaded_model(&mut driver, "A", 0, true);
    let _turn = driver.join(model);
    driver.step(Event::VramReserve {
        reserve_mib: Some(512),
        skip: Vec::new(),
    });
    assert!(driver.core().vram_queued.contains_key(&model));
    driver.step(Event::Stop);
    assert!(driver.core().vram_queued.is_empty());
    driver.assert_invariants();
}

#[tokio::test(start_paused = true)]
async fn the_actor_applies_a_none_reserve_bare() {
    let mut core = Core::new(Config::default());
    let model = core.next_model();
    let replica = cold_replica(&mut core, model, None);
    registered_model(&mut core, "A", model, vec![replica], Vec::new());
    let engine = Arc::new(FakeBackend::builder("A").can_vram(true).build());
    let mut backends = BTreeMap::new();
    backends.insert(replica, Arc::clone(&engine) as Arc<dyn ReplicaBackend>);
    let handle = Router::spawn(core, backends, None, Hooks::logging());
    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, model, true, false, None, String::new())
        .expect("join");
    drive().await;
    let reply = settle(waiter).await.expect("load answered");
    assert!(matches!(reply, Reply::Granted { .. }), "{reply:?}");
    drive().await;
    // End the running turn, or the reserve queues instead of applying.
    let generation = handle.engine(replica).expect("the engine").generation;
    handle
        .request_ended(turn, replica, generation, None)
        .expect("request_ended");
    drive().await;
    let before = engine.vram_calls();
    let waiter = handle.vram_reserve(None, Vec::new()).expect("vram_reserve");
    drive().await;
    let reply = settle(waiter).await.expect("vram answered");
    let Reply::Vram { shown, models } = reply else {
        panic!("expected Reply::Vram, got {reply:?}")
    };
    assert_eq!(shown.status, VramStatus::Ok);
    assert_eq!(shown.reserve_mib, None);
    assert_eq!(models.len(), 0);
    drive().await;
    assert_eq!(engine.vram_reserve_applied(), Some(None), "bare VRAM recorded");
    assert_eq!(engine.vram_calls(), before + 1);
    let _ = handle.stop().await.expect("stop");
}

// ------------------------------------------------- fix round 1 ----

use flowtilla_router::core::types::{Generation, Join, Op};

/// A non-holding running turn (holds: false) on a resident model.
fn non_holding_running(driver: &mut Driver, model: ModelId) -> flowtilla_router::core::types::TurnId {
    let turn = driver.core().next_turn();
    driver.step(Event::Join(Join {
        turn,
        model,
        holds: false,
        own_generation: false,
        session: None,
        prefix: String::new(),
    }));
    assert!(
        matches!(driver.core().turns[&turn].state, TurnState::Running { .. }),
        "{:?}",
        driver.core().turns[&turn].state
    );
    assert_eq!(driver.core().running_by.get(&model).copied().unwrap_or(0), 0);
    turn
}

#[test]
fn a_non_holding_running_turn_does_not_queue_the_reserve() {
    let mut driver = Driver::new(Config::default());
    let (model, replica) = loaded_model(&mut driver, "A", 0, true);
    let _turn = non_holding_running(&mut driver, model);
    let effects = driver.step(Event::VramReserve {
        reserve_mib: Some(512),
        skip: Vec::new(),
    });
    let (shown, _) = vram_reply(&effects);
    assert_eq!(shown.status, VramStatus::Ok, "{effects:?}");
    assert!(effects.contains(&Effect::ApplyVramReserve {
        replica,
        reserve_mib: Some(512)
    }));
    assert!(!driver.core().vram_queued.contains_key(&model));
    driver.assert_invariants();
}

#[test]
fn an_idle_post_clears_a_stale_queued_entry() {
    let mut driver = Driver::new(Config::default());
    let (model, replica) = loaded_model(&mut driver, "A", 0, true);
    // A stale entry left by a turn that ended without a leave.
    driver.core_mut().vram_queued.insert(model, Some(111));
    let effects = driver.step(Event::VramReserve {
        reserve_mib: Some(512),
        skip: Vec::new(),
    });
    let (shown, _) = vram_reply(&effects);
    assert_eq!(shown.status, VramStatus::Ok);
    assert!(!driver.core().vram_queued.contains_key(&model));
    assert!(effects.contains(&Effect::ApplyVramReserve {
        replica,
        reserve_mib: Some(512)
    }));
    assert!(!effects.contains(&Effect::ApplyVramReserve {
        replica,
        reserve_mib: Some(111)
    }));
    driver.assert_invariants();
}

#[test]
fn applying_needs_every_replica_before_the_gate_opens() {
    let mut driver = Driver::new(Config::default());
    let model = driver.core().next_model();
    let first = cold_replica(driver.core_mut(), model, cards(&[0]));
    let second = cold_replica(driver.core_mut(), model, cards(&[1]));
    for (replica, pid) in [(first, 101), (second, 102)] {
        let generation = driver.core().next_generation();
        engine_state(
            &mut driver,
            replica,
            ReplicaState::Resident {
                placement: None,
                generation,
                pid: Some(pid),
                draining: None,
                drain_deadline: None,
            },
        );
    }
    let mut entry = Model::new("A".to_string(), vec![first, second], Vec::new());
    entry.pool = true;
    driver.core_mut().models.insert(model, entry);
    driver.core_mut().residents.push(model);
    driver.core_mut().current = Some(model);
    let first_turn = driver.join(model);
    driver.step(Event::VramReserve {
        reserve_mib: Some(512),
        skip: Vec::new(),
    });
    let second_turn = driver.join(model);
    assert!(matches!(
        driver.core().turns[&second_turn].state,
        TurnState::Queued { .. }
    ));
    let _ = end_turn_effects(&mut driver, first_turn);
    assert_eq!(driver.core().vram_applying.get(&model).map(BTreeSet::len), Some(2));
    assert!(matches!(
        driver.core().turns[&second_turn].state,
        TurnState::Queued { .. }
    ));
    let effects = driver.step(Event::VramApplied { replica: first });
    assert!(!effects
        .iter()
        .any(|e| matches!(e, Effect::Reply(Reply::Granted { turn, .. }) if *turn == second_turn)));
    assert!(matches!(
        driver.core().turns[&second_turn].state,
        TurnState::Queued { .. }
    ));
    let effects = driver.step(Event::VramApplied { replica: second });
    assert!(effects
        .iter()
        .any(|e| matches!(e, Effect::Reply(Reply::Granted { turn, .. }) if *turn == second_turn)));
    assert!(matches!(
        driver.core().turns[&second_turn].state,
        TurnState::Running { .. }
    ));
    assert!(!driver.core().vram_applying.contains_key(&model));
    driver.assert_invariants();
}

#[test]
fn a_stale_vram_applied_changes_nothing() {
    let mut driver = Driver::new(Config::default());
    let (_model, replica) = loaded_model(&mut driver, "A", 0, true);
    let other = cold(&mut driver, "B", 1);
    let other_replica = engine(&driver, other);
    let effects = driver.step(Event::VramApplied { replica: other_replica });
    assert!(effects.is_empty(), "{effects:?}");
    let effects = driver.step(Event::VramApplied { replica });
    assert!(effects.is_empty(), "{effects:?}");
    driver.assert_invariants();
}

fn resident_pid_generation(driver: &Driver, replica: ReplicaId) -> (u32, Generation) {
    match &driver.core().replicas[&replica].state {
        ReplicaState::Resident {
            pid: Some(pid),
            generation,
            ..
        } => (*pid, *generation),
        ReplicaState::Cold
        | ReplicaState::Loading { .. }
        | ReplicaState::Resident { .. }
        | ReplicaState::Parked { .. }
        | ReplicaState::Asleep { .. }
        | ReplicaState::Waking { .. }
        | ReplicaState::Parking { .. }
        | ReplicaState::Sleeping { .. }
        | ReplicaState::Unloading { .. }
        | ReplicaState::Exiting { .. }
        | ReplicaState::Killing { .. }
        | ReplicaState::Stuck { .. } => panic!("resident expected"),
    }
}

#[test]
fn a_replica_dying_while_applying_releases_the_gate() {
    let mut driver = Driver::new(Config::default());
    let (model, replica) = loaded_model(&mut driver, "A", 0, true);
    let turn = driver.join(model);
    driver.step(Event::VramReserve {
        reserve_mib: Some(512),
        skip: Vec::new(),
    });
    let _ = end_turn_effects(&mut driver, turn);
    assert!(driver.core().vram_applying.contains_key(&model));
    let (pid, generation) = resident_pid_generation(&driver, replica);
    driver.step(Event::ProcessExited { pid, generation });
    assert!(!driver.core().vram_applying.contains_key(&model));
    assert_eq!(driver.core().vram_reserve.get(&replica), Some(&512));
    driver.assert_invariants();
}

#[test]
fn on_stop_clears_applying() {
    let mut driver = Driver::new(Config::default());
    let (model, _replica) = loaded_model(&mut driver, "A", 0, true);
    let turn = driver.join(model);
    driver.step(Event::VramReserve {
        reserve_mib: Some(512),
        skip: Vec::new(),
    });
    let _ = end_turn_effects(&mut driver, turn);
    assert!(driver.core().vram_applying.contains_key(&model));
    driver.step(Event::Stop);
    assert!(driver.core().vram_applying.is_empty());
    driver.assert_invariants();
}

#[test]
fn a_reserve_during_a_wake_replaces_the_pending_figure() {
    let mut driver = Driver::new(Config::default());
    let (_model, replica) = loaded_model(&mut driver, "A", 0, true);
    let generation = driver.core().next_generation();
    let op = driver.core().next_op();
    engine_state(
        &mut driver,
        replica,
        ReplicaState::Waking {
            op,
            placement: None,
            generation,
        },
    );
    let deadline = driver.now() + Duration::from_secs(3600);
    driver.core_mut().ops.insert(
        op,
        Op {
            target: replica,
            kind: OpKind::WakeFromSleep,
            deadline,
        },
    );
    driver.core_mut().vram_reserve.insert(replica, 512);
    let effects = driver.step(Event::VramReserve {
        reserve_mib: Some(1024),
        skip: Vec::new(),
    });
    let (shown, _) = vram_reply(&effects);
    assert_eq!(shown.status, VramStatus::Asleep, "{effects:?}");
    assert!(effects.contains(&Effect::ApplyVramReserve {
        replica,
        reserve_mib: Some(1024)
    }));
    assert_eq!(driver.core().vram_reserve.get(&replica), Some(&1024));
    driver.assert_invariants();
}

#[test]
fn a_null_reserve_during_a_load_emits_bare() {
    let mut driver = Driver::new(Config::default());
    let (_model, replica) = loaded_model(&mut driver, "A", 0, true);
    let generation = driver.core().next_generation();
    let op = driver.core().next_op();
    engine_state(
        &mut driver,
        replica,
        ReplicaState::Loading {
            op,
            placement: None,
            generation,
            pid: Some(77),
            kind: flowtilla_router::core::types::LoadKind::Weights,
        },
    );
    let deadline = driver.now() + Duration::from_secs(3600);
    driver.core_mut().ops.insert(
        op,
        Op {
            target: replica,
            kind: OpKind::Load,
            deadline,
        },
    );
    driver.core_mut().vram_reserve.insert(replica, 512);
    let effects = driver.step(Event::VramReserve {
        reserve_mib: None,
        skip: Vec::new(),
    });
    let (shown, _) = vram_reply(&effects);
    assert_eq!(shown.status, VramStatus::NotLoaded, "{effects:?}");
    assert!(effects.contains(&Effect::ApplyVramReserve {
        replica,
        reserve_mib: None
    }));
    assert!(!driver.core().vram_reserve.contains_key(&replica));
    driver.assert_invariants();
}

#[test]
fn transitional_status_words() {
    for (state, want) in [
        (
            ReplicaState::Sleeping {
                op: OpId(1),
                placement: None,
                generation: Generation(1),
            },
            VramStatus::Asleep,
        ),
        (
            ReplicaState::Parking {
                op: OpId(1),
                placement: None,
                generation: Generation(1),
            },
            VramStatus::Asleep,
        ),
        (ReplicaState::Cold, VramStatus::NotLoaded),
    ] {
        let mut driver = Driver::new(Config::default());
        let (_model, replica) = loaded_model(&mut driver, "A", 0, true);
        let kind = if matches!(state, ReplicaState::Sleeping { .. }) {
            Some(OpKind::Sleep)
        } else if matches!(state, ReplicaState::Parking { .. }) {
            Some(OpKind::Park)
        } else {
            None
        };
        engine_state(&mut driver, replica, state);
        if let Some(kind) = kind {
            let deadline = driver.now() + Duration::from_secs(3600);
            driver.core_mut().ops.insert(
                OpId(1),
                Op {
                    target: replica,
                    kind,
                    deadline,
                },
            );
        }
        let effects = driver.step(Event::VramReserve {
            reserve_mib: Some(256),
            skip: Vec::new(),
        });
        let (shown, _) = vram_reply(&effects);
        assert_eq!(shown.status, want, "{effects:?}");
        driver.assert_invariants();
    }
}

#[test]
fn a_skipped_model_is_error_and_not_stored() {
    let mut driver = driver_co();
    let (a, replica_a) = loaded_model(&mut driver, "A", 0, false);
    let (_b, _replica_b) = loaded_model(&mut driver, "B", 1, true);
    let effects = driver.step(Event::VramReserve {
        reserve_mib: Some(512),
        skip: vec![a],
    });
    let (shown, models) = vram_reply(&effects);
    assert_eq!(shown.status, VramStatus::Ok);
    assert_eq!(models.len(), 2);
    let a_row = models.iter().find(|(name, _)| name == "A").expect("A row");
    assert_eq!(
        a_row.1.status,
        VramStatus::Error("this engine cannot resize its VRAM use".to_string())
    );
    assert!(!driver.core().vram_reserve.contains_key(&replica_a));
    assert!(!driver.core().vram_queued.contains_key(&a));
    assert!(!effects
        .iter()
        .any(|e| matches!(e, Effect::ApplyVramReserve { replica, .. } if *replica == replica_a)));
    driver.assert_invariants();
}

#[tokio::test(start_paused = true)]
async fn the_actor_vram_completion_opens_the_gate() {
    for capable in [true, false] {
        let mut core = Core::new(Config::default());
        let model = core.next_model();
        let replica = cold_replica(&mut core, model, None);
        registered_model(&mut core, "A", model, vec![replica], Vec::new());
        let mut builder = FakeBackend::builder("A");
        if capable {
            builder = builder.can_vram(true);
        }
        let engine = Arc::new(builder.build());
        let mut backends = BTreeMap::new();
        backends.insert(replica, Arc::clone(&engine) as Arc<dyn ReplicaBackend>);
        let handle = Router::spawn(core, backends, None, Hooks::logging());
        let turn = handle.ids().next_turn();
        let waiter = handle
            .join(turn, model, true, false, None, String::new())
            .expect("join");
        drive().await;
        let reply = settle(waiter).await.expect("load answered");
        assert!(matches!(reply, Reply::Granted { .. }), "{reply:?}");
        drive().await;
        let generation = handle.engine(replica).expect("the engine").generation;
        handle
            .request_ended(turn, replica, generation, None)
            .expect("request_ended");
        drive().await;
        let waiter = handle.vram_reserve(Some(640), Vec::new()).expect("vram");
        drive().await;
        let reply = settle(waiter).await.expect("vram answered");
        let Reply::Vram { shown, .. } = reply else {
            panic!("{reply:?}")
        };
        assert_eq!(shown.status, VramStatus::Ok);
        let turn2 = handle.ids().next_turn();
        let waiter = handle
            .join(turn2, model, true, false, None, String::new())
            .expect("join 2");
        let reply = settle(waiter).await.expect("second join answered after VramApplied");
        assert!(matches!(reply, Reply::Granted { .. }), "{reply:?}");
        drive().await;
        let _ = handle.stop().await.expect("stop");
    }
}

#[tokio::test(start_paused = true)]
async fn a_reserve_posted_while_waking_reaches_the_engine_as_the_new_figure() {
    let mut core = Core::new(Config::default());
    let model = core.next_model();
    let replica = cold_replica(&mut core, model, None);
    registered_model(&mut core, "A", model, vec![replica], Vec::new());
    core.vram_reserve.insert(replica, 512);
    let gate = Arc::new(Gate::new());
    let engine = Arc::new(
        FakeBackend::builder("A")
            .can_vram(true)
            .can_sleep(true)
            .gate_wake(Arc::clone(&gate))
            .build(),
    );
    let mut backends = BTreeMap::new();
    backends.insert(replica, Arc::clone(&engine) as Arc<dyn ReplicaBackend>);
    let handle = Router::spawn(core, backends, None, Hooks::logging());
    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, model, true, false, None, String::new())
        .expect("join");
    drive().await;
    let reply = settle(waiter).await.expect("load answered");
    assert!(matches!(reply, Reply::Granted { .. }), "{reply:?}");
    drive().await;
    assert_eq!(engine.vram_calls(), 1);
    let generation = handle.engine(replica).expect("the engine").generation;
    handle
        .request_ended(turn, replica, generation, None)
        .expect("request_ended");
    drive().await;
    let slept = handle.sleep_control(false).expect("sleep");
    drive().await;
    let _ = settle(slept).await.expect("sleep answered");
    drive().await;
    let woke = handle.sleep_control(true).expect("wake");
    drive().await;
    let _ = settle(woke).await.expect("wake answered");
    drive().await;
    // The wake op is gated: the replica is Waking and the old figure waits
    // in the actor's pending entry. A new POST replaces it.
    let waiter = handle.vram_reserve(Some(1024), Vec::new()).expect("vram");
    drive().await;
    let reply = settle(waiter).await.expect("vram answered");
    let Reply::Vram { shown, .. } = reply else {
        panic!("{reply:?}")
    };
    assert_eq!(shown.status, VramStatus::Asleep, "{shown:?}");
    gate.release();
    drive().await;
    assert!(
        wait_for_actor(|| engine.vram_reserve_applied() == Some(Some(1024))).await,
        "applied={:?} calls={}",
        engine.vram_reserve_applied(),
        engine.vram_calls()
    );
    let _ = handle.stop().await.expect("stop");
}

#[tokio::test(start_paused = true)]
async fn a_null_reserve_during_a_load_sends_nothing_when_it_comes_up() {
    let mut core = Core::new(Config::default());
    let model = core.next_model();
    let replica = cold_replica(&mut core, model, None);
    registered_model(&mut core, "A", model, vec![replica], Vec::new());
    core.vram_reserve.insert(replica, 512);
    let gate = Arc::new(Gate::new());
    let engine = Arc::new(
        FakeBackend::builder("A")
            .can_vram(true)
            .gate_start(Arc::clone(&gate))
            .build(),
    );
    let mut backends = BTreeMap::new();
    backends.insert(replica, Arc::clone(&engine) as Arc<dyn ReplicaBackend>);
    let handle = Router::spawn(core, backends, None, Hooks::logging());
    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, model, true, false, None, String::new())
        .expect("join");
    drive().await;
    let vram = handle.vram_reserve(None, Vec::new()).expect("vram");
    drive().await;
    let reply = settle(vram).await.expect("vram answered");
    let Reply::Vram { shown, .. } = reply else {
        panic!("{reply:?}")
    };
    assert_eq!(shown.status, VramStatus::NotLoaded, "{shown:?}");
    gate.release();
    drive().await;
    let reply = settle(waiter).await.expect("load answered");
    assert!(matches!(reply, Reply::Granted { .. }), "{reply:?}");
    drive().await;
    assert_eq!(engine.vram_calls(), 0, "a bare reserve during a load sends nothing");
    let _ = handle.stop().await.expect("stop");
}

async fn wait_for_actor(mut cond: impl FnMut() -> bool) -> bool {
    for _ in 0..50 {
        if cond() {
            return true;
        }
        tokio::task::yield_now().await;
    }
    false
}

#[test]
fn engine_death_while_queued_releases_the_gate_and_keeps_the_figure() {
    let mut driver = Driver::new(Config::default());
    let (model, replica) = loaded_model(&mut driver, "A", 0, true);
    let turn = driver.join(model);
    driver.step(Event::VramReserve {
        reserve_mib: Some(512),
        skip: Vec::new(),
    });
    assert!(driver.core().vram_queued.contains_key(&model));
    let (pid, generation) = resident_pid_generation(&driver, replica);
    driver.step(Event::ProcessExited { pid, generation });
    let _ = end_turn_effects(&mut driver, turn);
    assert!(!driver.core().vram_queued.contains_key(&model));
    assert_eq!(driver.core().vram_reserve.get(&replica), Some(&512));
    driver.assert_invariants();
}
