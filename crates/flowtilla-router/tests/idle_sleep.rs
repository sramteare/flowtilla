//! Idle sleep and idle unload at Core level (task 11b): a model idle past its
//! bound is put to sleep or unloaded on an idle check, the check period is a
//! quarter of the bound within 1..30 s, and a request of a sleeping model
//! wakes it with no swap; nothing sleeps while a turn runs or waits, during a
//! swap, a hold or an external sleep.
//!
//! Python: `serve/tests/test_sleep.py` class `IdleSleep`, ported without
//! HTTP. A request is an `Event::Join`, its answer the `Reply` effect, "the
//! engine finished sleeping or waking" an `Event::OpDone` the test sends, and
//! time passes by the driver's clock jump. The engine-side sleep itself is the
//! Backend's (`Backend::sleep`, `Backend::wake_from_sleep`); the router side
//! is when it asks and what it does with the answer.
//!
//! The idle bound itself comes from the server interface (`--idle-sleep`,
//! `--idle-unload`) and rides in the core's `Config`
//! ([`Config::idle_sleep`] / [`Config::idle_unload`], `None` is the Python's 0);
//! [`flowtilla_router::sleep::on_tick`] reads them off the config, which
//! `the_idle_bounds_come_from_the_core_config` pins, and the other tests here
//! hand [`IdleBounds`] to [`flowtilla_router::sleep::idle_check`] - the pass
//! `on_tick` drives. A test that needs external sleep control is 11c.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::collections::BTreeSet;
use std::time::Duration;

use flowtilla_router::bounds::OP_DEADLINE;
use flowtilla_router::core::state::{Config, Model, Replica};
use flowtilla_router::core::types::{
    Effect, Event, Hold, HoldState, Load, LoadKind, ModelId, Need, Op, OpId, OpKind, OpResult, Outcome, ReplicaId,
    ReplicaState, Reply, Swap, SwapPhase, Turn, TurnId, TurnKind, TurnState,
};
use flowtilla_router::driver::Driver;
use flowtilla_router::sleep::{self, IdleBounds};

/// A driver over a new core: the router's own defaults, co-resident off (T3).
fn driver() -> Driver {
    Driver::new(Config::default())
}

/// Registers one model with one engine (T12, P1): cold, or - when `pid` names
/// the process a finished load left running - resident, `current` and
/// resident-listed (what task 5b's load end leaves behind).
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

/// A model whose engine is loaded and that is `current` and resident (T12):
/// what a finished load leaves behind.
fn loaded(driver: &mut Driver, name: &str) -> ModelId {
    register(driver, name, Some(4242))
}

/// The model's first engine, the primary (P1).
fn engine(driver: &Driver, model: ModelId) -> ReplicaId {
    let entry = driver.core().models.get(&model).expect("the model");
    entry.replicas.first().copied().expect("the model has an engine")
}

/// A request the engine has released (rule T11): the event names the replica
/// and the generation the turn is actually running on (design.md §3.2).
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

/// The state of the model's first replica.
fn replica_state(driver: &Driver, model: ModelId) -> ReplicaState {
    let replica = engine(driver, model);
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

/// The granted-turn replies among the effects.
fn granted(effects: &[Effect]) -> Vec<TurnId> {
    let mut out = Vec::new();
    for effect in effects {
        if let Effect::Reply(Reply::Granted { turn, .. }) = effect {
            out.push(*turn);
        }
    }
    out
}

/// An idle check through the core, with the invariants run after it, as every
/// driver event runs them (`docs/design.md` §4.7).
fn check(driver: &mut Driver, bounds: &IdleBounds) -> Vec<Effect> {
    let now = driver.now();
    let effects = sleep::idle_check(driver.core_mut(), bounds, now);
    driver.assert_invariants();
    effects
}

/// A loaded model whose engine has just served, idle-past no bound yet.
fn loaded_and_used(driver: &mut Driver, name: &str) -> ModelId {
    let model = loaded(driver, name);
    let turn = driver.join(model);
    ended(driver, turn);
    model
}

/// The Python's `sleeps_when_idle_and_the_next_request_wakes_it`: a model idle
/// past the bound sleeps once, and the next request wakes it with no swap.
///
/// Python: tests/test_sleep.py::IdleSleep::test_sleeps_when_idle_and_the_next_request_wakes_it
#[test]
fn sleeps_when_idle_and_the_next_request_wakes_it() {
    let mut d = driver();
    let m = loaded_and_used(&mut d, "m");
    let r = engine(&d, m);
    let bound = IdleBounds::sleep_after(Duration::from_secs(3600));
    let mut asked: Vec<OpKind> = Vec::new();

    // A request just now: not idle yet (the Python's "busy" answer).
    assert!(check(&mut d, &bound).is_empty(), "nothing is asked while busy");

    d.advance(Duration::from_secs(3600));
    let e = check(&mut d, &bound);
    assert_eq!(started_of(&e, OpKind::Sleep).len(), 1, "the idle check sleeps");
    let sleep_op = started_of(&e, OpKind::Sleep)[0];
    asked.push(OpKind::Sleep);
    assert_eq!(started(&e)[0].1, r);
    assert_eq!(started_of(&e, OpKind::WakeFromSleep), Vec::new());

    // Once: a second check while the engine sleeps starts nothing (the Python
    // counts one engine sleep for its two `sleep()` calls).
    asked.extend(
        started_of(&check(&mut d, &bound), OpKind::Sleep)
            .into_iter()
            .map(|_| OpKind::Sleep),
    );
    d.complete_op(sleep_op, Ok(OpResult::Done));
    assert!(matches!(
        replica_state(&d, m),
        ReplicaState::Asleep { external: false, .. }
    ));
    assert_eq!(d.core().residents, vec![m]);
    assert_eq!(d.core().current, Some(m));
    // Idle again past the bound: already asleep, so still no op (the Python's
    // second `sleep()` answers "asleep" without touching the engine).
    d.advance(Duration::from_secs(3600));
    asked.extend(
        started_of(&check(&mut d, &bound), OpKind::Sleep)
            .into_iter()
            .map(|_| OpKind::Sleep),
    );

    // The next request wakes it: the wake starts on the worker's beat, the
    // engine answers, and the request is granted - no swap (F10: idle sleep
    // "the next request wakes it without a swap").
    let t2 = d.join(m);
    let e = d.advance_to_next_deadline();
    assert_eq!(started_of(&e, OpKind::WakeFromSleep).len(), 1, "the request wakes it");
    assert_eq!(started_of(&e, OpKind::Unload), Vec::new(), "and no swap");
    assert!(d.core().swap.is_none());
    let wake_op = started_of(&e, OpKind::WakeFromSleep)[0];
    let e = d.complete_op(wake_op, Ok(OpResult::Done));
    assert_eq!(granted(&e), vec![t2]);
    assert!(matches!(replica_state(&d, m), ReplicaState::Resident { .. }));
    ended(&mut d, t2);

    // Exactly one sleep op (asked through the checks) and one wake op (asked
    // on the stepped beat) were ever asked for, as the Python's
    // `(engine.sleeps, engine.wakes) == (1, 1)`.
    let wakes = started(d.effects())
        .iter()
        .filter(|(_, _, k)| *k == OpKind::WakeFromSleep)
        .count();
    assert_eq!((asked.iter().filter(|k| **k == OpKind::Sleep).count(), wakes), (1, 1));
}

/// The Python's `test_stays_awake_when_the_gpu_state_would_not_fit_in_ram`:
/// the RAM-fit reading is the backend's (`Backend::sleep` answers `Refused`);
/// the refusal leaves the engine awake.
///
/// Python: adapted: tests/test_sleep.py::IdleSleep::test_stays_awake_when_the_gpu_state_would_not_fit_in_ram
/// `used_vram_mib`/`available_ram_mib` are NVML and /proc reads the actor
/// makes, not core state; the core sees only the refused answer.
#[test]
fn stays_awake_when_the_sleep_is_refused_for_ram() {
    let mut d = driver();
    let m = loaded_and_used(&mut d, "m");
    let bound = IdleBounds::sleep_after(Duration::from_secs(3600));
    d.advance(Duration::from_secs(3600));
    let e = check(&mut d, &bound);
    let sleep_op = started_of(&e, OpKind::Sleep)[0];
    let e = d.complete_op(
        sleep_op,
        Err(Outcome::RamShort {
            model: "m".to_string(),
            need_mib: 40_000,
            available_mib: 44_000,
            floor_mib: 3_072,
            wrapped: None,
        }),
    );
    assert!(
        matches!(replica_state(&d, m), ReplicaState::Resident { .. }),
        "the refusal leaves it awake"
    );
    assert!(!started(&e).iter().any(|(_, _, k)| *k == OpKind::Unload));
    assert_eq!(d.core().current, Some(m));
}

/// The Python's `test_a_wake_into_a_card_someone_else_filled_names_the_holder_
/// and_leaves_it_asleep`: a wake the backend refuses for a full card names who
/// holds it in the turn's error, leaves the engine asleep, and the next
/// request wakes it once the memory is free.
///
/// Python: tests/test_sleep.py::IdleSleep::test_a_wake_into_a_card_someone_else_filled_names_the_holder_and_leaves_it_asleep
/// (adapted: the 0.5 s per-card wait loop is `WAKE_VRAM_WAIT_S`, a backend
/// bound; the core sees the one refused answer and the request is failed with
/// its message, exactly as the Python's `WAKE_VRAM_WAIT_S = 0` run.)
#[test]
fn a_wake_into_a_full_card_names_the_holder_and_leaves_it_asleep() {
    let mut d = driver();
    let m = asleep_after_one_request(&mut d);
    let t = d.join(m);
    let e = d.advance_to_next_deadline();
    let wake_op = started_of(&e, OpKind::WakeFromSleep)[0];
    let why = "GPU 0 needs 30000 MiB and has 1000 MiB free - held by pid 7 (some-program)";
    let e = d.complete_op(
        wake_op,
        Err(Outcome::GpuBusy {
            message: why.to_string(),
            engine_refused: false,
        }),
    );
    assert!(
        matches!(replica_state(&d, m), ReplicaState::Asleep { external: false, .. }),
        "it stays asleep until that is free"
    );
    assert_eq!(
        failed(&e),
        vec![(
            t,
            Outcome::GpuBusy {
                message: why.to_string(),
                engine_refused: false,
            }
        )],
        "the request is answered with who holds the card"
    );
    assert!(d.core().swap.is_none());

    // And it wakes once the memory is free (the Python's second chat).
    let t2 = d.join(m);
    let e = d.advance_to_next_deadline();
    let wake_op = started_of(&e, OpKind::WakeFromSleep)[0];
    let e = d.complete_op(wake_op, Ok(OpResult::Done));
    assert_eq!(granted(&e), vec![t2]);
    assert!(matches!(replica_state(&d, m), ReplicaState::Resident { .. }));
}

/// The Python's `test_the_wake_check_is_per_card`: the per-card free check is
/// `_wake_vram_check` on the backend; at core level one refused wake changes
/// nothing else - the engine is not ended and no process is killed.
///
/// Python: adapted: tests/test_sleep.py::IdleSleep::test_the_wake_check_is_per_card
/// the check itself reads NVML per card, which is the actor's and the
/// backend's; the core only sees its single answer.
#[test]
fn a_refused_wake_changes_nothing_but_the_wake() {
    let mut d = driver();
    let m = asleep_after_one_request(&mut d);
    let _ = d.join(m);
    let e = d.advance_to_next_deadline();
    let wake_op = started_of(&e, OpKind::WakeFromSleep)[0];
    let e = d.complete_op(
        wake_op,
        Err(Outcome::GpuBusy {
            message: "GPU 0 is full".to_string(),
            engine_refused: false,
        }),
    );
    assert!(
        e.iter().all(|effect| !matches!(effect, Effect::Kill { .. })),
        "a refused wake ends nothing"
    );
    assert!(
        !matches!(replica_state(&d, m), ReplicaState::Cold),
        "the engine is not ended by a refused wake"
    );
    assert!(matches!(replica_state(&d, m), ReplicaState::Asleep { .. }));
}

/// The Python's `test_an_unlisted_engine_falls_back_to_the_cards_used_memory`:
/// whatever reason the backend's RAM check gives (here: it fell back to the
/// cards' used MiB and refused), a refused sleep leaves the engine exactly as
/// it was - including its process, which the sleep states cannot carry and the
/// restored `Resident` reads back from the core's pid tree (11b's report item:
/// pid through sleep).
///
/// Python: adapted: tests/test_sleep.py::IdleSleep::test_an_unlisted_engine_falls_back_to_the_cards_used_memory
/// the NVML fallback is the backend's; the core sees the refused answer and the
/// pid tree it restores the engine from.
#[test]
fn a_sleep_refused_with_a_reason_leaves_the_engine_untouched() {
    let mut d = driver();
    let m = loaded_and_used(&mut d, "m");
    // The engine's process tree, as `Event::Spawned` leaves it: a refused
    // sleep restores `Resident` from it, so the pid survives the round trip.
    let r = engine(&d, m);
    d.core_mut().pids.insert(r, vec![4242]);
    let before = replica_state(&d, m);
    let bound = IdleBounds::sleep_after(Duration::from_secs(3600));
    d.advance(Duration::from_secs(3600));
    let e = check(&mut d, &bound);
    let sleep_op = started_of(&e, OpKind::Sleep)[0];
    d.complete_op(sleep_op, Ok(OpResult::Refused("RAM: not enough room".to_string())));
    let after = replica_state(&d, m);
    match (&before, &after) {
        (
            ReplicaState::Resident {
                placement: bp,
                generation: bg,
                pid: bpp,
                ..
            },
            ReplicaState::Resident {
                placement: ap,
                generation: ag,
                pid: app,
                ..
            },
        ) => assert_eq!(
            (bp, bg, bpp),
            (ap, ag, app),
            "the refusal changes nothing it can carry, the pid included"
        ),
        _ => panic!("the refusal moved the engine out of Resident: {after:?}"),
    }
}

/// The Python's `test_the_ram_check_counts_the_engines_own_memory` together
/// with the `sleep_refused_at` guard it leans on (11b's report item, now
/// ported): the core only ever acts on the answer it is given, and an idle
/// sleep the engine refused is not retried on the next round - the refusal
/// stands on the model until the next request re-bases the idle bound and
/// clears it.
///
/// Python: adapted: tests/test_sleep.py::IdleSleep::test_the_ram_check_counts_the_engines_own_memory
/// plus the `sleep_refused_at` guard of `Service.sleep`, `serve/service.py`
/// L867-874; the engine's own MiB are an NVML read of the backend, the core
/// sees only the refusal and the request that re-bases it.
#[test]
fn a_refused_sleep_is_not_retried_until_the_next_request() {
    let mut d = driver();
    let m = loaded_and_used(&mut d, "m");
    let bound = IdleBounds::sleep_after(Duration::from_secs(3600));
    d.advance(Duration::from_secs(3600));
    let e = check(&mut d, &bound);
    let first = started_of(&e, OpKind::Sleep)[0];
    d.complete_op(first, Ok(OpResult::Refused("RAM".to_string())));
    assert!(matches!(replica_state(&d, m), ReplicaState::Resident { .. }));
    // The refusal stands: with no request in between, the next round asks
    // nothing (Python's `sleep_refused_at` guard).
    d.advance(Duration::from_secs(3600));
    let e = check(&mut d, &bound);
    assert!(
        started_of(&e, OpKind::Sleep).is_empty(),
        "the refusal stands until the next request"
    );
    // A new request re-bases the bound and clears the refusal: the next round
    // asks again.
    let t = d.join(m);
    ended(&mut d, t);
    d.advance(Duration::from_secs(3600));
    let e = check(&mut d, &bound);
    assert_eq!(
        started_of(&e, OpKind::Sleep).len(),
        1,
        "the next request lets it ask again"
    );
}

/// The Python's `test_unload_does_not_wake_it`: an idle unload of a sleeping
/// engine ends it itself - the core asks for no wake first.
///
/// Python: tests/test_sleep.py::IdleSleep::test_unload_does_not_wake_it
#[test]
fn unload_does_not_wake_it() {
    let mut d = driver();
    let m = asleep_after_one_request(&mut d);
    let both = IdleBounds::both(Duration::from_secs(3600), Duration::from_secs(3600));
    d.advance(Duration::from_secs(3600));
    let e = check(&mut d, &both);
    assert_eq!(
        started_of(&e, OpKind::Unload).len(),
        1,
        "the sleeping engine is unloaded"
    );
    assert_eq!(started_of(&e, OpKind::WakeFromSleep), Vec::new(), "and it is not woken");
    assert_eq!(
        d.core().unloading,
        Some(m),
        "the model is claimed while it unloads (F10)"
    );
    assert!(matches!(replica_state(&d, m), ReplicaState::Unloading { .. }));
}

/// The Python's `test_no_sleep_once_the_server_is_stopping`: a stopping server
/// ends its engines, it does not put them to sleep.
///
/// Python: tests/test_sleep.py::IdleSleep::test_no_sleep_once_the_server_is_stopping
#[test]
fn no_sleep_once_the_server_is_stopping() {
    let mut d = driver();
    let m = loaded_and_used(&mut d, "m");
    let bound = IdleBounds::sleep_after(Duration::from_secs(3600));
    d.advance(Duration::from_secs(3600));
    d.core_mut().stopping = true; // F11's stop sets this; 5e owns the event.
    assert!(check(&mut d, &bound).is_empty(), "nothing is asked while busy");
    let both = IdleBounds::both(Duration::from_secs(3600), Duration::from_secs(3600));
    assert!(check(&mut d, &both).is_empty(), "nor does it unload");
    assert!(matches!(replica_state(&d, m), ReplicaState::Resident { .. }));
}

/// The Python's `test_unsupported_without_the_driver`: an engine without the
/// sleep operation stays awake - the backend answers "unsupported" (the
/// `can_sleep()` capability question is the actor's; at core level the answer
/// arrives as the op's).
///
/// Python: adapted: tests/test_sleep.py::IdleSleep::test_unsupported_without_the_driver
/// `can_sleep()` is asked once per replica by the actor
/// (`flowtilla_engine::capabilities::Capabilities::can_sleep`); the core sees
/// the `Unsupported` answer instead.
#[test]
fn unsupported_without_the_driver() {
    let mut d = driver();
    let m = loaded_and_used(&mut d, "m");
    let bound = IdleBounds::sleep_after(Duration::from_secs(3600));
    d.advance(Duration::from_secs(3600));
    let e = check(&mut d, &bound);
    let sleep_op = started_of(&e, OpKind::Sleep)[0];
    d.complete_op(sleep_op, Ok(OpResult::Unsupported));
    assert!(matches!(replica_state(&d, m), ReplicaState::Resident { .. }));
    assert_eq!(d.core().current, Some(m));
}

/// Nothing sleeps while a turn of the model runs or waits, while a swap is
/// under way, while a hold stands or while a model is externally asleep; once
/// all of that is gone the idle check sleeps the model.
///
/// Python: adapted: tests/test_sleep.py::IdleSleep (the `busy` answers of
/// `Service.sleep`: live requests, busy or queued status, the held fifo) plus
/// the F10 preamble's swap, unload and the E2 hold: `sleep:SleepControl`'s own
/// busy tests are 11c.
#[test]
fn nothing_sleeps_while_a_turn_runs_or_is_queued_or_a_control_holds() {
    let mut d = driver();
    let m = loaded(&mut d, "m");
    let bound = IdleBounds::sleep_after(Duration::from_secs(3600));

    // A running turn.
    let t1 = d.join(m);
    d.advance(Duration::from_secs(3600));
    assert!(check(&mut d, &bound).is_empty(), "not while a turn runs");

    // A queued turn too.
    let t2 = d.join(m);
    assert!(check(&mut d, &bound).is_empty(), "not while a turn waits");
    ended(&mut d, t1);
    // t2 was granted by the leave: still one running.
    assert!(check(&mut d, &bound).is_empty(), "nothing is asked while busy");
    ended(&mut d, t2);
    d.advance(Duration::from_secs(3600));

    // An unload claim.
    d.core_mut().unloading = Some(m);
    assert!(check(&mut d, &bound).is_empty(), "not while a model unloads");
    d.core_mut().unloading = None;

    // A swap under way (the target is resident, as invariant S2 asks).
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
    assert!(check(&mut d, &bound).is_empty(), "not during a swap");
    d.core_mut().swap = None;

    // An external sleep (E2) - its control transition is 11c's, the gate is here.
    d.core_mut().sleep.external_sleep = Some(m);
    assert!(
        check(&mut d, &bound).is_empty(),
        "not while a model is externally asleep"
    );
    d.core_mut().sleep.external_sleep = None;
    if let Some(model) = d.core_mut().models.get_mut(&m) {
        model.external_sleep = true;
    }
    assert!(check(&mut d, &bound).is_empty(), "nor with the model's own flag set");
    if let Some(model) = d.core_mut().models.get_mut(&m) {
        model.external_sleep = false;
    }

    // A booked hold standing (its turn is queued like any model's, R2.3).
    let hold_model = d.core_mut().next_model();
    let hold_turn = d.core_mut().next_turn();
    let hold_id = d.core_mut().next_hold();
    let at = d.now();
    let deadline = at + Duration::from_secs(60);
    d.core_mut().turns.insert(
        hold_turn,
        Turn {
            model: hold_model,
            kind: TurnKind::HoldTurn,
            holds: false,
            own_generation: false,
            state: TurnState::Queued { at, deadline },
            error: None,
            session: None,
            prefix: String::new(),
            live: None,
        },
    );
    d.core_mut().queue.push_back(hold_turn);
    d.core_mut().holds.insert(
        hold_id,
        Hold {
            model: hold_model,
            holder: "worker".to_string(),
            pid: None,
            cards: BTreeSet::new(),
            state: HoldState::Booked,
            reason: None,
            turn: hold_turn,
            drain: None,
            until: None,
        },
    );
    d.core_mut().next_deadline = Some(d.now() + Duration::from_millis(50));
    d.assert_invariants();
    assert!(check(&mut d, &bound).is_empty(), "not while a hold stands");
    d.core_mut().holds.remove(&hold_id);
    d.core_mut().queue.clear();
    d.core_mut().turns.remove(&hold_turn);
    d.core_mut().next_deadline = None;
    d.assert_invariants();

    // Nothing stands: the idle check sleeps it.
    let e = check(&mut d, &bound);
    assert_eq!(started_of(&e, OpKind::Sleep).len(), 1);
}

/// The check period is a quarter of the idle bound clamped to 1..30 s, and it
/// arms the core's next deadline so the actor's `Tick` finds the next round
/// (F10: "the idle checks run every idle period").
///
/// Python: tests/test_sleep.py::IdleSleep (the `max(1, min(30, s / 4))` of
/// `start_idle_sleep` and `start_idle_unload`, `serve/service.py` L949, L1000)
#[test]
fn the_check_period_is_a_quarter_of_the_bound_within_one_and_thirty_seconds() {
    assert_eq!(sleep::idle_period(Duration::from_secs(100)), Duration::from_secs(25));
    assert_eq!(sleep::idle_period(Duration::from_secs(3600)), Duration::from_secs(30));
    assert_eq!(sleep::idle_period(Duration::from_secs(2)), Duration::from_secs(1));
    // The period keeps its fraction, as the Python's float division does
    // (`max(1.0, min(30.0, s / 4))`, serve/service.py L978): 5 s beats at
    // 1.25 s, not at a truncated 1 s, and a quarter below 1 s clamps up.
    assert_eq!(
        sleep::idle_period(Duration::from_secs(5)),
        Duration::from_secs_f64(1.25)
    );
    assert_eq!(sleep::idle_period(Duration::from_millis(2500)), Duration::from_secs(1));

    let mut d = driver();
    let _m = loaded_and_used(&mut d, "m");
    check(&mut d, &IdleBounds::sleep_after(Duration::from_secs(100)));
    assert_eq!(d.core().next_deadline, Some(d.now() + Duration::from_secs(25)));

    let mut d = driver();
    let _m = loaded_and_used(&mut d, "m");
    check(&mut d, &IdleBounds::unload_after(Duration::from_secs(400)));
    assert_eq!(d.core().next_deadline, Some(d.now() + Duration::from_secs(30)));

    let mut d = driver();
    let _m = loaded_and_used(&mut d, "m");
    check(
        &mut d,
        &IdleBounds::both(Duration::from_secs(100), Duration::from_secs(400)),
    );
    assert_eq!(d.core().next_deadline, Some(d.now() + Duration::from_secs(25)));

    // A model with nothing loaded arms no idle timer (the Python starts the
    // thread only for a live engine).
    let mut d = driver();
    let _m = cold(&mut d, "cold");
    check(
        &mut d,
        &IdleBounds::both(Duration::from_secs(100), Duration::from_secs(100)),
    );
    assert_eq!(d.core().next_deadline, None);
}

/// The interface's two bounds pick the two fates: a set `--idle-sleep` sleeps
/// the resident model, a set `--idle-unload` alone unloads it, and with both
/// set the model sleeps first and unloads once it is asleep (F10: the sleep
/// and the unload run as their own checks; the unload of a sleeping engine is
/// `test_unload_does_not_wake_it`'s port above).
///
/// Python: adapted: tests/test_sleep.py::IdleSleep - the choice is
/// `start_idle_sleep`/`start_idle_unload`, `serve/server.py` L777-779: the
/// sleep bound alone sleeps, the unload bound alone unloads.
#[test]
fn the_set_bounds_choose_sleep_or_unload() {
    // The unload bound alone: the resident model is unloaded, not slept.
    let mut d = driver();
    let m = loaded_and_used(&mut d, "m");
    d.advance(Duration::from_secs(3600));
    let e = check(&mut d, &IdleBounds::unload_after(Duration::from_secs(3600)));
    assert_eq!(started_of(&e, OpKind::Unload).len(), 1);
    assert_eq!(started_of(&e, OpKind::Sleep), Vec::new());
    assert_eq!(d.core().unloading, Some(m));
    assert!(matches!(replica_state(&d, m), ReplicaState::Unloading { .. }));

    // Both bounds: the sleep goes first; the engine is not unloaded.
    let mut d = driver();
    let m = loaded_and_used(&mut d, "m");
    d.advance(Duration::from_secs(3600));
    let e = check(
        &mut d,
        &IdleBounds::both(Duration::from_secs(3600), Duration::from_secs(3600)),
    );
    assert_eq!(started_of(&e, OpKind::Sleep).len(), 1);
    assert_eq!(started_of(&e, OpKind::Unload), Vec::new());
    assert!(matches!(replica_state(&d, m), ReplicaState::Sleeping { .. }));

    // No bound: nothing is ever idle-slept (the Python starts no thread).
    let mut d = driver();
    let _m = loaded_and_used(&mut d, "m");
    d.advance(Duration::from_secs(100_000));
    let e = check(&mut d, &IdleBounds::off());
    assert!(e.iter().all(|eff| !matches!(eff, Effect::StartOp { .. })));
    assert_eq!(d.core().next_deadline, None);
}

/// The two bounds run as the Python's TWO independent timers (the review's
/// HIGH): the sleep loop (`serve/service.py` L976-982) and the unload loop
/// (L1028-1035) each measure `elapsed < idle_for` against their OWN bound, so
/// the unload bound fires where the sleep bound is longer, a refused sleep
/// never holds the unload, and where both are due in one round the sleep goes
/// first and the unload of the now-asleep engine follows on a later round.
///
/// Python: adapted: tests/test_sleep.py::IdleSleep - the two threads of
/// `start_idle_unload`/`start_idle_sleep` (`serve/server.py` L803-804).
#[test]
fn the_two_bounds_run_as_two_independent_timers() {
    // The unload bound fires where the sleep bound is longer: idle past 60 s
    // but not past 3600 s - unloaded, never slept (the Python's unload thread
    // does not wait for the sleep thread's bound).
    let mut d = driver();
    let m = loaded_and_used(&mut d, "m");
    d.advance(Duration::from_secs(120));
    let e = check(
        &mut d,
        &IdleBounds::both(Duration::from_secs(3600), Duration::from_secs(60)),
    );
    assert_eq!(started_of(&e, OpKind::Unload).len(), 1);
    assert!(
        started_of(&e, OpKind::Sleep).is_empty(),
        "the longer sleep bound does not hold the unload"
    );
    assert_eq!(d.core().unloading, Some(m));

    // A refused sleep never holds the unload: the refusal stands on the sleep
    // (the round below asks no sleep), and the unload timer still fires.
    let mut d = driver();
    let m = loaded_and_used(&mut d, "m");
    let bounds = IdleBounds::both(Duration::from_secs(60), Duration::from_secs(60));
    d.advance(Duration::from_secs(60));
    let e = check(&mut d, &bounds);
    let refused = started_of(&e, OpKind::Sleep)[0];
    d.complete_op(refused, Ok(OpResult::Refused("RAM".to_string())));
    d.advance(Duration::from_secs(60));
    let e = check(&mut d, &bounds);
    assert!(started_of(&e, OpKind::Sleep).is_empty(), "the refusal stands");
    assert_eq!(
        started_of(&e, OpKind::Unload).len(),
        1,
        "the unload timer is its own, held by no refused sleep"
    );
    assert_eq!(d.core().unloading, Some(m));

    // Both due in one round: the sleep goes first; the unload of the
    // now-asleep engine follows on a later round (the
    // `test_unload_does_not_wake_it` shape above).
    let mut d = driver();
    let m = loaded_and_used(&mut d, "m");
    let bounds = IdleBounds::both(Duration::from_secs(60), Duration::from_secs(60));
    d.advance(Duration::from_secs(120));
    let e = check(&mut d, &bounds);
    assert_eq!(started_of(&e, OpKind::Sleep).len(), 1, "the sleep goes first");
    assert!(
        started_of(&e, OpKind::Unload).is_empty(),
        "the unload waits for the sleep to land"
    );
    let sleep_op = started_of(&e, OpKind::Sleep)[0];
    d.complete_op(sleep_op, Ok(OpResult::Done));
    assert!(matches!(
        replica_state(&d, m),
        ReplicaState::Asleep { external: false, .. }
    ));
    let e = check(&mut d, &bounds);
    assert_eq!(started_of(&e, OpKind::Unload).len(), 1, "the asleep engine unloads");
}

/// The idle bound is measured from the model's last request (stamped at the
/// grant): before the model has served nothing sleeps, the bound runs from the
/// grant, and a new request re-bases it.
///
/// Python: tests/test_sleep.py::IdleSleep::test_sleeps_when_idle_and_the_next_request_wakes_it
/// (the `sleep(idle_for=3600)` answering "busy" right after a chat) plus the
/// `last_request_at` bound of `Service.sleep`, `serve/service.py` L864.
#[test]
fn the_idle_bound_is_measured_from_the_last_request() {
    let mut d = driver();
    let m = loaded(&mut d, "m");
    let bound = IdleBounds::sleep_after(Duration::from_secs(3600));

    // Never served, and this `loaded` stands the engine up by hand rather than
    // through a load, so there is no last request to measure from: nothing
    // sleeps. (The `started_at` fallback - a model actually loaded but never
    // served idles from its load time - is 11b's report item (e), pinned by
    // `a_model_that_never_served_idles_from_its_load_time` below.)
    d.advance(Duration::from_secs(100_000));
    assert!(check(&mut d, &bound).is_empty(), "nothing is asked while busy");

    // The bound runs from the grant.
    let t = d.join(m);
    ended(&mut d, t);
    d.advance(Duration::from_secs(3599));
    assert!(check(&mut d, &bound).is_empty(), "one second short is not idle yet");
    d.advance(Duration::from_secs(1));
    let e = check(&mut d, &bound);
    assert_eq!(started_of(&e, OpKind::Sleep).len(), 1, "the bound ran out");
}

/// 11b's report item (d): the idle bounds come from the core's `Config`, not a
/// hand-built [`IdleBounds`]. `sleep::on_tick` reads `Config::idle_sleep` and
/// `idle_unload` - the server interface's `--idle-sleep`/`--idle-unload`,
/// `serve/service.py` L244-246 - and hands them to `idle_check`; `None` is the
/// Python's 0, so the check never runs.
///
/// Python: adapted: tests/test_sleep.py::IdleSleep - the bound values are the
/// interface's and ride in the core's `Config`; every other test in this file
/// hands `idle_check` its bounds, so this is the one that pins `on_tick` reading
/// them off the core.
#[test]
fn the_idle_bounds_come_from_the_core_config() {
    // The config says idle-sleep after 3600 s: a model idle that long is slept
    // on the Tick, with no bounds handed to `idle_check`.
    let mut d = Driver::new(Config {
        idle_sleep: Some(Duration::from_secs(3600)),
        ..Config::default()
    });
    let _m = loaded_and_used(&mut d, "m");
    let e = d.advance(Duration::from_secs(3600));
    assert_eq!(
        started_of(&e, OpKind::Sleep).len(),
        1,
        "the Tick's idle check read the sleep bound from the config"
    );

    // The default config carries no idle bound, so nothing is ever idle-slept
    // (the Python's 0: no thread is started).
    let mut plain = Driver::new(Config::default());
    let _m = loaded_and_used(&mut plain, "m");
    let e = plain.advance(Duration::from_secs(100_000));
    assert!(
        started_of(&e, OpKind::Sleep).is_empty(),
        "no bound in the config, no idle sleep"
    );
}

/// 11b's report item (e): a model that has never been requested idles from its
/// load time. `schedule::load_answered` stamps `last_request_at` when a load
/// succeeds and no request has stamped one - Python's `started_at` fallback,
/// `serve/service.py` L864 - so the idle bound has a base even for a model no
/// turn was ever granted for.
///
/// Python: adapted: tests/test_sleep.py::IdleSleep - the `started_at` fallback
/// of `Service.sleep`, L864. The request is unsubmitted before its load answers,
/// so the stamp is the load's and not the grant's (T7): with nothing current the
/// first request opens the load directly, and the unsubmitted turn leaves no
/// grant behind for the load's answer to fold into.
#[test]
fn a_model_that_never_served_idles_from_its_load_time() {
    let mut d = driver();
    let m = cold(&mut d, "m");
    let mark = d.mark();
    let turn = d.join(m);
    let load = started_of(d.effects_since(mark), OpKind::Load)
        .pop()
        .expect("the first request opened a load");
    // The turn leaves before the load answers, so no grant stamps the model.
    d.step(Event::Unsubmitted(turn));
    let at = d.now();
    d.complete_op(load, Ok(OpResult::Loaded { measured_mib: None }));
    assert_eq!(
        d.core().models.get(&m).expect("the model").last_request_at,
        Some(at),
        "the load did not stamp the never-requested model (11b's started_at fallback)"
    );
    d.assert_invariants();
}

/// A `/v1/load` turn (F9) granted on `m`'s up engine over a load the command
/// found under way on a second engine: the turn runs, holds nothing, answers
/// nothing of its own. The second engine's claim is the hand-built one
/// `core_driver.rs` builds (the `Loading` state carrying its op, the table its
/// record), withdrawn once the grant stands so the sleep check reads the single
/// engine the test opened.
fn load_turn_running_on(driver: &mut Driver, model: ModelId) -> TurnId {
    let loading = driver.core_mut().next_replica();
    let op = driver.core_mut().next_op();
    let generation = driver.core_mut().next_generation();
    driver.core_mut().replicas.insert(
        loading,
        Replica {
            model,
            state: ReplicaState::Loading {
                op,
                placement: None,
                generation,
                pid: None,
                kind: LoadKind::Weights,
            },
            ram_need: Need::Unmeasured,
            size_bytes: None,
            cards: Some(BTreeSet::from([1])),
        },
    );
    driver
        .core_mut()
        .models
        .get_mut(&model)
        .expect("the model")
        .replicas
        .push(loading);
    let deadline = driver.now() + OP_DEADLINE;
    driver.core_mut().ops.insert(
        op,
        Op {
            target: loading,
            kind: OpKind::Load,
            deadline,
        },
    );
    let turn = driver.core().next_turn();
    driver.step(Event::Load(Load { turn, model }));
    assert!(
        matches!(
            driver.core().turns.get(&turn),
            Some(entry) if matches!(entry.state, TurnState::Running { .. })
        ),
        "the `/v1/load` turn is granted on the up engine over the load under way (F9)"
    );
    assert_eq!(
        driver.core().running_by.get(&model).copied().unwrap_or(0),
        0,
        "a Load turn holds nothing, so no running total counts it (T1)"
    );
    driver.core_mut().ops.remove(&op);
    driver.core_mut().replicas.remove(&loading);
    driver
        .core_mut()
        .models
        .get_mut(&model)
        .expect("the model")
        .replicas
        .retain(|one| *one != loading);
    turn
}

/// The idle check must not sleep a resident model while a turn of it still
/// runs, even when that turn holds nothing and is therefore counted in no
/// running total (T1: a granted `/v1/load` turn): sleeping the engine takes the
/// replica out of `Resident` under a `Running` turn, which is the invariant
/// `RunningTurnNotResident`. Once the turn has ended and the bound is past, the
/// sleep opens.
///
/// Python: `serve/router.py` idle sleep - the `Service._take_turn` fifo of the
/// model (`serve/service.py` L710-716), which every ending waits on: `sleep`
/// answers `busy` while a turn holds the fifo (L846-847).
///
/// was a running preload until Q11(b); a granted Load turn is the hold-nothing
/// running turn now.
#[test]
fn nothing_sleeps_under_a_running_turn_that_holds_nothing() {
    let mut d = driver();
    let m = loaded(&mut d, "m");
    // A `/v1/load` turn of the resident: granted on its up engine, it runs
    // there and holds nothing, so the running totals say nothing is running.
    let turn = load_turn_running_on(&mut d, m);

    // Idle past the sleep bound while the turn still runs: no sleep opens.
    let bound = IdleBounds::sleep_after(Duration::from_secs(3600));
    d.advance(Duration::from_secs(3600));
    let e = check(&mut d, &bound);
    assert!(
        started_of(&e, OpKind::Sleep).is_empty(),
        "the idle check slept a model under a running turn"
    );
    assert!(
        matches!(replica_state(&d, m), ReplicaState::Resident { .. }),
        "the engine stays resident under the running turn"
    );

    // The turn's `RequestEnded` runs the pass; the bound is still past, so the
    // next round sleeps it.
    ended(&mut d, turn);
    let e = check(&mut d, &bound);
    assert_eq!(
        started_of(&e, OpKind::Sleep).len(),
        1,
        "the sleep opens once the running turn has ended"
    );
}

/// A loaded model that served once and was then put to sleep by the idle
/// check (the shared opening of the wake tests).
fn asleep_after_one_request(driver: &mut Driver) -> ModelId {
    let m = loaded_and_used(driver, "m");
    let bound = IdleBounds::sleep_after(Duration::from_secs(3600));
    driver.advance(Duration::from_secs(3600));
    let e = check(driver, &bound);
    let sleep_op = started_of(&e, OpKind::Sleep)[0];
    driver.complete_op(sleep_op, Ok(OpResult::Done));
    assert!(matches!(replica_state(driver, m), ReplicaState::Asleep { .. }));
    m
}

/// The review's H2: with `co-resident` on, an idle sleep of a resident that is
/// NOT `current` still wakes for its own queued request. The wake is not gated
/// on `current` (Python: `Service.ensure_loaded`, `serve/service.py` L718-728:
/// the request grants and wakes the engine it names, whatever else stands
/// resident), and the pass waits for it - `schedule::restartable_head` leaves an
/// asleep replica to the sleep module - so a wake gated on `current` wedges the
/// request until `QUEUE_DEADLINE`.
#[test]
fn the_idle_sleep_of_a_non_current_resident_wakes_for_its_request() {
    let mut d = Driver::new(Config {
        co_resident: true,
        ..Config::default()
    });
    // Two residents: A `current`, B resident beside it (T9, T13 step 2).
    let a = register(&mut d, "a", Some(4242));
    let b = register(&mut d, "b", Some(4343));
    d.core_mut().current = Some(a);
    // A keeps a running turn, so the round's idle check sleeps B alone (A's own
    // `idle_blocked` is the running turn, rule T7's counters).
    d.join(a);
    let tb = d.join(b);
    ended(&mut d, tb);

    let bound = IdleBounds::sleep_after(Duration::from_secs(3600));
    d.advance(Duration::from_secs(3600));
    let e = check(&mut d, &bound);
    let sleeps = started_of(&e, OpKind::Sleep);
    assert_eq!(sleeps.len(), 1, "only B is idle past the bound");
    let rb = engine(&d, b);
    assert_eq!(started(&e)[0].1, rb, "the one slept is B's engine");
    d.complete_op(sleeps[0], Ok(OpResult::Done));
    assert!(matches!(replica_state(&d, b), ReplicaState::Asleep { .. }));

    // A request for B: no `Resident` replica to grant on, so it queues, and the
    // pass waits for the sleep module's wake (the head is a resident whose
    // engine is asleep).
    let t2 = d.join(b);
    assert!(
        matches!(d.core().turns.get(&t2), Some(entry) if matches!(entry.state, TurnState::Queued { .. })),
        "the request for the sleeping engine queues"
    );

    // The worker's beat: the wake of B - not of `current` - starts.
    let e = d.advance_to_next_deadline();
    let wakes = started_of(&e, OpKind::WakeFromSleep);
    assert_eq!(
        wakes.len(),
        1,
        "the request for the non-current resident wakes it (the review's H2)"
    );
    assert_eq!(started(&e)[0].1, rb, "the wake is on B's engine");
    let e = d.complete_op(wakes[0], Ok(OpResult::Done));
    assert_eq!(granted(&e), vec![t2], "and the queued turn is then granted");
    ended(&mut d, t2);
    d.assert_invariants();
}

/// A pool of `n` resident engines (P1): the model with `pool = true` and `n`
/// replicas, all `Resident`, `current` and resident-listed - what a finished
/// pool load leaves behind (`start_pool_with`'s shape).
fn pool_resident(driver: &mut Driver, name: &str, n: usize) -> ModelId {
    let model = driver.core_mut().next_model();
    let mut replicas = Vec::new();
    for _ in 0..n {
        let replica = driver.core_mut().next_replica();
        let generation = driver.core_mut().next_generation();
        driver.core_mut().replicas.insert(
            replica,
            Replica {
                model,
                state: ReplicaState::Resident {
                    placement: None,
                    generation,
                    // two engines may not claim one pid (invariant): one per replica.
                    pid: Some(u32::try_from(replica.0).expect("a small pid").saturating_add(5000)),
                    draining: None,
                    drain_deadline: None,
                },
                ram_need: Need::Unmeasured,
                size_bytes: None,
                cards: None,
            },
        );
        replicas.push(replica);
    }
    let mut entry = Model::new(name.to_string(), replicas, Vec::new());
    entry.pool = true;
    driver.core_mut().models.insert(model, entry);
    driver.core_mut().residents.push(model);
    driver.core_mut().current = Some(model);
    model
}

/// The review's M4: the idle check applies to a pool too. The Python installs the
/// idle threads on an unplaced model's replicas (`replicas[:1] if placed else
/// replicas`, `serve/server.py` L777-779), so a pool's engines sleep and unload
/// like any other model's; skipping `entry.pool` left a pool server's replicas
/// resident and serving for ever, holding RAM (and VRAM under idle sleep).
#[test]
fn an_idle_pool_is_slept() {
    let mut d = Driver::new(Config {
        co_resident: true,
        ..Config::default()
    });
    let p = pool_resident(&mut d, "p", 2);
    // The pool served once, so its idle bound has a base (rule T7).
    let turn = d.join(p);
    ended(&mut d, turn);

    let bound = IdleBounds::sleep_after(Duration::from_secs(3600));
    d.advance(Duration::from_secs(3600));
    let e = check(&mut d, &bound);
    let sleeps = started_of(&e, OpKind::Sleep);
    assert_eq!(
        sleeps.len(),
        2,
        "both engines of the idle pool sleep (the review's M4): {e:?}"
    );
    for (op, replica, kind) in started(&e) {
        assert_eq!(kind, OpKind::Sleep);
        let state = d.core().replicas.get(&replica).expect("the engine").state.clone();
        assert!(
            matches!(state, ReplicaState::Sleeping { .. }),
            "the engine carries its sleep: {state:?}"
        );
        d.complete_op(op, Ok(OpResult::Done));
    }
    for replica in d.core().models.get(&p).expect("the model").replicas.clone() {
        assert!(
            matches!(
                d.core().replicas.get(&replica).expect("the engine").state,
                ReplicaState::Asleep { external: false, .. }
            ),
            "the engine is asleep"
        );
    }
    d.assert_invariants();
}
