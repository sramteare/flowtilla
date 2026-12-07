//! The Core-level test driver: an ordered script of events with clock jumps,
//! and the smoke test the interface task is accepted on.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::unchecked_time_subtraction,
    clippy::unwrap_used
)]

use std::collections::BTreeSet;
use std::time::Duration;

use flowtilla_router::core::state::{Model, Placement, Replica};
use flowtilla_router::core::types::{
    Effect, Generation, LoadKind, ModelId, Need, Op, OpId, OpKind, ReplicaId, ReplicaState, Turn, TurnId, TurnKind,
    TurnState,
};

use flowtilla_router::core::state::Config;
use flowtilla_router::core::types::{Event, OpResult, Outcome};
use flowtilla_router::driver::Driver;

/// Python: adapted: no Python test drives an empty core; this pins the
/// interface the later batches build on (`docs/plan.md` §6, task I-A).
#[test]
fn join_on_an_empty_core_returns_no_effects_and_holds_the_invariants() {
    let mut driver = Driver::new(Config::default());
    let model = driver.core_mut().next_model();
    let turn = driver.join(model);
    assert_eq!(driver.effects().len(), 0, "{:?}", driver.effects());
    assert_eq!(turn, TurnId(1));
    driver.assert_invariants();
}

/// Python: adapted: the worker's wait is a `Tick` in Rust (rule T13); an empty
/// core ticks without an effect and stays sound.
#[test]
fn a_tick_on_an_empty_core_returns_no_effects() {
    let mut driver = Driver::new(Config::default());
    let before = driver.mark();
    let effects = driver.advance(Duration::from_millis(50));
    assert_eq!(effects.len(), 0, "{effects:?}");
    assert_eq!(driver.effects_since(before).len(), 0);
    driver.assert_invariants();
}

/// Python: adapted: a stale `OpDone` is logged and ignored (design.md §4.1);
/// an op that is not in the table changes no state and is only logged.
#[test]
fn a_complete_op_for_an_unknown_op_is_logged_and_ignored() {
    let mut driver = Driver::new(Config::default());
    let effects = driver.complete_op(OpId(7), Ok(OpResult::Done));
    assert_eq!(effects.len(), 1, "{effects:?}");
    assert!(matches!(effects[0], Effect::Log { .. }), "{:?}", effects[0]);
    assert_eq!(driver.core().ops.len(), 0);
    driver.assert_invariants();
}

/// Python: adapted: `docs/plan.md` §6 task I-A ("scripts are ordered lists of
/// events with clock jumps"); the log keeps every effect in order.
#[test]
fn the_driver_logs_every_effect_in_order() {
    let mut driver = Driver::new(Config::default());
    let model = driver.core_mut().next_model();
    driver.join(model);
    driver.advance(Duration::from_secs(1));
    driver.complete_op(
        OpId(7),
        Err(Outcome::EngineDied {
            message: "gone".to_string(),
        }),
    );
    // The three steps log one effect each: the stale op of the last step.
    assert_eq!(driver.effects().len(), 1, "{:?}", driver.effects());
    assert_eq!(driver.mark(), 1);
    assert_eq!(driver.effects_since(0).len(), 1);
    assert_eq!(driver.effects_since(1).len(), 0);
}

/// Python: adapted: the driver's clock is a base plus an offset, so a script's
/// jumps are exact and reproducible (`docs/plan.md` §6, task I-A).
#[test]
fn the_clock_moves_only_when_the_driver_advances() {
    let mut driver = Driver::new(Config::default());
    let first = driver.now();
    driver.step(Event::Tick);
    assert_eq!(driver.now(), first);
    driver.advance(Duration::from_secs(2));
    assert!(driver.now() > first);
    assert_eq!(driver.now() - first, Duration::from_secs(2));
}

/// M5: a request that ended on a generation the replica has left is a stale
/// lease and is logged and ignored, so 5a cannot be handed a lease of an older
/// generation (`docs/design.md` §3.2).
#[test]
fn m5_a_request_ended_on_an_older_generation_is_ignored() {
    let mut driver = Driver::new(Config::default());
    let (model, replica) = resident(&mut driver);
    let generation = flowtilla_router::core::transitions::replica_generation(
        &driver.core().replicas.get(&replica).expect("the replica").state,
    )
    .expect("the replica is at a generation");
    let turn = running(driver.core_mut(), model, replica, generation);
    driver.core_mut().running = 1;
    driver.core_mut().running_by.insert(model, 1);
    driver.core_mut().in_flight.insert(replica, 1);
    let stale = next_generation(driver.core_mut());
    driver.step(Event::RequestEnded {
        turn,
        replica,
        generation: stale,
    });
    let logged = driver
        .effects()
        .iter()
        .filter(|effect| matches!(effect, Effect::Log { .. }))
        .count();
    assert_eq!(logged, 1, "{:?}", driver.effects());
    driver.step(Event::RequestEnded {
        turn,
        replica,
        generation,
    });
    let logged = driver
        .effects()
        .iter()
        .filter(|effect| matches!(effect, Effect::Log { .. }))
        .count();
    assert_eq!(logged, 1, "{:?}", driver.effects());
}

/// A model resident on no cards, with one replica at a fresh generation.
fn resident(driver: &mut Driver) -> (ModelId, ReplicaId) {
    let core = driver.core_mut();
    let model = core.next_model();
    let replica = core.next_replica();
    let generation = core.next_generation();
    let placement = core.next_placement();
    core.placements.insert(
        placement,
        Placement {
            group: 0,
            cards: Some(BTreeSet::from([0u32])),
            gpu_mode: None,
        },
    );
    core.replicas.insert(
        replica,
        Replica {
            model,
            state: ReplicaState::Resident {
                placement: Some(placement),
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
    core.models.insert(
        model,
        Model {
            name: "m".to_string(),
            pool: false,
            replicas: vec![replica],
            placements: vec![placement],
            active: Some(placement),
            external_sleep: false,
            last_request_at: None,
            sleep_refused_at: None,
        },
    );
    core.residents.push(model);
    core.current = Some(model);
    (model, replica)
}

/// A turn granted to `replica` on `generation`.
fn running(
    core: &mut flowtilla_router::core::state::Core,
    model: ModelId,
    replica: ReplicaId,
    generation: Generation,
) -> TurnId {
    let turn = core.next_turn();
    core.turns.insert(
        turn,
        Turn {
            model,
            kind: TurnKind::Request,
            holds: true,
            own_generation: true,
            state: TurnState::Running { replica, generation },
            error: None,
            session: None,
            prefix: String::new(),
        },
    );
    turn
}

/// The next generation of the core's shared source.
fn next_generation(core: &mut flowtilla_router::core::state::Core) -> Generation {
    core.next_generation()
}

/// H1: the `Tick` step "op deadlines" fails an op that ran out its bound: the
/// actor is asked to kill the process, the replica stops carrying the op and
/// the run is logged (design.md §4.1: "Ops carry never-reused ids and
/// deadlines").
#[test]
fn h1_a_tick_fails_an_op_whose_deadline_passed() {
    let mut driver = Driver::new(Config::default());
    let (_model, replica) = resident(&mut driver);
    let generation = driver.core().ids().next_generation();
    let op = driver.core_mut().next_op();
    let passed = driver.now() - Duration::from_secs(1);
    {
        let core = driver.core_mut();
        core.replicas.get_mut(&replica).expect("the replica").state = ReplicaState::Loading {
            op,
            placement: None,
            generation,
            pid: Some(4242),
            kind: LoadKind::Weights,
        };
        core.ops.insert(
            op,
            Op {
                target: replica,
                kind: OpKind::Load,
                deadline: passed,
            },
        );
    }
    driver.assert_invariants();
    let effects = driver.advance(Duration::from_secs(1));
    assert!(
        effects
            .iter()
            .any(|effect| matches!(effect, Effect::Kill { pid: 4242 })),
        "{effects:?}"
    );
    assert!(
        effects.iter().any(|effect| matches!(effect, Effect::Log { .. })),
        "{effects:?}"
    );
    assert_eq!(driver.core().ops.len(), 0);
    driver.assert_invariants();
}

/// M11: a jump delivers the core's deadline as a `Tick` where it falls, not
/// only at the end: a 3 s jump must not skip the 100 ms park retry or the 1 s
/// `HOLD_ANSWER_S` ordering the Python tests depend on (rules R2.3, R2.5, S7).
#[test]
fn m11_advance_ticks_at_every_deadline_up_to_the_target() {
    let mut driver = Driver::new(Config::default());
    let start = driver.now();
    driver.core_mut().next_deadline = Some(start + Duration::from_millis(100));
    driver.advance(Duration::from_secs(3));
    assert_eq!(driver.steps(), 2, "{:?}", driver.effects());
    assert_eq!(driver.now(), start + Duration::from_secs(3));
    driver.assert_invariants();
}

/// M11: a script can step to the core's next deadline and no further.
#[test]
fn m11_advance_to_the_next_deadline_lands_on_it() {
    let mut driver = Driver::new(Config::default());
    let start = driver.now();
    let target = start + Duration::from_millis(100);
    driver.core_mut().next_deadline = Some(target);
    driver.advance_to_next_deadline();
    assert_eq!(driver.now(), target);
    assert_eq!(driver.steps(), 1);
    driver.assert_invariants();
}

/// M11: with nothing armed a jump is one `Tick` at the target, as before.
#[test]
fn m11_a_jump_with_no_deadline_armed_is_one_tick() {
    let mut driver = Driver::new(Config::default());
    let start = driver.now();
    driver.advance(Duration::from_secs(3));
    assert_eq!(driver.steps(), 1, "{:?}", driver.effects());
    assert_eq!(driver.now(), start + Duration::from_secs(3));
}

/// Python: adapted: the fuzz bounds, `serve/tests/test_router_fuzz.py`
/// L196-210 (`docs/design-rules-cards-ram.md` §6). They are harness bounds, so
/// they sit with the test driver and not among the router's rules.
#[test]
fn the_fuzz_bounds_are_the_ones_the_python_uses() {
    assert_eq!(flowtilla_router::driver::FUZZ_SEEDS, 50);
    assert_eq!(flowtilla_router::driver::FUZZ_CHAT_S, Duration::from_secs(10));
    assert_eq!(flowtilla_router::driver::FUZZ_CARDS_POST_S, Duration::from_secs(2));
    assert_eq!(flowtilla_router::driver::FUZZ_SETTLE_S, Duration::from_secs(4));
    assert_eq!(flowtilla_router::driver::FUZZ_THREAD_S, Duration::from_secs(15));
    assert_eq!(flowtilla_router::driver::FUZZ_FINAL_S, Duration::from_secs(10));
    assert_eq!(flowtilla_router::driver::FUZZ_CARDS, 2);
}
