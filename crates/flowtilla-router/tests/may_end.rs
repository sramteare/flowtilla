//! A4's one gate (design.md §8, plan §3): `may_end` - whether a replica may be
//! ended now. A granted preload or `/v1/load` turn holds nothing (T1, F8/F9) and
//! is counted in no running total, yet it runs on its engine, so the gate reads
//! every running turn on the replica, preload turns included; an op standing on
//! it (M9: one live op per replica) holds the end too. The four copies this
//! replaces are listed in the task's report; the four earlier fixes' regression
//! tests (`fuzz_regressions`, `idle_sleep`, `failed_loads`) are the behavioural
//! proof the gate is asked on every path.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::collections::BTreeSet;

use flowtilla_router::bounds::OP_DEADLINE;
use flowtilla_router::core::state::{Config, Replica};
use flowtilla_router::core::transitions::{may_end, may_end_model};
use flowtilla_router::core::types::{
    Event, Load, LoadKind, ModelId, Need, Op, OpKind, ReplicaId, ReplicaState, TurnId, TurnState,
};
use flowtilla_router::driver::Driver;

mod common;

use common::{cards, resident};

/// A driver over a new core: the router's own defaults, co-resident off (T3).
fn driver() -> Driver {
    Driver::new(Config::default())
}

/// A granted `/v1/load` turn (F9) runs on the model's up engine over a load
/// still under way on its second engine, and holds nothing (T1), so no running
/// total counts it - yet the gate reads it: ending the engine under it would
/// take the replica out of `Resident` under a `Running` turn
/// (`RunningTurnNotResident`).
///
/// The loading second engine is the hand-built claim `core_driver.rs` builds
/// (the `Loading` state carrying its op, the table its record); it is withdrawn
/// once the grant stands, leaving the single engine the gate is asked on.
///
/// returns the running turn and the engine it runs on.
fn load_turn_running_on(driver: &mut Driver, model: ModelId, replica: ReplicaId) -> TurnId {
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
            // off the card the gate is asked on (card 0 is the resident's).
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
            Some(entry) if matches!(entry.state, TurnState::Running { replica: at, .. } if at == replica)
        ),
        "the `/v1/load` turn is granted on the up engine over the load under way (F9)"
    );
    assert_eq!(
        driver.core().running_by.get(&model).copied().unwrap_or(0),
        0,
        "a Load turn holds nothing, so no running total counts it (T1)"
    );
    // Withdraw the load under way: what remains is the one engine the gate
    // reads, with a running turn on it that holds nothing.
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

/// A granted `/v1/load` turn runs on its engine and holds nothing (T1, F9), so
/// no running total counts it - yet the gate reads it: ending the engine under
/// it would take the replica out of `Resident` under a `Running` turn
/// (`RunningTurnNotResident`).
///
/// was a running preload until Q11(b); a granted Load turn is the hold-nothing
/// running turn now.
#[test]
fn a_running_load_turn_blocks_the_end() {
    let mut driver = driver();
    let (model, replica) = resident(driver.core_mut(), "m", cards(&[0]));
    load_turn_running_on(&mut driver, model, replica);
    assert!(
        !may_end(driver.core(), replica),
        "a running `/v1/load` turn blocks the end of its engine"
    );
}

/// A granted request turn runs on its engine (T7): the gate reads it too, and
/// the running total counts it as well.
#[test]
fn a_running_request_blocks_the_end() {
    let mut driver = driver();
    let (model, replica) = resident(driver.core_mut(), "m", cards(&[0]));
    let turn = driver.join(model);
    assert!(
        matches!(
            driver.core().turns.get(&turn),
            Some(entry) if matches!(entry.state, TurnState::Running { .. })
        ),
        "the resident's engine is up: the request is granted"
    );
    assert!(
        !may_end(driver.core(), replica),
        "a running request blocks the end of its engine"
    );
}

/// Nothing runs and no op stands: the engine may be ended.
#[test]
fn nothing_running_leaves_the_end_open() {
    let mut driver = driver();
    let (_model, replica) = resident(driver.core_mut(), "m", cards(&[0]));
    assert!(may_end(driver.core(), replica), "a quiet engine may be ended");
}

/// An op standing on the replica holds the end too (M9: one live op per
/// replica): the gate is the drain's `ending` read, op and turn together.
#[test]
fn an_op_standing_blocks_the_end() {
    let mut driver = driver();
    let (_model, replica) = resident(driver.core_mut(), "m", cards(&[0]));
    let op = driver.core().next_op();
    let generation = driver.core().next_generation();
    if let Some(entry) = driver.core_mut().replicas.get_mut(&replica) {
        entry.state = ReplicaState::Unloading {
            op,
            placement: None,
            generation,
            pid: Some(4242),
        };
    }
    assert!(
        !may_end(driver.core(), replica),
        "an op standing on the replica blocks the end"
    );
}

/// The model-level read of the gate: it is false while any engine of the model
/// holds a running turn (a hold-nothing one included), and true once none does.
/// A model the core does not know - a hold's stand-in (R2.1) - has no engine, so
/// there is nothing to wait for and it may be ended.
///
/// was a running preload until Q11(b); a granted Load turn is the hold-nothing
/// running turn now.
#[test]
fn the_model_gate_reads_every_engine_of_the_model() {
    let mut driver = driver();
    let (model, replica) = resident(driver.core_mut(), "m", cards(&[0]));
    let turn = load_turn_running_on(&mut driver, model, replica);
    assert!(
        !may_end_model(driver.core(), model),
        "a running `/v1/load` turn on the model's engine holds the model's end"
    );
    driver.step(Event::Leave(turn));
    assert!(
        may_end_model(driver.core(), model),
        "with the running turn gone the model may be ended"
    );
    assert!(
        may_end_model(driver.core(), ModelId(999)),
        "a model the core does not know has no engine to wait for"
    );
}
