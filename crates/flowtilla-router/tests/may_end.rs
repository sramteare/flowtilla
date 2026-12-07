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

use flowtilla_router::core::state::Config;
use flowtilla_router::core::transitions::{may_end, may_end_model};
use flowtilla_router::core::types::{Event, ModelId, Preload, ReplicaState, TurnState};
use flowtilla_router::driver::Driver;

mod common;

use common::{cards, resident};

/// A driver over a new core: the router's own defaults, co-resident off (T3).
fn driver() -> Driver {
    Driver::new(Config::default())
}

/// A granted preload turn runs on its engine and holds nothing (T1, F8), so no
/// running total counts it - yet the gate reads it: ending the engine under it
/// would take the replica out of `Resident` under a `Running` turn
/// (`RunningTurnNotResident`).
#[test]
fn a_running_preload_blocks_the_end() {
    let mut driver = driver();
    let (model, replica) = resident(driver.core_mut(), "m", cards(&[0]));
    let turn = driver.core().next_turn();
    driver.step(Event::Preload(Preload { turn, model }));
    assert!(
        matches!(
            driver.core().turns.get(&turn),
            Some(entry) if matches!(entry.state, TurnState::Running { .. })
        ),
        "the resident's engine is up: the preload is granted"
    );
    assert_eq!(
        driver.core().running_by.get(&model).copied().unwrap_or(0),
        0,
        "a preload turn holds nothing, so no running total counts it"
    );
    assert!(
        !may_end(driver.core(), replica),
        "a running preload blocks the end of its engine"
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
/// holds a running turn (a preload included), and true once none does. A model
/// the core does not know - a hold's stand-in (R2.1) - has no engine, so there
/// is nothing to wait for and it may be ended.
#[test]
fn the_model_gate_reads_every_engine_of_the_model() {
    let mut driver = driver();
    let (model, _replica) = resident(driver.core_mut(), "m", cards(&[0]));
    let turn = driver.core().next_turn();
    driver.step(Event::Preload(Preload { turn, model }));
    assert!(
        !may_end_model(driver.core(), model),
        "a running preload on the model's engine holds the model's end"
    );
    driver.step(Event::Leave(turn));
    assert!(
        may_end_model(driver.core(), model),
        "with the preload gone the model may be ended"
    );
    assert!(
        may_end_model(driver.core(), ModelId(999)),
        "a model the core does not know has no engine to wait for"
    );
}
