//! The Core-level test driver: an ordered script of events with clock jumps,
//! and the smoke test the interface task is accepted on.

#![allow(clippy::doc_markdown, clippy::expect_used, clippy::unwrap_used)]

use std::time::Duration;

use flowtilla_router::core::state::Config;
use flowtilla_router::core::types::{Event, OpId, OpResult, Outcome, TurnId};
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
/// with the stubs an unknown op changes nothing.
#[test]
fn a_complete_op_on_an_empty_core_returns_no_effects() {
    let mut driver = Driver::new(Config::default());
    let effects = driver.complete_op(OpId(7), Ok(OpResult::Done));
    assert_eq!(effects.len(), 0, "{effects:?}");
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
    assert_eq!(driver.effects().len(), 0);
    assert_eq!(driver.mark(), 0);
    assert_eq!(driver.effects_since(0).len(), 0);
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
