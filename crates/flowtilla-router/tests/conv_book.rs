//! The cached-conversation-token book at Core level (P6.5, step B): a
//! `RequestEnded` with a summary books the request's slot on its replica,
//! data only - nothing decides on the book yet.
//!
//! The tests drive a real load through `Driver`, the way `tests/swap.rs`
//! does, and read `Core::conv_tokens`. `Core::cached_tokens`' generation
//! filtering is unit-tested in `src/schedule/conv_book.rs`; these tests pin
//! what `record` books through events.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::collections::BTreeMap;

use flowtilla_router::core::state::{Config, ConvBook};
use flowtilla_router::core::types::{
    Effect, Event, Generation, ModelId, OpId, OpKind, OpResult, ReplicaId, ReplicaState, TurnId, TurnState, Unload,
};
use flowtilla_router::driver::Driver;
use flowtilla_router::records::RequestSummary;

mod common;

use common::{cold_replica, registered_model};

fn driver() -> Driver {
    Driver::new(Config::default())
}

fn cold(driver: &mut Driver, name: &str) -> ModelId {
    let model = driver.core_mut().next_model();
    let replica = cold_replica(driver.core_mut(), model, None);
    registered_model(driver.core_mut(), name, model, vec![replica], Vec::new())
}

fn engine(driver: &Driver, model: ModelId) -> ReplicaId {
    driver
        .core()
        .models
        .get(&model)
        .and_then(|entry| entry.replicas.first().copied())
        .expect("the model has an engine")
}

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

/// Carry the swap under way to its end (as in `tests/swap.rs`).
fn finish_swap(driver: &mut Driver, mark: usize) {
    let ending = op_of(driver.effects_since(mark), OpKind::Unload).expect("the swap opened an ending");
    driver.complete_op(ending, Ok(OpResult::Done));
    let load = op_of(driver.effects_since(mark), OpKind::Load).expect("the load follows the ending");
    driver.complete_op(load, Ok(OpResult::Loaded { measured_mib: None }));
}

/// Load `model` through the core and return its granted turn, still running.
fn load(driver: &mut Driver, model: ModelId) -> TurnId {
    let mark = driver.mark();
    let turn = driver.join(model);
    if op_of(driver.effects_since(mark), OpKind::Unload).is_some() {
        finish_swap(driver, mark);
    } else {
        let op = op_of(driver.effects_since(mark), OpKind::Load).expect("the swap opened a load");
        driver.complete_op(op, Ok(OpResult::Loaded { measured_mib: None }));
    }
    turn
}

/// End a running turn with a summary carrying `slot`, `prompt` and `output`.
fn end_with_summary(driver: &mut Driver, turn: TurnId, slot: Option<u32>, prompt: u32, output: u32) {
    let (replica, generation) = match &driver.core().turns.get(&turn).expect("the turn").state {
        TurnState::Running { replica, generation } => (*replica, *generation),
        TurnState::Queued { .. } | TurnState::Failed | TurnState::Left => {
            panic!("turn {turn:?} is not running")
        }
    };
    driver.step(Event::RequestEnded {
        turn,
        replica,
        generation,
        summary: Some(Box::new(RequestSummary {
            slot,
            prompt_tokens: prompt,
            output_tokens: output,
            ..RequestSummary::default()
        })),
    });
}

/// End a running turn with no summary.
fn end_without_summary(driver: &mut Driver, turn: TurnId) {
    let (replica, generation) = match &driver.core().turns.get(&turn).expect("the turn").state {
        TurnState::Running { replica, generation } => (*replica, *generation),
        TurnState::Queued { .. } | TurnState::Failed | TurnState::Left => {
            panic!("turn {turn:?} is not running")
        }
    };
    driver.step(Event::RequestEnded {
        turn,
        replica,
        generation,
        summary: None,
    });
}

/// The current generation of `model`'s engine (it must be resident).
fn current_generation(driver: &Driver, model: ModelId) -> Generation {
    match &driver.core().replicas[&engine(driver, model)].state {
        ReplicaState::Resident { generation, .. } => *generation,
        other @ (ReplicaState::Cold
        | ReplicaState::Loading { .. }
        | ReplicaState::Parked { .. }
        | ReplicaState::Asleep { .. }
        | ReplicaState::Waking { .. }
        | ReplicaState::Parking { .. }
        | ReplicaState::Sleeping { .. }
        | ReplicaState::Unloading { .. }
        | ReplicaState::Exiting { .. }
        | ReplicaState::Killing { .. }
        | ReplicaState::Stuck { .. }) => panic!("the engine is {other:?}, not resident"),
    }
}

/// The book of `model`'s engine, if one stands.
fn book(driver: &Driver, model: ModelId) -> Option<&ConvBook> {
    driver.core().conv_tokens.get(&engine(driver, model))
}

/// Unload `model` through the core and answer its ending.
fn unload(driver: &mut Driver, model: ModelId) {
    let effects = driver.step(Event::Unload(Unload {
        model,
        replica: None,
        idle_for: None,
        started_at: None,
    }));
    let ending = op_of(&effects, OpKind::Unload).expect("the unload opened an ending");
    driver.complete_op(ending, Ok(OpResult::Done));
}

/// Branch: a request ending with a slot books `prompt + output` for it.
#[test]
fn a_request_ending_with_a_slot_books_its_tokens() {
    let mut driver = driver();
    let a = cold(&mut driver, "A");
    let turn = load(&mut driver, a);
    end_with_summary(&mut driver, turn, Some(1), 100, 20);
    let book = book(&driver, a).expect("the request booked a slot");
    assert_eq!(book.slots, BTreeMap::from([(1, 120)]), "slot 1 holds 100 + 20");
    assert_eq!(
        book.generation,
        current_generation(&driver, a),
        "the book belongs to the engine's generation"
    );
    driver.assert_invariants();
}

/// Branch: a second request on the same slot overwrites, not adds.
#[test]
fn a_second_request_on_the_same_slot_overwrites() {
    let mut driver = driver();
    let a = cold(&mut driver, "A");
    let first = load(&mut driver, a);
    end_with_summary(&mut driver, first, Some(1), 100, 20);
    let second = driver.join(a);
    end_with_summary(&mut driver, second, Some(1), 50, 5);
    assert_eq!(
        book(&driver, a).expect("the book stands").slots,
        BTreeMap::from([(1, 55)]),
        "the slot now holds the second conversation: 50 + 5, not 175"
    );
    driver.assert_invariants();
}

/// Branch: two slots add up (each keeps its own last conversation).
#[test]
fn two_slots_each_keep_their_last_conversation() {
    let mut driver = driver();
    let a = cold(&mut driver, "A");
    let first = load(&mut driver, a);
    end_with_summary(&mut driver, first, Some(1), 100, 20);
    let second = driver.join(a);
    end_with_summary(&mut driver, second, Some(2), 10, 5);
    assert_eq!(
        book(&driver, a).expect("the book stands").slots,
        BTreeMap::from([(1, 120), (2, 15)])
    );
    driver.assert_invariants();
}

/// Branch: a summary with `slot: None` records nothing.
#[test]
fn a_summary_without_a_slot_records_nothing() {
    let mut driver = driver();
    let a = cold(&mut driver, "A");
    let turn = load(&mut driver, a);
    end_with_summary(&mut driver, turn, None, 100, 20);
    assert!(driver.core().conv_tokens.is_empty(), "no slot, no book");
    driver.assert_invariants();
}

/// Branch: no summary records nothing.
#[test]
fn no_summary_records_nothing() {
    let mut driver = driver();
    let a = cold(&mut driver, "A");
    let turn = load(&mut driver, a);
    end_without_summary(&mut driver, turn);
    assert!(driver.core().conv_tokens.is_empty());
    driver.assert_invariants();
}

/// Branch: a stale lease (wrong generation in `RequestEnded`) records
/// nothing, and the turn still runs to its real end.
#[test]
fn a_stale_lease_records_nothing() {
    let mut driver = driver();
    let a = cold(&mut driver, "A");
    let turn = load(&mut driver, a);
    let (replica, generation) = match &driver.core().turns.get(&turn).expect("the turn").state {
        TurnState::Running { replica, generation } => (*replica, *generation),
        TurnState::Queued { .. } | TurnState::Failed | TurnState::Left => panic!("not running"),
    };
    driver.step(Event::RequestEnded {
        turn,
        replica,
        generation: Generation(generation.0 + 1),
        summary: Some(Box::new(RequestSummary {
            slot: Some(1),
            prompt_tokens: 100,
            output_tokens: 20,
            ..RequestSummary::default()
        })),
    });
    assert!(driver.core().conv_tokens.is_empty(), "a stale lease books nothing");
    assert!(
        matches!(
            driver.core().turns.get(&turn).map(|entry| &entry.state),
            Some(TurnState::Running { .. })
        ),
        "the stale lease ends no turn"
    );
    end_with_summary(&mut driver, turn, Some(1), 100, 20);
    assert_eq!(
        book(&driver, a).expect("the real end books").slots,
        BTreeMap::from([(1, 120)])
    );
    driver.assert_invariants();
}

/// Branch: after the engine is unloaded the replica has no current
/// generation, so the old book counts 0 (`cached_tokens` unit test pins
/// the 0; here the replica is `Cold` and the book stands unread).
#[test]
fn an_unloaded_engine_has_no_current_generation() {
    let mut driver = driver();
    let a = cold(&mut driver, "A");
    let turn = load(&mut driver, a);
    end_with_summary(&mut driver, turn, Some(1), 100, 20);
    assert_eq!(book(&driver, a).expect("booked").slots, BTreeMap::from([(1, 120)]));
    unload(&mut driver, a);
    assert_eq!(
        driver.core().replicas[&engine(&driver, a)].state,
        ReplicaState::Cold,
        "the engine is down: no current generation"
    );
    assert!(book(&driver, a).is_some(), "unloading does not clear the book");
    driver.assert_invariants();
}

/// Branch: after a reload (new generation) the old book counts 0, and the
/// first new request starts a fresh book.
#[test]
fn a_reload_starts_a_fresh_book() {
    let mut driver = driver();
    let a = cold(&mut driver, "A");
    let turn = load(&mut driver, a);
    end_with_summary(&mut driver, turn, Some(1), 100, 20);
    let first_generation = book(&driver, a).expect("booked").generation;
    unload(&mut driver, a);
    let reloaded = load(&mut driver, a);
    assert_ne!(
        book(&driver, a).expect("the old book stands").generation,
        current_generation(&driver, a),
        "the old book belongs to the previous generation"
    );
    assert_eq!(first_generation, book(&driver, a).expect("old book").generation);
    end_with_summary(&mut driver, reloaded, Some(1), 30, 2);
    let book = book(&driver, a).expect("the new book stands");
    assert_eq!(
        book.generation,
        current_generation(&driver, a),
        "the new book belongs to the new generation"
    );
    assert_eq!(
        book.slots,
        BTreeMap::from([(1, 32)]),
        "the first new request starts a fresh book, not the old 120"
    );
    driver.assert_invariants();
}

/// Branch: two models - each replica's book holds only its own requests.
#[test]
fn two_models_book_only_their_own_replicas() {
    let mut driver = driver();
    let a = cold(&mut driver, "A");
    let b = cold(&mut driver, "B");
    let first = load(&mut driver, a);
    end_with_summary(&mut driver, first, Some(1), 100, 20);
    let mark = driver.mark();
    let second = driver.join(b);
    finish_swap(&mut driver, mark);
    end_with_summary(&mut driver, second, Some(0), 10, 5);
    assert_eq!(
        book(&driver, a).expect("A's book").slots,
        BTreeMap::from([(1, 120)]),
        "A's replica holds only A's request"
    );
    assert_eq!(
        book(&driver, b).expect("B's book").slots,
        BTreeMap::from([(0, 15)]),
        "B's replica holds only B's request"
    );
    assert_eq!(driver.core().conv_tokens.len(), 2);
    driver.assert_invariants();
}
