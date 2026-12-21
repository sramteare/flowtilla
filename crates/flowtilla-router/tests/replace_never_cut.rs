//! A re-place NEVER ends an engine while that model has a running turn:
//! drain, shrink and grow all wait for the turn to finish, and the turn
//! completes with its own result. The helpers are copied from
//! `tests/replace_drain.rs` (D over `[0, 1]` and `[0]`) and
//! `tests/replace_shrink.rs` (M over `[0, 1]` and `[1]`).

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::collections::BTreeSet;
use std::time::Duration;

use flowtilla_router::core::state::{Config, Model, Placement, ReplaceKind, Replica};
use flowtilla_router::core::types::{
    Card, Effect, Event, ModelId, Need, OpId, OpKind, OpResult, PlacementId, ReplicaId, ReplicaState, Reserve, TurnId,
    TurnState, Unload,
};
use flowtilla_router::driver::Driver;

/// The tests' config: co-resident ON, the grace `grace` and the drain
/// switch `drain`.
fn config(grace: Option<Duration>, drain: bool) -> Config {
    Config {
        co_resident: true,
        replace_grace: grace,
        replace_drain: drain,
        ..Config::default()
    }
}

/// Write a model with its one replica and, for each card set of `on`, one
/// placement in the group `groups` gives it (copied from the sibling tests).
fn add(
    driver: &mut Driver,
    name: &str,
    own: Option<Card>,
    on: &[&[Card]],
    groups: Option<&[usize]>,
) -> (ModelId, Vec<PlacementId>) {
    let core = driver.core_mut();
    let model = core.next_model();
    let replica = core.next_replica();
    core.replicas.insert(
        replica,
        Replica {
            cards: own.map(|card| BTreeSet::from([card])),
            model,
            ram_need: Need::Unmeasured,
            size_bytes: None,
            state: ReplicaState::Cold,
        },
    );
    let mut placements: Vec<PlacementId> = Vec::new();
    for (index, set) in on.iter().enumerate() {
        let placement = core.next_placement();
        core.placements.insert(
            placement,
            Placement {
                cards: Some(set.iter().copied().collect()),
                gpu_mode: None,
                group: groups.map_or(index, |group| group[index]),
            },
        );
        placements.push(placement);
    }
    core.models
        .insert(model, Model::new(name.to_string(), vec![replica], placements.clone()));
    (model, placements)
}

/// The model's first engine, the primary (P1).
fn engine(driver: &Driver, model: ModelId) -> ReplicaId {
    driver.core().models[&model].replicas[0]
}

/// The ops the core started and that are still unanswered, oldest first.
fn started_ops(driver: &Driver) -> Vec<(OpId, OpKind)> {
    let core = driver.core();
    driver
        .effects()
        .iter()
        .filter_map(|effect| {
            let Effect::StartOp { op, kind, .. } = effect else {
                return None;
            };
            Some((*op, *kind))
        })
        .filter(|(op, _)| core.ops.contains_key(op))
        .collect()
}

/// Answer every open op as the actor would: an ending ends, a load loads.
fn answer_open(driver: &mut Driver) {
    loop {
        let Some((op, kind)) = started_ops(driver).first().copied() else {
            return;
        };
        let result = match kind {
            OpKind::Unload => Ok(OpResult::Done),
            OpKind::Load => Ok(OpResult::Loaded { measured_mib: None }),
            OpKind::Park | OpKind::Evict | OpKind::Sleep | OpKind::WakeFromSleep => {
                panic!("the pass opened {kind:?}, which no rule of this task answers")
            }
        };
        driver.complete_op(op, result);
    }
}

/// One chat request end to end.
fn chat(driver: &mut Driver, model: ModelId) -> TurnId {
    let turn = driver.join(model);
    answer_open(driver);
    request_ended(driver, turn);
    turn
}

/// The engine released a running request.
fn request_ended(driver: &mut Driver, turn: TurnId) {
    let &TurnState::Running { replica, generation } = &driver.core().turns[&turn].state else {
        panic!("turn {turn:?} is not running");
    };
    driver.step(Event::RequestEnded {
        turn,
        replica,
        generation,
        summary: None,
    });
}

/// The unload transaction driven for real.
fn unload(driver: &mut Driver, model: ModelId) {
    driver.step(Event::Unload(Unload {
        model,
        replica: None,
        idle_for: None,
        started_at: None,
    }));
    for (op, _) in started_ops(driver) {
        driver.complete_op(op, Ok(OpResult::Done));
    }
    driver.assert_invariants();
}

/// The placement the model's engine stands on, as the books read it.
fn active(driver: &Driver, model: ModelId) -> Option<PlacementId> {
    driver.core().models.get(&model).and_then(|entry| entry.active)
}

/// The turn's state, as the books read it.
fn turn_state(driver: &Driver, turn: TurnId) -> TurnState {
    driver.core().turns[&turn].state.clone()
}

/// True where an Unload op was started for the model's engine.
fn unload_started(driver: &Driver, model: ModelId) -> bool {
    let replica = engine(driver, model);
    driver.effects().iter().any(|effect| {
        matches!(
            effect,
            Effect::StartOp {
                replica: at,
                kind: OpKind::Unload,
                ..
            } if *at == replica
        )
    })
}

/// True where any effect since `mark` ends `model`'s engine: an Unload or
/// Evict op for its replica, or a Kill.
fn ending_since(driver: &Driver, mark: usize, model: ModelId) -> bool {
    let replica = engine(driver, model);
    driver.effects_since(mark).iter().any(|effect| {
        matches!(effect, Effect::Kill { .. })
            || matches!(
                effect,
                Effect::StartOp {
                    replica: at,
                    kind: OpKind::Unload | OpKind::Evict,
                    ..
                } if *at == replica
            )
    })
}

/// How many log lines since `mark` are exactly `line`.
fn logged_exact_since(driver: &Driver, mark: usize, line: &str) -> usize {
    driver
        .effects_since(mark)
        .iter()
        .filter(|effect| matches!(effect, Effect::Log { line: at } if at == line))
        .count()
}

/// The drain setup of `tests/replace_drain.rs`: Q resident on card 1 first,
/// then D - which lands on `[0]` because `[0, 1]` clashes with Q - then Q
/// unloads, so `[0, 1]` is free and D stands on the less preferred placement.
fn drain_setup() -> (Driver, ModelId, Vec<PlacementId>, ModelId) {
    let mut driver = Driver::new(config(Some(Duration::from_secs(60)), true));
    let (q, _) = add(&mut driver, "Q", Some(1), &[], None);
    let (d, d_placements) = add(&mut driver, "D", None, &[&[0, 1], &[0]], Some(&[0, 1]));
    chat(&mut driver, q);
    chat(&mut driver, d);
    unload(&mut driver, q);
    assert_eq!(active(&driver, d), Some(d_placements[1]), "D stands on [0]");
    (driver, d, d_placements, q)
}

/// The shrink setup of `tests/replace_shrink.rs`: M split over `[0, 1]`
/// (group 0) and `[1]` (group 1), Y on `[0]` alone.
fn shrink_setup() -> (Driver, ModelId, Vec<PlacementId>, ModelId) {
    let mut driver = Driver::new(config(Some(Duration::from_secs(60)), false));
    let (m, m_placements) = add(&mut driver, "M", None, &[&[0, 1], &[1]], Some(&[0, 1]));
    let (y, _) = add(&mut driver, "Y", None, &[&[0]], None);
    (driver, m, m_placements, y)
}

/// A reserve for `cards` in the name of "someone".
fn reserve(driver: &mut Driver, cards: Vec<Card>) {
    let turn = driver.core_mut().next_turn();
    driver.step(Event::Reserve(Reserve {
        cards,
        holder: "someone".to_string(),
        pid: None,
        turn,
    }));
}

/// Pins: a draining model with a running turn is never ended across several
/// ticks; the Unload appears only after the turn ends, and the turn ends
/// `Left`, with its own result.
#[test]
fn drain_never_ends_engine_while_turn_runs() {
    let (mut driver, d, d_placements, _q) = drain_setup();
    let running = driver.join(d);
    assert!(
        matches!(turn_state(&driver, running), TurnState::Running { .. }),
        "D's first turn runs"
    );
    assert_eq!(
        driver.core().replacing.get(&d),
        Some(&ReplaceKind::Drain),
        "D drains while busy"
    );
    let mark = driver.mark();
    for _ in 0..5 {
        driver.step(Event::Tick);
    }
    assert!(
        !ending_since(&driver, mark, d),
        "no Unload/Evict/Kill for D while its turn runs"
    );
    assert!(!unload_started(&driver, d), "the drain ends nothing yet");
    assert_eq!(
        driver.core().replacing.get(&d),
        Some(&ReplaceKind::Drain),
        "the drain still stands while the turn runs"
    );
    assert!(
        matches!(turn_state(&driver, running), TurnState::Running { .. }),
        "the running turn is still running"
    );
    let before_end = driver.mark();
    request_ended(&mut driver, running);
    assert!(
        matches!(turn_state(&driver, running), TurnState::Left),
        "the running turn completes with its own result, not an error"
    );
    assert!(
        ending_since(&driver, before_end, d),
        "the Unload appears only after the turn ends"
    );
    assert!(unload_started(&driver, d), "the grow ending opens an Unload for D");
    answer_open(&mut driver);
    assert_eq!(active(&driver, d), Some(d_placements[0]), "D reloads on [0, 1]");
    assert!(driver.core().replacing.is_empty(), "the re-place is done");
    driver.assert_invariants();
}

/// Pins: a model marked for shrink (a reserve taking card 0) with a running
/// turn is never ended until the turn ends; the turn completes normally and
/// the model then shrinks to `[1]`.
#[test]
fn shrink_never_ends_engine_while_turn_runs() {
    let (mut driver, m, m_placements, _y) = shrink_setup();
    chat(&mut driver, m);
    assert_eq!(active(&driver, m), Some(m_placements[0]), "M alone lands on [0,1]");
    let running = driver.join(m);
    assert!(
        matches!(turn_state(&driver, running), TurnState::Running { .. }),
        "M's turn runs"
    );
    let mark = driver.mark();
    reserve(&mut driver, vec![0]);
    assert_eq!(
        driver.core().replacing.get(&m),
        Some(&ReplaceKind::Shrink),
        "M is marked for shrink"
    );
    assert_eq!(
        logged_exact_since(
            &driver,
            mark,
            "[server] M: will reload on placement 2 of 2 once it is ended (shrink)"
        ),
        1,
        "the shrink line is logged once when marked"
    );
    assert!(
        !ending_since(&driver, mark, m),
        "no Unload/Evict/Kill for M while its turn runs"
    );
    for _ in 0..3 {
        driver.step(Event::Tick);
    }
    assert!(
        !ending_since(&driver, mark, m),
        "still no ending for M while its turn runs"
    );
    assert_eq!(
        driver.core().replacing.get(&m),
        Some(&ReplaceKind::Shrink),
        "the shrink mark still stands"
    );
    request_ended(&mut driver, running);
    assert!(
        matches!(turn_state(&driver, running), TurnState::Left),
        "the running turn completes normally"
    );
    answer_open(&mut driver);
    assert!(driver.core().residents.contains(&m), "M is resident again");
    assert_eq!(active(&driver, m), Some(m_placements[1]), "M shrunk to [1]");
    assert!(driver.core().replacing.is_empty(), "the re-place is done");
    driver.assert_invariants();
}

/// Pins: an idle-grace grow never starts while a turn runs - a turn arriving
/// during the grace stops it.
#[test]
fn grow_never_starts_while_turn_runs() {
    let mut driver = Driver::new(config(Some(Duration::from_secs(60)), false));
    let (x, _) = add(&mut driver, "X", Some(0), &[], None);
    let (m, m_placements) = add(&mut driver, "M", None, &[&[0, 1], &[1]], Some(&[0, 1]));
    chat(&mut driver, x);
    chat(&mut driver, m);
    unload(&mut driver, x);
    assert_eq!(active(&driver, m), Some(m_placements[1]), "M stands on [1]");
    driver.advance(Duration::from_secs(59));
    assert!(!unload_started(&driver, m), "no ending before the grace runs out");
    let running = driver.join(m);
    assert!(
        matches!(turn_state(&driver, running), TurnState::Running { .. }),
        "the arriving turn runs"
    );
    let mark = driver.mark();
    // Past the grace measured from the arrival too: only the running turn
    // holds the grow back now.
    driver.advance(Duration::from_secs(61));
    assert!(
        !ending_since(&driver, mark, m),
        "no Unload/Evict/Kill for M while its turn runs"
    );
    assert!(!unload_started(&driver, m), "the grow never started");
    assert!(driver.core().replacing.is_empty(), "no re-place is under way");
    assert!(
        matches!(turn_state(&driver, running), TurnState::Running { .. }),
        "the turn is still running past the grace"
    );
    request_ended(&mut driver, running);
    assert!(
        matches!(turn_state(&driver, running), TurnState::Left),
        "the turn completes normally"
    );
    driver.assert_invariants();
}

/// Pins: a swap's unload of a model marked for shrink logs the `(shrink)`
/// line exactly once across many ticks while the unload runs (a queued turn
/// for the model is present), and after the unload answers the model
/// reloads on the smaller placement.
#[test]
fn shrink_line_logged_once_while_swap_unload_runs() {
    let (mut driver, m, m_placements, y) = shrink_setup();
    chat(&mut driver, m);
    assert_eq!(active(&driver, m), Some(m_placements[0]), "M alone lands on [0,1]");
    let mark = driver.mark();
    let _y_turn = driver.join(y);
    assert_eq!(
        driver.core().replacing.get(&m),
        Some(&ReplaceKind::Shrink),
        "the swap marks M for shrink"
    );
    assert!(unload_started(&driver, m), "the swap opened an Unload for M");
    let m_turn = driver.join(m);
    assert!(
        matches!(turn_state(&driver, m_turn), TurnState::Queued { .. }),
        "a turn for M queues while its unload runs"
    );
    for _ in 0..5 {
        driver.step(Event::Tick);
    }
    assert_eq!(
        driver.core().replacing.get(&m),
        Some(&ReplaceKind::Shrink),
        "the shrink entry survives the unload it waits for"
    );
    assert_eq!(
        logged_exact_since(
            &driver,
            mark,
            "[server] M: will reload on placement 2 of 2 once it is ended (shrink)"
        ),
        1,
        "the (shrink) line is logged exactly once, not on every tick"
    );
    answer_open(&mut driver);
    assert!(driver.core().residents.contains(&y), "Y is resident");
    assert!(driver.core().residents.contains(&m), "M is resident again");
    assert_eq!(active(&driver, m), Some(m_placements[1]), "M shrunk to [1]");
    assert!(driver.core().replacing.is_empty(), "the re-place is done");
    assert_eq!(
        logged_exact_since(
            &driver,
            mark,
            "[server] M: will reload on placement 2 of 2 once it is ended (shrink)"
        ),
        1,
        "still exactly one (shrink) line after the unload answers"
    );
    assert!(
        matches!(turn_state(&driver, m_turn), TurnState::Running { .. })
            || matches!(turn_state(&driver, m_turn), TurnState::Left),
        "M's queued turn is granted, not failed"
    );
    if matches!(turn_state(&driver, m_turn), TurnState::Running { .. }) {
        request_ended(&mut driver, m_turn);
        assert!(matches!(turn_state(&driver, m_turn), TurnState::Left));
    }
    driver.assert_invariants();
}
