//! P6.9 cold-start split lifecycle: D starts split over `[0, 1]`, shrinks
//! to `[0]` when the coder C takes card 1, then drains back to the split
//! while busy once C leaves. The helpers are copied, in shortened form,
//! from `tests/replace_drain.rs`; the split `gpu_mode` setup follows
//! `tests/placements.rs::split_then_any_on_the_live_deepseek_shape`.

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

use flowtilla_config::placements::GpuMode;
use flowtilla_router::core::state::{Config, Model, Placement, ReplaceKind, Replica};
use flowtilla_router::core::types::{
    Card, Effect, Event, ModelId, Need, OpId, OpKind, OpResult, PlacementId, ReplicaId, ReplicaState, TurnId,
    TurnState, Unload,
};
use flowtilla_router::driver::Driver;

/// The lifecycle config: co-resident, a 60 s grace, the drain switch as given.
fn cfg(drain: bool) -> Config {
    Config {
        co_resident: true,
        replace_grace: Some(Duration::from_secs(60)),
        replace_drain: drain,
        ..Config::default()
    }
}

/// Write a model with its one replica and one placement per card set of `on`.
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
    let mut placements = Vec::new();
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

/// The model's first engine.
fn engine(driver: &Driver, model: ModelId) -> ReplicaId {
    driver.core().models[&model].replicas[0]
}

/// Unanswered started ops, oldest first.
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

/// Answer every open op: an ending ends, a load loads.
fn answer_open(driver: &mut Driver) {
    while let Some((op, kind)) = started_ops(driver).first().copied() {
        let result = match kind {
            OpKind::Unload => Ok(OpResult::Done),
            OpKind::Load => Ok(OpResult::Loaded { measured_mib: None }),
            OpKind::Park | OpKind::Evict | OpKind::Sleep | OpKind::WakeFromSleep => {
                panic!("the pass opened {kind:?}, which this lifecycle does not answer")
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

/// The placement the model's engine stands on.
fn active(driver: &Driver, model: ModelId) -> Option<PlacementId> {
    driver.core().models.get(&model).and_then(|entry| entry.active)
}

/// The turn's state.
fn turn_state(driver: &Driver, turn: TurnId) -> TurnState {
    driver.core().turns[&turn].state.clone()
}

/// True where a log line contains `needle`.
fn logged(driver: &Driver, needle: &str) -> bool {
    driver
        .effects()
        .iter()
        .any(|effect| matches!(effect, Effect::Log { line } if line.contains(needle)))
}

/// How many log lines contain `needle`.
fn logged_count(driver: &Driver, needle: &str) -> usize {
    driver
        .effects()
        .iter()
        .filter(|effect| matches!(effect, Effect::Log { line } if line.contains(needle)))
        .count()
}

/// How many log lines since `mark` are exactly `line`.
fn logged_exact_since(driver: &Driver, mark: usize, line: &str) -> usize {
    driver
        .effects_since(mark)
        .iter()
        .filter(|effect| matches!(effect, Effect::Log { line: at } if at == line))
        .count()
}

/// True where an Unload op was started for the model's engine since `mark`.
fn unload_started_since(driver: &Driver, mark: usize, model: ModelId) -> bool {
    let replica = engine(driver, model);
    driver.effects_since(mark).iter().any(|effect| {
        matches!(
            effect,
            Effect::StartOp { replica: at, kind: OpKind::Unload, .. } if *at == replica
        )
    })
}

/// Every turn in `turns` ended `Left` - none failed, queued or still running.
fn assert_all_left(driver: &Driver, turns: &[TurnId]) {
    for &turn in turns {
        assert!(
            !matches!(turn_state(driver, turn), TurnState::Failed),
            "turn {turn:?} failed"
        );
        assert!(
            matches!(turn_state(driver, turn), TurnState::Left),
            "turn {turn:?} did not end left: {:?}",
            turn_state(driver, turn)
        );
    }
}

/// D split over `[0, 1]` (group 0) then `[0]` (group 1); C on `[1]` alone.
fn setup(drain: bool) -> (Driver, ModelId, Vec<PlacementId>, ModelId, Vec<PlacementId>) {
    let mut driver = Driver::new(cfg(drain));
    let (d, d_placements) = add(&mut driver, "D", None, &[&[0, 1], &[0]], Some(&[0, 1]));
    driver
        .core_mut()
        .placements
        .get_mut(&d_placements[0])
        .expect("the split placement")
        .gpu_mode = Some(GpuMode::Split);
    let (c, c_placements) = add(&mut driver, "C", None, &[&[1]], None);
    (driver, d, d_placements, c, c_placements)
}

/// Phase (a): a cold D loads split over both cards and its turn completes.
fn cold_start(driver: &mut Driver, d: ModelId, d_placements: &[PlacementId]) -> TurnId {
    let turn = chat(driver, d);
    assert_eq!(active(driver, d), Some(d_placements[0]), "D loads on the split");
    assert_eq!(
        driver.core().replicas[&engine(driver, d)].cards,
        Some(BTreeSet::from([0, 1])),
        "the split engine stands on both cards"
    );
    assert_eq!(
        driver.core().placements[&d_placements[0]].gpu_mode,
        Some(GpuMode::Split),
        "placement 0 is the split"
    );
    assert!(!driver.core().models[&d].pool, "a split placement is not a pool");
    assert_eq!(driver.core().models[&d].replicas.len(), 1, "one engine for the split");
    assert!(driver.core().residents.contains(&d), "D is resident");
    assert!(
        logged(driver, "[server] D on cards [0, 1] (placement 1 of 2, free)"),
        "the load takes the first group's split"
    );
    assert!(
        matches!(turn_state(driver, turn), TurnState::Left),
        "the cold turn completes"
    );
    turn
}

/// Phase (b): T1 runs on the split, C arrives for card 1, D shrinks to
/// `[0]` once T1 ends. Returns the two turns, both ended `Left`.
fn shrink_to_card_zero(
    driver: &mut Driver,
    d: ModelId,
    d_placements: &[PlacementId],
    c: ModelId,
    c_placements: &[PlacementId],
) -> (TurnId, TurnId) {
    let t1 = driver.join(d);
    assert!(
        matches!(turn_state(driver, t1), TurnState::Running { .. }),
        "T1 runs on the split"
    );
    let mark = driver.mark();
    let c_turn = driver.join(c);
    assert!(
        matches!(turn_state(driver, c_turn), TurnState::Queued { .. }),
        "C queues for card 1"
    );
    // The swap that would end D waits for T1 (T13 step 5e), so no shrink
    // mark and no ending yet: D still stands split and T1 still runs.
    assert!(driver.core().replacing.is_empty(), "no shrink mark while T1 runs");
    assert!(
        !unload_started_since(driver, mark, d),
        "D's engine is not ended while T1 runs"
    );
    assert_eq!(active(driver, d), Some(d_placements[0]), "D still stands split");
    for _ in 0..3 {
        driver.step(Event::Tick);
    }
    assert!(!unload_started_since(driver, mark, d), "still no ending while T1 runs");
    assert!(
        matches!(turn_state(driver, t1), TurnState::Running { .. }),
        "T1 still runs"
    );
    request_ended(driver, t1);
    assert!(
        matches!(turn_state(driver, t1), TurnState::Left),
        "T1 completes with its own result"
    );
    // T1's end opens the swap, and the pass after it marks the shrink.
    assert_eq!(
        driver.core().replacing.get(&d),
        Some(&ReplaceKind::Shrink),
        "D is marked for shrink once T1 ends"
    );
    assert_eq!(
        logged_exact_since(
            driver,
            mark,
            "[server] D: will reload on placement 2 of 2 once it is ended (shrink)"
        ),
        1,
        "the (shrink) line is logged once"
    );
    assert!(
        unload_started_since(driver, mark, d),
        "the swap ends D's engine now that T1 has ended"
    );
    answer_open(driver);
    assert_eq!(
        logged_count(
            driver,
            "[server] D: will reload on placement 2 of 2 once it is ended (shrink)"
        ),
        1,
        "the (shrink) line is still logged once after the reload"
    );
    assert!(driver.core().residents.contains(&d), "D is resident again");
    assert_eq!(active(driver, d), Some(d_placements[1]), "D reloads on [0]");
    assert_eq!(
        driver.core().replicas[&engine(driver, d)].cards,
        Some(BTreeSet::from([0])),
        "D's engine stands on card 0"
    );
    assert!(driver.core().residents.contains(&c), "C is resident");
    assert_eq!(active(driver, c), Some(c_placements[0]), "C loads on card 1");
    assert!(driver.core().replacing.is_empty(), "the shrink is done");
    assert!(
        matches!(turn_state(driver, c_turn), TurnState::Running { .. }),
        "C's turn is granted"
    );
    request_ended(driver, c_turn);
    assert!(
        matches!(turn_state(driver, c_turn), TurnState::Left),
        "C's turn completes"
    );
    (t1, c_turn)
}

/// Phase (c) up to the unload: T2 runs on card 0, then C leaves. Returns
/// the two turns; the caller joins T3 and asserts the drain-specific state.
fn busy_then_unload_c(driver: &mut Driver, d: ModelId, c: ModelId) -> TurnId {
    let t2 = driver.join(d);
    assert!(
        matches!(turn_state(driver, t2), TurnState::Running { .. }),
        "T2 runs on card 0"
    );
    unload(driver, c);
    assert!(!driver.core().residents.contains(&c), "C has left");
    t2
}

/// Pins: with both cards free, a cold D loads on placement 0 (cards
/// `[0, 1]`, gpu-mode split) and the turn completes.
#[test]
fn a_cold_deepseek_starts_split_when_both_cards_are_free() {
    let (mut driver, d, d_placements, _c, _c_placements) = setup(true);
    let turn = cold_start(&mut driver, d, &d_placements);
    assert_all_left(&driver, &[turn]);
    driver.assert_invariants();
}

/// Pins: cold split, shrink to `[0]` when C takes card 1, then drain back
/// to the split while D is busy once C leaves.
#[test]
fn the_lifecycle_cold_split_then_shrink_then_drain_back() {
    let (mut driver, d, d_placements, c, c_placements) = setup(true);
    let mut turns: Vec<TurnId> = Vec::new();

    // (a) Cold start: D loads on the split, as in the test above.
    turns.push(cold_start(&mut driver, d, &d_placements));

    // (b) T1 runs; C arrives for card 1; D shrinks to [0] once T1 ends.
    let (t1, c_turn) = shrink_to_card_zero(&mut driver, d, &d_placements, c, &c_placements);
    turns.extend([t1, c_turn]);
    assert_all_left(&driver, &[t1, c_turn]);
    assert_eq!(active(&driver, d), Some(d_placements[1]), "D stands on [0]");

    // (c) D busy again on card 0; C leaves, the drain starts; T3 is held.
    let t2 = busy_then_unload_c(&mut driver, d, c);
    turns.push(t2);
    assert_eq!(
        driver.core().replacing.get(&d),
        Some(&ReplaceKind::Drain),
        "the drain starts when C leaves"
    );
    assert_eq!(
        logged_count(&driver, "[server] D: draining to re-place from placement 2 to 1 of 2"),
        1,
        "the drain line names the move from [0] to [0, 1]"
    );
    assert!(started_ops(&driver).is_empty(), "the drain ends nothing yet");
    assert_eq!(active(&driver, d), Some(d_placements[1]), "D still stands on [0]");
    let t3 = driver.join(d);
    turns.push(t3);
    assert!(
        matches!(turn_state(&driver, t3), TurnState::Queued { .. }),
        "T3 is held while T2 runs"
    );
    assert!(
        matches!(turn_state(&driver, t2), TurnState::Running { .. }),
        "T2 still runs"
    );
    let mark = driver.mark();
    request_ended(&mut driver, t2);
    assert!(matches!(turn_state(&driver, t2), TurnState::Left), "T2 completes");
    assert_eq!(
        driver.core().replacing.get(&d),
        Some(&ReplaceKind::Grow),
        "T2's end turns the drain into a grow"
    );
    assert!(
        unload_started_since(&driver, mark, d),
        "the grow ending opens an Unload for D"
    );
    assert!(
        logged(&driver, "[server] D: re-placing from placement 2 to 1 of 2 (grow)"),
        "the drain's end logs the grow line"
    );
    assert!(
        matches!(turn_state(&driver, t3), TurnState::Queued { .. }),
        "T3 stays held until D reloads"
    );
    answer_open(&mut driver);
    assert!(driver.core().residents.contains(&d), "D is resident again");
    assert_eq!(active(&driver, d), Some(d_placements[0]), "D reloads on the split");
    assert_eq!(
        driver.core().replicas[&engine(&driver, d)].cards,
        Some(BTreeSet::from([0, 1])),
        "D's engine stands on both cards again"
    );
    assert!(driver.core().replacing.is_empty(), "the drain is done");
    assert!(
        matches!(turn_state(&driver, t3), TurnState::Running { .. }),
        "T3 is granted after the reload"
    );
    request_ended(&mut driver, t3);
    assert!(matches!(turn_state(&driver, t3), TurnState::Left), "T3 completes");

    // (d) Every turn submitted for D and C ended completed, none failed.
    assert_eq!(turns.len(), 5, "five turns were submitted: cold, T1, C, T2, T3");
    assert_all_left(&driver, &turns);
    assert_eq!(active(&driver, d), Some(d_placements[0]), "D ends on placement 0");
    driver.assert_invariants();
}

/// Pins: with the drain off, the same cold-split and shrink still happen,
/// but after C leaves D stays on `[0]` while busy and its turns are granted.
#[test]
fn with_the_drain_off_d_stays_on_card_zero_while_busy() {
    let (mut driver, d, d_placements, c, c_placements) = setup(false);
    let mut turns: Vec<TurnId> = Vec::new();

    // (a) Cold start on the split.
    turns.push(cold_start(&mut driver, d, &d_placements));

    // (b) Shrink to [0] when C takes card 1.
    let (t1, c_turn) = shrink_to_card_zero(&mut driver, d, &d_placements, c, &c_placements);
    turns.extend([t1, c_turn]);

    // (c) C leaves while T2 runs: no drain, D stays on [0], T3 is granted.
    let t2 = busy_then_unload_c(&mut driver, d, c);
    turns.push(t2);
    assert!(driver.core().replacing.is_empty(), "no re-place with the drain off");
    assert!(
        !logged(&driver, "draining to re-place"),
        "no drain line with the switch off"
    );
    assert_eq!(active(&driver, d), Some(d_placements[1]), "D stays on [0]");
    let t3 = driver.join(d);
    turns.push(t3);
    assert!(
        matches!(turn_state(&driver, t3), TurnState::Running { .. }),
        "T3 is granted as today, on [0]"
    );
    request_ended(&mut driver, t2);
    request_ended(&mut driver, t3);
    assert_eq!(active(&driver, d), Some(d_placements[1]), "D stays on [0] while busy");
    assert!(driver.core().replacing.is_empty(), "nothing is re-placing");
    assert_eq!(turns.len(), 5, "five turns were submitted: cold, T1, C, T2, T3");
    assert_all_left(&driver, &turns);
    driver.assert_invariants();
}
