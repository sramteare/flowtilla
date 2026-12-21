//! Grow-evict router tests: a busy grower can drain toward an earlier,
//! larger placement by evicting idle resident models one at a time.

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
    Card, Effect, Event, ModelId, Need, OpId, OpKind, OpResult, Outcome, PlacementId, ReplicaId, ReplicaState,
    SwapNote, TurnId, TurnState, Unload,
};
use flowtilla_router::driver::Driver;

fn config(evict: bool) -> Config {
    Config {
        co_resident: true,
        replace_grace: Some(Duration::from_secs(60)),
        replace_drain: true,
        grow_evict_idle: evict,
        ..Config::default()
    }
}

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

fn engine(driver: &Driver, model: ModelId) -> ReplicaId {
    driver.core().models[&model].replicas[0]
}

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

fn started_unload_op(driver: &Driver, model: ModelId) -> Option<OpId> {
    let replica = engine(driver, model);
    started_ops(driver).into_iter().find_map(|(op, kind)| {
        if kind != OpKind::Unload {
            return None;
        }
        driver
            .effects()
            .iter()
            .any(|effect| {
                matches!(
                    effect,
                    Effect::StartOp {
                        op: at,
                        replica: at_replica,
                        ..
                    } if at == &op && *at_replica == replica
                )
            })
            .then_some(op)
    })
}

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

fn chat(driver: &mut Driver, model: ModelId) -> TurnId {
    let turn = driver.join(model);
    answer_open(driver);
    request_ended(driver, turn);
    turn
}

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

fn active(driver: &Driver, model: ModelId) -> Option<PlacementId> {
    driver.core().models.get(&model).and_then(|entry| entry.active)
}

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

fn state(driver: &Driver, turn: TurnId) -> TurnState {
    driver.core().turns[&turn].state.clone()
}

fn logged(driver: &Driver, needle: &str) -> bool {
    driver
        .effects()
        .iter()
        .any(|effect| matches!(effect, Effect::Log { line } if line.contains(needle)))
}

fn logged_count(driver: &Driver, needle: &str) -> usize {
    driver
        .effects()
        .iter()
        .filter(|effect| matches!(effect, Effect::Log { line } if line.contains(needle)))
        .count()
}

/// The swap notes (W3) among the driver's effects, in order.
fn notes(effects: &[Effect]) -> Vec<SwapNote> {
    effects
        .iter()
        .filter_map(|effect| {
            if let Effect::SwapNote(note) = effect {
                Some(note.clone())
            } else {
                None
            }
        })
        .collect()
}

fn setup(evict: bool) -> (Driver, ModelId, Vec<PlacementId>, ModelId) {
    let mut driver = Driver::new(config(evict));
    let (q, _) = add(&mut driver, "Q", Some(1), &[], None);
    let (d, d_placements) = add(&mut driver, "D", None, &[&[0, 1], &[0]], Some(&[0, 1]));
    chat(&mut driver, q);
    chat(&mut driver, d);
    assert_eq!(active(&driver, d), Some(d_placements[1]));
    assert!(driver.core().residents.contains(&q));
    (driver, d, d_placements, q)
}

fn setup3(evict: bool) -> (Driver, ModelId, Vec<PlacementId>, ModelId, ModelId) {
    let mut driver = Driver::new(config(evict));
    let (r1, _) = add(&mut driver, "R1", Some(1), &[], None);
    let (r2, _) = add(&mut driver, "R2", Some(2), &[], None);
    let (g, g_placements) = add(&mut driver, "G", None, &[&[0, 1, 2], &[0]], Some(&[0, 1]));
    chat(&mut driver, r1);
    chat(&mut driver, r2);
    chat(&mut driver, g);
    assert_eq!(active(&driver, g), Some(g_placements[1]));
    assert!(driver.core().residents.contains(&r1));
    assert!(driver.core().residents.contains(&r2));
    (driver, g, g_placements, r1, r2)
}

/// Pins: an idle resident is evicted only after the grower's running turns end,
/// then the grow ending completes and the resident stays unloaded.
#[test]
fn a_busy_model_evicts_an_idle_resident_and_grows() {
    let (mut driver, d, d_placements, q) = setup(true);
    driver.advance(Duration::from_secs(121));
    let t = driver.join(d);
    assert!(matches!(state(&driver, t), TurnState::Running { .. }));
    assert!(logged(
        &driver,
        "[server] D: draining to re-place from placement 2 to 1 of 2 (after evicting idle Q)"
    ));
    assert!(!unload_started(&driver, q));
    request_ended(&mut driver, t);
    assert!(unload_started(&driver, q));
    assert_eq!(logged_count(&driver, "grow-evict: unloading idle Q"), 1);
    let evicts: Vec<SwapNote> = notes(driver.effects())
        .into_iter()
        .filter(|note| note.kind == "grow_evict")
        .collect();
    assert_eq!(evicts.len(), 1, "one grow-evict note: {evicts:?}");
    assert_eq!(evicts[0].model, "Q", "the note is about the evictee");
    assert_eq!(evicts[0].for_model, "D", "done for the grower");
    assert_eq!(evicts[0].cards, "0, 1");
    assert!(
        evicts[0].message.starts_with("D: grow-evict: unloading idle Q"),
        "{}",
        evicts[0].message
    );
    answer_open(&mut driver);
    assert_eq!(active(&driver, d), Some(d_placements[0]));
    assert!(!driver.core().residents.contains(&q));
    assert!(driver.core().replacing.is_empty());
    assert!(driver.core().grow_evicting.is_none());
    driver.assert_invariants();
}

/// Pins: a running grower does not start evicting its idle resident.
#[test]
fn no_eviction_while_the_grower_runs() {
    let (mut driver, d, _d_placements, q) = setup(true);
    driver.advance(Duration::from_secs(121));
    let _t = driver.join(d);
    driver.advance(Duration::from_secs(30));
    assert!(!unload_started(&driver, q));
    assert!(!logged(&driver, "grow-evict:"));
    driver.assert_invariants();
}

/// Pins: a resident with a running request is not evicted.
#[test]
fn a_busy_resident_is_not_evicted() {
    let (mut driver, d, _d_placements, q) = setup(true);
    driver.advance(Duration::from_secs(121));
    let tq = driver.join(q);
    let past = driver.now().checked_sub(Duration::from_secs(1000)).unwrap();
    driver.core_mut().models.get_mut(&q).unwrap().last_request_at = Some(past);
    driver.core_mut().last_turn_end.insert(q, past);
    let t = driver.join(d);
    assert!(!logged(&driver, "draining to re-place"));
    request_ended(&mut driver, t);
    assert!(!unload_started(&driver, q));
    request_ended(&mut driver, tq);
    driver.assert_invariants();
}

/// Pins: an idle bound arms the drain deadline instead of evicting too early.
#[test]
fn a_resident_idle_under_the_bound_waits() {
    let (mut driver, d, _d_placements, q) = setup(true);
    driver.advance(Duration::from_secs(60));
    let t = driver.join(d);
    assert!(!logged(&driver, "draining to re-place"));
    driver.advance(Duration::from_secs(61));
    assert!(logged(&driver, "(after evicting idle Q)"));
    request_ended(&mut driver, t);
    assert!(unload_started(&driver, q));
    driver.assert_invariants();
}

/// Pins: a request for the resident cancels the drain before any unload.
#[test]
fn a_request_for_the_resident_mid_drain_cancels() {
    let (mut driver, d, d_placements, q) = setup(true);
    driver.advance(Duration::from_secs(121));
    let t = driver.join(d);
    assert!(logged(&driver, "(after evicting idle Q)"));
    let tq = driver.join(q);
    assert!(logged(&driver, "drain cancelled"));
    request_ended(&mut driver, t);
    assert!(!unload_started(&driver, q));
    assert_eq!(active(&driver, d), Some(d_placements[1]));
    request_ended(&mut driver, tq);
    driver.assert_invariants();
}

/// Pins: the shrink cooldown suppresses a grow-evict flap until it expires.
#[test]
fn the_cooldown_after_a_shrink_blocks_a_flap() {
    let (mut driver, d, _d_placements, _q) = setup(true);
    driver.advance(Duration::from_secs(121));
    let now = driver.now();
    driver.core_mut().last_shrink_at = Some(now);
    let _t = driver.join(d);
    assert!(!logged(&driver, "draining to re-place"));
    driver.advance(Duration::from_secs(601));
    assert!(logged(&driver, "(after evicting idle Q)"));
    driver.assert_invariants();
}

/// Pins: switching grow-evict off leaves the ordinary later placement intact.
#[test]
fn the_switch_off_changes_nothing() {
    let (mut driver, d, d_placements, q) = setup(false);
    driver.advance(Duration::from_secs(121));
    let t = driver.join(d);
    request_ended(&mut driver, t);
    driver.advance(Duration::from_secs(30));
    assert!(!logged(&driver, "draining"));
    assert!(!logged(&driver, "grow-evict"));
    assert!(!unload_started(&driver, q));
    assert_eq!(active(&driver, d), Some(d_placements[1]));
    assert!(driver.core().last_shrink_at.is_none());
    assert!(driver.core().grow_evicting.is_none());
    driver.assert_invariants();
}

/// Pins: a later coder request shrinks the grower back and the cooldown blocks
/// an immediate second eviction drain.
#[test]
fn a_coder_request_after_the_grow_shrinks_back() {
    let (mut driver, d, d_placements, q) = setup(true);
    driver.advance(Duration::from_secs(121));
    let t = driver.join(d);
    assert!(logged(&driver, "(after evicting idle Q)"));
    assert!(!unload_started(&driver, q));
    request_ended(&mut driver, t);
    assert!(unload_started(&driver, q));
    answer_open(&mut driver);
    assert_eq!(active(&driver, d), Some(d_placements[0]));
    assert!(!driver.core().residents.contains(&q));
    let tq = driver.join(q);
    answer_open(&mut driver);
    assert_eq!(active(&driver, d), Some(d_placements[1]));
    assert!(driver.core().residents.contains(&q));
    assert!(logged(&driver, "(shrink)"));
    assert!(driver.core().last_shrink_at.is_some());
    assert!(matches!(state(&driver, tq), TurnState::Running { .. }));
    request_ended(&mut driver, tq);
    driver.advance(Duration::from_secs(121));
    let t2 = driver.join(d);
    assert!(matches!(state(&driver, t2), TurnState::Running { .. }));
    assert_eq!(logged_count(&driver, "(after evicting idle Q)"), 1);
    driver.advance(Duration::from_secs(600));
    assert_eq!(logged_count(&driver, "(after evicting idle Q)"), 2);
    driver.assert_invariants();
}

/// Pins: multiple idle residents are evicted one at a time before the grow.
#[test]
fn a_three_card_grower_evicts_two_idle_residents_one_at_a_time() {
    let (mut driver, g, g_placements, r1, r2) = setup3(true);
    driver.advance(Duration::from_secs(121));
    let t = driver.join(g);
    assert!(logged(&driver, "(after evicting idle R1, R2)"));
    request_ended(&mut driver, t);
    assert!(unload_started(&driver, r1));
    assert!(!unload_started(&driver, r2));
    answer_open(&mut driver);
    assert_eq!(active(&driver, g), Some(g_placements[0]));
    assert!(!driver.core().residents.contains(&r1));
    assert!(!driver.core().residents.contains(&r2));
    assert_eq!(logged_count(&driver, "grow-evict: unloading idle"), 2);
    driver.assert_invariants();
}

/// Pins: one busy resident blocks eviction of the other resident as well.
#[test]
fn one_busy_resident_of_two_blocks_the_grow() {
    let (mut driver, g, _g_placements, r1, r2) = setup3(true);
    driver.advance(Duration::from_secs(121));
    let tr = driver.join(r2);
    let past = driver.now().checked_sub(Duration::from_secs(1000)).unwrap();
    driver.core_mut().models.get_mut(&r2).unwrap().last_request_at = Some(past);
    driver.core_mut().last_turn_end.insert(r2, past);
    let tg = driver.join(g);
    assert!(!logged(&driver, "(after evicting idle"));
    request_ended(&mut driver, tg);
    assert!(!unload_started(&driver, r1));
    request_ended(&mut driver, tr);
    driver.assert_invariants();
}

/// Pins: two growers cannot both drain for the same idle resident.
#[test]
fn two_growers_never_both_drain() {
    let mut driver = Driver::new(config(true));
    let (r, _) = add(&mut driver, "R", Some(2), &[], None);
    let (a, a_placements) = add(&mut driver, "A", None, &[&[0, 2], &[0]], Some(&[0, 1]));
    let (b, b_placements) = add(&mut driver, "B", None, &[&[1, 2], &[1]], Some(&[0, 1]));
    chat(&mut driver, r);
    chat(&mut driver, a);
    chat(&mut driver, b);
    assert_eq!(active(&driver, a), Some(a_placements[1]));
    assert_eq!(active(&driver, b), Some(b_placements[1]));
    driver.advance(Duration::from_secs(60));
    let _ta = driver.join(a);
    let _tb = driver.join(b);
    driver.advance(Duration::from_secs(61));
    assert_eq!(logged_count(&driver, "(after evicting idle R)"), 1);
    let drains: Vec<ModelId> = driver
        .core()
        .replacing
        .iter()
        .filter(|(_, kind)| **kind == ReplaceKind::Drain)
        .map(|(model, _)| *model)
        .collect();
    assert_eq!(drains, vec![a]);
    driver.assert_invariants();
}

/// Pins: a resident that opts out of grow-evict is not evicted.
#[test]
fn a_resident_opted_out_is_not_evicted() {
    let (mut driver, d, _d_placements, q) = setup(true);
    driver.core_mut().models.get_mut(&q).unwrap().grow_evict = false;
    driver.advance(Duration::from_secs(121));
    let _t = driver.join(d);
    assert!(!logged(&driver, "(after evicting idle"));
    driver.assert_invariants();
}

/// Pins: a grower that opts out of grow-evict does not evict anyone.
#[test]
fn a_grower_opted_out_does_not_evict() {
    let (mut driver, d, _d_placements, _q) = setup(true);
    driver.core_mut().models.get_mut(&d).unwrap().grow_evict = false;
    driver.advance(Duration::from_secs(121));
    let _t = driver.join(d);
    assert!(!logged(&driver, "(after evicting idle"));
    driver.assert_invariants();
}

/// Pins: an earlier placement with no additional cards is not an eviction target.
#[test]
fn no_eviction_for_a_same_size_target() {
    let mut driver = Driver::new(config(true));
    let (q, _) = add(&mut driver, "Q", Some(1), &[], None);
    let (d2, d2_placements) = add(&mut driver, "D2", None, &[&[1], &[0]], Some(&[0, 1]));
    chat(&mut driver, q);
    chat(&mut driver, d2);
    assert_eq!(active(&driver, d2), Some(d2_placements[1]));
    driver.advance(Duration::from_secs(121));
    let _t = driver.join(d2);
    assert!(!logged(&driver, "(after evicting idle"));
    driver.assert_invariants();
}

#[test]
fn a_failed_evictee_unload_cancels_the_drain() {
    let (mut driver, d, d_placements, q) = setup(true);
    driver.advance(Duration::from_secs(121));
    let t = driver.join(d);
    request_ended(&mut driver, t);
    assert!(unload_started(&driver, q));
    let op = started_unload_op(&driver, q).expect("Q's unload is open");
    driver.complete_op(
        op,
        Err(Outcome::EngineDied {
            message: "the engine exited before it was ready".to_string(),
        }),
    );
    assert!(logged(&driver, "drain cancelled: the idle unload of Q did not end it"));
    assert!(driver.core().last_shrink_at.is_some());
    driver.advance(Duration::from_secs(30));
    assert_eq!(logged_count(&driver, "grow-evict: unloading idle Q"), 1);
    assert_eq!(active(&driver, d), Some(d_placements[1]));
    let t2 = driver.join(d);
    assert_eq!(logged_count(&driver, "grow-evict: unloading idle Q"), 1);
    assert_eq!(logged_count(&driver, "(after evicting idle Q)"), 1);
    request_ended(&mut driver, t2);
    driver.assert_invariants();
}

#[test]
fn a_request_for_the_second_resident_between_evictions_cancels() {
    let (mut driver, g, g_placements, r1, r2) = setup3(true);
    driver.advance(Duration::from_secs(121));
    let t = driver.join(g);
    request_ended(&mut driver, t);
    let tr = driver.join(r2);
    let op = started_unload_op(&driver, r1).expect("R1's unload is open");
    driver.complete_op(op, Ok(OpResult::Done));
    assert!(logged(&driver, "drain cancelled"));
    assert!(
        driver.core().last_shrink_at.is_some(),
        "a wasted eviction starts the cooldown"
    );
    assert!(!unload_started(&driver, r2));
    assert_eq!(active(&driver, g), Some(g_placements[1]));
    request_ended(&mut driver, tr);
    driver.assert_invariants();
}

#[test]
fn a_swap_out_of_the_grower_starts_the_cooldown() {
    let mut driver = Driver::new(config(true));
    let (q, _) = add(&mut driver, "Q", Some(1), &[], None);
    let (g, g_placements) = add(&mut driver, "G", None, &[&[0, 1], &[1]], Some(&[0, 1]));
    chat(&mut driver, q);
    unload(&mut driver, q);
    chat(&mut driver, g);
    assert_eq!(active(&driver, g), Some(g_placements[0]));
    let tq = driver.join(q);
    answer_open(&mut driver);
    assert!(driver.core().last_shrink_at.is_some());
    if matches!(state(&driver, tq), TurnState::Running { .. }) {
        request_ended(&mut driver, tq);
    }
    driver.assert_invariants();
}
