//! `/slots` `gpu_mode` after a load: the row tags the replica's `Resident`
//! placement, so a load that leaves that placement `None` reports "single"
//! even on a split placement.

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
use flowtilla_router::core::state::{Config, Model, Placement, Replica};
use flowtilla_router::core::types::{
    Card, Effect, Event, ModelId, Need, OpId, OpKind, OpResult, PlacementId, ReplicaId, ReplicaState, Reply,
    SlotTarget, TurnId, TurnState, Unload, Views,
};
use flowtilla_router::driver::Driver;

/// The re-place tests' config: co-resident ON and the grace `grace`
/// (`None` is the flag off).
fn config(grace: Option<Duration>) -> Config {
    Config {
        co_resident: true,
        replace_grace: grace,
        ..Config::default()
    }
}

/// Write a model with its one replica and, for each card set of `on`, one
/// placement in the group `groups` gives it, with the gpu-mode `gpu_modes`
/// gives it (copied from `tests/replace_grow.rs`).
fn add(
    driver: &mut Driver,
    name: &str,
    own: Option<Card>,
    on: &[&[Card]],
    gpu_modes: Option<&[Option<GpuMode>]>,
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
                gpu_mode: gpu_modes.and_then(|modes| modes[index]),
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

/// The engine released a running request (rule T11).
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

/// The unload transaction driven for real (rules F10, P3).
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

/// A `GET /slots` (no `?model=`): the core's answer, the replicas to ask and
/// their tags, in resident order (R5.3).
fn slots(driver: &mut Driver) -> Vec<SlotTarget> {
    let effects = driver.step(Event::Views(Views::Slots));
    match effects.as_slice() {
        [Effect::Reply(Reply::Slots(rows))] => rows.clone(),
        other => panic!("the core did not answer the slots read with one Slots reply: {other:?}"),
    }
}

/// The `GET /slots` rows as `(resident name, sorted cards or null, gpu_mode)`.
fn slot_rows(driver: &mut Driver) -> Vec<(String, Option<Vec<Card>>, Option<GpuMode>)> {
    slots(driver)
        .into_iter()
        .map(|target| {
            let name = driver
                .core()
                .models
                .get(&target.resident)
                .expect("every row's resident is a model")
                .name
                .clone();
            (
                name,
                target.cards.map(|cards| cards.into_iter().collect()),
                target.gpu_mode,
            )
        })
        .collect()
}

/// The `(cards, gpu_mode)` of `name`'s row in `GET /slots`.
fn row_for(driver: &mut Driver, name: &str) -> (Option<Vec<Card>>, Option<GpuMode>) {
    slot_rows(driver)
        .into_iter()
        .find(|(resident, _, _)| resident == name)
        .map_or_else(
            || panic!("no /slots row for {name}"),
            |(_, cards, gpu_mode)| (cards, gpu_mode),
        )
}

/// A model whose only standing placement is cards 0,1 with gpu-mode split
/// runs split, and /slots says so.
#[test]
fn a_split_model_loaded_by_a_swap_reports_split_in_slots() {
    let mut driver = Driver::new(config(None));
    let (m, _placements) = add(&mut driver, "M", None, &[&[0, 1]], Some(&[Some(GpuMode::Split)]), None);
    chat(&mut driver, m);
    assert_eq!(
        slot_rows(&mut driver),
        vec![("M".to_string(), Some(vec![0, 1]), Some(GpuMode::Split))]
    );
    driver.assert_invariants();
}

/// A model loaded on one card, grown onto a cards-0,1 split placement, reports
/// Split on [0, 1] after the new load answers.
#[test]
fn a_replace_grow_to_split_reports_split_in_slots() {
    let mut driver = Driver::new(config(Some(Duration::from_secs(60))));
    let (x, _) = add(&mut driver, "X", Some(0), &[], None, None);
    let (m, _m_placements) = add(
        &mut driver,
        "M",
        None,
        &[&[0, 1], &[1]],
        Some(&[Some(GpuMode::Split), None]),
        Some(&[0, 1]),
    );
    chat(&mut driver, x);
    chat(&mut driver, m);
    unload(&mut driver, x);
    driver.advance(Duration::from_secs(61));
    assert!(
        unload_started(&driver, m),
        "the grace arms M's ending: an Unload op was started for M's engine"
    );
    answer_open(&mut driver);
    assert_eq!(
        slot_rows(&mut driver),
        vec![("M".to_string(), Some(vec![0, 1]), Some(GpuMode::Split))]
    );
    driver.assert_invariants();
}

/// A model on a split 0,1 placement, shrunk onto a one-card placement with no
/// gpu-mode, reports None (single) on that one card after the load answers.
#[test]
fn a_replace_shrink_from_split_reports_the_one_card_placement() {
    let mut driver = Driver::new(config(Some(Duration::from_secs(60))));
    let (m, _m_placements) = add(
        &mut driver,
        "M",
        None,
        &[&[0, 1], &[1]],
        Some(&[Some(GpuMode::Split), None]),
        Some(&[0, 1]),
    );
    let (y, _) = add(&mut driver, "Y", None, &[&[0]], None, None);
    chat(&mut driver, m);
    let _t = driver.join(y);
    answer_open(&mut driver);
    assert_eq!(row_for(&mut driver, "M"), (Some(vec![1]), None));
    driver.assert_invariants();
}
