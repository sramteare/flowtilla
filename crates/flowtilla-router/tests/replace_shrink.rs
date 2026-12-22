//! The re-place (shrink) at the Core level: a resident model on a multi-card
//! placement whose cards another model's load (a swap's olds) or a reserve is
//! about to take moves to a smaller free placement of its instead of staying
//! unloaded - the newcomer's ending ends it, the re-place's reload queues its
//! preload and the pick lands it on the smaller placement.
//!
//! The helpers are the ones `tests/replace_grow.rs` keeps: M is split over
//! `[0, 1]` (group 0) and `[1]` (group 1), Y stands on `[0]` alone.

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

use flowtilla_router::core::state::{Config, Model, Placement, Replica};
use flowtilla_router::core::transitions::hold_is_terminal;
use flowtilla_router::core::types::{
    Card, Effect, Event, ModelId, Need, OpId, OpKind, OpResult, PlacementId, Release, ReplicaId, ReplicaState, Reserve,
    SwapNote, TurnId, TurnState, Unload,
};
use flowtilla_router::driver::Driver;

/// The re-place tests' config: co-resident ON and the re-place flag on.
fn config(grace: Option<Duration>) -> Config {
    Config {
        co_resident: true,
        replace_grace: grace,
        ..Config::default()
    }
}

/// Write a model with its one replica and, for each card set of `on`, one
/// placement in the group `groups` gives it (copied from `tests/replace_grow.rs`).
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

/// One chat request end to end (the Python's `Base.chat`, which returns when the
/// answer is out and the handler's finally has left the turn).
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

/// The placement the model's engine stands on, as the books read it.
fn active(driver: &Driver, model: ModelId) -> Option<PlacementId> {
    driver.core().models.get(&model).and_then(|entry| entry.active)
}

/// Every op the core started since `mark`, as (replica, kind), in order.
fn start_ops_since(driver: &Driver, mark: usize) -> Vec<(ReplicaId, OpKind)> {
    driver
        .effects_since(mark)
        .iter()
        .filter_map(|effect| {
            let Effect::StartOp { replica, kind, .. } = effect else {
                return None;
            };
            Some((*replica, *kind))
        })
        .collect()
}

/// The setup the shrink tests run on: M split over `[0, 1]` (group 0) and `[1]`
/// (group 1), Y on `[0]` alone.
fn setup(grace: Option<Duration>) -> (Driver, ModelId, Vec<PlacementId>, ModelId) {
    let mut driver = Driver::new(config(grace));
    let (m, m_placements) = add(&mut driver, "M", None, &[&[0, 1], &[1]], Some(&[0, 1]));
    let (y, _) = add(&mut driver, "Y", None, &[&[0]], None);
    (driver, m, m_placements, y)
}

/// A reserve for `cards` in the name of "someone" (the shape
/// `tests/failed_loads.rs` sends): the turn id comes from the core's counter.
fn reserve(driver: &mut Driver, cards: Vec<Card>) {
    let turn = driver.core_mut().next_turn();
    driver.step(Event::Reserve(Reserve {
        cards,
        holder: "someone".to_string(),
        pid: None,
        turn,
    }));
}

/// The model's engine's state, as the books read it.
fn state(driver: &Driver, model: ModelId) -> ReplicaState {
    driver.core().replicas[&engine(driver, model)].state.clone()
}

/// How many ops of `kind` the core started since `mark`, across every replica.
fn count_since(driver: &Driver, mark: usize, kind: OpKind) -> usize {
    start_ops_since(driver, mark).iter().filter(|(_, k)| *k == kind).count()
}

/// How many Load ops the core started for `model`'s engine since `mark`.
fn loads_for_since(driver: &Driver, model: ModelId, mark: usize) -> usize {
    let replica = engine(driver, model);
    start_ops_since(driver, mark)
        .iter()
        .filter(|(r, k)| *r == replica && *k == OpKind::Load)
        .count()
}

/// The grow setup of `tests/replace_grow.rs` test 1: X stands on card 0 alone,
/// M is split over `[0, 1]` (group 0) and `[1]` (group 1), X is resident first,
/// then M - which lands on `[1]` because `[0, 1]` clashes with X - then X
/// unloads, so card 0 is free and M stands on the LESS preferred placement with
/// a better one open.
fn grow_setup(grace: Option<Duration>) -> (Driver, ModelId, Vec<PlacementId>) {
    let mut driver = Driver::new(config(grace));
    let (x, _) = add(&mut driver, "X", Some(0), &[], None);
    let (m, m_placements) = add(&mut driver, "M", None, &[&[0, 1], &[1]], Some(&[0, 1]));
    chat(&mut driver, x);
    chat(&mut driver, m);
    unload(&mut driver, x);
    (driver, m, m_placements)
}

/// The unload transaction driven for real (rules F10, P3), copied from
/// `tests/replace_grow.rs`.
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

/// A swap to another model ends M; M shrinks to its smaller placement
/// instead of staying unloaded.
#[test]
fn shrink_for_another_models_load() {
    let (mut driver, m, m_placements, y) = setup(Some(Duration::from_secs(60)));
    chat(&mut driver, m);
    assert_eq!(active(&driver, m), Some(m_placements[0]), "M alone lands on [0,1]");
    let y_on = driver.core().models[&y].placements[0];
    let mark = driver.mark();
    let _t = driver.join(y);
    answer_open(&mut driver);
    assert!(driver.core().residents.contains(&y), "Y is resident");
    assert_eq!(active(&driver, y), Some(y_on), "Y is resident on [0]");
    assert!(driver.core().residents.contains(&m), "M is resident again");
    assert_eq!(
        active(&driver, m),
        Some(m_placements[1]),
        "M shrunk to its second placement [1]"
    );
    assert!(driver.core().replacing.is_empty(), "the re-place is done");
    assert_eq!(count_since(&driver, mark, OpKind::Unload), 1, "exactly one Unload");
    assert_eq!(count_since(&driver, mark, OpKind::Load), 2, "two Load ops in total");
    assert_eq!(loads_for_since(&driver, m, mark), 1, "one of them is M's shrink reload");
    let shrink: Vec<SwapNote> = notes(driver.effects())
        .into_iter()
        .filter(|note| note.kind == "shrink")
        .collect();
    assert_eq!(shrink.len(), 1, "one shrink note: {shrink:?}");
    assert_eq!(shrink[0].model, "M");
    assert_eq!(shrink[0].cards, "1");
    assert_eq!(shrink[0].for_model, "");
    assert!(
        shrink[0].message.ends_with("once it is ended (shrink)"),
        "{}",
        shrink[0].message
    );
    assert!(!shrink[0].message.starts_with("[server]"));
    driver.assert_invariants();
}

/// True where an Unload op was started for the model's engine (any point in the
/// log), copied from `tests/replace_grow.rs`.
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

/// The flag off changes nothing: M is ended by the swap and stays unloaded.
#[test]
fn no_shrink_with_the_flag_off() {
    let (mut driver, m, _m_placements, y) = setup(None);
    chat(&mut driver, m);
    let mark = driver.mark();
    let _t = driver.join(y);
    answer_open(&mut driver);
    assert!(!driver.core().residents.contains(&m), "M is not resident");
    assert!(
        matches!(state(&driver, m), ReplicaState::Cold),
        "M is Cold: {:?}",
        state(&driver, m)
    );
    assert_eq!(loads_for_since(&driver, m, mark), 0, "no Load op for M after the join");
    assert!(driver.core().replacing.is_empty(), "nothing is re-placing");
    driver.assert_invariants();
}

/// A reserve on a card of M's placement ends M; M shrinks to its smaller
/// placement instead of staying unloaded.
#[test]
fn shrink_for_a_reserve() {
    let (mut driver, m, m_placements, _y) = setup(Some(Duration::from_secs(60)));
    chat(&mut driver, m);
    assert_eq!(active(&driver, m), Some(m_placements[0]), "M alone lands on [0,1]");
    reserve(&mut driver, vec![0]);
    answer_open(&mut driver);
    assert!(
        driver
            .core()
            .holds
            .values()
            .any(|h| !hold_is_terminal(&h.state) && h.cards.contains(&0)),
        "a non-terminal hold covers card 0"
    );
    assert!(driver.core().residents.contains(&m), "M is resident");
    assert_eq!(active(&driver, m), Some(m_placements[1]), "M shrunk to [1]");
    assert!(driver.core().replacing.is_empty(), "the re-place is done");
    driver.assert_invariants();
}

/// A reserve taking every card of every placement leaves M nowhere smaller to
/// go: it is ended and stays unloaded.
#[test]
fn no_shrink_when_the_smaller_placement_is_taken_too() {
    let (mut driver, m, _m_placements, _y) = setup(Some(Duration::from_secs(60)));
    chat(&mut driver, m);
    let mark = driver.mark();
    reserve(&mut driver, vec![0, 1]);
    answer_open(&mut driver);
    assert!(!driver.core().residents.contains(&m), "M is not resident");
    assert_eq!(
        loads_for_since(&driver, m, mark),
        0,
        "no Load op for M after the reserve"
    );
    assert!(driver.core().replacing.is_empty(), "nothing is re-placing");
    driver.assert_invariants();
}

/// A request arriving for a model whose grow has already opened its ending
/// takes over the reload: the queued turn wins, so the request's own load is the
/// only Load and the re-place entry goes.
#[test]
fn a_request_during_a_grow_takes_over_the_reload() {
    let (mut driver, m, m_placements) = grow_setup(Some(Duration::from_secs(60)));
    driver.advance(Duration::from_secs(59));
    driver.advance(Duration::from_secs(2));
    assert!(
        unload_started(&driver, m),
        "the grow has begun: an Unload op is open for M"
    );
    let mark = driver.mark();
    let t = driver.join(m);
    answer_open(&mut driver);
    assert!(driver.core().residents.contains(&m), "M is resident again");
    assert_eq!(active(&driver, m), Some(m_placements[0]), "M is back on [0,1]");
    assert!(
        matches!(
            driver.core().turns.get(&t).map(|entry| &entry.state),
            Some(TurnState::Running { .. })
        ) || matches!(
            driver.core().turns.get(&t).map(|entry| &entry.state),
            Some(TurnState::Left)
        ),
        "the request is running or done"
    );
    assert_eq!(
        loads_for_since(&driver, m, mark),
        1,
        "exactly one Load op for M after the join"
    );
    assert!(driver.core().replacing.is_empty(), "the re-place is done");
    driver.assert_invariants();
}

/// After a shrink, releasing the reserve and idling past the grace grows M
/// back onto its preferred placement.
#[test]
fn shrink_then_grow_back() {
    let (mut driver, m, m_placements, _y) = setup(Some(Duration::from_secs(60)));
    chat(&mut driver, m);
    reserve(&mut driver, vec![0]);
    answer_open(&mut driver);
    assert_eq!(active(&driver, m), Some(m_placements[1]), "M shrunk to [1]");
    driver.step(Event::Release(Release {
        cards: vec![0],
        holder: Some("someone".to_string()),
    }));
    driver.advance(Duration::from_secs(61));
    answer_open(&mut driver);
    assert!(driver.core().residents.contains(&m), "M is resident");
    assert_eq!(active(&driver, m), Some(m_placements[0]), "M grew back to [0,1]");
    assert!(driver.core().replacing.is_empty(), "the re-place is done");
    driver.assert_invariants();
}
