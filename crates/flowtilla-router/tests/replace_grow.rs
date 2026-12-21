//! The re-place (grow) at the Core level (Phase 6 step 7): a model that loaded
//! on a less-preferred placement moves onto its preferred one once it has stood
//! idle for `Config::replace_grace`, a running request holds the move, a reserve
//! on the preferred card stops it (and wins it against a grow already begun),
//! and the flag off changes nothing.
//!
//! The helpers are the ones `tests/placements.rs` keeps (`add`, `engine`,
//! `started_ops`, `answer_open`, `chat`, `request_ended`, `unload`): X stands on
//! card 0 alone, M is split over `[0, 1]` (group 0) and `[1]` (group 1), X is
//! resident first, then M - which lands on `[1]` because `[0, 1]` clashes with
//! X - then X unloads, so card 0 is free and M stands on the LESS preferred
//! placement with a better one open.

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
    Card, Effect, Event, ModelId, Need, OpId, OpKind, OpResult, PlacementId, ReplicaId, ReplicaState, Reserve,
    SwapNote, TurnId, TurnState, Unload,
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
/// placement in the group `groups` gives it (copied from `tests/placements.rs`).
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

/// The unload transaction driven for real (rules F10, P3): `Event::Unload` claims
/// the model, ends its pick and opens an ending per replica, and the engine's
/// answer is the `OpDone` that ends it.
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

/// The setup most of the tests run on: X on card 0 alone, M split over
/// `[0, 1]` (group 0) and `[1]` (group 1), X resident first, then M - which
/// lands on `[1]` because `[0, 1]` clashes with X - then X unloaded, so card 0
/// is free and M stands on the LESS preferred placement.
fn setup(grace: Option<Duration>) -> (Driver, ModelId, Vec<PlacementId>) {
    let mut driver = Driver::new(config(grace));
    let (x, _) = add(&mut driver, "X", Some(0), &[], None);
    let (m, m_placements) = add(&mut driver, "M", None, &[&[0, 1], &[1]], None);
    chat(&mut driver, x);
    chat(&mut driver, m);
    unload(&mut driver, x);
    (driver, m, m_placements)
}

/// The placement the model's engine stands on, as the books read it.
fn active(driver: &Driver, model: ModelId) -> Option<PlacementId> {
    driver.core().models.get(&model).and_then(|entry| entry.active)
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

/// True where the model has a turn in the queue.
fn queued(driver: &Driver, model: ModelId) -> bool {
    driver
        .core()
        .queue
        .iter()
        .any(|id| driver.core().turns.get(id).is_some_and(|turn| turn.model == model))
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

/// A resident model idle past the grace moves to its preferred placement: the
/// ending opens, the answer reloads it, and the pick lands it on the EARLIER
/// group's placement.
#[test]
fn grow_moves_an_idle_model_to_its_preferred_placement() {
    let (mut driver, m, m_placements) = setup(Some(Duration::from_secs(60)));
    driver.advance(Duration::from_secs(59));
    assert_eq!(
        active(&driver, m),
        Some(m_placements[1]),
        "before the grace runs out M stands on [1]"
    );
    assert!(
        !unload_started(&driver, m),
        "no Unload op was started for M before the grace"
    );
    driver.advance(Duration::from_secs(2));
    assert!(
        unload_started(&driver, m),
        "the grace arms M's ending: an Unload op was started for M's engine"
    );
    answer_open(&mut driver);
    assert!(
        driver.core().residents.contains(&m),
        "M is resident again after the reload"
    );
    assert_eq!(
        active(&driver, m),
        Some(m_placements[0]),
        "the reload picks again and lands on the preferred placement"
    );
    assert!(driver.core().replacing.is_empty(), "the re-place is done");
    assert!(!queued(&driver, m), "no turn of M is left in the queue");
    let grow: Vec<SwapNote> = notes(driver.effects())
        .into_iter()
        .filter(|note| note.kind == "grow")
        .collect();
    assert_eq!(grow.len(), 1, "one grow note: {grow:?}");
    assert_eq!(grow[0].model, "M");
    assert_eq!(grow[0].cards, "0, 1");
    assert_eq!(grow[0].for_model, "");
    assert!(grow[0].message.ends_with("(grow)"), "{}", grow[0].message);
    assert!(!grow[0].message.starts_with("[server]"));
    driver.assert_invariants();
}

/// A request running on the model holds the re-place: the grace counts from the
/// request's END, not from its start.
#[test]
fn no_grow_while_a_request_runs() {
    let (mut driver, m, m_placements) = setup(Some(Duration::from_secs(60)));
    let turn = driver.join(m);
    answer_open(&mut driver);
    driver.advance(Duration::from_secs(120));
    assert!(!unload_started(&driver, m), "a running request holds the re-place");
    assert_eq!(active(&driver, m), Some(m_placements[1]), "M still stands on [1]");
    request_ended(&mut driver, turn);
    driver.advance(Duration::from_secs(59));
    assert!(
        !unload_started(&driver, m),
        "the grace runs from the request's end, not yet spent"
    );
    driver.advance(Duration::from_secs(2));
    assert!(
        unload_started(&driver, m),
        "the grace is counted from the request's END"
    );
    driver.assert_invariants();
}

/// The flag off changes nothing: no ending, no reload, no field written.
#[test]
fn no_grow_with_the_flag_off() {
    let (mut driver, m, m_placements) = setup(None);
    driver.advance(Duration::from_secs(600));
    assert!(
        !unload_started(&driver, m),
        "the flag off: no Unload op was started for M"
    );
    assert_eq!(
        active(&driver, m),
        Some(m_placements[1]),
        "the flag off: M still stands on [1]"
    );
    assert!(
        driver.core().replacing.is_empty(),
        "the flag off: nothing is re-placing"
    );
    driver.assert_invariants();
}

/// A reserve on the preferred card stops the grow: the placement is no longer
/// free, so the pick names nothing better and M stays where it is.
#[test]
fn a_reserve_on_the_preferred_card_stops_the_grow() {
    let (mut driver, m, m_placements) = setup(Some(Duration::from_secs(60)));
    driver.advance(Duration::from_secs(30));
    let turn = driver.core_mut().next_turn();
    driver.step(Event::Reserve(Reserve {
        cards: vec![0],
        holder: "someone".to_string(),
        pid: None,
        turn,
    }));
    answer_open(&mut driver);
    driver.advance(Duration::from_secs(120));
    assert!(!unload_started(&driver, m), "the reserve on card 0 holds the re-place");
    assert_eq!(active(&driver, m), Some(m_placements[1]), "M stays on [1]");
    driver.assert_invariants();
}

/// A reserve racing a grow already begun wins the card: the ending still ends
/// the engine, but the reload picks again and the held card keeps M on its
/// fallback placement.
#[test]
fn a_reserve_racing_the_grow_wins_the_card() {
    let (mut driver, m, m_placements) = setup(Some(Duration::from_secs(60)));
    driver.advance(Duration::from_secs(59));
    driver.advance(Duration::from_secs(2));
    assert!(
        unload_started(&driver, m),
        "the grow has begun: an Unload op is open for M"
    );
    let turn = driver.core_mut().next_turn();
    driver.step(Event::Reserve(Reserve {
        cards: vec![0],
        holder: "someone".to_string(),
        pid: None,
        turn,
    }));
    answer_open(&mut driver);
    assert!(
        driver
            .core()
            .holds
            .values()
            .any(|hold| !hold_is_terminal(&hold.state) && hold.cards.contains(&0)),
        "the hold on card 0 stands"
    );
    assert!(
        driver.core().residents.contains(&m),
        "M is resident again after the reload"
    );
    assert_eq!(
        active(&driver, m),
        Some(m_placements[1]),
        "the reserve won card 0: M falls back to [1], not to [0, 1]"
    );
    assert!(driver.core().replacing.is_empty(), "the re-place is done");
    driver.assert_invariants();
}
