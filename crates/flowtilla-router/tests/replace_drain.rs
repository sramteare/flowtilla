//! The re-place (drain, P6.7 extension) at the Core level: a busy resident
//! model - running or queued turns, so the idle grow never fires - is drained
//! to its preferred placement instead of waiting for idle, its queued turns
//! are never failed, and the drain cancels when the preferred placement is
//! taken. The helpers are copied from `tests/replace_grow.rs`: D is split
//! over `[0, 1]` (group 0) and `[0]` (group 1), Q stands on `[1]` alone, D
//! loads on `[0]` because Q holds card 1, then Q unloads so `[0, 1]` is free.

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
    Card, Effect, Event, ModelId, Need, OpId, OpKind, OpResult, PlacementId, ReplicaId, ReplicaState, TurnId,
    TurnState, Unload,
};
use flowtilla_router::driver::Driver;

/// The drain tests' config: co-resident ON, the grace `grace` and the drain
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

/// One chat request end to end (the Python's `Base.chat`).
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

/// The turn's state, as the books read it.
fn state(driver: &Driver, turn: TurnId) -> TurnState {
    driver.core().turns[&turn].state.clone()
}

/// True where a log line anywhere in the log contains `needle`.
fn logged(driver: &Driver, needle: &str) -> bool {
    driver
        .effects()
        .iter()
        .any(|effect| matches!(effect, Effect::Log { line } if line.contains(needle)))
}

/// How many log lines anywhere in the log contain `needle`.
fn logged_count(driver: &Driver, needle: &str) -> usize {
    driver
        .effects()
        .iter()
        .filter(|effect| matches!(effect, Effect::Log { line } if line.contains(needle)))
        .count()
}

/// The setup every test runs on: Q resident on card 1 first, then D - which
/// lands on `[0]` because `[0, 1]` clashes with Q - then Q unloads, so
/// `[0, 1]` is free and D stands on the less preferred placement.
fn setup(drain: bool) -> (Driver, ModelId, Vec<PlacementId>, ModelId) {
    let mut driver = Driver::new(config(Some(Duration::from_secs(60)), drain));
    let (q, _) = add(&mut driver, "Q", Some(1), &[], None);
    let (d, d_placements) = add(&mut driver, "D", None, &[&[0, 1], &[0]], Some(&[0, 1]));
    chat(&mut driver, q);
    chat(&mut driver, d);
    unload(&mut driver, q);
    assert_eq!(active(&driver, d), Some(d_placements[1]), "D stands on [0]");
    assert!(!driver.core().residents.contains(&q), "Q is unloaded");
    (driver, d, d_placements, q)
}

/// D busy with a running turn and two queued turns. The first join starts a
/// drain when the switch is on, so the next two joins queue behind it; with
/// the switch off they run as today. Returns D's running and queued turn ids.
fn busy_setup(drain: bool) -> (Driver, ModelId, Vec<PlacementId>, ModelId, TurnId, TurnId, TurnId) {
    let (mut driver, d, d_placements, q) = setup(drain);
    let running = driver.join(d);
    assert!(
        matches!(state(&driver, running), TurnState::Running { .. }),
        "D's first turn runs"
    );
    let queued1 = driver.join(d);
    let queued2 = driver.join(d);
    if drain {
        assert!(
            matches!(state(&driver, queued1), TurnState::Queued { .. }),
            "D's second turn queues while D drains"
        );
        assert!(
            matches!(state(&driver, queued2), TurnState::Queued { .. }),
            "D's third turn queues while D drains"
        );
    } else {
        assert!(
            matches!(state(&driver, queued1), TurnState::Running { .. }),
            "with the switch off D's second turn runs"
        );
        assert!(
            matches!(state(&driver, queued2), TurnState::Running { .. }),
            "with the switch off D's third turn runs"
        );
    }
    (driver, d, d_placements, q, running, queued1, queued2)
}

/// Pins: a busy model is drained at once (no grace), a new arrival queues
/// ungranted, the running turn's end opens the grow ending, the unload's
/// answer loads D on `[0, 1]`, and every D turn ends granted, none failed.
#[test]
fn a_busy_model_drains_and_reloads_on_its_preferred_placement() {
    let (mut driver, d, d_placements, _q, running, queued1, queued2) = busy_setup(true);
    assert_eq!(
        driver.core().replacing.get(&d),
        Some(&ReplaceKind::Drain),
        "the drain starts while D is busy"
    );
    assert!(
        logged(&driver, "draining to re-place from placement 2 to 1 of 2"),
        "the drain line names the move from [0] to [0, 1]"
    );
    assert_eq!(
        logged_count(&driver, "draining to re-place"),
        1,
        "the drain starts once: the reload fold does not drop it while turns queue"
    );
    assert!(!unload_started(&driver, d), "the drain ends nothing yet");
    let mark = driver.mark();
    let arrival = driver.join(d);
    assert!(
        matches!(state(&driver, arrival), TurnState::Queued { .. }),
        "a new arrival for a draining model queues"
    );
    assert!(
        !driver.effects_since(mark).iter().any(|effect| {
            matches!(effect, Effect::Reply(flowtilla_router::core::types::Reply::Granted { turn, .. }) if *turn == arrival)
        }),
        "the arrival is not granted while D drains"
    );
    assert!(driver.core().queue.contains(&arrival), "the arrival stays in the queue");
    request_ended(&mut driver, running);
    assert_eq!(
        driver.core().replacing.get(&d),
        Some(&ReplaceKind::Grow),
        "the running turn's end turns the drain into a grow"
    );
    assert!(unload_started(&driver, d), "the grow ending opens an Unload for D");
    assert!(
        logged(&driver, "re-placing from placement 2 to 1 of 2 (grow)"),
        "the drain's end logs the grow line"
    );
    answer_open(&mut driver);
    assert!(driver.core().residents.contains(&d), "D is resident again");
    assert_eq!(
        active(&driver, d),
        Some(d_placements[0]),
        "the queued turns load D on [0, 1]"
    );
    assert!(driver.core().replacing.is_empty(), "the re-place is done");
    for turn in [queued1, queued2, arrival] {
        assert!(
            matches!(state(&driver, turn), TurnState::Running { .. }),
            "turn {turn:?} is granted after the reload"
        );
        request_ended(&mut driver, turn);
        assert!(
            matches!(state(&driver, turn), TurnState::Left),
            "turn {turn:?} ends left, not failed"
        );
    }
    assert!(driver.core().queue.is_empty(), "no turn of D is left in the queue");
    assert!(!logged(&driver, "drain cancelled"), "a clean drain never cancels");
    driver.assert_invariants();
}

/// Pins: a request for Q (needing card 1) arriving during the drain cancels
/// it - the pick no longer names `[0, 1]` - and D's queued turns are granted
/// on `[0]` with D never ended.
#[test]
fn a_request_for_the_preferred_card_cancels_the_drain() {
    let (mut driver, d, d_placements, q, running, queued1, queued2) = busy_setup(true);
    assert_eq!(
        driver.core().replacing.get(&d),
        Some(&ReplaceKind::Drain),
        "the drain is under way"
    );
    let q_turn = driver.join(q);
    assert!(
        matches!(state(&driver, q_turn), TurnState::Queued { .. }),
        "Q queues to load"
    );
    assert!(driver.core().replacing.is_empty(), "the drain is cancelled");
    assert!(logged(&driver, "drain cancelled:"), "the cancellation is logged");
    assert_eq!(active(&driver, d), Some(d_placements[1]), "D still stands on [0]");
    assert!(!unload_started(&driver, d), "D's engine was never ended");
    for turn in [queued1, queued2] {
        assert!(
            matches!(state(&driver, turn), TurnState::Running { .. }),
            "turn {turn:?} is granted on [0] once the drain cancels"
        );
    }
    request_ended(&mut driver, running);
    request_ended(&mut driver, queued1);
    request_ended(&mut driver, queued2);
    answer_open(&mut driver);
    assert!(driver.core().residents.contains(&q), "Q loads on card 1");
    assert!(driver.core().residents.contains(&d), "D is still resident on [0]");
    assert_eq!(active(&driver, d), Some(d_placements[1]), "D stays on [0]");
    assert!(
        matches!(state(&driver, q_turn), TurnState::Running { .. })
            || matches!(state(&driver, q_turn), TurnState::Left),
        "Q's turn is granted, not failed"
    );
    driver.assert_invariants();
}

/// Pins: with the switch off the same busy setup starts no drain and D's
/// turns are granted as today, on `[0]`.
#[test]
fn no_drain_with_the_switch_off() {
    let (mut driver, d, d_placements, _q, running, queued1, queued2) = busy_setup(false);
    assert!(driver.core().replacing.is_empty(), "no re-place is under way");
    assert!(
        !logged(&driver, "draining to re-place"),
        "no drain line with the switch off"
    );
    assert_eq!(active(&driver, d), Some(d_placements[1]), "D stands on [0]");
    for turn in [queued1, queued2] {
        assert!(
            matches!(state(&driver, turn), TurnState::Running { .. }),
            "turn {turn:?} is granted as today, on [0]"
        );
    }
    request_ended(&mut driver, running);
    request_ended(&mut driver, queued1);
    request_ended(&mut driver, queued2);
    assert_eq!(active(&driver, d), Some(d_placements[1]), "D stays on [0] while busy");
    assert!(driver.core().replacing.is_empty(), "nothing is re-placing");
    driver.assert_invariants();
}

/// Pins: an idle D with the switch on takes the existing grow path after the
/// grace (no drain line).
#[test]
fn an_idle_model_still_grows_after_the_grace() {
    let (mut driver, d, d_placements, _q) = setup(true);
    driver.advance(Duration::from_secs(59));
    assert!(!unload_started(&driver, d), "no ending before the grace runs out");
    driver.advance(Duration::from_secs(2));
    assert!(unload_started(&driver, d), "the grace arms the grow ending");
    assert!(!logged(&driver, "draining to re-place"), "an idle model never drains");
    assert_eq!(
        driver.core().replacing.get(&d),
        Some(&ReplaceKind::Grow),
        "the idle path books a grow, not a drain"
    );
    answer_open(&mut driver);
    assert!(driver.core().residents.contains(&d), "D is resident again");
    assert_eq!(
        active(&driver, d),
        Some(d_placements[0]),
        "the reload lands D on [0, 1]"
    );
    assert!(driver.core().replacing.is_empty(), "the re-place is done");
    driver.assert_invariants();
}

/// Pins: a newcomer's load taking card 0 while D drains cancels the drain
/// (shrink wins), D is not ended by the drain, and no turn is dropped - the
/// newcomer ends up resident on `[0]`.
#[test]
fn a_newcomer_taking_card_zero_cancels_the_drain() {
    let (mut driver, d, d_placements, _q, running, queued1, queued2) = busy_setup(true);
    assert_eq!(
        driver.core().replacing.get(&d),
        Some(&ReplaceKind::Drain),
        "the drain is under way"
    );
    let (n, n_placements) = add(&mut driver, "N", None, &[&[0]], None);
    let n_turn = driver.join(n);
    assert!(
        matches!(state(&driver, n_turn), TurnState::Queued { .. }),
        "N queues for card 0"
    );
    assert!(driver.core().replacing.is_empty(), "the drain is cancelled");
    assert!(logged(&driver, "drain cancelled:"), "the cancellation is logged");
    assert_eq!(active(&driver, d), Some(d_placements[1]), "D still stands on [0]");
    request_ended(&mut driver, running);
    request_ended(&mut driver, queued1);
    request_ended(&mut driver, queued2);
    answer_open(&mut driver);
    assert!(driver.core().residents.contains(&n), "the newcomer is resident");
    assert_eq!(active(&driver, n), Some(n_placements[0]), "the newcomer took card 0");
    assert!(driver.core().queue.is_empty(), "no turn is left queued");
    assert!(
        matches!(state(&driver, n_turn), TurnState::Running { .. })
            || matches!(state(&driver, n_turn), TurnState::Left),
        "the newcomer's turn is granted, not failed"
    );
    driver.assert_invariants();
}

/// Pins: a swap under way - blocking as `grow_blocked` does - cancels the
/// drain even though the pick still names `[0, 1]` free (the newcomer needs
/// only card 2), and restores admission at once, with D never ended.
#[test]
fn a_swap_under_way_cancels_the_drain() {
    // D drains on its running turn; the disjoint newcomer then queues and
    // its load beside D opens in that event's pass, after the drain check.
    // The next event sees the swap under way and cancels the drain, though
    // the pick still names `[0, 1]` free.
    let (mut driver, d, d_placements, _q) = setup(true);
    let running = driver.join(d);
    assert!(
        matches!(state(&driver, running), TurnState::Running { .. }),
        "D's first turn runs"
    );
    assert_eq!(
        driver.core().replacing.get(&d),
        Some(&ReplaceKind::Drain),
        "the drain is under way"
    );
    let (n, _) = add(&mut driver, "N", Some(2), &[], None);
    let n_turn = driver.join(n);
    assert!(
        matches!(state(&driver, n_turn), TurnState::Queued { .. }),
        "N queues to load on card 2"
    );
    assert!(driver.core().swap.is_some(), "the newcomer loads beside on card 2");
    assert_eq!(
        driver.core().replacing.get(&d),
        Some(&ReplaceKind::Drain),
        "the swap opened after the drain check, so the drain still stands"
    );
    driver.advance(Duration::ZERO);
    assert!(
        driver.core().replacing.is_empty(),
        "the swap under way cancels the drain"
    );
    assert!(logged(&driver, "drain cancelled:"), "the cancellation is logged");
    assert_eq!(active(&driver, d), Some(d_placements[1]), "D still stands on [0]");
    assert!(!unload_started(&driver, d), "D's engine was never ended");
    // With the running turn over and no queued turn, D is idle and the
    // grace has not run, so D stays on `[0]` - the cancel stands.
    request_ended(&mut driver, running);
    answer_open(&mut driver);
    assert!(driver.core().residents.contains(&n), "the newcomer is resident");
    assert!(driver.core().residents.contains(&d), "D is still resident");
    assert_eq!(active(&driver, d), Some(d_placements[1]), "D stays on [0]");
    assert!(
        matches!(state(&driver, n_turn), TurnState::Running { .. })
            || matches!(state(&driver, n_turn), TurnState::Left),
        "the newcomer's turn is granted, not failed"
    );
    driver.assert_invariants();
}
