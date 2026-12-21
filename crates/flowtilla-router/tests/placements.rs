//! Placements on the router at the Core level (`docs/plan.md` §6, tasks 8a-8b):
//! the placement a model loads on and the lifecycle that ends it, re-picks it
//! and keeps it, ported from `serve/tests/test_router.py` classes `Placements`,
//! `LonePlaced` and `Cards`.
//!
//! A request is a `Driver::join`, its load the `Event::OpDone` the test answers,
//! the engine's event log (`("start", name)` / `("end", name)`) the
//! `Effect::StartOp` the core emits, the line `Router._place` prints the
//! `Effect::Log` `choice::place` says, and `Router._cards(svc)` the reading
//! `choice::conflicts` is the public face of (the exact set `cards_of` answers
//! with is private to `choice.rs` - rule S6's single source - so the port pins
//! the same reading through the one public place every landed consumer reads).
//!
//! ## Adapted where the Core has no counterpart yet
//!
//! - The unload transaction (F10) is `schedule::on_unload` and is driven for real
//!   (`Event::Unload` and the engine's `OpDone`): where a test needs an unloaded
//!   model it sends the command and answers the ending it opens. The one half
//!   still moved by hand is the single-model router's - F10 answers it by calling
//!   `svc.unload(idle_for)` directly, which leaves the model its only resident,
//!   and no `Config` flag tells the two routers apart.
//! - The failure transaction (F1) is driven for real too: a failed load's
//!   `OpDone` is the one event that runs F7's placement cleanup
//!   (`placements::on_failed_load`) and F1's batch failure, so the port sends it
//!   and reads the effects it answers with.
//! - `/v1/load` answers through the load op the handler runs; the 200 is the
//!   handler's (tasks 12b/HTTP), so the port asserts no refusal and the
//!   placement line and the started load. A resident that has not loaded is
//!   placed and loaded by the load command, because the join-admit half of
//!   `schedule::grant` that Python's `join` uses for that is not landed yet.
//! - A Python engine whose `up` flag flips by itself is a replica whose death
//!   the router has not observed: `Resident { pid: None }` is exactly that
//!   state (`core/types.rs`: "or `None` where it died without being observed");
//!   an exit the actor watched is the `Event::ProcessExited` the port sends.
//! - A Python vision sidecar (`FakeEncoder`) is a pid of the engine's process
//!   tree at the Core (R1.2 `_own_pids`), so the port reads the spawn as the
//!   encoder's start and the tree's retirement as its end.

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

use flowtilla_hw::hardware::{CardReading, GpuProcess, Snapshot};
use flowtilla_router::choice::{self, Reason};
use flowtilla_router::core::state::{Config, Model, Placement, Replica};
use flowtilla_router::core::types::{
    Card, Effect, Event, Generation, Load, ModelId, Need, OpId, OpKind, OpResult, Outcome, PlacementId, ReplicaId,
    ReplicaState, Reply, TurnId, TurnState, Unload,
};
use flowtilla_router::driver::Driver;
use flowtilla_router::placements;
use flowtilla_router::views;

/// A GiB in MiB, as the Python's `10 * 1024` figures read.
const GIB: u64 = 1024;

/// The total VRAM of a card in a reading, which no rule of this file reads.
const TOTAL_MIB: u64 = 80 * GIB;

/// The pids the tests give a spawned engine and its vision sidecar (rule R1.2).
const MAIN_PID: u32 = 7400;
const SIDECAR_PID: u32 = 7401;

/// The pid of a process the router did not start (the Python's `taken` default).
const OUTSIDE_PID: u32 = 4242;

/// The five models `Placements.make_router` builds, under the letters it gives
/// them. `A` is `gpu_indices = [0]`, `B` `gpu_indices = [2]` (tests that move B
/// pin its card first), `C` is `placed("C", [0, 1], [1])` - the split over both
/// cards, or card 1 alone - and `D` `placed("D", [0], [1])`, one card each.
struct Table {
    a: ModelId,
    b: ModelId,
    c: ModelId,
    d: ModelId,
    c_placements: Vec<PlacementId>,
    d_placements: Vec<PlacementId>,
}

/// `Placements.make_router`: those four models and `co_resident=True` (T4).
fn table() -> (Driver, Table) {
    let mut driver = Driver::new(Config {
        co_resident: true,
        ..Config::default()
    });
    let a = add(&mut driver, "A", Some(0), &[], None).0;
    let b = add(&mut driver, "B", Some(2), &[], None).0;
    let (c, c_placements) = add(&mut driver, "C", None, &[&[0, 1], &[1]], None);
    let (d, d_placements) = add(&mut driver, "D", None, &[&[0], &[1]], None);
    (
        driver,
        Table {
            a,
            b,
            c,
            d,
            c_placements,
            d_placements,
        },
    )
}

/// Write a model with its one replica and, for each card set of `on`, one
/// placement in the group `groups` gives it - the Python's
/// `self.svcs["A"].gpu_indices = [0]` for a model with no placements and
/// `Base.placed` for one with. `own` is the card a model with no placements
/// reports for its replica (S6).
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

/// Pin a model's engine to `cards` (S6): what a test's
/// `self.svcs["B"].gpu_indices = [1]` line does.
fn pin(driver: &mut Driver, model: ModelId, cards: &[Card]) {
    let replica = engine(driver, model);
    let standing: BTreeSet<Card> = cards.iter().copied().collect();
    driver.core_mut().replicas.get_mut(&replica).expect("the engine").cards = Some(standing);
}

/// True where the model's card set covers `card`, and false where it does not:
/// the ported twin of `self.router._cards(svc) == frozenset(cards)`.
///
/// adapted: `cards_of` is private to `choice.rs` (rule S6's single source, and
/// the module's one-file rule), and its public face - the one place every
/// landed consumer reads the clash from - is `choice::conflicts`. A plain probe
/// model standing on `card` alone conflicts exactly when the two sets meet, and
/// an unknown set conflicts with every probe (R1.11); the probes load nothing
/// and queue nothing, so they move no book (the invariants stand).
fn cards_cover(driver: &mut Driver, model: ModelId, card: Card) -> bool {
    let name = format!("probe {card}");
    let existing = driver
        .core()
        .models
        .iter()
        .find(|(_, entry)| entry.name == name)
        .map(|(id, _)| *id);
    let probe = existing.unwrap_or_else(|| add(driver, &name, Some(card), &[], None).0);
    choice::conflicts(driver.core(), model, probe)
}

/// The model's first engine, the primary (P1).
fn engine(driver: &Driver, model: ModelId) -> ReplicaId {
    driver.core().models[&model].replicas[0]
}

/// The engine's event log as the Python keeps it (S1): a `Load` op is a
/// `("start", name)` and an `Unload` op an `("end", name)`, one line per op.
fn engine_events(driver: &Driver) -> Vec<String> {
    let core = driver.core();
    driver
        .effects()
        .iter()
        .filter_map(|effect| match effect {
            Effect::StartOp { replica, kind, .. } => {
                let model = core.replicas.get(replica)?.model;
                let name = core.models.get(&model)?.name.as_str();
                let word = match kind {
                    OpKind::Load => "start",
                    OpKind::Unload => "end",
                    OpKind::Park | OpKind::Evict | OpKind::Sleep | OpKind::WakeFromSleep => {
                        return None;
                    }
                };
                Some(format!("{word} {name}"))
            }
            Effect::Reply(_)
            | Effect::Kill { .. }
            | Effect::PersistRamNeeds
            | Effect::ReadRam
            | Effect::PidProbe { .. }
            | Effect::ApplyVramReserve { .. }
            | Effect::RequestAccounted { .. }
            | Effect::TotalsReset { .. }
            | Effect::Log { .. } => None,
        })
        .collect()
}

/// The placement lines `Router._place` printed, in order: `choice::place` says
/// them, and they name the cards and the reason (R1.8).
fn placed_lines(driver: &Driver, model: ModelId) -> Vec<String> {
    let name = driver.core().models[&model].name.clone();
    placed_lines_named(driver.effects(), &name)
}

/// The placement lines one step's own effects carry.
fn placed_lines_named(effects: &[Effect], name: &str) -> Vec<String> {
    effects
        .iter()
        .filter_map(|effect| {
            if let Effect::Log { line } = effect {
                line.contains(&format!("[server] {name} on cards"))
                    .then(|| line.clone())
            } else {
                None
            }
        })
        .collect()
}

/// The ops of one shape a step's effects started.
fn started_kinds(effects: &[Effect]) -> Vec<OpKind> {
    effects
        .iter()
        .filter_map(|effect| {
            let Effect::StartOp { kind, .. } = effect else {
                return None;
            };
            Some(*kind)
        })
        .collect()
}

/// How many loads the model's engine started (the Python counts the placement's
/// own engine start; at the Core a placed model loads the op opened on its
/// engine, and the placement it loads on is what `active` says at the time).
fn loads(driver: &Driver, model: ModelId) -> usize {
    let replica = engine(driver, model);
    driver
        .effects()
        .iter()
        .filter(|effect| matches!(effect, Effect::StartOp { replica: at, kind: OpKind::Load, .. } if *at == replica))
        .count()
}

/// How many endings the model's engine started (the Python's `("end", ...)`).
fn ends(driver: &Driver, model: ModelId) -> usize {
    let replica = engine(driver, model);
    driver
        .effects()
        .iter()
        .filter(|effect| matches!(effect, Effect::StartOp { replica: at, kind: OpKind::Unload, .. } if *at == replica))
        .count()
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
/// answer is out and the handler's finally has left the turn): the join takes
/// its turn, the pass loads the model, the turn is served and the engine
/// releases it (T11). The turn is gone when this returns, as the Python's is.
fn chat(driver: &mut Driver, model: ModelId) -> TurnId {
    let turn = driver.join(model);
    answer_open(driver);
    request_ended(driver, turn);
    turn
}

/// The same, with the engine's process reported up before the load answers, so
/// the resident carries a pid the tests can see die (R1.2, design.md §4.1).
fn chat_spawned(driver: &mut Driver, model: ModelId, pids: &[u32]) -> TurnId {
    let turn = driver.join(model);
    let (op, kind) = started_ops(driver).first().copied().expect("the load op is open");
    assert_eq!(kind, OpKind::Load, "a chat's first open op is the load");
    let replica = engine(driver, model);
    let generation = load_generation(driver, model);
    driver.step(Event::Spawned {
        replica,
        generation,
        pids: pids.to_vec(),
    });
    driver.complete_op(op, Ok(OpResult::Loaded { measured_mib: None }));
    answer_open(driver);
    request_ended(driver, turn);
    turn
}

/// The generation the model's loading replica is at (the one `Spawned` names).
fn load_generation(driver: &Driver, model: ModelId) -> Generation {
    let replica = engine(driver, model);
    let state = &driver.core().replicas[&replica].state;
    let ReplicaState::Loading { generation, .. } = state else {
        panic!("the engine is {state:?}, not loading");
    };
    *generation
}

/// The generation the model's resident replica is at (the one a later
/// `ProcessExited` names).
fn resident_generation(driver: &Driver, model: ModelId) -> Generation {
    let replica = engine(driver, model);
    let state = &driver.core().replicas[&replica].state;
    let ReplicaState::Resident { generation, .. } = state else {
        panic!("the engine is {state:?}, not resident");
    };
    *generation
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
/// answer is the `OpDone` that ends it - the model leaves `residents`, `current`
/// is the last one left and the claim goes with it.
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

/// The books the single-model router's unload leaves (F10: the single-model
/// path calls `Service.unload` directly, which clears `active` only - the model
/// stays its only resident).
///
/// adapted: still moved by hand. [`unload`] drives `Event::Unload`, and
/// `schedule::on_unload` is the co-resident router's: it removes the model from
/// `residents` when its last engine is down, where the Python's
/// `Router.unload` answers a single-model router by calling `svc.unload(idle_for)`
/// and leaving the model its only resident (`serve/router.py` L837-847). Nothing
/// in `Config` tells the two routers apart - there is no `multi` flag - so the
/// single-model half of F10 has no Core path to drive yet.
fn emulate_single_unload(driver: &mut Driver, model: ModelId) {
    let replica = engine(driver, model);
    {
        let core = driver.core_mut();
        if let Some(entry) = core.replicas.get_mut(&replica) {
            entry.state = ReplicaState::Cold;
        }
        if let Some(entry) = core.models.get_mut(&model) {
            entry.active = None;
        }
        choice::end_choice(core, model);
    }
    driver.assert_invariants();
}

/// A failed load's whole transaction at the Core (rules F1 and F7): the
/// `OpDone` that fails the load. It is the one event `schedule`'s failure path
/// runs, and everything the Python's `Router.load` except path does rides it -
/// F7's placement cleanup (`placements::on_failed_load`: the engine and the
/// encoder the start brought up are ended, the model stands on no placement any
/// more and its pick goes) and F1's batch failure.
///
/// A start whose spawn booked a process takes its restart try first
/// (`RESTART_TRIES`, `ProcessEngine.restart`), so the failure that reaches F1 is
/// the last one; both steps' effects are returned, in order.
fn fail_load(driver: &mut Driver, op: OpId, error: Outcome) -> Vec<Effect> {
    let mark = driver.mark();
    let mut effects = driver.complete_op(op, Err(error.clone()));
    if let Some(retry) = last_load(driver.effects_since(mark)) {
        effects.extend(driver.complete_op(retry, Err(error)));
    }
    driver.assert_invariants();
    effects
}

/// The `Load` op a step's effects started, the last of them (design.md §4.1).
fn last_load(effects: &[Effect]) -> Option<OpId> {
    effects.iter().rev().find_map(|effect| match effect {
        Effect::StartOp {
            op, kind: OpKind::Load, ..
        } => Some(*op),
        Effect::StartOp { .. }
        | Effect::Reply(_)
        | Effect::Kill { .. }
        | Effect::PersistRamNeeds
        | Effect::ReadRam
        | Effect::PidProbe { .. }
        | Effect::ApplyVramReserve { .. }
        | Effect::RequestAccounted { .. }
        | Effect::TotalsReset { .. }
        | Effect::Log { .. } => None,
    })
}

/// The pids the core asked the actor to end, in order (design.md §4.1: "only the
/// actor kills").
fn kills(effects: &[Effect]) -> Vec<u32> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::Kill { pid } => Some(*pid),
            Effect::StartOp { .. }
            | Effect::Reply(_)
            | Effect::PersistRamNeeds
            | Effect::ReadRam
            | Effect::PidProbe { .. }
            | Effect::ApplyVramReserve { .. }
            | Effect::RequestAccounted { .. }
            | Effect::TotalsReset { .. }
            | Effect::Log { .. } => None,
        })
        .collect()
}

/// True where two models clash on a card (the Python's `no_two_residents_
/// share_a_card` reads `_conflict`; here `choice::conflicts`).
fn clash(driver: &Driver, a: ModelId, b: ModelId) -> bool {
    choice::conflicts(driver.core(), a, b)
}

/// The Python's `no_two_residents_share_a_card` over the current residents.
fn assert_no_shared_card(driver: &Driver) {
    let residents = driver.core().residents.clone();
    for (index, first) in residents.iter().copied().enumerate() {
        for second in residents[index + 1..].iter().copied() {
            assert!(
                !clash(driver, first, second),
                "residents share a card: {first:?} {second:?}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Placements
// ---------------------------------------------------------------------------

/// Python: tests/test_router.py::Placements::test_a_placement_is_not_lost_when_another_one_loads
#[test]
fn a_placement_is_not_lost_when_another_one_loads() {
    let (mut driver, t) = table();
    chat(&mut driver, t.a);
    chat(&mut driver, t.c); // card 1 alone, beside A
    assert_eq!(driver.core().models[&t.c].active, Some(t.c_placements[1]));
    unload(&mut driver, t.c);
    unload(&mut driver, t.a);
    chat(&mut driver, t.c); // both cards free: the split again
    assert_eq!(driver.core().models[&t.c].active, Some(t.c_placements[0]));
    // the split's engine started exactly once: the split is said once (and two
    // loads ran in all, the first on the other placement).
    assert_eq!(
        placed_lines(&driver, t.c),
        vec![
            "[server] C on cards [1] (placement 2 of 2, free)".to_string(),
            "[server] C on cards [0, 1] (placement 1 of 2, free)".to_string(),
        ]
    );
    assert_eq!(loads(&driver, t.c), 2);
    // _cards(C) is the split's {0, 1}, and the model is never its own placement.
    assert!(cards_cover(&mut driver, t.c, 0) && cards_cover(&mut driver, t.c, 1));
    assert!(!cards_cover(&mut driver, t.c, 2));
    assert_eq!(driver.core().models[&t.c].placements, t.c_placements);
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Placements::test_a_failed_load_ends_the_placement_it_tried
#[test]
fn a_failed_load_ends_the_placement_it_tried() {
    let (mut driver, t) = table();
    let turn = driver.join(t.c);
    let (op, _) = started_ops(&driver).first().copied().expect("the load is open");
    let replica = engine(&driver, t.c);
    let generation = load_generation(&driver, t.c);
    // UpThenFail: the process is running when the load raises.
    driver.step(Event::Spawned {
        replica,
        generation,
        pids: vec![MAIN_PID],
    });
    let effects = fail_load(
        &mut driver,
        op,
        Outcome::EngineDied {
            message: "up then boom".into(),
        },
    );
    // the engine it raised on is ended, not left running (the Python asserts
    // the ("end", ...) event and `up == False`), and nothing is placed.
    assert_eq!(kills(&effects), vec![MAIN_PID]);
    assert_eq!(driver.core().replicas[&engine(&driver, t.c)].state, ReplicaState::Cold);
    assert_eq!(driver.core().models[&t.c].active, None);
    assert!(matches!(driver.core().turns[&turn].state, TurnState::Failed));
    // the killed engine's exit is observed and touches nothing (state is Cold).
    driver.step(Event::ProcessExited {
        pid: MAIN_PID,
        generation,
    });
    chat(&mut driver, t.a); // A takes card 0
    chat(&mut driver, t.c); // and C loads beside it, on card 1
    assert_eq!(driver.core().models[&t.c].active, Some(t.c_placements[1]));
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Placements::test_with_both_cards_free_it_loads_its_first_placement
#[test]
fn with_both_cards_free_it_loads_its_first_placement() {
    let (mut driver, t) = table();
    chat(&mut driver, t.c);
    assert_eq!(driver.core().models[&t.c].active, Some(t.c_placements[0]));
    assert_eq!(loads(&driver, t.c), 1); // the split started; "C on 1" never
    assert_eq!(
        placed_lines(&driver, t.c),
        vec!["[server] C on cards [0, 1] (placement 1 of 2, free)".to_string()]
    );
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Placements::test_a_model_on_card_zero_it_loads_its_second_placement_beside_it
#[test]
fn a_model_on_card_zero_it_loads_its_second_placement_beside_it() {
    let (mut driver, t) = table();
    chat(&mut driver, t.a);
    // a second A request keeps A generating (the Python's held-back reply)
    // while C queues behind it and loads beside (T14).
    let turn_a = driver.join(t.a);
    driver.join(t.c);
    answer_open(&mut driver);
    request_ended(&mut driver, turn_a);
    assert_eq!(ends(&driver, t.a), 0); // A kept its card and its reply
    assert_eq!(driver.core().models[&t.c].active, Some(t.c_placements[1]));
    assert_eq!(driver.core().residents, vec![t.a, t.c]);
    assert!(!clash(&driver, t.a, t.c));
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Placements::test_a_request_for_the_card_zero_model_drains_the_split_one_and_it_reloads_beside
#[test]
fn a_request_for_the_card_zero_model_drains_the_split_one_and_it_reloads_beside() {
    let (mut driver, t) = table();
    chat(&mut driver, t.c); // split over 0, 1
    assert_eq!(driver.core().models[&t.c].active, Some(t.c_placements[0]));
    chat(&mut driver, t.a); // A shares card 0: C ends for it
    assert_eq!(ends(&driver, t.c), 1);
    assert!(!driver.core().residents.contains(&t.c));
    chat(&mut driver, t.c); // card 1 is free beside A now
    assert_eq!(driver.core().models[&t.c].active, Some(t.c_placements[1]));
    assert_eq!(loads(&driver, t.c), 2); // ... and its engine started again, beside
    assert_eq!(ends(&driver, t.a), 0);
    assert!(!clash(&driver, t.a, t.c));
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Placements::test_a_model_without_placements_is_untouched
#[test]
fn a_model_without_placements_is_untouched() {
    let (mut driver, t) = table();
    chat(&mut driver, t.a);
    chat(&mut driver, t.b);
    assert_eq!(
        engine_events(&driver),
        vec!["start A".to_string(), "start B".to_string()]
    );
    assert!(cards_cover(&mut driver, t.a, 0)); // _cards(A) == {0}
    assert!(!cards_cover(&mut driver, t.a, 1));
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Placements::test_unload_ends_the_active_placement
#[test]
fn unload_ends_the_active_placement() {
    let (mut driver, t) = table();
    chat(&mut driver, t.a);
    chat(&mut driver, t.c); // C loads card 1 alone beside A
    assert_eq!(driver.core().models[&t.c].active, Some(t.c_placements[1]));
    // The unload transaction (F10) is `schedule::on_unload`, driven for real;
    // what 8a owns is that the placement ends with the engine - the C-on-0-1
    // placement was never the active one and stays untouched either way.
    unload(&mut driver, t.c);
    assert_eq!(driver.core().models[&t.c].active, None);
    assert_eq!(driver.core().residents, vec![t.a]); // A still answers
    assert_eq!(driver.core().current, Some(t.a));
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Placements::test_a_failed_load_leaves_no_active_placement
#[test]
fn a_failed_load_leaves_no_active_placement() {
    let (mut driver, t) = table();
    driver.join(t.c);
    let (op, _) = started_ops(&driver).first().copied().expect("the load is open");
    // the engine fails before it is ready: no Spawned, nothing is running.
    let effects = fail_load(&mut driver, op, Outcome::EngineDied { message: "boom".into() });
    // nothing came up, so nothing must be ended
    assert!(kills(&effects).is_empty(), "{effects:?}");
    assert_eq!(driver.core().replicas[&engine(&driver, t.c)].state, ReplicaState::Cold);
    assert_eq!(driver.core().models[&t.c].active, None);
    assert!(!driver.core().residents.contains(&t.c)); // not loaded, not resident
    driver.assert_invariants();
}

/// The same rule on the F9 load's overrun arm. A `/v1/load` start that ran out
/// its op deadline is reported by `crate::core::dispatch`'s sweep, which owns
/// that op's books - the op, the replica's state and the line - but the placement
/// the start tried is F7's cleanup's, and the Python's `Router.load` exception
/// path ends it whatever the engine did (`Service.unload` through
/// `serve/router.py` L1497-1505, the one call the in-bound failure makes). A
/// placement left standing would put the next `/v1/load` on the placement the
/// failed start never left, which is R1.9's "it did not load: the next try picks
/// again".
#[test]
fn an_overran_load_leaves_no_active_placement() {
    let (mut driver, t) = table();
    // F9's `/v1/load` on a model the router counts but has not loaded: the
    // command places it and the worker's load hook starts its engine, and no
    // swap is under way, so its failure is F9's and not F1's.
    driver.core_mut().residents.push(t.c);
    driver.core_mut().current = Some(t.c);
    driver.step(Event::Load(Load {
        turn: driver.core().next_turn(),
        model: t.c,
    }));
    let (op, _) = started_ops(&driver).first().copied().expect("the load is open");
    assert!(
        driver.core().models[&t.c].active.is_some(),
        "the load command placed C: {:?}",
        driver.core().models[&t.c].active
    );
    assert!(
        driver.core().swap.is_none(),
        "F9's load opens no swap: {:?}",
        driver.core().swap
    );
    // The start overruns its bound, so the sweep is what reports it - with the
    // op still in the table, as `deliver_overrun` delivers it.
    driver
        .core_mut()
        .ops
        .get_mut(&op)
        .expect("the load is in the table")
        .deadline = driver.now();

    let mark = driver.mark();
    let _ = driver.advance(Duration::from_secs(1));
    let swept = driver.effects_since(mark).to_vec();
    assert_eq!(
        driver.core().models[&t.c].active,
        None,
        "F7's cleanup ran on the overrun too, as it does on an in-bound failure: {swept:?}"
    );
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Placements::test_use_ends_a_model_still_running_on_another_placement
#[test]
fn use_ends_a_model_still_running_on_another_placement() {
    let (mut driver, t) = table();
    chat_spawned(&mut driver, t.c, &[MAIN_PID]); // loaded on placement 0, process up
    assert_eq!(driver.core().models[&t.c].active, Some(t.c_placements[0]));
    // adapted: the Python calls `Service.use` directly (the router would not do
    // this while loaded); the Core's entry point is `placements::use_placement`.
    // The replica is Resident, so its ending is not a Kill: it opens as an
    // `Unload` op (the `QUIT` ladder), the replica stands `Unloading` until
    // the op's `OpDone` moves it `Cold`, and no pid is killed.
    let now = driver.now();
    let effects = placements::use_placement(driver.core_mut(), t.c, t.c_placements[1], now);
    assert!(
        !kills(&effects).contains(&MAIN_PID),
        "a Resident replica's ending must not kill its pid: {effects:?}"
    );
    assert!(
        matches!(&effects[..], [Effect::StartOp { replica, kind: OpKind::Unload, .. }] if *replica == engine(&driver, t.c)),
        "the ending opens as an Unload op for the replica: {effects:?}"
    );
    assert_eq!(driver.core().models[&t.c].active, Some(t.c_placements[1]));
    // the engine now stands on the placement it moved to (gpu_indices == [1]).
    assert_eq!(
        driver.core().replicas[&engine(&driver, t.c)].cards,
        Some(BTreeSet::from([1]))
    );
    let ReplicaState::Unloading { op, .. } = &driver.core().replicas[&engine(&driver, t.c)].state else {
        panic!(
            "the replica is {:?}, not Unloading",
            driver.core().replicas[&engine(&driver, t.c)].state
        );
    };
    let op = *op;
    driver.complete_op(op, Ok(OpResult::Done));
    assert_eq!(driver.core().replicas[&engine(&driver, t.c)].state, ReplicaState::Cold);
    assert_eq!(driver.core().models[&t.c].active, Some(t.c_placements[1]));
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Placements::test_a_dead_engine_lets_the_next_load_pick_again
#[test]
fn a_dead_engine_lets_the_next_load_pick_again() {
    let (mut driver, t) = table();
    // c.use(c.placements[0]): placed on the split with no engine running ("the
    // engine then ended by itself" is the state the replica is already in: Cold,
    // nothing was ever observed).
    let now = driver.now();
    let effects = placements::use_placement(driver.core_mut(), t.c, t.c_placements[0], now);
    assert_eq!(effects, Vec::new()); // nothing runs on a placement with no engine
    chat(&mut driver, t.a); // A takes card 0
    chat(&mut driver, t.c); // and C picks the card that is free
    assert_eq!(driver.core().models[&t.c].active, Some(t.c_placements[1]));
    assert_eq!(loads(&driver, t.c), 1); // ("start", "C on 1"); the split never started
    assert_eq!(
        placed_lines(&driver, t.c),
        vec!["[server] C on cards [1] (placement 2 of 2, free)".to_string()]
    );
    assert_eq!(ends(&driver, t.a), 0); // A was never ended for it
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Placements::test_a_dead_placed_model_does_not_load_over_a_resident_one
#[test]
fn a_dead_placed_model_does_not_load_over_a_resident_one() {
    let (mut driver, t) = table();
    pin(&mut driver, t.b, &[1]); // the card C is on, as the sequence has it
    chat(&mut driver, t.a);
    chat(&mut driver, t.c); // C on card 1 beside it
    assert_eq!(driver.core().models[&t.c].active, Some(t.c_placements[1]));
    assert_no_shared_card(&driver);
    // C's engine died unobserved: the chat left it Resident with no pid seen,
    // which is exactly `up = False` to a router that was not told. Its
    // `Router.unload` answers "not loaded" and ends the placement with the
    // engine (F10's `Service.unload`), which is what `unload` drives.
    unload(&mut driver, t.c);
    assert_eq!(driver.core().models[&t.c].active, None);
    chat(&mut driver, t.b); // B takes card 1
    assert_no_shared_card(&driver);
    chat(&mut driver, t.c); // C comes back, draining what stands on its cards now
    assert!(!driver.core().residents.contains(&t.a)); // drained for it, not left on card 0
    assert_no_shared_card(&driver);
    assert!(driver.core().residents.contains(&t.c));
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Placements::test_a_dead_placed_model_is_not_ended_for_nothing
#[test]
fn a_dead_placed_model_is_not_ended_for_nothing() {
    let (mut driver, t) = table();
    chat(&mut driver, t.c); // C split over both cards
                            // its engine died unobserved (a resident with no observed pid) and
                            // `Router.unload` answered "not loaded", ending the placement with
                            // the engine (F10's `Service.unload`).
    unload(&mut driver, t.c);
    chat(&mut driver, t.a); // A takes card 0: nothing is ended for it
    assert_eq!(ends(&driver, t.a), 0);
    chat(&mut driver, t.c); // C comes back on the card that is free
    assert_eq!(driver.core().models[&t.c].active, Some(t.c_placements[1]));
    assert_eq!(loads(&driver, t.c), 2); // the second load is the "C on 1" start
    assert_eq!(ends(&driver, t.a), 0); // A was never ended for it
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Placements::test_a_resident_with_nothing_placed_stands_on_its_first_placement
#[test]
fn a_resident_with_nothing_placed_stands_on_its_first_placement() {
    let (mut driver, t) = table();
    driver.core_mut().residents.extend([t.a, t.c]); // both resident, neither placed
    let standing = choice::placement_of(driver.core(), t.c, &[]);
    assert_eq!(standing, Some((t.c_placements[0], Some(Reason::Only))));
    // a pick (step 6) would have answered card 1's placement: A is resident on
    // card 0 - the first placement is the answer because step 5 asks nothing.
    assert!(cards_cover(&mut driver, t.c, 0)); // _cards(C) == {0, 1}
    assert!(cards_cover(&mut driver, t.c, 1));
    let core = driver.core_mut();
    core.residents.retain(|kept| *kept != t.a && *kept != t.c);
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Placements::test_a_single_placed_model_survives_unload_then_load
#[test]
fn a_single_placed_model_survives_unload_then_load() {
    let mut driver = Driver::new(Config {
        co_resident: true,
        ..Config::default()
    });
    let (c, model_placements) = add(&mut driver, "C", None, &[&[0, 1], &[1]], None);
    // the single-model router: its only model is resident before it has loaded.
    driver.core_mut().residents.push(c);
    driver.core_mut().current = Some(c);
    driver.assert_invariants();

    // adapted: `single.load(c)` is `place` plus the engine's load, which is what
    // `Event::Load` carries at the Core; the round-robin's move and the pick's
    // end ride the load's answer (rules R1.6, R1.9, landed in `schedule`).
    driver.step(Event::Load(Load {
        turn: driver.core().next_turn(),
        model: c,
    }));
    assert_eq!(driver.core().models[&c].active, Some(model_placements[0]));
    answer_open(&mut driver);
    assert!(matches!(
        driver.core().replicas[&engine(&driver, c)].state,
        ReplicaState::Resident { .. }
    ));

    emulate_single_unload(&mut driver, c); // the single path clears active only
    assert_eq!(driver.core().models[&c].active, None);
    assert_eq!(driver.core().residents, vec![c]);

    driver.step(Event::Load(Load {
        turn: driver.core().next_turn(),
        model: c,
    }));
    assert_eq!(driver.core().models[&c].active, Some(model_placements[0])); // again, not to itself
    answer_open(&mut driver);
    assert_eq!(loads(&driver, c), 2); // ("start", "C on 0-1") twice
    assert_eq!(
        placed_lines(&driver, c),
        vec![
            "[server] C on cards [0, 1] (placement 1 of 2, free)".to_string(),
            "[server] C on cards [0, 1] (placement 1 of 2, free)".to_string(),
        ]
    );
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Placements::test_pick_never_asks_for_the_cards_of_the_model_it_picks
#[test]
fn pick_never_asks_for_the_cards_of_the_model_it_picks() {
    let (mut driver, t) = table();
    driver.core_mut().residents.push(t.c); // nothing placed: the state that recursed
                                           // adapted: the Python wraps `_cards` to prove the pick never consults the
                                           // picked model; the Rust pick filters the model out of its own residents
                                           // list (`choice.rs`, rule R1.5's "`svc` itself is never consulted"), so the
                                           // reading cannot ask and the pick answers the first placement outright.
    let picked = choice::pick(driver.core(), t.c, &[]);
    assert_eq!(picked, Some((t.c_placements[0], Reason::Free)));
    let core = driver.core_mut();
    core.residents.retain(|kept| *kept != t.c);
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Placements::test_v1_load_places_the_model_it_loads
#[test]
fn v1_load_places_the_model_it_loads() {
    let (mut driver, t) = table();
    // resident already (its turn was granted at once) with its engine ended by
    // itself: the replica is Cold and nothing is placed.
    driver.core_mut().residents.push(t.c);
    driver.core_mut().current = Some(t.c);
    let effects = driver.step(Event::Load(Load {
        turn: driver.core().next_turn(),
        model: t.c,
    }));
    // adapted: the Python asserts the 200; at the Core that is "no refusal",
    // and the started op is the load the handler answers with the 200.
    assert!(!effects.iter().any(|effect| matches!(effect, Effect::Reply(_))));
    assert_eq!(
        placed_lines_named(&effects, "C"),
        vec!["[server] C on cards [0, 1] (placement 1 of 2, free)".to_string()]
    ); // the engine that ran was placed
    assert_eq!(started_kinds(&effects), vec![OpKind::Load]); // ("start", "C on 0-1")
    assert_eq!(driver.core().models[&t.c].active, Some(t.c_placements[0]));
    answer_open(&mut driver);
    assert!(cards_cover(&mut driver, t.c, 0) && cards_cover(&mut driver, t.c, 1)); // {0, 1}
    driver.assert_invariants();
}

/// The `/v1/load` of R1.10 (rule F9): every card the model could load on held
/// by a process the router did not start is nowhere, and the load is refused
/// before the busy check and before any engine starts.
#[test]
fn a_load_with_nowhere_to_load_is_refused_before_anything_starts() {
    let (mut driver, t) = table();
    // outside processes on both cards over `Config::outside_mib`: every card C
    // could load on is one the router may not use (R1.1).
    let taken_at = driver.now();
    let readings = (0..2)
        .map(|card| CardReading {
            cuda_index: Some(card),
            free_mib: Some(70 * GIB),
            nvml_index: card,
            processes: Some(vec![GpuProcess {
                pid: OUTSIDE_PID + card,
                used_mib: Some(10 * GIB),
            }]),
            total_mib: Some(TOTAL_MIB),
        })
        .collect();
    driver.step(Event::Hw(Snapshot {
        available_ram_mib: Some(64 * 1024),
        cards: readings,
        taken_at,
    }));
    let effects = driver.step(Event::Load(Load {
        turn: driver.core().next_turn(),
        model: t.c,
    }));
    // the refusal, and nothing else: no placement line, no load started.
    assert_eq!(effects.len(), 1);
    assert!(matches!(
        &effects[0],
        Effect::Reply(Reply::Error {
            error: Outcome::GpuBusy { .. }
        })
    ));
    assert_eq!(started_kinds(&effects), Vec::<OpKind>::new());
    assert_eq!(driver.core().models[&t.c].active, None);
    assert_eq!(loads(&driver, t.c), 0); // ("start", ...) never came
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Placements::test_a_resident_with_a_dead_engine_is_counted_on_the_placement_it_restarts_on
#[test]
fn a_resident_with_a_dead_engine_is_counted_on_the_placement_it_restarts_on() {
    let (mut driver, t) = table();
    pin(&mut driver, t.b, &[1]); // the card D's second placement is on
    chat(&mut driver, t.a);
    chat(&mut driver, t.d); // D beside it, on card 1
    assert_eq!(driver.core().models[&t.d].active, Some(t.d_placements[1]));
    // D's engine exits by itself, unobserved: still resident, counted on the
    // placement it has.
    assert!(driver.core().residents.contains(&t.d));
    assert!(cards_cover(&mut driver, t.d, 1)); // _cards(D) == {1}, the one load restarts on
    assert!(!cards_cover(&mut driver, t.d, 0));
    chat(&mut driver, t.b); // B must not load beside it: B drains D
    assert!(!driver.core().residents.contains(&t.d)); // drained
    assert_no_shared_card(&driver);
    chat(&mut driver, t.d); // and D comes back on a card nobody holds
    assert!(driver.core().residents.contains(&t.d));
    assert_no_shared_card(&driver);
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Placements::test_v1_load_does_not_move_a_resident_off_its_placement
#[test]
fn v1_load_does_not_move_a_resident_off_its_placement() {
    let (mut driver, t) = table();
    chat(&mut driver, t.a);
    chat_spawned(&mut driver, t.d, &[MAIN_PID]); // D on card 1 beside A, process up
    assert_eq!(driver.core().models[&t.d].active, Some(t.d_placements[1]));
    // its engine exited by itself - observed here (the actor watched the
    // process): F7 retires the engine, not the placement.
    let generation = resident_generation(&driver, t.d);
    driver.step(Event::ProcessExited {
        pid: MAIN_PID,
        generation,
    });
    assert!(driver.core().residents.contains(&t.d));
    assert_eq!(driver.core().models[&t.d].active, Some(t.d_placements[1]));
    let effects = driver.step(Event::Load(Load {
        turn: driver.core().next_turn(),
        model: t.d,
    }));
    // it reloads where it was, not on placements[0]: the place is a no-op, so
    // the load says no placement line at all...
    assert_eq!(placed_lines_named(&effects, "D"), Vec::<String>::new());
    // ... and starts on the card it stood on, never card 0.
    assert_eq!(started_kinds(&effects), vec![OpKind::Load]);
    answer_open(&mut driver);
    assert_eq!(driver.core().models[&t.d].active, Some(t.d_placements[1]));
    assert_eq!(
        placed_lines(&driver, t.d),
        vec!["[server] D on cards [1] (placement 2 of 2, free)".to_string()]
    );
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Placements::test_a_failed_load_ends_the_placements_encoder_too
#[test]
fn a_failed_load_ends_the_placements_encoder_too() {
    let (mut driver, t) = table();
    driver.join(t.d);
    let (op, _) = started_ops(&driver).first().copied().expect("the load is open");
    let replica = engine(&driver, t.d);
    let generation = load_generation(&driver, t.d);
    // adapted: the Core learns the vision sidecar as a pid of the engine's tree
    // at the spawn (R1.2 `_own_pids`); that report is the Python's
    // ("encoder-start", ...) event, and its engine fails before it is ready.
    driver.step(Event::Spawned {
        replica,
        generation,
        pids: vec![MAIN_PID, SIDECAR_PID],
    });
    let effects = fail_load(&mut driver, op, Outcome::EngineDied { message: "boom".into() });
    // the engine it raised on and the encoder that started before it, both.
    assert_eq!(kills(&effects), vec![MAIN_PID, SIDECAR_PID]);
    assert_eq!(driver.core().models[&t.d].active, None);
    assert_eq!(driver.core().replicas[&engine(&driver, t.d)].state, ReplicaState::Cold);
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Placements::test_unload_of_a_dead_placement_ends_its_encoder
#[test]
fn unload_of_a_dead_placement_ends_its_encoder() {
    let (mut driver, t) = table();
    chat_spawned(&mut driver, t.d, &[MAIN_PID, SIDECAR_PID]); // engine up, sidecar up on its own card
                                                              // adapted: the Core models the sidecar as a pid of the engine's process
                                                              // tree (R1.2): the tree is the router's own while it is on the books, and
                                                              // an engine that died unobserved (`pid: None`) leaves its sidecar there.
                                                              // `Router.unload` answers "not loaded" and ends the
                                                              // encoder with the placement (F10's `Service.unload`):
                                                              // at the Core the tree leaves the router's books, and
                                                              // the port pins that and that a plain model then loads
                                                              // on the card the encoder was on.
    let replica = engine(&driver, t.d);
    let generation = resident_generation(&driver, t.d);
    driver.core_mut().replicas.get_mut(&replica).expect("the engine").state = ReplicaState::Resident {
        placement: driver.core().models[&t.d].active,
        generation,
        pid: None,
        draining: None,
        drain_deadline: None,
    };
    unload(&mut driver, t.d);
    driver.core_mut().pids.remove(&replica); // the encoder ended with the unload
    assert!(!driver.core().pids.contains_key(&replica));
    pin(&mut driver, t.b, &[3]); // a model on the card the encoder was on
    chat(&mut driver, t.b); // loads: nothing is left holding card 3
    assert!(driver.core().residents.contains(&t.b));
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Placements::test_use_ends_the_previous_placements_encoder_when_its_engine_died
#[test]
fn use_ends_the_previous_placements_encoder_when_its_engine_died() {
    let (mut driver, t) = table();
    chat_spawned(&mut driver, t.d, &[MAIN_PID, SIDECAR_PID]); // engine up, encoder up
                                                              // adapted: the encoder is a sidecar pid of the engine's tree (R1.2), so the
                                                              // observed engine exit retires the tree with it - the encoder leaving with
                                                              // the placement that had it is, at the Core, the same event. The port pins
                                                              // what `use` adds on top: nothing runs, the new placement stands, and the
                                                              // old placement's encoder card is out of the model's reading.
    let generation = resident_generation(&driver, t.d);
    driver.step(Event::ProcessExited {
        pid: MAIN_PID,
        generation,
    });
    assert!(!driver.core().pids.contains_key(&engine(&driver, t.d)));
    assert_eq!(driver.core().models[&t.d].active, Some(t.d_placements[0]));
    let now = driver.now();
    let effects = placements::use_placement(driver.core_mut(), t.d, t.d_placements[1], now);
    assert_eq!(effects, Vec::new()); // nothing is running: nothing left to end
    assert_eq!(driver.core().models[&t.d].active, Some(t.d_placements[1]));
    assert!(!cards_cover(&mut driver, t.d, 3)); // the encoder went with the placement
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Placements::test_the_sampler_watches_the_cards_a_plain_model_always_used
/// adapted: the sampler is the actor's machine-reading task (design.md §3.4)
/// and it narrows to this one list - `views::watched_cards`, the public face
/// of `Router.start_telemetry`'s `_watched_cards` union (`serve/router.py`
/// L1223). The Python's `a.vision_gpu = 1` has no separate figure at the
/// Core: a plain model's encoder card is folded into its replica's own cards
/// (S6), so the plain reading is the model's cards and nothing else, and a
/// placed model's is every placement's, each sorted.
#[test]
fn the_sampler_watches_the_cards_a_plain_model_always_used() {
    let (driver, t) = table();
    // A plain model on card 0: its gpu_indices alone, as before placements.
    assert_eq!(views::watched_cards(driver.core(), t.a), vec![0]);
    // C: every placement's cards - [0, 1] then [1] - the list the sampler
    // watches while the router picks between them.
    assert_eq!(views::watched_cards(driver.core(), t.c), vec![0, 1, 1]);
    driver.assert_invariants();
}

// ---------------------------------------------------------------------------
// LonePlaced
// ---------------------------------------------------------------------------

/// A `taken(0, mib)` + `fuller(1)` reading of the two-card machine (the
/// Python's fakes, never NVML): a process the router did not start holds card
/// 0, card 1 is the fuller card the router would pick without it.
fn lone_reading(driver: &mut Driver) {
    let taken_at = driver.now();
    let readings = vec![
        CardReading {
            cuda_index: Some(0),
            free_mib: Some(10 * GIB),
            nvml_index: 0,
            processes: Some(vec![GpuProcess {
                pid: OUTSIDE_PID,
                used_mib: Some(10 * GIB),
            }]),
            total_mib: Some(TOTAL_MIB),
        },
        CardReading {
            cuda_index: Some(1),
            free_mib: Some(90 * GIB),
            nvml_index: 1,
            processes: Some(vec![]),
            total_mib: Some(TOTAL_MIB),
        },
    ];
    driver.step(Event::Hw(Snapshot {
        available_ram_mib: Some(64 * 1024),
        cards: readings,
        taken_at,
    }));
}

/// `LonePlaced.make_router`: the only model is `placed("C", [0], [1], groups =
/// [0, 0])` (`"gpu": "any"` over the two cards), resident before it has loaded.
fn lone() -> (Driver, ModelId, Vec<PlacementId>) {
    let mut driver = Driver::new(Config {
        co_resident: true,
        ..Config::default()
    });
    let (c, model_placements) = add(&mut driver, "C", None, &[&[0], &[1]], Some(&[0, 0]));
    driver.core_mut().residents.push(c);
    driver.core_mut().current = Some(c);
    driver.assert_invariants();
    (driver, c, model_placements)
}

// ------------------------------------------------- parked wakes and stops ----

/// `Placements.make_router` under `router.set_cache(10_000, 0)`: the same five
/// models, the model cache open with no RAM floor - the shape both
/// blocked-wake tests and the stop test run on.
fn table_cache() -> (Driver, Table) {
    let mut driver = Driver::new(Config {
        co_resident: true,
        cache_mib: 10_000,
        ram_floor_mib: 0,
        ..Config::default()
    });
    let a = add(&mut driver, "A", Some(0), &[], None).0;
    let b = add(&mut driver, "B", Some(2), &[], None).0;
    let (c, c_placements) = add(&mut driver, "C", None, &[&[0, 1], &[1]], None);
    let (d, d_placements) = add(&mut driver, "D", None, &[&[0], &[1]], None);
    (
        driver,
        Table {
            a,
            b,
            c,
            d,
            c_placements,
            d_placements,
        },
    )
}

/// The one op the core is waiting on, of the kind the step's rule opens.
fn one_open_op(driver: &Driver, kind: OpKind) -> OpId {
    let (op, opened) = started_ops(driver).first().copied().expect("an op is open");
    assert_eq!(opened, kind, "the open op is not a {kind:?}");
    op
}

/// A swap that parks the old: the join, the old's park answered asleep holding
/// the fixture's 16 MiB, the new model's load and the released request - the
/// Python's `chat` over a `parkable` model.
fn chat_parking(driver: &mut Driver, old: ModelId, fresh: ModelId) -> TurnId {
    let turn = driver.join(fresh);
    let park = one_open_op(driver, OpKind::Park);
    assert_eq!(
        driver.core().ops[&park].target,
        engine(driver, old),
        "the swap parks the old"
    );
    driver.complete_op(park, Ok(OpResult::Parked { held_mib: 16 }));
    answer_open(driver);
    request_ended(driver, turn);
    driver.assert_invariants();
    turn
}

/// The refusal of a wake, as the engine that finds its cards held answers: the
/// Python's `ParkedEngine.wake` raising `WakeBlocked` until `wake_ok` is set.
fn blocked_wake(message: &str) -> Outcome {
    Outcome::GpuBusy {
        message: message.to_string(),
        engine_refused: false,
    }
}

fn refused_turn(effects: &[Effect], turn: TurnId) -> Outcome {
    let refused: Vec<Outcome> = effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::Reply(Reply::Failed { turn: t, error }) if *t == turn => Some(error.clone()),
            Effect::StartOp { .. }
            | Effect::Reply(_)
            | Effect::Kill { .. }
            | Effect::PersistRamNeeds
            | Effect::ReadRam
            | Effect::PidProbe { .. }
            | Effect::ApplyVramReserve { .. }
            | Effect::RequestAccounted { .. }
            | Effect::TotalsReset { .. }
            | Effect::Log { .. } => None,
        })
        .collect();
    assert_eq!(refused.len(), 1, "the turn is answered failed exactly once");
    refused.into_iter().next().expect("one refusal")
}

/// Python: tests/test_router.py::Placements::test_a_blocked_wake_leaves_a_parked_placement_alone
/// adapted: the 503 is the failed turn; the Python's `C` is parkable and `A`'s
/// plain engine is not, which at Core level is C's park answered asleep and
/// A's answered refused; the Python's `asleep` and cache keys are the `Parked`
/// state and the core's books.
#[test]
fn a_blocked_wake_leaves_a_parked_placement_alone() {
    let (mut driver, t) = table_cache();
    chat(&mut driver, t.c); // placement 0: both cards free
    assert_eq!(driver.core().models[&t.c].active, Some(t.c_placements[0]));

    // A shares card 0: C is parked for it.
    chat_parking(&mut driver, t.c, t.a);
    assert!(
        driver.core().cache.contains(&engine(&driver, t.c)),
        "the cache holds C: it is parked, not ended"
    );
    assert_eq!(ends(&driver, t.c), 0, "parking is not an ending");

    // C's request wakes it, and the wake is blocked.
    let c_turn = driver.join(t.c);
    let refusal = one_open_op(&driver, OpKind::Park); // A cannot sleep...
    driver.complete_op(refusal, Ok(OpResult::Refused("engine cannot sleep".to_string())));
    let ending = one_open_op(&driver, OpKind::Unload); // ... so A ends...
    driver.complete_op(ending, Ok(OpResult::Done));
    let wake = one_open_op(&driver, OpKind::Load); // ... and C's wake fails.
    let effects = driver.complete_op(wake, Err(blocked_wake("the cards are held by another program")));

    let error = refused_turn(&effects, c_turn);
    assert!(
        matches!(&error, Outcome::GpuBusy { message, .. } if message.contains("the cards are held by another program")),
        "the wake's reason reaches the request: {error:?}"
    );
    // Nothing was touched: the copy is still parked, in the books, with the
    // placement it wakes in later, and no ending was opened on it.
    assert!(
        matches!(
            driver.core().replicas[&engine(&driver, t.c)].state,
            ReplicaState::Parked { .. }
        ),
        "C is still parked: {:?}",
        driver.core().replicas[&engine(&driver, t.c)].state
    );
    assert!(
        driver.core().cache.contains(&engine(&driver, t.c)),
        "still in the cache"
    );
    assert_eq!(ends(&driver, t.c), 0, "no ending on C's engine");
    assert_eq!(
        driver.core().models[&t.c].active,
        Some(t.c_placements[0]),
        "the parked placement is the one it wakes on"
    );
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Placements::test_a_blocked_wake_leaves_a_parked_model_without_placements_alone
/// adapted: as [`a_blocked_wake_leaves_a_parked_placement_alone`]; B pins to
/// the card A takes (the Python's `b.gpu_indices = [0]`), and the model with
/// no placements has no active placement to check.
#[test]
fn a_blocked_wake_leaves_a_parked_model_without_placements_alone() {
    let (mut driver, t) = table_cache();
    pin(&mut driver, t.b, &[0]); // the card A takes, so A parks it
    chat(&mut driver, t.b);

    chat_parking(&mut driver, t.b, t.a);
    assert!(driver.core().cache.contains(&engine(&driver, t.b)), "the cache holds B");

    let b_turn = driver.join(t.b);
    let refusal = one_open_op(&driver, OpKind::Park);
    driver.complete_op(refusal, Ok(OpResult::Refused("engine cannot sleep".to_string())));
    let ending = one_open_op(&driver, OpKind::Unload);
    driver.complete_op(ending, Ok(OpResult::Done));
    let wake = one_open_op(&driver, OpKind::Load);
    let effects = driver.complete_op(wake, Err(blocked_wake("the cards are held by another program")));

    let error = refused_turn(&effects, b_turn);
    assert!(matches!(&error, Outcome::GpuBusy { .. }), "the wake's 503: {error:?}");
    assert!(
        matches!(
            driver.core().replicas[&engine(&driver, t.b)].state,
            ReplicaState::Parked { .. }
        ),
        "B is still parked: {:?}",
        driver.core().replicas[&engine(&driver, t.b)].state
    );
    assert!(
        driver.core().cache.contains(&engine(&driver, t.b)),
        "still in the cache"
    );
    assert_eq!(ends(&driver, t.b), 0, "no ending on B's engine");
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Placements::test_stop_closes_the_active_placement
/// adapted: Python's `serve/router.py::Router.stop` kills nothing - the actor
/// closes each engine through its backend, so `Event::Stop` kills neither
/// resident's pid. The split placement's second engine is the same replica's
/// other placement, which never loaded - `loads` counts the starts, as the
/// Python's untouched mock. That every resident is in fact closed is pinned
/// at the actor level.
#[test]
fn stop_closes_the_active_placement() {
    let (mut driver, t) = table_cache();
    // The fake engines do not sleep: parking stays out of the stop. At Core
    // level there is nothing to answer for that - no park is ever opened,
    // because no swap ends a model here: C loads beside A.
    chat_spawned(&mut driver, t.a, &[MAIN_PID]);
    chat_spawned(&mut driver, t.c, &[MAIN_PID + 1]);
    assert_eq!(
        driver.core().models[&t.c].active,
        Some(t.c_placements[1]),
        "C is on card 1: placement 0 had card 0 taken"
    );
    assert_eq!(loads(&driver, t.c), 1, "\"C on 0-1\" never started");

    let effects = driver.step(Event::Stop);
    let killed = kills(&effects);
    assert!(
        !killed.contains(&(MAIN_PID + 1)),
        "the stop kills no pid of C's active placement; the actor closes it through its backend: {killed:?}"
    );
    assert!(!killed.contains(&MAIN_PID), "and no pid of A's engine: {killed:?}");
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Placements::test_a_placement_that_cannot_be_ended_stays_counted_on_its_cards
/// adapted (trees differ): the Python's `StuckEngine` - up, then its start
/// fails and its `unload` raises - leaves the service `loaded()` by the raise
/// that stopped the flag, so `_cards` still counts the placement; the Core
/// hands such a process to supervision instead (task 12b, M-C1): the state is
/// `ReplicaState::Stuck`, which names the process and ends only by the hard
/// kill's exit the actor must observe, and the placement books go clear for
/// the next try (F7). What both trees pin is that the process is not gone:
/// the `Stuck` state and the pid tree carry it until the exit arrives, and
/// `Event::ProcessExited` is what frees the card - ported below as the one
/// step the Core takes on the still-running engine.
#[test]
fn a_placement_that_cannot_be_ended_stays_counted_on_its_cards() {
    let (mut driver, t) = table();
    // UpThenFail's stuck cousin: the process is running when the start fails,
    // and it cannot be ended (`serve/tests/test_router.py` `StuckEngine`).
    let turn = driver.join(t.c);
    let (op, _) = started_ops(&driver).first().copied().expect("the load is open");
    let replica = engine(&driver, t.c);
    let generation = load_generation(&driver, t.c);
    driver.step(Event::Spawned {
        replica,
        generation,
        pids: vec![MAIN_PID],
    });
    let effects = fail_load(
        &mut driver,
        op,
        Outcome::EngineStuck {
            message: "could not be ended".into(),
        },
    );

    assert!(matches!(driver.core().turns[&turn].state, TurnState::Failed), "the 503");
    assert!(
        engine_events(&driver).contains(&"start C".to_string()),
        "(\"start\", \"C on 0-1\"): {:?}",
        engine_events(&driver)
    );
    assert!(
        matches!(
            driver.core().replicas[&replica].state,
            ReplicaState::Stuck { pid: MAIN_PID, .. }
        ),
        "ending it raised: the process is still there: {:?}",
        driver.core().replicas[&replica].state
    );
    assert_eq!(
        kills(&effects),
        vec![MAIN_PID],
        "the stop-the-start kill is what the actor has"
    );

    // The card is not free yet: the books still name the engine's process - the
    // tree R1.2 keeps - and the exit is what lets the next placement pass.
    let tree: Vec<u32> = driver.core().pids.get(&replica).cloned().unwrap_or_default();
    assert!(tree.contains(&MAIN_PID), "the stuck engine is still booked: {tree:?}");
    driver.step(Event::ProcessExited {
        pid: MAIN_PID,
        generation,
    });
    assert!(
        !driver
            .core()
            .pids
            .get(&replica)
            .is_some_and(|tree| tree.contains(&MAIN_PID)),
        "the exit takes the card's process off the books"
    );
    driver.assert_invariants();
}

/// Python: tests/test_router.py::LonePlaced::test_the_first_load_of_a_lone_placed_model_picks_its_cards
#[test]
fn the_first_load_of_a_lone_placed_model_picks_its_cards() {
    let (mut driver, c, model_placements) = lone();
    lone_reading(&mut driver); // card 1 fuller, card 0 held by an outside process
    let now = driver.now();
    let effects = placements::place(driver.core_mut(), c, now); // what the start does
    assert_eq!(
        placed_lines_named(&effects, "C"),
        vec!["[server] C on cards [1] (placement 2 of 2, free)".to_string()]
    );
    assert_eq!(driver.core().models[&c].active, Some(model_placements[1]));
    // adapted: a request for the resident unloaded model runs the start's own
    // path at the Core - the load command places (a no-op now) and starts the
    // weights; the join-admit place of Python's `join` lands with `schedule`.
    let effects = driver.step(Event::Load(Load {
        turn: driver.core().next_turn(),
        model: c,
    }));
    assert_eq!(started_kinds(&effects), vec![OpKind::Load]);
    answer_open(&mut driver);
    assert_eq!(driver.core().models[&c].active, Some(model_placements[1]));
    // the held card never appeared in a line, and the free one was said once:
    // the one line is the start's own `place` above (said through the returned
    // effects), and the load step said no line at all - the place was a no-op.
    assert_eq!(placed_lines(&driver, c), Vec::<String>::new());
    driver.assert_invariants();
}

/// Python: tests/test_router.py::LonePlaced::test_a_lone_placed_model_picks_again_after_it_is_unloaded
#[test]
fn a_lone_placed_model_picks_again_after_it_is_unloaded() {
    let (mut driver, c, model_placements) = lone();
    lone_reading(&mut driver);
    // adapted: as above - the resident unloaded model's request is the load
    // command at the Core, and it places for real on the way.
    driver.step(Event::Load(Load {
        turn: driver.core().next_turn(),
        model: c,
    }));
    assert_eq!(driver.core().models[&c].active, Some(model_placements[1]));
    answer_open(&mut driver);
    emulate_single_unload(&mut driver, c); // `unload` answers "unloaded" (adapted)
    assert_eq!(driver.core().models[&c].active, None);
    driver.step(Event::Load(Load {
        turn: driver.core().next_turn(),
        model: c,
    }));
    assert_eq!(driver.core().models[&c].active, Some(model_placements[1]));
    answer_open(&mut driver);
    assert_eq!(loads(&driver, c), 2);
    assert_eq!(
        placed_lines(&driver, c),
        vec![
            "[server] C on cards [1] (placement 2 of 2, free)".to_string(),
            "[server] C on cards [1] (placement 2 of 2, free)".to_string(),
        ]
    );
    driver.assert_invariants();
}

// ---------------------------------------------------------------------------
// Cards
// ---------------------------------------------------------------------------

/// A driver over the `Cards` class's two plain models: no placements, nothing
/// loaded, no reading needed (`_cards` reads only the books).
fn cards_table() -> (Driver, ModelId, ModelId) {
    let mut driver = Driver::new(Config::default());
    let a = add(&mut driver, "A", None, &[], None).0;
    let b = add(&mut driver, "B", None, &[], None).0;
    (driver, a, b)
}

/// Python: tests/test_router.py::Cards::test_plain_cards
#[test]
fn plain_cards() {
    let (mut driver, a, b) = cards_table();
    pin(&mut driver, a, &[0]);
    pin(&mut driver, b, &[0, 1]);
    assert!(cards_cover(&mut driver, a, 0)); // _cards(A) == {0}
    assert!(!cards_cover(&mut driver, a, 1));
    assert!(cards_cover(&mut driver, b, 0)); // _cards(B) == {0, 1}
    assert!(cards_cover(&mut driver, b, 1));
    assert!(!cards_cover(&mut driver, b, 2));
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Cards::test_the_vision_card_counts
#[test]
fn the_vision_card_counts() {
    let (mut driver, a, _b) = cards_table();
    pin(&mut driver, a, &[1, 0]); // gpu_indices [1], vision_gpu 0: the encoder card joins
    assert!(cards_cover(&mut driver, a, 0));
    assert!(cards_cover(&mut driver, a, 1));
    assert!(!cards_cover(&mut driver, a, 2));
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Cards::test_unknown_cards_are_none
#[test]
fn unknown_cards_are_none() {
    let (mut driver, a, b) = cards_table();
    // a replica with `cards: None` is the Python's service without gpu_indices:
    // the reading is None, and None conflicts with every card (R1.11).
    assert!(cards_cover(&mut driver, a, 0));
    assert!(cards_cover(&mut driver, a, 1));
    pin(&mut driver, a, &[0]); // a service that now names a card is read on it
    assert!(cards_cover(&mut driver, a, 0));
    assert!(!cards_cover(&mut driver, a, 1));
    assert!(cards_cover(&mut driver, b, 0)); // ... or cards that are none known
    assert!(cards_cover(&mut driver, b, 1));
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Cards::test_a_pool_unions_its_replicas
#[test]
fn a_pool_unions_its_replicas() {
    let (mut driver, a, _b) = cards_table();
    // the pool's second replica (P1): a cold replica of the same model.
    let core = driver.core_mut();
    let replica = core.next_replica();
    core.replicas.insert(
        replica,
        Replica {
            cards: Some(BTreeSet::from([1])),
            model: a,
            ram_need: Need::Unmeasured,
            size_bytes: None,
            state: ReplicaState::Cold,
        },
    );
    let entry = core.models.get_mut(&a).expect("the model");
    entry.replicas.push(replica);
    entry.pool = true;
    pin(&mut driver, a, &[0]); // the primary's own cards
    assert!(cards_cover(&mut driver, a, 0)); // _cards(A) == {0, 1}: the union
    assert!(cards_cover(&mut driver, a, 1));
    assert!(!cards_cover(&mut driver, a, 2));
    let core = driver.core_mut();
    core.replicas.get_mut(&replica).expect("the replica").cards = None;
    assert!(cards_cover(&mut driver, a, 2)); // one replica's cards unknown: the model's too
    driver.assert_invariants();
}

// ---------------------------------------------------------------------------
// F9: /v1/load's turn and its answer
// ---------------------------------------------------------------------------

/// Python: tests/test_router.py::Swap::test_load_names_the_model_and_takes_its_turn
///
/// adapted: the 404 and the two `/v1/unload` legs are HTTP's and ride the
/// server's round trip; what is ported is the load's own half - the command
/// names the model and takes its turn (T1), the turn waits for the swap that
/// loads the model (`[("start", "A"), ("end", "A"), ("start", "B")]`, the
/// Python's order), and the command is answered with the turn it took when the
/// load ends - and the turn leaves with the answer, as the handler's finally
/// leaves it (`serve/handler.py` L880-881).
#[test]
fn load_names_the_model_and_takes_its_turn() {
    let mut driver = Driver::new(Config::default());
    let a = add(&mut driver, "A", Some(0), &[], None).0;
    let b = add(&mut driver, "B", Some(1), &[], None).0;
    chat(&mut driver, a); // A is loaded and current, as the Python's first chat leaves it
    let turn = driver.core().next_turn();
    let effects = driver.step(Event::Load(Load { turn, model: b }));
    // The turn is booked and queued behind the work, like a request's (T1),
    // and nothing answers the command yet: the load has not ended.
    assert!(
        !effects.iter().any(|effect| matches!(effect, Effect::Reply(_))),
        "{effects:?}"
    );
    assert!(matches!(driver.core().turns[&turn].state, TurnState::Queued { .. }));
    assert!(driver.core().queue.contains(&turn));
    // The worker swaps to B: A's engine ends ...
    let (old, _) = started_ops(&driver).first().copied().expect("the swap opens");
    let swapped = driver.complete_op(old, Ok(OpResult::Done));
    let load = last_load(&swapped).expect("B's load starts on the last old's end");
    // ... and the answer is the load's end's: the turn the command took, and
    // the turn leaves with it.
    let answered = driver.complete_op(load, Ok(OpResult::Loaded { measured_mib: None }));
    assert!(
        answered
            .iter()
            .any(|effect| matches!(effect, Effect::Reply(Reply::Turn { turn: at }) if *at == turn)),
        "{answered:?}"
    );
    assert!(matches!(driver.core().turns[&turn].state, TurnState::Left));
    assert!(!driver.core().queue.contains(&turn));
    assert_eq!(
        engine_events(&driver),
        vec!["start A".to_string(), "end A".to_string(), "start B".to_string(),]
    );
    assert!(driver.core().residents.contains(&b));
    assert_eq!(driver.core().current, Some(b));
    driver.assert_invariants();
}

/// F9's "a model already loaded answers at once", adapted from the handler's
/// `/v1/load` body (`serve/handler.py` L686-699): a model whose engine is up
/// needs no load (`ensure_loaded` is a no-op), so the command is answered with
/// the turn it took in the same breath - the grant at the pass that follows
/// the command - and the turn leaves with the answer. No engine is started for
/// it.
#[test]
fn a_v1_load_of_a_loaded_model_answers_at_once() {
    let mut driver = Driver::new(Config::default());
    let a = add(&mut driver, "A", Some(0), &[], None).0;
    // A is loaded and idle, as a finished load leaves it (T13 step 9).
    let replica = engine(&driver, a);
    let generation = driver.core().next_generation();
    driver.core_mut().replicas.get_mut(&replica).expect("the engine").state = ReplicaState::Resident {
        placement: None,
        generation,
        pid: Some(4242),
        draining: None,
        drain_deadline: None,
    };
    driver.core_mut().residents.push(a);
    driver.core_mut().current = Some(a);
    driver.assert_invariants();
    let turn = driver.core().next_turn();
    let effects = driver.step(Event::Load(Load { turn, model: a }));
    assert!(
        effects
            .iter()
            .any(|effect| matches!(effect, Effect::Reply(Reply::Turn { turn: at }) if *at == turn)),
        "{effects:?}"
    );
    assert_eq!(started_kinds(&effects), Vec::<OpKind>::new());
    assert!(matches!(driver.core().turns[&turn].state, TurnState::Left));
    assert!(!driver.core().queue.contains(&turn));
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Page::test_the_page_posts_routes_and_reads_values_the_server_has
///
/// adapted: its `/v1/load` of a failing engine answers 503 - at the Core the
/// answer is the failed load's F2 text, `"<name> did not load: <e>"`, on the
/// turn the command took, the turn fails with it, and the boot error stands on
/// the model for the requests that waited for that start (F3's raw failure
/// stands beside it, as `load_path.rs` pins).
#[test]
fn a_failed_v1_load_answers_with_the_models_naming_error() {
    let mut driver = Driver::new(Config::default());
    let c = add(&mut driver, "C", None, &[&[0, 1]], None).0;
    // resident already, so its turn is granted at once, with its engine ended
    // by itself (the state `v1_load_places_the_model_it_loads` drives).
    driver.core_mut().residents.push(c);
    driver.core_mut().current = Some(c);
    let turn = driver.core().next_turn();
    let effects = driver.step(Event::Load(Load { turn, model: c }));
    // Nothing answers the command yet: the load has not ended.
    assert!(
        !effects.iter().any(|effect| matches!(effect, Effect::Reply(_))),
        "{effects:?}"
    );
    let (op, _) = started_ops(&driver).first().copied().expect("the load is open");
    let failed = driver.complete_op(
        op,
        Err(Outcome::EngineDied {
            message: "boom".to_string(),
        }),
    );
    assert!(
        failed.iter().any(|effect| matches!(
            effect,
            Effect::Reply(Reply::Failed {
                turn: at,
                error: Outcome::EngineDied { message },
            }) if *at == turn && message == "C did not load: boom"
        )),
        "{failed:?}"
    );
    assert!(matches!(driver.core().turns[&turn].state, TurnState::Failed));
    assert!(!driver.core().queue.contains(&turn));
    assert_eq!(
        driver.core().boot_error.get(&c).map(Outcome::to_string),
        Some("C did not load: boom".to_string()),
        "the start-up failure is kept for the requests that waited for it"
    );
    assert_eq!(
        driver.core().errors.get(&c).map(String::as_str),
        Some("boom"),
        "F3: the raw failure stands on the model"
    );
    driver.assert_invariants();
}

// ---------------------------------------------------------------------------
// PL1a: placements reach the launch (the router side of docs/plan.md PL1a)
// ---------------------------------------------------------------------------

/// PL1a (R1.8): a fresh `/v1/load` takes the placement's cards - `place()`
/// calls [`placements::use_placement`] after it records its choice, as Python's
/// `_place` calls `svc.use` (`serve/router.py` L622-640 and `serve/service.py`
/// L721-739 @ basalt 0db0a4faa), so the load that follows starts on the
/// placement's cards and not on the cards the model was written with (D is
/// written with no cards of its own; its first placement is card 0).
#[test]
fn a_fresh_load_takes_the_placements_cards() {
    let (mut driver, t) = table();
    assert_eq!(driver.core().replicas[&engine(&driver, t.d)].cards, None);
    let effects = driver.step(Event::Load(Load {
        turn: driver.core().next_turn(),
        model: t.d,
    }));
    assert_eq!(
        placed_lines_named(&effects, "D"),
        vec!["[server] D on cards [0] (placement 1 of 2, free)".to_string()]
    );
    assert_eq!(driver.core().models[&t.d].active, Some(t.d_placements[0]));
    // the `use` half of `_place`: the engine's cards joined the placement's,
    // and the load that follows starts on them.
    assert_eq!(
        driver.core().replicas[&engine(&driver, t.d)].cards,
        Some(BTreeSet::from([0]))
    );
    assert_eq!(started_kinds(&effects), vec![OpKind::Load]);
    driver.assert_invariants();
}

/// PL1a done-when: `use_placement` then a reload re-picks under R1.7 -
/// the graceful end leaves the model `Cold` and not resident, with no
/// binding pick, and its first placement is free again, so the next load
/// picks placement 0 again instead of staying on the placement the
/// `serve/service.py::Service.use` of the card-choice tree moved it to.
/// The old expectation, staying on the second placement, only held
/// because the kill path left a dead engine counted as resident.
#[test]
fn use_placement_then_a_reload_starts_on_the_other_placement() {
    let (mut driver, t) = table();
    // D resident on its first placement, its engine up (a chat's end state).
    chat_spawned(&mut driver, t.d, &[MAIN_PID]);
    assert_eq!(driver.core().models[&t.d].active, Some(t.d_placements[0]));
    // the router moves D to its second placement: the engine it leaves is
    // ended (R1.8's `use`) through an `Unload` op, not a Kill - D is
    // Resident, so the `QUIT` ladder runs first - and the engine's cards
    // join the new placement's.
    let now = driver.now();
    let effects = placements::use_placement(driver.core_mut(), t.d, t.d_placements[1], now);
    assert!(
        !kills(&effects).contains(&MAIN_PID),
        "a Resident replica's ending must not kill its pid: {effects:?}"
    );
    assert!(
        matches!(&effects[..], [Effect::StartOp { replica, kind: OpKind::Unload, .. }] if *replica == engine(&driver, t.d)),
        "the ending opens as an Unload op for the replica: {effects:?}"
    );
    assert_eq!(driver.core().models[&t.d].active, Some(t.d_placements[1]));
    assert_eq!(
        driver.core().replicas[&engine(&driver, t.d)].cards,
        Some(BTreeSet::from([1]))
    );
    assert!(
        matches!(
            driver.core().replicas[&engine(&driver, t.d)].state,
            ReplicaState::Unloading { .. }
        ),
        "the replica stands Unloading until its ending answers: {:?}",
        driver.core().replicas[&engine(&driver, t.d)].state
    );
    // the ending's answer moves the replica Cold, the model stands.
    let ReplicaState::Unloading { op, .. } = &driver.core().replicas[&engine(&driver, t.d)].state else {
        panic!(
            "the replica is {:?}, not Unloading",
            driver.core().replicas[&engine(&driver, t.d)].state
        );
    };
    let op = *op;
    driver.complete_op(op, Ok(OpResult::Done));
    assert_eq!(driver.core().replicas[&engine(&driver, t.d)].state, ReplicaState::Cold);
    // the reload: R1.7 re-picks - the model is Cold and not resident, has
    // no binding pick, and placement 0 is free again, so the load says
    // the placement line for placement 0 and starts there.
    let effects = driver.step(Event::Load(Load {
        turn: driver.core().next_turn(),
        model: t.d,
    }));
    assert_eq!(
        placed_lines_named(&effects, "D"),
        vec!["[server] D on cards [0] (placement 1 of 2, free)".to_string()]
    );
    assert_eq!(started_kinds(&effects), vec![OpKind::Load]);
    assert_eq!(driver.core().models[&t.d].active, Some(t.d_placements[0]));
    assert_eq!(
        driver.core().replicas[&engine(&driver, t.d)].cards,
        Some(BTreeSet::from([0]))
    );
    driver.assert_invariants();
}

/// PL1a done-when: a resident replica is not moved - the place of a reload
/// while its engine serves moves nothing: no Kill (the engine AND its encoder,
/// the sidecar of the tree, stand), and no card change (the reading of `_cards`
/// keeps the placement's). The `use` of `_place` runs only where the choice
/// moved the model; a resident stands where it stands (R1.7 step 3).
#[test]
fn a_resident_replica_is_not_moved_by_a_place() {
    let (mut driver, t) = table();
    // D resident on card 1 beside A, its engine up with its encoder (the
    // sidecar is a pid of the tree, R1.2).
    chat(&mut driver, t.a);
    chat_spawned(&mut driver, t.d, &[MAIN_PID, SIDECAR_PID]);
    assert_eq!(driver.core().models[&t.d].active, Some(t.d_placements[1]));
    let replica = engine(&driver, t.d);
    let cards = driver.core().replicas[&replica].cards.clone();
    let effects = driver.step(Event::Load(Load {
        turn: driver.core().next_turn(),
        model: t.d,
    }));
    // nothing is ended: the engine and the encoder that stand are not moved...
    assert!(kills(&effects).is_empty(), "{effects:?}");
    assert_eq!(placed_lines_named(&effects, "D"), Vec::<String>::new());
    assert_eq!(driver.core().models[&t.d].active, Some(t.d_placements[1]));
    assert_eq!(driver.core().replicas[&replica].cards, cards);
    // ...and the tree stands: the encoder is still the router's own.
    assert_eq!(
        driver.core().pids.get(&replica).map(Vec::as_slice),
        Some(&[MAIN_PID, SIDECAR_PID][..])
    );
    // the reload waits on the engine that serves: no second start.
    assert!(started_kinds(&effects).is_empty(), "{effects:?}");
    driver.assert_invariants();
}

/// PL1a done-when: split then any on the live DeepSeek shape - the live
/// config's shape as the config's own expansion reads it (`serve/config.py`
/// L183-200 @ basalt 0db0a4faa: `"gpu": "all"` with `"gpu-mode": "split"` is
/// ONE placement over every card, `"gpu": "any"` is one placement per card,
/// each keeping the group it came from). The split is ONE engine over all its
/// cards - not a pool - and it is the placement the load takes first; when a
/// card of the split is held, the load falls to an `"any"` placement beside
/// it. The placements are parsed with the config crate's own `parse_placements`
/// over the shape the live entry writes.
#[test]
fn split_then_any_on_the_live_deepseek_shape() {
    use flowtilla_config::placements::{parse_placements, GpuMode};
    let shape = serde_json::json!([
        { "gpu": "all", "gpu-mode": "split" },
        { "gpu": "any" }
    ]);
    let stood = parse_placements("models.deepseek41", &shape, 4).expect("the live shape parses");
    // the expansion: the split over all four cards (group 0), then one
    // placement per card (group 1) - five placements, one engine each.
    assert_eq!(stood.len(), 5, "{stood:?}");
    assert_eq!(stood[0].cards, vec![0, 1, 2, 3]);
    assert_eq!(stood[0].gpu_mode, Some(GpuMode::Split));
    assert!(stood[0].from_shape && stood[1].from_shape);
    assert_eq!(
        stood[1..].iter().map(|one| one.cards.as_slice()).collect::<Vec<_>>(),
        vec![&[0u32][..], &[1][..], &[2][..], &[3][..]]
    );

    let mut driver = Driver::new(Config {
        co_resident: true,
        ..Config::default()
    });
    let (ds, placements) = add(
        &mut driver,
        "DS",
        None,
        &[&[0, 1, 2, 3], &[0], &[1], &[2], &[3]],
        Some(&[0, 1, 1, 1, 1]),
    );
    // the split's gpu-mode, as the config parsed it.
    driver
        .core_mut()
        .placements
        .get_mut(&placements[0])
        .expect("the split")
        .gpu_mode = Some(GpuMode::Split);
    assert_eq!(
        placements
            .iter()
            .map(|p| driver.core().placements[p].group)
            .collect::<Vec<_>>(),
        vec![0, 1, 1, 1, 1]
    );

    // the load takes the split - the first group's one candidate - as ONE
    // engine over all its cards.
    let effects = driver.step(Event::Load(Load {
        turn: driver.core().next_turn(),
        model: ds,
    }));
    assert_eq!(
        placed_lines_named(&effects, "DS"),
        vec!["[server] DS on cards [0, 1, 2, 3] (placement 1 of 5, free)".to_string()]
    );
    assert_eq!(driver.core().models[&ds].active, Some(placements[0]));
    assert_eq!(
        driver.core().replicas[&engine(&driver, ds)].cards,
        Some(BTreeSet::from([0, 1, 2, 3]))
    );
    // one engine, not a pool: the model's one replica carries the split's
    // cards, and the split's one start is the only load.
    assert!(!driver.core().models[&ds].pool, "a split placement is not a pool");
    assert_eq!(driver.core().models[&ds].replicas.len(), 1);
    assert_eq!(started_kinds(&effects), vec![OpKind::Load]);
    answer_open(&mut driver);
    assert!(driver.core().residents.contains(&ds));

    // ... and when a card of the split is held by a process the router did not
    // start, the next load falls to an `"any"` placement beside it: card 1,
    // the first free one (the round-robin's pointer is past the split's group,
    // which holds one placement).
    unload(&mut driver, ds);
    let taken_at = driver.now();
    let readings = vec![CardReading {
        cuda_index: Some(0),
        free_mib: Some(70 * GIB),
        nvml_index: 0,
        processes: Some(vec![GpuProcess {
            pid: OUTSIDE_PID,
            used_mib: Some(10 * GIB),
        }]),
        total_mib: Some(TOTAL_MIB),
    }];
    driver.step(Event::Hw(Snapshot {
        available_ram_mib: Some(64 * 1024),
        cards: readings,
        taken_at,
    }));
    let effects = driver.step(Event::Load(Load {
        turn: driver.core().next_turn(),
        model: ds,
    }));
    assert_eq!(
        placed_lines_named(&effects, "DS"),
        vec!["[server] DS on cards [1] (placement 3 of 5, free)".to_string()]
    );
    assert_eq!(driver.core().models[&ds].active, Some(placements[2]));
    assert_eq!(
        driver.core().replicas[&engine(&driver, ds)].cards,
        Some(BTreeSet::from([1]))
    );
    driver.assert_invariants();
}

// ---------------------------------------------------------------------------
// PL1a followup: the worker's place sites compose the `use` half too
// ---------------------------------------------------------------------------

/// PL1a followup (the review's MEDIUM): the worker-driven co-resident load
/// launches on the placement's cards - the worker pass composes the same
/// moved / standing `use_placement` as `placements::place`, so the `use` half
/// of `_place` joins the placement's cards to the engine's before the swap
/// opens the load (D is written with no cards of its own; its first placement
/// is card 0).
#[test]
fn a_worker_driven_load_launches_on_the_placements_cards() {
    let (mut driver, t) = table();
    assert_eq!(driver.core().replicas[&engine(&driver, t.d)].cards, None);
    driver.join(t.d);
    assert_eq!(
        placed_lines(&driver, t.d),
        vec!["[server] D on cards [0] (placement 1 of 2, free)".to_string()]
    );
    assert_eq!(driver.core().models[&t.d].active, Some(t.d_placements[0]));
    assert_eq!(
        driver.core().replicas[&engine(&driver, t.d)].cards,
        Some(BTreeSet::from([0]))
    );
    assert_eq!(started_kinds(driver.effects()), vec![OpKind::Load]);
    driver.assert_invariants();
}

/// PL1a followup (the review's MEDIUM): the co-resident swap ends the engine
/// it leaves through the swap's own ending and never Kills an engine that
/// stands. The head the worker's place moved is fresh - no engine of its own
/// to end - so the pass's only ending is the old's Unload op: the books move
/// (`active`, the replica's cards) with the pick, the load that follows starts
/// on the joined cards, and the Kill a moved engine's `use` raises is not
/// opened on a serving one. (A resident whose engine stands is placed by
/// nothing - a `residents` head returns at step 6, and `OrphanResident`
/// refuses the state a placeable Resident replica would need - so the
/// worker's `use` can never Kill a serving engine.)
#[test]
fn the_workers_swap_ends_the_old_and_kills_no_engine_that_stands() {
    let mut driver = Driver::new(Config {
        co_resident: true,
        ..Config::default()
    });
    // A alone on card 0, resident and idle with its engine up (a finished
    // chat's end state), and D whose one placement is the card A stands on:
    // the pick has nowhere free to go, so the swap ends A's engine through
    // the unload's door.
    let a = add(&mut driver, "A", Some(0), &[], None).0;
    let (d, d_placements) = add(&mut driver, "D", None, &[&[0]], None);
    chat_spawned(&mut driver, a, &[MAIN_PID]);
    let mark = driver.mark();
    driver.join(d);
    let effects = driver.effects_since(mark);
    // The worker placed D on its one placement - the `use` half joined the
    // placement's cards to the engine's - and said the line.
    assert_eq!(driver.core().models[&d].active, Some(d_placements[0]));
    assert_eq!(
        driver.core().replicas[&engine(&driver, d)].cards,
        Some(BTreeSet::from([0]))
    );
    assert_eq!(placed_lines_named(effects, "D").len(), 1, "{effects:?}");
    let (op, kind) = started_ops(&driver).first().copied().expect("the swap opens");
    assert_eq!(kind, OpKind::Unload, "the old's engine ends through the unload's door");
    // Nothing is Killed: the engine that stands is ended by the op, not by the
    // Kill a moved model's `use` raises.
    assert!(kills(effects).is_empty(), "{effects:?}");
    // The old's end answers and D's load starts on the joined cards.
    let swapped = driver.complete_op(op, Ok(OpResult::Done));
    let load = last_load(&swapped).expect("D's load starts on the old's end");
    assert_eq!(
        driver.core().replicas[&engine(&driver, d)].cards,
        Some(BTreeSet::from([0]))
    );
    driver.complete_op(load, Ok(OpResult::Loaded { measured_mib: None }));
    assert!(driver.core().residents.contains(&d));
    assert!(!driver.core().residents.contains(&a));
    driver.assert_invariants();
}
