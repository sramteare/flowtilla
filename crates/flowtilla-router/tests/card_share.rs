//! Card-share (docs/card-share-design.md) at the Core level: the share rule in
//! `choice::shares` / `choice::conflicts`, the load-beside and swap-fallback
//! behaviour it drives, a `CardHold` still clashing with both sharers, and the
//! over-budget lines and `/v1/cards` row. Models on card 0 with VRAM budgets
//! share it when the budgets plus the reserve fit the card's total and, for
//! the not-yet-loaded one, the live free VRAM covers its budget; otherwise
//! S6 applies unchanged.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::collections::BTreeSet;

use flowtilla_hw::hardware::{CardReading, GpuProcess, Snapshot};
use flowtilla_router::bounds::{QUEUE_DEADLINE, WORKER_BACKOFF_S};
use flowtilla_router::choice;
use flowtilla_router::core::state::{Config, Placement};
use flowtilla_router::core::types::{
    Card, Effect, Event, Hold, HoldState, ModelId, OpKind, OpResult, ReplicaId, ReplicaState, Turn, TurnId, TurnKind,
    TurnState,
};
use flowtilla_router::driver::Driver;

mod common;

use common::{cards, cards_view, cold_replica, logs, registered_model, resident, started_ops};

/// A card-share driver: `card_share` and `co_resident` on, the given reserve.
fn share_driver(reserve: u64) -> Driver {
    Driver::new(Config {
        co_resident: true,
        card_share: true,
        card_share_reserve_mib: reserve,
        ..Config::default()
    })
}

/// A cold model on `card`, with `budget` as its VRAM budget (`None`: none).
fn cold_on(driver: &mut Driver, name: &str, card: Card, budget: Option<u64>) -> ModelId {
    let core = driver.core_mut();
    let model = core.next_model();
    let replica = cold_replica(core, model, cards(&[card]));
    let model = registered_model(core, name, model, vec![replica], Vec::new());
    if let Some(budget) = budget {
        core.models.get_mut(&model).expect("the model").vram_budget_mib = Some(budget);
    }
    model
}

/// A cold model with one placement on `card`, with `budget` (`None`: none).
fn placed_on(driver: &mut Driver, name: &str, card: Card, budget: Option<u64>) -> ModelId {
    let core = driver.core_mut();
    let model = core.next_model();
    let replica = cold_replica(core, model, None);
    let placement = core.next_placement();
    core.placements.insert(
        placement,
        Placement {
            group: 0,
            cards: Some(BTreeSet::from([card])),
            gpu_mode: None,
        },
    );
    let model = registered_model(core, name, model, vec![replica], vec![placement]);
    if let Some(budget) = budget {
        core.models.get_mut(&model).expect("the model").vram_budget_mib = Some(budget);
    }
    model
}

/// A resident model on `card` with `budget`, as `common::resident` leaves it.
fn resident_on(driver: &mut Driver, name: &str, card: Card, budget: Option<u64>) -> (ModelId, ReplicaId) {
    let (model, replica) = resident(driver.core_mut(), name, cards(&[card]));
    if let Some(budget) = budget {
        driver
            .core_mut()
            .models
            .get_mut(&model)
            .expect("the model")
            .vram_budget_mib = Some(budget);
    }
    (model, replica)
}

/// One machine reading for card 0 with the given free and total MiB.
fn sample(driver: &mut Driver, free_mib: Option<u64>, total_mib: Option<u64>) {
    sample_processes(driver, free_mib, total_mib, None);
}

/// One machine reading for card 0 with the given free, total and process rows.
fn sample_processes(
    driver: &mut Driver,
    free_mib: Option<u64>,
    total_mib: Option<u64>,
    processes: Option<Vec<GpuProcess>>,
) {
    let snapshot = Snapshot {
        taken_at: driver.now(),
        cards: vec![CardReading {
            nvml_index: 0,
            cuda_index: Some(0),
            total_mib,
            free_mib,
            processes,
        }],
        available_ram_mib: Some(64 * 1024),
    };
    driver.step(Event::Hw(snapshot));
}

/// A queued turn for `model`, in the table and the queue, with no worker pass:
/// what `choice::third_on_card` reads as queued.
fn queue_turn(driver: &mut Driver, model: ModelId) -> TurnId {
    let now = driver.now();
    let core = driver.core_mut();
    let turn = core.next_turn();
    core.turns.insert(
        turn,
        Turn {
            model,
            kind: TurnKind::Request,
            holds: false,
            own_generation: false,
            state: TurnState::Queued {
                at: now,
                deadline: now + QUEUE_DEADLINE,
            },
            error: None,
            session: None,
            prefix: String::new(),
            live: None,
        },
    );
    core.queue.push_back(turn);
    if core.next_deadline.is_none() {
        core.next_deadline = Some(now + WORKER_BACKOFF_S);
    }
    turn
}

/// The model's first engine, its primary.
fn engine(driver: &Driver, model: ModelId) -> ReplicaId {
    driver.core().models[&model].replicas[0]
}

/// Answer every open op in start order: an old's ending, then the load.
fn answer_open(driver: &mut Driver) {
    loop {
        let Some((op, kind)) = started_op(driver) else {
            return;
        };
        let result = match kind {
            OpKind::Unload => Ok(OpResult::Done),
            OpKind::Load => Ok(OpResult::Loaded { measured_mib: None }),
            OpKind::Park | OpKind::Evict | OpKind::Sleep | OpKind::WakeFromSleep => {
                panic!("the pass opened {kind:?}, which no card-share test answers")
            }
        };
        driver.complete_op(op, result);
    }
}

/// The first started op still open, in `StartOp` order.
fn started_op(driver: &Driver) -> Option<(flowtilla_router::core::types::OpId, OpKind)> {
    let core = driver.core();
    driver
        .effects()
        .iter()
        .filter_map(|effect| match effect {
            Effect::StartOp { op, kind, .. } => Some((*op, *kind)),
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
        .find(|(op, _)| core.ops.contains_key(op))
}

/// One chat end to end: join, answer the ops the pass opens, turn granted.
fn chat(driver: &mut Driver, model: ModelId) -> TurnId {
    let turn = driver.join(model);
    answer_open(driver);
    turn
}

/// The engine released a running request (rule T11).
fn request_ended(driver: &mut Driver, turn: TurnId) {
    let TurnState::Running { replica, generation } = driver.core().turns[&turn].state else {
        panic!("turn {turn:?} is not running");
    };
    driver.step(Event::RequestEnded {
        turn,
        replica,
        generation,
        summary: None,
    });
}

/// True where the turn is granted and running.
fn granted(driver: &Driver, turn: TurnId) -> bool {
    !matches!(
        driver.core().turns[&turn].state,
        TurnState::Queued { .. } | TurnState::Failed | TurnState::Left
    )
}

/// The pid a resident engine carries, for a snapshot's process rows.
fn resident_pid(driver: &Driver, replica: ReplicaId) -> u32 {
    match &driver.core().replicas[&replica].state {
        ReplicaState::Resident { pid: Some(pid), .. } => *pid,
        other @ (ReplicaState::Cold
        | ReplicaState::Loading { .. }
        | ReplicaState::Resident { .. }
        | ReplicaState::Parked { .. }
        | ReplicaState::Asleep { .. }
        | ReplicaState::Waking { .. }
        | ReplicaState::Parking { .. }
        | ReplicaState::Sleeping { .. }
        | ReplicaState::Unloading { .. }
        | ReplicaState::Exiting { .. }
        | ReplicaState::Killing { .. }
        | ReplicaState::Stuck { .. }) => panic!("the engine is {other:?}, not resident on a pid"),
    }
}

/// The log lines of `effects` naming the card-share fallback.
fn fallback_lines(effects: &[Effect]) -> Vec<String> {
    logs(effects)
        .lines()
        .filter(|line| line.contains("card-share:") && line.contains("cannot join"))
        .map(str::to_string)
        .collect()
}

// ------------------------------------------------------------------ gating --

#[test]
fn option_off_two_budgeted_models_on_a_card_still_conflict() {
    let mut driver = Driver::new(Config {
        co_resident: true,
        ..Config::default()
    });
    let a = cold_on(&mut driver, "A", 0, Some(40_000));
    let b = cold_on(&mut driver, "B", 0, Some(40_000));
    sample(&mut driver, Some(90_000), Some(100_000));
    assert!(choice::conflicts(driver.core(), a, b), "card-share off: S6 applies");
    assert!(!choice::shares(driver.core(), a, b));
}

#[test]
fn co_resident_off_with_card_share_on_still_conflicts() {
    let mut driver = Driver::new(Config {
        card_share: true,
        ..Config::default()
    });
    let a = cold_on(&mut driver, "A", 0, Some(40_000));
    let b = cold_on(&mut driver, "B", 0, Some(40_000));
    sample(&mut driver, Some(90_000), Some(100_000));
    assert!(choice::conflicts(driver.core(), a, b), "card-share needs co_resident");
    assert!(!choice::shares(driver.core(), a, b));
}

#[test]
fn both_budgets_fitting_the_total_share() {
    let mut driver = share_driver(20_000);
    let a = cold_on(&mut driver, "A", 0, Some(40_000));
    let b = cold_on(&mut driver, "B", 0, Some(40_000));
    sample(&mut driver, Some(90_000), Some(100_000));
    assert!(
        choice::shares(driver.core(), a, b),
        "40,000 + 40,000 + 20,000 == 100,000 fits"
    );
    assert!(!choice::conflicts(driver.core(), a, b));
}

#[test]
fn budgets_plus_reserve_one_over_the_total_conflict() {
    let mut driver = share_driver(20_001);
    let a = cold_on(&mut driver, "A", 0, Some(40_000));
    let b = cold_on(&mut driver, "B", 0, Some(40_000));
    sample(&mut driver, Some(90_000), Some(100_000));
    assert!(!choice::shares(driver.core(), a, b), "one MiB over the total");
    assert!(choice::conflicts(driver.core(), a, b));
    assert_eq!(
        choice::share_refusal(driver.core(), a, b),
        Some("budgets 40000+40000+20001 MiB > card 100000 MiB".to_string())
    );
}

#[test]
fn one_budget_missing_conflicts() {
    let mut driver = share_driver(0);
    let a = cold_on(&mut driver, "A", 0, Some(40_000));
    let b = cold_on(&mut driver, "B", 0, None);
    sample(&mut driver, Some(90_000), Some(100_000));
    assert!(!choice::shares(driver.core(), a, b));
    assert!(choice::conflicts(driver.core(), a, b));
    assert_eq!(
        choice::share_refusal(driver.core(), a, b),
        None,
        "no budget, no refusal line"
    );
}

#[test]
fn unknown_cards_conflict() {
    let mut driver = share_driver(0);
    let a = cold_on(&mut driver, "A", 0, Some(40_000));
    let core = driver.core_mut();
    let model = core.next_model();
    let replica = cold_replica(core, model, None);
    let b = registered_model(core, "B", model, vec![replica], Vec::new());
    driver.core_mut().models.get_mut(&b).expect("the model").vram_budget_mib = Some(40_000);
    sample(&mut driver, Some(90_000), Some(100_000));
    assert!(
        !choice::shares(driver.core(), a, b),
        "unknown cards conflict with everything"
    );
    assert!(choice::conflicts(driver.core(), a, b));
}

#[test]
fn total_unknown_conflicts_and_refuses_with_total_unknown() {
    let mut driver = share_driver(0);
    let a = cold_on(&mut driver, "A", 0, Some(40_000));
    let b = cold_on(&mut driver, "B", 0, Some(40_000));
    sample(&mut driver, Some(90_000), None);
    assert!(
        !choice::shares(driver.core(), a, b),
        "an unreadable total means no share"
    );
    assert!(choice::conflicts(driver.core(), a, b));
    assert_eq!(
        choice::share_refusal(driver.core(), a, b),
        Some("card 0 total unknown".to_string())
    );
}

#[test]
fn free_unknown_for_the_not_loaded_one_conflicts_and_refuses_with_free_unknown() {
    let mut driver = share_driver(0);
    let (a, _) = resident_on(&mut driver, "A", 0, Some(40_000));
    let b = cold_on(&mut driver, "B", 0, Some(40_000));
    sample(&mut driver, None, Some(100_000));
    assert!(!choice::shares(driver.core(), a, b), "free None refuses");
    assert!(choice::conflicts(driver.core(), a, b));
    assert_eq!(
        choice::share_refusal(driver.core(), a, b),
        Some("card 0 free unknown".to_string())
    );
}

// --------------------------------------------------------------- third model --

#[test]
fn third_resident_on_the_card_conflicts_with_the_new_pair() {
    let mut driver = share_driver(0);
    let (a, _) = resident_on(&mut driver, "A", 0, Some(40_000));
    let b = cold_on(&mut driver, "B", 0, Some(40_000));
    let (_c, _) = resident_on(&mut driver, "C", 0, None);
    sample(&mut driver, Some(90_000), Some(100_000));
    assert!(!choice::shares(driver.core(), a, b), "C is resident on card 0");
    assert!(choice::conflicts(driver.core(), a, b));
    assert_eq!(
        choice::share_refusal(driver.core(), a, b),
        Some("third model C on the card".to_string())
    );
}

#[test]
fn two_queued_placed_models_and_a_resident_decide_without_recursing() {
    let mut driver = share_driver(0);
    let (a, _) = resident_on(&mut driver, "A", 0, Some(40_000));
    let b = placed_on(&mut driver, "B", 0, Some(40_000));
    let c = placed_on(&mut driver, "C", 0, Some(40_000));
    sample(&mut driver, Some(90_000), Some(100_000));
    queue_turn(&mut driver, b);
    queue_turn(&mut driver, c);
    // Deciding must terminate: the queued, not-yet-placed models are read
    // without a pick, so neither pick re-enters the third-model read.
    assert!(choice::conflicts(driver.core(), b, a), "C is queued on card 0");
    assert!(choice::conflicts(driver.core(), c, a), "B is queued on card 0");
    assert!(!choice::shares(driver.core(), b, a));
    assert_eq!(
        choice::share_refusal(driver.core(), b, a),
        Some("third model C on the card".to_string())
    );
    assert_eq!(
        choice::share_refusal(driver.core(), c, a),
        Some("third model B on the card".to_string())
    );
    driver.assert_invariants();
}

// ------------------------------------------------------------- load beside --

#[test]
fn fitting_pair_loads_beside_with_no_unload_and_resident_turns_still_grant() {
    let mut driver = share_driver(0);
    let a = cold_on(&mut driver, "A", 0, Some(40_000));
    let b = cold_on(&mut driver, "B", 0, Some(40_000));
    sample(&mut driver, Some(90_000), Some(100_000));
    let first = chat(&mut driver, a);
    request_ended(&mut driver, first);
    assert_eq!(driver.core().residents, vec![a]);

    let mark = driver.mark();
    driver.join(b);
    let started = started_ops(driver.effects_since(mark));
    assert!(
        started.contains(&(engine(&driver, b), OpKind::Load)),
        "B's load started: {started:?}"
    );
    assert!(
        !started.contains(&(engine(&driver, a), OpKind::Unload)),
        "A was not unloaded for B: {started:?}"
    );

    let newer = driver.join(a);
    assert!(granted(&driver, newer), "A's next turn grants while B loads");
    answer_open(&mut driver);
    assert_eq!(driver.core().residents, vec![a, b], "both resident on card 0");
    driver.assert_invariants();
}

#[test]
fn free_below_the_not_loaded_budget_conflicts_until_free_comes_up() {
    let mut driver = share_driver(0);
    let (a, _) = resident_on(&mut driver, "A", 0, Some(40_000));
    let b = cold_on(&mut driver, "B", 0, Some(40_000));
    sample(&mut driver, Some(39_999), Some(100_000));
    assert!(
        !choice::shares(driver.core(), a, b),
        "free is one MiB short of B's budget"
    );
    assert!(choice::conflicts(driver.core(), a, b));
    assert_eq!(
        choice::share_refusal(driver.core(), a, b),
        Some("free 39999 MiB < budget 40000 MiB".to_string())
    );
    sample(&mut driver, Some(40_000), Some(100_000));
    assert!(choice::shares(driver.core(), a, b), "free exactly B's budget shares");
    assert!(!choice::conflicts(driver.core(), a, b));
}

// ------------------------------------------------------------- grows past budget --

#[test]
fn grown_resident_swaps_with_the_free_fallback_line_and_shares_again_when_free() {
    let mut driver = share_driver(0);
    let a = cold_on(&mut driver, "A", 0, Some(40_000));
    let b = cold_on(&mut driver, "B", 0, Some(40_000));
    sample(&mut driver, Some(90_000), Some(100_000));
    let first = chat(&mut driver, a);
    request_ended(&mut driver, first);

    // A's free reading drops below B's budget: B cannot join, A is swapped out.
    sample(&mut driver, Some(1_000), Some(100_000));
    let mark = driver.mark();
    driver.join(b);
    let started = started_ops(driver.effects_since(mark));
    assert!(
        started.contains(&(engine(&driver, a), OpKind::Unload)),
        "the swap ends A: {started:?}"
    );
    assert_eq!(
        fallback_lines(driver.effects_since(mark)),
        vec!["[server] card-share: B cannot join A on card 0: free 1000 MiB < budget 40000 MiB; swapping".to_string()],
        "the fallback line names the free reading, read before A was ended"
    );
    answer_open(&mut driver);
    assert_eq!(driver.core().residents, vec![b], "B replaced A");

    sample(&mut driver, Some(90_000), Some(100_000));
    assert!(
        !choice::conflicts(driver.core(), a, b),
        "with enough free again the pair shares"
    );
}

// ------------------------------------------------------------------- holds --

/// A `CardHold` stand-in booked on `card`: its model id is in no `Core::models`,
/// so it is never a sharer.
fn booked_hold(driver: &mut Driver, card: Card) -> ModelId {
    let now = driver.now();
    let core = driver.core_mut();
    let model = core.next_model();
    let turn = core.next_turn();
    core.turns.insert(
        turn,
        Turn {
            model,
            kind: TurnKind::HoldTurn,
            holds: true,
            own_generation: false,
            state: TurnState::Queued {
                at: now,
                deadline: now + QUEUE_DEADLINE,
            },
            error: None,
            session: None,
            prefix: String::new(),
            live: None,
        },
    );
    core.queue.push_back(turn);
    if core.next_deadline.is_none() {
        core.next_deadline = Some(now + WORKER_BACKOFF_S);
    }
    let hold = core.next_hold();
    core.holds.insert(
        hold,
        Hold {
            model,
            holder: "outside".to_string(),
            pid: None,
            cards: BTreeSet::from([card]),
            state: HoldState::Booked,
            reason: None,
            turn,
            drain: None,
        },
    );
    model
}

#[test]
fn a_reserve_on_card_zero_conflicts_with_both_sharers() {
    let mut driver = share_driver(0);
    let a = cold_on(&mut driver, "A", 0, Some(40_000));
    let b = cold_on(&mut driver, "B", 0, Some(40_000));
    sample(&mut driver, Some(90_000), Some(100_000));
    assert!(!choice::conflicts(driver.core(), a, b), "the pair shares");
    let hold = booked_hold(&mut driver, 0);
    assert!(choice::conflicts(driver.core(), hold, a), "a hold clashes with A");
    assert!(choice::conflicts(driver.core(), hold, b), "a hold clashes with B");
    assert!(!choice::shares(driver.core(), hold, a), "a hold has no budget");
    driver.assert_invariants();
}

// --------------------------------------------------------------- over budget --

/// A resident `A` with budget 50,000 MiB and its engine's pid.
fn over_budget_setup(driver: &mut Driver) -> (ModelId, u32) {
    let (a, replica) = resident_on(driver, "A", 0, Some(50_000));
    (a, resident_pid(driver, replica))
}

#[test]
fn over_budget_logs_once_and_the_cards_row_names_the_model() {
    let mut driver = share_driver(0);
    let (a, pid) = over_budget_setup(&mut driver);
    let mark = driver.mark();
    sample_processes(
        &mut driver,
        Some(90_000),
        Some(100_000),
        Some(vec![GpuProcess {
            pid,
            used_mib: Some(50_001),
        }]),
    );
    assert_eq!(
        fallback_lines(driver.effects_since(mark)),
        Vec::<String>::new(),
        "no fallback line on a snapshot"
    );
    let lines: Vec<String> = logs(driver.effects_since(mark)).lines().map(str::to_string).collect();
    assert!(
        lines.contains(&"[server] card-share: A holds 50001 MiB on card 0, over its budget 50000 MiB".to_string()),
        "the over-budget line: {lines:?}"
    );
    let rows = cards_view(&mut driver);
    assert_eq!(rows.len(), 1, "one card");
    assert_eq!(rows[0].over_budget, vec!["A".to_string()]);
    let _ = a;

    // A second identical snapshot logs nothing new.
    let mark = driver.mark();
    sample_processes(
        &mut driver,
        Some(90_000),
        Some(100_000),
        Some(vec![GpuProcess {
            pid,
            used_mib: Some(50_001),
        }]),
    );
    assert!(
        !logs(driver.effects_since(mark)).contains("over its budget"),
        "already over: no second line"
    );

    // Back under the budget logs once and clears the row.
    let mark = driver.mark();
    sample_processes(
        &mut driver,
        Some(90_000),
        Some(100_000),
        Some(vec![GpuProcess {
            pid,
            used_mib: Some(40_000),
        }]),
    );
    let lines: Vec<String> = logs(driver.effects_since(mark)).lines().map(str::to_string).collect();
    assert!(
        lines.contains(&"[server] card-share: A back within its budget on card 0 (40000 MiB)".to_string()),
        "the back-within line: {lines:?}"
    );
    assert_eq!(cards_view(&mut driver)[0].over_budget, Vec::<String>::new());
    driver.assert_invariants();
}

#[test]
fn over_budget_entry_is_dropped_without_a_log_when_the_engine_has_ended() {
    let mut driver = share_driver(0);
    let (a, replica) = resident_on(&mut driver, "A", 0, Some(50_000));
    let pid = resident_pid(&driver, replica);
    sample_processes(
        &mut driver,
        Some(90_000),
        Some(100_000),
        Some(vec![GpuProcess {
            pid,
            used_mib: Some(60_000),
        }]),
    );
    assert_eq!(cards_view(&mut driver)[0].over_budget, vec!["A".to_string()]);

    // The engine ends: no pids left for the model.
    let core = driver.core_mut();
    core.replicas.get_mut(&replica).expect("the replica").state = ReplicaState::Cold;
    core.residents.retain(|model| *model != a);
    core.current = None;

    let mark = driver.mark();
    sample_processes(&mut driver, Some(90_000), Some(100_000), None);
    assert!(
        !logs(driver.effects_since(mark)).contains("card-share:"),
        "no log line when the stale entry is dropped"
    );
    assert!(driver.core().over_budget.is_empty(), "the stale entry is gone");
    assert_eq!(cards_view(&mut driver)[0].over_budget, Vec::<String>::new());
    driver.assert_invariants();
}

#[test]
fn over_budget_is_silent_while_card_share_is_off() {
    let mut driver = Driver::new(Config {
        co_resident: true,
        ..Config::default()
    });
    let (a, replica) = resident_on(&mut driver, "A", 0, Some(50_000));
    let pid = resident_pid(&driver, replica);
    let mark = driver.mark();
    sample_processes(
        &mut driver,
        Some(90_000),
        Some(100_000),
        Some(vec![GpuProcess {
            pid,
            used_mib: Some(60_000),
        }]),
    );
    assert!(!logs(driver.effects_since(mark)).contains("over its budget"));
    assert_eq!(cards_view(&mut driver)[0].over_budget, Vec::<String>::new());
    let _ = a;
}
