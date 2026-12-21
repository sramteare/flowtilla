//! The task 15d parity sweep of the `test_parking.py` and `test_router.py`
//! rows in `docs/parity/router.csv` that `tests/parity_sweep.rs` deferred and
//! that are no longer deferred: the model-cache setting's start-up checks
//! (`Setting`) and the VRAM reserve the machine keeps and every later start
//! applies (`Swap::test_a_reserve_applies_to_the_models_loaded_later`).
//!
//! The `Setting` checks are `flowtilla-config`'s (`cli::model_cache_plan`);
//! the machine's figure they need comes in as a `flowtilla-hw` procfs reading
//! passed in, not read inside the config crate - which is how the start-up
//! binary will wire them. The reserve is `Event::VramReserve` and the line
//! every later engine start says. The sleep sidecar row (`SleepControl`) is
//! ported in `tests/sleep_control.rs`.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use flowtilla_config::cli;
use flowtilla_hw::procfs;
use flowtilla_router::core::state::{Config, Model, Replica};
use flowtilla_router::core::types::{
    Effect, Event, ModelId, Need, OpKind, OpResult, ReplicaId, ReplicaState, TurnState,
};
use flowtilla_router::driver::Driver;

mod common;

// ------------------------------------------------------------ the fixtures ----

/// A driver over a new core, co-resident on (T4): the `Swap` fixture's router.
fn driver_co() -> Driver {
    Driver::new(Config {
        co_resident: true,
        ..Config::default()
    })
}

/// A registered model with one cold engine alone on `card`.
fn cold(driver: &mut Driver, name: &str, card: u32) -> ModelId {
    let core = driver.core_mut();
    let model = core.next_model();
    let replica = core.next_replica();
    core.replicas.insert(
        replica,
        Replica {
            cards: Some(std::collections::BTreeSet::from([card])),
            model,
            ram_need: Need::Unmeasured,
            size_bytes: None,
            state: ReplicaState::Cold,
        },
    );
    core.models
        .insert(model, Model::new(name.to_string(), vec![replica], Vec::new()));
    model
}

/// The model's first engine.
fn engine(driver: &Driver, model: ModelId) -> ReplicaId {
    driver.core().models[&model].replicas[0]
}

/// A chat request end to end: the join, the load it opens, and the load's
/// answer; returns the effects of the load's completion.
fn chat(driver: &mut Driver, model: ModelId) -> Vec<Effect> {
    let turn = driver.join(model);
    let load = driver
        .effects()
        .iter()
        .rev()
        .find_map(|effect| match effect {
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
            | Effect::Log { .. }
            | Effect::SwapNote(_) => None,
        })
        .expect("the join opened a load");
    let effects = driver.complete_op(load, Ok(OpResult::Loaded { measured_mib: None }));
    assert!(
        driver.core().turns[&turn].state
            == TurnState::Running {
                replica: engine(driver, model),
                generation: common::resident_generation(driver.core(), engine(driver, model)),
            },
        "the turn that made it load is served (T8)"
    );
    effects
}

fn logged(effects: &[Effect], needle: &str) -> Vec<String> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::Log { line } if line.contains(needle) => Some(line.clone()),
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
        .collect()
}

// ---------------------------------------------------------------- Setting ----

/// The Python's `meminfo_mib("MemTotal")`: the figure the start-up reads off
/// `/proc/meminfo` for the cache check, here the procfs parser over a fixture
/// `meminfo` text, exactly as the start-up wiring will hand it in.
fn total_mib(text: &str) -> Option<u64> {
    procfs::parse_meminfo_mib(text, "MemTotal")
}

/// Python: tests/test_parking.py::Setting::test_unset_is_off_and_prints_nothing
/// adapted: the Python calls the start-up's plan with a patched `meminfo_mib`;
/// the crate's plan takes the reading in, and the start line it prints is its
/// `line` field - `None` when the cache is off is what prints nothing.
#[test]
fn unset_is_off_and_prints_nothing() {
    let two = [None, None];
    let off = cli::model_cache_plan(0, false, 2, &two, true, Some(65536)).expect("off is a fine setting");
    assert_eq!((off.budget_mib, off.floor_mib), (0, 0));
    assert_eq!(off.line, None, "an unset cache prints nothing");
    let one = [None];
    let off = cli::model_cache_plan(0, false, 1, &one, true, Some(65536)).expect("off needs no models");
    assert_eq!((off.budget_mib, off.floor_mib), (0, 0));
    assert_eq!(off.line, None);
}

/// Python: tests/test_parking.py::Setting::test_a_setting_that_cannot_work_stops_the_start
/// adapted: the Python's `fail()` text is the crate's `Err`; the machine's
/// `MemTotal` comes in through the `flowtilla-hw` procfs reading, and the
/// Linux-only check reads as the passed-in `suspend_available` flag.
#[test]
fn a_setting_that_cannot_work_stops_the_start() {
    let total = total_mib("MemTotal:       67108864 kB\nMemFree:         1048576 kB\n");
    assert_eq!(total, Some(65536), "the procfs reading the plan is passed");
    let two = [None, None];
    let refused = |mib, models, reserves: &[Option<i64>], linux, mock| {
        cli::model_cache_plan(mib, mock, models, reserves, linux, total)
            .expect_err("a setting that cannot work stops the start")
    };
    let text = refused(-1, 2, &two, true, false);
    assert!(text.contains("0 (off) or more"), "{text}");
    let text = refused(100, 1, &two, true, false);
    assert!(text.contains("two or more models"), "{text}");
    let text = refused(100, 2, &two, true, true);
    assert!(text.contains("not --mock-engine"), "{text}");
    let text = refused(100, 2, &two, false, false);
    assert!(text.contains("Linux only"), "{text}");
    let text = refused(63000, 2, &two, true, false);
    assert!(text.contains("more than this machine can park"), "{text}");
    // The floor the refusal counts with is the highest reserve and the
    // margin: 63000 > 65536 - (8192 + 1024).
    let text = refused(63000, 2, &[Some(8192), Some(8192)], true, false);
    assert!(text.contains("more than this machine can park"), "{text}");
    // And one the machine can park passes, saying the floor it keeps.
    let plan = cli::model_cache_plan(20000, false, 2, &two, true, total).expect("a workable setting");
    assert_eq!((plan.budget_mib, plan.floor_mib), (20000, 3072));
    let line = plan.line.expect("an on cache prints its start line");
    assert!(line.contains("up to 20000 MiB"), "{line}");
    assert!(line.contains("under 3072 MiB"), "{line}");
}

// ------------------------------------------------------------ the reserve ----

/// Python: tests/test_router.py::Swap::test_a_reserve_applies_to_the_models_loaded_later
/// adapted: the engine's `vram(reserve)` call and the route's 200 answer are
/// the adapter's and the server's (`Backend` has no vram session yet - task
/// 6b-3); what the Core owes is the figure kept on every replica from the
/// reserve event and the line each engine start says it with - the lines the
/// port counts in the mock call's place, the `assert_called_once_with`s.
#[test]
fn a_reserve_applies_to_the_models_loaded_later() {
    let mut driver = driver_co();
    let a = cold(&mut driver, "A", 0);
    let b = cold(&mut driver, "B", 1);
    let first = chat(&mut driver, a);
    assert!(
        logged(&first, "VRAM reserve").is_empty(),
        "no reserve was asked: {:?}",
        logged(&first, "VRAM reserve")
    );
    // The chat's turn still runs; end it, or the reserve queues (P4.9).
    let running = driver
        .core()
        .turns
        .iter()
        .find(|(_, entry)| entry.model == a && matches!(entry.state, TurnState::Running { .. }))
        .map(|(turn, _)| *turn)
        .expect("the chat's turn runs");
    common::end_turn(&mut driver, running);

    // `POST /v1/vram`: the machine's figure; the running model's engine gets
    // the word at once, the idle one keeps it for its own start.
    let effects = driver.step(Event::VramReserve {
        reserve_mib: Some(2048),
        skip: Vec::new(),
    });
    assert_eq!(
        logged(&effects, "the 2048 MiB VRAM reserve"),
        vec!["applying the 2048 MiB VRAM reserve of A".to_string()],
        "the active model's engine gets the reserve at once"
    );
    assert_eq!(
        driver.core().vram_reserve.get(&engine(&driver, b)),
        Some(&2048),
        "the model loaded later already carries the figure"
    );

    // B loads on its free card: its start carries the reserve too.
    let mark = driver.mark();
    chat(&mut driver, b);
    let started = driver.effects_since(mark);
    assert!(
        started.iter().any(|effect| matches!(
            effect,
            Effect::StartOp { replica, kind: OpKind::Load, .. } if *replica == engine(&driver, b)
        )),
        "B's engine started: {started:?}"
    );
    assert_eq!(
        logged(started, "the 2048 MiB VRAM reserve"),
        vec!["applying the 2048 MiB VRAM reserve of B".to_string()],
        "the reserve belongs to the machine: B's load applies it too"
    );

    // A second `POST /vram` updates the figure every later start carries.
    driver.step(Event::VramReserve {
        reserve_mib: Some(3072),
        skip: Vec::new(),
    });
    assert_eq!(driver.core().vram_reserve.get(&engine(&driver, a)), Some(&3072));
    driver.assert_invariants();
}
