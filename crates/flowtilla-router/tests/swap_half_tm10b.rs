//! TM10b-1: the failed swap keeps the half it failed in.
//!
//! Python's `swap["phase"]` is only ever `"unloading"` or `"loading"` and never
//! moves once the swap fails (basalt @ 0db0a4faa serve/router.py 1553, 1665, read
//! by `swap_status` at 790). `SwapPhase::Failing` carries `during: SwapHalf`, set
//! at the two places a swap goes `Failing`: `fail_swap` (an op of the swap failed,
//! from a running half) and `cleanup_opened` (an ending opened, from any phase -
//! from `Failing` it carries the half over). These tests drive the core through
//! events, as `failure_paths.rs` does, and assert the half each failure recorded.
//!
//! What is NOT asserted here, and why (the run report carries the full argument):
//! a `Failing { during: SwapHalf::Unloading }` swap never stands. A swap stands
//! `Failing` only while `cleanup_opened` opened a graceful end for it, and that
//! needs a `Resident` replica of the target - which cannot exist while the swap
//! is `Unloading`, because the target's loads do not start until every old is out
//! (S1 step 5 before step 7, `swap::advance_swap`). Every failure that happens
//! while the half runs `Unloading` - the old's ending failing (`fail_end`), the
//! target's claimed load failing, an overran op - is cleared by the same event's
//! transaction, so the half it recorded is never observable. The half a standing
//! failed swap recorded is therefore always `Loading`, and the tests below assert
//! exactly that at both sites.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::missing_docs_in_private_items,
    clippy::too_many_lines
)]

use flowtilla_router::core::state::Config;
use flowtilla_router::core::types::{
    Event, ModelId, Need, OpKind, OpResult, Outcome, ReplicaId, ReplicaState, SwapHalf, SwapPhase,
};
use flowtilla_router::driver::Driver;

mod common;

use common::*;

// ------------------------------------------------------------- fixtures (local) ----

/// A pool of `engines.len()` replicas, each on its own card, none loaded (P1):
/// the fixture `failure_paths.rs`' `pool_of` builds.
fn pool_of(driver: &mut Driver, name: &str, engines: &[&str]) -> (ModelId, Vec<ReplicaId>) {
    let model = driver.core().next_model();
    let replicas: Vec<ReplicaId> = engines
        .iter()
        .enumerate()
        .map(|(index, _)| {
            let card = u32::try_from(index).expect("a small card");
            cold_replica(driver.core_mut(), model, cards(&[card]))
        })
        .collect();
    registered_model(driver.core_mut(), name, model, replicas.clone(), Vec::new());
    driver.core_mut().models.get_mut(&model).expect("the model").pool = true;
    (model, replicas)
}

/// Book `pid` as `replica`'s engine process (`Event::Spawned`, rule R1.2): the
/// report must name the generation the replica's `Loading` state carries.
fn spawn_engine(driver: &mut Driver, replica: ReplicaId, pid: u32) {
    let generation = match &driver.core().replicas[&replica].state {
        ReplicaState::Loading { generation, .. } => *generation,
        other @ (ReplicaState::Cold
        | ReplicaState::Resident { .. }
        | ReplicaState::Parked { .. }
        | ReplicaState::Asleep { .. }
        | ReplicaState::Waking { .. }
        | ReplicaState::Parking { .. }
        | ReplicaState::Sleeping { .. }
        | ReplicaState::Unloading { .. }
        | ReplicaState::Exiting { .. }
        | ReplicaState::Killing { .. }
        | ReplicaState::Stuck { .. }) => panic!("the replica is {other:?}, not loading"),
    };
    driver.step(Event::Spawned {
        replica,
        generation,
        pids: vec![pid],
    });
}

/// A machine reading for the pool fixtures: cards 0 and 1's free MiB and the
/// machine's free RAM.
fn machine(d: &Driver, card0_free: u64, card1_free: u64, ram_mib: u64) -> flowtilla_hw::hardware::Snapshot {
    let reading = |card: u32, free: u64| flowtilla_hw::hardware::CardReading {
        nvml_index: card,
        cuda_index: Some(card),
        total_mib: Some(40_960),
        free_mib: Some(free),
        processes: Some(Vec::new()),
    };
    flowtilla_hw::hardware::Snapshot {
        taken_at: d.now(),
        cards: vec![reading(0, card0_free), reading(1, card1_free)],
        available_ram_mib: Some(ram_mib),
    }
}

/// The half a standing swap's `Failing` phase recorded, with its error and its
/// `answered`, or a panic naming the phase that stands instead.
fn failing_half(d: &Driver) -> (SwapHalf, Outcome, bool) {
    let swap = d.core().swap.as_ref().expect("a swap stands");
    match &swap.phase {
        SwapPhase::Failing {
            error,
            answered,
            during,
        } => (*during, error.clone(), *answered),
        phase @ (SwapPhase::Unloading | SwapPhase::Loading) => panic!("the swap stands {phase:?}, not Failing"),
    }
}

// ------------------------------------------------------------------- case 5 (unit) ----

/// `SwapHalf::as_str` is Python's word for the swap block, and
/// `SwapPhase::half` reads the half a phase stands for: the phase itself while it
/// runs, and the half a failed swap failed in - the word never moves once the swap
/// fails (basalt @ 0db0a4faa serve/router.py 1553, 1665, 790).
#[test]
fn the_half_names_its_word_and_half_reads_either_phase() {
    assert_eq!(SwapHalf::Unloading.as_str(), "unloading");
    assert_eq!(SwapHalf::Loading.as_str(), "loading");
    assert_eq!(SwapPhase::Unloading.half(), SwapHalf::Unloading);
    assert_eq!(SwapPhase::Loading.half(), SwapHalf::Loading);
    for during in [SwapHalf::Unloading, SwapHalf::Loading] {
        let phase = SwapPhase::Failing {
            error: Outcome::EngineDied { message: "x".into() },
            answered: false,
            during,
        };
        assert_eq!(phase.half(), during, "a failed swap keeps the half it failed in");
    }
}

// ------------------------------------------------- case 2: site (a) from Loading ----

/// A swap whose load fails while the loading half runs records `Loading`: the op
/// failure goes through `fail_swap`, and the swap stands `Failing` on it - the
/// graceful end of the replica that loaded is in flight (P1, S1's exception path),
/// and the batch is the fold's to fail, not the failure's.
#[test]
fn a_swap_that_fails_while_loading_records_loading() {
    let mut d = Driver::new(Config::default());
    let (p, replicas) = pool_of(&mut d, "pool", &["A", "A replica"]);
    let (primary, sibling) = (replicas[0], replicas[1]);

    let mark = d.mark();
    let turn = d.join(p);
    let first = started_op_of(d.effects_since(mark), OpKind::Load).expect("the primary's load starts");
    spawn_engine(&mut d, primary, 7001);
    let after_first = d.complete_op(first, Ok(OpResult::Loaded { measured_mib: None }));
    assert!(
        matches!(
            d.core().replicas[&primary].state,
            ReplicaState::Resident { pid: Some(7001), .. }
        ),
        "the primary loaded on its engine: {:?}",
        d.core().replicas[&primary].state
    );
    let second = started_op_of(&after_first, OpKind::Load).expect("the sibling's load starts");

    let failed = d.complete_op(second, Err(Outcome::EngineDied { message: "boom".into() }));

    assert_eq!(
        d.core().replicas[&sibling].state,
        ReplicaState::Cold,
        "the replica whose load failed never came up, so its claim goes back to Cold"
    );
    let (during, error, answered) = failing_half(&d);
    assert_eq!(during, SwapHalf::Loading, "the swap failed in the loading half");
    assert!(
        matches!(&error, Outcome::EngineDied { message } if message == "boom"),
        "the failure's own error stands on the swap: {error:?}"
    );
    assert!(!answered, "the batch is not answered yet: the fold fails it");
    assert_eq!(
        failed_turns(&failed).iter().filter(|(one, _)| *one == turn).count(),
        0,
        "the batch is failed by the fold, not here"
    );
    assert!(
        started_op_of(&failed, OpKind::Unload).is_some(),
        "the replica that loaded is ended gracefully while the swap stands Failing"
    );
    d.assert_invariants();
}

// ------------------------------------------------- case 3: path (b) from Loading ----

/// A swap a RAM refusal fails while the loading half runs records `Loading` too:
/// the refusal reaches the failure owner through `fail_end`, and
/// `cleanup_opened` - the path that reassigns `Failing` from any phase - reads the
/// half off the phase it reassigns.
#[test]
fn a_swap_a_ram_refusal_fails_while_loading_records_loading() {
    let mut d = Driver::new(Config {
        ram_floor_mib: 0,
        ..Config::default()
    });
    let (p, replicas) = pool_of(&mut d, "pool", &["A", "A replica"]);
    let (primary, sibling) = (replicas[0], replicas[1]);

    let mark = d.mark();
    let turn = d.join(p);
    let first = started_op_of(d.effects_since(mark), OpKind::Load).expect("the primary's load starts");
    spawn_engine(&mut d, primary, 7001);

    // The sibling's weights load needs 20 GiB the machine does not have: the room
    // check refuses it once the primary's answer moves the load on (R4.6 step 5).
    d.core_mut().replicas.get_mut(&sibling).expect("the sibling").ram_need = Need::Scalar(20_000);
    let short = machine(&d, 40_000, 40_000, 1_000);
    d.step(Event::Hw(short));

    let refused = d.complete_op(first, Ok(OpResult::Loaded { measured_mib: None }));

    let (during, error, answered) = failing_half(&d);
    assert_eq!(during, SwapHalf::Loading, "the swap failed in the loading half");
    assert!(
        matches!(&error, Outcome::RamShort { .. }),
        "the refusal's own error stands on the swap: {error:?}"
    );
    assert!(!answered, "the batch is not answered yet: the fold fails it");
    assert!(
        started_op_of(&refused, OpKind::Unload).is_some(),
        "the replica that loaded is ended gracefully while the swap stands Failing"
    );
    assert!(
        failed_turns(&refused).iter().all(|(one, _)| *one != turn),
        "the batch is failed by the fold, not here"
    );
    d.assert_invariants();
}

// --------------------------------------- case 4: path (b) + the answered flag ----

/// A worker error that lands on a swap mid-load reaches `cleanup_opened` (the path
/// that reassigns `Failing` from any phase): the swap stands `Failing` on the
/// loading half it failed in, and - F5's guard having answered the head's batch
/// itself - `answered` stands `true`, so the fold that runs when the graceful end
/// answers must not fail the batch a second time.
///
/// The carry-over a second `Failing` write would make - a new error over the old,
/// the half kept, `answered` kept - is unreachable at the event level: every path
/// that runs `release` first, which every path to `Failing` does, takes every
/// `Load` op of the target out of the table, and a `Failing` swap always stands
/// with its cleanup's op in flight (`FailingSwapIdle`), so no second failure can
/// reach `cleanup_opened` while the swap stands. The run report carries the
/// argument.
#[test]
fn a_worker_error_on_a_loading_swap_answers_its_batch_and_keeps_the_half() {
    let mut d = Driver::new(Config {
        ram_floor_mib: 0,
        ..Config::default()
    });
    let (p, replicas) = pool_of(&mut d, "pool", &["A", "A replica"]);
    let (primary, sibling) = (replicas[0], replicas[1]);

    let mark = d.mark();
    let turn = d.join(p);
    let first = started_op_of(d.effects_since(mark), OpKind::Load).expect("the primary's load starts");
    spawn_engine(&mut d, primary, 7001);
    let after_first = d.complete_op(first, Ok(OpResult::Loaded { measured_mib: None }));
    let _second = started_op_of(&after_first, OpKind::Load).expect("the sibling's load starts");
    spawn_engine(&mut d, sibling, 7002);

    let error = Outcome::EngineDied {
        message: "the pass fell".into(),
    };
    let failure = d.step(Event::WorkerError {
        head: Some(p),
        error: error.clone(),
    });

    let (during, stood, answered) = failing_half(&d);
    assert_eq!(during, SwapHalf::Loading, "the swap failed in the loading half");
    assert_eq!(
        stood, error,
        "the guard's own error stands on the swap the cleanup opened for"
    );
    assert!(
        answered,
        "F5's guard answered the head's batch itself: the fold must not fail it again"
    );
    assert_eq!(
        failed_turns(&failure).iter().filter(|(one, _)| *one == turn).count(),
        1,
        "the batch is failed once, at the error"
    );
    assert!(
        started_op_of(&failure, OpKind::Unload).is_some(),
        "the replica that loaded is ended gracefully while the swap stands Failing"
    );
    assert!(
        !killed(&failure).contains(&7001),
        "the error kills no replica that loaded: {:?}",
        killed(&failure)
    );

    // The graceful end answers `Busy`: the engine could not be ended, so the fold
    // clears the swap without failing the batch a second time.
    let cleanup = started_op_of(&failure, OpKind::Unload).expect("the loaded replica is ended");
    let answered_effects = d.complete_op(cleanup, Ok(OpResult::Busy));
    assert!(
        failed_turns(&answered_effects).iter().all(|(one, _)| *one != turn),
        "the fold honors `answered`: the batch is not failed twice: {:?}",
        failed_turns(&answered_effects)
    );
    assert!(d.core().swap.is_none(), "the fold ends the swap");
    assert!(
        matches!(
            d.core().replicas[&primary].state,
            ReplicaState::Resident { pid: Some(7001), .. }
        ),
        "the kept replica stays Resident on the engine that was never killed: {:?}",
        d.core().replicas[&primary].state
    );
    assert_eq!(d.core().current, Some(p), "and the model may still run");
    d.assert_invariants();
}
