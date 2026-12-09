//! The task 15c parity sweep of the rows `docs/parity/router.csv` still marked
//! missing that the `Core` itself answers: the waiters of a restarting engine
//! and the engine end beside arriving requests (`test_restart_waiters.py`), and
//! the three `SharingTheGpu` rules the core owns - the unload refused while a
//! request runs, the idle unload and the two bounds that are off by default.
//!
//! The driving style is `load_path.rs`'s: a request is an `Event::Join` with
//! its answer on the `Reply` effects, an engine start is the `Effect::StartOp`
//! the test answers with `Driver::complete_op`, a start whose process exited
//! before its READY line is the `Outcome::EngineDied` the actor answers with,
//! and the end of a process is the actor's `Event::KillRequested` (design.md
//! §4.1: only the actor kills). The slot count of these Python tests is the
//! engine's own `--max-running` figure, so where a rule has a 2-slot and a
//! 4-slot twin the 2-slot twin is ported here and the other stands below.
//!
//! ## Deferred, with the reason
//!
//! - `tests/test_fatal_recovery.py::FatalRecovery::test_an_earlier_window_never_finished_is_fatal` -
//!   phase 2 (Basalt adapter): needs the C++ engine's `ERR verify: an earlier
//!   window never finished on the GPU (#267)` line and `ProcessEngine._pump`'s
//!   fatal check reading it ahead of the `DONE` that follows.
//! - `tests/test_fatal_recovery.py::FatalRecovery::test_batch_timeout_signature_also_invalidates_engine` -
//!   phase 2 (Basalt adapter): needs the engine's `ERR verify batch: timed out
//!   at layer N ... (#267)` signature, which the Python matches to invalidate
//!   `ProcessEngine.alive()`.
//! - `tests/test_fatal_recovery.py::FatalRecovery::test_fatal_lines_are_checked_before_batch_routing` -
//!   phase 2 (Basalt adapter): needs the engine's batch-line routing: the pump
//!   testing a fatal `ERR` before a slot queue (`ProcessEngine.slot_q`) sees it
//!   or the `BDONE` behind it.
//! - `tests/test_fatal_recovery.py::FatalRecovery::test_http_health_and_next_request_recovery` -
//!   phase 2 (Basalt adapter): needs the fatal `ERR` invalidating
//!   `engine.alive()` under `/health` and the error frame of the streamed
//!   `/v1/chat/completions` (the SSE chat route landed with 6b-2; what is
//!   missing is the adapter's fatal line).
//! - `tests/test_fatal_recovery.py::FatalRecovery::test_validation_error_does_not_kill_engine` -
//!   phase 2 (Basalt adapter): needs the engine's `ERR prompt exceeds context`
//!   answer, which the Python raises as `ValueError` and leaves the process
//!   alive, so the next `generate` of the same process works.
//! - `tests/test_restart_waiters.py::RestartWaiters::test_an_engine_err_answers_at_once_not_batched` -
//!   phase 2 (Basalt adapter, the SessionCore of LA3): needs the engine's
//!   up-front `ERR` refusal on an unbatched prompt: `ProcessEngine` answers at
//!   once instead of draining a `DONE` that never comes while holding the
//!   control lines - the `ERR` answer of the batch loop is LA3's.
//! - `tests/test_restart_waiters.py::RestartWaiters::test_an_engine_err_answers_at_once_solo_loop` -
//!   phase 2 (Basalt adapter, the SessionCore of LA3): the same up-front `ERR`
//!   refusal on the solo `GEN` loop of `ProcessEngine.generate`, which is the
//!   solo half of LA3.
//! - `tests/test_restart_waiters.py::RestartWaiters::test_an_old_request_meets_a_restart_in_progress` -
//!   phase 2 (the shared process supervisor P1): needs the process pipes
//!   themselves: `_send` on an engine whose `proc` `restart()` has already
//!   closed raising `EngineDied` and `death_note()` reading the dead process
//!   without an `AttributeError` - the kill ladder and the death note from the
//!   log tail land with P1.
//! - `tests/test_restart_waiters.py::RestartWaiters::test_solo_engine_is_unchanged` -
//!   phase 2 (Basalt adapter, the reader of LA4): needs the engine's
//!   `INFO ... batch_slots=0` answer, which sets `ProcessEngine.batch` to 0 and
//!   keeps the restart solo - the INFO lines are parsed by LA4's reader.
//! - `tests/test_restart_waiters.py::RestartWaiters::test_waiters_get_a_clean_503_when_the_engine_stays_down_4_slots` -
//!   phase 2 (Basalt adapter, the SessionCore of LA3): what the variant adds
//!   over its twin is the four `--max-running` slot queues (`slot_q`, `slot_cv`)
//!   the waiters sit on - the `BWAIT`/`BYIELD` slot queues of LA3; the rule is
//!   adapted at Core level by
//!   `tests/load_path.rs::the_boot_error_is_kept_and_replayed`.
//! - `tests/test_restart_waiters.py::RestartWaiters::test_waiters_go_on_with_the_new_engine_4_slots` -
//!   phase 2 (Basalt adapter, the SessionCore of LA3): as for its 503 twin,
//!   only the engine's four slot queues differ; the rule is ported by its
//!   2-slot twin below.
//! - `tests/test_parallel.py::ParallelService::test_the_same_session_lands_in_the_same_slot` -
//!   phase 2 (Basalt adapter): needs the engine's conversation cache - the
//!   `--reuse`/`--slotcache` slots and `ProcessEngine.slot_owner` - which lands
//!   a session's next turn in the slot that holds its K/V.
//! - `tests/test_parallel.py::ParallelService::test_overlapping_requests_of_one_session_spread_over_slots` -
//!   phase 2 (Basalt adapter): needs the engine's slot admission (the `BGEN`
//!   and `SGEN` slot choice over `--max-running 3`) putting two conversations
//!   of one session into two slots at once.
//! - `tests/test_parallel.py::ParallelService::test_two_agents_of_one_session_keep_their_own_slots` -
//!   phase 2 (Basalt adapter): needs `ProcessEngine.slot_owner` per
//!   conversation with the `PMATCH` continuation report, so each subagent
//!   continues its own slot's K/V instead of swapping.
//! - `tests/test_parallel.py::ParallelService::test_two_agents_of_one_session_keep_their_slots_with_sequential_turns` -
//!   phase 2 (Basalt adapter): needs the engine's `--share-head` rule: a slot
//!   whose idle conversation shares only the template head with a prompt is not
//!   that prompt's conversation.
//! - `tests/test_parallel.py::ParallelService::test_x_session_conversations_1_pins_session_to_one_slot` -
//!   phase 2 (Basalt adapter): needs the engine's `x-session-conversations: 1`
//!   pinning, which serialises a whole session on one of its slots.
//! - `tests/test_router_fuzz.py::RouterFuzz::test_fuzz` - the seeded random
//!   driver is ported by `tests/fuzz.rs` (oracles a-b and d-g over the
//!   `Core`); what stays unported is the Python's worker-thread interleavings,
//!   which wait for the loom/shuttle wiring of §7.11: closing task C4, or
//!   early phase 2.
//! - `tests/test_router_fuzz.py::RouterFuzz::test_sticky_choice` - the replay
//!   of the finding is oracle (f) of `tests/fuzz.rs` (R1.9: a pick never
//!   stands on a held card); what stays unported is its replay over engine
//!   processes with random timings - the same wiring: closing task C4, or
//!   early phase 2.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::time::Duration;

use flowtilla_hw::hardware::{CardReading, Snapshot};
use flowtilla_router::core::state::Config;
use flowtilla_router::core::types::{
    Card, Effect, Event, Generation, ModelId, OpKind, OpResult, ReplicaId, ReplicaState, TurnId, TurnState,
};
use flowtilla_router::driver::Driver;
use flowtilla_router::sleep::{self, IdleBounds};

mod common;

use common::{
    cold_model, end_turn, exited_before_ready, failed_turns, granted, primary, resident_with_pid, started_op_of,
    unload_of, unload_result,
};

/// The router's own defaults: co-resident off (T3), the Python's plain server.
fn driver() -> Driver {
    Driver::new(Config::default())
}

/// A driver's idle check pass, with the invariants run after it as every driver
/// event runs them (`docs/design.md` §4.7).
fn check(driver: &mut Driver, bounds: &IdleBounds) -> Vec<Effect> {
    let now = driver.now();
    let effects = sleep::idle_check(driver.core_mut(), bounds, now);
    driver.assert_invariants();
    effects
}

/// A model loaded, one request served and released, so the idle bound has a
/// `last_request_at` to measure from (rule T7).
fn loaded_and_used(driver: &mut Driver, name: &str) -> ModelId {
    let model = resident_with_pid(driver, name, 4242).0;
    let turn = driver.join(model);
    end_turn(driver, turn);
    model
}

/// A machine reading of one card, `None` where NVML cannot read it.
fn sample(driver: &mut Driver, card: Card, free_mib: Option<u64>) {
    let snapshot = Snapshot {
        taken_at: driver.now(),
        cards: vec![CardReading {
            nvml_index: card,
            cuda_index: Some(card),
            total_mib: Some(40 * 1024),
            free_mib,
            processes: Some(Vec::new()),
        }],
        available_ram_mib: Some(64 * 1024),
    };
    driver.step(Event::Hw(snapshot));
}

/// The state of a replica now.
fn state_of(driver: &Driver, replica: ReplicaId) -> ReplicaState {
    driver.core().replicas.get(&replica).expect("the engine").state.clone()
}

/// The generation the load standing on `replica` runs under: what an
/// `Event::Spawned` has to name for the actor's report to book (rule M5).
fn loading_generation(driver: &Driver, replica: ReplicaId) -> Generation {
    match state_of(driver, replica) {
        ReplicaState::Loading { generation, .. } => generation,
        state @ (ReplicaState::Cold
        | ReplicaState::Resident { .. }
        | ReplicaState::Parked { .. }
        | ReplicaState::Asleep { .. }
        | ReplicaState::Waking { .. }
        | ReplicaState::Parking { .. }
        | ReplicaState::Sleeping { .. }
        | ReplicaState::Unloading { .. }
        | ReplicaState::Exiting { .. }
        | ReplicaState::Killing { .. }
        | ReplicaState::Stuck { .. }) => panic!("the engine does not load: {state:?}"),
    }
}

/// The generation a running turn stands on, the test's "which engine serves it".
fn running_on(driver: &Driver, turn: TurnId) -> Generation {
    match driver.core().turns.get(&turn).map(|entry| &entry.state) {
        Some(TurnState::Running { generation, .. }) => *generation,
        other => panic!("turn {turn:?} does not run: {other:?}"),
    }
}

/// The turn's state as a short word, for the failure messages.
fn state_word(entry: Option<&TurnState>) -> &'static str {
    match entry {
        Some(TurnState::Queued { .. }) => "queued",
        Some(TurnState::Running { .. }) => "running",
        Some(TurnState::Failed) => "failed",
        Some(TurnState::Left) => "left",
        None => "gone",
    }
}

// ------------------------------------------------ a restart the waiters ride ----

/// Python: tests/test_restart_waiters.py::RestartWaiters::test_waiters_go_on_with_the_new_engine_2_slots
/// adapted: the Python's three requests wait on the engine's control lines, the
/// process is killed and `restart()` brings a new one; at Core level the waits
/// are queued turns and the new engine is the retried `Load` on a new
/// generation: every request that waited for the dead start is served by the
/// engine that replaced it, and nothing is left standing on the old process.
#[test]
fn waiters_go_on_with_the_new_engine() {
    let mut driver = driver();
    let a = cold_model(&mut driver, "A");
    let replica = primary(&driver, a);

    // The first request opens the start; two more arrive while it runs.
    let mark = driver.mark();
    let first = driver.join(a);
    let start = started_op_of(driver.effects_since(mark), OpKind::Load).expect("the request opens a start");
    let second = driver.join(a);
    let third = driver.join(a);
    let first_gen = loading_generation(&driver, replica);
    driver.step(Event::Spawned {
        replica,
        generation: first_gen,
        pids: vec![7001],
    });
    assert!(
        matches!(
            state_of(&driver, replica),
            ReplicaState::Loading { op: at, pid: Some(7001), .. } if at == start
        ),
        "the engine stands on the first start's process"
    );

    // The engine dies before its READY line: the try is taken again on a new
    // process, and no waiter is answered by the death alone.
    let died = driver.complete_op(start, Err(exited_before_ready()));
    assert!(failed_turns(&died).is_empty(), "the death alone fails nobody: {died:?}");
    let retry = started_op_of(&died, OpKind::Load).expect("the next try starts a new engine");
    let fresh = loading_generation(&driver, replica);
    driver.step(Event::Spawned {
        replica,
        generation: fresh,
        pids: vec![7002],
    });

    // The new engine is up: every request that waited for the dead one goes on
    // with it.
    let served = driver.complete_op(retry, Ok(OpResult::Loaded { measured_mib: None }));
    let granted = granted(&served);
    assert!(
        granted.contains(&first),
        "the waiter of the dead start runs: {granted:?}"
    );
    for turn in [first, second, third] {
        assert!(
            matches!(
                driver.core().turns.get(&turn).map(|entry| &entry.state),
                Some(TurnState::Running { .. })
            ),
            "turn {turn:?} is {} instead of running",
            state_word(driver.core().turns.get(&turn).map(|entry| &entry.state))
        );
    }
    assert_eq!(running_on(&driver, first), fresh, "they run on the new engine");
    assert!(matches!(state_of(&driver, replica), ReplicaState::Resident { .. }));
    assert!(
        driver.core().pids.values().flatten().all(|pid| *pid != 7001),
        "nothing is kept on the process that died"
    );
    driver.assert_invariants();
}

// -------------------------------------------- the engine end beside waiters ----

/// Python: tests/test_restart_waiters.py::RestartWaiters::test_killed_while_reading_with_others_arriving
/// adapted: the Python kills the engine during a long read while two more
/// requests arrive; the router's half of that end is that the `KillRequested`
/// answers with exactly one `Kill` - no reply of its own - and leaves the
/// running turn and the ones that arrived behind it standing where they were.
/// The 503s they get are the actor's `ProcessExited` pass (task 12b), never the
/// core's own word.
#[test]
fn a_kill_requested_while_requests_arrive_answers_only_with_a_kill() {
    let mut driver = driver();
    let (a, replica) = resident_with_pid(&mut driver, "A", 7777);
    let running = driver.join(a);
    let second = driver.join(a);
    let third = driver.join(a);
    // Which of the three runs and which waits is T3's; what the kill may not do
    // is move any of them, so the test reads the states it has and asks for the
    // same ones back.
    let before_engine = state_of(&driver, replica);
    let before: Vec<&'static str> = [running, second, third]
        .iter()
        .map(|turn| state_word(driver.core().turns.get(turn).map(|entry| &entry.state)))
        .collect();

    let effects = driver.step(Event::KillRequested { pid: 7777 });
    let killed = common::killed(&effects);
    assert_eq!(killed, vec![7777], "one kill, for the engine that died");
    assert!(
        effects.iter().all(|effect| !matches!(effect, Effect::Reply(_))),
        "the core answered one of the waiters itself: {effects:?}"
    );
    let after: Vec<&'static str> = [running, second, third]
        .iter()
        .map(|turn| state_word(driver.core().turns.get(turn).map(|entry| &entry.state)))
        .collect();
    assert_eq!(after, before, "the kill moved a request of its own");
    assert_eq!(
        state_of(&driver, replica),
        before_engine,
        "the kill moved the engine's book"
    );
    driver.assert_invariants();
}

// ------------------------------------------- the unload refused while busy ----

/// Python: tests/test_server.py::SharingTheGpu::test_unload_refused_while_a_request_runs
/// adapted: the Python holds the model's fifo and asks for the unload, getting
/// `"busy"` with the engine still alive; at Core level the fifo is the running
/// turn, the refusal is F10's `OpResult::Busy` answering the `Event::Unload`,
/// and the same command once the request has ended ends the engine.
#[test]
fn an_unload_is_refused_while_a_request_runs() {
    let mut driver = driver();
    let (a, replica) = resident_with_pid(&mut driver, "A", 6161);
    let running = driver.join(a);

    let busy = driver.step(Event::Unload(unload_of(a)));
    assert_eq!(unload_result(&busy), Some(OpResult::Busy), "{busy:?}");
    assert!(
        started_op_of(&busy, OpKind::Unload).is_none(),
        "the refusal ended the engine anyway: {busy:?}"
    );
    assert!(
        matches!(state_of(&driver, replica), ReplicaState::Resident { .. }),
        "the refused unload moved the engine"
    );
    assert!(
        matches!(
            driver.core().turns.get(&running).map(|entry| &entry.state),
            Some(TurnState::Running { .. })
        ),
        "the request that refused it was disturbed"
    );

    // The request ends: the very same command is the engine's ending (F10).
    end_turn(&mut driver, running);
    let mark = driver.mark();
    let unloaded = driver.step(Event::Unload(unload_of(a)));
    assert_eq!(unload_result(&unloaded), Some(OpResult::Done), "{unloaded:?}");
    let end = started_op_of(driver.effects_since(mark), OpKind::Unload).expect("the engine is ended");
    driver.complete_op(end, Ok(OpResult::Done));
    assert!(!driver.core().residents.contains(&a), "the model is out");
    driver.assert_invariants();
}

// -------------------------------------------------------- the idle unload ----

/// Python: tests/test_server.py::SharingTheGpu::test_idle_unload
/// adapted: `--idle-unload` is the core's `Config::idle_unload`, read by the
/// idle check the server interface drives: a model that served inside the bound
/// is left alone (`svc.unload(idle_for=1)` is `"busy"`), once it is idle past
/// the bound its engine is ended, and the next request loads it again (the
/// Python's `self.assertEqual(self.chat()[0], 200)`).
#[test]
fn a_model_idle_past_the_unload_bound_is_unloaded_and_the_next_request_loads() {
    let mut driver = driver();
    let a = loaded_and_used(&mut driver, "A");
    let replica = primary(&driver, a);
    let bounds = IdleBounds::unload_after(Duration::from_secs(1));

    // A request just now: not idle yet, and nothing is ended.
    assert!(
        started_op_of(&check(&mut driver, &bounds), OpKind::Unload).is_none(),
        "the model that just served was unloaded"
    );

    // Idle past the bound: the check ends it, and the model leaves the residents.
    driver.advance(Duration::from_secs(2));
    let effects = check(&mut driver, &bounds);
    let end = started_op_of(&effects, OpKind::Unload).expect("the idle model is unloaded");
    driver.complete_op(end, Ok(OpResult::Done));
    assert!(!driver.core().residents.contains(&a), "the idle model is out");
    assert!(matches!(
        state_of(&driver, replica),
        ReplicaState::Cold | ReplicaState::Parked { .. }
    ));

    // The next request loads it again.
    let mark = driver.mark();
    let turn = driver.join(a);
    let load = started_op_of(driver.effects_since(mark), OpKind::Load).expect("the next request loads");
    let served = driver.complete_op(load, Ok(OpResult::Loaded { measured_mib: None }));
    assert!(granted(&served).contains(&turn), "the request is served: {served:?}");
    driver.assert_invariants();
}

/// Python: tests/test_server.py::SharingTheGpu::test_off_by_default
/// adapted: the Python reads the three defaults off its `Service`; the two the
/// core carries are `Config::idle_unload` (the Python's `0`: no check) and
/// `Config::min_free_vram_mib` (0: never refuse), and both answer for a model
/// that has served and then stood idle for an hour - it stays loaded, exactly
/// the `loaded: True` the `/health` half of the Python asserts. The third
/// default, `before_load`, is a command the adapter runs (phase 2).
#[test]
fn the_idle_and_vram_bounds_are_off_by_default() {
    let config = Config::default();
    assert_eq!(config.idle_unload, None, "--idle-unload off is the Python's 0");
    assert_eq!(config.min_free_vram_mib, 0, "--min-free-vram-mib off is 0");

    let mut idle = driver();
    let a = loaded_and_used(&mut idle, "A");
    let replica = primary(&idle, a);

    // No bound stands: an hour idle unloads nothing, on the pass the server
    // interface drives and on the core's own deadline alike.
    idle.advance(Duration::from_secs(3600));
    assert!(
        started_op_of(&check(&mut idle, &IdleBounds::off()), OpKind::Unload).is_none(),
        "an idle check ran with no bound"
    );
    assert!(idle.core().residents.contains(&a), "the model stayed loaded");
    assert!(matches!(state_of(&idle, replica), ReplicaState::Resident { .. }));

    // The vram bound off: a card reporting nothing free is never a refusal.
    let mut free_of_bounds = driver();
    let b = cold_model(&mut free_of_bounds, "B");
    sample(&mut free_of_bounds, 0, Some(0));
    let mark = free_of_bounds.mark();
    let _turn = free_of_bounds.join(b);
    assert!(
        started_op_of(free_of_bounds.effects_since(mark), OpKind::Load).is_some(),
        "a load was refused with the min-free bound off"
    );
    assert!(free_of_bounds.core().vram_wait.is_empty(), "and no vram wait stood");
    free_of_bounds.assert_invariants();
    idle.assert_invariants();
}
