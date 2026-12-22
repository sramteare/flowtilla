//! The load path at Core level (task 12d): the router's decisions around an
//! engine start - the restart tries and their bound, the wait for free VRAM, the
//! boot error replayed to the waiters, the reserve re-applied after a restart,
//! and a fatal/silent engine ending through `KillRequested` -> `Kill` (only the
//! actor kills).
//!
//! ## What is ported here, and what is not
//!
//! Only the `KillRequested` -> `Kill` half of `crate::load_path` is a router
//! decision the current Core vocabulary can carry: `load_path::on_kill_requested`
//! is the one entry point `crate::core::dispatch` routes to task 12d, and its
//! whole job is to answer the actor's request to end a process with an
//! [`Effect::Kill`] and nothing else (`docs/design.md` §4.1: "only the actor
//! kills"). That behaviour is ported and tested below.
//!
//! The other five behaviours the brief lists are **not implementable inside the
//! files this task owns** and are reported as blocked, each needing a Core field,
//! `Event`, `Effect` or bound that does not exist yet (`bounds.rs`,
//! `core::state`, `core::types`, and the swap/fail code of `schedule` - a
//! read-only neighbour being edited):
//!
//! * **restart tries, bounded** - the Core has no automatic restart at all: a
//!   restart is a fresh `Load` the next request's swap starts. A bounded
//!   `restart(tries=..)` needs a per-replica attempt counter (a `Core` field), a
//!   `RESTART_RETRY_S`/tries bound (a bound) and the restart loop in
//!   `schedule::swap`/`schedule::fail`.
//! * **the wait for a minimum of free VRAM, bounded** - needs `min_free_vram_mib`
//!   on `Config` (a `Core` field) and a wait bound; the load path does no min-free
//!   check today (it reads free VRAM for placement only, rule R1.3).
//! * **the boot error replayed to every waiter** - that is `fail_batch`/F1 on a
//!   failed load (`schedule::fail`, task 5e), reached from `schedule::on_op_done`
//!   through `schedule::swap` - none of it `load_path`'s - and needs the boot
//!   error kept to replay (a `Core` field).
//! * **the reserve re-applied after a restart** - needs a per-replica reserve MiB
//!   (a `Core` field) and the restart hook that re-applies it.
//! * **a fatal line / silence / drain timeout leading to `KillRequested`** - the
//!   *detection* is engine-internal (the `Backend`, phase 2): a fatal C++ line, a
//!   silence past `engine_silence_s`, an un-acked `STOP` drain. The Core only ever
//!   sees the actor's `KillRequested`, which IS ported below; the drain-timeout
//!   that would raise it is supervision (task 12b).
//!
//! The engine halves of the two Python files (process I/O, the `READY` line, the
//! fatal `ERR` signatures and their `verify`/`#267`/`earlier window` wording, the
//! `before_load` hook, the vision sidecar, the `max_context`/`known_ctx` context,
//! `finish: error` history and all HTTP) are the `Backend`'s and phase 2.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::time::Instant;

use flowtilla_router::core::state::Config;
use flowtilla_router::core::types::{Effect, Event, Load, ModelId, ReplicaId, ReplicaState, Reply, TurnId, TurnState};
use flowtilla_router::driver::Driver;

mod common;

use common::{cold_replica, registered_model};

/// A fresh driver over the router's own defaults (co-resident off, T3).
fn driver() -> Driver {
    Driver::new(Config::default())
}

/// A registered model with one cold engine, nothing loaded (T12, P1).
fn cold(driver: &mut Driver, name: &str) -> ModelId {
    let model = driver.core_mut().next_model();
    let replica = cold_replica(driver.core_mut(), model, None);
    registered_model(driver.core_mut(), name, model, vec![replica], Vec::new())
}

/// A model whose engine is `Resident` on a named process, `current` and resident
/// (T12): what a finished load leaves behind (task 5b's), so a request joins
/// straight onto it and a `KillRequested` names its pid.
fn resident_with_pid(driver: &mut Driver, name: &str, pid: u32) -> (ModelId, ReplicaId) {
    common::resident_with_pid(driver, name, pid)
}

/// The primary engine of `model` (P1), its first replica.
fn engine(driver: &Driver, model: ModelId) -> ReplicaId {
    driver
        .core()
        .models
        .get(&model)
        .and_then(|entry| entry.replicas.first().copied())
        .expect("the model has an engine")
}

/// The pids the core asked the actor to end, in order (design.md §4.1: "only the
/// actor kills" - the core emits `Kill`, the actor performs it).
fn kills(effects: &[Effect]) -> Vec<u32> {
    common::killed(effects)
}

/// The replies the core emitted, in order (T10): a `KillRequested` must answer
/// with a `Kill`, never with a turn's refusal of its own.
fn replies(effects: &[Effect]) -> Vec<Reply> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::Reply(reply) => Some(reply.clone()),
            Effect::Kill { .. }
            | Effect::StartOp { .. }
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

/// The state of a replica now, for "the core changed no book of its own".
fn state_of(driver: &Driver, replica: ReplicaId) -> ReplicaState {
    driver.core().replicas.get(&replica).expect("the engine").state.clone()
}

// The kill group is the only 12d behaviour the current vocabulary can carry, so
// every test below is the router's half of an engine-death end: the Backend
// detects the fatal/silent engine and raises `KillRequested`; the router answers
// it with a `Kill` and touches nothing else. The exact Python names below are the
// ones the acceptance list names whose engine death the router ends this way;
// each is adapted (one line) because the detection is the Backend's, phase 2.

/// Python: tests/test_fatal_recovery.py::FatalRecovery::test_fatal_error_is_not_a_success_and_next_request_reloads
///
/// adapted: the fatal `ERR` line that invalidates the engine is the `Backend`'s
/// (phase 2); what the router owes the end of the process is the answer to
/// `KillRequested` - a single `Effect::Kill` for that pid - which the actor
/// performs. A `KillRequested` with a live engine on that pid ends it, and only
/// the actor kills: the core records nothing itself.
#[test]
fn a_kill_requested_ends_the_process() {
    let mut driver = driver();
    let (_model, _replica) = resident_with_pid(&mut driver, "A", 5555);

    let effects = driver.step(Event::KillRequested { pid: 5555 });
    assert_eq!(kills(&effects), vec![5555], "{effects:?}");
    driver.assert_invariants();
}

/// Python: tests/test_restart_waiters.py::RestartWaiters::test_killed_while_reading_alone
///
/// adapted: the Python kills the engine during a long read and every request
/// ends with a 503; the router's half of that end is answering `KillRequested`
/// with exactly one `Kill` and no reply of its own (the waiter is answered by the
/// actor's `ProcessExited`, task 12b, not here). The core neither kills nor fails
/// the turn itself.
#[test]
fn a_kill_requested_answers_only_with_a_kill() {
    let mut driver = driver();
    let (model, _replica) = resident_with_pid(&mut driver, "A", 7777);
    let _running: TurnId = driver.join(model);

    let effects = driver.step(Event::KillRequested { pid: 7777 });
    assert_eq!(kills(&effects), vec![7777], "{effects:?}");
    assert!(
        replies(&effects).is_empty(),
        "the core answered a turn itself: {effects:?}"
    );
    driver.assert_invariants();
}

/// Python: tests/test_fatal_recovery.py::FatalRecovery::test_generate_batched_refuses_a_dead_engine
///
/// adapted: the Python refuses on a closed engine; at Core level the request to
/// end a process the core can no longer attach to a replica still answers the
/// actor with a `Kill` for that pid (the actor ends a dead pid at worst a no-op),
/// so a `KillRequested` is never swallowed by the router.
#[test]
fn a_kill_requested_for_an_untracked_pid_still_answers_kill() {
    let mut driver = driver();
    let _model = cold(&mut driver, "A");

    let effects = driver.step(Event::KillRequested { pid: 4242 });
    assert_eq!(kills(&effects), vec![4242], "{effects:?}");
    driver.assert_invariants();
}

/// Python: tests/test_server.py::RestartWindow::test_not_alive_until_ready
///
/// adapted: while the engine restarts the core must not itself mark it gone -
/// "only the actor kills" means `KillRequested` moves no book: the replica stays
/// `Resident` (its `pid` and generation unchanged) and `current` still names it,
/// until the actor's `ProcessExited` lands. A core that killed in place here would
/// be the bug.
#[test]
fn a_kill_requested_changes_no_book() {
    let mut driver = driver();
    let (_model, replica) = resident_with_pid(&mut driver, "A", 6060);
    let before = state_of(&driver, replica);
    let current = driver.core().current;
    let residents = driver.core().residents.clone();

    let effects = driver.step(Event::KillRequested { pid: 6060 });

    assert_eq!(kills(&effects), vec![6060]);
    assert_eq!(state_of(&driver, replica), before, "the core ended the engine itself");
    assert_eq!(driver.core().current, current);
    assert_eq!(driver.core().residents, residents, "the core moved residents");
    driver.assert_invariants();
}

/// Python: tests/test_fatal_recovery.py::FatalRecovery::test_closed_serial_engine_rejects_without_accessing_closed_pipe
///
/// adapted: the same end is idempotent at Core level - a second `KillRequested`
/// for a pid already answered is asked to be ended again (the actor tolerates it);
/// the core does not remember a per-pid kill (there is no such field), so it keeps
/// answering the actor's word faithfully, and never fails the running turn on its
/// own.
#[test]
fn a_repeated_kill_requested_still_only_asks_to_kill() {
    let mut driver = driver();
    let (model, replica) = resident_with_pid(&mut driver, "A", 3131);
    let running = driver.join(model);

    let first = driver.step(Event::KillRequested { pid: 3131 });
    let second = driver.step(Event::KillRequested { pid: 3131 });

    assert_eq!(kills(&first), vec![3131]);
    assert_eq!(kills(&second), vec![3131]);
    assert!(
        replies(&first).is_empty() && replies(&second).is_empty(),
        "the core failed the turn"
    );
    // The turn is still running and its engine still `Resident`: the core did not
    // end either itself (the waiter is answered by the actor's exit, task 12b).
    assert!(matches!(
        driver.core().turns.get(&running).map(|turn| &turn.state),
        Some(TurnState::Running { .. })
    ));
    assert!(matches!(state_of(&driver, replica), ReplicaState::Resident { .. }));
    driver.assert_invariants();
}

/// The `now` the kill decision never reads: a `KillRequested` answers the same
/// whatever the clock says (design.md §4.1: the core owns no clock, `now` only
/// bounds deadlines, and a kill sets none).
#[test]
fn a_kill_requested_sets_no_deadline() {
    let mut driver = driver();
    let (_model, _replica) = resident_with_pid(&mut driver, "A", 8080);
    let _unused: Instant = driver.now();

    let effects = driver.step(Event::KillRequested { pid: 8080 });
    assert_eq!(kills(&effects), vec![8080]);
    assert_eq!(
        driver.core().next_deadline,
        None,
        "a kill armed a deadline it does not own"
    );
    driver.assert_invariants();
}

// --------------------------------------------------------------------------------
// Task 5e lands the four load-path items task 12d could not do, with the Core
// fields and bounds they need (`core::state`, `core::types`, `bounds`): the
// restart tries of a start that exited before its READY line, the bounded wait for
// `min_free_vram_mib`, the boot error kept and replayed to the requests that
// waited for that start, and the per-replica VRAM reserve re-applied after a
// restart. The Python names below are the ones the acceptance list names.
// --------------------------------------------------------------------------------

use std::time::Duration;

use flowtilla_hw::hardware::{CardReading, Snapshot};
use flowtilla_router::core::types::{Card, OpKind, OpResult, Outcome};

/// The total MiB a fake reading carries (R1.3 reads the free of it).
const TOTAL_MIB: u64 = 40 * 1024;

/// A machine reading: one card at `free`, `None` where NVML cannot read it.
fn sample(driver: &mut Driver, cards: &[(Card, Option<u64>)]) {
    let snapshot = Snapshot {
        taken_at: driver.now(),
        cards: cards
            .iter()
            .map(|(card, mib)| CardReading {
                nvml_index: *card,
                cuda_index: Some(*card),
                total_mib: Some(TOTAL_MIB),
                free_mib: *mib,
                processes: Some(Vec::new()),
            })
            .collect(),
        available_ram_mib: Some(64 * 1024),
    };
    driver.step(Event::Hw(snapshot));
}

/// A driver with `--min-free-vram-mib` at `mib` (R1.3's sibling).
fn driver_with_min_free_vram(mib: u64) -> Driver {
    Driver::new(Config {
        min_free_vram_mib: mib,
        ..Config::default()
    })
}

/// A model with one engine pinned to `cards` and no placements (P1, S6).
fn pinned(driver: &mut Driver, name: &str, cards: Card) -> ModelId {
    let model = driver.core_mut().next_model();
    let replica = cold_replica(
        driver.core_mut(),
        model,
        Some(std::collections::BTreeSet::from([cards])),
    );
    registered_model(driver.core_mut(), name, model, vec![replica], Vec::new())
}

/// The ids of the `Load` ops the core started in `effects`, in order
/// (design.md §4.1): the load path's own events, which is all these tests read.
fn loads(effects: &[Effect]) -> Vec<flowtilla_router::core::types::OpId> {
    let mut found = Vec::new();
    for effect in effects {
        if let Effect::StartOp {
            op, kind: OpKind::Load, ..
        } = effect
        {
            found.push(*op);
        }
    }
    found
}

/// The last `Load` op the core started in `effects`, or `None`.
fn last_load(effects: &[Effect]) -> Option<flowtilla_router::core::types::OpId> {
    loads(effects).pop()
}

/// The turns a step failed, as (turn, error), in order (T10, F4).
fn fails(effects: &[Effect]) -> Vec<(TurnId, Outcome)> {
    common::failed_turns(effects)
}

/// A start that exited before its READY line, which the actor reports as
/// [`Outcome::EngineDied`] (`crate::actor::backend`).
fn exited_before_ready() -> Outcome {
    common::exited_before_ready()
}

/// Bring `model` up to a `Loading` engine on a process, so a start that exits has
/// a process to retry on (rule R1.2: the tree is kept while it is alive).
///
/// The spawn is reported under the generation the load opened under - the
/// generation the actor's `StartOp` runs the start with (`actor::core_task`'s
/// `spawn_op` reads it off the replica's state) - so `registry::on_spawned`
/// matches the running `Loading` and books the pid into its state (rule R1.2's
/// `Loading.pid`), the evidence `swap::restart_load` retries on. A report of
/// another generation is a stale spawn (M5) and books no pid on the load that is
/// running.
fn starting(driver: &mut Driver, model: ModelId, pid: u32) -> flowtilla_router::core::types::OpId {
    let replica = engine(driver, model);
    let mark = driver.mark();
    let _turn = driver.join(model);
    let op = last_load(driver.effects_since(mark)).expect("the swap opened a load");
    let generation = loading_generation(driver, replica);
    driver.step(Event::Spawned {
        replica,
        generation,
        pids: vec![pid],
    });
    op
}

/// The generation the replica's running `Loading` carries, or a panic naming the
/// state found: every start fixture below reports its spawn under it.
fn loading_generation(driver: &Driver, replica: ReplicaId) -> flowtilla_router::core::types::Generation {
    let state = state_of(driver, replica);
    let ReplicaState::Loading { generation, .. } = state else {
        panic!("the engine is {state:?}, not loading");
    };
    generation
}

/// Python: tests/test_server.py::SharingTheGpu::test_min_free_vram_refuses_to_load
#[test]
fn min_free_vram_refuses_to_load() {
    let mut driver = driver_with_min_free_vram(8000);
    let a = pinned(&mut driver, "A", 0);
    let replica = engine(&driver, a);
    sample(&mut driver, &[(0, Some(2000))]);

    // The load waits instead of starting: no engine is started and the wait is
    // bounded (`serve/service.py` L487-490).
    let mark = driver.mark();
    let turn = driver.join(a);
    assert!(
        loads(driver.effects_since(mark)).is_empty(),
        "the engine is not started while the VRAM is short"
    );
    assert!(driver.core().vram_wait.contains_key(&replica), "the wait is bounded");

    // Once the bound has run out the load is refused with the Python's text.
    driver.advance(Duration::from_secs(16));
    let refused = fails(driver.effects());
    assert!(
        refused.iter().any(|(at, error)| *at == turn
            && error.to_string().contains(
                "the GPU is in use by another program: 2000 MiB of VRAM free, the model needs 8000 (min_free_vram_mib)"
            )),
        "{refused:?}"
    );
    assert!(
        !matches!(
            driver.core().replicas.get(&replica).map(|entry| &entry.state),
            Some(ReplicaState::Loading { .. })
        ),
        "the engine was never started"
    );

    // And the next try works once the memory is free.
    sample(&mut driver, &[(0, Some(9000))]);
    let mark = driver.mark();
    let again = driver.join(a);
    let op = last_load(driver.effects_since(mark)).expect("the load starts");
    let served = driver.complete_op(op, Ok(OpResult::Loaded { measured_mib: None }));
    assert!(
        served.iter().any(|effect| matches!(
            effect,
            Effect::Reply(Reply::Granted { turn: at, .. }) if *at == again
        )),
        "{served:?}"
    );
    driver.assert_invariants();
}

/// Python: tests/test_server.py::SharingTheGpu::test_min_free_vram_unreadable_loads
#[test]
fn min_free_vram_unreadable_loads() {
    let mut driver = driver_with_min_free_vram(8000);
    let a = pinned(&mut driver, "A", 0);
    // No NVML: never refuse (`serve/service.py` L486, L491).
    sample(&mut driver, &[(0, None)]);

    let mark = driver.mark();
    let _turn = driver.join(a);
    assert!(
        !loads(driver.effects_since(mark)).is_empty(),
        "an unreadable card is never a refusal"
    );
    assert!(driver.core().vram_wait.is_empty());
    driver.assert_invariants();
}

/// Python: tests/test_server.py::SharingTheGpu::test_min_free_vram_refuses_to_load
///
/// adapted: this is that test's wait half - its `assertGreater(time.time() - t0, 10)`
/// ("waited for memory being given back first") and its final load once the free
/// figure comes back; the refusal half is `min_free_vram_refuses_to_load` above.
/// At Core level the wait is the bounded poll, and this pins that the load
/// starts on the reading that comes up inside the bound instead of being refused.
#[test]
fn min_free_vram_waits_for_memory_being_given_back() {
    let mut driver = driver_with_min_free_vram(8000);
    let a = pinned(&mut driver, "A", 0);
    let replica = engine(&driver, a);
    sample(&mut driver, &[(0, Some(2000))]);
    let _turn = driver.join(a);
    assert!(driver.core().vram_wait.contains_key(&replica));

    // The memory comes back inside the bound: the held `StartOp` goes out.
    driver.advance(Duration::from_millis(600));
    sample(&mut driver, &[(0, Some(9000))]);
    driver.advance(Duration::from_secs(1));
    assert!(
        !driver.core().vram_wait.contains_key(&replica),
        "the wait ended on the reading that came up"
    );
    assert!(!loads(driver.effects()).is_empty(), "and the load started");
    driver.assert_invariants();
}

/// The review's MEDIUM 4 (logs/review.md): F9's `/v1/load` of the **current**
/// model passes the same `min_free_vram_mib` gate as every other weights start.
/// Python's `Service._ensure_loaded` applies the bounded min-free-VRAM wait to
/// every start (`serve/service.py` L485-496), and the Core's one gate for it is
/// `schedule::vram::gate` - which the swap's step 7 runs and the F9 hook did not,
/// so the start went out at once with no wait and no `GpuBusy` refusal.
#[test]
fn the_f9_load_of_the_current_model_waits_for_the_free_vram() {
    let mut driver = driver_with_min_free_vram(8000);
    let a = pinned(&mut driver, "A", 0);
    let replica = engine(&driver, a);
    sample(&mut driver, &[(0, Some(2000))]);
    // A is current and its engine died without the router seeing it: the replica is
    // `Cold` and the model stays resident and current, which is the state F7's
    // restart reads and `load_engine`'s `open` arm takes.
    driver.core_mut().residents.push(a);
    driver.core_mut().current = Some(a);

    let mark = driver.mark();
    let turn = driver.core_mut().next_turn();
    driver.step(Event::Load(Load { turn, model: a }));
    assert!(
        loads(driver.effects_since(mark)).is_empty(),
        "the engine is not started while the VRAM is short (serve/service.py L485-496)"
    );
    assert!(
        driver.core().vram_wait.contains_key(&replica),
        "the F9 start waits like every other one"
    );

    // The memory comes back inside the bound: the held `StartOp` goes out.
    driver.advance(Duration::from_millis(600));
    sample(&mut driver, &[(0, Some(9000))]);
    driver.advance(Duration::from_secs(1));
    assert!(
        !driver.core().vram_wait.contains_key(&replica),
        "the wait ended on the reading that came up"
    );
    assert!(!loads(driver.effects_since(mark)).is_empty(), "and the load started");
    driver.assert_invariants();
}

/// Python: tests/test_server.py::RestartWindow::test_restart_retries_a_start_that_fails
#[test]
fn restart_retries_a_start_that_fails() {
    let mut driver = driver();
    let a = cold(&mut driver, "A");
    let replica = engine(&driver, a);
    let op = starting(&mut driver, a, 77);

    // A start that exited before READY is retried (`RESTART_TRIES`, inside
    // `RESTART_WINDOW_S`).
    let retry = driver.complete_op(op, Err(exited_before_ready()));
    assert!(!loads(&retry).is_empty(), "the try is taken again: {retry:?}");
    assert_eq!(driver.core().restarts.get(&replica).map(|r| r.tries), Some(1));
    assert!(
        logged(&retry, "did not start")
            .iter()
            .any(|line| line.contains("try 1 of")),
        "{retry:?}"
    );

    // Once the tries are used up the failure is F1's and the batch goes with it.
    let second = last_load(&retry).expect("the retry opened");
    let failed = driver.complete_op(second, Err(exited_before_ready()));
    assert!(loads(&failed).is_empty(), "no try is left: {failed:?}");
    assert_eq!(
        fails(&failed).len(),
        1,
        "the request that waited for that start is answered: {failed:?}"
    );
    driver.assert_invariants();
}

/// B6 (start-up race): a start that spawned a child and then exited before its
/// READY line is retried even when the actor's `ProcessExited` report lands
/// BEFORE the op's failure. The exit takes the pid tree out of `Core::pids`
/// first (`registry::on_process_exited`, rule R1.2), so a retry gate that reads
/// the tree reads "no process ever existed" and drops the try - the start-up
/// race that killed the server. The durable evidence the engine had a process to
/// retry on is the pid the `Loading` state carries: `registry::on_spawned` books
/// it and `registry::on_process_exited` leaves it. Python:
/// `ProcessEngine.restart` retries while `self.proc is not None`
/// (`serve/engine/process.py` L723-725).
#[test]
fn a_start_that_exited_is_retried_when_the_exit_report_lands_first() {
    let mut driver = driver();
    let a = cold(&mut driver, "A");
    let replica = engine(&driver, a);
    let op = starting(&mut driver, a, 77);
    let first = loading_generation(&driver, replica);

    // The exit report first, the op's failure second - the order the start-up
    // reproduction saw.
    driver.step(Event::ProcessExited {
        pid: 77,
        generation: first,
    });
    let retry = driver.complete_op(op, Err(exited_before_ready()));
    let second = last_load(&retry).expect("the try is taken again: {retry:?}");
    assert_eq!(driver.core().restarts.get(&replica).map(|r| r.tries), Some(1));
    // The retry takes a FRESH generation: the backends never reuse one
    // (`claim_start`'s `last_generation.fetch_max` refuses a spent generation),
    // so reusing the failed start's would turn the retry into a second failure.
    assert_ne!(
        loading_generation(&driver, replica),
        first,
        "the retry reuses the spent generation"
    );

    // The second try ends well: the model is resident and `current`.
    let served = driver.complete_op(second, Ok(OpResult::Loaded { measured_mib: None }));
    assert!(
        driver.core().residents.contains(&a),
        "the model is resident: {served:?}"
    );
    assert_eq!(driver.core().current, Some(a));
    driver.assert_invariants();
}

/// B6 (start-up race): the other order - the op's failure lands before the exit
/// report. The retry is taken the same way (the `Loading` pid is the evidence in
/// either order, and the pid tree is still in `Core::pids` here), on a fresh
/// generation; the exit report that follows names the spent generation and the
/// replica the retry has already left, so it books nothing (M5).
#[test]
fn a_start_that_exited_is_retried_when_the_failure_lands_first() {
    let mut driver = driver();
    let a = cold(&mut driver, "A");
    let replica = engine(&driver, a);
    let op = starting(&mut driver, a, 77);
    let first = loading_generation(&driver, replica);

    // The op's failure first, the exit report second.
    let retry = driver.complete_op(op, Err(exited_before_ready()));
    let second = last_load(&retry).expect("the try is taken again: {retry:?}");
    assert_ne!(
        loading_generation(&driver, replica),
        first,
        "the retry reuses the spent generation"
    );
    driver.step(Event::ProcessExited {
        pid: 77,
        generation: first,
    });
    let served = driver.complete_op(second, Ok(OpResult::Loaded { measured_mib: None }));
    assert!(driver.core().residents.contains(&a), "{served:?}");
    assert_eq!(driver.core().current, Some(a));
    driver.assert_invariants();
}

/// B6 (start-up race): a launch refused before any spawn has no process to retry
/// on - the `Loading` state carries no pid (`registry::on_spawned` never ran) -
/// so the failure is F1's at once, as `ProcessEngine.restart` re-raises when
/// `self.proc is None` ("the program could not be started: a retry cannot help",
/// `serve/engine/process.py` L723-725).
#[test]
fn a_start_refused_before_any_spawn_is_not_retried() {
    let mut driver = driver();
    let a = cold(&mut driver, "A");
    let replica = engine(&driver, a);
    let mark = driver.mark();
    let _turn = driver.join(a);
    let op = last_load(driver.effects_since(mark)).expect("the swap opened a load");
    // No `Event::Spawned`: the launch was refused before it forked.
    let failed = driver.complete_op(op, Err(exited_before_ready()));
    assert!(loads(&failed).is_empty(), "nothing is retried: {failed:?}");
    assert_eq!(driver.core().restarts.get(&replica), None, "no try is counted");
    driver.assert_invariants();
}

/// Python: tests/test_restart_waiters.py::RestartWaiters::test_a_restart_that_fails_wakes_the_waiters
#[test]
fn a_restart_that_fails_wakes_the_waiters() {
    let mut driver = driver();
    let a = cold(&mut driver, "A");
    let replica = engine(&driver, a);
    let op = starting(&mut driver, a, 88);

    // Two requests wait for the engine's control lines; the restart fails and both
    // are woken with a 503 carrying the error.
    let waiting = driver.join(a);
    let first = driver.complete_op(op, Err(exited_before_ready()));
    let second_op = last_load(&first).expect("the retry opened");
    let failed = driver.complete_op(second_op, Err(exited_before_ready()));

    let woken = fails(&failed);
    assert_eq!(
        woken.iter().filter(|(turn, _)| *turn == waiting).count(),
        1,
        "the waiter is woken once: {woken:?}"
    );
    assert!(
        woken.iter().any(|(_, error)| error
            .to_string()
            .contains("A did not load: the engine exited before it was ready")),
        "{woken:?}"
    );
    assert!(
        driver.core().vram_wait.is_empty() && driver.core().swap.is_none(),
        "nothing is left waiting on an engine that is gone"
    );
    let _ = replica;
    driver.assert_invariants();
}

/// Bring `model` up to a `Loading` engine on a process through `/v1/load` (rule
/// F9): the command places the model and starts its engine - `ensure_loaded`, the
/// one start that keeps a `Service.boot_error` - and the op that start runs on is
/// returned. [`starting`] is the same start through the queue and the worker
/// (T13), which keeps no boot error (F8).
fn boot_starting(driver: &mut Driver, model: ModelId, pid: u32) -> flowtilla_router::core::types::OpId {
    let replica = engine(driver, model);
    let effects = driver.step(Event::Load(Load {
        turn: driver.core().next_turn(),
        model,
    }));
    let op = last_load(&effects).expect("the load command opened a load");
    let generation = loading_generation(driver, replica);
    driver.step(Event::Spawned {
        replica,
        generation,
        pids: vec![pid],
    });
    op
}

/// Python: tests/test_restart_waiters.py::RestartWaiters::test_waiters_get_a_clean_503_when_the_engine_stays_down_2_slots
///
/// adapted: the Python's 503 body carries no `list.remove` traceback; at Core level
/// the boot error is what is kept and replayed - `Service.boot_error`
/// (`serve/service.py` L108, L445-446) - and it names the model and the cause, and
/// is popped when a start of that model ends well.
///
/// M-C2 item 3d: `Service.boot_error` is `ensure_loaded`'s alone, so the start this
/// drives is the `/v1/load` one (F9) and not the worker's - a worker head, a
/// preload's included (F8), keeps no boot error, which
/// `tests/pools.rs::a_failed_preload_leaves_the_server_up` pins.
#[test]
fn the_boot_error_is_kept_and_replayed() {
    let mut driver = driver();
    let a = cold(&mut driver, "A");
    let op = boot_starting(&mut driver, a, 99);
    let first = driver.complete_op(op, Err(exited_before_ready()));
    let second = last_load(&first).expect("the retry opened");
    driver.complete_op(second, Err(exited_before_ready()));

    assert_eq!(
        driver.core().boot_error.get(&a).map(Outcome::to_string),
        Some("A did not load: the engine exited before it was ready".to_string()),
        "the start-up failure is kept for the requests that waited for it"
    );
    assert_eq!(
        driver.core().errors.get(&a).map(String::as_str),
        Some("the engine exited before it was ready"),
        "F3: the raw failure stands on the model"
    );

    // A start that ends well pops both.
    let mark = driver.mark();
    let turn = driver.join(a);
    let load = last_load(driver.effects_since(mark)).expect("the next try loads");
    driver.complete_op(load, Ok(OpResult::Loaded { measured_mib: None }));
    assert!(driver.core().boot_error.is_empty(), "the boot error is gone");
    assert!(driver.core().errors.is_empty(), "and so is the row's error");
    assert!(
        driver
            .core()
            .turns
            .get(&turn)
            .is_some_and(|entry| matches!(entry.state, TurnState::Running { .. })),
        "and the request is served"
    );
    driver.assert_invariants();
}

/// Python: adapted: rule S1's exception path's neighbour - `Service.ensure_loaded`
/// re-applies the last `POST /v1/vram` reserve after a restart
/// (`serve/service.py` L523-527, "reapply the last reserve"). The engine's own
/// `vram()` call is the actor's (`docs/design.md` §4.1: only the actor touches an
/// engine), so what the Core owes is the figure kept per replica and said to be
/// applied again on the retry.
#[test]
fn the_vram_reserve_is_re_applied_after_a_restart() {
    let mut driver = driver();
    let a = cold(&mut driver, "A");
    let replica = engine(&driver, a);
    driver.core_mut().vram_reserve.insert(replica, 4096);
    let op = starting(&mut driver, a, 121);

    let retry = driver.complete_op(op, Err(exited_before_ready()));
    assert!(
        logged(&retry, "VRAM reserve")
            .iter()
            .any(|line| line.contains("4096 MiB")),
        "the reserve is re-applied on the retry: {retry:?}"
    );
    assert_eq!(driver.core().vram_reserve.get(&replica), Some(&4096));
    driver.assert_invariants();
}

/// The log lines a step produced that carry `needle`.
fn logged(effects: &[Effect], needle: &str) -> Vec<String> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::Log { line } if line.contains(needle) => Some(line.clone()),
            Effect::Reply(_)
            | Effect::StartOp { .. }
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
