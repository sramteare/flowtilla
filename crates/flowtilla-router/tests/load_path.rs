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

use flowtilla_router::core::state::{Config, Replica};
use flowtilla_router::core::types::{Effect, Event, ModelId, Need, ReplicaId, ReplicaState, Reply, TurnId, TurnState};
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
    let model = cold(driver, name);
    let replica = engine(driver, model);
    let generation = driver.core_mut().next_generation();
    driver.core_mut().replicas.insert(
        replica,
        Replica {
            model,
            state: ReplicaState::Resident {
                placement: None,
                generation,
                pid: Some(pid),
                draining: None,
                drain_deadline: None,
            },
            ram_need: Need::Unmeasured,
            size_bytes: None,
            cards: None,
        },
    );
    driver.core_mut().residents.push(model);
    driver.core_mut().current = Some(model);
    (model, replica)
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
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::Kill { pid } => Some(*pid),
            Effect::Reply(_)
            | Effect::StartOp { .. }
            | Effect::PersistRamNeeds
            | Effect::ReadRam
            | Effect::Log { .. } => None,
        })
        .collect()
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
            | Effect::Log { .. } => None,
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
