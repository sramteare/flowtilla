//! The endings a death report has no answer for yet (the review of 41b2076,
//! `pr-review/a-router.md`): the three states that name a process - `Stuck`,
//! `Killing`, `Exiting` - and a resident whose engine dies under a running turn.
//!
//! All three are the same shape: `Event::ProcessExited` is reported **once**, by
//! the actor's `exited()` watcher, and `placements::on_process_exited` answers it
//! for exactly one state - `Resident` with nothing running. Every other state
//! that names the pid keeps the corpse forever, and because the pass reads the
//! replica's state to decide the head, a model whose engine is a corpse is a
//! model the worker can never load again: it wedges to `QUEUE_DEADLINE` instead.
//!
//! - A-H1: an overrunning ending is swept to `Stuck` and killed; the kill is
//!   answered, the corpse is observed gone - and the replica is still `Stuck`,
//!   so `start_swap` finds no state an op can open on and returns with no head.
//! - A-H2: a resident whose engine dies mid-request is left `Resident` because
//!   `RunningTurnNotResident` forbids moving it while the turn runs - and nothing
//!   re-checks it when the turn ends, so the next request is granted to the
//!   corpse and fails the same way forever.
//! - A-M2: an op overrun reported while the queue is empty is left for the
//!   deadline sweep, and the actor drops its past `next_deadline` because the
//!   queue is empty - so no `Tick` ever comes and nothing is ever swept.

#![allow(
    clippy::doc_markdown,
    clippy::duration_suboptimal_units,
    clippy::expect_used,
    clippy::missing_docs_in_private_items,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::fake_api::Gate;

use flowtilla_router::actor::{Hooks, KillHook, ReplicaBackend, Router};
use flowtilla_router::bounds::OP_DEADLINE;
use flowtilla_router::core::state::{Config, Core};
use flowtilla_router::core::types::{Event, ModelId, OpKind, OpResult, ReplicaId, ReplicaState, TurnState};
use flowtilla_router::driver::Driver;

mod common;

use common::*;

/// The 30-minute wedge the review shows: a turn or an op left to the deadline
/// sweep instead of its failure path answering now.
const WEDGE: Duration = Duration::from_secs(31 * 60);

/// A-H1: the engine an overrunning ending could not end is killed, the kill is
/// answered and the corpse is observed gone - the replica leaves `Stuck` for the
/// state every opening reads, and the model's next request restarts it instead of
/// wedging to the queue deadline (F7's dead-engine step, on the states that name
/// a process).
#[test]
fn a_stuck_replica_whose_process_exited_goes_cold_and_the_next_request_restarts_it() {
    let mut d = Driver::new(Config::default());
    let (a, ra) = resident_with_pid(&mut d, "a", 4243);
    let generation = resident_generation(d.core(), ra);

    // An idle unload the engine never answers: the bound runs out and the sweep
    // puts the replica in `Stuck` and asks for the kill (rule S1 step 5).
    let mark = d.mark();
    d.step(Event::Unload(unload_of(a)));
    assert!(
        started_op_of(d.effects_since(mark), OpKind::Unload).is_some(),
        "the ending is under way"
    );
    let swept = d.advance(WEDGE);
    assert!(killed(&swept).contains(&4243), "the sweep kills it: {swept:?}");
    assert!(
        matches!(d.core().replicas[&ra].state, ReplicaState::Stuck { pid, .. } if pid == 4243),
        "the engine that survived the bound is Stuck: {:?}",
        d.core().replicas[&ra].state
    );

    // The kill worked: the process is observed gone, once.
    let exited = d.step(Event::ProcessExited { pid: 4243, generation });
    assert!(exited.is_empty(), "the exit report books itself: {exited:?}");
    assert_eq!(
        d.core().replicas[&ra].state,
        ReplicaState::Cold,
        "a corpse is not an engine: the replica leaves the state that names it"
    );
    assert_eq!(d.core().residents, vec![a], "the model stays resident (F7)");
    assert_eq!(d.core().current, Some(a), "and current (F7)");
    d.assert_invariants();

    // So the next request restarts it rather than wedging to the queue deadline.
    let mark = d.mark();
    let t = d.join(a);
    let opening = d.effects_since(mark).to_vec();
    let op = started_op_of(&opening, OpKind::Load).expect("the dead corpse's model restarts");
    assert!(
        matches!(d.core().turns[&t].state, TurnState::Queued { .. }),
        "the turn waits for the restart"
    );

    let finished = d.complete_op(op, Ok(OpResult::Loaded { measured_mib: None }));
    assert_eq!(granted(&finished), vec![t], "the restart is served (T13 step 9)");
    assert!(
        matches!(d.core().replicas[&ra].state, ReplicaState::Resident { .. }),
        "the engine is up again"
    );
    d.assert_invariants();
}

/// A-H2: a resident whose engine dies while a request runs keeps the state a
/// running turn needs (`RunningTurnNotResident`) - and once that turn is over it
/// leaves `Resident`, so the next request restarts the engine instead of being
/// granted to the corpse and answered `EngineDied` forever.
///
/// Confirmed by this test and left ignored, not fixed: the move it asks for has
/// no hook inside the files this review may edit. `RunningTurnNotResident`
/// (`core/invariants.rs`) keeps the replica `Resident` while the turn runs, and
/// the only place that sees the last running turn leave is `schedule`'s leave
/// (`on_leave` / `on_request_ended`, `schedule.rs`), which is where the move to
/// `Cold` would have to be made; the two readers that would then have to stop
/// granting to a corpse are `grantable_replica` (`schedule/grant.rs`) and
/// `restartable_head` (`schedule.rs`), and both match any `Resident { .. }`. A
/// death marker on the replica - `Resident { pid: None, .. }`, which
/// `placements::load_engine` already reads as open - moves none of the three, so
/// it is no fix. Run with `--run-ignored ignored-only` once the hook lands.
#[ignore = "A-H2 owes its move to schedule.rs's turn-end and schedule/grant.rs's grant, outside the editable files"]
#[test]
fn an_engine_that_dies_under_a_running_turn_is_cold_once_the_turn_ends() {
    let mut d = Driver::new(Config::default());
    let (a, ra) = resident_with_pid(&mut d, "a", 4243);
    let generation = resident_generation(d.core(), ra);

    // The request is granted and running on the engine that is about to die.
    let running = d.join(a);
    assert!(
        matches!(d.core().turns[&running].state, TurnState::Running { .. }),
        "the resident engine serves it: {:?}",
        d.core().turns[&running].state
    );

    // The engine dies under it: the report is answered once, and the request is
    // answered `EngineDied` by its own stream (F7's step the invariant owns).
    let exited = d.step(Event::ProcessExited { pid: 4243, generation });
    assert!(exited.is_empty(), "the exit report books itself: {exited:?}");
    d.assert_invariants();

    // The request ends; nothing of the model runs any more.
    d.step(Event::RequestEnded {
        turn: running,
        replica: ra,
        generation,
    });
    d.assert_invariants();
    assert_eq!(
        d.core().replicas[&ra].state,
        ReplicaState::Cold,
        "the last running turn is over and the engine is a corpse: the replica leaves Resident"
    );

    // So the next request restarts it instead of being granted to the corpse.
    let mark = d.mark();
    let next = d.join(a);
    let opening = d.effects_since(mark).to_vec();
    let op = started_op_of(&opening, OpKind::Load).expect("the dead engine's model restarts");
    assert!(
        matches!(d.core().turns[&next].state, TurnState::Queued { .. }),
        "the turn waits for the restart"
    );

    let finished = d.complete_op(op, Ok(OpResult::Loaded { measured_mib: None }));
    assert_eq!(granted(&finished), vec![next], "the restart is served (T13 step 9)");
    assert!(
        matches!(d.core().replicas[&ra].state, ReplicaState::Resident { .. }),
        "the engine is up again"
    );
    d.assert_invariants();
}

// --------------------------------------------------------------------------------
// A-M2 is the actor's, not the core's: the sweep only rides a `Tick`, and the
// actor drops a past `next_deadline` while its queue is empty - so an op that
// overruns with nothing queued behind it is never swept and its process is never
// killed. `Driver::advance` always delivers the `Tick`, so only a real actor on
// a paused clock can show it.
// --------------------------------------------------------------------------------

/// The kill seam of the supervision rows: it only records what the core asked
/// the actor to end (design.md §4.1: "only the actor kills").
#[derive(Default)]
struct Killed {
    times: AtomicUsize,
    last_pid: AtomicUsize,
}

impl KillHook for Killed {
    fn kill(&self, pid: u32) {
        self.times.fetch_add(1, Ordering::SeqCst);
        self.last_pid.store(pid as usize, Ordering::SeqCst);
    }
}

/// A core whose one model is loaded and resident with a running engine (T12,
/// T13 step 9) and nothing queued behind it: the shape an idle unload runs in.
fn resident_model(core: &mut Core, name: &str, pid: u32) -> (ModelId, ReplicaId) {
    let model = core.next_model();
    let replica = cold_replica(core, model, None);
    registered_model(core, name, model, vec![replica], Vec::new());
    let generation = core.next_generation();
    core.replicas.get_mut(&replica).expect("the engine").state = ReplicaState::Resident {
        placement: None,
        generation,
        pid: Some(pid),
        draining: None,
        drain_deadline: None,
    };
    core.residents.push(model);
    core.current = Some(model);
    (model, replica)
}

/// A-M2: an op that runs out its deadline while the queue is empty is still
/// swept - the actor keeps the `Tick` that owes it - and the process the engine
/// left running is killed, instead of the actor parking on the deadline it had
/// already passed.
#[tokio::test(start_paused = true)]
async fn an_overrun_on_an_empty_queue_is_still_swept_and_killed() {
    let mut core = Core::new(Config::default());
    let (model, replica) = resident_model(&mut core, "A", 4242);
    // An engine that answers no ending: the unload's bound is what runs out,
    // and the queue stays empty for all of it.
    let gate = Gate::new();
    let engine = Arc::new(FakeBackend::builder("A").gate_unload(Arc::clone(&gate)).build());
    let killed = Arc::new(Killed::default());
    let handle = Router::spawn(
        core,
        BTreeMap::from([(replica, engine as Arc<dyn ReplicaBackend>)]),
        None,
        Hooks {
            kill: Arc::clone(&killed) as Arc<dyn KillHook>,
            persist: Hooks::logging().persist,
        },
    );

    let _waiter = handle
        .unload(model, Some(replica), None, None)
        .expect("the unload goes on the bounded channel");
    drive().await;

    tokio::time::advance(OP_DEADLINE + Duration::from_secs(1)).await;
    drive().await;

    assert_eq!(
        killed.times.load(Ordering::SeqCst),
        1,
        "the op the engine overran is swept and its process killed with nothing queued behind it"
    );
    assert_eq!(killed.last_pid.load(Ordering::SeqCst), 4242);

    gate.release();
    let stopped = handle.stop().await.expect("the actor stops on request");
    assert!(
        matches!(
            stopped.replicas.get(&replica).map(|entry| &entry.state),
            Some(ReplicaState::Stuck { pid: 4242, .. })
        ),
        "the engine that survived its bound is Stuck with the process it names, not Cold: {:?}",
        stopped.replicas.get(&replica).map(|entry| &entry.state)
    );
}
