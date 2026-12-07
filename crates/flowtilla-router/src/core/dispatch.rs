//! The event match: dispatching each `Event` to the transition tables
//! (`docs/plan.md` §6, task I-A).
//!
//! One match over [`Event`]; an arm that an event touches several owners calls
//! them in a fixed order and concatenates their effects. Every owner's
//! `on_<event>` writes only its own fields and is idempotent, so a task adds
//! its own file and never edits this one. The scheduling pass
//! ([`crate::schedule::pass`]) runs once at the end of an event that can change a
//! decision, and never from inside an owner. After the match the invariants run
//! in a debug or test build, so a broken state is caught where it happened.
//!
//! ## The order, by event
//!
//! | Event | Owners, in order | Rules |
//! | --- | --- | --- |
//! | `Join` | `schedule::on_join` | T2 |
//! | `Leave` | `schedule::on_leave` | T11 |
//! | `Unsubmitted` | `schedule::on_unsubmitted` | 5a |
//! | `Preload` | `schedule::on_preload` | F8 |
//! | `Load` | `placements::on_load` | F9 |
//! | `Unload` | `schedule::on_unload` | F10, P3 |
//! | `Reserve` | `holds::on_reserve` | R2.2 |
//! | `Release` | `holds::on_release` | R2.6 |
//! | `SleepControl` | `sleep::on_sleep_control` | E1 |
//! | `VramReserve` | `schedule::on_vram_reserve` (no pass: it keeps a figure, decides nothing) | S1, 15d |
//! | `Stop` | `schedule::on_stop` (no pass: the queue is cleared) | F11 |
//! | `Views` | `views::on_views` (no pass: a read changes nothing) | R2.9, R5 |
//! | `Registered` | `registry::on_registered` | 12c |
//! | `Spawned` | `registry::on_spawned` | 12c |
//! | `OpDone` | by the op's kind: `Load`/`Unload` to `schedule`, `Park`/`Evict` to `park`, `Sleep`/`WakeFromSleep` to `sleep`; a stale op is logged and ignored | design §4.1, S1, S7, E1 |
//! | `RequestEnded` | `schedule::on_request_ended`, which checks the lease itself | T11, design §3.2 |
//! | `ProcessExited` | `registry` (the replica goes Cold and its op fails), `park` (the cache books), `placements` (a dead non-resident is re-picked), `holds` | R3.4, F7, R2.7 |
//! | `HolderExited` | `holds::on_holder_exited` | R2.7 |
//! | `PidLiveness` | `holds::on_pid_liveness` | R2.2 step 6 |
//! | `PersistFailed` | `ram_store::on_persist_failed` (no pass) | R4.4 |
//! | `KillRequested` | `load_path::on_kill_requested` | design §4.1 |
//! | `Hw` | `choice::on_snapshot`, then `ram::on_snapshot` | R1.2, R1.3, R4.6 |
//! | `Tick` | `schedule` (the queue deadline), the core's op deadlines, `holds` (reap, pending), `park` (busy retry), `sleep` (idle), `ram` (the floor guard) | R2.3, R2.5, S7, F10, R4.8, design §8 |
//! | `WorkerError` | `schedule::fail::worker_error` (the guard F5: an effect task the actor could not reap; the core is driven through the event, task A5) | F5 |
//!
//! Every event but `Stop`, `Views`, `VramReserve` and `PersistFailed` ends
//! with [`crate::schedule::pass`]; those four end with [`crate::schedule::rearm`],
//! which keeps the worker promised a wake-up without deciding anything.

use std::time::Instant;

use crate::core::state::Core;
use crate::core::transitions::{replica_generation, replica_pid};
use crate::core::types::{Effect, Event, Generation, OpId, OpKind, Outcome, ReplicaState};

/// Why an op that ran out its deadline is reported as failed.
///
/// design.md §3.3 names the error `TimedOut`; the Core's [`Outcome`] has no
/// such variant and one cannot be added here (the API answers every variant),
/// so the overrun answers as [`Outcome::EngineStuck`]: the engine did not
/// answer and could not be ended, which is the state the sweep moves its
/// replica to when the bound ran out under a process.
const OP_OVERRUN: &str = "the engine did not answer before its operation ran out its deadline";

impl Core {
    /// One event in, the effects it needs out (`docs/design.md` §4.1).
    ///
    /// The core is synchronous and owns no clock: `now` is the actor's idea of
    /// the time, and every deadline the core sets is measured from it.
    ///
    /// # Panics
    ///
    /// In a debug or test build, when [`crate::core::invariants::check`] finds
    /// a broken state after the event (`docs/design.md` §4.7).
    // The one match is the file's point (design.md §4.1): an event adds an arm,
    // and the arms stay one-liners delegating to the owner.
    #[allow(clippy::too_many_lines)]
    pub fn handle(&mut self, ev: Event, now: Instant) -> Vec<Effect> {
        let mut effects: Vec<Effect> = Vec::new();
        // Whether the event can change a decision, so the pass runs after it.
        let mut decides = true;
        match ev {
            Event::Join(join) => effects.extend(crate::schedule::on_join(self, &join, now)),
            Event::Leave(turn) => effects.extend(crate::schedule::on_leave(self, turn, now)),
            Event::Unsubmitted(turn) => {
                effects.extend(crate::schedule::on_unsubmitted(self, turn, now));
            }
            Event::Preload(preload) => {
                effects.extend(crate::schedule::on_preload(self, preload, now));
            }
            Event::Load(load) => effects.extend(crate::placements::on_load(self, &load, now)),
            Event::Unload(unload) => effects.extend(crate::schedule::on_unload(self, unload, now)),
            Event::Reserve(reserve) => effects.extend(crate::holds::on_reserve(self, &reserve, now)),
            Event::Release(release) => effects.extend(crate::holds::on_release(self, &release, now)),
            // The machine-wide reserve is a figure the books keep for the
            // next start; it decides nothing now.
            Event::VramReserve { reserve_mib } => {
                effects.extend(crate::schedule::on_vram_reserve(self, reserve_mib));
                decides = false;
            }
            Event::SleepControl(control) => {
                effects.extend(crate::sleep::on_sleep_control(self, control, now));
            }
            Event::Stop => {
                effects.extend(crate::schedule::on_stop(self, now));
                decides = false;
            }
            Event::Views(views) => {
                effects.extend(crate::views::on_views(self, views, now));
                decides = false;
            }
            Event::Registered { model, name } => {
                effects.extend(crate::registry::on_registered(self, model, name, now));
            }
            Event::Spawned {
                replica,
                generation,
                pids,
            } => effects.extend(crate::registry::on_spawned(self, replica, generation, pids, now)),
            Event::OpDone { op, result } => {
                let kind = self.ops.get(&op).map(|record| record.kind);
                match kind {
                    // A completion whose op is gone is stale: logged and
                    // ignored (design.md §4.1).
                    None => effects.push(Effect::Log {
                        line: format!("op {op:?} finished after it was gone"),
                    }),
                    Some(OpKind::Load | OpKind::Unload) => {
                        effects.extend(crate::schedule::on_op_done(self, op, &result, now));
                    }
                    Some(OpKind::Park | OpKind::Evict) => {
                        effects.extend(crate::park::on_op_done(self, op, result, now));
                    }
                    Some(OpKind::Sleep | OpKind::WakeFromSleep) => {
                        effects.extend(crate::sleep::on_op_done(self, op, result, now));
                    }
                }
            }
            Event::RequestEnded {
                turn,
                replica,
                generation,
            } => {
                effects.extend(crate::schedule::on_request_ended(self, turn, replica, generation, now));
            }
            Event::ProcessExited { pid, generation } => {
                effects.extend(crate::registry::on_process_exited(self, pid, generation, now));
                effects.extend(crate::park::on_process_exited(self, pid, generation, now));
                effects.extend(crate::placements::on_process_exited(self, pid, generation, now));
                effects.extend(crate::holds::on_process_exited(self, pid, generation, now));
            }
            Event::HolderExited { identity } => {
                effects.extend(crate::holds::on_holder_exited(self, identity, now));
            }
            Event::PidLiveness { identity, alive } => {
                effects.extend(crate::holds::on_pid_liveness(self, identity, alive, now));
            }
            Event::PersistFailed { reason } => {
                effects.extend(crate::ram_store::on_persist_failed(self, &reason, now));
                decides = false;
            }
            Event::KillRequested { pid } => {
                effects.extend(crate::load_path::on_kill_requested(self, pid, now));
            }
            Event::Hw(ref snapshot) => {
                effects.extend(crate::choice::on_snapshot(self, snapshot, now));
                effects.extend(crate::ram::on_snapshot(self, snapshot, now));
            }
            Event::Tick => {
                effects.extend(crate::schedule::on_tick(self, now));
                effects.extend(sweep_op_deadlines(self, now));
                effects.extend(crate::holds::on_tick(self, now));
                effects.extend(crate::park::on_tick(self, now));
                effects.extend(crate::sleep::on_tick(self, now));
                effects.extend(crate::ram::on_tick(self, now));
            }
            Event::WorkerError { head, error } => {
                effects.extend(crate::schedule::fail::worker_error(self, head, &error, now));
            }
        }
        if decides {
            effects.extend(crate::schedule::pass(self, now));
        } else {
            // An event that makes no decision still leaves the worker promised a
            // wake-up: the beat is what re-arms a deadline that has already
            // passed, so a report handled between the beat and its `Tick` does
            // not leave the core holding a past deadline and nothing to replace
            // it (invariant I7, `docs/design-rules-cards-ram.md` §6).
            crate::schedule::rearm(self, now);
        }
        #[cfg(any(debug_assertions, test))]
        if let Err(violation) = crate::core::invariants::check_at(self, now) {
            panic!("the router's state broke an invariant after the event: {violation:?}");
        }
        effects
    }
}

/// The ops whose deadline has passed: they leave the table, the replica stops
/// carrying them, the actor is asked to kill the process and the run is logged
/// (design.md §4.1: "Ops carry never-reused ids and deadlines").
///
/// An overrun is also *reported*: the owner of the op's kind hears it as a
/// failed [`Event::OpDone`], the delivery the actor's deadline timer makes
/// (design.md §3.3), so the books the owner keeps move with it - the swap under
/// way goes to [`crate::core::types::SwapPhase::Failing`], and a sleep op or a
/// cache book goes with its owner. Leaving them where they were is what makes a
/// later `Tick` find a swap pointing at a target that is no longer standing
/// (the invariant `SwapTargetUnknown`, rule S2).
///
/// 12b owns supervision; this is the core's own bound on its op table, and it
/// moves to the actor when 12b lands.
fn sweep_op_deadlines(core: &mut Core, now: Instant) -> Vec<Effect> {
    let expired: Vec<OpId> = core
        .ops
        .iter()
        .filter(|(_, record)| record.deadline <= now)
        .map(|(id, _)| *id)
        .collect();
    let mut effects = Vec::new();
    for op in expired {
        // While the record is still in the table, so the owner can read it.
        if let Some(kind) = core.ops.get(&op).map(|record| record.kind) {
            effects.extend(deliver_overrun(core, op, kind, now));
        }
        let Some(record) = core.ops.remove(&op) else {
            continue;
        };
        let target = record.target;
        let (pid, generation) = match core.replicas.get(&target) {
            None => (None, Generation(0)),
            Some(replica) => (
                replica_pid(&replica.state),
                replica_generation(&replica.state).unwrap_or_default(),
            ),
        };
        if let Some(replica) = core.replicas.get_mut(&target) {
            replica.state = match pid {
                // It had a process and the bound ran out: it survived.
                Some(pid) => ReplicaState::Stuck { pid, generation },
                // It never started: nothing is running.
                None => ReplicaState::Cold,
            };
        }
        if let Some(pid) = pid {
            crate::schedule::fail::kill(&mut effects, pid);
        }
        effects.push(Effect::Log {
            line: format!("op {op:?} on replica {target:?} ran out its deadline"),
        });
    }
    effects
}

/// The failed `OpDone` an overran op is delivered as, to the owner its kind
/// names - the same match [`Core::handle`] makes for a completion, so the owner
/// cannot be reached by one path and not the other.
fn deliver_overrun(core: &mut Core, op: OpId, kind: OpKind, now: Instant) -> Vec<Effect> {
    match kind {
        OpKind::Load | OpKind::Unload => crate::schedule::on_op_done(core, op, &Err(overrun()), now),
        OpKind::Park | OpKind::Evict => crate::park::on_op_done(core, op, Err(overrun()), now),
        OpKind::Sleep | OpKind::WakeFromSleep => crate::sleep::on_op_done(core, op, Err(overrun()), now),
    }
}

/// The error an op that ran out its deadline is reported with.
fn overrun() -> Outcome {
    Outcome::EngineStuck {
        message: OP_OVERRUN.to_string(),
    }
}
