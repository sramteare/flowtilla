//! The event match: dispatching each `Event` to the transition tables
//! (`docs/plan.md` §6, task I-A).
//!
//! One match over [`Event`]; an arm that an event touches several owners calls
//! them in a fixed order and concatenates their effects. Every owner's
//! `on_<event>` writes only its own fields and is idempotent, so a task adds
//! its own file and never edits this one. The scheduling pass
//! ([`schedule_pass_hook`]) runs once at the end of an event that can change a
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
//! | `Stop` | `schedule::on_stop` (no pass: the queue is cleared) | F11 |
//! | `Views` | `views::on_views` (no pass: a read changes nothing) | R2.9, R5 |
//! | `Spawned` | `registry::on_spawned` | 12c |
//! | `OpDone` | by the op's kind: `Load`/`Unload` to `schedule`, `Park`/`Evict`/`Wake` to `park`, `Sleep`/`WakeFromSleep` to `sleep`; a stale op is logged and ignored | design §4.1, S1, S7, E1 |
//! | `RequestEnded` | the lease check, then `schedule::on_request_ended` | T11, design §3.2 |
//! | `ProcessExited` | `registry` (the replica goes Cold and its op fails), `park` (the cache books), `placements` (a dead non-resident is re-picked), `holds` | R3.4, F7, R2.7 |
//! | `HolderExited` | `holds::on_holder_exited` | R2.7 |
//! | `PidLiveness` | `holds::on_pid_liveness` | R2.2 step 6 |
//! | `PersistFailed` | `ram_store::on_persist_failed` (no pass) | R4.4 |
//! | `KillRequested` | `load_path::on_kill_requested` | design §4.1 |
//! | `Hw` | `choice::on_snapshot`, then `ram::on_snapshot` | R1.2, R1.3, R4.6 |
//! | `Tick` | the core's op deadlines, `holds` (reap, pending), `park` (busy retry), `sleep` (idle), `ram` (the floor guard) | R2.3, R2.5, S7, F10, R4.8 |
//!
//! Every event but `Stop`, `Views` and `PersistFailed` ends with
//! [`schedule_pass_hook`].

use std::time::Instant;

use crate::core::state::Core;
use crate::core::transitions::{replica_generation, replica_pid};
use crate::core::types::{Effect, Event, Generation, OpId, OpKind, ReplicaId, ReplicaState, TurnId, TurnState};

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
            // 5a: `schedule::on_preload`'s signature is frozen this round, so
            // the preload's turn id is not yet consumed; it moves with the
            // signature when 5a grows it.
            Event::Preload(preload) => {
                effects.extend(crate::schedule::on_preload(self, preload.model, now));
            }
            Event::Load(load) => effects.extend(crate::placements::on_load(self, &load, now)),
            Event::Unload(unload) => effects.extend(crate::schedule::on_unload(self, unload, now)),
            Event::Reserve(reserve) => effects.extend(crate::holds::on_reserve(self, &reserve, now)),
            Event::Release(release) => effects.extend(crate::holds::on_release(self, &release, now)),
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
            Event::Spawned {
                replica,
                generation,
                pid,
            } => effects.extend(crate::registry::on_spawned(self, replica, generation, pid, now)),
            Event::OpDone { op, result } => {
                let kind = self.ops.get(&op).map(|record| record.kind);
                match kind {
                    // A completion whose op is gone is stale: logged and
                    // ignored (design.md §4.1).
                    None => effects.push(Effect::Log {
                        line: format!("op {op:?} finished after it was gone"),
                    }),
                    Some(OpKind::Load | OpKind::Unload) => {
                        effects.extend(crate::schedule::on_op_done(self, op, result, now));
                    }
                    Some(OpKind::Park | OpKind::Evict | OpKind::Wake) => {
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
                // 5a: `schedule::on_request_ended`'s signature is frozen this
                // round, so the lease is checked here against the turn's own
                // `Running` state and a stale one is logged and ignored
                // (`docs/design.md` §3.2, M5). It moves into 5a when the
                // signature grows.
                if lease_matches(self, turn, replica, generation) {
                    effects.extend(crate::schedule::on_request_ended(self, turn, now));
                } else {
                    effects.push(Effect::Log {
                        line: format!("stale lease on turn {turn:?}: {replica:?} at {generation:?}"),
                    });
                }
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
                effects.extend(sweep_op_deadlines(self, now));
                effects.extend(crate::holds::on_tick(self, now));
                effects.extend(crate::park::on_tick(self, now));
                effects.extend(crate::sleep::on_tick(self, now));
                effects.extend(crate::ram::on_tick(self, now));
            }
        }
        if decides {
            effects.extend(schedule_pass_hook(self, now));
        }
        #[cfg(any(debug_assertions, test))]
        if let Err(violation) = crate::core::invariants::check_at(self, now) {
            panic!("the router's state broke an invariant after the event: {violation:?}");
        }
        effects
    }
}

/// True where a `RequestEnded` names the replica and generation the turn is
/// actually running on (`docs/design.md` §3.2, M5).
fn lease_matches(core: &Core, turn: TurnId, replica: ReplicaId, generation: Generation) -> bool {
    match core.turns.get(&turn) {
        None => false,
        Some(entry) => matches!(
            &entry.state,
            TurnState::Running {
                replica: at,
                generation: granted,
            } if *at == replica && *granted == generation
        ),
    }
}

/// The ops whose deadline has passed: they leave the table, the replica stops
/// carrying them, the actor is asked to kill the process and the run is logged
/// (design.md §4.1: "Ops carry never-reused ids and deadlines").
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
            effects.push(Effect::Kill { pid });
        }
        effects.push(Effect::Log {
            line: format!("op {op:?} on replica {target:?} ran out its deadline"),
        });
    }
    effects
}

/// The scheduling pass (rule T13): re-run the worker pass against the state the
/// owners just left. Once per event, at the end, and never from inside an
/// owner.
///
/// moves to `schedule::pass` at integration (5a)
pub fn schedule_pass_hook(core: &mut Core, now: Instant) -> Vec<Effect> {
    // moves to schedule::pass at integration (5a)
    let _ = (core, now);
    Vec::new()
}
