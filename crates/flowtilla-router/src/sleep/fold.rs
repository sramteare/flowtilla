//! What the sleep and wake completions leave behind (task 11b, rules E1, F10):
//! the state folds and the answers the waiting turns get.

use std::time::Instant;

use crate::core::state::Core;
use crate::core::types::{
    Effect, ModelId, OpId, OpKind, OpResult, Outcome, ReplicaId, ReplicaState, Reply, TurnId, TurnState,
};

/// A sleep or a wake finished (rules E1, F10): the transition folds the
/// answer, and a refused wake leaves the engine asleep with the queued turns
/// answered by why (E1, `Service._wake`'s `WakeBlocked`: "nothing was touched:
/// it stays asleep until the memory is free").
pub fn on_op_done(core: &mut Core, op: OpId, result: Result<OpResult, Outcome>, now: Instant) -> Vec<Effect> {
    let Some(record) = core.ops.get(&op) else {
        // A completion whose op is gone is stale: `dispatch` logged it.
        return Vec::new();
    };
    let replica = record.target;
    match record.kind {
        OpKind::Sleep => fold_sleep(core, op, replica, &result, now),
        OpKind::WakeFromSleep => fold_wake(core, op, replica, result, now),
        // The other kinds are the other owners' completions; `dispatch` never
        // routes them here.
        OpKind::Load | OpKind::Unload | OpKind::Park | OpKind::Evict | OpKind::Wake => Vec::new(),
    }
}

/// Where the sleep leaves the engine: a transition the sleep control owns
/// (its `op` claim, E1) is an external sleep, an idle one is not (rule F10:
/// idle sleep does not set `external_sleep`).
fn fold_sleep(
    core: &mut Core,
    op: OpId,
    replica: ReplicaId,
    result: &Result<OpResult, Outcome>,
    now: Instant,
) -> Vec<Effect> {
    // E1: whether this transition is the external control's, and the model
    // its claim owns.
    let external = core.sleep.op == Some(op);
    let control_model = external.then_some(core.sleep.target).flatten();
    let slept = matches!(result, Ok(OpResult::Done | OpResult::Already));
    let Some(ReplicaState::Sleeping {
        placement, generation, ..
    }) = core.replicas.get(&replica).map(|entry| entry.state.clone())
    else {
        return Vec::new();
    };
    core.ops.remove(&op);
    let (state, note) = match result {
        // (matched by reference: nothing here moves the answer out)
        // Python: `engine.sleep` returned: "model asleep" (`serve/service.py`
        // L882); `Already` is the Python's "asleep" answer for an engine
        // already asleep (E1).
        Ok(OpResult::Done | OpResult::Already) => (
            ReplicaState::Asleep {
                external,
                placement,
                generation,
                held_mib: 0,
            },
            "asleep",
        ),
        // The engine dead: the next request starts it again (the "not loaded"
        // answer of `Service.sleep`, the `EngineDied` of the idle-sleep loop).
        Ok(OpResult::NotLoaded) | Err(Outcome::EngineDied { .. }) => (ReplicaState::Cold, "not loaded"),
        // The engine refused or cannot: it stays awake (Python: "the model
        // stays awake ({e})", `serve/service.py` L876). The sleep states carry
        // no pid (the I-A enum gives them none), so the restored `Resident`
        // reads the process back from the core's pid tree - the actor's own
        // knowledge of the engine and its sidecars (rule R1.2), which lives on
        // while the engine sleeps (11b report: pid through sleep).
        Ok(
            OpResult::Busy
            | OpResult::Unsupported
            | OpResult::Refused(_)
            | OpResult::Loaded { .. }
            | OpResult::Parked { .. }
            | OpResult::EndedAsleep { .. },
        )
        | Err(
            Outcome::GpuBusy { .. }
            | Outcome::RamShort { .. }
            | Outcome::ModelUnavailable { .. }
            | Outcome::EngineStuck { .. }
            | Outcome::ModelBusy { .. },
        ) => (
            ReplicaState::Resident {
                placement,
                generation,
                pid: core.pids.get(&replica).and_then(|tree| tree.first().copied()),
                draining: None,
                drain_deadline: None,
            },
            "stays awake",
        ),
    };
    // A refused *idle* sleep is not retried until the next request re-bases it
    // (Python's `Service.sleep_refused_at`, `serve/service.py` L867-874): the
    // refusal stands on the model until the grant clears it. An external
    // transition is the control's own (E1), not the idle check's.
    let refused = matches!(&state, ReplicaState::Resident { .. });
    if let Some(entry) = core.replicas.get_mut(&replica) {
        entry.state = state;
    }
    let mut effects = vec![Effect::Log {
        line: format!("replica {replica:?} sleep ended: {note}"),
    }];
    if refused && !external {
        if let Some(model) = core.replicas.get(&replica).map(|entry| entry.model) {
            if let Some(entry) = core.models.get_mut(&model) {
                entry.sleep_refused_at = Some(now);
            }
        }
    }
    if let Some(model) = control_model {
        // E1: the control's transition folded: the claim advances or backs out.
        effects.extend(super::control::transition_done(core, model, slept, now));
    }
    effects
}

/// Where a wake leaves the engine: restored and resident at the same
/// generation (the process was only suspended), or asleep again with the
/// turns that waited for it answered by why (Python: the blocked wake leaves
/// "the model stays asleep until that is free" and the request is answered
/// `GpuBusy`, `serve/service.py` L826-833).
fn fold_wake(
    core: &mut Core,
    op: OpId,
    replica: ReplicaId,
    result: Result<OpResult, Outcome>,
    now: Instant,
) -> Vec<Effect> {
    let external = core.sleep.op == Some(op);
    let control_model = external.then_some(core.sleep.target).flatten();
    let Some(ReplicaState::Waking {
        placement, generation, ..
    }) = core.replicas.get(&replica).map(|entry| entry.state.clone())
    else {
        return Vec::new();
    };
    core.ops.remove(&op);
    let model = core.replicas.get(&replica).map(|entry| entry.model);
    let woke = matches!(result, Ok(OpResult::Done | OpResult::Already));
    if woke {
        // The wake does not change the process identity (Python: wake does not
        // touch the service's process): the `Waking` state carries no pid, so the
        // restored `Resident` reads it back from the core's pid tree - the actor's
        // own knowledge of the engine, which lives on while it sleeps (rule R1.2,
        // as the sleep fold's "stays awake" branch does). Leaving it `None` would
        // make the engine's later `ProcessExited` unmatchable
        // (`placements::on_process_exited` requires `replica_pid == Some(pid)`)
        // and leave a dead engine `Resident` (the review's M3).
        let pid = core.pids.get(&replica).and_then(|tree| tree.first().copied());
        if let Some(entry) = core.replicas.get_mut(&replica) {
            entry.state = ReplicaState::Resident {
                placement,
                generation,
                pid,
                draining: None,
                drain_deadline: None,
            };
        }
        return control_model.map_or(Vec::new(), |model| {
            // E1: the control's wake folded: the claim advances or ends.
            super::control::transition_done(core, model, true, now)
        });
    }
    let error = match result {
        Err(outcome) => outcome,
        Ok(OpResult::NotLoaded) => Outcome::EngineDied {
            message: "the engine ended before it woke".to_string(),
        },
        Ok(OpResult::Refused(reason)) => Outcome::GpuBusy { message: reason },
        Ok(
            OpResult::Busy
            | OpResult::Unsupported
            | OpResult::Loaded { .. }
            | OpResult::Parked { .. }
            | OpResult::EndedAsleep { .. }
            | OpResult::Done
            | OpResult::Already,
        ) => Outcome::GpuBusy {
            message: "the model stays asleep until its VRAM is free".to_string(),
        },
    };
    // A wake that found the engine dead ends it: the next start loads it
    // again (Python `Service._wake`); every other refusal leaves the engine
    // asleep and untouched.
    let dead = matches!(error, Outcome::EngineDied { .. });
    if let Some(entry) = core.replicas.get_mut(&replica) {
        entry.state = if dead {
            ReplicaState::Cold
        } else {
            ReplicaState::Asleep {
                external,
                placement,
                generation,
                held_mib: 0,
            }
        };
    }
    let mut effects = vec![Effect::Log {
        line: format!("replica {replica:?} wake refused: {error}"),
    }];
    effects.extend(model.map_or(Vec::new(), |model| fail_model_turns(core, model, &error)));
    if let Some(model) = control_model {
        // E1: the control's wake failed: the model keeps its recorded sleep
        // and stays blocked (E2).
        effects.extend(super::control::transition_done(core, model, false, now));
    }
    effects
}

/// Fail every queued turn of `model` (the Python's worker answers the waiting
/// requests with the start's error, rule F4's answer shape).
fn fail_model_turns(core: &mut Core, model: ModelId, error: &Outcome) -> Vec<Effect> {
    let turns: Vec<TurnId> = core
        .queue
        .iter()
        .filter(|turn| core.turns.get(*turn).is_some_and(|entry| entry.model == model))
        .copied()
        .collect();
    core.queue.retain(|turn| !turns.contains(turn));
    turns
        .into_iter()
        .map(|turn| {
            if let Some(entry) = core.turns.get_mut(&turn) {
                entry.state = TurnState::Failed;
                entry.error = Some(error.clone());
            }
            Effect::Reply(Reply::Failed {
                turn,
                error: error.clone(),
            })
        })
        .collect()
}
