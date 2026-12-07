//! The external sleep control (task 11c, rules E1, E2): the busy checks, the
//! claim, one transition per engine, and what the transition leaves behind.
//!
//! Python: `Router.sleep_control` and `Engine.sleep`/`Engine.wake_from_sleep`
//! (`serve/service.py` L697-833): the `/sleep` and `/wake` handlers, whose
//! HTTP statuses the core answers as [`SleepResult`] on the `Reply::Slept`.
//! Python sleeps and wakes its one engine synchronously; the core asks one
//! engine at a time, in the Python's order (the sleep releases the last
//! engine first and the wake restores the primary first, `sleep_all_residents`
//! and `wake_all_residents`), and the fold of each completion starts the next
//! ([`super::fold`]).

use std::time::Instant;

use crate::core::state::Core;
use crate::core::types::{
    Effect, ModelId, OpKind, ReplicaId, ReplicaState, Reply, SleepControl, SleepResult, TurnState,
};

use super::check::start_op;

/// A sleep or a wake asked from outside (rule E1): busy while a stop, a swap,
/// an unload or a running or queued turn holds the control; else the claim,
/// one transition per engine of the current model, and the recorded external
/// sleep (rule E2: while it stands, automatic turns are rejected).
pub fn on_sleep_control(core: &mut Core, control: SleepControl, now: Instant) -> Vec<Effect> {
    // E1's busy answer: a stop, a swap, an unload, a turn in flight or more
    // than one resident owns the control (Python: `_stopping`, `_swap`,
    // `live_reqs or queued`, `len(self.residents) > 1`, the engine's `ctl`
    // lock): the control walks one model's engines, so a machine with two
    // residents is not its case.
    if core.stopping
        || core.swap.is_some()
        || core.unloading.is_some()
        || core.residents.len() > 1
        || turn_in_flight(core)
    {
        return vec![slept(SleepResult::Busy)];
    }
    if control.wake {
        wake_control(core, now)
    } else {
        sleep_control(core, now)
    }
}

/// The sleep (rule E1): already-asleep answers `Asleep` (the Python's
/// idempotent "Slept"), nothing-loaded answers `NotLoaded`, else the claim
/// and the first `Sleep` transition.
fn sleep_control(core: &mut Core, now: Instant) -> Vec<Effect> {
    // E1: a sleep under way or in effect answers asleep again and starts
    // nothing (Python: `_sleep_started`, then the engine "asleep").
    if core.sleep.external_sleep.is_some() || (core.sleep.op.is_some() && !core.sleep.waking) {
        return vec![slept(SleepResult::Asleep)];
    }
    // E1: a wake transition under way holds the control (Python: the wake
    // that arrives mid-checkpoint is refused busy).
    if core.sleep.op.is_some() {
        return vec![slept(SleepResult::Busy)];
    }
    // E1: nothing loaded to sleep (Python: the `not loaded` answer of
    // `start_sleeping`, which takes no ownership).
    let Some(model) = core.current else {
        return vec![slept(SleepResult::NotLoaded)];
    };
    if next_sleep_target(core, model).is_none() {
        if has_asleep(core, model) {
            // The engine is already asleep (an idle sleep got there first):
            // the Python still records the external sleep over it, so joins
            // wait and only an explicit wake opens the model again (E2).
            core.sleep.external_sleep = Some(model);
            if let Some(entry) = core.models.get_mut(&model) {
                entry.external_sleep = true;
            }
            return vec![
                slept(SleepResult::Asleep),
                Effect::Log {
                    line: format!("model {model:?} was already asleep: the control claims it asleep"),
                },
            ];
        }
        return vec![slept(SleepResult::NotLoaded)];
    }
    // The claim (E1) and the first transition: the flag the wake will lift.
    core.sleep.external_sleep = Some(model);
    core.sleep.target = Some(model);
    core.sleep.waking = false;
    if let Some(entry) = core.models.get_mut(&model) {
        entry.external_sleep = true;
    }
    let mut effects = vec![slept(SleepResult::Asleep)];
    effects.extend(start_transition(core, model, now));
    effects
}

/// The wake (rule E1): a wake under way replays `Awake`, a sleep under way is
/// busy; a sleeping model wakes every engine of it, an awake one answers
/// `Awake` touching nothing, and a gone one `NotLoaded` (E1: `NotLoaded` when
/// the engine is not loaded or gone; the Python's already-awake `/wake` is a
/// success without an engine call).
fn wake_control(core: &mut Core, now: Instant) -> Vec<Effect> {
    if core.sleep.op.is_some() {
        return vec![slept(if core.sleep.waking {
            SleepResult::Awake
        } else {
            SleepResult::Busy
        })];
    }
    if let Some(model) = core.sleep.external_sleep {
        // The block lifts at the accept (the Python's `_state = AWAKE` and
        // `_sleep_started.clear()` before the engine call); while the
        // transitions run the `op` claim keeps joins rejected (E2).
        core.sleep.external_sleep = None;
        core.sleep.target = Some(model);
        core.sleep.waking = true;
        let mut effects = vec![slept(SleepResult::Awake)];
        effects.extend(start_transition(core, model, now));
        return effects;
    }
    // Not externally asleep: an idle-asleep engine still wakes (the Python's
    // `/wake` of a sleeping engine), a resident one answers awake, a gone one
    // not loaded (E1).
    if let Some(model) = core.current {
        if next_wake_target(core, model).is_some() {
            core.sleep.target = Some(model);
            core.sleep.waking = true;
            let mut effects = vec![slept(SleepResult::Awake)];
            effects.extend(start_transition(core, model, now));
            return effects;
        }
        if has_resident(core, model) {
            return vec![slept(SleepResult::Awake)];
        }
    }
    vec![slept(SleepResult::NotLoaded)]
}

/// E1: the transition the claim owns: the next engine in the Python's order
/// (the sleep releases the last engine first, the wake restores the primary
/// first), or the claim's end.
fn start_transition(core: &mut Core, model: ModelId, now: Instant) -> Vec<Effect> {
    let waking = core.sleep.waking;
    let target = if waking {
        next_wake_target(core, model)
    } else {
        next_sleep_target(core, model)
    };
    let Some(replica) = target else {
        return chain_done(core, model);
    };
    let kind = if waking { OpKind::WakeFromSleep } else { OpKind::Sleep };
    let (op, effect) = start_op(core, replica, kind, now);
    if matches!(effect, Effect::StartOp { .. }) {
        core.sleep.op = Some(op);
        let mut started = vec![effect];
        if waking {
            // The wake re-applies the reserve the replica keeps (task A10:
            // `serve/service.py` L806-810, `Service._wake` applies the reserve
            // once the engine answered the wake, a failure logged and gone
            // over): the line and the `ApplyVramReserve` effect after the start
            // they go with - the actor holds the figure until the replica is
            // `Resident`. Only the wake carries it: a sleep releases the VRAM.
            started.extend(crate::core::transitions::reserve_effects(core, replica, true));
        }
        started
    } else {
        // The engine could not carry it: the claim goes back, the log says
        // why (the state guards above make this unreachable in a driven run).
        core.sleep.target = None;
        core.sleep.waking = false;
        if !waking {
            core.sleep.external_sleep = None;
            if let Some(entry) = core.models.get_mut(&model) {
                entry.external_sleep = false;
            }
        }
        vec![effect]
    }
}

/// E1: a transition the claim owned has folded: a failure backs the claim out
/// or keeps the sleep (a wake the memory refuses leaves the model blocked,
/// E1/E2), a success moves to the next engine or ends the claim.
pub(super) fn transition_done(core: &mut Core, model: ModelId, woke: bool, now: Instant) -> Vec<Effect> {
    core.sleep.op = None;
    if !woke {
        let keep_asleep = core.sleep.waking;
        core.sleep.target = None;
        core.sleep.waking = false;
        if keep_asleep {
            // E1: the wake failed: nothing was touched, the model keeps its
            // recorded sleep and stays blocked (Python: "it stays asleep
            // until the memory is free", `serve/service.py` L826-833).
            core.sleep.external_sleep = Some(model);
            return vec![Effect::Log {
                line: format!("model {model:?} would not wake: it stays externally asleep"),
            }];
        }
        // E1: the sleep failed: the engine is awake again or gone, and no
        // external sleep is reported (the Python backs `_sleep_started` out).
        core.sleep.external_sleep = None;
        if let Some(entry) = core.models.get_mut(&model) {
            entry.external_sleep = false;
        }
        return vec![Effect::Log {
            line: format!("model {model:?} did not sleep: the claim backs out"),
        }];
    }
    start_transition(core, model, now)
}

/// E1: every engine of the claim has transitioned: the sleep leaves the
/// recorded external sleep (E2 keeps rejects running), the wake lifts it.
fn chain_done(core: &mut Core, model: ModelId) -> Vec<Effect> {
    core.sleep.target = None;
    if core.sleep.waking {
        core.sleep.external_sleep = None;
        core.sleep.waking = false;
        if let Some(entry) = core.models.get_mut(&model) {
            entry.external_sleep = false;
        }
        return vec![Effect::Log {
            line: format!("model {model:?} woke: the external sleep is over"),
        }];
    }
    vec![Effect::Log {
        line: format!("model {model:?} slept: every engine is asleep"),
    }]
}

/// The next engine to sleep: the resident ones, the primary last (Python:
/// `sleep_all_residents` releases the least-loaded engine first).
fn next_sleep_target(core: &Core, model: ModelId) -> Option<ReplicaId> {
    core.models.get(&model)?.replicas.iter().rev().copied().find(|replica| {
        matches!(
            core.replicas.get(replica).map(|entry| &entry.state),
            Some(ReplicaState::Resident { .. })
        )
    })
}

/// The next engine to wake: the asleep ones, the primary first.
fn next_wake_target(core: &Core, model: ModelId) -> Option<ReplicaId> {
    core.models.get(&model)?.replicas.iter().copied().find(|replica| {
        matches!(
            core.replicas.get(replica).map(|entry| &entry.state),
            Some(ReplicaState::Asleep { .. })
        )
    })
}

/// Whether any engine of the model is asleep.
fn has_asleep(core: &Core, model: ModelId) -> bool {
    next_wake_target(core, model).is_some()
}

/// Whether any engine of the model is resident.
fn has_resident(core: &Core, model: ModelId) -> bool {
    next_sleep_target(core, model).is_some()
}

/// Whether a turn runs or waits (the Python's `live_reqs or status.queued`,
/// one of E1's busy answers): its answer or its grant would race the
/// transition.
fn turn_in_flight(core: &Core) -> bool {
    !core.queue.is_empty()
        || core
            .turns
            .values()
            .any(|entry| matches!(entry.state, TurnState::Queued { .. } | TurnState::Running { .. }))
}

/// The control's answer (E1).
fn slept(result: SleepResult) -> Effect {
    Effect::Reply(Reply::Slept { result })
}
