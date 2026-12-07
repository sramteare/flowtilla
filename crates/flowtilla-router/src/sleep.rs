//! Idle sleep, idle unload and external sleep control (`docs/plan.md` §6,
//! tasks 11b–11c).
//!
//! The idle check runs every idle period on the core's deadline (rule F10,
//! M4: "idle timers are core deadlines (`Tick`)"): a model idle past its bound,
//! measured from `Model::last_request_at` which the grant stamps (rule T7), is
//! put to sleep (`OpKind::Sleep`: VRAM released, RAM kept, the next request
//! wakes it with no swap) or unloaded (`OpKind::Unload`, rule F10) depending on
//! which bound the interface set. The bound values come from the server
//! interface (`--idle-sleep`, `--idle-unload`, Python's `Service.idle_sleep_s`
//! and `idle_unload_s`, `serve/service.py` L244-246); the core has no `Config`
//! field for them yet (11b's report item), so [`idle_check`] takes them as
//! [`IdleBounds`] and [`on_tick`] runs it with [`IdleBounds::off`] until
//! `Config` carries them.
//!
//! A sleeping engine is woken by the request that needs it: the queue's head
//! finds it on the worker's beat, this module starts `OpKind::WakeFromSleep`,
//! and the pass that follows the op's completion grants the queued turns (rule
//! F10: "the next request wakes it without a swap",
//! `Swap::test_a_request_for_a_sleeping_engine_wakes_it_with_no_swap`).

mod check;
mod fold;

pub(crate) use check::start_op;
pub use check::{idle_check, idle_period, IdleBounds};
pub use fold::on_op_done;

use std::time::Instant;

use crate::core::state::Core;
use crate::core::types::{Effect, ReplicaState};

/// An external sleep or wake (rule E1): the busy checks, the claim, then one op
/// per replica, and the state the transition leaves behind.
///
/// Owned by task 11c (`docs/plan.md` §6).
pub fn on_sleep_control(_core: &mut Core, _control: crate::core::types::SleepControl, _now: Instant) -> Vec<Effect> {
    // owned by task 11c (plan §6)
    Vec::new()
}

/// The core's deadline (rules F10, E2): first the wake of the model the queue's
/// head waits for (an idle sleep "the next request wakes it", F10), then the
/// idle check itself - with [`IdleBounds::off`] until `Config` carries the
/// interface's bounds (11b's report item); [`idle_check`] is the pass the
/// server interface drives with its values.
pub fn on_tick(core: &mut Core, now: Instant) -> Vec<Effect> {
    let mut effects = wake_for_the_queue_head(core, now);
    effects.extend(idle_check(core, &IdleBounds::off(), now));
    effects
}

/// The wake of the queue head's model when its engine sleeps (rule F10: "the
/// next request wakes it without a swap"): while no swap, unload or sleep
/// transition holds the control, the head's model - resident-asleep, its own
/// turn unable to grant (rule T7 asks for a `Resident` engine) - is woken, and
/// the pass that follows the wake's completion grants the queued turns.
fn wake_for_the_queue_head(core: &mut Core, now: Instant) -> Vec<Effect> {
    if core.stopping || core.swap.is_some() || core.unloading.is_some() || core.sleep.op.is_some() {
        return Vec::new();
    }
    let Some(head) = core.queue.front().copied() else {
        return Vec::new();
    };
    let Some(model) = core.turns.get(&head).map(|entry| entry.model) else {
        return Vec::new();
    };
    if core.current != Some(model) || core.models.get(&model).is_none_or(|entry| entry.external_sleep) {
        return Vec::new();
    }
    for replica in core
        .models
        .get(&model)
        .map(|entry| entry.replicas.clone())
        .unwrap_or_default()
    {
        if let Some(ReplicaState::Asleep { external: false, .. }) =
            core.replicas.get(&replica).map(|entry| entry.state.clone())
        {
            return vec![start_op(core, replica, crate::core::types::OpKind::WakeFromSleep, now)];
        }
    }
    Vec::new()
}
