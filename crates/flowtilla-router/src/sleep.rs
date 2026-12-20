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
//! and `idle_unload_s`, `serve/service.py` L244-246) and ride in the `Config`
//! ([`crate::core::state::Config::idle_sleep`] and `idle_unload`, `None` is the
//! Python's 0); [`idle_check`] takes them as [`IdleBounds`] and [`on_tick`]
//! reads them from the `Config`.
//!
//! A sleeping engine is woken by the request that needs it: the queue's head
//! finds it on the worker's beat, this module starts `OpKind::WakeFromSleep`,
//! and the pass that follows the op's completion grants the queued turns (rule
//! F10: "the next request wakes it without a swap",
//! `Swap::test_a_request_for_a_sleeping_engine_wakes_it_with_no_swap`).

mod check;
mod control;
mod fold;

pub use check::{any_live, idle_check, idle_period, IdleBounds};
pub(crate) use check::{ensure_idle, start_op};
pub(crate) use control::on_sleep_control;
pub use fold::on_op_done;

use std::time::Instant;

use crate::core::state::Core;
use crate::core::types::{Effect, ReplicaState};

/// The core's deadline (rules F10, E2): first the wake of the model the queue's
/// head waits for (an idle sleep "the next request wakes it", F10), then the
/// idle check itself, with the bounds the server interface put in the `Config`
/// (`--idle-sleep`, `--idle-unload`; `None` is the Python's 0: that check does
/// not run). [`idle_check`] is the pass the server interface drives with its
/// values.
pub fn on_tick(core: &mut Core, now: Instant) -> Vec<Effect> {
    let mut effects = wake_for_the_queue_head(core, now);
    let bounds = IdleBounds {
        sleep: core.config.idle_sleep,
        unload: core.config.idle_unload,
    };
    effects.extend(idle_check(core, &bounds, now));
    effects
}

/// The wake of the queue head's model when its engine sleeps (rule F10: "the
/// next request wakes it without a swap"): while no swap, unload or sleep
/// transition holds the control, the head's model - resident-asleep, its own
/// turn unable to grant (rule T7 asks for a `Resident` engine) - is woken, and
/// the pass that follows the wake's completion grants the queued turns.
///
/// The head's model is the only thing read: with `co-resident` on a resident
/// that is not `current` sleeps like any other, and its own request queues on
/// its sleeping engine while the pass waits for this wake
/// (`schedule::restartable_head` leaves an asleep replica to it), so the wake
/// is not gated on `current` (Python: `Service.ensure_loaded`,
/// `serve/service.py` L718-728, wakes the engine the request names whatever
/// else stands resident).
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
    if core.models.get(&model).is_none_or(|entry| entry.external_sleep) {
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
            let mut effects = vec![start_op(core, replica, crate::core::types::OpKind::WakeFromSleep, now).1];
            // The wake re-applies the reserve the replica keeps (task A10:
            // `serve/service.py` L806-810, `Service._wake` applies the reserve
            // once the engine answered the wake, a failure logged and gone
            // over): the line and the `ApplyVramReserve` effect after the start
            // they go with - the actor holds the figure until the replica is
            // `Resident`. Only the wake carries it: a sleep releases the VRAM.
            effects.extend(crate::core::transitions::reserve_effects(core, replica, true));
            return effects;
        }
    }
    Vec::new()
}
