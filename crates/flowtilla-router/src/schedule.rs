//! Grant/leave/turn scheduling and the grant rule (`docs/plan.md` §6, tasks
//! 5a–5e).

use std::time::Instant;

use crate::core::state::Core;
use crate::core::types::{Effect, Join, ModelId, OpId, OpResult, Outcome, TurnId, Unload};

/// A request takes a turn (rule T2): `stopping` fails it, the sleep gate fails
/// it, otherwise it is admitted or queued.
///
/// Owned by task 5a (`docs/plan.md` §6).
pub fn on_join(_core: &mut Core, _join: &Join, _now: Instant) -> Vec<Effect> {
    // owned by task 5a (plan §6)
    Vec::new()
}

/// A turn leaves, before or after its grant (rule T11): the counters move and
/// the worker re-decides.
///
/// Owned by task 5a (`docs/plan.md` §6).
pub fn on_leave(_core: &mut Core, _turn: TurnId, _now: Instant) -> Vec<Effect> {
    // owned by task 5a (plan §6)
    Vec::new()
}

/// A turn the handler never submitted: its place goes and nothing is counted
/// (task 5a, `docs/plan.md` §6).
pub fn on_unsubmitted(_core: &mut Core, _turn: TurnId, _now: Instant) -> Vec<Effect> {
    // owned by task 5a (plan §6)
    Vec::new()
}

/// A preload is queued (rule F8): the sleep gate refuses it, otherwise it joins
/// the queue with `holds = false`.
///
/// Owned by task 5d (`docs/plan.md` §6).
pub fn on_preload(_core: &mut Core, _model: ModelId, _now: Instant) -> Vec<Effect> {
    // owned by task 5d (plan §6)
    Vec::new()
}

/// An unload, idle or not (rules F10, P3): the busy checks, then one op per
/// replica.
///
/// Owned by task 5d for a pool and task 5a for a single model (`docs/plan.md`
/// §6).
pub fn on_unload(_core: &mut Core, _unload: Unload, _now: Instant) -> Vec<Effect> {
    // owned by tasks 5a and 5d (plan §6)
    Vec::new()
}

/// The server is stopping (rule F11): every hold is released, every queued turn
/// fails with the stopping error and every pick goes.
///
/// Owned by task 5e (`docs/plan.md` §6).
pub fn on_stop(_core: &mut Core, _now: Instant) -> Vec<Effect> {
    // owned by task 5e (plan §6)
    Vec::new()
}

/// An effect task finished (design.md §4.1). The op table's kind picks the
/// owner: `Load` is task 5b's swap step, `Park` task 11a's, `Sleep` and
/// `WakeFromSleep` task 11c's, `Unload` tasks 5a and 5d's. This is the one
/// entry point `crate::core::dispatch` calls.
///
/// Owned by task 5b (`docs/plan.md` §6).
pub fn on_op_done(_core: &mut Core, _op: OpId, _result: Result<OpResult, Outcome>, _now: Instant) -> Vec<Effect> {
    // owned by task 5b (plan §6)
    Vec::new()
}

/// A request ended and the engine released it (rule T11): the turn leaves.
///
/// Owned by task 5a (`docs/plan.md` §6).
pub fn on_request_ended(_core: &mut Core, _turn: TurnId, _now: Instant) -> Vec<Effect> {
    // owned by task 5a (plan §6)
    Vec::new()
}

/// The core's next deadline (design.md §4.1): the worker pass of rule T13, the
/// hold beat of rule R2.3 and the idle checks of rule F10.
///
/// Owned by task 5b (`docs/plan.md` §6).
pub fn on_tick(_core: &mut Core, _now: Instant) -> Vec<Effect> {
    // owned by task 5b (plan §6)
    Vec::new()
}
