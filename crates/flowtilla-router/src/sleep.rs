//! Idle sleep, idle unload and external sleep control (`docs/plan.md` §6,
//! tasks 11b–11c).

use std::time::Instant;

use crate::core::state::Core;
use crate::core::types::{Effect, SleepControl};

/// An external sleep or wake (rule E1): the busy checks, the claim, then one op
/// per replica, and the state the transition leaves behind.
///
/// Owned by task 11c (`docs/plan.md` §6).
pub fn on_sleep_control(_core: &mut Core, _control: SleepControl, _now: Instant) -> Vec<Effect> {
    // owned by task 11c (plan §6)
    Vec::new()
}

/// A sleep or a wake finished (rule E1): the transition folds the answer, and
/// a replica that did not end "asleep" clears its external sleep.
///
/// Owned by task 11c (`docs/plan.md` §6).
pub fn on_op_done(
    _core: &mut Core,
    _op: crate::core::types::OpId,
    _result: Result<crate::core::types::OpResult, crate::core::types::Outcome>,
    _now: Instant,
) -> Vec<Effect> {
    // owned by task 11c (plan §6)
    Vec::new()
}

/// The core's deadline (rule F10): the idle sleep and idle unload checks run
/// every idle period.
///
/// Owned by tasks 11b and 11c (`docs/plan.md` §6).
pub fn on_tick(_core: &mut Core, _now: Instant) -> Vec<Effect> {
    // owned by tasks 11b and 11c (plan §6)
    Vec::new()
}
