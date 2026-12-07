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
