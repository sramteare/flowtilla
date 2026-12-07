//! Card holds: booking, the Waiting/Draining/Resident state machine, the drain
//! bound, replies and reap (single source, `docs/plan.md` §3, tasks 9a–9d).

use std::time::Instant;

use crate::core::state::Core;
use crate::core::types::{Effect, Release, Reserve};

/// A card reservation (rule R2.2): the checks in order, then the hold, its
/// preload turn and the picks on its cards.
///
/// Owned by task 9a for the booking checks and task 9b for the states
/// (`docs/plan.md` §6).
pub fn on_reserve(_core: &mut Core, _reserve: &Reserve, _now: Instant) -> Vec<Effect> {
    // owned by tasks 9a and 9b (plan §6)
    Vec::new()
}

/// Cards given back (rule R2.6): the reap first, then the release, a partial
/// release keeping the rest.
///
/// Owned by task 9d (`docs/plan.md` §6).
pub fn on_release(_core: &mut Core, _release: &Release, _now: Instant) -> Vec<Effect> {
    // owned by task 9d (plan §6)
    Vec::new()
}
