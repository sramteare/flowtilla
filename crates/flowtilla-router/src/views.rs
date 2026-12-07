//! Read-only views: the `/slots` snapshot of residents, pools and holds
//! (`docs/plan.md` §6, task 13).

use std::time::Instant;

use crate::core::state::Core;
use crate::core::types::{Effect, Views};

/// A read-only view (rules R2.9, R5, F3): the rows the core can answer and the
/// replicas the actor must ask for its slots.
///
/// Owned by task 13 (`docs/plan.md` §6).
pub fn on_views(_core: &mut Core, _views: Views, _now: Instant) -> Vec<Effect> {
    // owned by task 13 (plan §6)
    Vec::new()
}
