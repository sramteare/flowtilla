//! Parking: the model cache, park, the wake check and evict (`docs/plan.md` §6,
//! task 11a).

use std::time::Instant;

use crate::core::state::Core;
use crate::core::types::{Effect, Generation};

/// A process was observed gone (design.md §4.1, rule R3.4): the parked copies
/// leave the books, the holds of that pid are reaped and a dead engine's
/// replica stops claiming its cards.
///
/// Owned by task 11a for the books (`docs/plan.md` §6); the reap of the holds
/// with that pid is task 9d's and the dead engine's re-pick is task 8a's.
pub fn on_process_exited(_core: &mut Core, _pid: u32, _generation: Generation, _now: Instant) -> Vec<Effect> {
    // owned by task 11a (plan §6)
    Vec::new()
}
