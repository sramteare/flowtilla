//! Card usability and card-choice ranking: the sticky/committed choice
//! (single source, `docs/plan.md` §3, tasks 7a–7b).

use std::time::Instant;

use flowtilla_hw::hardware::Snapshot;

use crate::core::state::Core;
use crate::core::types::Effect;

/// A reading of the machine (rules R1.2, R1.3): the cards' free MiB and their
/// outside processes go into the per-card caches, kept for `FREE_CACHE_S`, and
/// the snapshot itself becomes the one the choice and the RAM guard read.
///
/// Owned by task 7a for the ranking and task 7b for the outside processes
/// (`docs/plan.md` §6).
pub fn on_snapshot(_core: &mut Core, _snapshot: &Snapshot, _now: Instant) -> Vec<Effect> {
    // owned by tasks 7a and 7b (plan §6)
    Vec::new()
}
