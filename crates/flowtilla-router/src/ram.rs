//! The RAM check: per-replica needs, estimate, ledger slots, refuse-first, room
//! making and the floor guard (single source, `docs/plan.md` §3, tasks 10a–10b).

use std::time::Instant;

use flowtilla_hw::hardware::Snapshot;

use crate::core::state::Core;
use crate::core::types::Effect;

/// A reading of the machine (rules R4.5, R4.6): the available RAM becomes the
/// figure the room-making loop and the guard read, and the estimates are logged
/// once, never refused on.
///
/// Owned by task 10a (`docs/plan.md` §6).
pub fn on_snapshot(_core: &mut Core, _snapshot: &Snapshot, _now: Instant) -> Vec<Effect> {
    // owned by task 10a (plan §6)
    Vec::new()
}

/// The core's deadline (rule R4.8): with the cache on, the floor guard evicts
/// one least recently used parked model every `GUARD_BEAT_S` while the available
/// RAM is under the floor.
///
/// Owned by task 10b (`docs/plan.md` §6).
pub fn on_tick(_core: &mut Core, _now: Instant) -> Vec<Effect> {
    // owned by task 10b (plan §6)
    Vec::new()
}
