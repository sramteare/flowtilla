//! The load path: restart tries, min-free-VRAM wait, boot-error replay and the
//! re-applied VRAM reserve (`docs/plan.md` §6, task 12d).

use std::time::Instant;

use crate::core::state::Core;
use crate::core::types::Effect;

/// Something asked for a process to be ended. Only the actor kills
/// (design.md §4.1), so this records the request and the load path decides
/// whether the engine is restarted on its place or left to the next request.
///
/// Owned by task 12d (`docs/plan.md` §6).
pub fn on_kill_requested(_core: &mut Core, _pid: u32, _now: Instant) -> Vec<Effect> {
    // owned by task 12d (plan §6)
    Vec::new()
}
