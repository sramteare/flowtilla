//! The start-up registry: registering after listen and per-model refusal
//! (`docs/plan.md` §6, task 12c).

use std::time::Instant;

use crate::core::state::Core;
use crate::core::types::{Effect, Generation, ReplicaId};

/// An engine was spawned: the replica's state takes its pid and generation, and
/// the model's start-up registration moves on (rules T13, 12c).
///
/// Owned by task 12c (`docs/plan.md` §6).
pub fn on_spawned(
    _core: &mut Core,
    _replica: ReplicaId,
    _generation: Generation,
    _pid: u32,
    _now: Instant,
) -> Vec<Effect> {
    // owned by task 12c (plan §6)
    Vec::new()
}
