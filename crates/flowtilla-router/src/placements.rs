//! Placements on the router: lifecycle, lone placement and model card sets
//! (`docs/plan.md` §6, tasks 8a–8b).

use std::time::Instant;

use crate::core::state::Core;
use crate::core::types::{Effect, ModelId};

/// `/v1/load` of a model (rule F9): the turn's grant already made it resident,
/// so this places it and starts the weights without touching `residents`.
///
/// Owned by task 8b (`docs/plan.md` §6).
pub fn on_load(_core: &mut Core, _model: ModelId, _now: Instant) -> Vec<Effect> {
    // owned by task 8b (plan §6)
    Vec::new()
}
