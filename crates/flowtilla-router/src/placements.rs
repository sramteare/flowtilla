//! Placements on the router: lifecycle, lone placement and model card sets
//! (`docs/plan.md` §6, tasks 8a–8b).

use std::time::Instant;

use crate::core::state::Core;
use crate::core::types::{Effect, Generation, Load};

/// `/v1/load` of a model (rule F9): the turn's grant already made it resident,
/// so this places it and starts the weights without touching `residents`.
///
/// Owned by task 8b (`docs/plan.md` §6).
pub fn on_load(_core: &mut Core, _load: &Load, _now: Instant) -> Vec<Effect> {
    // R1.10 / F6: nowhere is checked here before placing - a model with nowhere to
    // load is refused at once with GpuBusy (`serve/router.py` L506-508) instead of
    // being placed and started. The worker head's copy of this is wired in
    // `crate::schedule`; this one lands with the place and the load (task 8b).
    // owned by task 8b (plan §6)
    Vec::new()
}

/// A process was observed gone (rule F7): a non-resident model whose engine
/// died is re-picked, and may move to a free card; a resident one keeps the
/// placement `Service.load` restarts on.
///
/// Owned by task 8a (`docs/plan.md` §6).
pub fn on_process_exited(_core: &mut Core, _pid: u32, _generation: Generation, _now: Instant) -> Vec<Effect> {
    // owned by task 8a (plan §6)
    Vec::new()
}
