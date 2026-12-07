//! Persisting and loading the RAM ledger (`ram-needs.json`) (`docs/plan.md` §6,
//! task 10a).

use std::time::Instant;

use crate::core::state::Core;
use crate::core::types::Effect;

/// The RAM needs ledger could not be written (rule R4.4): the failure is only
/// logged, the run goes on unmeasured after a restart.
///
/// Owned by task 10a (`docs/plan.md` §6).
pub fn on_persist_failed(_core: &mut Core, _reason: &str, _now: Instant) -> Vec<Effect> {
    // owned by task 10a (plan §6)
    Vec::new()
}
