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

/// A park, evict or wake finished (rules S7, R3.2, R3.4): the cache books take
/// the answer, a busy park is retried until `PARK_BUSY_WAIT_S` and then the
/// replica is ended instead.
///
/// Owned by task 11a (`docs/plan.md` §6).
pub fn on_op_done(
    _core: &mut Core,
    _op: crate::core::types::OpId,
    _result: Result<crate::core::types::OpResult, crate::core::types::Outcome>,
    _now: Instant,
) -> Vec<Effect> {
    // owned by task 11a (plan §6)
    Vec::new()
}

/// The core's deadline (rules S7, R3.5, R4.8): a busy park retries every
/// `PARK_BUSY_RETRY_S` until `PARK_BUSY_WAIT_S`.
///
/// Owned by task 11a (`docs/plan.md` §6).
pub fn on_tick(_core: &mut Core, _now: Instant) -> Vec<Effect> {
    // owned by task 11a (plan §6)
    Vec::new()
}
