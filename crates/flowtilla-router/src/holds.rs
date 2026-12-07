//! Card holds: booking, the Waiting/Draining/Resident state machine, the drain
//! bound, replies and reap (single source, `docs/plan.md` §3, tasks 9a–9d).

use std::time::Instant;

use crate::core::state::Core;
use crate::core::types::{Effect, Generation, Release, Reserve};

/// A card reservation (rule R2.2): the checks in order, then the hold, its
/// preload turn and the picks on its cards.
///
/// Owned by task 9a for the booking checks and task 9b for the states
/// (`docs/plan.md` §6).
pub fn on_reserve(_core: &mut Core, _reserve: &Reserve, _now: Instant) -> Vec<Effect> {
    // R1.9: end_choice here (task 9a) - a reserve that books fresh cards ends every
    // pick whose placement touches them (`serve/router.py` L1012-1014).
    // owned by tasks 9a and 9b (plan §6)
    Vec::new()
}

/// Cards given back (rule R2.6): the reap first, then the release, a partial
/// release keeping the rest.
///
/// Owned by task 9d (`docs/plan.md` §6).
pub fn on_release(_core: &mut Core, _release: &Release, _now: Instant) -> Vec<Effect> {
    // owned by task 9d (plan §6)
    Vec::new()
}

/// A holder's process was observed gone (rule R2.7): every hold of that
/// identity is released `reaped`, through the release path so a dead holder's
/// whole cards go.
///
/// Owned by task 9d (`docs/plan.md` §6).
pub fn on_holder_exited(
    _core: &mut Core,
    _identity: flowtilla_hw::hardware::PidIdentity,
    _now: Instant,
) -> Vec<Effect> {
    // owned by task 9d (plan §6)
    Vec::new()
}

/// A holder's pid liveness was read (rule R2.2 step 6, 9d pid reuse): a reserve
/// checks its pid before it books, and a hold whose pid is gone is reaped.
///
/// Owned by task 9a for the reserve check and task 9d for the reap
/// (`docs/plan.md` §6).
pub fn on_pid_liveness(
    _core: &mut Core,
    _identity: flowtilla_hw::hardware::PidIdentity,
    _alive: bool,
    _now: Instant,
) -> Vec<Effect> {
    // owned by tasks 9a and 9d (plan §6)
    Vec::new()
}

/// A process was observed gone (rule R2.7): a hold of that pid is released
/// `reaped` through the release path, so a dead holder's whole cards go.
///
/// Owned by task 9d (`docs/plan.md` §6).
pub fn on_process_exited(_core: &mut Core, _pid: u32, _generation: Generation, _now: Instant) -> Vec<Effect> {
    // owned by task 9d (plan §6)
    Vec::new()
}

/// The core's deadline (rules R2.3, R2.5): the holds with a pid are reaped, and
/// a reserve whose `HOLD_ANSWER_S` ran out answers `pending`.
///
/// Owned by tasks 9b and 9d (`docs/plan.md` §6).
pub fn on_tick(_core: &mut Core, _now: Instant) -> Vec<Effect> {
    // owned by tasks 9b and 9d (plan §6)
    Vec::new()
}
