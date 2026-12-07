//! Card holds: booking, the Booked/Draining/Resident state machine, the drain
//! bound, replies and reap (single source, `docs/plan.md` §3, tasks 9a–9d).
//!
//! The booking half (task 9a) lives in [`booking`] (rule R2.2, with the
//! liveness input of R2.2 step 6), the hold states and their single setter in
//! [`state`] (R2.1), the awaited answers in [`reply`] (R2.5) and the release
//! in [`release`] (R2.6). The drain (R2.4) is task 9b and the reap of a gone
//! holder (R2.7) task 9d: the hooks are named where they belong.

mod booking;
mod release;
mod reply;
mod state;

use std::time::Instant;

use flowtilla_hw::hardware::PidIdentity;

use crate::core::state::Core;
use crate::core::types::{Effect, Generation, Release, Reserve};

pub use state::{hold_to, IllegalHoldMove};

/// A card reservation (rule R2.2): the checks in order, then the hold, its
/// preload turn and the picks on its cards.
///
/// Owned by task 9a for the booking checks (rule R2.2) and task 9b for the
/// states the drain moves through (`docs/plan.md` §6).
pub fn on_reserve(core: &mut Core, reserve: &Reserve, now: Instant) -> Vec<Effect> {
    // R1.9 is wired inside the booking, not here: `book` knows which cards are
    // fresh, and `booking::end_picks` ends every pick whose placement touches
    // one through `choice::end_choice` (`serve/router.py` L1012-1014). A pick
    // on a held card therefore cannot outlive the reserve that took it.
    booking::reserve(core, reserve, now)
}

/// Cards given back (rule R2.6): the reap first (task 9d: at Core level it
/// rides the liveness events), then the release, a partial release keeping
/// the rest.
///
/// Owned by task 9a (`docs/plan.md` §6).
pub fn on_release(core: &mut Core, release: &Release, now: Instant) -> Vec<Effect> {
    release::release(core, release, now)
}

/// A holder's process was observed gone (rule R2.7): every hold of that
/// identity is released `reaped`, through the release path so a dead holder's
/// whole cards go.
///
/// Owned by task 9d (`docs/plan.md` §6).
pub fn on_holder_exited(_core: &mut Core, _identity: PidIdentity, _now: Instant) -> Vec<Effect> {
    // owned by task 9d (plan §6): the reap through `_release_holds` (R2.7).
    Vec::new()
}

/// A holder's pid liveness was read (rule R2.2 step 6, 9d pid reuse): a reserve
/// checks its pid before it books, and a hold whose pid is gone is reaped.
///
/// Owned by task 9a for the reserve check (rule R2.2 step 6) and task 9d for
/// the reap (`docs/plan.md` §6).
pub fn on_pid_liveness(core: &mut Core, identity: PidIdentity, alive: bool, now: Instant) -> Vec<Effect> {
    booking::pid_liveness(core, identity, alive, now)
}

/// A process was observed gone (rule R2.7): a hold of that pid is released
/// `reaped` through the release path, so a dead holder's whole cards go.
///
/// Owned by task 9d (`docs/plan.md` §6).
pub fn on_process_exited(_core: &mut Core, _pid: u32, _generation: Generation, _now: Instant) -> Vec<Effect> {
    // owned by task 9d (plan §6)
    Vec::new()
}

/// The core's deadline (rules R2.3, R2.5): the holds with a pid are reaped
/// (task 9d), and a reserve whose `HOLD_ANSWER_S` ran out answers `pending`.
///
/// Owned by tasks 9a and 9b for the awaited answers (rule R2.5) and task 9d
/// for the reap (`docs/plan.md` §6).
pub fn on_tick(core: &mut Core, now: Instant) -> Vec<Effect> {
    reply::on_tick(core, now)
}
