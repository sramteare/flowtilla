//! Card holds: booking, the Booked/Draining/Resident state machine, the drain
//! bound, replies and reap (single source, `docs/plan.md` §3, tasks 9a–9d).
//!
//! The booking half (task 9a) lives in [`booking`] (rule R2.2, with the
//! liveness input of R2.2 step 6), the hold states and their single setter in
//! [`state`] (R2.1), the awaited answers in [`reply`] (R2.5) and the release
//! in [`release`] (R2.6). The drain (task 9b) is [`drain`] (rule R2.4, with the
//! hold's turn of R2.3) and the reap of a gone holder (R2.7) is [`reap`].

mod booking;
pub(crate) mod drain;
mod place;
mod reap;
mod release;
mod reply;
mod state;

pub(crate) use booking::replica_cannot_end;

/// The unreadable-pid marker: the actor's pid probe reports an alive-but-
/// unreadable process under it so the drain gate lets the hold through while
/// the reap still matches it by pid (`holds::reap`, R2.2 step 6, R2.7).
pub(crate) use reap::{is_unverifiable, UNVERIFIABLE_START};

use std::time::Instant;

use flowtilla_hw::hardware::PidIdentity;

use crate::core::state::Core;
use crate::core::types::{Effect, Generation, Place, Release, Reserve};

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

/// A placed reserve (P6.10 slice 1): the router chooses the cards, or the
/// place waits FIFO for eligible ones.
pub fn on_place(core: &mut Core, place: &Place, now: Instant) -> Vec<Effect> {
    place::on_place(core, place, now)
}

/// Try the front of the placed-reserve queue (P6.10 slice 1), after every
/// deciding event and on the tick.
pub(crate) fn place_step(core: &mut Core, now: Instant) -> Vec<Effect> {
    place::place_step(core, now)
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
/// whole cards go. The report carries the identity the process died under: a
/// pid reused by another process reaps nothing it did not stand for.
///
/// Owned by task 9d (`docs/plan.md` §6).
pub fn on_holder_exited(core: &mut Core, identity: PidIdentity, _now: Instant) -> Vec<Effect> {
    let mut effects = reap::reap_identity(core, identity);
    effects.extend(place::drop_pending_for_pid(core, identity));
    place::record_placed_turns(core, &effects);
    effects
}

/// A holder's pid liveness was read (rule R2.2 step 6, 9d pid reuse): a reserve
/// checks its pid before it books, and a hold whose pid is gone is reaped.
///
/// Owned by task 9a for the reserve check (rule R2.2 step 6) and task 9d for
/// the reap (`docs/plan.md` §6).
pub fn on_pid_liveness(core: &mut Core, identity: PidIdentity, alive: bool, now: Instant) -> Vec<Effect> {
    let mut effects = booking::pid_liveness(core, identity, alive, now);
    if !alive {
        effects.extend(place::drop_pending_for_pid(core, identity));
    }
    place::record_placed_turns(core, &effects);
    effects
}

/// A process was observed gone - the report of an ENGINE the router started,
/// whose generation is the registry's book (rule R2.7, task 12c's half of the
/// event): a holder's exit arrives as `HolderExited` or `PidLiveness` with
/// its identity, never by pid alone, because a
/// dead engine's pid tells nothing about the holder that once borrowed it.
///
/// Owned by task 9d, and a no-op by its decision (`docs/plan.md` §6).
pub fn on_process_exited(_core: &mut Core, _pid: u32, _generation: Generation, _now: Instant) -> Vec<Effect> {
    // 9d's decision: the reap rides the holder's own reports (R2.7), not the
    // engine's exit - reaping a hold on a bare pid is the pid reuse R2.7 and
    // M2 forbid.
    Vec::new()
}

/// The core's deadline (rules R2.3, R2.5): a reserve whose `HOLD_ANSWER_S`
/// ran out answers `pending`. The reap (R2.7) is not here: the Core has no
/// pid reading of its own, and the watcher's `HolderExited`/`PidLiveness`
/// events are what move the books (rule R2.7's Rust shape, task 9d).
///
/// Owned by tasks 9a and 9b for the awaited answers (rule R2.5).
pub fn on_tick(core: &mut Core, now: Instant) -> Vec<Effect> {
    let mut effects = reply::on_tick(core, now);
    effects.extend(place::expire_max_holds(core, now));
    effects.extend(place::place_step(core, now));
    effects
}
