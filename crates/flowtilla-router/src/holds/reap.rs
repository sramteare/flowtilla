//! Reaping: the hold whose holder's process is gone (rule R2.7).
//!
//! Python: `Router._reap_holds` (`serve/router.py` L1158-1169): every hold of
//! a pid that no longer runs is released `reaped` through `_release_holds`,
//! so the dead holder's WHOLE cards go, and every card logs its going. The
//! Python calls the reap from the reads and the worker's pass; the Core has
//! no synchronous reading, so the reap rides the reports (rule R2.7's Rust
//! shape): [`crate::core::types::Event::HolderExited`] carries the identity a
//! watched process died under and [`crate::core::types::Event::PidLiveness`]
//! the answer of one probe. The actor's watcher sends them within
//! `HOLD_BEAT_S` of the exit, which is where the Python's pass beat noticed.
//!
//! Identity, not just pid (M2, R2.2 step 3): a hold records the pid's start
//! time when a reading confirms it, and `start_time_ticks` 0 is "not read
//! yet". A report matches a hold when it names the same pid and either the
//! start time the hold carries or none: a verified hold only dies with its
//! own process - a pid reused is a different process - while a hold the
//! probe never confirmed can only be judged by the pid itself, which is
//! exactly what the Python's `psutil.pid_exists` judged.

use flowtilla_hw::hardware::PidIdentity;

use crate::core::state::Core;
use crate::core::types::{Effect, HoldId, HoldState};

/// The start time of a pid that is alive but cannot be read - no seam, a reader
/// error, or the probe's bound running out (`_holder_alive`'s `OSError` arm,
/// `serve/router.py` L147-152, which leaves the reservation alone). It is a real
/// process, but no start time can confirm it, so it is neither the "none" of
/// `start_time_ticks` 0 (a pid still waiting for its first reading) nor a
/// verified start time. A non-zero marker lets the drain gate
/// (`schedule::hold_drain`, R2.2 step 6) open for it - the Python never gates
/// the drain on the pid at all (`serve/router.py` 1400-1416) - while
/// [`identity_matches`] treats it as unverifiable: it is reaped only when the
/// reader can no longer find the pid, never on a start-time change it could not
/// read in the first place (the review's MEDIUM 3).
pub(crate) const UNVERIFIABLE_START: u64 = u64::MAX;

/// Whether `start_time_ticks` is the unverifiable marker rather than a read or
/// "none" start time.
#[must_use]
pub(crate) fn is_unverifiable(start_time_ticks: u64) -> bool {
    start_time_ticks == UNVERIFIABLE_START
}

/// Whether a reading or a death report of `reading` names the process the
/// hold stamped as `recorded` (M2: start time 0 is "none", recorded or read,
/// and an unverifiable marker matches its pid without judging the start time).
#[must_use]
pub(crate) fn identity_matches(recorded: PidIdentity, reading: PidIdentity) -> bool {
    recorded.pid == reading.pid
        && (recorded.start_time_ticks == 0
            || reading.start_time_ticks == 0
            || is_unverifiable(recorded.start_time_ticks)
            || is_unverifiable(reading.start_time_ticks)
            || recorded.start_time_ticks == reading.start_time_ticks)
}

/// The holds `identity` stands as holder for, verified or not ([`identity_matches`]).
fn holds_of(core: &Core, identity: PidIdentity) -> Vec<HoldId> {
    core.holds
        .iter()
        .filter(|(_, hold)| hold.pid.is_some_and(|recorded| identity_matches(recorded, identity)))
        .map(|(id, _)| *id)
        .collect()
}

/// R2.7's `_reap_holds` for one dead identity: every hold of that process is
/// released `reaped` through the release path, so a dead holder's whole cards
/// go with it, and every card logs `card {c} released: holder {h} (pid {p})
/// has exited`. The move answers the reserves that waited on those holds
/// (R2.5: a `reaped` hold answers 409 `released` naming the reaping).
pub(crate) fn reap_identity(core: &mut Core, identity: PidIdentity) -> Vec<Effect> {
    let mut effects = Vec::new();
    for id in holds_of(core, identity) {
        // Re-read per hold: the settle of the first reap can end another
        // reserve, and a reserve that answers 409 takes its booked hold with
        // it (R2.2 step 11) - that hold is gone and not reaped twice.
        let Some(hold) = core.holds.get(&id) else {
            continue;
        };
        let holder = hold.holder.clone();
        let cards: Vec<_> = hold.cards.iter().copied().collect();
        // `_release_holds` logs per card; the books move once, per hold.
        let mut move_effects = Vec::new();
        let _ = crate::holds::state::hold_to(core, id, HoldState::Reaped, None, &mut move_effects);
        for card in cards {
            effects.push(Effect::Log {
                line: format!(
                    "card {card} released: holder {holder} (pid {}) has exited",
                    identity.pid
                ),
            });
        }
        effects.extend(move_effects);
    }
    effects
}
