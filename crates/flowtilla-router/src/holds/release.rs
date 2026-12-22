//! Cards given back (rule R2.6): a holder that names another's card frees
//! nothing, and a partial release leaves a multi-card hold on the cards it
//! keeps.
//!
//! Python: `Router.cards` release half and `_release_holds`
//! (`serve/router.py` L1036-1095). No co-resident check on release; the reap
//! that opens the Python path rides the liveness events at Core level (task
//! 9d). A release answers one step: `Reply::Released` with the named cards,
//! `held_by` naming the other holder when the release was refused.

use std::collections::BTreeSet;
use std::time::Instant;

use crate::core::state::Core;
use crate::core::types::{Card, Effect, HoldId, HoldState, Outcome, Release, Reply};
use crate::holds::state::hold_to;

/// The message the Python raises for a holder that is not a name (R2.6).
///
/// Python: `serve/router.py` L1041.
const BAD_HOLDER: &str = "\"holder\": the name of the work that takes the cards";

/// A placed hold whose `max` bound ran out (P6.10 slice 1): released
/// through the same single setter, with the reason recorded on every
/// card it stood for. Nothing is killed.
pub(crate) fn release_expired(core: &mut Core, id: HoldId) -> Vec<Effect> {
    let Some(cards) = core.holds.get(&id).map(|hold| hold.cards.clone()) else {
        return Vec::new();
    };
    let reason = "the hold ran past its max-s";
    let mut effects = Vec::new();
    let _ = hold_to(core, id, HoldState::Released, Some(reason.to_string()), &mut effects);
    for card in &cards {
        core.card_errors.insert(*card, reason.to_string());
    }
    effects
}

/// Cards given back (rule R2.6).
pub(crate) fn release(core: &mut Core, release: &Release, _now: Instant) -> Vec<Effect> {
    let wanted: BTreeSet<Card> = release.cards.iter().copied().collect();
    let named = release.holder.as_deref().map(str::trim);
    if let Some(name) = named {
        if name.is_empty() {
            // A holder that is not a name is the HTTP layer's 400 (6b): the
            // Core event's holder field is typed. The core keeps the safe
            // side: nothing is freed and the answer is an error.
            return vec![Effect::Reply(Reply::Error {
                error: Outcome::GpuBusy {
                    message: BAD_HOLDER.to_string(),
                    engine_refused: false,
                },
            })];
        }
        // A release naming a holder frees only holds of that holder: a named
        // card another holder stands for refuses the release and frees
        // nothing.
        let other = core.holds.iter().find_map(|(_, hold)| {
            (!hold.cards.is_disjoint(&wanted) && hold.holder != name).then(|| hold.holder.clone())
        });
        if let Some(other) = other {
            return vec![Effect::Reply(Reply::Released {
                cards: release.cards.clone(),
                held_by: Some(other),
            })];
        }
    }
    // `_release_holds`: a hold not touching the named cards is untouched, a
    // hold losing some cards keeps the rest (state unchanged, nothing
    // drained), a hold losing all of them goes. A booked or draining hold is
    // thereby cancelled; a release never clears `card_errors`.
    let mut effects = Vec::new();
    let ids: Vec<_> = core.holds.keys().copied().collect();
    for id in ids {
        let Some(hold) = core.holds.get(&id) else {
            continue;
        };
        if hold.cards.is_disjoint(&wanted) {
            continue;
        }
        let left: BTreeSet<Card> = hold.cards.difference(&wanted).copied().collect();
        if !left.is_empty() {
            if let Some(hold) = core.holds.get_mut(&id) {
                hold.cards = left;
            }
            continue;
        }
        let _ = hold_to(core, id, HoldState::Released, None, &mut effects);
    }
    effects.push(Effect::Reply(Reply::Released {
        cards: release.cards.clone(),
        held_by: None,
    }));
    effects
}
