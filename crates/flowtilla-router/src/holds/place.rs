//! Placed holds (P6.10 slice 1, beyond parity: Python has no counterpart):
//! a reserve that names only how many cards it needs. The router picks the
//! cards among free or idle-resident cards (`choice::pick_for_hold`), the
//! place waits FIFO when none qualify, and the booking that finally stands
//! goes through the existing `booking::reserve`, so the drain, the pid
//! probe, the replies and every R2.x rule stay as they are.

use std::collections::BTreeSet;
use std::time::Instant;

use flowtilla_hw::hardware::PidIdentity;

use crate::bounds::PLACE_WAIT_DEFAULT;
use crate::choice;
use crate::core::state::{Core, PendingPlace, PendingReply};
use crate::core::types::{Card, Effect, HoldId, Place, Reply, Reserve, ReserveAnswer};
use crate::holds::reply::{self, NO_HOLD};

/// The message for a placed reserve when the placed-holds option is off.
const PLACED_HOLDS_OFF: &str = "placed reserves need the placed-holds server option";

/// The message the Python raises when co-residency is off (R2.2 step 5).
const CO_RESIDENT: &str = "reserved cards need the co-resident server option";

/// The message the Python raises for a blank holder (R2.2 step 2).
const BAD_HOLDER: &str = "\"holder\": the name of the work that takes the cards";

/// The message the Python raises for a pid that is not a positive whole
/// number (R2.2 step 3).
const BAD_PID: &str = "\"pid\": the holder's process, a positive whole number";

/// The message for a placed reserve that asks for no cards.
const BAD_COUNT: &str = "\"count\": how many cards the placed reserve needs, a positive whole number";

/// A placed reserve: the refusals answer on the spot, the rest queues
/// FIFO and is tried at once.
pub(crate) fn on_place(core: &mut Core, place: &Place, now: Instant) -> Vec<Effect> {
    if !core.config.placed_holds {
        return refused(place.turn, PLACED_HOLDS_OFF);
    }
    if !core.config.co_resident {
        return refused(place.turn, CO_RESIDENT);
    }
    let name = place.holder.trim();
    if name.is_empty() {
        return refused(place.turn, BAD_HOLDER);
    }
    if place.count == 0 {
        return refused(place.turn, BAD_COUNT);
    }
    if place.pid == Some(0) {
        return refused(place.turn, BAD_PID);
    }
    let mut place = place.clone();
    let turn = place.turn;
    place.holder = name.to_string();
    let wait_until = match place.wait {
        Some(wait) => now + wait,
        None => now + PLACE_WAIT_DEFAULT,
    };
    core.place_errors.remove(name);
    core.pending_places.push_back(PendingPlace {
        place,
        since: now,
        wait_until,
    });
    // The turn waits as a reserve's does (R2.5): no hold stands yet, so
    // the pending reply names none until the booking books one.
    let deadline = now + reply::answer_window();
    core.pending.insert(
        turn,
        PendingReply {
            holds: Vec::new(),
            booked: None,
            cards: Vec::new(),
            holder: name.to_string(),
            deadline,
            stamped: Vec::new(),
        },
    );
    reply::arm(core, now, deadline);
    reply::arm(core, now, wait_until);
    place_step(core, now)
}

/// Try the front of the queue, FIFO, stopping at the first place that
/// cannot place (no overtaking): an expired front is removed with its
/// record and the next is tried, a placeable front books through
/// `booking::reserve` and the next is tried, an unplaceable front waits.
pub(crate) fn place_step(core: &mut Core, now: Instant) -> Vec<Effect> {
    let mut effects = Vec::new();
    loop {
        let Some(front) = core.pending_places.front().cloned() else {
            return effects;
        };
        if now >= front.wait_until {
            core.pending_places.pop_front();
            let holder = front.place.holder.trim().to_string();
            let reason = if front.place.wait.is_some() {
                "no free or idle card within wait-s".to_string()
            } else {
                "no free or idle card within the default wait bound".to_string()
            };
            core.place_errors.insert(holder, reason.clone());
            if core.pending.remove(&front.place.turn).is_some() {
                effects.push(Effect::Reply(Reply::Reserved {
                    turn: front.place.turn,
                    hold: NO_HOLD,
                    answer: ReserveAnswer::Held(reason),
                }));
            }
            continue;
        }
        let Some(cards) = choice::pick_for_hold(core, front.place.count) else {
            return effects;
        };
        core.pending_places.pop_front();
        let before: BTreeSet<HoldId> = core.holds.keys().copied().collect();
        let holder = front.place.holder.clone();
        let reserve = Reserve {
            cards: cards.iter().copied().collect(),
            holder: holder.clone(),
            pid: front.place.pid,
            turn: front.place.turn,
        };
        let booking_effects = super::booking::reserve(core, &reserve, now);
        let refusal = booking_effects.iter().find_map(|effect| match effect {
            Effect::Reply(Reply::Reserved { answer, .. }) => match answer {
                ReserveAnswer::ModelBusy { message } | ReserveAnswer::Invalid { message } => Some(message.clone()),
                ReserveAnswer::Failed(message) | ReserveAnswer::Released(message) | ReserveAnswer::Held(message) => {
                    Some(message.clone())
                }
                ReserveAnswer::Stuck(models) => Some(format!("models that cannot be ended: {}", models.join(", "))),
                ReserveAnswer::HeldPid(pid) => Some(format!("held by pid {pid}")),
                ReserveAnswer::Ok | ReserveAnswer::Pending => None,
            },
            Effect::Reply(_)
            | Effect::StartOp { .. }
            | Effect::Kill { .. }
            | Effect::PersistRamNeeds
            | Effect::ReadRam
            | Effect::PidProbe { .. }
            | Effect::ApplyVramReserve { .. }
            | Effect::RequestAccounted { .. }
            | Effect::TotalsReset { .. }
            | Effect::Log { .. } => None,
        });
        effects.extend(booking_effects);
        if let Some(message) = refusal {
            core.place_errors.insert(holder.clone(), message);
        }
        if let Some(max) = front.place.max {
            if let Some(id) = booked_hold(core, &before, &holder, &cards) {
                let until = now + max;
                if let Some(hold) = core.holds.get_mut(&id) {
                    hold.until = Some(until);
                }
                reply::arm(core, now, until);
            }
        }
    }
}

/// The hold the booking just made, by holder and cards, among the holds
/// that did not stand before it.
fn booked_hold(core: &Core, before: &BTreeSet<HoldId>, holder: &str, cards: &BTreeSet<Card>) -> Option<HoldId> {
    core.holds
        .iter()
        .filter(|(id, hold)| !before.contains(id) && hold.holder == holder.trim() && &hold.cards == cards)
        .map(|(id, _)| *id)
        .max()
}

/// A hold whose `until` has passed is released (P6.10 slice 1): through
/// the release path with its reason recorded on its cards, never a kill.
pub(crate) fn expire_max_holds(core: &mut Core, now: Instant) -> Vec<Effect> {
    let due: Vec<HoldId> = core
        .holds
        .iter()
        .filter(|(_, hold)| hold.until.is_some_and(|until| until <= now))
        .map(|(id, _)| *id)
        .collect();
    let mut effects = Vec::new();
    for id in due {
        effects.extend(super::release::release_expired(core, id));
    }
    effects
}

/// The holder's process was observed gone while a place waited: remove
/// every pending place of that pid, record it, and answer `Released`
/// where its turn is still awaiting.
pub(crate) fn drop_pending_for_pid(core: &mut Core, identity: PidIdentity) -> Vec<Effect> {
    let mut effects = Vec::new();
    let mut kept: std::collections::VecDeque<PendingPlace> = std::collections::VecDeque::new();
    while let Some(pending) = core.pending_places.pop_front() {
        if pending.place.pid.is_some_and(|pid| {
            super::reap::identity_matches(
                PidIdentity {
                    pid,
                    start_time_ticks: 0,
                },
                identity,
            )
        }) {
            let holder = pending.place.holder.trim().to_string();
            core.place_errors
                .insert(holder, "the holder exited while waiting".to_string());
            if core.pending.remove(&pending.place.turn).is_some() {
                effects.push(Effect::Reply(Reply::Reserved {
                    turn: pending.place.turn,
                    hold: NO_HOLD,
                    answer: ReserveAnswer::Released("the holder exited while waiting".to_string()),
                }));
            }
        } else {
            kept.push_back(pending);
        }
    }
    core.pending_places = kept;
    effects
}

/// The refusal's reply for a check that answers on the spot: nothing
/// stands for anything, so the reply names no hold.
fn refused(turn: crate::core::types::TurnId, message: &str) -> Vec<Effect> {
    vec![Effect::Reply(Reply::Reserved {
        turn,
        hold: NO_HOLD,
        answer: ReserveAnswer::Invalid {
            message: message.to_string(),
        },
    })]
}
