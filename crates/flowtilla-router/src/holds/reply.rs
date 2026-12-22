//! The awaited answers: the reserve POST waits on its holds and answers once
//! they move or its window runs out (rule R2.5).
//!
//! Python: `Router._await_hold` (`serve/router.py` L1053-1080): the POST polls
//! for `HOLD_ANSWER_S` until every hold is resident, any is terminal, or the
//! server stops; the answer is made from the holds' states - the first
//! `failed` names its reason, a `released`/`reaped` names the state it ended
//! in, all resident and every card stood for is `ok`, all resident without is
//! `released`, anything else after the second is `pending`. At Core level the
//! poll is a pending reply keyed by the reserve's turn: [`settle`] answers it
//! on the first hold transition and [`on_tick`] when the window runs out.

use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use crate::bounds::HOLD_ANSWER_S;
use crate::core::state::{Core, PendingReply};
use crate::core::types::{Card, Effect, HoldId, HoldState, Reply, ReserveAnswer, TurnId};

/// The answer window of rule R2.5, from the moment the reserve books.
pub(crate) fn answer_window() -> Duration {
    HOLD_ANSWER_S
}

/// Arm the core's next deadline for the answer window: the actor sends the
/// `Tick` there and [`on_tick`] answers what ran out.
pub(crate) fn arm(core: &mut Core, now: Instant, deadline: Instant) {
    core.next_deadline = Some(match core.next_deadline {
        // A deadline that has already passed will never come (design.md §4.1,
        // M9): the window re-arms instead of keeping it.
        Some(at) if at > now => at.min(deadline),
        _ => deadline,
    });
}

/// Answer every pending reserve whose holds moved (rule R2.5): the first
/// `failed` or terminal hold decides, and a `failed`/`released` answer takes
/// the hold the reserve booked with it (R2.2 step 11: a reserve that answers
/// 409 books nothing). Loops: releasing the booked hold of one reserve can
/// answer another one, and a hold is only ever taken out of the books after
/// every reserve that waits on it has been answered (invariant I: a pending
/// reply must still see a standing hold).
pub(crate) fn settle(core: &mut Core) -> Vec<Effect> {
    let mut effects = Vec::new();
    loop {
        let waiting: Vec<(TurnId, PendingReply)> = core
            .pending
            .iter()
            .map(|(turn, entry)| (*turn, entry.clone()))
            .collect();
        let mut answered = false;
        for (turn, pending) in waiting {
            let Some(answer) = decide(core, &pending) else {
                continue;
            };
            core.pending.remove(&turn);
            // The answer names the hold it is about: the booked one, or - for a
            // repeat, which booked nothing and parks on its pid's reading - the
            // first of the covering holds it waits on.
            let Some(named) = pending.holds.first().copied() else {
                continue;
            };
            let terminal_answer = matches!(answer, ReserveAnswer::Failed(_) | ReserveAnswer::Released(_));
            effects.push(Effect::Reply(Reply::Reserved {
                turn,
                hold: named,
                answer,
            }));
            answered = true;
            if terminal_answer {
                // A `failed`/`released` answer releases the booked hold, a
                // no-op if it is the terminal one itself (R2.2 step 11: a
                // reserve that answers 409 books nothing; a repeat, which
                // booked nothing, releases nothing).
                release_booked(core, &pending);
            }
        }
        crate::holds::state::finalize(core);
        if !answered {
            break;
        }
    }
    effects
}

/// The rule's decision for one waiting reserve, in the answer precedence of
/// R2.5: any `failed` first, any `released`/`reaped` next, then the resident
/// half. `None` while the holds are all live and not every one is resident:
/// the answer is not due yet.
fn decide(core: &Core, pending: &PendingReply) -> Option<ReserveAnswer> {
    // A waiting placed reserve has booked nothing yet (P6.10 slice 1): it
    // is not ok, and only its answer window makes it `pending`.
    if pending.holds.is_empty() {
        return None;
    }
    for id in &pending.holds {
        match core.holds.get(id) {
            // A hold leaves the map only after the settle that answered every
            // reserve waiting on it; seeing it gone means it went terminal.
            None => return Some(ReserveAnswer::Released("released".to_string())),
            Some(hold) => match &hold.state {
                HoldState::Failed { reason } => return Some(ReserveAnswer::Failed(reason.clone())),
                HoldState::Released => return Some(ReserveAnswer::Released("released".to_string())),
                HoldState::Reaped => return Some(ReserveAnswer::Released("reaped".to_string())),
                HoldState::Booked | HoldState::Draining | HoldState::Resident => {}
            },
        }
    }
    // The resident half of the rule needs a hold that landed; the drain that
    // lands it is task 9b, and this is where its answer comes from.
    if !pending
        .holds
        .iter()
        .all(|id| core.holds.get(id).is_some_and(|hold| hold.state == HoldState::Resident))
    {
        return None;
    }
    let stood: BTreeSet<Card> = core
        .holds
        .values()
        .filter(|hold| hold.state == HoldState::Resident && hold.holder == pending.holder)
        .flat_map(|hold| hold.cards.iter().copied())
        .collect();
    if pending.cards.iter().any(|card| !stood.contains(card)) {
        Some(ReserveAnswer::Released("a requested card was released".to_string()))
    } else {
        Some(ReserveAnswer::Ok)
    }
}

/// The core's deadline (rules R2.3, R2.5): the terminal states answer first
/// (a reap hook joins here with task 9d), then the windows that ran out
/// answer `pending` (202).
pub(crate) fn on_tick(core: &mut Core, now: Instant) -> Vec<Effect> {
    let mut effects = settle(core);
    let due: Vec<TurnId> = core
        .pending
        .iter()
        .filter(|(_, entry)| entry.deadline <= now)
        .map(|(turn, _)| *turn)
        .collect();
    for turn in due {
        if let Some(pending) = core.pending.remove(&turn) {
            let answer = decide(core, &pending).unwrap_or(ReserveAnswer::Pending);
            // A waiting placed reserve names no hold yet (P6.10 slice 1).
            let named = pending.holds.first().copied().unwrap_or(NO_HOLD);
            let released = matches!(answer, ReserveAnswer::Failed(_) | ReserveAnswer::Released(_));
            effects.push(Effect::Reply(Reply::Reserved {
                turn,
                hold: named,
                answer,
            }));
            if released {
                release_booked(core, &pending);
                crate::holds::state::finalize(core);
            }
        }
    }
    effects
}

/// The answer's `failed`/`released` shape releases the hold the reserve booked
/// (R2.2 step 11: a reserve that answers 409 books nothing), a no-op when the
/// hold that went terminal is that one. A repeat booked nothing - it parks on
/// its pid's reading over holds the earlier bookings made (`booking.rs`'s repeat
/// branch) - so a `failed`/`released` answer for it frees nothing.
fn release_booked(core: &mut Core, pending: &PendingReply) {
    if let Some(booked) = pending.booked {
        let _ = crate::holds::state::move_state(core, booked, HoldState::Released, None);
    }
}

/// The id a refusal answers with when nothing stands: 0, which no counter
/// ever hands out (types.rs: ids start at 1, 0 stays "none").
pub(crate) const NO_HOLD: HoldId = HoldId(0);
