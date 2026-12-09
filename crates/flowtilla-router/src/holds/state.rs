//! The one setter of a hold's state and the books a terminal move takes with
//! it (rule R2.1).
//!
//! Python: `Router._hold_to` (`serve/router.py` L1097-1123) and the
//! `_HOLD_ALLOWED` table (L49-56): from a terminal state every move is a
//! no-op (release and reap may race - the first wins), a move the table does
//! not list is refused with [`IllegalHoldMove`], and a terminal move does in
//! the same step: out of `holds`, its turn out of the queue and LEFT, out of
//! `residents`, `current` fixed, and for `failed` the reason stands on its
//! cards in `card_errors`.

use crate::core::state::Core;
use crate::core::transitions::{hold_is_terminal, hold_move_allowed};
use crate::core::types::{Effect, HoldId, HoldState};

/// A move the table does not list, which the Python raises as an
/// `AssertionError` (R2.1, pinned by
/// `CC:tr::CardHoldReview::test_an_illegal_hold_move_asserts`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IllegalHoldMove {
    /// The holder, to name the hold in the complaint.
    pub holder: String,
    /// The state it was in.
    pub from: HoldState,
    /// The state the caller asked for.
    pub to: HoldState,
}

/// The one setter of a hold's state (rule R2.1).
///
/// `Ok(true)` moved, `Ok(false)` when the hold is already terminal or gone
/// (the first terminal wins; the second move is a no-op, not an error),
/// `Err` for a move the table does not list - and then nothing moved. A
/// terminal move takes the books with it in the same step and answers the
/// reserves whose holds it ended, which go into `effects` (R2.5).
///
/// # Errors
///
/// [`IllegalHoldMove`] when the state table does not allow the move; nothing
/// moved then (R2.1).
pub fn hold_to(
    core: &mut Core,
    id: HoldId,
    to: HoldState,
    reason: Option<String>,
    effects: &mut Vec<Effect>,
) -> Result<bool, IllegalHoldMove> {
    let moved = move_state(core, id, to, reason)?;
    if moved {
        effects.extend(crate::holds::reply::settle(core));
        finalize(core);
    }
    Ok(moved)
}

/// The state move alone, before the books: the shared half of [`hold_to`] and
/// of the settle loop that releases a booked hold behind a failed or released
/// answer (R2.2 step 11).
pub(crate) fn move_state(
    core: &mut Core,
    id: HoldId,
    to: HoldState,
    reason: Option<String>,
) -> Result<bool, IllegalHoldMove> {
    let Some(hold) = core.holds.get(&id) else {
        return Ok(false); // gone with its terminal move: nothing left to move
    };
    if hold_is_terminal(&hold.state) {
        return Ok(false);
    }
    if !hold_move_allowed(&hold.state, &to) {
        return Err(IllegalHoldMove {
            holder: hold.holder.clone(),
            from: hold.state.clone(),
            to,
        });
    }
    if let Some(hold) = core.holds.get_mut(&id) {
        hold.state = to;
        hold.reason = reason;
    }
    Ok(true)
}

/// The books a terminal state takes with it (R2.1): out of `holds`, its turn
/// out of the queue and LEFT, out of `residents`, `current` fixed, and a
/// `failed` hold's reason on every card it stood for. Runs after the settle
/// has read the terminal states off the map, so a hold never leaves the books
/// unaccounted for.
pub(crate) fn finalize(core: &mut Core) {
    let gone: Vec<HoldId> = core
        .holds
        .iter()
        .filter(|(_, hold)| hold_is_terminal(&hold.state))
        .map(|(id, _)| *id)
        .collect();
    for id in gone {
        let Some(hold) = core.holds.remove(&id) else {
            continue;
        };
        if let Some(entry) = core.turns.get_mut(&hold.turn) {
            entry.state = crate::core::types::TurnState::Left;
        }
        core.queue.retain(|turn| *turn != hold.turn);
        let was_resident = core.residents.contains(&hold.model);
        if was_resident {
            core.residents.retain(|resident| *resident != hold.model);
            if core.current == Some(hold.model) {
                core.current = core.residents.last().copied();
            }
        }
        if let HoldState::Failed { reason } = &hold.state {
            for card in &hold.cards {
                core.card_errors.insert(*card, reason.clone());
            }
        }
    }
}
