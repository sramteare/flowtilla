//! The co-resident half of the scheduling rules (task 5c): the admission rule
//! with `co-resident` on (T4), the one rule that admits a turn beside the
//! residents (T5), the non-resident models queued before a turn (T6), the olds a
//! head swaps out (S5) and the model that loads beside the residents (T14).
//!
//! Every function here is a pure read of the core: the grants they lead to are
//! [`super::grant`]'s, the swap that opens is [`super::swap`]'s and the worker
//! pass that calls them stays in [`super`]. So this module reaches the core and
//! the card choice and nothing else, and the module graph stays acyclic (task
//! M-B2 item 5's rule: a submodule never reaches back up into the root).
//!
//! With `co-resident` off none of it is read. T3's `admit` and T13 step 7 are
//! then the whole of the worker pass, and a pass behaves exactly as it did before
//! task 5c (`CoResidentOff::test_b_ends_a_as_today`).

use crate::choice;
use crate::core::state::{Core, ReplaceKind};
use crate::core::types::ModelId;

/// Whether a new turn for `model` goes now instead of waiting, with
/// `co-resident` on (T4).
///
/// Rule T4, `docs/design-rules-scheduling.md` §1: false when `model` already has
/// a queued turn, whose older turns go first; else [`may_grant`] against the
/// non-resident models the queue holds. With no turn of its own queued that list
/// is [`waiting_before`]'s, and [`may_grant`] only asks whether any of them
/// conflicts, so the two read the same.
///
/// Tests: `CoResident::test_a_new_turn_does_not_pass_the_one_already_queued_for_its_model`,
/// `CoResident::test_a_resident_keeps_answering_while_another_loads`,
/// `CoResident::test_a_held_turn_goes_once_the_model_blocking_it_leaves_the_queue`.
pub(crate) fn admit_co(core: &Core, model: ModelId) -> bool {
    if core
        .queue
        .iter()
        .any(|turn| core.turns.get(turn).is_some_and(|entry| entry.model == model))
    {
        return false;
    }
    may_grant(core, model, &waiting_before(core, model))
}

/// The one rule for admitting a turn with `co-resident` on (T5).
///
/// Rule T5, `docs/design-rules-scheduling.md` §1: false when `model` is not
/// resident, is the one being unloaded, or is draining to re-place (P6.7
/// extension: its running turns finish, its queued turns wait, and no new
/// turn is granted meanwhile); false when a swap is under way and
/// `model` is one of its olds; else true when no model of `waiting_before` - the
/// non-resident ones queued before this turn, a queued `CardHold` among them, which
/// is never resident until it has loaded - conflicts with `model` (S6's cards,
/// read through [`choice::conflicts`]).
///
/// Tests: `CoResident::test_a_queued_model_conflicting_with_two_residents_blocks_their_new_requests`,
/// `CoResident::test_a_new_turn_for_an_outgoing_model_is_not_granted_while_it_ends`,
/// `CoResident::test_a_model_being_unloaded_gets_no_turn_when_a_load_beside_ends`.
pub(crate) fn may_grant(core: &Core, model: ModelId, waiting_before: &[ModelId]) -> bool {
    if !core.residents.contains(&model)
        || core.unloading == Some(model)
        || core.replacing.get(&model) == Some(&ReplaceKind::Drain)
    {
        return false;
    }
    if core.swap.as_ref().is_some_and(|swap| swap.olds.contains(&model)) {
        return false;
    }
    // P6.10 slice 2a: a waiting service never holds a resident's turns back (it
    // waits for a free, shared or all-idle card instead of draining a busy one).
    !waiting_before
        .iter()
        .filter(|earlier| !choice::is_service(core, **earlier))
        .any(|earlier| choice::conflicts(core, model, *earlier))
}

/// The non-resident models queued before `head`'s first turn (rule T6), each
/// taken once and in the order it came; every non-resident one when `head` has no
/// turn queued, which is what a read made outside the queue asks for.
///
/// Rule T6, `docs/design-rules-scheduling.md` §1 (`serve/router.py` L405-414).
/// [`super::swap`] reads it so that a load starts on a placement no model queued
/// ahead of it needs, and [`admit_co`] so that a turn is held behind exactly the
/// models that are ahead of it. A queued `CardHold` counts as a waiting model: it
/// is never resident until it has loaded (T5).
pub(crate) fn waiting_before(core: &Core, head: ModelId) -> Vec<ModelId> {
    let mut before: Vec<ModelId> = Vec::new();
    for turn in core.queue.iter().filter_map(|id| core.turns.get(id)) {
        if turn.model == head {
            break;
        }
        if !core.residents.contains(&turn.model) && !before.contains(&turn.model) {
            before.push(turn.model);
        }
    }
    before
}

/// The residents `head` swaps out (rule S5): every one that conflicts with `head`,
/// in residents order, and no `CardHold` - a hold is not swapped out, it is not an
/// old.
///
/// Rule S5, `docs/design-rules-scheduling.md` §1. The worker pass starts the swap
/// only when none of them has a running turn (T13 step 5d), the new arrivals of
/// the olds queue behind the head (T4, T5), and the turns of the olds queued
/// behind it go after it, so the old reloads.
///
/// Tests: `CoResident::test_a_queued_model_conflicting_with_two_residents_blocks_their_new_requests`,
/// `CoResident::test_a_model_that_shares_a_card_waits_for_the_running_reply_then_swaps`.
pub(crate) fn olds(core: &Core, head: ModelId) -> Vec<ModelId> {
    core.residents
        .iter()
        .copied()
        .filter(|old| choice::conflicts(core, head, *old))
        .filter(|old| !is_hold(core, *old))
        .collect()
}

/// The first queued model that can load beside the residents (rule T14).
///
/// Rule T14, `docs/design-rules-scheduling.md` §1 (`serve/router.py` L1294-1307):
/// walk the queue with `taken = []`; skip a turn whose model is resident or has
/// nowhere to load (`choice::nowhere`, R1.10); a model that conflicts with no
/// resident and with no model of `taken` is returned, and any other is added to
/// `taken` - the blocked head is the first one taken, so a model that loads
/// beside never takes a card an earlier waiter needs. `None` when the queue holds
/// none, which leaves the worker waiting for the old's reply to end (T13 step
/// 5e).
///
/// Tests: `CoResident::test_a_model_with_free_cards_loads_while_another_waits_for_a_busy_one`,
/// `CoResident::test_a_model_that_loaded_beside_serves_the_request_that_made_it_load`,
/// `CoResident::test_a_model_does_not_load_beside_onto_a_card_an_earlier_waiter_needs`.
pub(crate) fn load_beside(core: &Core) -> Option<ModelId> {
    let mut taken: Vec<ModelId> = Vec::new();
    for turn in core.queue.iter().filter_map(|id| core.turns.get(id)) {
        let model = turn.model;
        if core.residents.contains(&model) || choice::nowhere(core, model).is_some() {
            continue;
        }
        // P6.10 slice 2a: a waiting service has no cards to claim and never evicts a
        // busy model, so it neither loads here nor blocks the models queued behind it.
        if choice::is_service(core, model) && choice::service_waits(core, model, &waiting_before(core, model)) {
            continue;
        }
        let free = !core
            .residents
            .iter()
            .any(|resident| choice::conflicts(core, model, *resident));
        if free && !taken.iter().any(|other| choice::conflicts(core, model, *other)) {
            return Some(model);
        }
        taken.push(model);
    }
    None
}

/// Whether `model` is the stand-in of a hold rather than a model (R2.1): its id
/// is in `residents` and in its turn and it is not in `Core::models`.
pub(crate) fn is_hold(core: &Core, model: ModelId) -> bool {
    core.holds.values().any(|hold| hold.model == model)
}
