//! The failure half of the worker pass, split out of `schedule` (task M-B2
//! item 5): the swap under way goes to `Failing` when one of its ops fails
//! (S1's exception path), and a batch of queued turns is failed with its error
//! (F4's `_fail_batch` - the refusal of a load that cannot start, and of a head
//! with nowhere to load, R1.10).
//!
//! The failure transaction's batch half - F1 failing the refused batch and
//! cleaning the swap up - is task 5e's (`docs/plan.md` §6); the record and the
//! error it keeps are what that cleanup reads.

use crate::choice;
use crate::core::state::Core;
use crate::core::types::{Effect, ModelId, Outcome, ReplicaId, Reply, SwapPhase, TurnId, TurnState};

/// The swap under way goes to [`SwapPhase::Failing`] when an op of it failed
/// (S1's exception path, `serve/router.py` L1497-1523). The error is kept so F1
/// can fail the batch with it once the cleanup is done (task 5e), and the swap
/// stays `Failing` rather than being dropped: its olds and its target are still
/// standing until that cleanup runs, and the worker pass makes no decision while
/// a swap is under way (T13's preamble).
///
/// An op belongs to the swap when it runs on the target's engine or on one of
/// the olds'; an op of no swap under way fails nothing here.
pub(crate) fn fail_swap(core: &mut Core, target: ReplicaId, error: &Outcome) {
    let Some(model) = core.replicas.get(&target).map(|entry| entry.model) else {
        return;
    };
    let Some(swap) = &mut core.swap else {
        return;
    };
    if swap.target != model && !swap.olds.contains(&model) {
        return;
    }
    if matches!(swap.phase, SwapPhase::Failing { .. }) {
        return;
    }
    swap.phase = SwapPhase::Failing { error: error.clone() };
}

/// Fail every queued turn of `model` with `error` and remove it (rule F4
/// `_fail_batch`): the refusal of a load that cannot start, and of a head with
/// nowhere to load (R1.10). A pick the model holds and nothing of it runs must not
/// outlive the refusal (R1.9's `_fail_batch` point, `serve/router.py` L1313-1314).
pub(crate) fn fail_batch(core: &mut Core, model: ModelId, error: &Outcome) -> Vec<Effect> {
    let queued: Vec<TurnId> = core
        .queue
        .iter()
        .copied()
        .filter(|turn| core.turns.get(turn).is_some_and(|entry| entry.model == model))
        .collect();
    let mut effects = Vec::new();
    for turn in queued {
        core.queue.retain(|kept| *kept != turn);
        if let Some(entry) = core.turns.get_mut(&turn) {
            entry.state = TurnState::Failed;
            entry.error = Some(error.clone());
        }
        effects.push(Effect::Reply(Reply::Failed {
            turn,
            error: error.clone(),
        }));
    }
    // R1.9: the batch is over and nothing of the model runs, so its pick ends.
    if core.choice.contains_key(&model) && core.running_by.get(&model).copied().is_none_or(|count| count == 0) {
        choice::end_choice(core, model);
    }
    effects
}
