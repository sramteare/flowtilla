//! The grant half of the worker pass, split out of `schedule` (task M-B2 item
//! 5): the turn a `Join` takes (T1), the refusal at join (T2 steps 1-2), the
//! admission that decides a turn goes now or waits (T3), and the grant itself -
//! a turn runs on its model's first resident engine and the running totals take
//! it (T7), a whole batch of a current model's queued turns going at once (T8).
//!
//! The swap the queue head opens when its model is not current (S2) and the
//! failure of a batch (F4) are [`super::swap`] and [`super::fail`]; the worker
//! pass that decides between them stays in `schedule`.

use std::time::Instant;

use crate::core::state::Core;
use crate::core::transitions::replica_generation;
use crate::core::types::{
    Effect, Generation, Join, ModelId, Outcome, ReplicaId, ReplicaState, Reply, Turn, TurnId, TurnKind, TurnState,
};

/// The turn a `Join` takes (T1): its model, what it is for and whether it
/// counts, in the state the rule puts it.
pub(crate) fn turn_of(join: &Join, state: TurnState) -> Turn {
    Turn {
        model: join.model,
        kind: TurnKind::Request,
        holds: join.holds,
        own_generation: join.own_generation,
        state,
        error: None,
        session: join.session,
        prefix: join.prefix.clone(),
    }
}

/// A turn refused at join (T2 steps 1 and 2): it is recorded failed with its
/// error and the handler is told why, and no engine starts for it.
pub(crate) fn refused(core: &mut Core, join: &Join, error: Outcome) -> Vec<Effect> {
    let mut turn = turn_of(join, TurnState::Failed);
    turn.error = Some(error.clone());
    core.turns.insert(join.turn, turn);
    vec![Effect::Reply(Reply::Failed { turn: join.turn, error })]
}

/// Whether a new turn for `model` goes now instead of waiting (T3).
///
/// Rule T3: granted at once iff its model is current, no swap is under way,
/// nothing is being unloaded and the queue is empty - any queued turn of any
/// model makes every arrival queue behind it. Rule T4 (co-resident on) is task
/// 5c's; until then a co-resident core queues every arrival, the safe side.
pub(crate) fn admit(core: &Core, model: ModelId) -> bool {
    if core.config.co_resident {
        return false;
    }
    core.current == Some(model) && core.swap.is_none() && core.unloading.is_none() && core.queue.is_empty()
}

/// Grant one turn (rule T7): it runs on its model's first resident engine, at
/// the generation that engine is at, and the running totals take it when it
/// holds.
///
/// Rule T7, `docs/design-rules-scheduling.md` §1. Rule P2's pool replica choice
/// is task 5d's, so a pool turn goes to its primary until then. The grant also
/// stamps the model's `last_request_at` (rule F10 reads it for the idle bound)
/// and clears a refused idle sleep's `sleep_refused_at` (F10: the next request
/// re-bases the idle bound, so a refusal stands no further), and counts a
/// generation request in `in_flight` (P2 step 5; the invariant checks the
/// counter against the granted turns, M9, and the leave takes it back). `None`
/// where the model has no resident engine, which is a model that has not
/// loaded (T12).
pub(crate) fn grant(core: &mut Core, turn: TurnId, now: Instant) -> Option<Effect> {
    let (model, holds, own_generation) = {
        let entry = core.turns.get(&turn)?;
        (entry.model, entry.holds, entry.own_generation)
    };
    let (replica, generation) = grantable_replica(core, model)?;
    if let Some(entry) = core.turns.get_mut(&turn) {
        entry.state = TurnState::Running { replica, generation };
    }
    let held = u64::from(holds);
    core.running += held;
    *core.running_by.entry(model).or_default() += held;
    if own_generation {
        *core.in_flight.entry(replica).or_default() += 1;
    }
    if let Some(entry) = core.models.get_mut(&model) {
        entry.last_request_at = Some(now);
        entry.sleep_refused_at = None;
    }
    Some(Effect::Reply(Reply::Granted { turn, replica }))
}

/// The engine a grant goes to (T7, P1): the model's first one that is resident,
/// with the generation it is at, so the grant never names a stale one.
fn grantable_replica(core: &Core, model: ModelId) -> Option<(ReplicaId, Generation)> {
    let entry = core.models.get(&model)?;
    entry.replicas.iter().find_map(|replica| {
        let state = &core.replicas.get(replica)?.state;
        if !matches!(state, ReplicaState::Resident { .. }) {
            return None;
        }
        Some((*replica, replica_generation(state)?))
    })
}

/// Every queued turn of `model`, in queue order, is removed and granted (T8),
/// the ones queued behind another model included; this is what makes mixed
/// traffic swap once per batch instead of once per request (S4).
///
/// Returns how many went. A turn whose model has no resident engine stays
/// queued and stops the batch, so the pass ends in a wait instead of spinning.
pub(crate) fn grant_batch(core: &mut Core, model: ModelId, now: Instant, effects: &mut Vec<Effect>) -> usize {
    let queued: Vec<TurnId> = core
        .queue
        .iter()
        .copied()
        .filter(|turn| core.turns.get(turn).is_some_and(|entry| entry.model == model))
        .collect();
    let mut granted = 0;
    for turn in queued {
        let Some(effect) = grant(core, turn, now) else {
            break;
        };
        core.queue.retain(|kept| *kept != turn);
        effects.push(effect);
        granted += 1;
    }
    granted
}
