//! Ending a parked copy (rules R3.4, R3.6, R3.7) and the two commands that end
//! one without waking it: the unload (F10, P3) and the stop (F11).
//!
//! Python: `_evict` (`serve/router.py` L1572-1580), `_end_parked_on`
//! (L1582-1595), `_held_parked` / `_end_held_parked` (L423-427, L1597-1607),
//! `prune` (L1609-1615), `stop` (L756-786) and `unload` (L837-884).
//!
//! The Python holds `park_lock` across all of it and ends the engine inline; the
//! core is pure, so an ending is an `Effect::StartOp` of kind `Evict` the actor
//! runs and the books move with its answer (R3.4's shape: "cache entry removed in
//! the owner step that emits X `Evict{replica}`").

use std::collections::BTreeSet;
use std::time::Instant;

use crate::bounds::OP_DEADLINE;
use crate::choice;
use crate::core::state::Core;
use crate::core::types::{Card, Effect, Generation, ModelId, OpId, OpKind, OpResult, Outcome, ReplicaId, ReplicaState};
use crate::park::{answered_record, book, budget, gib, name};

/// R3.4's `_evict(svc, why)`: the books first, then the engine. The book leaves
/// in this step - the loops that name victims (`eviction_for`, `over_budget`,
/// `short_of_ram`) read the books, and a copy whose ending is under way is not
/// room any more - and the engine's ending is an op the actor runs; one that will
/// not end is logged and never raised (L1573-1579).
///
/// The replica leaves `Parked` for the state that carries an ending, because a
/// `Parked` replica with no book is the invariant `ParkedWithoutCacheEntry`
/// (R3.1, M9) and the book is gone by now.
pub fn evict(core: &mut Core, replica: ReplicaId, why: &str, now: Instant, effects: &mut Vec<Effect>) {
    budget(core);
    let model_name = name(core, replica);
    let Some(held) = core.cache.take(&replica) else {
        // Not parked: nothing to end and nothing to free (the Python's `take`
        // would raise; a copy that is not in the books is not ended twice).
        return;
    };
    let Some(state) = core.replicas.get(&replica).map(|entry| entry.state.clone()) else {
        return;
    };
    let generation = crate::core::transitions::replica_generation(&state).unwrap_or_else(|| core.next_generation());
    let pid = core.pids.get(&replica).and_then(|tree| tree.first().copied());
    let op = book(core, replica, OpKind::Evict, now + OP_DEADLINE, effects);
    if let Some(entry) = core.replicas.get_mut(&replica) {
        // The copy's placement goes with it: `Service.evict` ends with "its
        // placement is gone with it: the next load picks again" (`serve/router.py`
        // L789), and the engine is the actor's to kill from here.
        entry.state = ReplicaState::Unloading {
            op,
            placement: None,
            generation,
            pid,
        };
    }
    effects.push(Effect::Log {
        line: format!(
            "unparked {model_name}: {why}, {} freed, {} of {} parked",
            gib(held),
            gib(core.cache.total_mib()),
            gib(core.cache.budget_mib)
        ),
    });
}

/// The Evict op's answer (R3.4): the copy is gone, so the book - if a step before
/// this one left it - leaves with it and the replica stops claiming its cards. An
/// ending that failed is logged and never raised (L1575-1577): the copy is out of
/// the books either way, and the engine is the actor's to kill.
///
/// R3.7's seam, and why the pick ends here: `place()` ends a parked copy standing
/// on a card the router may not use and places the model again (`_pick`, so the
/// copy never wakes onto the held card), and the drain's step 1 (R2.4, R3.6) ends
/// the copies on a holder's cards. Either way the model is left with a pick naming
/// a placement nothing of it stands on and no turn of its own behind it - the
/// invariant `ChoiceWithoutWork` (I5). Re-running the placement would not help:
/// the pick it re-makes is the same standing pick. So the pick ends with the copy
/// that stood on it (R1.9: "the next pick chooses again"), and the model is placed
/// again by the `_pick` of its next turn, which is what R3.7 asks of it.
pub(crate) fn answered(
    core: &mut Core,
    op: OpId,
    result: Result<OpResult, Outcome>,
    now: Instant,
    effects: &mut Vec<Effect>,
) {
    budget(core);
    let Some((record, replica)) = answered_record(core, op) else {
        return;
    };
    let model = core.replicas.get(&replica).map(|entry| entry.model);
    // An error that arrived at or after the op's bound is the deadline sweep's,
    // not this handler's (the review's A-M1): `crate::core::dispatch`'s sweep
    // reports the overrun as the failed `OpDone` this handler is folding and then
    // owns the replica - it takes the op out of the table, puts the replica in the
    // state that names the process that survived and asks for the kill. Taking
    // the op out here and folding the state to `Cold` with it left the sweep's
    // `core.ops.remove` nothing to sweep, so a parked copy whose engine would not
    // end went `Cold` and its process kept the RAM it held for the life of the
    // server. The schedule owners keep the same bound guard
    // (`crate::schedule::on_op_done`'s and `crate::schedule::fail::unending_olds`'s
    // `record.deadline > now`).
    //
    // The books are this handler's either way: a copy the engine would not end is
    // out of the cache and off the pick, and `Unloading` carries the process, so
    // the sweep names it and kills it from the state left standing.
    let overran = result.is_err() && record.deadline <= now;
    if !overran {
        core.ops.remove(&op);
    }
    core.cache.take(&replica);
    if !overran {
        if let Some(entry) = core.replicas.get_mut(&replica) {
            entry.state = ReplicaState::Cold;
        }
    }
    if let Some(model) = model {
        choice::end_choice(core, model);
    }
    match result {
        Ok(OpResult::Done | OpResult::NotLoaded | OpResult::Already) => {}
        // The engine would not end: the log is the Python's warning (L1576), and
        // the actor's own bound on the op is what kills it.
        other => {
            let model_name = name(core, replica);
            effects.push(Effect::Log {
                line: format!("warning: ending parked {model_name} failed ({other:?})"),
            });
        }
    }
}

/// A process was observed gone (rule R3.4): the parked copies whose engine ended
/// by itself leave the books, with no evict call - the engine is already gone
/// (`prune`, L1609-1615).
///
/// The registry has already taken the tree that named the process that went (rule
/// R1.2), so a parked copy left without one is a copy whose engine ended; a copy
/// that is no longer `Parked` left its book for the same reason. Both leave the
/// books here, which is what keeps the invariant `CacheEntryNotParked` true.
pub fn on_process_exited(core: &mut Core, _pid: u32, _generation: Generation, _now: Instant) -> Vec<Effect> {
    budget(core);
    let mut effects = Vec::new();
    let gone: Vec<ReplicaId> = cached(core)
        .into_iter()
        .filter(|replica| {
            let alive = matches!(
                core.replicas.get(replica).map(|entry| &entry.state),
                Some(ReplicaState::Parked { .. })
            ) && core.pids.contains_key(replica);
            !alive
        })
        .collect();
    for replica in gone {
        let model_name = name(core, replica);
        if let Some(held) = core.cache.take(&replica) {
            effects.push(Effect::Log {
                line: format!("unparked {model_name}: its engine ended, {} freed", gib(held)),
            });
        }
        // A `Parked` replica with no book is the invariant `ParkedWithoutCacheEntry`
        // (R3.1, M9), and the book is gone: the copy is not parked any more. The
        // actor's own half of `ProcessExited` - the op failing - is task 12c's, and
        // it makes the same move.
        if let Some(entry) = core.replicas.get_mut(&replica) {
            entry.state = ReplicaState::Cold;
        }
    }
    effects
}

/// R3.6's `_end_parked_on(cards)`: the parked copies standing on `cards` are
/// ended - a reservation clears those cards for its holder, and a parked copy
/// holds no VRAM but must not wake back onto them. A pool's copies are judged one
/// at a time, each on its OWN cards, so one card ends one copy and leaves the
/// rest parked (L1582-1595).
///
/// The worker calls it as the hold loads; with no locks the ending is the ops
/// [`evict`] books and the books move with their answers.
pub fn end_parked_on(core: &mut Core, cards: &BTreeSet<Card>, now: Instant, effects: &mut Vec<Effect>) {
    budget(core);
    if core.config.cache_mib == 0 {
        return;
    }
    prune(core, effects);
    let held = cards.clone();
    let victims: Vec<ReplicaId> = cached(core)
        .into_iter()
        .filter(|replica| holds_own(core, *replica, &held))
        .collect();
    for replica in victims {
        evict(core, replica, "the cards are held", now, effects);
    }
}

/// R3.7's `_held_parked(svc)`: whether the model is parked on a card the router
/// may not use. Its copy wakes nowhere it may not be, so the turn places it again
/// once the copy has ended (L423-427).
#[must_use]
pub fn held_parked(core: &Core, model: ModelId) -> bool {
    if core.config.cache_mib == 0 {
        return false;
    }
    let Some(active) = core.models.get(&model).and_then(|entry| entry.active) else {
        return false;
    };
    parked_replicas(core, model)
        .iter()
        .any(|replica| core.cache.contains(replica) && choice::held(core, Some(active)))
}

/// R3.7's `_end_held_parked(svc)` (L1597-1607): end the model's parked copy when
/// it stands on a card the router may not use. The worker (T13 step 5b) and
/// `place` call it, and the model is then placed again by `_pick` - it never wakes
/// on a held card.
pub fn end_held_parked(core: &mut Core, model: ModelId, now: Instant, effects: &mut Vec<Effect>) {
    if core.config.cache_mib == 0 {
        return;
    }
    if !held_parked(core, model) {
        return;
    }
    for replica in parked_replicas(core, model) {
        if core.cache.contains(&replica) {
            evict(core, replica, "its cards are held", now, effects);
        }
    }
}

/// F11's `stop` order (L775-783): the loaded models end first, so a parked copy
/// gets its VRAM back to exit - the residents' replicas in residents order, then
/// the parked ones least recently used first.
///
/// `schedule::on_stop` (task 5e) owns the stop itself; this is the order the
/// parked half of it closes in, and the test reads it.
#[must_use]
pub fn stop_order(core: &Core) -> Vec<ReplicaId> {
    let mut order: Vec<ReplicaId> = Vec::new();
    for model in &core.residents {
        if let Some(entry) = core.models.get(model) {
            order.extend(entry.replicas.iter().copied());
        }
    }
    order.extend(cached(core));
    order
}

/// How an unload of a model answered (F10, P3, R3.4): the Python's `Router.unload`
/// returns `"unloaded"`, `"busy"` or `"not loaded"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unload {
    /// The parked copy was ended without waking (R3.4).
    Unloaded,
    /// The model is claimed by a swap or the unload, or it is idle for less than
    /// the bound (F10's `idle_for`).
    Busy,
    /// Nothing is loaded and nothing is parked (F10).
    NotLoaded,
}

/// The unload's parked half (rules R3.4, F10, P3; `Router.unload` L868-880): a
/// parked model is evicted without waking, and an idle unload of one respects
/// `idle_for` - busy while the model served inside it.
///
/// `None` when the model is not parked, which is the resident half's business
/// (task 5a's `schedule::on_unload`).
pub fn unload_parked(
    core: &mut Core,
    model: ModelId,
    idle_for: Option<std::time::Duration>,
    now: Instant,
    effects: &mut Vec<Effect>,
) -> Option<Unload> {
    budget(core);
    if core.config.cache_mib == 0 {
        return None;
    }
    prune(core, effects);
    let replicas = parked_replicas(core, model);
    if replicas.is_empty() {
        return None;
    }
    // The busy checks (L872-876): a swap under way for it, or a turn of it queued.
    if core.swap.as_ref().is_some_and(|swap| swap.target == model)
        || core
            .queue
            .iter()
            .any(|turn| core.turns.get(turn).is_some_and(|entry| entry.model == model))
    {
        return Some(Unload::Busy);
    }
    // The idle bound (L877-878), measured from the last request the grant stamped
    // (rule T7); `started_at`'s fallback has no core reading yet.
    if let Some(bound) = idle_for {
        let last = core.models.get(&model).and_then(|entry| entry.last_request_at)?;
        if now.saturating_duration_since(last) < bound {
            return Some(Unload::Busy);
        }
    }
    let why = match idle_for {
        None => "unloaded".to_string(),
        Some(bound) => format!("idle {} s", bound.as_secs()),
    };
    for replica in replicas {
        evict(core, replica, &why, now, effects);
    }
    Some(Unload::Unloaded)
}

/// `prune` (L1609-1615): the parked copies whose engine is not alive leave the
/// books. At Core level the engine going is `Event::ProcessExited`, which
/// [`on_process_exited`] folds; what is left here is the books' own half - a copy
/// that is no longer `Parked` - so a caller that prunes never names a dead copy.
fn prune(core: &mut Core, effects: &mut Vec<Effect>) {
    let gone: Vec<ReplicaId> = cached(core)
        .into_iter()
        .filter(|replica| {
            !matches!(
                core.replicas.get(replica).map(|entry| &entry.state),
                Some(ReplicaState::Parked { .. })
            )
        })
        .collect();
    for replica in gone {
        let model_name = name(core, replica);
        if let Some(held) = core.cache.take(&replica) {
            effects.push(Effect::Log {
                line: format!("unparked {model_name}: its engine ended, {} freed", gib(held)),
            });
        }
    }
}

/// The model's replicas that are parked and in the books (R3.1), primary first.
fn parked_replicas(core: &Core, model: ModelId) -> Vec<ReplicaId> {
    core.models
        .get(&model)
        .map(|entry| {
            entry
                .replicas
                .iter()
                .copied()
                .filter(|replica| core.cache.contains(replica))
                .collect()
        })
        .unwrap_or_default()
}

/// R3.6's `_holds_own(svc, cards)` (L1176-1180): whether the one parked copy is
/// on any of `cards`, judged on its OWN cards - a pool replica's own `gpu_indices`
/// plus its encoder card - so one card ends one copy and leaves the rest parked.
fn holds_own(core: &Core, replica: ReplicaId, cards: &BTreeSet<Card>) -> bool {
    let Some(own) = core.replicas.get(&replica).map(|entry| entry.cards.clone()) else {
        return false;
    };
    let Some(own) = own else {
        return false;
    };
    !own.is_disjoint(cards)
}

/// The parked replicas the books name, least recently used first (R3.1).
fn cached(core: &Core) -> Vec<ReplicaId> {
    core.cache.keys().into_iter().copied().collect()
}
