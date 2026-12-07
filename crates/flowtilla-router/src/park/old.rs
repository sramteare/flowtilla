//! Parking an old the swap switches away from (rule S7, R3.2): the park the swap
//! opens on it, the answers its engine gives, the busy retry, the end of a model
//! that could not be parked and the hand-back the swap under way is owed once an
//! old is out.
//!
//! Python: `_park` (`serve/router.py` L1530-1570) and S1 steps 5-7's end
//! (L1485-1496), rules S7 and R3.2.
//!
//! [`crate::schedule::swap`] opens the park on an old (S1 step 5) and runs the
//! same steps for the ending path; the park path's hand-back is here because
//! `schedule`'s submodules are private to it and this module may not reach into
//! them (`tools/router-layers.toml`, and the cycles gate).

use std::time::Instant;

use crate::bounds::{OP_DEADLINE, PARK_BUSY_RETRY_S, PARK_BUSY_WAIT_S};
use crate::core::state::Core;
use crate::core::types::{
    Effect, Generation, ModelId, OpId, OpKind, OpResult, Outcome, PlacementId, ReplicaId, ReplicaState, SwapPhase,
};
use crate::park::{arm, book, budget, evict, gib, name};

/// Open the park on one old's first engine (rule S7, R3.2): the op joins the
/// core's table with `PARK_BUSY_WAIT_S` as its bound - the busy retry is bounded
/// by it (S7's `deadline = time.time() + PARK_BUSY_WAIT_S`) - and the replica
/// moves to the state that carries it.
///
/// The `fits` check the Python closes over (`park_refusal`, `park_need_mib` and
/// the budget) is the actor's: `Effect::StartOp` carries the kind and the actor
/// builds the check from the reading it took at the op's start
/// (`crate::actor::backend`'s `park_check`). What the core decides is the cache's
/// answer to it, which [`answered`] folds.
///
/// Returns the op's id, or `None` where the replica is not in a state a park runs
/// on, so the caller ends it instead (the Python's `replica.swap_out()` for an
/// old that is not loaded).
pub fn open(core: &mut Core, replica: ReplicaId, now: Instant, effects: &mut Vec<Effect>) -> Option<OpId> {
    budget(core);
    let state = core.replicas.get(&replica).map(|entry| entry.state.clone())?;
    let ReplicaState::Resident {
        placement, generation, ..
    } = state
    else {
        return None;
    };
    let op = book(core, replica, OpKind::Park, now + PARK_BUSY_WAIT_S, effects);
    if let Some(entry) = core.replicas.get_mut(&replica) {
        entry.state = ReplicaState::Parking {
            op,
            placement,
            generation,
        };
    }
    Some(op)
}

/// The park op's answer (rule S7, R3.2): `svc.park(fits)` came back.
///
/// "asleep" (`OpResult::Parked`) is the books' business: `eviction_for(held)`,
/// the least recently used models it names ended, `cache.add`, then
/// `over_budget` (L1553-1570). "busy" is retried until the bound and then the
/// model is ended. Anything else - a refusal, an answer the engine cannot give -
/// is `not parked: {model}: {why}, ended` and `svc.swap_out()` (L1564-1568).
///
/// A parked old is out (S1 step 5's end, L1485-1488): it leaves `residents`,
/// `current` becomes the last resident left and the swap moves on to its next
/// old, or to the load ([`hand_back`]).
pub(crate) fn answered(
    core: &mut Core,
    op: OpId,
    result: Result<OpResult, Outcome>,
    now: Instant,
    effects: &mut Vec<Effect>,
) {
    budget(core);
    let Some(record) = core.ops.get(&op).cloned() else {
        return;
    };
    let replica = record.target;
    let Some(ReplicaState::Parking {
        placement, generation, ..
    }) = core.replicas.get(&replica).map(|entry| entry.state.clone())
    else {
        return;
    };
    let model_name = name(core, replica);
    core.ops.remove(&op);
    match result {
        Ok(OpResult::Parked { held_mib }) => {
            books(core, replica, held_mib, placement, generation, now, effects);
        }
        // S7: "busy" - the model's last request may still be closing its books.
        // Retried every `PARK_BUSY_RETRY_S` inside the bound, and ended once the
        // bound has run out (`_park` L1546-1552).
        Ok(OpResult::Busy) => {
            if now >= record.deadline {
                not_parked(core, replica, Some("busy".to_string()), now, effects);
            } else {
                retry(core, replica, placement, generation, record.deadline, now, effects);
            }
        }
        // R3.2's `fits` said why the state may not be held: the engine raised
        // with the reason and `Service.sleep` maps it to the refusal it carries.
        Ok(OpResult::Refused(reason)) => {
            not_parked(core, replica, Some(reason), now, effects);
        }
        // The engine is gone or cannot sleep: `Service.sleep`'s "not loaded" and
        // "unsupported" answers, both of which end the model (L1564-1568).
        Ok(OpResult::NotLoaded | OpResult::Unsupported | OpResult::EndedAsleep { .. }) => {
            not_parked(core, replica, None, now, effects);
        }
        // A park the engine never answered: `Service.sleep`'s exception reaches
        // `_swap`'s handler, which fails the swap (S1's exception path). The
        // engine is still loaded, so it stays where it was and the swap's own
        // deadline is the bound on it.
        Err(_) => {
            if let Some(entry) = core.replicas.get_mut(&replica) {
                entry.state = ReplicaState::Resident {
                    placement,
                    generation,
                    pid: core.pids.get(&replica).and_then(|tree| tree.first().copied()),
                    draining: None,
                    drain_deadline: None,
                };
            }
        }
        // The other answers are the other owners': a `Load` measures RAM and a
        // sleep folds its own state, and a park that ends the engine instead of
        // sleeping it is [`OpResult::EndedAsleep`], folded above.
        Ok(OpResult::Done | OpResult::Already | OpResult::Loaded { .. }) => {}
    }
    let _ = model_name;
}

/// The core's deadline (rules S7, R3.2): a park whose busy bound has run out is
/// ended instead of parked. The actor's op sweep reports the same bound as a
/// failed `OpDone`; this is the bound itself, so a park the engine stopped
/// answering is ended at `PARK_BUSY_WAIT_S` whatever the actor said.
pub(crate) fn on_tick(core: &mut Core, now: Instant) -> Vec<Effect> {
    budget(core);
    let mut effects = Vec::new();
    let due: Vec<(OpId, ReplicaId)> = core
        .replicas
        .iter()
        .filter_map(|(replica, entry)| match &entry.state {
            ReplicaState::Parking { op, .. } => {
                (core.ops.get(op).is_some_and(|record| record.deadline <= now)).then_some((*op, *replica))
            }
            ReplicaState::Cold
            | ReplicaState::Loading { .. }
            | ReplicaState::Resident { .. }
            | ReplicaState::Parked { .. }
            | ReplicaState::Asleep { .. }
            | ReplicaState::Waking { .. }
            | ReplicaState::Sleeping { .. }
            | ReplicaState::Unloading { .. }
            | ReplicaState::Exiting { .. }
            | ReplicaState::Killing { .. }
            | ReplicaState::Stuck { .. } => None,
        })
        .collect();
    for (op, replica) in due {
        core.ops.remove(&op);
        not_parked(core, replica, Some("busy".to_string()), now, &mut effects);
    }
    effects
}

/// S7's retry (L1546-1552): `svc.park` answered "busy" inside its bound, so the
/// park is asked again under a fresh op - ids are never reused, so a late answer
/// to the attempt that just ended is stale and is logged and ignored
/// (design.md §4.1) - and the core's next deadline arms a `PARK_BUSY_RETRY_S`
/// look inside the bound.
///
/// The Python sleeps `PARK_BUSY_RETRY_S` between the attempts; the core owns no
/// clock (`docs/design.md` §4.1: `now` comes in as an argument), so the attempt
/// goes out with the answer and the driver's clock jump is what passes the time
/// between them.
fn retry(
    core: &mut Core,
    replica: ReplicaId,
    placement: Option<PlacementId>,
    generation: Generation,
    bound: Instant,
    now: Instant,
    effects: &mut Vec<Effect>,
) {
    let op = book(core, replica, OpKind::Park, bound, effects);
    if let Some(entry) = core.replicas.get_mut(&replica) {
        entry.state = ReplicaState::Parking {
            op,
            placement,
            generation,
        };
    }
    // The look the retry takes: the bound itself is the op's deadline, and the
    // earlier of the two is what the actor is promised.
    arm(core, (now + PARK_BUSY_RETRY_S).min(bound));
}

/// R3.2's cache decision for a model that slept (L1553-1570): `eviction_for`
/// names the least recently used models to end so the state fits, `cache.add`
/// books it, and `over_budget` ends whatever is over the budget after the
/// booking. `None` - the state holds more than the whole budget - is a refusal
/// the model is ended for, with the Python's text.
fn books(
    core: &mut Core,
    replica: ReplicaId,
    held_mib: u64,
    placement: Option<PlacementId>,
    generation: Generation,
    now: Instant,
    effects: &mut Vec<Effect>,
) {
    let model_name = name(core, replica);
    let budget = core.cache.budget_mib;
    let Some(over) = core.cache.eviction_for(held_mib) else {
        not_parked(
            core,
            replica,
            Some(format!("it holds {}, over the {} budget", gib(held_mib), gib(budget))),
            now,
            effects,
        );
        return;
    };
    for other in over {
        evict::evict(
            core,
            other,
            &format!("the budget needs {} for {model_name}", gib(held_mib)),
            now,
            effects,
        );
    }
    core.cache.add(replica, held_mib);
    if let Some(entry) = core.replicas.get_mut(&replica) {
        entry.state = ReplicaState::Parked {
            placement,
            generation,
            held_mib,
        };
    }
    effects.push(Effect::Log {
        line: format!(
            "parked {model_name}: {} in RAM, {} of {} parked",
            gib(held_mib),
            gib(core.cache.total_mib()),
            gib(budget)
        ),
    });
    for other in core.cache.over_budget() {
        evict::evict(core, other, "over the budget", now, effects);
    }
    hand_back(core, replica, now, effects);
}

/// R3.2's "not parked" (L1564-1568): the model is logged with the first reason
/// the park gave - or the engine's own answer when it gave none - and ended by
/// `svc.swap_out()`.
fn not_parked(core: &mut Core, replica: ReplicaId, why: Option<String>, now: Instant, effects: &mut Vec<Effect>) {
    let model_name = name(core, replica);
    let reason = why.unwrap_or_else(|| "not loaded".to_string());
    effects.push(Effect::Log {
        line: format!("not parked: {model_name}: {reason}, ended"),
    });
    end_engine(core, replica, now, effects);
}

/// `svc.swap_out()` (L1567): the engine ends. The park did not happen, so the
/// engine is still loaded and the ending runs on it as an `Unload`, whose answer
/// is the swap's own next step (`crate::schedule::swap::ended_old`) - so the old
/// leaves `residents` and the swap moves on when it lands, not now.
fn end_engine(core: &mut Core, replica: ReplicaId, now: Instant, effects: &mut Vec<Effect>) {
    let Some(state) = core.replicas.get(&replica).map(|entry| entry.state.clone()) else {
        return;
    };
    // The engine is still loaded whatever the park answered with, so the placement
    // and the generation it stands on are the ones its state carries; a state that
    // carries neither (nothing running) takes a fresh generation, never reused
    // (design.md §4.1).
    let (placement, generation) = match &state {
        ReplicaState::Loading {
            placement, generation, ..
        }
        | ReplicaState::Resident {
            placement, generation, ..
        }
        | ReplicaState::Parked {
            placement, generation, ..
        }
        | ReplicaState::Asleep {
            placement, generation, ..
        }
        | ReplicaState::Waking {
            placement, generation, ..
        }
        | ReplicaState::Parking {
            placement, generation, ..
        }
        | ReplicaState::Sleeping {
            placement, generation, ..
        }
        | ReplicaState::Unloading {
            placement, generation, ..
        } => (*placement, *generation),
        ReplicaState::Cold
        | ReplicaState::Exiting { .. }
        | ReplicaState::Killing { .. }
        | ReplicaState::Stuck { .. } => (None, core.next_generation()),
    };
    let pid = core.pids.get(&replica).and_then(|tree| tree.first().copied());
    let op = book(core, replica, OpKind::Unload, now + OP_DEADLINE, effects);
    if let Some(entry) = core.replicas.get_mut(&replica) {
        entry.state = ReplicaState::Unloading {
            op,
            placement,
            generation,
            pid,
        };
    }
}

/// S1 steps 5-7's end for the park path (L1485-1496): the old is out, so it
/// leaves `residents`, `current` becomes the last resident left, and the swap
/// moves on - the next old still resident gets its own park, and with every old
/// out the record's olds go clear, the phase flips to loading and the load the
/// swap claimed at its opening starts.
///
/// `crate::schedule::swap` runs the same steps for the ending path
/// (`ended_old` and `advance_swap`); the park path needs them here because that
/// module is private to `schedule` and this one may not reach into it.
fn hand_back(core: &mut Core, replica: ReplicaId, now: Instant, effects: &mut Vec<Effect>) {
    let Some(model) = core.replicas.get(&replica).map(|entry| entry.model) else {
        return;
    };
    let theirs = core.swap.as_ref().is_some_and(|swap| swap.olds.contains(&model));
    core.residents.retain(|kept| *kept != model);
    core.current = core.residents.last().copied();
    if !theirs {
        return;
    }
    // S1 steps 6-7: the next old still resident, in the record's order (S5), gets
    // its own park; with every old out the record's olds go clear, the phase flips
    // to loading and the load the swap claimed at its opening starts.
    let olds = core.swap.as_ref().map_or_else(Vec::new, |swap| swap.olds.clone());
    for old in olds {
        if !core.residents.contains(&old) {
            continue;
        }
        let Some(next) = first_replica(core, old) else {
            continue;
        };
        if let Some(op) = open(core, next, now, effects) {
            if let Some(swap) = core.swap.as_mut() {
                swap.op = Some(op);
            }
        }
        return;
    }
    if let Some(swap) = core.swap.as_mut() {
        swap.olds = Vec::new();
        swap.phase = SwapPhase::Loading;
    }
    start_the_load(core, effects);
}

/// S1 step 7: with every old out, the load the swap claimed at its opening
/// starts on the target's first engine (T13 step 9's end is its answer).
fn start_the_load(core: &mut Core, effects: &mut Vec<Effect>) {
    let Some(target) = core.swap.as_ref().map(|swap| swap.target) else {
        return;
    };
    let Some(replica) = first_replica(core, target) else {
        return;
    };
    let Some(op) = core
        .replicas
        .get(&replica)
        .and_then(|entry| crate::core::transitions::replica_op(&entry.state))
    else {
        return;
    };
    let kind = core.ops.get(&op).map_or(OpKind::Load, |record| record.kind);
    if let Some(swap) = core.swap.as_mut() {
        swap.op = Some(op);
    }
    effects.push(Effect::StartOp {
        op,
        replica,
        kind,
        credit_mib: 0,
    });
}

/// A model's first engine, the primary (P1), or `None` where it has none.
fn first_replica(core: &Core, model: ModelId) -> Option<ReplicaId> {
    core.models.get(&model)?.replicas.first().copied()
}
