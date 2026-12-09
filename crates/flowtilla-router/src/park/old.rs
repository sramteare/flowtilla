//! Parking an old the swap switches away from (rule S7, R3.2): the park the swap
//! opens on it, the answers its engine gives, the busy retry, the end of a model
//! that could not be parked and the hand-back the swap under way is owed once an
//! old is out.
//!
//! Python: `_park` (`serve/router.py` L1530-1570) and S1 steps 5-7's end
//! (L1485-1496), rules S7 and R3.2.
//!
//! [`crate::schedule::swap`] opens the park on an old (S1 step 5) and owns the
//! hand-back the swap under way is owed once an old is out: `schedule::pass` runs
//! it once per event on either path, so this module books the park and leaves the
//! old `Parked`, and no `park -> schedule` edge is needed
//! (`tools/router-layers.toml`).

use std::time::Instant;

use crate::bounds::{PARK_BUSY_RETRY_S, PARK_BUSY_WAIT_S};
use crate::core::state::Core;
use crate::core::types::{
    Effect, Generation, ModelId, OpId, OpKind, OpResult, Outcome, PlacementId, ReplicaId, ReplicaState,
};
use crate::park::{answered_record, arm, book, budget, evict, gib, name};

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
    let Some((record, replica)) = answered_record(core, op) else {
        return;
    };
    let Some(ReplicaState::Parking {
        placement, generation, ..
    }) = core.replicas.get(&replica).map(|entry| entry.state.clone())
    else {
        return;
    };
    // An error that arrived at or after the op's bound is the deadline sweep's,
    // not this handler's (the review's A-M1, and A-H3's overrun half):
    // `crate::core::dispatch`'s sweep reports the overrun as the failed
    // `OpDone` this handler is folding, and then owns the replica it leaves
    // behind - it takes the op out of the table, puts the replica in the state
    // that names the process that survived and asks the actor for the kill. A
    // fold that took the op out with it left the sweep's `core.ops.remove`
    // nothing to sweep, so an engine that hung on its park went back to the
    // `Resident` it is, was parked again by the pass that followed, and hung
    // again - and no kill went out at any point. The schedule owners keep the
    // same bound guard (`crate::schedule::on_op_done`'s and
    // `crate::schedule::fail::unending_olds`'s `record.deadline > now`); this is
    // the park's copy of it, so the rule is one for every answer handler.
    //
    // A `Busy` answer at the bound is not this: S7's retry loop breaks there and
    // R3.2 ends the model ("not parked: ..., ended"), which the arm below folds.
    if result.is_err() && record.deadline <= now {
        return;
    }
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
        // `_swap`'s handler, which fails the swap (S1's exception path,
        // `serve/router.py` L1481-1484 into L1497-1523). The engine is still
        // loaded, so it goes back to the `Resident` it is - the Python leaves the
        // model resident on the card it was on (L1502-1505) - and the swap under
        // way goes the way that handler takes it, through its one owner
        // ([`crate::schedule::fail::fail_end`]): every op the swap opened leaves
        // the table, the target's claimed loads go back where they were, the
        // placement the load tried ends (F7), the target's batch is failed once
        // with F2's text and the swap goes - only if it is that swap.
        //
        // The review's A-H3: putting the old back with nothing failed left the
        // pass that runs after this event with an old that is `Resident` and
        // carries no op, so `swap::hand_back` -> `open_next_ending` (or a hold's
        // drain -> `next_ending`) opened another park on the same engine, which
        // answered the same way, for ever. `Swap` carries no deadline of its own
        // (`core::types::Swap`: `op`, `target`, `from`, `olds`, `phase`, `since`,
        // `waiting`, `waking`), so the comment this arm used to carry - "the
        // swap's own deadline is the bound on it" - had no bound to point at.
        //
        // The hold's drain is the other caller, and a drain is not a `Core::swap`
        // (`holds::drain`'s own doc, and the invariant `SwapTargetUnknown`
        // refuses a target that is neither resident nor loading), so
        // `swapped_from` answers `None` for an old of one. That old is failed the
        // way R2.4 step 2 fails it - `EngineStuck("{old} could not be ended:
        // {e}")` on the hold, which is what the reserve's POST answers 409 with -
        // through the failure owner's [`crate::schedule::fail::fail_drain_old`],
        // the reach this module has to `holds` (`tools/router-layers.toml`:
        // `park::old` carries `schedule::fail`, and `fail` carries `holds`).
        // Leaving it with nothing failed is what looped: the pass that follows
        // this event found the old `Resident` with no op and
        // `holds::drain`'s `next_ending` opened another park on it, for ever,
        // while the reserve waited.
        Err(error) => {
            if let Some(entry) = core.replicas.get_mut(&replica) {
                entry.state = ReplicaState::Resident {
                    placement,
                    generation,
                    pid: core.pids.get(&replica).and_then(|tree| tree.first().copied()),
                    draining: None,
                    drain_deadline: None,
                };
            }
            if let Some(target) = swapped_from(core, replica) {
                crate::schedule::fail::fail_end(core, target, &error, now, effects);
            } else {
                crate::schedule::fail::fail_drain_old(core, replica, &error, effects);
            }
        }
        // The other answers are the other owners': a `Load` measures RAM and a
        // sleep folds its own state, and a park that ends the engine instead of
        // sleeping it is [`OpResult::EndedAsleep`], folded above.
        Ok(OpResult::Done | OpResult::Already | OpResult::Loaded { .. }) => {}
    }
    let _ = model_name;
}

/// The target of the swap under way this replica's model is an old of (S5's
/// `olds`), or `None` where no swap stands over it.
///
/// The park is opened by `crate::schedule::swap` on an old of the swap under way
/// (`open_parking`, from `open_ending` and `start_swap`), so the swap that is
/// failed when the park fails is the one whose record names the old - and a
/// `Core::swap` is state this module may read (`tools/router-layers.toml`:
/// `park::old` reaches `core` and `schedule::fail`, and never `schedule`'s root),
/// which is how the failure reaches its one owner without a `park -> schedule`
/// edge. A hold's drain is not a `Core::swap` (`holds::drain`'s own doc: the
/// invariant `SwapTargetUnknown` refuses a target that is neither resident nor
/// loading), so an old of one answers `None` here.
fn swapped_from(core: &Core, replica: ReplicaId) -> Option<ModelId> {
    let model = core.replicas.get(&replica)?.model;
    core.swap
        .as_ref()
        .filter(|swap| swap.olds.contains(&model))
        .map(|swap| swap.target)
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
    // S1 steps 5-7's end is `crate::schedule::swap`'s alone: the worker pass runs
    // it once per event on either path, and this module may not reach into
    // `schedule` (`tools/router-layers.toml`). The old is out of the swap's way
    // from here - `Parked` and booked - and the pass hands it back.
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
    // The one door for an unload (task A5): the ungated one, because the state a
    // park left behind (`Parking`) is not one the gated opener carries, and the
    // ending must run on it anyway (R3.2's "not parked: ..., ended"). The books
    // are `park::book`'s; the state that carries the op is this function's.
    let op = crate::schedule::fail::book_unload(core, replica, now, effects);
    if let Some(entry) = core.replicas.get_mut(&replica) {
        entry.state = ReplicaState::Unloading {
            op,
            placement,
            generation,
            pid,
        };
    }
}
