//! The swap half of the worker pass, split out of `schedule` (task M-B2 item
//! 5): opening the swap to the queue's head (S2), the olds ending one at a time
//! with the load starting only on the last one's answer (S1), and the load's
//! answer making the model resident and `current` and serving the batch that
//! made it load (T13 step 9, T8). The state helpers an op carries - the state
//! an op opens, the wake credit, the first engine - live here with the phases
//! that use them.
//!
//! The grant that follows a load (T7/T8) is [`super::grant`], the failure of an
//! op of the swap (S1's exception path, F4) is [`super::fail`], and the worker
//! pass that decides when to open a swap stays in `schedule`.

use std::time::Instant;

use crate::bounds::{OP_DEADLINE, RESTART_TRIES};
use crate::choice;
use crate::core::state::Core;
use crate::core::transitions::{carried_placement, replica_carries_op, replica_generation, replica_op};
use crate::core::types::{
    Effect, Generation, LoadKind, ModelId, Op, OpId, OpKind, OpResult, Outcome, PlacementId, ReplicaId, ReplicaState,
    Reply, RoomCheck, Swap, SwapNote, SwapPhase,
};
use crate::ram;
use crate::schedule::coresident;
use crate::schedule::pool;
use crate::schedule::vram;
use crate::swap_policy::{self, ResidentFacts, SwapPolicy};

/// An old's `Unload` answered (S1 step 5, `serve/router.py` L1485-1488): the
/// engine is down, the op leaves the table, the old leaves `residents` and
/// `current` becomes the last resident left - so a failure behind it leaves only
/// the rest. The swap then opens its next old, or with every old out flips to
/// [`SwapPhase::Loading`] and starts the load (S1 steps 6 and 7).
///
/// An answer that did not end the engine leaves the old where it was and the
/// swap on it: what a swap stuck on an old it cannot end does is the failure
/// transaction's (F1, task 5e), and the op's own deadline is the bound on the
/// wait.
///
/// Rule S1 step 5, `docs/design-rules-scheduling.md` §2.
pub(crate) fn ended_old(
    core: &mut Core,
    op: OpId,
    replica: ReplicaId,
    result: &Result<OpResult, Outcome>,
    now: Instant,
    effects: &mut Vec<Effect>,
) {
    if !matches!(result, Ok(OpResult::Done | OpResult::NotLoaded | OpResult::Already)) {
        // S1's exception path, the parked half (rule R3.3, `serve/router.py`
        // L1512-1518): a swap that failed before the target's wake returns the
        // target's parked replicas to the books, asleep, so the next turn wakes
        // them again.
        if let Some(target) = core.swap.as_ref().map(|swap| swap.target) {
            crate::park::wake::return_claimed(core, target, now, effects);
        }
        // F10's finally runs whatever the engine said: a claimed unload is
        // answered, so a handler waiting on the command is never left hanging.
        if let Some(model) = core.replicas.get(&replica).map(|entry| entry.model) {
            answer_unload(core, model, result, true, effects);
        }
        return;
    }
    core.ops.remove(&op);
    if let Some(entry) = core.replicas.get_mut(&replica) {
        // The engine ended: nothing runs on it and nothing is in flight
        // (design.md §4.1). Its process tree leaves the books when the actor
        // reports it gone (`registry::on_process_exited`, rule R1.2).
        entry.state = ReplicaState::Cold;
    }
    let Some(model) = core.replicas.get(&replica).map(|entry| entry.model) else {
        return;
    };
    // T12 / S1 step 5: it is out now, and `current` is the last resident left. A
    // pool is out only when every one of its replicas is (P1, P3's finally): an
    // idle unload of one replica leaves the pool a resident while another replica
    // serves, and a swap ends a pool's old one replica at a time.
    if pool::all_down(core, model) {
        core.residents.retain(|kept| *kept != model);
        core.current = core.residents.last().copied();
    }
    // F10's finally: an unload the core claimed is answered here, and its claim is
    // cleared whatever the engine said (`serve/router.py` L860-869). A pool's
    // claim outlives one replica's answer (P3), so `last` says whether this was
    // its last - and "its last" is **no ending of the claim is left**, not "every
    // replica is down": an idle unload of one replica (P3 step 1, `replicas =
    // (svc,)`, `serve/router.py` L887) leaves the rest of the pool resident and
    // serving, so `all_down` never comes and the claim would stand forever,
    // wedging the worker pass (T13 step 4) and answering every later unload
    // `Busy`. Python's `_unload_pool` clears `_unloading` in its `finally`
    // whatever the replicas answered (`serve/router.py` L900-912). This replica's
    // own state is already `Cold` above, so the list read here is the ones still
    // carrying an ending. A swap's own move-on is [`hand_back`]'s, which the
    // worker pass runs once per event on either path - the ending this function
    // folds and the park in `crate::park::old`.
    answer_unload(core, model, result, pool::unloading(core, model).is_empty(), effects);
}

/// F10's end of an unload the core claimed (rule F10, `serve/router.py`
/// L860-869's `finally`): the claim goes, the pick ends - the next load picks a
/// placement again (R1.9) - and the command is answered with what the engine said.
/// An ending that failed leaves the model where it was; the command is NOT answered
/// a second time (the review's item 2: the actor closes a turn-less command's
/// channel when the event ends, so a reply here would be an orphan no one
/// receives) - the engine's answer folds into the books and the failure stands
/// where the rules put it.
pub(crate) fn answer_unload(
    core: &mut Core,
    model: ModelId,
    result: &Result<OpResult, Outcome>,
    last: bool,
    effects: &mut Vec<Effect>,
) {
    if core.unloading != Some(model) {
        return;
    }
    if !last {
        // P3: a pool is claimed once and its replicas are answered one at a time,
        // so the claim stands until the last of them has. A failure ends the
        // claim at once, as the Python's `finally` runs whatever the engine said.
        return;
    }
    core.unloading = None;
    choice::end_choice(core, model);
    // What the command is answered with, if anything. An engine that answered a
    // state that is not an end - parked, loaded, asleep, refused - or busy or
    // unsupported (F10: "busy" changes nothing, `serve/service.py` L956-989)
    // answers nothing, and so does an ending that failed: the command is not
    // answered a second time (the review's item 2), and its op is not taken here
    // either (round 2's item 2). Every owner of a failed ending has already taken
    // the op - `unended` before it calls in - and the one that reaches here with
    // the op still standing is an ending that ran out its deadline, which
    // `crate::core::dispatch`'s sweep takes with the replica: the state that
    // names the process that survived, and a Kill. Taking it here would leave
    // that sweep nothing to sweep and the replica carrying an op that is gone
    // (the invariant `OpDeadlineMissing`).
    let answer = match result {
        Ok(OpResult::NotLoaded) => Some(OpResult::NotLoaded),
        Ok(OpResult::Done | OpResult::Already) => Some(OpResult::Done),
        Ok(
            OpResult::Parked { .. }
            | OpResult::Loaded { .. }
            | OpResult::Busy
            | OpResult::Unsupported
            | OpResult::EndedAsleep { .. }
            | OpResult::Refused(_),
        )
        | Err(_) => None,
    };
    if let Some(answer) = answer {
        effects.push(Effect::Reply(Reply::Unloaded { model, result: answer }));
    }
}

/// S1 steps 5-7's end, the one owner of it (rule S1, `serve/router.py`
/// L1485-1496): an old of the swap under way is out - its engine ended and it left
/// `residents`, or it is parked - so it leaves `residents` and the record's own
/// `olds`, `current` becomes the last resident left, and the swap moves on to its
/// next old, or with every old out the phase flips to loading and the load the
/// swap claimed at its opening starts.
///
/// The worker pass runs it once per event, which is what lets one function own it
/// on both paths: [`ended_old`] leaves an old out of `residents` and
/// `crate::park::old::books` leaves one `Parked`, and neither reaches into
/// the other (`tools/router-layers.toml`: no `park -> schedule` edge).
///
/// It is also where a load held for RAM decides again (rule R4.6 step 4's "re-read
/// and repeat"): the evict's answer or the reading its `ReadRam` brought back both
/// arrive as an event, and the pass runs once per event.
pub(crate) fn hand_back(core: &mut Core, now: Instant, effects: &mut Vec<Effect>) {
    resume_room(core, now, effects);
    let Some(old) = out_old(core) else {
        // P1 / S1 step 5: a pool's old ends one replica at a time, so the next
        // one's ending opens on the pass that follows the answer - there is no old
        // to hand back yet.
        open_next_ending(core, now, effects);
        return;
    };
    core.residents.retain(|kept| *kept != old);
    core.current = core.residents.last().copied();
    // The old leaves the record's own list with it (S1 step 5, `serve/router.py`
    // L1488): [`out_old`] reads that list first, and an old it has already handed
    // back would be found on every later pass - the swap's second old would never
    // be ended and the load would never start, which is what a swap with two olds
    // and the model cache on did before this `retain`.
    if let Some(swap) = core.swap.as_mut() {
        swap.olds.retain(|kept| *kept != old);
    }
    advance_swap(core, now, effects);
}

/// S1 step 7's retry (rule R4.6 step 4): the weights load held for RAM decides again
/// on the evict's answer or on the reading its `ReadRam` brought back.
///
/// The hold names the replica, so this is that replica's load and no other's: a
/// pool's earlier replica may already have started and be coming up, and starting it
/// twice would put two `StartOp`s on one op. A hold whose replica is no longer
/// coming up with weights - a wake (R4.2: never checked), a swap that failed, an
/// engine that died - is spent and goes. With no swap under way the F9 load path
/// resumes its own hold ([`crate::placements::load_engine`], which the worker pass
/// runs for a `/v1/load` head), so the hold is left to it.
fn resume_room(core: &mut Core, now: Instant, effects: &mut Vec<Effect>) {
    let Some(hold) = core.room else {
        return;
    };
    let Some(target) = core.swap.as_ref().map(|swap| swap.target) else {
        return;
    };
    if !weights_load(core, hold.replica) {
        core.room = None;
        return;
    }
    let Some(op) = core
        .replicas
        .get(&hold.replica)
        .and_then(|entry| replica_op(&entry.state))
    else {
        core.room = None;
        return;
    };
    start_load_on(core, target, hold.replica, op, now, effects);
}

/// Open the ending of the next replica of a pool old that is still up (P1, S1
/// step 5's per-replica loop), or `None` where no old is mid-ending.
///
/// A replica that already carries an op is left alone: the pass runs once per
/// event and the ending it opened is still running.
fn open_next_ending(core: &mut Core, now: Instant, effects: &mut Vec<Effect>) {
    let Some(old) = core.swap.as_ref().and_then(|swap| {
        swap.olds.iter().copied().find(|old| {
            core.residents.contains(old)
                && pool::next_up(core, *old).is_some()
                && !pool::unloading(core, *old).into_iter().any(|replica| {
                    core.replicas
                        .get(&replica)
                        .is_some_and(|entry| replica_carries_op(&entry.state))
                })
        })
    }) else {
        return;
    };
    open_ending(core, old, now, effects);
}

/// The swap's old that is out: one that is no longer a resident (its engine
/// ended), or one whose **every** engine is parked in the books or down (S1 step
/// 5's end on the park path).
///
/// A pool's old is every one of its replicas (P1), so the first one being parked
/// is not enough while another still runs: Python parks every replica of the old
/// before it removes the old from `residents` (`serve/router.py` L1478-1488), and
/// a swap that read the first replica alone let the old leave with its second
/// still `Resident` - an `OrphanResident` - and started the new model's load over
/// a card the old was still running on.
fn out_old(core: &Core) -> Option<ModelId> {
    core.swap
        .as_ref()?
        .olds
        .iter()
        .copied()
        .find(|old| !core.residents.contains(old) || pool::all_parked_or_down(core, *old))
}

/// The swap moves on once an old is out (S1 steps 5-7): the next old still in the
/// record gets its own ending op, and with every old out the phase flips to
/// loading and the load the swap claimed at its opening starts.
///
/// Rule S1 steps 5-7, `docs/design-rules-scheduling.md` §2.
fn advance_swap(core: &mut Core, now: Instant, effects: &mut Vec<Effect>) {
    // [`hand_back`] has already taken the old it handed back out of the record, so
    // what is left are the olds the swap has not reached yet, in S5's residents
    // order: [`next_old`] picks the first of them that still has an engine up to
    // end, and with none left the swap is over.
    if let Some(old) = next_old(core) {
        open_ending(core, old, now, effects);
        return;
    }
    if let Some(swap) = core.swap.as_mut() {
        swap.olds = Vec::new();
        swap.phase = SwapPhase::Loading;
    }
    start_loading(core, now, effects);
}

/// The next old of the swap under way that is still resident and has an engine
/// still up to end, in the record's order (S5).
///
/// "Has an engine" is [`pool::next_up`], not [`pool::next_loaded`]: an old whose
/// every engine the cache already **parked** has nothing left to end, and the
/// ending [`open_ending`] would open on it is the same park it just answered -
/// the swap would wait for an op that is never opened while the pass finds no old
/// to hand back, wedging it on the old that is (S1 step 5's end).
fn next_old(core: &Core) -> Option<ModelId> {
    core.swap
        .as_ref()?
        .olds
        .iter()
        .copied()
        .find(|old| core.residents.contains(old) && pool::next_up(core, *old).is_some())
}

/// Open the ending of one old (S1 step 5): its first engine's `Unload` joins the
/// op table with its deadline and the record's own op follows it. A sleeping
/// engine is ended without a wake, so the state that carries it is the same one
/// a resident's is ([`opening_state`]).
///
/// P1 / S1 step 5 with the model cache on: the replica chosen is the first whose
/// engine is up and is **not** already parked in the books ([`pool::next_up`]),
/// so a pool's old is parked one replica at a time - Python parks every replica
/// of the old (`serve/router.py` L1478-1483) - and a replica the cache already
/// holds is never asked to park twice.
///
/// The `pub(crate)` is a hold's drain (R2.4 step 2): a drain is not a
/// [`Swap`][crate::core::types::Swap] - the invariant `SwapTargetUnknown` refuses
/// a target that is neither resident nor loading, and a hold is neither until it
/// lands - so [`super`]'s worker pass opens the olds' endings here, the one owner
/// of them, and folds the answers itself.
pub(crate) fn open_ending(core: &mut Core, old: ModelId, now: Instant, effects: &mut Vec<Effect>) {
    // P1 / S1 step 5: a pool's old ends one replica at a time, in pool order, so
    // the next one whose engine is still up is the one this ending runs on.
    let Some(replica) = pool::next_up(core, old) else {
        return;
    };
    if let Some(op) = open_parking(core, replica, now, effects) {
        if let Some(swap) = core.swap.as_mut() {
            swap.op = Some(op);
        }
        return;
    }
    // The one door (task A5): the op and its start go out together. Where the
    // engine is not in a state an ending runs on, there is no op and no effect:
    // the swap waits on the old's own deadline rather than asking the actor to
    // end an engine the core cannot name.
    let Some(op) = super::fail::open_unload(core, replica, now, effects) else {
        return;
    };
    if let Some(swap) = core.swap.as_mut() {
        swap.op = Some(op);
    }
}

/// S7's park on one old (rule S7, R3.2), or `None` where the old's engine is not
/// in a state a park runs on - the cache off, or an old that is not loaded.
///
/// With the model cache on an old is *parked*, not ended (`_park`,
/// `serve/router.py` L1530-1570); the park is booked here - the swap owns the ops
/// its phases open - and its answer, the cache's book and the hand-back back to
/// this swap are [`crate::park::old`]'s. An old whose engine is not loaded is
/// ended as it always was, which is the Python's `replica.swap_out()` for it
/// (L1478-1483).
fn open_parking(core: &mut Core, replica: ReplicaId, now: Instant, effects: &mut Vec<Effect>) -> Option<OpId> {
    if core.config.cache_mib == 0 {
        return None;
    }
    crate::park::old::open(core, replica, now, effects)
}

/// S1 step 7: with every old out, the new model's replicas load. The op is the
/// one the swap claimed at its opening (S1 step 3, [`claim_load`]), so the engine
/// was marked loading before the olds ended and the load starts on it now; a
/// replica taken out of the cache is woken rather than weights-loaded
/// ([`load_kind_of`], S1 step 3).
///
/// The wake credit R4.6 step 3 asks of a load is what the swap's own record holds
/// once the claim at S1 step 2 has taken the parked target out of the cache books
/// (and the invariant `CacheEntryNotParked` will not have it both ways), so
/// [`wake_credit`] reads [`Swap::waking`][crate::core::types::Swap::waking] and
/// the state only where no claim has been made yet.
fn start_loading(core: &mut Core, now: Instant, effects: &mut Vec<Effect>) {
    let Some(target) = core.swap.as_ref().map(|swap| swap.target) else {
        return;
    };
    // P1 / S1 step 7: a pool's replicas load one at a time, in pool order, and
    // [`finish_swap`] starts the next one on each answer.
    let Some(replica) = pool::next_loading(core, target).or_else(|| first_replica(core, target)) else {
        return;
    };
    let Some(op) = core.replicas.get(&replica).and_then(|entry| replica_op(&entry.state)) else {
        // Nothing was claimed to load on: the target is standing already, which
        // is a load beside a resident (T14) rather than a swap.
        settle_resident(core, target);
        return;
    };
    start_load_on(core, target, replica, op, now, effects);
}

/// Start one replica's claimed load (S1 step 7): the room the load needs is made
/// first (rule R4.6, and R4.2 - a wake is never checked), the `StartOp` goes out with
/// the wake credit it earns, the record's op follows it, and the VRAM gate holds the
/// start back where the free VRAM is not there yet.
///
/// The room check runs before the VRAM one because the VRAM wait releases its own
/// held `StartOp` when the reading comes up (`schedule::vram`), and a start that
/// goes out that way has had no check of its own: a load the VRAM holds waits with
/// its room already made.
///
/// P1 / S1 step 7: a pool's replicas load one at a time, and [`finish_swap`] calls
/// this for the next one on every answer but the last.
fn start_load_on(
    core: &mut Core,
    model: ModelId,
    replica: ReplicaId,
    op: OpId,
    now: Instant,
    effects: &mut Vec<Effect>,
) {
    let kind = core.ops.get(&op).map_or(OpKind::Load, |record| record.kind);
    let credit_mib = wake_credit(core, replica, kind);
    if let Some(swap) = core.swap.as_mut() {
        swap.op = Some(op);
    }
    if kind == OpKind::Load && weights_load(core, replica) {
        match ram::check_load(core, model, replica, waking_credit(core, model), now, effects) {
            RoomCheck::Go => {}
            // The room is being made: the evict went out with the reading to decide
            // on, and no engine start goes out until it answers ([`resume_room`]).
            RoomCheck::Hold => return,
            RoomCheck::Refuse(error) => {
                refuse_load(core, model, &error, now, effects);
                return;
            }
        }
    }
    if kind == OpKind::Load && !vram::gate(core, model, replica, op, credit_mib, now, effects) {
        return;
    }
    effects.push(Effect::StartOp {
        op,
        replica,
        kind,
        credit_mib,
    });
    // S1 step 7's engine start carries the machine's VRAM reserve (the figure
    // a later-loaded model applies too, `serve/tests/test_router.py`
    // `Swap::test_a_reserve_applies_to_the_models_loaded_later`): the line and
    // the `ApplyVramReserve` effect that puts it on the engine once it is up.
    if kind == OpKind::Load {
        effects.extend(crate::core::transitions::reserve_effects(core, replica, false));
    }
}

/// R4.6 step 5's refusal at S1 step 7 (rules R4.10 and F1): the load is answered
/// `RamShort` and the swap goes the way a failed load's does. The one owner of it
/// is [`super::fail::fail_end`] (the review's core): every op the swap opened
/// leaves the table - the refused replica's claim and the op that carried it -
/// every claimed replica goes back to where it was (the wakes the claim took go
/// back to the cache books, asleep, with their MiB, R3.3), F7's cleanup ends the
/// placement the load tried, the head's pick ends, its batch is failed once with
/// F2's text and the raw failure stands on the model (F3), and the swap goes -
/// only if it is that swap. Nothing was started and nothing more was ended, and
/// the queue moves on: a later request tries again.
fn refuse_load(core: &mut Core, model: ModelId, error: &Outcome, now: Instant, effects: &mut Vec<Effect>) {
    super::fail::fail_end(core, model, error, now, effects);
}

/// True where this replica's engine is coming up with weights (rule R4.6 step 1): a
/// wake is not a weights load, so the RAM guard neither checks nor refuses it
/// (rule R4.2).
fn weights_load(core: &Core, replica: ReplicaId) -> bool {
    matches!(
        core.replicas.get(&replica).map(|entry| &entry.state),
        Some(ReplicaState::Loading {
            kind: LoadKind::Weights,
            ..
        })
    )
}

/// The RAM this swap's wakes of `model`'s own replicas free during the load (rule
/// R4.6 step 3: `credit = Σ _waking[r]` over the replicas of `svc` the swap is
/// waking; `docs/design.md` §4.2 #6: per replica, once). The claim at S1 step 2 took
/// the parked copies out of the cache books, which is where their held figure was, so
/// the swap's own record is what is left to read.
fn waking_credit(core: &Core, model: ModelId) -> u64 {
    let replicas = core
        .models
        .get(&model)
        .map_or_else(Vec::new, |entry| entry.replicas.clone());
    core.swap.as_ref().map_or(0, |swap| {
        swap.waking
            .iter()
            .filter(|(replica, _)| replicas.contains(replica))
            .map(|(_, held_mib)| *held_mib)
            .sum()
    })
}

/// The restart of a start that exited before its READY line (task 12d's, landed
/// by 5e; `ProcessEngine.restart`, `serve/engine/process.py` L713-740, reached from
/// `Service.ensure_loaded` L510-527): a try inside `RESTART_TRIES` and
/// `RESTART_WINDOW_S` is taken again on a fresh op, the VRAM reserve the replica
/// keeps is re-applied with it (`serve/service.py` L523-527), and once the tries are
/// used up the failure is F1's and the batch goes with it.
///
/// `None` where there is no try left, or where the engine never had a process to
/// retry on: `ProcessEngine.restart` re-raises when `self.proc is None` ("the
/// program could not be started: a retry cannot help",
/// `serve/engine/process.py` L723-725). The evidence at Core level is the pid the
/// replica's `Loading` state carries (rule R1.2's `Loading.pid`, "the process, once
/// it was spawned"): `registry::on_spawned` books it when the start forks, and it
/// is the one book that survives the start's end. `Core::pids` is NOT it - the
/// actor's `Event::ProcessExited` can take the tree out of the books before the
/// op's `OpDone(Err)` is handled (the two reports race, design.md §3.1), and a
/// gate that reads the tree then reads "no process ever existed" and drops the try -
/// the start-up race a failed first launch died on (B6). A replica no
/// `Event::Spawned` ever named - a launch refused before it forked - carries no
/// pid and has nothing to retry.
///
/// The retry runs under a FRESH generation, never the failed start's: the engines
/// refuse a reused one (`OpenAiChildBackend::start_engine` /
/// `BasaltBackend::claim_start`'s `last_generation.fetch_max`, "generation ... was
/// already used"), so reusing it would turn the retry into a second failure and
/// spend the last try on a refusal no engine ever saw (design.md §4.1: generations
/// are never reused).
///
/// `None` is the caller's to fail.
pub(crate) fn restart_load(
    core: &mut Core,
    op: OpId,
    replica: ReplicaId,
    error: &Outcome,
    now: Instant,
) -> Option<Vec<Effect>> {
    let model = core.replicas.get(&replica).map(|entry| entry.model)?;
    let state = core.replicas.get(&replica).map(|entry| entry.state.clone())?;
    // The engine had a process to retry on exactly where the load's own state names
    // one: the pid `registry::on_spawned` booked, which outlives the start's end
    // (B6). A state that is not a load carrying a pid - a launch refused before it
    // forked - has nothing to retry.
    if !matches!(&state, ReplicaState::Loading { pid: Some(_), .. }) {
        return None;
    }
    let (tries, at) = vram::next_try(core, replica, now)?;
    core.ops.remove(&op);
    // A fresh generation, never the spent one (B6): the backends refuse a reused
    // generation, so the retry must draw a new one here.
    let generation = core.next_generation();
    let next = core.next_op();
    if let Some(entry) = core.replicas.get_mut(&replica) {
        entry.state = ReplicaState::Loading {
            op: next,
            placement: carried_placement(&state),
            generation,
            pid: None,
            kind: LoadKind::Weights,
        };
    }
    core.restarts.insert(replica, crate::core::state::Restart { tries, at });
    let deadline = now + OP_DEADLINE;
    core.ops.insert(
        next,
        Op {
            target: replica,
            kind: OpKind::Load,
            deadline,
        },
    );
    core.next_deadline = Some(core.next_deadline.map_or(deadline, |before| before.min(deadline)));
    let name = core
        .models
        .get(&model)
        .map_or_else(|| model.0.to_string(), |entry| entry.name.clone());
    let mut effects = vec![
        Effect::Log {
            line: format!(
                "{name} did not start ({error}); the engine did not start (try {tries} of {RESTART_TRIES}), retrying"
            ),
        },
        Effect::StartOp {
            op: next,
            replica,
            kind: OpKind::Load,
            credit_mib: 0,
        },
    ];
    // The reserve the replica keeps free is re-applied after the restart
    // (`serve/service.py` L523-527): the one line and the `ApplyVramReserve`
    // effect every start says, from the figure in `Core::vram_reserve`.
    effects.extend(crate::core::transitions::reserve_effects(core, replica, true));
    if let Some(swap) = core.swap.as_mut() {
        swap.op = Some(next);
    }
    Some(effects)
}

/// A `Load` op's answer (S1 step 7's end).
///
/// R4.3: a weights load that ended measured its RAM, or could not. R1.9: the
/// load's success ends the pick. T13 step 9: a load that ended well finishes the
/// swap, and it is there - [`finish_swap`], once the whole model has loaded and
/// not per replica answer (P1) - that R1.6 moves the round-robin past the
/// placement a SUCCESSFUL load used; a failed load, a pick or a read never moves
/// it.
///
/// A load answers [`OpResult::Loaded`] or an error and nothing else: the other
/// variants are the answers of the kinds `park` and `sleep` own, and one of them
/// here would leave the swap's record pointing at an engine that never came up
/// (F1's batch, task 5e).
pub(crate) fn load_answered(
    core: &mut Core,
    op: OpId,
    replica: ReplicaId,
    result: &Result<OpResult, Outcome>,
    now: Instant,
    effects: &mut Vec<Effect>,
) {
    let Some(model) = core.replicas.get(&replica).map(|entry| entry.model) else {
        return;
    };
    match result {
        Ok(OpResult::Loaded { measured_mib }) => {
            let measured = ram::on_load_measured(core, replica, *measured_mib);
            // R4.4 `_save_need` (P6.14): a measured load keeps its need in the ledger
            // under the replica's key; an unkeyable replica saves nothing.
            let mut measured = measured;
            if measured_mib.is_some() {
                if let Some((_, key)) = ram::need_keys(core, model).into_iter().find(|(r, _)| *r == replica) {
                    measured.extend(ram::save_measured_need(core, replica, &key));
                }
            }
            // A model that has never been requested idles from its load time
            // (Python's `started_at` fallback, `serve/service.py` L864): the
            // load is the bound's base when no request has stamped one. The
            // grant of the request that made it load stamps the same instant
            // (T7), so this only reaches a load no turn was granted for.
            if let Some(entry) = core.models.get_mut(&model) {
                if entry.last_request_at.is_none() {
                    entry.last_request_at = Some(now);
                }
                // The one place a load is recorded as succeeded (the answer a
                // pool's every replica gives lands here too, one count each):
                // the eager start-up load's row poll reads the count beside
                // the state word, because a re-place can unload the model
                // between two polls and the `loaded` the poll missed is then
                // read from here (2026-12-19, the shrink that ended the model
                // 0.1 ms after the load).
                entry.loads_done = entry.loads_done.saturating_add(1);
            }
            choice::end_choice(core, model);
            // F3 (`serve/router.py` L1410): the load succeeded, so the failure it
            // carried is gone - the row says "loaded" again - and so is the boot
            // error kept for the requests that waited for that start, and the
            // replica's restart tries (task 12d's, landed by 5e).
            core.errors.remove(&model);
            core.boot_error.remove(&model);
            core.restarts.remove(&replica);
            finish_swap(core, op, replica, model, now, effects);
            effects.extend(measured);
        }
        // R1.9: a failed load ends the pick. F1's error record (`errors`) and the
        // failed batch are task 5e's.
        Err(_) => {
            choice::end_choice(core, model);
        }
        // A load that answered anything else ran no weights load: it moves no
        // pointer, ends no pick and remembers no need.
        Ok(
            OpResult::Done
            | OpResult::Parked { .. }
            | OpResult::Busy
            | OpResult::NotLoaded
            | OpResult::Unsupported
            | OpResult::EndedAsleep { .. }
            | OpResult::Refused(_)
            | OpResult::Already,
        ) => {}
    }
}

/// The swap's load ended well (T13 step 9, `serve/router.py` L1400-1416): the
/// op leaves the table, the engine is resident on the placement and generation the
/// load ran under, the model joins `residents` and becomes `current`, the swap is
/// counted and its record goes - after which the worker pass serves the batch
/// that made it load (T8).
///
/// Rule T13 step 9, `docs/design-rules-scheduling.md` §1.
fn finish_swap(core: &mut Core, op: OpId, replica: ReplicaId, model: ModelId, now: Instant, effects: &mut Vec<Effect>) {
    core.ops.remove(&op);
    // The engine's own pid first, then its sidecars (rule R1.2 `_own_pids`): the
    // books hold the tree `Event::Spawned` brought and the state names the one
    // the router would kill. `None` where the actor has not reported one.
    let pid = core.pids.get(&replica).and_then(|tree| tree.first().copied());
    let (placement, generation) = core.replicas.get(&replica).map_or((None, None), |entry| {
        (carried_placement(&entry.state), replica_generation(&entry.state))
    });
    mark_resident(core, replica, placement, generation, pid);
    // S1 step 7 with a pool (P1): the next replica's weights load starts now, and
    // the swap - `residents`, `current`, the count - finishes with the last one.
    if let Some(next) = pool::next_loading(core, model) {
        if let Some(op) = core.replicas.get(&next).and_then(|entry| replica_op(&entry.state)) {
            start_load_on(core, model, next, op, now, effects);
            return;
        }
    }
    // R1.6 (`_round_up`, T13 step 9): the pointer moves once per **model load**,
    // past the placement the model loaded on - not once per replica answer. A
    // pool's replicas load through one swap (S1 step 7), so the move belongs here,
    // where the model's load has ended well; a replica that loaded and a model
    // whose load then failed move it nothing (R1.6: only a successful load does).
    choice::round_up(core, model);
    settle_resident(core, model);
}

/// The move an engine that is up makes the replica's state: [`ReplicaState::Resident`]
/// on the placement, generation and pid the caller read, with no drain standing on
/// it. A `None` generation is a fresh one (design.md §4.1: generations are never
/// reused), and a replica the core does not know keeps no state.
///
/// The swap's load answer ([`finish_swap`], T13 step 9), the failure of a swap's
/// ending on an engine still up (`schedule::on_op_done`'s S1 exception path) and the
/// ending that did not end the replica ([`super::fail::unended`], R2.4 step 2/F10)
/// are the three moves of it, so it is one function and not three copies.
pub(crate) fn mark_resident(
    core: &mut Core,
    replica: ReplicaId,
    placement: Option<PlacementId>,
    generation: Option<Generation>,
    pid: Option<u32>,
) {
    let generation = generation.unwrap_or_else(|| core.next_generation());
    if let Some(entry) = core.replicas.get_mut(&replica) {
        entry.state = ReplicaState::Resident {
            placement,
            generation,
            pid,
            draining: None,
            drain_deadline: None,
        };
    }
}

/// T13 step 9's end of a swap: the model is resident and `current`, the swap is
/// counted and its record goes. `current` names a resident (T12, invariant
/// `CurrentNotResident`) and co-resident OFF keeps at most one of them. A record
/// of another model's swap is left standing: the worker pass makes no decision
/// while one is in flight (T13's preamble), and dropping it here would let the
/// next pass decide over an engine that is still coming up.
///
/// The count belongs to the model joining `residents`, and not to every settle:
/// the restart of a resident whose engine died (round 2's item 1,
/// [`super::restart_dead_engine`]) reaches here through a swap with no olds, and
/// the Python counts no swap for it. T13 step 7's `head is current` branch goes
/// to `_grant_batch` and never opens a swap, and the restart is `Service.load`'s
/// own `ensure_loaded` (`serve/service.py` L718-728 -> L441-460), so the worker's
/// `_swap` does not run and `self.swaps += 1` (`serve/router.py` L1409, on the
/// `_swap` success alone) is not reached. Both of the Python's swap openings -
/// step 5 (`head not in residents`) and step 7 (`head is not current`, which with
/// co-resident off is the same reading, T12) - are over a head that is not a
/// resident, so "was not already counted" is exactly the Python's condition.
///
/// Tests: `swap::a_restart_of_a_dead_engine_counts_no_swap`.
fn settle_resident(core: &mut Core, model: ModelId) {
    let joined = !core.residents.contains(&model);
    if joined {
        core.residents.push(model);
    }
    core.current = Some(model);
    if joined {
        core.swaps += 1;
    }
    if core.swap.as_ref().is_some_and(|swap| swap.target == model) {
        core.swap = None;
    }
}

/// The olds (S5) of a swap to `head` and the card-share fallback lines for
/// them, read before any state change: opening the first old's ending moves
/// its replica out of `Resident`, so a refusal read afterwards would no
/// longer see the old as loaded and lose the `free ... < budget ...` reason.
///
/// With co-resident off at most one model is resident at a time (T12), so
/// the old is `current`; with co-resident on it is every non-hold resident
/// that conflicts with the head, in residents order, which the worker pass
/// reads before it decides whether the swap may start at all (T13 step 5d).
/// A load beside (T14) reaches here with a head that conflicts with no
/// resident, so its list is empty and the swap opens on the load itself.
fn olds_and_refusals(core: &Core, head: ModelId) -> (Vec<ModelId>, Vec<(String, SwapNote)>) {
    // S5: a head is never its own old. The restart of a resident whose engine
    // died (round 2's item 1) reaches here with the head itself resident, and
    // an old that is the head would open an ending on an engine the core has
    // already lost - the swap with no olds the restart is. The facts are
    // built only with co-resident on: with it off nothing reads them.
    let facts: Vec<ResidentFacts> = if core.config.co_resident {
        core.residents
            .iter()
            .copied()
            .map(|resident| ResidentFacts {
                model: resident,
                running: 0,
                queued: 0,
                conflicts_head: choice::conflicts(core, head, resident),
                hold: coresident::is_hold(core, resident),
                cached_tokens: 0,
                streak: 0,
            })
            .collect()
    } else {
        Vec::new()
    };
    let olds = swap_policy::victims(
        SwapPolicy::from_config(core.config.swap_fewest_tokens, core.config.swap_fairness),
        head,
        core.config.co_resident,
        core.current,
        &facts,
    );
    let mut refusal_lines: Vec<(String, SwapNote)> = Vec::new();
    for old in &olds {
        if let Some((card, why)) = choice::share_refusal_card(core, head, *old) {
            let head_name = core
                .models
                .get(&head)
                .map_or_else(|| head.0.to_string(), |entry| entry.name.clone());
            let old_name = core
                .models
                .get(old)
                .map_or_else(|| old.0.to_string(), |entry| entry.name.clone());
            let line =
                format!("[server] card-share: {head_name} cannot join {old_name} on card {card}: {why}; swapping");
            let note = SwapNote {
                kind: "cannot_join",
                model: head_name.clone(),
                cards: card.to_string(),
                for_model: old_name.clone(),
                message: line.strip_prefix("[server] ").unwrap_or(&line).to_string(),
            };
            refusal_lines.push((line, note));
        }
    }
    (olds, refusal_lines)
}

/// P6.5 `fewest-tokens` fairness book (rule R1.5 step 2): only under
/// `fewest-tokens` with co-resident on, each resident old's streak grows by
/// one (saturating) and every other resident's entry is dropped. A swap
/// with no olds ends nobody, so it is not a victim choice and changes
/// nothing. Non-resident models keep their entry. Called right after
/// `swap.op` is set in [`start_swap`], so the `olds` read here are the ones
/// read before any state change.
fn record_victim_streaks(core: &mut Core) {
    if !matches!(
        SwapPolicy::from_config(core.config.swap_fewest_tokens, core.config.swap_fairness),
        SwapPolicy::FewestTokens { .. }
    ) {
        return;
    }
    if !core.config.co_resident {
        return;
    }
    let olds: Vec<ModelId> = core.swap.as_ref().map_or_else(Vec::new, |swap| swap.olds.clone());
    if olds.is_empty() {
        return;
    }
    for resident in core.residents.clone() {
        if olds.contains(&resident) {
            let entry = core.victim_streak.entry(resident).or_insert(0);
            *entry = entry.saturating_add(1);
        } else {
            core.victim_streak.remove(&resident);
        }
    }
}

/// Start the swap to `head` (T13 step 8, rule S2): the record, and the one
/// effect that opens it - the first old's engine ending, or the target's
/// loading when there is no old.
///
/// Rule S2, `docs/design-rules-scheduling.md` §2. The opening op joins the
/// core's op table with its deadline and the replica's state moves to the one
/// that carries it ([`open_op`]); with olds, the target's first replica is
/// claimed for the load as well (S1 step 3; [`claim_load`]), and the phases
/// themselves are [`ended_old`]'s and [`start_loading`]'s: the olds end one at a
/// time, the load starts on the last one's answer, and `current` and `residents`
/// move with them.
pub(crate) fn start_swap(core: &mut Core, head: ModelId, now: Instant, effects: &mut Vec<Effect>) {
    // The olds and the card-share fallback lines, read first, before any
    // state change below.
    let (olds, refusal_lines) = olds_and_refusals(core, head);
    // R1.8 / S1 with co-resident on: the worker places the head before the swap
    // opens its load, so the load starts on the placement the router picked and
    // the line it says names that placement. `waiting_before` is rule T6's list -
    // empty for the head of the queue, whose own turn is the first, and the list
    // T14's load beside has models ahead of it.
    //
    // With co-resident off the worker never places (T13 step 7,
    // `serve/router.py` L1365-1373): a placed model loads through `Service.load`,
    // which stands on `placements[0]` when nothing is active
    // (`serve/service.py` L725-726; the review's item 6) - the model's first
    // placement, with no pick made for it.
    if core.config.co_resident {
        let waiting = coresident::waiting_before(core, head);
        // The `use` half of the worker's `_place` (PL1a followup): the same
        // moved / standing composition `placements::place` and the worker
        // pass's step 5c make - a pick that moved the head hands it to
        // `use_placement`, and a head that stands where it stands is moved by
        // nothing. A pass that reaches here through step 5c has already
        // composed it, so this reads as standing-stands and opens no second
        // `use`.
        let standing = core.models.get(&head).and_then(|entry| entry.active);
        effects.extend(choice::place(core, head, &waiting));
        let moved = core.models.get(&head).and_then(|entry| entry.active);
        if moved != standing {
            if let Some(placement) = moved {
                effects.extend(crate::placements::use_placement(core, head, placement, now));
            }
        }
    } else if let Some(first) = core
        .models
        .get(&head)
        .filter(|entry| entry.active.is_none())
        .and_then(|entry| entry.placements.first().copied())
    {
        effects.extend(crate::placements::use_placement(core, head, first, now));
    }
    // With co-resident off at most one model is resident at a time (T12), so
    // the old is `current`; with co-resident on it is every non-hold resident
    // that conflicts with the head, in residents order, which the worker pass
    // reads before it decides whether the swap may start at all (T13 step 5d).
    // A load beside (T14) reaches here with a head that conflicts with no
    // resident, so its list is empty and the swap opens on the load itself.
    // S1 step 5's first old ends before the target loads; with no old the
    // opening is the load itself (S1 step 7). The opening's kind is this flag
    // and nothing else: the ending opens through the unload's one door
    // (`super::fail::open_unload`, task A5), the load through [`open_op`].
    let (replica, ending) = match olds.first() {
        Some(old) => (first_replica(core, *old), true),
        None => (first_replica(core, head), false),
    };
    let Some(replica) = replica else {
        return;
    };
    // R1.8 / S1 step 3: a swap needs an engine on both sides - one to end on the
    // old and one to load on the head. A head that is not resident and has no
    // engine cannot be swapped to, and opening the swap anyway leaves a target
    // that is neither resident nor carrying an op, which is exactly what the
    // invariant `SwapTargetUnknown` refuses. A hold's fresh model is that head:
    // `holds`' booking queues its preload turn (R2.3) before the drain (task
    // 9b) has given it an engine, so no swap opens and the turn waits in the
    // queue rather than opening a load nothing can run.
    if !core.residents.contains(&head)
        && !core.models.get(&head).is_some_and(|entry| {
            entry.replicas.iter().any(|replica| {
                core.replicas.get(replica).is_some_and(|replica| {
                    replica.model == head
                        && matches!(
                            replica.state,
                            ReplicaState::Cold | ReplicaState::Parked { .. } | ReplicaState::Asleep { .. }
                        )
                })
            })
        })
    {
        return;
    }
    let has_olds = !olds.is_empty();
    let phase = if has_olds {
        SwapPhase::Unloading
    } else {
        SwapPhase::Loading
    };
    let first_old = olds.first().copied();
    core.swap = Some(Swap {
        op: None,
        target: head,
        from: first_old,
        olds,
        phase,
        since: now,
        waiting: core.queue.len(),
        waking: Vec::new(),
    });
    // S7: with the model cache on the first old is parked instead of ended (rule
    // S7, R3.2); the park is booked here and its answer, the cache's book and the
    // hand-back back to this swap are `crate::park::old`'s. An old the cache is
    // off for, or one whose engine is not loaded, is ended as it always was.
    let mut parked = Vec::new();
    let claimed = first_old
        .filter(|_| core.config.cache_mib != 0)
        .and_then(|old| first_replica(core, old))
        .and_then(|old_replica| crate::park::old::open(core, old_replica, now, &mut parked));
    let op = if let Some(op) = claimed {
        op
    } else if ending {
        // The one door (task A5): the old's ending opens through the unload's
        // owner, and its start goes out with the op. Where the engine's state
        // cannot carry the op - a `Stuck` engine whose process survived its
        // ending, an engine already exiting - the same refusal [`open_ending`]
        // gives an old it cannot name: opening the swap anyway would point it
        // at a target that is neither resident nor loading, which is exactly
        // what the invariant `SwapTargetUnknown` refuses, and the actor would
        // run an engine op the core never booked. No swap opens; the head waits
        // for the engine's state to end.
        let Some(op) = super::fail::open_unload(core, replica, now, effects) else {
            core.swap = None;
            effects.extend(parked);
            return;
        };
        op
    } else {
        let op = core.next_op();
        open_op(core, replica, op, OpKind::Load, now);
        if !core.ops.contains_key(&op) {
            // The engine's state cannot carry this op - the same refusal above.
            core.swap = None;
            effects.extend(parked);
            return;
        }
        op
    };
    if let Some(swap) = core.swap.as_mut() {
        swap.op = Some(op);
    }
    // P6.5 `fewest-tokens` fairness book: the swap has really opened now
    // (every early return above cancels it).
    record_victim_streaks(core);
    // Card-share fallback (docs/card-share-design.md): an old ended for the
    // head on a card the pair would have shared had only the total or the
    // free-VRAM rule (or a third model) not failed says so, once per old. The
    // lines were read at the top, before the ending above changed state.
    for (line, note) in refusal_lines {
        effects.push(Effect::Log { line });
        effects.push(Effect::SwapNote(note));
    }
    effects.extend(parked);
    // S1 step 3 runs on every swap, with olds or not: the target's replicas are
    // all marked loading before the first `StartOp` goes out (P1).
    claim_load(core, head, now);
    if claimed.is_none() && !ending {
        // S1 step 7 on the opening itself: a swap with no old starts its load
        // here, so the room the load needs is made before this engine start too
        // (R4.6, and R4.2: a wake - a parked target's own load - is never
        // checked). With an old the opening effect is the park or the ending,
        // which [`open_parking`] and the branch above booked.
        start_load_on(core, head, replica, op, now, effects);
    }
}

/// Claim the target's first replica for the swap's load (S1 step 3: the new
/// model's replicas are marked loading before the olds end; the invariant "a
/// swap's target is resident or loading" reads the claim off the first
/// replica). The load's op joins the table with its deadline; its `StartOp`
/// effect goes with the phase that runs the load ([`start_loading`], S1 step 7),
/// and a replica that already carries an op needs no claim.
fn claim_load(core: &mut Core, target: ModelId, now: Instant) {
    // S1 step 3 claims every replica of the target, not only the primary (P1):
    // `loading = True` is set on each before the olds end, and the load itself
    // runs one at a time ([`start_loading`], [`finish_swap`]). A replica that
    // already carries an op - the first of them, whose `StartOp` the opening effect
    // carries - needs no claim.
    for replica in pool::unclaimed(core, target) {
        let op = core.next_op();
        open_op(core, replica, op, OpKind::Load, now);
    }
}

/// The wake credit a `Load` carries (`docs/design.md` §4.2 #6, R4.6 step 3):
/// the RAM the wake of this replica will free - what its parked state holds -
/// and 0 for every other kind and every state that is not parked.
///
/// The swap's claim takes a parked replica out of the cache books at S1 step 2, so
/// once it has claimed one the figure is the `Swap::waking` record of it; a swap
/// that has not claimed it yet - the opening of one with no olds, which reads the
/// credit before it claims - still reads the state, and R3.3's figure stays with
/// parking so there is one source for it (`docs/plan.md` §7.4).
fn wake_credit(core: &Core, replica: ReplicaId, kind: OpKind) -> u64 {
    if kind != OpKind::Load {
        return 0;
    }
    if let Some(held_mib) = claimed_credit(core, replica) {
        return held_mib;
    }
    crate::park::wake::credit(core, replica)
}

/// The RAM the wake of `replica` this swap claimed will free, or `None` where the
/// swap has not claimed it (rule R4.6 step 3's `_waking`: per replica, once).
fn claimed_credit(core: &Core, replica: ReplicaId) -> Option<u64> {
    core.swap
        .as_ref()?
        .waking
        .iter()
        .find_map(|(waking, held_mib)| (*waking == replica).then_some(*held_mib))
}

/// The load kind an opening `Load` starts under (S1 step 3: a parked replica
/// is woken, every other state loads weights; R4.2: the RAM guard never
/// refuses a wake).
fn load_kind_of(state: &ReplicaState) -> LoadKind {
    match state {
        ReplicaState::Parked { .. } => LoadKind::Wake,
        ReplicaState::Cold
        | ReplicaState::Loading { .. }
        | ReplicaState::Resident { .. }
        | ReplicaState::Asleep { .. }
        | ReplicaState::Waking { .. }
        | ReplicaState::Parking { .. }
        | ReplicaState::Sleeping { .. }
        | ReplicaState::Unloading { .. }
        | ReplicaState::Exiting { .. }
        | ReplicaState::Killing { .. }
        | ReplicaState::Stuck { .. } => LoadKind::Weights,
    }
}

/// The state an op leaves a replica in, or `None` where the state cannot carry
/// the op's kind (design.md §4.1: one live op per replica, and it matches the
/// state). A state that already carries an op, or one that is not for this
/// kind, keeps its state: which op each replica of a swap runs (S1 steps 5-7)
/// is task 5b's.
fn opening_state(state: &ReplicaState, op: OpId, kind: OpKind, generation: Generation) -> Option<ReplicaState> {
    match state {
        ReplicaState::Resident { placement, pid, .. } => match kind {
            OpKind::Unload => Some(ReplicaState::Unloading {
                op,
                placement: *placement,
                generation,
                pid: *pid,
            }),
            OpKind::Load | OpKind::Park | OpKind::Evict | OpKind::Sleep | OpKind::WakeFromSleep => None,
        },
        ReplicaState::Cold | ReplicaState::Parked { .. } => match kind {
            OpKind::Load => Some(ReplicaState::Loading {
                op,
                placement: carried_placement(state),
                generation,
                pid: None,
                kind: load_kind_of(state),
            }),
            OpKind::Unload | OpKind::Park | OpKind::Evict | OpKind::Sleep | OpKind::WakeFromSleep => None,
        },
        // S1 step 5: a sleeping engine is ended without a wake, so the swap's
        // ending runs on it and the state that carries it is an ending's. F10's
        // idle sleep is the other way round: the model stays resident asleep and
        // the next request wakes it, which is a wake and not a swap.
        ReplicaState::Asleep { .. } => match kind {
            OpKind::Load => Some(ReplicaState::Loading {
                op,
                placement: carried_placement(state),
                generation,
                pid: None,
                kind: load_kind_of(state),
            }),
            OpKind::Unload => Some(ReplicaState::Unloading {
                op,
                placement: carried_placement(state),
                generation,
                pid: None,
            }),
            OpKind::WakeFromSleep => Some(ReplicaState::Waking {
                op,
                placement: carried_placement(state),
                generation,
            }),
            OpKind::Park | OpKind::Evict | OpKind::Sleep => None,
        },
        ReplicaState::Loading { .. }
        | ReplicaState::Waking { .. }
        | ReplicaState::Parking { .. }
        | ReplicaState::Sleeping { .. }
        | ReplicaState::Unloading { .. }
        | ReplicaState::Exiting { .. }
        | ReplicaState::Killing { .. }
        | ReplicaState::Stuck { .. } => None,
    }
}

/// The op joins the core's table with its deadline (design.md §4.1: ops carry
/// never-reused ids and deadlines; M6: every non-idle state has a deadline),
/// the replica's state moves to the one that carries it, and the core's next
/// deadline arms at the op's, so the actor's timer ticks there and the sweep
/// fails the op when it runs out.
///
/// A replica whose state cannot carry the kind keeps its state and no op is
/// registered, so nothing is asked of the actor for it: the swap's phases run
/// the per-replica op selection over every replica of a pool ([`open_ending`],
/// [`start_loading`] and [`finish_swap`], S1 steps 3, 5 and 7; rule P1).
///
/// The `pub(crate)` is the unload's one door (task A5): [`super::fail::open_unload`]
/// is the only place an `Unload` op is opened, and it opens through this gate.
pub(crate) fn open_op(core: &mut Core, replica: ReplicaId, op: OpId, kind: OpKind, now: Instant) {
    // The generation the op starts under: the replica's own where it has one,
    // a fresh one where it has none (design.md §4.1: generations are never
    // reused).
    let generation = core
        .replicas
        .get(&replica)
        .and_then(|entry| replica_generation(&entry.state))
        .unwrap_or_else(|| core.next_generation());
    // S1 step 2's figure, read before the state that carries it moves: what a
    // parked replica holds is what rule R4.6 step 3 credits, and the claim takes it
    // out of the cache books below - the books are where it lived and nowhere else.
    let held_mib = crate::park::wake::credit(core, replica);
    let Some(entry) = core.replicas.get_mut(&replica) else {
        return;
    };
    let Some(state) = opening_state(&entry.state, op, kind, generation) else {
        return;
    };
    if matches!(entry.state, ReplicaState::Parked { .. }) {
        // S1 step 2: a swap takes every replica of its target that is parked
        // out of the cache before it loads it.
        core.cache.entries.retain(|(booked, _)| booked != &replica);
        // ... and the swap keeps the figure it held, once per replica: the room
        // check at S1 step 7 credits it from here, because the books no longer
        // carry it (rule R4.6 step 3's `_waking`, `docs/design.md` §4.2 #6). A
        // `Parked` replica is claimed by a `Load` only, and only for the swap under
        // way, so the record it lands in is that swap's.
        if let Some(swap) = core.swap.as_mut() {
            if !swap.waking.iter().any(|(waking, _)| *waking == replica) {
                swap.waking.push((replica, held_mib));
            }
        }
    }
    entry.state = state;
    let deadline = now + OP_DEADLINE;
    core.ops.insert(
        op,
        Op {
            target: replica,
            kind,
            deadline,
        },
    );
    core.next_deadline = Some(core.next_deadline.map_or(deadline, |at| at.min(deadline)));
}

/// A model's first engine, the primary (P1), or `None` where it has none.
fn first_replica(core: &Core, model: ModelId) -> Option<ReplicaId> {
    core.models.get(&model)?.replicas.first().copied()
}
