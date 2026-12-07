//! Grant/leave/turn scheduling and the grant rule (`docs/plan.md` §6, tasks
//! 5a–5e).
//!
//! Task 5a owns the turn half of the worker pass: a request takes a turn and is
//! granted when its model is current and nothing holds it back (T2, T3, T7),
//! queued in arrival order otherwise; a leave frees its place and grants the
//! next queued request of the current model (T11, T8); when the current model
//! has nothing running or queued and another model waits, the swap to the first
//! waiting model starts (T13 steps 7 and 8, S2). The swap's own phases (S1),
//! the co-resident admission (T4, T5), the pool's replica choice (P2) and the
//! failed-load batch (F4) belong to tasks 5b–5e and are stubbed below.

use std::time::Instant;

use crate::bounds::HOLD_BEAT_S;
use crate::core::state::{Core, Tombstone};
use crate::core::transitions::replica_generation;
use crate::core::types::{
    Effect, Generation, Join, ModelId, OpId, OpKind, OpResult, Outcome, ReplicaId, ReplicaState, Reply, Swap,
    SwapPhase, Turn, TurnId, TurnKind, TurnState, Unload,
};

/// The message the Python raises for a turn refused during a stop (T2 step 1,
/// F11): `EngineDied("the server is stopping")`, `serve/router.py` L709-710.
const STOPPING: &str = "the server is stopping";

/// The message the Python raises for a turn refused while the GPU control is
/// held (T2 step 2, E1): `serve/router.py` L711-712.
const GPU_CONTROL_HELD: &str = "GPU control is held; POST /wake before using the model";

/// The model a tombstone names when the report came before the model was ever
/// known: ids are never reused and every counter starts at 1, so 0 is no model.
const UNKNOWN_MODEL: ModelId = ModelId(0);

/// A request takes a turn (rule T2): `stopping` refuses it, the sleep gate
/// refuses it, otherwise it is granted at once when its model is current and
/// nothing holds it back (T3) and it takes a place in the queue otherwise
/// (T2 step 4), after which the worker pass decides.
///
/// Rule T2, `docs/design-rules-scheduling.md` §1 step 1-4. A turn refused here
/// is recorded failed and answered once; no engine starts for it.
pub fn on_join(core: &mut Core, join: &Join, now: Instant) -> Vec<Effect> {
    // design.md §3.2: `Leave` travels on the unbounded channel and `Join` on
    // the bounded one, so a leave can overtake its join; the tombstone says the
    // id is spent and the request is gone.
    if core.tombstones.remove(&join.turn).is_some() {
        return vec![spent(join.turn, "joined after it had left")];
    }
    // A model the core does not know is not registered yet: the handler holds
    // the request for it (`Router.await_model`, `serve/router.py` L567-576, at
    // most `REGISTER_WAIT_S`) and sends this `Join` only once it is, so a turn
    // for an unregistered model would be one no model accounts for (invariant
    // I1) and nothing is answered here. Task 12c owns the wait and its 503.
    if !core.models.contains_key(&join.model) {
        return Vec::new();
    }
    if core.stopping {
        return refused(
            core,
            join,
            Outcome::EngineDied {
                message: STOPPING.to_string(),
            },
        );
    }
    if core.sleep.external_sleep.is_some() || core.sleep.op.is_some() {
        return refused(
            core,
            join,
            Outcome::GpuBusy {
                message: GPU_CONTROL_HELD.to_string(),
            },
        );
    }
    core.turns
        .insert(join.turn, turn_of(join, TurnState::Queued { at: now }));
    if admit(core, join.model) {
        if let Some(effect) = grant(core, join.turn) {
            return vec![effect];
        }
    }
    core.queue.push_back(join.turn);
    schedule(core, now)
}

/// A turn leaves, before or after its grant (rule T11): the counters move, a
/// queued turn loses its place, the turn is `Left`, its model's pick goes when
/// no turn of it is left, and the worker re-decides.
///
/// Rule T11, `docs/design-rules-scheduling.md` §1. The session sends this only
/// once the engine has released the request (`Event::RequestEnded`); a handler
/// that gives up before its grant sends `Event::Unsubmitted`. A turn the core
/// has never seen, or one that already left, is spent: it is logged and
/// ignored, never a panic (design.md §3.2, §4.1).
pub fn on_leave(core: &mut Core, turn: TurnId, now: Instant) -> Vec<Effect> {
    if core.tombstones.contains_key(&turn) {
        return vec![spent(turn, "was reported after it had left")];
    }
    let Some((model, kind, holds, running, queued)) = core.turns.get(&turn).map(|entry| {
        (
            entry.model,
            entry.kind,
            entry.holds,
            matches!(entry.state, TurnState::Running { .. }),
            matches!(entry.state, TurnState::Queued { .. }),
        )
    }) else {
        // design.md §3.2: a `Leave` or an `Unsubmitted` that overtook its `Join`
        // on the other channel names an id the core has not seen; the tombstone
        // says the id is spent, and the `Join` that arrives later consumes it.
        record(core, turn, now, UNKNOWN_MODEL, TurnKind::Request);
        return vec![spent(turn, "was reported before its join arrived")];
    };
    if running && holds {
        core.running = core.running.saturating_sub(1);
        if let Some(count) = core.running_by.get_mut(&model) {
            *count = count.saturating_sub(1);
        }
        // Rule P2 step 5's `in_flight` goes with the pool's grant, task 5d's.
    }
    if queued {
        core.queue.retain(|kept| *kept != turn);
    }
    if let Some(entry) = core.turns.get_mut(&turn) {
        entry.state = TurnState::Left;
    }
    // T11: no turn of its model is left and nothing of it runs, so the pick
    // must not outlive it (`_end_choice`, `serve/router.py` L751-754).
    if core.choice.contains_key(&model)
        && core.running_by.get(&model).copied().is_none_or(|count| count == 0)
        && !core
            .queue
            .iter()
            .any(|queued| core.turns.get(queued).is_some_and(|entry| entry.model == model))
    {
        core.choice.remove(&model);
    }
    record(core, turn, now, model, kind);
    schedule(core, now)
}

/// A turn the handler never submitted: its place goes and nothing is counted
/// (task 5a, `docs/plan.md` §6).
///
/// Rule T11: a turn that was queued loses its place and moves no counter, and
/// one that was granted anyway is spent exactly as a `Leave` spends it, so the
/// two share the one path.
pub fn on_unsubmitted(core: &mut Core, turn: TurnId, now: Instant) -> Vec<Effect> {
    on_leave(core, turn, now)
}

/// A preload is queued (rule F8): the sleep gate refuses it, otherwise it joins
/// the queue with `holds = false`.
///
/// Owned by task 5d (`docs/plan.md` §6).
pub fn on_preload(_core: &mut Core, _model: ModelId, _now: Instant) -> Vec<Effect> {
    // owned by task 5d (plan §6)
    Vec::new()
}

/// An unload, idle or not (rules F10, P3): the busy checks, then one op per
/// replica.
///
/// Owned by task 5d for a pool and task 5a for a single model (`docs/plan.md`
/// §6).
pub fn on_unload(_core: &mut Core, _unload: Unload, _now: Instant) -> Vec<Effect> {
    // owned by tasks 5a and 5d (plan §6)
    Vec::new()
}

/// The server is stopping (rule F11): every hold is released, every queued turn
/// fails with the stopping error and every pick goes.
///
/// Owned by task 5e (`docs/plan.md` §6).
pub fn on_stop(_core: &mut Core, _now: Instant) -> Vec<Effect> {
    // owned by task 5e (plan §6)
    Vec::new()
}

/// An effect task finished (design.md §4.1). The op table's kind picks the
/// owner: `Load` is task 5b's swap step, `Park` task 11a's, `Sleep` and
/// `WakeFromSleep` task 11c's, `Unload` tasks 5a and 5d's. This is the one
/// entry point `crate::core::dispatch` calls.
///
/// Owned by task 5b (`docs/plan.md` §6).
pub fn on_op_done(_core: &mut Core, _op: OpId, _result: Result<OpResult, Outcome>, _now: Instant) -> Vec<Effect> {
    // owned by task 5b (plan §6)
    Vec::new()
}

/// A request ended and the engine released it (rule T11): the turn leaves.
///
/// Rule T11 through `on_leave`. `Event::RequestEnded` also names the replica
/// and the generation the request ran on, so a lease of an older generation is
/// refused (`docs/design.md` §3.2); `crate::core::dispatch` hands this handler
/// the turn alone, so that check waits on the day it forwards them.
pub fn on_request_ended(core: &mut Core, turn: TurnId, now: Instant) -> Vec<Effect> {
    on_leave(core, turn, now)
}

/// The core's next deadline (design.md §4.1): the worker pass of rule T13, the
/// hold beat of rule R2.3 and the idle checks of rule F10.
///
/// Owned by task 5b (`docs/plan.md` §6).
pub fn on_tick(_core: &mut Core, _now: Instant) -> Vec<Effect> {
    // owned by task 5b (plan §6)
    Vec::new()
}

/// The turn a `Join` takes (T1): its model, what it is for and whether it
/// counts, in the state the rule puts it.
fn turn_of(join: &Join, state: TurnState) -> Turn {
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
fn refused(core: &mut Core, join: &Join, error: Outcome) -> Vec<Effect> {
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
fn admit(core: &Core, model: ModelId) -> bool {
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
/// is task 5d's, so a pool turn goes to its primary until then and `in_flight`
/// (P2 step 5) is not kept yet. `None` where the model has no resident engine,
/// which is a model that has not loaded (T12).
fn grant(core: &mut Core, turn: TurnId) -> Option<Effect> {
    let model = core.turns.get(&turn)?.model;
    let holds = core.turns.get(&turn)?.holds;
    let (replica, generation) = grantable_replica(core, model)?;
    if let Some(entry) = core.turns.get_mut(&turn) {
        entry.state = TurnState::Running { replica, generation };
    }
    let held = u64::from(holds);
    core.running += held;
    *core.running_by.entry(model).or_default() += held;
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
fn grant_batch(core: &mut Core, model: ModelId, effects: &mut Vec<Effect>) -> usize {
    let queued: Vec<TurnId> = core
        .queue
        .iter()
        .copied()
        .filter(|turn| core.turns.get(turn).is_some_and(|entry| entry.model == model))
        .collect();
    let mut granted = 0;
    for turn in queued {
        let Some(effect) = grant(core, turn) else {
            break;
        };
        core.queue.retain(|kept| *kept != turn);
        effects.push(effect);
        granted += 1;
    }
    granted
}

/// One worker pass (rule T13), the co-resident OFF half: the head of the queue
/// alone decides (S4), the current model's turns go as a batch (T8), and with
/// nothing running the swap to the head starts (T13 steps 7 and 8).
///
/// A pass makes no decision while a swap is in flight or a model is being
/// unloaded (the rules' preamble: only `join`'s admit and `leave` act until the
/// `OpDone`), and it leaves the core armed so a non-empty queue always has a
/// worker to decide it (invariant I7).
fn schedule(core: &mut Core, now: Instant) -> Vec<Effect> {
    let mut effects = Vec::new();
    loop {
        if core.stopping || core.swap.is_some() || core.unloading.is_some() {
            break;
        }
        let Some(head) = head_model(core) else {
            break;
        };
        if core.current == Some(head) {
            if grant_batch(core, head, &mut effects) == 0 {
                break;
            }
            continue;
        }
        if core.running == 0 {
            start_swap(core, head, now, &mut effects);
        }
        break;
    }
    beat(core, now);
    effects
}

/// The model of the queue's head, which alone decides the next move (T13 step
/// 3, S4).
fn head_model(core: &Core) -> Option<ModelId> {
    core.queue
        .front()
        .and_then(|turn| core.turns.get(turn).map(|entry| entry.model))
}

/// Start the swap to `head` (T13 step 8, rule S2): the record, and the one
/// effect that opens it - the first old's engine ending, or the target's
/// loading when there is no old.
///
/// Rule S2, `docs/design-rules-scheduling.md` §2. The phases themselves (rule
/// S1: the olds ending one at a time, then the load, then `current` and
/// `residents` moving) are task 5b's, and with them the op's place in
/// `Core::ops` and the replica's `Unloading`/`Loading` state: both need an op
/// deadline and `bounds.rs` has none, so the op is named here and registered
/// where the phases run.
fn start_swap(core: &mut Core, head: ModelId, now: Instant, effects: &mut Vec<Effect>) {
    let olds: Vec<ModelId> = match core.current {
        Some(current) if current != head => vec![current],
        Some(_) | None => Vec::new(),
    };
    let (replica, kind) = match olds.first() {
        Some(old) => (first_replica(core, *old), OpKind::Unload),
        None => (first_replica(core, head), OpKind::Load),
    };
    let Some(replica) = replica else {
        return;
    };
    let op = core.next_op();
    let phase = if olds.is_empty() {
        SwapPhase::Loading
    } else {
        SwapPhase::Unloading
    };
    core.swap = Some(Swap {
        op,
        target: head,
        from: olds.first().copied(),
        olds,
        phase,
        since: now,
        waiting: core.queue.len(),
    });
    effects.push(Effect::StartOp { op, replica, kind });
}

/// A model's first engine, the primary (P1), or `None` where it has none.
fn first_replica(core: &Core, model: ModelId) -> Option<ReplicaId> {
    core.models.get(&model)?.replicas.first().copied()
}

/// Arm the worker's beat (invariant I7): a non-empty queue with nothing under
/// way must have a deadline, or the actor never sends the `Tick` that re-runs
/// the pass.
///
/// Python: adapted: `_hold_beat` (`serve/router.py` L1317-1320) bounds the
/// worker's wait at `HOLD_BEAT_S` while a hold has a pid and leaves it
/// unbounded otherwise; the Rust core has no thread to wait on, so "the worker
/// is alive" (design.md §4.1, invariant I7) is a deadline, armed at the same
/// bound.
fn beat(core: &mut Core, now: Instant) {
    if core.queue.is_empty() {
        return;
    }
    let soonest = now + HOLD_BEAT_S;
    core.next_deadline = Some(core.next_deadline.map_or(soonest, |at| at.min(soonest)));
}

/// A spent turn's id: the tombstone that says so, so a report naming it later
/// is stale and is logged instead of being a panic (design.md §4.1). Nothing
/// expires them yet: the rules ask for it (`docs/plan.md` §13) and `bounds.rs`
/// has no bound to expire by.
fn record(core: &mut Core, turn: TurnId, now: Instant, model: ModelId, kind: TurnKind) {
    core.tombstones.insert(turn, Tombstone { model, kind, at: now });
}

/// The log line for a report naming a spent turn.
fn spent(turn: TurnId, why: &str) -> Effect {
    let id = turn.0;
    Effect::Log {
        line: format!("turn {id} {why}; the report is ignored"),
    }
}
