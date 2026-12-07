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

use crate::bounds::{HOLD_BEAT_S, OP_DEADLINE, QUEUE_DEADLINE, TOMBSTONE_TTL};
use crate::choice;
use crate::core::state::{Core, Tombstone};
use crate::core::transitions::{replica_carries_op, replica_generation};
use crate::core::types::{
    Effect, Generation, Join, LoadKind, ModelId, Op, OpId, OpKind, OpResult, Outcome, PlacementId, Preload, ReplicaId,
    ReplicaState, Reply, Swap, SwapPhase, Turn, TurnId, TurnKind, TurnState, Unload,
};
use crate::ram;

/// The message the Python raises for a turn refused during a stop (T2 step 1,
/// F11): `EngineDied("the server is stopping")`, `serve/router.py` L709-710.
const STOPPING: &str = "the server is stopping";

/// The message the Python raises for a turn refused while the GPU control is
/// held (T2 step 2, E1): `serve/router.py` L711-712.
const GPU_CONTROL_HELD: &str = "GPU control is held; POST /wake before using the model";

/// The message a turn that waited past its queue deadline is failed with.
///
/// design.md §8 lists the queue deadline as a deliberate change from the Python,
/// which waits until the client leaves (`wait(turn, timeout)`,
/// `serve/router.py` L732-738, returns without an error), so there is no Python
/// message to carry. The turn is answered the way the API already answers a turn
/// the router cannot serve: `GpuBusy` -> 503 `server_error`
/// (`handler.py:872-873`), the same refusal the scheduler answers at once with
/// where a load cannot start (R1.10/F6).
const QUEUE_GAVE_UP: &str = "the request waited past its queue deadline";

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
    core.turns.insert(
        join.turn,
        turn_of(
            join,
            TurnState::Queued {
                at: now,
                // The queue deadline the Python does not have (design.md §8,
                // M6): the turn gives up `QUEUE_DEADLINE` after it took its
                // place.
                deadline: now + QUEUE_DEADLINE,
            },
        ),
    );
    if admit(core, join.model) {
        if let Some(effect) = grant(core, join.turn, now) {
            return vec![effect];
        }
    }
    core.queue.push_back(join.turn);
    // The worker pass is `crate::core::dispatch`'s to run, once per event
    // (`schedule::pass`): running it here as well would decide twice on one
    // event, the second run against the state the first one left.
    Vec::new()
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
    let Some((model, kind, holds, own_generation, replica, running, queued)) = core.turns.get(&turn).map(|entry| {
        let replica = match &entry.state {
            TurnState::Running { replica, .. } => Some(*replica),
            TurnState::Queued { .. } | TurnState::Failed | TurnState::Left => None,
        };
        (
            entry.model,
            entry.kind,
            entry.holds,
            entry.own_generation,
            replica,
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
    if running {
        if holds {
            core.running = core.running.saturating_sub(1);
            if let Some(count) = core.running_by.get_mut(&model) {
                *count = count.saturating_sub(1);
            }
        }
        if own_generation {
            // P2 step 5: the generation request leaves the counter its grant
            // took it from; the invariant checks the two against the granted
            // turns (M9), and the grant is the one that raised it.
            if let Some(replica) = replica {
                if let Some(count) = core.in_flight.get_mut(&replica) {
                    *count = count.saturating_sub(1);
                }
            }
        }
    }
    if queued {
        core.queue.retain(|kept| *kept != turn);
    }
    if let Some(entry) = core.turns.get_mut(&turn) {
        entry.state = TurnState::Left;
    }
    // T11 / R1.9: no turn of its model is left and nothing of it runs, so the
    // pick must not outlive it (`_end_choice`, `serve/router.py` L751-754).
    if core.choice.contains_key(&model)
        && core.running_by.get(&model).copied().is_none_or(|count| count == 0)
        && !core
            .queue
            .iter()
            .any(|queued| core.turns.get(queued).is_some_and(|entry| entry.model == model))
    {
        choice::end_choice(core, model);
    }
    record(core, turn, now, model, kind);
    // As in `on_join`: the pass is dispatch's, once per event, and every path
    // that reaches here is an event dispatch runs it after.
    Vec::new()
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
/// Owned by task 5d (`docs/plan.md` §6). The whole [`Preload`] comes in: its
/// turn id is the one the handler's reply will name (`docs/design.md` §3.2).
pub fn on_preload(_core: &mut Core, _preload: Preload, _now: Instant) -> Vec<Effect> {
    // owned by task 5d (plan §6)
    Vec::new()
}

/// An unload, idle or not (rules F10, P3): the busy checks, then one op per
/// replica.
///
/// Owned by task 5d for a pool and task 5a for a single model (`docs/plan.md`
/// §6).
pub fn on_unload(_core: &mut Core, _unload: Unload, _now: Instant) -> Vec<Effect> {
    // R1.9: end_choice here (task 5e) - an unload of a claimed resident drops its
    // pick in its finally (`serve/router.py` L867), and the idle unload of a pool
    // replica the same.
    // owned by tasks 5a and 5d (plan §6)
    Vec::new()
}

/// The server is stopping (rule F11): every hold is released, every queued turn
/// fails with the stopping error and every pick goes.
///
/// Owned by task 5e (`docs/plan.md` §6).
pub fn on_stop(core: &mut Core, _now: Instant) -> Vec<Effect> {
    // F11 / R1.9: a stop drops every pick - the queued turns are over, so no
    // choice may outlive them (`serve/router.py` L767-768).
    let picks: Vec<ModelId> = core.choice.keys().copied().collect();
    for model in picks {
        choice::end_choice(core, model);
    }
    // owned by task 5e (plan §6): the holds released, the queued turns failed, the
    // queue cleared and the engines stopped
    Vec::new()
}

/// An effect task finished (design.md §4.1). The op table's kind picks the
/// owner: `Load` is task 5b's swap step, `Park` task 11a's, `Sleep` and
/// `WakeFromSleep` task 11c's, `Unload` tasks 5a and 5d's. This is the one
/// entry point `crate::core::dispatch` calls.
///
/// What is wired here is the card choice and the RAM a load's answer carries
/// (rules R1.6, R1.9, R4.3). The swap's own phases - the olds ending one at a
/// time, the replicas' states moving, `residents` and `current`, and a failed
/// swap's error record and batch (F1) - are task 5b's and task 5e's.
pub fn on_op_done(core: &mut Core, op: OpId, result: &Result<OpResult, Outcome>, _now: Instant) -> Vec<Effect> {
    // `crate::core::dispatch` only calls this for an op the table still holds; a
    // stale completion is logged and ignored there.
    let Some(record) = core.ops.get(&op).cloned() else {
        return Vec::new();
    };
    // S1's exception path: an op of the swap under way that failed takes the
    // swap with it, and the swap keeps the error so F1 can fail the batch with
    // it once the cleanup is done (task 5e). An op that ran out its deadline
    // arrives here the same way - `crate::core::dispatch`'s sweep delivers it as
    // a failed `OpDone` - which is what keeps a swap from being left pointing at
    // a target that is no longer standing (the invariant `SwapTargetUnknown`).
    if let Err(error) = result {
        fail_swap(core, record.target, error);
    }
    if record.kind != OpKind::Load {
        // R1.9: end_choice here (task 5b) - the swap's Unload phase and its
        // failure path own the olds' and the target's picks as it moves them.
        return Vec::new();
    }
    let Some(model) = core.replicas.get(&record.target).map(|entry| entry.model) else {
        return Vec::new();
    };
    match result {
        // R4.3: a weights load that ended measured its RAM, or could not; R1.6:
        // the round-robin moves past the placement a SUCCESSFUL load used, and a
        // failed load, a pick or a read never moves it; R1.9: the load's success
        // ends the pick.
        Ok(OpResult::Loaded { measured_mib }) => {
            let effects = ram::on_load_measured(core, record.target, *measured_mib);
            choice::round_up(core, model);
            choice::end_choice(core, model);
            effects
        }
        // R1.9: a failed load ends the pick. F1's error record (`errors`) and the
        // failed batch are task 5e's.
        // R1.9: end_choice here (task 5b) for the swap's failure path.
        Err(_) => {
            choice::end_choice(core, model);
            Vec::new()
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
        ) => Vec::new(),
    }
}

/// The swap under way goes to [`SwapPhase::Failing`] when an op of it failed
/// (S1's exception path, `serve/router.py` L1497-1523). The error is kept so F1
/// can fail the batch with it once the cleanup is done (task 5e), and the swap
/// stays `Failing` rather than being dropped: its olds and its target are still
/// standing until that cleanup runs, and the worker pass makes no decision while
/// a swap is under way (T13's preamble).
///
/// An op belongs to the swap when it runs on the target's engine or on one of
/// the olds'; an op of no swap under way fails nothing here.
fn fail_swap(core: &mut Core, target: ReplicaId, error: &Outcome) {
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

/// A request ended and the engine released it (rule T11): the turn leaves, but
/// only where the event names the replica and the generation the turn is
/// actually running on. A lease of an older generation is refused: the request
/// ended on an engine the replica has already left, and the turn is not this
/// one's to end (`docs/design.md` §3.2, M5).
///
/// Rule T11 through [`on_leave`]; the lease check is this handler's own, since
/// the event carries the replica and the generation (`docs/design.md` §3.2).
pub fn on_request_ended(
    core: &mut Core,
    turn: TurnId,
    replica: ReplicaId,
    generation: Generation,
    now: Instant,
) -> Vec<Effect> {
    if !lease_matches(core, turn, replica, generation) {
        return vec![Effect::Log {
            line: format!("stale lease on turn {turn:?}: {replica:?} at {generation:?}"),
        }];
    }
    on_leave(core, turn, now)
}

/// True where a `RequestEnded` names the replica and generation the turn is
/// actually running on (`docs/design.md` §3.2, M5).
fn lease_matches(core: &Core, turn: TurnId, replica: ReplicaId, generation: Generation) -> bool {
    match core.turns.get(&turn) {
        None => false,
        Some(entry) => matches!(
            &entry.state,
            TurnState::Running {
                replica: at,
                generation: granted,
            } if *at == replica && *granted == generation
        ),
    }
}

/// The scheduling pass (rule T13): re-run the worker pass against the state
/// the owners just left, and expire the tombstones whose bound has run out
/// (`docs/plan.md` §13: "tombstones expire"). Once per event, at the end, and
/// never from inside an owner: [`crate::core::dispatch`] calls it after every
/// event that can change a decision.
pub fn pass(core: &mut Core, now: Instant) -> Vec<Effect> {
    core.tombstones
        .retain(|_, tombstone| tombstone.at + TOMBSTONE_TTL > now);
    schedule(core, now)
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
/// is task 5d's, so a pool turn goes to its primary until then. The grant also
/// stamps the model's `last_request_at` (rule F10 reads it for the idle bound)
/// and counts a generation request in `in_flight` (P2 step 5; the invariant
/// checks the counter against the granted turns, M9, and the leave takes it
/// back). `None` where the model has no resident engine, which is a model that
/// has not loaded (T12).
fn grant(core: &mut Core, turn: TurnId, now: Instant) -> Option<Effect> {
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
fn grant_batch(core: &mut Core, model: ModelId, now: Instant, effects: &mut Vec<Effect>) -> usize {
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

/// Fail every queued turn of `model` with `error` and remove it (rule F4
/// `_fail_batch`): the refusal of a load that cannot start, and of a head with
/// nowhere to load (R1.10). A pick the model holds and nothing of it runs must not
/// outlive the refusal (R1.9's `_fail_batch` point, `serve/router.py` L1313-1314).
fn fail_batch(core: &mut Core, model: ModelId, error: &Outcome) -> Vec<Effect> {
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
            if grant_batch(core, head, now, &mut effects) == 0 {
                break;
            }
            continue;
        }
        if core.running == 0 {
            // R1.10 / F6 / T13 step 7: every card the head could use is one the
            // router may not use, so its batch is refused at once with GpuBusy
            // instead of starting a swap that cannot load. The refusal is F4's
            // `_fail_batch`, which also ends the head's pick when nothing runs.
            if let Some(message) = choice::nowhere(core, head) {
                effects.extend(fail_batch(core, head, &Outcome::GpuBusy { message }));
                continue;
            }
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
/// Rule S2, `docs/design-rules-scheduling.md` §2. The opening op joins the
/// core's op table with its deadline and the replica's state moves to the one
/// that carries it ([`open_op`]); with olds, the target's first replica is
/// claimed for the load as well (S1 step 3; [`claim_load`]). The phases
/// themselves (rule S1: the olds ending one at a time, then the load, then
/// `current` and `residents` moving) and the per-replica op selection are task
/// 5b's.
fn start_swap(core: &mut Core, head: ModelId, now: Instant, effects: &mut Vec<Effect>) {
    // R1.8 / S1: the worker places the head before the swap opens its load, so the
    // load starts on the placement the router picked and the line it says names
    // that placement. `waiting_before` is rule T6's list, which task 5b computes;
    // until then the pick sees no model queued ahead of the head.
    effects.extend(choice::place(core, head, &[]));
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
    // R1.8 / S1 step 3: a swap needs an engine on both sides - one to end on the
    // old and one to load on the head. A head that is not resident and has no
    // engine cannot be swapped to, and opening the swap anyway leaves a target
    // that is neither resident nor carrying an op, which is exactly what the
    // invariant `SwapTargetUnknown` refuses. A hold's fresh model is that head:
    // `holds`' booking queues its preload turn (R2.3) before the drain (task
    // 9b) has given it an engine, so no swap opens and the turn waits in the
    // queue rather than opening a load nothing can run.
    if !core.residents.contains(&head) && first_replica(core, head).is_none() {
        return;
    }
    let op = core.next_op();
    let has_olds = !olds.is_empty();
    let phase = if has_olds {
        SwapPhase::Unloading
    } else {
        SwapPhase::Loading
    };
    core.swap = Some(Swap {
        op: Some(op),
        target: head,
        from: olds.first().copied(),
        olds,
        phase,
        since: now,
        waiting: core.queue.len(),
    });
    let credit_mib = wake_credit(core, replica, kind);
    open_op(core, replica, op, kind, now);
    if has_olds {
        claim_load(core, head, now);
    }
    effects.push(Effect::StartOp {
        op,
        replica,
        kind,
        credit_mib,
    });
}

/// Claim the target's first replica for the swap's load (S1 step 3: the new
/// model's replicas are marked loading before the olds end; the invariant "a
/// swap's target is resident or loading" reads the claim off the first
/// replica). The load's op joins the table with its deadline; its `StartOp`
/// effect goes with the phase that runs the load (task 5b, S1 step 7), and a
/// replica that already carries an op needs no claim.
fn claim_load(core: &mut Core, target: ModelId, now: Instant) {
    let Some(replica) = first_replica(core, target) else {
        return;
    };
    if core
        .replicas
        .get(&replica)
        .is_some_and(|entry| replica_carries_op(&entry.state))
    {
        return;
    }
    let op = core.next_op();
    open_op(core, replica, op, OpKind::Load, now);
}

/// The wake credit a `Load` carries (`docs/design.md` §4.2 #6, R4.6 step 3):
/// the RAM the wake of this replica will free - what its parked state holds -
/// and 0 for every other kind and every state that is not parked.
fn wake_credit(core: &Core, replica: ReplicaId, kind: OpKind) -> u64 {
    if kind != OpKind::Load {
        return 0;
    }
    match core.replicas.get(&replica).map(|entry| &entry.state) {
        Some(ReplicaState::Parked { held_mib, .. }) => *held_mib,
        Some(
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
            | ReplicaState::Stuck { .. },
        )
        | None => 0,
    }
}

/// The placement a replica's state carries, or `None` where it carries none
/// (F7: the placement stays with the replica through the engine's states).
fn carried_placement(state: &ReplicaState) -> Option<PlacementId> {
    match state {
        ReplicaState::Loading { placement, .. }
        | ReplicaState::Resident { placement, .. }
        | ReplicaState::Parked { placement, .. }
        | ReplicaState::Asleep { placement, .. }
        | ReplicaState::Waking { placement, .. }
        | ReplicaState::Parking { placement, .. }
        | ReplicaState::Sleeping { placement, .. }
        | ReplicaState::Unloading { placement, .. } => *placement,
        ReplicaState::Cold
        | ReplicaState::Exiting { .. }
        | ReplicaState::Killing { .. }
        | ReplicaState::Stuck { .. } => None,
    }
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
            OpKind::Load | OpKind::Park | OpKind::Evict | OpKind::Wake | OpKind::Sleep | OpKind::WakeFromSleep => None,
        },
        ReplicaState::Cold | ReplicaState::Parked { .. } | ReplicaState::Asleep { .. } => match kind {
            OpKind::Load => Some(ReplicaState::Loading {
                op,
                placement: carried_placement(state),
                generation,
                pid: None,
                kind: load_kind_of(state),
            }),
            OpKind::Unload | OpKind::Park | OpKind::Evict | OpKind::Wake | OpKind::Sleep | OpKind::WakeFromSleep => {
                None
            }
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
/// registered: the opening is then the effect alone, until the swap's phases
/// (task 5b) run the per-replica op selection (S1 steps 5-7).
fn open_op(core: &mut Core, replica: ReplicaId, op: OpId, kind: OpKind, now: Instant) {
    // The generation the op starts under: the replica's own where it has one,
    // a fresh one where it has none (design.md §4.1: generations are never
    // reused).
    let generation = core
        .replicas
        .get(&replica)
        .and_then(|entry| replica_generation(&entry.state))
        .unwrap_or_else(|| core.next_generation());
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

/// The core's `Tick` half of the schedule (design.md §8, M6): a queued turn
/// whose queue deadline has passed gives up its place and is answered failed.
///
/// The Python has no such bound - `wait(turn, timeout)`
/// (`serve/router.py` L732-738) returns without an error and the handler loops
/// until the client hangs up - so this is the core's own, and the turn is
/// answered the way the API answers a turn the router cannot serve
/// ([`QUEUE_GAVE_UP`]). A turn that gave up is spent: it leaves the queue and is
/// recorded failed once, as a refusal of a batch that cannot start is (F4).
pub fn on_tick(core: &mut Core, now: Instant) -> Vec<Effect> {
    let expired: Vec<TurnId> = core
        .queue
        .iter()
        .copied()
        .filter(|turn| match core.turns.get(turn) {
            Some(entry) => matches!(&entry.state, TurnState::Queued { deadline, .. } if *deadline <= now),
            None => false,
        })
        .collect();
    let mut effects = Vec::new();
    for turn in expired {
        core.queue.retain(|kept| *kept != turn);
        let error = Outcome::GpuBusy {
            message: QUEUE_GAVE_UP.to_string(),
        };
        if let Some(entry) = core.turns.get_mut(&turn) {
            entry.state = TurnState::Failed;
            entry.error = Some(error.clone());
        }
        effects.push(Effect::Reply(Reply::Failed { turn, error }));
    }
    effects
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
///
/// A queued turn's own queue deadline (design.md §8, M6) joins the beat as the
/// soonest of the two, so the actor is promised the `Tick` that falls on it
/// rather than only the beat's. A deadline that has already passed is left to
/// the `Tick` that expires it instead of being armed here: arming a past one is
/// what the clock-bound invariant reads as a worker that is never woken.
fn beat(core: &mut Core, now: Instant) {
    if core.queue.is_empty() {
        return;
    }
    let bound = now + HOLD_BEAT_S;
    let soonest = core
        .queue
        .iter()
        .filter_map(|turn| core.turns.get(turn))
        .filter_map(|turn| match &turn.state {
            TurnState::Queued { deadline, .. } if *deadline > now => Some(*deadline),
            TurnState::Queued { .. } | TurnState::Running { .. } | TurnState::Failed | TurnState::Left => None,
        })
        .min()
        .map_or(bound, |at| at.min(bound));
    core.next_deadline = Some(match core.next_deadline {
        // A deadline that has already passed will never come (design.md §4.1,
        // M9): the beat re-arms instead of keeping it.
        Some(at) if at > now => at.min(soonest),
        _ => soonest,
    });
}

/// Keep the worker promised a wake-up after an event that makes no decision.
///
/// [`pass`] does not run for `Stop`, `Views` and `PersistFailed`, and the beat
/// is what re-arms a deadline that has already passed; without this a report
/// handled between the beat and its `Tick` would leave the core holding a
/// deadline in the past and nothing to replace it, which the clock-bound
/// invariant reads as a worker that is never woken again (I7,
/// `docs/design-rules-cards-ram.md` §6: "not stopping and queue non-empty ⇒ the
/// worker is alive").
pub fn rearm(core: &mut Core, now: Instant) {
    beat(core, now);
}

/// A spent turn's id: the tombstone that says so, so a report naming it later
/// is stale and is logged instead of being a panic (design.md §4.1). The
/// tombstone stands for `TOMBSTONE_TTL` (`docs/plan.md` §13: tombstones
/// expire); the pass lets it go after that, and a report naming the id then is
/// taken as new.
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
