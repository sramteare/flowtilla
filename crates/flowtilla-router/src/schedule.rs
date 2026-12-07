//! Grant/leave/turn scheduling and the grant rule (`docs/plan.md` §6, tasks
//! 5a–5e).
//!
//! Task 5a owns the turn half of the worker pass: a request takes a turn and is
//! granted when its model is current and nothing holds it back (T2, T3, T7),
//! queued in arrival order otherwise; a leave frees its place and grants the
//! next queued request of the current model (T11, T8); when the current model
//! has nothing running or queued and another model waits, the swap to the first
//! waiting model starts (T13 steps 7 and 8, S2).
//!
//! Task 5b owns the swap's own phases (S1): the olds end one at a time and the
//! new model's load starts only once every one of them has, the record's phase
//! and olds move with them (S2), and the swap's success makes the new model
//! resident and `current` and serves the batch that made it load (T13 step 9,
//! T8). A request for a resident asleep engine wakes it with no swap (F10's
//! idle sleep), but the wake is the sleep module's (task 11b): the worker's beat
//! finds the asleep head and starts `OpKind::WakeFromSleep` (`crate::sleep`),
//! so the pass here makes no decision for an asleep head beyond waiting for it.
//! Task 5c owns the co-resident half of the pass: the admission rule with the
//! option on (T4, T5), the batch of the residents' turns a pass serves (T9), the
//! worker pass's own co-resident steps (T13 steps 5-6) and the model that loads
//! beside the residents (T14) - all of which [`coresident`] reads and this root
//! decides with. The pool's replica choice (P2) and the failed-load batch (F4)
//! belong to tasks 5d-5e and are stubbed below.
//!
//! The file grew past the 400-line mark, so it is split by concern (task M-B2
//! item 5, a move only - no behaviour changed): this root keeps the entry points
//! `crate::core::dispatch` calls and the worker pass that decides between them;
//! [`grant`] holds the turn and the grant rule (T1-T9), [`coresident`] the
//! co-resident reads - the admission (T4-T6), the olds (S5) and the load beside
//! (T14) - [`swap`] the swap's phases (S1, S2) and the state an op carries, and
//! [`fail`] the failure of a swap op and of a batch (S1's exception path, F4). A
//! submodule reaches the core, the bounds and its siblings, and never back up
//! into this root, so the module graph stays acyclic.

mod coresident;
mod fail;
mod grant;
mod swap;
mod vram;

use std::time::Instant;

use crate::bounds::{HOLD_BEAT_S, QUEUE_DEADLINE, TOMBSTONE_TTL};
use crate::choice;
use crate::core::state::{Core, Tombstone};
use crate::core::transitions::{replica_generation, replica_pid};
use crate::core::types::{
    Effect, Generation, HoldId, HoldState, Join, ModelId, OpId, OpKind, OpResult, Outcome, Preload, ReplicaId,
    ReplicaState, Reply, TurnId, TurnKind, TurnState, Unload,
};

use coresident::{load_beside, olds, waiting_before};
use fail::{fail_batch, fail_head, fail_swap, worker_error};
use grant::{admit, admit_residents, grant, grant_batch, refused, turn_of};
use swap::{ended_old, load_answered, open_unload, restart_load, start_swap};

/// The message the Python raises for a turn refused during a stop (T2 step 1,
/// F11): `EngineDied("the server is stopping")`, `serve/router.py` L709-710.
const STOPPING: &str = "the server is stopping";

/// The message the Python raises for a turn refused while the GPU control is
/// held (T2 step 2, E1): `serve/router.py` L711-712.
const GPU_CONTROL_HELD: &str = "GPU control is held; POST /wake before using the model";

/// The message the Python raises for a preload refused while the GPU control is
/// held (F8's sleep gate, E2): `serve/router.py` L726-727.
const GPU_PRELOAD_HELD: &str = "GPU control is held; POST /wake before loading a model";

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

/// A preload is queued (rule F8): the sleep gate refuses it while the GPU
/// control is held, otherwise it joins the queue with `holds = false` and the
/// worker pass loads it.
///
/// Owned by task 5d (`docs/plan.md` §6). The whole [`Preload`] comes in: its
/// turn id is the one the handler's reply will name (`docs/design.md` §3.2).
pub fn on_preload(core: &mut Core, _preload: Preload, _now: Instant) -> Vec<Effect> {
    // E2 / F8: the sleep gate refuses a preload while a model is externally
    // asleep or an ownership transition is under way, before any turn is
    // queued (Python: `Router.preload`, `serve/router.py` L725-727). F8 does
    // not check `stopping`. The refusal is a turn-less command (`Reply::Error`,
    // M4): no turn is booked ("no turn").
    if core.sleep.external_sleep.is_some() || core.sleep.op.is_some() {
        return vec![Effect::Reply(Reply::Error {
            error: Outcome::GpuBusy {
                message: GPU_PRELOAD_HELD.to_string(),
            },
        })];
    }
    // owned by task 5d (plan §6): the queueing of the preload turn (F8).
    Vec::new()
}

/// An unload, idle or not (rules F10, P3): the busy checks, then one op per
/// replica.
///
/// Rule F10, `docs/design-rules-scheduling.md` §4 (`Router.unload`,
/// `serve/router.py` L837-884). Under the Python's lock the resident's engine is
/// ended inline and the answer is the string it returns; the Core is pure, so the
/// claim goes out with the `OpDone` that answers it
/// ([`swap::ended_old`], which clears the claim, ends the pick and answers the
/// command). A model that is not resident and is parked is evicted without waking
/// (`crate::park::evict::unload_parked`, R3.4), and the idle bound is measured from
/// the last request the grant stamped or the start the command carries (F10's
/// `last_request_at or started_at`).
///
/// A pool's replicas one at a time (P3) are task 5d's: this answers the one
/// replica the command names, or the model's primary.
pub fn on_unload(core: &mut Core, unload: Unload, now: Instant) -> Vec<Effect> {
    let model = unload.model;
    let busy = || {
        vec![Effect::Reply(Reply::Unloaded {
            model,
            result: OpResult::Busy,
        })]
    };
    // F10's busy checks, in the Python's order: a swap under way that claims it -
    // its target, one of its olds, or the model `current` names while one is under
    // way, all three inside `self.swap is not None` (`serve/router.py` L849-851) -
    // another model being unloaded, a turn of it queued, or a request running on it.
    if let Some(swap) = core.swap.as_ref() {
        if swap.target == model || swap.olds.contains(&model) || core.current == Some(model) {
            return busy();
        }
    }
    if core.unloading.is_some() {
        return busy();
    }
    if core
        .queue
        .iter()
        .any(|turn| core.turns.get(turn).is_some_and(|entry| entry.model == model))
    {
        return busy();
    }
    // The idle bound: `last_request_at or started_at`, and a model that served
    // inside it is busy (F10, `Service.unload` L956-989).
    let last = core
        .models
        .get(&model)
        .and_then(|entry| entry.last_request_at)
        .or(unload.started_at);
    if let (Some(bound), Some(last)) = (unload.idle_for, last) {
        if now.saturating_duration_since(last) < bound {
            return busy();
        }
    }
    if core.residents.contains(&model) {
        if core.running_by.get(&model).copied().unwrap_or(0) > 0 {
            return busy();
        }
        // F10: the model is claimed, and its pick ends with the claim - the next
        // load picks a placement again (R1.9's `finally`, `serve/router.py` L867).
        core.unloading = Some(model);
        choice::end_choice(core, model);
        let replica = match unload.replica {
            Some(replica) => Some(replica),
            None => core
                .models
                .get(&model)
                .and_then(|entry| entry.replicas.first().copied()),
        };
        let Some(replica) = replica else {
            // Nothing to end: the model is claimed with no engine, which is the
            // Python's "not loaded".
            core.unloading = None;
            return vec![Effect::Reply(Reply::Unloaded {
                model,
                result: OpResult::NotLoaded,
            })];
        };
        return open_unload(core, replica, model, now);
    }
    // Not resident: the parked half (R3.4, F10), which evicts without waking.
    let mut effects = Vec::new();
    let answer = crate::park::evict::unload_parked(core, model, unload.idle_for, now, &mut effects);
    match answer {
        Some(crate::park::evict::Unload::Unloaded) => {
            effects.push(Effect::Reply(Reply::Unloaded {
                model,
                result: OpResult::Done,
            }));
        }
        Some(crate::park::evict::Unload::Busy) => effects.push(Effect::Reply(Reply::Unloaded {
            model,
            result: OpResult::Busy,
        })),
        // Not parked either, and nothing claimed it: "not loaded" (F10's last arm).
        None | Some(crate::park::evict::Unload::NotLoaded) => {
            effects.push(Effect::Reply(Reply::Unloaded {
                model,
                result: OpResult::NotLoaded,
            }));
        }
    }
    effects
}

/// The server is stopping (rule F11): every hold is released, every queued turn
/// fails with the stopping error and every pick goes.
///
/// Rule F11, `docs/design-rules-scheduling.md` §4 (`Router.stop`,
/// `serve/router.py` L756-786). The engines are the actor's to end, so the last
/// step is one [`Effect::Kill`] per replica in [`crate::park::evict::stop_order`]:
/// the loaded models first, so a parked copy gets its VRAM back to exit. Running
/// requests are not failed here - the engine's end answers them (task 12b), and a
/// reply that already reached its cap keeps `finish_reason: length` (task 6).
pub fn on_stop(core: &mut Core, now: Instant) -> Vec<Effect> {
    let mut effects = Vec::new();
    core.stopping = true;
    // F11: a hold still booked or draining leaves with the server, so the books do
    // not disagree once the shutdown is done (R2.1: the terminal move takes the
    // turn, `residents` and the cards with it).
    let holds: Vec<HoldId> = core.holds.keys().copied().collect();
    for hold in holds {
        let _ = crate::holds::hold_to(core, hold, HoldState::Released, None, &mut effects);
    }
    // F11: every queued turn fails with the stopping error and the queue is cleared.
    let stopping = Outcome::EngineDied {
        message: STOPPING.to_string(),
    };
    let queued: Vec<TurnId> = core.queue.iter().copied().collect();
    core.queue.clear();
    for turn in queued {
        if let Some(entry) = core.turns.get_mut(&turn) {
            entry.state = TurnState::Failed;
            entry.error = Some(stopping.clone());
        }
        effects.push(Effect::Reply(Reply::Failed {
            turn,
            error: stopping.clone(),
        }));
    }
    // F11 / R1.9: a stop drops every pick - the queued turns are over, so no
    // choice may outlive them (`serve/router.py` L767-768).
    let picks: Vec<ModelId> = core.choice.keys().copied().collect();
    for model in picks {
        choice::end_choice(core, model);
    }
    // F11: the engines stop, the loaded ones first (`serve/router.py` L775-783).
    for replica in crate::park::evict::stop_order(core) {
        // A parked engine's process is not in its state (R1.2 keeps the tree while
        // the process is alive, `Parked` included), so the books are read after the
        // state: the stop ends every engine it can name, parked ones last.
        let pid = core
            .replicas
            .get(&replica)
            .and_then(|entry| replica_pid(&entry.state))
            .or_else(|| core.pids.get(&replica).and_then(|tree| tree.first().copied()));
        if let Some(pid) = pid {
            effects.push(Effect::Kill { pid });
        }
    }
    let _ = now;
    effects
}

/// The worker's error guard (rule F5): see [`fail::worker_error`].
///
/// Rule F5, `docs/design-rules-scheduling.md` §4. The Core is total, so no pass of
/// its own raises; this is the decision the actor runs when an effect task reports
/// a panic (`docs/design.md` §3.3), and it is what keeps one bad pass from taking
/// the router down with it.
pub fn on_worker_error(core: &mut Core, head: Option<ModelId>, error: &Outcome, now: Instant) -> Vec<Effect> {
    worker_error(core, head, error, now)
}

/// An effect task finished (design.md §4.1). The op table's kind picks the
/// owner: `Load` is task 5b's swap step, `Park` task 11a's, `Sleep` and
/// `WakeFromSleep` task 11c's, `Unload` tasks 5a and 5d's. This is the one
/// entry point `crate::core::dispatch` calls.
///
/// What is wired here is the swap's two answers - an old's engine ending (S1
/// step 5) and the new model's load (S1 step 7, then T13 step 9) - with the card
/// choice and the RAM a load's answer carries (rules R1.6, R1.9, R4.3). A swap
/// that failed keeps its error for F1's batch (task 5e), and a replica an answer
/// did not settle is left to the op's own deadline sweep.
///
/// Rule S1, `docs/design-rules-scheduling.md` §2.
pub fn on_op_done(core: &mut Core, op: OpId, result: &Result<OpResult, Outcome>, now: Instant) -> Vec<Effect> {
    // `crate::core::dispatch` only calls this for an op the table still holds; a
    // stale completion is logged and ignored there.
    let Some(record) = core.ops.get(&op).cloned() else {
        return Vec::new();
    };
    // S1's exception path: an op of the swap under way that failed takes the
    // swap with it, and the swap keeps the error so F1 can fail the batch with
    // it once the cleanup is done. An op that ran out its deadline arrives here
    // the same way - `crate::core::dispatch`'s sweep delivers it as a failed
    // `OpDone` - which is what keeps a swap from being left pointing at a target
    // that is no longer standing (the invariant `SwapTargetUnknown`).
    if let Err(error) = result {
        // The load path's restart (task 12d's, landed by 5e;
        // `ProcessEngine.restart`, `serve/engine/process.py` L713-740): a start
        // that exited before its READY line is tried again inside `RESTART_TRIES`
        // and `RESTART_WINDOW_S`, and only once the tries are used up is the
        // failure F1's.
        // Only a start that ended with the engine gone is retried:
        // `ProcessEngine.restart` retries `EngineStartError` and re-raises every
        // other error (`serve/engine/process.py` L726-733), and the actor reports a
        // start failure as [`Outcome::EngineDied`] while a stuck or overran engine
        // is an [`Outcome::EngineStuck`].
        if record.kind == OpKind::Load && matches!(error, Outcome::EngineDied { .. }) {
            if let Some(effects) = restart_load(core, op, record.target, error, now) {
                return effects;
            }
        }
        let theirs = fail_swap(core, record.target, error);
        let mut effects = Vec::new();
        answered(core, op, record.target, result, now, &mut effects);
        if theirs {
            // F1: the swap failed, so its transaction runs and the record goes -
            // the head's pick ends, the error stands on it and its batch is failed
            // once. The old that could not end stays `current` and resident, which
            // is what `ended_old` left it as. The op goes with the swap: nothing is
            // waiting on it any more, and leaving it would let the deadline sweep
            // deliver a second failure to a swap that is gone.
            if record.kind == OpKind::Load {
                // The load that failed never came up: nothing runs on it and
                // nothing is in flight (design.md §4.1). Its op goes with the swap,
                // and leaving the state carrying it would be the invariant
                // `OpDeadlineMissing`.
                core.ops.remove(&op);
                if let Some(entry) = core.replicas.get_mut(&record.target) {
                    // Unless the load's spawn had booked its process: a start the
                    // actor had to stop where it stands (design.md §3.3: "the model
                    // goes to a state whose exit is a hard kill") can leave a
                    // process running, and the state that names it ends by the kill
                    // the actor gives - the same end the op deadline's own sweep
                    // gives it (`crate::core::dispatch`), which this failure report
                    // reaches first. A process the engine already ended is killed at
                    // worst a no-op, and the exit that observes it gone clears the
                    // books (rule R1.2).
                    let ended = match replica_pid(&entry.state) {
                        Some(pid) => {
                            let generation = replica_generation(&entry.state).unwrap_or_default();
                            effects.push(Effect::Kill { pid });
                            ReplicaState::Stuck { pid, generation }
                        }
                        None => ReplicaState::Cold,
                    };
                    entry.state = ended;
                }
            }
            if let Some(target) = core.swap.as_ref().map(|swap| swap.target) {
                fail_head(core, target, error, &mut effects);
            }
            core.swap = None;
        }
        return effects;
    }
    let mut effects = Vec::new();
    answered(core, op, record.target, result, now, &mut effects);
    effects
}

/// An op of the swap under way answered, well or not: the op's kind picks its
/// owner, as [`Core::handle`] does for the whole event. A `Load` is S1 step 7 and
/// T13 step 9, an `Unload` is S1 step 5, and the kinds `park` and `sleep` own never
/// reach here (`crate::core::dispatch` routes them there).
fn answered(
    core: &mut Core,
    op: OpId,
    replica: ReplicaId,
    result: &Result<OpResult, Outcome>,
    now: Instant,
    effects: &mut Vec<Effect>,
) {
    match core.ops.get(&op).map(|record| record.kind) {
        Some(OpKind::Unload) => ended_old(core, op, replica, result, now, effects),
        Some(OpKind::Load) => load_answered(core, op, replica, result, now, effects),
        Some(OpKind::Park | OpKind::Evict | OpKind::Wake | OpKind::Sleep | OpKind::WakeFromSleep) | None => {}
    }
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

/// One worker pass (rule T13): the head of the queue alone decides (S4), and
/// with `co-resident` off the current model's turns go as a batch (T8) and with
/// nothing running the swap to the head starts (T13 steps 7 and 8). With
/// `co-resident` on the residents' turns go first (T13 step 2, T9) and a head
/// that is not a resident decides between a swap, a load beside (T14) and the
/// wait (T13 steps 5-6, [`coresident`]).
///
/// A pass makes no decision while a swap is in flight, and none at all about a
/// new head while a model is being unloaded (the rules' preamble: only `join`'s
/// admit and `leave` act until the `OpDone`) - with `co-resident` on the one
/// exception is T13 step 2, whose `may_grant` (T5) holds back only the model
/// being unloaded itself. The pass leaves the core armed so a non-empty queue
/// always has a worker to decide it (invariant I7).
fn schedule(core: &mut Core, now: Instant) -> Vec<Effect> {
    let mut effects = Vec::new();
    // S1 steps 5-7's end, run once per event and on either path (rule S1): an old
    // of the swap under way is out - its engine ended and it left `residents`
    // ([`swap::ended_old`]), or it is parked in the books
    // (`crate::park::old::books`) - and the swap moves on. One function owns it
    // ([`swap::hand_back`]) so the park path needs no copy of it and no
    // `park -> schedule` edge (`tools/router-layers.toml`).
    swap::hand_back(core, now, &mut effects);
    loop {
        if core.stopping || core.swap.is_some() {
            break;
        }
        if core.config.co_resident {
            // T13 step 2: whatever the residents can be granted goes before the
            // pass decides to wait or to load, and before the unload check, which
            // holds only the model being unloaded back (T5).
            admit_residents(core, now, &mut effects);
        }
        if core.unloading.is_some() {
            // T13 step 4: a model being unloaded holds the pass until its op ends.
            break;
        }
        let Some(head) = head_model(core) else {
            // T13 step 4: nothing is queued, so there is nothing to decide.
            break;
        };
        if core.config.co_resident {
            if !co_resident(core, head, now, &mut effects) {
                break;
            }
            continue;
        }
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

/// The co-resident half of the worker pass (T13 steps 5 and 6) for a head that
/// is not a resident: `true` is "decide again", because a batch was refused and
/// the next head decides, and `false` is the wait.
///
/// Rule T13 steps 5-6, `docs/design-rules-scheduling.md` §1. Step 5b - a head
/// parked on a card the router may not use, whose parked copy ends outside the
/// core - is task 11a's: `_end_held_parked` takes the park lock and there is no
/// event or effect for it yet, so a parked head is placed and swapped like any
/// other until then.
fn co_resident(core: &mut Core, head: ModelId, now: Instant, effects: &mut Vec<Effect>) -> bool {
    // T13 step 6: a resident head's turns were just considered by step 2, so the
    // pass waits for one of them to end.
    if core.residents.contains(&head) {
        return false;
    }
    // T13 step 5a (R1.10 / F6): every card the head could use is one the router
    // may not use, so its batch is refused at once with GpuBusy instead of
    // starting a swap that cannot load.
    if let Some(message) = choice::nowhere(core, head) {
        effects.extend(fail_batch(core, head, &Outcome::GpuBusy { message }));
        return true;
    }
    // T13 step 5c: the head is placed before anything reads its cards (R1.8), and
    // the olds are S5's list - every non-hold resident that conflicts with it.
    effects.extend(choice::place(core, head, &waiting_before(core, head)));
    let olds = olds(core, head);
    // T13 step 5d: with no old running the swap starts, and the olds may be
    // empty, which is a load beside the residents (T14).
    if !olds
        .iter()
        .any(|old| core.running_by.get(old).copied().unwrap_or(0) > 0)
    {
        start_swap(core, head, now, effects);
        return false;
    }
    // T13 step 5e: an old has a running turn, so the pass looks for a model that
    // can load beside the residents instead and the head keeps its place in the
    // queue; with none, it waits for the reply that ends the old.
    let Some(beside) = load_beside(core) else {
        return false;
    };
    start_swap(core, beside, now, effects);
    false
}

/// The model of the queue's head, which alone decides the next move (T13 step
/// 3, S4).
fn head_model(core: &Core) -> Option<ModelId> {
    core.queue
        .front()
        .and_then(|turn| core.turns.get(turn).map(|entry| entry.model))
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
    let mut effects = Vec::new();
    // The load path's bounded wait for free VRAM (`--min-free-vram-mib`,
    // `serve/service.py` L485-496): the `Tick` is what re-reads the machine and
    // what passes the time between the restart tries.
    vram::on_tick(core, now, &mut effects);
    let expired: Vec<TurnId> = core
        .queue
        .iter()
        .copied()
        .filter(|turn| match core.turns.get(turn) {
            Some(entry) => matches!(&entry.state, TurnState::Queued { deadline, .. } if *deadline <= now),
            None => false,
        })
        .collect();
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
