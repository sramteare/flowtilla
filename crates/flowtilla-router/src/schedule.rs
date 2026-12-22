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
//! decides with. Task 5d owns the pools: [`pool`] holds the replica choice (P2),
//! the per-replica lists the swap's phases and the unload walk read (P1) and the
//! idle unload of one replica (P3), which this root's `on_unload` and
//! `on_preload` (F8) call.
//!
//! The file grew past the 400-line mark, so it is split by concern (task M-B2
//! item 5, a move only - no behaviour changed): this root keeps the entry points
//! `crate::core::dispatch` calls and the worker pass that decides between them;
//! [`grant`] holds the turn and the grant rule (T1-T9), [`coresident`] the
//! co-resident reads - the admission (T4-T6), the olds (S5) and the load beside
//! (T14) - [`swap`] the swap's phases (S1, S2) and the state an op carries,
//! [`pool`] the pools (P1, P2, P3) and [`fail`] the failure of a swap op and of a
//! batch (S1's exception path, F4). A submodule reaches the core, the bounds and
//! its siblings, and never back up into this root, so the module graph stays
//! acyclic.

mod conv_book;
mod coresident;
// `pub(crate)` and not private as its siblings are: task M-C3 item 1 lets the F9 load
// path answer a refusal with the books a failed start's answer leaves
// (`placements::refuse_load_engine`), and only this module owns F2's text and the
// `/v1/load` turns. It reaches the core, the bounds, `choice` and `holds`, so the
// graph stays a tree.
pub(crate) mod fail;
mod grant;
mod pool;
mod swap;
mod vram;

use std::collections::VecDeque;
use std::time::Instant;

use crate::bounds::{HISTORY_LIMIT, HOLD_BEAT_S, QUEUE_DEADLINE, TOMBSTONE_TTL, TOTALS_RESET_DEADLINE};
use crate::choice;
use crate::core::state::{Core, Tombstone, TotalsResetState};
use crate::core::transitions::{may_end_model, replica_carries_op, replica_generation, turn_is_terminal};
use crate::core::types::{
    Effect, Generation, HeldSettle, HoldId, HoldState, Join, ModelId, OpId, OpKind, OpResult, Outcome, Preload,
    ReplicaId, ReplicaState, Reply, RequestRecord, SwapPhase, Turn, TurnId, TurnKind, TurnLive, TurnStart, TurnState,
    Unload, VramAnswer, VramStatus,
};
use crate::records::RequestSummary;

use coresident::{load_beside, olds, waiting_before};
use fail::{
    cleanup_opened, end_gone, end_pick_if_idle, fail_batch, fail_end, fail_head, fail_load_turns, fail_swap,
    live_load_turns, load_failure, name_of, open_unload, release, unended,
};
use grant::{admit, admit_residents, engine_lives, grant, grant_batch, refused, turn_of, Grant};
use pool::{is_pool, next_loaded, next_loading, unload_targets, unloading as unloading_replicas};
use swap::{answer_unload, ended_old, load_answered, open_ending, restart_load, start_swap};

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
                engine_refused: false,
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
        // A join is a request (`turn_of` gives its turn `TurnKind::Request`), so
        // its grant answers with `Reply::Granted`; the `Preloaded` and `Load`
        // arms (F8, F9) are unreachable here and fall through to the queue
        // exactly as a `None` (no resident engine) does.
        if let Some(Grant::Requested(effect)) = grant(core, join.turn, now) {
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
/// queued turn loses its place, the turn is `Left`, a request that ran leaves
/// its record with its model (F3's `requests` row), its model's pick goes when
/// no turn of it is left, and the worker re-decides.
///
/// The `summary` is the route's report of the finished request: the
/// `RequestEnded` that ends a request carries it, and a `Leave` or an
/// `Unsubmitted` carries none. A record this leave pushes carries the summary
/// as given, and a record already standing keeps its place while
/// [`on_request_ended`] attaches the summary to it - exactly once per turn.
///
/// Rule T11, `docs/design-rules-scheduling.md` §1. The session sends this only
/// once the engine has released the request (`Event::RequestEnded`); a handler
/// that gives up before its grant sends `Event::Unsubmitted`. A turn the core
/// has never seen, or one that already left, is spent: it is logged and
/// ignored, never a panic (design.md §3.2, §4.1).
pub fn on_leave(core: &mut Core, turn: TurnId, summary: Option<Box<RequestSummary>>, now: Instant) -> Vec<Effect> {
    if core.tombstones.contains_key(&turn) {
        // Review round 2's MEDIUM: a tombstone stands, and the turn may still
        // stand in the books, `Failed` - the handler's expected leave after a
        // `Reply::Failed`, not a stale report: `/v1/chat`'s PreGrantGuard
        // (`crates/flowtilla-server/src/routes/chat.rs` L285, L763-771) sends
        // `leave(turn)` after any failure, so a turn the stop, the queue
        // deadline, a failed batch, a failed `/v1/load`, a refused join or a
        // refused wake failed arrives here `Failed` with its tombstone
        // standing. The turn moves to `Left` quietly - the tombstone and its
        // `at` stand as the failure wrote them, so the reclaim clock is the
        // failure's, not the leave's - and the pick check runs as every leave
        // runs it. No spent line: nothing was reported late.
        //
        // A tombstone with no turn, or a turn already `Left`, stays spent as
        // it always was.
        let expected = match core.turns.get(&turn) {
            Some(entry) if entry.state == TurnState::Failed => Some(entry.model),
            Some(_) | None => None,
        };
        let Some(model) = expected else {
            return vec![spent(turn, "was reported after it had left")];
        };
        if let Some(entry) = core.turns.get_mut(&turn) {
            entry.state = TurnState::Left;
        }
        // T11 / R1.9, as every leave runs it: no turn of its model is left and
        // nothing of it runs, so the pick must not outlive it.
        if core.choice.contains_key(&model)
            && core.running_by.get(&model).copied().is_none_or(|count| count == 0)
            && !core
                .queue
                .iter()
                .any(|queued| core.turns.get(queued).is_some_and(|entry| entry.model == model))
        {
            choice::end_choice(core, model);
        }
        return apply_queued_for(core, model);
    }
    let Some((model, kind, holds, own_generation, replica, running, queued)) = core.turns.get(&turn).map(|entry| {
        // The replica the request ran on, read before the turn leaves. The
        // generation the accounting carries is NOT read here: it is the
        // replica's generation when the record is numbered
        // ([`attach_or_push_record`], `basalt @ 0db0a4faa serve/service.py`
        // 1265-1270).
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
    // The record's slot is read from the live entry in the same step, before the
    // turn leaves (TG1b-2): the route's start is the only place a slot comes
    // from, so the summary's own `slot` is overwritten here with what the live
    // entry held - `None` where no `TurnStarted` came, because Python never
    // assigned a slot to a request that never started
    // (`basalt @ 0db0a4faa serve/service.py` 1659-1667, 2326: the row's `slot`
    // is `_slot_of(st)`, and a request with no `st` has no slot to read).
    //
    // A summary that arrives AFTER the turn left keeps the route's slot (`None`):
    // the live entry is gone by then, so a `Leave` first and then a stale
    // `RequestEnded` (via [`store_ended_summary`]) writes the summary as the
    // route sent it. Lane F confirmed a granted turn's guard only ever sends
    // `request_ended`, so this ordering is an edge.
    let live = core.turns.get_mut(&turn).and_then(|entry| entry.live.take());
    if running {
        if holds {
            core.running = core.running.saturating_sub(1);
            if let Some(count) = core.running_by.get_mut(&model) {
                *count = count.saturating_sub(1);
            }
            core.last_turn_end.insert(model, now);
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
    // The review's A-H2: an engine that died while this turn ran is a corpse the
    // books still call `Resident` - `RunningTurnNotResident` refuses any other
    // state under a running turn - and the death is reported once, by the actor's
    // watcher, by which time the registry has left the replica's tree EMPTY rather
    // than dropped (rule R1.2, `Core::pids`). With the last turn off *that replica*
    // - a pool's other engines go on serving - the one owner of ends moves it to
    // `Cold` and the pass restarts the model for the next request, instead of
    // granting every later one to the corpse: the Python asks `engine.alive()` on
    // every request and restarts when it is not (`serve/service.py` L266-267,
    // L446). A replica with no turn of its own never waits here - its own death
    // report ends it at once (`crate::placements::on_process_exited`).
    if let Some(replica) = replica {
        if running && is_corpse(core, replica) {
            crate::schedule::fail::end_corpse(core, replica);
        }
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
    // F3's `requests` row: a request that ran leaves its record with its model
    // (`Service.history`, `serve/service.py` L226) - newest last, bounded by
    // `HISTORY_LIMIT` - and the record stays with the model across the swap's
    // ends (`Routing::test_history_stays_with_its_model`). A turn that never
    // ran - queued, failed, or left before its grant - leaves no record: a
    // request that never reached its engine is no one's finished request, and
    // a preload or a `/v1/load` turn is no request.
    //
    // TM10b-2a: a summary stored here is the request's accounting - the record
    // is numbered and moved to the back (`attach_or_push_record`), and the
    // `RequestAccounted` effect goes out with the generation the replica is at
    // when the record is numbered, not the one the request was served on.
    let mut accounted = None;
    if running && kind == TurnKind::Request {
        if let Some(replica) = replica {
            // The record's slot is read from the live entry in the same step,
            // before the turn leaves (TG1b-2), and it is ALWAYS overwritten:
            // what the route's summary said about the slot never reaches the row.
            let slot = live.as_ref().and_then(|live| live.slot);
            let mut reported = summary.map(|reported| *reported);
            if let Some(reported) = &mut reported {
                reported.slot = slot;
            }
            accounted = attach_or_push_record(core, model, turn, replica, reported);
        }
    }
    record(core, turn, now, model, kind);
    // As in `on_join`: the pass is dispatch's, once per event, and every path
    // that reaches here is an event dispatch runs it after.
    //
    // The slot this turn held is free now, so the replica's other started
    // requests that took no slot re-ask for the lowest free one
    // ([`give_free_slots`], `basalt @ 0db0a4faa serve/service.py` 1659-1667,
    // 1677, 1700, 2326).
    if running && live.is_some() {
        if let Some(replica) = replica {
            give_free_slots(core, replica);
        }
    }
    let mut effects: Vec<Effect> = accounted.into_iter().collect();
    effects.extend(apply_queued_for(core, model));
    effects
}

/// A turn the handler never submitted: its place goes and nothing is counted
/// (task 5a, `docs/plan.md` §6).
///
/// Rule T11: a turn that was queued loses its place and moves no counter, and
/// one that was granted anyway is spent exactly as a `Leave` spends it, so the
/// two share the one path.
pub fn on_unsubmitted(core: &mut Core, turn: TurnId, now: Instant) -> Vec<Effect> {
    on_leave(core, turn, None, now)
}

/// A preload is queued (rule F8): the sleep gate refuses it while the GPU
/// control is held, otherwise it joins the queue with `holds = false` and the
/// worker pass loads it.
///
/// Rule F8, `docs/design-rules-scheduling.md` §4 (`Router.preload`,
/// `serve/router.py` L723-730). The turn is a [`TurnKind::Preload`] of its own:
/// it holds nothing once granted, so `running` and `running_by` do not move for
/// it, and it takes its place in the queue like any other turn - which is what
/// makes a request that arrives during the load go with the batch (T8). F8 does
/// not check `stopping`, and the server preloads the first entry at start-up
/// (`serve/server.py` L800).
pub fn on_preload(core: &mut Core, preload: Preload, now: Instant) -> Vec<Effect> {
    // E2 / F8: the sleep gate refuses a preload while a model is externally
    // asleep or an ownership transition is under way, before any turn is
    // queued (Python: `Router.preload`, `serve/router.py` L725-727). F8 does
    // not check `stopping`. The refusal is a turn-less command (`Reply::Error`,
    // M4): no turn is booked ("no turn").
    if core.sleep.external_sleep.is_some() || core.sleep.op.is_some() {
        return vec![Effect::Reply(Reply::Error {
            error: Outcome::GpuBusy {
                message: GPU_PRELOAD_HELD.to_string(),
                engine_refused: false,
            },
        })];
    }
    // A model the core does not know is not registered yet, as in `on_join`:
    // nothing is booked for it (invariant I1).
    if !core.models.contains_key(&preload.model) {
        return Vec::new();
    }
    core.turns.insert(
        preload.turn,
        Turn {
            model: preload.model,
            kind: TurnKind::Preload,
            // F8: "once granted it holds nothing".
            holds: false,
            // A preload is not a request, so it asks for no generation of its own
            // and takes no replica by P2's rule (T7).
            own_generation: false,
            state: TurnState::Queued {
                at: now,
                deadline: now + QUEUE_DEADLINE,
            },
            error: None,
            session: None,
            prefix: String::new(),
            live: None,
        },
    );
    core.queue.push_back(preload.turn);
    vec![Effect::Reply(Reply::Preloaded { model: preload.model })]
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
/// A pool's replicas are ended one op each (P3, S1 step 5's per-replica loop) and
/// the command is answered once, ahead of them: the claim is the model's, not a
/// replica's. An idle unload of one replica names it in [`Unload::replica`]; every
/// other unload ends every replica of the model, and the primary leaves
/// `residents` only when the last of them has (P3's finally,
/// [`swap::ended_old`]).
pub fn on_unload(core: &mut Core, unload: Unload, now: Instant) -> Vec<Effect> {
    let model = unload.model;
    let busy = || {
        vec![Effect::Reply(Reply::Unloaded {
            model,
            result: OpResult::Busy,
        })]
    };
    if is_pool(core, model) {
        // P3's busy checks (`_unload_pool`, `serve/router.py` L889-893), which are
        // the pool's own and stricter than F10's: *any* swap under way holds a
        // pool's unload, not only one that names it, and so does any other model
        // being unloaded.
        if core.swap.is_some() || core.unloading.is_some() {
            return busy();
        }
        if core
            .queue
            .iter()
            .any(|turn| core.turns.get(turn).is_some_and(|entry| entry.model == model))
        {
            return busy();
        }
        // P3: an idle unload of one replica of a primary that is not resident is
        // "not loaded", and nothing is claimed for it.
        if unload.replica.is_some() && !core.residents.contains(&model) {
            return vec![Effect::Reply(Reply::Unloaded {
                model,
                result: OpResult::NotLoaded,
            })];
        }
    } else {
        // F10's busy checks, in the Python's order: a swap under way that claims
        // it - its target, one of its olds, or the model `current` names while one
        // is under way, all three inside `self.swap is not None`
        // (`serve/router.py` L849-851) - another model being unloaded, a turn of it
        // queued, or a request running on it.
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
        return unload_resident(core, model, unload.replica, now);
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

/// End a resident the core is unloading (rules F10, P3): the running turn is the
/// last busy check, the model is claimed and its pick ends with the claim - the
/// next load picks a placement again (R1.9's `finally`, `serve/router.py` L867) -
/// and every replica the unload names gets an ending of its own (S1 step 5's
/// per-replica loop).
///
/// A pool is claimed once and answered once however many replicas its unload ends
/// (P3), and the command's answer goes out ahead of the `StartOp`s: the one door
/// for an unload ([`fail::open_unload`]) opens each ending into a list of its
/// own, and this folds the answer ahead of them. Nothing to end - a model with no
/// engine, or one whose engines cannot carry an ending - is the Python's "not
/// loaded", and the claim goes with it.
///
/// The busy check reads [`may_end_model`] and not only the running count: a
/// preload or a `/v1/load` turn holds nothing (T1, F8/F9), so `running_by`
/// counts it nowhere, yet it runs on the engine - and ending that engine takes
/// the replica out of `Resident` under a `Running` turn, the invariant
/// `RunningTurnNotResident`. It is the same wait the swap gate makes (S5, T13
/// steps 5d and 7) and the idle sleep makes, and the answer is the `Busy` a
/// counted running turn gets: at Core level the running turn *is* the model's
/// fifo, which every ending waits on (`Service._take_turn`, `serve/service.py`
/// L710-716, taken at L738 and L784).
///
/// Tests: `pr2_preload::a_request_on_the_preloaded_model_still_holds_the_unload_gate`, `failed_loads::an_unload_after_a_preload_succeeds`.
fn unload_resident(core: &mut Core, model: ModelId, targeted: Option<ReplicaId>, now: Instant) -> Vec<Effect> {
    if core.running_by.get(&model).copied().unwrap_or(0) > 0 || !may_end_model(core, model) {
        return vec![Effect::Reply(Reply::Unloaded {
            model,
            result: OpResult::Busy,
        })];
    }
    core.unloading = Some(model);
    choice::end_choice(core, model);
    // F10 (`Service.unload`, `serve/service.py` L956-989): the unload ends the
    // placement the model stood on with its engine - `active = None` on every
    // answer past the busy checks, the engine-dead one included - so the next
    // load picks again instead of standing on the placement it was unloaded
    // from (rule F7's step 5 reads `active`, and `Placements::test_unload_ends_
    // the_active_placement` is this half).
    if let Some(entry) = core.models.get_mut(&model) {
        entry.active = None;
    }
    // The one door (task A5): each ending's op and start go out together, into
    // a list of their own, so the command's answer can go ahead of them.
    let mut starts = Vec::new();
    let mut any = false;
    for replica in &unload_targets(core, model, targeted) {
        if open_unload(core, *replica, now, &mut starts).is_some() {
            any = true;
        }
    }
    if !any {
        core.unloading = None;
        return vec![Effect::Reply(Reply::Unloaded {
            model,
            result: OpResult::NotLoaded,
        })];
    }
    let mut effects = vec![Effect::Reply(Reply::Unloaded {
        model,
        result: OpResult::Done,
    })];
    effects.extend(starts);
    effects
}

/// The server is stopping (rule F11): every hold is released, every queued turn
/// fails with the stopping error and every pick goes.
///
/// Rule F11, `docs/design-rules-scheduling.md` §4 (`Router.stop`,
/// `serve/router.py::Router.stop`). Python's `Router.stop` kills nothing: it
/// fails the queue, and `serve/server.py::main`'s stop path then calls each
/// engine's `close()` (`serve/engine/process.py::ProcessEngine.close`), which
/// sends `QUIT` and waits its ladder before terminating or killing. The Rust
/// actor's `stop_engines` does that closing through each backend, and, as the
/// last resort, kills what closing leaves (mid-op states and engines that did
/// not end). So this emits no [`Effect::Kill`] at all, in any replica state.
/// Running requests are not failed here: the engine's end answers them
/// (task 12b), and a reply that already reached its cap keeps
/// `finish_reason: length` (task 6).
pub fn on_stop(core: &mut Core, now: Instant) -> Vec<Effect> {
    let mut effects = Vec::new();
    core.stopping = true;
    core.vram_queued.clear();
    core.vram_applying.clear();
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
        // F11 (review A1-1): the turn ends for good here, so its tombstone
        // stands at the point where it ends - the pass sweeps the pair out once
        // the bound runs out, and until then a late report for the id is
        // answered spent, as every ended turn's is.
        let ended = core.turns.get_mut(&turn).map(|entry| {
            entry.state = TurnState::Failed;
            entry.error = Some(stopping.clone());
            (entry.model, entry.kind)
        });
        effects.push(Effect::Reply(Reply::Failed {
            turn,
            error: stopping.clone(),
        }));
        if let Some((model, kind)) = ended {
            record(core, turn, now, model, kind);
        }
    }
    // F11 / R1.9: a stop drops every pick - the queued turns are over, so no
    // choice may outlive them (`serve/router.py` L767-768).
    let picks: Vec<ModelId> = core.choice.keys().copied().collect();
    for model in picks {
        choice::end_choice(core, model);
    }
    // F11: the engines stop in the actor, not here. Python's `Router.stop`
    // kills nothing - the actor's `stop_engines` closes each engine through
    // its backend (`QUIT` and wait, then terminate, then kill), loaded ones
    // first, and kills only what closing leaves as a last resort. No
    // `Effect::Kill` is emitted here, in any replica state.
    effects
}

/// The machine's VRAM reserve (`POST /v1/vram`, rule S1's reserve): the reserve
/// belongs to the machine, so every replica the core carries keeps the figure
/// from now on - the engines already running apply it and every model loaded
/// later applies it too. The shown model's engines get it at once, as
/// [`Effect::ApplyVramReserve`] beside the log line (Python: `Router.vram`,
/// `serve/router.py` L916-927: `active.vram(reserve_mib)` for the shown
/// model, the figure kept for every other service; a pool's replicas each get
/// it, L924-926); the actor runs the effect once each engine is up, and the
/// route's 200 answer is the server's (task 6b-3).
///
/// Python: `Router.vram` (`serve/router.py` L916-927): `svc.vram_reserve` for
/// every service and `active.vram(reserve_mib)` for the shown model's engine.
pub fn on_vram_reserve(core: &mut Core, reserve_mib: Option<u64>, skip: &[ModelId]) -> Vec<Effect> {
    let shown = core.current;
    // Models with no engine keep the figure (or lose it for `None`) for their
    // next load; active models are answered below.
    for model in core.models.keys().copied().collect::<Vec<_>>() {
        if !model_active(core, model) {
            store_reserve(core, model, reserve_mib);
        }
    }
    let mut loaded: Vec<ModelId> = core
        .models
        .keys()
        .copied()
        .filter(|model| model_active(core, *model))
        .collect();
    if let Some(current) = shown {
        if loaded.contains(&current) {
            loaded.retain(|model| *model != current);
            loaded.insert(0, current);
        }
    }
    let mut answers: Vec<(ModelId, VramAnswer)> = Vec::new();
    let mut effects = Vec::new();
    for model in &loaded {
        if skip.contains(model) {
            answers.push((
                *model,
                VramAnswer {
                    status: VramStatus::Error("this engine cannot resize its VRAM use".to_string()),
                    reserve_mib,
                },
            ));
            continue;
        }
        let (answer, mut made) = answer_loaded_model(core, *model, reserve_mib);
        effects.append(&mut made);
        answers.push((*model, answer));
    }
    let shown_answer = match shown {
        Some(model) => answers
            .iter()
            .find(|(id, _)| *id == model)
            .map(|(_, answer)| answer.clone())
            .unwrap_or(VramAnswer {
                status: VramStatus::NotLoaded,
                reserve_mib,
            }),
        None => VramAnswer {
            status: VramStatus::NotLoaded,
            reserve_mib,
        },
    };
    // One loaded model that is the shown one answers through `shown` alone;
    // otherwise every loaded model gets a row, shown first.
    let include_rows = !(loaded.len() == 1 && Some(loaded[0]) == shown);
    let models: Vec<(String, VramAnswer)> = if include_rows {
        answers
            .iter()
            .filter_map(|(id, answer)| core.models.get(id).map(|entry| (entry.name.clone(), answer.clone())))
            .collect()
    } else {
        Vec::new()
    };
    effects.push(Effect::Reply(Reply::Vram {
        shown: shown_answer,
        models,
    }));
    effects
}

/// Whether any replica of `model` stands in a state other than `Cold`: an
/// engine exists or is coming up, so the reserve is answered, not only stored.
fn model_active(core: &Core, model: ModelId) -> bool {
    core.models.get(&model).is_some_and(|entry| {
        entry
            .replicas
            .iter()
            .any(|replica| matches!(core.replicas.get(replica).map(|entry| &entry.state), Some(state) if !matches!(state, ReplicaState::Cold)))
    })
}

fn replica_state(core: &Core, replica: ReplicaId) -> Option<&ReplicaState> {
    core.replicas.get(&replica).map(|entry| &entry.state)
}

/// Keep `reserve_mib` on every replica of `model` (`None` removes it).
fn store_reserve(core: &mut Core, model: ModelId, reserve_mib: Option<u64>) {
    let Some(replicas) = core.models.get(&model).map(|entry| entry.replicas.clone()) else {
        return;
    };
    for replica in replicas {
        match reserve_mib {
            Some(value) => {
                core.vram_reserve.insert(replica, value);
            }
            None => {
                core.vram_reserve.remove(&replica);
            }
        }
    }
}

/// Apply `reserve_mib` to a loaded model now: resident engines get the effect
/// and are tracked in `vram_applying` until the actor reports; transitional
/// replicas (Loading/Waking/Sleeping/Parking) get the effect so the actor's
/// pending entry is replaced (or removed for `None`); asleep/parked models
/// keep the figure for the wake.
fn apply_model_now(core: &mut Core, model: ModelId, reserve_mib: Option<u64>) -> (VramStatus, Vec<Effect>) {
    let replicas = core
        .models
        .get(&model)
        .map_or_else(Vec::new, |entry| entry.replicas.clone());
    let resident: Vec<ReplicaId> = replicas
        .iter()
        .copied()
        .filter(|replica| matches!(replica_state(core, *replica), Some(ReplicaState::Resident { .. })))
        .collect();
    store_reserve(core, model, reserve_mib);
    if !resident.is_empty() {
        let mut effects = Vec::new();
        if reserve_mib.is_some() {
            for replica in &replicas {
                effects.extend(crate::core::transitions::reserve_effects(core, *replica, false));
            }
        } else {
            let name = core
                .models
                .get(&model)
                .map_or_else(String::new, |entry| entry.name.clone());
            for replica in &replicas {
                effects.push(Effect::Log {
                    line: format!("applying the VRAM reserve of {name}"),
                });
                effects.push(Effect::ApplyVramReserve {
                    replica: *replica,
                    reserve_mib: None,
                });
            }
        }
        let set = core.vram_applying.entry(model).or_default();
        for replica in resident {
            set.insert(replica);
        }
        return (VramStatus::Ok, effects);
    }
    let transitional: Vec<ReplicaId> = replicas
        .iter()
        .copied()
        .filter(|replica| {
            matches!(
                replica_state(core, *replica),
                Some(
                    ReplicaState::Loading { .. }
                        | ReplicaState::Waking { .. }
                        | ReplicaState::Sleeping { .. }
                        | ReplicaState::Parking { .. }
                )
            )
        })
        .collect();
    let asleepish = replicas.iter().any(|replica| {
        matches!(
            replica_state(core, *replica),
            Some(
                ReplicaState::Asleep { .. }
                    | ReplicaState::Parked { .. }
                    | ReplicaState::Sleeping { .. }
                    | ReplicaState::Parking { .. }
                    | ReplicaState::Waking { .. }
            )
        )
    });
    let effects: Vec<Effect> = transitional
        .into_iter()
        .map(|replica| Effect::ApplyVramReserve { replica, reserve_mib })
        .collect();
    (
        if asleepish {
            VramStatus::Asleep
        } else {
            VramStatus::NotLoaded
        },
        effects,
    )
}

/// Answer an active model: queue while a holding turn of it runs, apply now
/// otherwise. A non-holding running turn (a `/v1/load` over a loading pool
/// replica) does not hold the apply.
fn answer_loaded_model(core: &mut Core, model: ModelId, reserve_mib: Option<u64>) -> (VramAnswer, Vec<Effect>) {
    if core.running_by.get(&model).copied().unwrap_or(0) > 0 {
        let replaced = core.vram_queued.contains_key(&model);
        core.vram_queued.insert(model, reserve_mib);
        return (
            VramAnswer {
                status: VramStatus::Pending { replaced },
                reserve_mib,
            },
            Vec::new(),
        );
    }
    // Apply now, clearing any stale queued entry left by a turn that ended
    // without a leave (e.g. a failed load turn).
    core.vram_queued.remove(&model);
    let (status, effects) = apply_model_now(core, model, reserve_mib);
    (VramAnswer { status, reserve_mib }, effects)
}

/// An actor `Event::VramApplied`: drop the replica from its model's applying
/// set; the dispatch pass then grants waiting turns once the set is empty.
/// Unknown or stale replicas change nothing.
pub fn on_vram_applied(core: &mut Core, replica: ReplicaId) {
    let Some(model) = core.replicas.get(&replica).map(|entry| entry.model) else {
        return;
    };
    let empty = {
        let Some(set) = core.vram_applying.get_mut(&model) else {
            return;
        };
        set.remove(&replica);
        set.is_empty()
    };
    if empty {
        core.vram_applying.remove(&model);
    }
}

/// Drop applying entries whose replica has left `Resident`, so a death or
/// unload during an apply cannot stick the gate.
pub fn prune_vram_applying(core: &mut Core) {
    let resident: std::collections::BTreeSet<ReplicaId> = core
        .replicas
        .iter()
        .filter(|(_, entry)| matches!(entry.state, ReplicaState::Resident { .. }))
        .map(|(replica, _)| *replica)
        .collect();
    for set in core.vram_applying.values_mut() {
        set.retain(|replica| resident.contains(replica));
    }
    core.vram_applying.retain(|_, set| !set.is_empty());
}

/// Apply the queued reserve of `model` when its last holding turn has left.
/// Re-checks loadedness at this moment: a model with only cold replicas
/// drops its entry and keeps the figure for its next load.
fn apply_queued_for(core: &mut Core, model: ModelId) -> Vec<Effect> {
    if core.running_by.get(&model).copied().unwrap_or(0) != 0 {
        return Vec::new();
    }
    let Some(reserve_mib) = core.vram_queued.remove(&model) else {
        return Vec::new();
    };
    if !model_active(core, model) {
        store_reserve(core, model, reserve_mib);
        return Vec::new();
    }
    apply_model_now(core, model, reserve_mib).1
}

/// A placement move's graceful end (stability (a)): a replica in
/// `Core::moving` is not an old of a swap and not a cleanup - its
/// `placements::use_placement` recorded the placement the model moves
/// to, and the books still stand on the placement the engine left.
/// A successful end leaves them exactly as a self-exited engine's
/// (`fail::end_corpse`: `Cold`, still resident, `current` unchanged)
/// and only then moves `active` and the replica's `cards`; a failed
/// end keeps the engine where it was, as a failed unload is kept
/// today. `ended_old` never runs for it. `Some` where the op is a
/// moving replica's, `None` for every other op.
fn moving_answered(core: &mut Core, op: OpId, result: &Result<OpResult, Outcome>, now: Instant) -> Option<Vec<Effect>> {
    let record = core.ops.get(&op).cloned()?;
    if record.kind != OpKind::Unload {
        return None;
    }
    let destination = core.moving.get(&record.target).copied()?;
    if matches!(result, Ok(OpResult::Done | OpResult::NotLoaded | OpResult::Already)) {
        core.ops.remove(&op);
        core.moving.remove(&record.target);
        crate::schedule::fail::end_corpse(core, record.target);
        let standing = core.placements.get(&destination).and_then(|one| one.cards.clone());
        if let Some(model) = core.replicas.get(&record.target).map(|entry| entry.model) {
            if let Some(entry) = core.models.get_mut(&model) {
                entry.active = Some(destination);
            }
        }
        if let Some(one) = core.replicas.get_mut(&record.target) {
            one.cards.clone_from(&standing);
        }
        return Some(Vec::new());
    }
    core.moving.remove(&record.target);
    // In bound, the failed unload goes back to the resident it is,
    // op and all (`unended`); past its deadline the sweep owns
    // the replica and the op still stands for it.
    if record.deadline > now {
        unended(core, op, record.target);
    }
    Some(Vec::new())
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
    if let Some(effects) = moving_answered(core, op, result, now) {
        return effects;
    }
    // S1's exception path with a pool (P1): an ending of one of the replicas a
    // failed load left behind. It is not an old's ending - the swap's record is
    // still standing, `Failing`, on this very target - so it folds here and F1's
    // transaction runs once the last of them has answered.
    if record.kind == OpKind::Unload {
        if let Some(model) = core.replicas.get(&record.target).map(|entry| entry.model) {
            if cleaning_up(core, model) {
                return cleanup_answered(core, op, record.target, result, now);
            }
        }
    }
    // An ending that did not end the engine (the review's items 1-2): an `Err`,
    // or a Busy/Unsupported answer, belongs to the one owner of it -
    // [`ending_failed`]: an old of the swap under way stays the resident it is
    // (`serve/router.py` L1485-1505) while the swap fails its batch once (F1) and
    // the target's claimed loads go back where they were; a claimed unload's
    // engine (F10/P3) keeps serving.
    //
    // Only an answer the engine itself gave inside its bound. One that ran out
    // its deadline is reported by `crate::core::dispatch`'s sweep with the op
    // still in the table, and the sweep owns it: it takes the op out, puts the
    // replica in the state that names the process that survived and asks for the
    // kill (round 2's item 2). An owner that un-ends such an engine first would
    // leave the sweep nothing to sweep and a hung engine serving the next
    // request.
    if record.kind == OpKind::Unload
        && record.deadline > now
        && !matches!(result, Ok(OpResult::Done | OpResult::NotLoaded | OpResult::Already))
    {
        return ending_failed(core, op, record.target, result, now);
    }
    // S1's exception path: an op of the swap under way that failed takes the
    // swap with it, and the swap keeps the error so F1 can fail the batch with
    // it once the cleanup is done. An op that ran out its deadline arrives here
    // the same way - `crate::core::dispatch`'s sweep delivers it as a failed
    // `OpDone` - which is what keeps a swap from being left pointing at a target
    // that is no longer standing (the invariant `SwapTargetUnknown`).
    if let Err(error) = result {
        // R2.4 steps 2-3: an old of a hold's drain whose ending failed. The old
        // could not be ended, so it is still on the card it was on - the Python
        // leaves it resident there - and the hold goes the way a release takes it
        // with the reason, which is what the reserve's POST answers 409 with.
        if let Some(id) = drain_failed_by(core, record.target) {
            let name = core
                .replicas
                .get(&record.target)
                .map_or_else(String::new, |entry| name_of(core, entry.model));
            let reason = Outcome::EngineStuck {
                message: format!("{name} could not be ended: {error}"),
            };
            // R2.4 step 2: the old could not be ended, so its engine is still up
            // and goes back to the state that carries nothing, and the op leaves
            // the table with it - the Python leaves the model resident on the card
            // it was on (`serve/router.py` L1502-1505), and a second report of an
            // op the drain has already folded would have nothing to fold.
            //
            // An ending that ran out its bound is the exception (round 2's item 2,
            // the guard [`fail::unending_olds`] reads): the sweep reports it with
            // the op still in the table and owns it - taking the op out here and
            // putting the engine back to the resident it is would leave the sweep
            // nothing to sweep and a hung engine serving the next request, so the
            // ending is left standing for the `Tick` that kills it.
            if record.deadline > now {
                unended(core, op, record.target);
            }
            let mut effects = Vec::new();
            crate::holds::drain::fail(core, id, &reason, &mut effects);
            return effects;
        }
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
            // F1: the swap failed, so its transaction runs once and the record
            // goes - the one owner of a swap that ended badly
            // ([`fail::fail_end`], the review's core): every op the swap opened
            // leaves the table, every claimed replica goes back to where it was
            // (an old that did not end to the `Resident` it is, the target's
            // claimed loads to Cold or - a wake - to Parked with the book and its
            // MiB), the placement the load tried ends (F7), the head's pick ends
            // and its batch is failed once (F4, F1), and the swap goes - only if
            // it is that swap. The old that could not end stays `current` and
            // resident, which is what S1 step 5 left it as. The op goes with the
            // swap: nothing is waiting on it any more, and leaving it would let
            // the deadline sweep deliver a second failure to a swap that is gone.
            let Some(target) = core.swap.as_ref().map(|swap| swap.target) else {
                return effects;
            };
            // The release runs first: it is the step that owns a failed load's
            // whole transaction, and the pool's cleanup below reads the replicas
            // it leaves behind.
            release(core, target, now, &mut effects);
            // F9: a failed load whose model has a waiting `/v1/load` turn keeps
            // the boot error (F2's text) for it, as the F9 arm's own start does:
            // the command's start is `ensure_loaded`'s even where the worker's
            // swap ran it, and `fail_head` below fails the turn with the same
            // text. A worker head with no such turn - a request's swap, a
            // preload's (F8) - keeps none.
            if !live_load_turns(core, target).is_empty() {
                let name = name_of(core, target);
                core.boot_error.insert(target, load_failure(&name, error));
            }
            // S1's exception path with a pool (P1, its `loaded` list): the
            // replicas whose weights did load are ended, one op each, and F1's
            // transaction waits for the last of them ([`cleanup_answered`], which
            // runs the owner again when it lands). The swap stays `Failing`,
            // which is both the record of the error and the bound on the cleanup -
            // the worker makes no decision while one stands (T13's preamble), and
            // every op carries its own deadline. The opener is the failure
            // owner's ([`fail::cleanup_opened`]): the RAM refusal, the VRAM
            // give-up and the worker error owe the same endings (round 2's items
            // (a)-(c)), and the failed replica's own claim is already back where
            // it was - [`release`] above took it out of the op table.
            if record.kind == OpKind::Load
                && core
                    .replicas
                    .get(&record.target)
                    .is_some_and(|entry| entry.model == target)
                && is_pool(core, target)
                && cleaning_up(core, target)
                // Only an ending actually opened holds the transaction back: with
                // nothing loaded there is nothing to wait for, and returning here
                // would leave the swap `Failing` with no op in flight and its batch
                // never failed - a wedge (the step-in review's HIGH).
                && cleanup_opened(core, target, error, now, &mut effects)
            {
                return effects;
            }
            fail_head(core, target, error, &mut effects);
            if core.swap.as_ref().is_some_and(|swap| swap.target == target) {
                core.swap = None;
            }
        } else if record.kind == OpKind::Load && core.swap.is_none() {
            // A failed `Load` with no swap under way is F9's `ensure_loaded`
            // (`/v1/load`), and it is not F1's: the queue keeps its turns and the
            // worker retries them, so no batch is failed here. What the Python
            // leaves behind is `ensure_loaded`'s own - F7's cleanup of the
            // placement the start tried (`Service.unload` ends the engine and the
            // encoder it brought up, R1.2), F3's raw failure on the model so its
            // row says failed, and the boot error kept for the requests that
            // waited for that start (`serve/service.py` L456-457).
            //
            // `Service.boot_error` is `ensure_loaded`'s alone, which is why no
            // worker head carries one: a swap's target (F1) and a preload (F8)
            // both go through [`fail::fail_head`], which records none.
            //
            // The books are the in-bound start's alone: an op that ran out
            // its deadline is reported by `crate::core::dispatch`'s sweep, which
            // owns its books - it takes the op, moves the replica and says the
            // line - and a start it sweeps is not a start the actor failed inside
            // its bound. The load's turn is answered whatever the bound: the
            // sweep's report is the load's end too, and the command is never
            // left hanging on a start no engine will answer.
            //
            // F7's cleanup is not one of those books, and it runs whatever the
            // bound: the Python's `Router.load` exception path ends the placement
            // through `Service.unload` for every failure it catches
            // (`serve/router.py` L1497-1505), so a start the sweep reported left
            // `active` standing would put the next `/v1/load` on the placement the
            // failed start never left - R1.9's "it did not load: the next try
            // picks again".
            if let Some(model) = core.replicas.get(&record.target).map(|entry| entry.model) {
                let name = name_of(core, model);
                let failure = load_failure(&name, error);
                // `ensure_loaded`'s line (`serve/service_load.py::ServiceLoad._ensure_loaded`):
                // only a start failure - the engine's start error or a death
                // during start, both `Outcome::EngineDied` from
                // `actor::backend::map_engine_error` - says `did not load`.
                // A `GpuBusy`, `RamShort` or `ModelBusy` refusal is not one.
                if matches!(error, Outcome::EngineDied { .. }) {
                    effects.push(Effect::Log {
                        line: format!("[server] error: {name} did not load: {error}"),
                    });
                }
                effects.extend(crate::placements::on_failed_load(core, model, now));
                if record.deadline > now {
                    core.errors.insert(model, error.to_string());
                    core.boot_error.insert(model, failure.clone());
                }
                // F9: the failed load answers the command's turn with F2's text,
                // and the turn fails with it - the one turn of the model this arm
                // answers: the queue keeps its other turns, and the worker retries
                // them.
                fail_load_turns(core, model, &failure, &mut effects);
            }
        }
        return effects;
    }
    // A successful Load whose Loading state carries no placement takes the
    // model's standing `active` placement before `answered` hands the answer
    // to the swap's finish; a failed Load never reaches here.
    if record.kind == OpKind::Load && matches!(result, Ok(OpResult::Loaded { .. })) {
        adopt_active_placement(core, record.target);
    }
    let mut effects = Vec::new();
    answered(core, op, record.target, result, now, &mut effects);
    // F9: the load's end is the command's answer - a `/v1/load` turn still
    // waiting for this load, queued behind the work or granted over the engine's
    // restart, is answered here with the turn it took, and leaves with the
    // answer. A load with no turn of its own answers nothing: the worker's loads
    // are the batch's, and their turns are served by the grant (T8).
    //
    // P1: a pool's load is the whole pool's, so the command is answered when the
    // last of its replicas has loaded and not when the first does - Python's
    // `Router.load` calls `load()` on every replica of the service before it
    // returns (`serve/router.py` L515-526), so the 200 the handler carries is the
    // last replica's. Answered on the first one, the client would see 200 while
    // the pool's next engine is still `Loading` and the swap is still in flight.
    if record.kind == OpKind::Load && matches!(result, Ok(OpResult::Loaded { .. })) {
        if let Some(model) = core.replicas.get(&record.target).map(|entry| entry.model) {
            if next_loading(core, model).is_none() {
                answer_load_turns(core, model, now, &mut effects);
            }
        }
    }
    effects
}

/// A successful Load whose `Loading` state carries no placement (a swap from
/// Cold/Parked/Asleep, whose `opening_state` carried none) takes the model's
/// standing `active` placement, so `Resident` - and `/slots`' `gpu_mode` -
/// names the placement it loaded on. A `Loading` state that already carries
/// one is left alone.
fn adopt_active_placement(core: &mut Core, target: ReplicaId) {
    let Some(model) = core.replicas.get(&target).map(|entry| entry.model) else {
        return;
    };
    let Some(active) = core.models.get(&model).and_then(|entry| entry.active) else {
        return;
    };
    if let Some(replica) = core.replicas.get_mut(&target) {
        if let ReplicaState::Loading { placement, .. } = &mut replica.state {
            if placement.is_none() {
                *placement = Some(active);
            }
        }
    }
}

/// An ending that did not end the engine (rules S1 step 5, F10, R2.4): the op's
/// answer was an `Err`, or a Busy/Unsupported answer - the engine is still up.
/// The one owner of it (the review's items 1-2), by whose standing it is:
///
/// - an old of a hold's drain fails the hold (R2.4 step 3): the old goes back to
///   the resident it is and the hold goes the way a release takes it, with the
///   reason the reserve's POST answers 409 with;
/// - a claimed unload's engine (F10/P3) keeps serving: the op leaves the table,
///   the engine goes back to the state it serves from and the claim goes with
///   F10's finally - no second orphan `Reply::Error` behind the answer the
///   command took at acceptance (`Service.unload`'s "busy" changes nothing,
///   `serve/service.py` L956-989);
/// - an old of the swap under way stays the resident it is (`serve/router.py`
///   L1485-1505) while the swap fails its batch once (F1) and the target's
///   claimed loads go back where they were - the one owner of the failure's
///   cleanup, [`fail::fail_end`], runs the transaction;
/// - an ending of no drain, no claim and no swap under way (round 2's item 3) -
///   a hold whose turn expired while its drain ran - leaves the old the resident
///   it is with its op, and answers what F10's finally can.
///
/// An ending that ran out its op deadline never reaches here: `crate::core::dispatch`'s
/// sweep owns it (round 2's item 2).
fn ending_failed(
    core: &mut Core,
    op: OpId,
    replica: ReplicaId,
    result: &Result<OpResult, Outcome>,
    now: Instant,
) -> Vec<Effect> {
    let mut effects = Vec::new();
    // The note the failed end carries: the answer's own where it is one, and the
    // stuck note S1 step 1 and R2.4 step 2 give a model that could not be ended
    // where the engine only answered (the old is still on the card it was on,
    // `serve/router.py` L1502-1505).
    let name = core
        .replicas
        .get(&replica)
        .map_or_else(String::new, |entry| name_of(core, entry.model));
    let why = match result {
        Err(error) => error.to_string(),
        Ok(OpResult::Busy) => "the engine answered busy".to_string(),
        Ok(OpResult::Unsupported) => "the engine answered unsupported".to_string(),
        Ok(
            OpResult::Parked { .. }
            | OpResult::Loaded { .. }
            | OpResult::EndedAsleep { .. }
            | OpResult::Refused(_)
            | OpResult::Already
            | OpResult::Done
            | OpResult::NotLoaded,
        ) => format!("the engine could not be ended: it answered {result:?}"),
    };
    // R2.4 steps 2-3: an old of a hold's drain whose ending failed. The old
    // could not be ended, so it is still on the card it was on - the Python
    // leaves it resident there - and the hold goes the way a release takes it
    // with the reason, which is what the reserve's POST answers 409 with.
    if let Some(id) = drain_failed_by(core, replica) {
        let reason = Outcome::EngineStuck {
            message: format!("{name} could not be ended: {why}"),
        };
        unended(core, op, replica);
        crate::holds::drain::fail(core, id, &reason, &mut effects);
        return effects;
    }
    let Some(model) = core.replicas.get(&replica).map(|entry| entry.model) else {
        return effects;
    };
    if core.unloading == Some(model) {
        // F10/P3's claimed unload: the engine answered without ending, so it
        // keeps serving - the op leaves the table with the state that carried it
        // and the engine goes back to the `Resident` it is - and F10's finally
        // runs: the claim goes and the pick ends with it.
        unended(core, op, replica);
        answer_unload(core, model, result, true, &mut effects);
        return effects;
    }
    if core.swap.as_ref().is_some_and(|swap| swap.olds.contains(&model)) {
        // S1 step 5: the old could not be ended - it stays resident and current
        // and serves (`serve/router.py` L1485-1505) - and the swap fails its
        // batch once (F1): the one owner releases every op the swap opened, the
        // target's claimed loads go back where they were, and the queue moves on.
        // An `Err` carries its own error into the batch; a Busy/Unsupported
        // answer carries the stuck note above.
        let error = match result {
            Err(error) => error.clone(),
            Ok(_) => Outcome::EngineStuck {
                message: format!("{name} could not be ended: {why}"),
            },
        };
        let Some(target) = core.swap.as_ref().map(|swap| swap.target) else {
            return effects;
        };
        fail_end(core, target, &error, now, &mut effects);
        return effects;
    }
    // A Unload op of no drain, no claim and no swap under way (round 2's item
    // 3): the drain that opened it is gone - a hold whose turn expired mid-drain
    // takes its books with it and leaves the in-flight ending alone - so there
    // is nobody to fail and nothing to answer. The engine that did not end is
    // still on the card it was on and stays the resident it is
    // (`serve/router.py` L1502-1505), and its op leaves the table with it: left
    // standing, `Unloading{op}` with no drain, no claim and no swap is an op
    // nobody owns, and the model's next request queues behind an ending the
    // drain has already given up on. F10's finally answers what it can.
    unended(core, op, replica);
    answer_unload(core, model, result, true, &mut effects);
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
        Some(OpKind::Park | OpKind::Evict | OpKind::Sleep | OpKind::WakeFromSleep) | None => {}
    }
}

/// Whether the swap under way is a pool's failed load with replicas still to end
/// (P1, S1's exception path): its target is `model` and the record stands `Failing`
/// on it.
fn cleaning_up(core: &Core, model: ModelId) -> bool {
    core.swap
        .as_ref()
        .is_some_and(|swap| swap.target == model && matches!(swap.phase, SwapPhase::Failing { .. }))
}

/// One of S1's exception path's cleanups answered (P1, `serve/router.py`
/// L1516-1523): the replica is down and the fold moves on, or - where the engine
/// could not be ended - the model may still run, so it is kept counted once at the
/// end of `residents` and made `current`, exactly as the Python's `except` does.
/// F1's transaction runs once every replica has answered, with the error the swap
/// kept: the cleanup's own answer - a failure's, or an overran ending's, which the
/// deadline sweep reports with the text of its own bound - moves the books and not
/// the text (`serve/router.py` L1519's `return e`).
///
/// Tests: `failure_paths::an_overran_pool_cleanup_fails_the_batch_with_the_loads_own_error`.
fn cleanup_answered(
    core: &mut Core,
    op: OpId,
    replica: ReplicaId,
    result: &Result<OpResult, Outcome>,
    now: Instant,
) -> Vec<Effect> {
    let mut effects = Vec::new();
    let Some(model) = core.replicas.get(&replica).map(|entry| entry.model) else {
        return effects;
    };
    // An ending that ran out its bound is the deadline sweep's, not this one's
    // (round 2's item 2, the same guard the drain block of `on_op_done` and
    // `fail::unending_olds` read): the sweep reports it with the op still in the
    // table and owns it - taking the op out here and moving the replica would
    // leave the sweep nothing to sweep and a hung engine serving the next
    // request. The op and the replica carrying it are left standing for the
    // `Tick` that makes the replica `Stuck` and asks for the kill (round 3's
    // item 2).
    let overrun = core.ops.get(&op).is_some_and(|record| record.deadline <= now);
    if !overrun {
        core.ops.remove(&op);
    }
    let mut error = None;
    // S1's exception path: the engine is still up wherever the ending did not end
    // it - an answer of `Busy` or `Unsupported`, which the Python leaves loaded,
    // or a failure - and then the replica stays a resident one and the model is
    // counted once, at the end of `residents`. The answer's own error is kept for
    // the arm below that has no swap to read one from; the batch is failed with
    // the swap's, whatever this answer said.
    let still_up = match result {
        Ok(OpResult::Busy | OpResult::Unsupported) => true,
        Err(why) => {
            error = Some(why.clone());
            true
        }
        // The engine answered its ending, so the replica is down.
        Ok(
            OpResult::Done
            | OpResult::NotLoaded
            | OpResult::Already
            | OpResult::EndedAsleep { .. }
            | OpResult::Parked { .. }
            | OpResult::Loaded { .. }
            | OpResult::Refused(_),
        ) => false,
    };
    // An overran ending is left to the sweep, so its replica is not moved here:
    // the sweep puts it in the state that names the process that survived.
    if !overrun {
        if still_up {
            let (placement, generation, pid) = core.replicas.get(&replica).map_or((None, None, None), |entry| {
                (
                    crate::core::transitions::carried_placement(&entry.state),
                    crate::core::transitions::replica_generation(&entry.state),
                    crate::core::transitions::replica_pid(&entry.state),
                )
            });
            swap::mark_resident(core, replica, placement, generation, pid);
            core.residents.retain(|kept| *kept != model);
            core.residents.push(model);
            core.current = Some(model);
        } else if let Some(entry) = core.replicas.get_mut(&replica) {
            entry.state = ReplicaState::Cold;
        }
    }
    // Another replica's ending is still running: the transaction waits for it.
    // This replica's ending is answered here - or, when it overran, left to the
    // deadline sweep - so it holds the transaction back for no one.
    if unloading_replicas(core, model).into_iter().any(|one| one != replica) {
        return effects;
    }
    let Some(swap) = core.swap.as_ref() else {
        return effects;
    };
    if swap.target != model {
        return effects;
    }
    // A batch F5's guard already failed is not failed again (`answered`): the
    // turns of the model by now joined after the error.
    let answered = matches!(swap.phase, SwapPhase::Failing { answered: true, .. });
    // F1 fails the batch with the error the swap kept, and not with the cleanup's
    // own answer: the Python's `_swap` prints the cleanup's failure as a warning
    // (`serve/router.py` L1515-1518, "warning: ending {new.model} replica failed
    // ({cleanup})") and its `return e` (L1519) is the load's. An overran ending -
    // which `crate::core::dispatch`'s sweep reports with the text of its own bound
    // - is not a reason of the swap's, so it does not replace one.
    let kept = match &swap.phase {
        SwapPhase::Failing { error, .. } => Some(error.clone()),
        SwapPhase::Unloading | SwapPhase::Loading => error,
    };
    if answered {
        core.swap = None;
        return effects;
    }
    let Some(kept) = kept else {
        core.swap = None;
        return effects;
    };
    // F1's transaction now that the last cleanup answered: the batch is failed
    // once with the error the swap kept, and the swap goes - it is that swap.
    // The release is not run here (round 3's item 2): the load's own failure ran
    // it before the cleanup opened, and running it again would end the placement
    // and kill every pid of the model - including the replica this very answer
    // just kept `Resident` and `current`. Only the failed replica load's own
    // books are owed here, and the load's failure already released them; what is
    // left is the batch and the swap.
    fail_head(core, model, &kept, &mut effects);
    if core.swap.as_ref().is_some_and(|swap| swap.target == model) {
        core.swap = None;
    }
    effects
}

/// A request ended and the engine released it (rule T11): the turn leaves, but
/// only where the event names the replica and the generation the turn is
/// actually running on. A lease that is not the turn's current one is refused:
/// a turn is granted once and the route ends it once with the grant's
/// generation, so such a report is a duplicate or a buggy one, not an engine
/// replaced mid-request, and the turn is not this one's to end (`docs/design.md`
/// §3.2, M5). Its summary stores nothing while the turn still runs - the turn's
/// own end writes the one row.
///
/// Rule T11 through [`on_leave`]; the lease check is this handler's own, since
/// the event carries the replica and the generation (`docs/design.md` §3.2).
pub fn on_request_ended(
    core: &mut Core,
    turn: TurnId,
    replica: ReplicaId,
    generation: Generation,
    summary: Option<Box<RequestSummary>>,
    now: Instant,
) -> Vec<Effect> {
    if !lease_matches(core, turn, replica, generation) {
        // A stale lease is a duplicate or buggy report, not an engine replaced
        // mid-request: a turn is granted once and the route ends it once with
        // the grant's generation (`TurnGuard::end_now` sends the one
        // `RequestEnded`), so a report whose lease is not the turn's current
        // one names an end that already happened or never will. The turn's own
        // end stores its one row (`basalt @ 0db0a4faa serve/service.py`
        // 2325-2337 writes a row per finished request, in the request's
        // `finally` when `busy` is set, 2283-2285); a summary on a stale lease
        // stores nothing here while the turn still runs - the lease check still
        // decides everything else, and the stale lease ends no turn, releases
        // no replica and changes no state but the history.
        let mut effects = vec![Effect::Log {
            line: format!("stale lease on turn {turn:?}: {replica:?} at {generation:?}"),
        }];
        if let Some(summary) = summary {
            effects.extend(store_ended_summary(core, turn, replica, *summary));
        }
        return effects;
    }
    conv_book::record(core, replica, generation, summary.as_deref());
    on_leave(core, turn, summary, now)
}

/// A granted request's start (TG1b-2, `Event::TurnStarted`): the route's ONE
/// clock read of the start, the path it came in on, the served model's name, the
/// request's cap on new tokens and the replica's slot count, kept on the turn's
/// live entry until the turn's own end.
///
/// What it keeps: a turn that is in `core.turns`, of kind [`TurnKind::Request`],
/// in state [`TurnState::Running`] and whose `live` is still `None` takes the
/// start, and its slot is the lowest free one - Python's `_slot_of`,
/// `basalt @ 0db0a4faa serve/service.py` 1659-1667: the LOWEST index `i <
/// start.total` that no OTHER turn holds, where a turn holds `s` when it runs on
/// the SAME replica and its `live` is `Some` with `slot == Some(s)` and
/// `s < start.total`; `None` when every index is held. The turn being started
/// holds nothing yet, so it is never among the others.
///
/// What it ignores, answering nothing and changing nothing: a turn the core has
/// never seen, one that already ended or left, any other kind or state, and a
/// second `TurnStarted` for a turn that already took its start. An ignored
/// report never creates or changes an entry, so the books stand exactly as they
/// were.
pub fn on_turn_started(core: &mut Core, turn: TurnId, start: TurnStart) -> Vec<Effect> {
    let Some(entry) = core.turns.get(&turn) else {
        return Vec::new();
    };
    // Only a running request whose start has not come yet takes one: a turn the
    // core has never seen, one that already ended or left, any other kind or
    // state, and a second `TurnStarted` are all ignored.
    if entry.kind != TurnKind::Request || entry.live.is_some() {
        return Vec::new();
    }
    let replica = match &entry.state {
        TurnState::Running { replica, .. } => Some(*replica),
        TurnState::Queued { .. } | TurnState::Failed | TurnState::Left => None,
    };
    let Some(replica) = replica else {
        return Vec::new();
    };
    let total = start.total;
    // `_slot_of`'s reading, re-asked: every index another running turn of this
    // replica holds below `total`.
    let held: Vec<u32> = core
        .turns
        .values()
        .filter(|other| matches!(other.state, TurnState::Running { replica: at, .. } if at == replica))
        .filter_map(|other| other.live.as_ref().and_then(|live| live.slot))
        .filter(|slot| *slot < total)
        .collect();
    let slot = (0..total).find(|index| !held.contains(index));
    if let Some(entry) = core.turns.get_mut(&turn) {
        entry.live = Some(TurnLive { start, slot });
    }
    Vec::new()
}

/// A `/slots` read saw an engine row owned by `turn` (TG1b-2 run (ii),
/// `Event::SlotSeen`): the row the engine says the request is running in becomes
/// the request's slot, over the one [`on_turn_started`] gave it.
///
/// Python: `st["slot"] = owners[thread]` (`basalt @ 0db0a4faa
/// serve/service.py` 1110-1113) - the engine's own slot table names the request
/// it is running, and that row is what the request's record carries when it ends
/// (2326).
///
/// What it takes: a turn that is in `core.turns`, of kind [`TurnKind::Request`],
/// in state [`TurnState::Running`] and whose `live` is `Some` - its live entry's
/// `slot` becomes the reported one.
///
/// What it ignores, answering nothing and changing nothing: a turn the core has
/// never seen, one that already ended or left, any other kind or state, and a
/// running request that never took a start - there is no live entry to write the
/// row to, and Python's `st` does not exist for a request that never started.
pub fn on_slot_seen(core: &mut Core, turn: TurnId, slot: u32) -> Vec<Effect> {
    let takes = core.turns.get(&turn).is_some_and(|entry| {
        entry.kind == TurnKind::Request && entry.live.is_some() && matches!(entry.state, TurnState::Running { .. })
    });
    if !takes {
        return Vec::new();
    }
    if let Some(live) = core.turns.get_mut(&turn).and_then(|entry| entry.live.as_mut()) {
        live.slot = Some(slot);
    }
    Vec::new()
}

/// Give a replica's started requests the slots the turn that just left freed
/// (TG1b-2).
///
/// Every [`TurnState::Running`] turn on that replica whose `live` is `Some` with
/// `slot == None` takes the lowest free index below its own `start.total` by the
/// rule of [`on_turn_started`], oldest first - by `start.started_unix_s`
/// (`f64::total_cmp`), then by turn id - one after the other, each assignment
/// counting as held for the next. A turn that finds every index below its own
/// `total` held takes no slot and waits for the next look.
///
/// Python: `_slot_of` re-asks on every look, so a request that took no slot
/// while the table was full takes the first one freed (`basalt @ 0db0a4faa
/// serve/service.py` 1659-1667, 1677, 1700, 2326).
fn give_free_slots(core: &mut Core, replica: ReplicaId) {
    let mut waiting: Vec<(TurnId, f64, u32)> = core
        .turns
        .iter()
        .filter(|(_, entry)| matches!(entry.state, TurnState::Running { replica: at, .. } if at == replica))
        .filter(|(_, entry)| entry.live.as_ref().is_some_and(|live| live.slot.is_none()))
        .filter_map(|(turn, entry)| {
            entry
                .live
                .as_ref()
                .map(|live| (*turn, live.start.started_unix_s, live.start.total))
        })
        .collect();
    waiting.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    for (turn, _, total) in waiting {
        // The re-ask, per turn: the lowest index below THIS turn's `total` that
        // no other running turn of the replica holds, the assignments made here
        // counting for the next one.
        let held: Vec<u32> = core
            .turns
            .values()
            .filter(|other| matches!(other.state, TurnState::Running { replica: at, .. } if at == replica))
            .filter_map(|other| other.live.as_ref().and_then(|live| live.slot))
            .filter(|slot| *slot < total)
            .collect();
        let Some(slot) = (0..total).find(|index| !held.contains(index)) else {
            continue;
        };
        if let Some(entry) = core.turns.get_mut(&turn) {
            if let Some(live) = entry.live.as_mut() {
                live.slot = Some(slot);
            }
        }
    }
}

/// Attach `summary` to the turn's record where one already stands - only where
/// that record carries none, so a duplicate report never overwrites the first -
/// and push a new record otherwise, newest last and bounded by `HISTORY_LIMIT`
/// as the normal push in [`on_leave`] is. One record per turn id, however many
/// ends report it (`basalt @ 0db0a4faa serve/service.py` 2325-2337 writes one
/// row per finished request).
///
/// TM10b-2a: the number is taken when the summary is STORED - the model's
/// `requests_done` after the `+= 1` (`basalt @ 0db0a4faa serve/service.py`
/// 2303-2304), the history row's `r_{number:04}` (2326) - and the record moves
/// to the BACK then, so history order is number order as Python's appends make
/// it (a record pushed earlier without a summary that now gets one moves too);
/// the cap evicts from the FRONT after the move (Python's
/// `deque(maxlen=500)`, 250). The stored summary comes back as the
/// [`Effect::RequestAccounted`] the accounting hook takes
/// (`crate::actor::backend::AccountingHook`); a summary that stores nothing (a
/// second report for the same turn, a report that carries none) takes no number
/// and emits nothing.
///
/// The generation the accounting carries is the replica's generation NOW, read
/// here at the moment the record is numbered: Python's `_drop_stale_best` reads
/// the engine's generation when it looks (`basalt @ 0db0a4faa serve/service.py`
/// 1265-1270: `gen = getattr(self.engine, "gen", self._best_gen)`), so a request
/// accounted after its engine moved on is accounted on the newer generation, not
/// on the one it was served on.
///
/// TM10b-2a M2: where the model has a reset in flight (`Core::totals_resets`),
/// the summary is stored on its record - pushed where none stands - but takes no
/// number, does not move and emits nothing: the settle waits on its
/// [`HeldSettle`] until [`on_totals_reset_done`] says how the file reset went
/// (`basalt @ 0db0a4faa serve/service.py` 2284: a request settling during a
/// reset waits on `status_lock`). Where no record stands and the turn is
/// ALREADY held - a duplicate report for a turn whose record the history cap
/// evicted - nothing is pushed either: the held settle already carries it, and
/// Python writes one row per finished request (`basalt @ 0db0a4faa
/// serve/service.py` 2325) into a capped deque (250), so the evicted row stays
/// evicted. Where the core does not hold the model, the
/// record is still pushed with its summary and stands unnumbered, and nothing is
/// emitted.
fn attach_or_push_record(
    core: &mut Core,
    model: ModelId,
    turn: TurnId,
    replica: ReplicaId,
    summary: Option<RequestSummary>,
) -> Option<Effect> {
    let records = core.history.entry(model).or_default();
    // `core.replicas` is a field disjoint from `core.history` that `records`
    // borrows, so the two borrows coexist.
    let generation = core.replicas.get(&replica).and_then(|at| replica_generation(&at.state));
    // A reset in flight holds the number: Python's request that settles during a
    // reset waits on `status_lock` and accounts only once the file reset's
    // outcome is known (`basalt @ 0db0a4faa serve/service.py` 2284,
    // `serve/handler.py` 737-742). `core.totals_resets` is a field disjoint from
    // `core.history` that `records` borrows, so the two borrows coexist.
    let pending = core.totals_resets.contains_key(&model);
    match records.iter().position(|record| record.turn == turn) {
        // The turn's record already carries a summary: the second report is
        // dropped (`basalt @ 0db0a4faa serve/service.py` 2325: one row per
        // finished request). It keeps its place and takes no number.
        Some(at) if records[at].summary.is_some() => {
            tracing::debug!("turn {turn:?} already carries a summary: the second report is dropped");
            None
        }
        // The record stands without a summary. A report that carries none leaves
        // it as it is; one that carries a summary stores it, and then either a
        // reset in flight holds it where it stands or it moves to the back, takes
        // the number and caps from the front after the move.
        Some(at) => {
            let summary = summary?;
            records[at].summary = Some(summary.clone());
            if pending {
                hold_settle(core, model, turn, replica, summary);
                return None;
            }
            // Take the number: `requests_done += 1` (`basalt @ 0db0a4faa
            // serve/service.py` 2303-2304). `core.models` is a field disjoint
            // from `core.history` that `records` borrows, so the two borrows
            // coexist; where the core does not hold the model the record stands
            // with its summary and unnumbered, and nothing is emitted.
            let entry = core.models.get_mut(&model)?;
            entry.requests_done += 1;
            let number = entry.requests_done;
            let name = entry.name.clone();
            // Move the record to the back, numbered, so history order is number
            // order. `at` came from `position`, so the remove always answers;
            // the `if let` only satisfies the type.
            if let Some(mut record) = records.remove(at) {
                record.number = Some(number);
                records.push_back(record);
            }
            while records.len() > HISTORY_LIMIT {
                records.pop_front();
            }
            Some(Effect::RequestAccounted {
                model: name,
                number,
                generation,
                summary: Box::new(summary),
            })
        }
        // No record stands: one is pushed, newest last. A record without a
        // summary takes no number and emits nothing - the number is taken when
        // the summary arrives (the move above).
        None => {
            let Some(summary) = summary else {
                push_record(
                    records,
                    RequestRecord {
                        turn,
                        replica,
                        summary: None,
                        number: None,
                    },
                );
                return None;
            };
            if pending {
                // L3: a turn already held carries its settle - a duplicate
                // report for a turn whose record the cap evicted pushes no row
                // of its own, the held settle being the one row Python writes
                // per finished request (`basalt @ 0db0a4faa serve/service.py`
                // 2325, the capped deque at 250). [`hold_settle`] still runs:
                // it is the one that keeps a turn held once. `core.totals_resets`
                // is a field disjoint from `core.history` that `records` borrows,
                // so the two borrows coexist.
                let held = core
                    .totals_resets
                    .get(&model)
                    .is_some_and(|state| state.held.iter().any(|held| held.turn == turn));
                if !held {
                    push_record(
                        records,
                        RequestRecord {
                            turn,
                            replica,
                            summary: Some(summary.clone()),
                            number: None,
                        },
                    );
                }
                hold_settle(core, model, turn, replica, summary);
                return None;
            }
            // Take the number before the push, so the record stands numbered:
            // `requests_done += 1` (`basalt @ 0db0a4faa serve/service.py`
            // 2303-2304). Where the core does not hold the model the record is
            // still pushed, with its summary and unnumbered, and nothing is
            // emitted.
            let Some(entry) = core.models.get_mut(&model) else {
                push_record(
                    records,
                    RequestRecord {
                        turn,
                        replica,
                        summary: Some(summary),
                        number: None,
                    },
                );
                return None;
            };
            entry.requests_done += 1;
            let number = entry.requests_done;
            let name = entry.name.clone();
            push_record(
                records,
                RequestRecord {
                    turn,
                    replica,
                    summary: Some(summary.clone()),
                    number: Some(number),
                },
            );
            Some(Effect::RequestAccounted {
                model: name,
                number,
                generation,
                summary: Box::new(summary),
            })
        }
    }
}

/// A record pushed newest last, bounded by `HISTORY_LIMIT` from the front
/// (`basalt @ 0db0a4faa serve/service.py` 250: `deque(maxlen=500)`).
fn push_record(records: &mut VecDeque<RequestRecord>, record: RequestRecord) {
    records.push_back(record);
    while records.len() > HISTORY_LIMIT {
        records.pop_front();
    }
}

/// A settle of a model with a reset in flight waits on its [`HeldSettle`] until
/// [`on_totals_reset_done`] says how the file reset went: Python's request that
/// settles during a reset waits on `status_lock`
/// (`basalt @ 0db0a4faa serve/service.py` 2284, `serve/handler.py` 737-742).
/// A turn already held is not held twice: Python writes ONE row per finished
/// request (`basalt @ 0db0a4faa serve/service.py` 2325, the row in the request's
/// own `finally`), and a duplicate report for a turn whose record the cap
/// evicted must not number it twice when the outcome comes.
fn hold_settle(core: &mut Core, model: ModelId, turn: TurnId, replica: ReplicaId, summary: RequestSummary) {
    if let Some(state) = core.totals_resets.get_mut(&model) {
        if state.held.iter().any(|held| held.turn == turn) {
            return;
        }
        state.held.push_back(HeldSettle { turn, replica, summary });
    }
}

/// A `RequestEnded`'s summary into the turn's model's history, exactly once
/// (`basalt @ 0db0a4faa serve/service.py` 2325-2337 writes one row per
/// finished request), via [`attach_or_push_record`]. The turn's model comes
/// from the books, or from the tombstone where the turn has already left them -
/// the tombstone keeps its model (`crate::core::state::Tombstone`); a turn
/// neither knows is logged, naming the turn, and dropped. No state but the
/// history moves.
///
/// Three kinds of summary store nothing, so the turn's own end stays the one
/// row it writes: a `Load`/preload turn's (no request, as [`on_leave`] stores
/// none for it), a turn that still runs under another lease (the stale report
/// names an end that is not this turn's current one - the turn's own
/// `RequestEnded` on its grant's generation stores the row), and a `Failed`
/// turn (it never reached an engine, so Python's `busy` was never set and its
/// `finally` writes no row, `basalt @ 0db0a4faa serve/service.py` 2283-2285,
/// 2325).
fn store_ended_summary(core: &mut Core, turn: TurnId, replica: ReplicaId, summary: RequestSummary) -> Vec<Effect> {
    let (model, kind, running, failed) = match core.turns.get(&turn) {
        Some(entry) => (
            entry.model,
            entry.kind,
            matches!(entry.state, TurnState::Running { .. }),
            matches!(entry.state, TurnState::Failed),
        ),
        None => match core.tombstones.get(&turn) {
            Some(tombstone) => (tombstone.model, tombstone.kind, false, false),
            None => {
                return vec![Effect::Log {
                    line: format!("a summary for turn {turn:?} names no model: dropped"),
                }]
            }
        },
    };
    if kind != TurnKind::Request {
        return Vec::new();
    }
    if running {
        return Vec::new();
    }
    if failed {
        return Vec::new();
    }
    // TM10b-2a: the summary stored here is the stale-lease report's row - it is
    // numbered and moved to the back like any stored summary, and the
    // `RequestAccounted` effect carries the generation the replica is at when
    // the record is numbered (`basalt @ 0db0a4faa serve/service.py`
    // 1265-1270), not the one this event names.
    match attach_or_push_record(core, model, turn, replica, Some(summary)) {
        Some(effect) => vec![effect],
        None => Vec::new(),
    }
}

/// A model's totals reset BEGINS (TM10b-2a, `/api/totals-reset`, `basalt @
/// 0db0a4faa serve/handler.py` 737-742): Python resets the FILE first and
/// zeroes `requests_done` only when that did not raise, all under
/// `status_lock`. So the count is NOT zeroed here - the model's reset becomes
/// pending in [`Core::totals_resets`], [`Effect::TotalsReset`] hands the route's
/// `ticket` to the accounting hook, and the summaries stored while it is pending
/// are held unnumbered until [`Event::TotalsResetDone`] says how the file reset
/// went. A reset that arrives while one runs queues behind it, as the lock
/// serializes them, and emits nothing now.
///
/// It is emitted ALWAYS, even for a model the core does not hold (then the name
/// is the empty string, a line is logged, and no state is kept), so the route's
/// wait is always answered. It decides nothing: dispatch runs no pass after it,
/// as it does for [`on_vram_reserve`].
pub fn on_totals_reset(core: &mut Core, model: ModelId, ticket: u64, now: Instant) -> Vec<Effect> {
    let mut effects = Vec::new();
    let Some(entry) = core.models.get(&model) else {
        effects.push(Effect::Log {
            line: format!(
                "a totals reset names a model the core does not hold ({model:?}): the route's wait is answered with the empty name"
            ),
        });
        effects.push(Effect::TotalsReset {
            model: String::new(),
            ticket,
        });
        return effects;
    };
    let name = entry.name.clone();
    // A reset already runs: the lock serializes them, so this one queues.
    if let Some(state) = core.totals_resets.get_mut(&model) {
        state.queued.push_back(ticket);
        return effects;
    }
    let at = now + TOTALS_RESET_DEADLINE;
    core.totals_resets.insert(
        model,
        TotalsResetState {
            running: (ticket, at),
            queued: VecDeque::new(),
            held: VecDeque::new(),
        },
    );
    // The sweep's clock: the reset's bound REPLACES a deadline that has already
    // passed and joins an earlier future one as the sooner of the two, exactly
    // as [`sweep_totals_resets`] folds it back in on every `Tick`. After a
    // request the field holds the last queue beat, soon in the past: the
    // actor's park rule now keeps a passed deadline while a reset is pending
    // (TM10b-2a round 5), so a plain min would still get its `Tick`, but the
    // Core's own state would hold a stale instant after the start, and the
    // Driver (which has no park rule) would see it. The reset's start leaves
    // `next_deadline` ahead (H1; `a_reset_that_starts_replaces_a_passed_deadline`).
    core.next_deadline = Some(match core.next_deadline {
        Some(now_at) if now_at > now => now_at.min(at),
        _ => at,
    });
    effects.push(Effect::TotalsReset { model: name, ticket });
    effects
}

/// The file reset's outcome for `ticket` ([`Event::TotalsResetDone`], TM10b-2a
/// M2, `basalt @ 0db0a4faa serve/handler.py` 737-742): on `ok` the model's
/// `requests_done` goes to zero, on a failure it stays; then every settle held
/// while the reset ran is numbered and accounted in the order it settled, and
/// the next queued reset of the model begins. A ticket that names no running
/// reset - a late answer after [`sweep_totals_resets`] ended it as failed - is
/// logged and ignored.
pub fn on_totals_reset_done(core: &mut Core, ticket: u64, ok: bool, now: Instant) -> Vec<Effect> {
    let mut effects = Vec::new();
    let Some(model) = core
        .totals_resets
        .iter()
        .find(|(_, state)| state.running.0 == ticket)
        .map(|(model, _)| *model)
    else {
        effects.push(Effect::Log {
            line: format!("the outcome of totals reset {ticket} names no running reset: ignored"),
        });
        return effects;
    };
    end_totals_reset(core, model, ok, now, &mut effects);
    effects
}

/// The `Tick` half of TM10b-2a M2: a pending totals reset past its
/// [`crate::bounds::TOTALS_RESET_DEADLINE`] ends as failed, exactly as a
/// `TotalsResetDone { ok: false }` for its ticket would end it, plus one line
/// naming the ticket. A later answer for that ticket then names no running reset
/// and is ignored ([`on_totals_reset_done`]).
///
/// The sweep also keeps a pending reset's deadline armed. [`on_totals_reset`]
/// arms the reset's bound once, and every `Tick` folds the earliest pending
/// reset's deadline back in, both the same way: an earlier deadline is kept
/// only while it is strictly future, and one that has already passed is
/// replaced - a passed deadline will never come ([`beat`]'s reading of it,
/// `docs/design.md` §4.1, M9), exactly as [`beat`] re-arms. The actor's park
/// rule keeps a passed deadline while a reset is pending (TM10b-2a round 5), so
/// the Tick that runs this sweep always comes; the replacing fold is what makes
/// that Tick leave `next_deadline` strictly AHEAD of now, so the actor does not
/// run it again at once (the no-spin test,
/// `a_pending_reset_never_leaves_a_passed_deadline_after_a_tick`).
pub fn sweep_totals_resets(core: &mut Core, now: Instant) -> Vec<Effect> {
    let due: Vec<(ModelId, u64)> = core
        .totals_resets
        .iter()
        .filter(|(_, state)| state.running.1 <= now)
        .map(|(model, state)| (*model, state.running.0))
        .collect();
    let mut effects = Vec::new();
    for (model, ticket) in due {
        end_totals_reset(core, model, false, now, &mut effects);
        effects.push(Effect::Log {
            line: format!("totals reset {ticket} of model {model:?} ran past its deadline: ended as failed"),
        });
    }
    if let Some(at) = core.totals_resets.values().map(|state| state.running.1).min() {
        core.next_deadline = Some(match core.next_deadline {
            Some(now_at) if now_at > now => now_at.min(at),
            _ => at,
        });
    }
    effects
}

/// One model's pending reset ends: the count is zeroed on `ok` and kept on a
/// failure, every held settle is numbered and accounted in the order it settled,
/// and the next queued reset begins - or the model's entry goes.
fn end_totals_reset(core: &mut Core, model: ModelId, ok: bool, now: Instant, effects: &mut Vec<Effect>) {
    let Some(mut state) = core.totals_resets.remove(&model) else {
        return;
    };
    if ok {
        if let Some(entry) = core.models.get_mut(&model) {
            entry.requests_done = 0;
        }
    }
    let name = match core.models.get(&model) {
        Some(entry) => entry.name.clone(),
        None => String::new(),
    };
    let held = std::mem::take(&mut state.held);
    for settle in held {
        // The accounting never depends on the record: Python's `finally` numbers
        // and books the request whatever the history cap did to its row
        // (`basalt @ 0db0a4faa serve/service.py` 2303-2309, 2325). The generation
        // it is accounted on is the replica's now (1265-1270).
        let generation = core
            .replicas
            .get(&settle.replica)
            .and_then(|at| replica_generation(&at.state));
        let Some(entry) = core.models.get_mut(&model) else {
            continue;
        };
        entry.requests_done += 1;
        let number = entry.requests_done;
        effects.push(Effect::RequestAccounted {
            model: name.clone(),
            number,
            generation,
            summary: Box::new(settle.summary.clone()),
        });
        // Where the cap has not already dropped the row, it takes the number and
        // moves to the back, so history order is number order, and the cap
        // evicts from the front after the move. A row the cap already dropped is
        // simply not placed, as Python's capped deque drops it too.
        if let Some(records) = core.history.get_mut(&model) {
            if let Some(at) = records.iter().position(|record| record.turn == settle.turn) {
                records[at].number = Some(number);
                if let Some(record) = records.remove(at) {
                    records.push_back(record);
                }
                while records.len() > HISTORY_LIMIT {
                    records.pop_front();
                }
            }
        }
    }
    // The lock serializes the resets: the next queued one begins now, AFTER every
    // accounted settle has gone out, and its own held settles start empty.
    if let Some(next) = state.queued.pop_front() {
        let at = now + TOTALS_RESET_DEADLINE;
        core.totals_resets.insert(
            model,
            TotalsResetState {
                running: (next, at),
                queued: state.queued,
                held: VecDeque::new(),
            },
        );
        // The same fold as at the reset's start (H1): the queued reset's bound
        // replaces a past deadline instead of folding behind it.
        core.next_deadline = Some(match core.next_deadline {
            Some(now_at) if now_at > now => now_at.min(at),
            _ => at,
        });
        effects.push(Effect::TotalsReset {
            model: name,
            ticket: next,
        });
    }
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
///
/// Review A1-1's reclaim hangs off the same beat, in two halves. The expired
/// tombstones leave the books WITH their turns: a turn that has ended for good
/// is the queue's and the handler's local no more (the Python keeps a Turn only
/// in the queue and the handler's local variable, `serve/router.py` L257, L350,
/// L899-908, so an ended turn is garbage), and the tombstone is the one clock
/// that says when it ended. And every turn that has ended for good since the
/// last pass - whatever book ended it, an editable one or one this module does
/// not reach into - is tombstoned here, so the sweep finds it: [`expire_tombstones`]
/// runs before the worker and [`stamp_ended_turns`] after, so a turn the worker
/// itself ends is tombstoned in the same pass. A `Queued` or a `Running` turn
/// is never removed ([`turn_is_terminal`] is the one reading of the pair).
pub fn pass(core: &mut Core, now: Instant) -> Vec<Effect> {
    expire_tombstones(core, now);
    let effects = schedule(core, now);
    stamp_ended_turns(core, now);
    effects
}

/// The bound a turn's tombstone stands for before the turn's book leaves with
/// it. The value 3 is set by the existing `failure_paths` tests, not by a
/// design bound: they read a turn that ended at the queue deadline 90 s and
/// 120 s after it ended (`WEDGE` is the 30 min queue deadline plus 90 s, and
/// one of them hops 60 s before it), so the reclaim must not run at or before
/// 120 s, and the next bound past that is three. A tombstone the report of an
/// id the core never took leaves (the [`UNKNOWN_MODEL`] of `on_leave`'s spent
/// branch) stands for the spent window (`TOMBSTONE_TTL`, bounds.rs) alone -
/// there is no turn to reclaim, and
/// `grant::a_tombstone_expires_after_its_bound` pins that bound itself.
const TURN_TOMBSTONE_BOUNDS: u32 = 3;

/// The tombstones whose bound has run out leave the books, and with each one
/// its turn (review A1-1): an ended turn - T1's `failed` or `left`, read through
/// [`turn_is_terminal`] - stands in [`Core::turns`] only while its tombstone
/// stands, because the tombstone is what answers a late report for the id and
/// the only per-turn clock the books carry. A `Queued` or a `Running` turn is
/// never removed - only the terminal pair is - so a reused id (which the
/// counters never hand out) would stand.
fn expire_tombstones(core: &mut Core, now: Instant) {
    let expired: Vec<TurnId> = core
        .tombstones
        .iter()
        .filter(|(_, tombstone)| {
            let bounds = if tombstone.model == UNKNOWN_MODEL {
                1
            } else {
                TURN_TOMBSTONE_BOUNDS
            };
            tombstone.at + TOMBSTONE_TTL * bounds <= now
        })
        .map(|(turn, _)| *turn)
        .collect();
    for turn in expired {
        core.tombstones.remove(&turn);
        if core
            .turns
            .get(&turn)
            .is_some_and(|entry| turn_is_terminal(&entry.state))
        {
            core.turns.remove(&turn);
        }
    }
}

/// Every turn that has ended for good and stands without a tombstone gets one:
/// the tombstone is the clock [`expire_tombstones`] reads, and the books that
/// end a turn are not all reachable from one place - the failure owner's batch
/// (`schedule::fail`'s `fail_batch`/`fail_load_turns`), the drain's landing
/// (`holds::drain`'s `land`), the hold's terminal move (`holds::state`'s
/// `finalize`) and the sleep fold's refusal all end turns in files this module
/// does not write into - so the pass, once per event after the worker, is the
/// one place that sees every ended turn whatever book ended it. The turns the
/// editable books end carry their tombstone from the point where they end
/// (`on_leave`, `on_stop`, `on_tick`), and a stamp here only ever fills the
/// rest; `at` is this pass's `now`, the same clock every inline tombstone uses.
fn stamp_ended_turns(core: &mut Core, now: Instant) {
    let ended: Vec<(TurnId, ModelId, TurnKind)> = core
        .turns
        .iter()
        .filter(|(turn, entry)| turn_is_terminal(&entry.state) && !core.tombstones.contains_key(turn))
        .map(|(turn, entry)| (*turn, entry.model, entry.kind))
        .collect();
    for (turn, model, kind) in ended {
        core.tombstones.insert(turn, Tombstone { model, kind, at: now });
    }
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
            let mut preloaded = Vec::new();
            admit_residents(core, now, &mut effects, &mut preloaded);
            // Morning question 11 (b): a preload turn ENDS at its grant, through
            // the one leave rule (T11) - see the batch below for the whole note.
            for turn in preloaded {
                effects.extend(on_leave(core, turn, None, now));
            }
        }
        if core.unloading.is_some() {
            // T13 step 4: a model being unloaded holds the pass until its op ends.
            break;
        }
        let Some(head) = head_model(core) else {
            // T13 step 4: nothing is queued, so there is nothing to decide.
            break;
        };
        // F9: the head is a `/v1/load` turn of the current model - the load
        // command's own engine, `ensure_loaded`, which no other pass starts:
        // the swap would only open for a head that is not current, and the
        // grant needs an engine the load has not started yet. The load op joins
        // the table here and the load's end answers the turn
        // ([`on_op_done`]'s load-turn hooks).
        //
        // The start this earns passes the same VRAM gate as the swap's step 7
        // (rule R1.3's sibling, `--min-free-vram-mib`, `serve/service.py`
        // L485-496: every weights start waits for the free VRAM it needs and is
        // refused with `GpuBusy` once the bound has run out). The gate lives in
        // [`vram`], which `placements` may not reach
        // (`tools/router-layers.toml`), so the claim and the room check come back
        // from there and the start is gated here (the review's MEDIUM 4).
        if core.current == Some(head) && head_is_load(core) {
            let (mut made, start) = crate::placements::load_engine(core, head, now);
            if let Some((op, replica)) = start {
                if vram::gate(core, head, replica, op, 0, now, &mut made) {
                    made.push(Effect::StartOp {
                        op,
                        replica,
                        kind: OpKind::Load,
                        credit_mib: 0,
                    });
                    // The engine start carries the machine's VRAM reserve like
                    // every other start (S1 step 7's figure, task 15d): the
                    // line and the `ApplyVramReserve` effect with it.
                    made.extend(crate::core::transitions::reserve_effects(core, replica, false));
                }
            }
            effects.extend(made);
        }
        if core.config.co_resident {
            if !co_resident(core, head, now, &mut effects) {
                break;
            }
            continue;
        }
        if core.current == Some(head) {
            let mut preloaded = Vec::new();
            let granted = grant_batch(core, head, now, &mut effects, &mut preloaded);
            // Morning question 11 (b), F8: a preload turn ENDS at its grant - the
            // Python's preload turn is a `Turn(svc, holds=False)` that blocks
            // nothing once granted (`Router.preload`, `serve/router.py`
            // L882-889 @ basalt 0db0a4faa) - so each turn the batch granted as
            // `Preloaded` leaves right here, through the one leave rule (T11):
            // `on_leave` moves the same books a normal leave moves - the tombstone
            // (`record`), the drain's and the swap's and the idle sleep's read of
            // the engine (`may_end`), the pick cleanup - and takes the turn out of
            // no running total because it never entered one (T1: a preload holds
            // nothing). This is no recursion into the pass: `on_leave` never runs
            // the pass itself (it is dispatch's, once per event - see its doc), so
            // the leave only moves books and returns the (empty for a granted
            // preload) effects of its own. Standing `Running` it would instead
            // hold the engine's end gate forever: the server preloads its first
            // entry at start-up (`serve/server.py` L824-834 @ basalt 0db0a4faa),
            // and `/v1/unload` would answer `Busy` (option (a)'s `may_end_model`
            // gate, kept exactly as it is - a request's turn still guards the
            // engine) for as long as that turn stood.
            for turn in preloaded {
                effects.extend(on_leave(core, turn, None, now));
            }
            if granted > 0 {
                continue;
            }
            // F7 / `Service.load` (`serve/service.py` L718-728): a resident head
            // whose engine died while idle has nothing to grant on, and the pass
            // would wait for a reply that never comes while the request hangs to
            // the queue deadline (the review's item 3).
            restart_dead_engine(core, head, now, &mut effects);
            break;
        }
        if core.running == 0 && core.current.is_none_or(|old| may_end_model(core, old)) {
            // R1.10 / F6 / T13 step 7: every card the head could use is one the
            // router may not use, so its batch is refused at once with GpuBusy
            // instead of starting a swap that cannot load. The refusal is F4's
            // `_fail_batch`, which also ends the head's pick when nothing runs.
            if let Some(message) = choice::nowhere(core, head) {
                effects.extend(fail_batch(
                    core,
                    head,
                    &Outcome::GpuBusy {
                        message,
                        engine_refused: false,
                    },
                ));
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
/// Rule T13 steps 5-6, `docs/design-rules-scheduling.md` §1. Step 5b is the
/// worker's own [`crate::park::evict::end_held_parked`] below it (11a's rule,
/// landed with 9d's books): a head parked on a card the router may not use has
/// that copy ended before its cards are read, and no wake goes onto the card.
fn co_resident(core: &mut Core, head: ModelId, now: Instant, effects: &mut Vec<Effect>) -> bool {
    // T13 step 6: a resident head's turns were just considered by step 2, so the
    // pass waits for one of them to end - unless the resident has no engine at
    // all to grant on and nothing in flight to wait for (round 2's item 1), which
    // is the same dead resident the co-resident-off path restarts.
    if core.residents.contains(&head) {
        restart_dead_engine(core, head, now, effects);
        return false;
    }
    // T13 step 5a (R1.10 / F6): every card the head could use is one the router
    // may not use, so its batch is refused at once with GpuBusy instead of
    // starting a swap that cannot load.
    if let Some(message) = choice::nowhere(core, head) {
        effects.extend(fail_batch(
            core,
            head,
            &Outcome::GpuBusy {
                message,
                engine_refused: false,
            },
        ));
        return true;
    }
    // T13 step 5c: the head is placed before anything reads its cards (R1.8), and
    // the olds are S5's list - every non-hold resident that conflicts with it.
    // R2.3: a hold's head is placed by nothing and has nowhere it may not go
    // (`choice::nowhere` is None for a stand-in that is not in `Core::models`,
    // and `choice::place` reads the same map), so what decides for it is the
    // drain (R2.4), which [`crate::holds::drain`] owns.
    if let Some(id) = crate::holds::drain::hold_of(core, head) {
        return hold_drain(core, id, now, effects);
    }
    // T13 step 5b (R3.7): a head parked on a card the router may not use has
    // that copy ended before anything reads its cards - the worker's call site
    // of `end_held_parked`, which `placements::place` owns for the load
    // command's path. The ending is an op, so the pass ends it here and the
    // next event's pass reads the free cards: a parked head on a held card is
    // never woken onto it (the Python's saved `_place` does the same before
    // its pick).
    crate::park::evict::end_held_parked(core, head, now, effects);
    // The `use` half of the worker's `_place` (PL1a followup): the pick moves
    // `active` only when it places, so the moved / standing reading hands a
    // moved head to `use_placement` - the placement it leaves is ended and the
    // replica's cards join the placement's, so the load the pass opens starts
    // on them - and a head that stands where it stands is moved by nothing (no
    // Kill, no encoder change), the composition `placements::place` makes for
    // the load command's path.
    // P6.10 slice 2a (beyond parity): a service never evicts a busy model. With no
    // free card, no budget fit and no all-idle card it waits like T13 step 5e:
    // another model may load beside the residents meanwhile.
    if choice::service_waits(core, head, &waiting_before(core, head)) {
        let Some(beside) = load_beside(core) else {
            return false;
        };
        crate::park::evict::end_held_parked(core, beside, now, effects);
        start_swap(core, beside, now, effects);
        return false;
    }
    let standing = core.models.get(&head).and_then(|entry| entry.active);
    effects.extend(choice::place(core, head, &waiting_before(core, head)));
    let moved = core.models.get(&head).and_then(|entry| entry.active);
    if moved != standing {
        if let Some(placement) = moved {
            effects.extend(crate::placements::use_placement(core, head, placement, now));
        }
    }
    let olds = olds(core, head);
    // T13 step 5d: with no old running the swap starts, and the olds may be
    // empty, which is a load beside the residents (T14).
    if !olds
        .iter()
        .any(|old| core.running_by.get(old).copied().unwrap_or(0) > 0 || !may_end_model(core, *old))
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
    // T13 step 5b for the model that loads beside (`serve/router.py`
    // L1382-1384: `_held_parked(beside)` -> `_end_held_parked`): its parked copy
    // on a card the router may not use ends before anything reads its cards -
    // the same call the head's path makes above (the review's item 9).
    crate::park::evict::end_held_parked(core, beside, now, effects);
    start_swap(core, beside, now, effects);
    false
}

/// F7 / `Service.load` (`serve/service.py` L718-728): a resident head whose
/// engine died while idle - Cold, but still resident and current - has nothing
/// to grant on, and the pass would wait for a reply that never comes while the
/// request hangs to the queue deadline (the review's item 3). The Python grants
/// and `ensure_loaded` restarts the engine on the placement it restarts on; the
/// core's shape is a swap with no olds: the load restarts the engine and T13
/// step 9's batch serves the turns that waited for it.
///
/// Both paths of the worker pass read it through here (round 2's item 1): with
/// `co-resident` off the head is `current` and T13 step 7's `grant_batch` found
/// nothing to grant, and with it on the head is a resident T13 step 6 waits for
/// and step 2's admission passed over for want of a `Resident` engine. Only
/// where nothing is in flight: an engine coming up or asleep is its owner's, and
/// the wait is right.
fn restart_dead_engine(core: &mut Core, head: ModelId, now: Instant, effects: &mut Vec<Effect>) {
    if !restartable_head(core, head) {
        return;
    }
    start_swap(core, head, now, effects);
}

/// Whether the resident head of the queue has no engine to grant on and nothing
/// in flight to wait for (the review's item 3): none of its replicas is
/// `Resident`, none is asleep or parked (the sleep module's wake owns those), and
/// no op is under way on any of them. A replica in a dying state (`Exiting`,
/// `Killing`, `Stuck`) does not open a load - a state a load cannot open on - and
/// the pass waits for its report.
fn restartable_head(core: &Core, head: ModelId) -> bool {
    core.residents.contains(&head)
        && !core.replicas.values().any(|replica| {
            replica.model == head
                && (matches!(replica.state, ReplicaState::Resident { .. })
                    || matches!(replica.state, ReplicaState::Parked { .. } | ReplicaState::Asleep { .. })
                    || replica_carries_op(&replica.state))
        })
}

/// Whether `replica` is a corpse the books still call `Resident` (the review's
/// A-H2): its engine has no process left in [`Core::pids`] and no turn runs on it
/// any more. A resident whose engine died mid-request has to stay `Resident`
/// while the request runs - the invariant `RunningTurnNotResident` refuses any
/// other state under a running turn - and the death report is said once, by the
/// actor's watcher, so this is the point where the state may finally move.
fn is_corpse(core: &Core, replica: ReplicaId) -> bool {
    core.replicas
        .get(&replica)
        .is_some_and(|entry| matches!(entry.state, ReplicaState::Resident { .. }))
        && !engine_lives(core, replica)
        && !fail::running_on(core, replica)
}

/// The model of the queue's head, which alone decides the next move (T13 step
/// 3, S4).
fn head_model(core: &Core) -> Option<ModelId> {
    core.queue
        .front()
        .and_then(|turn| core.turns.get(turn).map(|entry| entry.model))
}

/// R2.3 / R2.4: the head of the queue is a hold's preload turn, so the drain is
/// what decides. `true` is "decide again", as [`co_resident`]'s is - a hold that
/// landed makes the turns behind it admitable (R2.4 step 3).
///
/// Rule R2.4, `docs/design-rules-cards-ram.md` §2. The drain is not a
/// [`Core::swap`]: the invariant `SwapTargetUnknown` refuses a swap whose target
/// is neither a resident nor loading, and a hold is neither until it lands (R2.1
/// puts it in `residents` only at `resident`, and it is not in `Core::models` so
/// it can carry no engine to load). Its olds end through the one owner of an
/// ending ([`open_ending`], S1 step 5) and its progress is read off the core -
/// the hold's own state is the record, the olds are recomputed every pass because
/// an old leaves `residents` as it goes, and an old mid-ending is one whose engine
/// carries an op.
fn hold_drain(core: &mut Core, id: HoldId, now: Instant, effects: &mut Vec<Effect>) -> bool {
    // R2.2 step 6: a reserve that named a pid books and then waits for the
    // reading, and the reading comes *before* the booking stands - a dead pid
    // books nothing. A hold whose pid has not been read is therefore not drained
    // yet: `start_time_ticks` 0 is the "none" of the identity
    // (`holds::booking`'s unverified stamp), and the reading that confirms it is
    // what lets the drain start.
    let parked = core
        .holds
        .get(&id)
        .is_some_and(|hold| hold.pid.is_some_and(|identity| identity.start_time_ticks == 0));
    if parked {
        return false;
    }
    // R2.3: an engine loading on one of the hold's cards holds the drain back -
    // landing over it would put a resident on a card that is no longer the
    // router's (invariant I4), and the Python's worker is one thread, inside
    // `_swap` while a load runs.
    let Some(held) = crate::holds::drain::cards(core, id) else {
        return false;
    };
    if crate::holds::drain::loading_on(core, &held) {
        return false;
    }
    // R2.3: `olds` = the residents that conflict with the hold's cards, and no
    // hold - a hold is not swapped out, it is not an old.
    let olds = crate::holds::drain::olds(core, id);
    // R2.3: an old with a running turn holds the drain back, and another queued
    // model may load beside the residents instead (T13 step 5e); with none, the
    // pass waits for the reply that ends the old. The worker's inner loop breaks
    // here, and the commit is below it: a hold behind a running turn is still
    // `booked` (`test_a_shutdown_releases_the_hold_a_running_turn_left_booked`).
    if olds
        .iter()
        .any(|old| core.running_by.get(old).copied().unwrap_or(0) > 0)
    {
        let Some(beside) = load_beside(core) else {
            return false;
        };
        start_swap(core, beside, now, effects);
        return false;
    }
    // R2.3: the worker commits - a `booked` hold becomes `draining`, its turn
    // taken for the drain (`serve/router.py` L1378-1379, under the lock and
    // before the drain runs outside it).
    crate::holds::drain::begin(core, id, olds.first().copied(), now, effects);
    // R2.4 step 2's guard, before step 1: an old the hold cannot end fails it at
    // once, and a hold that will fail ends no parked copy
    // (`test_a_failing_hold_ends_no_parked_copy`).
    if let Some(error) = crate::holds::drain::cannot_end(core, id, &olds) {
        crate::holds::drain::fail(core, id, &error, effects);
        return true;
    }
    // R2.4 step 2: an old whose engine is parked in the books is out without
    // having ended, and each old leaves `residents` as it goes
    // (`serve/router.py` L1483-1487). `ended_old` takes the ended ones. An old
    // whose engines are gone is ended at once too - no engine to end, no process
    // to kill - through the one owner (`fail::end_gone`), so the drain never lands
    // a hold over a dead resident (the fuzz's seed 373, `ResidentOnHeldCard`).
    for old in &olds {
        if crate::holds::drain::parked_out(core, *old) {
            crate::holds::drain::retire(core, *old);
        } else if crate::holds::drain::gone(core, *old) {
            end_gone(core, *old, effects);
        }
    }
    // R2.4 step 1 (rule R3.6): the parked copies standing on the held cards end
    // first, each pool replica judged on its OWN cards.
    crate::holds::drain::end_parked(core, id, now, effects);
    // R2.4 step 2: the olds end one at a time, each bounded by its op's deadline
    // - the Core's reading of `DRAIN_FIFO_S`, which `bounds.rs` keeps on the
    // engine's side - and the pass waits for the answer before the next one. An
    // old still standing means the drain is not done: either its ending is under
    // way and the pass waits for it, or it is the next one to open. Landing over
    // it would make the hold resident while an engine it owes nothing still stands
    // on its card.
    let standing = olds
        .iter()
        .any(|old| core.residents.contains(old) && next_loaded(core, *old).is_some());
    if standing {
        if let Some(old) = next_ending(core, &olds) {
            open_ending(core, old, now, effects);
        }
        return false;
    }
    // R2.4 step 3: every old is out, so the hold holds its cards and answers its
    // reserve; the loop then runs the admission for the turns behind it.
    crate::holds::drain::land(core, id, effects);
    true
}

/// The next old of a hold's drain whose ending is not under way (R2.4 step 2):
/// still a resident, with an engine up, and none of its engines carrying an op -
/// S1 step 5 ends one old at a time, so the pass waits for that answer.
fn next_ending(core: &Core, olds: &[ModelId]) -> Option<ModelId> {
    olds.iter().copied().find(|old| {
        core.residents.contains(old) && next_loaded(core, *old).is_some() && !crate::holds::drain::ending(core, *old)
    })
}

/// R2.4 steps 2-3: the hold whose drain an ending just failed, or `None` where no
/// drain is under way. The queue's head is the hold's preload turn and the hold is
/// `draining`, so this drain is the one running (S4: the head alone decides), and
/// `replica` belongs to one of the residents it is ending.
///
/// The Python raises `EngineStuck("{old.model} could not be ended: {e}")` there
/// (`serve/router.py` L1502-1505) and the failure transaction of step 3 runs on
/// it; a hold already released or reaped while the drain ran answers `None` here,
/// because its turn is out of the queue and the olds stay out.
fn drain_failed_by(core: &Core, replica: ReplicaId) -> Option<HoldId> {
    let head = head_model(core)?;
    let id = crate::holds::drain::hold_of(core, head)?;
    let draining = core
        .holds
        .get(&id)
        .is_some_and(|hold| hold.state == HoldState::Draining);
    if !draining {
        return None;
    }
    let model = core.replicas.get(&replica).map(|entry| entry.model)?;
    crate::holds::drain::olds(core, id).contains(&model).then_some(id)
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
            engine_refused: false,
        };
        // R2.1: a hold's turn going expired is the hold going failed - the one
        // setter takes its books with it (the turn leaves `Left`, the cards go to
        // `card_errors`, the waiting reserve is answered 409, R2.5): a `Booked`
        // hold whose turn is out of the queue is the invariant
        // `HoldTurnNotQueued` (the review's item 4).
        if let Some(id) = hold_of_turn(core, turn) {
            let holder = core.holds.get(&id).map_or_else(String::new, |hold| hold.holder.clone());
            let reason = format!("hold {holder}: {error}");
            let _ = crate::holds::hold_to(
                core,
                id,
                HoldState::Failed { reason: reason.clone() },
                Some(reason),
                &mut effects,
            );
            // R2.1's terminal move took the hold's turn `Left` with it (review
            // A1-1): the tombstone stands at the point where it ends, as every
            // ended turn's does, and the pass sweeps the pair once the bound
            // runs out. The guard is round 2's LOW: the setter's answer is
            // ignored above, so a move the state table refuses - or a hold that
            // was already terminal - leaves the turn `Queued`, and a `Queued`
            // turn is never tombstoned: the reclaim reads `turn_is_terminal`,
            // and a tombstone on a live turn would only be re-stamped forever.
            if let Some(entry) = core.turns.get(&turn) {
                if turn_is_terminal(&entry.state) {
                    record(core, turn, now, entry.model, entry.kind);
                }
            }
            continue;
        }
        let Some((model, kind)) = core.turns.get(&turn).map(|entry| (entry.model, entry.kind)) else {
            continue;
        };
        if let Some(entry) = core.turns.get_mut(&turn) {
            entry.state = TurnState::Failed;
            entry.error = Some(error.clone());
        }
        effects.push(Effect::Reply(Reply::Failed { turn, error }));
        // The turn gave up its place (review A1-1): its tombstone stands at the
        // point where it ends, as every ended turn's does.
        record(core, turn, now, model, kind);
        // F4's tail: the turn gave up its place and nothing of the model runs, so
        // its pick must not outlive it (R1.9, `serve/router.py` L1313-1314) - a
        // pick without work is the invariant `ChoiceWithoutWork` (the review's
        // item 5).
        end_pick_if_idle(core, model);
    }
    effects
}

/// The hold standing for `turn` (R2.3: a booked hold queues its preload turn),
/// or `None` where the turn is a model's.
fn hold_of_turn(core: &Core, turn: TurnId) -> Option<HoldId> {
    core.holds.iter().find(|(_, hold)| hold.turn == turn).map(|(id, _)| *id)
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

/// True where the queue's head is a `/v1/load` turn (F9): the load command's
/// turn, booked by [`crate::placements::on_load`].
fn head_is_load(core: &Core) -> bool {
    core.queue
        .front()
        .and_then(|turn| core.turns.get(turn))
        .is_some_and(|entry| entry.kind == TurnKind::Load)
}

/// F9's answer at a load that ended well: every `/v1/load` turn of `model`
/// still waiting is answered with the turn it took - the 200 the handler's
/// `/v1/load` carries (`serve/handler.py` L699) - and leaves with the answer
/// ([`on_leave`], T11).
fn answer_load_turns(core: &mut Core, model: ModelId, now: Instant, effects: &mut Vec<Effect>) {
    for turn in live_load_turns(core, model) {
        effects.push(Effect::Reply(Reply::Turn { turn }));
        effects.extend(on_leave(core, turn, None, now));
    }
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
