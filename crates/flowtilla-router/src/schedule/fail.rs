//! The failure half of the worker pass, split out of `schedule` (task M-B2
//! item 5): the swap under way goes to `Failing` when one of its ops fails
//! (S1's exception path), a batch of queued turns is failed with its error
//! (F4's `_fail_batch` - the refusal of a load that cannot start, and of a head
//! with nowhere to load, R1.10), and the transaction a failed load runs (F1) and
//! the guard a worker error runs (F5).
//!
//! The review of 041a36c's common thread lives here: four failure-cleanup paths
//! each cleaned a different subset of a swap's books and everything else fell to
//! the 30-minute deadline sweep. The one owner of a swap or load that ended badly
//! is [`fail_end`] - whatever the cause (an op `Err`, a Busy/Unsupported answer,
//! a RAM refusal, a VRAM give-up, a deadline sweep, a worker error) it releases
//! every op the swap or load opened, returns every claimed replica to where it
//! was, ends the pick (F4's tail), fails the batch once (F1) and clears the swap
//! only if it is that swap. [`release`] is its half a worker error owes (F5's
//! head handling is its own); [`unended`] and [`end_placement`] are the steps the
//! failure paths share.

use std::time::Instant;

use crate::bounds::{OP_DEADLINE, WORKER_BACKOFF_S, WORKER_ERR_S};
use crate::choice;
use crate::core::state::Core;
use crate::core::transitions::{carried_placement, replica_generation, replica_op, replica_pid};
use crate::core::types::{
    Effect, HoldId, HoldState, ModelId, OpId, OpKind, Outcome, ReplicaId, ReplicaState, Reply, SwapPhase, TurnId,
    TurnKind, TurnState,
};
use crate::schedule::pool::loaded_beside;
use crate::schedule::swap::open_op;

/// The swap under way goes to [`SwapPhase::Failing`] when an op of it failed
/// (S1's exception path, `serve/router.py` L1497-1523). The error is kept so F1
/// can fail the batch with it once the cleanup is done, and the swap stays
/// `Failing` rather than being dropped: its olds and its target are still standing
/// until that cleanup runs, and the worker pass makes no decision while a swap is
/// under way (T13's preamble).
///
/// An op belongs to the swap when it runs on the target's engine or on one of the
/// olds'; an op of no swap under way fails nothing here. The answer says whether it
/// did, which is what F1's transaction is gated on.
///
/// Rule S1's exception path, `docs/design-rules-scheduling.md` §2.
pub(crate) fn fail_swap(core: &mut Core, target: ReplicaId, error: &Outcome) -> bool {
    let Some(model) = core.replicas.get(&target).map(|entry| entry.model) else {
        return false;
    };
    let Some(swap) = &mut core.swap else {
        return false;
    };
    if swap.target != model && !swap.olds.contains(&model) {
        return false;
    }
    if matches!(swap.phase, SwapPhase::Failing { .. }) {
        return true;
    }
    swap.phase = SwapPhase::Failing {
        error: error.clone(),
        answered: false,
        during: swap.phase.half(),
    };
    true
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
    end_pick_if_idle(core, model);
    effects
}

/// F4's tail (rule F4, `serve/router.py` L1313-1314): the batch is over and
/// nothing of the model runs, so its pick ends - a pick without work is the
/// invariant `ChoiceWithoutWork` (I5). [`fail_batch`] runs it for a failed batch;
/// the queue deadline's expiry (`schedule::on_tick`) runs it for a turn that gave
/// up its place, where no batch is failed but the pick must not outlive the turn
/// that made it (the review's item 5).
pub(crate) fn end_pick_if_idle(core: &mut Core, model: ModelId) {
    if core.choice.contains_key(&model)
        && core.running_by.get(&model).copied().is_none_or(|count| count == 0)
        && !core
            .queue
            .iter()
            .any(|queued| core.turns.get(queued).is_some_and(|entry| entry.model == model))
    {
        choice::end_choice(core, model);
    }
}

/// The error a waiting request gets for a failed load (rule F2
/// `load_failure`, `serve/router.py` L139-144): the text `"<name> did not load:
/// <e>"`, the kind the API maps to its status kept - a [`Outcome::GpuBusy`], an
/// [`Outcome::EngineStuck`] and a [`Outcome::RamShort`] stay what they are, and
/// every other error becomes [`Outcome::EngineDied`].
///
/// Python: adapted: the Python keeps `EngineStartError`'s log in the error it
/// builds; the Core's [`Outcome`] has no variant that carries one and the actor
/// already reports a failed start as [`Outcome::EngineDied`]
/// (`crate::actor::backend`), so the log has nowhere to live and is not carried.
pub(crate) fn load_failure(name: &str, error: &Outcome) -> Outcome {
    let text = format!("{name} did not load: {error}");
    match error {
        Outcome::GpuBusy { engine_refused, .. } => Outcome::GpuBusy {
            message: text,
            engine_refused: *engine_refused,
        },
        Outcome::EngineStuck { .. } => Outcome::EngineStuck { message: text },
        // R4.10: `RamShort` is a `GpuBusy` subclass, so the Python's
        // `isinstance(e, (GpuBusy, EngineStuck))` holds and `type(e)(text)`
        // rebuilds it. The type is what the API answers with `Retry-After`
        // (`handler.py:845-846` catches `RamShort` before `GpuBusy`), so the
        // figures ride along with the wrapped text.
        Outcome::RamShort {
            need_mib,
            available_mib,
            floor_mib,
            ..
        } => Outcome::RamShort {
            model: name.to_string(),
            need_mib: *need_mib,
            available_mib: *available_mib,
            floor_mib: *floor_mib,
            wrapped: Some(text),
        },
        Outcome::EngineDied { .. } | Outcome::ModelUnavailable { .. } | Outcome::ModelBusy { .. } => {
            Outcome::EngineDied { message: text }
        }
    }
}

/// The name a load failure is told in: the model's own, or its id where it is a
/// hold's stand-in and so is not in `Core::models` (R2.1).
pub(crate) fn name_of(core: &Core, model: ModelId) -> String {
    core.models
        .get(&model)
        .map_or_else(|| model.0.to_string(), |entry| entry.name.clone())
}

/// The hold standing for `model`, if there is one (R2.1): a hold is its own type
/// and not a model, so a failed load of one is a failed hold.
fn hold_of(core: &Core, model: ModelId) -> Option<HoldId> {
    core.holds
        .iter()
        .find(|(_, hold)| hold.model == model)
        .map(|(id, _)| *id)
}

/// A failed swap's whole transaction (rule F1, `serve/router.py` L1391-1397):
/// the head's pick ends - it did not load, so the next try picks again - a hold
/// that failed to load goes the way a release takes it while every other model
/// carries the raw failure in [`Core::errors`] (F3), and the head's batch is failed
/// once with the model-naming error (F2, F4). `current` and `residents` are left as
/// S1 left them, and the queue moves on: the next request for that model tries
/// again, one load per batch.
///
/// Rule F1, `docs/design-rules-scheduling.md` §4.
pub(crate) fn fail_head(core: &mut Core, head: ModelId, error: &Outcome, effects: &mut Vec<Effect>) {
    // R1.9: it did not load, so the pick must not outlive the try that failed.
    choice::end_choice(core, head);
    match hold_of(core, head) {
        // R2.4 step 3 and R2.1: a hold that failed to load goes the way a release
        // takes it - the cards are the router's again - and the reason stands on
        // them in `card_errors`, not in `errors`.
        Some(id) => {
            let reason = format!("hold {}: {error}", holder_of(core, head));
            let _ = crate::holds::hold_to(
                core,
                id,
                HoldState::Failed { reason: reason.clone() },
                Some(reason),
                effects,
            );
        }
        None => {
            core.errors.insert(head, error.to_string());
        }
    }
    let name = name_of(core, head);
    let failure = load_failure(&name, error);
    // Python's `_swap` failure branch (`serve/router.py::Router._swap`) logs
    // the failed load once, before failing the batch; `fail_batch` below
    // runs per waiting request, so this is the one place per failed load.
    // The VRAM give-up (`crate::schedule::vram::on_tick`) already logged
    // its own `{name} did not load: {error}` line before calling in here,
    // so its refusal - the one `GpuBusy` naming `min_free_vram_mib` - is
    // not logged a second time.
    let vram_logged = matches!(error, Outcome::GpuBusy { message, .. } if message.contains("(min_free_vram_mib)"));
    if !vram_logged {
        effects.push(Effect::Log {
            line: format!("[server] error: {name} did not load: {error}"),
        });
    }
    // No boot error here: `Service.boot_error` is `ensure_loaded`'s alone
    // (`serve/service.py` L456-457), and a worker head - a swap's target, a
    // preload's (F8) - is not an `ensure_loaded`. The F9 path (`/v1/load`) is the
    // one that keeps one, in `schedule::on_op_done`'s failed-load arm.
    effects.extend(fail_batch(core, head, &failure));
}

/// Who reserved the cards `model` stands for (R2.2 step 2), for a failed hold's
/// reason.
fn holder_of(core: &Core, model: ModelId) -> String {
    core.holds
        .values()
        .find(|hold| hold.model == model)
        .map_or_else(String::new, |hold| hold.holder.clone())
}

/// The worker's error guard (rule F5, `serve/router.py` L1417-1443): the error is
/// logged - the same text at most once per `WORKER_ERR_S`, with a repeat count when
/// it repeats inside the window - the swap under way goes so it cannot answer busy
/// for ever, and the head the pass chose is dealt with the way a failed load is:
/// a hold that was draining is released, a head that is resident and `current`
/// loaded before the error and is left alone, and every other one carries the error
/// and has its batch failed. The pass then backs off `WORKER_BACKOFF_S` before it
/// runs again, so an error that repeats every pass does not spin the worker.
///
/// Rule F5, `docs/design-rules-scheduling.md` §4. The Core is total, so nothing
/// here can raise; an error inside the guard is the caller's to log
/// (`docs/design.md` §3.3).
pub(crate) fn worker_error(core: &mut Core, head: Option<ModelId>, error: &Outcome, now: Instant) -> Vec<Effect> {
    let mut effects = Vec::new();
    let line = format!("router worker error: {error}");
    let repeated = core.worker_error.last.as_deref() == Some(line.as_str());
    let inside = core
        .worker_error
        .at
        .is_some_and(|at| now.saturating_duration_since(at) < WORKER_ERR_S);
    if repeated && inside {
        // The same error again inside the window: it is counted, and said once when
        // the window passes.
        core.worker_error.repeats += 1;
    } else {
        let repeats = core.worker_error.repeats;
        let said = if repeated && repeats > 0 {
            format!("{line} (repeated {repeats} times)")
        } else {
            line.clone()
        };
        effects.push(Effect::Log { line: said });
        core.worker_error.last = Some(line);
        core.worker_error.at = Some(now);
        core.worker_error.repeats = 0;
    }
    // A swap left under way would answer busy for ever. It goes, and the one
    // owner releases what it opened first (the review's item 8: clearing the swap
    // without the release leaves the ops it opened to the 30-minute deadline
    // sweep): the ops leave the table, the claimed replicas go back to where they
    // were, and the placement the load tried ends. F5's head handling below
    // answers the batch, so the owner's fail half is not run here; a head that is
    // resident and current is left alone, and so is its swap's target where it is
    // that same head - and "left alone" means the target has an engine up, which
    // the guard below reads off the replicas and not off the books.
    //
    // The release owes S1's exception path's graceful ends too (round 2's item
    // (c)): the replicas of the target that loaded are ended, one `Unload` each,
    // and the swap stays `Failing` until they answer - the fold in
    // `schedule::cleanup_answered` runs F1's transaction once the last of them
    // has. Clearing the swap while an ending stands would leave that ending
    // nobody folds and the loaded replica orphaned.
    //
    // A swap `Failing` with an op of its target in flight is a cleanup under
    // way (a `Failing` swap with nothing in flight is cleared below): its graceful ends stand
    // and the fold (or, for an ending that overruns, the deadline sweep) owns
    // it. The error leaves it alone - releasing it again would end the placement
    // and kill the very replicas those ends are ending, and clearing it would
    // leave their ops to no fold (the round-2 check's MEDIUM 2) - and the fold
    // fails the target's batch then, so the head handling below skips a head
    // that is that target.
    let mut cleaning = false;
    let mut folds_later = None;
    if let Some((target, phase_failing)) = core
        .swap
        .as_ref()
        .map(|swap| (swap.target, matches!(swap.phase, SwapPhase::Failing { .. })))
    {
        // A cleanup is under way only while an op of the target stands: a
        // `Failing` swap with nothing in flight has no fold coming and is
        // cleared here like any other (the step-in review's HIGH).
        let failing = phase_failing
            && core
                .ops
                .values()
                .any(|op| core.replicas.get(&op.target).is_some_and(|entry| entry.model == target));
        if failing {
            cleaning = true;
            folds_later = Some(target);
        } else {
            // "It loaded" reads the engines and not the books (task A11): the target
            // is left alone only where one of its replicas is `Resident`. A swap
            // under way whose target is resident and `current` is the restart of a
            // head whose engine died (`schedule::restart_dead_engine` ->
            // `swap::start_swap`, F7 / `Service.ensure_loaded`): the model is in
            // `residents` and `current` *because* its engine went, so there is no
            // engine to leave alone and the swap's opening is an abandoned start.
            //
            // Clearing the swap without the release - what reading the books alone
            // did - is the wedge fuzz seed 10543 found: the restart's `Load` was
            // waiting for RAM room (rule R4.6 at S1 step 7), so its `StartOp` had
            // not gone out, and the release is the one place that takes back what
            // such an opening books - the op whose start never went out, the
            // `Loading` replica carrying it, the room hold naming it, the wakes the
            // claim took and the VRAM wait it stood in. Left behind, the pass that
            // follows reads `restartable_head`, which refuses a model with an op
            // under way on any of its replicas, so nothing ever started or ended
            // that claim again: the model is "loading" for the length of the op's
            // bound and its turns never run.
            let loaded = core.residents.contains(&target)
                && core.current == Some(target)
                && !loaded_beside(core, target).is_empty();
            if !loaded {
                release(core, target, now, &mut effects);
                cleaning = cleanup_opened(core, target, error, now, &mut effects);
            }
        }
    }
    if !cleaning {
        core.swap = None;
    }
    if let Some(head) = head.filter(|head| folds_later != Some(*head)) {
        // The head's batch is answered here, once (F5). Where this error just
        // opened the target's graceful ends, the fold that runs when they answer
        // must not fail the target's turns again: those are turns that joined
        // after the error (the round-2 check's MEDIUM 1; the Python's guard,
        // `serve/router.py` L1416-1440, fails only the batch it handled).
        if let Some(swap) = core.swap.as_mut() {
            if swap.target == head {
                if let SwapPhase::Failing { answered, .. } = &mut swap.phase {
                    *answered = true;
                }
            }
        }
        choice::end_choice(core, head);
        if let Some(id) = hold_of(core, head) {
            let reason = format!("hold {}: {error}", holder_of(core, head));
            let _ = crate::holds::hold_to(
                core,
                id,
                HoldState::Failed { reason: reason.clone() },
                Some(reason),
                &mut effects,
            );
        } else if core.residents.contains(&head) && core.current == Some(head) {
            // It loaded before the error: its turns are served and it carries no
            // load error.
        } else {
            core.errors.insert(head, error.to_string());
            let failure = load_failure(&name_of(core, head), error);
            effects.extend(fail_batch(core, head, &failure));
        }
    }
    // F5: the backoff is the bound on the next pass. The Python sleeps
    // `WORKER_BACKOFF_S` outside the lock and after the batch is failed; the Core
    // owns no clock (`docs/design.md` §4.1), so it arms the deadline instead.
    let backoff = now + WORKER_BACKOFF_S;
    core.next_deadline = Some(core.next_deadline.map_or(backoff, |at| at.min(backoff)));
    effects
}

/// The `/v1/load` turns of `model` still waiting for a load (F9): queued behind
/// the work they waited for, or granted over the engine's restart. The load's
/// end answers them, and they are the one turns the failed-load arms answer.
pub(crate) fn live_load_turns(core: &Core, model: ModelId) -> Vec<TurnId> {
    core.turns
        .iter()
        .filter(|(_, entry)| {
            entry.model == model
                && entry.kind == TurnKind::Load
                && matches!(entry.state, TurnState::Queued { .. } | TurnState::Running { .. })
        })
        .map(|(turn, _)| *turn)
        .collect()
}

/// F9's answer at a load that failed: every `/v1/load` turn of `model` still
/// waiting is failed with the model-naming error (F2's `load_failure`) and
/// leaves failed with it, as a failed batch's turns are
/// ([`fail_batch`]); the queue keeps its other turns, and the worker
/// retries them.
pub(crate) fn fail_load_turns(core: &mut Core, model: ModelId, failure: &Outcome, effects: &mut Vec<Effect>) {
    for turn in live_load_turns(core, model) {
        core.queue.retain(|kept| *kept != turn);
        if let Some(entry) = core.turns.get_mut(&turn) {
            entry.state = TurnState::Failed;
            entry.error = Some(failure.clone());
        }
        effects.push(Effect::Reply(Reply::Failed {
            turn,
            error: failure.clone(),
        }));
    }
}

// ---------------------------------------------------------------------------
// The one failure-cleanup owner (the review of 041a36c's common thread)
// ---------------------------------------------------------------------------

/// The one owner of the cleanup a swap or a load that ended badly owes, whatever
/// the cause - an op `Err`, a Busy/Unsupported answer, a RAM refusal, a VRAM
/// give-up, a deadline sweep, a worker error (the review's core: four
/// failure-cleanup paths each cleaned a different subset and everything else fell
/// to the 30-minute deadline sweep). One transaction, in order:
///
/// 1. [`release`] - every op the swap or the load opened leaves the table, every
///    claimed replica goes back to where it was (an old that did not end to the
///    `Resident` it is, a claimed target to Cold or - a wake the claim took - to
///    Parked with the cache book back and its MiB), and the placement the load
///    tried ends (F7);
/// 2. S1's exception path's graceful ends ([`cleanup_opened`]) - every replica of
///    the target that is `Resident` gets an `Unload` of its own and the swap goes
///    `Failing` until they answer. Where any opened, the transaction stops here:
///    the swap stands `Failing` - the record of the error and the bound on the
///    cleanup - and `schedule::cleanup_answered`'s fold runs the two steps below
///    once the last of them has answered, exactly as the S1 exception path does
///    (`serve/router.py` L1515-1523). This is what the RAM refusal, the VRAM
///    give-up and the worker error owed too (round 2's items (a)-(c)): without
///    it a loaded replica was orphaned - `Resident{pid}` while the model stood on
///    no placement, in no `residents`, with no swap and no op - the engine lived
///    for ever and the model's next request stayed Queued;
/// 3. F1 and F4's tail ([`fail_head`]) - the head's pick ends and its batch is
///    failed once with the error;
/// 4. the swap is cleared - only if it is that swap (a stale wait must not clear
///    another model's swap).
///
/// Rule S1's exception path, `docs/design-rules-scheduling.md` §2; F1 and F4, §4.
pub(crate) fn fail_end(core: &mut Core, target: ModelId, error: &Outcome, now: Instant, effects: &mut Vec<Effect>) {
    release(core, target, now, effects);
    if cleanup_opened(core, target, error, now, effects) && core.swap.as_ref().is_some_and(|swap| swap.target == target)
    {
        // The graceful ends are under way: the fold runs steps 3 and 4 when the
        // last of them answers.
        return;
    }
    fail_head(core, target, error, effects);
    if core.swap.as_ref().is_some_and(|swap| swap.target == target) {
        core.swap = None;
    }
}

/// The release half of [`fail_end`]: every op the swap or the load opened leaves
/// the table and every claimed replica goes back to where it was. A worker error
/// (F5) owes this half alone - its head handling answers the batch, and a head
/// that is resident and current is left alone (it loaded) - so it is the one the
/// guard calls.
///
/// 1. An old of the swap under way whose ending is still running: its engine is
///    still up, so it goes back to the state that carries nothing and the op
///    leaves with it (the Python leaves the model resident on the card it was on,
///    `serve/router.py` L1502-1505).
/// 2. The wakes the claim took go back to the cache books, asleep, with the MiB
///    they held (R3.3).
/// 3. Every replica of the target still carrying a claimed `Load` op: the load
///    never came up, so nothing runs on it and nothing is in flight (design.md
///    §4.1) - the op leaves the table with the state that carried it, and the
///    replica goes back to the state a load that did not start leaves it in.
/// 4. The books of a load that died are over: the VRAM wait (its `StartOp` is
///    held) and the room hold (R4.6 step 4) belong to loads that will never start.
/// 5. F7's cleanup ([`end_placement`]): the placement the load tried ends - the
///    engine and the encoder that started before it (R1.2) - and the model stands
///    on no placement any more.
pub(crate) fn release(core: &mut Core, target: ModelId, now: Instant, effects: &mut Vec<Effect>) {
    unending_olds(core, now);
    core.return_claimed_wakes(target, effects);
    release_load_claims(core, target);
    let replicas = replicas_of(core, target);
    core.vram_wait.retain(|replica, _| !replicas.contains(replica));
    if core.room.as_ref().is_some_and(|hold| replicas.contains(&hold.replica)) {
        core.room = None;
    }
    effects.extend(end_placement(core, target, now));
}

/// Step 1 of [`release`]: an old of the swap under way whose ending is still
/// running goes back to the `Resident` it is - its engine did not end, so the op
/// that ran on it leaves the table with the state that carried it.
fn unending_olds(core: &mut Core, now: Instant) {
    let olds: Vec<ModelId> = core.swap.as_ref().map_or_else(Vec::new, |swap| swap.olds.clone());
    for old in &olds {
        for replica in replicas_of(core, *old) {
            let ending = matches!(
                core.replicas.get(&replica).map(|entry| &entry.state),
                Some(ReplicaState::Unloading { .. })
            );
            if !ending {
                continue;
            }
            let Some(op) = core.replicas.get(&replica).and_then(|entry| replica_op(&entry.state)) else {
                continue;
            };
            // An ending that ran out its bound is the deadline sweep's, not this
            // one's (round 2's item 2): `crate::core::dispatch` takes the op out
            // of the table, puts the replica in the state that names the process
            // that survived and asks for the kill. Putting the engine back to the
            // `Resident` it is here would take the op out from under that sweep
            // and leave a hung engine serving the next request, so the ending is
            // left standing for the `Tick` that owns it.
            if core.ops.get(&op).is_some_and(|record| record.deadline <= now) {
                continue;
            }
            unended(core, op, replica);
        }
    }
}

/// Step 3 of [`release`]: every replica of the target still carrying a claimed
/// `Load` op. The load never came up, so nothing runs on it and nothing is in
/// flight (design.md §4.1): the op leaves the table with the state that carried
/// it, and the replica goes back to the state a load that did not start leaves it
/// in - `Stuck` where the spawn had booked its process (design.md §3.3: a start
/// the actor had to stop where it stands can leave a process running, and the
/// state that names it ends by the kill the actor gives), else Cold.
fn release_load_claims(core: &mut Core, target: ModelId) {
    for replica in replicas_of(core, target) {
        let Some(op) = core.replicas.get(&replica).and_then(|entry| replica_op(&entry.state)) else {
            continue;
        };
        let Some(kind) = core.ops.get(&op).map(|record| record.kind) else {
            continue;
        };
        if kind != OpKind::Load {
            continue;
        }
        core.ops.remove(&op);
        let Some(entry) = core.replicas.get_mut(&replica) else {
            continue;
        };
        let state = entry.state.clone();
        entry.state = match replica_pid(&state) {
            Some(pid) => ReplicaState::Stuck {
                pid,
                generation: replica_generation(&state).unwrap_or_default(),
            },
            None => ReplicaState::Cold,
        };
    }
}

/// A load that failed ends the placement it tried (rule F7's failed-load cleanup,
/// `Router.load`'s exception path through `Service.unload`): the placement goes,
/// the pick goes with it ("it did not load: the next try picks again", R1.9), and
/// the processes the failed start brought up - the engine and the encoder that
/// started before it (R1.2) - are ended.
///
/// A replica whose engine loaded is not among those processes. S1's exception
/// path ends every replica that loaded with `replica.swap_out()`
/// (`serve/router.py` L1515-1519) - a graceful ending, which `schedule` opens as
/// an `Unload` op of its own - and this cleanup kills only what the Python kills:
/// an engine whose start is stopped where it stands, and one that survived its
/// ending.
///
/// It lives with the failure owner because the owner is the one function every
/// failure path calls and this module is the one every caller may reach;
/// [`crate::placements::on_failed_load`] is its face there. An engine that cannot
/// be ended keeps its placement counted: that is the supervision report the Kill
/// has no answer yet (task 12b), not something this cleanup can see.
///
/// A parked or asleep engine is not woken to be ended (R1.7 step 3, F7: a blocked
/// wake touches nothing): the loop skips those replicas, so they keep their pids
/// and their place on the placement, and a model with one of them standing keeps
/// its `active` placement and its pick - the placement of a model with NONE of its
/// copies standing is simply dropped.
///
/// A2-2 (PR #2 review, MEDIUM): the skip is per replica and not a return for the
/// whole model. An early return on "any replica is Parked or Asleep" also skipped
/// the kill, and a POOL replica whose load failed with `EngineStuck` is left
/// `Stuck{pid}` by [`release_load_claims`] above with a live process nobody ever
/// kills: its op left the table with the state that carried it, so the deadline
/// sweep never sees it, and the stop's order - the residents' replicas and the
/// cached copies - does not carry a model whose load failed. Every other
/// non-`Resident` replica is ended and killed as it always was;
/// `fail_pool_kill::a_failed_load_kills_the_replica_that_failed_beside_a_parked_one`
/// is that replica's test.
///
/// The placement ends whatever the bound the start ran under: an op that ran out
/// its deadline is reported by `crate::core::dispatch`'s sweep, and the cleanup
/// that serves it leaves that op in the table for the sweep to take (round 2's
/// item 2, the guard [`unending_olds`] reads) rather than taking it out from
/// under it.
///
/// Tests: `placements::a_failed_load_leaves_no_active_placement` and
/// `placements::an_overran_load_leaves_no_active_placement`.
pub(crate) fn end_placement(core: &mut Core, model: ModelId, now: Instant) -> Vec<Effect> {
    let Some(entry) = core.models.get(&model) else {
        return Vec::new();
    };
    let replicas: Vec<ReplicaId> = entry.replicas.clone();
    let mut effects = Vec::new();
    let mut seen: Vec<u32> = Vec::new();
    // A copy the cache holds asleep is not woken to be ended (R1.7 step 3): it is
    // skipped here, and `held_aside` keeps the placement and the pick for it below.
    let mut held_aside = false;
    for replica in &replicas {
        let Some(one) = core.replicas.get_mut(replica) else {
            continue;
        };
        if matches!(one.state, ReplicaState::Parked { .. } | ReplicaState::Asleep { .. }) {
            held_aside = true;
            continue;
        }
        // The cleanup owns the books of the load that failed: its op leaves the
        // table with the state that carried it, so no later Tick finds an op
        // on a replica that is no longer loading (design.md §4.1). An op that ran
        // out its bound is the exception, and the same one [`unending_olds`] reads
        // (round 2's item 2): `crate::core::dispatch`'s sweep reports it with the
        // op still in the table and then owns it - it takes the op out, names the
        // process that survived and says the line - so the cleanup leaves it
        // standing for the `Tick` that owns it instead of taking it out from
        // under that sweep.
        if let Some(op) = replica_op(&one.state) {
            if core.ops.get(&op).is_none_or(|record| record.deadline > now) {
                core.ops.remove(&op);
            }
        }
        // A replica whose engine loaded is not ended here. S1's exception path
        // ends every replica that loaded with `replica.swap_out()`
        // (`serve/router.py` L1515-1519) - a graceful ending, never a kill - and
        // `schedule::cleanup_opened` is that ending's op. Killing it
        // here would leave the cleanup's own answer, which keeps a replica it
        // could not end `Resident` and `current` (`serve/router.py`
        // L1518-1522), standing on a process the router already ended, and the
        // model's next request would be sent to a dead engine.
        //
        // What is killed is what the Python kills: an engine whose start is
        // stopped where it stands - [`release_load_claims`] above puts one that
        // was still loading in `Stuck`, as `ProcessEngine` kills a start that
        // hung so the turn is not held (`serve/engine/process.py` L409-411) -
        // and one that survived its ending (`ProcessEngine.close`, L2185-2213,
        // whose `EngineStuck` is the `Stuck` the deadline sweep leaves).
        let mut kill_pids: Vec<u32> = Vec::new();
        if !matches!(one.state, ReplicaState::Resident { .. }) {
            kill_pids.extend(replica_pid(&one.state));
            if let Some(tree) = core.pids.get(replica) {
                kill_pids.extend(tree.iter().copied());
            }
        }
        for pid in kill_pids {
            if !seen.contains(&pid) {
                seen.push(pid);
                kill(&mut effects, pid);
            }
        }
        if matches!(one.state, ReplicaState::Loading { .. }) {
            one.state = ReplicaState::Cold;
        }
    }
    // A copy the cache holds asleep keeps the placement it wakes in later and the
    // pick that stands on it (R1.7 step 3: a blocked wake touches nothing), which
    // is what the whole-model early return this replaced left them at.
    if held_aside {
        return effects;
    }
    if let Some(entry) = core.models.get_mut(&model) {
        entry.active = None;
    }
    choice::end_choice(core, model);
    effects
}

/// End a resident whose engines are gone (the fuzz's seed 373): a hold booked or
/// draining over a card the resident stands on ends it at once, because there is
/// no engine to end and no process to kill. It leaves `residents` (and `current`
/// if it was current), its placement ends, and the line it says is the other
/// endings'.
///
/// This is the drain's dead-resident case: an old whose replica is `Cold` (its
/// process was observed gone) or dying (`Exiting`/`Killing`) cannot be ended with
/// an `Unload`, no state an ending opens on, so the drain would land the hold over
/// it and trip `ResidentOnHeldCard` (I4). Ending it here, with no kill and no
/// unload, is the Python's "an engine that is already dead ends at once": the
/// reserve's `wanted` (`serve/router.py` L985-992) is ended by the drain, and a
/// dead old is ended without an ending. A dead resident that is the queue head is
/// restarted elsewhere by the next pass as usual: its placement ended, the next
/// `place` picks again past the held card.
pub(crate) fn end_gone(core: &mut Core, model: ModelId, effects: &mut Vec<Effect>) {
    // It is out of the residents and current, as every other ending's is.
    core.residents.retain(|kept| *kept != model);
    if core.current == Some(model) {
        core.current = core.residents.last().copied();
    }
    // Its placement ends: the model stands on no placement any more, and the next
    // place picks again (elsewhere, past the held card). No kill - its processes
    // are gone or dying - and no unload op, there being no engine to end.
    if let Some(entry) = core.models.get_mut(&model) {
        entry.active = None;
    }
    choice::end_choice(core, model);
    effects.push(Effect::Log {
        line: format!("{} ended: its engine is gone", name_of(core, model)),
    });
}

/// The ending a corpse owes (rule F7's dead-engine step, on the states that name
/// a process and no longer serve): the replica leaves the state that names the
/// pid for `Cold` - the state every opening reads - and the registry's entry for
/// it goes with it, so nothing reads the corpse as an engine any more.
///
/// No kill: the process this is the exit *of* is already gone, and the registry
/// retired its tree before the placement's handler ran (R1.2's dispatch order).
/// No unload either - there is no engine to end, which is what [`end_gone`] says
/// of the drain's dead old. No log line either: the death report the registry
/// already answered is the record of this.
///
/// The model keeps its place in `residents` and `current`, and so does the
/// placement: a dead engine is not an ended model, and F7 keeps the place the
/// engine stood on so `Service.load` restarts on it
/// (`Routing::test_a_resident_whose_engine_died_restarts_for_its_request`,
/// `Placements::test_use_ends_the_previous_placements_encoder_when_its_engine_died`).
/// [`end_gone`] ends its placement and leaves `residents` because a hold has to
/// land over the card - the drain's business and not this ending's.
pub(crate) fn end_corpse(core: &mut Core, replica: ReplicaId) {
    if !core.replicas.contains_key(&replica) {
        return;
    }
    if let Some(entry) = core.replicas.get_mut(&replica) {
        entry.state = ReplicaState::Cold;
    }
    // The "exited, not yet ended" entry [`crate::registry::on_process_exited`]
    // leaves when the engine dies under a running turn goes with it: `Cold` says
    // the engine is gone itself, and an entry left here would read as "no process"
    // on the engine the next load brings up (`schedule::grant::engine_lives`). It
    // is not there for the states this also ends, and removing what is not is no
    // harm.
    core.pids.remove(&replica);
}

/// Whether any turn still runs on `replica` (T11's lease names it).
///
/// [`Core::running_by`] counts the *model*, and a pool's engines are counted per
/// engine by the grant (P2), so neither answers "nothing runs here": the turns
/// themselves carry the replica their lease names, and reading them is the one
/// count that cannot drift from the state it describes. It lives with the owner of
/// ends because the two callers are both deciding whether an ending may run -
/// [`crate::placements::on_process_exited`] on the death report and
/// [`super::is_corpse`] on a leave - and `schedule`'s root reaches this module
/// while `placements` may reach only this much of it
/// (`tools/router-layers.toml`).
pub(crate) fn running_on(core: &Core, replica: ReplicaId) -> bool {
    core.turns
        .values()
        .any(|entry| matches!(&entry.state, TurnState::Running { replica: at, .. } if *at == replica))
}

/// R2.4 step 2's answer when an old a hold's drain is ending could not be ended
/// at all: the hold goes the way a release takes it, `Failed` with the Python's
/// `EngineStuck("{old} could not be ended: {e}")`, the cards are the router's
/// again and the reserve's POST answers 409 with it (`serve/router.py`
/// L1481-1484 - the old loop's `except`, which for a `CardHold` target raises
/// that and otherwise re-raises into `_swap`'s handler at L1497).
///
/// It lives with the failure owner because the drain is not a [`Core::swap`] and
/// its olds are not the swap's: [`crate::park::old`]'s `Err` arm reaches this
/// module and nothing else (`tools/router-layers.toml`: `park::old` carries
/// `core`, `bounds`, `park` and `schedule::fail`), and this module is the one
/// that already reaches `holds` for R2.1's one setter - the same reach
/// [`crate::schedule`]'s `on_op_done` drain block makes for an ending that
/// failed. `true` when a drain was under way over `replica`'s model and was
/// failed; `false` where there is none, which is the caller's "nothing to fail
/// here".
///
/// The old itself is the caller's: it is still up, so it goes back to the
/// `Resident` it is (`serve/router.py` L1502-1505) - [`unended`] for an ending,
/// and `park::old`'s own arm for a park, whose answer this function does not
/// move.
pub(crate) fn fail_drain_old(core: &mut Core, replica: ReplicaId, error: &Outcome, effects: &mut Vec<Effect>) -> bool {
    let Some(model) = core.replicas.get(&replica).map(|entry| entry.model) else {
        return false;
    };
    let Some(id) = drain_ending(core, model) else {
        return false;
    };
    let name = name_of(core, model);
    let reason = Outcome::EngineStuck {
        message: format!("{name} could not be ended: {error}"),
    };
    crate::holds::drain::fail(core, id, &reason, effects);
    true
}

/// The hold whose drain is ending `model` (R2.4 step 2's olds, recomputed the way
/// the pass recomputes them every event), or `None` where no drain is under way
/// over it.
///
/// A hold that is `Booked` has not started its drain and one that is
/// `Resident`/`Failed`/`Released`/`Reaped` is over, so neither is ending anything;
/// [`crate::holds::drain::fail`] reads the same liveness for its own guard. The
/// queue's head is not read here: a drain only ever runs while its preload turn
/// is the head (`crate::schedule`'s `hold_drain`, S4), so a `Draining` hold whose
/// olds name `model` is the drain that opened the ending that just failed.
fn drain_ending(core: &Core, model: ModelId) -> Option<HoldId> {
    core.holds
        .iter()
        .filter(|(_, hold)| hold.state == HoldState::Draining)
        .map(|(id, _)| *id)
        .find(|id| crate::holds::drain::olds(core, *id).contains(&model))
}

/// S1's exception path's graceful ends (P1, `serve/router.py` L1515-1519): every
/// replica of the failed target whose weights did load gets an `Unload` op of its
/// own - bounded by its deadline - and the swap goes [`SwapPhase::Failing`], which
/// is both the record of the error and the bound on the cleanup: the worker makes
/// no decision while one stands (T13's preamble), and the fold in
/// `schedule::cleanup_answered` fails the batch once (F1) and clears the swap when
/// the last of them answers. `true` when at least one ending opened.
///
/// A replica whose engine loaded is not among the processes [`end_placement`]
/// kills: this is the graceful ending S1's exception path opens for it - the
/// Python's `replica.swap_out()`, never a kill - and the release that ran ahead of
/// it already took the failed replica's own claim back to where it was.
///
/// It lives with the failure owner because the owner is the one function every
/// failure path calls and this module is the one every caller may reach: the S1
/// arm of `on_op_done`, the RAM refusal (`swap::refuse_load`), the VRAM give-up
/// (`vram::give_up`) and the worker error ([`worker_error`]) all owe it.
/// `schedule::ending_failed` cannot reach the orphan it answers: its target's
/// replicas there are only the `Loading` loads [`release_load_claims`] releases
/// back to Cold, or the old's `Unloading` ending [`unending_olds`] puts back to a
/// model that is resident.
pub(crate) fn cleanup_opened(
    core: &mut Core,
    model: ModelId,
    error: &Outcome,
    now: Instant,
    effects: &mut Vec<Effect>,
) -> bool {
    let loaded = loaded_beside(core, model);
    let mut any_opened = false;
    for replica in &loaded {
        // The one door (task A5): each ending's op and start go out together, in
        // the replicas' order, exactly as the fold of the two loops below put
        // them.
        if open_unload(core, *replica, now, effects).is_some() {
            any_opened = true;
        }
    }
    if any_opened {
        if let Some(swap) = core.swap.as_mut() {
            if swap.target == model {
                // A swap already `Failing` keeps whether its batch was answered.
                let answered = matches!(swap.phase, SwapPhase::Failing { answered: true, .. });
                swap.phase = SwapPhase::Failing {
                    error: error.clone(),
                    answered,
                    // From a running half, that half; from `Failing`, the half it
                    // failed in, carried over: the shown word never moves.
                    during: swap.phase.half(),
                };
            }
        }
    }
    any_opened
}

// ---------------------------------------------------------------------------
// The one door for every kill and every unload (plan §3, task A5)
// ---------------------------------------------------------------------------

/// The one door for a kill: the core asks the actor to end a process - design.md
/// §4.1: "only the actor kills" - and this is the one place that ask is written.
/// Every site that ends a process pushes through here - the failed load's
/// placement cleanup ([`end_placement`]), the deadline sweep
/// (`crate::core::dispatch`), the placement a model moves off
/// ([`crate::placements::use_placement`]), the stop ([`crate::schedule::on_stop`])
/// and the load path's foreign pid ([`crate::load_path::on_kill_requested`]) - so
/// a kill is one effect from one place, and the gate
/// (`flowtilla-workspace-checks`' `single_owner`) holds it.
pub(crate) fn kill(effects: &mut Vec<Effect>, pid: u32) {
    effects.push(Effect::Kill { pid });
}

/// The one door for an unload's op: the `Unload` op joins the table with its
/// deadline and the replica moves to the state that carries it - [`open_op`]'s
/// gate, so a replica whose state cannot carry an ending opens nothing, `None`
/// comes back and no start goes out, the caller's "nothing to end" - and the
/// `StartOp` goes out with it. The command's unload
/// ([`crate::schedule::on_unload`]), the idle unload (`crate::sleep::check`),
/// the swap's phases ([`crate::schedule::swap::open_ending`], `start_swap`) and
/// this module's graceful ends ([`cleanup_opened`]) all open through here.
///
/// The park's "not parked, ended" needs the ungated [`book_unload`] below: the
/// state a park left behind (`Parking`) is not one an ending opens on, and the
/// ending must run on it anyway.
pub(crate) fn open_unload(
    core: &mut Core,
    replica: ReplicaId,
    now: Instant,
    effects: &mut Vec<Effect>,
) -> Option<OpId> {
    let op = core.next_op();
    open_op(core, replica, op, OpKind::Unload, now);
    if !core.ops.contains_key(&op) {
        return None;
    }
    effects.push(Effect::StartOp {
        op,
        replica,
        kind: OpKind::Unload,
        credit_mib: 0,
    });
    Some(op)
}

/// The one door for the unload the park's "not parked, ended" opens
/// ([`crate::park::old::end_engine`], R3.2): the op joins the table with its
/// deadline and the `StartOp` goes out with it - ungated, because the state a
/// park left behind (`Parking`) is not one [`open_unload`]'s gate carries, and
/// the ending must run on it anyway - and the caller moves the replica to the
/// state that carries the id. The books are [`crate::park::book`]'s, the one
/// booking every ending and every park shares.
pub(crate) fn book_unload(core: &mut Core, replica: ReplicaId, now: Instant, effects: &mut Vec<Effect>) -> OpId {
    crate::park::book(core, replica, OpKind::Unload, now + OP_DEADLINE, effects)
}

/// R2.4 step 2's answer on a hold's drain and F10's finally on a claimed unload:
/// the replica whose ending did not end it goes back to the state that carries
/// nothing - the Python leaves the model resident on the card it was on
/// (`serve/router.py` L1502-1505) - and the op leaves the table with it. The
/// shape is S1's exception path's `still_up` branch: a replica whose ending did
/// not end it is kept counted once, at the end of `residents`.
///
/// It lives with the failure owner because every path that answers an ending that
/// failed (the drain's, F10's, the swap's) is one of the owner's callers.
pub(crate) fn unended(core: &mut Core, op: OpId, replica: ReplicaId) {
    core.ops.remove(&op);
    let Some(state) = core.replicas.get(&replica).map(|entry| entry.state.clone()) else {
        return;
    };
    let placement = carried_placement(&state);
    let pid = replica_pid(&state).or_else(|| core.pids.get(&replica).and_then(|tree| tree.first().copied()));
    crate::schedule::swap::mark_resident(core, replica, placement, replica_generation(&state), pid);
}

/// The replicas of `model`, primary first (P1), or none where the core does not
/// know it - a hold's stand-in is not in `Core::models` (R2.1).
fn replicas_of(core: &Core, model: ModelId) -> Vec<ReplicaId> {
    core.models
        .get(&model)
        .map_or_else(Vec::new, |entry| entry.replicas.clone())
}
