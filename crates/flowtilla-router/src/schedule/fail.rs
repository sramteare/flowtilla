//! The failure half of the worker pass, split out of `schedule` (task M-B2
//! item 5): the swap under way goes to `Failing` when one of its ops fails
//! (S1's exception path), a batch of queued turns is failed with its error
//! (F4's `_fail_batch` - the refusal of a load that cannot start, and of a head
//! with nowhere to load, R1.10), and the transaction a failed load runs (F1) and
//! the guard a worker error runs (F5).

use std::time::Instant;

use crate::bounds::{WORKER_BACKOFF_S, WORKER_ERR_S};
use crate::choice;
use crate::core::state::Core;
use crate::core::types::{
    Effect, HoldId, HoldState, ModelId, Outcome, ReplicaId, Reply, SwapPhase, TurnId, TurnKind, TurnState,
};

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
    swap.phase = SwapPhase::Failing { error: error.clone() };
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
    if core.choice.contains_key(&model) && core.running_by.get(&model).copied().is_none_or(|count| count == 0) {
        choice::end_choice(core, model);
    }
    effects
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
        Outcome::GpuBusy { .. } => Outcome::GpuBusy { message: text },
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
    let failure = load_failure(&name_of(core, head), error);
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
    // A swap left under way would answer busy for ever.
    core.swap = None;
    if let Some(head) = head {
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
