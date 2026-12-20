//! The grant half of the worker pass, split out of `schedule` (task M-B2 item
//! 5): the turn a `Join` takes (T1), the refusal at join (T2 steps 1-2), the
//! admission that decides a turn goes now or waits (T3, and T4 with
//! `co-resident` on, which [`super::coresident`] reads), and the grant itself -
//! a turn runs on its model's first resident engine and the running totals take
//! it (T7), a whole batch of a current model's queued turns going at once (T8),
//! and with `co-resident` on the batch of the residents' turns a pass serves
//! (T9).
//!
//! The swap the queue head opens when its model is not current (S2) and the
//! failure of a batch (F4) are [`super::swap`] and [`super::fail`]; the worker
//! pass that decides between them stays in `schedule`.

use std::time::Instant;

use crate::core::state::Core;
use crate::core::transitions::replica_generation;
use crate::core::types::{
    Effect, Generation, Join, ModelId, Outcome, ReplicaId, ReplicaState, Reply, SessionKey, Turn, TurnId, TurnKind,
    TurnState,
};
use crate::schedule::coresident;
use crate::schedule::pool;

/// The turn a `Join` takes (T1): its model, what it is for and whether it
/// counts, in the state the rule puts it.
pub(crate) fn turn_of(join: &Join, state: TurnState) -> Turn {
    Turn {
        model: join.model,
        kind: TurnKind::Request,
        holds: join.holds,
        own_generation: join.own_generation,
        state,
        error: None,
        session: join.session,
        prefix: join.prefix.clone(),
        live: None,
    }
}

/// A turn refused at join (T2 steps 1 and 2): it is recorded failed with its
/// error and the handler is told why, and no engine starts for it.
pub(crate) fn refused(core: &mut Core, join: &Join, error: Outcome) -> Vec<Effect> {
    let mut turn = turn_of(join, TurnState::Failed);
    turn.error = Some(error.clone());
    core.turns.insert(join.turn, turn);
    vec![Effect::Reply(Reply::Failed { turn: join.turn, error })]
}

/// Whether a new turn for `model` goes now instead of waiting (T3, T4).
///
/// Rule T3 (co-resident off): granted at once iff its model is current, no swap
/// is under way, nothing is being unloaded and the queue is empty - any queued
/// turn of any model makes every arrival queue behind it. Rule T4 (co-resident
/// on) is [`super::coresident::admit_co`]'s: the model's own older turns go
/// first, and then [`super::coresident::may_grant`] decides against the models
/// queued before it.
pub(crate) fn vram_gated(core: &Core, model: ModelId) -> bool {
    core.vram_queued.contains_key(&model) || core.vram_applying.contains_key(&model)
}

pub(crate) fn admit(core: &Core, model: ModelId) -> bool {
    // A queued or still-applying VRAM resize holds the model's new turns
    // until the engine has answered.
    if vram_gated(core, model) {
        return false;
    }
    if core.config.co_resident {
        return coresident::admit_co(core, model);
    }
    core.current == Some(model) && core.swap.is_none() && core.unloading.is_none() && core.queue.is_empty()
}

/// What granting a turn left (T7): the turn runs on its replica and the counters
/// move either way, and the difference is what the handler is answered.
///
/// F8: a preload's whole answer is the `Reply::Preloaded` its command took, so a
/// batch that serves a preload turn answers nothing for it - a second
/// `Reply::Granted` is one no handler is waiting for, and the actor drops it (the
/// preload's turn is no longer its command's). `None` from [`grant`] is a
/// different thing again: no resident engine, so the turn stays queued.
pub(crate) enum Grant {
    /// A request's grant (T7, T10): `Reply::Granted` names the replica it runs on.
    Requested(Effect),
    /// A preload's grant (F8): the turn runs, holds nothing, and is answered
    /// nothing more. Morning question 11 (b): the turn ENDS at its grant - the
    /// batch that takes this variant hands the turn to the leave (T11) in
    /// `schedule`'s worker pass, so no preload stands `Running` on its engine
    /// once the pass step that granted it is over. Python: `Router.preload`
    /// (`serve/router.py` L882-889 @ basalt 0db0a4faa) makes a
    /// `Turn(svc, holds=False)` that blocks nothing once granted; a `Running`
    /// Rust one would instead hold the unload gate (option (a)'s
    /// `may_end_model` busy check) on the server's eager start-up load
    /// (`serve/server.py` L824-834 @ basalt 0db0a4faa) forever, and
    /// `/v1/unload` would answer `model_busy` for good.
    Preloaded,
    /// A load's grant (F9) over an engine that is loading: the turn runs, holds
    /// nothing, and carries no answer of its own - the load's own end answers
    /// the command (`super`'s load-turn hooks) and the turn leaves with it.
    Load,
}

/// Grant one turn (rule T7): it runs on its model's first resident engine, at
/// the generation that engine is at, and the running totals take it when it
/// holds.
///
/// Rule T7, `docs/design-rules-scheduling.md` §1. Rule P2's pool replica choice
/// (`crate::schedule::pool`) runs first for a generation turn of a pool, and a
/// non-generation one keeps the primary (T7). The grant also
/// stamps the model's `last_request_at` (rule F10 reads it for the idle bound)
/// and clears a refused idle sleep's `sleep_refused_at` (F10: the next request
/// re-bases the idle bound, so a refusal stands no further), and counts a
/// generation request in `in_flight` (P2 step 5; the invariant checks the
/// counter against the granted turns, M9, and the leave takes it back). `None`
/// where the model has no resident engine, which is a model that has not
/// loaded (T12).
pub(crate) fn grant(core: &mut Core, turn: TurnId, now: Instant) -> Option<Grant> {
    let (model, holds, own_generation, session, prefix, preload, load) = {
        let entry = core.turns.get(&turn)?;
        (
            entry.model,
            entry.holds,
            entry.own_generation,
            entry.session,
            entry.prefix.clone(),
            matches!(entry.kind, TurnKind::Preload),
            matches!(entry.kind, TurnKind::Load),
        )
    };
    // A queued or still-applying VRAM resize holds generation (request)
    // turns of the model: `grant` returning None keeps the turn queued
    // until the engine has answered.
    if !preload && !load && vram_gated(core, model) {
        return None;
    }
    let (replica, generation) = grantable_replica(core, model, own_generation, session, &prefix)?;
    if let Some(entry) = core.turns.get_mut(&turn) {
        entry.state = TurnState::Running { replica, generation };
    }
    let held = u64::from(holds);
    core.running += held;
    *core.running_by.entry(model).or_default() += held;
    if own_generation {
        // P2 step 4: the session's replica, or the prefix, is remembered on the
        // replica this turn went to - before step 5's counter moves, as the
        // Python orders them (`serve/router.py` L1256-1267).
        if pool::is_pool(core, model) {
            pool::remember(core, model, session, &prefix, replica);
        }
        *core.in_flight.entry(replica).or_default() += 1;
    }
    if let Some(entry) = core.models.get_mut(&model) {
        entry.last_request_at = Some(now);
        entry.sleep_refused_at = None;
    }
    if preload {
        // F8: "once granted it holds nothing", and the turn's own answer went out
        // with its command. Morning question 11 (b): the turn also ENDS here -
        // the caller (the worker pass) leaves it through T11 as soon as the
        // grant's own bookkeeping is done; this module has no edge back to the
        // `schedule` root where the leave lives (`tools/router-layers.toml`).
        return Some(Grant::Preloaded);
    }
    if load {
        // F9: the load's grant. The place ran with the command
        // (`crate::placements::on_load`) and the weights load is the worker's
        // from there, so what stands at the grant is the answer: a load still
        // running on the model answers nothing here - the load's own end does,
        // and the turn leaves with it - and a model that needed no load (its
        // engine was up) answers now with the turn it took, and the turn leaves
        // with the answer: the handler sends no `Leave` for it, so the core
        // leaves it here, in T11's own books.
        if load_running(core, model) {
            return Some(Grant::Load);
        }
        core.queue.retain(|kept| *kept != turn);
        if let Some(entry) = core.turns.get_mut(&turn) {
            entry.state = TurnState::Left;
        }
        return Some(Grant::Requested(Effect::Reply(Reply::Turn { turn })));
    }
    Some(Grant::Requested(Effect::Reply(Reply::Granted { turn, replica })))
}

/// True where a load is running on `model` (F9): one of its engines is loading.
/// A grant over a running load carries no answer of its own - the load's end
/// does (`super`'s load-turn hooks).
fn load_running(core: &Core, model: ModelId) -> bool {
    core.models.get(&model).is_some_and(|entry| {
        entry.replicas.iter().any(|replica| {
            matches!(
                core.replicas.get(replica).map(|one| &one.state),
                Some(ReplicaState::Loading { .. })
            )
        })
    })
}

/// Whether `replica`'s engine has a process (rule R1.2): the tree the registry
/// keeps in `Core::pids` while the process is alive - parked and asleep engines
/// included - and the empty mark `crate::placements::on_process_exited` puts back
/// when the `Event::ProcessExited` that names it retires the tree. An empty tree
/// is an engine with nothing running under it, whatever state the books call it;
/// a replica with no tree at all was never started by this core, and there is
/// nothing there to read. The Python asks the engine on every request
/// (`serve/service.py` L266-267, L446: `engine.alive()` before it serves and
/// restarts when it is not); this is the Core's answer to the same question, read
/// off the one book that says what is alive rather than off a state a death
/// report could not move.
///
/// It lives here and not in the `schedule` root because the root already reaches
/// this module (`admit`, `grant_batch`) and the layer table gives
/// `schedule::grant` no edge back to it - a cycle the module-cycle check refuses.
/// `schedule`'s own readers of it are `restartable_head` and the leave path's
/// corpse test, and they reach it through this import.
pub(crate) fn engine_lives(core: &Core, replica: ReplicaId) -> bool {
    core.pids.get(&replica).is_none_or(|tree| !tree.is_empty())
}

/// The engine a grant goes to (T7, P1): the model's first one that is resident,
/// with the generation it is at, so the grant never names a stale one. A
/// generation turn of a pool goes where P2 says instead (rule P2), and every
/// other turn - a preload, a hold's drain, a request with no generation of its
/// own - keeps the primary, as T7 requires.
///
/// "Resident" means an engine with a process: a replica whose tree has left
/// `Core::pids` is a corpse the books still call `Resident` because a turn was
/// running when it died (the review's A-H2), and granting to it answers every
/// later request `EngineDied` for ever instead of letting the pass restart the
/// model (`serve/service.py` L266-267, L446). `engine_lives` is the reading; the
/// corpse itself is moved by `super::fail::end_corpse` when its last turn leaves.
fn grantable_replica(
    core: &Core,
    model: ModelId,
    own_generation: bool,
    session: Option<SessionKey>,
    prefix: &str,
) -> Option<(ReplicaId, Generation)> {
    let entry = core.models.get(&model)?;
    if own_generation && pool::is_pool(core, model) {
        if let Some(replica) = pool::pick(core, model, session, prefix) {
            let state = &core.replicas.get(&replica)?.state;
            if matches!(state, ReplicaState::Resident { .. }) && engine_lives(core, replica) {
                if let Some(generation) = replica_generation(state) {
                    return Some((replica, generation));
                }
            }
        }
    }
    entry.replicas.iter().find_map(|replica| {
        let state = &core.replicas.get(replica)?.state;
        if !matches!(state, ReplicaState::Resident { .. }) || !engine_lives(core, *replica) {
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
///
/// A granted `Preload` turn is collected into `preloaded` rather than left
/// standing: morning question 11 (b) ends it at its grant, and the leave (T11)
/// lives in the `schedule` root, which this module may not reach back into
/// (`tools/router-layers.toml`) - so the pass that called this ends each one
/// there right after the batch, through `on_leave`.
pub(crate) fn grant_batch(
    core: &mut Core,
    model: ModelId,
    now: Instant,
    effects: &mut Vec<Effect>,
    preloaded: &mut Vec<TurnId>,
) -> usize {
    let queued: Vec<TurnId> = core
        .queue
        .iter()
        .copied()
        .filter(|turn| core.turns.get(turn).is_some_and(|entry| entry.model == model))
        .collect();
    let mut granted = 0;
    for turn in queued {
        let Some(left) = grant(core, turn, now) else {
            break;
        };
        core.queue.retain(|kept| *kept != turn);
        // F8: a preload turn runs and is answered nothing more; its own answer went
        // out with its command - and (morning question 11 (b)) it is handed to the
        // pass's leave, as a turn that holds nothing and answers nothing has no
        // reason to stand `Running` on its engine.
        match left {
            Grant::Requested(effect) => effects.push(effect),
            Grant::Preloaded => preloaded.push(turn),
            Grant::Load => {}
        }
        granted += 1;
    }
    granted
}

/// Every queued turn of a resident that [`super::coresident::may_grant`] lets
/// through goes, in queue order (T9): a turn of a model that is not loaded waits
/// behind the models queued before it, and a resident's turn waits behind a model
/// queued before it whose cards it shares.
///
/// Rule T9, `docs/design-rules-scheduling.md` §1. Used with `co-resident` on at
/// the top of every worker pass (T13 step 2) and after a successful load (T13
/// step 9, which the pass runs once the swap's record is gone), so the turns that
/// made a model load and the residents' own turns both go on that wake.
///
/// A granted `Preload` turn is collected into `preloaded` for the pass to end
/// through the leave, exactly as in [`grant_batch`] (morning question 11 (b)).
///
/// Tests: `CoResident::test_a_turn_held_behind_a_waiting_model_is_not_granted_by_a_load_beside`,
/// `CoResident::test_a_held_turn_goes_once_the_model_blocking_it_leaves_the_queue`,
/// `CoResident::test_a_new_turn_does_not_pass_the_one_already_queued_for_its_model`.
pub(crate) fn admit_residents(core: &mut Core, now: Instant, effects: &mut Vec<Effect>, preloaded: &mut Vec<TurnId>) {
    // A copy of the queue: a grant takes its turn out of it while the walk goes
    // on, and the walk is over models queued before it, not over the queue itself.
    let queued: Vec<TurnId> = core.queue.iter().copied().collect();
    let mut waiting: Vec<ModelId> = Vec::new();
    for turn in queued {
        let Some(model) = core.turns.get(&turn).map(|entry| entry.model) else {
            continue;
        };
        if !core.residents.contains(&model) {
            if !waiting.contains(&model) {
                waiting.push(model);
            }
            continue;
        }
        if !coresident::may_grant(core, model, &waiting) {
            continue;
        }
        // A turn whose model has no resident engine stays queued and is passed
        // over, as in `grant_batch`: the pass ends in a wait instead of spinning.
        let Some(left) = grant(core, turn, now) else {
            continue;
        };
        core.queue.retain(|kept| *kept != turn);
        // F8: a preload turn runs and is answered nothing more - and (morning
        // question 11 (b)) goes to the pass's leave, as in `grant_batch`.
        match left {
            Grant::Requested(effect) => effects.push(effect),
            Grant::Preloaded => preloaded.push(turn),
            Grant::Load => {}
        }
    }
}
