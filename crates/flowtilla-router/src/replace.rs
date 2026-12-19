//! Re-place (Phase 6 step 7): move a resident model onto a more preferred
//! placement by ending its engine and loading it again.
//!
//! A model that loaded on a less-preferred placement (because a card of its
//! preferred one was busy) stays there forever. This module gives it a way
//! out: when the model has stood idle for `Config::replace_grace` and a
//! placement of its in an EARLIER group is now free, the router ends the
//! engine exactly as the idle unload does and, once the model is Cold, queues
//! a preload turn; the preload's load picks again and lands on the preferred
//! placement.
//!
//! The behaviour is OFF unless `Config::replace_grace` is set: with `None`,
//! [`after_event`] returns no effects at all and writes no field.
//!
//! It is reload-based: the engine is ended and loaded again; nothing moves in
//! place.
//!
//! THE CACHE RULE: a re-place ends the engine, so every conversation cache the
//! engine held for the model (its slots' KV and its prefix cache) is dropped;
//! nothing is carried to the new placement, and the first request after the
//! reload prefills from scratch.

use std::time::{Duration, Instant};

use crate::bounds::QUEUE_DEADLINE;
use crate::choice::{self, Reason};
use crate::core::state::{Core, ReplaceKind};
use crate::core::transitions::{hold_is_terminal, may_end_model};
use crate::core::types::{Effect, HoldState, ModelId, ReplicaId, ReplicaState, Turn, TurnKind, TurnState};

/// Run after every event that decides (before the worker pass).
///
/// With the flag off (`Config::replace_grace` is `None`) this returns no
/// effects at all and writes no field; otherwise it first folds the re-place
/// under way ([`reload`]) and then looks for a model to move ([`grow`]).
pub fn after_event(core: &mut Core, now: Instant) -> Vec<Effect> {
    let mut effects = Vec::new();
    let Some(grace) = core.config.replace_grace else {
        return effects;
    };
    reload(core, now, &mut effects);
    grow(core, now, grace, &mut effects);
    effects
}

/// Fold the re-place under way: every model in [`Core::replacing`], whose
/// engine is being ended for it.
///
/// - A queued turn of the model wins: that turn loads it, so the entry goes
///   and nothing more is done.
/// - Else every replica is Cold, the model is out of [`Core::residents`] and
///   the unload's claim is gone: the ending finished - the entry goes, and a
///   preload turn is queued so the load picks again and lands on the preferred
///   placement, unless every placement is held ([`choice::nowhere`]), in which
///   case the re-place gives up.
/// - Else the model is resident with every engine Resident and no claim under
///   way: the ending failed or never opened, so a Grow entry gives up.
/// - Otherwise the ending is in flight: the entry stays.
fn reload(core: &mut Core, now: Instant, effects: &mut Vec<Effect>) {
    let models: Vec<ModelId> = core.replacing.keys().copied().collect();
    for model in models {
        let Some(kind) = core.replacing.get(&model).copied() else {
            continue;
        };
        if queued(core, model) {
            // The queued turn will load it; nothing more to do.
            core.replacing.remove(&model);
            continue;
        }
        let all_cold = core.models.get(&model).is_some_and(|entry| {
            entry.replicas.iter().all(|replica| {
                core.replicas
                    .get(replica)
                    .is_some_and(|replica_entry| matches!(replica_entry.state, ReplicaState::Cold))
            })
        });
        let all_resident = core.models.get(&model).is_some_and(|entry| {
            entry.replicas.iter().all(|replica| {
                core.replicas
                    .get(replica)
                    .is_some_and(|replica_entry| matches!(replica_entry.state, ReplicaState::Resident { .. }))
            })
        });
        let resident = core.residents.contains(&model);
        if all_cold && !resident && core.unloading != Some(model) {
            core.replacing.remove(&model);
            let name = name_of(core, model);
            if choice::nowhere(core, model).is_some() {
                effects.push(Effect::Log {
                    line: format!("[server] {name}: re-place gave up, every placement is held"),
                });
                continue;
            }
            // The preload turn, exactly as `schedule::on_preload` inserts one:
            // a Preload turn that holds nothing and asks for no generation.
            let turn = core.next_turn();
            core.turns.insert(
                turn,
                Turn {
                    model,
                    kind: TurnKind::Preload,
                    holds: false,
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
            core.queue.push_back(turn);
            effects.push(Effect::Log {
                line: format!("[server] {name}: reloading after re-place"),
            });
            continue;
        }
        if all_resident && resident && core.unloading != Some(model) && kind == ReplaceKind::Grow {
            // The ending failed or never opened: give up.
            core.replacing.remove(&model);
            let name = name_of(core, model);
            effects.push(Effect::Log {
                line: format!("[server] {name}: re-place dropped, the engine was not ended"),
            });
        }
        // Otherwise (the ending is in flight) the entry stays.
    }
}

/// Look for a resident model to re-place onto a more preferred placement.
///
/// One model is moved at a time, and nothing is considered while a stop, a
/// swap, an unload, a sleep control, a re-place under way or a hold that is
/// booked or draining stands in the way (a reserve booking or draining: let it
/// go first). For each candidate - a non-pool model with more than one
/// placement, standing on one, resident with every engine Resident and its
/// process up, nothing running or queued on it, not externally asleep and
/// endable - [`choice::pick`] must name an earlier group's placement as Free
/// or Only, and the model must have stood idle for `grace` (from its last
/// request or its last counted turn's end, whichever is later; the first time
/// this check sees it as a candidate when neither is known). The first model
/// that qualifies has its ending opened through the one door for an unload
/// ([`crate::schedule::fail::open_unload`]), as the idle unload opens it;
/// nothing opened undoes the claim and tries the next candidate.
fn grow(core: &mut Core, now: Instant, grace: Duration, effects: &mut Vec<Effect>) {
    if grow_blocked(core) {
        return;
    }
    let models: Vec<ModelId> = core.models.keys().copied().collect();
    for model in models {
        if !candidate(core, model) {
            continue;
        }
        let Some(standing) = core.models.get(&model).and_then(|entry| entry.active) else {
            continue;
        };
        // The better placement: the pick must name one of an EARLIER group,
        // free now (Free) or the model's only choice (Only).
        let before = waiting(core);
        let Some((target, reason)) = choice::pick(core, model, &before) else {
            continue;
        };
        if !matches!(reason, Reason::Free | Reason::Only) {
            continue;
        }
        let better = core
            .placements
            .get(&target)
            .zip(core.placements.get(&standing))
            .is_some_and(|(to, from)| to.group < from.group);
        if !better {
            continue;
        }
        // The idle clock: the later of the last request and the last counted
        // turn's end; when neither is known, the first time this check saw the
        // model as a candidate (stored, so the grace runs from then).
        let last_request = core.models.get(&model).and_then(|entry| entry.last_request_at);
        let last_end = core.last_turn_end.get(&model).copied();
        let idle_since = match (last_request, last_end) {
            (Some(request), Some(end)) => Some(request.max(end)),
            (Some(request), None) => Some(request),
            (None, Some(end)) => Some(end),
            (None, None) => {
                core.last_turn_end.entry(model).or_insert(now);
                Some(now)
            }
        };
        let Some(idle_since) = idle_since else {
            continue;
        };
        if now < idle_since + grace {
            arm(core, idle_since + grace, now);
            continue;
        }
        // Start the grow for this one model: the claim, the ended pick, the
        // `active` cleared and one Unload per replica through the one door -
        // exactly as `schedule::unload_resident` and the idle unload open one.
        core.replacing.insert(model, ReplaceKind::Grow);
        core.unloading = Some(model);
        choice::end_choice(core, model);
        if let Some(entry) = core.models.get_mut(&model) {
            entry.active = None;
        }
        let replicas: Vec<ReplicaId> = core
            .models
            .get(&model)
            .map_or_else(Vec::new, |entry| entry.replicas.clone());
        let mut any = false;
        for replica in replicas {
            if crate::schedule::fail::open_unload(core, replica, now, effects).is_some() {
                any = true;
            }
        }
        if !any {
            // Nothing opened: undo the claim and try the next candidate.
            core.unloading = None;
            core.replacing.remove(&model);
            if let Some(entry) = core.models.get_mut(&model) {
                entry.active = Some(standing);
            }
            continue;
        }
        let name = name_of(core, model);
        let placements: Vec<_> = core
            .models
            .get(&model)
            .map_or_else(Vec::new, |entry| entry.placements.clone());
        let from = placements
            .iter()
            .position(|id| *id == standing)
            .map_or(1, |pos| pos + 1);
        let to = placements.iter().position(|id| *id == target).map_or(1, |pos| pos + 1);
        let count = placements.len();
        effects.push(Effect::Log {
            line: format!("[server] {name}: re-placing from placement {from} to {to} of {count} (grow)"),
        });
        return;
    }
}

/// True where nothing may look for a grow: a stop, a swap, an unload, a sleep
/// control, a re-place under way (one at a time), or a hold that is booked or
/// draining (let it go first).
#[must_use]
fn grow_blocked(core: &Core) -> bool {
    if core.stopping
        || core.swap.is_some()
        || core.unloading.is_some()
        || core.sleep.op.is_some()
        || core.sleep.external_sleep.is_some()
        || !core.replacing.is_empty()
    {
        return true;
    }
    core.holds
        .values()
        .any(|hold| !hold_is_terminal(&hold.state) && !matches!(hold.state, HoldState::Resident))
}

/// True where the model may re-place: a non-pool model with more than one
/// placement, standing on one, resident with every engine Resident and its
/// process up, nothing running or queued on it, not externally asleep and
/// endable.
#[must_use]
fn candidate(core: &Core, model: ModelId) -> bool {
    let Some(entry) = core.models.get(&model) else {
        return false;
    };
    if entry.pool || entry.placements.len() < 2 || entry.active.is_none() {
        return false;
    }
    if !core.residents.contains(&model) || entry.external_sleep {
        return false;
    }
    if core.running_by.get(&model).copied().unwrap_or(0) > 0 {
        return false;
    }
    if queued(core, model) {
        return false;
    }
    if !entry.replicas.iter().all(|replica| {
        core.replicas.get(replica).is_some_and(|replica_entry| {
            matches!(replica_entry.state, ReplicaState::Resident { draining: None, .. }) && engine_up(core, *replica)
        })
    }) {
        return false;
    }
    may_end_model(core, model)
}

/// True where the replica's engine is up: the reading [`crate::schedule::grant::engine_lives`]
/// makes - no tree in [`Core::pids`] is an engine the books never saw spawn and
/// counts as up, an EMPTY tree is a corpse that exited under a running turn, and
/// a corpse is not re-placed (its end is `schedule::fail::end_corpse`'s).
#[must_use]
fn engine_up(core: &Core, replica: ReplicaId) -> bool {
    core.pids.get(&replica).is_none_or(|tree| !tree.is_empty())
}

/// True where the model has a turn in the queue.
#[must_use]
fn queued(core: &Core, model: ModelId) -> bool {
    core.queue
        .iter()
        .any(|id| core.turns.get(id).is_some_and(|turn| turn.model == model))
}

/// The non-resident models that have a queued turn, each once, in queue order
/// (rule T6's list, every one of them: the re-place's pick must not take a card
/// a waiter needs).
#[must_use]
fn waiting(core: &Core) -> Vec<ModelId> {
    let mut out: Vec<ModelId> = Vec::new();
    for id in &core.queue {
        let Some(turn) = core.turns.get(id) else {
            continue;
        };
        if !core.residents.contains(&turn.model) && !out.contains(&turn.model) {
            out.push(turn.model);
        }
    }
    out
}

/// The model's name for a log line, the id's figure where the books do not know
/// it.
#[must_use]
fn name_of(core: &Core, model: ModelId) -> String {
    core.models
        .get(&model)
        .map_or_else(|| model.0.to_string(), |entry| entry.name.clone())
}

/// Arm the core's next deadline at `at` or earlier (M9: a deadline that has
/// already passed will never come, so a passed one is replaced). A private copy
/// of `sleep::check`'s, which the layers keep apart.
fn arm(core: &mut Core, at: Instant, now: Instant) {
    core.next_deadline = Some(match core.next_deadline {
        Some(current) if current > now => current.min(at),
        _ => at,
    });
}
