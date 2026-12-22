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
//! The same flag also drives the SHRINK ([`shrink_mark`]): a resident model on a
//! multi-card placement whose cards another model's load (a swap's olds) or a
//! reserve is about to take moves to a smaller free placement of its instead of
//! staying unloaded - the ending the newcomer opens ends it, the [`reload`] step
//! queues its preload and the pick lands it on the smaller placement.
//!
//! With `Config::replace_drain` on (P6.7 extension, no Python counterpart) a
//! busy model - running or queued turns, so the idle grow never fires - is
//! DRAINED instead: [`drain_start`] books it as [`ReplaceKind::Drain`], no new
//! turn is granted to it (T5's [`crate::schedule::coresident::may_grant`]),
//! and once its running turns finish [`drain_check`] turns the entry into a
//! grow and opens the same ending. A drain that loses its preferred placement,
//! its residency, or the clear field cancels and restores admission at once.
//!
//! With `Config::grow_evict_idle` on (P6.7 extension, no Python counterpart), a
//! drain may also free an earlier-group placement by unloading its idle
//! residents one at a time; once the placement is free, the existing grow runs.
//! The switch is off by default.
//!
//! THE CACHE RULE: a re-place ends the engine, so the KV it held in VRAM and
//! RAM (its slots and its conversation cache) goes with it. What survives
//! depends on the engine's disk tier (`conversation-cache-dir` with
//! `conversation-cache-disk-mib`), whose identity names the model file and its
//! settings but no cards. The engine is ended with QUIT first, which writes
//! the conversations it holds to that tier:
//! - single-card and peer runs keep every layer on the main card, so their
//!   saved conversations can be read back by the reloaded engine on its new
//!   placement, as long as the model file and settings match (Basalt v0.10.0
//!   `ConversationStore`; read from the source, not yet checked on a GPU);
//! - split runs keep one image per stage, which the disk tier refuses
//!   (`ConversationStore::put`), and a whole-session image does not fit a
//!   stage's layer range (`conversation_snapshot_validate`). A re-place into,
//!   out of or between split placements therefore loses what the split engine
//!   held; conversations saved by a single-card or peer run wait on disk until
//!   the model is back on such a placement;
//! - without the disk tier nothing is carried, and the first request after
//!   the reload prefills from scratch.

use std::time::{Duration, Instant};

use crate::choice::{self, Reason};
use crate::core::state::{Core, ReplaceKind};
use crate::core::transitions::{hold_is_terminal, may_end_model};
use crate::core::types::{Effect, HoldState, ModelId, PlacementId, ReplicaId, ReplicaState, SwapNote, Turn, TurnKind};

/// Run after every event that decides (before the worker pass).
///
/// With the flag off (`Config::replace_grace` is `None`) this returns no
/// effects at all and writes no field; otherwise it first marks the models a
/// newcomer is about to shrink ([`shrink_mark`]), then folds the re-place under
/// way ([`reload`]), then re-checks a drain under way ([`drain_check`]), looks
/// for a busy model to drain ([`drain_start`]) and then for a model to move
/// ([`grow`]).
pub fn after_event(core: &mut Core, now: Instant) -> Vec<Effect> {
    let mut effects = Vec::new();
    let Some(grace) = core.config.replace_grace else {
        return effects;
    };
    shrink_mark(core, &mut effects);
    if core.config.grow_evict_idle
        && (core.replacing.values().any(|kind| *kind == ReplaceKind::Shrink)
            || core.swap.as_ref().is_some_and(|swap| !swap.olds.is_empty()))
    {
        core.last_shrink_at = Some(now);
    }
    reload(core, now, &mut effects);
    if core.config.grow_evict_idle {
        if let Some((grower, evictee)) = core.grow_evicting {
            if core.unloading != Some(evictee) {
                if core.residents.contains(&evictee)
                    && core
                        .replacing
                        .get(&grower)
                        .is_some_and(|kind| *kind == ReplaceKind::Drain)
                {
                    core.replacing.remove(&grower);
                    core.drain_since.remove(&grower);
                    core.last_shrink_at = Some(now);
                    let grower = name_of(core, grower);
                    let evictee = name_of(core, evictee);
                    let line =
                        format!("[server] {grower}: drain cancelled: the idle unload of {evictee} did not end it");
                    effects.push(Effect::Log { line: line.clone() });
                    push_note(
                        &mut effects,
                        "drain_cancelled",
                        grower.clone(),
                        String::new(),
                        String::new(),
                        &line,
                    );
                } else if !core
                    .replacing
                    .get(&grower)
                    .is_some_and(|kind| *kind == ReplaceKind::Drain)
                {
                    core.last_shrink_at = Some(now);
                }
                core.grow_evicting = None;
            }
        }
    }
    drain_check(core, now, &mut effects);
    if core.config.replace_drain && core.config.co_resident {
        drain_start(core, now, &mut effects);
        // A drain just booked on queued turns only (`running_by == 0`) must
        // not wait for a later event to open its grow ending: re-check it in
        // this same pass, as the drain_check above ran before it existed.
        drain_check(core, now, &mut effects);
    }
    grow(core, now, grace, &mut effects);
    effects
}

/// Run after the worker pass of every deciding event: mark the shrinks the pass's
/// own swap or drain just made (a swap opens inside the pass, after `after_event`).
pub fn after_pass(core: &mut Core) -> Vec<Effect> {
    let mut effects = Vec::new();
    if core.config.replace_grace.is_none() {
        return effects;
    }
    shrink_mark(core, &mut effects);
    effects
}

/// Mark a resident model for a SHRINK: it stands on a multi-card placement whose
/// cards a newcomer is about to take (the swap's olds, or a reserve), and it has
/// another placement with FEWER cards that is free once the newcomer stands. The
/// existing [`reload`] step then queues its preload once its engine is ended, and
/// the pick lands it on the smaller placement.
///
/// Every model that qualifies in this event is marked. The
/// model must not already be in [`Core::replacing`]: a re-place under way is left
/// alone.
fn shrink_mark(core: &mut Core, effects: &mut Vec<Effect>) {
    let models: Vec<ModelId> = core.models.keys().copied().collect();
    for model in models {
        let Some(entry) = core.models.get(&model) else {
            continue;
        };
        if entry.pool || entry.placements.len() < 2 {
            continue;
        }
        let Some(p) = entry.active else {
            continue;
        };
        if !core.residents.contains(&model) {
            continue;
        }
        if core.replacing.contains_key(&model) {
            continue;
        }
        if !displaced(core, model, p) {
            continue;
        }
        // The newcomers the pick must not take a card from: the swap's target
        // (when it is not O), then the non-resident models with a queued turn.
        let mut before: Vec<ModelId> = Vec::new();
        if let Some(swap) = core.swap.as_ref() {
            if swap.target != model && !before.contains(&swap.target) {
                before.push(swap.target);
            }
        }
        for id in waiting(core) {
            if !before.contains(&id) {
                before.push(id);
            }
        }
        // A hold's stand-in model is not one the core holds: it is not in
        // `core.models`, so its cards read as unknown, and unknown clashes with
        // every placement - it would name nothing Free. The hold already holds
        // its cards, which `pick` reads through `held`, so the stand-in is not a
        // waiter whose cards the pick must avoid, and it is left out.
        before.retain(|id| core.models.contains_key(id));
        let Some((q, reason)) = choice::pick(core, model, &before) else {
            continue;
        };
        if !matches!(reason, Reason::Free | Reason::Only) || q == p {
            continue;
        }
        // The smaller placement: q's card count strictly under p's, both known.
        let p_cards = core.placements.get(&p).and_then(|pl| pl.cards.as_ref());
        let q_cards = core.placements.get(&q).and_then(|pl| pl.cards.as_ref());
        let (Some(p_cards), Some(q_cards)) = (p_cards, q_cards) else {
            continue;
        };
        if q_cards.len() >= p_cards.len() {
            continue;
        }
        core.replacing.insert(model, ReplaceKind::Shrink);
        let name = name_of(core, model);
        let placements: Vec<_> = core
            .models
            .get(&model)
            .map_or_else(Vec::new, |entry| entry.placements.clone());
        let count = placements.len();
        let j = placements.iter().position(|id| *id == q).map_or(1, |pos| pos + 1);
        let line = format!("[server] {name}: will reload on placement {j} of {count} once it is ended (shrink)");
        effects.push(Effect::Log { line: line.clone() });
        push_note(
            effects,
            "shrink",
            name.clone(),
            placement_cards(core, q),
            String::new(),
            &line,
        );
    }
}

/// True where a newcomer is about to END `model` and take one of `placement`'s
/// cards: a swap whose olds contain `model` and whose target is not `model`, or a
/// hold that is not terminal and not Resident whose cards meet `placement`'s.
#[must_use]
fn displaced(core: &Core, model: ModelId, placement: PlacementId) -> bool {
    if let Some(swap) = core.swap.as_ref() {
        if swap.olds.contains(&model) && swap.target != model {
            return true;
        }
    }
    let p_cards = core.placements.get(&placement).and_then(|pl| pl.cards.as_ref());
    for hold in core.holds.values() {
        if hold_is_terminal(&hold.state) || matches!(hold.state, HoldState::Resident) {
            continue;
        }
        let meets = match p_cards {
            None => true,
            Some(pc) => hold.cards.iter().any(|card| pc.contains(card)),
        };
        if meets {
            return true;
        }
    }
    false
}

/// Fold the re-place under way: every model in [`Core::replacing`], whose
/// engine is being ended for it.
///
/// - A queued turn of the model wins: that turn loads it, so the entry goes
///   and nothing more is done - except for a Shrink whose ending is still in
///   flight (not yet Cold): the queued turn cannot load the model until the
///   swap's or hold's ending answers, and dropping the entry then would let
///   [`shrink_mark`] mark and log it again on the next event.
/// - Else every replica is Cold, the model is out of [`Core::residents`] and
///   the unload's claim is gone: the ending finished - the entry goes, and a
///   preload turn is queued so the load picks again and lands on the preferred
///   placement, unless every placement is held ([`choice::nowhere`]), in which
///   case the re-place gives up.
/// - Else a Shrink entry: the model cache parked it instead of ending it (a
///   replica `Parked` or `Asleep`), the entry goes; or the model is still
///   resident with every engine Resident and nothing needs its cards any more
///   ([`displaced`] is false), the entry goes.
/// - Else the model is resident with every engine Resident and no claim under
///   way: the ending failed or never opened, so a Grow entry gives up.
/// - Otherwise the ending is in flight: the entry stays.
fn reload(core: &mut Core, now: Instant, effects: &mut Vec<Effect>) {
    let models: Vec<ModelId> = core.replacing.keys().copied().collect();
    for model in models {
        let Some(kind) = core.replacing.get(&model).copied() else {
            continue;
        };
        if kind == ReplaceKind::Drain {
            // The drain has its own steps: its queued turns stay queued until
            // the drain turns into a grow, so the queued-turn rule below does
            // not drop it.
            continue;
        }
        let all_cold = core.models.get(&model).is_some_and(|entry| {
            entry.replicas.iter().all(|replica| {
                core.replicas
                    .get(replica)
                    .is_some_and(|replica_entry| matches!(replica_entry.state, ReplicaState::Cold))
            })
        });
        let shrink_in_flight = kind == ReplaceKind::Shrink && !all_cold;
        if queued(core, model) && !shrink_in_flight {
            // The queued turn will load it; nothing more to do.
            core.replacing.remove(&model);
            continue;
        }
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
            core.turns
                .insert(turn, Turn::queued_bare(model, TurnKind::Preload, now));
            core.queue.push_back(turn);
            effects.push(Effect::Log {
                line: format!("[server] {name}: reloading after re-place"),
            });
            continue;
        }
        if kind == ReplaceKind::Shrink {
            // The model cache parked it instead of ending it: the ending never
            // runs, so the shrink cannot - drop it.
            let parked = core.models.get(&model).is_some_and(|entry| {
                entry.replicas.iter().any(|replica| {
                    core.replicas.get(replica).is_some_and(|replica_entry| {
                        matches!(
                            replica_entry.state,
                            ReplicaState::Parked { .. } | ReplicaState::Asleep { .. }
                        )
                    })
                })
            });
            if parked {
                core.replacing.remove(&model);
                let name = name_of(core, model);
                effects.push(Effect::Log {
                    line: format!("[server] {name}: shrink dropped, the model was parked"),
                });
                continue;
            }
            // Still resident with every engine Resident and nothing needs its
            // cards any more (the newcomer went away): drop it. `displaced` is
            // the same test `shrink_mark` marked it by.
            let standing = core.models.get(&model).and_then(|entry| entry.active);
            if all_resident
                && resident
                && core.unloading != Some(model)
                && standing.is_some_and(|standing| !displaced(core, model, standing))
            {
                core.replacing.remove(&model);
                let name = name_of(core, model);
                effects.push(Effect::Log {
                    line: format!("[server] {name}: shrink dropped, nothing needs its cards now"),
                });
            }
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
        // Start the grow for this one model through the ending both the idle
        // grow and a finished drain share; nothing opened tries the next
        // candidate.
        if begin_grow(core, model, standing, target, now, effects) {
            return;
        }
    }
}

/// The better placement for `model`, or `None`: [`choice::pick`] over the
/// non-resident models waiting must name an EARLIER group's placement as
/// Free or Only, as the grow's check does.
#[must_use]
fn better_pick(core: &Core, model: ModelId, standing: PlacementId) -> Option<PlacementId> {
    let before = waiting(core);
    let (target, reason) = choice::pick(core, model, &before)?;
    if !matches!(reason, Reason::Free | Reason::Only) {
        return None;
    }
    core.placements
        .get(&target)
        .zip(core.placements.get(&standing))
        .is_some_and(|(to, from)| to.group < from.group)
        .then_some(target)
}

enum Evictable {
    Yes,
    After(Instant),
    No,
}

/// The later of the model's last request and its last counted turn's end;
/// `None` when neither is known.
#[must_use]
fn idle_since(core: &Core, model: ModelId) -> Option<Instant> {
    let last_request = core.models.get(&model).and_then(|entry| entry.last_request_at);
    let last_end = core.last_turn_end.get(&model).copied();
    match (last_request, last_end) {
        (Some(request), Some(end)) => Some(request.max(end)),
        (Some(request), None) => Some(request),
        (None, Some(end)) => Some(end),
        (None, None) => None,
    }
}

/// P6.7 grow-evict: may `resident` be unloaded so `grower` can grow? Yes only
/// for a model that is not `grower`, not a pool, resident, not externally
/// asleep, not in `replacing`, every replica `Resident { draining: None, .. }`
/// with its engine up, nothing running or queued, `may_end_model`, and idle (the later of
/// `last_request_at` and `last_turn_end`; neither known is `No`) for at least
/// `grow_evict_idle_for`; idle for less is `After(idle_since + bound)`.
/// The resident this grow-evict is already unloading (`grow_evicting`'s second
/// while `core.unloading` is it) is `Yes`.
fn evictable(core: &Core, grower: ModelId, resident: ModelId, now: Instant) -> Evictable {
    if resident == grower {
        return Evictable::No;
    }
    if core.grow_evicting == Some((grower, resident)) && core.unloading == Some(resident) {
        return Evictable::Yes;
    }
    let Some(entry) = core.models.get(&resident) else {
        return Evictable::No;
    };
    if !entry.grow_evict {
        return Evictable::No;
    }
    if entry.pool
        || !core.residents.contains(&resident)
        || entry.external_sleep
        || core.replacing.contains_key(&resident)
    {
        return Evictable::No;
    }
    if !entry.replicas.iter().all(|replica| {
        core.replicas.get(replica).is_some_and(|replica_entry| {
            matches!(replica_entry.state, ReplicaState::Resident { draining: None, .. }) && engine_up(core, *replica)
        })
    }) {
        return Evictable::No;
    }
    if core.running_by.get(&resident).copied().unwrap_or(0) != 0 || queued(core, resident) {
        return Evictable::No;
    }
    if !may_end_model(core, resident) {
        return Evictable::No;
    }
    let Some(idle_since) = idle_since(core, resident) else {
        return Evictable::No;
    };
    let idle_at = idle_since + core.config.grow_evict_idle_for;
    if now < idle_at {
        Evictable::After(idle_at)
    } else {
        Evictable::Yes
    }
}

/// The better placement for a draining `model` and the idle residents to
/// unload for it: [`better_pick`]'s placement with an empty list when it is
/// free now; else, with `grow_evict_idle` on, outside the cooldown and with no
/// non-resident model waiting, the first placement of an EARLIER group than
/// `standing` (groups ascending, then the model's placement order) whose
/// [`choice::clashing_residents`] (with `waiting_before = &[]`) is non-empty
/// and all [`Evictable::Yes`]. On the eviction path only, the target must
/// have strictly more cards than `standing`; if either card count is unknown,
/// the target is skipped. The `better_pick` early return is unchanged. A
/// placement whose residents are all Yes or After arms the earliest After
/// (with [`arm`]) and is skipped; the cooldown arms its own end. `None` otherwise.
fn evict_pick(
    core: &mut Core,
    model: ModelId,
    standing: PlacementId,
    now: Instant,
) -> Option<(PlacementId, Vec<ModelId>)> {
    if let Some(target) = better_pick(core, model, standing) {
        return Some((target, Vec::new()));
    }
    if !core.config.grow_evict_idle {
        return None;
    }
    if core.models.get(&model).is_some_and(|entry| !entry.grow_evict) {
        return None;
    }
    if let Some(at) = core.last_shrink_at {
        let end = at + core.config.grow_evict_cooldown;
        if now < end {
            arm(core, end, now);
            return None;
        }
    }
    if !waiting(core).is_empty() {
        return None;
    }
    let standing_group = core.placements.get(&standing).map(|placement| placement.group)?;
    let placements: Vec<PlacementId> = core
        .models
        .get(&model)
        .map_or_else(Vec::new, |entry| entry.placements.clone());
    let mut placements: Vec<(usize, PlacementId)> = placements
        .into_iter()
        .filter_map(|placement| core.placements.get(&placement).map(|entry| (entry.group, placement)))
        .collect();
    placements.sort_by_key(|(group, _)| *group);
    for (group, target) in placements {
        if group >= standing_group {
            continue;
        }
        let target_cards = core
            .placements
            .get(&target)
            .and_then(|placement| placement.cards.as_ref())
            .map(std::collections::BTreeSet::len);
        let standing_cards = core
            .placements
            .get(&standing)
            .and_then(|placement| placement.cards.as_ref())
            .map(std::collections::BTreeSet::len);
        let (Some(target_cards), Some(standing_cards)) = (target_cards, standing_cards) else {
            continue;
        };
        if target_cards <= standing_cards {
            continue;
        }
        let Some(residents) = choice::clashing_residents(core, model, target, &[]) else {
            continue;
        };
        if residents.is_empty() {
            continue;
        }
        let mut earliest_after: Option<Instant> = None;
        let mut has_after = false;
        let mut has_no = false;
        for resident in &residents {
            match evictable(core, model, *resident, now) {
                Evictable::Yes => {}
                Evictable::After(at) => {
                    has_after = true;
                    earliest_after = Some(earliest_after.map_or(at, |current| current.min(at)));
                }
                Evictable::No => has_no = true,
            }
        }
        if !has_no && !has_after {
            return Some((target, residents));
        }
        if !has_no {
            if let Some(at) = earliest_after {
                arm(core, at, now);
            }
        }
    }
    None
}

/// The model's name, the 1-based positions of its `from` and `to` placements
/// and its placement count, as the drain and grow log lines read them.
#[must_use]
fn placement_positions(
    core: &Core,
    model: ModelId,
    from: PlacementId,
    to: PlacementId,
) -> (String, usize, usize, usize) {
    let name = name_of(core, model);
    let placements: Vec<_> = core
        .models
        .get(&model)
        .map_or_else(Vec::new, |entry| entry.placements.clone());
    let from = placements.iter().position(|id| *id == from).map_or(1, |pos| pos + 1);
    let to = placements.iter().position(|id| *id == to).map_or(1, |pos| pos + 1);
    (name, from, to, placements.len())
}

/// Start a drain for a busy model: every [`candidate`] condition except
/// nothing running or queued (a running turn also blocks
/// [`may_end_model`], so that check goes with them), plus a better pick.
/// No grace wait. Only one re-place at a time, as for the grow. With grow-evict,
/// at most one drain is booked per event, and candidates are tried in `ModelId`
/// order (`core.models` is a `BTreeMap`), so two busy models that could grow
/// onto the same idle cards never both drain.
fn drain_start(core: &mut Core, now: Instant, effects: &mut Vec<Effect>) {
    // A model whose drain gave up at its wait bound stays out of a new drain
    // while it is busy and resident; once it goes idle or stops being
    // resident it leaves the back-off set (the idle grow then applies).
    let idle_or_gone: Vec<ModelId> = core
        .drain_gave_up
        .iter()
        .copied()
        .filter(|model| {
            !core.residents.contains(model)
                || (core.running_by.get(model).copied().unwrap_or(0) == 0 && !queued(core, *model))
        })
        .collect();
    for model in idle_or_gone {
        core.drain_gave_up.remove(&model);
    }
    if grow_blocked(core) {
        return;
    }
    let models: Vec<ModelId> = core.models.keys().copied().collect();
    for model in models {
        if core.drain_gave_up.contains(&model) {
            continue;
        }
        if !base_candidate(core, model) {
            continue;
        }
        if core.running_by.get(&model).copied().unwrap_or(0) == 0 && !queued(core, model) {
            continue;
        }
        let Some(standing) = core.models.get(&model).and_then(|entry| entry.active) else {
            continue;
        };
        let Some((target, victims)) = evict_pick(core, model, standing, now) else {
            continue;
        };
        core.replacing.insert(model, ReplaceKind::Drain);
        core.drain_since.insert(model, now);
        arm(core, now + core.config.replace_drain_wait, now);
        let (name, from, to, count) = placement_positions(core, model, standing, target);
        let line = format!("[server] {name}: draining to re-place from placement {from} to {to} of {count}");
        let line = if victims.is_empty() {
            line
        } else {
            let names: Vec<String> = victims.iter().map(|victim| name_of(core, *victim)).collect();
            format!("{line} (after evicting idle {})", names.join(", "))
        };
        effects.push(Effect::Log { line });
        return;
    }
}

/// Re-check every drain on every event: cancel it when it no longer stands
/// (not resident, no placement, externally asleep), when a stop, swap,
/// unload, sleep control, hold or another re-place blocks as
/// [`grow_blocked`] does, or when the pick no longer names an earlier-group
/// placement as Free or Only; turn it into a grow and open the grow ending
/// when no turn of the model is running. Otherwise it stays draining: no new
/// turn is granted to it, its queued turns stay queued.
fn drain_check(core: &mut Core, now: Instant, effects: &mut Vec<Effect>) {
    let models: Vec<ModelId> = core
        .replacing
        .iter()
        .filter(|(_, kind)| **kind == ReplaceKind::Drain)
        .map(|(model, _)| *model)
        .collect();
    for model in models {
        let standing = core.models.get(&model).and_then(|entry| entry.active);
        let resident = standing.is_some()
            && core.residents.contains(&model)
            && !core.models.get(&model).is_some_and(|entry| entry.external_sleep);
        if !resident {
            cancel_drain(core, model, "the model is no longer resident", effects);
            continue;
        }
        if drain_blocked(core) {
            cancel_drain(
                core,
                model,
                "a stop, swap, unload, sleep control or hold is under way",
                effects,
            );
            continue;
        }
        let Some(standing) = standing else {
            continue;
        };
        let Some((target, victims)) = evict_pick(core, model, standing, now) else {
            cancel_drain(core, model, "the preferred placement is no longer free", effects);
            continue;
        };
        let running = core.running_by.get(&model).copied().unwrap_or(0);
        if running > 0 {
            if let Some(since) = core.drain_since.get(&model).copied() {
                if now.duration_since(since) >= core.config.replace_drain_wait {
                    cancel_drain_timed_out(core, model, since, now, running, effects);
                    continue;
                }
            }
        }
        if running == 0 && may_end_model(core, model) && core.unloading.is_none() {
            if victims.is_empty() {
                // The drain is over: the grow ending, shared with the idle grow.
                // Nothing opened keeps the drain, to retry once the op is gone.
                if begin_grow(core, model, standing, target, now, effects) {
                    core.drain_since.remove(&model);
                } else {
                    core.replacing.insert(model, ReplaceKind::Drain);
                }
            } else if let Some(first) = victims.first().copied() {
                if !evict_one(core, model, first, standing, target, now, effects) {
                    cancel_drain(core, model, "the idle unload could not be opened", effects);
                    core.last_shrink_at = Some(now);
                }
            }
        }
    }
}

/// Cancel a drain: drop the entry and log it. Admission restores at once
/// through [`crate::schedule::coresident::may_grant`]; nothing else changes.
fn cancel_drain(core: &mut Core, model: ModelId, why: &str, effects: &mut Vec<Effect>) {
    core.replacing.remove(&model);
    core.drain_since.remove(&model);
    let name = name_of(core, model);
    let line = format!("[server] {name}: drain cancelled: {why}");
    effects.push(Effect::Log { line: line.clone() });
    push_note(
        effects,
        "drain_cancelled",
        name.clone(),
        String::new(),
        String::new(),
        &line,
    );
}

/// Cancel a drain at its wait bound: drop the entry, remember the model in
/// the back-off set so the drain does not restart while it stays busy, and
/// log it. Admission restores at once through
/// [`crate::schedule::coresident::may_grant`].
fn cancel_drain_timed_out(
    core: &mut Core,
    model: ModelId,
    since: Instant,
    now: Instant,
    running: u64,
    effects: &mut Vec<Effect>,
) {
    core.drain_gave_up.insert(model);
    let why = format!(
        "{running} turn(s) still running after {} s",
        now.duration_since(since).as_secs()
    );
    cancel_drain(core, model, &why, effects);
}

/// True where a drain may not continue: as [`grow_blocked`], but the drain's
/// own entry in `replacing` does not block it - another re-place does.
#[must_use]
fn drain_blocked(core: &Core) -> bool {
    if core.stopping
        || core.swap.is_some()
        || core
            .unloading
            .is_some_and(|m| core.grow_evicting.map(|(_, e)| e) != Some(m))
        || core.sleep.op.is_some()
        || core.sleep.external_sleep.is_some()
        || core.replacing.len() > 1
    {
        return true;
    }
    core.holds
        .values()
        .any(|hold| !hold_is_terminal(&hold.state) && !matches!(hold.state, HoldState::Resident))
}

/// Open the idle unload for `evictee` so `grower` can grow: claim the unload,
/// end its pick, clear `active` and open one Unload per replica through
/// `open_unload`, as `schedule::unload_resident` does; record `grow_evicting`
/// and log one line. Nothing opened undoes the claim, restores `active` and
/// returns false.
fn evict_one(
    core: &mut Core,
    grower: ModelId,
    evictee: ModelId,
    standing: PlacementId,
    target: PlacementId,
    now: Instant,
    effects: &mut Vec<Effect>,
) -> bool {
    let active = core.models.get(&evictee).and_then(|entry| entry.active);
    core.unloading = Some(evictee);
    choice::end_choice(core, evictee);
    if let Some(entry) = core.models.get_mut(&evictee) {
        entry.active = None;
    }
    let replicas: Vec<ReplicaId> = core
        .models
        .get(&evictee)
        .map_or_else(Vec::new, |entry| entry.replicas.clone());
    let mut any = false;
    for replica in replicas {
        if crate::schedule::fail::open_unload(core, replica, now, effects).is_some() {
            any = true;
        }
    }
    if !any {
        core.unloading = None;
        core.grow_evicting = None;
        if let Some(entry) = core.models.get_mut(&evictee) {
            entry.active = active;
        }
        return false;
    }
    core.grow_evicting = Some((grower, evictee));
    let (grower_name, from, to, count) = placement_positions(core, grower, standing, target);
    let evictee_name = name_of(core, evictee);
    let idle_since = idle_since(core, evictee);
    let secs = idle_since.map_or(0, |since| now.duration_since(since).as_secs());
    let line = format!("[server] {grower_name}: grow-evict: unloading idle {evictee_name} (idle {secs} s) to re-place from placement {from} to {to} of {count}");
    effects.push(Effect::Log { line: line.clone() });
    push_note(
        effects,
        "grow_evict",
        evictee_name.clone(),
        placement_cards(core, target),
        grower_name.clone(),
        &line,
    );
    true
}

/// The grow ending, shared by the idle grow and a finished drain: book the
/// entry as a grow, claim the unload, end the pick, clear `active` and open
/// one Unload per replica through the one door, exactly as
/// `schedule::unload_resident` and the idle unload open one. Returns false
/// when nothing opened, having undone the claim and restored `active`.
fn begin_grow(
    core: &mut Core,
    model: ModelId,
    standing: PlacementId,
    target: PlacementId,
    now: Instant,
    effects: &mut Vec<Effect>,
) -> bool {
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
        core.unloading = None;
        core.replacing.remove(&model);
        if let Some(entry) = core.models.get_mut(&model) {
            entry.active = Some(standing);
        }
        return false;
    }
    let (name, from, to, count) = placement_positions(core, model, standing, target);
    let line = format!("[server] {name}: re-placing from placement {from} to {to} of {count} (grow)");
    effects.push(Effect::Log { line: line.clone() });
    push_note(
        effects,
        "grow",
        name.clone(),
        placement_cards(core, target),
        String::new(),
        &line,
    );
    true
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
    base_candidate(core, model)
        && core.running_by.get(&model).copied().unwrap_or(0) == 0
        && !queued(core, model)
        && may_end_model(core, model)
}

/// The structural part of [`candidate`]: a non-pool model with more than one
/// placement, standing on one, resident, not externally asleep, with every
/// engine Resident (not draining) and up. A drain candidate is this plus
/// being busy, which is exactly what [`candidate`] adds the idle and
/// endable checks to rule out.
#[must_use]
fn base_candidate(core: &Core, model: ModelId) -> bool {
    let Some(entry) = core.models.get(&model) else {
        return false;
    };
    if entry.pool || entry.placements.len() < 2 || entry.active.is_none() {
        return false;
    }
    if !core.residents.contains(&model) || entry.external_sleep {
        return false;
    }
    entry.replicas.iter().all(|replica| {
        core.replicas.get(replica).is_some_and(|replica_entry| {
            matches!(replica_entry.state, ReplicaState::Resident { draining: None, .. }) && engine_up(core, *replica)
        })
    })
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

/// The `", "`-joined cards of `placement`, empty when unknown (W3 notes).
fn placement_cards(core: &Core, placement: PlacementId) -> String {
    core.placements
        .get(&placement)
        .and_then(|one| one.cards.as_ref())
        .map_or_else(String::new, |cards| {
            cards.iter().map(ToString::to_string).collect::<Vec<_>>().join(", ")
        })
}

/// Push the [`SwapNote`] for a `[server]` line just logged (W3): the line
/// without its prefix is the note's message.
fn push_note(
    effects: &mut Vec<Effect>,
    kind: &'static str,
    model: String,
    cards: String,
    for_model: String,
    line: &str,
) {
    effects.push(Effect::SwapNote(SwapNote {
        kind,
        model,
        cards,
        for_model,
        message: line.strip_prefix("[server] ").unwrap_or(line).to_string(),
    }));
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
