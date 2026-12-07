//! Card usability and card-choice ranking: the sticky/committed choice
//! (single source, `docs/plan.md` §3, tasks 7a–7b).
//!
//! Nothing here reads hardware: the last [`Snapshot`] is the only input, and the
//! actor's sampler is what keeps a reading for `FREE_CACHE_S`
//! (`flowtilla_hw::hardware::CachedReader`). The choice reads `Core::free`, which
//! [`on_snapshot`] fills from that snapshot.
//!
//! The module is one file on purpose. `_cards` reads `_placement_of`, which reads
//! `_pick`, which reads `_cards` (rules R1.5, R1.7, S6): a cycle the module-cycle
//! gate (`tools/check.sh` cycles) and `tools/router-layers.toml` (which has no
//! entry for a `choice::*` submodule) both forbid splitting.

use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::fmt;
use std::time::Instant;

use flowtilla_hw::hardware::Snapshot;

use crate::bounds::{BEST_STEP, VRAM_STEP_MIB};
use crate::core::state::{Core, FreeReading, Model};
use crate::core::transitions::hold_is_terminal;
use crate::core::types::{Card, Cards, Effect, Hold, ModelId, PlacementId, ReplicaState};

/// Why the router chose a placement (rule R1.5): what the line it says names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    /// The model has one placement, so there was nothing to choose between.
    Only,
    /// A card was free for it: no resident, no model queued before and no hold.
    Free,
    /// No card was free: the least loaded resident's card, and it is drained.
    LeastLoad,
}

impl fmt::Display for Reason {
    // The three words the Python's line prints (`serve/router.py` L487).
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Only => f.write_str("only"),
            Self::Free => f.write_str("free"),
            Self::LeastLoad => f.write_str("least load"),
        }
    }
}

/// A reading of the machine (rules R1.2, R1.3): the cards' free MiB go into the
/// per-card readings the choice ranks by, and the snapshot itself becomes the one
/// the choice and the RAM guard read.
///
/// The core reads no clock and no hardware: a card's reading is the one this
/// snapshot carries, and a card it does not list has none, which the rules read as
/// the most free (R1.11). Keeping a reading for `FREE_CACHE_S` is the sampler's
/// (`flowtilla_hw::hardware::CachedReader`), so a decision never re-reads.
///
/// Owned by task 7a for the ranking and task 7b for the outside processes
/// (`docs/plan.md` §6).
pub fn on_snapshot(core: &mut Core, snapshot: &Snapshot, _now: Instant) -> Vec<Effect> {
    core.snapshot = Some((snapshot.clone(), snapshot.taken_at));
    for reading in &snapshot.cards {
        core.free.insert(
            reading.nvml_index,
            FreeReading {
                at: snapshot.taken_at,
                free_mib: Some(reading.free_mib),
            },
        );
    }
    outside_processes(core, snapshot);
    Vec::new()
}

/// The outside-process half of the reading (rule R1.2): task 7b owns it
/// (`docs/plan.md` §6). It records nothing until 7b lands, so [`kept_from`]
/// refuses a card only for a hold and [`held`] never sees an outside process.
fn outside_processes(_core: &mut Core, _snapshot: &Snapshot) {
    // 7b: `Core::outside` per card, the router's own pids out, most memory first.
}

/// A card's free MiB from the last reading (rule R1.3): `None` where the machine
/// has not reported it, which the rules read as the most free (R1.11).
#[must_use]
pub fn free_vram(core: &Core, card: Card) -> Option<u64> {
    core.free.get(&card).and_then(|reading| reading.free_mib)
}

/// A placement's free VRAM as 8192 MiB steps (rule R1.3 `_step_of`): the least
/// free of its cards, and a card with no reading counts as the most free, so a
/// card the machine will not report comes last. No cards: the most free.
#[must_use]
pub fn step_of(core: &Core, placement: PlacementId) -> f64 {
    let Some(cards) = placement_cards(core, placement) else {
        return BEST_STEP;
    };
    let mut step = BEST_STEP;
    for card in &cards {
        step = step.min(free_step(core, *card));
    }
    step
}

/// One card's free VRAM in steps, `BEST_STEP` where it cannot be read (R1.3).
fn free_step(core: &Core, card: Card) -> f64 {
    match free_vram(core, card) {
        Some(mib) => as_key(mib / VRAM_STEP_MIB),
        None => BEST_STEP,
    }
}

/// A whole count as the ranking's float (rules R1.3, R1.5): free MiB in steps and
/// turn counts are far below 2^53, so the cast loses nothing.
#[allow(clippy::cast_precision_loss)]
fn as_key(count: u64) -> f64 {
    count as f64
}

/// Whether a placement's cards touch a card the router may not use (rule R1.1
/// `_held`): it places nothing there and drains nothing on it, whatever else is
/// free. A pure read - it never reaps, so it is safe inside a walk of the queue
/// (F2).
#[must_use]
pub fn held(core: &Core, placement: Option<PlacementId>) -> bool {
    let Some(cards) = placement.and_then(|placement| placement_cards(core, placement)) else {
        return false;
    };
    cards.iter().any(|card| kept_from(core, *card).is_some())
}

/// Why the router may not use `card`, or `None` (rule R1.1 `_kept_from`): a hold
/// stands for it - a reservation for work outside the router, from the moment it
/// is reserved.
///
/// 7b adds the outside-process half (R1.1(b), R1.2): a process the router did not
/// start holding more than `Config::outside_mib` of it takes the card.
#[must_use]
pub fn kept_from(core: &Core, card: Card) -> Option<String> {
    if let Some(hold) = hold_on(core, card) {
        return Some(format!(
            "card {card} ({holder}) reserved for work outside the router",
            holder = hold.holder
        ));
    }
    outside_kept_from(core, card)
}

/// The outside-process half of [`kept_from`] (rule R1.1(b)): task 7b's, and `None`
/// until it lands (`docs/plan.md` §6).
fn outside_kept_from(_core: &Core, _card: Card) -> Option<String> {
    // 7b: `Core::outside` for the card against `Config::outside_mib`, strictly.
    None
}

/// The hold standing for `card`, or `None` (rule R1.1 `_hold_on`): a reservation
/// is a card holder in any non-terminal state, booked included.
fn hold_on(core: &Core, card: Card) -> Option<&Hold> {
    core.holds
        .values()
        .find(|hold| !hold_is_terminal(&hold.state) && hold.cards.contains(&card))
}

/// The placement `svc` loads on now, and why (rule R1.5 `_pick`): of the first
/// group with a candidate whose cards conflict with no resident, with no model of
/// `waiting_before` and with no card the router may not use, the one with the most
/// free VRAM and, between equals, the round-robin's turn; and when no group has
/// one, the least loaded of EVERY placement of EVERY group that is not held.
///
/// `svc` itself is never consulted - it is not its own resident. `None` for a
/// model with no placements, which Python raises on and `_placement_of` never
/// reaches.
#[must_use]
pub fn pick(core: &Core, model: ModelId, waiting_before: &[ModelId]) -> Option<(PlacementId, Reason)> {
    let entry = core.models.get(&model)?;
    let groups = groups_of(core, model);
    if groups.is_empty() {
        return None;
    }
    let residents: Vec<ModelId> = core.residents.iter().copied().filter(|other| *other != model).collect();
    let only = entry.placements.len() == 1;
    // R1.5 step 1: the first group with a candidate that is free now.
    for group in &groups {
        let keys: Vec<(f64, f64)> = group
            .placements
            .iter()
            .map(|placement| (free_key(core, *placement, &residents, waiting_before), 0.0))
            .collect();
        if !keys.iter().any(|(key, _)| *key < BEST_STEP) {
            continue;
        }
        if let Some(placement) = turned(core, model, group, &keys) {
            return Some((placement, if only { Reason::Only } else { Reason::Free }));
        }
    }
    // R1.5 step 2: the least loaded of every placement of every group.
    let mut best: Option<(u64, usize, f64)> = None;
    for (index, group) in groups.iter().enumerate() {
        for placement in &group.placements {
            if held(core, Some(*placement)) {
                continue;
            }
            let candidate = (load_of(core, *placement), index, -step_of(core, *placement));
            if best.is_none_or(|now| rank_order(&candidate, &now) == Ordering::Less) {
                best = Some((candidate.0, candidate.1, candidate.2));
            }
        }
    }
    if let Some((load, at, step)) = best {
        let top = (as_key(load), step);
        let keys: Vec<(f64, f64)> = groups[at]
            .placements
            .iter()
            .map(|placement| {
                let key = (as_key(load_of(core, *placement)), -step_of(core, *placement));
                if !held(core, Some(*placement)) && key == top {
                    key
                } else {
                    (f64::INFINITY, 0.0)
                }
            })
            .collect();
        if let Some(placement) = turned(core, model, &groups[at], &keys) {
            return Some((placement, Reason::LeastLoad));
        }
    }
    // R1.5 step 3: every placement held - the first group with one, else the
    // first. Unreachable in practice: `_nowhere` (7b, R1.10) refuses first.
    let first = groups.first()?;
    let group = groups
        .iter()
        .find(|group| group.placements.iter().any(|p| !held(core, Some(*p))))
        .unwrap_or(first);
    let keys: Vec<(f64, f64)> = group
        .placements
        .iter()
        .map(|placement| {
            let load = if held(core, Some(*placement)) {
                BEST_STEP
            } else {
                as_key(load_of(core, *placement))
            };
            (load, -step_of(core, *placement))
        })
        .collect();
    turned(core, model, group, &keys).map(|placement| (placement, Reason::LeastLoad))
}

/// The placement `svc` uses, and why (rule R1.7 `_placement_of`): the one the
/// router chose for it, which binds once the swap for it has started or it is
/// loading and before that yields to a placement that is free now; else the one it
/// has while it is resident; else the one it stands on; else the one [`pick`]
/// chooses. `None` for a model with no placements. A pure read: it never mutates.
///
/// `waiting_before` is rule T6's list, which `schedule` computes (task 5b).
#[must_use]
pub fn placement_of(core: &Core, model: ModelId, waiting_before: &[ModelId]) -> Option<(PlacementId, Option<Reason>)> {
    let entry = core.models.get(&model)?;
    if entry.placements.is_empty() {
        return None;
    }
    let Some(standing) = entry.active else {
        return unplaced(core, model, waiting_before, entry);
    };
    // R1.7 step 1: it is loading on this placement, or the swap is for it, so the
    // placement stands even if its card has since become held (F6).
    if loading(core, model) || swap_for(core, model) {
        return Some((standing, None));
    }
    // R1.7 step 2: the card it was picked on is the router's no more, so it picks
    // again. Pure: the pick itself is ended by the reserve that held the card, or
    // overwritten by `place`.
    if core.choice.contains_key(&model) && held(core, Some(standing)) {
        return chosen(core, model, waiting_before);
    }
    // R1.7 step 3: resident, loading, loaded or asleep, it stands where it is.
    if core.residents.contains(&model) || loading(core, model) || loaded(core, model) || asleep(core, model) {
        return Some((standing, None));
    }
    // R1.7 step 4: a pick binds only once the swap for it has started or the model
    // is loading, so until then the worker may place it again on every pass: a
    // card that was busy at the pick may have gone free, and a free placement beats
    // it (M1). A still-busy one keeps the pick, so the choice does not flap.
    if core.choice.contains_key(&model) {
        if let Some((placement, reason)) = pick(core, model, waiting_before) {
            if matches!(reason, Reason::Free | Reason::Only) {
                return Some((placement, Some(reason)));
            }
        }
        return Some((standing, None));
    }
    unplaced(core, model, waiting_before, entry)
}

/// R1.7 steps 5 and 6, for a model with no placement standing: a resident with
/// nothing placed stands on its first placement, and else the router picks.
fn unplaced(
    core: &Core,
    model: ModelId,
    waiting_before: &[ModelId],
    entry: &Model,
) -> Option<(PlacementId, Option<Reason>)> {
    if core.residents.contains(&model) && !held(core, entry.active) {
        return Some((*entry.placements.first()?, Some(Reason::Only)));
    }
    chosen(core, model, waiting_before)
}

/// [`pick`] in the shape [`placement_of`] answers in: a reason, or none.
fn chosen(core: &Core, model: ModelId, waiting_before: &[ModelId]) -> Option<(PlacementId, Option<Reason>)> {
    pick(core, model, waiting_before).map(|(placement, reason)| (placement, Some(reason)))
}

/// Make `svc` load on the placement the router picked for it, and say so (rule
/// R1.8 `_place`). A model with no placements, one whose active placement is live
/// and one the router has already picked for it keeps what it has: the choice
/// holds until the load ends, so `_cards` cannot disagree with the line said here.
///
/// It sets the choice and the placement the engine stands on and logs the line;
/// ending the placement it leaves is the actor's (there is no effect for it yet,
/// and 8a owns the placement lifecycle).
pub fn place(core: &mut Core, model: ModelId, waiting_before: &[ModelId]) -> Vec<Effect> {
    let Some(entry) = core.models.get(&model) else {
        return Vec::new();
    };
    // A resident that has not loaded has not picked either, so it picks for real
    // here rather than standing on the first placement it was written with.
    let fresh = !entry.placements.is_empty() && entry.active.is_none() && !loaded(core, model);
    let chosen = if fresh {
        chosen(core, model, waiting_before)
    } else {
        placement_of(core, model, waiting_before)
    };
    let Some((placement, reason)) = chosen else {
        return Vec::new();
    };
    // R1.8: the placement the model already stands on is not placed again and
    // nothing is said. `_placement_of` answers `(active, None)` for the placements
    // it stands on (R1.7 steps 1-3), and a re-pick that names the one it is on is
    // the same no-op.
    let Some(reason) = reason else {
        return Vec::new();
    };
    if entry.active == Some(placement) {
        return Vec::new();
    }
    let line = placed_line(core, model, placement, reason);
    core.choice.insert(model, placement);
    if let Some(entry) = core.models.get_mut(&model) {
        entry.active = Some(placement);
    }
    match line {
        Some(line) => vec![Effect::Log { line }],
        None => Vec::new(),
    }
}

/// The line the router says when it places a model (rule R1.8):
/// `[server] {model} on cards {sorted cards} (placement {i} of {n}, {reason})`.
fn placed_line(core: &Core, model: ModelId, placement: PlacementId, reason: Reason) -> Option<String> {
    let entry = core.models.get(&model)?;
    let position = entry.placements.iter().position(|other| *other == placement)? + 1;
    // The Python prints `sorted(_placement_cards(placement) or ())`: a placement
    // whose cards are unknown says `[]`.
    let listed = match core
        .placements
        .get(&placement)
        .and_then(|placement| placement.cards.as_ref())
    {
        Some(cards) => cards.iter().map(Card::to_string).collect::<Vec<_>>().join(", "),
        None => String::new(),
    };
    Some(format!(
        "[server] {} on cards [{listed}] (placement {position} of {}, {reason})",
        entry.name,
        entry.placements.len()
    ))
}

/// Drop the placement the router picked for `model` from `Core::choice` (rule
/// R1.9 `_end_choice`): the model stopped needing it - its load finished or
/// failed, its last queued or running turn left, it was unloaded, or a card of the
/// pick became one the router may not use. The next pick chooses again.
pub fn end_choice(core: &mut Core, model: ModelId) {
    core.choice.remove(&model);
}

/// Move the round-robin past the placement `model` loaded on, so that its next
/// load takes the next one (rule R1.6 `_round_up`). Only once the load has
/// succeeded: `_cards` asks about the cards often, and a pick must not move it.
///
/// `schedule` calls it where the Python's `Router.load` and the worker's success
/// path do (rules R1.6, R1.9); a failed load, a pick or a read never moves it.
pub fn round_up(core: &mut Core, model: ModelId) {
    let Some(entry) = core.models.get(&model) else {
        return;
    };
    let Some(active) = entry.active else {
        return;
    };
    let Some(number) = core.placements.get(&active).map(|placement| placement.group) else {
        return;
    };
    let group: Vec<PlacementId> = entry
        .placements
        .iter()
        .copied()
        .filter(|placement| core.placements.get(placement).is_some_and(|p| p.group == number))
        .collect();
    let Some(index) = group.iter().position(|other| *other == active) else {
        return;
    };
    core.round.insert((model, number), (index + 1) % group.len());
}

/// One group of a model's placements (rule R1.5 `_groups_of`): the ones a shape
/// expanded to stay together, and a model the config wrote out has one per group.
struct Group {
    /// The group's number, which the round-robin pointer is keyed by (R1.6).
    number: usize,
    /// Its placements, in the order the model was written.
    placements: Vec<PlacementId>,
}

/// The model's placements by group, in the order of preference (rule R1.5
/// `_groups_of`).
fn groups_of(core: &Core, model: ModelId) -> Vec<Group> {
    let Some(entry) = core.models.get(&model) else {
        return Vec::new();
    };
    let mut groups: Vec<Group> = Vec::new();
    for placement in &entry.placements {
        let number = core.placements.get(placement).map_or(0, |p| p.group);
        match groups.iter_mut().find(|group| group.number == number) {
            Some(group) => group.placements.push(*placement),
            None => groups.push(Group {
                number,
                placements: vec![*placement],
            }),
        }
    }
    groups
}

/// The cards the model of `model` uses (rule S6 `_cards`): a placed model's is the
/// placement it is on or would load on, and one with no placements is judged on
/// every replica's own cards, `None` where any is unknown - which conflicts with
/// everything (R1.11).
///
/// `waiting_before` is read off the list the pick was made with: a model in it is
/// judged on the models before its own turn, so the reading cannot depend on
/// itself and the walk ends.
fn cards_of(core: &Core, model: ModelId, waiting_before: &[ModelId]) -> Cards {
    let entry = core.models.get(&model)?;
    if !entry.placements.is_empty() {
        let before = before_of(waiting_before, model);
        let (placement, _) = placement_of(core, model, before)?;
        return placement_cards(core, placement);
    }
    if entry.replicas.is_empty() {
        return None;
    }
    let mut cards = BTreeSet::new();
    for replica in &entry.replicas {
        let own = core.replicas.get(replica).and_then(|replica| replica.cards.as_ref())?;
        cards.extend(own.iter().copied());
    }
    Some(cards)
}

/// The models of `waiting_before` queued before `model`'s own turn (rule T6 read
/// off the list), or none when it is not in it.
fn before_of(waiting_before: &[ModelId], model: ModelId) -> &[ModelId] {
    match waiting_before.iter().position(|other| *other == model) {
        Some(position) => &waiting_before[..position],
        None => &[],
    }
}

/// The cards one placement stands on, `None` where they are unknown (rule S6
/// `_placement_cards`).
fn placement_cards(core: &Core, placement: PlacementId) -> Cards {
    core.placements
        .get(&placement)
        .and_then(|placement| placement.cards.clone())
}

/// Whether two sets of cards cannot be held together: they intersect, or either is
/// unknown (rule S6 `_clash`).
fn clash(first: &Cards, second: &Cards) -> bool {
    match (first, second) {
        (None, _) | (_, None) => true,
        (Some(first), Some(second)) => !first.is_disjoint(second),
    }
}

/// Whether a placement's cards conflict with no resident and with no model of
/// `waiting_before` (rule R1.4 `_free_of`).
fn free_of(core: &Core, cards: &Cards, residents: &[ModelId], waiting_before: &[ModelId]) -> bool {
    !residents
        .iter()
        .any(|resident| clash(cards, &cards_of(core, *resident, waiting_before)))
        && !waiting_before
            .iter()
            .any(|other| clash(cards, &cards_of(core, *other, waiting_before)))
}

/// The candidate's free-VRAM step as a key the smaller of which wins, or the worst
/// there is when it is not one the router may take: its cards are one the router
/// may not use, or they conflict with a resident or a model queued before (rule
/// R1.4 `_free_key`).
fn free_key(core: &Core, placement: PlacementId, residents: &[ModelId], waiting_before: &[ModelId]) -> f64 {
    let cards = placement_cards(core, placement);
    if held(core, Some(placement)) || !free_of(core, &cards, residents, waiting_before) {
        return BEST_STEP;
    }
    -step_of(core, placement)
}

/// The turns the residents a placement's cards conflict with hold: the ones
/// running and the ones queued (rule R1.5 `_load_of`).
fn load_of(core: &Core, placement: PlacementId) -> u64 {
    let cards = placement_cards(core, placement);
    core.residents
        .iter()
        .filter(|resident| clash(&cards, &cards_of(core, **resident, &[])))
        .map(|resident| {
            core.running_by
                .get(resident)
                .copied()
                .unwrap_or(0)
                .saturating_add(queued_turns(core, *resident))
        })
        .sum()
}

/// How many queued turns the model has (rule R1.5 `_load_of`'s queued half).
fn queued_turns(core: &Core, model: ModelId) -> u64 {
    core.queue
        .iter()
        .filter(|turn| core.turns.get(turn).is_some_and(|turn| turn.model == model))
        .count()
        .try_into()
        .unwrap_or(0)
}

/// The candidate of `group` whose `keys` entry is the best (a smaller tuple wins),
/// and of the tied ones the round-robin's turn: the pointer's, or the first tied
/// one at or after it (rule R1.6 `_turned`). [`place`] moves the pointer past the
/// candidate the model loads on.
fn turned(core: &Core, model: ModelId, group: &Group, keys: &[(f64, f64)]) -> Option<PlacementId> {
    let at = core
        .round
        .get(&(model, group.number))
        .copied()
        .unwrap_or(0)
        .checked_rem(group.placements.len())?;
    let best = keys.iter().copied().min_by(key_order)?;
    // The Python compares the keys for equality, so the ties are exactly the
    // candidates ranked with the winner (rule R1.6).
    #[allow(clippy::float_cmp)]
    let tied: Vec<usize> = keys
        .iter()
        .enumerate()
        .filter(|(_, key)| **key == best)
        .map(|(index, _)| index)
        .collect();
    let index = tied
        .iter()
        .copied()
        .find(|index| *index >= at)
        .or(tied.first().copied())?;
    group.placements.get(index).copied()
}

/// How two ranking keys order: the Python's tuple comparison, least first (rule
/// R1.5 step 2, R1.6).
fn key_order(a: &(f64, f64), b: &(f64, f64)) -> Ordering {
    a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1))
}

/// How two ranked candidates order: load, then the group's order, then the free
/// VRAM (rule R1.5 step 2).
fn rank_order(a: &(u64, usize, f64), b: &(u64, usize, f64)) -> Ordering {
    a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.total_cmp(&b.2))
}

/// True where one of the model's replicas is loading (rule R1.7 step 1's
/// `svc.loading`).
fn loading(core: &Core, model: ModelId) -> bool {
    core.replicas
        .values()
        .any(|replica| replica.model == model && matches!(replica.state, ReplicaState::Loading { .. }))
}

/// True where one of the model's replicas has its weights loaded (rule R1.8's
/// `svc.loaded()`, `serve/service.py` L266-267).
fn loaded(core: &Core, model: ModelId) -> bool {
    core.replicas
        .values()
        .any(|replica| replica.model == model && matches!(replica.state, ReplicaState::Resident { .. }))
}

/// True where one of the model's replicas is asleep: parked in the cache or idle
/// asleep (rule R1.7 step 3's `svc.engine.asleep`). The sleep transitions of
/// tasks 11a-11c are not read here.
fn asleep(core: &Core, model: ModelId) -> bool {
    core.replicas.values().any(|replica| {
        replica.model == model && matches!(replica.state, ReplicaState::Parked { .. } | ReplicaState::Asleep { .. })
    })
}

/// True where the swap under way is for this model (rule R1.7 step 1's
/// `self.swap["svc"] is svc`).
fn swap_for(core: &Core, model: ModelId) -> bool {
    core.swap.as_ref().is_some_and(|swap| swap.target == model)
}
