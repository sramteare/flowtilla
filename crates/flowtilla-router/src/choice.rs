//! Card usability and card-choice ranking: the sticky/committed choice
//! (single source, `docs/plan.md` §3, tasks 7a–7b).
//!
//! Nothing here reads hardware: the last [`Snapshot`] is the only input, and the
//! actor's sampler is what keeps a reading for `FREE_CACHE_S`
//! (`flowtilla_hw::hardware::CachedReader`). The choice reads `Core::free` and
//! `Core::outside`, which [`on_snapshot`] fills from that snapshot.
//!
//! The module is one file on purpose. `_cards` reads `_placement_of`, which reads
//! `_pick`, which reads `_cards` (rules R1.5, R1.7, S6): a cycle the module-cycle
//! gate (`tools/check.sh` cycles) and `tools/router-layers.toml` (which has no
//! entry for a `choice::*` submodule) both forbid splitting.

use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::time::Instant;

use flowtilla_hw::hardware::{GpuProcess, Snapshot};

use crate::bounds::{BEST_STEP, NVML_PROCESSES_PER_CARD, VRAM_STEP_MIB};
use crate::core::state::{Core, FreeReading, Model, OutsideReading};
use crate::core::transitions::{hold_is_terminal, replica_pid};
use crate::core::types::{Card, Cards, Effect, Hold, ModelId, PlacementId, ReplicaId, ReplicaState};
use crate::swap_policy::{self, Candidate, ResidentFacts, SwapPolicy};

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
/// A card's free MiB is carried as the reader reports it: `None` where NVML could
/// not read it, which the ranking reads as the most free (R1.3, R1.11). A card
/// this snapshot does not list keeps the reading it had: the sampler reads every
/// card it can, and one it cannot is not in the snapshot at all.
pub fn on_snapshot(core: &mut Core, snapshot: &Snapshot, _now: Instant) -> Vec<Effect> {
    core.snapshot = Some((snapshot.clone(), snapshot.taken_at));
    for reading in &snapshot.cards {
        core.free.insert(
            reading.nvml_index,
            FreeReading {
                at: snapshot.taken_at,
                // The reader's own `None` (an unreadable card) is carried as it
                // is: R1.3 ranks an unreadable card as the most free.
                free_mib: reading.free_mib,
                total_mib: reading.total_mib,
            },
        );
    }
    outside_processes(core, snapshot);
    over_budget_effects(core, snapshot)
}

/// One log line per budgeted model crossing its budget on a card, and one per
/// model dropping back to or under it (docs/card-share-design.md "Over
/// budget"): the used MiB is the snapshot's process rows for that model's
/// engine pids, the budget is the model's own. Only while card-share is on.
fn over_budget_effects(core: &mut Core, snapshot: &Snapshot) -> Vec<Effect> {
    if !core.config.card_share {
        return Vec::new();
    }
    let mut effects = Vec::new();
    let models: Vec<(ModelId, String, u64)> = core
        .models
        .iter()
        .filter_map(|(model, entry)| entry.vram_budget_mib.map(|budget| (*model, entry.name.clone(), budget)))
        .collect();
    for (model, name, budget) in models {
        let pids = model_pids(core, model);
        if pids.is_empty() {
            // Its engine has ended: drop any stale over-budget entry for it
            // silently, so `/v1/cards` stops naming it.
            for card in core.over_budget.keys().copied().collect::<Vec<_>>() {
                let empty = core.over_budget.get_mut(&card).is_some_and(|over| {
                    over.remove(&model);
                    over.is_empty()
                });
                if empty {
                    core.over_budget.remove(&card);
                }
            }
            continue;
        }
        for card in &snapshot.cards {
            let Some(rows) = &card.processes else {
                continue;
            };
            let matching: Vec<&GpuProcess> = rows.iter().filter(|row| pids.contains(&row.pid)).collect();
            if matching.iter().any(|row| row.used_mib.is_none()) {
                // An unpriced row is unknown, never zero: skip this card
                // for this model, state unchanged and no line.
                continue;
            }
            let used: u64 = matching
                .iter()
                .filter_map(|row| row.used_mib)
                .fold(0_u64, u64::saturating_add);
            let was_over = core
                .over_budget
                .get(&card.nvml_index)
                .is_some_and(|over| over.contains(&model));
            if used > budget && !was_over {
                core.over_budget.entry(card.nvml_index).or_default().insert(model);
                effects.push(Effect::Log {
                    line: format!(
                        "[server] card-share: {name} holds {used} MiB on card {}, over its budget {budget} MiB",
                        card.nvml_index
                    ),
                });
            } else if used <= budget && was_over {
                let empty = core.over_budget.get_mut(&card.nvml_index).is_some_and(|over| {
                    over.remove(&model);
                    over.is_empty()
                });
                if empty {
                    core.over_budget.remove(&card.nvml_index);
                }
                effects.push(Effect::Log {
                    line: format!(
                        "[server] card-share: {name} back within its budget on card {} ({used} MiB)",
                        card.nvml_index
                    ),
                });
            }
        }
    }
    effects
}

/// The pids of one model's engines, as [`own_pids`] reads them but for one
/// model: the process trees in `Core::pids` for its replicas, plus the pid
/// each replica's state carries now.
fn model_pids(core: &Core, model: ModelId) -> BTreeSet<u32> {
    let mut pids = BTreeSet::new();
    let Some(entry) = core.models.get(&model) else {
        return pids;
    };
    for replica in &entry.replicas {
        if let Some(tree) = core.pids.get(replica) {
            pids.extend(tree.iter().copied());
        }
        if let Some(replica) = core.replicas.get(replica) {
            pids.extend(replica_pid(&replica.state));
        }
    }
    pids
}

/// The outside-process half of the reading (rule R1.2 `_outside_of`): the processes
/// holding memory on a card that the router did not start, most memory first, kept
/// as the card's reading. A card the snapshot lists is read whether or not it holds
/// anyone, so a card NVML reported empty has a reading of none. A card the snapshot
/// does not list has none at all, which the rules read as nobody holding it (R1.11).
///
/// Two readings of "no row" are the same to the rules (R1.2, R1.11): a card whose
/// process list NVML could not read at all (`processes: None`) is never taken, so
/// its reading holds no row; and a row whose memory NVML listed but could not price
/// (`used_mib: None`) is unknown, never zero, so it is not a row at all.
fn outside_processes(core: &mut Core, snapshot: &Snapshot) {
    let own = own_pids(core);
    for card in &snapshot.cards {
        let mut procs: Vec<(u32, u64)> = card
            .processes
            .as_deref()
            .unwrap_or(&[])
            .iter()
            .take(NVML_PROCESSES_PER_CARD)
            .filter(|row| !own.contains(&row.pid))
            .filter_map(|row| row.used_mib.map(|mib| (row.pid, mib)))
            .collect();
        // Most memory first, and stable between equals as the Python's `sorted`
        // (`sort_by_key` is stable too), because R1.1 judges the first row alone.
        procs.sort_by_key(|row| Reverse(row.1));
        core.outside.insert(
            card.nvml_index,
            OutsideReading {
                at: snapshot.taken_at,
                procs,
            },
        );
    }
}

/// The pids of the engines the router started, wherever they are (rule R1.2
/// `_own_pids`): the memory they hold on a card is the router's, not an outside
/// job's. The pid tree each replica reported at spawn (`Core::pids`) is the whole
/// list - the engine's own pid and its sidecars - and a replica's state adds the
/// pid it carries now, so a sidecar and a sleeping (Parked or Asleep) engine are
/// the router's own too: a dying engine holds its memory until the kernel takes it
/// back, and a parked one is alive while it sleeps. A process neither the tree nor
/// the state names counts as nothing (R1.2).
fn own_pids(core: &Core) -> BTreeSet<u32> {
    let mut pids: BTreeSet<u32> = core.pids.values().flatten().copied().collect();
    pids.extend(core.replicas.values().filter_map(|replica| replica_pid(&replica.state)));
    pids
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

/// Why the router may not use `card`, or `None` (rule R1.1 `_kept_from` with
/// `outside` on): a hold stands for it - a reservation for work outside the router,
/// from the moment it is reserved - or a process the router did not start holds more
/// than `Config::outside_mib` of it (R1.1(b), R1.2).
#[must_use]
pub fn kept_from(core: &Core, card: Card) -> Option<String> {
    kept_from_outside(core, card, true)
}

/// [`kept_from`] with the outside-process half switched on or off (rule R1.1
/// `_kept_from(card, outside)`): off judges a model with no placements, which an
/// outside process must never refuse (R1.10).
fn kept_from_outside(core: &Core, card: Card, outside: bool) -> Option<String> {
    if let Some(hold) = hold_on(core, card) {
        return Some(format!(
            "card {card} ({holder}) reserved for work outside the router",
            holder = hold.holder
        ));
    }
    if outside {
        outside_kept_from(core, card)
    } else {
        None
    }
}

/// The outside-process half of [`kept_from`] (rule R1.1(b)): the card's reading judged
/// by the process holding the most of it, strictly over `Config::outside_mib`, where
/// `outside_mib` of 0 switches the reading off (R1.2). A card with no reading, or with
/// no row the reader could report, is never taken (R1.11).
fn outside_kept_from(core: &Core, card: Card) -> Option<String> {
    if core.config.outside_mib == 0 {
        return None;
    }
    let procs = core
        .outside
        .get(&card)
        .map_or(&[][..], |reading| reading.procs.as_slice());
    let (pid, mib) = procs.first().copied()?;
    if mib > core.config.outside_mib {
        return Some(format!("card {card} held by an outside process (pid {pid}, {mib} MiB)"));
    }
    None
}

/// The hold standing for `card`, or `None` (rule R1.1 `_hold_on`): a reservation
/// is a card holder in any non-terminal state, booked included.
fn hold_on(core: &Core, card: Card) -> Option<&Hold> {
    core.holds
        .values()
        .find(|hold| !hold_is_terminal(&hold.state) && hold.cards.contains(&card))
}

/// Cards for a placed reserve (P6.10 slice 1, beyond parity), or `None` when
/// no candidate set is eligible: for `count == 1` each single card the router
/// knows, for `count >= 2` only the set of all known cards when `count`
/// equals their number. A set is eligible when every card in it is not held
/// (R1.1, as [`kept_from`] reads it), has no op in flight on a replica whose
/// cards touch it, is touched by no swap's olds or target, has every touching
/// resident idle (no running and no queued turn), and is not needed by every
/// placement of a queued non-resident model. Rank: sets with no resident
/// first, then sets with only idle residents; within each, the most free
/// VRAM in the 8 GiB steps [`free_step`] uses, then the lowest card number.
#[must_use]
pub fn pick_for_hold(core: &Core, count: u32) -> Option<BTreeSet<Card>> {
    fn stuck_resident_touches(core: &Core, set: &BTreeSet<Card>) -> bool {
        core.replicas.iter().any(|(replica_id, replica)| {
            core.residents.contains(&replica.model)
                && crate::core::transitions::replica_cannot_end(replica)
                && set.iter().any(|card| replica_touches(core, *replica_id, *card))
        })
    }
    if count == 0 {
        return None;
    }
    let known = known_cards(core);
    if known.is_empty() {
        return None;
    }
    let candidates: Vec<BTreeSet<Card>> = if count == 1 {
        known.iter().map(|card| BTreeSet::from([*card])).collect()
    } else if usize::try_from(count).is_ok_and(|n| n == known.len()) {
        vec![known]
    } else {
        return None;
    };
    let mut eligible: Vec<(BTreeSet<Card>, bool, f64)> = Vec::new();
    for set in candidates {
        if stuck_resident_touches(core, &set) {
            continue;
        }
        if let Some(has_resident) = eligible_has_resident(core, &set) {
            let mut step = BEST_STEP;
            for card in &set {
                step = step.min(free_step(core, *card));
            }
            eligible.push((set, has_resident, step));
        }
    }
    eligible.sort_by(|(a, a_resident, a_step), (b, b_resident, b_step)| {
        a_resident
            .cmp(b_resident)
            .then_with(|| b_step.total_cmp(a_step))
            .then_with(|| a.first().copied().cmp(&b.first().copied()))
    });
    eligible.into_iter().next().map(|(set, _, _)| set)
}

pub(crate) fn known_card_count(core: &Core) -> usize {
    known_cards(core).len()
}

/// Whether `set` is eligible for a placed hold, and whether any resident
/// touches it: `None` when any card blocks it.
fn eligible_has_resident(core: &Core, set: &BTreeSet<Card>) -> Option<bool> {
    let mut has_resident = false;
    for card in set {
        if kept_from(core, *card).is_some() {
            return None;
        }
        if core.ops.values().any(|op| replica_touches(core, op.target, *card)) {
            return None;
        }
        if let Some(swap) = &core.swap {
            if swap
                .olds
                .iter()
                .chain(std::iter::once(&swap.target))
                .any(|model| model_touches(core, *model, *card))
            {
                return None;
            }
        }
        for resident in &core.residents {
            if resident_touches(core, *resident, *card) {
                has_resident = true;
                if core.running_by.get(resident).copied().unwrap_or(0) > 0 || queued_turns(core, *resident) > 0 {
                    return None;
                }
            }
        }
        let mut queued: Vec<ModelId> = Vec::new();
        for turn_id in &core.queue {
            if let Some(model) = core.turns.get(turn_id).map(|turn| turn.model) {
                if !core.residents.contains(&model) && !queued.contains(&model) && core.models.contains_key(&model) {
                    queued.push(model);
                }
            }
        }
        if queued.iter().any(|model| placements_all_need(core, *model, *card)) {
            return None;
        }
    }
    Some(has_resident)
}

/// Every card the router knows: the cards its free and outside readings
/// list, its placements and replicas stand on, and its holds stand for.
fn known_cards(core: &Core) -> BTreeSet<Card> {
    let mut known = BTreeSet::new();
    known.extend(core.free.keys().copied());
    known.extend(core.outside.keys().copied());
    for placement in core.placements.values() {
        if let Some(cards) = &placement.cards {
            known.extend(cards.iter().copied());
        }
    }
    for replica in core.replicas.values() {
        if let Some(cards) = &replica.cards {
            known.extend(cards.iter().copied());
        }
    }
    for hold in core.holds.values() {
        known.extend(hold.cards.iter().copied());
    }
    known
}

/// Whether a replica's cards touch `card`; unknown cards touch everything.
fn replica_touches(core: &Core, replica: ReplicaId, card: Card) -> bool {
    match core.replicas.get(&replica).and_then(|entry| entry.cards.as_ref()) {
        Some(cards) => cards.contains(&card),
        None => core.replicas.contains_key(&replica),
    }
}

/// Whether a resident's standing cards touch `card`; unknown touches all.
fn resident_touches(core: &Core, model: ModelId, card: Card) -> bool {
    match standing_cards(core, model) {
        Some(cards) => cards.contains(&card),
        None => true,
    }
}

/// Whether a model (swap old or target) touches `card`: residents read by
/// their standing cards, others by any placement (or their replicas when
/// they have no placements); unknown touches all.
fn model_touches(core: &Core, model: ModelId, card: Card) -> bool {
    if core.residents.contains(&model) {
        return resident_touches(core, model, card);
    }
    let Some(entry) = core.models.get(&model) else {
        return false;
    };
    if !entry.placements.is_empty() {
        return entry
            .placements
            .iter()
            .any(|placement| match placement_cards(core, *placement) {
                Some(cards) => cards.contains(&card),
                None => true,
            });
    }
    match queued_cards(core, model) {
        Some(cards) => cards.contains(&card),
        None => true,
    }
}

/// Whether every placement of `model` needs `card`; with no placements, its
/// replicas' cards. Unknown cards need it.
fn placements_all_need(core: &Core, model: ModelId, card: Card) -> bool {
    let Some(entry) = core.models.get(&model) else {
        return false;
    };
    if entry.placements.is_empty() {
        return match queued_cards(core, model) {
            Some(cards) => cards.contains(&card),
            None => true,
        };
    }
    entry
        .placements
        .iter()
        .all(|placement| match placement_cards(core, *placement) {
            Some(cards) => cards.contains(&card),
            None => true,
        })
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
            .map(|placement| (free_key(core, *placement, model, &residents, waiting_before), 0.0))
            .collect();
        if !keys.iter().any(|(key, _)| *key < BEST_STEP) {
            continue;
        }
        if let Some(placement) = turned(core, model, group, &keys) {
            return Some((placement, if only { Reason::Only } else { Reason::Free }));
        }
    }
    // R1.5 step 2: the least loaded of every placement of every group.
    // P6.5 `fewest-tokens` (rule R1.5 step 2 only): fill `cached_tokens`
    // and `streak` only when the policy is not the ported one, so the
    // ported path makes no new reads.
    let policy = SwapPolicy::from_config(core.config.swap_fewest_tokens, core.config.swap_fairness);
    let fewest = !matches!(policy, SwapPolicy::Ported);
    let facts: Vec<ResidentFacts> = core
        .residents
        .iter()
        .copied()
        .map(|resident| ResidentFacts {
            model: resident,
            running: core.running_by.get(&resident).copied().unwrap_or(0),
            queued: queued_turns(core, resident),
            conflicts_head: false,
            hold: false,
            cached_tokens: if fewest { core.cached_tokens(resident) } else { 0 },
            streak: if fewest {
                core.victim_streak.get(&resident).copied().unwrap_or(0)
            } else {
                0
            },
        })
        .collect();
    let mut candidates: Vec<Candidate> = Vec::new();
    for (index, group) in groups.iter().enumerate() {
        for placement in &group.placements {
            if held(core, Some(*placement)) {
                continue;
            }
            if is_service(core, model) && !service_placement_ok(core, model, *placement, waiting_before) {
                continue;
            }
            let cards = placement_cards(core, *placement);
            let victims: Vec<ModelId> = core
                .residents
                .iter()
                .copied()
                .filter(|resident| clash(&cards, &cards_of(core, *resident, &[])))
                .collect();
            candidates.push(Candidate {
                placement: *placement,
                group: index,
                step: step_of(core, *placement),
                victims,
            });
        }
    }
    if let Some(pick) = swap_policy::busy_pick(policy, &candidates, &facts) {
        let at = pick.group;
        let keys: Vec<(f64, f64)> = groups[at]
            .placements
            .iter()
            .map(|placement| {
                if pick.tied.contains(placement) {
                    (as_key(load_of(core, *placement)), -step_of(core, *placement))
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
    // first. Unreachable once `schedule` asks [`nowhere`] before it places (rule
    // R1.10), which the worker does in the Python; until it is wired, a model whose
    // every card is kept still ends up here.
    let first = groups.first().filter(|_| !is_service(core, model))?;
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

/// Whether `model` is a service (P6.10 slice 2a): `Config::services` on and its kind embeddings.
pub(crate) fn is_service(core: &Core, model: ModelId) -> bool {
    core.config.services
        && core
            .models
            .get(&model)
            .is_some_and(|entry| entry.kind == flowtilla_config::schema::ModelKind::Embeddings)
}

fn idle_resident(core: &Core, model: ModelId) -> bool {
    core.running_by.get(&model).copied().unwrap_or(0) == 0
        && queued_turns(core, model) == 0
        && crate::core::transitions::may_end_model(core, model)
}

fn service_placement_ok(core: &Core, model: ModelId, placement: PlacementId, waiting_before: &[ModelId]) -> bool {
    clashing_residents(core, model, placement, waiting_before)
        .is_some_and(|residents| residents.iter().all(|resident| idle_resident(core, *resident)))
}

/// P6.10 slice 2a (beyond parity): a service waits instead of evicting a busy model.
#[must_use]
pub fn service_waits(core: &Core, model: ModelId, waiting_before: &[ModelId]) -> bool {
    if !is_service(core, model) || loaded(core, model) || loading(core, model) {
        return false;
    }
    let groups = groups_of(core, model);
    if !groups.is_empty() {
        return !groups.iter().any(|group| {
            group
                .placements
                .iter()
                .any(|placement| service_placement_ok(core, model, *placement, waiting_before))
        });
    }
    let cards = cards_of(core, model, waiting_before);
    if cards.is_none() {
        return true;
    }
    core.residents
        .iter()
        .copied()
        .filter(|resident| *resident != model)
        .any(|resident| {
            let other_cards = cards_of(core, resident, waiting_before);
            clash(&cards, &other_cards)
                && !shares_with(core, model, &cards, resident, &other_cards)
                && !idle_resident(core, resident)
        })
        || waiting_before.iter().copied().any(|other| {
            let other_cards = cards_of(core, other, waiting_before);
            clash(&cards, &other_cards) && !shares_with(core, model, &cards, other, &other_cards)
        })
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
///
/// `PL1a` (R1.8): Python's `_place` goes on to call `svc.use(placement)` - the
/// placement's cards and the ending of the placement it left move with the
/// choice - and this reading stays pure (`tools/router-layers.toml`: the choice
/// never reaches back into `placements`), so the `use` half is composed by the
/// caller that owns the lifecycle: [`crate::placements::place`] hands the moved
/// model to [`crate::placements::use_placement`] on this return, and a model
/// that stands where it stands is moved by nothing. The worker's two call
/// sites - `schedule::co_resident`'s step 5c and `start_swap` - compose the
/// same moved / standing reading.
pub fn place(core: &mut Core, model: ModelId, waiting_before: &[ModelId]) -> Vec<Effect> {
    let Some(entry) = core.models.get(&model) else {
        return Vec::new();
    };
    // A model whose engine is live on its active placement keeps what it has:
    // `serve/router.py::Router._place`'s docstring says so for one whose active
    // placement is live (loaded, loading or parked in it), although its code
    // re-picks in R1.7 step 2 and ends the engine synchronously through
    // `serve/service.py::Service.use` into `swap_out`, which this core cannot
    // do synchronously: moving `active` here would hand `use_placement` a
    // replica whose end is still in flight. The hold on that card ends the
    // resident through the hold's drain (rule R2.4, a graceful unload), after
    // which the model picks again.
    let parked = core
        .replicas
        .values()
        .any(|replica| replica.model == model && matches!(replica.state, ReplicaState::Parked { .. }));
    if entry.active.is_some() && (loaded(core, model) || loading(core, model) || parked) {
        return Vec::new();
    }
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

/// Why `model` has nowhere to load, or `None` (rule R1.10 `_nowhere`): every card it
/// could use is one the router may not use - reserved for work outside it, or held
/// by a process the router did not start - so the request is refused at once instead
/// of waiting for a drain that cannot free it. The refusal is raised as
/// [`Outcome::GpuBusy`], which the handler answers 503 with this message and no
/// `Retry-After`.
///
/// A model with placements is judged one placement at a time, and the one that
/// avoids the kept cards makes it servable; one without has the single set of cards
/// [`cards_of`] reads, and the outside reading never refuses it (R1.10, R1.1(b)) -
/// a hold still does. A model whose cards are unknown is refused on every card a hold
/// names (R1.11). The message names each card and why once, the cards in their order.
///
/// `None` for a model the core does not know, and for a hold's stand-in: a hold's
/// cards are the ones it holds, so nothing turns it away.
///
/// [`Outcome::GpuBusy`]: crate::core::types::Outcome::GpuBusy
#[must_use]
pub fn nowhere(core: &Core, model: ModelId) -> Option<String> {
    let entry = core.models.get(&model)?;
    if core.holds.values().any(|hold| hold.model == model) {
        return None;
    }
    let placements = !entry.placements.is_empty();
    let sets: Vec<Cards> = if placements {
        entry
            .placements
            .iter()
            .map(|placement| placement_cards(core, *placement))
            .collect()
    } else {
        vec![cards_of(core, model, &[])]
    };
    let mut why: BTreeMap<Card, String> = BTreeMap::new();
    for cards in sets {
        let listed = cards.unwrap_or_else(|| {
            core.holds
                .values()
                .flat_map(|hold| hold.cards.iter().copied())
                .collect()
        });
        let mut kept = listed
            .iter()
            .filter_map(|card| kept_from_outside(core, *card, placements).map(|reason| (*card, reason)));
        let Some((card, reason)) = kept.next() else {
            return None; // these cards avoid them: the model is servable
        };
        why.entry(card).or_insert(reason);
        for (card, reason) in kept {
            why.entry(card).or_insert(reason);
        }
    }
    if why.is_empty() {
        return None;
    }
    Some(format!(
        "{} has no card: {}",
        entry.name,
        why.values().map(String::as_str).collect::<Vec<_>>().join("; ")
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
    // A resident's engine stands on its active placement, so its cards are
    // that placement's cards and it never needs a pick. Going through
    // `placement_of` here would re-pick (R1.7 step 2) when a stale entry in
    // `core.choice` meets a held active placement, and that pick reads the
    // other residents through `free_of` / `load_of` back into `cards_of`,
    // recursing until the stack overflows (docs/followups.md, #298
    // follow-up). For every other resident `placement_of` already answers
    // its standing placement (R1.7 steps 1 and 3), so only the step-2 case
    // changes: a resident whose pick went stale is read where its engine
    // really is.
    if core.residents.contains(&model) {
        if let Some(active) = entry.active {
            return placement_cards(core, active);
        }
    }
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

/// Whether the cards of two models clash (rule S6): the one public place the
/// card clash is read off the core, so the swap's olds list (S5: every non-hold
/// resident that conflicts with the head) and the co-resident admission (T4,
/// task 5c) share one reading. Each model is judged by [`cards_of`] with no
/// models ahead of it - a placed model on the cards of the placement it is on or
/// would load on, one with no placements on the union of its replicas' cards,
/// `None` where any is unknown, which [`clash`] takes as conflicting with
/// everything.
#[must_use]
pub fn conflicts(core: &Core, a: ModelId, b: ModelId) -> bool {
    // Config first, before any `cards_of` call (and any pick it may make):
    // with the switch off there is no share check to make at all.
    if !core.config.card_share || !core.config.co_resident {
        return clash(&cards_of(core, a, &[]), &cards_of(core, b, &[]));
    }
    let a_cards = cards_of(core, a, &[]);
    let b_cards = cards_of(core, b, &[]);
    clash(&a_cards, &b_cards) && !matches!(share_check(core, a, &a_cards, b, &b_cards), ShareCheck::Shares)
}

/// Whether two models may share a card (docs/card-share-design.md "The rule"):
/// card-share and co-resident are on, both are models with a VRAM budget and
/// known cards, no third model is resident, queued ahead, holding a live
/// engine or a card hold on any shared card, both budgets plus the reserve
/// fit each shared card's total, and when exactly one is not [`on_card`] the
/// card's live free VRAM covers that model's budget.
#[must_use]
pub fn shares(core: &Core, a: ModelId, b: ModelId) -> bool {
    if !core.config.card_share || !core.config.co_resident {
        return false;
    }
    shares_with(core, a, &cards_of(core, a, &[]), b, &cards_of(core, b, &[]))
}

/// The one reading of the share rule and its reason: [`shares_with`] is its
/// `Shares` case and [`share_refusal_card`] is its `Refused` payload. The
/// config check comes first, before any model or card read, so a switch that
/// is off never picks.
enum ShareCheck {
    /// The rule does not apply: card-share or co-resident is off, `a == b`,
    /// a model is missing or without a budget, the cards are unknown, or
    /// the pair shares no card.
    NotApplicable,
    /// The pair shares.
    Shares,
    /// The pair does not share, on this card, for this reason.
    Refused(Card, String),
}

fn share_check(core: &Core, a: ModelId, a_cards: &Cards, b: ModelId, b_cards: &Cards) -> ShareCheck {
    if a == b || !core.config.card_share || !core.config.co_resident {
        return ShareCheck::NotApplicable;
    }
    let (Some(a_entry), Some(b_entry)) = (core.models.get(&a), core.models.get(&b)) else {
        return ShareCheck::NotApplicable;
    };
    let (Some(budget_a), Some(budget_b)) = (a_entry.vram_budget_mib, b_entry.vram_budget_mib) else {
        return ShareCheck::NotApplicable;
    };
    let (Some(a_cards), Some(b_cards)) = (a_cards, b_cards) else {
        return ShareCheck::NotApplicable;
    };
    let shared: BTreeSet<Card> = a_cards.intersection(b_cards).copied().collect();
    if shared.is_empty() {
        return ShareCheck::NotApplicable;
    }
    for card in &shared {
        if let Some(other) = third_on_card(core, a, b, *card) {
            return ShareCheck::Refused(*card, format!("third model {} on the card", third_name(core, other)));
        }
    }
    for card in &shared {
        let Some(total) = core.free.get(card).and_then(|reading| reading.total_mib) else {
            return ShareCheck::Refused(*card, format!("card {card} total unknown"));
        };
        if budget_a
            .saturating_add(budget_b)
            .saturating_add(core.config.card_share_reserve_mib)
            > total
        {
            return ShareCheck::Refused(
                *card,
                format!(
                    "budgets {budget_a}+{budget_b}+{} MiB > card {total} MiB",
                    core.config.card_share_reserve_mib
                ),
            );
        }
    }
    // Rule 5: only when exactly one of the pair is not on the card, that
    // one's budget must fit the live free VRAM on every shared card.
    let (a_on, b_on) = (on_card(core, a), on_card(core, b));
    if a_on != b_on {
        let budget = if a_on { budget_b } else { budget_a };
        for card in &shared {
            let Some(free) = free_vram(core, *card) else {
                return ShareCheck::Refused(*card, format!("card {card} free unknown"));
            };
            if free < budget {
                return ShareCheck::Refused(*card, format!("free {free} MiB < budget {budget} MiB"));
            }
        }
    }
    ShareCheck::Shares
}

/// The name a third model is refused under: a hold's holder, else the
/// model's name, else its id.
fn third_name(core: &Core, other: ModelId) -> String {
    if let Some(hold) = core.holds.values().find(|hold| hold.model == other) {
        return hold.holder.clone();
    }
    core.models
        .get(&other)
        .map_or_else(|| other.0.to_string(), |entry| entry.name.clone())
}

/// Whether the model is on a card: resident (in any state, `Parked` and
/// `Asleep` included), or any replica of it has an engine in `Loading`,
/// `Resident`, `Waking`, `Parking` or `Sleeping` state. A loading or
/// sleeping engine already holds the card, so rule 5 does not gate the
/// pair on it. A parked or asleep copy that is not resident holds no VRAM
/// the rule can count on, so it does not count as on the card.
fn on_card(core: &Core, model: ModelId) -> bool {
    core.residents.contains(&model)
        || core.replicas.values().any(|replica| {
            replica.model == model
                && matches!(
                    replica.state,
                    ReplicaState::Loading { .. }
                        | ReplicaState::Resident { .. }
                        | ReplicaState::Waking { .. }
                        | ReplicaState::Parking { .. }
                        | ReplicaState::Sleeping { .. }
                )
        })
}

/// [`shares`] over cards already read. `free_of` passes the candidate
/// placement's cards for the model being placed instead of re-reading them
/// through [`cards_of`], which would pick again and loop back into `free_of`.
fn shares_with(core: &Core, a: ModelId, a_cards: &Cards, b: ModelId, b_cards: &Cards) -> bool {
    matches!(share_check(core, a, a_cards, b, b_cards), ShareCheck::Shares)
}

/// The other model (not `a` or `b`) on `card`, or `None`: a resident, a
/// model queued ahead of the pair, a hold reserving the card, or a model
/// with a live engine (`Stuck`, `Unloading`, `Exiting` or `Killing`) on it.
/// Unknown cards block: they may be on the card.
///
/// No pick is ever made here, or by its helpers: a resident is read from
/// its standing cards ([`standing_cards`]: its `active` placement's cards
/// if set, else the union of its replicas' cards, `None` if unknown), a
/// queued model from [`queued_cards`], and a hold from `core.holds`. Calling
/// [`cards_of`], `placement_of`, `pick` or `chosen` for a resident could
/// re-enter `free_of -> shares_with -> third_on_card` and loop.
///
/// Queued means ahead only: a non-hold queued model counts only when its
/// first queued turn comes before the later of the pair's first queued
/// turns (before the one queued one if only one of the pair is queued;
/// no queued model counts if neither is). Holds count on their own cards
/// regardless of queue position: a booked hold already reserves the card.
fn third_on_card(core: &Core, a: ModelId, b: ModelId, card: Card) -> Option<ModelId> {
    for other in &core.residents {
        if *other == a || *other == b {
            continue;
        }
        if let Some(hold) = hold_for(core, *other) {
            if !hold_is_terminal(&hold.state) && hold.cards.contains(&card) {
                return Some(*other);
            }
            continue;
        }
        match standing_cards(core, *other) {
            Some(cards) => {
                if cards.contains(&card) {
                    return Some(*other);
                }
            }
            None => return Some(*other),
        }
    }
    let first_queued = |model: ModelId| {
        core.queue
            .iter()
            .position(|turn| core.turns.get(turn).is_some_and(|turn| turn.model == model))
    };
    let cutoff = match (first_queued(a), first_queued(b)) {
        (Some(first), Some(second)) => Some(first.max(second)),
        (Some(first), None) | (None, Some(first)) => Some(first),
        (None, None) => None,
    };
    let mut seen: Vec<ModelId> = Vec::new();
    for (index, turn_id) in core.queue.iter().enumerate() {
        let Some(turn) = core.turns.get(turn_id) else {
            continue;
        };
        let other = turn.model;
        if other == a || other == b || seen.contains(&other) || core.residents.contains(&other) {
            continue;
        }
        seen.push(other);
        if let Some(hold) = hold_for(core, other) {
            if !hold_is_terminal(&hold.state) && hold.cards.contains(&card) {
                return Some(other);
            }
            continue;
        }
        let Some(cutoff) = cutoff else {
            continue;
        };
        if index >= cutoff {
            continue;
        }
        match queued_cards(core, other) {
            Some(cards) => {
                if cards.contains(&card) {
                    return Some(other);
                }
            }
            None => return Some(other),
        }
    }
    for replica in core.replicas.values() {
        if replica.model == a || replica.model == b {
            continue;
        }
        if !matches!(
            replica.state,
            ReplicaState::Stuck { .. }
                | ReplicaState::Unloading { .. }
                | ReplicaState::Exiting { .. }
                | ReplicaState::Killing { .. }
        ) {
            continue;
        }
        match &replica.cards {
            Some(cards) => {
                if cards.contains(&card) {
                    return Some(replica.model);
                }
            }
            None => return Some(replica.model),
        }
    }
    None
}

/// The hold whose stand-in model is `model`, or `None`.
fn hold_for(core: &Core, model: ModelId) -> Option<&Hold> {
    core.holds.values().find(|hold| hold.model == model)
}

/// A resident's standing cards, read without picking: its `active`
/// placement's cards if set, else the union of its replicas' cards, `None`
/// (blocking) where any part is unknown. Never calls [`cards_of`],
/// `placement_of`, `pick` or `chosen`.
fn standing_cards(core: &Core, model: ModelId) -> Cards {
    let entry = core.models.get(&model)?;
    if let Some(active) = entry.active {
        return placement_cards(core, active);
    }
    if entry.replicas.is_empty() {
        return None;
    }
    let mut cards = BTreeSet::new();
    for replica in &entry.replicas {
        cards.extend(core.replicas.get(replica).and_then(|replica| replica.cards.as_ref())?);
    }
    Some(cards)
}

/// The cards a queued, not-yet-placed model could use, read without picking:
/// a hold stand-in's cards from `core.holds`, else the union of the cards of
/// ALL its placements, or, with no placements, the union of its replicas'
/// cards. `None` where any part is unknown, which [`third_on_card`] reads
/// as blocking.
fn queued_cards(core: &Core, model: ModelId) -> Cards {
    if let Some(hold) = hold_for(core, model) {
        if !hold_is_terminal(&hold.state) {
            return Some(hold.cards.clone());
        }
        return None;
    }
    let entry = core.models.get(&model)?;
    let mut cards = BTreeSet::new();
    if !entry.placements.is_empty() {
        for placement in &entry.placements {
            cards.extend(placement_cards(core, *placement)?);
        }
        return Some(cards);
    }
    if entry.replicas.is_empty() {
        return None;
    }
    for replica in &entry.replicas {
        cards.extend(core.replicas.get(replica).and_then(|replica| replica.cards.as_ref())?);
    }
    Some(cards)
}

/// Why `a` and `b` do not share, for the swap's fallback line
/// (docs/card-share-design.md): the third-model, total or free-VRAM refusal,
/// or `None` when the pair shares, card-share is off, or a budget is missing.
#[must_use]
pub fn share_refusal(core: &Core, a: ModelId, b: ModelId) -> Option<String> {
    share_refusal_card(core, a, b).map(|(_, why)| why)
}

/// [`share_refusal`] with the shared card the refusal is about. The config
/// check comes first, before any [`cards_of`] call.
#[must_use]
pub(crate) fn share_refusal_card(core: &Core, a: ModelId, b: ModelId) -> Option<(Card, String)> {
    if a == b || !core.config.card_share || !core.config.co_resident {
        return None;
    }
    let a_cards = cards_of(core, a, &[]);
    let b_cards = cards_of(core, b, &[]);
    match share_check(core, a, &a_cards, b, &b_cards) {
        ShareCheck::Refused(card, why) => Some((card, why)),
        ShareCheck::NotApplicable | ShareCheck::Shares => None,
    }
}

/// Whether a placement's cards conflict with no resident and with no model of
/// `waiting_before` (rule R1.4 `_free_of`): a model the placement's model
/// shares with does not count as clashing.
fn free_of(core: &Core, placing: ModelId, cards: &Cards, residents: &[ModelId], waiting_before: &[ModelId]) -> bool {
    !residents.iter().any(|resident| {
        let other = cards_of(core, *resident, waiting_before);
        clash(cards, &other) && !shares_with(core, placing, cards, *resident, &other)
    }) && !waiting_before.iter().any(|other| {
        let other_cards = cards_of(core, *other, waiting_before);
        clash(cards, &other_cards) && !shares_with(core, placing, cards, *other, &other_cards)
    })
}

/// The residents (not `model`) whose cards clash with `placement`'s, by the
/// same clash-and-share test [`free_of`] makes; `None` where the placement is
/// held or a model of `waiting_before` clashes with it. An empty list is a
/// placement free now. P6.7 grow-evict, no Python counterpart.
#[must_use]
pub fn clashing_residents(
    core: &Core,
    model: ModelId,
    placement: PlacementId,
    waiting_before: &[ModelId],
) -> Option<Vec<ModelId>> {
    if held(core, Some(placement)) {
        return None;
    }
    let cards = placement_cards(core, placement);
    if waiting_before.iter().any(|other| {
        let other_cards = cards_of(core, *other, waiting_before);
        clash(&cards, &other_cards) && !shares_with(core, model, &cards, *other, &other_cards)
    }) {
        return None;
    }
    Some(
        core.residents
            .iter()
            .copied()
            .filter(|resident| *resident != model)
            .filter(|resident| {
                let other_cards = cards_of(core, *resident, waiting_before);
                clash(&cards, &other_cards) && !shares_with(core, model, &cards, *resident, &other_cards)
            })
            .collect(),
    )
}

/// The candidate's free-VRAM step as a key the smaller of which wins, or the worst
/// there is when it is not one the router may take: its cards are one the router
/// may not use, or they conflict with a resident or a model queued before (rule
/// R1.4 `_free_key`).
fn free_key(
    core: &Core,
    placement: PlacementId,
    placing: ModelId,
    residents: &[ModelId],
    waiting_before: &[ModelId],
) -> f64 {
    let cards = placement_cards(core, placement);
    if held(core, Some(placement)) || !free_of(core, placing, &cards, residents, waiting_before) {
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
