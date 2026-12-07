//! Read-only views: the `/slots` snapshot of residents, pools and holds
//! (`docs/plan.md` §6, task 13) and the `GET /v1/cards` view (R2.9).
//!
//! The core answers an [`Event::Views`](crate::core::types::Event::Views) with a
//! [`Reply`](crate::core::types::Reply): the plain data the read shows, never the
//! HTTP status, headers or engine rows. `/slots` gives `(resident, replica,
//! cards, mode)` per loaded replica; the per-slot engine rows are fetched from
//! each replica outside the core, by the actor/HTTP task (R5.4). The `shown()`
//! 503 + Retry-After while the server is starting is the start-up registry's
//! (task 12c/6b), not a read's.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use flowtilla_config::placements::GpuMode;

use crate::core::state::Core;
use crate::core::types::{Card, CardRow, Cards, Effect, ModelId, ReplicaId, Reply, SlotTarget, Views};

/// A read-only view (rules R2.9, R5): the rows the core can answer with, in one
/// [`Effect::Reply`]. A read changes nothing, so no scheduling pass follows it
/// (`docs/design-rules-cards-ram.md` §5, `core/dispatch.rs`).
///
/// Owned by task 13 (`docs/plan.md` §6).
pub fn on_views(core: &mut Core, views: Views, _now: Instant) -> Vec<Effect> {
    let reply = match views {
        Views::Slots => Reply::Slots(slot_targets(core)),
        Views::Cards => Reply::Cards(card_rows(core)),
        // The `/metrics` model statuses the page reads are deferred to task 6b
        // with the rest of the page surface (`docs/plan.md` §6): the load
        // percent is the engine's own (task 12d) and the statuses are computed
        // with it, so the core answers a bare `Metrics` for now.
        Views::Metrics => Reply::Metrics,
    };
    vec![Effect::Reply(reply)]
}

/// The `/slots` snapshot: with the option on, for each resident in order,
/// skipping holds and residents with no loaded replica, one [`SlotTarget`] per
/// loaded replica, each tagged `(resident, replica, cards, gpu_mode)` (rules
/// R5.3, R5.4); with the option off, the shown model's loaded replicas only
/// (rule R5.2).
///
/// Python: `_slots` / `_slot_rows` (`serve/handler.py` L879-928); the co-resident
/// `?model=` branch is the same list narrowed by name, so the core answers the
/// whole loaded snapshot and the HTTP layer does the `?model=` filter, the 404
/// for a name nothing answers to, and the 503 `shown()` (R5.1, task 12c/6b).
/// A resident hold (a stand-in with no engine) has no loaded replica, so it
/// lists no rows (rule R5.3).
fn slot_targets(core: &Core) -> Vec<SlotTarget> {
    let residents: Vec<ModelId> = if core.config.co_resident {
        core.residents.clone()
    } else {
        // R5.2: with the option off the route shows `shown()`'s rows as they
        // were - the shown model's, never another resident's.
        shown(core).into_iter().collect()
    };
    let mut rows = Vec::new();
    for resident in &residents {
        // A resident hold has no `Model` and no engine: skip it (R5.3).
        let Some(entry) = core.models.get(resident) else {
            continue;
        };
        // A resident with no loaded replica lists nothing (R5.3); one with a
        // loaded replica lists every loaded replica it has (R5.4).
        if !entry.replicas.iter().any(|replica| is_resident(core, *replica)) {
            continue;
        }
        // "pool" when the model has several replicas (a pool); else each
        // replica reports the gpu-mode of the placement it stands on (R5.4).
        let pooled = entry.pool && entry.replicas.len() > 1;
        for replica in &entry.replicas {
            if let Some(row) = slot_row(core, *resident, *replica, pooled) {
                rows.push(row);
            }
        }
    }
    rows
}

/// The model the read-only routes show (rule R5.2 `shown()`): the swap's
/// target, else the externally held model, else the current one - a hold
/// serves no request, and with none of those standing the routes show the
/// first model, as `Router.shown` does (`serve/router.py` L534-540).
fn shown(core: &Core) -> Option<ModelId> {
    let target = core
        .swap
        .as_ref()
        .map(|swap| swap.target)
        .or(core.sleep.external_sleep)
        .or(core.current);
    if let Some(model) = target.filter(|model| core.models.contains_key(model)) {
        return Some(model);
    }
    core.models.keys().next().copied()
}

/// The [`SlotTarget`] of one loaded replica, or `None` where the replica is not
/// loaded (rule R5.3). Its `cards` are the replica's own cards plus its
/// encoder's, `None` where unknown, shown as `null` (rule R5.4); its `gpu_mode`
/// is `"pool"` for a several-replica model, else the gpu-mode of the placement
/// the replica stands on, else `None` (the HTTP layer's `"single"`, rule R5.4).
fn slot_row(core: &Core, resident: ModelId, replica: ReplicaId, pooled: bool) -> Option<SlotTarget> {
    let entry = core.replicas.get(&replica)?;
    let crate::core::types::ReplicaState::Resident { placement, .. } = entry.state else {
        return None;
    };
    let gpu_mode = if pooled {
        Some(GpuMode::Pool)
    } else {
        placement.and_then(|at| core.placements.get(&at).and_then(|p| p.gpu_mode))
    };
    Some(SlotTarget {
        resident,
        replica,
        cards: entry.cards.clone(),
        gpu_mode,
    })
}

/// Whether `replica`'s engine is loaded and serving (rule R5.3 `loaded()`): a
/// `Resident` engine; a parked, asleep or in-flight one is not loaded.
fn is_resident(core: &Core, replica: ReplicaId) -> bool {
    matches!(
        core.replicas.get(&replica).map(|entry| &entry.state),
        Some(crate::core::types::ReplicaState::Resident { .. })
    )
}

/// The `GET /v1/cards` view (rule R2.9): one [`CardRow`] per card of the last
/// machine reading, each resident's cards and each held card alike, sorted.
///
/// Python: `Router.card_state` (`serve/router.py` L956-973). A holder that has
/// exited lets its cards go by the `HolderExited`/`PidLiveness` events
/// (`serve/router.py` L975-989) - reaping is event-driven at Core level, not a
/// read, so this only reads the books the events leave (R2.7). `reserved_by` is
/// the holder of the live hold standing for the card (`Core::holds` never holds
/// a terminal one); `residents` are the non-hold residents whose cards include
/// it, and a resident with unknown cards stands on no card (R2.9, `shown()`
/// never returns a hold); `last_error` is the card's last hold failure.
fn card_rows(core: &Core) -> Vec<CardRow> {
    // The cards each non-hold resident stands on, and the holder each live
    // hold reserves for, as `card_state` builds them (R2.9).
    let mut residents_by: BTreeMap<Card, Vec<String>> = BTreeMap::new();
    for resident in &core.residents {
        // A hold is a card's holder, not its resident: it lists no name here
        // (`shown()` never returns a hold, R2.9).
        let Some(entry) = core.models.get(resident) else {
            continue;
        };
        for card in resident_cards(core, *resident).unwrap_or_default() {
            residents_by.entry(card).or_default().push(entry.name.clone());
        }
    }
    let mut held_by: BTreeMap<Card, String> = BTreeMap::new();
    for hold in core.holds.values() {
        for card in &hold.cards {
            held_by.insert(*card, hold.holder.clone());
        }
    }

    // Every card of the server (the last reading's), the residents' and the
    // held ones, sorted (R2.9). The card count is the reading's; with none,
    // only the residents' and held cards are named.
    let mut cards: BTreeSet<Card> = residents_by.keys().copied().collect();
    cards.extend(held_by.keys().copied());
    if let Some((snapshot, _)) = &core.snapshot {
        cards.extend(snapshot.cards.iter().map(|reading| reading.nvml_index));
    }

    cards
        .into_iter()
        .map(|card| CardRow {
            card,
            free_mib: core
                .snapshot
                .as_ref()
                .and_then(|(snapshot, _)| snapshot.cards.iter().find(|reading| reading.nvml_index == card))
                .and_then(|reading| reading.free_mib),
            reserved_by: held_by.get(&card).cloned(),
            residents: residents_by.get(&card).cloned().unwrap_or_default(),
            last_error: core.card_errors.get(&card).cloned(),
        })
        .collect()
}

/// The cards the model of `model` stands on (rule S6 `_cards`): a placed
/// model's is the placement it stands on, and one with no placements is judged
/// on every replica's own cards - `None` where any is unknown, so it stands on
/// no card at all in the view (R2.9 "unknown-card residents listed nowhere").
/// A resident's active placement stands (R1.7 step 3: its load ended the pick,
/// R1.9, so there is no pending choice a view would re-read instead).
///
/// Python: `Router._cards` (`serve/router.py` L356-366).
fn resident_cards(core: &Core, model: ModelId) -> Cards {
    let entry = core.models.get(&model)?;
    if !entry.placements.is_empty() {
        return entry
            .active
            .and_then(|standing| core.placements.get(&standing))
            .and_then(|placement| placement.cards.clone());
    }
    let mut cards = BTreeSet::new();
    for replica in &entry.replicas {
        let own = core.replicas.get(replica).and_then(|replica| replica.cards.as_ref())?;
        cards.extend(own.iter().copied());
    }
    Some(cards)
}
