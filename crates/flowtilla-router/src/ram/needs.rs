//! What a load remembers about its RAM: the need per replica (R4.1), the
//! measurement it is told (R4.3), the ledger slots and their file text (R4.4,
//! through the pure [`crate::ram_store`]) and the estimate that is only logged
//! (R4.5) - task 10a's half of [`crate::ram`], with the machine reading that
//! carries the estimate line.

use std::collections::BTreeMap;
use std::time::Instant;

use flowtilla_hw::hardware::Snapshot;

use crate::core::state::Core;
use crate::core::types::{Cards, Effect, LoadKind, ModelId, Need, PlacementId, RamNeedKey, ReplicaId, ReplicaState};
use crate::ram_store;

/// The placement `replica` loads, loaded or wakes on, as far as its state says
/// (the "placement it loads on" of rule R4.1; F7 keeps it in every state that
/// has one).
fn state_placement(state: &ReplicaState) -> Option<PlacementId> {
    match state {
        ReplicaState::Cold
        | ReplicaState::Unloading { .. }
        | ReplicaState::Exiting { .. }
        | ReplicaState::Killing { .. }
        | ReplicaState::Stuck { .. } => None,
        ReplicaState::Loading { placement, .. }
        | ReplicaState::Resident { placement, .. }
        | ReplicaState::Parked { placement, .. }
        | ReplicaState::Asleep { placement, .. }
        | ReplicaState::Waking { placement, .. }
        | ReplicaState::Parking { placement, .. }
        | ReplicaState::Sleeping { placement, .. } => *placement,
    }
}

/// The need this run measured for `replica`, on the placement it loads or
/// loaded on (rule R4.1's `_need_of`: a placed model reads the active
/// placement's entry of its dict, an unplaced one its single number; `None`
/// where nothing was measured). The need a previous start saved is read
/// through [`saved_need`] with the load's key; `_make_room` of task 10b picks
/// one of the two, in-memory first (R4.4).
///
/// Owned by task 10a (`docs/plan.md` §6).
#[must_use]
pub fn measured_need(core: &Core, replica: ReplicaId) -> Option<u64> {
    let entry = core.replicas.get(&replica)?;
    let placements = core
        .models
        .get(&entry.model)
        .is_some_and(|model| !model.placements.is_empty());
    let placement = state_placement(&entry.state).or_else(|| core.models.get(&entry.model).and_then(|m| m.active));
    match &entry.ram_need {
        Need::Unmeasured => None,
        // Python keeps a placed model's needs in a dict; a lone number can
        // only answer the key-less read Python's `active = None` does.
        Need::Scalar(need) => {
            if placements && placement.is_some() {
                None
            } else {
                Some(*need)
            }
        }
        Need::PerPlacement(needs) => placement.and_then(|p| needs.get(&p)).copied(),
    }
}

/// The need a previous start saved for this key, from the ledger's slots
/// (rule R4.4's `_saved_need`). The core cannot key a load itself — the pack's
/// realpath and the engine's launch words are the actor's to read (12a) — so
/// the key comes in as built by [`ram_store::ledger_key`].
///
/// Owned by task 10a (`docs/plan.md` §6).
#[must_use]
pub fn saved_need(core: &Core, key: &RamNeedKey) -> Option<u64> {
    core.ram_needs.ledger.get(key).copied()
}

/// The cards `replica` loads on (R4.4's `_load_cards`): the active placement's when
/// the model has placements, its own otherwise, and `None` where they are unknown.
///
/// Owned by task 10a (`docs/plan.md` §6); the room check's ledger keys read it
/// (rule R4.6 step 2).
#[must_use]
pub fn load_cards(core: &Core, replica: ReplicaId) -> Cards {
    let entry = core.replicas.get(&replica)?;
    match core.models.get(&entry.model) {
        Some(model) if !model.placements.is_empty() => match model.active {
            Some(placement) => core.placements.get(&placement).and_then(|p| p.cards.clone()),
            None => None,
        },
        _ => entry.cards.clone(),
    }
}

/// The RAM `replica`'s first weights load will add, before anything is
/// measured: the pack file's size minus the TOTAL VRAM of the cards it loads
/// on, floored at 0; `None` where a size, a card or the card's reading is
/// unreadable (rule R4.5's `_estimate_need`: a lower bound, a logged figure,
/// never a refusal — the free VRAM of a just-swapped card is too low to
/// subtract).
///
/// Owned by task 10a (`docs/plan.md` §6).
#[must_use]
pub fn estimate_need(core: &Core, replica: ReplicaId, snapshot: &Snapshot) -> Option<u64> {
    let entry = core.replicas.get(&replica)?;
    let size_bytes = entry.size_bytes?;
    let cards = load_cards(core, replica)?;
    let mut total: u64 = 0;
    for card in &cards {
        let reading = snapshot.cards.iter().find(|r| r.nvml_index == *card)?;
        // R4.5: the estimate is `None` where any input is unreadable, and a card
        // whose TOTAL VRAM NVML could not read is one of them. The sum saturates
        // rather than wrapping: a MiB figure that wrapped would read as a small
        // one and the estimate would claim room the machine does not have.
        total = total.saturating_add(reading.total_mib?);
    }
    Some((size_bytes >> 20).saturating_sub(total))
}

/// The RAM needs ledger keys of `model`'s replicas, as the room check reads them
/// (rule R4.6 step 2's saved need): the pack's real path and the engine's launch
/// words are the model's config's (`Model::pack`, `Model::flags`, named at
/// registration) and the size and the cards are the replica's, built as the actor
/// builds it with [`crate::ram_store::ledger_key`] (R4.4's `_pack_of`).
///
/// A replica with no pack, no size or unknown cards cannot be keyed, so it gets no
/// key: it has no saved need and is never refused for one (R4.4: unkeyable is not
/// saved and not read).
///
/// Owned by task 10a (`docs/plan.md` §6), for task M-C3's swap.
#[must_use]
pub fn need_keys(core: &Core, model: ModelId) -> Vec<(ReplicaId, RamNeedKey)> {
    let Some(entry) = core.models.get(&model) else {
        return Vec::new();
    };
    let (Some(pack), Some(flags)) = (entry.pack.as_deref(), entry.flags.as_deref()) else {
        return Vec::new();
    };
    entry
        .replicas
        .iter()
        .copied()
        .filter_map(|replica| {
            let size_bytes = core.replicas.get(&replica)?.size_bytes?;
            let cards = load_cards(core, replica)?;
            Some((replica, ram_store::ledger_key(pack, size_bytes, &cards, flags)))
        })
        .collect()
}

/// A weights load ended with its measurement: remember the most RAM the
/// replica has measured on the placement it loaded on (rule R4.3's `_measure`
/// calling `_remember_need`, R4.1: a placed model a per-placement dict keeping
/// the maximum, others a scalar keeping the maximum; a `None` measurement —
/// the engine cannot measure — remembers nothing).
///
/// The save half of `_measure` (the ledger, `_save_need`) is
/// [`save_measured_need`]: its key needs the pack's realpath and the engine's
/// launch words, which only the actor can read.
///
/// Owned by task 10a (`docs/plan.md` §6).
pub fn on_load_measured(core: &mut Core, replica: ReplicaId, measured_mib: Option<u64>) -> Vec<Effect> {
    let Some(measured_mib) = measured_mib else {
        return Vec::new();
    };
    remember_need(core, replica, measured_mib);
    Vec::new()
}

/// Keep the most RAM `replica` has measured on the placement it loaded on
/// (rule R4.1's `_remember_need`).
fn remember_need(core: &mut Core, replica: ReplicaId, measured_mib: u64) {
    let Some(entry) = core.replicas.get_mut(&replica) else {
        return;
    };
    let placements = core
        .models
        .get(&entry.model)
        .is_some_and(|model| !model.placements.is_empty());
    let placement = state_placement(&entry.state).or_else(|| core.models.get(&entry.model).and_then(|m| m.active));
    if placements {
        // The Python keeps the dict under the placement it loaded on. A load
        // with no placement to name would go under Python's `None` key, which
        // this shape cannot express: such a measurement is dropped, and the
        // replica stays as it was (it can only be seen by a load that was
        // started before any placement was chosen, which F7 never does).
        let Some(placement) = placement else {
            return;
        };
        let mut needs = match std::mem::replace(&mut entry.ram_need, Need::Unmeasured) {
            // A number on a placed model is replaced by a dict, as the
            // Python's `isinstance(needs, dict)` check does.
            Need::PerPlacement(needs) => needs,
            Need::Unmeasured | Need::Scalar(_) => BTreeMap::new(),
        };
        let prev = needs.get(&placement).copied();
        needs.insert(placement, prev.map_or(measured_mib, |prev| prev.max(measured_mib)));
        entry.ram_need = Need::PerPlacement(needs);
        return;
    }
    // An unplaced model keeps one number, and remembering keeps the maximum.
    let need = match &entry.ram_need {
        Need::Unmeasured | Need::PerPlacement(_) => measured_mib,
        Need::Scalar(prev) => *prev,
    };
    entry.ram_need = Need::Scalar(need.max(measured_mib));
}

/// Save `replica`'s measured need under this key into the ledger's slots and
/// ask for the file (rule R4.4's `_save_need`: the maximum is kept, an equal
/// or smaller need changes nothing and asks for nothing; the write itself is
/// task 12a's, on `Effect::PersistRamNeeds`, and its failure comes back as
/// `PersistFailed` and is only logged).
///
/// Owned by task 10a (`docs/plan.md` §6).
pub fn save_measured_need(core: &mut Core, replica: ReplicaId, key: &RamNeedKey) -> Vec<Effect> {
    let Some(need) = measured_need(core, replica) else {
        return Vec::new();
    };
    if ram_store::remember_ledger(&mut core.ram_needs.ledger, key, need) {
        vec![Effect::PersistRamNeeds]
    } else {
        Vec::new()
    }
}

/// The save half of a measured load (rule R4.3's `_measure` calling R4.4's `_save_need`, P6.14):
/// the need `replica` just measured goes into the ledger under its key. Nothing is saved when the
/// replica cannot be keyed, or when the placement it loaded on is not the model's active one: the
/// key's cards are the active placement's (`load_cards`), so the need would be filed under cards it
/// was not measured on.
///
/// Owned by task 10a (`docs/plan.md` §6).
pub fn save_load_need(core: &mut Core, model: ModelId, replica: ReplicaId) -> Vec<Effect> {
    let loaded_on = core.replicas.get(&replica).and_then(|r| state_placement(&r.state));
    let active = core.models.get(&model).and_then(|m| m.active);
    if loaded_on.is_some() && loaded_on != active {
        return Vec::new();
    }
    if let Some((_, key)) = need_keys(core, model).into_iter().find(|(r, _)| *r == replica) {
        save_measured_need(core, replica, &key)
    } else {
        Vec::new()
    }
}

/// The ledger file's text, read at start by the actor, fills the ledger's
/// slots (rule R4.4's read at init: a corrupt file is ignored with one warning
/// line and every model starts unmeasured; an empty or missing file says
/// nothing).
///
/// Owned by task 10a (`docs/plan.md` §6).
pub fn load_ledger(core: &mut Core, path: &str, text: &str) -> Vec<Effect> {
    let parsed = ram_store::parse_ledger(path, text);
    core.ram_needs.ledger = parsed.ledger;
    if parsed.corrupt {
        vec![Effect::Log {
            line: format!("warning: RAM needs file {path} not read (corrupt): every model starts unmeasured"),
        }]
    } else {
        Vec::new()
    }
}

/// A reading of the machine (rules R4.5, R4.6): for every model with a weights load
/// under way that has measured nothing (in-memory), the estimate of its unmeasured
/// loading replicas is logged once per load (R4.5: a logged figure, never a refusal; a
/// wake is not a load and is not checked). A load whose need a previous start saved
/// under its key is not estimated: the saved need it is checked against is logged
/// instead, once per load (P6.14, no Python counterpart). The Python logs from
/// `_make_room`, once per load; the reading comes about once a second, so the loads
/// already logged are kept in `RamNeeds::logged_loads` by replica and generation.
/// The reading itself is what the caller hands to
/// [`crate::ram::room::make_room`] and [`crate::ram::room::guard_once`] as their
/// `available_mib` (R4.6 step 4, R4.8); the core reads it, it never reads the machine.
///
/// Owned by task 10a (`docs/plan.md` §6).
pub fn on_snapshot(core: &mut Core, snapshot: &Snapshot, _now: Instant) -> Vec<Effect> {
    // Python: `_make_room` step 2's unmeasured branch (`serve/router.py`
    // 1097-1105): per model, one line with the sum of the estimates of its
    // unmeasured loading replicas; a replica with a saved need is not
    // unmeasured there (`_need_of(r) or _saved_need(r)`).
    // The loads already logged: keep only those still under way.
    let mut logged = std::mem::take(&mut core.ram_needs.logged_loads);
    logged.retain(|(replica, generation)| {
        matches!(
            core.replicas.get(replica).map(|entry| &entry.state),
            Some(ReplicaState::Loading { kind: LoadKind::Weights, generation: g, .. }) if g == generation
        )
    });
    let mut estimates: BTreeMap<ModelId, (String, u64)> = BTreeMap::new();
    let mut saved: BTreeMap<ModelId, (String, u64)> = BTreeMap::new();
    for (replica_id, entry) in &core.replicas {
        let ReplicaState::Loading { kind, generation, .. } = &entry.state else {
            continue;
        };
        if *kind != LoadKind::Weights {
            continue;
        }
        if logged.contains(&(*replica_id, *generation)) {
            continue;
        }
        if measured_need(core, *replica_id).is_some() {
            continue;
        }
        let name = core
            .models
            .get(&entry.model)
            .map(|model| model.name.clone())
            .unwrap_or_default();
        let saved_mib = need_keys(core, entry.model)
            .into_iter()
            .find(|(replica, _key)| replica == replica_id)
            .and_then(|(_replica, key)| saved_need(core, &key));
        if let Some(need) = saved_mib {
            let slot = saved.entry(entry.model).or_insert((name, 0));
            slot.1 = slot.1.saturating_add(need);
            logged.insert((*replica_id, *generation));
            continue;
        }
        let Some(estimate) = estimate_need(core, *replica_id, snapshot) else {
            continue;
        };
        let slot = estimates.entry(entry.model).or_insert((name, 0));
        slot.1 += estimate;
        logged.insert((*replica_id, *generation));
    }
    core.ram_needs.logged_loads = logged;
    let mut effects: Vec<Effect> = estimates
        .into_values()
        .map(|(name, sum)| Effect::Log {
            line: format!(
                "{name}: RAM need not measured yet (pack minus VRAM suggests ~{sum} MiB); this load measures it"
            ),
        })
        .collect();
    effects.extend(saved.into_values().map(|(name, sum)| Effect::Log {
        line: format!("{name}: RAM need ~{sum} MiB read from the saved needs; this load is checked against it"),
    }));
    effects
}
