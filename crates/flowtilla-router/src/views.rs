//! Read-only views: the `/slots` snapshot of residents, pools and holds
//! (`docs/plan.md` §6, task 13), the `GET /v1/cards` view (R2.9) and the
//! per-model finished-request history `GET /metrics?model=` reads beside its
//! status rows (F3's `requests`).
//!
//! The core answers an [`Event::Views`](crate::core::types::Event::Views) with a
//! [`Reply`](crate::core::types::Reply): the plain data the read shows, never the
//! HTTP status, headers or engine rows. `/slots` gives `(resident, replica,
//! cards, mode)` per loaded replica; the per-slot engine rows are fetched from
//! each replica outside the core, by the actor/HTTP task (R5.4). The `shown()`
//! 503 + Retry-After while the server is starting is the start-up registry's
//! (task 12c/6b), not a read's.
//!
//! The module also says the one reading the actor's sampler keeps beside the
//! reads - [`watched_cards`], the cards the hardware sampler watches per model
//! (`Router.start_telemetry`'s union, `serve/router.py` L1223).

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use flowtilla_config::placements::GpuMode;

use crate::core::state::Core;
use crate::core::transitions::{model_pids, replica_generation};
use crate::core::types::{
    Card, CardRow, CardUsage, Cards, Effect, LiveTurn, LoadKind, ModelId, ModelStatus, ModelValue, ModelView,
    PlaceView, QueuedTurn, ReplicaId, ReplicaState, ReplicaView, Reply, RequestRecord, SlotTarget, SwapView,
    TelemetryView, TurnState, Views,
};

/// A read-only view (rules R2.9, R5): the rows the core can answer with, in one
/// [`Effect::Reply`]. A read changes nothing, so no scheduling pass follows it
/// (`docs/design-rules-cards-ram.md` §5, `core/dispatch.rs`).
///
/// Owned by task 13 (`docs/plan.md` §6).
pub fn on_views(core: &mut Core, views: Views, now: Instant) -> Vec<Effect> {
    let reply = match views {
        Views::Slots => Reply::Slots(slot_targets(core)),
        Views::Cards => Reply::Cards(card_rows(core)),
        Views::Metrics => Reply::Metrics(model_statuses(core)),
        Views::History(model) => Reply::History(history_of(core, model)),
        Views::Telemetry => Reply::Telemetry(Box::new(telemetry_of(core, now))),
    };
    vec![Effect::Reply(reply)]
}

/// The router's own `/metrics` figures (TM10b-1, G2): what `Router.metrics`
/// reads off the router beside each service - every model with every replica it
/// has, the queue's waiting turns and the swap under way - with `waited` and
/// `elapsed` measured against the read's `now`
/// (`basalt @ 0db0a4faa serve/router.py` 784-817).
fn telemetry_of(core: &Core, now: Instant) -> TelemetryView {
    TelemetryView {
        models: core
            .models
            .values()
            .map(|entry| {
                let replicas = entry
                    .replicas
                    .iter()
                    .filter_map(|replica| {
                        // A replica id the books do not carry is skipped, never unwrapped.
                        let standing = core.replicas.get(replica)?;
                        // Every state but `Cold` started the engine under a generation
                        // (design.md §4.1): the books' own reader answers it.
                        let generation = replica_generation(&standing.state);
                        // The load under way: `Loading` answers its own kind - "wake" if
                        // the engine was parked, "weights" otherwise (`basalt @ 0db0a4faa
                        // serve/router.py` 1634, reading `serve/service.py` 473) - and
                        // `Waking` answers a wake, an asleep engine woken
                        // (`serve/service.py` 473); every other state answers none.
                        let loading = match &standing.state {
                            ReplicaState::Loading { kind, .. } => Some(*kind),
                            ReplicaState::Waking { .. } => Some(LoadKind::Wake),
                            ReplicaState::Cold
                            | ReplicaState::Resident { .. }
                            | ReplicaState::Parked { .. }
                            | ReplicaState::Asleep { .. }
                            | ReplicaState::Parking { .. }
                            | ReplicaState::Sleeping { .. }
                            | ReplicaState::Unloading { .. }
                            | ReplicaState::Exiting { .. }
                            | ReplicaState::Killing { .. }
                            | ReplicaState::Stuck { .. } => None,
                        };
                        Some(ReplicaView {
                            replica: *replica,
                            generation,
                            cards: standing.cards.clone(),
                            loading,
                        })
                    })
                    .collect();
                ModelView {
                    model: entry.name.clone(),
                    pool: entry.pool,
                    replicas,
                }
            })
            .collect(),
        queue: core
            .queue
            .iter()
            .filter_map(|turn| {
                let turn = core.turns.get(turn)?;
                let TurnState::Queued { at, .. } = &turn.state else {
                    return None;
                };
                // A turn whose model is gone is skipped; `holds` travels as it
                // stands - the filter is the reader's (`basalt @ 0db0a4faa
                // serve/router.py` 812).
                let model = core.models.get(&turn.model)?;
                Some(QueuedTurn {
                    model: model.name.clone(),
                    holds: turn.holds,
                    waited: now.saturating_duration_since(*at),
                })
            })
            .collect(),
        // `waiting` is the queue's length NOW, never `Swap::waiting`, the count
        // from when the swap started (`basalt @ 0db0a4faa serve/router.py` 791's
        // `len(self.queue)`); a swap whose target the books do not carry answers
        // none, the name of `to` being unreadable.
        swap: core.swap.as_ref().and_then(|swap| {
            let to = core.models.get(&swap.target)?;
            Some(SwapView {
                from: swap
                    .from
                    .and_then(|from| core.models.get(&from))
                    .map(|from| from.name.clone()),
                to: to.name.clone(),
                phase: swap.phase.clone(),
                elapsed: now.saturating_duration_since(swap.since),
                waiting: core.queue.len(),
            })
        }),
        shown: shown(core)
            .and_then(|model| core.models.get(&model))
            .map(|entry| entry.name.clone()),
        places: core
            .pending_places
            .iter()
            .map(|pending| PlaceView {
                holder: pending.place.holder.clone(),
                cards: pending.place.count,
                waited_s: now.saturating_duration_since(pending.since).as_secs_f64(),
                wait_left_s: pending.wait_until.saturating_duration_since(now).as_secs_f64(),
            })
            .collect(),
        place_errors: core
            .place_errors
            .iter()
            .map(|(holder, reason)| (holder.clone(), reason.clone()))
            .collect(),
    }
}

/// One model's finished-request records, newest last (F3's `requests` row,
/// `Service.history`): what `GET /metrics?model=` reads beside the status rows.
/// A model with no finished request answers none.
fn history_of(core: &Core, model: ModelId) -> Vec<RequestRecord> {
    core.history
        .get(&model)
        .map_or_else(Vec::new, |records| records.iter().cloned().collect())
}

/// The `/metrics` statuses the page reads (rule F3, the `Page` tests): one
/// [`ModelStatus`] per registered model, in the books' order - the order the
/// models registered in, since ids are never reused. The state word comes
/// from the model's replicas (the lifecycle of `docs/design.md` §4.1), the
/// error from `Core::errors` where the row would otherwise say `unloaded`
/// (F3), and the held RAM from the states that stand asleep (R3.2). The load
/// percent is the engine session's own measure (task 12d), so the core read
/// answers `None` for it.
fn model_statuses(core: &Core) -> Vec<ModelStatus> {
    core.models
        .iter()
        .map(|(model, entry)| {
            let (value, parked_mib) = model_value(core, *model);
            ModelStatus {
                name: entry.name.clone(),
                // F3: the error travels with the row only while it says
                // `failed`; a loaded or loading model has outlived it.
                error: match value {
                    ModelValue::Failed => core.errors.get(model).cloned(),
                    ModelValue::Loaded
                    | ModelValue::Unloaded
                    | ModelValue::Loading
                    | ModelValue::Parked
                    | ModelValue::Asleep => None,
                },
                // EU5 step A fix: the sticky record, in every state - the
                // status word may say loading/loaded while `core.errors`
                // still holds the failed load, and /metrics needs it.
                last_load_error: core.errors.get(model).cloned(),
                value,
                progress_percent: None,
                parked_mib,
                // The model's own count of finished loads, which the eager
                // start-up load's row poll reads beside the state word: a
                // re-place can unload the model between two polls, so a
                // finished load stands even where the word no longer does.
                loads_done: entry.loads_done,
            }
        })
        .collect()
}

/// The state word of one model and the RAM its asleep states hold: the first
/// of the readings that stands - a resident engine (loaded), a start or wake
/// under way (loading), a copy in the cache (parked), an engine asleep outside
/// it (asleep) - else unloaded, or failed where the model's last load failed
/// and nothing has loaded since (F3). A park in flight still stands loaded:
/// the engine is resident until the park ends (S7); a sleep in flight already
/// reads asleep (E1).
fn model_value(core: &Core, model: ModelId) -> (ModelValue, Option<u64>) {
    let Some(entry) = core.models.get(&model) else {
        return (ModelValue::Unloaded, None);
    };
    let mut parked_mib = 0_u64;
    let mut asleep = false;
    let mut parked = false;
    let mut loading = false;
    for replica in &entry.replicas {
        let Some(replica) = core.replicas.get(replica) else {
            continue;
        };
        match &replica.state {
            ReplicaState::Resident { .. } | ReplicaState::Parking { .. } => return (ModelValue::Loaded, None),
            ReplicaState::Loading { .. } | ReplicaState::Waking { .. } => loading = true,
            ReplicaState::Parked { held_mib, .. } => {
                parked = true;
                parked_mib = parked_mib.saturating_add(*held_mib);
            }
            ReplicaState::Asleep { held_mib, .. } => {
                asleep = true;
                parked_mib = parked_mib.saturating_add(*held_mib);
            }
            // `Sleeping` is a sleep under way: the engine goes to sleep on
            // this op's `OpDone` and the RAM it will hold is not measured yet -
            // E1 reads it as the sleep state, never as loaded.
            ReplicaState::Sleeping { .. } => asleep = true,
            ReplicaState::Cold
            | ReplicaState::Unloading { .. }
            | ReplicaState::Exiting { .. }
            | ReplicaState::Killing { .. }
            | ReplicaState::Stuck { .. } => {}
        }
    }
    if loading {
        return (ModelValue::Loading, None);
    }
    if parked {
        return (ModelValue::Parked, Some(parked_mib));
    }
    if asleep {
        return (ModelValue::Asleep, Some(parked_mib));
    }
    if core.errors.contains_key(&model) {
        (ModelValue::Failed, None)
    } else {
        (ModelValue::Unloaded, None)
    }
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
/// serves no request - else the front, the first model the router took, as
/// `Router.shown` does (`serve/router.py` 748-754 @ basalt 0db0a4faa:
/// `target or self.front`). A target the books do not hold - a hold's
/// stand-in, Python's `CardHold` - is dropped, and the front is dropped the
/// same way; with no front the routes show `None`, where Python raises
/// `ServerStarting` (`serve/router.py` 681-685) and the HTTP layer maps it.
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
    core.front.filter(|model| core.models.contains_key(model))
}

/// The [`SlotTarget`] of one loaded replica, or `None` where the replica is not
/// loaded (rule R5.3). Its `cards` are the replica's own cards plus its
/// encoder's, `None` where unknown, shown as `null` (rule R5.4); its `gpu_mode`
/// is `"pool"` for a several-replica model, else the gpu-mode of the placement
/// the replica stands on, else `None` (the HTTP layer's `"single"`, rule R5.4);
/// its `in_flight` is the replica's count in `Core::in_flight`, 0 when absent -
/// the figure the `/slots` read's engine fallback answers with (TG1b-1 round 2,
/// review M2).
///
/// Its `live` is every request of THIS replica that still runs and that the route
/// reported a start for (TG1b-2): a [`TurnState::Running`] turn whose `live` is
/// `Some`, as a [`LiveTurn`], oldest first - by `start.started_unix_s`
/// (`f64::total_cmp`), then by turn id - from the same snapshot as `in_flight`. A
/// granted turn with no `TurnStarted` counts in `in_flight` and is listed here
/// nowhere, and a turn that has left is listed nowhere.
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
    // TG1b-2: the replica's started requests, oldest first - the route's ONE
    // clock read of each start, then the turn id.
    let mut live: Vec<LiveTurn> = core
        .turns
        .iter()
        .filter(|(_, turn)| {
            matches!(turn.state, TurnState::Running { replica: at, .. } if at == replica) && turn.live.is_some()
        })
        .filter_map(|(id, turn)| {
            turn.live.as_ref().map(|live| LiveTurn {
                turn: *id,
                live: live.clone(),
            })
        })
        .collect();
    live.sort_by(|a, b| {
        a.live
            .start
            .started_unix_s
            .total_cmp(&b.live.start.started_unix_s)
            .then(a.turn.cmp(&b.turn))
    });
    Some(SlotTarget {
        resident,
        replica,
        cards: entry.cards.clone(),
        gpu_mode,
        in_flight: core.in_flight.get(&replica).copied().unwrap_or(0),
        live,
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
    let mut usage_by: BTreeMap<Card, Vec<CardUsage>> = BTreeMap::new();
    for resident in &core.residents {
        // A hold is a card's holder, not its resident: it lists no name here
        // (`shown()` never returns a hold, R2.9).
        let Some(entry) = core.models.get(resident) else {
            continue;
        };
        for card in resident_cards(core, *resident).unwrap_or_default() {
            residents_by.entry(card).or_default().push(entry.name.clone());
            if core.config.card_share {
                usage_by.entry(card).or_default().push(CardUsage {
                    model: entry.name.clone(),
                    budget_mib: entry.vram_budget.as_ref().and_then(|budget| budget.on(card)),
                    used_mib: used_on(core, *resident, card),
                });
            }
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
            usage: usage_by.get(&card).cloned().unwrap_or_default(),
            over_budget: if core.config.card_share {
                core.over_budget
                    .get(&card)
                    .map(|over| {
                        let mut names: Vec<String> = over
                            .iter()
                            .filter_map(|model| core.models.get(model).map(|entry| entry.name.clone()))
                            .collect();
                        names.sort();
                        names
                    })
                    .unwrap_or_default()
            } else {
                Vec::new()
            },
        })
        .collect()
}

/// What `model`'s engine processes hold on `card`, in MiB, from the last
/// machine reading (W2): `None` with no reading, an unknown process list or
/// an unpriced matching row, as the over-budget check reads it.
fn used_on(core: &Core, model: ModelId, card: Card) -> Option<u64> {
    let (snapshot, _) = core.snapshot.as_ref()?;
    let reading = snapshot.cards.iter().find(|reading| reading.nvml_index == card)?;
    let rows = reading.processes.as_ref()?;
    let pids = model_pids(core, model);
    let mut used: u64 = 0;
    for row in rows.iter().filter(|row| pids.contains(&row.pid)) {
        used = used.saturating_add(row.used_mib?);
    }
    Some(used)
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

/// The cards the hardware sampler watches for `model`: a placed model's is
/// every placement's, in the order it was written and each sorted - the router
/// picks between them and the model's own cards follow only the one loaded -
/// and a plain model's is the cards it always used: its replicas' own, card 0
/// where they are unknown or none. The sampler narrows to this list
/// (`Router.start_telemetry`'s union over the engines, `serve/router.py`
/// L1223); the reading is said here, the one public place a sampler keeps.
///
/// Python: `_watched_cards` (`serve/router.py` L116-126). adapted: a plain
/// model's encoder card is folded into its replica's own cards at the Core
/// (S6), so the plain reading has no separate figure to leave out - it is the
/// model's cards, and the books keep them as a set, so the list comes out
/// sorted; a placement's cards are the placement's own entry, its encoder card
/// included as the config built it, and a placement with no cards of its own
/// is watched on card 0, as `sorted(cards) if cards else [0]` says.
#[must_use]
pub fn watched_cards(core: &Core, model: ModelId) -> Vec<Card> {
    let Some(entry) = core.models.get(&model) else {
        return Vec::new();
    };
    if !entry.placements.is_empty() {
        let mut watched: Vec<Card> = Vec::new();
        for placement in &entry.placements {
            match core.placements.get(placement).and_then(|entry| entry.cards.as_ref()) {
                Some(cards) if !cards.is_empty() => watched.extend(cards.iter().copied()),
                _ => watched.push(0),
            }
        }
        return watched;
    }
    let mut cards: BTreeSet<Card> = BTreeSet::new();
    for replica in &entry.replicas {
        if let Some(own) = core.replicas.get(replica).and_then(|replica| replica.cards.as_ref()) {
            cards.extend(own.iter().copied());
        }
    }
    if cards.is_empty() {
        vec![0]
    } else {
        cards.into_iter().collect()
    }
}

/// The one list the hardware sampler watches, over EVERY engine of the router:
/// the models in the order they registered, each one's replicas in the order the
/// books keep them, and each replica's cards read as [`watched_cards`] reads one
/// model's - a placed model's engine walks the model's placements in the order
/// they were written, each sorted, card 0 where a placement's cards are unknown
/// or none; a plain model's engine is its own cards, sorted, or card 0 where it
/// has none. A card already in the list is not added twice: first seen wins, and
/// the order is the order seen, never a sort of it.
///
/// Python: `Router.start_telemetry`'s
/// `cards = list(dict.fromkeys(i for svc in self.engines for i in _watched_cards(svc)))`
/// (`serve/router.py` 1382 @ basalt 0db0a4faa) over the engines in order,
/// `self.engines = [r for s in self.services for r in self.replicas_for(s)]`
/// (`serve/router.py` 334: every service in config order, each one's replicas,
/// primary first), each engine's own list being `_watched_cards`
/// (`serve/router.py` 119-129: the placements when it has them, `sorted(cards)
/// if cards else [0]` per placement, and `getattr(svc, "gpu_indices", None) or
/// [0]` when it has none).
///
/// Adapted: the books key the models by the never-reused ids they registered
/// under, so walking them is walking the config order, and a model's replicas
/// stand in one `Vec`, primary first; a replica's cards are a sorted set (S6),
/// so the order a config wrote `gpu_indices` in is gone here and that one row
/// comes out sorted where the Python's list keeps it as written.
#[must_use]
pub fn watched_union(core: &Core) -> Vec<Card> {
    let mut watched: Vec<Card> = Vec::new();
    for entry in core.models.values() {
        for replica in &entry.replicas {
            let mut cards: Vec<Card> = Vec::new();
            if entry.placements.is_empty() {
                match core.replicas.get(replica).and_then(|replica| replica.cards.as_ref()) {
                    Some(own) if !own.is_empty() => cards.extend(own.iter().copied()),
                    _ => cards.push(0),
                }
            } else {
                // Every replica of a placed model reads the same placements, so
                // the first one's walk is the whole of it and the rest only
                // repeat cards the dedup below has already seen.
                for placement in &entry.placements {
                    match core.placements.get(placement).and_then(|entry| entry.cards.as_ref()) {
                        Some(placed) if !placed.is_empty() => cards.extend(placed.iter().copied()),
                        _ => cards.push(0),
                    }
                }
            }
            for card in cards {
                if !watched.contains(&card) {
                    watched.push(card);
                }
            }
        }
    }
    watched
}
