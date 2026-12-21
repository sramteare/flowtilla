//! The read-only views at Core level (task 13): the `/slots` snapshot of the
//! loaded residents, pools and holds (R5.1-R5.4) and the `GET /v1/cards` view
//! of every card (R2.9). The Core answers a [`flowtilla_router::core::types::Views`]
//! event with a [`flowtilla_router::core::types::Reply::Slots`] /
//! [`flowtilla_router::core::types::Reply::Cards`] effect; the per-slot engine
//! rows and the HTTP status and headers are fetched and mapped outside it.
//!
//! Python: `serve/tests/test_router.py` classes `CoResident`, `CoResidentOff`,
//! `CoResidentPoolSlots`, `Placements` and `CardReserve`, ported without HTTP.
//! A `self.get("/slots")` is an `Event::Views(Views::Slots)` and its answer the
//! `Reply::Slots` effect; the row's `id`, `is_processing`, `model` and `state`
//! are the engine's own rows the actor fetches from the replica (R5.4), so the
//! tags the core answers - `resident`, `cards`, `gpu_mode` - are what these
//! tests read. The `shown()` 503 + Retry-After at start-up is the start-up
//! registry's (task 12c/6b), answered by the HTTP layer before the core is
//! reached. `Reply::Metrics` carries one [`flowtilla_router::core::types::ModelStatus`]
//! per registered model - the status words the page reads (F3); the load
//! percent stays the engine session's own measure (12d).

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unchecked_time_subtraction,
    clippy::unnecessary_wraps,
    clippy::unwrap_used
)]

use std::collections::BTreeSet;

use flowtilla_config::placements::GpuMode;
use flowtilla_hw::hardware::{CardReading, Snapshot};
use flowtilla_router::bounds::OP_DEADLINE;
use flowtilla_router::core::state::{Config, Model, Placement, Replica};
use flowtilla_router::core::types::{
    Card, CardRow, Cards, Effect, Event, Generation, Hold, HoldId, HoldState, LoadKind, ModelId, ModelStatus,
    ModelValue, Need, Op, OpKind, OpResult, Outcome, PlacementId, ReplicaId, ReplicaState, Reply, SlotTarget, Unload,
    Views,
};
use flowtilla_router::driver::Driver;

mod common;

/// A driver with `co-resident` on (T3): what every `CoResident*` and
/// `CardReserve` class runs with.
fn driver_co() -> Driver {
    Driver::new(Config {
        co_resident: true,
        ..Config::default()
    })
}

/// A driver with `co-resident` off: `CoResidentOff` runs with the plain
/// `Router(...)`, one model at a time.
fn driver_off() -> Driver {
    Driver::new(Config::default())
}

/// The card set `[cards]` (S6).
fn cards(list: &[Card]) -> Cards {
    Some(BTreeSet::from_iter(list.iter().copied()))
}

/// Stands `name` up on the books as a `Model` over `replicas` (T12, P1): what
/// the start-up registry leaves, cold or loaded, resident or not.
#[allow(clippy::too_many_arguments)]
fn register_model(
    driver: &mut Driver,
    model: ModelId,
    name: &str,
    replicas: Vec<ReplicaId>,
    pool: bool,
    placements: Vec<PlacementId>,
    active: Option<PlacementId>,
) {
    driver.core_mut().models.insert(
        model,
        Model {
            pool,
            active,
            ..Model::new(name.to_string(), replicas, placements)
        },
    );
}

/// A model with one engine loaded on `cards` (T12): what a finished load
/// leaves, resident after the earlier ones and current.
fn loaded(driver: &mut Driver, name: &str, own_cards: Cards) -> ModelId {
    let model = driver.core().next_model();
    let replica = hand_replica(driver, model, own_cards, None);
    register_model(driver, model, name, vec![replica], false, Vec::new(), None);
    driver.core_mut().residents.push(model);
    driver.core_mut().current = Some(model);
    model
}

/// One engine of `model`: `Some(_)` state loads it now, `None` leaves it cold
/// (P1). Its pid is the replica's number so two engines never claim one.
fn hand_replica(driver: &mut Driver, model: ModelId, own_cards: Cards, placement: Option<PlacementId>) -> ReplicaId {
    let replica = driver.core().next_replica();
    let generation = driver.core().next_generation();
    let pid = 1000 + u32::try_from(replica.0).expect("a small replica id");
    driver.core_mut().replicas.insert(
        replica,
        Replica {
            model,
            state: ReplicaState::Resident {
                placement,
                generation,
                pid: Some(pid),
                draining: None,
                drain_deadline: None,
            },
            ram_need: Need::Unmeasured,
            size_bytes: None,
            cards: own_cards,
        },
    );
    replica
}

/// A cold engine of `model` that may load on `own_cards` (P1).
fn cold_replica(driver: &mut Driver, model: ModelId, own_cards: Cards) -> ReplicaId {
    let replica = driver.core().next_replica();
    driver.core_mut().replicas.insert(
        replica,
        Replica {
            model,
            state: ReplicaState::Cold,
            ram_need: Need::Unmeasured,
            size_bytes: None,
            cards: own_cards,
        },
    );
    replica
}

/// A pool of two engines on `first` and `second`, both loaded (P1, P2): what
/// the `CoResidentPoolSlots` router is. The primary stands first.
fn loaded_pool(driver: &mut Driver, name: &str, first: &[Card], second: &[Card]) -> (ModelId, ReplicaId, ReplicaId) {
    let model = driver.core().next_model();
    let primary = hand_replica(driver, model, cards(first), None);
    let replica = hand_replica(driver, model, cards(second), None);
    register_model(driver, model, name, vec![primary, replica], true, Vec::new(), None);
    driver.core_mut().residents.push(model);
    driver.core_mut().current = Some(model);
    (model, primary, replica)
}

/// One written placement (R1.7): these cards, this gpu-mode.
fn placement(driver: &mut Driver, own_cards: &[Card], gpu_mode: Option<GpuMode>) -> PlacementId {
    let id = driver.core().next_placement();
    driver.core_mut().placements.insert(
        id,
        Placement {
            group: 0,
            cards: cards(own_cards),
            gpu_mode,
        },
    );
    id
}

/// A model with `placements` and one engine per placement (F7): the engines
/// given as `(own cards, resident placement)` stand loaded, a `None` one
/// stands cold; `active` is the placement the model stands on (R5.4).
fn loaded_placed(
    driver: &mut Driver,
    name: &str,
    placements: Vec<PlacementId>,
    active: Option<PlacementId>,
    engines: Vec<(Cards, Option<PlacementId>)>,
) -> ModelId {
    let model = driver.core().next_model();
    let mut replicas = Vec::new();
    for (own_cards, engine_placement) in engines {
        replicas.push(match engine_placement {
            Some(at) => hand_replica(driver, model, own_cards, Some(at)),
            None => cold_replica(driver, model, own_cards),
        });
    }
    register_model(driver, model, name, replicas, false, placements, active);
    driver.core_mut().residents.push(model);
    driver.core_mut().current = Some(model);
    model
}

/// A resident hold standing for `cards` for `holder` (H1, R2.1): what a
/// finished reservation leaves. The unload path that ends the model on the
/// card and makes a hold resident is task 9b's, so the test stands the result
/// up by hand; a resident hold stands in `residents` (R2.1).
fn resident_hold(driver: &mut Driver, held: &[Card], holder: &str) -> HoldId {
    let id = driver.core().next_hold();
    let model = driver.core().next_model();
    let turn = driver.core().next_turn();
    driver.core_mut().holds.insert(
        id,
        Hold {
            model,
            holder: holder.to_string(),
            pid: None,
            cards: BTreeSet::from_iter(held.iter().copied()),
            state: HoldState::Resident,
            reason: None,
            turn,
            drain: None,
            until: None,
        },
    );
    driver.core_mut().residents.push(model);
    id
}

/// The last machine reading, with these cards and their free MiB (R1.3): what
/// `GET /v1/cards` reads its `free_mib` from (R2.9).
fn with_snapshot(driver: &mut Driver, readings: &[(Card, u64)]) {
    let cards = readings
        .iter()
        .map(|(card, free_mib)| CardReading {
            nvml_index: *card,
            cuda_index: Some(*card),
            total_mib: Some(80 * 1024),
            free_mib: Some(*free_mib),
            processes: None,
        })
        .collect();
    let at = driver.now();
    driver.core_mut().snapshot = Some((
        Snapshot {
            taken_at: at,
            cards,
            available_ram_mib: Some(200_000),
        },
        at,
    ));
}

/// A `GET /slots` (no `?model=`): the core's answer, the replicas to ask and
/// their tags, in resident order (R5.3).
fn slots(driver: &mut Driver) -> Vec<SlotTarget> {
    let effects = driver.step(Event::Views(Views::Slots));
    match effects.as_slice() {
        [Effect::Reply(Reply::Slots(rows))] => rows.clone(),
        other => panic!("the core did not answer the slots read with one Slots reply: {other:?}"),
    }
}

/// The `GET /slots` rows as `(resident name, sorted cards or null, gpu_mode)`,
/// the tags the Python rows carry (R5.4); `None` gpu_mode is the `"single"`
/// the Python prints.
fn slot_rows(driver: &mut Driver) -> Vec<(String, Option<Vec<Card>>, Option<GpuMode>)> {
    slots(driver)
        .into_iter()
        .map(|target| {
            let name = driver
                .core()
                .models
                .get(&target.resident)
                .expect("every row's resident is a model")
                .name
                .clone();
            (
                name,
                target.cards.map(|cards| cards.into_iter().collect()),
                target.gpu_mode,
            )
        })
        .collect()
}

/// A `GET /v1/cards` (R2.9): the core's rows, one per card, sorted.
fn cards_view(driver: &mut Driver) -> Vec<CardRow> {
    let effects = driver.step(Event::Views(Views::Cards));
    match effects.as_slice() {
        [Effect::Reply(Reply::Cards(rows))] => rows.clone(),
        other => panic!("the core did not answer the cards read with one Cards reply: {other:?}"),
    }
}

/// Python: tests/test_router.py::CoResident::test_slots_list_every_resident_tagged_with_its_resident_and_cards
/// adapted: `is_processing`, the slot `id` and the `state` are the engine's own
/// rows the actor fetches from each replica outside the core (R5.4), and the
/// running turn that holds `is_processing` true is the queue's (T7).
#[test]
fn slots_list_every_resident_tagged_with_its_resident_and_cards() {
    let mut driver = driver_co();
    let a = loaded(&mut driver, "A", cards(&[0]));
    let b = loaded(&mut driver, "B", cards(&[1]));
    assert_eq!(driver.core().residents, vec![a, b]);
    // the ids repeat in the Python rows; `resident` + replica is the pair.
    assert_eq!(
        slot_rows(&mut driver),
        vec![
            ("A".to_string(), Some(vec![0]), None),
            ("B".to_string(), Some(vec![1]), None),
        ]
    );
}

/// Python: tests/test_router.py::CoResident::test_slots_model_filter_narrows_to_one_residents_rows
/// adapted: `?model=` narrows the one reply by resident name outside the core
/// (the core sees no filter: `Views::Slots` carries none), `is_processing` is
/// the engine row.
#[test]
fn slots_model_filter_narrows_to_one_residents_rows() {
    let mut driver = driver_co();
    let a = loaded(&mut driver, "A", cards(&[0]));
    let b = loaded(&mut driver, "B", cards(&[1]));
    let rows = slots(&mut driver);
    let of = |model: ModelId| -> Vec<(String, Option<Vec<Card>>)> {
        rows.iter()
            .filter(|row| row.resident == model)
            .map(|row| {
                let name = driver.core().models.get(&row.resident).expect("a model").name.clone();
                (name, row.cards.clone().map(|cards| cards.into_iter().collect()))
            })
            .collect()
    };
    assert_eq!(of(a), vec![("A".to_string(), Some(vec![0]))]);
    assert_eq!(of(b), vec![("B".to_string(), Some(vec![1]))]);
}

/// Python: tests/test_router.py::CoResident::test_slots_unknown_model_is_404
/// adapted: the 404 is the HTTP map of a name nothing answers to (the Python
/// `service_for` miss); at Core level the reply lists the loaded residents
/// only - `NOPE` (no model at all) and a configured model with no loaded
/// replica have no rows, and nothing loaded answers the empty snapshot (R5.1).
#[test]
fn slots_unknown_model_is_404() {
    let mut driver = driver_co();
    // nothing loaded: the snapshot is empty.
    assert_eq!(slots(&mut driver), Vec::<SlotTarget>::new());
    let a = loaded(&mut driver, "A", cards(&[0]));
    // a configured model with nothing loaded on it (the Python's `?model=B`
    // would answer 200 with no rows).
    let b = driver.core().next_model();
    let cold = cold_replica(&mut driver, b, cards(&[1]));
    register_model(&mut driver, b, "B", vec![cold], false, Vec::new(), None);
    let rows = slots(&mut driver);
    assert_eq!(rows.iter().map(|row| row.resident).collect::<Vec<_>>(), vec![a]);
    // `NOPE` answers nothing: no row names a model the core does not have.
    assert!(
        rows.iter().all(|row| driver.core().models.contains_key(&row.resident)),
        "only registered models can stand in a row"
    );
}

/// Python: tests/test_router.py::CoResident::test_slots_of_a_resident_with_unknown_cards_says_null
#[test]
fn slots_of_a_resident_with_unknown_cards_says_null() {
    let mut driver = driver_co();
    loaded(&mut driver, "C", None); // C has no gpu_indices: its cards are unknown
    assert_eq!(slot_rows(&mut driver), vec![("C".to_string(), None, None)]);
}

/// Python: tests/test_router.py::CoResident::test_slots_tags_a_split_resident_with_its_gpu_mode
/// adapted: a Rust model's gpu-mode always stands on its placement entry
/// (R1.7), so the split C is a one-placement model the engine loaded on.
#[test]
fn slots_tags_a_split_resident_with_its_gpu_mode() {
    let mut driver = driver_co();
    let split = placement(&mut driver, &[0, 1], Some(GpuMode::Split));
    loaded_placed(
        &mut driver,
        "C",
        vec![split],
        Some(split),
        vec![(cards(&[0, 1]), Some(split))],
    );
    assert_eq!(
        slot_rows(&mut driver),
        vec![("C".to_string(), Some(vec![0, 1]), Some(GpuMode::Split))]
    );
}

/// Python: tests/test_router.py::CoResident::test_slots_tags_a_resident_without_a_gpu_mode_as_single
/// adapted: `"single"` is `None` in the snapshot - the HTTP layer prints it.
#[test]
fn slots_tags_a_resident_without_a_gpu_mode_as_single() {
    let mut driver = driver_co();
    loaded(&mut driver, "A", cards(&[0])); // A is on one card and has no gpu-mode
    let rows = slot_rows(&mut driver);
    assert_eq!(rows, vec![("A".to_string(), Some(vec![0]), None)]);
    assert_eq!(rows[0].2, None, "no gpu-mode is the Python's \"single\"");
}

/// Python: tests/test_router.py::CoResidentOff::test_slots_are_unchanged_and_the_model_filter_still_works
/// adapted: the untagged row (`id`, `model`, `is_processing`, no `cards`, no
/// `gpu_mode`) is `shown()`'s engine row, fetched outside the core; at Core
/// level the option-off answer is shown()'s loaded replicas only (R5.2) - here
/// with a second resident stood up by hand, a state the option off never
/// reaches on its own, to show no other resident's rows stand. `?model=B` (a
/// configured model with nothing loaded) narrows the reply to nothing - the
/// Python's `200 []`, not a 404.
#[test]
fn slots_are_unchanged_and_the_model_filter_still_works() {
    let mut driver = driver_off();
    let a = loaded(&mut driver, "A", cards(&[0]));
    // B is configured and not loaded (the CoResidentOff router): no rows for it.
    let b = driver.core().next_model();
    let cold = cold_replica(&mut driver, b, cards(&[1]));
    register_model(&mut driver, b, "B", vec![cold], false, Vec::new(), None);
    // the loaded snapshot names A only (R5.3), and B (known, not loaded) is
    // absent, which the HTTP narrows `?model=B` to the empty `200 []` from.
    let rows = slots(&mut driver);
    assert_eq!(rows.iter().map(|row| row.resident).collect::<Vec<_>>(), vec![a]);
    assert!(rows.iter().all(|row| row.resident != b), "B has nothing loaded");
    assert!(driver.core().models.contains_key(&b), "B is configured, so not a 404");
    // and with a second resident stood up by hand (the state the option off
    // never reaches on its own), the answer is shown()'s rows only (R5.2):
    // "unchanged" means the current model's rows, never another's.
    loaded(&mut driver, "C2", cards(&[1]));
    driver.core_mut().current = Some(a);
    let rows = slots(&mut driver);
    assert_eq!(rows.iter().map(|row| row.resident).collect::<Vec<_>>(), vec![a]);
}

/// Python: tests/test_router.py::CoResidentPoolSlots::test_slots_lists_every_replica_of_a_pool_with_its_own_cards
/// adapted: `is_processing` is the engine row; the Python sorts its tuples, so
/// the reply order is checked sorted too.
#[test]
fn slots_lists_every_replica_of_a_pool_with_its_own_cards() {
    let mut driver = driver_co();
    loaded_pool(&mut driver, "A", &[0], &[1]);
    let mut rows = slot_rows(&mut driver);
    rows.sort_by_key(|row| row.1.clone());
    assert_eq!(
        rows,
        vec![
            ("A".to_string(), Some(vec![0]), Some(GpuMode::Pool)),
            ("A".to_string(), Some(vec![1]), Some(GpuMode::Pool)),
        ]
    );
}

/// Python: tests/test_router.py::CoResidentPoolSlots::test_a_pool_stays_in_slots_while_its_primary_was_idle_unloaded
/// adapted: the idle unload path (F10, P3) is tasks 5a/5d's stub, so the state
/// its answer leaves - the primary cold, the replica loaded, the pool still a
/// resident - is stood up by hand; `?model=A` narrows the same reply.
#[test]
fn a_pool_stays_in_slots_while_its_primary_was_idle_unloaded() {
    let mut driver = driver_co();
    let (a, primary, _replica) = loaded_pool(&mut driver, "A", &[0], &[1]);
    let _ = a;
    // the primary's idle unload ended (P3: one replica of a pool, the model
    // stays a resident while a replica serves).
    if let Some(replica) = driver.core_mut().replicas.get_mut(&primary) {
        replica.state = ReplicaState::Cold;
    }
    assert!(driver.core().residents.contains(&a));
    let rows = slot_rows(&mut driver);
    // the replica that is loaded still lists, with its own cards (R5.4).
    assert_eq!(rows, vec![("A".to_string(), Some(vec![1]), Some(GpuMode::Pool))]);
    // and the model filter of that resident answers the same rows.
    let again = slots(&mut driver);
    let filtered: Vec<&SlotTarget> = again.iter().filter(|row| row.resident == a).collect();
    assert_eq!(filtered.len(), 1);
}

/// Python: tests/test_router.py::Placements::test_slots_reports_the_active_placements_gpu_mode
#[test]
fn slots_reports_the_active_placements_gpu_mode() {
    let mut driver = driver_co();
    let split = placement(&mut driver, &[0, 1], Some(GpuMode::Split));
    let alone = placement(&mut driver, &[1], None);
    // both cards free: the split placement loaded, and the row says "split".
    let c = loaded_placed(
        &mut driver,
        "C",
        vec![split, alone],
        Some(split),
        vec![(cards(&[0, 1]), Some(split)), (cards(&[1]), None)],
    );
    assert_eq!(driver.core().models.get(&c).expect("C").active, Some(split));
    assert_eq!(
        slot_rows(&mut driver),
        vec![("C".to_string(), Some(vec![0, 1]), Some(GpuMode::Split))]
    );
    // C is unloaded, A takes card 0, and C loads again on card 1 alone (F7):
    // the row reports the ACTIVE placement's cards and mode.
    let first = driver.core().residents.clone();
    let _ = first;
    let a = loaded(&mut driver, "A", cards(&[0]));
    if let Some(entry) = driver.core_mut().models.get_mut(&c) {
        entry.active = Some(alone);
    }
    let replicas: Vec<ReplicaId> = driver.core().models.get(&c).expect("C").replicas.clone();
    if let Some(old) = driver.core_mut().replicas.get_mut(&replicas[0]) {
        old.state = ReplicaState::Cold;
    }
    let generation = driver.core().next_generation();
    if let Some(now) = driver.core_mut().replicas.get_mut(&replicas[1]) {
        now.state = ReplicaState::Resident {
            placement: Some(alone),
            generation,
            pid: Some(2000),
            draining: None,
            drain_deadline: None,
        };
    }
    driver.core_mut().residents = vec![a, c];
    assert_eq!(
        slot_rows(&mut driver),
        vec![
            ("A".to_string(), Some(vec![0]), None),
            ("C".to_string(), Some(vec![1]), None),
        ]
    );
}

/// Python: tests/test_router.py::CardReserve::test_slots_leave_a_resident_hold_out_of_the_rows
/// adapted: a resident hold is stood up by hand (making one resident after the
/// drain is task 9b's); `?model=hold:x` answering 404 is the HTTP map of a name
/// that is no model - at Core level the hold's stand-in has no rows (R5.3).
#[test]
fn slots_leave_a_resident_hold_out_of_the_rows() {
    let mut driver = driver_co();
    let a = loaded(&mut driver, "A", cards(&[0])); // A on card 0, idle
    let hold = resident_hold(&mut driver, &[1], "x");
    let hold_model = driver.core().holds.get(&hold).expect("the hold").model;
    assert!(driver.core().residents.contains(&hold_model)); // a resident hold stands in residents
    let rows = slots(&mut driver);
    assert_eq!(rows.iter().map(|row| row.resident).collect::<Vec<_>>(), vec![a]);
    assert_eq!(
        rows.iter().filter(|row| row.resident == hold_model).count(),
        0,
        "a hold has no engine, so no slot rows"
    );
}

/// Python: tests/test_router.py::CardReserve::test_the_get_shows_every_card_with_its_residents_and_free_vram
/// adapted: the GET's 200 and body are the `Reply::Cards` rows; `free_mib` is
/// read from the last `Snapshot` (the Python's fake `free_mib`); the reserve
/// that ended B on card 1 and made its hold resident is stood up by hand (9b);
/// the last step (a resident on card 0 lists on card 0, nowhere else) is what
/// the same Python class's other `state()` reads prove.
#[test]
fn the_get_shows_every_card_with_its_residents_and_free_vram() {
    let mut driver = driver_co();
    with_snapshot(&mut driver, &[(0, 40 * 1024), (1, 40 * 1024)]);
    // B was on card 1; the reserve of card 1 drained it away, and its hold for
    // seedvr2 stands there now.
    resident_hold(&mut driver, &[1], "seedvr2");
    let rows = cards_view(&mut driver);
    let of = |card: Card| -> CardRow { rows.iter().find(|row| row.card == card).expect("every card").clone() };
    assert_eq!(rows.iter().map(|row| row.card).collect::<Vec<_>>(), vec![0, 1]);
    assert_eq!(of(0).free_mib, Some(40 * 1024));
    assert_eq!(of(0).reserved_by, None);
    assert_eq!(of(0).residents, Vec::<String>::new());
    assert_eq!(of(1).reserved_by.as_deref(), Some("seedvr2"));
    assert_eq!(
        of(1).residents,
        Vec::<String>::new(),
        "a hold is a holder, not a resident"
    );
    // and a resident on a card stands on it - on that card and no other.
    loaded(&mut driver, "D", cards(&[0]));
    let rows = cards_view(&mut driver);
    let of = |card: Card| -> CardRow { rows.iter().find(|row| row.card == card).expect("every card").clone() };
    assert_eq!(of(0).residents, vec!["D".to_string()]);
    assert_eq!(of(1).residents, Vec::<String>::new());
}

// ---------------------------------------------------------------- /metrics ----

/// One engine of `model` standing in `state` (F3, R3.1, R3.3): the row the
/// `/metrics` read reports comes from wherever this engine stands.
fn replica_in_state(driver: &mut Driver, model: ModelId, state: ReplicaState) -> ReplicaId {
    let replica = driver.core().next_replica();
    driver.core_mut().replicas.insert(
        replica,
        Replica {
            model,
            state,
            ram_need: Need::Unmeasured,
            size_bytes: None,
            cards: None,
        },
    );
    replica
}

/// A `GET /metrics` (F3): the core's one row per registered model, in the
/// books' order.
fn metrics(driver: &mut Driver) -> Vec<ModelStatus> {
    let effects = driver.step(Event::Views(Views::Metrics));
    match effects.as_slice() {
        [Effect::Reply(Reply::Metrics(rows))] => rows.clone(),
        other => panic!("the core did not answer the metrics read with one Metrics reply: {other:?}"),
    }
}

/// The metrics rows as `(name, value word, error, parked_mib)` - the four the
/// page reads; the load percent is the engine session's (12d), so it stays
/// `None` here and is not read.
fn metric_rows(driver: &mut Driver) -> Vec<(String, &'static str, Option<String>, Option<u64>)> {
    metrics(driver)
        .into_iter()
        .map(|row| (row.name, row.value.as_str(), row.error, row.parked_mib))
        .collect()
}

/// Python: tests/test_router.py::Page::test_the_page_posts_routes_and_reads_values_the_server_has
/// (adapted to the core read: the state word a loaded model carries; the HTTP
/// round trip that posts the load/unload routes and re-reads `/metrics` is the
/// server test of the same name).
#[test]
fn a_loaded_model_reads_loaded() {
    let mut driver = driver_off();
    let model = loaded(&mut driver, "A", cards(&[0]));
    let rows = metrics(&mut driver);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].name, "A");
    assert_eq!(rows[0].value, ModelValue::Loaded);
    assert_eq!(rows[0].error, None);
    assert_eq!(rows[0].parked_mib, None);
    // F3: the load percent is the engine session's own measure (12d), so the
    // core read answers none.
    assert_eq!(rows[0].progress_percent, None);
    // the resident stands; the row names it and nothing else.
    assert_eq!(driver.core().residents, vec![model]);
}

/// Python: tests/test_router.py::Page::test_the_page_posts_routes_and_reads_values_the_server_has
/// (adapted: the `unloaded` a cold replica reads; the same test's unload turns
/// a loaded model into this row).
#[test]
fn a_model_with_a_cold_replica_reads_unloaded() {
    let mut driver = driver_off();
    let model = driver.core().next_model();
    let replica = cold_replica(&mut driver, model, None);
    register_model(&mut driver, model, "A", vec![replica], false, Vec::new(), None);
    assert_eq!(
        metric_rows(&mut driver),
        vec![("A".to_string(), "unloaded", None, None)]
    );
}

/// Python: tests/test_router.py::Page - the `failed` state F3 keeps beside the
/// last load error: the row says `failed` and carries the reason, and the
/// `unloaded` word comes back once the error is gone (a later load cleared it).
#[test]
fn a_failed_model_reads_failed_with_its_error() {
    let mut driver = driver_off();
    let model = driver.core().next_model();
    let replica = cold_replica(&mut driver, model, None);
    register_model(&mut driver, model, "A", vec![replica], false, Vec::new(), None);
    driver
        .core_mut()
        .errors
        .insert(model, "the weights were corrupt".to_string());
    assert_eq!(
        metric_rows(&mut driver),
        vec![(
            "A".to_string(),
            "failed",
            Some("the weights were corrupt".to_string()),
            None
        )]
    );
    // F3: a resident engine outlives the error - the row says `loaded` and the
    // error no longer travels with it. A loaded engine stands on a counted
    // model (T13 step 9): with the option off the model is resident and shown,
    // so the books say so with it (invariant `OrphanResident`).
    driver.core_mut().replicas.get_mut(&replica).expect("the replica").state = ReplicaState::Resident {
        placement: None,
        generation: Generation(1),
        pid: Some(500),
        draining: None,
        drain_deadline: None,
    };
    driver.core_mut().residents.push(model);
    driver.core_mut().current = Some(model);
    assert_eq!(metric_rows(&mut driver), vec![("A".to_string(), "loaded", None, None)]);
}

/// Python: tests/test_router.py::Page - the `loading` word (T13): a load under
/// way reads loading, not unloaded.
#[test]
fn a_loading_model_reads_loading() {
    let mut driver = driver_off();
    let model = driver.core().next_model();
    let op = driver.core().next_op();
    let replica = replica_in_state(
        &mut driver,
        model,
        ReplicaState::Loading {
            op,
            placement: None,
            generation: Generation(1),
            pid: None,
            kind: LoadKind::Weights,
        },
    );
    let now = driver.now();
    driver.core_mut().ops.insert(
        op,
        Op {
            target: replica,
            kind: OpKind::Load,
            deadline: now + OP_DEADLINE,
        },
    );
    register_model(&mut driver, model, "A", vec![replica], false, Vec::new(), None);
    assert_eq!(metric_rows(&mut driver), vec![("A".to_string(), "loading", None, None)]);
}

/// Python: tests/test_router.py::Page + rule R3.2 - a model asleep in the
/// cache reads `parked` and its row carries the held MiB.
#[test]
fn a_parked_model_reads_parked_with_its_held_ram() {
    let mut driver = driver_off();
    let model = driver.core().next_model();
    let replica = replica_in_state(
        &mut driver,
        model,
        ReplicaState::Parked {
            placement: None,
            generation: Generation(1),
            held_mib: 6_400,
        },
    );
    register_model(&mut driver, model, "A", vec![replica], false, Vec::new(), None);
    assert_eq!(
        metric_rows(&mut driver),
        vec![("A".to_string(), "parked", None, Some(6_400))]
    );
}

/// Python: tests/test_router.py::Page + rules F10/E2 - a model asleep outside
/// the cache reads `asleep` with its held MiB; a park in flight still reads
/// `loaded` (S7: the engine is resident until the park ends).
#[test]
fn an_asleep_model_reads_asleep_and_a_park_in_flight_reads_loaded() {
    let mut driver = driver_off();
    let model = driver.core().next_model();
    let replica = replica_in_state(
        &mut driver,
        model,
        ReplicaState::Asleep {
            external: false,
            placement: None,
            generation: Generation(1),
            held_mib: 5_120,
        },
    );
    register_model(&mut driver, model, "A", vec![replica], false, Vec::new(), None);
    assert_eq!(
        metric_rows(&mut driver),
        vec![("A".to_string(), "asleep", None, Some(5_120))]
    );
    let generation = Generation(2);
    let park = driver.core().next_op();
    let now = driver.now();
    driver.core_mut().ops.insert(
        park,
        Op {
            target: replica,
            kind: OpKind::Park,
            deadline: now + OP_DEADLINE,
        },
    );
    driver.core_mut().replicas.get_mut(&replica).expect("the replica").state = ReplicaState::Parking {
        op: park,
        placement: None,
        generation,
    };
    assert_eq!(metric_rows(&mut driver), vec![("A".to_string(), "loaded", None, None)]);
}

// ------------------------------------------------------- the loading walk (F3, R3.3) ----

/// The one op the step's effects started, with its kind.
fn open_op(effects: &[Effect]) -> (flowtilla_router::core::types::OpId, OpKind) {
    effects
        .iter()
        .find_map(|effect| match effect {
            Effect::StartOp { op, kind, .. } => Some((*op, *kind)),
            Effect::Reply(_)
            | Effect::Kill { .. }
            | Effect::PersistRamNeeds
            | Effect::ReadRam
            | Effect::PidProbe { .. }
            | Effect::ApplyVramReserve { .. }
            | Effect::RequestAccounted { .. }
            | Effect::TotalsReset { .. }
            | Effect::Log { .. }
            | Effect::SwapNote(_) => None,
        })
        .expect("the step opened an op")
}

/// Python: tests/test_loading.py::Loading::test_wake_from_sleep_loads_through_the_same_state
/// adapted: the `/metrics` HTTP round trip is the `Event::Views(Views::Metrics)`
/// read, and `live.load.kind == "wake"` is the engine session's (task 12d); what
/// the row walks is the core's: `asleep` - `loading` (the wake is under way) -
/// `loaded`, the same state word a weights load shows.
#[test]
fn wake_from_sleep_loads_through_the_same_state() {
    let mut driver = driver_off();
    let model = loaded(&mut driver, "A", cards(&[0]));
    let replica = driver.core().models[&model].replicas[0];
    let generation = common::resident_generation(driver.core(), replica);
    // The idle sleep has checkpointed it: asleep, holding its state.
    driver.core_mut().replicas.get_mut(&replica).expect("the replica").state = ReplicaState::Asleep {
        external: false,
        placement: None,
        generation,
        held_mib: 5_120,
    };
    assert_eq!(
        metric_rows(&mut driver),
        vec![("A".to_string(), "asleep", None, Some(5_120))]
    );

    // A request for the sleeping engine queues - T7 asks for a Resident engine -
    // and the tick wakes it with no swap (F10).
    let turn = driver.join(model);
    assert!(driver.core().queue.contains(&turn), "the turn waits for its engine");
    let effects = driver.step(Event::Tick);
    let (wake, kind) = open_op(&effects);
    assert_eq!(kind, OpKind::WakeFromSleep, "the tick woke it, no swap");

    // The row reads `loading` while the wake runs: the same word a load shows.
    assert_eq!(metric_rows(&mut driver), vec![("A".to_string(), "loading", None, None)]);

    driver.complete_op(wake, Ok(OpResult::Done));
    assert_eq!(metric_rows(&mut driver), vec![("A".to_string(), "loaded", None, None)]);
    assert!(
        matches!(
            driver.core().turns[&turn].state,
            flowtilla_router::core::types::TurnState::Running { .. }
        ),
        "the wake's pass serves the turn that waited (T8): {:?}",
        driver.core().turns[&turn].state
    );
    driver.assert_invariants();
}

/// Python: tests/test_loading.py::Loading::test_reload_after_idle_unload_loads_through_the_same_state
/// adapted: the Python's `svc.unload()` is the single-model F10's direct call;
/// at the Core the unload is the `Event::Unload` transaction, and the row walks
/// the same words: `loaded` - `unloaded` - `loading` - `loaded`. The HTTP wait
/// of the reload's request is the grant below at the Core.
#[test]
fn reload_after_idle_unload_loads_through_the_same_state() {
    let mut driver = driver_off();
    let model = loaded(&mut driver, "A", cards(&[0]));
    assert_eq!(metric_rows(&mut driver), vec![("A".to_string(), "loaded", None, None)]);

    // F10's idle unload: the ending lands and nothing runs on the engine more.
    let effects = driver.step(Event::Unload(Unload {
        model,
        replica: None,
        idle_for: None,
        started_at: None,
    }));
    let (ending, kind) = open_op(&effects);
    assert_eq!(kind, OpKind::Unload, "the unload opened an ending");
    driver.complete_op(ending, Ok(OpResult::Done));
    assert_eq!(
        metric_rows(&mut driver),
        vec![("A".to_string(), "unloaded", None, None)]
    );

    // The next request loads it again, through the same state word.
    let turn = driver.join(model);
    let _ = &turn;
    let (load, kind) = driver
        .effects()
        .iter()
        .rev()
        .find_map(|effect| match effect {
            Effect::StartOp { op, kind, .. } => Some((*op, *kind)),
            Effect::Reply(_)
            | Effect::Kill { .. }
            | Effect::PersistRamNeeds
            | Effect::ReadRam
            | Effect::PidProbe { .. }
            | Effect::ApplyVramReserve { .. }
            | Effect::RequestAccounted { .. }
            | Effect::TotalsReset { .. }
            | Effect::Log { .. }
            | Effect::SwapNote(_) => None,
        })
        .expect("the join opened the reload");
    assert_eq!(kind, OpKind::Load, "a cold engine loads");
    assert_eq!(metric_rows(&mut driver), vec![("A".to_string(), "loading", None, None)]);

    driver.complete_op(load, Ok(OpResult::Loaded { measured_mib: None }));
    assert_eq!(metric_rows(&mut driver), vec![("A".to_string(), "loaded", None, None)]);
    driver.assert_invariants();
}

// ------------------------------------------------------------- loads_done ----

/// The load op the effects opened, or a panic naming what they carry instead.
fn load_op(effects: &[Effect]) -> flowtilla_router::core::types::OpId {
    effects
        .iter()
        .find_map(|effect| match effect {
            Effect::StartOp {
                op, kind: OpKind::Load, ..
            } => Some(*op),
            Effect::StartOp { .. }
            | Effect::Reply(_)
            | Effect::Kill { .. }
            | Effect::PersistRamNeeds
            | Effect::ReadRam
            | Effect::PidProbe { .. }
            | Effect::ApplyVramReserve { .. }
            | Effect::RequestAccounted { .. }
            | Effect::TotalsReset { .. }
            | Effect::Log { .. }
            | Effect::SwapNote(_) => None,
        })
        .expect("the join opened a load")
}

/// A cold `A` on the books, its join's load answered `result` (the two shapes
/// the loads_done tests drive: the answer a finished load gives and the one a
/// failed load gives). Returns the model.
fn joined_load(driver: &mut Driver, result: Result<OpResult, Outcome>) -> ModelId {
    let model = driver.core().next_model();
    let replica = cold_replica(driver, model, cards(&[0]));
    register_model(driver, model, "A", vec![replica], false, Vec::new(), None);
    let mark = driver.mark();
    driver.join(model);
    let load = load_op(driver.effects_since(mark));
    driver.complete_op(load, result);
    model
}

/// The eager start-up load's other reading of a standing row (the 2026-12-19
/// failure): a re-place can unload the model the moment a load ends, so the
/// poll's `unloaded` row may miss the `loaded` between its beats. The model's
/// book counts every load that ended well, and the row carries the count, so
/// a finished load stands even where the state word no longer does.
#[test]
fn a_successful_load_counts_in_loads_done_and_the_metrics_row_carries_it() {
    let mut driver = driver_off();
    let model = joined_load(&mut driver, Ok(OpResult::Loaded { measured_mib: None }));
    assert_eq!(
        driver.core().models.get(&model).expect("the model").loads_done,
        1,
        "the finished load is counted on the model"
    );
    let rows = metrics(&mut driver);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].name, "A");
    assert_eq!(rows[0].value, ModelValue::Loaded);
    assert_eq!(rows[0].loads_done, 1, "the row carries the count");
    driver.assert_invariants();
}

/// The same count stays at 0 where the load never ended well: a failed load is
/// no standing row, and the eager poll's `unloaded`-after-`loading` rule still
/// reads it as the boot failure it is (the rule the count must not touch).
#[test]
fn a_failed_load_leaves_loads_done_at_zero() {
    let mut driver = driver_off();
    let model = joined_load(
        &mut driver,
        Err(Outcome::EngineDied {
            message: "the engine exited before it was ready".to_string(),
        }),
    );
    assert_eq!(
        driver.core().models.get(&model).expect("the model").loads_done,
        0,
        "a failed load is counted nowhere"
    );
    let rows = metrics(&mut driver);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].name, "A");
    assert_eq!(rows[0].loads_done, 0, "the row carries no finished load");
    driver.assert_invariants();
}
