//! The RAM needs: the need per replica, the measurement result, the
//! `ram-needs.json` ledger and the logged estimate (`docs/plan.md` §6, task
//! 10a; rules R4.1, R4.3, R4.4, R4.5).
//!
//! Ported from `basalt-ram-room` `serve/tests/test_parking.py` at Core level:
//! a "request" is a [`Driver::join`], "the engine finished loading" is an
//! [`OpResult::Loaded`] the test reports through the `ram` seam that task 12a
//! wires into `schedule::on_op_done`, and the file itself is handled by the
//! pure functions of [`ram_store`] (the core does no file I/O).

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::unchecked_time_subtraction,
    clippy::unwrap_used
)]

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use flowtilla_hw::hardware::{CardReading, Snapshot};
use flowtilla_router::core::state::{Config, Model, Placement, Replica};
use flowtilla_router::core::types::{
    Card, Effect, Event, Generation, LoadKind, ModelId, Need, Op, OpId, OpKind, RamNeedKey, ReplicaId, ReplicaState,
};
use flowtilla_router::driver::Driver;
use flowtilla_router::{ram, ram_store};

// ------------------------------------------------------------- fixtures ----

/// A card reading with only its totals set.
fn card(nvml_index: Card, total_mib: u64) -> CardReading {
    CardReading {
        nvml_index,
        cuda_index: Some(nvml_index),
        total_mib: Some(total_mib),
        free_mib: Some(2_000),
        processes: Some(Vec::new()),
    }
}

/// A machine reading: these cards and this much available RAM.
fn snapshot(cards: Vec<CardReading>, available: Option<u64>) -> Snapshot {
    Snapshot {
        taken_at: std::time::Instant::now(),
        cards,
        available_ram_mib: available,
    }
}

/// A model with two placements, one replica on the first, the given pack size
/// and its own cards (the estimate and the need read these, R4.1, R4.5).
fn model_with_placements(
    driver: &mut Driver,
    name: &str,
    placements: &[Card],
    size_bytes: Option<u64>,
    own_cards: Option<Vec<Card>>,
) -> (ModelId, ReplicaId, Vec<flowtilla_router::core::types::PlacementId>) {
    let core = driver.core_mut();
    let model = core.next_model();
    let replica = core.next_replica();
    let ids: Vec<_> = placements.iter().map(|_| core.next_placement()).collect();
    for (placement, nvml) in ids.iter().zip(placements) {
        core.placements.insert(
            *placement,
            Placement {
                group: 0,
                cards: Some(BTreeSet::from([*nvml])),
                gpu_mode: None,
            },
        );
    }
    core.replicas.insert(
        replica,
        Replica {
            model,
            state: ReplicaState::Cold,
            ram_need: Need::Unmeasured,
            size_bytes,
            cards: own_cards.map(|cards| cards.into_iter().collect()),
        },
    );
    core.models.insert(
        model,
        Model {
            active: ids.first().copied(),
            ..Model::new(name.to_string(), vec![replica], ids.clone())
        },
    );
    (model, replica, ids)
}

/// A model with no placements (a plain single-card model), loaded on no card.
fn model_plain(
    driver: &mut Driver,
    name: &str,
    size_bytes: Option<u64>,
    own_cards: Option<Vec<Card>>,
) -> (ModelId, ReplicaId) {
    let (model, replica, _) = model_with_placements(driver, name, &[], size_bytes, own_cards);
    driver.core_mut().models.get_mut(&model).expect("the model").active = None;
    (model, replica)
}

/// Put `replica` into the state a finished weights load leaves it in
/// (resident on its active placement) and record it in the books the way the
/// registry would.
fn make_resident(driver: &mut Driver, model: ModelId, replica: ReplicaId) {
    let core = driver.core_mut();
    let generation = core.next_generation();
    let active = core.models.get(&model).and_then(|entry| entry.active);
    core.replicas.get_mut(&replica).expect("the replica").state = ReplicaState::Resident {
        placement: active,
        generation,
        pid: Some(100),
        draining: None,
        drain_deadline: None,
    };
    core.residents.push(model);
}

/// Put `replica` into `Loading` with a live op of `kind`: the state a weights
/// load (or a wake) is under way in (R4.6 step 1).
fn make_loading(driver: &mut Driver, replica: ReplicaId, kind: LoadKind) -> OpId {
    let deadline = driver.now() + Duration::from_secs(3600);
    let core = driver.core_mut();
    let op = core.next_op();
    let generation = core.next_generation();
    // Both a weights load and a wake are the swap's `Load`: a wake is a `Load`
    // under `LoadKind::Wake` (R4.2), and there is no separate wake op kind any
    // more (task A9). The RAM guard reads the state's `LoadKind`, never refusing
    // a wake (R4.2) exactly as it never refused the old `OpKind::Wake`.
    core.ops.insert(
        op,
        Op {
            target: replica,
            kind: OpKind::Load,
            deadline,
        },
    );
    core.replicas.get_mut(&replica).expect("the replica").state = ReplicaState::Loading {
        op,
        placement: None,
        generation,
        pid: None,
        kind,
    };
    op
}

/// A ledger key as the actor would build it from a load's pack (R4.4).
fn key(pack: &str, size_bytes: u64, cards: &[Card], words: &[&str]) -> RamNeedKey {
    let words: Vec<String> = words.iter().map(|word| (*word).to_string()).collect();
    ram_store::ledger_key(pack, size_bytes, &cards.iter().copied().collect(), &words)
}

fn words(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| (*item).to_string()).collect()
}

/// The one `Log` line out of `effects`, or the whole list as a panic message.
fn only_log(effects: &[Effect]) -> String {
    match effects {
        [Effect::Log { line }] => line.clone(),
        other => panic!("expected exactly one log line, got {other:?}"),
    }
}

// --------------------------------------- the ledger file, pure ram_store ----

/// Python: adapted: `tests/test_parking.py::MakeRoom::test_measured_needs_are_kept_across_restarts_and_a_corrupt_file_falls_back_to_the_estimate`
/// (the written record: pack, size, cards, flags, need). Pure `ram_store`:
/// the file itself is read and written by task 12a.
#[test]
fn the_ram_needs_file_round_trips_sorted_by_pack_size_cards_and_flags() {
    // R4.4 write: sorted by (pack, size, sorted cards, flags), `indent=2`.
    let mut ledger: BTreeMap<RamNeedKey, u64> = BTreeMap::new();
    ledger.insert(key("/packs/b.basalt", 200, &[1, 0], &["--b"]), 70);
    ledger.insert(key("/packs/a.basalt", 300, &[0], &["--z"]), 10);
    ledger.insert(key("/packs/a.basalt", 100, &[3, 1], &["--a"]), 50);
    let text = ram_store::serialize_ledger(&ledger);
    // `json.dump(records, f, indent=2)`: two-space indent, no trailing newline.
    assert!(text.starts_with("[\n  {\n"), "{text}");
    assert!(text.ends_with("\n]"), "{text}");
    // The fields appear in the Python's order inside a record.
    let pack_at = text.find("\"pack\"").expect("a pack field");
    let size_at = text.find("\"size_bytes\"").expect("a size field");
    let cards_at = text.find("\"cards\"").expect("a cards field");
    let flags_at = text.find("\"flags\"").expect("a flags field");
    let need_at = text.find("\"need_mib\"").expect("a need field");
    assert!(
        pack_at < size_at && size_at < cards_at && cards_at < flags_at && flags_at < need_at,
        "{text}"
    );
    // The records are sorted by pack, then size, then cards: a, 100; a, 300; b, 200.
    let a100 = text.find("/packs/a.basalt").expect("the first pack");
    let a300 = text.rfind("/packs/a.basalt").expect("the second pack");
    let b200 = text.find("/packs/b.basalt").expect("the third pack");
    assert!(a100 < a300 && a300 < b200, "{text}");
    // The five fields per record, the cards sorted.
    assert!(text.contains("\"size_bytes\": 100"), "{text}");
    assert!(text.contains("\"need_mib\": 50"), "{text}");
    assert!(text.contains("\"cards\": [\n      1,\n      3\n    ]"), "{text}");
    // A table parsed back from the text is the table that was written.
    let parsed = ram_store::parse_ledger("/x/ram-needs.json", &text);
    assert!(!parsed.corrupt, "{text}");
    assert_eq!(parsed.ledger, ledger);
}

/// Python: adapted: `tests/test_parking.py::MakeRoom::test_measured_needs_are_kept_across_restarts_and_a_corrupt_file_falls_back_to_the_estimate`
/// (the broken file: `not json` -> ignored with one warning; "every model
/// starts unmeasured"). Pure `ram_store`.
#[test]
fn a_file_that_is_not_a_list_is_corrupt_and_every_model_starts_unmeasured() {
    // R4.4 read: not JSON, or not a list -> {} and one warning line.
    for broken in ["not json", "{not a list}", "[]x"] {
        let parsed = ram_store::parse_ledger("/x/ram-needs.json", broken);
        assert!(parsed.ledger.is_empty(), "{broken}");
        assert!(parsed.corrupt, "{broken}");
    }
    // A valid empty list is a written-empty file, not a corrupt one (and a
    // missing file is the actor's "first start", also silent). A list whose
    // entries are no records reads empty without a warning too.
    for quiet in ["[]", "[1, 2]"] {
        let parsed = ram_store::parse_ledger("/x/ram-needs.json", quiet);
        assert!(!parsed.corrupt, "{quiet}");
        assert!(parsed.ledger.is_empty(), "{quiet}");
    }
}

/// Python: adapted: `serve/router.py` `_read_ram_needs`' record loop (the rule
/// R4.4 reading): a record that does not fit is skipped, the rest are kept.
/// Pure `ram_store`.
#[test]
fn records_that_do_not_fit_are_skipped() {
    // R4.4 read: pack a non-empty str, size an int >= 0, need an int >= 1,
    // flags a non-empty str, cards a list of ints >= 0; bools are rejected.
    let text = r#"[
        {"pack": "", "size_bytes": 0, "cards": [0], "flags": "f", "need_mib": 5},
        {"pack": "/p", "size_bytes": -1, "cards": [0], "flags": "f", "need_mib": 5},
        {"pack": "/p", "size_bytes": 0, "cards": [0], "flags": "", "need_mib": 5},
        {"pack": "/p", "size_bytes": 0, "cards": [0], "flags": "f", "need_mib": 0},
        {"pack": "/p", "size_bytes": 0, "cards": [true], "flags": "f", "need_mib": 5},
        {"pack": "/p", "size_bytes": true, "cards": [0], "flags": "f", "need_mib": 5},
        {"pack": "/p", "size_bytes": 0, "cards": [-1], "flags": "f", "need_mib": 5},
        {"pack": 3, "size_bytes": 0, "cards": [0], "flags": "f", "need_mib": 5},
        {"pack": "/p", "size_bytes": 0, "flags": "f", "need_mib": 5},
        "not a dict",
        {"pack": "/p", "size_bytes": 0, "cards": [0], "flags": "f", "need_mib": 5}
    ]"#;
    let parsed = ram_store::parse_ledger("/x/ram-needs.json", text);
    assert!(!parsed.corrupt);
    assert_eq!(parsed.ledger.len(), 1, "{:?}", parsed.ledger);
    let only = parsed.ledger.keys().next().expect("the one record");
    assert_eq!(only.pack, "/p");
    assert_eq!(parsed.ledger[only], 5);
}

/// Python: adapted: `serve/router.py` `_save_need` (rule R4.4): save only when
/// the value grows; an equal or smaller need writes nothing. Pure `ram_store`.
#[test]
fn a_saved_need_is_written_only_when_it_grows() {
    let k = key("/p", 10, &[0], &["--f"]);
    let mut ledger: BTreeMap<RamNeedKey, u64> = BTreeMap::new();
    assert!(
        ram_store::remember_ledger(&mut ledger, &k, 100),
        "a new need is written"
    );
    assert!(
        !ram_store::remember_ledger(&mut ledger, &k, 100),
        "an equal need writes nothing"
    );
    assert!(
        !ram_store::remember_ledger(&mut ledger, &k, 60),
        "a smaller need writes nothing"
    );
    assert_eq!(ledger[&k], 100, "the smaller need did not lower the saved one");
    assert!(
        ram_store::remember_ledger(&mut ledger, &k, 130),
        "a bigger need is written"
    );
    assert_eq!(ledger[&k], 130);
}

/// Python: `tests/test_parking.py::MakeRoom::test_a_changed_launch_flag_is_a_new_key_and_the_pack_is_keyed_by_its_real_path`
/// adapted: at Core level the pack is the realpath the actor read (a symlink
/// is canonicalised before the key is built); what the core pins is the flags
/// half of the key: the same launch words are the same key, a changed flag is
/// a new one.
#[test]
fn a_changed_launch_flag_is_a_new_key() {
    let cards: Vec<Card> = vec![0];
    let before = key("/p/A.basalt", 1024, &cards, &["--resident-experts"]);
    let same = key("/p/A.basalt", 1024, &cards, &["--resident-experts"]);
    let changed = key("/p/A.basalt", 1024, &cards, &["--no-resident-experts"]);
    assert_eq!(before, same, "the same launch words are the same key");
    assert_ne!(before.flags, changed.flags, "a changed flag is a new key");
    assert_eq!(before.pack, changed.pack);
    // A pack file of the same content under two names keeps two keys here;
    // merging them is the actor's realpath (12a).
    // A changed size or card set is a different load too (R4.4).
    assert_ne!(key("/p", 1025, &cards, &["--f"]), key("/p", 1024, &cards, &["--f"]));
    assert_ne!(key("/p", 1024, &[1], &["--f"]), key("/p", 1024, &[0], &["--f"]));
    // The cards sort into the key.
    assert_eq!(key("/p", 1, &[3, 1], &["--f"]), key("/p", 1, &[1, 3], &["--f"]));
}

/// Python: adapted: rule R4.4's key `flags` = the first 12 hex of
/// `sha256(repr(list(engine.spawn[1])))`; the pinned digests were computed
/// with the Python (`logs/tmp/flags_vectors.txt`). Pure `ram_store`.
#[test]
fn the_flags_hash_matches_the_python_hash_of_the_launch_word_repr() {
    assert_eq!(ram_store::flags_hash(&words(&[])), "4f53cda18c2b");
    assert_eq!(ram_store::flags_hash(&words(&["--resident-experts"])), "e715d243bfe4");
    assert_eq!(ram_store::flags_hash(&words(&["--a", "-b", "--c=1"])), "a27d73152449");
    assert_eq!(ram_store::flags_hash(&words(&["it's"])), "15522db5ef12");
    assert_eq!(ram_store::flags_hash(&words(&["--flag=va\"lue"])), "0c8b3e49c958");
    assert_eq!(ram_store::flags_hash(&words(&["-a", "--long", "x y"])), "a73732fa932a");
    // A quote and a backslash: `["--it's", 'back\\slash']` (logs/tmp/flags_vector_quote.txt).
    assert_eq!(
        ram_store::flags_hash(&words(&["--it's", "back\\slash"])),
        "0c6fc76c3e83"
    );
}

// ------------------------------------------------------- the RAM guard core ----

/// Python: `tests/test_parking.py::Parking::test_a_load_remembers_the_most_ram_a_model_needs`
/// adapted: at Core level the engine's measurement is the `Loaded` number the
/// actor reports (R4.3); the order of the starts is the order of the reports.
#[test]
fn a_load_remembers_the_most_ram_a_model_needs() {
    let mut driver = Driver::new(Config::default());
    let (model, replica) = model_plain(&mut driver, "A", None, None);
    make_resident(&mut driver, model, replica);
    // The first load measured 50000.
    let effects = ram::on_load_measured(driver.core_mut(), replica, Some(50_000));
    assert!(effects.is_empty(), "{effects:?}");
    assert_eq!(driver.core().replicas[&replica].ram_need, Need::Scalar(50_000));
    // A smaller reading must not lower the remembered need (R4.1).
    let effects = ram::on_load_measured(driver.core_mut(), replica, Some(40_000));
    assert!(effects.is_empty(), "{effects:?}");
    assert_eq!(driver.core().replicas[&replica].ram_need, Need::Scalar(50_000));
    assert_eq!(ram::measured_need(driver.core(), replica), Some(50_000));
    // The bigger one raises it.
    ram::on_load_measured(driver.core_mut(), replica, Some(60_000));
    assert_eq!(ram::measured_need(driver.core(), replica), Some(60_000));
    driver.step(Event::Tick);
}

/// Python: `tests/test_parking.py::Parking::test_a_load_with_an_engine_that_cannot_measure_its_ram_still_succeeds`
/// adapted: "cannot measure" is the `None` the actor's `Loaded` carries
/// (R4.3); the load's success itself is `schedule`'s (5a).
#[test]
fn a_load_with_an_engine_that_cannot_measure_its_ram_still_succeeds() {
    let mut driver = Driver::new(Config::default());
    let (model, replica) = model_plain(&mut driver, "A", None, None);
    make_resident(&mut driver, model, replica);
    let effects = ram::on_load_measured(driver.core_mut(), replica, None);
    assert!(effects.is_empty(), "{effects:?}");
    assert_eq!(driver.core().replicas[&replica].ram_need, Need::Unmeasured);
    assert_eq!(ram::measured_need(driver.core(), replica), None);
    driver.step(Event::Tick);
}

/// Python: `tests/test_parking.py::MakeRoom::test_a_placed_model_makes_room_for_the_need_of_the_placement_it_loads_on`
/// adapted: the need bookkeeping of that test (its final `ram_need_mib`
/// dict, and the per-placement reading that refuses or fits); the room making
/// itself is task 10b.
#[test]
fn a_placed_model_remembers_the_need_of_the_placement_it_loads_on() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, placements) = model_with_placements(&mut driver, "D", &[0, 1], None, None);
    make_resident(&mut driver, model, replica);
    let (p0, p1) = (placements[0], placements[1]);
    // D loads on its first placement and measures it.
    ram::on_load_measured(driver.core_mut(), replica, Some(3_000));
    // ... and on the second one, and measures that too.
    driver.core_mut().models.get_mut(&model).expect("the model").active = Some(p1);
    driver.core_mut().replicas.get_mut(&replica).expect("the replica").state = ReplicaState::Resident {
        placement: Some(p1),
        generation: Generation(1),
        pid: Some(100),
        draining: None,
        drain_deadline: None,
    };
    ram::on_load_measured(driver.core_mut(), replica, Some(40_000));
    let expected = Need::PerPlacement(BTreeMap::from([(p0, 3_000u64), (p1, 40_000u64)]));
    assert_eq!(driver.core().replicas[&replica].ram_need, expected);
    // The need read is the active placement's: 40000 does not fit in 8000 and
    // 3000 does - the choice the room maker of 10b will make on this number.
    assert_eq!(ram::measured_need(driver.core(), replica), Some(40_000));
    driver.core_mut().models.get_mut(&model).expect("the model").active = Some(p0);
    driver.core_mut().replicas.get_mut(&replica).expect("the replica").state = ReplicaState::Resident {
        placement: Some(p0),
        generation: Generation(1),
        pid: Some(100),
        draining: None,
        drain_deadline: None,
    };
    assert_eq!(ram::measured_need(driver.core(), replica), Some(3_000));
    // Remembering again on the first placement keeps its maximum.
    ram::on_load_measured(driver.core_mut(), replica, Some(2_500));
    assert_eq!(ram::measured_need(driver.core(), replica), Some(3_000));
    driver.step(Event::Tick);
}

/// Python: adapted: `tests/test_parking.py::MakeRoom::test_measured_needs_are_kept_across_restarts_and_a_corrupt_file_falls_back_to_the_estimate`
/// (the `_save_need` half: the measured need reaches the file, and only when
/// it grows). The core emits `PersistRamNeeds`; task 12a writes the text and
/// reports a failure back.
#[test]
fn a_measured_need_is_saved_to_the_ledger_and_written_out_once() {
    let mut driver = Driver::new(Config::default());
    let (model, replica) = model_plain(&mut driver, "D", Some(190_000 << 20), Some(vec![0]));
    make_resident(&mut driver, model, replica);
    let k = key("/packs/D.basalt", 190_000 << 20, &[0], &["--resident-experts"]);
    // Nothing is measured yet: there is nothing to save.
    let effects = ram::save_measured_need(driver.core_mut(), replica, &k);
    assert!(effects.is_empty(), "{effects:?}");
    ram::on_load_measured(driver.core_mut(), replica, Some(3_000));
    let effects = ram::save_measured_need(driver.core_mut(), replica, &k);
    assert_eq!(effects, vec![Effect::PersistRamNeeds]);
    assert_eq!(ram::saved_need(driver.core(), &k), Some(3_000));
    // The same measurement again: the file does not change, nothing is asked.
    let effects = ram::save_measured_need(driver.core_mut(), replica, &k);
    assert!(effects.is_empty(), "{effects:?}");
    // A bigger one grows the ledger and asks again.
    ram::on_load_measured(driver.core_mut(), replica, Some(4_000));
    let effects = ram::save_measured_need(driver.core_mut(), replica, &k);
    assert_eq!(effects, vec![Effect::PersistRamNeeds]);
    assert_eq!(ram::saved_need(driver.core(), &k), Some(4_000));
    driver.step(Event::Tick);
}

/// Python: `tests/test_parking.py::OneModelSaved::test_a_saved_need_that_does_not_fit_refuses_the_load_and_never_starts_the_engine`
/// adapted: the ledger half - a previous start's saved need is read at init
/// and is a need like a measured one; the refusal that follows is task 10b's
/// `_make_room`, and "the engine never starts" is its effect.
#[test]
fn a_saved_need_is_read_at_start_and_is_a_need_like_a_measured_one() {
    // R4.4 read at init: the file's records fill the ledger's slots.
    let mut driver = Driver::new(Config::default());
    let k = key("/tmp/x/A.basalt", 1024, &[0], &["--resident-experts"]);
    let text = ram_store::serialize_ledger(&BTreeMap::from([(k.clone(), 1_000_000_000u64)]));
    let effects = ram::load_ledger(driver.core_mut(), "/tmp/x/ram-needs.json", &text);
    assert!(effects.is_empty(), "{effects:?}");
    assert_eq!(ram::saved_need(driver.core(), &k), Some(1_000_000_000));
    // An empty file says nothing and warns nothing (a missing file is the
    // actor's first start).
    let mut second = Driver::new(Config::default());
    let effects = ram::load_ledger(second.core_mut(), "/tmp/x/ram-needs.json", "[]");
    assert!(effects.is_empty(), "{effects:?}");
    assert_eq!(ram::saved_need(second.core(), &k), None);
    driver.step(Event::Tick);
}

/// Python: `tests/test_parking.py::MakeRoom::test_measured_needs_are_kept_across_restarts_and_a_corrupt_file_falls_back_to_the_estimate`
/// adapted: the corrupt-file half: the file is ignored with one warning line,
/// the model starts unmeasured - and an unmeasured load is not refused, it
/// just logs the estimate (R4.5). The `RamShort` of the same Python test is
/// task 10b.
#[test]
fn a_corrupt_file_falls_back_to_the_estimate() {
    let mut driver = Driver::new(Config::default());
    let (_model, replica) = model_plain(&mut driver, "D", Some(190_000 << 20), Some(vec![0]));
    // The broken file: ignored with the warning, every model starts unmeasured.
    let effects = ram::load_ledger(driver.core_mut(), "/tmp/x/ram-needs.json", "not json");
    assert_eq!(
        only_log(&effects),
        "warning: RAM needs file /tmp/x/ram-needs.json not read (corrupt): every model starts unmeasured"
    );
    assert!(driver.core().ram_needs.ledger.is_empty());
    // The load is checked and proceeds: the estimate is a logged figure.
    make_loading(&mut driver, replica, LoadKind::Weights);
    let effects = driver.step(Event::Hw(snapshot(vec![card(0, 98_000)], Some(80_000))));
    assert_eq!(
        only_log(&effects),
        "D: RAM need not measured yet (pack minus VRAM suggests ~92000 MiB); this load measures it"
    );
}

/// Python: `tests/test_parking.py::MakeRoom::test_the_first_load_is_not_refused_on_an_estimate_and_measures_its_need`
/// adapted: the refusal machinery is task 10b's; what is pinned here is
/// R4.5's half: the first unmeasured load logs the estimate and the only
/// effect is that line - nothing refuses - and the load's measurement is what
/// becomes the need.
#[test]
fn the_first_load_is_not_refused_on_an_estimate_and_measures_its_need() {
    let mut driver = Driver::new(Config::default());
    // The estimate is 190000 - 98000 = 92000 (the cards' TOTAL VRAM, R4.5).
    let (_model, replica) = model_plain(&mut driver, "D", Some(190_000 << 20), Some(vec![0]));
    make_loading(&mut driver, replica, LoadKind::Weights);
    let effects = driver.step(Event::Hw(snapshot(vec![card(0, 98_000)], Some(80_000))));
    // An estimate never refuses: the only effect is the logged line.
    assert_eq!(
        only_log(&effects),
        "D: RAM need not measured yet (pack minus VRAM suggests ~92000 MiB); this load measures it"
    );
    // ... and the load measures its need (the `Loaded` number, R4.3).
    driver.core_mut().replicas.get_mut(&replica).expect("the replica").state = ReplicaState::Resident {
        placement: None,
        generation: Generation(2),
        pid: Some(100),
        draining: None,
        drain_deadline: None,
    };
    ram::on_load_measured(driver.core_mut(), replica, Some(3_000));
    assert_eq!(ram::measured_need(driver.core(), replica), Some(3_000));
}

/// Python: `tests/test_parking.py::MakeRoom::test_a_stale_free_vram_reading_right_after_a_swap_does_not_refuse_a_load_that_fits`
/// adapted: the estimate subtracts the cards' TOTAL VRAM, never the free one
/// (R4.5): with 98000 total and a stale 2000 free the logged figure is still
/// ~92000, and no effect refuses or evicts anything.
#[test]
fn a_stale_free_vram_reading_right_after_a_swap_does_not_refuse_a_load_that_fits() {
    let mut driver = Driver::new(Config::default());
    let (_model, replica) = model_plain(&mut driver, "D", Some(190_000 << 20), Some(vec![0]));
    make_loading(&mut driver, replica, LoadKind::Weights);
    let mut reading = snapshot(vec![card(0, 98_000)], Some(100_000));
    reading.cards[0].free_mib = Some(2_000); // stale: the swap's memory still shows as used
    let effects = driver.step(Event::Hw(reading));
    assert_eq!(
        only_log(&effects),
        "D: RAM need not measured yet (pack minus VRAM suggests ~92000 MiB); this load measures it"
    );
}

/// P6.14 (no Python counterpart: the Python's `_make_room` runs once per load, the core's machine
/// reading about once a second): a weights load logs its estimate on the first reading only, and
/// the next load of the same replica (a fresh generation) logs it once more.
#[test]
fn an_unmeasured_load_logs_its_estimate_once_per_load() {
    let mut driver = Driver::new(Config::default());
    let (_model, replica) = model_plain(&mut driver, "D", Some(190_000 << 20), Some(vec![0]));
    let line = "D: RAM need not measured yet (pack minus VRAM suggests ~92000 MiB); this load measures it";
    let first = make_loading(&mut driver, replica, LoadKind::Weights);
    let effects = driver.step(Event::Hw(snapshot(vec![card(0, 98_000)], Some(80_000))));
    assert_eq!(only_log(&effects), line);
    // The live restart of 2026-12-25 read the machine 36 more times during one load.
    for _ in 0..36 {
        let effects = driver.step(Event::Hw(snapshot(vec![card(0, 98_000)], Some(80_000))));
        assert!(effects.is_empty(), "{effects:?}");
    }
    // The first load is over (its op answered); the next one starts under a fresh generation.
    driver.core_mut().ops.remove(&first);
    make_loading(&mut driver, replica, LoadKind::Weights);
    let effects = driver.step(Event::Hw(snapshot(vec![card(0, 98_000)], Some(80_000))));
    assert_eq!(only_log(&effects), line);
}

/// P6.14 (no Python counterpart for the line): a load whose need a previous start saved under its
/// key is not estimated; it logs the saved need it is checked against, once per load.
#[test]
fn a_load_with_a_saved_need_logs_that_need_once_and_no_estimate() {
    let mut driver = Driver::new(Config::default());
    let (model, replica) = model_plain(&mut driver, "D", Some(190_000 << 20), Some(vec![0]));
    {
        let entry = driver.core_mut().models.get_mut(&model).expect("the model");
        entry.pack = Some("/packs/D.basalt".to_string());
        entry.flags = Some(words(&["--resident-experts"]));
    }
    let k = key("/packs/D.basalt", 190_000 << 20, &[0], &["--resident-experts"]);
    driver.core_mut().ram_needs.ledger.insert(k, 117_850);
    make_loading(&mut driver, replica, LoadKind::Weights);
    let effects = driver.step(Event::Hw(snapshot(vec![card(0, 98_000)], Some(200_000))));
    assert_eq!(
        only_log(&effects),
        "D: RAM need ~117850 MiB read from the saved needs; this load is checked against it"
    );
    let effects = driver.step(Event::Hw(snapshot(vec![card(0, 98_000)], Some(200_000))));
    assert!(effects.is_empty(), "{effects:?}");
}

/// Python: `tests/test_parking.py::MakeRoom::test_a_wake_is_never_refused_for_ram`
/// adapted: a wake is not a weights load (R4.2): an unmeasured replica whose
/// engine is waking adds no need and logs no estimate, whatever the RAM
/// reads say. The refusal half of the Python test is task 10b's decision.
#[test]
fn a_wake_is_never_refused_for_ram() {
    let mut driver = Driver::new(Config::default());
    let (_model, replica) = model_plain(&mut driver, "A", Some(190_000 << 20), Some(vec![0]));
    make_loading(&mut driver, replica, LoadKind::Wake);
    let effects = driver.step(Event::Hw(snapshot(vec![card(0, 80_000)], Some(1_000))));
    // Nothing is checked for a wake: no estimate, no need, no refusal.
    assert!(effects.is_empty(), "{effects:?}");
    assert_eq!(ram::measured_need(driver.core(), replica), None);
}

/// Python: adapted: rule R4.4's `_save_need` catch: "a file that will not
/// write only warns" - the failure comes back as `PersistFailed` and produces
/// one log line, nothing else (the load it followed already succeeded).
#[test]
fn a_needs_file_that_will_not_write_only_warns() {
    let mut driver = Driver::new(Config::default());
    let before = driver.mark();
    let effects = driver.step(Event::PersistFailed {
        reason: "disk full".to_string(),
    });
    assert_eq!(only_log(&effects), "warning: saving the RAM needs failed (disk full)");
    // The ledger and the needs stay as they were: a failed write loses nothing.
    assert!(driver.core().ram_needs.ledger.is_empty());
    assert_eq!(driver.effects_since(before).len(), 1);
}

/// Python: adapted: the estimate inputs of R4.5 are strict: no pack size, no
/// cards, or a card the reading does not know -> no estimate and no line; a
/// pack smaller than the cards' VRAM estimates 0. Pure-ish core reading.
#[test]
fn an_estimate_is_made_only_from_readable_inputs() {
    let mut driver = Driver::new(Config::default());
    let (_model, replica) = model_plain(&mut driver, "E", None, Some(vec![0]));
    let snap = snapshot(vec![card(0, 98_000)], Some(80_000));
    assert_eq!(ram::estimate_need(driver.core(), replica, &snap), None);
    driver
        .core_mut()
        .replicas
        .get_mut(&replica)
        .expect("the replica")
        .size_bytes = Some(50 << 20);
    assert_eq!(ram::estimate_need(driver.core(), replica, &snap), Some(0)); // floored at 0
    driver.core_mut().replicas.get_mut(&replica).expect("the replica").cards = None;
    assert_eq!(ram::estimate_need(driver.core(), replica, &snap), None); // unknown cards
    driver.core_mut().replicas.get_mut(&replica).expect("the replica").cards = Some(BTreeSet::from([7u32]));
    assert_eq!(ram::estimate_need(driver.core(), replica, &snap), None); // the card is unknown
                                                                         // A placed model's estimate uses its active placement's cards (R4.4).
    let (placed, placed_replica, _) = model_with_placements(&mut driver, "F", &[0], Some(150_000 << 20), None);
    make_resident(&mut driver, placed, placed_replica);
    assert_eq!(ram::estimate_need(driver.core(), placed_replica, &snap), Some(52_000));
    // An unmeasured replica that is not loading logs nothing.
    let effects = driver.step(Event::Hw(snapshot(vec![card(0, 98_000)], Some(80_000))));
    assert!(effects.is_empty(), "{effects:?}");
}

/// The estimate sums the cards' TOTAL VRAM without wrapping: a MiB figure that
/// wrapped would read as a small one and the estimate would claim room the
/// machine does not have, where a saturated one floors the estimate at 0 - the
/// safe side of a figure that is "a lower bound, a logged figure, never a
/// refusal" (rule R4.5).
///
/// Python: adapted: `_estimate_need` (`serve/router.py`) sums the cards' total
/// VRAM. The figures are past what any machine has, so what is pinned is the
/// bound of the sum and not a reading NVML could give.
#[test]
fn an_estimate_sums_the_cards_total_vram_without_wrapping() {
    let mut driver = Driver::new(Config::default());
    let (_model, replica) = model_plain(&mut driver, "G", Some(150_000 << 20), Some(vec![0, 1]));
    let snap = snapshot(vec![card(0, u64::MAX), card(1, 1)], Some(80_000));
    assert_eq!(
        ram::estimate_need(driver.core(), replica, &snap),
        Some(0),
        "the sum saturated, so the estimate is floored at 0 instead of claiming the whole pack"
    );
}
