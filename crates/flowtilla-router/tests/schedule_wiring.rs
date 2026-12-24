//! The schedule's wiring to the card choice and the RAM guard (task M-B1 item
//! 4): the worker pass refuses a head with nowhere to load (R1.10/F6), places it
//! before the swap opens its load (R1.8/S1), and a load's answer moves the
//! round-robin, ends the pick and remembers the measured need (R1.6/R1.9/R4.3).
//!
//! The swap's own phases are task 5b's, so a test that needs one past "the load's
//! answer was applied" stops there.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::unwrap_used
)]

use std::collections::{BTreeMap, BTreeSet};

use flowtilla_hw::hardware::{CardReading, GpuProcess, Snapshot};
use flowtilla_router::core::state::{Config, Model, Placement, Replica};
use flowtilla_router::core::types::{
    Effect, Event, ModelId, Need, OpId, OpKind, OpResult, Outcome, PlacementId, ReplicaId, ReplicaState, Reply,
    TurnState,
};
use flowtilla_router::driver::Driver;
use flowtilla_router::{ram, ram_store};

/// A GiB in MiB, as the Python's `10 * 1024` figures read.
const GIB: u64 = 1024;

/// What a card has free where the test does not care.
const FREE_MIB: u64 = 40 * GIB;

/// The total of a card, which the choice does not read (R1.3 reads the free MiB).
const TOTAL_MIB: u64 = 80 * GIB;

/// The pid of an outside process the Python's `taken` puts on a card.
const OUTSIDE_PID: u32 = 4242;

/// One card of a reading: its index, its free MiB, and its `(pid, MiB)` rows.
type Sample = (u32, u64, &'static [(u32, u64)]);

/// A model with one replica and one placement per card set of `cards`, all in
/// group 0, so the round-robin turns within the group (R1.6).
fn placed(driver: &mut Driver, name: &str, cards: &[&[u32]]) -> (ModelId, ReplicaId, Vec<PlacementId>) {
    let core = driver.core_mut();
    let model = core.next_model();
    let replica = core.next_replica();
    core.replicas.insert(
        replica,
        Replica {
            model,
            state: ReplicaState::Cold,
            ram_need: Need::Unmeasured,
            size_bytes: None,
            cards: None,
        },
    );
    let placements: Vec<PlacementId> = cards
        .iter()
        .map(|set| {
            let placement = core.next_placement();
            core.placements.insert(
                placement,
                Placement {
                    group: 0,
                    cards: Some(set.iter().copied().collect()),
                    gpu_mode: None,
                },
            );
            placement
        })
        .collect();
    core.models
        .insert(model, Model::new(name.to_string(), vec![replica], placements.clone()));
    (model, replica, placements)
}

/// A reading of the machine: each card at `free` MiB with `rows` (pid, MiB)
/// processes on it, sent as the `Hw` event the sampler sends (R1.2, R1.3).
fn sample(driver: &mut Driver, cards: &[Sample]) {
    let snapshot = Snapshot {
        taken_at: driver.now(),
        cards: cards
            .iter()
            .map(|(card, free, rows)| CardReading {
                nvml_index: *card,
                cuda_index: Some(*card),
                total_mib: Some(TOTAL_MIB),
                free_mib: Some(*free),
                processes: Some(
                    rows.iter()
                        .map(|&(pid, mib)| GpuProcess {
                            pid,
                            used_mib: Some(mib),
                        })
                        .collect(),
                ),
            })
            .collect(),
        available_ram_mib: Some(64 * 1024),
    };
    driver.step(Event::Hw(snapshot));
}

/// The `Load` op a swap opened, as its (op, replica).
fn load_op(effects: &[Effect]) -> Option<(OpId, ReplicaId)> {
    effects.iter().find_map(|effect| match effect {
        Effect::StartOp { op, replica, kind, .. } => (*kind == OpKind::Load).then_some((*op, *replica)),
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
}

/// Python: adapted: rule R1.10 / F6 / T13 step 7 - the worker's head with nowhere
/// to load is refused at once with GpuBusy instead of starting a swap that cannot
/// load. The Python's `place()` raises it; here the pass fails the head's batch.
#[test]
fn a_head_with_nowhere_to_load_is_refused_at_once() {
    let mut driver = Driver::new(Config::default());
    let (g, _replica, _placements) = placed(&mut driver, "G", &[&[1]]);
    // Card 1 is taken by an outside process over the bound; G has card 1 only.
    sample(
        &mut driver,
        &[(0, FREE_MIB, &[]), (1, FREE_MIB, &[(OUTSIDE_PID, 10 * 1024)])],
    );
    let mark = driver.mark();
    let turn = driver.join(g);
    let effects = driver.effects_since(mark);
    let expected = Outcome::GpuBusy {
        message: "G has no card: card 1 held by an outside process (pid 4242, 10240 MiB)".to_string(),
        engine_refused: false,
    };
    assert!(
        effects.iter().any(|effect| matches!(
            effect,
            Effect::Reply(Reply::Failed { turn: at, error }) if *at == turn && *error == expected
        )),
        "{effects:?}"
    );
    assert_eq!(
        driver.core().turns.get(&turn).map(|t| &t.state),
        Some(&TurnState::Failed)
    );
    assert!(driver.core().queue.is_empty(), "the refused batch is out of the queue");
    assert!(driver.core().swap.is_none(), "a refused head starts no swap");
    driver.assert_invariants();
}

/// Python: adapted: rule R1.8 / S1 - the worker places the head before the swap
/// opens its load, so the load starts on the placement the router picked and the
/// line it says names that placement. This is the co-resident worker: with
/// co-resident off the worker never places (`serve/router.py` L1365-1373, the
/// review's item 6) and the load stands on `placements[0]` instead
/// (`serve/service.py` L725-726), which
/// `failure_paths::a_placed_model_swaps_in_on_its_first_placement_when_coresident_is_off`
/// pins.
#[test]
fn the_swap_places_the_head_before_it_opens_its_load() {
    let mut driver = Driver::new(Config {
        co_resident: true,
        ..Config::default()
    });
    let (c, _replica, placements) = placed(&mut driver, "C", &[&[0], &[1]]);
    sample(&mut driver, &[(0, FREE_MIB, &[]), (1, FREE_MIB, &[])]);
    let mark = driver.mark();
    driver.join(c);
    let effects = driver.effects_since(mark);
    assert!(
        effects.iter().any(|effect| matches!(
            effect,
            Effect::Log { line } if line == "[server] C on cards [0] (placement 1 of 2, free)"
        )),
        "{effects:?}"
    );
    assert_eq!(
        driver.core().choice.get(&c),
        Some(&placements[0]),
        "the pick is the router's"
    );
    assert_eq!(
        driver.core().models.get(&c).and_then(|m| m.active),
        Some(placements[0]),
        "the engine stands on the placement the line said"
    );
    assert_eq!(driver.core().swap.as_ref().map(|s| s.target), Some(c));
    assert!(load_op(effects).is_some(), "the swap opened the load");
    driver.assert_invariants();
}

/// Python: adapted: rules R1.6, R1.9 and R4.3 - a load's answer moves the
/// round-robin past the placement the load succeeded on, ends the pick, and
/// remembers the RAM the load measured.
#[test]
fn a_loads_answer_moves_the_pointer_ends_the_pick_and_remembers_the_need() {
    let mut driver = Driver::new(Config::default());
    let (c, replica, placements) = placed(&mut driver, "C", &[&[0], &[1]]);
    sample(&mut driver, &[(0, FREE_MIB, &[]), (1, FREE_MIB, &[])]);
    driver.join(c);
    let (op, _load_replica) = load_op(driver.effects()).expect("the swap opened a load");
    driver.complete_op(
        op,
        Ok(OpResult::Loaded {
            measured_mib: Some(3000),
        }),
    );
    // R4.3: the measured need is remembered on the placement it loaded on.
    assert_eq!(
        driver.core().replicas.get(&replica).map(|r| &r.ram_need),
        Some(&Need::PerPlacement(BTreeMap::from([(placements[0], 3000u64)]))),
    );
    // R1.6: the round-robin moved past the placement the load succeeded on.
    assert_eq!(driver.core().round.get(&(c, 0)), Some(&1));
    // R1.9: the load's success ended the pick.
    assert!(!driver.core().choice.contains_key(&c), "the pick ended with the load");
    driver.assert_invariants();
}

/// P6.14: a measured load saves its need under the replica's RAM ledger key.
#[test]
fn a_measured_load_saves_its_need_to_the_ledger() {
    let mut driver = Driver::new(Config::default());
    let (c, replica, _placements) = placed(&mut driver, "C", &[&[0], &[1]]);
    driver.core_mut().models.get_mut(&c).unwrap().pack = Some("/packs/C.basalt".into());
    driver.core_mut().models.get_mut(&c).unwrap().flags = Some(vec!["--resident-experts".into()]);
    driver.core_mut().replicas.get_mut(&replica).unwrap().size_bytes = Some(190_000 << 20);
    sample(&mut driver, &[(0, FREE_MIB, &[]), (1, FREE_MIB, &[])]);
    driver.join(c);
    let (op, _load_replica) = load_op(driver.effects()).expect("the swap opened a load");
    let effects = driver.complete_op(
        op,
        Ok(OpResult::Loaded {
            measured_mib: Some(3000),
        }),
    );
    assert_eq!(
        effects.iter().filter(|e| matches!(e, Effect::PersistRamNeeds)).count(),
        1
    );
    let key = ram_store::ledger_key(
        "/packs/C.basalt",
        190_000 << 20,
        &BTreeSet::from([0]),
        &["--resident-experts".to_string()],
    );
    assert_eq!(ram::saved_need(driver.core(), &key), Some(3000));
}

/// P6.14: a model without a pack remembers a measured need without saving it.
#[test]
fn a_load_of_a_model_with_no_pack_saves_nothing() {
    let mut driver = Driver::new(Config::default());
    let (c, replica, _placements) = placed(&mut driver, "C", &[&[0], &[1]]);
    sample(&mut driver, &[(0, FREE_MIB, &[]), (1, FREE_MIB, &[])]);
    driver.join(c);
    let (op, _load_replica) = load_op(driver.effects()).expect("the swap opened a load");
    let effects = driver.complete_op(
        op,
        Ok(OpResult::Loaded {
            measured_mib: Some(3000),
        }),
    );
    assert!(!effects.iter().any(|e| matches!(e, Effect::PersistRamNeeds)));
    assert_eq!(ram::measured_need(driver.core(), replica), Some(3000));
}

/// P6.14: a load whose placement differs from the model's active one saves nothing.
#[test]
fn a_load_whose_placement_is_not_the_active_one_saves_nothing() {
    let mut driver = Driver::new(Config::default());
    let (c, replica, placements) = placed(&mut driver, "C", &[&[0], &[1]]);
    driver.core_mut().models.get_mut(&c).unwrap().pack = Some("/packs/C.basalt".into());
    driver.core_mut().models.get_mut(&c).unwrap().flags = Some(vec!["--resident-experts".into()]);
    driver.core_mut().replicas.get_mut(&replica).unwrap().size_bytes = Some(190_000 << 20);
    sample(&mut driver, &[(0, FREE_MIB, &[]), (1, FREE_MIB, &[])]);
    driver.join(c);
    let (op, _load_replica) = load_op(driver.effects()).expect("the swap opened a load");
    if let ReplicaState::Loading { placement, .. } = &mut driver.core_mut().replicas.get_mut(&replica).unwrap().state {
        *placement = Some(placements[0]);
    }
    assert!(matches!(
        driver.core().replicas.get(&replica).map(|r| &r.state),
        Some(ReplicaState::Loading { placement: Some(_), .. })
    ));
    driver.core_mut().models.get_mut(&c).unwrap().active = Some(placements[1]);
    let effects = driver.complete_op(
        op,
        Ok(OpResult::Loaded {
            measured_mib: Some(3000),
        }),
    );
    assert!(!effects.iter().any(|e| matches!(e, Effect::PersistRamNeeds)));
    for cards in [BTreeSet::from([0]), BTreeSet::from([1])] {
        let key = ram_store::ledger_key(
            "/packs/C.basalt",
            190_000 << 20,
            &cards,
            &["--resident-experts".to_string()],
        );
        assert_eq!(ram::saved_need(driver.core(), &key), None);
    }
}

/// Python: adapted: rule F11 / R1.9 - a stop drops every pick: the queued turns
/// are over, so no choice may outlive them (`serve/router.py` L767-768). The rest
/// of the stop - the holds released, the queued turns failed, the queue cleared,
/// the engines stopped - is task 5e's. The pick is the co-resident worker's: with
/// co-resident off the worker never places (the review's item 6), so no pick is
/// made for the head to drop.
#[test]
fn a_stop_drops_every_pick() {
    let mut driver = Driver::new(Config {
        co_resident: true,
        ..Config::default()
    });
    let (c, _replica, _placements) = placed(&mut driver, "C", &[&[0], &[1]]);
    sample(&mut driver, &[(0, FREE_MIB, &[]), (1, FREE_MIB, &[])]);
    // The join queues C and the worker places it and opens its load, so the pick
    // is set and C has work in hand (I5).
    driver.join(c);
    assert!(driver.core().choice.contains_key(&c), "the worker placed C");
    driver.assert_invariants();
    driver.step(Event::Stop);
    assert!(!driver.core().choice.contains_key(&c), "the stop dropped the pick");
    driver.assert_invariants();
}
