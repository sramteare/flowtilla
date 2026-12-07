//! `MachineReader`: cards from one `Hardware` and RAM/pid readings from
//! another (in production `Nvml` + `ProcFs`), and the one-instant `Snapshot`
//! the actor reads (fix round 1, item 4).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_hw::fake::FakeHardware;
use flowtilla_hw::hardware::{CardReading, Hardware, MachineReader};
use std::time::Instant;

fn card(nvml_index: u32, free_mib: u64) -> CardReading {
    CardReading {
        nvml_index,
        cuda_index: Some(nvml_index),
        total_mib: Some(40 * 1024),
        free_mib: Some(free_mib),
        processes: Some(Vec::new()),
    }
}

/// adapted: the combined reader takes cards from one `Hardware` and RAM/pids
/// from another; no Python twin - Basalt reads VRAM and /proc separately - so
/// the pairing and the one instant are pinned here.
#[test]
fn a_snapshot_takes_cards_and_ram_at_one_instant() {
    let cards_hw = FakeHardware::new();
    cards_hw.set_cards(vec![card(0, 30 * 1024), card(1, 20 * 1024)]);
    let ram_hw = FakeHardware::new();
    ram_hw.set_available_ram_mib(12345);
    let machine = MachineReader::new(cards_hw, ram_hw);

    let now = Instant::now();
    let snapshot = machine.snapshot(now);
    assert_eq!(snapshot.taken_at, now);
    assert_eq!(snapshot.cards.len(), 2);
    assert_eq!(snapshot.cards[1].free_mib, Some(20 * 1024));
    assert_eq!(snapshot.available_ram_mib, Some(12345));
}

/// adapted: a reader that cannot produce a reading contributes as if it were
/// not there - no cards, no RAM figure, never an error - the actor decides what
/// an empty snapshot means on its deadline (plan §12a, §12b).
#[test]
fn a_failing_reader_contributes_nothing_it_cannot_read() {
    let cards_hw = FakeHardware::new();
    cards_hw.set_cards(vec![card(0, 30 * 1024)]);
    cards_hw.fail_next_cards();
    let ram_hw = FakeHardware::new();
    ram_hw.set_available_ram_mib(7);
    let snapshot = MachineReader::new(cards_hw, ram_hw).snapshot(Instant::now());
    assert!(snapshot.cards.is_empty(), "the failed card list contributes no cards");
    assert_eq!(snapshot.available_ram_mib, Some(7), "the RAM still reads");

    let cards_hw = FakeHardware::new();
    cards_hw.set_cards(vec![card(0, 30 * 1024)]);
    let ram_hw = FakeHardware::new();
    ram_hw.set_available_ram_mib(7);
    ram_hw.fail_next_available_ram_mib();
    let snapshot = MachineReader::new(cards_hw, ram_hw).snapshot(Instant::now());
    assert_eq!(snapshot.cards.len(), 1, "the cards still read");
    assert_eq!(snapshot.available_ram_mib, None, "unreadable RAM is None, not zero");
}

/// adapted: the combined reader is itself a `Hardware` - cards from the card
/// reader, RAM and pids from the RAM reader - so it composes with
/// `CachedReader` (fix round 1, item 4).
#[test]
fn the_combined_reader_is_a_hardware() {
    let cards_hw = FakeHardware::new();
    cards_hw.set_card_count(1);
    cards_hw.set_cards(vec![card(0, 30 * 1024)]);
    let ram_hw = FakeHardware::new();
    ram_hw.set_available_ram_mib(7);
    ram_hw.set_pid_memory_mib(11, 256);
    ram_hw.set_pid_identity(11, 4096);
    let machine = MachineReader::new(cards_hw, ram_hw);

    assert_eq!(machine.card_count().expect("count from the card reader"), 1);
    assert_eq!(
        machine.cards().expect("cards from the card reader"),
        vec![card(0, 30 * 1024)]
    );
    assert_eq!(machine.available_ram_mib().expect("ram from the ram reader"), 7);
    assert_eq!(machine.pid_memory_mib(11).expect("pid memory"), Some(256));
    assert_eq!(
        machine
            .pid_identity(11)
            .expect("pid identity")
            .expect("identity")
            .start_time_ticks,
        4096
    );
}
