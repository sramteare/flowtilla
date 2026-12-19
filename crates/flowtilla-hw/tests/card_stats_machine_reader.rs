//! `MachineReader::card_stats` and `card_static`: the card questions go to the
//! card reader, not to the RAM reader (lane F skeleton fix, review finding
//! MEDIUM).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_hw::card_stats::{CardStats, StaticInfo};
use flowtilla_hw::fake::FakeHardware;
use flowtilla_hw::hardware::{Hardware, HwError, MachineReader};

/// adapted: `MachineReader` pairs readers by concern, so `card_stats` - a card
/// question - must be answered by the card reader (as `cards` is), never by
/// the RAM reader; no Python twin - Basalt has one reader doing both.
#[test]
fn card_stats_are_answered_by_the_card_reader() {
    let cards_hw = FakeHardware::new();
    cards_hw.set_card_stats(Some(vec![CardStats::default(), CardStats::default()]));
    let ram_hw = FakeHardware::new();
    ram_hw.set_card_stats(None);
    let machine = MachineReader::new(cards_hw, ram_hw);

    let stats = machine
        .card_stats(&[0, 1])
        .expect("the card reader answers for the pair");
    assert_eq!(stats.len(), 2, "both cards answer");
}

/// adapted: the pairing is by reader, not by whichever one can answer - a card
/// reader without statistics fails `Unsupported` even when the RAM reader has
/// them, proving the call reads the card reader and not the RAM reader.
#[test]
fn a_card_reader_without_statistics_fails_even_when_the_ram_reader_has_them() {
    let cards_hw = FakeHardware::new();
    cards_hw.set_card_stats(None);
    let ram_hw = FakeHardware::new();
    ram_hw.set_card_stats(Some(vec![CardStats::default()]));
    let machine = MachineReader::new(cards_hw, ram_hw);

    let err = machine
        .card_stats(&[0])
        .expect_err("the card reader cannot answer, so neither can the pair");
    assert!(matches!(err, HwError::Unsupported), "got {err:?}");
}

/// adapted: `card_static`, like `card_stats`, is a card question: the card reader answers it (Basalt's static block, telemetry.py 287-296), never the RAM reader.
#[test]
fn card_static_is_answered_by_the_card_reader() {
    let cards_hw = FakeHardware::new();
    cards_hw.set_card_static(Some(StaticInfo {
        threads: Some(8),
        ..StaticInfo::default()
    }));
    let ram_hw = FakeHardware::new();
    ram_hw.set_card_static(None);
    let machine = MachineReader::new(cards_hw, ram_hw);

    let info = machine.card_static(&[0]).expect("the card reader answers for the pair");
    assert_eq!(info.threads, Some(8), "the card reader's static block");
}

/// adapted: a card reader without a static block fails `Unsupported` even when the RAM reader has one.
#[test]
fn a_card_reader_without_a_static_block_fails_even_when_the_ram_reader_has_one() {
    let cards_hw = FakeHardware::new();
    cards_hw.set_card_static(None);
    let ram_hw = FakeHardware::new();
    ram_hw.set_card_static(Some(StaticInfo {
        threads: Some(8),
        ..StaticInfo::default()
    }));
    let machine = MachineReader::new(cards_hw, ram_hw);

    let err = machine
        .card_static(&[0])
        .expect_err("the card reader cannot answer, so neither can the pair");
    assert!(matches!(err, HwError::Unsupported), "got {err:?}");
}
