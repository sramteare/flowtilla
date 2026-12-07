//! `FakeHardware`'s own tests: scripted readings read back, a call counter per
//! method, one-shot failures that fail once and still count, per-card failure
//! and unreadable GPU amounts passed through (fix round 1, items 1 and 3), and
//! the setters taking `&self` (item 5).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_hw::fake::FakeHardware;
use flowtilla_hw::hardware::{CardReading, GpuProcess, Hardware, HwError, PidIdentity, Snapshot};
use std::time::Instant;

fn card(nvml_index: u32) -> CardReading {
    CardReading {
        nvml_index,
        cuda_index: Some(nvml_index),
        total_mib: Some(40 * 1024),
        free_mib: Some(20 * 1024),
        processes: Some(Vec::new()),
    }
}

/// adapted: no Python twin; `FakeHardware` is this port's test double (plan §3
/// task 3), so its own contract - every setter read back, every call counted -
/// is pinned here.
#[test]
fn setters_are_read_back_and_calls_are_counted() {
    let fake = FakeHardware::new();
    fake.set_card_count(2);
    fake.set_cards(vec![card(0), card(1)]);
    fake.set_available_ram_mib(1234);
    fake.set_pid_memory_mib(11, 256);
    fake.set_pid_identity(11, 4096);

    assert_eq!(fake.card_count().expect("card_count"), 2);
    assert_eq!(fake.cards().expect("cards"), vec![card(0), card(1)]);
    assert_eq!(fake.available_ram_mib().expect("ram"), 1234);
    assert_eq!(
        fake.pid_memory_mib(11).expect("pid memory"),
        Some(256),
        "a scripted pid reads back"
    );
    assert_eq!(
        fake.pid_memory_mib(12).expect("pid memory"),
        None,
        "an unknown pid reads as none"
    );
    assert_eq!(
        fake.pid_identity(11).expect("pid identity"),
        Some(PidIdentity {
            pid: 11,
            start_time_ticks: 4096
        })
    );

    let counts = fake.counts();
    assert_eq!(counts.card_count, 1);
    assert_eq!(counts.cards, 1);
    assert_eq!(counts.available_ram_mib, 1);
    assert_eq!(counts.pid_memory_mib, 2);
    assert_eq!(counts.pid_identity, 1);
}

/// adapted: no Python twin; the fake's one-shot failures must fail exactly the
/// next call of that method and leave the other methods alone (plan §3 task 3).
#[test]
fn one_shot_failures_fail_once_and_still_count() {
    let fake = FakeHardware::new();
    fake.set_card_count(1);
    fake.set_cards(vec![card(0)]);
    fake.set_available_ram_mib(7);
    fake.set_pid_memory_mib(11, 256);
    fake.set_pid_identity(11, 4096);

    fake.fail_next_card_count();
    fake.fail_next_cards();
    fake.fail_next_available_ram_mib();
    fake.fail_next_pid_memory_mib();
    fake.fail_next_pid_identity();

    assert!(matches!(fake.card_count(), Err(HwError::Failed(_))));
    assert!(matches!(fake.cards(), Err(HwError::Failed(_))));
    assert!(matches!(fake.available_ram_mib(), Err(HwError::Failed(_))));
    assert!(matches!(fake.pid_memory_mib(11), Err(HwError::Failed(_))));
    assert!(matches!(fake.pid_identity(11), Err(HwError::Failed(_))));

    // each failed exactly once: the next call reads the script again
    assert_eq!(fake.card_count().expect("card_count"), 1);
    assert_eq!(fake.cards().expect("cards"), vec![card(0)]);
    assert_eq!(fake.available_ram_mib().expect("ram"), 7);
    assert_eq!(fake.pid_memory_mib(11).expect("pid memory"), Some(256));
    assert_eq!(
        fake.pid_identity(11).expect("pid identity"),
        Some(PidIdentity {
            pid: 11,
            start_time_ticks: 4096
        })
    );

    let counts = fake.counts();
    assert_eq!(counts.card_count, 2, "a failed call still counted");
    assert_eq!(counts.cards, 2);
    assert_eq!(counts.available_ram_mib, 2);
    assert_eq!(counts.pid_memory_mib, 2);
    assert_eq!(counts.pid_identity, 2);
}

/// adapted: no Python twin; a pid the fake forgets (the process exited) reads as
/// gone from both pid readings (plan §3 task 3).
#[test]
fn a_removed_pid_is_gone_from_both_readings() {
    let fake = FakeHardware::new();
    fake.set_pid_memory_mib(11, 256);
    fake.set_pid_identity(11, 4096);

    fake.remove_pid(11);

    assert_eq!(fake.pid_memory_mib(11).expect("pid memory"), None);
    assert_eq!(fake.pid_identity(11).expect("pid identity"), None);
}

/// adapted: no Python twin; the fake's defaults are the empty machine - no
/// cards, no RAM, no pids (plan §3 task 3).
#[test]
fn the_default_fake_is_the_empty_machine() {
    let fake = FakeHardware::new();
    assert_eq!(fake.card_count().expect("card_count"), 0);
    assert_eq!(fake.cards().expect("cards"), Vec::new());
    assert_eq!(fake.available_ram_mib().expect("ram"), 0);
    assert_eq!(fake.pid_memory_mib(7).expect("pid memory"), None);
    assert_eq!(fake.pid_identity(7).expect("pid identity"), None);
    let counts = fake.counts();
    assert_eq!(counts.card_count, 1);
    assert_eq!(counts.cards, 1);
}

/// adapted: Basalt reads each card alone - a card NVML cannot read answers
/// None and is still listed, ranked as the most free by the router (router.py
/// `_step_of`); no Python test pins the shape, so the fake's pass-through of a
/// failed card is (fix round 1, item 1).
#[test]
fn one_failed_card_does_not_fail_the_others() {
    let mut unreadable = card(1);
    unreadable.total_mib = None;
    unreadable.free_mib = None;
    unreadable.processes = None;
    let fake = FakeHardware::new();
    fake.set_cards(vec![card(0), unreadable]);

    let cards = fake.cards().expect("the card list still reads");
    assert_eq!(cards.len(), 2, "the failed card is still listed");
    assert_eq!(cards[0].free_mib, Some(20 * 1024));
    assert_eq!(cards[1].nvml_index, 1);
    assert_eq!(cards[1].total_mib, None);
    assert_eq!(cards[1].free_mib, None);
    assert_eq!(cards[1].processes, None);
}

/// Python: tests/test_vram.py::ProcessMemory::test_an_unreadable_amount_is_unknown
/// (port: an amount NVML cannot read is unknown, never zero - the pid stays
/// listed with `used_mib: None`, as vram.py `processes`/`holders` keep it).
#[allow(clippy::doc_markdown)]
#[test]
fn a_process_whose_memory_cannot_be_read_is_still_listed() {
    let mut c = card(0);
    c.processes = Some(vec![
        GpuProcess {
            pid: 7,
            used_mib: Some(2048),
        },
        GpuProcess { pid: 8, used_mib: None },
    ]);
    let fake = FakeHardware::new();
    fake.set_cards(vec![c]);

    let cards = fake.cards().expect("cards");
    let processes = cards[0].processes.as_ref().expect("the rows are listed");
    assert_eq!(processes.len(), 2, "the unreadable pid stays listed");
    assert_eq!(processes[0].used_mib, Some(2048));
    assert_eq!(processes[1].used_mib, None, "unknown, never zero");
}

/// adapted: `FakeHardware`'s setters take `&self` (interior mutability), so a
/// fake can be re-scripted while a reader holds it (fix round 1, item 5).
#[test]
fn a_fake_can_be_rescripted_through_a_shared_handle() {
    let fake = FakeHardware::new();
    fake.set_available_ram_mib(100);
    let shared = &fake; // no `&mut` in sight
    shared.set_available_ram_mib(200);
    assert_eq!(shared.available_ram_mib().expect("ram"), 200);
}

/// adapted: `Snapshot` is the paired cards-and-RAM reading taken at one instant
/// (plan §3); this pins the struct shape against the fake's readings.
#[test]
fn a_snapshot_carries_the_readings_it_was_built_from() {
    let fake = FakeHardware::new();
    fake.set_cards(vec![card(0)]);
    fake.set_available_ram_mib(999);
    let taken_at = Instant::now();

    let snapshot = Snapshot {
        taken_at,
        cards: fake.cards().expect("cards"),
        available_ram_mib: Some(fake.available_ram_mib().expect("ram")),
    };

    assert_eq!(snapshot.taken_at, taken_at);
    assert_eq!(snapshot.cards, vec![card(0)]);
    assert_eq!(snapshot.available_ram_mib, Some(999));
}
