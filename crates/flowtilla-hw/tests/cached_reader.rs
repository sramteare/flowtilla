//! `CachedReader`: the 2 s card-reading reuse (Python's `FREE_CACHE_S`,
//! router.py:38) against `FakeHardware`, including the window boundary and the
//! failure path.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_hw::fake::FakeHardware;
use flowtilla_hw::hardware::{CachedReader, CardReading, GpuProcess, HwError, FREE_CACHE_S};
use std::time::{Duration, Instant};

fn card(nvml_index: u32, cuda_index: Option<u32>, total_mib: u64, free_mib: u64) -> CardReading {
    CardReading {
        nvml_index,
        cuda_index,
        total_mib,
        free_mib,
        processes: Vec::new(),
    }
}

fn two_cards() -> Vec<CardReading> {
    vec![
        card(0, Some(0), 40 * 1024, 30 * 1024),
        card(1, Some(1), 40 * 1024, 20 * 1024),
    ]
}

/// Python: tests/test_router.py::CardChoice::test_a_card_s_free_vram_is_read_once_for_two_seconds
/// (port: the router reads every candidate card's free VRAM once per choice; two
/// choices inside the window read each card once, the second choice is served
/// from the cache, and once the window has passed the reading is taken again).
#[allow(clippy::doc_markdown)]
#[test]
fn a_card_s_free_vram_is_read_once_for_two_seconds() {
    let mut fake = FakeHardware::new();
    fake.set_cards(two_cards());
    let mut reader = CachedReader::new(fake);
    let t0 = Instant::now();

    let first = reader.cards(t0).expect("first read");
    assert_eq!(
        first.iter().map(|c| c.nvml_index).collect::<Vec<_>>(),
        vec![0, 1],
        "both cards read, in NVML order"
    );
    assert_eq!(first[0].free_mib, 30 * 1024);
    assert_eq!(first[1].free_mib, 20 * 1024);

    // the second choice inside the window: served from the cache, no new read
    let second = reader.cards(t0 + Duration::from_millis(1_500)).expect("cached read");
    assert_eq!(second, first);
    assert_eq!(reader.inner().counts().cards, 1, "each card read once");

    // the window has passed: the reading is taken again
    let third = reader.cards(t0 + FREE_CACHE_S).expect("re-read");
    assert_eq!(third, first);
    assert_eq!(reader.inner().counts().cards, 2);
}

/// adapted: Python's window check is `now - held[0] >= FREE_CACHE_S` (router.py
/// `free_vram`); a read one nanosecond short of the window is still served from
/// the cache, a read at the window re-reads.
#[test]
fn the_cache_expires_at_exactly_free_cache_s() {
    let mut fake = FakeHardware::new();
    fake.set_cards(two_cards());
    let mut reader = CachedReader::new(fake);
    let t0 = Instant::now();

    reader.cards(t0).expect("first read");
    reader
        .cards(t0 + FREE_CACHE_S.saturating_sub(Duration::from_nanos(1)))
        .expect("still cached");
    assert_eq!(reader.inner().counts().cards, 1);

    reader.cards(t0 + FREE_CACHE_S).expect("re-read");
    assert_eq!(reader.inner().counts().cards, 2);
}

/// adapted: Python caches the `None` a failed `free_vram` returns for
/// `FREE_CACHE_S` (router.py `free_vram`); this port surfaces the error instead
/// and re-reads next call, since its `cards` is a `Result`.
#[test]
fn a_failed_card_read_is_surfaced_and_not_cached() {
    let mut fake = FakeHardware::new();
    fake.set_cards(two_cards());
    fake.fail_next_cards();
    let mut reader = CachedReader::new(fake);
    let t0 = Instant::now();

    assert!(matches!(reader.cards(t0), Err(HwError::Failed(_))));
    let second = reader
        .cards(t0 + Duration::from_secs(1))
        .expect("re-read after failure");
    assert_eq!(second, two_cards());
    assert_eq!(reader.inner().counts().cards, 2, "the failure counted as a call");
}

/// adapted: the readings carry the per-process GPU memory rows (vram.py
/// processes); a cached reading hands the same rows back.
#[test]
fn a_cached_reading_carries_the_process_rows() {
    let mut fake = FakeHardware::new();
    fake.set_cards(vec![CardReading {
        nvml_index: 0,
        cuda_index: Some(0),
        total_mib: 40 * 1024,
        free_mib: 30 * 1024,
        processes: vec![GpuProcess {
            pid: 4242,
            used_mib: 1024,
        }],
    }]);
    let mut reader = CachedReader::new(fake);
    let t0 = Instant::now();

    let first = reader.cards(t0).expect("first read");
    let second = reader.cards(t0 + Duration::from_secs(1)).expect("cached read");
    assert_eq!(first, second);
    assert_eq!(
        first[0].processes,
        vec![GpuProcess {
            pid: 4242,
            used_mib: 1024
        }]
    );
}
