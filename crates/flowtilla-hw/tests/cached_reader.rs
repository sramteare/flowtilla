//! `CachedReader`: the 2 s card-reading reuse (Python's `FREE_CACHE_S`,
//! router.py:38) against `FakeHardware`, including the window boundary, the
//! per-card caching of a failed read, and readings re-scripted through the
//! wrapped reader.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_hw::fake::FakeHardware;
use flowtilla_hw::hardware::{CachedReader, CardReading, GpuProcess, HwError, FREE_CACHE_S};
use std::time::{Duration, Instant};

fn card(nvml_index: u32, cuda_index: Option<u32>, total_mib: u64, free_mib: u64) -> CardReading {
    CardReading {
        nvml_index,
        cuda_index,
        total_mib: Some(total_mib),
        free_mib: Some(free_mib),
        processes: Some(Vec::new()),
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
    let fake = FakeHardware::new();
    fake.set_cards(two_cards());
    let mut reader = CachedReader::new(fake);
    let t0 = Instant::now();

    let first = reader.cards(t0).expect("first read");
    assert_eq!(
        first.iter().map(|c| c.nvml_index).collect::<Vec<_>>(),
        vec![0, 1],
        "both cards read, in NVML order"
    );
    assert_eq!(first[0].free_mib, Some(30 * 1024));
    assert_eq!(first[1].free_mib, Some(20 * 1024));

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
    let fake = FakeHardware::new();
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

/// adapted: Python's `free_vram` caches the `None` a failed read returns per
/// card for `FREE_CACHE_S` (router.py:249-257, `self._free[card] = held`); no
/// Python test pins it, so this does - the failed card is served from the
/// cache inside the window and retried once it has passed.
#[test]
fn a_failed_card_read_is_cached_for_the_window() {
    let mut unreadable = card(1, Some(1), 40 * 1024, 20 * 1024);
    unreadable.total_mib = None;
    unreadable.free_mib = None;
    unreadable.processes = None;
    let fake = FakeHardware::new();
    fake.set_cards(vec![card(0, Some(0), 40 * 1024, 30 * 1024), unreadable]);
    let mut reader = CachedReader::new(fake);
    let t0 = Instant::now();

    let first = reader.cards(t0).expect("first read");
    assert_eq!(first[1].free_mib, None, "the unreadable card is listed, None");

    // inside the window: the failure is served from the cache, not re-read
    let second = reader.cards(t0 + Duration::from_secs(1)).expect("cached read");
    assert_eq!(second.len(), 2, "the failed card is still listed from the cache");
    assert_eq!(second[1].free_mib, None);
    assert_eq!(
        reader.inner().counts().cards,
        1,
        "the failed read is not retried in the window"
    );

    // past the window: the card is read again
    reader.cards(t0 + FREE_CACHE_S).expect("re-read");
    assert_eq!(
        reader.inner().counts().cards,
        2,
        "the failed read is retried past the window"
    );
}

/// adapted: a card list that cannot be read at all is an error with no Python
/// cache behind it (`gpu_count` simply finds no cards); this port surfaces the
/// error and re-reads next call, since there is no reading to cache.
#[test]
fn a_failed_card_list_read_is_surfaced_and_not_cached() {
    let fake = FakeHardware::new();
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

/// adapted: `FakeHardware`'s setters take `&self` (interior mutability), so a
/// test can re-script the readings through the reader's inner handle - the
/// wrapped reader serves the cached reading inside the window and the new
/// script once it has passed (fix round 1, item 5).
#[test]
fn the_wrapped_readings_change_after_the_window() {
    let fake = FakeHardware::new();
    fake.set_cards(vec![card(0, Some(0), 40 * 1024, 30 * 1024)]);
    let mut reader = CachedReader::new(fake);
    let t0 = Instant::now();

    assert_eq!(reader.cards(t0).expect("first read")[0].free_mib, Some(30 * 1024));

    // re-script through the wrapper's inner handle: no `&mut FakeHardware` at hand
    reader.inner().set_cards(vec![card(0, Some(0), 40 * 1024, 10 * 1024)]);

    // inside the window: the cached reading still answers
    assert_eq!(
        reader.cards(t0 + Duration::from_secs(1)).expect("cached read")[0].free_mib,
        Some(30 * 1024)
    );

    // past the window: the new script answers
    assert_eq!(
        reader.cards(t0 + FREE_CACHE_S).expect("re-read")[0].free_mib,
        Some(10 * 1024)
    );
}

/// adapted: the readings carry the per-process GPU memory rows (vram.py
/// `processes`); a cached reading hands the same rows back.
#[test]
fn a_cached_reading_carries_the_process_rows() {
    let fake = FakeHardware::new();
    fake.set_cards(vec![CardReading {
        nvml_index: 0,
        cuda_index: Some(0),
        total_mib: Some(40 * 1024),
        free_mib: Some(30 * 1024),
        processes: Some(vec![GpuProcess {
            pid: 4242,
            used_mib: Some(1024),
        }]),
    }]);
    let mut reader = CachedReader::new(fake);
    let t0 = Instant::now();

    let first = reader.cards(t0).expect("first read");
    let second = reader.cards(t0 + Duration::from_secs(1)).expect("cached read");
    assert_eq!(first, second);
    assert_eq!(
        first[0].processes,
        Some(vec![GpuProcess {
            pid: 4242,
            used_mib: Some(1024)
        }])
    );
}
