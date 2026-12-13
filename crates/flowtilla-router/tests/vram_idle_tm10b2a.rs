//! TM10b-2a round 4, review MEDIUM 1: a VRAM wait whose turn has left keeps a
//! `Tick` coming.
//!
//! Python: adapted - the Python waits in the loading thread
//! (`basalt @ 0db0a4faa serve/service.py` 485-496: it polls the free VRAM every
//! half second inside a 15 s bound and raises `GpuBusy` past it), so a client
//! that went away leaves the thread waiting out its bound. The Core has no
//! thread: the wait is a `Core::vram_wait` entry and `next_deadline` is the
//! actor's promise of the next `Tick`. `on_unsubmitted` drops the queued turn
//! without touching the wait, so the wait can stand with an empty queue, and
//! then the poll's own `Tick` must re-arm the next poll for the bound to run.
//!
//! Two branches keep it coming, each with its own assertion below:
//! - `vram::on_tick` re-arms the earliest poll that is not due yet (a Tick that
//!   came for another reason, here the queue's own beat of the turn that then
//!   left, must not leave the poll unarmed);
//! - `vram::arm` replaces a passed deadline (the poll's own Tick leaves
//!   `next_deadline` at the instant that fired, and a plain `min` would keep it).
//!   A deadline still ahead is kept when earlier than the new one: the existing
//!   `load_path` tests (`min_free_vram_waits_for_memory_being_given_back`).

use std::collections::BTreeSet;

use flowtilla_hw::hardware::{CardReading, Snapshot};
use flowtilla_router::core::state::Config;
use flowtilla_router::core::types::Event;
use flowtilla_router::driver::Driver;

mod common;

use common::{cold_replica, registered_model};

/// The total MiB a fake reading carries.
const TOTAL_MIB: u64 = 40 * 1024;

/// One reading of card 0 with `free` MiB free.
fn sample(driver: &mut Driver, free: u64) {
    let snapshot = Snapshot {
        taken_at: driver.now(),
        cards: vec![CardReading {
            nvml_index: 0,
            cuda_index: Some(0),
            total_mib: Some(TOTAL_MIB),
            free_mib: Some(free),
            processes: Some(Vec::new()),
        }],
        available_ram_mib: Some(64 * 1024),
    };
    driver.step(Event::Hw(snapshot));
}

/// The property: a model waits for `min_free_vram_mib`, its only queued turn is
/// unsubmitted (the client went away), the wait stands, and after the poll's
/// `Tick` - the reading still short - the next poll is armed in the FUTURE.
#[test]
fn a_vram_wait_whose_turn_left_keeps_a_tick_coming() {
    let mut driver = Driver::new(Config {
        min_free_vram_mib: 8000,
        ..Config::default()
    });
    let model = driver.core_mut().next_model();
    let replica = cold_replica(driver.core_mut(), model, Some(BTreeSet::from([0u32])));
    registered_model(driver.core_mut(), "A", model, vec![replica], Vec::new());
    sample(&mut driver, 2000);
    let turn = driver.join(model);
    assert!(
        driver.core().vram_wait.contains_key(&replica),
        "the load waits for free VRAM"
    );

    driver.step(Event::Unsubmitted(turn));
    assert!(driver.core().queue.is_empty(), "the client went: nothing is queued");
    assert!(
        driver.core().vram_wait.contains_key(&replica),
        "the wait outlives its turn: the unsubmit does not touch it"
    );

    // The first Tick is the queue beat the join armed, before the poll is due:
    // the poll (500 ms) must still be armed afterwards.
    driver.advance_to_next_deadline();
    assert!(
        driver.core().vram_wait.contains_key(&replica),
        "the reading is still short and the bound has not run out"
    );
    assert_armed_ahead(&driver, "after the queue beat, before the poll is due");

    // The poll's own Tick: the reading is still short, the next poll is armed.
    driver.advance_to_next_deadline();
    assert!(
        driver.core().vram_wait.contains_key(&replica),
        "still short inside the bound"
    );
    assert_armed_ahead(&driver, "after the poll's own Tick");
}

/// `next_deadline` stands in the future of the driver's clock.
fn assert_armed_ahead(driver: &Driver, when: &str) {
    let now = driver.now();
    match driver.core().next_deadline {
        Some(at) if at > now => {}
        other => panic!("the next poll must stay armed in the future {when}, got {other:?} at {now:?}"),
    }
}

/// The no-spin claim of the actor's park rule (TM10b-2a round 5): the actor
/// keeps a PASSED deadline while a VRAM wait stands, so every `Tick` it then
/// runs must leave `next_deadline` strictly ahead of now (or nothing owed),
/// else the actor would `Tick` at once, forever.
///
/// Python: adapted - the Python thread sleeps half a second between polls
/// (`serve/service.py` 485-496); the Core's equivalent is one `Tick` per poll.
///
/// The property: with the turn gone and the reading short, run the clock from
/// Tick to Tick until the wait is gone. Each Tick moves the clock forward and
/// leaves the next deadline ahead; the wait ends at its 15 s bound (the poll
/// is half a second, so about 30 polls); the count of Ticks is bounded by the
/// polls plus the first beat.
#[test]
fn a_pending_vram_wait_never_leaves_a_passed_deadline_after_a_tick() {
    let mut driver = Driver::new(Config {
        min_free_vram_mib: 8000,
        ..Config::default()
    });
    let model = driver.core_mut().next_model();
    let replica = cold_replica(driver.core_mut(), model, Some(BTreeSet::from([0u32])));
    registered_model(driver.core_mut(), "A", model, vec![replica], Vec::new());
    sample(&mut driver, 2000);
    let turn = driver.join(model);
    driver.step(Event::Unsubmitted(turn));

    let mut ticks = 0usize;
    while driver.core().vram_wait.contains_key(&replica) {
        ticks += 1;
        assert!(
            ticks <= 40,
            "the wait never ended after {ticks} Ticks: a spin or a stall"
        );
        let before = driver.now();
        driver.advance_to_next_deadline();
        let now = driver.now();
        assert!(
            now > before,
            "Tick {ticks} did not move the clock: the same deadline came again"
        );
        if driver.core().vram_wait.contains_key(&replica) {
            assert_armed_ahead(&driver, "after a Tick with the wait still pending");
        }
    }
    assert!(
        ticks >= 30,
        "the wait ran out its 15 s bound by polling every half second, not early: {ticks} Ticks"
    );
}
