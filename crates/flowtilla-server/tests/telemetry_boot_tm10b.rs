//! TM10b-1 (lane E): the boot hook - the telemetry hub and the hardware
//! sampler started together at server start, and shut down in that order.
//!
//! Nothing on this tree started either side before this item, so the live
//! `/metrics` carried no hardware block. Python starts one sampler when the
//! server starts (basalt @ 0db0a4faa `serve/server.py` 816 -> `serve/router.py`
//! 1377-1385) and samples every 1.0 s (`serve/util/telemetry.py` 371).
//!
//! The machine is `flowtilla_hw::fake::FakeHardware` - scripted readings, no
//! NVML - so every case here is deterministic. Every wait is bounded: no test
//! hangs. No `unwrap()`/`expect()`: a `let`-else into a `panic!`, as the other
//! golden tests in this crate do.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use flowtilla_hw::card_stats::{CardStats, GpuStatic, StaticInfo};
use flowtilla_hw::fake::FakeHardware;
use flowtilla_hw::hardware::{CardReading, Hardware, HwError, PidIdentity};
use flowtilla_server::telemetry::{TelemetryBoot, TelemetryHandle, TelemetryMsg};
use serde_json::Value;

/// How long a test waits for the first hardware snapshot: the sampler ticks
/// every 20 ms here, so this is a hundred ticks - generous, and still bounded.
const SNAPSHOT_BOUND: Duration = Duration::from_secs(2);

/// The poll gap inside the bounded wait.
const POLL: Duration = Duration::from_millis(10);

/// The test period: 20 ms, as `hw_tm7`'s sampler cases use.
const PERIOD: Duration = Duration::from_millis(20);

/// The test deadline: 200 ms, ten periods.
const DEADLINE: Duration = Duration::from_millis(200);

/// The card read of the slow machine (b) boots: 400 ms, so a tick is still in
/// flight when a stop is signalled.
const SLOW_READ: Duration = Duration::from_millis(400);

/// The deadline the slow machine is booted with: 1 s, comfortably past its read.
const SLOW_DEADLINE: Duration = Duration::from_secs(1);

/// How long (b) waits after the first snapshot before shutting down: the
/// sampler is then mid-read of its next tick, with most of that read to run.
const MID_READ_TAIL: Duration = Duration::from_millis(200);

/// How long (b) watches the drop counter after `shutdown`: longer than one slow
/// read, so a sampler left running has time to deliver its in-flight sample.
const WATCH: Duration = Duration::from_secs(1);

/// The inbox bound the boot hook is started with in these tests.
const CAP: usize = 64;

/// One card with a readable `util`, as NVML would report it.
fn one_card() -> Vec<CardStats> {
    vec![CardStats {
        index: Some(0),
        util: Some(42),
        ..Default::default()
    }]
}

/// The static block that lists that same card, so `HwState` builds a GPU ring
/// for it.
fn one_card_static() -> StaticInfo {
    StaticInfo {
        gpus: vec![GpuStatic {
            index: 0,
            name: Some("fake card".to_owned()),
            bus: None,
        }],
        cpu_name: Some("fake cpu".to_owned()),
        cores: Some(1),
        threads: Some(2),
        driver: Some("0.0".to_owned()),
        cuda: Some("0.0".to_owned()),
    }
}

/// Poll `handle.snapshot()` every [`POLL`] until its `hardware` is `Some`, or
/// [`SNAPSHOT_BOUND`] runs out. The bound is what keeps a broken boot hook from
/// hanging the run.
fn wait_for_hardware(handle: &TelemetryHandle) -> Arc<Value> {
    let until = Instant::now() + SNAPSHOT_BOUND;
    loop {
        let snapshot = handle.snapshot();
        if let Some(hardware) = snapshot.hardware.clone() {
            return hardware;
        }
        assert!(
            Instant::now() < until,
            "the hub published no hardware snapshot within {SNAPSHOT_BOUND:?}"
        );
        std::thread::sleep(POLL);
    }
}

/// The `now.gpus` array of a hardware view, or a `panic!` naming what is
/// missing.
fn now_gpus(hardware: &Value) -> Vec<Value> {
    let Some(gpus) = hardware
        .get("now")
        .and_then(|now| now.get("gpus"))
        .and_then(Value::as_array)
    else {
        panic!("the hardware view carries now.gpus");
    };
    gpus.clone()
}

/// (a) The boot hook delivers a hardware snapshot: the sampler's first sample
/// reaches the hub, and `shutdown` ends the hub cleanly.
#[test]
fn boot_delivers_a_hardware_snapshot() {
    let hw = FakeHardware::new();
    hw.set_card_stats(Some(one_card()));
    hw.set_card_static(Some(one_card_static()));
    let boot = TelemetryBoot::start(CAP, Arc::new(hw), vec![0], PathBuf::from("/"), PERIOD, DEADLINE);
    let handle = boot.handle.clone();
    let hardware = wait_for_hardware(&handle);
    let gpus = now_gpus(&hardware);
    let Some(card) = gpus.first() else {
        panic!("the one scripted card reaches the snapshot, got {} cards", gpus.len());
    };
    assert_eq!(
        card.get("util").and_then(Value::as_u64),
        Some(42),
        "the snapshot's now.gpus[0].util is the fake's value"
    );
    assert_eq!(
        card.get("index").and_then(Value::as_u64),
        Some(0),
        "the snapshot's now.gpus[0].index is the card the sampler reads"
    );
    assert!(boot.shutdown(), "the hub joins cleanly once the sampler has stopped");
}

/// A machine whose card read is SLOW: [`SLOW_READ`] inside every read, so a
/// tick is still in flight when a stop is signalled. That is what makes the
/// ORDER of `shutdown` observable - see (b).
struct SlowCardHardware;

impl Hardware for SlowCardHardware {
    fn card_count(&self) -> Result<u32, HwError> {
        Ok(1)
    }

    fn cards(&self) -> Result<Vec<CardReading>, HwError> {
        Ok(Vec::new())
    }

    fn available_ram_mib(&self) -> Result<u64, HwError> {
        Ok(1024)
    }

    fn pid_memory_mib(&self, _pid: u32) -> Result<Option<u64>, HwError> {
        Ok(None)
    }

    fn pid_identity(&self, _pid: u32) -> Result<Option<PidIdentity>, HwError> {
        Ok(None)
    }

    fn card_stats(&self, indices: &[u32]) -> Result<Vec<CardStats>, HwError> {
        std::thread::sleep(SLOW_READ);
        Ok(indices
            .iter()
            .map(|&index| CardStats {
                index: Some(index),
                util: Some(42),
                ..Default::default()
            })
            .collect())
    }

    fn card_static(&self, indices: &[u32]) -> Result<StaticInfo, HwError> {
        Ok(StaticInfo {
            gpus: indices
                .iter()
                .map(|&index| GpuStatic {
                    index,
                    name: None,
                    bus: None,
                })
                .collect(),
            ..Default::default()
        })
    }
}

/// (b) `shutdown` stops the sampler FIRST and the hub after, and the order is
/// what keeps a send from racing the hub's end. A slow card read is what makes
/// it observable: this machine is always mid-read when the stop is signalled,
/// so a sampler that was not stopped AND JOINED before the hub ends delivers
/// that in-flight sample to a closed inbox and the drop counter moves. What the
/// case proves: `shutdown` answers `true` (the hub thread joined inside the
/// bound), a send after it drops on the closed inbox (the hub thread is gone),
/// the drop counter then stays put for longer than one slow read (no sampler
/// thread is left to send), and a second boot in the same process works too.
#[test]
fn shutdown_stops_the_sampler_before_the_hub() {
    let boot = TelemetryBoot::start(
        CAP,
        Arc::new(SlowCardHardware),
        vec![0],
        PathBuf::from("/"),
        PERIOD,
        SLOW_DEADLINE,
    );
    let handle = boot.handle.clone();
    let _ = wait_for_hardware(&handle);
    // The first sample has landed, so the sampler is now between ticks or
    // mid-read of the next one; this tail puts it mid-read, with most of the
    // read still to run when `shutdown` is called.
    std::thread::sleep(MID_READ_TAIL);
    assert!(boot.shutdown(), "the first boot's hub joins cleanly");
    let dropped = handle.dropped();
    handle.send(TelemetryMsg::Gauge {
        name: "after_shutdown".to_owned(),
        labels: Vec::new(),
        value: 1.0,
    });
    assert_eq!(
        handle.dropped(),
        dropped + 1,
        "the inbox is closed, so the hub thread really ended"
    );
    // Longer than one slow read: a sampler left running would finish its
    // in-flight tick here and drop that sample on the closed inbox.
    std::thread::sleep(WATCH);
    assert_eq!(
        handle.dropped(),
        dropped + 1,
        "the sampler was stopped and joined before the hub, so no send races the closed inbox"
    );

    let second = TelemetryBoot::start(
        CAP,
        Arc::new(SlowCardHardware),
        vec![0],
        PathBuf::from("/"),
        PERIOD,
        SLOW_DEADLINE,
    );
    let hardware = wait_for_hardware(&second.handle);
    assert_eq!(
        now_gpus(&hardware)
            .first()
            .and_then(|c| c.get("util"))
            .and_then(Value::as_u64),
        Some(42),
        "a second boot in the same process delivers a snapshot too"
    );
    assert!(second.shutdown(), "the second boot's hub joins cleanly as well");
}

/// (c) A machine with no readable cards still boots: the sampler reports the
/// no-card block, so the snapshot's hardware arrives with an empty `now.gpus`.
#[test]
fn no_cards_still_boots() {
    let hw = FakeHardware::new();
    hw.set_card_stats(None); // card_stats -> Err(Unsupported) -> no cards
    hw.set_card_static(None); // card_static -> Err(Unsupported) -> the no-card block
    let boot = TelemetryBoot::start(CAP, Arc::new(hw), Vec::new(), PathBuf::from("/"), PERIOD, DEADLINE);
    let hardware = wait_for_hardware(&boot.handle);
    let gpus = now_gpus(&hardware);
    assert!(
        gpus.is_empty(),
        "no cards: now.gpus is empty ({} cards), and the block still arrives",
        gpus.len()
    );
    assert!(boot.shutdown(), "the hub joins cleanly with no cards either");
}

/// A machine whose readings follow the `indices` it is asked for: one card per
/// index, listed statically under the same indices. `FakeHardware` answers one
/// fixed script whatever the indices, so only a machine that reads its
/// `indices` can show that the boot hook samples the cards it was given.
struct PerIndexHardware;

impl Hardware for PerIndexHardware {
    fn card_count(&self) -> Result<u32, HwError> {
        Ok(2)
    }

    fn cards(&self) -> Result<Vec<CardReading>, HwError> {
        Ok(Vec::new())
    }

    fn available_ram_mib(&self) -> Result<u64, HwError> {
        Ok(1024)
    }

    fn pid_memory_mib(&self, _pid: u32) -> Result<Option<u64>, HwError> {
        Ok(None)
    }

    fn pid_identity(&self, _pid: u32) -> Result<Option<PidIdentity>, HwError> {
        Ok(None)
    }

    fn card_stats(&self, indices: &[u32]) -> Result<Vec<CardStats>, HwError> {
        Ok(indices
            .iter()
            .map(|&index| CardStats {
                index: Some(index),
                util: Some(index + 10),
                ..Default::default()
            })
            .collect())
    }

    fn card_static(&self, indices: &[u32]) -> Result<StaticInfo, HwError> {
        Ok(StaticInfo {
            gpus: indices
                .iter()
                .map(|&index| GpuStatic {
                    index,
                    name: None,
                    bus: None,
                })
                .collect(),
            ..Default::default()
        })
    }
}

/// (d) Every card the boot hook is given is sampled: the machine answers one
/// card per index it is asked for, so a hook that dropped the list would
/// deliver an empty `now.gpus` instead.
#[test]
fn boot_samples_every_index_it_is_given() {
    let boot = TelemetryBoot::start(
        CAP,
        Arc::new(PerIndexHardware),
        vec![0, 1],
        PathBuf::from("/"),
        PERIOD,
        DEADLINE,
    );
    let hardware = wait_for_hardware(&boot.handle);
    let gpus = now_gpus(&hardware);
    assert_eq!(gpus.len(), 2, "both cards the boot hook was given reach the snapshot");
    for (card, util) in gpus.iter().zip([10, 11]) {
        assert_eq!(
            card.get("util").and_then(Value::as_u64),
            Some(util),
            "the card at index {} carries its own reading",
            util - 10
        );
    }
    assert!(boot.shutdown(), "the hub joins cleanly");
}
