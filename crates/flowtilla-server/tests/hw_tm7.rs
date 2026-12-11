//! The hardware sampler (lane E, TM7): the golden replay, the pure `HwState`
//! rings and `_r2`, and the sampler's threads, deadline and stop.
//!
//! Python: basalt @ 0db0a4faa, `serve/util/telemetry.py`. Every case under
//! `tests/data/hw_tm7/goldens/` is a list of the dicts `sample()` returned
//! plus the exact `snapshot()` after each `record`; the corpus is written by
//! `BASALT_REF=<basalt tree> python3 -I crates/flowtilla-server/tests/data/hw_tm7/gen.py`;
//! never edit a golden by hand. The replay rebuilds each tick as an `HwSample`,
//! folds it through `HwState`, and pins `view()` against the golden - value and
//! key order - so the Rust port is held to the reference byte for byte.
//!
//! Like the other golden tests here, this file carries no `#![allow]`: every
//! `Result`/`Option` is unwrapped with `match` or `unwrap_or_else`/`map_or_else`
//! into a `panic!`, so the clippy `unwrap_used`/`expect_used` denies stay green.

use flowtilla_hw::card_stats::{CardStats, GpuStatic, HostStats, StaticInfo};
use flowtilla_hw::fake::FakeHardware;
use flowtilla_hw::hardware::{CardReading, Hardware, HwError, PidIdentity};
use flowtilla_server::telemetry::hw::{r2, Extra, HwSample, HwState, Sampler, HISTORY};
use flowtilla_server::telemetry::{Telemetry, TelemetryMsg};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The golden corpus root, relative to the crate (the generator writes here).
const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/hw_tm7");

/// Every golden-driven loop asserts a minimum count: the corpus must not
/// silently shrink to nothing.
const MIN_CASES: usize = 6;

// ---------------------------------------------------------------- goldens -> Rust types

fn u32_field(v: &Value, key: &str) -> Option<u32> {
    v.get(key).and_then(Value::as_u64).and_then(|x| u32::try_from(x).ok())
}

fn u64_field(v: &Value, key: &str) -> Option<u64> {
    v.get(key).and_then(Value::as_u64)
}

fn f64_field(v: &Value, key: &str) -> Option<f64> {
    v.get(key).and_then(Value::as_f64)
}

fn opt_str(v: &Value, key: &str) -> Option<String> {
    v.get(key).and_then(Value::as_str).map(str::to_owned)
}

/// One `now.gpus[i]` / `ticks[k].gpus[i]` object back into a [`CardStats`]:
/// integer figures via `as_u64`, float figures via `as_f64`, `throttle` via
/// `as_str`, absent-or-null via `None`.
fn card_from_value(v: &Value) -> CardStats {
    CardStats {
        index: u32_field(v, "index"),
        util: u32_field(v, "util"),
        mem_used: u64_field(v, "mem_used"),
        mem_total: u64_field(v, "mem_total"),
        temp: u32_field(v, "temp"),
        power: f64_field(v, "power"),
        power_limit: f64_field(v, "power_limit"),
        pcie_gen: u32_field(v, "pcie_gen"),
        pcie_gen_max: u32_field(v, "pcie_gen_max"),
        pcie_width: u32_field(v, "pcie_width"),
        pcie_rx_mb: f64_field(v, "pcie_rx_mb"),
        pcie_tx_mb: f64_field(v, "pcie_tx_mb"),
        sm_clock: u32_field(v, "sm_clock"),
        mem_clock: u32_field(v, "mem_clock"),
        throttle: opt_str(v, "throttle"),
    }
}

fn host_from_tick(t: &Value) -> HostStats {
    HostStats {
        cpu: f64_field(t, "cpu"),
        cpu_cores: t
            .get("cpu_cores")
            .and_then(Value::as_array)
            .map(|arr| arr.iter().filter_map(Value::as_f64).collect()),
        ram_used: u64_field(t, "ram_used"),
        ram_total: u64_field(t, "ram_total"),
        ram_cached: u64_field(t, "ram_cached"),
        disk_read_mb: f64_field(t, "disk_read_mb"),
    }
}

/// The tick's `extra()` keys back into an [`Extra`]: `slot_tok_s` is `None`
/// when the key is absent (Python's `if "slot_tok_s" in s`) and `Some` when it
/// is a list.
fn extra_from_tick(t: &Value) -> Extra {
    Extra {
        tok_s: f64_field(t, "tok_s"),
        prefill_tok_s_mean: f64_field(t, "prefill_tok_s_mean"),
        slot_tok_s: t
            .get("slot_tok_s")
            .and_then(Value::as_array)
            .map(|arr| arr.iter().map(Value::as_f64).collect()),
    }
}

fn static_from_value(v: &Value) -> StaticInfo {
    StaticInfo {
        gpus: v
            .get("gpus")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .map(|g| GpuStatic {
                        index: u32_field(g, "index").unwrap_or(0),
                        name: opt_str(g, "name"),
                        bus: opt_str(g, "bus"),
                    })
                    .collect()
            })
            .unwrap_or_default(),
        cpu_name: opt_str(v, "cpu_name"),
        cores: u32_field(v, "cores"),
        threads: u32_field(v, "threads"),
        driver: opt_str(v, "driver"),
        cuda: opt_str(v, "cuda"),
    }
}

fn golden_cases() -> Vec<(String, Value)> {
    let dir = Path::new(DATA).join("goldens");
    let read_dir = match fs::read_dir(&dir) {
        Ok(entries) => entries,
        Err(e) => panic!("cannot read the golden dir {}: {e}", dir.display()),
    };
    let mut files: Vec<PathBuf> = Vec::new();
    for entry in read_dir {
        let entry = match entry {
            Ok(entry) => entry,
            Err(e) => panic!("a golden dir entry: {e}"),
        };
        let path = entry.path();
        if path.extension().is_some_and(|ext| ext == "json") {
            files.push(path);
        }
    }
    files.sort();
    files
        .into_iter()
        .map(|path| {
            let text = match fs::read_to_string(&path) {
                Ok(text) => text,
                Err(e) => panic!("cannot read {}: {e}", path.display()),
            };
            let value = match serde_json::from_str(&text) {
                Ok(value) => value,
                Err(e) => panic!("{}: invalid JSON: {e}", path.display()),
            };
            let name = match path.file_name() {
                Some(name) => name.to_string_lossy().into_owned(),
                None => String::new(),
            };
            (name, value)
        })
        .collect()
}

// ---------------------------------------------------------------- a. golden replay

#[test]
fn hw_tm7_golden_replay_matches_every_case() {
    let cases = golden_cases();
    assert!(
        cases.len() >= MIN_CASES,
        "at least {MIN_CASES} golden cases, got {}",
        cases.len()
    );
    for (fname, case) in &cases {
        let Some(ticks) = case.get("ticks").and_then(Value::as_array) else {
            panic!("{fname}: a ticks array")
        };
        let Some(expected) = case.get("expected").and_then(Value::as_array) else {
            panic!("{fname}: an expected array")
        };
        assert_eq!(ticks.len(), expected.len(), "{fname}: ticks and expected must align");
        let Some(static_block) = case.get("static") else {
            panic!("{fname}: a static block")
        };
        let static_info = Arc::new(static_from_value(static_block));
        let mut state = HwState::default();
        for (k, tick) in ticks.iter().enumerate() {
            let sample = HwSample {
                gpus: tick
                    .get("gpus")
                    .and_then(Value::as_array)
                    .map(|arr| arr.iter().map(card_from_value).collect())
                    .unwrap_or_default(),
                host: host_from_tick(tick),
                extra: extra_from_tick(tick),
                static_info: Arc::clone(&static_info),
            };
            state.apply(sample);
            let Some(view) = state.view() else {
                panic!("{fname} tick {k}: a view after apply")
            };
            let exp = &expected[k];
            assert_eq!(&*view, exp, "{fname} tick {k}: the snapshot value");
            assert_eq!(
                serde_json::to_string(&*view).unwrap_or_else(|e| panic!("serialize view: {e}")),
                serde_json::to_string(exp).unwrap_or_else(|e| panic!("serialize expected: {e}")),
                "{fname} tick {k}: the snapshot key order"
            );
        }
    }
}

// ---------------------------------------------------------------- b. rolls at 60

fn roll_static() -> Arc<StaticInfo> {
    Arc::new(StaticInfo {
        gpus: vec![GpuStatic {
            index: 0,
            name: Some("Test GPU 0".to_owned()),
            bus: Some("0000:01:00.0".to_owned()),
        }],
        cpu_name: Some("Test CPU".to_owned()),
        cores: Some(4),
        threads: Some(8),
        driver: Some("550.54.14".to_owned()),
        cuda: Some("12.4".to_owned()),
    })
}

/// One sample whose every ring figure is a function of the tick, so the roll at
/// 60 is visible in each ring.
fn roll_sample(i: u32) -> HwSample {
    let f = f64::from(i);
    HwSample {
        gpus: vec![CardStats {
            index: Some(0),
            util: Some(i),
            power: Some(f + 0.5),
            temp: Some(40 + (i % 20)),
            ..Default::default()
        }],
        host: HostStats {
            cpu: Some(1.0),
            cpu_cores: Some(vec![1.0, 2.0]),
            ram_used: Some(10),
            ram_total: Some(100),
            ram_cached: Some(5),
            disk_read_mb: Some(f * 1.5),
        },
        extra: Extra {
            tok_s: Some(f),
            prefill_tok_s_mean: Some(f + 0.5),
            slot_tok_s: Some(vec![Some(f)]),
        },
        static_info: roll_static(),
    }
}

#[test]
fn hw_tm7_rings_roll_at_sixty() {
    assert_eq!(HISTORY, 60, "the history bound is Python's HISTORY");
    let mut state = HwState::default();
    for i in 0..61u32 {
        state.apply(roll_sample(i));
    }
    let Some(view) = state.view() else {
        panic!("a view after 61 applies")
    };
    let v = &*view;
    // Every ring holds exactly HISTORY values...
    let Some(tok) = v["history"]["tok_s"].as_array() else {
        panic!("tok_s array")
    };
    let Some(prefill) = v["history"]["prefill_tok_s_mean"].as_array() else {
        panic!("prefill array")
    };
    let Some(disk) = v["now"]["disk_hist"].as_array() else {
        panic!("disk_hist array")
    };
    let Some(gpu) = v["history"]["gpus"].as_array() else {
        panic!("gpus array")
    };
    let Some(util) = gpu[0]["util"].as_array() else {
        panic!("util array")
    };
    let Some(power) = gpu[0]["power"].as_array() else {
        panic!("power array")
    };
    let Some(temp) = gpu[0]["temp"].as_array() else {
        panic!("temp array")
    };
    let Some(slot) = v["history"]["slot_tok_s"].as_array() else {
        panic!("slot array")
    };
    assert_eq!(tok.len(), HISTORY, "tok_s ring");
    assert_eq!(prefill.len(), HISTORY, "prefill ring");
    assert_eq!(disk.len(), HISTORY, "disk ring");
    assert_eq!(util.len(), HISTORY, "gpu util ring");
    assert_eq!(power.len(), HISTORY, "gpu power ring");
    assert_eq!(temp.len(), HISTORY, "gpu temp ring");
    assert_eq!(slot.len(), 1, "one slot column");
    let Some(column) = slot[0].as_array() else {
        panic!("slot column")
    };
    assert_eq!(column.len(), HISTORY, "slot ring");
    // ...and the oldest reading is gone: the first value left is tick 2's
    // (index 1), not tick 1's (index 0).
    assert_eq!(tok[0], json!(1.0), "tok_s rolled: first is tick 2's");
    assert_eq!(prefill[0], json!(1.5), "prefill rolled");
    assert_eq!(disk[0], json!(1.5), "disk rolled");
    assert_eq!(util[0], json!(1), "gpu util rolled");
    assert_eq!(power[0], json!(1.5), "gpu power rolled");
    assert_eq!(temp[0], json!(41), "gpu temp rolled");
    // The last value is the 61st tick's (index 60).
    assert_eq!(tok[59], json!(60.0), "tok_s last is tick 61's");
}

// ---------------------------------------------------------------- c. _r2

#[test]
fn hw_tm7_r2_matches_python_round() {
    // The floats the goldens pin, rounded exactly as Python's round(v, 2).
    assert_eq!(r2(&json!(2.675)), json!(2.67));
    assert_eq!(r2(&json!(0.125)), json!(0.12));
    assert_eq!(r2(&json!(1.005)), json!(1.0));
    assert_eq!(r2(&json!(250.126)), json!(250.13));
    // Ints pass through untouched, and so does null.
    assert_eq!(r2(&json!(5)), json!(5));
    assert_eq!(r2(&json!(-42)), json!(-42));
    assert_eq!(r2(&Value::Null), Value::Null);
    // A float that needs no rounding keeps its value.
    assert_eq!(r2(&json!(12.5)), json!(12.5));
}

// ---------------------------------------------------------------- d. unreadable card

#[test]
fn hw_tm7_unreadable_card_gets_none() {
    // Two cards in the static list; the sample carries card 0 with figures and
    // card 1 with only its index set (what an unreadable card looks like).
    let static_info = Arc::new(StaticInfo {
        gpus: vec![
            GpuStatic {
                index: 0,
                name: Some("Test GPU 0".to_owned()),
                bus: None,
            },
            GpuStatic {
                index: 1,
                name: Some("Test GPU 1".to_owned()),
                bus: None,
            },
        ],
        cpu_name: Some("Test CPU".to_owned()),
        cores: Some(4),
        threads: Some(8),
        driver: None,
        cuda: None,
    });
    let sample = HwSample {
        gpus: vec![
            CardStats {
                index: Some(0),
                util: Some(55),
                power: Some(250.5),
                temp: Some(45),
                ..Default::default()
            },
            CardStats {
                index: Some(1),
                ..Default::default()
            },
        ],
        host: HostStats {
            cpu: Some(1.0),
            cpu_cores: Some(vec![1.0]),
            ram_used: Some(1),
            ram_total: Some(2),
            ram_cached: Some(3),
            disk_read_mb: Some(1.0),
        },
        extra: Extra::default(),
        static_info: Arc::clone(&static_info),
    };
    let mut state = HwState::default();
    state.apply(sample);
    let Some(view) = state.view() else { panic!("a view") };
    let v = &*view;
    let Some(gpus) = v["history"]["gpus"].as_array() else {
        panic!("gpus array")
    };
    assert_eq!(gpus.len(), 2, "both static cards keep a history entry");
    // Card 0's rings carry its figures.
    assert_eq!(gpus[0]["index"], json!(0));
    assert_eq!(gpus[0]["util"], json!([55]));
    assert_eq!(gpus[0]["power"], json!([250.5]));
    assert_eq!(gpus[0]["temp"], json!([45]));
    // Card 1's rings take None for every figure - never 0.
    assert_eq!(gpus[1]["index"], json!(1));
    assert_eq!(gpus[1]["util"], json!([null]), "unreadable card's util is None");
    assert_eq!(gpus[1]["power"], json!([null]), "unreadable card's power is None");
    assert_eq!(gpus[1]["temp"], json!([null]), "unreadable card's temp is None");
    // And now.gpus keeps the raw None figures for card 1.
    let Some(now_gpus) = v["now"]["gpus"].as_array() else {
        panic!("now gpus")
    };
    assert_eq!(now_gpus[1]["util"], Value::Null);
    assert_eq!(now_gpus[1]["power"], Value::Null);
}

// ---------------------------------------------------------------- test Hardware impls

/// A [`Hardware`] that records which thread ran `card_stats`, so a test can
/// prove the blocking read never runs on the hub's runtime thread. Every other
/// method answers [`HwError::Unsupported`].
struct ThreadRecordingHardware {
    helper_seen: AtomicBool,
    telemetry_seen: AtomicBool,
}

impl ThreadRecordingHardware {
    fn new() -> Self {
        Self {
            helper_seen: AtomicBool::new(false),
            telemetry_seen: AtomicBool::new(false),
        }
    }
}

impl Hardware for ThreadRecordingHardware {
    fn card_count(&self) -> Result<u32, HwError> {
        Err(HwError::Unsupported)
    }
    fn cards(&self) -> Result<Vec<CardReading>, HwError> {
        Err(HwError::Unsupported)
    }
    fn available_ram_mib(&self) -> Result<u64, HwError> {
        Err(HwError::Unsupported)
    }
    fn pid_memory_mib(&self, _pid: u32) -> Result<Option<u64>, HwError> {
        Err(HwError::Unsupported)
    }
    fn pid_identity(&self, _pid: u32) -> Result<Option<PidIdentity>, HwError> {
        Err(HwError::Unsupported)
    }
    fn card_stats(&self, indices: &[u32]) -> Result<Vec<CardStats>, HwError> {
        let current = std::thread::current();
        let name = current.name();
        if name == Some("flowtilla-hw-read") {
            self.helper_seen.store(true, Ordering::SeqCst);
        }
        if name == Some("flowtilla-telemetry") {
            self.telemetry_seen.store(true, Ordering::SeqCst);
        }
        Ok(indices
            .iter()
            .map(|&i| CardStats {
                index: Some(i),
                util: Some(50),
                ..Default::default()
            })
            .collect())
    }
    fn card_static(&self, indices: &[u32]) -> Result<StaticInfo, HwError> {
        Ok(StaticInfo {
            gpus: indices
                .iter()
                .map(|&i| GpuStatic {
                    index: i,
                    name: Some(format!("Test GPU {i}")),
                    bus: None,
                })
                .collect(),
            cpu_name: Some("Test CPU".to_owned()),
            cores: Some(4),
            threads: Some(8),
            driver: None,
            cuda: None,
        })
    }
}

/// A [`Hardware`] whose first `card_stats` blocks on a rendezvous the test
/// holds, so a test can drive the deadline and the no-second-read rule. The
/// [`mpsc::SyncSender`] is `Sync`, so the struct stays `Send + Sync` (a plain
/// `Receiver` is not `Sync` and could not live in a `Hardware`).
struct BlockingHardware {
    calls: AtomicUsize,
    release: mpsc::SyncSender<()>,
}

impl BlockingHardware {
    fn new(release: mpsc::SyncSender<()>) -> Self {
        Self {
            calls: AtomicUsize::new(0),
            release,
        }
    }
}

impl Hardware for BlockingHardware {
    fn card_count(&self) -> Result<u32, HwError> {
        Err(HwError::Unsupported)
    }
    fn cards(&self) -> Result<Vec<CardReading>, HwError> {
        Err(HwError::Unsupported)
    }
    fn available_ram_mib(&self) -> Result<u64, HwError> {
        Err(HwError::Unsupported)
    }
    fn pid_memory_mib(&self, _pid: u32) -> Result<Option<u64>, HwError> {
        Err(HwError::Unsupported)
    }
    fn pid_identity(&self, _pid: u32) -> Result<Option<PidIdentity>, HwError> {
        Err(HwError::Unsupported)
    }
    fn card_stats(&self, indices: &[u32]) -> Result<Vec<CardStats>, HwError> {
        if self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
            // The first read blocks until the test releases the rendezvous. If
            // the test has gone away the send fails and the read returns, so a
            // failing test never wedges the helper thread.
            let _ = self.release.send(());
        }
        Ok(indices
            .iter()
            .map(|&i| CardStats {
                index: Some(i),
                util: Some(42),
                ..Default::default()
            })
            .collect())
    }
    fn card_static(&self, indices: &[u32]) -> Result<StaticInfo, HwError> {
        Ok(StaticInfo {
            gpus: indices
                .iter()
                .map(|&i| GpuStatic {
                    index: i,
                    name: Some(format!("Test GPU {i}")),
                    bus: None,
                })
                .collect(),
            cpu_name: Some("Test CPU".to_owned()),
            cores: Some(4),
            threads: Some(8),
            driver: None,
            cuda: None,
        })
    }
}

/// A [`Hardware`] whose `card_static` blocks on a rendezvous the test holds, so
/// a test can prove the one-off static read has a deadline: a hung NVML must
/// not block the sampler, and `stop()` must still return. `card_stats` counts
/// its calls and returns readable cards: no card read may start while the
/// static read is out. As with [`BlockingHardware`], the rendezvous is a
/// [`mpsc::SyncSender`] (so the struct stays `Send + Sync`), and a send that
/// fails because the test has gone away lets the read return, so a failing
/// test never wedges the helper thread.
struct StaticBlockingHardware {
    stats_calls: AtomicUsize,
    release: mpsc::SyncSender<()>,
}

impl StaticBlockingHardware {
    fn new(release: mpsc::SyncSender<()>) -> Self {
        Self {
            stats_calls: AtomicUsize::new(0),
            release,
        }
    }
}

impl Hardware for StaticBlockingHardware {
    fn card_count(&self) -> Result<u32, HwError> {
        Err(HwError::Unsupported)
    }
    fn cards(&self) -> Result<Vec<CardReading>, HwError> {
        Err(HwError::Unsupported)
    }
    fn available_ram_mib(&self) -> Result<u64, HwError> {
        Err(HwError::Unsupported)
    }
    fn pid_memory_mib(&self, _pid: u32) -> Result<Option<u64>, HwError> {
        Err(HwError::Unsupported)
    }
    fn pid_identity(&self, _pid: u32) -> Result<Option<PidIdentity>, HwError> {
        Err(HwError::Unsupported)
    }
    fn card_stats(&self, indices: &[u32]) -> Result<Vec<CardStats>, HwError> {
        self.stats_calls.fetch_add(1, Ordering::SeqCst);
        Ok(indices
            .iter()
            .map(|&i| CardStats {
                index: Some(i),
                util: Some(42),
                ..Default::default()
            })
            .collect())
    }
    fn card_static(&self, indices: &[u32]) -> Result<StaticInfo, HwError> {
        // The static read is hung until the test releases the rendezvous.
        let _ = self.release.send(());
        Ok(StaticInfo {
            gpus: indices
                .iter()
                .map(|&i| GpuStatic {
                    index: i,
                    name: Some(format!("Test GPU {i}")),
                    bus: None,
                })
                .collect(),
            cpu_name: Some("Test CPU".to_owned()),
            cores: Some(4),
            threads: Some(8),
            driver: None,
            cuda: None,
        })
    }
}

/// A [`Hardware`] whose first `card_stats` panics on its helper thread and
/// returns readable cards after, so a test can prove a panicking read is seen
/// as Disconnected and the sampler recovers instead of reporting None cards
/// forever.
struct PanickingHardware {
    calls: AtomicUsize,
}

impl Hardware for PanickingHardware {
    fn card_count(&self) -> Result<u32, HwError> {
        Err(HwError::Unsupported)
    }
    fn cards(&self) -> Result<Vec<CardReading>, HwError> {
        Err(HwError::Unsupported)
    }
    fn available_ram_mib(&self) -> Result<u64, HwError> {
        Err(HwError::Unsupported)
    }
    fn pid_memory_mib(&self, _pid: u32) -> Result<Option<u64>, HwError> {
        Err(HwError::Unsupported)
    }
    fn pid_identity(&self, _pid: u32) -> Result<Option<PidIdentity>, HwError> {
        Err(HwError::Unsupported)
    }
    fn card_stats(&self, indices: &[u32]) -> Result<Vec<CardStats>, HwError> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst);
        if call != 0 {
            return Ok(indices
                .iter()
                .map(|&i| CardStats {
                    index: Some(i),
                    util: Some(77),
                    ..Default::default()
                })
                .collect());
        }
        panic!("the first card read panics");
    }
    fn card_static(&self, indices: &[u32]) -> Result<StaticInfo, HwError> {
        Ok(StaticInfo {
            gpus: indices
                .iter()
                .map(|&i| GpuStatic {
                    index: i,
                    name: Some(format!("Test GPU {i}")),
                    bus: None,
                })
                .collect(),
            cpu_name: Some("Test CPU".to_owned()),
            cores: Some(4),
            threads: Some(8),
            driver: None,
            cuda: None,
        })
    }
}

/// A [`Hardware`] whose `card_static` panics on its helper thread while
/// `card_stats` returns readable cards, so a test can prove a panicking static
/// read clears the pending static block instead of leaving every tick waiting
/// for a result that can never come.
struct PanickingStaticHardware;

impl Hardware for PanickingStaticHardware {
    fn card_count(&self) -> Result<u32, HwError> {
        Err(HwError::Unsupported)
    }
    fn cards(&self) -> Result<Vec<CardReading>, HwError> {
        Err(HwError::Unsupported)
    }
    fn available_ram_mib(&self) -> Result<u64, HwError> {
        Err(HwError::Unsupported)
    }
    fn pid_memory_mib(&self, _pid: u32) -> Result<Option<u64>, HwError> {
        Err(HwError::Unsupported)
    }
    fn pid_identity(&self, _pid: u32) -> Result<Option<PidIdentity>, HwError> {
        Err(HwError::Unsupported)
    }
    fn card_stats(&self, indices: &[u32]) -> Result<Vec<CardStats>, HwError> {
        Ok(indices
            .iter()
            .map(|&i| CardStats {
                index: Some(i),
                util: Some(77),
                ..Default::default()
            })
            .collect())
    }
    fn card_static(&self, _indices: &[u32]) -> Result<StaticInfo, HwError> {
        panic!("the static read panics");
    }
}

// ---------------------------------------------------------------- e. no NVML

#[test]
fn hw_tm7_no_nvml_means_absent_gpu_sections() {
    let hw = FakeHardware::new();
    hw.set_card_stats(None); // card_stats -> Err(Unsupported)
    hw.set_card_static(None); // card_static -> Err(Unsupported) -> the no-card block
    let (tx, rx) = mpsc::channel::<HwSample>();
    let sampler = Sampler::start(
        Arc::new(hw),
        vec![0],
        PathBuf::from("/"),
        Box::new(Extra::default),
        Box::new(move |s| {
            let _ = tx.send(s);
        }),
        Duration::from_millis(20),
        Duration::from_millis(50),
    );
    let sample = match rx.recv_timeout(Duration::from_secs(2)) {
        Ok(sample) => sample,
        Err(e) => panic!("a sample arrives even with no NVML: {e:?}"),
    };
    let mut state = HwState::default();
    state.apply(sample);
    let Some(view) = state.view() else { panic!("a view") };
    let v = &*view;
    assert_eq!(v["now"]["gpus"], json!([]), "no NVML: now.gpus is empty");
    assert_eq!(v["history"]["gpus"], json!([]), "no NVML: history.gpus is empty");
    assert_eq!(v["static"]["gpus"], json!([]), "no NVML: static.gpus is empty");
    assert_eq!(v["static"]["driver"], Value::Null, "no NVML: driver is absent");
    assert_eq!(v["static"]["cuda"], Value::Null, "no NVML: cuda is absent");
    // The host section is still there.
    let Some(now) = v["now"].as_object() else {
        panic!("now is an object")
    };
    for key in [
        "cpu",
        "ram_used",
        "ram_total",
        "cpu_cores",
        "ram_cached",
        "disk_read_mb",
    ] {
        assert!(now.contains_key(key), "the host key {key} is present");
    }
    sampler.stop();
}

// ---------------------------------------------------------------- f. off the runtime

#[test]
fn hw_tm7_card_read_runs_off_the_runtime_threads() {
    let hw = Arc::new(ThreadRecordingHardware::new());
    let (handle, thread) = Telemetry::start(8);
    let hub = handle.clone();
    let sampler = Sampler::start(
        hw.clone(),
        vec![0],
        PathBuf::from("/"),
        Box::new(Extra::default),
        Box::new(move |s| hub.send(TelemetryMsg::Hardware(Box::new(s)))),
        Duration::from_millis(20),
        Duration::from_millis(50),
    );
    // Wait for the hub to handle at least one Hardware message.
    let mut snap = handle.snapshot();
    for _ in 0..200 {
        if snap.hardware.is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
        snap = handle.snapshot();
    }
    assert!(
        snap.hardware.is_some(),
        "the hub folded a Hardware message into the view"
    );
    assert_eq!(
        snap.handled_on.as_deref(),
        Some("flowtilla-telemetry"),
        "the hub handled it on its own thread"
    );
    sampler.stop();
    assert!(thread.shutdown(), "the hub thread joined cleanly");
    assert!(
        hw.helper_seen.load(Ordering::SeqCst),
        "card_stats ran on the flowtilla-hw-read helper thread"
    );
    assert!(
        !hw.telemetry_seen.load(Ordering::SeqCst),
        "card_stats never ran on the flowtilla-telemetry thread"
    );
}

// ---------------------------------------------------------------- g. deadline

#[test]
fn hw_tm7_deadline_yields_none_and_no_second_read() {
    let (release_tx, release_rx) = mpsc::sync_channel::<()>(0);
    let hw = Arc::new(BlockingHardware::new(release_tx));
    let (tx, rx) = mpsc::channel::<HwSample>();
    let period = Duration::from_millis(20);
    let deadline = Duration::from_millis(50);
    let sampler = Sampler::start(
        hw.clone(),
        vec![0],
        PathBuf::from("/"),
        Box::new(Extra::default),
        Box::new(move |s| {
            let _ = tx.send(s);
        }),
        period,
        deadline,
    );
    // The first read is stuck, yet a sample still arrives within the deadline
    // bound, with None figures for the static index.
    let first = match rx.recv_timeout(deadline + Duration::from_millis(500)) {
        Ok(sample) => sample,
        Err(e) => panic!("no sample within the deadline bound: {e:?}"),
    };
    assert_eq!(first.gpus.len(), 1, "the stuck tick still lists the static card");
    assert_eq!(first.gpus[0].index, Some(0));
    assert_eq!(first.gpus[0].util, None, "a timed-out card's util is None");
    assert_eq!(first.gpus[0].power, None, "a timed-out card's power is None");
    assert_eq!(first.gpus[0].temp, None, "a timed-out card's temp is None");
    // While the read is stuck, no second card_stats call is started.
    std::thread::sleep(period * 3);
    assert_eq!(hw.calls.load(Ordering::SeqCst), 1, "no second read while one is stuck");
    // Release the stuck read; reads resume.
    release_rx
        .recv()
        .unwrap_or_else(|e| panic!("the stuck read reaches the rendezvous: {e:?}"));
    let mut resumed = false;
    for _ in 0..200 {
        if hw.calls.load(Ordering::SeqCst) >= 2 {
            resumed = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(resumed, "reads resume once the stuck read is released");
    sampler.stop();
}

// ---------------------------------------------------------------- h. stop joins

#[test]
fn hw_tm7_stop_joins_and_closes_the_sender() {
    let hw = FakeHardware::new();
    hw.set_card_stats(Some(vec![CardStats {
        index: Some(0),
        util: Some(50),
        ..Default::default()
    }]));
    hw.set_card_static(Some(StaticInfo {
        gpus: vec![GpuStatic {
            index: 0,
            name: Some("Test GPU 0".to_owned()),
            bus: None,
        }],
        cpu_name: Some("Test CPU".to_owned()),
        cores: Some(4),
        threads: Some(8),
        driver: None,
        cuda: None,
    }));
    let (tx, rx) = mpsc::channel::<HwSample>();
    let sampler = Sampler::start(
        Arc::new(hw),
        vec![0],
        PathBuf::from("/"),
        Box::new(Extra::default),
        Box::new(move |s| {
            let _ = tx.send(s);
        }),
        Duration::from_millis(20),
        Duration::from_millis(50),
    );
    // The sampler is running: at least one sample arrives.
    match rx.recv_timeout(Duration::from_secs(2)) {
        Ok(_) => {}
        Err(e) => panic!("a sample arrives before stop: {e:?}"),
    }
    // stop() ends the loop and joins the thread; the send closure (and its
    // Sender) is dropped with it.
    sampler.stop();
    // stop() joins the thread, so by the time it returns the send closure - and
    // the Sender it holds - is dropped. Draining the queued samples therefore
    // ends at Disconnected, never at Empty: an empty channel with a live sender
    // (Empty) means the thread is still running, i.e. stop() did not join.
    let mut drained_to_end = false;
    for _ in 0..100_000 {
        match rx.try_recv() {
            Ok(_) => {}
            Err(mpsc::TryRecvError::Disconnected) => {
                drained_to_end = true;
                break;
            }
            Err(mpsc::TryRecvError::Empty) => {
                panic!("stop() did not join: the sender is still live after the queue drained")
            }
        }
    }
    assert!(drained_to_end, "stop() did not close the sender");
    // And it stays closed: no further sample can arrive.
    assert!(matches!(rx.recv(), Err(mpsc::RecvError)));
}

// ---------------------------------------------------------------- i. static deadline

#[test]
fn hw_tm7_static_read_deadline_and_stop() {
    let (release_tx, release_rx) = mpsc::sync_channel::<()>(0);
    let hw = Arc::new(StaticBlockingHardware::new(release_tx));
    let (tx, rx) = mpsc::channel::<HwSample>();
    let period = Duration::from_millis(20);
    let deadline = Duration::from_millis(50);
    let sampler = Sampler::start(
        hw.clone(),
        vec![0],
        PathBuf::from("/"),
        Box::new(Extra::default),
        Box::new(move |s| {
            let _ = tx.send(s);
        }),
        period,
        deadline,
    );
    // The static read is hung: samples must still arrive, each carrying the
    // no-card static block (no gpus, no driver, no cuda).
    let mut saw_none_static = false;
    let bound = Instant::now() + Duration::from_secs(2);
    while Instant::now() < bound && !saw_none_static {
        let sample = match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(sample) => sample,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        };
        if sample.static_info.gpus.is_empty()
            && sample.static_info.driver.is_none()
            && sample.static_info.cuda.is_none()
        {
            saw_none_static = true;
            break;
        }
    }
    // stop() must return even while the static read is hung: run it on its own
    // thread and wait for its completion, so a hang fails the test instead of
    // hanging it.
    let (done_tx, done_rx) = mpsc::channel::<()>();
    let spawned = std::thread::Builder::new()
        .name("tm7-static-stop".to_owned())
        .spawn(move || {
            sampler.stop();
            let _ = done_tx.send(());
        });
    match spawned {
        Ok(_) => {}
        Err(e) => panic!("the stop thread starts: {e}"),
    }
    let started = Instant::now();
    match done_rx.recv_timeout(deadline + period + Duration::from_secs(2)) {
        Ok(()) => {}
        Err(e) => panic!("stop() returns while the static read is hung: {e:?}"),
    }
    let elapsed = started.elapsed();
    assert!(
        elapsed < deadline + period + Duration::from_secs(1),
        "stop() returns within deadline + period + margin, took {elapsed:?}"
    );
    assert!(
        saw_none_static,
        "while the static read is hung, the samples carry the no-card static block"
    );
    // While the static read was out it counted as the outstanding read: no
    // card read started.
    assert_eq!(
        hw.stats_calls.load(Ordering::SeqCst),
        0,
        "no card read starts while the static read is out"
    );
    // Release the hung static read so its helper thread ends.
    match release_rx.recv_timeout(Duration::from_secs(2)) {
        Ok(()) => {}
        Err(e) => panic!("the hung static read is released: {e:?}"),
    }
}

// ---------------------------------------------------------------- j. panicking read

#[test]
fn hw_tm7_panicking_read_clears_outstanding() {
    let hw = Arc::new(PanickingHardware {
        calls: AtomicUsize::new(0),
    });
    let (tx, rx) = mpsc::channel::<HwSample>();
    let sampler = Sampler::start(
        hw,
        vec![0],
        PathBuf::from("/"),
        Box::new(Extra::default),
        Box::new(move |s| {
            let _ = tx.send(s);
        }),
        Duration::from_millis(20),
        Duration::from_millis(50),
    );
    // The first read panics on its helper thread. Within a few periods a later
    // sample must carry real card figures: a panicking read clears the
    // outstanding read instead of leaving every tick reporting None cards.
    let mut seen_real = false;
    let bound = Instant::now() + Duration::from_secs(2);
    while Instant::now() < bound && !seen_real {
        let sample = match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(sample) => sample,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        };
        if sample.gpus.iter().any(|g| g.util == Some(77)) {
            seen_real = true;
            break;
        }
    }
    assert!(
        seen_real,
        "a panicking read clears the outstanding read: real cards arrive"
    );
    sampler.stop();
}

#[test]
fn hw_tm7_panicking_static_read_still_reads_cards() {
    let hw = Arc::new(PanickingStaticHardware);
    let (tx, rx) = mpsc::channel::<HwSample>();
    let sampler = Sampler::start(
        hw,
        vec![0],
        PathBuf::from("/"),
        Box::new(Extra::default),
        Box::new(move |s| {
            let _ = tx.send(s);
        }),
        Duration::from_millis(20),
        Duration::from_millis(50),
    );
    // The static read panics on its helper thread. Within a few periods a
    // later sample must carry real card figures: the panicking static read
    // drops its only sender, the sampler sees Disconnected, clears the pending
    // block and starts reading cards - instead of every tick waiting out the
    // deadline for a result that can never come.
    let mut seen_real = false;
    let bound = Instant::now() + Duration::from_secs(2);
    while Instant::now() < bound && !seen_real {
        let sample = match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(sample) => sample,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        };
        if sample.gpus.iter().any(|g| g.util == Some(77)) {
            seen_real = true;
            break;
        }
    }
    assert!(
        seen_real,
        "a panicking static read still reads cards: real cards arrive"
    );
    sampler.stop();
}

// ---------------------------------------------------------------- late static block

#[test]
fn hw_tm7_late_static_block_is_latched() {
    let mut state = HwState::default();
    let mut early = roll_sample(1);
    early.static_info = Arc::new(StaticInfo {
        gpus: Vec::new(),
        cpu_name: Some("Test CPU".to_owned()),
        cores: Some(4),
        threads: Some(8),
        driver: None,
        cuda: None,
    });
    state.apply(early);
    state.apply(roll_sample(2));
    state.apply(roll_sample(3));
    let Some(view) = state.view() else {
        panic!("no view after three samples");
    };
    let static_gpus = view
        .pointer("/static/gpus")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    assert_eq!(static_gpus, 1, "the late static block is not latched: {view}");
    let hist_gpus = view
        .pointer("/history/gpus")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    assert_eq!(
        hist_gpus, 1,
        "the GPU history is not rebuilt for the late static block: {view}"
    );
    let util = view.pointer("/history/gpus/0/util").cloned().unwrap_or(Value::Null);
    assert_eq!(util, json!([2, 3]), "the GPU rings start at the re-latch: {view}");
}
