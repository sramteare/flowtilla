//! The hardware sampler (lane E, TM7): the blocking NVML/procfs read off every
//! runtime thread, on its own named thread with a deadline, folded by the hub
//! into the last reading and a 60-sample history.
//!
//! Python: basalt @ 0db0a4faa `serve/util/telemetry.py`. The pure half of this
//! module is a port of `Telemetry.record` (354-366) and `Telemetry.snapshot`
//! (373-383): [`HwState::apply`] is `record`, [`HwState::view`] is `snapshot`,
//! and [`r2`] is `_r2` (264-265). The sampler half is the `_loop` (350-352)
//! with the blocking card read moved onto its own thread under a deadline, so
//! it never runs on the hub's single-threaded runtime.
//!
//! # Wiring
//!
//! `main.rs` (the integrator's file, not this task) builds the `send` closure
//! as `move |s| handle.send(TelemetryMsg::Hardware(Box::new(s)))`, where
//! `handle` is the [`TelemetryHandle`](crate::telemetry::TelemetryHandle): the
//! hub's `send` is a non-blocking `try_send`, so the sampler never blocks on
//! the hub. This module never names the hub - [`Sampler::start`] takes a plain
//! `send` closure, not a handle, so `telemetry::hw` does not depend on the
//! `telemetry` root (that would be a module cycle the `cycles` gate fails).
//!
//! # Threads
//!
//! One named thread `flowtilla-hw-sampler` runs the loop. The one-off static
//! read `Hardware::card_static` and each tick's blocking card read
//! `Hardware::card_stats` each run on their own helper thread
//! (`flowtilla-hw-static`, `flowtilla-hw-read`) that the sampler waits for with
//! `recv_timeout(deadline)`; a read that outlives the deadline is left to
//! finish and no second read is started while one is out. A static read that
//! fails, times out, or never arrives falls back to the no-card block, so a
//! hung NVML never blocks the sampler or its `stop()`.

use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use flowtilla_hw::card_stats::{static_host, CardStats, HostReader, HostStats, StaticInfo};
use flowtilla_hw::hardware::{Hardware, HwError};
use serde_json::{Map, Number, Value};

/// The name of the one thread the sampler loop runs on.
const SAMPLER_THREAD: &str = "flowtilla-hw-sampler";

/// The name of the helper thread each blocking card read runs on.
const READ_THREAD: &str = "flowtilla-hw-read";

/// The name of the helper thread the one-off static read runs on.
const STATIC_THREAD: &str = "flowtilla-hw-static";

/// How many samples each ring keeps: Python's `HISTORY` (basalt @ 0db0a4faa
/// serve/util/telemetry.py 16).
pub const HISTORY: usize = 60;

/// Python's `_r2` (basalt @ 0db0a4faa serve/util/telemetry.py 264-265): round a
/// float to two places exactly as `round(v, 2)` does - correctly rounded on the
/// exact binary value, ties to even - and let an int or `None` pass through.
///
/// The rounding is `format!("{v:.2}")` parsed back, never `(v * 100.0).round() /
/// 100.0`: the latter rounds half away from zero on a value that is not even the
/// nearest double, so it answers 2.68 for 2.675 where Python (and this) answer
/// 2.67, and 0.13 for 0.125 where Python answers 0.12.
#[must_use]
pub fn r2(v: &Value) -> Value {
    match v {
        Value::Number(n) if n.is_f64() => match n.as_f64() {
            Some(x) => {
                Number::from_f64(format!("{x:.2}").parse::<f64>().unwrap_or(x)).map_or_else(|| v.clone(), Value::Number)
            }
            None => v.clone(),
        },
        Value::Number(n) => Value::Number(n.clone()),
        Value::Null => Value::Null,
        Value::Bool(b) => Value::Bool(*b),
        Value::String(s) => Value::String(s.clone()),
        Value::Array(a) => Value::Array(a.clone()),
        Value::Object(o) => Value::Object(o.clone()),
    }
}

/// The server's own speeds, the `extra()` the wiring supplies (basalt @
/// 0db0a4faa serve/util/telemetry.py 269, 348-352). `slot_tok_s: None` means the
/// key is absent from the sample (Python's `if "slot_tok_s" in s`, 359) and no
/// row is pushed; `Some(rows)` means it is present and the row is pushed.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Extra {
    /// The decode speed, tokens/s, or `None` where the server reports none.
    pub tok_s: Option<f64>,
    /// The mean prefill speed, tokens/s, or `None`.
    pub prefill_tok_s_mean: Option<f64>,
    /// One slot's decode speed, tokens/s, per slot, or `None` where the sample
    /// carries no `slot_tok_s` key at all.
    pub slot_tok_s: Option<Vec<Option<f64>>>,
}

/// One hardware sample: every card the trait reports, the host figures, the
/// server's speeds and the static block read once at start. This is what the
/// sampler sends and [`HwState::apply`] folds.
#[derive(Debug, Clone)]
pub struct HwSample {
    /// Every card's figures for this tick. A card that could not be read keeps
    /// its place with the failed figures `None`; a timed-out tick carries the
    /// static list's indices with every figure `None`.
    pub gpus: Vec<CardStats>,
    /// The host sample: CPU load, RAM and the disk read rate.
    pub host: HostStats,
    /// The server's own speeds.
    pub extra: Extra,
    /// The static machine block, read once at start and shared by every sample.
    pub static_info: Arc<StaticInfo>,
}

/// The per-card history rings, one set per card in the static list.
#[derive(Default)]
struct GpuRings {
    util: Vec<Value>,
    power: Vec<Value>,
    temp: Vec<Value>,
}

/// The pure sampler state: Python's `Telemetry` history, minus the thread and
/// the clock. [`HwState::apply`] is `record` (basalt @ 0db0a4faa
/// serve/util/telemetry.py 354-366) and [`HwState::view`] is `snapshot`
/// (373-383). It holds no lock and no thread: the hub owns one and calls
/// `apply` from its single task.
#[derive(Default)]
pub struct HwState {
    /// The last sample as the dict Python's `record` stores in `self.now`.
    now: Option<Value>,
    /// The static block, captured from the first applied sample and replaced when a later sample carries a different one.
    static_value: Option<Value>,
    /// The static list's card indices, in order - the cards `gpu_hist` is built
    /// from (basalt @ 0db0a4faa serve/util/telemetry.py 280).
    static_indices: Vec<u32>,
    /// One ring set per static card, parallel to `static_indices`.
    gpu_rings: Vec<GpuRings>,
    tok_ring: Vec<Value>,
    prefill_ring: Vec<Value>,
    disk_ring: Vec<Value>,
    slot_hist: Vec<Vec<Value>>,
    /// The snapshot rebuilt inside `apply`, so `view` is an `Arc` clone.
    view_cache: Option<Arc<Value>>,
}

impl HwState {
    /// Fold one sample in, as Python's `record` does: the sample becomes `now`,
    /// the SERIES rings take `_r2` of their key (a missing key pushes `None`),
    /// `slot_tok_s` pushes a row only when present, and each card's `GPU_SERIES`
    /// rings take `_r2` of `util`, `power` and `temp` keyed by the card index -
    /// a card index the static list does not carry is ignored. Every ring holds
    /// at most [`HISTORY`] values. The snapshot is rebuilt here.
    pub fn apply(&mut self, sample: HwSample) {
        // The static block is latched from the first sample, and again when the
        // sampler replaces it - a static read that outlived its deadline and
        // arrived later: the card list and its GPU rings are rebuilt from it.
        let static_now = static_to_value(&sample.static_info);
        if self.static_value.as_ref() != Some(&static_now) {
            self.static_indices = sample.static_info.gpus.iter().map(|g| g.index).collect();
            self.gpu_rings = self.static_indices.iter().map(|_| GpuRings::default()).collect();
            self.static_value = Some(static_now);
        }
        let s = sample_to_value(sample);
        push_r2(&mut self.tok_ring, s.get("tok_s"));
        push_r2(&mut self.prefill_ring, s.get("prefill_tok_s_mean"));
        push_r2(&mut self.disk_ring, s.get("disk_read_mb"));
        if let Some(row) = s.get("slot_tok_s") {
            let row: Vec<Value> = match row.as_array() {
                Some(arr) => arr.iter().map(r2).collect(),
                None => Vec::new(),
            };
            push_ring(&mut self.slot_hist, row);
        }
        if let Some(gpus) = s.get("gpus").and_then(Value::as_array) {
            for g in gpus {
                let Some(idx) = g
                    .get("index")
                    .and_then(Value::as_u64)
                    .and_then(|i| u32::try_from(i).ok())
                else {
                    continue;
                };
                let Some(pos) = self.static_indices.iter().position(|&x| x == idx) else {
                    continue;
                };
                push_r2(&mut self.gpu_rings[pos].util, g.get("util"));
                push_r2(&mut self.gpu_rings[pos].power, g.get("power"));
                push_r2(&mut self.gpu_rings[pos].temp, g.get("temp"));
            }
        }
        self.now = Some(s);
        let view = build_view(self);
        self.view_cache = Some(Arc::new(view));
    }

    /// The snapshot for the last applied sample, as Python's `snapshot` builds
    /// it (`{now, history, static}`), or `None` before any. An `Arc` clone of
    /// the value `apply` rebuilt.
    #[must_use]
    pub fn view(&self) -> Option<Arc<Value>> {
        self.view_cache.clone()
    }
}

/// Push one value onto a ring, keeping at most [`HISTORY`]: the oldest leaves
/// when the 61st arrives (basalt @ 0db0a4faa serve/util/telemetry.py 277, 280's
/// `collections.deque(maxlen=HISTORY)`).
fn push_ring<T>(ring: &mut Vec<T>, value: T) {
    ring.push(value);
    if ring.len() > HISTORY {
        ring.remove(0);
    }
}

/// Push `_r2` of `v` onto a ring: a float is rounded, an int or a missing key
/// (`None`) passes through as `None` (basalt @ 0db0a4faa
/// serve/util/telemetry.py 356-357's `_r2(s.get(k))`).
fn push_r2(ring: &mut Vec<Value>, v: Option<&Value>) {
    let value = match v {
        Some(v) => r2(v),
        None => Value::Null,
    };
    push_ring(ring, value);
}

fn opt_f64(v: Option<f64>) -> Value {
    match v {
        Some(x) => Number::from_f64(x).map_or(Value::Null, Value::Number),
        None => Value::Null,
    }
}

fn opt_u64(v: Option<u64>) -> Value {
    match v {
        Some(x) => Value::Number(Number::from(x)),
        None => Value::Null,
    }
}

fn opt_u32(v: Option<u32>) -> Value {
    match v {
        Some(x) => Value::Number(Number::from(x)),
        None => Value::Null,
    }
}

fn opt_str(o: Option<&String>) -> Value {
    match o {
        Some(s) => Value::String(s.clone()),
        None => Value::Null,
    }
}

/// One card as Python's `sample` builds it: `index` then the 14 `GPU_KEYS` in
/// order (basalt @ 0db0a4faa serve/util/telemetry.py 256-257, 326-331). Integer
/// figures are ints and float figures are floats, so the JSON keeps the type the
/// [`CardStats`] field carries.
fn card_to_value(c: CardStats) -> Value {
    let CardStats {
        index,
        util,
        mem_used,
        mem_total,
        temp,
        power,
        power_limit,
        pcie_gen,
        pcie_gen_max,
        pcie_width,
        pcie_rx_mb,
        pcie_tx_mb,
        sm_clock,
        mem_clock,
        throttle,
    } = c;
    let mut g = Map::new();
    g.insert("index".to_owned(), opt_u32(index));
    g.insert("util".to_owned(), opt_u32(util));
    g.insert("mem_used".to_owned(), opt_u64(mem_used));
    g.insert("mem_total".to_owned(), opt_u64(mem_total));
    g.insert("temp".to_owned(), opt_u32(temp));
    g.insert("power".to_owned(), opt_f64(power));
    g.insert("power_limit".to_owned(), opt_f64(power_limit));
    g.insert("pcie_gen".to_owned(), opt_u32(pcie_gen));
    g.insert("pcie_gen_max".to_owned(), opt_u32(pcie_gen_max));
    g.insert("pcie_width".to_owned(), opt_u32(pcie_width));
    g.insert("pcie_rx_mb".to_owned(), opt_f64(pcie_rx_mb));
    g.insert("pcie_tx_mb".to_owned(), opt_f64(pcie_tx_mb));
    g.insert("sm_clock".to_owned(), opt_u32(sm_clock));
    g.insert("mem_clock".to_owned(), opt_u32(mem_clock));
    g.insert("throttle".to_owned(), opt_str(throttle.as_ref()));
    Value::Object(g)
}

/// The sample dict Python's `sample` returns (basalt @ 0db0a4faa
/// serve/util/telemetry.py 324-352), in the same key order: `gpus`, the host
/// figures, `disk_read_mb`, then the `extra()` keys. `slot_tok_s` is present
/// only when [`Extra::slot_tok_s`] is `Some`, so `record`'s `if "slot_tok_s" in
/// s` (359) sees exactly the samples Python would.
fn sample_to_value(sample: HwSample) -> Value {
    let HwSample {
        gpus,
        host,
        extra,
        static_info: _,
    } = sample;
    let mut s = Map::new();
    s.insert(
        "gpus".to_owned(),
        Value::Array(gpus.into_iter().map(card_to_value).collect()),
    );
    s.insert("cpu".to_owned(), opt_f64(host.cpu));
    s.insert("ram_used".to_owned(), opt_u64(host.ram_used));
    s.insert("ram_total".to_owned(), opt_u64(host.ram_total));
    s.insert(
        "cpu_cores".to_owned(),
        match host.cpu_cores {
            Some(cores) => Value::Array(cores.into_iter().map(f64_to_value).collect()),
            None => Value::Null,
        },
    );
    s.insert("ram_cached".to_owned(), opt_u64(host.ram_cached));
    s.insert("disk_read_mb".to_owned(), opt_f64(host.disk_read_mb));
    s.insert("tok_s".to_owned(), opt_f64(extra.tok_s));
    s.insert("prefill_tok_s_mean".to_owned(), opt_f64(extra.prefill_tok_s_mean));
    if let Some(slots) = extra.slot_tok_s {
        s.insert(
            "slot_tok_s".to_owned(),
            Value::Array(slots.into_iter().map(opt_f64).collect()),
        );
    }
    Value::Object(s)
}

/// One `cpu_cores` element: an `f64` is never `None` inside the list, but a
/// non-finite one has no JSON number, so it becomes `Null` rather than panicking.
fn f64_to_value(x: f64) -> Value {
    Number::from_f64(x).map_or(Value::Null, Value::Number)
}

/// The static block as Python builds it (basalt @ 0db0a4faa
/// serve/util/telemetry.py 287-296): `gpus` (each `index`, `name`, `bus`),
/// `cpu_name`, `cores`, `threads`, `driver`, `cuda`.
fn static_to_value(si: &StaticInfo) -> Value {
    let mut st = Map::new();
    st.insert(
        "gpus".to_owned(),
        Value::Array(
            si.gpus
                .iter()
                .map(|g| {
                    let mut m = Map::new();
                    m.insert("index".to_owned(), Value::Number(Number::from(g.index)));
                    m.insert("name".to_owned(), opt_str(g.name.as_ref()));
                    m.insert("bus".to_owned(), opt_str(g.bus.as_ref()));
                    Value::Object(m)
                })
                .collect(),
        ),
    );
    st.insert("cpu_name".to_owned(), opt_str(si.cpu_name.as_ref()));
    st.insert("cores".to_owned(), opt_u32(si.cores));
    st.insert("threads".to_owned(), opt_u32(si.threads));
    st.insert("driver".to_owned(), opt_str(si.driver.as_ref()));
    st.insert("cuda".to_owned(), opt_str(si.cuda.as_ref()));
    Value::Object(st)
}

/// Python's `snapshot` (basalt @ 0db0a4faa serve/util/telemetry.py 373-383):
/// `now` is the last sample without the SERIES keys and `slot_tok_s`, with
/// `disk_read_mb` and then `disk_hist` added; `history` is the three rings plus
/// the transposed `slot_tok_s` and the per-card `gpus`; `static` is the captured
/// block. The key order here is the contract the goldens pin.
fn build_view(state: &HwState) -> Value {
    let mut now = Map::new();
    if let Some(obj) = state.now.as_ref().and_then(Value::as_object) {
        for (k, v) in obj {
            if matches!(
                k.as_str(),
                "tok_s" | "prefill_tok_s_mean" | "disk_read_mb" | "slot_tok_s"
            ) {
                continue;
            }
            now.insert(k.clone(), v.clone());
        }
    }
    let disk_read_mb = state
        .now
        .as_ref()
        .and_then(|s| s.get("disk_read_mb"))
        .cloned()
        .unwrap_or(Value::Null);
    now.insert("disk_read_mb".to_owned(), disk_read_mb);
    now.insert("disk_hist".to_owned(), Value::Array(state.disk_ring.clone()));

    let mut hist = Map::new();
    hist.insert("tok_s".to_owned(), Value::Array(state.tok_ring.clone()));
    hist.insert(
        "prefill_tok_s_mean".to_owned(),
        Value::Array(state.prefill_ring.clone()),
    );
    hist.insert("slot_tok_s".to_owned(), transpose_slots(&state.slot_hist));
    let mut gpu_list = Vec::new();
    for (idx, rings) in state.static_indices.iter().zip(state.gpu_rings.iter()) {
        let mut g = Map::new();
        g.insert("index".to_owned(), Value::Number(Number::from(*idx)));
        g.insert("util".to_owned(), Value::Array(rings.util.clone()));
        g.insert("power".to_owned(), Value::Array(rings.power.clone()));
        g.insert("temp".to_owned(), Value::Array(rings.temp.clone()));
        gpu_list.push(Value::Object(g));
    }
    hist.insert("gpus".to_owned(), Value::Array(gpu_list));

    let mut root = Map::new();
    root.insert("now".to_owned(), Value::Object(now));
    root.insert("history".to_owned(), Value::Object(hist));
    root.insert("static".to_owned(), state.static_value.clone().unwrap_or(Value::Null));
    Value::Object(root)
}

/// Python's slot layout (basalt @ 0db0a4faa serve/util/telemetry.py 379-380):
/// one column per slot, oldest sample first, a sample that did not carry that
/// many slots answering `None`. `n` is the longest row.
fn transpose_slots(rows: &[Vec<Value>]) -> Value {
    let n = rows.iter().map(Vec::len).max().unwrap_or(0);
    let mut cols = Vec::new();
    for j in 0..n {
        let mut col = Vec::new();
        for row in rows {
            col.push(row.get(j).cloned().unwrap_or(Value::Null));
        }
        cols.push(Value::Array(col));
    }
    Value::Array(cols)
}

/// The static list's indices with every figure `None` - what a timed-out tick
/// reports, and what a card read that failed with [`HwError::Failed`] reports.
/// A card that could not be read is `None`, never 0 (basalt @ 0db0a4faa
/// serve/util/telemetry.py 328-331).
fn none_cards(static_info: &StaticInfo) -> Vec<CardStats> {
    static_info
        .gpus
        .iter()
        .map(|g| CardStats {
            index: Some(g.index),
            ..Default::default()
        })
        .collect()
}

/// Resolve one delivered card read: the cards on success, no cards when NVML
/// is unsupported, and the static `None` cards when the read failed.
fn settle_cards(inner: Result<Vec<CardStats>, HwError>, static_arc: &Arc<StaticInfo>) -> Vec<CardStats> {
    match inner {
        Ok(cards) => cards,
        Err(HwError::Unsupported) => Vec::new(),
        Err(HwError::Failed(_)) => none_cards(static_arc),
    }
}

/// The no-card static block: no cards, no driver, no CUDA, and the CPU figures
/// from the same root the `HostReader` uses. What a static read that failed -
/// or never arrived - reports (basalt @ 0db0a4faa serve/util/telemetry.py
/// 287-296).
fn static_fallback(host_root: &Path) -> StaticInfo {
    let (cpu_name, cores, threads) = static_host(host_root);
    StaticInfo {
        gpus: Vec::new(),
        cpu_name,
        cores,
        threads,
        driver: None,
        cuda: None,
    }
}

/// Everything [`run_sampler`] needs, bundled into one value so the loop takes a
/// single argument and `Sampler::start` can move each piece into the thread it
/// spawns.
struct SamplerCtx {
    hw: Arc<dyn Hardware>,
    indices: Vec<u32>,
    host: HostReader,
    host_root: PathBuf,
    extra: Box<dyn Fn() -> Extra + Send>,
    send: Box<dyn Fn(HwSample) + Send>,
    period: Duration,
    deadline: Duration,
    stop_rx: mpsc::Receiver<()>,
}

/// The sampler: one named thread running the loop, stopped by [`Sampler::stop`].
pub struct Sampler {
    stop_tx: Option<mpsc::Sender<()>>,
    join: Option<JoinHandle<()>>,
}

impl Sampler {
    /// Start the sampler on its own `flowtilla-hw-sampler` thread.
    ///
    /// `hw` reports the cards, `indices` are the engine's cards (NVML
    /// numbering), `host_root` is the root the host reader reads and the static
    /// fallback's CPU figures come from (a [`HostReader`] does not expose its
    /// root, so `start` builds the reader from `host_root`), `extra` supplies
    /// speeds, `send` delivers each sample (the wiring's closure does a
    /// non-blocking `try_send`), `period` is the gap between ticks and
    /// `deadline` how long the sampler waits for a blocking read - the one-off
    /// static read and each tick's card read - before reporting the tick
    /// without its figures.
    ///
    /// # Panics
    ///
    /// When the `flowtilla-hw-sampler` thread cannot start (resource
    /// exhaustion): a sampler that never ran would silently drop every hardware
    /// reading, so the start fails loudly with the OS error rather than with an
    /// `unwrap`. A helper thread - `flowtilla-hw-static` or `flowtilla-hw-read` -
    /// that fails to start is not fatal: the sampler reports the no-card static
    /// block or `None` card figures and carries on.
    #[must_use]
    pub fn start(
        hw: Arc<dyn Hardware>,
        indices: Vec<u32>,
        host_root: PathBuf,
        extra: Box<dyn Fn() -> Extra + Send>,
        send: Box<dyn Fn(HwSample) + Send>,
        period: Duration,
        deadline: Duration,
    ) -> Sampler {
        let (stop_tx, stop_rx) = mpsc::channel::<()>();
        let ctx = SamplerCtx {
            hw,
            indices,
            host: HostReader::with_root(host_root.clone()),
            host_root,
            extra,
            send,
            period,
            deadline,
            stop_rx,
        };
        let spawned = std::thread::Builder::new()
            .name(SAMPLER_THREAD.to_owned())
            .spawn(move || run_sampler(ctx));
        match spawned {
            Ok(join) => Sampler {
                stop_tx: Some(stop_tx),
                join: Some(join),
            },
            Err(err) => panic!("the {SAMPLER_THREAD} thread could not start: {err}"),
        }
    }

    /// End the loop and join the thread: the sampler stops between ticks, so
    /// this waits at most one tick: `period`, plus up to two `deadline`s (the
    /// first tick's static wait and a card read), the host read and `extra()`. The
    /// `send` closure - and the hub sender it holds - is dropped with the
    /// thread, so the reader sees the channel close.
    pub fn stop(self) {
        if let Some(stop_tx) = self.stop_tx {
            let _ = stop_tx.send(());
        }
        if let Some(join) = self.join {
            let _ = join.join();
        }
    }
}

/// The sampler loop: one tick per `period`, each tick's blocking card read on
/// its own helper thread under `deadline`, then the host read, the extra and
/// the send. The wait between ticks is a channel `recv_timeout(period)`, so a
/// stop ends it at once and there is no sleep loop and no busy wait.
fn run_sampler(ctx: SamplerCtx) {
    let SamplerCtx {
        hw,
        indices,
        mut host,
        host_root,
        extra,
        send,
        period,
        deadline,
        stop_rx,
    } = ctx;
    // The static block, read once at start (basalt @ 0db0a4faa
    // serve/util/telemetry.py 287-296), on its own helper thread under the same
    // deadline as the card reads: a hung NVML never blocks the sampler, so
    // `stop()` still returns. A read that fails, times out, or whose helper
    // never delivers is Python's no-card block: no cards, no driver, and the
    // CPU figures from the same root the HostReader uses.
    let mut static_arc = Arc::new(static_fallback(&host_root));
    // The static read that is still out: its own fresh channel, whose sender
    // the helper thread owns alone, so a read that panics drops the sender and
    // the sampler sees Disconnected instead of waiting forever. `None` once it
    // has returned or failed; while it is out, no card read starts.
    let mut static_rx: Option<mpsc::Receiver<Result<StaticInfo, HwError>>> = spawn_static_read(&hw, &indices);
    // A card read that is still out: its own fresh channel, whose sender the
    // helper thread owns alone, so a read that panics drops the sender and the
    // sampler sees Disconnected instead of waiting forever. `None` between
    // reads; while one is out, the next tick starts no second read and reports
    // the same None cards.
    let mut read_rx: Option<mpsc::Receiver<Result<Vec<CardStats>, HwError>>> = None;
    // Only the first tick waits the deadline for the static read; later ticks
    // just look, so a hung NVML costs one deadline, not one per tick.
    let mut static_first = true;
    loop {
        // While the static read is out it counts as the outstanding read: no
        // card read starts until it has returned, so a hung NVML never gets a
        // second thread.
        if let Some(rx) = static_rx.take() {
            let waited = if static_first {
                rx.recv_timeout(deadline)
            } else {
                rx.try_recv().map_err(|e| match e {
                    mpsc::TryRecvError::Empty => mpsc::RecvTimeoutError::Timeout,
                    mpsc::TryRecvError::Disconnected => mpsc::RecvTimeoutError::Disconnected,
                })
            };
            static_first = false;
            match waited {
                Ok(Ok(info)) => {
                    static_arc = Arc::new(info);
                }
                // The read is over without a usable result - a failed read, or
                // a helper that ended without delivering: keep the no-card
                // fallback.
                Ok(Err(HwError::Unsupported | HwError::Failed(_))) | Err(mpsc::RecvTimeoutError::Disconnected) => {}
                // The deadline passed and the helper may still deliver later:
                // keep waiting from the next tick, with the fallback meanwhile.
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    static_rx = Some(rx);
                }
            }
        }
        let gpus = if static_rx.is_some() {
            // The static read is out: no card read starts and the tick reports
            // the fallback's (empty) card list.
            none_cards(&static_arc)
        } else if let Some(rx) = read_rx.take() {
            // A card read is out. Did it finish?
            match rx.try_recv() {
                Ok(inner) => settle_cards(inner, &static_arc),
                Err(mpsc::TryRecvError::Empty) => {
                    // Still out: keep its channel for the next tick.
                    read_rx = Some(rx);
                    none_cards(&static_arc)
                }
                // The helper died without answering (a panic drops its only
                // sender): the outstanding read is cleared.
                Err(mpsc::TryRecvError::Disconnected) => none_cards(&static_arc),
            }
        } else {
            match spawn_read(&hw, &indices) {
                Some(rx) => match rx.recv_timeout(deadline) {
                    Ok(inner) => settle_cards(inner, &static_arc),
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        // The read outlives the deadline: keep its channel,
                        // start no second read, report None cards.
                        read_rx = Some(rx);
                        none_cards(&static_arc)
                    }
                    // The helper died without answering (a panic drops its
                    // only sender): the outstanding read is cleared.
                    Err(mpsc::RecvTimeoutError::Disconnected) => none_cards(&static_arc),
                },
                // The helper thread could not start: this tick reports None
                // figures and the next tick tries again - a transient failure
                // never loses the sampler.
                None => none_cards(&static_arc),
            }
        };

        let host_stats = host.read(Instant::now());
        let extra_value = extra();
        let sample = HwSample {
            gpus,
            host: host_stats,
            extra: extra_value,
            static_info: Arc::clone(&static_arc),
        };
        send(sample);

        // Wait for the next tick or the stop, whichever first.
        match stop_rx.recv_timeout(period) {
            Ok(()) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
    }
}

/// Start one blocking card read on a `flowtilla-hw-read` helper thread that
/// sends the answer back on its own fresh channel: the helper thread owns the
/// only sender, so a read that panics drops it and the sampler sees
/// Disconnected instead of waiting for a result that can never come. `None`
/// when the thread could not start: the caller reports the tick with `None`
/// figures rather than losing the sampler.
fn spawn_read(hw: &Arc<dyn Hardware>, indices: &[u32]) -> Option<mpsc::Receiver<Result<Vec<CardStats>, HwError>>> {
    let hw = Arc::clone(hw);
    let indices = indices.to_vec();
    let (result_tx, result_rx) = mpsc::channel();
    let spawned = std::thread::Builder::new().name(READ_THREAD.to_owned()).spawn(move || {
        let read = hw.card_stats(&indices);
        let _ = result_tx.send(read);
    });
    spawned.ok().map(|_| result_rx)
}

/// Start the one-off blocking static read on a `flowtilla-hw-static` helper
/// thread that sends the answer back on its own fresh channel: the helper
/// thread owns the only sender, so a read that panics drops it and the sampler
/// sees Disconnected instead of waiting for a result that can never come.
/// `None` when the thread could not start: the sampler reports the no-card
/// static block rather than losing itself.
fn spawn_static_read(hw: &Arc<dyn Hardware>, indices: &[u32]) -> Option<mpsc::Receiver<Result<StaticInfo, HwError>>> {
    let hw = Arc::clone(hw);
    let indices = indices.to_vec();
    let (static_tx, static_rx) = mpsc::channel();
    let spawned = std::thread::Builder::new()
        .name(STATIC_THREAD.to_owned())
        .spawn(move || {
            let read = hw.card_static(&indices);
            let _ = static_tx.send(read);
        });
    spawned.ok().map(|_| static_rx)
}
