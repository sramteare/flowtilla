//! Telemetry: the hub on its own thread, the registry, the Prometheus renderer, totals, the monitor and log rings, the hardware sampler, spans and the /metrics assembly (docs/plan.md, lane F).

pub mod assemble;
pub mod hw;
pub mod live_input;
pub mod logs;
pub mod monitor;
pub mod prom;
pub mod registry;
pub mod spans;
pub mod totals;

use std::path::PathBuf;
use std::pin::pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use flowtilla_hw::hardware::Hardware;
use futures_util::future::Either;
use tokio::sync::{mpsc, watch};

use crate::telemetry::registry::{CounterSnapshot, Drafts, GaugeSnapshot, ModelSnapshot, Registry};

/// The bound [`TelemetryThread::shutdown`] waits for the thread to join.
pub const SHUTDOWN_JOIN_BOUND: Duration = Duration::from_secs(10);

/// The gap between two hardware samples: Python's 1.0 s sampler tick
/// (basalt @ 0db0a4faa serve/util/telemetry.py 371).
pub const SAMPLE_PERIOD: Duration = Duration::from_secs(1);

/// How long [`hw::Sampler::start`] waits for one blocking card read - the
/// one-off static read and each tick's read - before reporting that tick
/// without its figures. Generous against a slow NVML: past it the sampler
/// reports `None` figures and carries on, so a hung read never stalls the
/// hub or the server's stop.
pub const SAMPLE_DEADLINE: Duration = Duration::from_secs(2);

/// The name of the one thread the hub runs on.
const THREAD_NAME: &str = "flowtilla-telemetry";

/// One message the inference path (or a test) hands to the hub.
///
/// `#[non_exhaustive]`: the enum carries the two test-only variants below and
/// later telemetry families add more, so no crate outside `flowtilla-server`
/// may match it exhaustively. `handle`'s match inside this crate is unaffected
/// (the attribute does not apply within the defining crate), and the test
/// crate only constructs variants.
#[non_exhaustive]
pub enum TelemetryMsg {
    /// A finished request: the model's `PromStats` records it
    /// (basalt @ 0db0a4faa serve/prometheus.py 52-66). `output_tokens` is a
    /// `u32` because the tpot division converts it with `f64::from`, exact
    /// for every value one request can produce.
    RequestFinished {
        model: String,
        finish: String,
        ttft_s: Option<f64>,
        duration_s: Option<f64>,
        decode_ms: Option<f64>,
        output_tokens: u32,
        drafts_offered: Option<u64>,
        drafts_accepted: Option<u64>,
    },
    /// A gauge value for a later family: the registry keys it by the family
    /// name and the sorted label pairs, and the last value wins.
    Gauge {
        name: String,
        labels: Vec<(String, String)>,
        value: f64,
    },
    /// A counter increment for a later family: keyed by the family name and
    /// the sorted label pairs, accumulated.
    Counter {
        name: String,
        labels: Vec<(String, String)>,
        by: u64,
    },
    /// One hardware sample from the sampler (`telemetry::hw`), taken off every runtime thread; the hub folds it into the last reading and the 60-sample history (basalt @ 0db0a4faa serve/util/telemetry.py 354-366).
    Hardware(Box<hw::HwSample>),
    #[doc(hidden)]
    /// The test-only gate: the hub signals `entered`, then blocks on `release`
    /// until it arrives. TM2's tests use it to hold the hub while the inbox
    /// fills or while a queue is built up behind it. Production code must
    /// never send it: it blocks the hub until released.
    Gate {
        entered: std::sync::mpsc::Sender<()>,
        release: std::sync::mpsc::Receiver<()>,
    },
    #[doc(hidden)]
    /// The test-only panic: the hub's handler panics with a fixed message, so
    /// a test can prove `shutdown` reports a panicked hub instead of a clean
    /// join. Production code must never send it: it kills the hub thread, and
    /// every later send then drops.
    PanicForTest,
}

/// What a reader sees: the registry's state at the hub's last handled
/// message, the number of sends the inbox could not take, and the name of
/// the thread that ran that handler.
pub struct TelemetrySnapshot {
    pub models: Vec<ModelSnapshot>,
    pub counters: Vec<CounterSnapshot>,
    pub gauges: Vec<GaugeSnapshot>,
    /// The drop count as it stood when the hub last handled a message, so it
    /// is stale while the hub is idle or blocked on a message:
    /// [`TelemetryHandle::dropped`] is the live figure, and /metrics should
    /// read that one.
    pub dropped: u64,
    pub handled_on: Option<String>,
    /// The hardware view in Python's `Telemetry.snapshot()` shape (`{now, history, static}`), rebuilt only when a `Hardware` message is handled; `None` before the first sample or with no sampler.
    pub hardware: Option<Arc<serde_json::Value>>,
}

impl TelemetrySnapshot {
    /// The snapshot before any message was handled.
    fn initial() -> Self {
        Self {
            models: Vec::new(),
            counters: Vec::new(),
            gauges: Vec::new(),
            dropped: 0,
            handled_on: None,
            hardware: None,
        }
    }
}

/// The hub task's own state: the registry it owns, the drop counter the
/// handles bump, and the sender of the latest snapshot.
struct HubState {
    registry: Registry,
    dropped: Arc<AtomicU64>,
    snapshots: watch::Sender<Arc<TelemetrySnapshot>>,
    hardware: hw::HwState,
}

/// The one place a message is handled: only the hub task calls it, and after
/// every message it publishes a fresh snapshot naming the thread that ran
/// this handler.
fn handle(state: &mut HubState, msg: TelemetryMsg) {
    match msg {
        TelemetryMsg::RequestFinished {
            model,
            finish,
            ttft_s,
            duration_s,
            decode_ms,
            output_tokens,
            drafts_offered,
            drafts_accepted,
        } => {
            state.registry.model(&model).record(
                &finish,
                ttft_s,
                duration_s,
                decode_ms,
                output_tokens,
                Drafts {
                    offered: drafts_offered,
                    accepted: drafts_accepted,
                },
            );
        }
        TelemetryMsg::Gauge { name, labels, value } => {
            state.registry.record_gauge(&name, labels, value);
        }
        TelemetryMsg::Counter { name, labels, by } => {
            state.registry.record_counter(&name, labels, by);
        }
        TelemetryMsg::Hardware(sample) => {
            state.hardware.apply(*sample);
        }
        TelemetryMsg::Gate { entered, release } => {
            let _ = entered.send(());
            let _ = release.recv();
        }
        TelemetryMsg::PanicForTest => {
            panic!("telemetry: PanicForTest is a test-only message and kills the hub thread");
        }
    }
    let registry = state.registry.snapshot();
    let snapshot = Arc::new(TelemetrySnapshot {
        models: registry.models,
        counters: registry.counters,
        gauges: registry.gauges,
        dropped: state.dropped.load(Ordering::Relaxed),
        handled_on: std::thread::current().name().map(str::to_owned),
        hardware: state.hardware.view(),
    });
    let _ = state.snapshots.send(snapshot);
}

/// The hub task: owns the registry, handles one message at a time, and ends
/// when the inbox closes, the shutdown signal arrives, or the join side is
/// dropped without one. On its way out it closes the inbox - later sends find
/// it closed and count as drops - and drains everything already queued, so
/// nothing queued before the stop is lost uncounted.
async fn hub(mut inbox: mpsc::Receiver<TelemetryMsg>, mut state: HubState, mut stop: watch::Receiver<bool>) {
    let mut join_side_gone = false;
    loop {
        if *stop.borrow() {
            break;
        }
        // `select`'s output carries the pending future, so the pinned halves
        // are bound here and outlive `outcome`.
        let recv = pin!(inbox.recv());
        let changed = pin!(stop.changed());
        let outcome = futures_util::future::select(recv, changed).await;
        match outcome {
            Either::Left((Some(msg), _)) => handle(&mut state, msg),
            Either::Left((None, _)) => break,
            Either::Right((Ok(()), _)) => {}
            Either::Right((Err(_), _)) => {
                join_side_gone = true;
                break;
            }
        }
    }
    if join_side_gone {
        // The join side was dropped without a signal: no stop can arrive
        // anymore, so serve the inbox until it closes.
        while let Some(msg) = inbox.recv().await {
            handle(&mut state, msg);
        }
    }
    inbox.close();
    while let Ok(msg) = inbox.try_recv() {
        handle(&mut state, msg);
    }
}

/// The inference path's side of the hub: a cloneable, thread-safe sender
/// that never blocks. `send` tries the inbox once; a full or closed inbox
/// drops the message and counts it in `dropped`.
#[derive(Clone)]
pub struct TelemetryHandle {
    tx: mpsc::Sender<TelemetryMsg>,
    dropped: Arc<AtomicU64>,
    snapshots: watch::Receiver<Arc<TelemetrySnapshot>>,
}

impl TelemetryHandle {
    /// Hands one message to the hub without ever blocking or awaiting: a
    /// full or closed inbox drops it and bumps the drop counter.
    pub fn send(&self, msg: TelemetryMsg) {
        if self.tx.try_send(msg).is_err() {
            self.dropped.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// The latest snapshot the hub published after its last handled message.
    #[must_use]
    pub fn snapshot(&self) -> Arc<TelemetrySnapshot> {
        self.snapshots.borrow().clone()
    }

    /// How many sends the inbox could not take so far.
    #[must_use]
    pub fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }
}

/// The join side of the telemetry thread. Dropping it without `shutdown`
/// leaves the thread running until every [`TelemetryHandle`] is dropped (the
/// inbox then closes and the hub ends).
pub struct TelemetryThread {
    join: Option<JoinHandle<()>>,
    stop: Option<watch::Sender<bool>>,
}

impl TelemetryThread {
    /// Closes the inbox and joins the thread, waiting at most
    /// [`SHUTDOWN_JOIN_BOUND`]: `true` only when the thread ended cleanly
    /// within the bound. `false` when the bound ran out or the hub thread
    /// panicked. A bound timeout leaves the thread detached (it keeps
    /// running until the inbox closes); the helper thread waiting on it is
    /// left to finish on its own.
    #[must_use]
    pub fn shutdown(mut self) -> bool {
        if let Some(stop) = &self.stop {
            let _ = stop.send(true);
        }
        self.stop = None;
        let Some(join) = self.join.take() else {
            return true;
        };
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let joined = join.join().is_ok();
            let _ = done_tx.send(joined);
        });
        done_rx.recv_timeout(SHUTDOWN_JOIN_BOUND).unwrap_or(false)
    }
}

/// The telemetry thread's entry point: one dedicated OS thread named
/// `flowtilla-telemetry` running its own current-thread tokio runtime; the
/// hub task inside owns the registry. Nothing of it runs on the caller's
/// runtime.
pub struct Telemetry;

impl Telemetry {
    /// Starts the hub and answers with the sender side for the inference
    /// path and the join side. `cap` is the inbox bound; the channel needs
    /// at least 1.
    ///
    /// # Panics
    ///
    /// When the thread or its runtime cannot start (resource exhaustion): a
    /// hub that never ran would silently drop every measurement, so the
    /// start fails loudly instead.
    #[must_use]
    pub fn start(cap: usize) -> (TelemetryHandle, TelemetryThread) {
        let (tx, inbox) = mpsc::channel::<TelemetryMsg>(cap);
        let dropped = Arc::new(AtomicU64::new(0));
        let (snapshots, latest) = watch::channel(Arc::new(TelemetrySnapshot::initial()));
        let (stop, stopping) = watch::channel(false);
        let handle = TelemetryHandle {
            tx,
            dropped: Arc::clone(&dropped),
            snapshots: latest,
        };
        let state = HubState {
            registry: Registry::new(),
            dropped,
            snapshots,
            hardware: hw::HwState::default(),
        };
        let spawned = std::thread::Builder::new().name(THREAD_NAME.to_owned()).spawn(move || {
            let runtime = match tokio::runtime::Builder::new_current_thread().enable_time().build() {
                Ok(runtime) => runtime,
                Err(err) => panic!("the telemetry thread's runtime could not start: {err}"),
            };
            runtime.block_on(hub(inbox, state, stopping));
        });
        let join = match spawned {
            Ok(join) => join,
            Err(err) => panic!("the {THREAD_NAME} thread could not start: {err}"),
        };
        (
            handle,
            TelemetryThread {
                join: Some(join),
                stop: Some(stop),
            },
        )
    }
}

/// What a server start boots: the hub on its thread and the hardware sampler
/// feeding it. Both ends are held here so one `shutdown` ends them in the
/// order that races nothing.
pub struct TelemetryBoot {
    /// The inference path's side of the hub: a cloneable sender that never
    /// blocks, and the reader of the latest snapshot.
    pub handle: TelemetryHandle,
    thread: TelemetryThread,
    sampler: hw::Sampler,
}

impl TelemetryBoot {
    /// Start the hub with an inbox bound of `cap`, then the sampler on its own
    /// thread: `hardware` reports the cards, `indices` are the cards to sample,
    /// `host_root` is the root the host reader reads, `period` is the gap
    /// between ticks and `deadline` how long a blocking card read may take
    /// ([`SAMPLE_PERIOD`] and [`SAMPLE_DEADLINE`] are the server's pair).
    ///
    /// Every sample goes to the hub through a clone of the handle. The send is
    /// non-blocking: [`TelemetryHandle::send`] tries the inbox once and drops
    /// and counts a message the inbox could not take, so a full or closed inbox
    /// never stalls the sampler.
    ///
    /// # Panics
    ///
    /// As [`Telemetry::start`] and [`hw::Sampler::start`]: when either thread
    /// cannot start, a hub or a sampler that never ran would silently drop
    /// every measurement, so the start fails loudly.
    #[must_use]
    pub fn start(
        cap: usize,
        hardware: Arc<dyn Hardware>,
        indices: Vec<u32>,
        host_root: PathBuf,
        period: Duration,
        deadline: Duration,
    ) -> TelemetryBoot {
        let (handle, thread) = Telemetry::start(cap);
        let sender = handle.clone();
        let sampler = hw::Sampler::start(
            hardware,
            indices,
            host_root,
            // The speeds come with the live wiring (TM10b-2): Python's extra is
            // the shown model's `telemetry_extra()` (basalt @ 0db0a4faa
            // serve/router.py 1383). Until then every sample carries no speeds.
            Box::new(hw::Extra::default),
            Box::new(move |sample| sender.send(TelemetryMsg::Hardware(Box::new(sample)))),
            period,
            deadline,
        );
        TelemetryBoot {
            handle,
            thread,
            sampler,
        }
    }

    /// End the SAMPLER first, so no send races the hub's end, then the hub
    /// thread. `true` only when the hub joined cleanly within
    /// [`SHUTDOWN_JOIN_BOUND`], as [`TelemetryThread::shutdown`] answers.
    #[must_use]
    pub fn shutdown(self) -> bool {
        self.sampler.stop();
        self.thread.shutdown()
    }
}
