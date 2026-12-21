//! Telemetry: the hub on its own thread, the registry, the Prometheus renderer, totals, the monitor and log rings, the hardware sampler, spans and the /metrics assembly (docs/plan.md, lane F).

pub mod assemble;
pub mod combined;
pub mod frame_total;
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
use futures_util::future::{BoxFuture, Either};
use serde_json::Value;
use tokio::sync::{mpsc, oneshot, watch};

use crate::telemetry::monitor::{Api, Model, MonitorHub, MonitorRing, Stamp};
use crate::telemetry::registry::{CounterSnapshot, Drafts, GaugeSnapshot, ModelSnapshot, PromSnapshot, Registry};

/// The bound [`TelemetryThread::shutdown`] waits for the thread to join.
pub const SHUTDOWN_JOIN_BOUND: Duration = Duration::from_secs(10);

/// The inbox slots the monitor never takes: [`TelemetryHandle::send_monitor`]
/// sends only while `capacity() > MONITOR_RESERVE`, so the last 256 slots
/// stay free for `RequestFinished`, hardware samples and gather/clear under
/// a monitor burst. The production inbox is 1024 slots.
pub const MONITOR_RESERVE: usize = 256;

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
    /// A read of the monitor rings (`GET /api/monitor`,
    /// basalt @ 0db0a4faa `serve/monitor.py` 330-341 `gather` over every
    /// model). The answer comes back on `reply`: `None` when an id was asked
    /// for and no model holds the record.
    MonitorGather {
        request_id: Option<String>,
        reply: oneshot::Sender<Option<Value>>,
    },
    /// The clear of the monitor rings (`POST /api/monitor/clear`,
    /// `serve/monitor.py` 325-327 `clear`): `{"remaining": n}`, the count of
    /// the requests still in flight.
    MonitorClear { reply: oneshot::Sender<Value> },
    /// A request began (`serve/handler.py` `make_handler`'s `monitor.begin`):
    /// the hub opens a record in the ring of `model` (the served name; a
    /// replica shares its model's ring). An unknown model name is ignored.
    MonitorBegin {
        model: Arc<str>,
        id: String,
        path: &'static str,
        req: Arc<Value>,
        stamp: Stamp,
    },
    /// The streamed items of one writer call for a begun record
    /// (`serve/handler_chat.py`'s `monitor.capture`): the hub folds them, in
    /// order, into the record with `id` in the ring of `model`. An unknown
    /// model or id is ignored.
    MonitorEat {
        model: Arc<str>,
        id: String,
        api: Api,
        items: Vec<EatItem>,
        stamp: Stamp,
    },
    /// A JSON reply body for a begun record (`serve/handler.py` `_json`'s
    /// `monitor.json`): the hub records the status and the parsed body in
    /// the ring of `model`. An unknown model or id is ignored.
    MonitorReply {
        model: Arc<str>,
        id: String,
        code: i64,
        obj: Value,
    },
    /// A begun record ended (`serve/handler.py` `_end_request`'s
    /// `monitor.finish`): the hub closes the record with `id` in the ring of
    /// `model`, exactly once per begun record (the ring's `finish` is safe
    /// twice, but the feed sends it once). An unknown model or id is ignored.
    /// `timings` fills the record's timings when it has none
    /// (`serve/monitor.py` `Monitor.finish`'s `svc.last_timings` fallback).
    MonitorFinish {
        model: Arc<str>,
        id: String,
        stamp: Stamp,
        timings: Option<Value>,
    },
}

/// One streamed item for [`TelemetryMsg::MonitorEat`]: an object for the
/// `OpenAI` chat and `Responses` APIs, the `(name, data)` pair of the
/// `Anthropic` messages API - two `Value`s, as `serve/monitor.py`'s `capture`
/// takes them.
pub enum EatItem {
    /// A plain JSON value (an object is expected for the two JSON APIs).
    Json(Value),
    /// The `Anthropic` pair: the event name and its data.
    Anthropic(Value, Value),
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
    /// The Prometheus snapshot of one model's stats, `None` when the hub holds
    /// no record of the model - no finished request fed under that name yet.
    /// The `/metrics` read maps a service's `prom` by the model's alias this
    /// way (basalt @ 0db0a4faa `serve/router.py` `prom_snapshot` over the
    /// model's `PromStats`, `serve/handler.py` 514-542).
    #[must_use]
    pub fn prom_of(&self, model: &str) -> Option<&PromSnapshot> {
        self.models
            .iter()
            .find(|entry| entry.model == model)
            .map(|entry| &entry.stats)
    }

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
    /// One ring per configured model, in the config's order
    /// (`serve/server.py` 505 gives each model its own `LogBuffer`-shaped
    /// monitor; the rings are what `GET /api/monitor` reads).
    ///
    /// Every ring keeps `in_flight` 0 here: the `GET /api/monitor` list route
    /// fills its top-level value from the live registry instead. Python's
    /// `serve/monitor.py::Monitor.snapshot` reads `len(svc.live_reqs)` per model,
    /// and `serve/monitor.py::gather` sums it; the hub does not own that feed.
    monitors: Vec<MonitorRing>,
}

impl HubState {
    /// The ring of the model served under `name`, in config order (a replica
    /// shares its model's ring: rings are one per configured model). `None`
    /// for an unknown name - the feed ignores it.
    fn ring_of(&mut self, name: &str) -> Option<&mut MonitorRing> {
        self.monitors.iter_mut().find(|ring| ring.served_name() == name)
    }
}

/// Fold one batched `MonitorEat` into its ring, in item order.
fn eat_monitor(state: &mut HubState, model: &Arc<str>, id: &str, api: Api, items: &[EatItem], stamp: Stamp) {
    if let Some(ring) = state.ring_of(model) {
        for item in items {
            let parsed = match item {
                EatItem::Json(value) => monitor::StreamItem::Json(value),
                EatItem::Anthropic(name, data) => monitor::StreamItem::Anthropic(name, data),
            };
            ring.eat(id, api, &parsed, stamp);
        }
    }
}

/// The one place a message is handled: only the hub task calls it, and after
/// every message except the monitor ones it publishes a fresh snapshot naming
/// the thread that ran this handler. The monitor messages touch only the
/// rings, never the registry, hardware or drop count, so rebuilding and
/// publishing the whole registry snapshot for them is wasted work.
fn handle(state: &mut HubState, msg: TelemetryMsg) {
    let mut publish = true;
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
        TelemetryMsg::MonitorGather { request_id, reply } => {
            publish = false;
            // The rings live on this thread, so the read runs here and never
            // on a request task (`serve/monitor.py` 312-322 holds the model's
            // lock for the same read).
            let models: Vec<Model<'_>> = state.monitors.iter().map(|ring| Model { ring, in_flight: 0 }).collect();
            let _ = reply.send(monitor::gather(&models, request_id.as_deref()));
        }
        TelemetryMsg::MonitorClear { reply } => {
            publish = false;
            let _ = reply.send(monitor::clear(&mut state.monitors));
        }
        TelemetryMsg::MonitorBegin {
            model,
            id,
            path,
            req,
            stamp,
        } => {
            publish = false;
            if let Some(ring) = state.ring_of(&model) {
                ring.begin(&id, path, &req, stamp);
            }
        }
        TelemetryMsg::MonitorEat {
            model,
            id,
            api,
            items,
            stamp,
        } => {
            publish = false;
            eat_monitor(state, &model, &id, api, &items, stamp);
        }
        TelemetryMsg::MonitorReply { model, id, code, obj } => {
            publish = false;
            if let Some(ring) = state.ring_of(&model) {
                ring.reply(&id, code, &obj);
            }
        }
        TelemetryMsg::MonitorFinish {
            model,
            id,
            stamp,
            timings,
        } => {
            publish = false;
            if let Some(ring) = state.ring_of(&model) {
                ring.finish(&id, stamp, timings.as_ref());
            }
        }
        TelemetryMsg::Gate { entered, release } => {
            let _ = entered.send(());
            let _ = release.recv();
        }
        TelemetryMsg::PanicForTest => {
            panic!("telemetry: PanicForTest is a test-only message and kills the hub thread");
        }
    }
    if publish {
        publish_snapshot(state);
    }
}

fn publish_snapshot(state: &mut HubState) {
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
    monitor_dropped: Arc<AtomicU64>,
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

    /// Hand one monitor message to the hub without ever blocking or awaiting:
    /// unlike [`TelemetryHandle::send`], it sends only while the inbox keeps
    /// [`MONITOR_RESERVE`] slots free, so a burst of monitor traffic never
    /// takes the last slots `RequestFinished`, hardware samples and
    /// gather/clear need. A send refused by the reserve (or a full or closed
    /// inbox) drops the message and bumps [`TelemetryHandle::monitor_dropped`],
    /// not `dropped`. `MonitorFinish` and `MonitorReply` must not go through
    /// this - a dropped finish leaves a record running - they use `send`.
    pub fn send_monitor(&self, msg: TelemetryMsg) {
        if self.tx.capacity() > MONITOR_RESERVE && self.tx.try_send(msg).is_ok() {
            return;
        }
        self.monitor_dropped.fetch_add(1, Ordering::Relaxed);
    }

    /// How many `send_monitor` sends the reserve (or a full or closed inbox)
    /// could not take so far.
    #[must_use]
    pub fn monitor_dropped(&self) -> u64 {
        self.monitor_dropped.load(Ordering::Relaxed)
    }

    /// The [`MonitorHub`] the monitor routes are mounted on: a sender into
    /// this hub, so `GET /api/monitor` and `POST /api/monitor/clear` read and
    /// clear the rings on the hub's own thread and never on a request task.
    #[must_use]
    pub fn monitor_hub(&self) -> Arc<dyn MonitorHub> {
        Arc::new(MonitorHubSender { tx: self.tx.clone() })
    }
}

/// The handle's side of the monitor routes: every query is a message the hub
/// thread answers, so the rings are read under one owner and no lock
/// (basalt @ 0db0a4faa `serve/monitor.py` 312-322 holds the model's lock for
/// the same read).
struct MonitorHubSender {
    tx: mpsc::Sender<TelemetryMsg>,
}

impl MonitorHub for MonitorHubSender {
    fn gather(&self, request_id: Option<String>) -> BoxFuture<'_, Option<Value>> {
        Box::pin(async move {
            let (reply, answered) = oneshot::channel();
            // A query is never a counted drop: it waits for room in the inbox
            // rather than dropping like [`TelemetryHandle::send`], because a
            // client is waiting for the answer.
            let _ = self
                .tx
                .send(TelemetryMsg::MonitorGather {
                    request_id: request_id.clone(),
                    reply,
                })
                .await;
            // A send that failed, or a hub that ended before it answered, drops
            // the reply: the routes then answer as over no model at all, which
            // is what the hub would answer with no ring.
            match answered.await {
                Ok(answer) => answer,
                Err(_) => monitor::gather(&[], request_id.as_deref()),
            }
        })
    }

    fn clear(&self) -> BoxFuture<'_, Value> {
        Box::pin(async move {
            let (reply, answered) = oneshot::channel();
            let _ = self.tx.send(TelemetryMsg::MonitorClear { reply }).await;
            match answered.await {
                Ok(answer) => answer,
                // The Python's `clear` over no model leaves nothing
                // (`serve/monitor.py` 325-327: the sum over an empty list).
                Err(_) => monitor::clear(&mut []),
            }
        })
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
        Self::start_with_monitors(cap, Vec::new())
    }

    /// [`Telemetry::start`] with the monitor rings the hub owns: one per
    /// configured model, in the config's order. The rings are the storage
    /// behind [`TelemetryHandle::monitor_hub`], so the routes read and clear
    /// them on this thread and nowhere else.
    ///
    /// # Panics
    ///
    /// As [`Telemetry::start`].
    #[must_use]
    pub fn start_with_monitors(cap: usize, monitors: Vec<MonitorRing>) -> (TelemetryHandle, TelemetryThread) {
        let (tx, inbox) = mpsc::channel::<TelemetryMsg>(cap);
        let dropped = Arc::new(AtomicU64::new(0));
        let monitor_dropped = Arc::new(AtomicU64::new(0));
        let (snapshots, latest) = watch::channel(Arc::new(TelemetrySnapshot::initial()));
        let (stop, stopping) = watch::channel(false);
        let handle = TelemetryHandle {
            tx,
            dropped: Arc::clone(&dropped),
            monitor_dropped,
            snapshots: latest,
        };
        let state = HubState {
            registry: Registry::new(),
            dropped,
            snapshots,
            hardware: hw::HwState::default(),
            monitors,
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
        Self::start_with_monitors(cap, hardware, indices, host_root, period, deadline, Vec::new())
    }

    /// [`TelemetryBoot::start`] with the monitor rings the hub owns: one per
    /// configured model, in the config's order. They are the storage behind
    /// [`TelemetryHandle::monitor_hub`], which the app mounts on
    /// `GET /api/monitor` and `POST /api/monitor/clear`.
    ///
    /// # Panics
    ///
    /// As [`TelemetryBoot::start`].
    #[must_use]
    pub fn start_with_monitors(
        cap: usize,
        hardware: Arc<dyn Hardware>,
        indices: Vec<u32>,
        host_root: PathBuf,
        period: Duration,
        deadline: Duration,
        monitors: Vec<MonitorRing>,
    ) -> TelemetryBoot {
        let (handle, thread) = Telemetry::start_with_monitors(cap, monitors);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn stamp() -> Stamp {
        Stamp {
            unix: 1.0,
            counter: 1.0,
        }
    }

    fn eat_msg() -> TelemetryMsg {
        TelemetryMsg::MonitorEat {
            model: Arc::from("m1"),
            id: "id1".to_owned(),
            api: Api::Openai,
            items: vec![EatItem::Json(Value::Object(serde_json::Map::default()))],
            stamp: stamp(),
        }
    }

    /// A monitor message is handled but publishes no snapshot: the `Gate`
    /// behind it proves the monitor message was handled first (FIFO), and
    /// the snapshot Arc is still the one published before it.
    #[test]
    fn telemetry_monitor_message_does_not_publish_a_snapshot() {
        let (handle, thread) = Telemetry::start(8);
        let before = handle.snapshot();
        handle.send_monitor(TelemetryMsg::MonitorBegin {
            model: Arc::from("m1"),
            id: "id1".to_owned(),
            path: "/v1/chat/completions",
            req: Arc::new(Value::Object(serde_json::Map::default())),
            stamp: stamp(),
        });
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        handle.send(TelemetryMsg::Gate {
            entered: entered_tx,
            release: release_rx,
        });
        assert!(
            entered_rx.recv_timeout(Duration::from_secs(5)).is_ok(),
            "the hub takes the gate behind the monitor message"
        );
        assert!(
            Arc::ptr_eq(&before, &handle.snapshot()),
            "a monitor message must not rebuild or publish the registry snapshot"
        );
        assert!(release_tx.send(()).is_ok(), "the gate releases");
        assert!(thread.shutdown(), "the thread joins within the bound");
    }

    /// With the hub held on a gate and the inbox filled down to
    /// `MONITOR_RESERVE` free slots, `send_monitor` drops and counts in
    /// `monitor_dropped` (not `dropped`), while a `RequestFinished` and a
    /// `MonitorFinish` still enter through the plain `send`.
    #[test]
    fn telemetry_send_monitor_reserves_slots_for_metrics_and_finish() {
        let cap = MONITOR_RESERVE + 4;
        let (handle, thread) = Telemetry::start(cap);
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        handle.send(TelemetryMsg::Gate {
            entered: entered_tx,
            release: release_rx,
        });
        assert!(
            entered_rx.recv_timeout(Duration::from_secs(5)).is_ok(),
            "the hub takes the gate"
        );
        // Exactly `cap - MONITOR_RESERVE` monitor sends fit above the reserve.
        for _ in 0..(cap - MONITOR_RESERVE) {
            handle.send_monitor(eat_msg());
        }
        assert_eq!(handle.monitor_dropped(), 0, "sends above the reserve enter");
        handle.send_monitor(eat_msg());
        assert_eq!(
            handle.monitor_dropped(),
            1,
            "a send at the reserve is dropped and counted separately"
        );
        assert_eq!(handle.dropped(), 0, "the reserve drop is not a metrics drop");
        // The reserve slots still take metrics and the never-dropped finish.
        handle.send(TelemetryMsg::RequestFinished {
            model: "m1".to_owned(),
            finish: "stop".to_owned(),
            ttft_s: Some(0.5),
            duration_s: Some(1.0),
            decode_ms: Some(20.0),
            output_tokens: 40,
            drafts_offered: None,
            drafts_accepted: None,
        });
        handle.send(TelemetryMsg::MonitorFinish {
            model: Arc::from("m1"),
            id: "id1".to_owned(),
            stamp: stamp(),
            timings: None,
        });
        assert_eq!(handle.dropped(), 0, "metrics and finish enter through the reserve");
        assert_eq!(handle.monitor_dropped(), 1);
        assert!(release_tx.send(()).is_ok(), "the gate releases");
        assert!(thread.shutdown(), "the thread joins within the bound");
    }
}
