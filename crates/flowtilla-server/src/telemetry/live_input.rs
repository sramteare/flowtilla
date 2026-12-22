//! The live state as the `/metrics` input (`TM10b`, lane A): the per-model
//! totals that outlive an engine's respawn, the snapshot of the live state
//! [`live_snapshot`] reads, and its corpus-shaped JSON [`metrics_input_json`]
//! writes for [`MetricsInput::from_json`](crate::telemetry::assemble) to parse.
//!
//! Python: basalt @ 0db0a4faa `serve/service.py` 1196-1263 (`Service.metrics`,
//! `prom_snapshot`), 1038-1041 (`telemetry_extra`), `serve/router.py` 784-817
//! (`swap_status`, `Router.metrics`), `serve/server.py` 781-801 (the totals
//! start-up), `serve/totals.py` (the per-model totals file).
//!
//! The signatures were frozen in the `TM10b-2a` hooks commit; the
//! [`live_snapshot`] and [`metrics_input_json`] bodies are filled by TM10's
//! `/metrics` wiring (lane E), which is the run that reads the live state.
//! [`telemetry_extra`] still answers no speeds until the sampler wiring
//! (TM10b-2) asks it - the hardware sampler carries [`Extra::default`] until
//! then.

use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, UNIX_EPOCH};

use flowtilla_engine::backend::{EngineView, LiveFacts, NotUnderstood, SaveTotals};
use flowtilla_engine::outcome::EngineError;
use flowtilla_models::pyfmt;
use flowtilla_router::api::{
    row, AccountingHook, Generation, LiveTurn, ModelId, ModelStatus, ModelValue, ReplicaId, ReplicaView, Reply,
    ReplyWaiter, RequestRecord, RequestSummary, RouterError, RouterHandle, SlotState, StartupView, SwapView,
    TelemetryView, TurnFigures, Views, TOTALS_RESET_DEADLINE,
};
use futures_util::future::join_all;
use serde_json::{Map, Value};
use tokio::sync::{mpsc, oneshot, watch};
use tokio::time::Instant;

use crate::facts::{EngineFacts, Facts};
use crate::telemetry::hw::Extra;
use crate::telemetry::registry::{HistogramSnapshot, PromSnapshot, E2E_BUCKETS, TPOT_BUCKETS, TTFT_BUCKETS};
use crate::telemetry::totals::{
    totals_path_for_model, totals_path_of, totals_reset_file, CliPrices, RequestAdds, TotalsHandle, TotalsOwner,
    TotalsState, OWNER_BOUND,
};
use crate::telemetry::{TelemetryHandle, TelemetrySnapshot};

/// What [`live_snapshot`] and [`telemetry_extra`] read, borrowed from the
/// server's shared state for one read. The figures of the running requests
/// come through `router`'s `Views::Slots` (each `SlotTarget::live`, the
/// `TurnFigures` of `TG1b-2`'s frozen surface), the engines' own figures
/// through `router.engine(replica)` (`engine_view_op`, `metrics_op`,
/// `slot_table_op`), the router's own through `Views::Telemetry` and
/// `Views::History`.
pub struct LiveHandles<'a> {
    /// The router: views and each replica's engine.
    pub router: &'a RouterHandle,
    /// The configured models, in config order, with their names.
    pub models: &'a [(ModelId, String)],
    /// The engines' configured facts (context, vision, video).
    pub facts: &'a EngineFacts,
    /// The router's start time, seconds since the epoch (`Router.created`).
    pub created: u64,
    /// The start-up registry's view, when the server runs one.
    pub startup: Option<&'a watch::Receiver<StartupView>>,
    /// The per-model totals.
    pub totals: &'a TotalsRegistry,
    /// The telemetry hub's handle: its latest snapshot (hardware read once per
    /// scrape by the sampler, never by this read) and the Prometheus registry.
    pub telemetry: Option<&'a TelemetryHandle>,
}

/// One read of the live state: owned, taken at one moment - the corpus `input`
/// (`{now, services, router}`) [`live_snapshot`] shaped from it, and the
/// non-finite floats JSON cannot hold that ride it.
#[derive(Debug, Default)]
pub struct LiveSnapshot {
    /// The corpus `input` the read shaped.
    input: Value,
    /// The non-finite floats, as `(RFC 6901 pointer, value)` pairs.
    floats: Vec<(String, f64)>,
}

/// One read's bound: the router's views, one model's totals snapshot and best
/// read, and each engine's slot table and view. A read that runs out answers
/// that figure's empty value - the corpus's no-source figure - and the build
/// goes on: one wedged engine, a gone actor or a backlog behind the books never
/// stalls the scrape (the bounded-wait rule of `docs/design.md` §3.1 at the
/// scrape's own scale - well under llm-stats' poll interval, the `/slots`
/// read's own rule for an engine read).
const READ_WAIT: Duration = Duration::from_secs(2);

/// Read the live state once: the router's views (`Views::Metrics`,
/// `Views::Telemetry`, `Views::Slots` and one `Views::History` per configured
/// model), each model's primary engine's slot table and view, the totals
/// registry's accounting and best per model, the start-up registry's view and
/// the telemetry hub's latest hardware snapshot - shaped as the corpus `input`
/// [`MetricsInput::from_json`](crate::telemetry::assemble::MetricsInput::from_json)
/// parses. Every figure comes from a live source or is the value Python gives
/// in the state the source is missing (the figures the input answers without a
/// live source are listed at the fields that carry them); none is invented.
///
/// Every read is bounded by [`READ_WAIT`]; a read that runs out, the core's
/// end, a refusal or another read's shape answers that figure's empty value,
/// never a hang.
pub async fn live_snapshot(handles: &LiveHandles<'_>) -> LiveSnapshot {
    live_snapshot_with_max_loaded(handles, 1).await
}

/// As [`live_snapshot`], with the router JSON's `max_loaded` set to the
/// given value (see [`router_object`]).
pub async fn live_snapshot_with_max_loaded(handles: &LiveHandles<'_>, max_loaded: i64) -> LiveSnapshot {
    // The build's ONE clock read: the input's `now`, the rate window's instant
    // and the queue's `at` conversions all read it, as one scrape is one
    // moment.
    let since = UNIX_EPOCH.elapsed().unwrap_or_default();
    let now = since.as_secs_f64();
    let now_ns = u64::try_from(since.as_nanos()).unwrap_or(u64::MAX);

    // The router reads, sent together and awaited together: the status rows,
    // the telemetry view, the `/slots` snapshot and one history read per
    // configured model. Each answers its empty value on any failure - the
    // scrape degrades over figures, it never fails over the core.
    let metrics = handles.router.views(Views::Metrics);
    let telemetry = handles.router.views(Views::Telemetry);
    let slots = handles.router.views(Views::Slots);
    let mut history_reads = Vec::with_capacity(handles.models.len());
    for (model, name) in handles.models {
        history_reads.push((name, handles.router.views(Views::History(*model))));
    }
    let statuses = status_rows(view_read("status", metrics).await);
    let telemetry = telemetry_view(view_read("telemetry", telemetry).await);
    let slots_reads = slot_reads(view_read("slots", slots).await);
    let mut records: Vec<Vec<RequestRecord>> = Vec::with_capacity(history_reads.len());
    for (name, read) in history_reads {
        let what = format!("history of {name}");
        records.push(history_rows(&what, view_read(&what, read).await));
    }

    // The telemetry hub's latest snapshot, read once for the whole build: every
    // service carries the same global `Telemetry`'s snapshot, as Python's
    // `Service.metrics` reads it (serve/service.py 1245-1246), and each
    // service's `prom` reads the hub's per-model `PromStats` of its own alias
    // off the same read (basalt @ 0db0a4faa `serve/router.py` `prom_snapshot`,
    // `serve/handler.py` 514-542). `None` - no hub on the shared state (the
    // telemetry OFF switch, TM12) - is the no-attribute state: the hardware
    // answers the corpus's `telemetry: null` and the `prom` the zero snapshot.
    let hub = handles.telemetry.map(TelemetryHandle::snapshot);
    let hardware: Value = match hub.as_ref().and_then(|snapshot| snapshot.hardware.clone()) {
        Some(view) => Value::Object(view.as_object().cloned().unwrap_or_default()),
        None => Value::Null,
    };

    // One read of each model's engines - the primary's slot table queue depth
    // and every replica's engine view (the `not_understood` counters are
    // summed over all of them) - concurrent across the models, so one hung
    // engine answers that model's empty figures only.
    let engines = {
        let reads = handles.models.iter().map(|(_model, name)| {
            let router = handles.router;
            let replicas: Vec<ReplicaId> = replicas_of(&telemetry, name)
                .iter()
                .map(|replica| replica.replica)
                .collect();
            async move { engine_read(router, &replicas).await }
        });
        join_all(reads).await
    };

    // The services in config order: the accounting and the best awaited per
    // model, the rest already read.
    let mut services = Vec::with_capacity(handles.models.len());
    for (((model, name), (queue_depth, engine_view, not_understood)), model_records) in
        handles.models.iter().zip(engines).zip(records)
    {
        let replica_ids: Vec<ReplicaId> = replicas_of(&telemetry, name)
            .iter()
            .map(|replica| replica.replica)
            .collect();
        let conversation_saves = sum_conversation_saves(handles.router, &replica_ids);
        // The model's first loaded replica's figures: the in-flight count and
        // the started requests, cloned out of the snapshot (the turns carry the
        // route's own figures by `Arc`, so the clone is a pointer bump).
        let (in_flight, live) = slots_reads
            .iter()
            .find(|(resident, _, _)| resident == model)
            .map_or((0_u64, Vec::new()), |(_, in_flight, live)| (*in_flight, live.clone()));
        let state = ModelState {
            name,
            status: statuses.iter().find(|status| status.name == *name),
            replicas: replicas_of(&telemetry, name),
            in_flight,
            live,
            records: model_records,
            live_facts: primary_replica(&telemetry, name).and_then(|replica| handles.facts.live(replica)),
            facts: handles.facts.of_model(*model),
            queue_depth,
            engine_view: engine_view.as_ref(),
            not_understood,
            conversation_saves,
            accounting: accounting_of(handles, name).await,
            best: totals_best_of(handles, name, generation_of_replicas(replicas_of(&telemetry, name))).await,
            now_ns,
            telemetry: hardware.clone(),
            prom: service_prom(hub.as_deref(), name),
        };
        services.push(state.service_json());
    }

    let router = router_object(handles, &telemetry, &statuses, now, max_loaded);
    let mut root = Map::new();
    root.insert("now".to_string(), Value::from(now));
    root.insert("services".to_string(), Value::Array(services));
    root.insert("router".to_string(), Value::Object(router));
    // No live source produces a non-finite float today (the module docs say
    // which); the list is the corpus `input_floats` shape, empty.
    LiveSnapshot {
        input: Value::Object(root),
        floats: Vec::new(),
    }
}

/// The snapshot as the corpus `input` (`{now, services, router}`), with the
/// non-finite floats JSON cannot hold as `(RFC 6901 pointer, value)` pairs and
/// `null` at those places: what `MetricsInput::from_json` takes. Pure.
#[must_use]
pub fn metrics_input_json(snapshot: &LiveSnapshot) -> (Value, Vec<(String, f64)>) {
    (snapshot.input.clone(), snapshot.floats.clone())
}

/// One view read's answer as the figures this read shapes: the payload of the
/// variant the read asked for (`take` picks it out of the reply, `None` for
/// any other shape), or - the read ran out, the core is gone, was refused, or
/// answered another read's shape - the read's empty value, the type's default,
/// said on the log, never a hang and never a failure. `what` names the read
/// and `noun` its figures in the log's sentence. The core's whole `Reply`
/// variant list is spelled at no read: each read's `take` names the one
/// variant it asked for, and any other shape is the read's empty value.
fn view_figures<T: Default>(what: &str, noun: &str, reply: Option<Reply>, take: impl FnOnce(Reply) -> Option<T>) -> T {
    let Some(reply) = reply else {
        return T::default();
    };
    if let Some(value) = take(reply) {
        value
    } else {
        tracing::warn!("the /metrics {what} read answered another read's shape; its {noun} stand empty");
        T::default()
    }
}

/// The status read's answer as the core's status rows: the rows, or the empty
/// rows when the read ran out, the core is gone, was refused, or answered
/// another read's shape - said on the log, never a hang and never a failure.
fn status_rows(reply: Option<Reply>) -> Vec<ModelStatus> {
    view_figures("status", "rows", reply, metrics_payload)
}

/// The `Metrics` reply's rows, `None` for any other shape.
fn metrics_payload(reply: Reply) -> Option<Vec<ModelStatus>> {
    if let Reply::Metrics(statuses) = reply {
        Some(statuses)
    } else {
        None
    }
}

/// The telemetry read's answer as the router's own `/metrics` figures: the
/// view, or the empty view on any failure (the empty view is Python's router
/// with no model, no queue and no swap).
fn telemetry_view(reply: Option<Reply>) -> TelemetryView {
    view_figures("telemetry", "figures", reply, telemetry_payload)
}

/// The `Telemetry` reply's view, `None` for any other shape.
fn telemetry_payload(reply: Reply) -> Option<TelemetryView> {
    if let Reply::Telemetry(view) = reply {
        Some(*view)
    } else {
        None
    }
}

/// The `/slots` read's answer as the first slot target per resident, in the
/// snapshot's order - the model's first loaded replica's figures. The empty
/// list on any failure: every model's in-flight count and started requests
/// stand empty.
fn slot_reads(reply: Option<Reply>) -> Vec<(ModelId, u64, Vec<LiveTurn>)> {
    view_figures("slots", "figures", reply, slots_payload)
}

/// The `Slots` reply's figures - the first slot target per resident, in the
/// snapshot's order - `None` for any other shape. The read's own transform:
/// the model's first loaded replica's figures are all the input carries.
fn slots_payload(reply: Reply) -> Option<Vec<(ModelId, u64, Vec<LiveTurn>)>> {
    if let Reply::Slots(targets) = reply {
        let mut reads: Vec<(ModelId, u64, Vec<LiveTurn>)> = Vec::new();
        for target in &targets {
            if !reads.iter().any(|(resident, _, _)| resident == &target.resident) {
                reads.push((target.resident, target.in_flight, target.live.clone()));
            }
        }
        Some(reads)
    } else {
        None
    }
}

/// One history read's answer as the model's finished requests, the core's
/// order (oldest first): the records, or the empty records on any failure -
/// `what` names the read in the log's sentence.
fn history_rows(what: &str, reply: Option<Reply>) -> Vec<RequestRecord> {
    view_figures(what, "rows", reply, history_payload)
}

/// The `History` reply's records, `None` for any other shape.
fn history_payload(reply: Reply) -> Option<Vec<RequestRecord>> {
    if let Reply::History(history) = reply {
        Some(history)
    } else {
        None
    }
}

/// One view read, sent and awaited: the command's refusal, the core's end, a
/// bound run out answers `None` - the read's empty value - with the reason said
/// on the log. The build never waits past [`READ_WAIT`] for the core and never
/// fails over it.
async fn view_read(what: &str, send: Result<ReplyWaiter, RouterError>) -> Option<Reply> {
    let waiter = match send {
        Ok(waiter) => waiter,
        Err(err) => {
            tracing::warn!("the /metrics {what} read never reached the core ({err}); its figures stand empty");
            return None;
        }
    };
    match tokio::time::timeout(READ_WAIT, waiter).await {
        Ok(Ok(reply)) => Some(reply),
        Ok(Err(RouterError::Closed)) => {
            tracing::warn!("the /metrics {what} read found the core gone; its figures stand empty");
            None
        }
        Ok(Err(err)) => {
            tracing::warn!("the /metrics {what} read was refused ({err}); its figures stand empty");
            None
        }
        Err(_) => {
            tracing::warn!("the /metrics {what} read ran out its bound; its figures stand empty");
            None
        }
    }
}

/// One model's engine figures for the input: the primary replica's slot-table
/// queue depth, the primary replica's engine view (the other engine-block
/// fields read it), and the `not_understood` counters summed over EVERY
/// replica - each replica has its own backend and counter cell. Each read is
/// bounded by [`READ_WAIT`] and answers its empty value on any failure - an
/// unsupported, failed or hung read is the engine that reports nothing, never
/// an invented figure. A failed or timed-out read is logged, as the `/slots`
/// read's is; Unsupported is not (the normal answer of an engine with
/// neither), nor is Died on the slot table read (the ordinary "no engine
/// stands" answer, B5 - see the arm below).
async fn engine_read(
    handle: &RouterHandle,
    replicas: &[ReplicaId],
) -> (Option<u32>, Option<EngineView>, Option<NotUnderstood>) {
    let Some(primary) = replicas.first().copied() else {
        return (None, None, None);
    };
    let queue = queue_depth_read(handle, primary);
    let views = join_all(replicas.iter().map(|&replica| engine_view_read(handle, replica)));
    let (queue, views) = tokio::join!(queue, views);
    let primary_view = views.first().cloned().flatten();
    (queue, primary_view, sum_not_understood(&views))
}

/// The conversation saves summed over the replicas that answered `Some`; `None` when none did.
fn sum_conversation_saves(handle: &RouterHandle, replicas: &[ReplicaId]) -> Option<SaveTotals> {
    let mut summed: Option<SaveTotals> = None;
    for totals in replicas
        .iter()
        .filter_map(|replica| handle.backend(*replica)?.conversation_saves())
    {
        summed = Some(match summed {
            Some(prev) => SaveTotals {
                saved: prev.saved + totals.saved,
                failed: prev.failed + totals.failed,
                tokens: prev.tokens + totals.tokens,
                seconds: prev.seconds + totals.seconds,
            },
            None => totals,
        });
    }
    summed
}

/// The `not_understood` counters summed over the replicas that answered a
/// view; `None` when none did, so the block keeps no `not_understood` key.
/// A replica whose view read failed contributes nothing.
fn sum_not_understood(views: &[Option<EngineView>]) -> Option<NotUnderstood> {
    let mut summed: Option<NotUnderstood> = None;
    for view in views.iter().flatten() {
        summed = Some(match summed {
            Some(prev) => NotUnderstood {
                malformed: prev.malformed + view.not_understood.malformed,
                unknown_word: prev.unknown_word + view.not_understood.unknown_word,
            },
            None => view.not_understood,
        });
    }
    summed
}

/// One replica's slot-table queue depth, bounded and empty on failure.
async fn queue_depth_read(handle: &RouterHandle, replica: ReplicaId) -> Option<u32> {
    let backend = handle.backend(replica)?;
    match tokio::time::timeout(READ_WAIT, Arc::clone(&backend).slot_table_op()).await {
        Ok(Ok(table)) => table.queue_depth,
        // B5: `Unsupported` is the normal answer of an engine with no slot
        // table, and `Died` is the ordinary "no engine stands" answer of the
        // cold, loading or already-exited replica - the state this scrape
        // reads for EVERY configured model, loaded or not: the engine's
        // `slots_engine` answers `Died` (NOT_SENT) while no session task
        // runs (`crates/flowtilla-engine/src/basalt/backend/session_wiring.rs`).
        // Python never warns in this state: `Service.metrics` reads
        // `ProcessEngine.queue_depth`, a plain value standing 0 while no
        // engine runs (basalt @ 0db0a4faa `serve/service.py`), and
        // `slot_view` answers `[]` without raising when no engine stands
        // (basalt @ 0db0a4faa `serve/engine/process.py` 1941, 2008). So both
        // stand the empty figure silently; a real failure (`Failed`, ...) or
        // a timeout still warns below.
        Ok(Err(EngineError::Unsupported(_) | EngineError::Died { .. })) => None,
        Ok(Err(_)) => {
            tracing::warn!(replica = ?replica, "the engine's slot table read failed");
            None
        }
        Err(_) => {
            tracing::warn!(replica = ?replica, "the engine's slot table read timed out");
            None
        }
    }
}

/// One replica's engine view, bounded and `None` on failure.
async fn engine_view_read(handle: &RouterHandle, replica: ReplicaId) -> Option<EngineView> {
    let backend = handle.backend(replica)?;
    match tokio::time::timeout(READ_WAIT, Arc::clone(&backend).engine_view_op()).await {
        Ok(Ok(view)) => Some(view),
        Ok(Err(EngineError::Unsupported(_))) => None,
        Ok(Err(_)) => {
            tracing::warn!(replica = ?replica, "the engine's view read failed");
            None
        }
        Err(_) => {
            tracing::warn!(replica = ?replica, "the engine's view read timed out");
            None
        }
    }
}

/// The telemetry view's row of one model, the books' order kept.
fn replicas_of<'a>(telemetry: &'a TelemetryView, name: &str) -> &'a [ReplicaView] {
    telemetry
        .models
        .iter()
        .find(|view| view.model == name)
        .map_or(&[], |view| view.replicas.as_slice())
}

/// The model's first replica - the books keep the primary first - its id.
fn primary_replica(telemetry: &TelemetryView, name: &str) -> Option<ReplicaId> {
    replicas_of(telemetry, name).first().map(|replica| replica.replica)
}

/// The accounting block's figures: the totals registry's snapshot when the
/// start-up wired one and it answers, the zero state - Python's fresh service,
/// `started_at` the server's start - until it does. A snapshot that runs out
/// its bound, whose owner is gone or that misshapes answers the zero state with
/// a warn: the accounting never takes the scrape down, as Python's in-process
/// read never fails.
async fn accounting_of(handles: &LiveHandles<'_>, name: &str) -> Accounting {
    let Some(handle) = handles.totals.handle(name) else {
        return Accounting::zero(handles.created);
    };
    let snapshot = match tokio::time::timeout(READ_WAIT, handle.snapshot()).await {
        Ok(Ok(snapshot)) => snapshot,
        Ok(Err(_gone)) => {
            tracing::warn!(model = name, "the totals owner is gone; the accounting stands zero");
            return Accounting::zero(handles.created);
        }
        Err(_) => {
            tracing::warn!(
                model = name,
                "the totals snapshot ran out its bound; the accounting stands zero"
            );
            return Accounting::zero(handles.created);
        }
    };
    if let Some(accounting) = Accounting::of(&snapshot) {
        accounting
    } else {
        tracing::warn!(
            model = name,
            "the totals snapshot misshapes; the accounting stands zero"
        );
        Accounting::zero(handles.created)
    }
}

/// The totals registry's best of the model, `None` when the registry does not
/// hold the model or its answer runs out the bound: the assembly replays the
/// best from the history then, the corpus-validated path.
async fn totals_best_of(handles: &LiveHandles<'_>, name: &str, generation: Option<Generation>) -> Option<Value> {
    let registry = &handles.totals;
    registry.handle(name)?;
    let best = tokio::time::timeout(READ_WAIT, registry.best(name, generation))
        .await
        .ok()?;
    Some(Value::Object(best))
}

/// One model's reads for the input, gathered once so the shaping stays one
/// function per service.
struct ModelState<'a> {
    /// The model's alias, the config's name for it.
    name: &'a str,
    /// The core's status row, when the core lists the model.
    status: Option<&'a ModelStatus>,
    /// The telemetry view's replicas, the books' order (primary first).
    replicas: &'a [ReplicaView],
    /// The model's first loaded replica's in-flight count, 0 when it has none.
    in_flight: u64,
    /// The model's first loaded replica's started requests, oldest first.
    live: Vec<LiveTurn>,
    /// The model's finished requests, the core's order (oldest first).
    records: Vec<RequestRecord>,
    /// The primary replica's live facts, when its backend publishes them.
    live_facts: Option<LiveFacts>,
    /// The model's static facts, when the server has them.
    facts: Option<Facts>,
    /// The primary engine's queue depth, when it reports one.
    queue_depth: Option<u32>,
    /// The primary engine's own view, when it answers the read.
    engine_view: Option<&'a EngineView>,
    /// The `not_understood` counters summed over all of the model's replicas
    /// (each has its own backend cell), when at least one replica answered.
    not_understood: Option<NotUnderstood>,
    /// The conversation saves summed over all of the model's replicas, when at least one answered.
    conversation_saves: Option<SaveTotals>,
    /// The accounting block's figures.
    accounting: Accounting,
    /// The totals registry's best, when it holds the model.
    best: Option<Value>,
    /// The build's one clock read, in nanoseconds.
    now_ns: u64,
    /// The telemetry hub's hardware snapshot as this service's `telemetry`
    /// attribute: the global snapshot every service carries, `Null` with no
    /// hub or no sample yet (the no-attribute state).
    telemetry: Value,
    /// The service's `prom`: the hub's per-model `PromStats` of the model's
    /// alias when the hub records it, the zero snapshot ([`empty_prom`]) with
    /// no hub (the telemetry OFF switch) or no finished request fed under the
    /// alias yet.
    prom: Value,
}

impl ModelState<'_> {
    /// The service input, in the corpus `services` entry's key order.
    fn service_json(&self) -> Value {
        let (live_reqs, tok_s) = self.live_figures();
        let (loading, loaded, asleep) = self.standing();
        let mut service = Map::new();
        service.insert("model".to_string(), Value::String(self.name.to_string()));
        let mut status = Map::new();
        status.insert("busy".to_string(), Value::Bool(self.busy()));
        status.insert("queued".to_string(), Value::from(0));
        service.insert("status".to_string(), Value::Object(status));
        service.insert("live_reqs".to_string(), Value::Array(live_reqs));
        service.insert("history".to_string(), Value::Array(self.history_json()));
        service.insert("accounting".to_string(), self.accounting_json());
        service.insert("loading".to_string(), Value::Bool(loading));
        service.insert("loaded".to_string(), Value::Bool(loaded));
        service.insert("asleep".to_string(), Value::Bool(asleep));
        service.insert("slot_stats".to_string(), self.slot_stats_json());
        // The rows: neither route branch reads them (`include_slots` false on
        // both); the queue: the adapters report the depth only, never the rows
        // (the module docs).
        service.insert(
            "slot_table".to_string(),
            Value::Array(vec![Value::Array(Vec::new()), Value::Array(Vec::new())]),
        );
        service.insert("load_progress".to_string(), self.load_progress_json());
        service.insert("tok_s".to_string(), Value::from(tok_s));
        service.insert("engine".to_string(), self.engine_json());
        service.insert("telemetry".to_string(), self.telemetry.clone());
        service.insert("prom".to_string(), self.prom.clone());
        service.insert("gpu_index".to_string(), Value::from(self.gpu_index()));
        service.insert("in_flight".to_string(), Value::from(self.in_flight));
        if let Some(best) = &self.best {
            service.insert("best".to_string(), best.clone());
            if let Some(generation) = generation_of_replicas(self.replicas) {
                service.insert("best_gen".to_string(), Value::from(generation.0));
            }
        }
        Value::Object(service)
    }

    /// `busy`: the model has requests in flight.
    fn busy(&self) -> bool {
        self.in_flight > 0
    }

    /// The standing words of the core's status row: Python's asleep service
    /// stands loaded AND asleep (the state chain reaches `asleep` only through
    /// loaded); Flowtilla's parked stands neither - its row carries the held
    /// MiB.
    fn standing(&self) -> (bool, bool, bool) {
        match self.status.map(|status| status.value) {
            Some(ModelValue::Loading) => (true, false, false),
            Some(ModelValue::Loaded) => (false, true, false),
            Some(ModelValue::Asleep) => (false, true, true),
            Some(ModelValue::Parked | ModelValue::Unloaded | ModelValue::Failed) | None => (false, false, false),
        }
    }

    /// The running requests as the corpus `live_reqs` entries, and the model's
    /// decode rate: every live turn's rate summed at the build's one clock
    /// read, the figures of each turn read once, in [`TurnFigures`]' order
    /// (`generated` with `Acquire` first, the stamp after it, the rest
    /// `Relaxed`).
    fn live_figures(&self) -> (Vec<Value>, f64) {
        let mut rows = Vec::new();
        let mut tok_s = 0.0;
        for turn in &self.live {
            let figures = &turn.live.start.figures;
            let generated = figures.generated.load(Ordering::Acquire);
            let first_ns = figures.first_token_unix_ns.load(Ordering::Relaxed);
            let prompt = figures.prompt_tokens.load(Ordering::Relaxed);
            tok_s += figures.tok_s_of(generated, first_ns, self.now_ns);
            let decoding = first_ns != 0;
            let mut row = Map::new();
            row.insert("busy".to_string(), Value::Bool(true));
            row.insert("started".to_string(), Value::from(turn.live.start.started_unix_s));
            row.insert(
                "prompt_tokens".to_string(),
                Value::from(if prompt == TurnFigures::UNKNOWN { 0 } else { prompt }),
            );
            row.insert("generated".to_string(), Value::from(generated));
            row.insert(
                "first_token".to_string(),
                if first_ns == 0 {
                    Value::Null
                } else {
                    Value::from(Duration::from_nanos(first_ns).as_secs_f64())
                },
            );
            row.insert("queued".to_string(), Value::from(0));
            row.insert(
                "phase".to_string(),
                Value::from(if decoding { "answering" } else { "reading the prompt" }),
            );
            rows.push(Value::Object(row));
        }
        (rows, tok_s)
    }

    /// The finished requests as Python's history dicts, the core's order
    /// (oldest first): a record without a summary is skipped, as
    /// [`rows`](flowtilla_router::api::rows) skips it, and the `id` is the
    /// accounted number's, the turn's standing in.
    fn history_json(&self) -> Vec<Value> {
        self.records
            .iter()
            .filter_map(|record| {
                let summary = record.summary.as_ref()?;
                let number = record.number.unwrap_or(record.turn.0);
                Some(row(summary, &format!("r_{number:04}")))
            })
            .collect()
    }

    /// The accounting block: the figures and the four prices - the prices have
    /// no live source yet, and `null` is Python's unset price.
    fn accounting_json(&self) -> Value {
        let mut accounting = Map::new();
        accounting.insert("started_at".to_string(), Value::from(self.accounting.started_at));
        accounting.insert("requests_done".to_string(), Value::from(self.accounting.requests_done));
        accounting.insert("totals".to_string(), Value::Object(self.accounting.totals.clone()));
        accounting.insert("cost_input_per_million".to_string(), Value::Null);
        accounting.insert("cost_output_per_million".to_string(), Value::Null);
        accounting.insert("cost_cache_write_per_million".to_string(), Value::Null);
        accounting.insert("cost_cache_hit_per_million".to_string(), Value::Null);
        Value::Object(accounting)
    }

    /// The slot statistics: the batch's `max(1, batch)` over the in-flight
    /// count less the engine's queue depth, the `/slots` read's own rule.
    fn slot_stats_json(&self) -> Value {
        let queue_depth = self.queue_depth.unwrap_or(0);
        let total = self.live_facts.map_or(1, |live| live.batch.max(1));
        let mut stats = Map::new();
        stats.insert("total".to_string(), Value::from(total));
        stats.insert(
            "active".to_string(),
            Value::from(self.in_flight.saturating_sub(u64::from(queue_depth))),
        );
        stats.insert("queue_depth".to_string(), Value::from(queue_depth));
        Value::Object(stats)
    }

    /// The load under way's progress: the kind is live; the percent and the gib
    /// are the engine session's (task 12d) and stand `null` until it lands.
    fn load_progress_json(&self) -> Value {
        let Some(kind) = self.replicas.first().and_then(|replica| replica.loading) else {
            return Value::Null;
        };
        let mut progress = Map::new();
        progress.insert("kind".to_string(), Value::from(kind.as_str()));
        progress.insert("percent".to_string(), Value::Null);
        progress.insert("gib".to_string(), Value::Null);
        Value::Object(progress)
    }

    /// The engine block: the context chain's figures, the generation, the INFO
    /// words and the engine's own figures. An engine that reports nothing gives
    /// the empty figures, never invented ones.
    fn engine_json(&self) -> Value {
        let mut engine = Map::new();
        if let Some(live) = self.live_facts {
            engine.insert("max_context".to_string(), Value::from(live.max_context));
            engine.insert("known_ctx".to_string(), Value::from(live.known_ctx));
        }
        if let Some(facts) = &self.facts {
            // EU5 step A fix (H1): the backend kind every configured model
            // carries, refused or not - `booked_facts` sets `engine` to
            // `"basalt"` for a Basalt model and `""` for the generic
            // adapter. `rollback_signals` decides Basalt from this word,
            // not from the optional `engine_bin` / `flags_checked` /
            // `not_understood` words a refused model never gets.
            engine.insert(
                "backend".to_string(),
                Value::from(if facts.engine == "basalt" {
                    "basalt"
                } else {
                    "openai_child"
                }),
            );
            engine.insert("configured_ctx".to_string(), Value::from(facts.n_ctx));
            // EU3 step B: the engine binary this model was launched with (the
            // per-model `engine-bin`), Flowtilla's own input word - Python's
            // engine block has no such key; absent where the facts hold none.
            if let Some(engine_bin) = &facts.engine_bin {
                engine.insert("engine_bin".to_string(), Value::from(engine_bin.clone()));
            }
            // EU8: only an unchecked model carries the key.
            if facts.flags_checked == Some(false) {
                engine.insert("flags_checked".to_string(), Value::from(false));
            }
        }
        if let Some(generation) = generation_of_replicas(self.replicas) {
            engine.insert("gen".to_string(), Value::from(generation.0));
        }
        let view = self.engine_view;
        engine.insert(
            "info".to_string(),
            Value::Object(view.map_or_else(Map::new, |view| view.info.clone())),
        );
        // The parse requires the key (null stands for "no source yet").
        engine.insert(
            "prefill_tok_s_mean".to_string(),
            match view.and_then(|view| view.prefill_tok_s_mean) {
                Some(mean) => Value::from(mean),
                None => Value::Null,
            },
        );
        engine.insert(
            "conversation".to_string(),
            Value::Object(view.map_or_else(Map::new, |view| view.conversation.clone())),
        );
        if let Some(totals) = view.and_then(|view| view.conversation_totals.clone()) {
            engine.insert("conversation_totals".to_string(), Value::Object(totals));
        }
        if let Some(totals) = view.and_then(|view| view.console_prom_totals.clone()) {
            engine.insert("console_prom_totals".to_string(), Value::Object(totals));
        }
        // EU2 step B: the engine-reply figures the Basalt backend counts (a Flowtilla addition -
        // Python's engine block has no such key), summed over all replicas of the model.
        // Only a model with a replica that ANSWERED a view carries them, so a model whose
        // adapter reports no view keeps this block exactly as it was.
        if let Some(counters) = self.not_understood {
            let mut pair = Map::new();
            pair.insert("malformed".to_string(), Value::from(counters.malformed));
            pair.insert("unknown_word".to_string(), Value::from(counters.unknown_word));
            engine.insert("not_understood".to_string(), Value::Object(pair));
        }
        // P6.11: the conversations saved through the engine's own API before ending it (a Flowtilla addition -
        // Python's engine block has no such key), summed over all replicas of the model.
        if let Some(totals) = self.conversation_saves {
            let mut saves = Map::new();
            saves.insert("saved".to_string(), Value::from(totals.saved));
            saves.insert("failed".to_string(), Value::from(totals.failed));
            saves.insert("tokens".to_string(), Value::from(totals.tokens));
            saves.insert("seconds".to_string(), Value::from(totals.seconds));
            engine.insert("conversation_saves".to_string(), Value::Object(saves));
        }
        // EU2 PR2: the wire profile the primary engine picked at READY (a
        // Flowtilla addition, like `not_understood`), and the model's
        // `allow_unverified_engine` switch, only when the model set it.
        if let Some(profile) = view.and_then(|view| view.wire_profile.as_ref()) {
            let mut wp = Map::new();
            wp.insert("protocol".to_string(), Value::from(profile.protocol.to_string()));
            wp.insert(
                "version".to_string(),
                match profile.version {
                    Some((major, minor, patch)) => Value::from(format!("{major}.{minor}.{patch}")),
                    None => Value::Null,
                },
            );
            wp.insert("pmatch_turn".to_string(), Value::from(profile.pmatch_turn));
            wp.insert("media_cache".to_string(), Value::from(profile.media_cache));
            wp.insert("fallback".to_string(), Value::from(profile.fallback));
            wp.insert("unverified".to_string(), Value::from(profile.unverified));
            engine.insert("wire_profile".to_string(), Value::Object(wp));
        }
        if view.is_some_and(|view| view.allow_unverified_engine) {
            engine.insert("allow_unverified_engine".to_string(), Value::from(true));
        }
        Value::Object(engine)
    }

    /// The model's gpu index: the first replica's first card, 0 where the books
    /// know no card.
    fn gpu_index(&self) -> i64 {
        self.replicas
            .first()
            .and_then(|replica| replica.cards.as_ref())
            .and_then(|cards| cards.first())
            .map_or(0, |card| i64::from(*card))
    }
}

/// The primary replica's engine generation, when the books carry one.
fn generation_of_replicas(replicas: &[ReplicaView]) -> Option<Generation> {
    replicas.first().and_then(|replica| replica.generation)
}

/// The accounting block's figures.
struct Accounting {
    /// `started_at`: the totals file's `since`, the server's start on a fresh
    /// service.
    started_at: f64,
    /// `requests_done`: the file's `requests`.
    requests_done: i64,
    /// The five counts, as the file carries them.
    totals: Map<String, Value>,
}

impl Accounting {
    /// Python's fresh service: the server's start, every count 0 -
    /// [`TotalsState::load`](crate::telemetry::totals::TotalsState::load)'s own
    /// fresh state.
    fn zero(created: u64) -> Self {
        let mut totals = Map::new();
        totals.insert("prompt".to_string(), Value::from(0));
        totals.insert("reused".to_string(), Value::from(0));
        totals.insert("written".to_string(), Value::from(0));
        totals.insert("prompt_ms".to_string(), Value::from(0.0));
        totals.insert("decode_ms".to_string(), Value::from(0.0));
        Self {
            started_at: Duration::from_secs(created).as_secs_f64(),
            requests_done: 0,
            totals,
        }
    }

    /// The totals owner's snapshot: `{"since", "requests", ...the five counts}`.
    fn of(snapshot: &Value) -> Option<Self> {
        let snapshot = snapshot.as_object()?;
        let started_at = snapshot.get("since")?.as_f64()?;
        let requests_done = snapshot.get("requests")?.as_i64()?;
        let mut totals = Map::new();
        for key in ["prompt", "reused", "written", "prompt_ms", "decode_ms"] {
            let value = snapshot.get(key)?;
            totals.insert(key.to_string(), value.clone());
        }
        Some(Self {
            started_at,
            requests_done,
            totals,
        })
    }
}

/// The router input: the pools and the replica services empty (the module
/// docs), the queue and the swap off the telemetry view, the registry off the
/// start-up view, the errors and the held MiB off the status rows.
fn router_object(
    handles: &LiveHandles<'_>,
    telemetry: &TelemetryView,
    statuses: &[ModelStatus],
    now: f64,
    max_loaded: i64,
) -> Map<String, Value> {
    let mut router = Map::new();
    // Flowtilla has no `--max-loaded-models`; `--co-resident` / `--card-share`
    // are what let two models stay loaded, so the caller maps either switch
    // on to `max_loaded` 2 and both off to 1 (the combined branch's gate).
    router.insert("max_loaded".to_string(), Value::from(max_loaded));
    router.insert("pools".to_string(), Value::Object(Map::new()));
    router.insert("replicas".to_string(), Value::Array(Vec::new()));
    let mut queue = Vec::with_capacity(telemetry.queue.len());
    for turn in &telemetry.queue {
        let mut entry = Map::new();
        entry.insert("model".to_string(), Value::String(turn.model.clone()));
        entry.insert("at".to_string(), Value::from(now - turn.waited.as_secs_f64()));
        entry.insert("holds".to_string(), Value::Bool(turn.holds));
        queue.push(Value::Object(entry));
    }
    router.insert("queue".to_string(), Value::Array(queue));
    router.insert(
        "swap".to_string(),
        telemetry.swap.as_ref().map_or(Value::Null, swap_json),
    );
    if let Some(startup) = handles.startup {
        let view = startup.borrow();
        let mut registry = Vec::with_capacity(view.slots.len());
        for slot in &view.slots {
            let mut entry = Map::new();
            entry.insert("name".to_string(), Value::String(slot.name.clone()));
            entry.insert("file".to_string(), Value::String(slot.file.clone()));
            entry.insert(
                "state".to_string(),
                Value::String(match slot.state {
                    SlotState::Starting => "starting".to_string(),
                    SlotState::Ready => "ready".to_string(),
                    SlotState::Failed => "failed".to_string(),
                }),
            );
            if let Some(error) = &slot.error {
                entry.insert("error".to_string(), Value::String(error.clone()));
            }
            entry.insert("max_context".to_string(), Value::from(slot.max_context));
            if slot.state == SlotState::Ready {
                if let Some((_, name)) = handles.models.iter().find(|(id, _)| *id == slot.model) {
                    entry.insert("model".to_string(), Value::String(name.clone()));
                }
            }
            registry.push(Value::Object(entry));
        }
        router.insert("registry".to_string(), Value::Array(registry));
        router.insert("registry_done".to_string(), Value::Bool(view.done));
    }
    router.insert("created".to_string(), Value::from(handles.created));
    let mut errors = Map::new();
    for status in statuses {
        // EU5 step A fix (M1+M3): the sticky `last_load_error`, not
        // `error` (Failed-only) - a loading or loaded model keeps its
        // failed load's entry until a load succeeds after it.
        if let Some(error) = status.last_load_error.as_ref().or(status.error.as_ref()) {
            errors.insert(status.name.clone(), Value::String(error.clone()));
        }
    }
    router.insert("errors".to_string(), Value::Object(errors));
    let mut cache = Map::new();
    for status in statuses {
        if let Some(mib) = status.parked_mib {
            cache.insert(status.name.clone(), Value::from(mib));
        }
    }
    if !cache.is_empty() {
        router.insert("cache".to_string(), Value::Object(cache));
    }
    router
}

/// One swap under way as the input's `swap`: `Router.swap_status`'s dict
/// (router.py 784-791), the elapsed rounded to a tenth as the assembly's own
/// elapsed figures are.
fn swap_json(swap: &SwapView) -> Value {
    let mut row = Map::new();
    row.insert(
        "from".to_string(),
        swap.from
            .as_ref()
            .map_or(Value::Null, |from| Value::String(from.clone())),
    );
    row.insert("to".to_string(), Value::String(swap.to.clone()));
    row.insert(
        "phase".to_string(),
        Value::String(swap.phase.half().as_str().to_string()),
    );
    row.insert(
        "elapsed_s".to_string(),
        Value::from(py_round1(swap.elapsed.as_secs_f64())),
    );
    row.insert("waiting".to_string(), Value::from(swap.waiting));
    Value::Object(row)
}

/// The service's `prom` (basalt @ 0db0a4faa `serve/router.py` `prom_snapshot`
/// over the model's `PromStats`, `serve/handler.py` 514-542): the hub's
/// per-model snapshot when the hub records the model's alias - the name the
/// feed keys by, never the engine's file name - and the zero snapshot
/// ([`empty_prom`], Python's fresh `PromStats`) with no hub on the shared
/// state (the telemetry OFF switch, TM12) or no finished request fed under the
/// alias yet. Python's absent-attribute behaviour: the figure stands at the
/// zero state, never an invented one.
fn service_prom(hub: Option<&TelemetrySnapshot>, name: &str) -> Value {
    match hub.and_then(|snapshot| snapshot.prom_of(name)) {
        Some(stats) => prom_json(stats),
        None => empty_prom(),
    }
}

/// The hub's [`PromSnapshot`] as the corpus `prom` object - the shape
/// [`PromStatsInput::from_json`](crate::telemetry::prom::PromStatsInput::from_json)
/// parses and [`empty_prom`] stands for at zero: the three histograms as
/// `(buckets, counts, sum, count)` arrays, `finished` as the reason -> count
/// object in first-seen order (the renderer sorts it, as Python sorts
/// `finished.items()`), the two draft counters. Basalt:
/// `serve/prometheus.py` 68-76 (`PromStats.snapshot`).
fn prom_json(stats: &PromSnapshot) -> Value {
    let histogram = |snapshot: &HistogramSnapshot| {
        Value::Array(vec![
            Value::Array(snapshot.buckets.iter().map(|bound| Value::from(*bound)).collect()),
            Value::Array(snapshot.counts.iter().map(|count| Value::from(*count)).collect()),
            Value::from(snapshot.sum),
            Value::from(snapshot.count),
        ])
    };
    let mut finished = Map::new();
    for (reason, count) in &stats.finished {
        finished.insert(reason.clone(), Value::from(*count));
    }
    let mut prom = Map::new();
    prom.insert("ttft".to_string(), histogram(&stats.ttft));
    prom.insert("e2e".to_string(), histogram(&stats.e2e));
    prom.insert("tpot".to_string(), histogram(&stats.tpot));
    prom.insert("finished".to_string(), Value::Object(finished));
    prom.insert("drafts_offered".to_string(), Value::from(stats.drafts_offered));
    prom.insert("drafts_accepted".to_string(), Value::from(stats.drafts_accepted));
    Value::Object(prom)
}

/// The Prometheus snapshot of a service the hub has not recorded: the three
/// histograms at their reference bounds with every count 0 - Python's fresh
/// `PromStats`. It stands with no hub on the shared state (the telemetry OFF
/// switch, TM12) and with a hub that holds no record of the model yet (no
/// finished request fed under its alias): Python's absent-attribute behaviour,
/// the state the hub would answer today, never an invented figure. Once the
/// hub records the model, [`prom_json`] carries its snapshot instead.
fn empty_prom() -> Value {
    let histogram = |buckets: &[f64]| {
        let counts = vec![Value::from(0u64); buckets.len() + 1];
        Value::Array(vec![
            Value::Array(buckets.iter().map(|bound| Value::from(*bound)).collect()),
            Value::Array(counts),
            Value::from(0.0),
            Value::from(0u64),
        ])
    };
    let mut prom = Map::new();
    prom.insert("ttft".to_string(), histogram(&TTFT_BUCKETS));
    prom.insert("e2e".to_string(), histogram(&E2E_BUCKETS));
    prom.insert("tpot".to_string(), histogram(&TPOT_BUCKETS));
    prom.insert("finished".to_string(), Value::Object(Map::new()));
    prom.insert("drafts_offered".to_string(), Value::from(0u64));
    prom.insert("drafts_accepted".to_string(), Value::from(0u64));
    Value::Object(prom)
}

/// The shown model's speeds for the hardware sampler (Python's
/// `telemetry_extra`: `tok_s`, `prefill_tok_s_mean`, the slot rows' `tok_s`).
/// Bounded like [`live_snapshot`]; it runs every sampler period.
///
/// STUB: answers no speeds.
pub async fn telemetry_extra(handles: &LiveHandles<'_>, model: &str) -> Extra {
    std::future::ready(()).await;
    let _ = (handles, model);
    Extra::default()
}

/// What the totals start-up reads (basalt @ 0db0a4faa `serve/server.py`
/// 781-801): the `--totals-file` given, the config file's path, the configured
/// model names in config order, whether the server runs more than one model
/// (`multi`: then each model gets its own file), `--totals-reset`, the pricing
/// flags given on the command line and the start time.
pub struct TotalsSetup<'a> {
    /// `--totals-file`, as given.
    pub given: Option<&'a str>,
    /// The config file's path.
    pub config: Option<&'a str>,
    /// The configured model names, in config order.
    pub models: &'a [String],
    /// More than one model: each model's totals go to its own file.
    pub multi: bool,
    /// `--totals-reset`: each file is reset (its previous content saved apart).
    pub reset: bool,
    /// The pricing flags the command line gave.
    pub prices: CliPrices,
    /// The start time, seconds since the epoch.
    pub now: i64,
}

/// What the totals start-up answers: the registry, the models it refused
/// (their index in config order and the reason - Python's `refuse(i, why)`, a
/// start-up refusal of that model alone) and the lines it printed (the
/// `--totals-reset` notes).
///
/// The caller logs each note as the `totals` tag's line and refuses each model
/// through the start-up registry exactly as Python's `refuse` does
/// (`registry.failed(index, why)`, basalt @ 0db0a4faa `serve/server.py`
/// 838-841): `flowtilla_router::api::RegistryCtl::failed(index, why)`, with the
/// index in config order.
pub struct TotalsStart {
    /// The registry.
    pub registry: TotalsRegistry,
    /// The refused models: `(index, reason)`.
    pub refusals: Vec<(usize, String)>,
    /// The start-up lines to log (`reset <model>, previous saved to <path>`).
    pub notes: Vec<String>,
    /// Each held model's restored `requests`, in config order: the router
    /// core's restart seed (`Setup::seed_requests`).
    pub seeds: Vec<(String, u64)>,
}

/// The bound of a totals reset's answer: the reset is one small file write on
/// the model's own owner task, and the bound only keeps a wedged owner from
/// parking a route forever - the 503 of an answer that never comes
/// (`docs/design.md` §3.1) - as `OWNER_BOUND` does for the owner's own awaits
/// (basalt @ 0db0a4faa serve/handler.py 731-744).
///
/// M3: it is `OWNER_BOUND` plus 5 s, because the owner's own awaits of the
/// reset carry `OWNER_BOUND`: the route's 503 must not be able to race a reset
/// the owner is still applying - the route gives up strictly after the
/// owner's bound, never within it, so a reset that is about to be answered is
/// never reported to the route as never answered.
const RESET_BOUND: Duration = Duration::from_secs(OWNER_BOUND.as_secs() + 5);

/// M3: the route's bound is strictly the owner's bound plus the 5 s - a 503
/// that raced a reset the owner was still applying would tell the route a
/// reset failed while the books were about to be reset.
const _: () = assert!(RESET_BOUND.as_secs() > OWNER_BOUND.as_secs());

/// The margin between the core's sweep deadline and the owner's refusal of a
/// reset (TM10b-2a step 2b): the owner's deadline is
/// `stamped + TOTALS_RESET_DEADLINE - RESET_MARGIN`, never LATER than the
/// core's (the property is stated at the stamp in
/// [`AccountingHook::totals_reset`]).
const RESET_MARGIN: Duration = Duration::from_secs(5);

/// The cap the ticket keeper arms at `Hold`: the core's sweep deadline plus
/// the route's bound. It is past the owner's latest possible answer (the
/// owner refuses a reset at `stamped + TOTALS_RESET_DEADLINE - RESET_MARGIN`,
/// and the stamp is at or after the hold by the effect's delivery time), so
/// the route's 503 can only mean "never answered", never "answered late".
/// `pub(crate)` so the tests use THIS cap, never a copy (TM10b-2a L6).
pub(crate) fn outer_cap() -> Duration {
    TOTALS_RESET_DEADLINE + RESET_BOUND
}

/// The output tokens a finished request needs to be a candidate for the best
/// decode rate (basalt @ 0db0a4faa serve/service.py 81).
const BEST_MIN_OUT: u64 = 256;

/// The prompt tokens a finished request needs to have read for the best prefill
/// rate (basalt @ 0db0a4faa serve/service.py 82).
const BEST_MIN_READ: i64 = 4096;

/// A prompt read faster than this pairs the wrong token count with the wrong
/// time, so the pair is not a record (basalt @ 0db0a4faa serve/service.py 83).
const BEST_MAX_READ_TOK_S: f64 = 200_000.0;

/// One message to a model's forwarder, in the order the router core emitted
/// the effects: an accounted request, a totals reset, or a read of the best.
enum Forward {
    /// One finished request: `number` is the number the core gave its history
    /// row, `generation` the engine generation it ran on (`None`: the best is
    /// not touched) and `summary` the row's figures.
    Accounted {
        number: u64,
        generation: Option<Generation>,
        summary: Box<RequestSummary>,
    },
    /// The model's books were reset: `ticket` names the route that waits and
    /// `stamped` is the instant the core's effect reached the hook (the
    /// owner's deadline is `stamped + TOTALS_RESET_DEADLINE - RESET_MARGIN`,
    /// TM10b-2a step 2b - stamped in the hook, NOT when the forwarder takes
    /// the message: the forwarder can sit behind a backlog of accounts).
    Reset { ticket: u64, stamped: Instant },
    /// A read of the best: `current` is the engine generation now, and the
    /// answer comes on `reply`.
    Best {
        current: Option<Generation>,
        reply: oneshot::Sender<Map<String, Value>>,
    },
}

/// One message to the registry's ticket keeper: a route's ticket is taken, a
/// taken reset is asked of the keeper whether it may still run, a ticket is
/// answered, or a ticket's timer has fired. The keeper is the only owner of
/// the waiting senders and of the timers, so the registry holds no lock
/// (plan §7: the state is owned by one task).
enum Ticket {
    /// A route waits on `ticket`; its sender is kept until an answer comes.
    /// The keeper arms the outer cap ([`outer_cap`]) from this message.
    Hold { ticket: u64, sender: AnswerSender },
    /// The model's forwarder has taken `ticket`'s reset and asks the keeper
    /// whether it may still run (TM10b-2a M1): the keeper - the ONE place
    /// that decides - answers `true` when the ticket is still waiting and
    /// untaken, marking it taken and extending the bound to at least
    /// `owner_deadline + RESET_BOUND` (never shortening it), and `false` when
    /// the ticket was already answered (its 503 went out), is unknown, or was
    /// taken before. A `false` answer means the forwarder does NOT touch the
    /// owner and answers nothing: the route has its 503, the file is untouched
    /// and the core keeps its count - a 503 ALWAYS means the reset never ran.
    Take {
        ticket: u64,
        owner_deadline: Instant,
        reply: oneshot::Sender<bool>,
    },
    /// `ticket` is answered - by the model's forwarder, by its bound, or by the
    /// hook for a model with no forwarder.
    Answer {
        ticket: u64,
        answer: Result<Value, (u16, Value)>,
    },
    /// A timer armed for `ticket` under `epoch` has fired. The keeper ignores
    /// it when the ticket's current epoch is newer (the ticket was re-armed
    /// since, so a later timer owns the bound) or when the ticket is gone
    /// (already answered): one answer per ticket, and a 503 that means
    /// "never answered", never "answered late".
    Expired { ticket: u64, epoch: u64 },
}

/// The sender half of a reset ticket's answer.
type AnswerSender = oneshot::Sender<Result<Value, (u16, Value)>>;

/// The best whole requests of one model's engine (basalt @ 0db0a4faa
/// serve/service.py 1265-1286): the two records `/metrics` shows, and the
/// engine generation they were taken on. A best is a fact about the engine that
/// produced it, so a restarted engine starts its own.
#[derive(Default)]
struct BestBook {
    records: Map<String, Value>,
    generation: Option<Generation>,
}

impl BestBook {
    /// `_drop_stale_best` (basalt @ 0db0a4faa serve/service.py 1265-1270): the
    /// records go when the engine's generation is not the one they were taken
    /// on. `None` is the Python's `getattr(self.engine, "gen", self._best_gen)`
    /// with no `gen` - the generation is unknown, so nothing is stale.
    fn drop_stale(&mut self, current: Option<Generation>) {
        let Some(generation) = current else {
            return;
        };
        if self.generation != Some(generation) {
            self.generation = Some(generation);
            self.records = Map::new();
        }
    }

    /// `_note_best` (basalt @ 0db0a4faa serve/service.py 1272-1286) on one
    /// history row: the decode record when the request output enough tokens and
    /// decoded faster than the best, the prefill record when it read enough of
    /// the prompt and read it faster than the best, at a rate Python's `round`
    /// to 0.1 and no faster than `BEST_MAX_READ_TOK_S`.
    fn note(&mut self, r: &Value) {
        let output = r.get("output_tokens").and_then(Value::as_u64).unwrap_or(0);
        let decode = r
            .get("decode_tok_s")
            .and_then(Value::as_f64)
            .filter(|rate| *rate != 0.0);
        if output >= BEST_MIN_OUT {
            if let Some(rate) = decode {
                if rate > best_of(&self.records, "decode") {
                    self.records.insert(
                        "decode".to_string(),
                        record([
                            ("tok_s", Value::from(rate)),
                            ("id", field(r, "id")),
                            ("time", field(r, "time")),
                            ("output_tokens", field(r, "output_tokens")),
                        ]),
                    );
                }
            }
        }
        let prompt = r.get("prompt_tokens").and_then(Value::as_i64).unwrap_or(0);
        let reused = r.get("reused").and_then(Value::as_i64).unwrap_or(0);
        let read = prompt - reused;
        // The rate divides the read by the prompt's seconds, so it reads the
        // two counts as the floats they are: exact for the counts a row
        // carries, and no `i64`-to-`f64` cast for the sake of one division.
        let read_f64 = r.get("prompt_tokens").and_then(Value::as_f64).unwrap_or(0.0)
            - r.get("reused").and_then(Value::as_f64).unwrap_or(0.0);
        let prompt_ms = r.get("prompt_ms").and_then(Value::as_f64).filter(|ms| *ms != 0.0);
        if read >= BEST_MIN_READ {
            if let Some(ms) = prompt_ms {
                let rate = py_round1(read_f64 / (ms / 1000.0));
                if rate <= BEST_MAX_READ_TOK_S && rate > best_of(&self.records, "prefill") {
                    self.records.insert(
                        "prefill".to_string(),
                        record([
                            ("tok_s", Value::from(rate)),
                            ("id", field(r, "id")),
                            ("time", field(r, "time")),
                            ("read_tokens", Value::from(read)),
                        ]),
                    );
                }
            }
        }
    }
}

/// The `tok_s` the best of one kind stands at, `0` where there is none
/// (basalt @ 0db0a4faa serve/service.py 1277, 1285's `.get("tok_s", 0)`).
fn best_of(records: &Map<String, Value>, kind: &str) -> f64 {
    records
        .get(kind)
        .and_then(|record| record.get("tok_s"))
        .and_then(Value::as_f64)
        .unwrap_or(0.0)
}

/// A row's field as it stands, `null` where the row has none.
fn field(row: &Value, key: &str) -> Value {
    row.get(key).cloned().unwrap_or(Value::Null)
}

/// One best record, in the Python's key order (serve/service.py 1278-1279,
/// 1286).
fn record(pairs: [(&str, Value); 4]) -> Value {
    let mut out = Map::new();
    for (key, value) in pairs {
        out.insert(key.to_string(), value);
    }
    Value::Object(out)
}

/// Python's `round(x, 1)` (basalt @ 0db0a4faa serve/service.py 1282): the exact
/// binary value decides, a tie goes to the even neighbour, and a non-finite
/// `x` is itself - as `telemetry/assemble.rs`'s own `py_round1` does.
fn py_round1(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    match format!("{x:.1}").parse::<f64>() {
        Ok(rounded) => rounded,
        Err(_) => x,
    }
}

/// The five counters one summary adds (basalt @ 0db0a4faa serve/service.py
/// 2305-2308), key by key as the registry documents them: the token counts JSON
/// ints, the two millisecond figures JSON floats, a missing figure the `or 0`
/// of the Python's own line.
fn adds_of(summary: &RequestSummary) -> RequestAdds {
    RequestAdds {
        prompt: Value::from(summary.prompt_tokens),
        reused: summary.reused.map_or(Value::from(0), Value::from),
        written: Value::from(summary.output_tokens),
        prompt_ms: summary.prompt_ms.map_or(Value::from(0.0), Value::from),
        decode_ms: summary.decode_ms.map_or(Value::from(0.0), Value::from),
    }
}

/// The `(status, body)` of a reset no route ever hears the answer to: the 503
/// of a router answer that never comes (`docs/design.md` §3.1).
fn not_answered() -> (u16, Value) {
    error_body(503, "the totals reset was not answered")
}

/// The `(status, body)` of a reset of a model with no totals file
/// (basalt @ 0db0a4faa serve/handler.py 733-735).
fn no_totals_file() -> (u16, Value) {
    error_body(400, "no totals file configured")
}

fn error_body(status: u16, message: &str) -> (u16, Value) {
    let mut error = Map::new();
    error.insert("message".to_string(), Value::from(message));
    let mut body = Map::new();
    body.insert("error".to_string(), Value::Object(error));
    (status, Value::Object(body))
}

/// One configured model's books: its owner task's handle and the forwarder that
/// is the only writer of them, in the order the core emitted the effects.
#[derive(Clone)]
struct ModelEntry {
    handle: TotalsHandle,
    forwarder: mpsc::UnboundedSender<Forward>,
    path: Option<PathBuf>,
}

/// What the registry shares between its clones. No lock anywhere (plan §7, and
/// `clippy.toml`'s banned types): the model map is built once at start-up and
/// never written again, the ticket counter is an atomic, the waiting reset
/// senders belong to the ticket keeper task alone, and the attached router
/// rides a `watch` channel the forwarders read without a lock.
struct RegistryInner {
    models: Arc<HashMap<String, ModelEntry>>,
    tickets: Option<mpsc::UnboundedSender<Ticket>>,
    ticket: AtomicU64,
    router: watch::Sender<Option<RouterHandle>>,
}

impl Default for RegistryInner {
    fn default() -> Self {
        Self {
            models: Arc::new(HashMap::new()),
            tickets: None,
            ticket: AtomicU64::new(0),
            router: watch::channel(None).0,
        }
    }
}

/// The per-model totals accumulator (`TM10b` G4 + G6): one totals book per
/// model, kept across its engine's respawns (corpus case 30), written to the
/// model's own totals file, with the best whole requests recorded against the
/// engine generation they ran on. Cheap to clone; every clone is the same
/// registry.
///
/// Per configured, non-refused model it holds the model's [`TotalsHandle`] -
/// the single owner of that model's books and file - and an unbounded sender to
/// that model's FORWARDER task, one per model, which receives messages in order
/// and handles each fully before the next: an accounted request is booked and
/// its row's best noted, a reset zeroes the books and answers the waiting
/// route, a best read answers after every request queued before it. The
/// [`AccountingHook`] impls are only sends to that forwarder: they never block,
/// never panic and never spawn per call.
///
/// [`Default`] gives an INERT registry: no model, no ticket keeper, so
/// [`TotalsRegistry::expect_reset`] answers `None` for every name and the
/// forwarder sends of [`TotalsRegistry::add_request`] find no entry. Only
/// [`TotalsRegistry::spawn`] starts a registry that holds models.
#[derive(Clone, Default)]
pub struct TotalsRegistry {
    inner: Arc<RegistryInner>,
}

impl fmt::Debug for TotalsRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut names: Vec<&str> = self.inner.models.keys().map(String::as_str).collect();
        names.sort_unstable();
        f.debug_struct("TotalsRegistry").field("models", &names).finish()
    }
}

impl TotalsRegistry {
    /// The totals start-up (basalt @ 0db0a4faa `serve/server.py` 781-801).
    ///
    /// Model by model in config order: `totals_path_of(given, config)`, then -
    /// `multi` - `totals_path_for_model(path, name)` and the share refusal of
    /// 784-787, then `--totals-reset`'s `totals_reset_file` and its note of
    /// 795-799, and finally the state's own start-up read (801, whose file's
    /// `requests` is what lane E seeds the core with, through
    /// [`TotalsRegistry::handle`]'s snapshot). An `Err` from either path
    /// function refuses THAT model with the error text, as Python's `refuse(i,
    /// str(e))` does for a `ModelError` (788-789); the `ValueError` the
    /// reference raises for a model name with no letters or digits (serve/
    /// totals.py 39) and for a config that names no file (30, 40) escapes its
    /// `except ModelError` and kills the start-up, so this refuses the model
    /// instead of dying with it.
    #[must_use = "the registry is the server's totals; dropping it loses them"]
    pub fn spawn(setup: &TotalsSetup<'_>) -> TotalsStart {
        let (tickets, held) = mpsc::unbounded_channel();
        let (router, router_watch) = watch::channel(None);
        tokio::spawn(keep_tickets(tickets.clone(), held));
        let mut models: HashMap<String, ModelEntry> = HashMap::new();
        let mut refusals: Vec<(usize, String)> = Vec::new();
        let mut notes: Vec<String> = Vec::new();
        let mut seeds: Vec<(String, u64)> = Vec::new();
        // `totals_owner` of serve/server.py 787: the first model that took a
        // path, by the path's text.
        let mut owner: HashMap<String, String> = HashMap::new();
        for (index, name) in setup.models.iter().enumerate() {
            let base = match totals_path_of(setup.given, setup.config) {
                Ok(path) => path,
                Err(why) => {
                    refusals.push((index, why));
                    continue;
                }
            };
            let path = match (&base, setup.multi) {
                (Some(base), true) => match totals_path_for_model(base, name) {
                    Ok(per_model) => Some(per_model),
                    Err(why) => {
                        refusals.push((index, why));
                        continue;
                    }
                },
                (other, _) => other.clone(),
            };
            if setup.multi {
                if let Some(text) = &path {
                    if let Some(first) = owner.get(text) {
                        refusals.push((
                            index,
                            format!(
                                "models {} and {} would share the totals file {text}; rename one of them",
                                pyfmt::py_repr_str(first),
                                pyfmt::py_repr_str(name),
                            ),
                        ));
                        continue;
                    }
                    owner.insert(text.clone(), name.clone());
                }
            }
            let file = path.clone().map(PathBuf::from);
            if setup.reset {
                if let Some(text) = &path {
                    match totals_reset_file(Path::new(text)) {
                        Ok(Some(prev)) => notes.push(format!("reset {name}, previous saved to {}", prev.display())),
                        Ok(None) => {}
                        Err(e) => {
                            refusals.push((index, format!("could not reset {text}: {e}")));
                            continue;
                        }
                    }
                }
            }
            let state = TotalsState::load(file.clone(), setup.now, &setup.prices);
            seeds.push((name.clone(), state.requests_seed()));
            let handle = TotalsOwner::spawn(state);
            let (forwarder, rx) = mpsc::unbounded_channel();
            tokio::spawn(forward(handle.clone(), rx, tickets.clone(), router_watch.clone()));
            models.insert(
                name.clone(),
                ModelEntry {
                    handle,
                    forwarder,
                    path: file,
                },
            );
        }
        let registry = TotalsRegistry {
            inner: Arc::new(RegistryInner {
                models: Arc::new(models),
                tickets: Some(tickets),
                ticket: AtomicU64::new(0),
                router,
            }),
        };
        TotalsStart {
            registry,
            refusals,
            notes,
            seeds,
        }
    }

    /// One accounted request for `model` (basalt @ 0db0a4faa
    /// `serve/service.py` 2303-2309, 2325-2337): its counters into the model's
    /// books, its row's best figures, and the books' `requests` SET to
    /// `number` - the router core's `requests_done` after its `+= 1`, the one
    /// counter (`Model::requests_done`), never counted here on its own.
    ///
    /// The router core calls it through [`AccountingHook::accounted`] in the
    /// order it numbered the requests (`Effect::RequestAccounted`): only a
    /// request whose summary the core stored as a history row, so a request
    /// that never ran is not here and leaves no gap. Never blocks: the books,
    /// the file and the best are the model's owner task's.
    ///
    /// The counters from the summary, key by key as Python adds them
    /// (`account.totals[key] += add`):
    /// - `prompt` = `summary.prompt_tokens` (Python's `seen`), a JSON int;
    /// - `reused` = `summary.reused`, or 0 when `None`, a JSON int;
    /// - `written` = `summary.output_tokens` (Python's `n`), a JSON int;
    /// - `prompt_ms` = `summary.prompt_ms`, or 0.0 when `None`, a JSON float;
    /// - `decode_ms` = `summary.decode_ms`, or 0.0 when `None`, a JSON float.
    ///
    /// The best (`_note_best`, 1272-1286, on the row `records::row` builds from
    /// this summary as `r_{number:04}`): first dropped when `generation` is not
    /// the one the model's best was taken on (`_drop_stale_best`, 1265-1270),
    /// then the decode record when `output_tokens >= BEST_MIN_OUT` (256) and
    /// the row's `decode_tok_s` beats it, the prefill record when the read
    /// tokens (`prompt_tokens - reused`) reach `BEST_MIN_READ` (4096) and
    /// their rate, rounded to 0.1 and at most `BEST_MAX_READ_TOK_S` (200000),
    /// beats it. `generation` is the engine generation the request ran on
    /// (`None`: the best is not touched).
    pub fn add_request(&self, model: &str, summary: &RequestSummary, number: u64, generation: Option<Generation>) {
        let Some(entry) = self.entry(model) else {
            tracing::debug!("the totals registry holds no {model}: the accounted request {number} is dropped");
            return;
        };
        let message = Forward::Accounted {
            number,
            generation,
            summary: Box::new(summary.clone()),
        };
        if entry.forwarder.send(message).is_err() {
            tracing::debug!("{model}'s totals forwarder is gone: the accounted request {number} is dropped");
        }
    }

    /// The route's side of `/api/totals-reset` (basalt @ 0db0a4faa
    /// `serve/handler.py` 731-744): a ticket and the receiver of the reset's
    /// answer, before the route sends `RouterHandle::totals_reset(model,
    /// ticket)`. The books reset when the core's `Effect::TotalsReset` reaches
    /// [`AccountingHook::totals_reset`] with that ticket, after every request
    /// numbered before it; the answer is Python's `{"status": "reset",
    /// "previous": <path or null>}`, or `(400, no totals file configured)`.
    /// `None` for a model the registry does not hold.
    ///
    /// A held model with NO totals path is answered at once `(400, no totals
    /// file configured)` (handler.py 733-735) and the route sends NOTHING to
    /// the core: there is no book to reset, so no effect can come and none is
    /// asked for. A held model with a path gets a fresh ticket and a receiver
    /// that is answered when the effect arrives, or by the ticket keeper's
    /// bound: the outer cap ([`outer_cap`]) armed at the `Hold`; the
    /// forwarder's `Take` then asks the keeper whether the reset may still
    /// run, and the keeper answers false for a ticket already answered (the
    /// 503 stands and the reset never runs) or extends the bound to at least
    /// the owner's deadline plus [`RESET_BOUND`] - so the `(503, the totals
    /// reset was not answered)` means "never answered", never "answered late"
    /// (TM10b-2a step 1, M1).
    #[must_use = "the ticket and the answer are the route's; dropping them loses the reset"]
    pub fn expect_reset(&self, model: &str) -> Option<(u64, ResetAnswer)> {
        let tickets = self.inner.tickets.clone()?;
        let entry = self.entry(model)?;
        let (sender, answer) = oneshot::channel();
        let ticket = self.inner.ticket.fetch_add(1, Ordering::SeqCst) + 1;
        if entry.path.is_none() {
            let _ = sender.send(Err(no_totals_file()));
            return Some((ticket, answer));
        }
        if tickets.send(Ticket::Hold { ticket, sender }).is_err() {
            tracing::debug!("the ticket keeper is gone: the reset's ticket {ticket} is not taken");
            return None;
        }
        Some((ticket, answer))
    }

    /// The model's best whole requests as `/metrics` shows them (`best`,
    /// `serve/service.py` 1241-1243): `{"decode": {..}, "prefill": {..}}`,
    /// each present once recorded; empty when `current` is not the generation
    /// they were taken on (`_drop_stale_best` runs at every read too).
    ///
    /// The read is a message to the model's forwarder, so it is answered after
    /// every accounted request and reset queued before it: the caller never
    /// races the books.
    pub async fn best(&self, model: &str, current: Option<Generation>) -> serde_json::Map<String, Value> {
        let Some(entry) = self.entry(model) else {
            return serde_json::Map::new();
        };
        let (reply, answer) = oneshot::channel();
        if entry.forwarder.send(Forward::Best { current, reply }).is_err() {
            return serde_json::Map::new();
        }
        match answer.await {
            Ok(records) => records,
            Err(_) => serde_json::Map::new(),
        }
    }

    /// One model's totals owner, for the routes that act on one service's
    /// books: `/api/pricing` and `/api/totals-reset` take the SHOWN model's
    /// (`shown = router.shown()`, basalt @ 0db0a4faa serve/handler.py 705-744,
    /// then `set_prices` / the reset on that service alone). The registry
    /// keeps one [`TotalsHandle`] per configured model - the single owner of
    /// that model's books and file, never a second one - and this answers a
    /// clone of it. `None` for a name the registry does not hold.
    #[must_use = "the handle is the only way to the model's books"]
    pub fn handle(&self, model: &str) -> Option<TotalsHandle> {
        self.entry(model).map(|entry| entry.handle)
    }

    /// The router the forwarders report each totals reset's outcome to
    /// (TM10b-2a M2, `RouterHandle::totals_reset_done`). The registry is the
    /// router's accounting hook, so it exists before the router does: the
    /// start-up attaches the router's handle once it is spawned. A reset whose
    /// outcome finds no router attached is reported to no one, and the core's
    /// sweep ends it as failed.
    pub fn attach_router(&self, router: RouterHandle) {
        self.inner.router.send_replace(Some(router));
    }

    /// One model's entry: the map is written once at start-up and only read
    /// after that, so this is a plain lookup.
    fn entry(&self, model: &str) -> Option<ModelEntry> {
        self.inner.models.get(model).cloned()
    }
}

/// One waiting ticket's state in the keeper: the route's sender, the epoch
/// its live timer was armed under, the deadline that timer fires at, and
/// whether the forwarder already took the reset (TM10b-2a M1: a taken ticket
/// is never taken again, and its reset is never asked of the owner twice).
struct Waiting {
    sender: AnswerSender,
    epoch: u64,
    deadline: Instant,
    taken: bool,
}

/// The ticket keeper: the only owner of the waiting reset senders, one message
/// per operation, so no route's ticket is answered twice and no lock stands
/// between two resets (plan §7).
///
/// The keeper owns the route's timers, and why (TM10b-2a step 1, M1): the 503
/// of a reset must mean "never answered", never "answered late". A bound that
/// ran from `expect_reset` alone could fire while the reset sat queued behind
/// another (the core queues them) or behind the forwarder's backlog of
/// accounts - the route would hear 503 for a reset the owner was about to
/// apply. So `Hold` arms the OUTER cap ([`outer_cap`], past the owner's
/// latest possible answer), and `Take` - the forwarder's question, when it
/// takes the reset - is the ONE decision of whether the reset may still run:
/// an answered, unknown or already-taken ticket gets `false` (the reset never
/// runs and the 503 stands), a waiting one gets `true` and its bound extends
/// to at least `owner_deadline + RESET_BOUND`, never shortening the cap
/// already armed: after a take, no 503 can come before the owner applied or
/// refused. A timer that fires sends an expiry carrying the epoch it was
/// armed under; the keeper ignores an expiry whose epoch is not the ticket's
/// current one (it was re-armed since, so a later timer owns the bound) and
/// an answer for a ticket already answered. The timers are spawned sleep
/// tasks sending messages here - no lock type, the state stays with one task.
async fn keep_tickets(tickets: mpsc::UnboundedSender<Ticket>, mut rx: mpsc::UnboundedReceiver<Ticket>) {
    let mut waiting: HashMap<u64, Waiting> = HashMap::new();
    let mut epoch: u64 = 0;
    while let Some(message) = rx.recv().await {
        match message {
            Ticket::Hold { ticket, sender } => {
                epoch += 1;
                let deadline = Instant::now() + outer_cap();
                waiting.insert(
                    ticket,
                    Waiting {
                        sender,
                        epoch,
                        deadline,
                        taken: false,
                    },
                );
                arm_timer(&tickets, ticket, epoch, outer_cap());
            }
            Ticket::Take {
                ticket,
                owner_deadline,
                reply,
            } => {
                // The ONE decision of whether a reset may still run (TM10b-2a
                // M1): an answered, unknown or already-taken ticket gets a
                // `false` - the forwarder then leaves the file alone and the
                // core keeps its count, consistent with the 503 that went out.
                match waiting.get_mut(&ticket) {
                    None | Some(Waiting { taken: true, .. }) => {
                        let _ = reply.send(false);
                    }
                    Some(waiting) => {
                        let _ = reply.send(true);
                        waiting.taken = true;
                        // The bound runs to the owner's latest possible
                        // answer plus the route's bound, never shortening the
                        // cap already armed: after a take, no 503 can come
                        // before the owner applied or refused.
                        let later = owner_deadline + RESET_BOUND;
                        if later > waiting.deadline {
                            epoch += 1;
                            waiting.epoch = epoch;
                            waiting.deadline = later;
                            arm_timer(&tickets, ticket, epoch, later - Instant::now());
                        }
                    }
                }
            }
            Ticket::Answer { ticket, answer } => {
                if let Some(waiting) = waiting.remove(&ticket) {
                    if waiting.sender.send(answer).is_err() {
                        tracing::debug!("the route that asked for the totals reset of ticket {ticket} went away");
                    }
                }
            }
            Ticket::Expired { ticket, epoch: fired } => {
                let stale = waiting.get(&ticket).is_none_or(|waiting| waiting.epoch != fired);
                if stale {
                    continue;
                }
                if let Some(waiting) = waiting.remove(&ticket) {
                    if waiting.sender.send(Err(not_answered())).is_err() {
                        tracing::debug!("the route that asked for the totals reset of ticket {ticket} went away");
                    }
                }
            }
        }
    }
}

/// One timer: a spawned sleep that sends the expiry carrying the epoch it was
/// armed under when it fires.
fn arm_timer(tickets: &mpsc::UnboundedSender<Ticket>, ticket: u64, epoch: u64, after: Duration) {
    let tickets = tickets.clone();
    tokio::spawn(async move {
        tokio::time::sleep(after).await;
        let _ = tickets.send(Ticket::Expired { ticket, epoch });
    });
}

/// One model's forwarder: the only task that writes its books, one message at a
/// time, in the order the router core emitted the effects. A totals reset's
/// outcome is reported to the attached router (`RouterHandle::totals_reset_done`)
/// before the route's ticket is answered: the core holds the model's numbering
/// until that report, so a reset answered without one would leave the core
/// waiting for its sweep (TM10b-2a M2).
///
/// The outcome reported to the router is ALWAYS the one the owner applied
/// (TM10b-2a step 2): a reset is awaited with no give-up
/// ([`TotalsHandle::reset_awaited`]), so the forwarder never reports a failure
/// the owner did not answer, and the owner refuses a reset past its deadline
/// instead of applying it late - so the file and the core agree on every path.
/// A reset whose ticket was already answered is never started at all (TM10b-2a
/// M1): the keeper's `Take` answers false, the forwarder reports the failure
/// and leaves the file alone, consistent with the 503 that went out. A dead
/// owner is still covered by the core's sweep ([`TOTALS_RESET_DEADLINE`]).
async fn forward(
    handle: TotalsHandle,
    mut rx: mpsc::UnboundedReceiver<Forward>,
    tickets: mpsc::UnboundedSender<Ticket>,
    mut router: watch::Receiver<Option<RouterHandle>>,
) {
    let mut book = BestBook::default();
    while let Some(message) = rx.recv().await {
        match message {
            Forward::Accounted {
                number,
                generation,
                summary,
            } => {
                let summary = *summary;
                book.drop_stale(generation);
                let adds = adds_of(&summary);
                if handle.account(number, adds).await.is_err() {
                    tracing::debug!("the totals owner is gone: the accounted request {number} was not booked");
                }
                let row = row(&summary, &format!("r_{number:04}"));
                book.note(&row);
            }
            Forward::Reset { ticket, stamped } => {
                // The owner's deadline, stamped in the hook when the core's
                // effect arrived: the owner applies only before it, so
                // whichever side gives up first the file and the core agree
                // (TM10b-2a step 2b).
                let owner_deadline = stamped + TOTALS_RESET_DEADLINE - RESET_MARGIN;
                // The keeper is the ONE place that decides whether a reset
                // may still run (TM10b-2a M1): a ticket already answered -
                // its 503 went out - or unknown means the reset must NOT run.
                // The forwarder does not touch the owner, reports the failure
                // and answers nothing (the route has its answer): the file
                // stays untouched and the core keeps its count, consistent
                // with the 503.
                let (reply, may_run) = oneshot::channel();
                if tickets
                    .send(Ticket::Take {
                        ticket,
                        owner_deadline,
                        reply,
                    })
                    .is_err()
                {
                    tracing::debug!("the ticket keeper is gone: the reset's ticket {ticket} is not asked");
                }
                if !may_run.await.unwrap_or(false) {
                    if let Some(router) = router.borrow().clone() {
                        if let Err(err) = router.totals_reset_done(ticket, false) {
                            tracing::debug!("the router is gone: the reset of ticket {ticket} is not reported: {err}");
                        }
                    }
                    continue;
                }
                // Awaited with NO give-up: the outcome reported is always the
                // one the owner applied (TM10b-2a step 2).
                let answer = match handle.reset_awaited(owner_deadline).await {
                    Ok(inner) => inner,
                    Err(_) => Err(not_answered()),
                };
                let ok = answer.is_ok();
                if let Some(router) = router.borrow_and_update().clone() {
                    if let Err(err) = router.totals_reset_done(ticket, ok) {
                        tracing::debug!(
                            "the router is gone: the reset's outcome of ticket {ticket} is not reported: {err}"
                        );
                    }
                }
                if tickets.send(Ticket::Answer { ticket, answer }).is_err() {
                    tracing::debug!("the ticket keeper is gone: the reset's ticket {ticket} is not answered");
                }
            }
            Forward::Best { current, reply } => {
                book.drop_stale(current);
                let _ = reply.send(book.records.clone());
            }
        }
    }
}

/// The answer of one totals reset, as `/api/totals-reset` sends it: `Ok` the
/// body, `Err` the status and the body (`TotalsState::reset`'s shape).
pub type ResetAnswer = oneshot::Receiver<Result<Value, (u16, Value)>>;

/// The router core's accounting seam, installed by the server in its `Hooks`:
/// each accounted request and each totals reset reach the registry in the
/// order the core emitted them.
impl AccountingHook for TotalsRegistry {
    fn accounted(&self, model: &str, number: u64, generation: Option<Generation>, summary: &RequestSummary) {
        self.add_request(model, summary, number, generation);
    }

    /// The core's `Effect::TotalsReset` for `model`, carrying the ticket
    /// [`TotalsRegistry::expect_reset`] gave the route: the model's forwarder
    /// resets its books and answers the ticket. A model with no forwarder
    /// (refused or unknown) has no book to reset, so the waiting route is
    /// answered Python's `(400, no totals file configured)` (handler.py
    /// 733-735) instead of being left to the bound - and the outcome is
    /// reported to the attached router (`totals_reset_done(ticket, false)`)
    /// either way: the core may hold that model and would otherwise wait for
    /// its sweep (TM10b-2a M2).
    fn totals_reset(&self, model: &str, ticket: u64) {
        // The stamp is taken INSIDE the hook, when the core's effect arrives -
        // NOT when the forwarder takes the message (the forwarder can sit
        // behind a backlog of accounts).
        //
        // The property the integrator asked to be stated: the owner's deadline
        // is never LATER than the core's. The core arms
        // `now + TOTALS_RESET_DEADLINE` when the reset becomes running and
        // emits `Effect::TotalsReset` in the same step; the actor calls this
        // hook while executing that effect, so the stamp is after the core's
        // arm by the effect's delivery time only, and the 5 s RESET_MARGIN
        // covers that delivery plus the outcome's way back. A reset queued in
        // the core gets its effect only when it becomes running, so the same
        // holds. If any path could deliver the effect more than 5 s after the
        // core armed its deadline, the right fix is to carry the core's
        // deadline in `Effect::TotalsReset` (an approved API change, not done
        // here).
        let sent = self.entry(model).is_some_and(|entry| {
            entry
                .forwarder
                .send(Forward::Reset {
                    ticket,
                    stamped: Instant::now(),
                })
                .is_ok()
        });
        if sent {
            return;
        }
        tracing::debug!(
            "the totals registry holds no forwarder for {model}: the reset's ticket {ticket} is answered here"
        );
        if let Some(router) = self.inner.router.borrow().clone() {
            if let Err(err) = router.totals_reset_done(ticket, false) {
                tracing::debug!("the router is gone: the reset of ticket {ticket} is not reported: {err}");
            }
        }
        if let Some(tickets) = &self.inner.tickets {
            if tickets
                .send(Ticket::Answer {
                    ticket,
                    answer: Err(no_totals_file()),
                })
                .is_err()
            {
                tracing::debug!("the ticket keeper is gone: the reset of ticket {ticket} is not answered");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    //! The route's bound and the owner's deadline (TM10b-2a F-server, M1 and
    //! M2 of G-server): the 503 of a reset must mean "never answered", never
    //! "answered late", and the file and the core must agree on every path.
    //! A-d and f, g run on virtual time over a fake owner (the test drains
    //! the ops channel); e runs over a REAL owner on the real clock with an
    //! explicit past deadline - the brief's fallback, because virtual time
    //! cannot cross the owner's blocking-pool work.

    use std::fs;
    use std::path::Path;

    use tokio::sync::oneshot::error::TryRecvError;
    use tokio::time::Instant;

    use super::*;
    use crate::telemetry::totals::TotalsOp;

    /// One finished request's figures: the five the accounting adds, and
    /// nothing else the books read.
    fn summary(prompt: u32, reused: Option<u32>, out: u32) -> RequestSummary {
        RequestSummary {
            path: "/v1/chat/completions".to_string(),
            slot: Some(0),
            started_unix_s: 1_765_411_200.0,
            duration_s: 41.5,
            finish: "stop".to_string(),
            prompt_tokens: prompt,
            reused,
            output_tokens: out,
            prompt_ms: None,
            decode_ms: None,
            generated: None,
            ttft_s: None,
            drafts_offered: None,
            drafts_accepted: None,
            hit_rate: None,
            pcie_share: None,
            ssd_share: None,
            draft_len: None,
        }
    }

    /// The body of a file reset that succeeded.
    fn reset_ok() -> Value {
        let mut reply = Map::new();
        reply.insert("status".to_string(), Value::from("reset"));
        reply.insert("previous".to_string(), Value::Null);
        Value::Object(reply)
    }

    /// A handle over a channel the test drains: the test IS the owner and
    /// answers the ops when it likes.
    fn fake_owner() -> (TotalsHandle, mpsc::Receiver<TotalsOp>) {
        let (tx, rx) = mpsc::channel(8);
        (TotalsHandle::from_channel(tx), rx)
    }

    /// A registry over ONE model, the keeper and the forwarder spawned as
    /// `TotalsRegistry::spawn` spawns them. `dead_forwarder`: the forwarder
    /// task is NOT spawned and its receiver is returned, so the hook's send
    /// still succeeds (the message queues) and nothing ever takes it.
    fn model_registry(
        handle: TotalsHandle,
        path: Option<PathBuf>,
        dead_forwarder: bool,
    ) -> (TotalsRegistry, Option<mpsc::UnboundedReceiver<Forward>>) {
        let (tickets, held) = mpsc::unbounded_channel();
        tokio::spawn(keep_tickets(tickets.clone(), held));
        let (forwarder, rx) = mpsc::unbounded_channel();
        let (router, router_watch) = watch::channel(None);
        let entry_handle = handle.clone();
        let mut models = HashMap::new();
        models.insert(
            "m".to_string(),
            ModelEntry {
                handle,
                forwarder,
                path,
            },
        );
        let registry = TotalsRegistry {
            inner: Arc::new(RegistryInner {
                models: Arc::new(models),
                tickets: Some(tickets.clone()),
                ticket: AtomicU64::new(0),
                router,
            }),
        };
        if dead_forwarder {
            (registry, Some(rx))
        } else {
            tokio::spawn(forward(entry_handle, rx, tickets, router_watch));
            (registry, None)
        }
    }

    /// The fake owner's next op: the channel carries only the ops the
    /// forwarder sends.
    async fn next_op(ops: &mut mpsc::Receiver<TotalsOp>) -> TotalsOp {
        match ops.recv().await {
            Some(op) => op,
            None => panic!("the owner's channel closed"),
        }
    }

    /// The route's answer within the bound, as the owner's Ok: the shared
    /// bound, the failure arms and the owner-task join of tests a, b and d
    /// live here once.
    async fn route_ok(answer: ResetAnswer, owner: tokio::task::JoinHandle<()>) -> Value {
        let timed = tokio::time::timeout(Duration::from_secs(60), answer).await;
        let Ok(inner) = timed else {
            panic!("the route is not answered within the bound");
        };
        owner.abort();
        let Ok(answer) = inner else {
            panic!("the keeper dropped the route's sender");
        };
        match answer {
            Ok(body) => body,
            Err((status, body)) => panic!("the route heard a failure instead of the owner's Ok: {status}: {body}"),
        }
    }

    /// Tests a and b share this: the answer is the owner's Ok, and it arrives
    /// at least `waited` after `began` - the forwarder answered only after
    /// the owner did.
    async fn answer_is_the_owners_ok(
        answer: ResetAnswer,
        owner: tokio::task::JoinHandle<()>,
        began: Instant,
        waited: Duration,
    ) {
        let body = route_ok(answer, owner).await;
        assert_eq!(body, reset_ok(), "the route hears the owner's Ok");
        assert!(
            Instant::now() - began >= waited,
            "the route heard an answer before the owner gave it at {waited:?}"
        );
    }

    /// a. Queued behind a slow forwarder: TWO accounts hold the forwarder
    /// 25 s each (virtual) - past the take but never past the owner's own
    /// bound, so nothing gives up - the reset waits behind them and is TAKEN
    /// only at ~50 s, and the owner's Ok reaches the route then - not the 503
    /// of a bound that ran from `expect_reset` (a bound armed at the Hold and
    /// left there fires at [`RESET_BOUND`], 30 s, before the take).
    #[tokio::test(start_paused = true)]
    async fn a_queued_reset_is_answered_with_the_owners_ok_not_a_503() {
        let (handle, mut ops) = fake_owner();
        let (registry, _kept) = model_registry(handle, Some(PathBuf::from("m.json")), false);
        let Some((ticket, answer)) = registry.expect_reset("m") else {
            panic!("a held model has a ticket");
        };
        registry.add_request("m", &summary(7, None, 3), 1, None);
        registry.add_request("m", &summary(8, None, 4), 2, None);
        AccountingHook::totals_reset(&registry, "m", ticket);

        let owner = tokio::spawn(async move {
            for number in 1u64..=2 {
                match next_op(&mut ops).await {
                    TotalsOp::Account(got, _adds, reply) => {
                        assert_eq!(got, number, "the core's number reaches the books");
                        tokio::time::sleep(Duration::from_secs(25)).await;
                        let _ = reply.send(());
                    }
                    TotalsOp::Reset(_, _reply) => panic!("the reset arrived before the two accounts the owner holds"),
                    TotalsOp::SetPrices(_, _reply) => panic!("a SetPrices arrived"),
                    TotalsOp::Snapshot(reply) => {
                        let _ = reply.send(Value::Null);
                    }
                }
            }
            match next_op(&mut ops).await {
                TotalsOp::Reset(_deadline, reply) => {
                    let _ = reply.send(Ok(reset_ok()));
                }
                TotalsOp::Account(_, _, _reply) => panic!("the account arrived after the reset"),
                TotalsOp::SetPrices(_, _reply) => panic!("a SetPrices arrived after the accounts and the reset"),
                TotalsOp::Snapshot(reply) => {
                    let _ = reply.send(Value::Null);
                }
            }
        });

        let began = Instant::now();
        answer_is_the_owners_ok(answer, owner, began, Duration::from_secs(50)).await;
    }

    /// b. A slow reset is AWAITED: the owner answers Ok at 40 s (virtual) and
    /// the forwarder waits for it - the route hears the owner's Ok, never the
    /// failure of a 30 s give-up.
    #[tokio::test(start_paused = true)]
    async fn b_a_slow_reset_is_awaited_past_the_thirty_second_give_up() {
        let (handle, mut ops) = fake_owner();
        let (registry, _kept) = model_registry(handle, Some(PathBuf::from("m.json")), false);
        let Some((ticket, answer)) = registry.expect_reset("m") else {
            panic!("a held model has a ticket");
        };
        AccountingHook::totals_reset(&registry, "m", ticket);

        let owner = tokio::spawn(async move {
            match next_op(&mut ops).await {
                TotalsOp::Reset(_deadline, reply) => {
                    tokio::time::sleep(Duration::from_secs(40)).await;
                    let _ = reply.send(Ok(reset_ok()));
                }
                TotalsOp::Account(_, _, _reply) => panic!("an account arrived"),
                TotalsOp::SetPrices(_, _reply) => panic!("a SetPrices arrived"),
                TotalsOp::Snapshot(reply) => {
                    let _ = reply.send(Value::Null);
                }
            }
        });

        let began = Instant::now();
        answer_is_the_owners_ok(answer, owner, began, Duration::from_secs(40)).await;
    }

    /// c. A dead forwarder: nothing takes the reset, so the route is answered
    /// 503 at the OUTER cap - NOT at `outer_cap() - 1 s`, and yes by
    /// `outer_cap() + 1 s` - and never never. A cap armed at [`RESET_BOUND`]
    /// instead would answer at 30 s, and this test's first check catches it.
    #[tokio::test(start_paused = true)]
    async fn c_a_dead_forwarder_is_answered_503_at_the_outer_cap() {
        let (handle, _ops) = fake_owner();
        let (registry, kept) = model_registry(handle, Some(PathBuf::from("m.json")), true);
        let Some((ticket, mut answer)) = registry.expect_reset("m") else {
            panic!("a held model has a ticket");
        };
        AccountingHook::totals_reset(&registry, "m", ticket);
        let Some(_kept) = kept else {
            panic!("a dead forwarder keeps its receiver");
        };

        let Some(before) = outer_cap().checked_sub(Duration::from_secs(1)) else {
            panic!("outer_cap is shorter than a second");
        };
        tokio::time::sleep(before).await;
        match answer.try_recv() {
            Err(TryRecvError::Empty) => {}
            Err(TryRecvError::Closed) => panic!("the keeper dropped the route's sender"),
            Ok(answer) => panic!("the route was answered before outer_cap(): {answer:?}"),
        }
        tokio::time::sleep(Duration::from_secs(2)).await;
        match answer.try_recv() {
            Err(TryRecvError::Empty) => panic!("the route is not answered 503 by outer_cap() + 1 s"),
            Err(TryRecvError::Closed) => panic!("the keeper dropped the route's sender"),
            Ok(Err((status, _body))) => assert_eq!(status, 503, "a never-answered reset is the 503"),
            Ok(Ok(body)) => panic!("the route heard a success from a dead forwarder: {body}"),
        }
    }

    /// d. One answer per ticket: the outer-cap timer armed at `Hold` fires
    /// AFTER the reset's `Take` re-armed the ticket (150 s in, so the take's
    /// extension reaches 300 s); the stale epoch-1 expiry at 155 s is ignored,
    /// and the owner's answer at 156 s is the only one the route hears.
    #[tokio::test(start_paused = true)]
    async fn d_an_old_epochs_expiry_after_started_is_ignored() {
        let (handle, mut ops) = fake_owner();
        let (registry, _kept) = model_registry(handle, Some(PathBuf::from("m.json")), false);
        let Some((ticket, answer)) = registry.expect_reset("m") else {
            panic!("a held model has a ticket");
        };

        tokio::time::sleep(Duration::from_secs(150)).await;
        AccountingHook::totals_reset(&registry, "m", ticket);

        let owner = tokio::spawn(async move {
            match next_op(&mut ops).await {
                TotalsOp::Reset(_deadline, reply) => {
                    // The stale outer-cap timer fires at 155 s, inside this
                    // sleep, and must be ignored.
                    tokio::time::sleep(Duration::from_secs(6)).await;
                    let _ = reply.send(Ok(reset_ok()));
                }
                TotalsOp::Account(_, _, _reply) => panic!("an account arrived"),
                TotalsOp::SetPrices(_, _reply) => panic!("a SetPrices arrived"),
                TotalsOp::Snapshot(reply) => {
                    let _ = reply.send(Value::Null);
                }
            }
        });

        let body = route_ok(answer, owner).await;
        assert_eq!(body, reset_ok(), "the stale expiry did not preempt the owner's answer");
    }

    /// e. The owner refuses a reset past its deadline, and the file and the
    /// core agree: over a REAL owner with a totals file holding requests 3, a
    /// reset whose deadline is past is answered as a failure WITHOUT touching
    /// the file (still requests 3, no `.prev.json`), and a following account
    /// with number 4 leaves the file at requests 4 with the totals added -
    /// consistent with the core keeping its count (the router's
    /// `a_failed_reset_keeps_the_count` pins the core's side).
    ///
    /// The brief's fallback, recorded: virtual time cannot cross the owner's
    /// blocking-pool work (the account's save), so this test runs on the real
    /// clock and builds the reset with an EXPLICIT past deadline instead of
    /// holding the owner past `TOTALS_RESET_DEADLINE`.
    #[tokio::test]
    async fn e_the_owner_refuses_a_reset_past_its_deadline_and_the_file_agrees() {
        // The scratch dir hangs off the crate's own target - the workspace's
        // `target/`, inside this worktree - with a name unique to THIS run
        // (process id and a counter), and is removed at the end (TM10b-2a L7).
        static SCRATCH: AtomicU64 = AtomicU64::new(0);
        let slot = SCRATCH.fetch_add(1, Ordering::SeqCst);
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target").join(format!(
            "fserver_e_{}_{}",
            std::process::id(),
            slot
        ));
        if let Err(e) = fs::create_dir_all(&dir) {
            panic!("the scratch dir is made: {e}");
        }
        let path = dir.join("totals.json");
        let prev = dir.join("totals.prev.json");
        let _ = fs::remove_file(&path);
        let _ = fs::remove_file(&prev);
        if let Err(e) = fs::write(&path, b"{\"requests\": 3}") {
            panic!("the totals file is written: {e}");
        }

        let handle = TotalsOwner::spawn(TotalsState::load(
            Some(path.clone()),
            1_765_411_200,
            &CliPrices::default(),
        ));

        // The deadline is past before the owner is even asked: the refusal.
        let past = Instant::now() - Duration::from_secs(1);
        let Ok(refused) = handle.reset_awaited(past).await else {
            panic!("a live owner answers");
        };
        match refused {
            Err((503, body)) => {
                let message = body
                    .get("error")
                    .and_then(|error| error.get("message"))
                    .and_then(Value::as_str);
                assert_eq!(
                    message,
                    Some("the totals reset ran past its deadline"),
                    "the refusal's shape"
                );
            }
            other => panic!("a reset past its deadline is refused as a failure, got {other:?}"),
        }

        // The refused reset did NOT touch the file.
        let Ok(text) = fs::read_to_string(&path) else {
            panic!("the totals file is still there");
        };
        let Ok(loaded) = serde_json::from_str::<Value>(&text) else {
            panic!("the file is JSON");
        };
        assert_eq!(
            loaded.get("requests"),
            Some(&Value::from(3)),
            "the refused reset left the file alone"
        );
        assert!(!prev.exists(), "the refused reset did not move the file");

        // The core keeps its count: the next account is number 4, and the
        // books take it.
        let adds = RequestAdds {
            prompt: Value::from(10),
            reused: Value::from(0),
            written: Value::from(5),
            prompt_ms: Value::from(0.0),
            decode_ms: Value::from(0.0),
        };
        if let Err(e) = handle.account(4, adds).await {
            panic!("a live owner answers the account: {e:?}");
        }
        let Ok(text) = fs::read_to_string(&path) else {
            panic!("the totals file is saved");
        };
        let Ok(saved) = serde_json::from_str::<Value>(&text) else {
            panic!("the file is JSON");
        };
        assert_eq!(
            saved.get("requests"),
            Some(&Value::from(4)),
            "the file ends at the core's count"
        );
        assert_eq!(saved.get("prompt"), Some(&Value::from(10)), "the totals were added");
        assert_eq!(saved.get("written"), Some(&Value::from(5)), "the totals were added");
        assert!(!prev.exists(), "the account did not move the file");
        if let Err(e) = fs::remove_dir_all(&dir) {
            panic!("the scratch dir is removed: {e}");
        }
    }

    /// f. A core-queued reset whose outer cap fires first (TM10b-2a M1): the
    /// hook arrives at t0 + `outer_cap()` + 10 s, long after the cap's 503
    /// went out. The keeper - the ONE place that decides whether a reset may
    /// still run - answers the forwarder's `Take` FALSE (the ticket was
    /// answered), so the forwarder never touches the owner: the route's 503
    /// stands, the file is untouched and the core keeps its count, consistent
    /// with it. Observed on the owner's op stream: no op ever arrives.
    #[tokio::test(start_paused = true)]
    async fn f_a_core_queued_reset_past_its_cap_never_reaches_the_owner() {
        let (handle, mut ops) = fake_owner();
        let (registry, _kept) = model_registry(handle, Some(PathBuf::from("m.json")), false);
        let Some((ticket, mut answer)) = registry.expect_reset("m") else {
            panic!("a held model has a ticket");
        };

        // The core queues the reset: its effect reaches the hook only after
        // the outer cap has already answered the route.
        tokio::time::sleep(outer_cap() + Duration::from_secs(10)).await;
        AccountingHook::totals_reset(&registry, "m", ticket);
        // Let the forwarder's Take round-trip run.
        tokio::time::sleep(Duration::from_secs(10)).await;

        match answer.try_recv() {
            Err(TryRecvError::Empty) => panic!("the route is not answered 503 at the cap"),
            Err(TryRecvError::Closed) => panic!("the keeper dropped the route's sender"),
            Ok(Err((status, _body))) => assert_eq!(status, 503, "the cap's answer is the 503"),
            Ok(Ok(body)) => panic!("the route heard a success: {body}"),
        }
        match ops.try_recv() {
            Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {}
            Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => panic!("the owner's channel closed"),
            Ok(_op) => panic!("the owner received an op for a reset whose 503 went out"),
        }
    }

    /// g. Took late, answered with the truth (TM10b-2a M1): the core queues
    /// the reset, its hook arrives at t0 + 130 s - past the outer cap (155 s)
    /// an UN-extended ticket would arm - and the Take extends the bound to
    /// the owner's deadline plus [`RESET_BOUND`] (245 s + 35 s = 280 s), so
    /// the owner's Ok at take + 60 s (190 s) is the route's answer, not a
    /// 503. Without the extension the cap fires at 155 s and the route hears
    /// the 503 while the owner is about to apply.
    #[tokio::test(start_paused = true)]
    async fn g_a_taken_late_reset_is_answered_with_the_owners_ok() {
        let (handle, mut ops) = fake_owner();
        let (registry, _kept) = model_registry(handle, Some(PathBuf::from("m.json")), false);
        let Some((ticket, answer)) = registry.expect_reset("m") else {
            panic!("a held model has a ticket");
        };

        // The core queues the reset: the hook's stamp is 130 s after the
        // Hold, so the owner's deadline is 130 s + 115 s and the Take's
        // extension reaches 280 s - past the un-extended cap's 155 s.
        tokio::time::sleep(Duration::from_secs(130)).await;
        let took = Instant::now();
        AccountingHook::totals_reset(&registry, "m", ticket);

        let owner = tokio::spawn(async move {
            match next_op(&mut ops).await {
                TotalsOp::Reset(_deadline, reply) => {
                    tokio::time::sleep(Duration::from_secs(60)).await;
                    let _ = reply.send(Ok(reset_ok()));
                }
                TotalsOp::Account(_, _, _reply) => panic!("an account arrived"),
                TotalsOp::SetPrices(_, _reply) => panic!("a SetPrices arrived"),
                TotalsOp::Snapshot(reply) => {
                    let _ = reply.send(Value::Null);
                }
            }
        });

        let timed = tokio::time::timeout(Duration::from_secs(300), answer).await;
        let Ok(inner) = timed else {
            panic!("the route is not answered within the bound");
        };
        owner.abort();
        let Ok(inner) = inner else {
            panic!("the keeper dropped the route's sender");
        };
        match inner {
            Ok(body) => assert_eq!(body, reset_ok(), "the route hears the owner's Ok, not a 503"),
            Err((status, body)) => panic!("the route heard a failure instead of the owner's Ok: {status}: {body}"),
        }
        assert!(
            Instant::now() - took >= Duration::from_secs(60),
            "the route heard an answer before the owner gave it at 60 s after the take"
        );
    }

    // ------------------------------------------------------------------
    // TM10b-2a round 4 (review MEDIUM 2): the branches of the Take decision,
    // the dead owner and the hook's no-forwarder path, each over a REAL router
    // (`Setup::spawn`) with the registry as its accounting hook, so the core's
    // own state shows whether the outcome was reported.
    //
    // Python: adapted - Python's `/api/totals-reset` holds `status_lock` across
    // the file reset and has no timeout (`basalt @ 0db0a4faa serve/handler.py`
    // 737-742), so it has no counterpart of a reset that is refused, dead or
    // unowned; each test pins the Rust-side agreement: the core's reset ends
    // (the count kept) exactly when the file was not touched.
    // ------------------------------------------------------------------

    /// A real router over one resident model named `name`, its restart seed
    /// `seed`, the registry its accounting hook and attached.
    fn router_with(registry: &TotalsRegistry, name: &str, seed: u64) -> (RouterHandle, ModelId) {
        let mut setup = flowtilla_router::api::Setup::new(flowtilla_router::api::Config::default());
        let (model, _replica, _generation) = setup.resident(name, 0, 4242);
        setup.seed_requests(model, seed);
        let handle = setup.spawn(
            std::collections::BTreeMap::new(),
            None,
            flowtilla_router::api::Hooks {
                accounting: Arc::new(registry.clone()),
                ..flowtilla_router::api::Hooks::logging()
            },
        );
        registry.attach_router(handle.clone());
        (handle, model)
    }

    /// Stop the router and check what its core ended with: no reset pending
    /// (the outcome was reported) and the model's count kept at `seed`.
    async fn assert_reset_ended_count_kept(handle: RouterHandle, model: ModelId, seed: u64, what: &str) {
        tokio::time::sleep(Duration::from_secs(1)).await;
        let core = match handle.stop().await {
            Ok(core) => core,
            Err(err) => panic!("{what}: the actor stops and hands the core back: {err}"),
        };
        assert!(
            core.totals_resets.is_empty(),
            "{what}: the core's reset ended - the outcome was reported, no wait for the sweep"
        );
        assert_eq!(
            core.models.get(&model).map(|entry| entry.requests_done),
            Some(seed),
            "{what}: the failed outcome kept the count"
        );
    }

    /// A ticket the keeper has handed to a forwarder is never handed out again
    /// (`Waiting::taken`): the second `Take` for it is refused.
    #[tokio::test(start_paused = true)]
    async fn k_a_ticket_is_taken_at_most_once() {
        let (owner, _ops) = fake_owner();
        let (registry, _held) = model_registry(owner, Some(PathBuf::from("totals.json")), true);
        let Some((ticket, _answer)) = registry.expect_reset("m") else {
            panic!("the registry holds m");
        };
        let Some(tickets) = registry.inner.tickets.clone() else {
            panic!("the registry has a ticket keeper");
        };
        let mut takes = Vec::new();
        for _ in 0..2 {
            let (reply, permit) = oneshot::channel();
            if tickets
                .send(Ticket::Take {
                    ticket,
                    owner_deadline: Instant::now() + Duration::from_secs(60),
                    reply,
                })
                .is_err()
            {
                panic!("the keeper takes the message");
            }
            takes.push(permit.await);
        }
        assert_eq!(takes[0], Ok(true), "the first take of a waiting ticket is allowed");
        assert_eq!(takes[1], Ok(false), "a ticket already taken is refused a second take");
    }

    /// A refused take is REPORTED to the router: the route's 503 went out at
    /// the outer cap, the core's reset then starts (this test starts it on an
    /// idle core, so nothing queues; the same refusal stands for a reset the
    /// core queued behind another and starts late), the forwarder is refused by
    /// the keeper, never touches the owner, and tells the core the reset failed
    /// - so the core does not hold the model's numbering until its 120 s sweep.
    #[tokio::test(start_paused = true)]
    async fn h_a_refused_take_is_reported_to_the_router() {
        let (owner, mut ops) = fake_owner();
        let (registry, _held) = model_registry(owner, Some(PathBuf::from("totals.json")), false);
        let (handle, model) = router_with(&registry, "m", 5);
        let Some((ticket, answer)) = registry.expect_reset("m") else {
            panic!("the registry holds m");
        };
        tokio::time::sleep(outer_cap() + Duration::from_secs(1)).await;
        match answer.await {
            Ok(Err((503, _))) => {}
            other => panic!("the route heard its 503 at the outer cap, got {other:?}"),
        }
        if let Err(err) = handle.totals_reset(model, ticket) {
            panic!("the core takes the reset: {err}");
        }
        tokio::time::sleep(Duration::from_secs(1)).await;
        assert!(
            ops.try_recv().is_err(),
            "the owner is never asked for a reset whose 503 went out"
        );
        assert_reset_ended_count_kept(handle, model, 5, "a refused take").await;
    }

    /// A dead owner: its channel is gone, `reset_awaited` answers `OwnerGone`,
    /// the route is answered 503 "not answered" and the outcome reported to the
    /// router as a failure.
    #[tokio::test(start_paused = true)]
    async fn i_a_dead_owner_is_answered_503_and_reported_failed() {
        let (owner, ops) = fake_owner();
        drop(ops);
        let (registry, _held) = model_registry(owner, Some(PathBuf::from("totals.json")), false);
        let (handle, model) = router_with(&registry, "m", 5);
        let Some((ticket, answer)) = registry.expect_reset("m") else {
            panic!("the registry holds m");
        };
        if let Err(err) = handle.totals_reset(model, ticket) {
            panic!("the core takes the reset: {err}");
        }
        match tokio::time::timeout(Duration::from_secs(10), answer).await {
            Ok(Ok(Err((503, _)))) => {}
            other => panic!("the route heard 503 from the dead owner, got {other:?}"),
        }
        assert_reset_ended_count_kept(handle, model, 5, "a dead owner").await;
    }

    /// A model the core holds but the registry has no forwarder for (refused
    /// or unknown): the hook answers the route 400 (handler.py 733-735) and
    /// reports the failure to the router, so the core does not wait.
    #[tokio::test(start_paused = true)]
    async fn j_a_core_model_without_a_forwarder_is_reported_failed() {
        let (owner, _ops) = fake_owner();
        let (registry, _held) = model_registry(owner, None, false);
        let (handle, model) = router_with(&registry, "ghost", 5);
        if let Err(err) = handle.totals_reset(model, 1) {
            panic!("the core takes the reset: {err}");
        }
        assert_reset_ended_count_kept(handle, model, 5, "a model with no forwarder").await;
    }

    /// The hook calls that pile up behind a held owner.
    const HELD_CALLS: u64 = 1_000;

    /// The hook never blocks and never drops a call, with the owner HELD.
    ///
    /// Python: adapted - Python accounts inline under `status_lock`
    /// (`basalt @ 0db0a4faa serve/service.py` 2284-2309) and nothing there can
    /// be dropped; the Rust hook is a send to the model's forwarder, whose
    /// `account` awaits the owner. The fake owner's channel holds eight ops, so
    /// with the owner reading nothing the forwarder stops after eight and every
    /// further call can only queue on the hook's unbounded channel.
    ///
    /// The properties, each its own assertion: (1) the loop of `HELD_CALLS`
    /// hook calls returns promptly - none waits for the owner - and (2) once the
    /// owner reads again it receives EXACTLY one account per call, numbered
    /// `1..=HELD_CALLS` in order, and nothing more.
    #[tokio::test]
    async fn l_a_held_owner_never_blocks_the_hook_and_nothing_is_dropped() {
        let (owner, mut ops) = fake_owner();
        let (registry, _held) = model_registry(owner, Some(PathBuf::from("totals.json")), false);
        let started = Instant::now();
        for number in 1..=HELD_CALLS {
            AccountingHook::accounted(&registry, "m", number, None, &summary(640, Some(0), 320));
        }
        let elapsed = started.elapsed();
        assert!(
            elapsed < Duration::from_secs(5),
            "{HELD_CALLS} hook calls took {elapsed:?} with the owner held"
        );
        for expected in 1..=HELD_CALLS {
            let TotalsOp::Account(number, _adds, reply) = next_op(&mut ops).await else {
                panic!("the owner's next op is an account");
            };
            assert_eq!(number, expected, "the accounts reach the owner one per call, in order");
            let _ = reply.send(());
        }
        // Everything was read; nothing further was queued.
        tokio::task::yield_now().await;
        assert!(ops.try_recv().is_err(), "no account beyond the {HELD_CALLS} calls");
    }

    /// The engine block of the `model-a` test model for `view`, with the
    /// summed `not_understood` pair the caller counted.
    fn engine_block_of(
        view: Option<&EngineView>,
        not_understood: Option<NotUnderstood>,
        conversation_saves: Option<SaveTotals>,
    ) -> Value {
        ModelState {
            name: "model-a",
            status: None,
            replicas: &[],
            in_flight: 0,
            live: Vec::new(),
            records: Vec::new(),
            live_facts: None,
            facts: None,
            queue_depth: None,
            engine_view: view,
            not_understood,
            conversation_saves,
            accounting: Accounting::zero(0),
            best: None,
            now_ns: 0,
            telemetry: Value::Null,
            prom: empty_prom(),
        }
        .engine_json()
    }

    /// EU2 step B: the model's engine block carries the backend's engine-reply figures, and a model
    /// whose engine answers no view - every adapter but Basalt today - keeps its block exactly as
    /// it was.
    #[test]
    fn not_understood_the_engine_block_carries_the_backend_figures() {
        use flowtilla_engine::backend::NotUnderstood;
        use serde_json::json;
        let view = EngineView {
            not_understood: NotUnderstood {
                malformed: 2,
                unknown_word: 1,
            },
            ..EngineView::default()
        };
        let engine = engine_block_of(Some(&view), Some(view.not_understood), None);
        assert_eq!(
            engine["not_understood"],
            json!({"malformed": 2, "unknown_word": 1}),
            "the pair reaches the engine block as the backend counted it"
        );
        let Some(words) = engine.as_object() else {
            panic!("the engine block is an object, it is {engine}");
        };
        let keys: Vec<&str> = words.keys().map(String::as_str).collect();
        assert_eq!(
            keys,
            vec!["info", "prefill_tok_s_mean", "conversation", "not_understood"],
            "the new key goes last and the old ones keep their place"
        );
        assert!(
            engine_block_of(None, None, None).get("not_understood").is_none(),
            "a model whose engine answers no view keeps its block as it was"
        );
    }

    /// EU2 PR2: the engine block carries the primary engine's wire profile,
    /// and `allow_unverified_engine` only when the model set it.
    #[test]
    fn the_engine_block_carries_the_summed_conversation_saves() {
        use serde_json::json;
        let totals = SaveTotals {
            saved: 2,
            failed: 1,
            tokens: 5000,
            seconds: 1.5,
        };
        let engine = engine_block_of(None, None, Some(totals));
        assert_eq!(
            engine["conversation_saves"],
            json!({"saved": 2, "failed": 1, "tokens": 5000, "seconds": 1.5})
        );
        let engine = engine_block_of(None, None, None);
        assert!(engine.get("conversation_saves").is_none());
    }

    #[test]
    fn wire_profile_the_engine_block_carries_the_profile() {
        use flowtilla_engine::basalt::wire_profile::{ProtocolId, WireProfile};
        use serde_json::json;
        let view = EngineView {
            wire_profile: Some(WireProfile {
                protocol: ProtocolId::V010,
                version: Some((0, 10, 0)),
                pmatch_turn: true,
                media_cache: false,
                fallback: false,
                unverified: false,
            }),
            ..EngineView::default()
        };
        let engine = engine_block_of(Some(&view), None, None);
        assert_eq!(
            engine["wire_profile"],
            json!({
                "protocol": "v010",
                "version": "0.10.0",
                "pmatch_turn": true,
                "media_cache": false,
                "fallback": false,
                "unverified": false,
            })
        );
        assert!(
            engine.get("allow_unverified_engine").is_none(),
            "unset, the key is absent: {engine}"
        );
        let overridden = EngineView {
            allow_unverified_engine: true,
            ..view.clone()
        };
        assert_eq!(
            engine_block_of(Some(&overridden), None, None)["allow_unverified_engine"],
            json!(true)
        );
        assert!(engine_block_of(None, None, None).get("wire_profile").is_none());
    }

    /// EU2 fix 1 item 3: every replica of a pool model has its own backend
    /// and counter cell, so the engine block sums `malformed` and
    /// `unknown_word` over all of them - two replicas (1, 0) and (2, 3)
    /// show malformed 3 and `unknown_word` 3, not the primary's (1, 0).
    #[test]
    fn not_understood_sums_over_all_replicas() {
        use flowtilla_engine::backend::NotUnderstood;
        use serde_json::json;

        let view = |malformed, unknown_word| EngineView {
            not_understood: NotUnderstood {
                malformed,
                unknown_word,
            },
            ..EngineView::default()
        };
        let pair = |malformed, unknown_word| NotUnderstood {
            malformed,
            unknown_word,
        };
        assert_eq!(
            sum_not_understood(&[Some(view(1, 0)), Some(view(2, 3))]),
            Some(pair(3, 3)),
            "both replicas contribute"
        );
        assert_eq!(
            sum_not_understood(&[Some(view(2, 1))]),
            Some(pair(2, 1)),
            "one replica sums to itself"
        );
        assert_eq!(
            sum_not_understood(&[None, Some(view(2, 3))]),
            Some(pair(2, 3)),
            "a replica whose view read failed contributes nothing"
        );
        assert_eq!(sum_not_understood(&[]), None, "no replicas, no pair");
        assert_eq!(sum_not_understood(&[None, None]), None, "no view answered, no pair");

        // ...and the summed pair is what the engine block carries.
        let Some(summed) = sum_not_understood(&[Some(view(1, 0)), Some(view(2, 3))]) else {
            panic!("two views sum");
        };
        let engine = ModelState {
            name: "model-a",
            status: None,
            replicas: &[],
            in_flight: 0,
            live: Vec::new(),
            records: Vec::new(),
            live_facts: None,
            facts: None,
            queue_depth: None,
            engine_view: None,
            not_understood: Some(summed),
            conversation_saves: None,
            accounting: Accounting::zero(0),
            best: None,
            now_ns: 0,
            telemetry: Value::Null,
            prom: empty_prom(),
        }
        .engine_json();
        assert_eq!(engine["not_understood"], json!({"malformed": 3, "unknown_word": 3}));
    }

    use std::collections::BTreeMap;
    use std::future::Future;
    use std::sync::Arc;

    use flowtilla_engine::backend::{
        Backend, Exit, Generation, LaunchSpec, ParkCheck, ParkOutcome, Ready, SpawnReport,
    };
    use flowtilla_engine::capabilities::Capabilities;
    use flowtilla_engine::fake::FakeBackend;
    use flowtilla_engine::outcome::EngineResult;
    use flowtilla_router::api::{Config, Hooks, ReplicaBackend, Setup};

    /// A replica whose engine view carries one fixed counter pair; the
    /// lifecycle rides the fake backend.
    struct CounterBackend {
        inner: Arc<FakeBackend>,
        counters: NotUnderstood,
    }

    impl CounterBackend {
        fn new(malformed: u64, unknown_word: u64) -> Self {
            Self {
                inner: Arc::new(FakeBackend::builder("model-a").build()),
                counters: NotUnderstood {
                    malformed,
                    unknown_word,
                },
            }
        }
    }

    // Only the required `Backend` methods are forwarded; `generate` and
    // `vram` keep the trait defaults, which this test never exercises. The
    // methods are listed sync-first, then the one custom `engine_view`,
    // then the lifecycle in reverse trait order.
    impl Backend for CounterBackend {
        fn capabilities(&self) -> Capabilities {
            self.inner.capabilities()
        }
        fn weights_bytes(&self) -> Option<u64> {
            self.inner.weights_bytes()
        }
        fn death_note(&self) -> Option<String> {
            self.inner.death_note()
        }
        fn launch_fingerprint(&self) -> String {
            self.inner.launch_fingerprint()
        }
        fn engine_view(&self) -> impl Future<Output = EngineResult<EngineView>> + Send {
            let counters = self.counters;
            async move {
                Ok(EngineView {
                    not_understood: counters,
                    ..EngineView::default()
                })
            }
        }
        fn exited(&self) -> impl Future<Output = Exit> + Send {
            self.inner.exited()
        }
        fn wake_from_sleep(&self) -> impl Future<Output = EngineResult<()>> + Send {
            self.inner.wake_from_sleep()
        }
        fn sleep(&self, fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
            self.inner.sleep(fits)
        }
        fn evict(&self) -> impl Future<Output = EngineResult<()>> + Send {
            self.inner.evict()
        }
        fn wake(&self, free_mib: &[(u32, u64)]) -> impl Future<Output = EngineResult<()>> + Send {
            self.inner.wake(free_mib)
        }
        fn park(&self, fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
            self.inner.park(fits)
        }
        fn unload(&self) -> impl Future<Output = EngineResult<()>> + Send {
            self.inner.unload()
        }
        fn start(
            &self,
            spec: &LaunchSpec,
            generation: Generation,
            on_spawn: SpawnReport,
        ) -> impl Future<Output = EngineResult<Ready>> + Send {
            self.inner.start(spec, generation, on_spawn)
        }
    }

    /// EU2 fix 1 item 3, through the read itself: `engine_read` over a pool
    /// of two replicas (1, 0) and (2, 3) returns the primary's view and the
    /// summed pair (3, 3) - reading only the primary would show (1, 0).
    #[tokio::test]
    async fn engine_read_sums_not_understood_over_all_replicas() {
        let mut setup = Setup::new(Config::default());
        let (_model, replicas) = setup.pool("model-a", 2, 1000);
        let ids: Vec<ReplicaId> = replicas.iter().map(|(replica, _)| *replica).collect();
        let mut backends: BTreeMap<ReplicaId, Arc<dyn ReplicaBackend>> = BTreeMap::new();
        backends.insert(ids[0], Arc::new(CounterBackend::new(1, 0)));
        backends.insert(ids[1], Arc::new(CounterBackend::new(2, 3)));
        let handle = setup.spawn(backends, None, Hooks::logging());
        let (_queue, primary, summed) = engine_read(&handle, &ids).await;
        assert_eq!(
            primary.map(|view| view.not_understood),
            Some(NotUnderstood {
                malformed: 1,
                unknown_word: 0
            }),
            "the other engine-block fields still come from the primary view"
        );
        assert_eq!(
            summed,
            Some(NotUnderstood {
                malformed: 3,
                unknown_word: 3
            }),
            "both replicas' counters are summed"
        );
        let _ = handle.stop().await;
    }
}
