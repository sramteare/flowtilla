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
//! STUBS in the `TM10b-2a` hooks commit: every signature here is final; the
//! bodies answer empty values until the `TM10b-2a` run fills them.

use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use flowtilla_models::pyfmt;
use flowtilla_router::api::{row, AccountingHook, Generation, ModelId, RequestSummary, RouterHandle, StartupView};
use serde_json::{Map, Value};
use tokio::sync::{mpsc, oneshot, watch};

use crate::facts::EngineFacts;
use crate::telemetry::hw::Extra;
use crate::telemetry::totals::{
    totals_path_for_model, totals_path_of, totals_reset_file, CliPrices, RequestAdds, TotalsHandle, TotalsOwner,
    TotalsState, OWNER_BOUND,
};
use crate::telemetry::TelemetryHandle;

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

/// One read of the live state: owned, typed, taken at one moment.
///
/// STUB: holds nothing until the `TM10b-2a` run.
#[derive(Debug, Default)]
pub struct LiveSnapshot {
    _private: (),
}

/// Read the live state once. Every engine read is bounded; a read that runs
/// out answers that figure's empty value, never a hang.
///
/// STUB: answers an empty snapshot.
pub async fn live_snapshot(handles: &LiveHandles<'_>) -> LiveSnapshot {
    // The stub's one await keeps the final `async` signature (the body reads
    // the router's views and engines with awaits).
    std::future::ready(()).await;
    let _ = handles;
    LiveSnapshot::default()
}

/// The snapshot as the corpus `input` (`{now, services, router}`), with the
/// non-finite floats JSON cannot hold as `(RFC 6901 pointer, value)` pairs and
/// `null` at those places: what `MetricsInput::from_json` takes. Pure.
///
/// STUB: answers an empty object and no floats.
#[must_use]
pub fn metrics_input_json(snapshot: &LiveSnapshot) -> (Value, Vec<(String, f64)>) {
    let _ = snapshot;
    (Value::Object(serde_json::Map::new()), Vec::new())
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
    /// The model's books were reset: `ticket` names the route that waits.
    Reset { ticket: u64 },
    /// A read of the best: `current` is the engine generation now, and the
    /// answer comes on `reply`.
    Best {
        current: Option<Generation>,
        reply: oneshot::Sender<Map<String, Value>>,
    },
}

/// One message to the registry's ticket keeper: a route's ticket is taken, or a
/// ticket is answered. The keeper is the only owner of the waiting senders, so
/// the registry holds no lock (plan §7: the state is owned by one task).
enum Ticket {
    /// A route waits on `ticket`; its sender is kept until an answer comes.
    Hold { ticket: u64, sender: AnswerSender },
    /// `ticket` is answered - by the model's forwarder, by its bound, or by the
    /// hook for a model with no forwarder.
    Answer {
        ticket: u64,
        answer: Result<Value, (u16, Value)>,
    },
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
    reset_bound: Duration,
    router: watch::Sender<Option<RouterHandle>>,
}

impl Default for RegistryInner {
    fn default() -> Self {
        Self {
            models: Arc::new(HashMap::new()),
            tickets: None,
            ticket: AtomicU64::new(0),
            reset_bound: RESET_BOUND,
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
        tokio::spawn(keep_tickets(held));
        let mut models: HashMap<String, ModelEntry> = HashMap::new();
        let mut refusals: Vec<(usize, String)> = Vec::new();
        let mut notes: Vec<String> = Vec::new();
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
            let handle = TotalsOwner::spawn(TotalsState::load(file.clone(), setup.now, &setup.prices));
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
                reset_bound: RESET_BOUND,
                router,
            }),
        };
        TotalsStart {
            registry,
            refusals,
            notes,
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
    /// that is answered when the effect arrives, or - when no effect arrives
    /// within [`RESET_BOUND`] - `(503, the totals reset was not answered)`.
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
        let bound = self.inner.reset_bound;
        let later = tickets.clone();
        tokio::spawn(async move {
            tokio::time::sleep(bound).await;
            let _ = later.send(Ticket::Answer {
                ticket,
                answer: Err(not_answered()),
            });
        });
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

/// The ticket keeper: the only owner of the waiting reset senders, one message
/// per operation, so no route's ticket is answered twice and no lock stands
/// between two resets (plan §7).
async fn keep_tickets(mut rx: mpsc::UnboundedReceiver<Ticket>) {
    let mut waiting: HashMap<u64, AnswerSender> = HashMap::new();
    while let Some(message) = rx.recv().await {
        match message {
            Ticket::Hold { ticket, sender } => {
                waiting.insert(ticket, sender);
            }
            Ticket::Answer { ticket, answer } => {
                if let Some(sender) = waiting.remove(&ticket) {
                    if sender.send(answer).is_err() {
                        tracing::debug!("the route that asked for the totals reset of ticket {ticket} went away");
                    }
                }
            }
        }
    }
}

/// One model's forwarder: the only task that writes its books, one message at a
/// time, in the order the router core emitted the effects. A totals reset's
/// outcome is reported to the attached router (`RouterHandle::totals_reset_done`)
/// before the route's ticket is answered: the core holds the model's numbering
/// until that report, so a reset answered without one would leave the core
/// waiting for its sweep (TM10b-2a M2).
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
            Forward::Reset { ticket } => {
                let answer = match handle.reset().await {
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
        let sent = self
            .entry(model)
            .is_some_and(|entry| entry.forwarder.send(Forward::Reset { ticket }).is_ok());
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
                tracing::debug!("the ticket keeper is gone: the reset's ticket {ticket} is not answered");
            }
        }
    }
}
