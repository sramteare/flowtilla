//! The JSON `/metrics` assembly: the pure function from an input snapshot to
//! Python's `/metrics` output.
//!
//! [`assemble_metrics`] is `Router.metrics(r, svc, include_slots=...,
//! model_queue=...)` for the service named in the query, over the input
//! snapshot [`MetricsInput::from_json`] parsed; [`render_metrics_prometheus`]
//! is the `/metrics` Prometheus branch of basalt @ 0db0a4faa `serve/handler.py`
//! 514-542: `render_prometheus` over the `(Router.metrics(r, s,
//! model_queue=True), Router.prom_snapshot(r, s))` pairs of the picked
//! services. The route wiring (status.rs, live state -> input) is a later
//! item; this module is the pure part only.
//!
//! Python: basalt @ 0db0a4faa `serve/service.py` 1196-1251
//! (`Service.metrics`), 1253-1263 (`prom_snapshot`), 1265-1270
//! (`_drop_stale_best`), 1272-1286 (`_note_best`), 114-124 (`model_entry`),
//! 2670-2676 (`spill_of`), 79-83 (`REQUESTS_SHOWN`, `BEST_*`); basalt @
//! 0db0a4faa `serve/router.py` 756-762 (`models`), 764-777 (`_row`),
//! 793-817 (`metrics`), 819-842 (`prom_snapshot`); basalt @ 0db0a4faa
//! `serve/engine/console.py` 290-358 (`norm_bus`, `parse_cards`,
//! `parse_peer_slots`, `parse_l3`, `engine_facts`) and 355-397
//! (`hardware_view`); basalt @ 0db0a4faa `serve/startup.py` 38-45 (`Slot`),
//! 105-110 (`Registry.status`), 112-117 (`Registry.placeholder`); the JSON
//! body is `json.dumps(obj, ensure_ascii=False)` (basalt @ 0db0a4faa
//! `serve/handler.py` 434-442, called at 542).

use std::collections::HashMap;
use std::fmt::Write as _;

use flowtilla_api::errors::py_string;
use serde_json::{Map, Value};

use crate::telemetry::combined::{self, py_round1, CombinedModel, RunStateIn, REQUESTS_SHOWN};
use crate::telemetry::{prom, totals};

/// `BEST_MIN_OUT`: output tokens for the best decode rate
/// (basalt @ 0db0a4faa `serve/service.py` 81).
const BEST_MIN_OUT: i64 = 256;
/// `BEST_MIN_READ`: newly read prompt tokens for the best prefill rate
/// (basalt @ 0db0a4faa `serve/service.py` 82).
const BEST_MIN_READ: i64 = 4096;
/// `BEST_MAX_READ_TOK_S`: a prompt read faster than this is no record
/// (basalt @ 0db0a4faa `serve/service.py` 83).
const BEST_MAX_READ_TOK_S: f64 = 200_000.0;
/// The widest `cpu_l3` range the port builds: Python's `range` would fail
/// on the memory past it (an `i64::MAX` end), so a wider range is skipped.
const L3_MAX_ENTRIES: i64 = 1 << 16;

/// The pool lead order: the first state of a replica that wins the lead's
/// place (basalt @ 0db0a4faa `serve/router.py` 806).
const STATES: [&str; 6] = ["generating", "reading", "loading", "idle", "asleep", "unloaded"];

/// One telemetry snapshot: `{now, history, static}` as
/// basalt @ 0db0a4faa `serve/util/telemetry.py` 373-383 answers it.
struct TelemetryIn {
    now: Value,
    history: Value,
    static_: Value,
}

/// The service's accounting block: the started time, the done count, the
/// counts and the four prices.
struct AccountingIn {
    started_at: f64,
    requests_done: i64,
    totals: Value,
    cost_in: Option<Value>,
    cost_out: Option<Value>,
    cost_write: Option<Value>,
    cost_hit: Option<Value>,
}

/// The service's engine block: the context sizes, the generation, the INFO
/// facts and the conversation words.
struct EngineIn {
    max_context: Option<i64>,
    known_ctx: Option<i64>,
    /// `getattr(self.engine, "configured_ctx", 0)` - the configured
    /// `--max-context`, kept across `start()` before the first READY (basalt
    /// @ 0db0a4faa `serve/engine/process.py` 318, read at `serve/service.py`
    /// 120-121); `None` when the input carries none.
    configured_ctx: Option<i64>,
    /// EU3 step B: the engine binary this model was launched with (the
    /// per-model `engine-bin`), Flowtilla's own input word - Python's engine
    /// block has no such key; `None` when the input carries none.
    engine_bin: Option<String>,
    /// EU5 step A fix (H1): the backend kind every configured model
    /// carries (`"basalt"` / `"openai_child"`), written by the live writer
    /// from the model's static facts whether or not its start-up checks
    /// passed; `None` when the input carries none (hand-built corpus
    /// inputs). `rollback_signals` decides Basalt from this word.
    backend: Option<String>,
    /// EU8: `Some(false)` when the model started unchecked; `Some(true)`/
    /// absent render no key.
    flags_checked: Option<bool>,
    gen: i64,
    info: Value,
    prefill_tok_s_mean: Option<f64>,
    conversation: Value,
    conversation_totals: Option<Value>,
    console_prom_totals: Option<Value>,
    /// EU2 step B: the engine-reply figures the input's engine block carries
    /// (`{"malformed": n, "unknown_word": n}`), `None` when it carries none -
    /// which is every input but the one this server's own Basalt models write.
    not_understood: Option<Value>,
    /// P6.11: the conversation saves the input's engine block carries, when it carries them.
    conversation_saves: Option<Value>,
    /// EU2 PR2: the wire profile the input's engine block carries
    /// (`{"protocol": ..., "version": ..., ...}`), `None` when it carries
    /// none - every input but this server's own Basalt models'.
    wire_profile: Option<Value>,
    /// EU2 PR2: the model's `allow-unverified-engine` switch, `Some(true)`
    /// only when the input carries it.
    allow_unverified_engine: Option<bool>,
}

/// One parsed service input (a lead of `services` or a `router.replicas`
/// entry): every attribute `Service.metrics`, `Service.prom_snapshot` and
/// `Service.model_entry` read. The optional fields the stub answers today
/// (`experts_map`, `gaps`, `vision`, `video_on`) are `None`/`false` when
/// the input carries none, and every assembly keeps its behaviour.
struct ServiceIn {
    model: String,
    status: Value,
    live_reqs: Vec<Value>,
    history: Vec<Value>,
    accounting: AccountingIn,
    loading: bool,
    loaded: bool,
    asleep: bool,
    slot_stats: Value,
    slot_rows: Value,
    slot_queue: Value,
    load_progress: Value,
    tok_s: f64,
    engine: EngineIn,
    telemetry: Option<TelemetryIn>,
    prom: Value,
    gpu_index: i64,
    /// `Service._best_gen` - the engine process the best figures came from
    /// (basalt @ 0db0a4faa `serve/service.py` 249): with the input's
    /// `best`, the generation `_drop_stale_best` compares the engine's
    /// against; without it, the generation the history replay starts from.
    best_gen: Option<i64>,
    history_gens: Option<Vec<i64>>,
    /// `console.expert_map()` when the engine has a console
    /// (basalt @ 0db0a4faa `serve/service.py` 1247); `None` when the input
    /// carries no `experts_map`.
    experts_map: Option<Value>,
    /// `console.gaps()` when the engine has a console (basalt @ 0db0a4faa
    /// `serve/service.py` 1248); `None` when the input carries no `gaps`.
    gaps: Option<Value>,
    /// the engine's vision encoder is set (basalt @ 0db0a4faa
    /// `serve/service.py` 122-123: `self.vision is not None`): `None` when
    /// the input's `vision` field is null or absent (`None` in Python), and
    /// `Some(video_on)` - the input's `video_on` bool - when it is set.
    vision: Option<bool>,
    /// `Service.best` - the fastest whole request of this engine, the dict
    /// Python stores as `{"decode": {...}, "prefill": {...}}` (basalt @
    /// 0db0a4faa `serve/service.py` 248); `None` when the input carries no
    /// `best`, and the best is replayed from the history as before.
    best: Option<Value>,
    /// The granted-turn count `Router._row`'s `running` reads
    /// (`serve/router.py` `Router._row`, basalt v0.10.0): the input's
    /// `in_flight` (the live input's per-model count), `0` when absent.
    in_flight: i64,
}

/// One router-queue turn: `{model, at, holds}`.
struct TurnIn {
    model: String,
    at: f64,
    holds: bool,
}

/// One registry slot entry: the `serve.startup.Slot` the stub builds
/// (basalt @ 0db0a4faa `serve/startup.py` 38-45).
struct RegistrySlot {
    name: String,
    state: String,
    error: Option<String>,
    max_context: i64,
    model: Option<String>,
}

/// The parsed router: pools, replicas, queue, swap, registry, errors, cache.
/// The optional fields the stub answers today (`registry_done`, `created`)
/// are `false`/`None` when the input carries none, and every assembly keeps
/// its behaviour.
struct RouterIn {
    pools: Vec<(String, Vec<String>)>,
    replicas: Vec<ServiceIn>,
    queue: Vec<TurnIn>,
    swap: Value,
    registry: Option<Vec<RegistrySlot>>,
    errors: Vec<(String, String)>,
    cache: Option<Vec<(String, i64)>>,
    /// `self.registry.done` - every slot has left `starting` (basalt @
    /// 0db0a4faa `serve/startup.py` 105-110, read at 109: `"state": "ready"
    /// if self.done else "starting"`); the input's `registry_done` bool,
    /// `false` when absent.
    registry_done: bool,
    /// `--max-loaded-models` (`serve/router_status.py::RouterStatus.metrics`
    /// combined branch): the input's `max_loaded` integer, `1` when absent.
    /// Flowtilla has no `--max-loaded-models`; the live input maps
    /// `--co-resident` / `--card-share` on to `2`, both off to `1`.
    max_loaded: i64,
    /// `Router.created` - the router's start time (basalt @ 0db0a4faa
    /// `serve/router.py` 348, passed to the placeholder at 760); the input's
    /// `created` number, `None` when absent.
    created: Option<f64>,
}

/// The parsed corpus `input`: one `now`, the services in router order and
/// the router. [`MetricsInput::from_json`] parses a corpus `input` value;
/// the `floats` pairs carry the NaN/+Inf/-Inf floats JSON cannot hold (the
/// corpus writes them as `null` holes): every pointer must land on a number
/// field the assembly carries through (see [`carryable`]), and the value it
/// carries is what the field holds.
///
/// Optional input fields the stub answers with a constant today; when the
/// input carries none, every assembly keeps its behaviour:
///
/// - per service `experts_map` / `gaps`: `console.expert_map()` /
///   `console.gaps()` when the engine has a console (basalt @ 0db0a4faa
///   `serve/service.py` 1247-1248); null in the output when absent.
/// - per service `vision` (null or a value) and `video_on` (bool): the
///   input modalities grow `image`, and `video` when video is on, while the
///   vision encoder is set (basalt @ 0db0a4faa `serve/service.py` 122-123).
/// - per service `engine.configured_ctx`: the engine's configured
///   `--max-context`, the last fallback of the `n_ctx` chain before the
///   first READY (basalt @ 0db0a4faa `serve/engine/process.py` 318, read at
///   `serve/service.py` 120-121); the engine block's `max_context` reads
///   the two steps only (service.py 1234).
/// - per service `best` (dict) and `best_gen` (number): `Service.best` /
///   `Service._best_gen` - the best is used as it stands after
///   `_drop_stale_best` against the engine's generation (basalt @ 0db0a4faa
///   `serve/service.py` 248-249, 1242-1243, 1265-1270); absent, the best is
///   replayed from the history.
/// - router `registry_done` (bool): `Registry.done` - the startup state is
///   `ready` when the registry is done (basalt @ 0db0a4faa `serve/startup.py`
///   105-110, read at 109).
/// - router `created` (number): `Router.created` - a placeholder's `created`
///   is the router's start time, not now (basalt @ 0db0a4faa `serve/router.py`
///   348, 760; `serve/startup.py` 112-117).
pub struct MetricsInput {
    now: f64,
    services: Vec<ServiceIn>,
    router: RouterIn,
    floats: HashMap<String, f64>,
}

/// What the caller asks of the assembly: the slot table rows and the router
/// queue's held turns.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MetricsQuery {
    /// `include_slots`: the `slots` rows of `Service.metrics`.
    pub include_slots: bool,
    /// `model_queue`: only this model's held router-queue turns.
    pub model_queue: bool,
    /// `combined`: pool the shown model's `live` figure with the other loaded
    /// models' rates and list every loaded model's recent requests together
    /// (basalt v0.10.0 `serve/router_status.py::RouterStatus.metrics` combined
    /// branch, via `telemetry::combined::apply_combined`).
    pub combined: bool,
}

/// Why an assembly failed: the model is no service's name, or the Prometheus
/// snapshot carries a value Python's coercion would reject.
#[derive(Debug)]
pub enum MetricsError {
    /// No service has that name (every query form).
    UnknownModel(String),
    /// `prom::render_prometheus` failed over the assembled entries, a
    /// snapshot [`prom::PromStatsInput::from_json`] rejected, or a summed
    /// counter overflowed i64 (the message names the field).
    Prom(prom::PromError),
}

/// One assembled `/metrics` document: the JSON value (with `null` at every
/// non-finite float) and the `(RFC 6901 pointer, float)` list of those
/// floats in document order.
pub struct MetricsJson {
    /// The assembled dict; `null` at every NaN/Inf float.
    pub value: Value,
    /// The non-finite floats, in document order, as
    /// `(pointer into `value`, float)`.
    pub nonfinite: Vec<(String, f64)>,
}

impl MetricsJson {
    /// The JSON route's body: Python's `json.dumps(obj, ensure_ascii=False)`
    /// (basalt @ 0db0a4faa `serve/handler.py` 434-442) byte for byte - the
    /// `", "`/`": "` separators, Python's float `repr`, raw non-ASCII and
    /// the bare `NaN`/`Infinity`/`-Infinity` tokens at the `nonfinite`
    /// pointers.
    #[must_use]
    pub fn to_text(&self) -> String {
        let mut nonfinite: HashMap<&str, f64> = HashMap::with_capacity(self.nonfinite.len());
        for (pointer, value) in &self.nonfinite {
            nonfinite.insert(pointer.as_str(), *value);
        }
        let mut out = String::new();
        write_value(&mut out, &self.value, "", &nonfinite);
        out
    }
}

/// `Router.metrics(r, svc, include_slots=..., model_queue=...)` for the
/// service named `model` (basalt @ 0db0a4faa `serve/router.py` 793-817).
///
/// # Errors
///
/// [`MetricsError::UnknownModel`] when no service has that name;
/// [`MetricsError::Prom`] where a summed counter overflows i64 (the message
/// names the field).
pub fn assemble_metrics(input: &MetricsInput, model: &str, query: MetricsQuery) -> Result<MetricsJson, MetricsError> {
    let index = service_index(input, model).ok_or_else(|| MetricsError::UnknownModel(model.to_string()))?;
    let mut asm = Assembler {
        floats: &input.floats,
        nonfinite: Vec::new(),
    };
    let value =
        router_metrics(&mut asm, input, index, query).map_err(|e| MetricsError::Prom(prom::PromError::from(e)))?;
    let nonfinite = asm.finish(&value);
    Ok(MetricsJson { value, nonfinite })
}

/// The `/metrics` Prometheus branch (basalt @ 0db0a4faa `serve/handler.py`
/// 514-542): `render_prometheus` over the `(Router.metrics(r, s,
/// model_queue=True), Router.prom_snapshot(r, s))` pairs of the picked
/// services - every service (`None`) or the named ones (`Some`), in the order
/// named: the route picks the services the server actually serves, Python's
/// `router.services` (`serve/handler.py` 528-530), and names the one `?model=`
/// asked for.
///
/// # Errors
///
/// [`MetricsError::UnknownModel`] when a named service has no such name;
/// [`MetricsError::Prom`] where Python's coercion would raise
/// (a snapshot [`prom::PromStatsInput::from_json`] rejects,
/// [`prom::render_prometheus`] fails, or a merged counter overflows i64 -
/// the message names the field).
pub fn render_metrics_prometheus(input: &MetricsInput, models: Option<&[&str]>) -> Result<String, MetricsError> {
    let picked: Vec<usize> = match models {
        None => (0..input.services.len()).collect(),
        Some(names) => names
            .iter()
            .map(|name| service_index(input, name).ok_or_else(|| MetricsError::UnknownModel(name.to_string())))
            .collect::<Result<Vec<_>, MetricsError>>()?,
    };
    let mut entries: Vec<(Value, prom::PromStatsInput)> = Vec::new();
    for index in picked {
        let json = assemble_metrics(
            input,
            &input.services[index].model,
            MetricsQuery {
                include_slots: false,
                model_queue: true,
                combined: false,
            },
        )?;
        let metrics = prom_value(&json);
        let snap = router_prom_snapshot(input, index).map_err(|e| MetricsError::Prom(prom::PromError::from(e)))?;
        let stats = prom::PromStatsInput::from_json(&snap).map_err(|e| MetricsError::Prom(prom::PromError::from(e)))?;
        entries.push((metrics, stats));
    }
    prom::render_prometheus(&entries).map_err(MetricsError::Prom)
}

/// The service index of `model` among `input.services`, or `None`.
fn service_index(input: &MetricsInput, model: &str) -> Option<usize> {
    input.services.iter().position(|svc| svc.model == model)
}

// ------------------------------------------------------------------------------------------------ the writer

/// One value as Python's `json.dumps(.., ensure_ascii=False)` writes it,
/// with the bare `NaN`/`Infinity`/`-Infinity` tokens at the `nonfinite`
/// pointers. Basalt: `json.encoder` over basalt @ 0db0a4faa `serve/handler.py`
/// 434-442.
fn write_value(out: &mut String, v: &Value, pointer: &str, nonfinite: &HashMap<&str, f64>) {
    match v {
        Value::Null => match nonfinite.get(pointer) {
            Some(f) if f.is_nan() => out.push_str("NaN"),
            Some(f) if f.is_infinite() => {
                out.push_str(if *f > 0.0 { "Infinity" } else { "-Infinity" });
            }
            _ => out.push_str("null"),
        },
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => write_number(out, n),
        Value::String(s) => out.push_str(&py_string(s)),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_value(out, item, &format!("{pointer}/{i}"), nonfinite);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (key, value)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&py_string(key));
                out.push_str(": ");
                write_value(out, value, &format!("{pointer}/{}", rfc6901(key)), nonfinite);
            }
            out.push('}');
        }
    }
}

/// One JSON number: an integer as its digits, a float through
/// [`py_float_repr`].
fn write_number(out: &mut String, n: &serde_json::Number) {
    if let Some(i) = n.as_i64() {
        out.push_str(&i.to_string());
        return;
    }
    if let Some(u) = n.as_u64() {
        out.push_str(&u.to_string());
        return;
    }
    if let Some(f) = n.as_f64() {
        out.push_str(&py_float_repr(f));
    }
}

/// Python's `repr(float)` for a finite or infinite `x`: the shortest
/// round-trip digits, then Python's rule - scientific when the decimal
/// exponent is < -4 or >= 16 (the exponent with a sign and at least two
/// digits), otherwise positional with a ".0" when integral. `NaN`,
/// `Infinity` and `-Infinity` are the bare tokens. Basalt:
/// `float.__repr__` as `json.encoder` writes it.
fn py_float_repr(v: f64) -> String {
    if v.is_nan() {
        return "NaN".to_string();
    }
    if v.is_infinite() {
        return if v > 0.0 { "Infinity" } else { "-Infinity" }.to_string();
    }
    if v == 0.0 {
        return if v.is_sign_negative() { "-0.0" } else { "0.0" }.to_string();
    }
    let negative = v.is_sign_negative();
    let sci = format!("{:e}", v.abs());
    let (mantissa, exp_text) = match sci.split_once('e') {
        Some(pair) => pair,
        None => (sci.as_str(), "0"),
    };
    let exp: i32 = exp_text.parse().unwrap_or_default();
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let mut out = String::new();
    if negative {
        out.push('-');
    }
    if !(-4..16).contains(&exp) {
        out.push_str(mantissa);
        out.push('e');
        out.push(if exp < 0 { '-' } else { '+' });
        let _ = write!(out, "{:02}", exp.abs());
    } else if exp >= 0 {
        let whole_len = usize::try_from(exp + 1).unwrap_or(usize::MAX);
        if digits.len() > whole_len {
            out.push_str(&digits[..whole_len]);
            let frac = &digits[whole_len..];
            if frac.is_empty() {
                out.push_str(".0");
            } else {
                out.push('.');
                out.push_str(frac);
            }
        } else {
            out.push_str(&digits);
            for _ in digits.len()..whole_len {
                out.push('0');
            }
            out.push_str(".0");
        }
    } else {
        out.push_str("0.");
        for _ in 0..(-exp - 1) {
            out.push('0');
        }
        out.push_str(&digits);
    }
    out
}

/// An RFC 6901 pointer segment: `~` as `~0`, `/` as `~1` (the corpus
/// generator's `_ptr`, `tools/metrics_fixtures.py`).
fn rfc6901(part: &str) -> String {
    part.replace('~', "~0").replace('/', "~1")
}

// ------------------------------------------------------------------------------------------------ Python semantics

/// Python's `int(x)` of a finite float: the truncation toward zero, through
/// the exact decimal text (the `{:.0}` of the truncated value prints it
/// exactly). A non-finite `x` raises in Python; the corpus never carries one.
fn py_int_of(x: f64) -> i64 {
    if !x.is_finite() {
        return 0;
    }
    format!("{:.0}", x.trunc()).parse::<i64>().unwrap_or_default()
}

/// Python's truthiness of a JSON value: `null` and `false` falsy, a number
/// falsy at 0 (`NaN` truthy, as in Python), an empty string/array/object
/// falsy.
fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|f| f != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(map)) => !map.is_empty(),
    }
}

/// A JSON value as a Python `int`: an integer as itself, a float through
/// Python's `int(float)` (the truncation toward zero), an integer string
/// through `int(str)`; `None` where Python raises.
fn val_int(v: &Value) -> Option<i64> {
    match v {
        Value::Bool(b) => Some(i64::from(*b)),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                return Some(i);
            }
            if let Some(u) = n.as_u64() {
                return i64::try_from(u).ok();
            }
            let f = n.as_f64()?;
            if f.is_finite() {
                Some(py_int_of(f))
            } else {
                None
            }
        }
        Value::String(s) => py_int_str(s),
        Value::Null | Value::Array(_) | Value::Object(_) => None,
    }
}

/// An integer as the float Python's arithmetic starts from: the decimal
/// text, then the nearest float - `f64` has no `From` for the integer types
/// that can exceed its mantissa.
fn int_as_f64(i: i64) -> f64 {
    i.to_string().parse::<f64>().unwrap_or(0.0)
}

/// A number as Python's `sum()` sees it: an `int` or a `float`.
#[derive(Clone, Copy)]
enum PyNum {
    Int(i64),
    Float(f64),
}

impl PyNum {
    /// A JSON int is a Python `int`, any other JSON number a `float`;
    /// `None` for anything that is not a number.
    fn of(v: &Value) -> Option<Self> {
        if is_int_value(v) {
            val_int(v).map(PyNum::Int)
        } else {
            v.as_f64().map(PyNum::Float)
        }
    }

    /// The sum as a JSON value: an int stays an int (a non-finite float is
    /// `null` here; callers that must keep a hole use `put_float`).
    fn to_value(self) -> Value {
        match self {
            PyNum::Int(i) => Value::from(i),
            PyNum::Float(f) => Value::from(f),
        }
    }
}

/// Python's `sum(items)` (start 0) over ints and floats, exactly as `CPython`
/// 3.12+ computes it (Python/bltinmodule.c `builtin_sum_impl`; the reference
/// runs 3.14): the ints add exactly until the first float, which is added to
/// the int total in one plain addition; every later addend, int or float,
/// goes through Neumaier's compensated summation, and the compensation is
/// added at the end when it is non-zero and finite. `None` when the int total
/// leaves `i64` (Python goes on with an exact big int).
fn py_sum(items: &[PyNum]) -> Option<PyNum> {
    let mut rest = items.iter();
    let mut int_total: i64 = 0;
    let mut f = loop {
        match rest.next() {
            None => return Some(PyNum::Int(int_total)),
            Some(PyNum::Int(x)) => int_total = int_total.checked_add(*x)?,
            Some(PyNum::Float(x)) => break int_as_f64(int_total) + x,
        }
    };
    let mut c = 0.0_f64;
    for item in rest {
        let x = match item {
            PyNum::Int(i) => int_as_f64(*i),
            PyNum::Float(x) => *x,
        };
        let t = f + x;
        if f.abs() >= x.abs() {
            c += (f - t) + x;
        } else {
            c += (x - t) + f;
        }
        f = t;
    }
    if c.abs() > 0.0 && c.is_finite() {
        f += c;
    }
    Some(PyNum::Float(f))
}

/// `int(v or 0)`: the value as an int when truthy, 0 otherwise.
fn or_int(v: Option<&Value>) -> i64 {
    if truthy(v) {
        v.and_then(val_int).unwrap_or(0)
    } else {
        0
    }
}

/// A JSON value as a Python `isinstance(x, int)` check: an integer, or a
/// bool (which IS an int in Python).
fn is_int_value(v: &Value) -> bool {
    match v {
        Value::Bool(_) => true,
        Value::Number(n) => n.as_i64().is_some() || n.as_u64().is_some(),
        Value::Null | Value::String(_) | Value::Array(_) | Value::Object(_) => false,
    }
}

/// `str(v or "")`: the string, `""` for `null`/missing, the JSON text for
/// the rest (the INFO words are strings in the corpus).
fn py_str(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(other) => other.to_string(),
    }
}

/// An optional price field: `null` or missing is `None`, any other value
/// rides through as it is - Python's `or`/`is None` read the INT 0 and the
/// FLOAT 0.0 apart (cases 38, 41).
fn opt_value_field(obj: &Map<String, Value>, key: &str) -> Option<Value> {
    match obj.get(key) {
        None | Some(Value::Null) => None,
        Some(v) => Some(v.clone()),
    }
}

/// `x or 0` as a JSON value: the value when truthy, the INT 0 otherwise.
fn price_or_zero(v: Option<&Value>) -> Value {
    match v {
        Some(v) if truthy(Some(v)) => v.clone(),
        Some(_) | None => Value::from(0),
    }
}

/// A field by key, or an error naming the pointer.
fn field<'a>(obj: &'a Map<String, Value>, key: &str, pointer: &str) -> Result<&'a Value, String> {
    obj.get(key)
        .ok_or_else(|| format!("{pointer}: the input has no {key} field"))
}

/// A field that must be an object.
fn obj_field<'a>(obj: &'a Map<String, Value>, key: &str, pointer: &str) -> Result<&'a Map<String, Value>, String> {
    let v = field(obj, key, pointer)?;
    v.as_object()
        .ok_or_else(|| format!("{pointer}/{key}: expected an object"))
}

/// A field that must be an array.
fn arr_field<'a>(obj: &'a Map<String, Value>, key: &str, pointer: &str) -> Result<&'a Vec<Value>, String> {
    let v = field(obj, key, pointer)?;
    v.as_array()
        .ok_or_else(|| format!("{pointer}/{key}: expected an array"))
}

/// A field that must be a bool.
fn bool_field(obj: &Map<String, Value>, key: &str, pointer: &str) -> Result<bool, String> {
    let v = field(obj, key, pointer)?;
    v.as_bool().ok_or_else(|| format!("{pointer}/{key}: expected a bool"))
}

/// A field that must be a string.
fn str_field(obj: &Map<String, Value>, key: &str, pointer: &str) -> Result<String, String> {
    let v = field(obj, key, pointer)?;
    v.as_str()
        .map(str::to_string)
        .ok_or_else(|| format!("{pointer}/{key}: expected a string"))
}

/// A field that must be an integer.
fn int_field(obj: &Map<String, Value>, key: &str, pointer: &str) -> Result<i64, String> {
    let v = field(obj, key, pointer)?;
    val_int(v)
        .filter(|_| !v.is_boolean())
        .ok_or_else(|| format!("{pointer}/{key}: expected an integer"))
}

/// A number field, honouring the `floats` overlay: the pointer's float when
/// the corpus wrote a `null` hole, else the JSON number.
fn num_field(obj: &Map<String, Value>, key: &str, pointer: &str, floats: &HashMap<String, f64>) -> Result<f64, String> {
    let child = format!("{pointer}/{}", rfc6901(key));
    if let Some(f) = floats.get(&child) {
        return Ok(*f);
    }
    let v = field(obj, key, pointer)?;
    v.as_f64().ok_or_else(|| format!("{child}: expected a number"))
}

/// An optional number field: the overlay's float, `None` for `null`, else
/// the JSON number.
fn opt_num_field(
    obj: &Map<String, Value>,
    key: &str,
    pointer: &str,
    floats: &HashMap<String, f64>,
) -> Result<Option<f64>, String> {
    let child = format!("{pointer}/{}", rfc6901(key));
    if let Some(f) = floats.get(&child) {
        return Ok(Some(*f));
    }
    let v = field(obj, key, pointer)?;
    if v.is_null() {
        return Ok(None);
    }
    v.as_f64()
        .map(Some)
        .ok_or_else(|| format!("{child}: expected a number or null"))
}

/// An optional integer field: missing or `null` is `None`.
fn opt_int_field(obj: &Map<String, Value>, key: &str, pointer: &str) -> Result<Option<i64>, String> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => val_int(v)
            .filter(|_| !v.is_boolean())
            .map(Some)
            .ok_or_else(|| format!("{pointer}/{key}: expected an integer")),
    }
}

/// Whether the assembly carries the number at this input pointer through to
/// the document VERBATIM: the value lands at its output pointer unchanged -
/// no arithmetic on it, no comparison that decides anything from it, and no
/// later overwrite of its output key. Every other pointer - `status` and
/// `live_reqs` (the state chain and the live-req merge read them), the slot
/// table, the router's queue, the prom snapshot and the conversation totals
/// the pooled sums add, the fields the best replay gates with - is one the
/// assembly does not carry verbatim, and [`MetricsInput::from_json`]
/// rejects it, naming the pointer.
fn carryable(pointer: &str) -> bool {
    let parts: Vec<&str> = pointer.split('/').skip(1).collect();
    let rest: &[&str] = match parts.as_slice() {
        ["services", _, rest @ ..] | ["router", "replicas", _, rest @ ..] => rest,
        _ => return false,
    };
    // The allow-list, one entry per pattern with the reason it is verbatim.
    matches!(
        rest,
        // /live/tok_s: the round(x, 1) Python's own live row applies
        // (basalt @ 0db0a4faa `serve/service.py` 1229); a non-finite
        // passes py_round1 unchanged and lands at the pointer (case 29).
        // /live/load: the load progress carried whole, read nowhere.
        ["tok_s" | "load_progress"]
        // /live/prefill_tok_s_mean: the value copied as it stands
        // (service.py 1230), no arithmetic on it (case 29).
        | ["engine", "prefill_tok_s_mean"]
        // /conversation: the engine's conversation words carried whole.
        | ["engine", "conversation", ..]
        // /history: the telemetry history carried whole; /hardware_static:
        // the static words carried whole.
        | ["telemetry", "history" | "static", ..]
    ) || matches!(
        // /engine/not_understood: EU2 step B - the engine-reply figures carried
        // whole, read by nothing (the rollback signal reads them off /metrics).
        rest,
        ["engine", "not_understood", ..]
    ) || matches!(
        // /engine/wire_profile, /engine/allow_unverified_engine: EU2 PR2 -
        // the wire profile carried whole, read by nothing.
        rest,
        ["engine", "wire_profile", ..] | ["engine", "allow_unverified_engine"]
    ) || matches!(
        // /live/slots/<key>: the slot stats carried whole - every key but
        // the queue_depth, which the pool merge SUMS into live.queued
        // (router.py 808, 815): a pooled value that is summed, not copied.
        rest,
        ["slot_stats", key, ..] if *key != "queue_depth"
    ) || matches!(
        // /totals/<key>: the accounting totals carried whole - every key
        // but the three the cost reads with arithmetic (basalt @ 0db0a4faa
        // `serve/totals.py` 108-121: count_f64 over prompt, reused and
        // written; a hole there computes the cost at 0 where Python's NaN
        // poisons cost_usd). The cost_* keys the port re-inserts are safe:
        // that overwrite never writes a null.
        rest,
        ["accounting", "totals", key, ..] if !matches!(*key, "prompt" | "reused" | "written")
    ) || matches!(
        // /engine/<key>: the INFO words carried whole - but not the words
        // the port pops before the carry (cards, peer_slots, cpu_l3:
        // console.py 342-354, no output key holds them), the two keys it
        // stands over at their own output keys (spill, expert_total:
        // service.py 1237-1238), or the ram_experts_mib the RAM split
        // computes with (console.py 392).
        rest,
        ["engine", "info", key, ..]
            if !matches!(
                *key,
                "cards" | "peer_slots" | "cpu_l3" | "spill" | "expert_total" | "ram_experts_mib"
            )
    ) || matches!(
        // /hardware/gpus/<i>/<key>: the GPU reading carried entry by entry
        // (console.py 360-377) - but not the keys the port overwrites in
        // the entry: the card's expert slots, link and VRAM split, and
        // peer_slots, which a matching card overwrites.
        rest,
        ["telemetry", "now", "gpus", i, key, ..]
            if !i.is_empty() && i.bytes().all(|b| b.is_ascii_digit())
                && !matches!(*key, "expert_slots" | "h2d_gbps" | "vram_parts" | "peer_slots")
    ) || matches!(
        // /hardware/<key>: the sampler's reading carried whole - but not
        // cpu_cores and ram_cached, which the view pops and feeds the CCD
        // loads and the RAM split with (console.py 378-396, no output key
        // holds them), nor cpu_ccd and ram_parts, which the view stands
        // over at their own output keys.
        rest,
        ["telemetry", "now", key, ..]
            if *key != "gpus"
                && !matches!(*key, "cpu_cores" | "ram_cached" | "cpu_ccd" | "ram_parts")
    ) || matches!(
        // /requests/<n>/<key>: the history record carried whole - but not
        // the fields the best replay reads (service.py 1274-1286): the
        // decode gate's decode_tok_s and output_tokens, the read's
        // prompt_tokens and reused, the rate's prompt_ms, and the id and
        // time the entries store.
        rest,
        ["history", n, key, ..]
            if !n.is_empty()
                && n.bytes().all(|b| b.is_ascii_digit())
                && !matches!(
                    *key,
                    "decode_tok_s" | "output_tokens" | "prompt_tokens" | "reused" | "prompt_ms"
                        | "id" | "time"
                )
    )
}

/// Resolve an RFC 6901 pointer into a value.
fn resolve<'a>(v: &'a Value, pointer: &str) -> Option<&'a Value> {
    let mut parts = pointer.split('/');
    parts.next()?;
    let mut current = v;
    for part in parts {
        let key = part.replace("~1", "/").replace("~0", "~");
        current = match current {
            Value::Object(map) => map.get(&key)?,
            Value::Array(items) => {
                let index: usize = key.parse().ok()?;
                items.get(index)?
            }
            Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => return None,
        };
    }
    Some(current)
}

// ------------------------------------------------------------------------------------------------ from_json

impl MetricsInput {
    /// Parse a corpus `input`.
    ///
    /// `floats` are `(RFC 6901 pointer, value)` pairs for the non-finite
    /// floats the JSON holds as `null`; every pointer must land on a number
    /// field at a pointer the assembly carries through to the document (an
    /// error otherwise, naming the first pointer that does not fit - see
    /// [`carryable`]).
    ///
    /// # Errors
    ///
    /// When a `floats` pointer does not land on a number field, or an input
    /// field is missing or of the wrong type - the error names the first
    /// field that does not fit.
    pub fn from_json(value: &Value, floats: &[(&str, f64)]) -> Result<Self, String> {
        let root = value
            .as_object()
            .ok_or_else(|| "/: the input is not an object".to_string())?;
        let mut overlay: HashMap<String, f64> = HashMap::with_capacity(floats.len());
        for (pointer, f) in floats {
            match resolve(value, pointer) {
                Some(v) if v.is_null() || v.is_number() => {
                    if !carryable(pointer) {
                        return Err(format!(
                            "{pointer}: the assembly does not carry a value at this pointer"
                        ));
                    }
                    overlay.insert((*pointer).to_string(), *f);
                }
                Some(_) => {
                    return Err(format!("{pointer}: the floats pointer does not land on a number field"));
                }
                None => {
                    return Err(format!("{pointer}: the floats pointer does not resolve in the input"));
                }
            }
        }
        let now = num_field(root, "now", "", &overlay)?;
        let services_v = arr_field(root, "services", "")?;
        let mut services = Vec::with_capacity(services_v.len());
        for (i, svc) in services_v.iter().enumerate() {
            services.push(parse_service(svc, &format!("/services/{i}"), &overlay)?);
        }
        let router_v = field(root, "router", "")?;
        let router = parse_router(router_v, &overlay)?;
        Ok(Self {
            now,
            services,
            router,
            floats: overlay,
        })
    }
}

/// One service input at `pointer`.
fn parse_service(v: &Value, pointer: &str, floats: &HashMap<String, f64>) -> Result<ServiceIn, String> {
    let o = v
        .as_object()
        .ok_or_else(|| format!("{pointer}: the service is not an object"))?;
    let model = str_field(o, "model", pointer)?;
    let status = field(o, "status", pointer)?;
    if !status.is_object() {
        return Err(format!("{pointer}/status: expected an object"));
    }
    let live_reqs_v = arr_field(o, "live_reqs", pointer)?;
    for (i, req) in live_reqs_v.iter().enumerate() {
        if !req.is_object() {
            return Err(format!("{pointer}/live_reqs/{i}: expected an object"));
        }
    }
    let history = arr_field(o, "history", pointer)?;
    for (i, rec) in history.iter().enumerate() {
        if !rec.is_object() {
            return Err(format!("{pointer}/history/{i}: expected an object"));
        }
        let rec = rec
            .as_object()
            .ok_or_else(|| format!("{pointer}/history/{i}: expected an object"))?;
        check_best_record(rec, &format!("{pointer}/history/{i}"))?;
    }
    let accounting = parse_accounting(o, pointer, floats)?;
    let engine = parse_engine(o, pointer, floats)?;
    let telemetry = parse_telemetry(o, pointer)?;
    let loading = bool_field(o, "loading", pointer)?;
    let loaded = bool_field(o, "loaded", pointer)?;
    let asleep = bool_field(o, "asleep", pointer)?;
    let slot_stats = field(o, "slot_stats", pointer)?;
    if !slot_stats.is_object() {
        return Err(format!("{pointer}/slot_stats: expected an object"));
    }
    // the queued counts are summed (basalt @ 0db0a4faa serve/router.py 808)
    // and added to (815): Python raises on a value that is not a number, so
    // a `null` the floats overlay does not fill is an error
    let qd_ptr = format!("{pointer}/slot_stats/queue_depth");
    match slot_stats.as_object().and_then(|o| o.get("queue_depth")) {
        Some(v) if v.is_number() || v.is_boolean() => {}
        Some(Value::Null) if floats.contains_key(&qd_ptr) => {}
        _ => return Err(format!("{qd_ptr}: expected a number")),
    }
    let slot_table = arr_field(o, "slot_table", pointer)?;
    if slot_table.len() < 2 {
        return Err(format!("{pointer}/slot_table: expected [rows, queue]"));
    }
    for (i, part) in slot_table.iter().take(2).enumerate() {
        if !part.is_array() {
            return Err(format!("{pointer}/slot_table/{i}: expected an array"));
        }
    }
    let load_progress = field(o, "load_progress", pointer)?.clone();
    let tok_s = num_field(o, "tok_s", pointer, floats)?;
    let prom = Value::Object(obj_field(o, "prom", pointer)?.clone());
    check_prom_sums(&prom, pointer)?;
    if let Some(ct) = &engine.conversation_totals {
        check_conversation_totals(ct, &format!("{pointer}/engine/conversation_totals"))?;
    }
    let gpu_index = int_field(o, "gpu_index", pointer)?;
    let best_gen = opt_int_field(o, "best_gen", pointer)?;
    let history_gens = parse_history_gens(o, pointer, history.len())?;
    let stub = parse_stub_fields(o, pointer)?;
    let in_flight = opt_int_field(o, "in_flight", pointer)?.unwrap_or(0);
    Ok(ServiceIn {
        model,
        status: status.clone(),
        live_reqs: live_reqs_v.clone(),
        history: history.clone(),
        accounting,
        loading,
        loaded,
        asleep,
        slot_stats: slot_stats.clone(),
        slot_rows: slot_table[0].clone(),
        slot_queue: slot_table[1].clone(),
        load_progress,
        tok_s,
        engine,
        telemetry,
        prom,
        gpu_index,
        best_gen,
        history_gens,
        experts_map: stub.experts_map,
        gaps: stub.gaps,
        vision: stub.vision,
        best: stub.best,
        in_flight,
    })
}

/// The optional fields the stub answers with a constant today, as the
/// `ServiceIn` fields they fill: `experts_map`, `gaps`, `vision`/`video_on`
/// and `best`.
struct StubFields {
    experts_map: Option<Value>,
    gaps: Option<Value>,
    vision: Option<bool>,
    best: Option<Value>,
}

/// The optional fields of one service input.
fn parse_stub_fields(o: &Map<String, Value>, pointer: &str) -> Result<StubFields, String> {
    let experts_map = o.get("experts_map").cloned();
    let gaps = o.get("gaps").cloned();
    let video_on = match o.get("video_on") {
        None | Some(Value::Null) => false,
        Some(v) => v
            .as_bool()
            .ok_or_else(|| format!("{pointer}/video_on: expected a bool"))?,
    };
    let vision = match o.get("vision") {
        None | Some(Value::Null) => None,
        Some(_) => Some(video_on),
    };
    let best = match o.get("best") {
        None | Some(Value::Null) => None,
        Some(v) => Some(Value::Object(
            v.as_object()
                .ok_or_else(|| format!("{pointer}/best: expected an object"))?
                .clone(),
        )),
    };
    Ok(StubFields {
        experts_map,
        gaps,
        vision,
        best,
    })
}

/// The accounting block of a service input.
fn parse_accounting(
    o: &Map<String, Value>,
    pointer: &str,
    floats: &HashMap<String, f64>,
) -> Result<AccountingIn, String> {
    let aptr = format!("{pointer}/accounting");
    let ao = obj_field(o, "accounting", pointer)?;
    Ok(AccountingIn {
        started_at: num_field(ao, "started_at", &aptr, floats)?,
        requests_done: int_field(ao, "requests_done", &aptr)?,
        totals: Value::Object(obj_field(ao, "totals", &aptr)?.clone()),
        cost_in: opt_value_field(ao, "cost_input_per_million"),
        cost_out: opt_value_field(ao, "cost_output_per_million"),
        cost_write: opt_value_field(ao, "cost_cache_write_per_million"),
        cost_hit: opt_value_field(ao, "cost_cache_hit_per_million"),
    })
}

/// The engine block of a service input.
fn parse_engine(o: &Map<String, Value>, pointer: &str, floats: &HashMap<String, f64>) -> Result<EngineIn, String> {
    let eptr = format!("{pointer}/engine");
    let eo = obj_field(o, "engine", pointer)?;
    let info = match eo.get("info") {
        None | Some(Value::Null) => Map::new(),
        Some(v) if v.is_object() => v
            .as_object()
            .cloned()
            .ok_or_else(|| format!("{eptr}/info: expected an object"))?,
        Some(_) => return Err(format!("{eptr}/info: expected an object or null")),
    };
    let conversation = match eo.get("conversation") {
        None | Some(Value::Null) => Map::new(),
        Some(v) if v.is_object() => v
            .as_object()
            .cloned()
            .ok_or_else(|| format!("{eptr}/conversation: expected an object"))?,
        Some(_) => return Err(format!("{eptr}/conversation: expected an object or null")),
    };
    let conversation_totals = match eo.get("conversation_totals") {
        None | Some(Value::Null) => None,
        Some(v) if v.is_object() => Some(v.clone()),
        Some(_) => {
            return Err(format!("{eptr}/conversation_totals: expected an object or null"));
        }
    };
    let console_prom_totals = match eo.get("console_prom_totals") {
        None | Some(Value::Null) => None,
        Some(v) if v.is_object() => Some(v.clone()),
        Some(_) => {
            return Err(format!("{eptr}/console_prom_totals: expected an object or null"));
        }
    };
    // EU2 step B: the engine-reply figures, optional - an input that carries
    // none (every one but this server's own Basalt models') leaves them out.
    let not_understood = match eo.get("not_understood") {
        None | Some(Value::Null) => None,
        Some(v) if v.is_object() => Some(v.clone()),
        Some(_) => return Err(format!("{eptr}/not_understood: expected an object or null")),
    };
    let conversation_saves = match eo.get("conversation_saves") {
        None | Some(Value::Null) => None,
        Some(v) if v.is_object() => Some(v.clone()),
        Some(_) => return Err(format!("{eptr}/conversation_saves: expected an object or null")),
    };
    // EU3 step B: Flowtilla's own word - the engine binary this model was
    // launched with; `null` or absent is "no binary" (the generic adapter's
    // OpenAI-compatible child), a wrong type is the parse's error.
    let engine_bin = match eo.get("engine_bin") {
        None | Some(Value::Null) => None,
        Some(Value::String(bin)) => Some(bin.clone()),
        Some(_) => return Err(format!("{eptr}/engine_bin: expected a string or null")),
    };
    let flags_checked = match eo.get("flags_checked") {
        None | Some(Value::Null) => None,
        Some(Value::Bool(v)) => Some(*v),
        Some(_) => return Err(format!("{eptr}/flags_checked: expected a boolean or null")),
    };
    let backend = match eo.get("backend") {
        None | Some(Value::Null) => None,
        Some(Value::String(kind)) => Some(kind.clone()),
        Some(_) => return Err(format!("{eptr}/backend: expected a string or null")),
    };
    // EU2 PR2: the wire profile, optional - an input that carries none
    // (every one but this server's own Basalt models') leaves it out.
    let wire_profile = match eo.get("wire_profile") {
        None | Some(Value::Null) => None,
        Some(v) if v.is_object() => Some(v.clone()),
        Some(_) => return Err(format!("{eptr}/wire_profile: expected an object or null")),
    };
    let allow_unverified_engine = match eo.get("allow_unverified_engine") {
        None | Some(Value::Null) => None,
        Some(Value::Bool(v)) => Some(*v),
        Some(_) => return Err(format!("{eptr}/allow_unverified_engine: expected a boolean or null")),
    };
    Ok(EngineIn {
        max_context: opt_int_field(eo, "max_context", &eptr)?,
        known_ctx: opt_int_field(eo, "known_ctx", &eptr)?,
        configured_ctx: opt_int_field(eo, "configured_ctx", &eptr)?,
        gen: opt_int_field(eo, "gen", &eptr)?.unwrap_or(1),
        info: Value::Object(info),
        prefill_tok_s_mean: opt_num_field(eo, "prefill_tok_s_mean", &eptr, floats)?,
        conversation: Value::Object(conversation),
        conversation_totals,
        console_prom_totals,
        not_understood,
        conversation_saves,
        wire_profile,
        allow_unverified_engine,
        engine_bin,
        flags_checked,
        backend,
    })
}

/// The telemetry block of a service input: `null` is no telemetry attribute.
fn parse_telemetry(o: &Map<String, Value>, pointer: &str) -> Result<Option<TelemetryIn>, String> {
    let tptr = format!("{pointer}/telemetry");
    match o.get("telemetry") {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let t = v
                .as_object()
                .ok_or_else(|| format!("{tptr}: expected an object or null"))?;
            Ok(Some(TelemetryIn {
                now: Value::Object(obj_field(t, "now", &tptr)?.clone()),
                history: Value::Object(obj_field(t, "history", &tptr)?.clone()),
                static_: Value::Object(obj_field(t, "static", &tptr)?.clone()),
            }))
        }
    }
}

/// The optional `history_gens` list, at least as long as the history.
fn parse_history_gens(o: &Map<String, Value>, pointer: &str, history_len: usize) -> Result<Option<Vec<i64>>, String> {
    match o.get("history_gens") {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let items = v
                .as_array()
                .ok_or_else(|| format!("{pointer}/history_gens: expected an array"))?;
            let mut gens = Vec::with_capacity(items.len());
            for (i, g) in items.iter().enumerate() {
                gens.push(val_int(g).ok_or_else(|| format!("{pointer}/history_gens/{i}: expected an integer"))?);
            }
            if gens.len() < history_len {
                return Err(format!("{pointer}/history_gens: shorter than the history"));
            }
            Ok(Some(gens))
        }
    }
}

/// The router input at `/router`.
fn parse_router(v: &Value, floats: &HashMap<String, f64>) -> Result<RouterIn, String> {
    let r = v
        .as_object()
        .ok_or_else(|| "/router: the router is not an object".to_string())?;
    let pools = parse_pools(r)?;
    let replicas_v = arr_field(r, "replicas", "/router")?;
    let mut replicas = Vec::with_capacity(replicas_v.len());
    for (i, rep) in replicas_v.iter().enumerate() {
        replicas.push(parse_service(rep, &format!("/router/replicas/{i}"), floats)?);
    }
    let queue = parse_queue(r, floats)?;
    let swap = field(r, "swap", "/router")?.clone();
    if !swap.is_null() && !swap.is_object() {
        return Err("/router/swap: expected an object or null".to_string());
    }
    let registry = parse_registry(r)?;
    let (errors, cache) = parse_errors_cache(r)?;
    let registry_done = match r.get("registry_done") {
        None | Some(Value::Null) => false,
        Some(v) => v
            .as_bool()
            .ok_or_else(|| "/router/registry_done: expected a bool".to_string())?,
    };
    let max_loaded = match r.get("max_loaded") {
        None | Some(Value::Null) => 1,
        Some(v) => val_int(v)
            .filter(|_| !v.is_boolean())
            .ok_or_else(|| "/router/max_loaded: expected an integer".to_string())?,
    };
    let created = match r.get("created") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_f64()
                .ok_or_else(|| "/router/created: expected a number".to_string())?,
        ),
    };
    Ok(RouterIn {
        pools,
        replicas,
        queue,
        swap,
        registry,
        errors,
        cache,
        registry_done,
        max_loaded,
        created,
    })
}

/// The router's pools: a lead model to its replica model names.
fn parse_pools(r: &Map<String, Value>) -> Result<Vec<(String, Vec<String>)>, String> {
    let pools_v = obj_field(r, "pools", "/router")?;
    let mut pools: Vec<(String, Vec<String>)> = Vec::new();
    for (lead, reps) in pools_v {
        let items = reps
            .as_array()
            .ok_or_else(|| format!("/router/pools/{lead}: expected an array of replica models"))?;
        let mut models = Vec::with_capacity(items.len());
        for (i, m) in items.iter().enumerate() {
            models.push(
                m.as_str()
                    .ok_or_else(|| format!("/router/pools/{lead}/{i}: expected a model name"))?
                    .to_string(),
            );
        }
        pools.push((lead.clone(), models));
    }
    Ok(pools)
}

/// The router's queue turns.
fn parse_queue(r: &Map<String, Value>, floats: &HashMap<String, f64>) -> Result<Vec<TurnIn>, String> {
    let queue_v = arr_field(r, "queue", "/router")?;
    let mut queue: Vec<TurnIn> = Vec::with_capacity(queue_v.len());
    for (i, turn) in queue_v.iter().enumerate() {
        let ptr = format!("/router/queue/{i}");
        let t = turn
            .as_object()
            .ok_or_else(|| format!("{ptr}: the queue turn is not an object"))?;
        queue.push(TurnIn {
            model: str_field(t, "model", &ptr)?,
            at: num_field(t, "at", &ptr, floats)?,
            holds: bool_field(t, "holds", &ptr)?,
        });
    }
    Ok(queue)
}

/// The router's registry, when the input carries one.
fn parse_registry(r: &Map<String, Value>) -> Result<Option<Vec<RegistrySlot>>, String> {
    let Some(v) = r.get("registry") else {
        return Ok(None);
    };
    let items = v
        .as_array()
        .ok_or_else(|| "/router/registry: expected an array".to_string())?;
    let mut slots = Vec::with_capacity(items.len());
    for (i, sd) in items.iter().enumerate() {
        let ptr = format!("/router/registry/{i}");
        let o = sd
            .as_object()
            .ok_or_else(|| format!("{ptr}: the registry slot is not an object"))?;
        let state = str_field(o, "state", &ptr)?;
        if state != "starting" && state != "ready" && state != "failed" {
            return Err(format!("{ptr}/state: expected starting, ready or failed"));
        }
        // the Slot carries the file's name too; no path here reads it
        let _ = str_field(o, "file", &ptr)?;
        slots.push(RegistrySlot {
            name: str_field(o, "name", &ptr)?,
            state,
            error: match o.get("error") {
                None | Some(Value::Null) => None,
                Some(v) => Some(
                    v.as_str()
                        .ok_or_else(|| format!("{ptr}/error: expected a string or null"))?
                        .to_string(),
                ),
            },
            max_context: match o.get("max_context") {
                None => 0,
                Some(v) => val_int(v).ok_or_else(|| format!("{ptr}/max_context: expected an integer"))?,
            },
            model: match o.get("model") {
                None | Some(Value::Null) => None,
                Some(v) => Some(
                    v.as_str()
                        .ok_or_else(|| format!("{ptr}/model: expected a string"))?
                        .to_string(),
                ),
            },
        });
    }
    Ok(Some(slots))
}

/// The router's `errors` and `cache` fixture inputs, as parsed: the error
/// reasons by model, and the parked MiB by model when there is a cache.
type ErrorsCache = (Vec<(String, String)>, Option<Vec<(String, i64)>>);

/// The router's `errors` and `cache` fixture inputs.
fn parse_errors_cache(r: &Map<String, Value>) -> Result<ErrorsCache, String> {
    let errors = match r.get("errors") {
        None | Some(Value::Null) => Vec::new(),
        Some(v) => {
            let map = v
                .as_object()
                .ok_or_else(|| "/router/errors: expected an object".to_string())?;
            let mut errors = Vec::new();
            for (model, why) in map {
                errors.push((
                    model.clone(),
                    why.as_str()
                        .ok_or_else(|| format!("/router/errors/{model}: expected a string"))?
                        .to_string(),
                ));
            }
            errors
        }
    };
    let cache = match r.get("cache") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let map = v
                .as_object()
                .ok_or_else(|| "/router/cache: expected an object".to_string())?;
            let mut cache = Vec::new();
            for (model, mib) in map {
                cache.push((
                    model.clone(),
                    val_int(mib).ok_or_else(|| format!("/router/cache/{model}: expected an integer"))?,
                ));
            }
            Some(cache)
        }
    };
    Ok((errors, cache))
}

/// The best gate's arithmetic on one history record: Python raises where a
/// truthy string meets a comparison or a subtraction (basalt @ 0db0a4faa
/// `serve/service.py` 1275-1286), so a record carrying one is an error
/// naming the field - the gates mirror `_note_best`'s short-circuits.
fn check_best_record(rec: &Map<String, Value>, rptr: &str) -> Result<(), String> {
    let stringy = |v: Option<&Value>| matches!(v, Some(Value::String(s)) if !s.is_empty());
    let out = rec.get("output_tokens");
    if stringy(out) {
        return Err(format!("{rptr}/output_tokens: Python would raise on this value"));
    }
    for field in ["prompt_tokens", "reused"] {
        if stringy(rec.get(field)) {
            return Err(format!("{rptr}/{field}: Python would raise on this value"));
        }
    }
    let read = or_int(rec.get("prompt_tokens")).wrapping_sub(or_int(rec.get("reused")));
    if read >= BEST_MIN_READ && stringy(rec.get("prompt_ms")) {
        return Err(format!("{rptr}/prompt_ms: Python would raise on this value"));
    }
    if or_int(out) >= BEST_MIN_OUT && stringy(rec.get("decode_tok_s")) {
        return Err(format!("{rptr}/decode_tok_s: Python would raise on this value"));
    }
    Ok(())
}

/// The prom snapshot's pooled sums: Python's `sum(x.get(k, 0) ...)` raises
/// on a value that is not a number (basalt @ 0db0a4faa `serve/router.py`
/// 826-829), so a present non-number is an error naming the field.
fn check_prom_sums(prom: &Value, pointer: &str) -> Result<(), String> {
    if let Some(lookups) = prom.get("expert_lookups").and_then(Value::as_object) {
        for tier in ["vram", "peer", "ram", "ssd"] {
            if let Some(v) = lookups.get(tier) {
                if !v.is_number() && !v.is_boolean() {
                    return Err(format!("{pointer}/prom/expert_lookups/{tier}: expected a number"));
                }
            }
        }
    }
    Ok(())
}

/// The conversation totals' pooled sums: the same `sum(x.get(k, 0) ...)`
/// read (basalt @ 0db0a4faa `serve/router.py` 837-842).
fn check_conversation_totals(ct: &Value, cptr: &str) -> Result<(), String> {
    if let Some(obj) = ct.as_object() {
        for key in ["restores", "restored_tokens", "restored_ms"] {
            if let Some(v) = obj.get(key) {
                if !v.is_number() && !v.is_boolean() {
                    return Err(format!("{cptr}/{key}: expected a number"));
                }
            }
        }
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------ the assembler

/// One assembled document: the non-finite floats it records, in document
/// order.
struct Assembler<'a> {
    floats: &'a HashMap<String, f64>,
    nonfinite: Vec<(String, f64)>,
}

impl Assembler<'_> {
    /// Deep-copy `v` from its input pointer to its output pointer, recording
    /// every `floats` hole that survives as `(output pointer, float)`.
    fn carry(&mut self, v: &Value, in_ptr: &str, out_ptr: &str) -> Value {
        match v {
            Value::Null => {
                if let Some(f) = self.floats.get(in_ptr) {
                    self.nonfinite.push((out_ptr.to_string(), *f));
                }
                Value::Null
            }
            Value::Bool(b) => Value::Bool(*b),
            Value::Number(n) => Value::Number(n.clone()),
            Value::String(s) => Value::String(s.clone()),
            Value::Array(items) => Value::Array(
                items
                    .iter()
                    .enumerate()
                    .map(|(i, item)| self.carry(item, &format!("{in_ptr}/{i}"), &format!("{out_ptr}/{i}")))
                    .collect(),
            ),
            Value::Object(map) => {
                let mut out = Map::with_capacity(map.len());
                for (key, value) in map {
                    let segment = rfc6901(key);
                    let child = self.carry(value, &format!("{in_ptr}/{segment}"), &format!("{out_ptr}/{segment}"));
                    out.insert(key.clone(), child);
                }
                Value::Object(out)
            }
        }
    }

    /// The port assigns to an output key after a carry wrote a hole there:
    /// the carry is not the last writer, so every record at that key is
    /// out - the finished value at the key is the port's, not the input's
    /// hole, and the record's float is stale.
    fn overwrite(&mut self, out_ptr: &str) {
        self.nonfinite.retain(|(pointer, _)| pointer != out_ptr);
    }

    /// Insert a float: `null` at a non-finite `v`, with the pointer
    /// recorded.
    fn put_float(&mut self, map: &mut Map<String, Value>, key: &str, pointer: &str, v: f64) {
        if v.is_finite() {
            map.insert(key.to_string(), Value::from(v));
        } else {
            map.insert(key.to_string(), Value::Null);
            self.nonfinite.push((pointer.to_string(), v));
        }
    }

    /// The document is whole: keep only the recorded pointers that still
    /// hold `null` in the finished value (a hole the port popped or
    /// replaced is not in Python's output either), in the document's own
    /// order - the order `json.dumps` writes the `NaN`/`Infinity` tokens.
    fn finish(self, root: &Value) -> Vec<(String, f64)> {
        let mut order: HashMap<String, usize> = HashMap::new();
        let mut next = 0usize;
        number_nulls(root, "", &mut order, &mut next);
        let mut kept: Vec<(String, f64)> = self
            .nonfinite
            .into_iter()
            .filter(|(pointer, _)| root.pointer(pointer) == Some(&Value::Null))
            .collect();
        kept.sort_by_key(|(pointer, _)| order.get(pointer).copied().unwrap_or(usize::MAX));
        kept
    }
}

/// Number every `null` leaf of the document in the order `json.dumps`
/// writes it, by its RFC 6901 pointer.
fn number_nulls(v: &Value, pointer: &str, order: &mut HashMap<String, usize>, next: &mut usize) {
    match v {
        Value::Null => {
            order.insert(pointer.to_string(), *next);
            *next += 1;
        }
        Value::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                number_nulls(item, &format!("{pointer}/{i}"), order, next);
            }
        }
        Value::Object(map) => {
            for (key, value) in map {
                number_nulls(value, &format!("{pointer}/{}", rfc6901(key)), order, next);
            }
        }
        Value::Bool(_) | Value::Number(_) | Value::String(_) => {}
    }
}

/// The metrics dict for prom: the JSON value with the non-finite floats
/// back as the strings Python's `float()` reads (`"NaN"`, `"Infinity"`,
/// `"-Infinity"`) - `serde_json` carries no NaN, and the TM3 corpus rides
/// them the same way.
fn prom_value(json: &MetricsJson) -> Value {
    let mut value = json.value.clone();
    for (pointer, f) in &json.nonfinite {
        let token = if f.is_nan() {
            "NaN"
        } else if *f > 0.0 {
            "Infinity"
        } else {
            "-Infinity"
        };
        let segments: Vec<String> = pointer
            .split('/')
            .skip(1)
            .map(|part| part.replace("~1", "/").replace("~0", "~"))
            .collect();
        set_at(&mut value, &segments, token);
    }
    value
}

/// Set the string `token` at the pointer's location (the segments already
/// unescaped); false when the pointer does not resolve - the document always
/// does, and a miss changes nothing.
fn set_at(value: &mut Value, segments: &[String], token: &str) -> bool {
    let Some((head, tail)) = segments.split_first() else {
        return false;
    };
    match value {
        Value::Object(map) => match map.get_mut(head) {
            Some(child) if tail.is_empty() => {
                *child = Value::String(token.to_string());
                true
            }
            Some(child) => set_at(child, tail, token),
            None => false,
        },
        Value::Array(items) => match head.parse::<usize>() {
            Ok(index) => match items.get_mut(index) {
                Some(child) if tail.is_empty() => {
                    *child = Value::String(token.to_string());
                    true
                }
                Some(child) => set_at(child, tail, token),
                None => false,
            },
            Err(_) => false,
        },
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => false,
    }
}

// ------------------------------------------------------------------------------------------------ the assembly

/// EU5 step A: the `rollback_signals` top level of `/metrics` - one entry
/// per Basalt model that means "roll back now", sorted by model name, a
/// model with both reasons getting two entries, `boot_failed` first:
/// `{"model", "reason", "detail", "engine_bin"}`.
///
/// The list is global: every per-model `/metrics` answer carries the
/// same list (built from the whole input, never narrowed to the named
/// model), and `GET /v1/rollback_signals` answers the same list alone.
///
/// `boot_failed` is sticky until the model loads successfully: a failed
/// registry slot carrying an error (a model refused at the start-up
/// checks), or a non-empty `router.errors` entry. The router keeps
/// `core.errors` from the first failed load of any replica until a
/// load succeeds (`load_answered`), and the live writer carries it
/// through `ModelStatus::last_load_error` regardless of the status
/// word, so a model retrying (loading) or a pool with another replica
/// up keeps its `boot_failed` entry; only a successful load after the
/// failure removes the entry and clears the signal. `not_understood`
/// is the engine block's counters (summed over replicas by the live
/// writer) adding to more than zero. A model is Basalt when its engine
/// block's `backend` word is `"basalt"` - the kind every configured
/// model carries, refused or not - never from the optional engine
/// words (`engine_bin`, `not_understood`, `flags_checked`), which a
/// refused model never gets; the generic adapter (`"openai_child"`)
/// never appears.
pub fn rollback_signals(input: &MetricsInput) -> Value {
    let mut by_model: Vec<&ServiceIn> = input.services.iter().collect();
    by_model.sort_by(|a, b| a.model.cmp(&b.model));
    let mut signals: Vec<Value> = Vec::new();
    for svc in by_model {
        if svc.engine.backend.as_deref() != Some("basalt") {
            continue;
        }
        let engine_bin = svc
            .engine
            .engine_bin
            .as_ref()
            .map_or(Value::Null, |bin| Value::from(bin.clone()));
        let entry = |reason: &str, detail: String| {
            let mut row = Map::new();
            row.insert("model".to_string(), Value::from(svc.model.clone()));
            row.insert("reason".to_string(), Value::from(reason));
            row.insert("detail".to_string(), Value::from(detail));
            row.insert("engine_bin".to_string(), engine_bin.clone());
            Value::Object(row)
        };
        // boot_failed: a failed registry slot's error, else the sticky
        // `router.errors` entry - kept while the model retries or while
        // another replica is up, cleared only when a load succeeds after
        // the failure (see the doc comment). No loading/loaded check:
        // the entry's presence in the input is the stickiness.
        let boot_failed: Option<String> = match input.router.registry.as_ref() {
            Some(slots) => slots
                .iter()
                .find(|slot| slot.name == svc.model && slot.state == "failed")
                .and_then(|slot| slot.error.clone()),
            None => None,
        }
        .or_else(|| {
            input
                .router
                .errors
                .iter()
                .find(|(m, _)| m == &svc.model)
                .and_then(|(_, why)| (!why.is_empty()).then(|| why.clone()))
        });
        if let Some(detail) = boot_failed {
            signals.push(entry("boot_failed", detail));
        }
        // not_understood: the counters adding to more than zero.
        if let Some(pair) = &svc.engine.not_understood {
            let counters = pair.as_object();
            let malformed = counters.and_then(|o| o.get("malformed")).and_then(val_int).unwrap_or(0);
            let unknown_word = counters
                .and_then(|o| o.get("unknown_word"))
                .and_then(val_int)
                .unwrap_or(0);
            if malformed + unknown_word > 0 {
                signals.push(entry(
                    "not_understood",
                    format!("malformed {malformed}, unknown_word {unknown_word}"),
                ));
            }
        }
    }
    Value::Array(signals)
}

/// `Router.metrics(r, svc, include_slots=..., model_queue=...)` for the
/// service at `index`: `Service.metrics`, the pool merge, the router queue's
/// waiting turns, then `models`/`swap`/`startup`.
/// Basalt: `serve/router.py` 793-817.
fn router_metrics(
    asm: &mut Assembler,
    input: &MetricsInput,
    index: usize,
    query: MetricsQuery,
) -> Result<Value, String> {
    let svc = &input.services[index];
    let in_ptr = format!("/services/{index}");
    let mut m = match service_metrics(asm, svc, &in_ptr, input.now, query) {
        Value::Object(map) => map,
        other @ (Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) | Value::Array(_)) => {
            let mut map = Map::new();
            map.insert("value".to_string(), other);
            map
        }
    };
    // the pool merge (basalt @ 0db0a4faa serve/router.py 800-809)
    if let Some((_, reps)) = pool_of(input, &svc.model) {
        pool_merge(asm, input, svc, reps, &mut m);
    }
    // The combined branch (basalt v0.10.0 `serve/router_status.py::RouterStatus.metrics`):
    // right after the pool merge and before the router queue's waiting rows.
    // Loaded services in input order (pool replicas are in
    // `router.replicas`, not `services`). `ServiceIn.live_reqs` is a
    // `Vec<Value>` whose entries are JSON objects (validated in
    // `parse_service`), mapped to `RunStateIn`'s `Vec<Map>` by keeping each
    // object's map; `prefill_tok_s_mean` is the engine figure
    // (`EngineIn.prefill_tok_s_mean`).
    if query.combined {
        // The loaded services in input order: pool replicas live in
        // `input.router.replicas` (never in `input.services`), so they
        // are not separate entries - they ride inside their lead's
        // `replicas` via `replica_of`, in `router.pools` order.
        let active: Vec<CombinedModel> = input
            .services
            .iter()
            .filter(|s| s.loaded)
            .map(|s| {
                let run_state_in = |rep: &ServiceIn| RunStateIn {
                    status: rep.status.as_object().cloned().unwrap_or_default(),
                    live_reqs: rep
                        .live_reqs
                        .iter()
                        .filter_map(|req| req.as_object().cloned())
                        .collect(),
                    loading: rep.loading,
                    loaded: rep.loaded,
                    asleep: rep.asleep,
                    tok_s: rep.tok_s,
                    prefill_tok_s_mean: rep.engine.prefill_tok_s_mean,
                };
                let replicas: Vec<RunStateIn> = pool_of(input, &s.model)
                    .map(|(_, reps)| {
                        reps.iter()
                            .filter_map(|rep_model| replica_of(input, rep_model).map(|(rep, _)| run_state_in(rep)))
                            .collect()
                    })
                    .unwrap_or_default();
                CombinedModel {
                    model: s.model.clone(),
                    run: run_state_in(s),
                    replicas,
                    history: s.history.clone(),
                }
            })
            .collect();
        combined::apply_combined(&mut m, &svc.model, input.router.max_loaded, &active, input.now);
    }
    let waiting = waiting_rows(input, svc, query);
    merge_waiting(&mut m, waiting);
    // models, swap, startup (basalt @ 0db0a4faa serve/router.py 816-817)
    m.insert("models".to_string(), models_array(input)?);
    m.insert("swap".to_string(), input.router.swap.clone());
    if let Some(reg) = &input.router.registry {
        m.insert("startup".to_string(), registry_status(reg, input.router.registry_done));
    }
    // EU5 step A: always present, empty when all is well.
    m.insert("rollback_signals".to_string(), rollback_signals(input));
    // `RouterStatus.extra_fields` (basalt v0.10.0 `serve/router.py`):
    // `loaded_models` last, only when `max_loaded > 1`. Python lists
    // `Router.active` least-recently-used first (moved to the end per
    // granted turn); Flowtilla keeps residents in load order (design
    // rule T12), so this is the loaded `input.services` order - the
    // combined branch's active order - a documented deviation.
    if input.router.max_loaded > 1 {
        let loaded: Vec<Value> = input
            .services
            .iter()
            .filter(|s| s.loaded)
            .map(|s| Value::String(s.model.clone()))
            .collect();
        m.insert("loaded_models".to_string(), Value::Array(loaded));
    }
    Ok(Value::Object(m))
}

/// One member of the pool merge: its live block and the non-finite floats
/// its live block holds, as the floats the merge carries - the `/live/`
/// pointer's tail (a `null` hole's stand-in) by the key it lands at.
struct PoolMember {
    gpu: i64,
    live: Value,
    floats: HashMap<String, f64>,
}

/// The `/live/` records of one assembler's list, as `(tail, float)` with
/// the tail the record's pointer has after `/live`.
fn live_records(records: &[(String, f64)]) -> HashMap<String, f64> {
    let mut floats = HashMap::new();
    for (pointer, f) in records {
        if let Some(tail) = pointer.strip_prefix("/live/") {
            floats.insert(tail.to_string(), *f);
        }
    }
    floats
}

/// The members of the pool merge: the lead service's own live block and
/// each replica's `r.metrics()` live block, with the floats each carries.
fn pool_members(
    asm: &mut Assembler,
    input: &MetricsInput,
    svc: &ServiceIn,
    reps: &[String],
    m: &Map<String, Value>,
) -> Vec<PoolMember> {
    let mut members: Vec<PoolMember> = Vec::new();
    let lead_live = m.get("live").cloned().unwrap_or(Value::Null);
    members.push(PoolMember {
        gpu: svc.gpu_index,
        live: lead_live.clone(),
        floats: live_records(&asm.nonfinite),
    });
    for rep_model in reps {
        if let Some((rep, rptr)) = replica_of(input, rep_model) {
            // the replicas answer `r.metrics()` bare: no slots, no model_queue
            let mut rep_asm = Assembler {
                floats: asm.floats,
                nonfinite: Vec::new(),
            };
            let rv = service_metrics(&mut rep_asm, rep, &rptr, input.now, MetricsQuery::default());
            let live = rv
                .as_object()
                .and_then(|o| o.get("live"))
                .cloned()
                .unwrap_or(Value::Null);
            members.push(PoolMember {
                gpu: rep.gpu_index,
                live,
                floats: live_records(&rep_asm.nonfinite),
            });
        }
    }
    members
}

/// The pool merge of one service: the replicas' metrics, the `replicas`
/// rows, the lead state, the summed queued, the merged queue and the summed
/// `tok_s`. Basalt: `serve/router.py` 800-809. The members' floats ride the
/// merge as floats: a `null` hole of a member is the float it stands for,
/// recorded at the pointer it lands at in the finished document - the
/// replica's own list is kept, not dropped, and a record the merge
/// overwrites or moves is dropped or re-keyed.
fn pool_merge(asm: &mut Assembler, input: &MetricsInput, svc: &ServiceIn, reps: &[String], m: &mut Map<String, Value>) {
    let members = pool_members(asm, input, svc, reps, m);
    // m = {**m, "live": dict(m["live"])}
    let live_copy = m.get("live").and_then(Value::as_object).cloned().unwrap_or_default();
    m.insert("live".to_string(), Value::Object(live_copy));
    let mut rows: Vec<Value> = Vec::with_capacity(members.len());
    for (i, member) in members.iter().enumerate() {
        let live_obj = member.live.as_object();
        let mut row = Map::new();
        row.insert("gpu".to_string(), Value::from(member.gpu));
        for key in ["state", "queued", "tok_s", "load"] {
            let value = live_obj.and_then(|o| o.get(key)).cloned().unwrap_or(Value::Null);
            match member.floats.get(key) {
                Some(f) if value.is_null() => {
                    asm.put_float(&mut row, key, &format!("/replicas/{i}/{key}"), *f);
                }
                _ => {
                    row.insert(key.to_string(), value);
                }
            }
        }
        rows.push(Value::Object(row));
    }
    m.insert("replicas".to_string(), Value::Array(rows));
    // the lead: the first live with the lowest state rank
    let mut lead_idx = 0usize;
    let mut lead_rank = state_rank(&members[0].live);
    for (i, member) in members.iter().enumerate().skip(1) {
        let rank = state_rank(&member.live);
        if rank < lead_rank {
            lead_rank = rank;
            lead_idx = i;
        }
    }
    let lead_live = members[lead_idx].live.as_object().cloned().unwrap_or_default();
    let Some(m_live) = m.get_mut("live").and_then(Value::as_object_mut) else {
        return;
    };
    // m["live"].update(lead): every /live/ key is overwritten, so the
    // records the lead service's own assembly left under /live/ are out and
    // the winner's floats take their place at the pointers they land at
    asm.nonfinite.retain(|(pointer, _)| !pointer.starts_with("/live/"));
    for (tail, f) in &members[lead_idx].floats {
        asm.nonfinite.push((format!("/live/{tail}"), *f));
    }
    for (key, value) in lead_live {
        m_live.insert(key, value);
    }
    // m["live"]["queued"] = sum(r["queued"] for r in live)
    pool_queued(asm, &members, m_live);
    let mut queue_arr: Vec<Value> = Vec::new();
    for member in &members {
        if let Some(arr) = member
            .live
            .as_object()
            .and_then(|o| o.get("queue"))
            .and_then(Value::as_array)
        {
            queue_arr.extend(arr.iter().cloned());
        }
    }
    m_live.insert("queue".to_string(), Value::Array(queue_arr));
    // m["live"]["tok_s"] = round(sum(rates), 1) if rates else None: the
    // rates keep the floats (a NaN hole is a rate, not a missing one)
    let mut rates: Vec<PyNum> = Vec::new();
    for member in &members {
        match member.live.as_object().and_then(|o| o.get("tok_s")) {
            Some(t) if t.is_null() => {
                if let Some(f) = member.floats.get("tok_s") {
                    rates.push(PyNum::Float(*f));
                }
            }
            Some(t) => {
                if let Some(n) = PyNum::of(t) {
                    rates.push(n);
                }
            }
            None => {}
        }
    }
    asm.nonfinite.retain(|(pointer, _)| pointer != "/live/tok_s");
    if rates.is_empty() {
        m_live.insert("tok_s".to_string(), Value::Null);
    } else {
        // round(sum(rates), 1): Python's round of an int is that int
        match py_sum(&rates) {
            Some(PyNum::Int(i)) => {
                m_live.insert("tok_s".to_string(), Value::from(i));
            }
            Some(PyNum::Float(f)) => asm.put_float(m_live, "tok_s", "/live/tok_s", py_round1(f)),
            // an int total beyond i64: Python's exact big int has no JSON number here
            None => {
                m_live.insert("tok_s".to_string(), Value::Null);
            }
        }
    }
}

/// `m["live"]["queued"] = sum(r["queued"] for r in live)` through
/// [`py_sum`]: ints stay ints, a float keeps the int addends (lead 3 plus a
/// replica's 1.0 is 4.0), a NaN hole sums to NaN. A member without a number
/// counts as 0.0 (Python would raise); an int total beyond `i64` is `null`
/// (Python's exact big int has no JSON number here).
fn pool_queued(asm: &mut Assembler, members: &[PoolMember], m_live: &mut Map<String, Value>) {
    let mut items: Vec<PyNum> = Vec::with_capacity(members.len());
    for member in members {
        match member
            .live
            .as_object()
            .and_then(|o| o.get("queued"))
            .and_then(PyNum::of)
        {
            Some(n) => items.push(n),
            None => items.push(PyNum::Float(member.floats.get("queued").copied().unwrap_or(0.0))),
        }
    }
    asm.nonfinite.retain(|(pointer, _)| pointer != "/live/queued");
    match py_sum(&items) {
        Some(PyNum::Int(i)) => {
            m_live.insert("queued".to_string(), Value::from(i));
        }
        Some(PyNum::Float(f)) => asm.put_float(m_live, "queued", "/live/queued", f),
        None => {
            m_live.insert("queued".to_string(), Value::Null);
        }
    }
}

/// The router queue's waiting turns: the held ones, only this model's when
/// `model_queue`. Basalt: `serve/router.py` 810-815.
fn waiting_rows(input: &MetricsInput, svc: &ServiceIn, query: MetricsQuery) -> Vec<Value> {
    let mut waiting: Vec<Value> = Vec::new();
    for turn in &input.router.queue {
        if !turn.holds {
            continue;
        }
        if query.model_queue && turn.model != svc.model {
            continue;
        }
        let mut row = Map::new();
        row.insert("api".to_string(), Value::Null);
        row.insert("model".to_string(), Value::from(turn.model.clone()));
        row.insert("prompt_tokens".to_string(), Value::Null);
        row.insert("waited_s".to_string(), Value::from(py_round1(input.now - turn.at)));
        waiting.push(Value::Object(row));
    }
    waiting
}

/// The waiting turns join the live block: the queued count grows, the queue
/// appends. Basalt: `serve/router.py` 814-815.
fn merge_waiting(m: &mut Map<String, Value>, waiting: Vec<Value>) {
    let Some(m_live) = m.get_mut("live").and_then(Value::as_object_mut) else {
        return;
    };
    // m["live"]["queued"] += len(waiting): a NaN hole stays NaN (Python's
    // NaN + n is NaN, and the record stands); the count adds keeping the
    // kind Python's `+=` keeps - a float stays a float (2.5 + 1 = 3.5,
    // 2.0 + 1 = 3.0), an int (and a bool, which IS an int) stays an int;
    // the int add is checked - Python's ints never overflow, these must not
    // panic
    let hole = matches!(m_live.get("queued"), Some(Value::Null));
    if !hole {
        let add = i64::try_from(waiting.len()).unwrap_or(0);
        let queued = match m_live.get("queued") {
            Some(v) if v.is_number() && !is_int_value(v) => Value::from(v.as_f64().unwrap_or(0.0) + int_as_f64(add)),
            _ => {
                let base = or_int(m_live.get("queued"));
                match base.checked_add(add) {
                    Some(sum) => Value::from(sum),
                    None => Value::from(int_as_f64(base) + int_as_f64(add)),
                }
            }
        };
        m_live.insert("queued".to_string(), queued);
    }
    let mut queue_arr = m_live
        .get("queue")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    queue_arr.extend(waiting);
    m_live.insert("queue".to_string(), Value::Array(queue_arr));
}

/// `Service.metrics`: the state chain, the slots, the engine block, the
/// requests, the best, the totals with cost, the conversation and the
/// hardware blocks. Basalt: `serve/service.py` 1196-1251.
fn service_metrics(asm: &mut Assembler, svc: &ServiceIn, in_ptr: &str, now: f64, query: MetricsQuery) -> Value {
    let s = merged_status(svc);
    let busy = truthy(s.get("busy"));
    let decoding = decoding_live(svc);
    let state = state_chain(svc, busy, decoding, &s);
    let totals = totals_block(asm, svc, in_ptr);
    let live = live_block(asm, svc, in_ptr, busy, state, &s, now);
    let (engine, cards, l3, info) = engine_block(asm, svc, in_ptr);
    let requests = requests_of(asm, svc, in_ptr);
    let best = best_of(svc);
    // the telemetry snapshot, or the no-attribute fallback (service.py 1240-1241)
    let (tel_now, tel_history, tel_static) = telemetry_of(svc);
    let hardware = hardware_view(
        asm,
        &tel_now,
        &tel_static,
        &info,
        &cards,
        &l3,
        &format!("{in_ptr}/telemetry/now"),
    );
    let hardware_static = asm.carry(&tel_static, &format!("{in_ptr}/telemetry/static"), "/hardware_static");
    let history = asm.carry(&tel_history, &format!("{in_ptr}/telemetry/history"), "/history");
    // the document, in Python's key order (service.py 1243-1251); the
    // console's expert_map/gaps when the input carries them, null when it
    // carries none (the stub's console answers None from both)
    let mut doc = Map::new();
    if query.include_slots {
        let rows = if svc.loaded {
            svc.slot_rows.clone()
        } else {
            Value::Array(Vec::new())
        };
        doc.insert("slots".to_string(), rows);
    }
    doc.insert("engine".to_string(), engine);
    doc.insert("live".to_string(), Value::Object(live));
    doc.insert("requests".to_string(), Value::Array(requests));
    doc.insert("best".to_string(), best);
    doc.insert(
        "experts_map".to_string(),
        match &svc.experts_map {
            Some(v) => asm.carry(v, &format!("{in_ptr}/experts_map"), "/experts_map"),
            None => Value::Null,
        },
    );
    doc.insert(
        "gaps".to_string(),
        match &svc.gaps {
            Some(v) => asm.carry(v, &format!("{in_ptr}/gaps"), "/gaps"),
            None => Value::Null,
        },
    );
    doc.insert("totals".to_string(), Value::Object(totals));
    doc.insert(
        "conversation".to_string(),
        asm.carry(
            &svc.engine.conversation,
            &format!("{in_ptr}/engine/conversation"),
            "/conversation",
        ),
    );
    doc.insert("hardware".to_string(), hardware);
    doc.insert("hardware_static".to_string(), hardware_static);
    doc.insert("history".to_string(), history);
    Value::Object(doc)
}

/// `s = dict(status)` merged with the newest `live_req`, `queued` from the
/// status. Basalt: `serve/service.py` 1199-1202.
fn merged_status(svc: &ServiceIn) -> Map<String, Value> {
    let status_map = svc.status.as_object().cloned().unwrap_or_default();
    let mut s = status_map.clone();
    if let Some(last) = svc.live_reqs.last().and_then(Value::as_object) {
        for (key, value) in last {
            s.insert(key.clone(), value.clone());
        }
    }
    let queued = match status_map.get("queued") {
        Some(v) => v.clone(),
        None => Value::from(0),
    };
    s.insert("queued".to_string(), queued);
    s
}

/// parallel: generating while any slot decodes, though the newest request
/// may still wait or read. Basalt: `serve/service.py` 1204-1205.
fn decoding_live(svc: &ServiceIn) -> bool {
    svc.live_reqs.iter().any(|req| {
        req.as_object()
            .and_then(|o| o.get("first_token"))
            .is_some_and(|v| !v.is_null())
    })
}

/// The state chain. Basalt: `serve/service.py` 1210-1222.
fn state_chain(svc: &ServiceIn, busy: bool, decoding: bool, s: &Map<String, Value>) -> &'static str {
    let no_first_token = matches!(s.get("first_token"), None | Some(Value::Null));
    if svc.loading {
        "loading"
    } else if busy && no_first_token && !decoding {
        "reading"
    } else if busy {
        "generating"
    } else if !svc.loaded {
        "unloaded"
    } else if svc.asleep {
        "asleep"
    } else {
        "idle"
    }
}

/// The totals with the prices. Basalt: `serve/service.py` 1206-1209,
/// basalt @ 0db0a4faa `serve/totals.py` 122-132. The accounting's totals
/// carry their holes to the pointers they land at.
fn totals_block(asm: &mut Assembler, svc: &ServiceIn, in_ptr: &str) -> Map<String, Value> {
    let mut totals = Map::new();
    totals.insert("since".to_string(), Value::from(py_int_of(svc.accounting.started_at)));
    totals.insert("requests".to_string(), Value::from(svc.accounting.requests_done));
    if let Some(t) = svc.accounting.totals.as_object() {
        for (key, value) in t {
            let segment = rfc6901(key);
            let carried = asm.carry(
                value,
                &format!("{in_ptr}/accounting/totals/{segment}"),
                &format!("/totals/{segment}"),
            );
            totals.insert(key.clone(), carried);
        }
    }
    let acc = &svc.accounting;
    totals::totals_with_cost(
        &mut totals,
        acc.cost_in.as_ref().and_then(Value::as_f64),
        acc.cost_out.as_ref().and_then(Value::as_f64),
        acc.cost_write.as_ref().and_then(Value::as_f64),
        acc.cost_hit.as_ref().and_then(Value::as_f64),
    );
    // Python keeps the input's own int/float in the four price keys
    // (basalt @ 0db0a4faa serve/totals.py 124-127): `plain = in or 0`, and a
    // cache rate rides through unless it is None; the keys already exist, so
    // the inserts update them in place.
    let plain = price_or_zero(acc.cost_in.as_ref());
    totals.insert("cost_input_per_million".to_string(), plain.clone());
    totals.insert(
        "cost_output_per_million".to_string(),
        price_or_zero(acc.cost_out.as_ref()),
    );
    totals.insert(
        "cost_cache_write_per_million".to_string(),
        match &acc.cost_write {
            None => plain.clone(),
            Some(v) => v.clone(),
        },
    );
    totals.insert(
        "cost_cache_hit_per_million".to_string(),
        match &acc.cost_hit {
            None => plain.clone(),
            Some(v) => v.clone(),
        },
    );
    totals
}

/// The live block. Basalt: `serve/service.py` 1224-1231. The slot stats and
/// the load progress carry their holes to the pointers they land at; the
/// `queued` count - the slot stats' `queue_depth` at its second pointer -
/// reads the overlay the way `num_field` does.
fn live_block(
    asm: &mut Assembler,
    svc: &ServiceIn,
    in_ptr: &str,
    busy: bool,
    state: &str,
    s: &Map<String, Value>,
    now: f64,
) -> Map<String, Value> {
    let slots = asm.carry(&svc.slot_stats, &format!("{in_ptr}/slot_stats"), "/live/slots");
    let mut live = Map::new();
    live.insert("state".to_string(), Value::from(state));
    live.insert(
        "load".to_string(),
        asm.carry(&svc.load_progress, &format!("{in_ptr}/load_progress"), "/live/load"),
    );
    let qd_hole = asm.floats.get(&format!("{in_ptr}/slot_stats/queue_depth")).copied();
    match qd_hole {
        Some(f) => asm.put_float(&mut live, "queued", "/live/queued", f),
        None => {
            live.insert(
                "queued".to_string(),
                slots
                    .as_object()
                    .and_then(|o| o.get("queue_depth"))
                    .cloned()
                    .unwrap_or(Value::Null),
            );
        }
    }
    live.insert("slots".to_string(), slots.clone());
    live.insert("queue".to_string(), svc.slot_queue.clone());
    live.insert(
        "prompt_tokens".to_string(),
        if busy {
            s.get("prompt_tokens").cloned().unwrap_or(Value::Null)
        } else {
            Value::Null
        },
    );
    live.insert(
        "generated".to_string(),
        if busy {
            s.get("generated").cloned().unwrap_or(Value::Null)
        } else {
            Value::Null
        },
    );
    let elapsed_s = if busy && truthy(s.get("started")) {
        let started = s.get("started").and_then(Value::as_f64).unwrap_or(0.0);
        Value::from(py_round1(now - started))
    } else {
        Value::Null
    };
    live.insert("elapsed_s".to_string(), elapsed_s);
    if state == "generating" {
        asm.put_float(&mut live, "tok_s", "/live/tok_s", py_round1(svc.tok_s));
    } else {
        live.insert("tok_s".to_string(), Value::Null);
    }
    live.insert(
        "phase".to_string(),
        if busy {
            s.get("phase").cloned().unwrap_or(Value::Null)
        } else {
            Value::Null
        },
    );
    match (busy, svc.engine.prefill_tok_s_mean) {
        (true, Some(f)) => {
            asm.put_float(&mut live, "prefill_tok_s_mean", "/live/prefill_tok_s_mean", f);
        }
        (true, None) | (false, _) => {
            live.insert("prefill_tok_s_mean".to_string(), Value::Null);
        }
    }
    live
}

fn carry_conversation_saves(asm: &mut Assembler, engine: &mut Map<String, Value>, svc: &ServiceIn, in_ptr: &str) {
    if let Some(saves) = &svc.engine.conversation_saves {
        engine.insert(
            "conversation_saves".to_string(),
            asm.carry(
                saves,
                &format!("{in_ptr}/engine/conversation_saves"),
                "/engine/conversation_saves",
            ),
        );
    }
}

/// The engine block: `spill_of` and `engine_facts` pop the INFO words from
/// the copy. Basalt: `serve/service.py` 1232-1238, 2670-2676; basalt @
/// 0db0a4faa `serve/engine/console.py` 342-354. Returns the block, the cards
/// and L3 groups, and the mutated INFO facts.
type EngineBlock = (Value, HashMap<String, CardIn>, Vec<Vec<i64>>, Map<String, Value>);

/// The engine block, its cards, its L3 groups and the mutated INFO facts.
fn engine_block(asm: &mut Assembler, svc: &ServiceIn, in_ptr: &str) -> EngineBlock {
    let mut info = svc.engine.info.as_object().cloned().unwrap_or_default();
    let experts_total = info.get("spill_total").cloned();
    let spill_experts = info.shift_remove("spill_experts");
    let spill_total = info.shift_remove("spill_total");
    let spill_bytes = info.shift_remove("spill_bytes");
    let spill = match &spill_experts {
        Some(v) if is_int_value(v) && val_int(v).is_some_and(|x| x > 0) => {
            let mut words = Map::new();
            words.insert(
                "experts".to_string(),
                asm.carry(
                    v,
                    &format!("{in_ptr}/engine/info/spill_experts"),
                    "/engine/spill/experts",
                ),
            );
            words.insert(
                "total".to_string(),
                asm.carry(
                    spill_total.as_ref().unwrap_or(&Value::Null),
                    &format!("{in_ptr}/engine/info/spill_total"),
                    "/engine/spill/total",
                ),
            );
            words.insert(
                "bytes".to_string(),
                asm.carry(
                    spill_bytes.as_ref().unwrap_or(&Value::Null),
                    &format!("{in_ptr}/engine/info/spill_bytes"),
                    "/engine/spill/bytes",
                ),
            );
            Value::Object(words)
        }
        _ => Value::Null,
    };
    let (cards, l3) = engine_facts(&mut info);
    let mut engine = Map::new();
    engine.insert("model".to_string(), Value::from(svc.model.clone()));
    engine.insert("max_context".to_string(), Value::from(ctx2_chain(svc)));
    for (key, value) in &info {
        let segment = rfc6901(key);
        let carried = asm.carry(
            value,
            &format!("{in_ptr}/engine/info/{segment}"),
            &format!("/engine/{segment}"),
        );
        engine.insert(key.clone(), carried);
    }
    engine.insert("spill".to_string(), spill);
    engine.insert(
        "expert_total".to_string(),
        match &experts_total {
            Some(v) if is_int_value(v) => v.clone(),
            _ => Value::Null,
        },
    );
    // EU2 step B: the engine-reply figures, carried whole when the input's engine
    // block carries them (a Flowtilla addition Python has no counterpart for).
    if let Some(pair) = &svc.engine.not_understood {
        engine.insert(
            "not_understood".to_string(),
            asm.carry(
                pair,
                &format!("{in_ptr}/engine/not_understood"),
                "/engine/not_understood",
            ),
        );
    }
    carry_conversation_saves(asm, &mut engine, svc, in_ptr);
    // EU2 PR2: the wire profile, carried whole when the input's engine block
    // carries it (a Flowtilla addition Python has no counterpart for).
    if let Some(profile) = &svc.engine.wire_profile {
        engine.insert(
            "wire_profile".to_string(),
            asm.carry(
                profile,
                &format!("{in_ptr}/engine/wire_profile"),
                "/engine/wire_profile",
            ),
        );
    }
    if svc.engine.allow_unverified_engine == Some(true) {
        engine.insert(
            "allow_unverified_engine".to_string(),
            asm.carry(
                &Value::from(true),
                &format!("{in_ptr}/engine/allow_unverified_engine"),
                "/engine/allow_unverified_engine",
            ),
        );
    }
    // EU3 step B, last so every existing key keeps its place and order:
    // Flowtilla's own word - the engine binary this model was launched with
    // (the per-model `engine-bin`); Python's engine block has no such key,
    // and a model whose facts hold none (the generic adapter's
    // OpenAI-compatible child) gets no key either.
    if let Some(engine_bin) = &svc.engine.engine_bin {
        engine.insert("engine_bin".to_string(), Value::from(engine_bin.clone()));
    }
    if svc.engine.flags_checked == Some(false) {
        engine.insert("flags_checked".to_string(), Value::from(false));
    }
    // Flowtilla's own word too, like `engine_bin`: the backend kind every
    // configured model carries (`"basalt"` / `"openai_child"`), so a page
    // names the engine without guessing; Python's engine block has no such
    // key, and an input without one (every corpus case) gets none.
    if let Some(backend) = &svc.engine.backend {
        engine.insert("backend".to_string(), Value::from(backend.clone()));
    }
    // the two keys the port stands over at their own output keys: any hole
    // the INFO carry recorded there is stale, the port is the last writer
    asm.overwrite("/engine/spill");
    asm.overwrite("/engine/expert_total");
    (Value::Object(engine), cards, l3, info)
}

/// The requests: newest first, `REQUESTS_SHOWN`, each record carried from
/// its history slot to the pointer it lands at. Basalt:
/// `serve/service.py` 1246.
fn requests_of(asm: &mut Assembler, svc: &ServiceIn, in_ptr: &str) -> Vec<Value> {
    let mut requests = svc.history.clone();
    requests.reverse();
    requests.truncate(REQUESTS_SHOWN);
    let history_len = svc.history.len();
    requests
        .into_iter()
        .enumerate()
        .map(|(j, rec)| {
            asm.carry(
                &rec,
                &format!("{in_ptr}/history/{}", history_len - 1 - j),
                &format!("/requests/{j}"),
            )
        })
        .collect()
}

/// The best of one service: the input's `best` when it carries one - the
/// `Service.best` dict as Python stores it (basalt @ 0db0a4faa
/// `serve/service.py` 248), used as it stands after `_drop_stale_best`
/// (service.py 1265-1270) against the engine's generation, the input's
/// `best_gen` being the generation the figures came from - or replayed from
/// the history when it carries none, the real `Service._note_best` once per
/// record, oldest first, under the generation best was last synced to, then
/// `Service._drop_stale_best` at the engine's generation. Basalt:
/// `serve/service.py` 1242-1243, 1265-1286.
fn best_of(svc: &ServiceIn) -> Value {
    if let Some(best) = &svc.best {
        if let Some(bg) = svc.best_gen {
            if svc.engine.gen != bg {
                return Value::Object(Map::new());
            }
        }
        return best.clone();
    }
    let mut best_gen = svc.best_gen.unwrap_or(svc.engine.gen);
    let mut gen = best_gen;
    let mut best: Map<String, Value> = Map::new();
    for (i, rec) in svc.history.iter().enumerate() {
        let Some(rec) = rec.as_object() else { continue };
        if let Some(gens) = &svc.history_gens {
            if let Some(&g) = gens.get(i) {
                gen = g;
            }
        }
        if gen != best_gen {
            best_gen = gen;
            best.clear();
        }
        note_best(&mut best, rec, out_tok_of(rec));
    }
    // metrics runs _drop_stale_best with the engine's generation
    if svc.engine.gen != best_gen {
        best.clear();
    }
    Value::Object(best)
}

/// The record's output count for the best-decode gate: `(r["output_tokens"]
/// or 0)`.
fn out_tok_of(rec: &Map<String, Value>) -> i64 {
    or_int(rec.get("output_tokens"))
}

/// One record noted into the best: the decode and the prefill rules. The
/// entry keeps the record's raw values - Python stores `r["decode_tok_s"]`
/// and `r["output_tokens"]` as they are, and the read is the int or the
/// float the two counts make. Basalt: `serve/service.py` 1274-1286.
fn note_best(best: &mut Map<String, Value>, rec: &Map<String, Value>, out_tok: i64) {
    let dec = rec.get("decode_tok_s");
    if out_tok >= BEST_MIN_OUT && truthy(dec) {
        if let Some(decv) = dec.and_then(Value::as_f64) {
            let cur = best_entry_tok_s(best, "decode");
            if decv > cur {
                let mut entry = Map::new();
                entry.insert("tok_s".to_string(), dec.cloned().unwrap_or(Value::Null));
                entry.insert("id".to_string(), rec.get("id").cloned().unwrap_or(Value::Null));
                entry.insert("time".to_string(), rec.get("time").cloned().unwrap_or(Value::Null));
                entry.insert(
                    "output_tokens".to_string(),
                    rec.get("output_tokens").cloned().unwrap_or(Value::Null),
                );
                best.insert("decode".to_string(), Value::Object(entry));
            }
        }
    }
    // read = (r["prompt_tokens"] or 0) - (r["reused"] or 0): the int or the
    // float the two counts make, Python's `or 0` for the None counts kept
    let pt = rec.get("prompt_tokens");
    let ru = rec.get("reused");
    let inty = |v: Option<&Value>| match v {
        None | Some(Value::Null | Value::Bool(_)) => true,
        Some(other) => is_int_value(other),
    };
    let read: f64;
    let read_val: Value;
    let pass = if inty(pt) && inty(ru) {
        let r = or_int(pt).wrapping_sub(or_int(ru));
        read_val = Value::from(r);
        read = int_as_f64(r);
        r >= BEST_MIN_READ
    } else {
        let f = pt.map_or(0.0, |v| v.as_f64().unwrap_or(0.0)) - ru.map_or(0.0, |v| v.as_f64().unwrap_or(0.0));
        read_val = Value::from(f);
        read = f;
        read >= int_as_f64(BEST_MIN_READ)
    };
    let pms = rec.get("prompt_ms");
    if pass && truthy(pms) {
        if let Some(pmsf) = pms.and_then(Value::as_f64) {
            let rate = py_round1(read / (pmsf / 1000.0));
            let cur = best_entry_tok_s(best, "prefill");
            if rate <= BEST_MAX_READ_TOK_S && rate > cur {
                let mut entry = Map::new();
                entry.insert("tok_s".to_string(), Value::from(rate));
                entry.insert("id".to_string(), rec.get("id").cloned().unwrap_or(Value::Null));
                entry.insert("time".to_string(), rec.get("time").cloned().unwrap_or(Value::Null));
                entry.insert("read_tokens".to_string(), read_val);
                best.insert("prefill".to_string(), Value::Object(entry));
            }
        }
    }
}

/// The current best `tok_s` of one kind, 0 when there is none.
fn best_entry_tok_s(best: &Map<String, Value>, kind: &str) -> f64 {
    best.get(kind)
        .and_then(Value::as_object)
        .and_then(|d| d.get("tok_s"))
        .and_then(Value::as_f64)
        .unwrap_or(0.0)
}

/// The state's rank in the pool lead order; an unknown state ranks last
/// (Python's `states.index` would raise - the chain never produces one).
fn state_rank(live: &Value) -> usize {
    let state = live
        .as_object()
        .and_then(|o| o.get("state"))
        .and_then(Value::as_str)
        .unwrap_or("");
    STATES.iter().position(|s| *s == state).unwrap_or(usize::MAX)
}

/// `max_context or known_ctx or configured_ctx`: the first non-zero of the
/// chain (the input's `configured_ctx` when it carries none reads 0, as the
/// stub's does) - the three steps `Service.model_entry`'s `n_ctx` takes
/// (basalt @ 0db0a4faa `serve/service.py` 120-121).
fn ctx_chain(svc: &ServiceIn) -> i64 {
    match (svc.engine.max_context, svc.engine.known_ctx, svc.engine.configured_ctx) {
        (Some(mc), _, _) if mc != 0 => mc,
        (_, Some(kc), _) if kc != 0 => kc,
        (_, _, Some(cc)) if cc != 0 => cc,
        _ => 0,
    }
}

/// `max_context or known_ctx`: the TWO steps `Service.metrics`'s engine
/// block takes (basalt @ 0db0a4faa `serve/service.py` 1234) - the
/// `configured_ctx` step belongs to `model_entry`'s `n_ctx` only
/// (service.py 120-121), a start under way reads 0 and the last READY's
/// context stands in until the new one arrives.
fn ctx2_chain(svc: &ServiceIn) -> i64 {
    match (svc.engine.max_context, svc.engine.known_ctx) {
        (Some(mc), _) if mc != 0 => mc,
        (_, Some(kc)) if kc != 0 => kc,
        _ => 0,
    }
}

/// The pool of `model`: its replica model names, or `None`.
fn pool_of<'a>(input: &'a MetricsInput, model: &str) -> Option<&'a (String, Vec<String>)> {
    input.router.pools.iter().find(|(lead, _)| lead == model)
}

/// The replica named `model`, with its input pointer.
fn replica_of<'a>(input: &'a MetricsInput, model: &str) -> Option<(&'a ServiceIn, String)> {
    input
        .router
        .replicas
        .iter()
        .enumerate()
        .find(|(_, rep)| rep.model == model)
        .map(|(i, rep)| (rep, format!("/router/replicas/{i}")))
}

/// The telemetry snapshot's three blocks, or the no-attribute fallback
/// (basalt @ 0db0a4faa `serve/service.py` 1240-1241).
fn telemetry_of(svc: &ServiceIn) -> (Value, Value, Value) {
    if let Some(t) = &svc.telemetry {
        return (t.now.clone(), t.history.clone(), t.static_.clone());
    }
    let mut now = Map::new();
    now.insert("gpus".to_string(), Value::Array(Vec::new()));
    let mut static_ = Map::new();
    static_.insert("gpus".to_string(), Value::Array(Vec::new()));
    (Value::Object(now), Value::Object(Map::new()), Value::Object(static_))
}

// ------------------------------------------------------------------------------------------------ the INFO words

/// One parsed INFO card (basalt @ 0db0a4faa `serve/engine/console.py`
/// 296-310).
struct CardIn {
    expert_slots: i64,
    h2d_gbps: Option<f64>,
    experts: i64,
    kv: Option<i64>,
    peer_slots: Option<Value>,
}

/// A PCI address as domain:bus:device.function in plain hex, so NVML's and
/// CUDA's spellings compare equal. Basalt: `serve/engine/console.py` 290-294.
fn norm_bus(bus: &str) -> String {
    let bus = bus.trim();
    let parts: Vec<&str> = bus.split(':').collect();
    if parts.len() != 3 {
        return String::new();
    }
    let third: Vec<&str> = parts[2].split('.').collect();
    if third.len() != 2 {
        return String::new();
    }
    let func = third[1].as_bytes();
    if func.len() != 1 || !(b'0'..=b'7').contains(&func[0]) {
        return String::new();
    }
    let mut out = String::new();
    for (i, group) in [parts[0], parts[1], third[0]].iter().enumerate() {
        if group.is_empty() || !group.bytes().all(|b| b.is_ascii_hexdigit()) {
            return String::new();
        }
        let Ok(value) = u64::from_str_radix(group, 16) else {
            return String::new();
        };
        if i > 0 {
            out.push(':');
        }
        let _ = write!(out, "{value:x}");
    }
    out.push('.');
    out.push_str(third[1]);
    out
}

/// Python's `int(str)`: the trimmed value with an optional sign and digits.
fn py_int_str(s: &str) -> Option<i64> {
    let trimmed = s.trim();
    let (sign, digits) = match trimmed.strip_prefix('-') {
        Some(rest) => (-1i64, rest),
        None => (1i64, trimmed.strip_prefix('+').unwrap_or(trimmed)),
    };
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse::<i64>().ok().map(|d| sign * d)
}

/// Python's `float(str)`: underscores between digits dropped, then the parse
/// (which reads the same decimal/inf/nan spellings).
fn py_f64_str(s: &str) -> Option<f64> {
    let trimmed = s.trim_matches(char::is_whitespace);
    let chars: Vec<char> = trimmed.chars().collect();
    let mut cleaned = String::with_capacity(trimmed.len());
    let mut prev_was_digit = false;
    for (i, c) in chars.iter().enumerate() {
        if *c == '_' {
            let next_is_digit = chars.get(i + 1).is_some_and(char::is_ascii_digit);
            if !prev_was_digit || !next_is_digit {
                return None;
            }
            continue;
        }
        prev_was_digit = c.is_ascii_digit();
        cleaned.push(*c);
    }
    cleaned.parse::<f64>().ok()
}

/// Python's `str.isdecimal()` for the ASCII digits the corpus carries.
fn is_decimal(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

/// INFO `cards=<bus>/<expert slots>/<GB/s or ->/<expert MiB>/<KV MiB or
/// ->;...` as the card facts. The `<< 20` of the expert and KV counts is
/// checked with a multiplication (`checked_shl` only checks the shift
/// amount): above 2^43 the count does not fit an `i64` (Python's ints are
/// arbitrary precision), and the card is skipped the way the `except
/// ValueError` branch skips a malformed one. Basalt:
/// `serve/engine/console.py` 296-310.
fn parse_cards(words: Option<&Value>) -> HashMap<String, CardIn> {
    let mut out: HashMap<String, CardIn> = HashMap::new();
    let text = py_str(words);
    for part in text.split(';') {
        let f: Vec<&str> = part.split('/').collect();
        if f.len() != 5 {
            continue;
        }
        let Some(expert_slots) = py_int_str(f[1]) else {
            continue;
        };
        let h2d_gbps = if f[2] == "-" {
            None
        } else {
            let Some(v) = py_f64_str(f[2]) else {
                continue;
            };
            Some(v)
        };
        let Some(experts) = py_int_str(f[3]).and_then(|v| v.checked_mul(1 << 20)) else {
            continue;
        };
        let kv = if f[4] == "-" {
            None
        } else {
            let Some(v) = py_int_str(f[4]).and_then(|v| v.checked_mul(1 << 20)) else {
                continue;
            };
            Some(v)
        };
        out.insert(
            norm_bus(f[0]),
            CardIn {
                expert_slots,
                h2d_gbps,
                experts,
                kv,
                peer_slots: None,
            },
        );
    }
    out
}

/// The peer tiers' slot state and cumulative promotion-refill skips. Basalt:
/// `serve/engine/console.py` 312-326.
fn parse_peer_slots(words: Option<&Value>) -> Map<String, Value> {
    let counts = ["allocated", "mapped", "in_flight", "loaned"];
    let reasons = [
        "no_source_mapping",
        "source_in_flight",
        "destination_mapped",
        "missing_host_copy",
        "destination_in_flight",
    ];
    let mut out: Map<String, Value> = Map::new();
    let text = py_str(words);
    for part in text.split(';') {
        let fields: Vec<&str> = part.split('/').collect();
        if fields.len() != counts.len() + reasons.len() + 2 {
            continue;
        }
        let bus = fields[0];
        let rest = &fields[1..];
        if bus.is_empty() {
            continue;
        }
        if !rest[..rest.len() - 1].iter().all(|v| is_decimal(v)) {
            continue;
        }
        let last = rest[rest.len() - 1].strip_prefix('-').unwrap_or(rest[rest.len() - 1]);
        if !is_decimal(last) {
            continue;
        }
        let mut values: Vec<i64> = Vec::with_capacity(rest.len());
        let mut ok = true;
        for v in rest {
            let Some(n) = py_int_str(v) else {
                ok = false;
                break;
            };
            values.push(n);
        }
        if !ok {
            continue;
        }
        let mut row = Map::new();
        for (i, name) in counts.iter().enumerate() {
            row.insert(name.to_string(), Value::from(values[i]));
        }
        row.insert("unaccounted".to_string(), Value::from(values[values.len() - 1]));
        let mut skips = Map::new();
        for (i, name) in reasons.iter().enumerate() {
            skips.insert(name.to_string(), Value::from(values[counts.len() + i]));
        }
        row.insert("skipped_refills".to_string(), Value::Object(skips));
        out.insert(norm_bus(bus), Value::Object(row));
    }
    out
}

/// INFO `cpu_l3=0-7,16-23;8-15,24-31` as the logical processors of each L3
/// cache. A range wider than [`L3_MAX_ENTRIES`] is skipped: Python's
/// `range(int(lo), int(hi) + 1)` would try to build the list and fail on
/// the memory (an `i64::MAX` end never terminates a counting loop). Basalt:
/// `serve/engine/console.py` 328-340.
fn parse_l3(words: Option<&Value>) -> Vec<Vec<i64>> {
    let mut groups: Vec<Vec<i64>> = Vec::new();
    let text = py_str(words);
    for part in text.split(';') {
        let mut g: Vec<i64> = Vec::new();
        for r in part.split(',') {
            let (lo, hi) = match r.split_once('-') {
                Some((lo, hi)) => (lo, hi),
                None => (r, ""),
            };
            if is_decimal(lo) && (hi.is_empty() || is_decimal(hi)) {
                let Ok(l) = lo.parse::<i64>() else {
                    continue;
                };
                let h = if hi.is_empty() {
                    l
                } else {
                    let Ok(hi_v) = hi.parse::<i64>() else {
                        continue;
                    };
                    hi_v
                };
                let Some(span) = h.checked_sub(l).and_then(|d| d.checked_add(1)) else {
                    continue;
                };
                if span > L3_MAX_ENTRIES {
                    continue;
                }
                g.extend(l..=h);
            }
        }
        if !g.is_empty() {
            groups.push(g);
        }
    }
    groups
}

/// Takes the per-card and CPU words out of the engine's INFO facts; with
/// cards, the engine's expert slots are their sum. Basalt:
/// `serve/engine/console.py` 342-354.
fn engine_facts(info: &mut Map<String, Value>) -> (HashMap<String, CardIn>, Vec<Vec<i64>>) {
    let cards_word = info.shift_remove("cards");
    let peer_word = info.shift_remove("peer_slots");
    let l3_word = info.shift_remove("cpu_l3");
    let mut cards = parse_cards(cards_word.as_ref());
    let peers = parse_peer_slots(peer_word.as_ref());
    for (bus, slots) in peers {
        if let Some(card) = cards.get_mut(&bus) {
            card.peer_slots = Some(slots);
        }
    }
    let l3 = parse_l3(l3_word.as_ref());
    if !cards.is_empty() {
        let mut sum: i128 = 0;
        for card in cards.values() {
            sum += i128::from(card.expert_slots);
        }
        info.insert("expert_slots".to_string(), int_or_float(sum));
    }
    (cards, l3)
}

/// An `i128` count as a JSON value: the integer when `i64` holds it, the
/// float when it does not (Python's ints are arbitrary precision; `serde_json`
/// holds at most an `i64`/`u64` exactly). The float goes through the decimal
/// text - a direct cast would lose precision silently.
fn int_or_float(v: i128) -> Value {
    match i64::try_from(v) {
        Ok(i) => Value::from(i),
        Err(_) => Value::from(v.to_string().parse::<f64>().unwrap_or(f64::MAX)),
    }
}

// ------------------------------------------------------------------------------------------------ the hardware view

/// The sampler's reading with what needs the engine. Basalt:
/// `serve/engine/console.py` 355-397.
fn hardware_view(
    asm: &mut Assembler,
    now: &Value,
    static_: &Value,
    info: &Map<String, Value>,
    cards: &HashMap<String, CardIn>,
    l3: &[Vec<i64>],
    now_ptr: &str,
) -> Value {
    let mut hw = Map::new();
    carry_now(asm, now, now_ptr, &mut hw);
    let bus = bus_map(static_);
    let now_gpus: Vec<Value> = hw.get("gpus").and_then(Value::as_array).cloned().unwrap_or_default();
    let built = hardware_gpus(asm, &now_gpus, &bus, cards, now_ptr);
    hw.insert("gpus".to_string(), Value::Array(built));
    let cores = hw.shift_remove("cpu_cores");
    hw.insert("cpu_ccd".to_string(), cpu_ccd(cores.as_ref(), l3));
    let cached = hw.shift_remove("ram_cached");
    hw.insert(
        "ram_parts".to_string(),
        ram_parts(cached.as_ref(), hw.get("ram_used"), info),
    );
    // the two keys the view stands over at their own output keys: any hole
    // carry_now recorded there is stale, the port is the last writer
    asm.overwrite("/hardware/cpu_ccd");
    asm.overwrite("/hardware/ram_parts");
    Value::Object(hw)
}

/// `hw = dict(now)`, carrying the holes - except inside `gpus`, whose
/// entries are carried individually where every hole is recorded exactly
/// once.
fn carry_now(asm: &mut Assembler, now: &Value, now_ptr: &str, hw: &mut Map<String, Value>) {
    let Some(now_obj) = now.as_object() else {
        return;
    };
    for (key, value) in now_obj {
        let segment = rfc6901(key);
        let carried = if key == "gpus" {
            value.clone()
        } else {
            asm.carry(value, &format!("{now_ptr}/{segment}"), &format!("/hardware/{segment}"))
        };
        hw.insert(key.clone(), carried);
    }
}

/// `bus = {g.get("index"): norm_bus(g.get("bus")) for g in static.get("gpus") or []}`.
fn bus_map(static_: &Value) -> Vec<(i64, String)> {
    let mut bus: Vec<(i64, String)> = Vec::new();
    if let Some(gpus) = static_.get("gpus").and_then(Value::as_array) {
        for g in gpus {
            if let Some(obj) = g.as_object() {
                if let Some(ix) = obj.get("index").and_then(Value::as_i64) {
                    bus.push((ix, norm_bus(&py_str(obj.get("bus")))));
                }
            }
        }
    }
    bus
}

/// The bus of an index: the last entry wins, as the dict comprehension's.
fn bus_of(bus: &[(i64, String)], ix: Option<i64>) -> Option<&String> {
    ix.and_then(|ix| bus.iter().rev().find(|(b, _)| *b == ix).map(|(_, s)| s))
}

/// Each card's reading with what needs the engine: the experts, the measured
/// link and the VRAM split. Basalt: `serve/engine/console.py` 360-377.
fn hardware_gpus(
    asm: &mut Assembler,
    now_gpus: &[Value],
    bus: &[(i64, String)],
    cards: &HashMap<String, CardIn>,
    now_ptr: &str,
) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::with_capacity(now_gpus.len());
    for (i, g) in now_gpus.iter().enumerate() {
        let g_obj = g.as_object();
        let g_ptr = format!("{now_ptr}/gpus/{i}");
        let out_ptr = format!("/hardware/gpus/{i}");
        let Value::Object(mut gpu) = asm.carry(g, &g_ptr, &out_ptr) else {
            continue;
        };
        let card = g_obj
            .and_then(|o| bus_of(bus, o.get("index").and_then(Value::as_i64)))
            .and_then(|b| cards.get(b));
        let used = g_obj.and_then(|o| o.get("mem_used"));
        gpu.insert(
            "expert_slots".to_string(),
            match card {
                Some(c) => Value::from(c.expert_slots),
                None => Value::Null,
            },
        );
        // the port is the last writer of h2d_gbps: drop any hole the carry
        // recorded there first, then record a non-finite rate of the card's
        // own, which Python writes as Infinity/NaN
        asm.overwrite(&format!("{out_ptr}/h2d_gbps"));
        match card.and_then(|c| c.h2d_gbps) {
            Some(rate) => asm.put_float(&mut gpu, "h2d_gbps", &format!("{out_ptr}/h2d_gbps"), rate),
            None => {
                gpu.insert("h2d_gbps".to_string(), Value::Null);
            }
        }
        gpu.insert("vram_parts".to_string(), vram_parts(card, used));
        if let Some(c) = card {
            if let Some(peer_slots) = &c.peer_slots {
                gpu.insert("peer_slots".to_string(), peer_slots.clone());
            }
        }
        // the keys the port stands over in the entry: any hole the carry
        // recorded there is stale, the port is the last writer
        asm.overwrite(&format!("{out_ptr}/expert_slots"));
        asm.overwrite(&format!("{out_ptr}/vram_parts"));
        asm.overwrite(&format!("{out_ptr}/peer_slots"));
        out.push(Value::Object(gpu));
    }
    out
}

/// The VRAM split of one card: the experts, the KV cache when the engine
/// says, and the rest of what is in use. The arithmetic runs in `i128` -
/// Python's ints are arbitrary precision, and an adversarial `mem_used` or
/// card count must not panic the library. Basalt: `serve/engine/console.py`
/// 364-369.
fn vram_parts(card: Option<&CardIn>, used: Option<&Value>) -> Value {
    let Some(card) = card else {
        return Value::Null;
    };
    let Some(used) = used else {
        return Value::Null;
    };
    if !is_int_value(used) {
        return Value::Null;
    }
    let Some(used_i) = val_int(used) else {
        return Value::Null;
    };
    let kv = card.kv.unwrap_or(0);
    let other = std::cmp::max(0i128, i128::from(used_i) - i128::from(card.experts) - i128::from(kv));
    let mut pm = Map::new();
    pm.insert("experts".to_string(), Value::from(card.experts));
    pm.insert(
        "kv".to_string(),
        match card.kv {
            Some(v) => Value::from(v),
            None => Value::Null,
        },
    );
    pm.insert("other".to_string(), int_or_float(other));
    Value::Object(pm)
}

/// The load of each L3 group of processors (a CCD). Basalt:
/// `serve/engine/console.py` 378-386.
fn cpu_ccd(cores: Option<&Value>, l3: &[Vec<i64>]) -> Value {
    let Some(Value::Array(cores_arr)) = cores else {
        return Value::Null;
    };
    if cores_arr.is_empty() || l3.len() <= 1 {
        return Value::Null;
    }
    let mut arr: Vec<Value> = Vec::with_capacity(l3.len());
    for group in l3 {
        let mut vals: Vec<PyNum> = Vec::new();
        for &i in group {
            let Ok(ix) = usize::try_from(i) else {
                continue;
            };
            if ix < cores_arr.len() {
                if let Some(n) = PyNum::of(&cores_arr[ix]) {
                    vals.push(n);
                }
            }
        }
        if vals.is_empty() {
            arr.push(Value::Null);
        } else {
            // round(sum(v) / len(v), 1): Python's compensated sum, then true division
            let count = int_as_f64(i64::try_from(vals.len()).unwrap_or(0));
            let mean = match py_sum(&vals) {
                Some(PyNum::Int(s)) => int_as_f64(s) / count,
                Some(PyNum::Float(s)) => s / count,
                None => f64::NAN,
            };
            arr.push(Value::from(py_round1(mean)));
        }
    }
    Value::Array(arr)
}

/// Used RAM split into the engine's expert tier and the rest. The
/// `<< 20` and the subtractions run in `i128` - Python's ints are arbitrary
/// precision, and an adversarial `ram_experts_mib` or `ram_used` must not
/// panic the library. Basalt: `serve/engine/console.py` 387-396.
fn ram_parts(cached: Option<&Value>, used: Option<&Value>, info: &Map<String, Value>) -> Value {
    let (Some(cached), Some(used)) = (cached, used) else {
        return Value::Null;
    };
    if !is_int_value(cached) || !is_int_value(used) {
        return Value::Null;
    }
    let (Some(cached_i), Some(used_i)) = (val_int(cached), val_int(used)) else {
        return Value::Null;
    };
    let experts = std::cmp::min(
        i128::from(used_i),
        i128::from(or_int(info.get("ram_experts_mib"))) << 20,
    );
    let mut pm = Map::new();
    pm.insert("experts".to_string(), int_or_float(experts));
    pm.insert("page_cache".to_string(), Value::from(cached_i));
    pm.insert("other".to_string(), int_or_float(i128::from(used_i) - experts));
    Value::Object(pm)
}

// ------------------------------------------------------------------------------------------------ the models rows

/// What `/v1/models` lists: every configured model, loaded or not; while the
/// server registers them, the ones not registered yet (or refused) come from
/// the config alone. Basalt: `serve/router.py` 756-762.
fn models_array(input: &MetricsInput) -> Result<Value, String> {
    let mut rows: Vec<Value> = Vec::new();
    match &input.router.registry {
        Some(slots) => {
            for slot in slots {
                if slot.state == "ready" {
                    if let Some(name) = &slot.model {
                        if let Some(ix) = service_index(input, name) {
                            rows.push(service_row(input, ix)?);
                        }
                    }
                } else {
                    rows.push(placeholder(slot, input.router.created.unwrap_or(input.now)));
                }
            }
        }
        None => {
            for ix in 0..input.services.len() {
                rows.push(service_row(input, ix)?);
            }
        }
    }
    Ok(Value::Array(rows))
}

/// `Service.model_entry`: this model's row in /v1/models. Basalt:
/// `serve/service.py` 114-124; the input's `vision` (null or a value) and
/// `video_on` grow the input modalities past `["text"]` the way the stub's
/// `None` vision does not.
fn model_entry(svc: &ServiceIn) -> Map<String, Value> {
    let value = if svc.loading {
        "loading"
    } else if svc.loaded {
        "loaded"
    } else {
        "unloaded"
    };
    let mut m = Map::new();
    m.insert("id".to_string(), Value::from(svc.model.clone()));
    m.insert("object".to_string(), Value::from("model"));
    m.insert("created".to_string(), Value::from(py_int_of(svc.accounting.started_at)));
    m.insert("owned_by".to_string(), Value::from("basalt"));
    let mut status = Map::new();
    status.insert("value".to_string(), Value::from(value));
    m.insert("status".to_string(), Value::Object(status));
    m.insert("asleep".to_string(), Value::from(svc.asleep));
    let mut meta = Map::new();
    meta.insert("n_ctx".to_string(), Value::from(ctx_chain(svc)));
    m.insert("meta".to_string(), Value::Object(meta));
    let mut arch = Map::new();
    let mut modalities = vec![Value::from("text")];
    if let Some(video) = svc.vision {
        modalities.push(Value::from("image"));
        if video {
            modalities.push(Value::from("video"));
        }
    }
    arch.insert("input_modalities".to_string(), Value::Array(modalities));
    arch.insert("output_modalities".to_string(), Value::Array(vec![Value::from("text")]));
    m.insert("architecture".to_string(), Value::Object(arch));
    m
}

/// `Router._row`: the model entry with the pool status override, the errors
/// branch and the parked MiB. Basalt: `serve/router.py` 764-777; the stub
/// router carries no `errors` beyond the input's and no cache unless the
/// input has one.
fn service_row(input: &MetricsInput, ix: usize) -> Result<Value, String> {
    let svc = &input.services[ix];
    let mut model = model_entry(svc);
    if let Some((_, reps)) = pool_of(input, &svc.model) {
        let any_loading = svc.loading
            || reps
                .iter()
                .any(|m| replica_of(input, m).is_some_and(|(r, _)| r.loading));
        if any_loading {
            set_status(&mut model, "loading", None);
        } else {
            let any_loaded = svc.loaded || reps.iter().any(|m| replica_of(input, m).is_some_and(|(r, _)| r.loaded));
            if any_loaded {
                set_status(&mut model, "loaded", None);
            }
        }
    }
    if let Some((_, why)) = input.router.errors.iter().find(|(m, _)| m == &svc.model) {
        if !why.is_empty() {
            let value = model
                .get("status")
                .and_then(Value::as_object)
                .and_then(|s| s.get("value"))
                .and_then(Value::as_str);
            if value == Some("unloaded") {
                set_status(&mut model, "failed", Some(why));
            }
        }
    }
    if let Some(cache) = &input.router.cache {
        let members: Vec<&ServiceIn> = match pool_of(input, &svc.model) {
            Some((_, reps)) => {
                let mut ms = vec![svc];
                for m in reps {
                    if let Some((r, _)) = replica_of(input, m) {
                        ms.push(r);
                    }
                }
                ms
            }
            None => vec![svc],
        };
        let mut held: Vec<i64> = Vec::new();
        for member in members {
            if let Some((_, mib)) = cache.iter().find(|(c, _)| *c == member.model) {
                held.push(*mib);
            }
        }
        // the parked sum is checked - Python's ints never overflow, these
        // must not panic
        let mut parked_sum: i64 = 0;
        for mib in &held {
            parked_sum = match parked_sum.checked_add(*mib) {
                Some(s) => s,
                None => return Err("parked_mib: the parked MiB sum overflows i64".to_string()),
            };
        }
        let parked = if held.is_empty() {
            Value::Null
        } else {
            Value::from(parked_sum)
        };
        model.insert("parked_mib".to_string(), parked);
    }
    // `Router._row`'s tail (basalt v0.10.0 `serve/router.py`): only when
    // `max_loaded > 1`, `running` is the granted-turn count (the input's
    // `in_flight`) and `queued` the held queue turns for this model.
    if input.router.max_loaded > 1 {
        model.insert("running".to_string(), Value::from(svc.in_flight));
        let queued = input
            .router
            .queue
            .iter()
            .filter(|turn| turn.model == svc.model && turn.holds)
            .count();
        model.insert(
            "queued".to_string(),
            Value::from(i64::try_from(queued).unwrap_or(i64::MAX)),
        );
    }
    Ok(Value::Object(model))
}

/// The whole status dict of a row: `{"value": ..}` or `{"value": ..,
/// "error": ..}`.
fn set_status(model: &mut Map<String, Value>, value: &str, error: Option<&str>) {
    let mut status = Map::new();
    status.insert("value".to_string(), Value::from(value));
    if let Some(error) = error {
        status.insert("error".to_string(), Value::from(error));
    }
    model.insert("status".to_string(), Value::Object(status));
}

/// A model row of /v1/models for a slot with no Service: straight from the
/// config, with its state; `created` is the router's start time (basalt @
/// 0db0a4faa `serve/router.py` 348, 760). Basalt: `serve/startup.py`
/// 112-117.
fn placeholder(slot: &RegistrySlot, created: f64) -> Value {
    let mut m = Map::new();
    m.insert("id".to_string(), Value::from(slot.name.clone()));
    m.insert("object".to_string(), Value::from("model"));
    m.insert("created".to_string(), Value::from(py_int_of(created)));
    m.insert("owned_by".to_string(), Value::from("basalt"));
    let mut status = Map::new();
    if slot.state == "failed" {
        status.insert("value".to_string(), Value::from("failed"));
        status.insert(
            "error".to_string(),
            slot.error.as_ref().map_or(Value::Null, |e| Value::from(e.clone())),
        );
    } else {
        status.insert("value".to_string(), Value::from("starting"));
    }
    m.insert("status".to_string(), Value::Object(status));
    let mut meta = Map::new();
    meta.insert("n_ctx".to_string(), Value::from(slot.max_context));
    m.insert("meta".to_string(), Value::Object(meta));
    Value::Object(m)
}

/// Where the registration stands; the input's `registry_done` when it
/// carries one, the stub's always-False `done` when it carries none.
/// Basalt: `serve/startup.py` 105-110.
fn registry_status(slots: &[RegistrySlot], done: bool) -> Value {
    let checked = slots.iter().filter(|s| s.state != "starting").count();
    let failed: Vec<Value> = slots
        .iter()
        .filter(|s| s.state == "failed")
        .map(|s| {
            let mut row = Map::new();
            row.insert("model".to_string(), Value::from(s.name.clone()));
            row.insert(
                "error".to_string(),
                s.error.as_ref().map_or(Value::Null, |e| Value::from(e.clone())),
            );
            Value::Object(row)
        })
        .collect();
    let mut m = Map::new();
    m.insert(
        "state".to_string(),
        Value::from(if done { "ready" } else { "starting" }),
    );
    m.insert(
        "total".to_string(),
        Value::from(i64::try_from(slots.len()).unwrap_or(i64::MAX)),
    );
    m.insert(
        "checked".to_string(),
        Value::from(i64::try_from(checked).unwrap_or(i64::MAX)),
    );
    m.insert("failed".to_string(), Value::Array(failed));
    Value::Object(m)
}

// ------------------------------------------------------------------------------------------------ the prom snapshots

/// `Service.prom_snapshot`: the accounting's snapshot, the console's totals
/// when there is a console, the conversation totals when the engine carries
/// them as a dict. Basalt: `serve/service.py` 1253-1263.
fn service_prom_snapshot(svc: &ServiceIn) -> Map<String, Value> {
    let mut snap = svc.prom.as_object().cloned().unwrap_or_default();
    if let Some(console_totals) = &svc.engine.console_prom_totals {
        if let Some(cm) = console_totals.as_object() {
            for (key, value) in cm {
                snap.insert(key.clone(), value.clone());
            }
        }
    }
    if let Some(ct) = &svc.engine.conversation_totals {
        snap.insert("conversation_totals".to_string(), ct.clone());
    }
    snap
}

/// `Router.prom_snapshot` for the service at `index`: the per-replica merge
/// of the engine-scoped counters across pooled replicas. Basalt:
/// `serve/router.py` 819-842.
fn router_prom_snapshot(input: &MetricsInput, index: usize) -> Result<Value, String> {
    let svc = &input.services[index];
    let mut snap = service_prom_snapshot(svc);
    if let Some((_, reps)) = pool_of(input, &svc.model) {
        let mut snaps: Vec<Map<String, Value>> = vec![snap.clone()];
        for rep_model in reps {
            if let Some((rep, _)) = replica_of(input, rep_model) {
                snaps.push(service_prom_snapshot(rep));
            }
        }
        merge_lookups(&mut snap, &snaps)?;
        merge_accept_pos(&mut snap, &snaps)?;
        merge_conversation_totals(&mut snap, &snaps)?;
    }
    Ok(Value::Object(snap))
}

/// The `expert_lookups` merge: the per-tier sums over the dicts. The int
/// sums are checked - Python's ints never overflow, these must not panic -
/// and a float promotes the whole sum: Python's `sum` keeps the int addends
/// ([5, 2.5] is 7.5, not 2.5), so the float result is the int sum plus the
/// float sum, the float addends riding in the list's order. Basalt:
/// `serve/router.py` 826-829.
fn merge_lookups(snap: &mut Map<String, Value>, snaps: &[Map<String, Value>]) -> Result<(), String> {
    let lookups: Vec<&Map<String, Value>> = snaps
        .iter()
        .filter_map(|s| s.get("expert_lookups"))
        .filter(|v| v.is_object())
        .filter_map(Value::as_object)
        .collect();
    if lookups.is_empty() {
        return Ok(());
    }
    let mut merged = Map::new();
    for tier in ["vram", "peer", "ram", "ssd"] {
        // sum(x.get(k, 0) for x in lookups): a missing key is the int 0; a
        // value that is not a number is skipped, as before
        let mut items: Vec<PyNum> = Vec::with_capacity(lookups.len());
        for l in &lookups {
            match l.get(tier) {
                None => items.push(PyNum::Int(0)),
                Some(v) => {
                    if let Some(n) = PyNum::of(v) {
                        items.push(n);
                    }
                }
            }
        }
        let Some(total) = py_sum(&items) else {
            return Err(format!("expert_lookups/{tier}: the int addends overflow i64"));
        };
        merged.insert(tier.to_string(), total.to_value());
    }
    snap.insert("expert_lookups".to_string(), Value::Object(merged));
    Ok(())
}

/// The `accept_pos` merge: the per-position sums over the truthy lists. The
/// sums are checked - Python's ints never overflow, these must not panic.
/// Basalt: `serve/router.py` 830-836.
fn merge_accept_pos(snap: &mut Map<String, Value>, snaps: &[Map<String, Value>]) -> Result<(), String> {
    let acc: Vec<&Vec<Value>> = snaps
        .iter()
        .filter_map(|s| s.get("accept_pos"))
        .filter(|v| truthy(Some(v)))
        .filter_map(Value::as_array)
        .collect();
    if acc.is_empty() {
        return Ok(());
    }
    let n = acc.iter().map(|x| x.len()).max().unwrap_or(0);
    let mut pairs: Vec<Value> = Vec::with_capacity(n);
    for j in 0..n {
        let mut firsts: Vec<PyNum> = Vec::new();
        let mut seconds: Vec<PyNum> = Vec::new();
        for x in &acc {
            if j < x.len() {
                if let Some(pair) = x[j].as_array() {
                    firsts.push(pair.first().and_then(PyNum::of).unwrap_or(PyNum::Int(0)));
                    seconds.push(pair.get(1).and_then(PyNum::of).unwrap_or(PyNum::Int(0)));
                }
            }
        }
        let (Some(a), Some(o)) = (py_sum(&firsts), py_sum(&seconds)) else {
            return Err(format!("accept_pos/{j}: the position sums overflow i64"));
        };
        pairs.push(Value::Array(vec![a.to_value(), o.to_value()]));
    }
    snap.insert("accept_pos".to_string(), Value::Array(pairs));
    Ok(())
}

/// The `conversation_totals` merge: the sums over the dicts. The int sums
/// are checked - Python's ints never overflow, these must not panic - and a
/// float promotes the whole sum: Python's `sum` keeps the int addends ([5,
/// 2.5] is 7.5, not 2.5), so the float result is the int sum plus the float
/// sum, the float addends riding in the list's order. Basalt:
/// `serve/router.py` 837-842.
fn merge_conversation_totals(snap: &mut Map<String, Value>, snaps: &[Map<String, Value>]) -> Result<(), String> {
    let ct: Vec<&Map<String, Value>> = snaps
        .iter()
        .filter_map(|s| s.get("conversation_totals"))
        .filter(|v| v.is_object())
        .filter_map(Value::as_object)
        .collect();
    if ct.is_empty() {
        return Ok(());
    }
    // sum(x.get(key, default) for x in ct): a missing key is the default
    // (0 for the counts, 0.0 for restored_ms); a value that is not a number
    // is skipped, as before
    let mut restores: Vec<PyNum> = Vec::with_capacity(ct.len());
    let mut restored_tokens: Vec<PyNum> = Vec::with_capacity(ct.len());
    let mut restored_ms: Vec<PyNum> = Vec::with_capacity(ct.len());
    for c in &ct {
        for (key, default, items) in [
            ("restores", PyNum::Int(0), &mut restores),
            ("restored_tokens", PyNum::Int(0), &mut restored_tokens),
            ("restored_ms", PyNum::Float(0.0), &mut restored_ms),
        ] {
            match c.get(key) {
                None => items.push(default),
                Some(v) => {
                    if let Some(n) = PyNum::of(v) {
                        items.push(n);
                    }
                }
            }
        }
    }
    let mut merged = Map::new();
    for (key, items) in [
        ("restores", &restores),
        ("restored_tokens", &restored_tokens),
        ("restored_ms", &restored_ms),
    ] {
        let Some(total) = py_sum(items) else {
            return Err(format!("conversation_totals/{key}: the int addends overflow i64"));
        };
        merged.insert(key.to_string(), total.to_value());
    }
    snap.insert("conversation_totals".to_string(), Value::Object(merged));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// One idle service in the corpus's shape, its engine block without
    /// any Basalt-only word.
    fn service(model: &str) -> Value {
        json!({
            "model": model,
            "status": {},
            "live_reqs": [],
            "history": [],
            "accounting": {
                "started_at": 0.0,
                "requests_done": 0,
                "totals": {},
                "cost_input_per_million": null,
                "cost_output_per_million": null,
                "cost_cache_write_per_million": null,
                "cost_cache_hit_per_million": null
            },
            "loading": false,
            "loaded": false,
            "asleep": false,
            "slot_stats": {"total": 0, "active": 0, "queue_depth": 0},
            "slot_table": [[], []],
            "load_progress": null,
            "tok_s": 0.0,
            "engine": {
                "max_context": 0,
                "known_ctx": 0,
                "gen": 1,
                "info": {},
                "prefill_tok_s_mean": null,
                "conversation": {},
                "conversation_totals": null
            },
            "telemetry": null,
            "prom": {
                "ttft": [[], [0], 0.0, 0],
                "e2e": [[], [0], 0.0, 0],
                "tpot": [[], [0], 0.0, 0],
                "finished": {},
                "drafts_offered": 0,
                "drafts_accepted": 0
            },
            "gpu_index": 0
        })
    }

    /// The `rollback_signals` value of an input built from `services` and a
    /// router object, or a panic naming why the input does not parse.
    fn signals(services: Vec<Value>, router: Value) -> Value {
        let mut input = Map::new();
        input.insert("now".to_string(), json!(100.0));
        input.insert("services".to_string(), Value::Array(services));
        input.insert("router".to_string(), router);
        let parsed = match MetricsInput::from_json(&Value::Object(input), &[]) {
            Ok(parsed) => parsed,
            Err(e) => panic!("the input does not parse: {e}"),
        };
        rollback_signals(&parsed)
    }

    /// A router object with no pools, replicas, queue or swap, plus any
    /// extra keys the caller passes in `extra` (merged last).
    fn router(extra: Value) -> Value {
        let mut router = json!({ "pools": {}, "replicas": [], "queue": [], "swap": null });
        if let Value::Object(map) = extra {
            for (key, value) in map {
                router[key] = value;
            }
        }
        router
    }

    /// A Basalt service: `backend: "basalt"` and `engine_bin` on its
    /// engine block.
    fn basalt(model: &str, bin: &str) -> Value {
        let mut svc = service(model);
        svc["engine"]["backend"] = json!("basalt");
        svc["engine"]["engine_bin"] = json!(bin);
        svc
    }

    /// A non-Basalt service: `backend: "openai_child"` on its engine block.
    fn non_basalt(model: &str) -> Value {
        let mut svc = service(model);
        svc["engine"]["backend"] = json!("openai_child");
        svc
    }

    /// One `boot_failed` rollback-signal row, as `rollback_signals` builds
    /// it: the model, the reason, the sticky error's text and the model's
    /// engine binary (`None`: no binary, the row's `null`).
    fn boot_failed_row(model: &str, detail: &str, engine_bin: Option<&str>) -> Value {
        json!({
            "model": model,
            "reason": "boot_failed",
            "detail": detail,
            "engine_bin": engine_bin.map(str::to_string)
        })
    }

    #[test]
    fn rollback_no_models_is_an_empty_list() {
        assert_eq!(signals(vec![], router(json!({}))), json!([]));
    }

    #[test]
    fn rollback_a_healthy_basalt_model_has_no_signal() {
        assert_eq!(
            signals(vec![basalt("model-a", "/opt/engine/basalt")], router(json!({}))),
            json!([])
        );
    }

    #[test]
    fn rollback_a_failed_basalt_model_signals_boot_failed_with_its_error() {
        let got = signals(
            vec![basalt("model-a", "/opt/engine/basalt")],
            router(json!({ "errors": { "model-a": "version gate refused it" } })),
        );
        assert_eq!(
            got,
            json!([boot_failed_row(
                "model-a",
                "version gate refused it",
                Some("/opt/engine/basalt")
            )])
        );
    }

    #[test]
    fn rollback_a_loading_model_with_a_sticky_error_keeps_boot_failed() {
        let mut svc = basalt("model-a", "/opt/engine/basalt");
        svc["loading"] = json!(true);
        let got = signals(
            vec![svc],
            router(json!({ "errors": { "model-a": "died before READY" } })),
        );
        assert_eq!(
            got,
            json!([boot_failed_row(
                "model-a",
                "died before READY",
                Some("/opt/engine/basalt")
            )])
        );
    }

    #[test]
    fn rollback_a_loaded_model_with_a_sticky_error_keeps_boot_failed() {
        let mut svc = basalt("model-a", "/opt/engine/basalt");
        svc["loaded"] = json!(true);
        let got = signals(
            vec![svc],
            router(json!({ "errors": { "model-a": "a replica failed" } })),
        );
        assert_eq!(
            got,
            json!([boot_failed_row(
                "model-a",
                "a replica failed",
                Some("/opt/engine/basalt")
            )])
        );
    }

    #[test]
    fn rollback_a_pool_with_one_loaded_replica_and_a_sticky_error_keeps_boot_failed() {
        let mut svc = basalt("model-a", "/opt/engine/basalt");
        svc["loaded"] = json!(true);
        let mut replica = service("model-a#1");
        replica["loaded"] = json!(false);
        let got = signals(
            vec![svc],
            router(json!({
                "pools": { "model-a": ["model-a#1"] },
                "replicas": [replica],
                "errors": { "model-a": "replica 1 died before READY" }
            })),
        );
        assert_eq!(
            got,
            json!([boot_failed_row(
                "model-a",
                "replica 1 died before READY",
                Some("/opt/engine/basalt")
            )])
        );
    }

    #[test]
    fn rollback_a_basalt_model_without_engine_bin_but_with_backend_signals() {
        let mut svc = service("model-a");
        svc["engine"]["backend"] = json!("basalt");
        let got = signals(
            vec![svc],
            router(json!({ "errors": { "model-a": "no engine binary" } })),
        );
        assert_eq!(got, json!([boot_failed_row("model-a", "no engine binary", None)]));
    }

    #[test]
    fn conversation_saves_are_carried_through_the_engine_block() {
        let mut svc = basalt("model-a", "/opt/engine/basalt");
        let saves = json!({"saved": 2, "failed": 1, "tokens": 5000, "seconds": 1.5});
        svc["engine"]["conversation_saves"] = saves.clone();
        let input = json!({"now": 0, "services": [svc], "router": router(json!({}))});
        let Ok(parsed) = MetricsInput::from_json(&input, &[]) else {
            panic!("the conversation-save input parses");
        };
        let Ok(doc) = assemble_metrics(&parsed, "model-a", MetricsQuery::default()) else {
            panic!("the conversation-save model assembles");
        };
        assert_eq!(doc.value["engine"]["conversation_saves"], saves);
    }

    #[test]
    fn conversation_saves_must_be_an_object_or_null() {
        let mut svc = basalt("model-a", "/opt/engine/basalt");
        svc["engine"]["conversation_saves"] = json!(7);
        let input = json!({"now": 0, "services": [svc], "router": router(json!({}))});
        let Err(error) = MetricsInput::from_json(&input, &[]) else {
            panic!("a non-object conversation_saves value is refused");
        };
        assert_eq!(
            error,
            "/services/0/engine/conversation_saves: expected an object or null"
        );
    }

    #[test]
    fn rollback_zero_counters_have_no_signal() {
        let mut svc = basalt("model-a", "/opt/engine/basalt");
        svc["engine"]["not_understood"] = json!({"malformed": 0, "unknown_word": 0});
        assert_eq!(signals(vec![svc], router(json!({}))), json!([]));
    }

    #[test]
    fn rollback_malformed_only_signals_not_understood() {
        let mut svc = basalt("model-a", "/opt/engine/basalt");
        svc["engine"]["not_understood"] = json!({"malformed": 1, "unknown_word": 0});
        assert_eq!(
            signals(vec![svc], router(json!({}))),
            json!([{
                "model": "model-a",
                "reason": "not_understood",
                "detail": "malformed 1, unknown_word 0",
                "engine_bin": "/opt/engine/basalt"
            }])
        );
    }

    #[test]
    fn rollback_unknown_word_only_signals_not_understood() {
        let mut svc = basalt("model-a", "/opt/engine/basalt");
        svc["engine"]["not_understood"] = json!({"malformed": 0, "unknown_word": 2});
        assert_eq!(
            signals(vec![svc], router(json!({}))),
            json!([{
                "model": "model-a",
                "reason": "not_understood",
                "detail": "malformed 0, unknown_word 2",
                "engine_bin": "/opt/engine/basalt"
            }])
        );
    }

    #[test]
    fn rollback_both_reasons_give_two_entries_boot_failed_first() {
        let mut svc = basalt("model-a", "/opt/engine/basalt");
        svc["engine"]["not_understood"] = json!({"malformed": 3, "unknown_word": 1});
        let got = signals(
            vec![svc],
            router(json!({ "errors": { "model-a": "died before READY" } })),
        );
        assert_eq!(
            got,
            json!([
                boot_failed_row("model-a", "died before READY", Some("/opt/engine/basalt")),
                {
                    "model": "model-a",
                    "reason": "not_understood",
                    "detail": "malformed 3, unknown_word 1",
                    "engine_bin": "/opt/engine/basalt"
                }
            ])
        );
    }

    #[test]
    fn rollback_a_failed_non_basalt_model_has_no_signal() {
        let got = signals(
            vec![non_basalt("model-a")],
            router(json!({ "errors": { "model-a": "child exited" } })),
        );
        assert_eq!(got, json!([]));
    }

    #[test]
    fn rollback_counters_without_engine_bin_carry_null() {
        let mut svc = service("model-a");
        svc["engine"]["backend"] = json!("basalt");
        svc["engine"]["not_understood"] = json!({"malformed": 2, "unknown_word": 0});
        assert_eq!(
            signals(vec![svc], router(json!({}))),
            json!([{
                "model": "model-a",
                "reason": "not_understood",
                "detail": "malformed 2, unknown_word 0",
                "engine_bin": null
            }])
        );
    }

    #[test]
    fn rollback_signals_are_sorted_by_model_name() {
        let mut zeta = basalt("zeta", "/opt/z/basalt");
        zeta["engine"]["not_understood"] = json!({"malformed": 1, "unknown_word": 0});
        let alpha = basalt("alpha", "/opt/a/basalt");
        let got = signals(vec![zeta, alpha], router(json!({ "errors": { "alpha": "refused" } })));
        assert_eq!(
            got,
            json!([
                boot_failed_row("alpha", "refused", Some("/opt/a/basalt")),
                {
                    "model": "zeta",
                    "reason": "not_understood",
                    "detail": "malformed 1, unknown_word 0",
                    "engine_bin": "/opt/z/basalt"
                }
            ])
        );
    }

    #[test]
    fn rollback_a_failed_registry_slot_signals_boot_failed() {
        let got = signals(
            vec![basalt("model-a", "/opt/engine/basalt")],
            router(json!({
                "registry": [{
                    "name": "model-a", "file": "model.gguf", "state": "failed",
                    "error": "engine died before READY", "max_context": 0
                }]
            })),
        );
        assert_eq!(
            got,
            json!([boot_failed_row(
                "model-a",
                "engine died before READY",
                Some("/opt/engine/basalt")
            )])
        );
    }
}
