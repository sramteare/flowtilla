//! The Prometheus text renderer.
//!
//! Python: basalt @ 0db0a4faa, `serve/prometheus.py`, ported in full and in
//! order: `wants_prometheus` (79-104), `_num`/`_esc`/`_labels` (107-129),
//! `_Builder` (132-167) and `render_prometheus` (170-358). Pure: no route, no
//! hub, no I/O.
//!
//! The metrics dict is read with Python's `.get(..) or default` semantics: a
//! missing key, null, 0, "" and false all take the default.
//!
//! The three snapshot-side families - the expert-lookup tiers, the
//! per-position draft counters and the conversation-cache restore counters -
//! are ported too (serve/prometheus.py 241-258 and 275-284). Their values are
//! injected into the snapshot dict by `Service.prom_snapshot` from the engine
//! console (serve/service.py 1253-1263, shapes serve/engine/console.py
//! 262-268) and summed across pool replicas by `Router.prom_snapshot`
//! (serve/router.py 819-840); `PromStatsInput` carries them as its three
//! optional fields.
//!
//! # `rust_differs`
//!
//! An integer beyond `u64::MAX` has already lost its digits before the
//! renderer sees it: `serde_json` without `arbitrary_precision` parses it as
//! an `f64` (the same limit `docs/followups.md` records for the LA5 encoder).
//! Python keeps every integer exact, so for such a counter Python prints the
//! exact int while Rust prints the f64's digits - [`py_repr`]/`number_to_str`
//! print Python's float repr on the `str()` path, and `number_to_num` prints
//! `{:.0}` of the truncated float, the exact value of the *float*, on the
//! `int()` path. The two agree only while the integer is exactly representable
//! as an f64 (`2**70` is), so the golden corpus uses no counter that is not.
//! The renderer prints what the parsed value holds; this is not corrected
//! here, and no case in the corpus depends on the difference.

use serde_json::{Map, Number, Value};
use std::collections::HashMap;
use std::fmt;

/// The Content-Type of the exposition. Basalt: serve/prometheus.py 10.
pub const CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

/// Python's `float(str)`: surrounding whitespace, an optional sign, then
/// `inf`/`infinity`/`nan` (case-insensitive) or a decimal number whose
/// underscores sit between two digits. `None` is Python's `ValueError`.
///
/// Rust's own `f64` parse covers the rest of the grammar (it also accepts hex
/// floats, which Python rejects - not reachable from a metrics dict).
/// Used where the Python coerces with `float(...)`: the `q=` parameters
/// (serve/prometheus.py 93-99) and e.g. `float(g["util"])` (334).
fn py_float_str(s: &str) -> Option<f64> {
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
            // The underscore is dropped; the digit run continues across it.
            continue;
        }
        prev_was_digit = c.is_ascii_digit();
        cleaned.push(*c);
    }
    cleaned.parse::<f64>().ok()
}

/// True when the request asks for Prometheus text format via
/// `?format=prometheus` or the Accept header. Basalt: serve/prometheus.py
/// 79-104, exactly: a query format of prometheus/prom/openmetrics (case
/// insensitive) wins over everything; then the Accept header is scanned part
/// by part, a bad `q=` is 0.0, `q <= 0` parts are skipped, and a tie goes to
/// Prometheus (`best_prom >= best_json`).
pub fn wants_prometheus(accept: Option<&str>, query_format: Option<&str>) -> bool {
    if let Some(query_format) = query_format {
        let query_format = query_format.to_lowercase();
        if query_format == "prometheus" || query_format == "prom" || query_format == "openmetrics" {
            return true;
        }
    }
    // `if not accept: return False` - None or the empty string.
    let Some(accept) = accept.filter(|a| !a.is_empty()) else {
        return false;
    };
    let mut best_prom = -1.0_f64;
    let mut best_json = -1.0_f64;
    for part in accept.split(',') {
        // `[p.strip() for p in part.split(";") if p.strip()]`
        let items: Vec<&str> = part.split(';').map(str::trim).filter(|p| !p.is_empty()).collect();
        let Some(first) = items.first() else { continue };
        let mime = first.to_lowercase();
        let mut q = 1.0_f64;
        for param in items.iter().skip(1) {
            if param.to_lowercase().starts_with("q=") {
                // `float(param[2:])`, a ValueError being 0.0.
                q = param.get(2..).map_or(0.0, |text| py_float_str(text).unwrap_or(0.0));
            }
        }
        if q <= 0.0 {
            continue;
        }
        // Python's `max(best, q)` keeps `best` unless `q > best`, NaN included;
        // the same comparison is written out here so NaN behaves as it does.
        if (mime == "text/plain" || mime == "application/openmetrics-text") && q > best_prom {
            best_prom = q;
        } else if mime == "application/json" && q > best_json {
            best_json = q;
        }
    }
    best_prom > 0.0 && best_prom >= best_json
}

/// One sample value the way Python's `_num` sees it: `bool`, `int` and `float`
/// are distinct there (a bool IS an int in Python, and is checked first), so
/// the port keeps the three apart - plus [`Num::BigInt`] for the Python
/// integers an `i64` cannot hold. Basalt: serve/prometheus.py 117-129.
#[derive(Clone)]
pub enum Num {
    /// Python `bool`.
    Bool(bool),
    /// Python `int`.
    Int(i64),
    /// A Python `int` beyond `i64` (a u64 above `i64::MAX`, or the exact
    /// integer of a float beyond every integer type): its decimal text, which
    /// Python's `str(int)` prints unchanged.
    BigInt(String),
    /// Python `float`.
    Float(f64),
}

/// `_num`: the sample text of a value. Basalt: serve/prometheus.py 117-129 -
/// bool first, then int, then NaN, +-Inf, zero, and otherwise Python's
/// `repr(float(v))` with a trailing ".0" dropped ("9.0" -> "9").
#[must_use]
pub fn num(v: Num) -> String {
    match v {
        Num::Bool(b) => {
            if b {
                "1".to_string()
            } else {
                "0".to_string()
            }
        }
        Num::Int(i) => i.to_string(),
        Num::BigInt(text) => text,
        Num::Float(x) => {
            if x.is_nan() {
                "NaN".to_string()
            } else if x.is_infinite() {
                if x > 0.0 {
                    "+Inf".to_string()
                } else {
                    "-Inf".to_string()
                }
            } else if x == 0.0 {
                // Covers -0.0 too: Python's `v == 0` is true for it.
                "0".to_string()
            } else {
                let s = flowtilla_models::pyfmt::repr(x);
                match s.strip_suffix(".0") {
                    Some(stripped) => stripped.to_string(),
                    None => s,
                }
            }
        }
    }
}

/// `_esc`: the label-value escapes - backslash, double quote, newline, in
/// that order. Basalt: serve/prometheus.py 107-108.
fn esc(v: &str) -> String {
    v.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n")
}

/// `_labels`: the `{k="v",...}` suffix; the empty pair list gives the empty
/// string (no braces). Basalt: serve/prometheus.py 111-114.
fn labels(pairs: &[(&str, String)]) -> String {
    if pairs.is_empty() {
        return String::new();
    }
    let mut out = String::from("{");
    for (i, (key, value)) in pairs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(key);
        out.push_str("=\"");
        out.push_str(&esc(value));
        out.push('"');
    }
    out.push('}');
    out
}

/// One histogram snapshot: `(buckets, counts, sum, count)`, the tuple
/// `Histogram.snapshot()` returns. Basalt: serve/prometheus.py 37-38, 68-76.
/// `counts` has one more element than `buckets` (the +Inf bucket).
///
/// The fields are public so a caller can build one directly (the TM10-style
/// typed-data API); [`HistSnap::from_json`] parses the recorded JSON shape.
#[derive(Default)]
pub struct HistSnap {
    /// The bucket upper bounds, in order.
    pub buckets: Vec<f64>,
    /// One count per bound plus the +Inf bucket.
    pub counts: Vec<i64>,
    /// The sum of the observed values.
    pub sum: f64,
    /// The number of observations.
    pub count: i64,
}

/// `_Builder`: collects samples by metric family so each # HELP / # TYPE is
/// emitted exactly once, families in the order of first appearance.
/// Basalt: serve/prometheus.py 132-167.
struct Builder {
    families: Vec<Family>,
    index: HashMap<&'static str, usize>,
}

/// One metric family: name, kind and HELP text (recorded at first appearance)
/// and its sample lines, in order.
struct Family {
    name: &'static str,
    kind: &'static str,
    help: &'static str,
    lines: Vec<String>,
}

impl Builder {
    fn new() -> Self {
        Self {
            families: Vec::new(),
            index: HashMap::new(),
        }
    }

    /// The family slot for `name`, created on first appearance
    /// (`_Builder.add`'s `if name not in self._meta` head).
    fn family(&mut self, name: &'static str, kind: &'static str, help: &'static str) -> usize {
        if let Some(&i) = self.index.get(name) {
            return i;
        }
        self.families.push(Family {
            name,
            kind,
            help,
            lines: Vec::new(),
        });
        let i = self.families.len() - 1;
        self.index.insert(name, i);
        i
    }

    /// `add`: one sample line, `{name}{labels} {num(value)}`.
    /// Basalt: serve/prometheus.py 140-145.
    fn add(
        &mut self,
        name: &'static str,
        kind: &'static str,
        help: &'static str,
        pairs: &[(&str, String)],
        value: Num,
    ) {
        let i = self.family(name, kind, help);
        let line = format!("{}{} {}", name, labels(pairs), num(value));
        self.families[i].lines.push(line);
    }

    /// `add_histogram`: one `_bucket` line per bound (the bound via `num`, so
    /// "1.0" reads `le="1"`), the +Inf bucket with the LAST count, then `_sum`
    /// (via `num`) and `_count` (a plain int). Basalt: serve/prometheus.py
    /// 147-158. Buckets and counts are zipped: well-formed snapshots carry one
    /// more count than bounds, and the extra one is the +Inf line's.
    fn add_histogram(&mut self, name: &'static str, help: &'static str, pairs: &[(&str, String)], snap: &HistSnap) {
        let i = self.family(name, "histogram", help);
        let family = &mut self.families[i];
        for (bound, count) in snap.buckets.iter().zip(snap.counts.iter()) {
            let mut with_le = pairs.to_vec();
            with_le.push(("le", num(Num::Float(*bound))));
            family
                .lines
                .push(format!("{}_bucket{} {}", name, labels(&with_le), count));
        }
        let mut with_le = pairs.to_vec();
        with_le.push(("le", "+Inf".to_string()));
        let last_count = snap.counts.last().copied().unwrap_or(0);
        family
            .lines
            .push(format!("{}_bucket{} {}", name, labels(&with_le), last_count));
        family
            .lines
            .push(format!("{}_sum{} {}", name, labels(pairs), num(Num::Float(snap.sum))));
        family
            .lines
            .push(format!("{}_count{} {}", name, labels(pairs), snap.count));
    }

    /// `render`: per family in order, `# HELP`, `# TYPE`, then the sample
    /// lines; the whole text joined with newlines and one trailing newline.
    /// Basalt: serve/prometheus.py 160-167.
    fn render(&self) -> String {
        let mut out: Vec<String> = Vec::new();
        for family in &self.families {
            out.push(format!("# HELP {} {}", family.name, family.help));
            out.push(format!("# TYPE {} {}", family.name, family.kind));
            out.extend(family.lines.iter().cloned());
        }
        let mut text = out.join("\n");
        text.push('\n');
        text
    }
}

/// A `PromStats.snapshot()` dict (basalt @ 0db0a4faa serve/prometheus.py
/// 41-76) plus the keys `Service.prom_snapshot` injects into it
/// (serve/service.py 1253-1263): the three latency histograms as
/// `(buckets, counts, sum, count)`, `finished` as an ordered list of
/// `(reason, count)` pairs, the two draft counters, and the three optional
/// snapshot-side families - `expert_lookups`, `accept_pos` and
/// `conversation_totals`. The generator records the snapshot exactly as
/// Python produced it (histograms as 4-element arrays, `finished` as an
/// object), and flowtilla-server has no `serde` dependency to derive from, so
/// parsing is the manual [`PromStatsInput::from_json`] below.
///
/// The fields are public and the struct derives [`Default`], so a caller with
/// typed data writes `PromStatsInput { .., ..Default::default() }` (the TM10
/// API); [`PromStatsInput::from_json`] fills the same struct from a recorded
/// snapshot.
#[derive(Default)]
pub struct PromStatsInput {
    /// The `ttft` histogram snapshot.
    pub ttft: HistSnap,
    /// The `e2e` histogram snapshot.
    pub e2e: HistSnap,
    /// The `tpot` histogram snapshot.
    pub tpot: HistSnap,
    /// The `finished` reasons and counts, in file order (the renderer sorts
    /// them, as Python sorts `finished.items()`).
    pub finished: Vec<(String, i64)>,
    /// The `drafts_offered` counter.
    pub drafts_offered: i64,
    /// The `drafts_accepted` counter.
    pub drafts_accepted: i64,
    /// `expert_lookups`: the console's cumulative expert-lookup tiers - the
    /// four names the reference reads (vram, peer, ram, ssd), in that order,
    /// and nothing else; `None` when the snapshot carries no dict
    /// (serve/engine/console.py 262-268, rendered serve/prometheus.py
    /// 241-247).
    pub expert_lookups: Option<Vec<(String, i64)>>,
    /// `accept_pos`: the per-position draft counters as `(accepted, offered)`
    /// pairs in position order; `None` when the snapshot carries none
    /// (rendered serve/prometheus.py 249-258).
    pub accept_pos: Option<Vec<(i64, i64)>>,
    /// `conversation_totals`: the conversation-cache restore totals; `None`
    /// when the snapshot carries no dict (rendered serve/prometheus.py
    /// 275-284).
    pub conversation_totals: Option<ConversationTotals>,
}

/// The `conversation_totals` dict of the snapshot: `Service.prom_snapshot`
/// puts it there from the engine's cumulative restore counts
/// (basalt @ 0db0a4faa serve/service.py 1260-1262), and the renderer reads
/// its keys with Python's `.get(..) or default` (serve/prometheus.py
/// 275-284). Public fields and [`Default`], like [`PromStatsInput`].
#[derive(Default)]
pub struct ConversationTotals {
    /// `restores`: the restore count (`int(ct.get("restores") or 0)`).
    pub restores: i64,
    /// `restored_tokens`: the restored token count
    /// (`int(ct.get("restored_tokens") or 0)`).
    pub restored_tokens: i64,
    /// `restored_ms`: the restore milliseconds
    /// (`float(ct.get("restored_ms") or 0.0)`, rendered /1000.0).
    pub restored_ms: f64,
}

impl PromStatsInput {
    /// Parse one recorded snapshot. `ttft`/`e2e`/`tpot` are required (Python
    /// reads them as `p["ttft"]` and would raise `KeyError`); `finished` takes
    /// the empty list when missing, null or falsy (`p.get("finished") or {}`);
    /// the draft counters take 0 the same way (`int(p.get(..) or 0)`). The
    /// three optional snapshot-side families take `None` when their key is
    /// missing, null or of the wrong type - the `isinstance(.., dict)` checks
    /// and the `if accept_pos:` truthiness of serve/prometheus.py 242, 250 and
    /// 276; a `conversation_totals` dict then reads its keys with
    /// `.get(..) or 0` / `or 0.0`.
    ///
    /// # Errors
    ///
    /// When the value is not the snapshot shape: not an object, a histogram
    /// missing or of the wrong type, a `finished` that is not an object of
    /// integers, a draft counter that `int()` rejects, an `accept_pos` that is
    /// truthy but not a list of `(accepted, offered)` pairs, or an
    /// `expert_lookups` tier value / `conversation_totals` value that
    /// `int()`/`float()` rejects.
    pub fn from_json(value: &Value) -> Result<Self, String> {
        let obj = value
            .as_object()
            .ok_or_else(|| "the snapshot is not a JSON object".to_string())?;
        Ok(Self {
            ttft: hist_field(obj, "ttft")?,
            e2e: hist_field(obj, "e2e")?,
            tpot: hist_field(obj, "tpot")?,
            finished: finished_field(obj)?,
            drafts_offered: int_or_i64(obj.get("drafts_offered"), 0)?,
            drafts_accepted: int_or_i64(obj.get("drafts_accepted"), 0)?,
            expert_lookups: expert_lookups_field(obj)?,
            accept_pos: accept_pos_field(obj)?,
            conversation_totals: conversation_totals_field(obj)?,
        })
    }
}

impl HistSnap {
    /// The JSON shape of `Histogram.snapshot()`: a 4-element array
    /// `[buckets, counts, sum, count]`. `None` when the array or one of its
    /// elements is of the wrong type.
    fn from_json(value: &Value) -> Option<HistSnap> {
        let array = value.as_array()?;
        let [buckets, counts, sum, count] = array.as_slice() else {
            return None;
        };
        let buckets = buckets
            .as_array()?
            .iter()
            .map(Value::as_f64)
            .collect::<Option<Vec<f64>>>()?;
        let counts = counts
            .as_array()?
            .iter()
            .map(Value::as_i64)
            .collect::<Option<Vec<i64>>>()?;
        Some(HistSnap {
            buckets,
            counts,
            sum: sum.as_f64()?,
            count: count.as_i64()?,
        })
    }
}

fn hist_field(obj: &Map<String, Value>, key: &str) -> Result<HistSnap, String> {
    let value = obj
        .get(key)
        .ok_or_else(|| format!("the snapshot has no {key:?} (Python's p[{key:?}] would raise KeyError)"))?;
    HistSnap::from_json(value)
        .ok_or_else(|| format!("the snapshot's {key:?} is not a (buckets, counts, sum, count) array"))
}

fn finished_field(obj: &Map<String, Value>) -> Result<Vec<(String, i64)>, String> {
    // `p.get("finished") or {}`, then the (reason, count) pairs in file order
    // (the renderer sorts them, as Python sorts `finished.items()`).
    match obj.get("finished").filter(|v| truthy(v)) {
        None => Ok(Vec::new()),
        Some(Value::Object(finished)) => {
            let mut pairs = Vec::with_capacity(finished.len());
            for (reason, count) in finished {
                let n = count
                    .as_i64()
                    .ok_or_else(|| format!("the snapshot's finished[{reason:?}] is not an integer"))?;
                pairs.push((reason.clone(), n));
            }
            Ok(pairs)
        }
        Some(other) => Err(format!(
            "the snapshot's finished is {other:?}, whose .items() would raise AttributeError in python"
        )),
    }
}

/// `lookups = p.get("expert_lookups")`, then `isinstance(lookups, dict)`
/// (serve/prometheus.py 241-247): anything that is not an object - null
/// included - carries no tiers. The reference loops over its own four tiers
/// and reads only those keys, so a key outside them is never looked at and a
/// list there cannot raise; a tier whose value is null is skipped
/// (`lookups.get(tier) is not None`) and every other value goes through
/// Python's `int(lookups[tier])`.
fn expert_lookups_field(obj: &Map<String, Value>) -> Result<Option<Vec<(String, i64)>>, String> {
    let Some(Value::Object(lookups)) = obj.get("expert_lookups") else {
        return Ok(None);
    };
    let mut tiers = Vec::new();
    for tier in ["vram", "peer", "ram", "ssd"] {
        let Some(v) = lookups.get(tier).filter(|v| !v.is_null()) else {
            continue;
        };
        tiers.push((tier.to_string(), num_to_i64(&py_int(v)?)?));
    }
    Ok(Some(tiers))
}

/// `accept_pos = p.get("accept_pos")`, then `if accept_pos:`
/// (serve/prometheus.py 249-258): None, null, the empty list and every other
/// falsy value carry no positions. A truthy value that is not a list of
/// `(accepted, offered)` pairs raises in Python's enumerate/unpack, so it is
/// an error here too; each pair's values go through `int()`.
fn accept_pos_field(obj: &Map<String, Value>) -> Result<Option<Vec<(i64, i64)>>, String> {
    let Some(v) = obj.get("accept_pos").filter(|x| truthy(x)) else {
        return Ok(None);
    };
    let items = v
        .as_array()
        .ok_or_else(|| "accept_pos that is truthy but not a list raises in python's enumerate".to_string())?;
    let mut pairs = Vec::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        let pair = item.as_array().filter(|a| a.len() == 2).ok_or_else(|| {
            format!("accept_pos[{i}] is not an (accepted, offered) pair, python would raise on the unpack")
        })?;
        pairs.push((num_to_i64(&py_int(&pair[0])?)?, num_to_i64(&py_int(&pair[1])?)?));
    }
    Ok(Some(pairs))
}

/// `ct = p.get("conversation_totals")`, then `isinstance(ct, dict)`
/// (serve/prometheus.py 275-284): anything that is not an object carries no
/// totals. A dict reads its keys with `.get(..) or 0` / `or 0.0`.
fn conversation_totals_field(obj: &Map<String, Value>) -> Result<Option<ConversationTotals>, String> {
    let Some(Value::Object(ct)) = obj.get("conversation_totals") else {
        return Ok(None);
    };
    Ok(Some(ConversationTotals {
        restores: int_or_i64(ct.get("restores"), 0)?,
        restored_tokens: int_or_i64(ct.get("restored_tokens"), 0)?,
        restored_ms: float_or(ct.get("restored_ms"), 0.0)?,
    }))
}

// ---- reading the metrics dict the way Python reads it -----------------------

/// `v.get(key)`: the value for an object key, `None` for anything else
/// (Python would raise `AttributeError` on a non-dict; the corpus never does).
fn field<'a>(v: &'a Value, key: &str) -> Option<&'a Value> {
    if let Value::Object(map) = v {
        return map.get(key);
    }
    None
}

/// Python truthiness: null, false, 0 (and -0.0), "" and the empty container
/// are falsy; NaN is truthy, as `bool(float("nan"))` is.
fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|x| x != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// `v.get(key) or <empty>`: the value when truthy, else nothing (the callers
/// read the empty object as all-missing keys).
fn sub<'a>(v: &'a Value, key: &str) -> &'a Value {
    field(v, key).filter(|x| truthy(x)).map_or(&Value::Null, |x| x)
}

/// `x is not None`: the value when present and not null.
fn present(v: Option<&Value>) -> Option<&Value> {
    v.filter(|x| !x.is_null())
}

/// `int(v or default)`.
fn int_or(v: Option<&Value>, default: i64) -> Result<Num, String> {
    match v.filter(|x| truthy(x)) {
        Some(x) => py_int(x),
        None => Ok(Num::Int(default)),
    }
}

/// `int(v or default)` as an `i64`, for the snapshot fields whose type is
/// `i64` (see [`num_to_i64`]).
fn int_or_i64(v: Option<&Value>, default: i64) -> Result<i64, String> {
    num_to_i64(&int_or(v, default)?)
}

/// `float(v or default)`.
fn float_or(v: Option<&Value>, default: f64) -> Result<f64, String> {
    match v.filter(|x| truthy(x)) {
        Some(x) => py_float(x),
        None => Ok(default),
    }
}

/// `str(v or default)`. Python's `str` never raises (a list/dict renders as
/// its repr), so this is total.
fn str_or(v: Option<&Value>, default: &str) -> String {
    match v.filter(|x| truthy(x)) {
        Some(x) => py_str(x),
        None => default.to_string(),
    }
}

/// Python's `int(v)`: bool 1/0, numbers through [`number_to_num`], integer
/// strings (underscores between digits only) through [`int_str_to_num`], and
/// `Err` where Python raises `TypeError`/`ValueError`. The result is a
/// [`Num`]: an integer beyond `i64` comes back as [`Num::BigInt`], because
/// Python keeps every integer.
fn py_int(v: &Value) -> Result<Num, String> {
    match v {
        Value::Bool(b) => Ok(Num::Int(i64::from(*b))),
        Value::Number(n) => number_to_num(n),
        Value::String(s) => int_str_to_num(s),
        Value::Null | Value::Array(_) | Value::Object(_) => {
            Err("int() of a null/list/dict raises TypeError in python".to_string())
        }
    }
}

/// Python's `int(v)` for a JSON number: an integer that fits an i64 is
/// [`Num::Int`]; one beyond it is [`Num::BigInt`] carrying its exact decimal
/// text. `serde_json` (`arbitrary_precision` off) keeps a u64's own digits, and a
/// float beyond every integer type goes through Python's `int(float)`: the
/// truncation toward zero, then the exact digits of the truncated value -
/// `{:.0}` prints them exactly, while the `{}` Display would print the
/// shortest round-trip digits, which differ from the float's integer above
/// 2^53. NaN/Inf raise, as `int(float)` does in Python.
fn number_to_num(n: &Number) -> Result<Num, String> {
    if let Some(i) = n.as_i64() {
        return Ok(Num::Int(i));
    }
    if let Some(u) = n.as_u64() {
        return Ok(match i64::try_from(u) {
            Ok(i) => Num::Int(i),
            Err(_) => Num::BigInt(u.to_string()),
        });
    }
    match n.as_f64() {
        Some(f) if f.is_finite() => Ok(int_digits_to_num(format!("{:.0}", f.trunc()))),
        Some(_) => Err("int(float) of a non-finite float raises in python".to_string()),
        None => Err("the number is not representable as an integer".to_string()),
    }
}

/// The decimal text of a Python `int` as a [`Num`]: [`Num::Int`] when it
/// fits an i64, [`Num::BigInt`] otherwise (Python keeps every integer).
fn int_digits_to_num(text: String) -> Num {
    match text.parse::<i64>() {
        Ok(i) => Num::Int(i),
        Err(_) => Num::BigInt(text),
    }
}

fn mib_bytes_decimal(text: &str) -> String {
    let (negative, digits) = match text.strip_prefix('-') {
        Some(digits) => (true, digits),
        None => (false, text),
    };
    let factor = 1_048_576_u64;
    let mut carry = 0_u64;
    let mut reversed = Vec::with_capacity(digits.len() + 7);
    for digit in digits.bytes().rev() {
        let product = u64::from(digit - b'0') * factor + carry;
        reversed.push(b'0' + (product % 10) as u8);
        carry = product / 10;
    }
    while carry != 0 {
        reversed.push(b'0' + (carry % 10) as u8);
        carry /= 10;
    }
    let result: String = reversed.into_iter().rev().map(char::from).collect();
    let trimmed = result.trim_start_matches('0');
    let trimmed = if trimmed.is_empty() { "0" } else { trimmed };
    if negative && trimmed != "0" {
        format!("-{trimmed}")
    } else {
        trimmed.to_string()
    }
}

fn py_int_mib(v: &Value) -> Result<Num, String> {
    match py_int(v)? {
        Num::Int(i) => Ok(int_digits_to_num((i128::from(i) << 20).to_string())),
        Num::BigInt(text) => Ok(Num::BigInt(mib_bytes_decimal(&text))),
        Num::Bool(_) | Num::Float(_) => unreachable!("py_int returns an integer"),
    }
}

/// Python's `int(str)`: surrounding whitespace, an optional sign, digits with
/// single underscores between them; the normalized decimal text (leading
/// zeros dropped, no sign on zero), so a value beyond i64 is
/// [`Num::BigInt`], not an error. `Err` is Python's `ValueError`.
fn int_str_to_num(s: &str) -> Result<Num, String> {
    Ok(int_digits_to_num(int_from_str_digits(s)?))
}

fn int_from_str_digits(s: &str) -> Result<String, String> {
    let invalid = || format!("int({s:?}) raises ValueError in python");
    let t = s.trim_matches(char::is_whitespace);
    let (negative, rest) = match t.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, t.strip_prefix('+').unwrap_or(t)),
    };
    let chars: Vec<char> = rest.chars().collect();
    let mut digits = String::new();
    let mut prev_was_digit = false;
    for (i, c) in chars.iter().enumerate() {
        if *c == '_' {
            let next_is_digit = chars.get(i + 1).is_some_and(char::is_ascii_digit);
            if !prev_was_digit || !next_is_digit {
                return Err(invalid());
            }
            continue;
        }
        if !c.is_ascii_digit() {
            return Err(invalid());
        }
        prev_was_digit = true;
        digits.push(*c);
    }
    if digits.is_empty() {
        return Err(invalid());
    }
    let digits = digits.trim_start_matches('0');
    if digits.is_empty() {
        return Ok("0".to_string());
    }
    Ok(if negative {
        format!("-{digits}")
    } else {
        digits.to_string()
    })
}

/// The snapshot side of [`py_int`]: the fields it fills are `i64`, and a
/// value beyond `i64` is an error there (Python keeps every integer; the real
/// console's snapshot counters stay small). [`Num::Bool`] and [`Num::Float`]
/// never come out of `py_int`; the arms are listed for exhaustiveness.
fn num_to_i64(n: &Num) -> Result<i64, String> {
    match n {
        Num::Int(i) => Ok(*i),
        Num::BigInt(_) | Num::Bool(_) | Num::Float(_) => {
            Err("the integer does not fit an i64 (python keeps every integer)".to_string())
        }
    }
}

/// Python's `float(v)`: bool 1.0/0.0, numbers as they are, strings through
/// [`py_float_str`], and `Err` where Python raises `TypeError`/`ValueError`.
fn py_float(v: &Value) -> Result<f64, String> {
    match v {
        Value::Bool(b) => Ok(f64::from(*b)),
        Value::Number(n) => match n.as_f64() {
            Some(f) => Ok(f),
            None => Err("the number is not representable as a float".to_string()),
        },
        Value::String(s) => py_float_str(s).ok_or_else(|| format!("float({s:?}) raises ValueError in python")),
        Value::Null | Value::Array(_) | Value::Object(_) => {
            Err("float() of a null/list/dict raises TypeError in python".to_string())
        }
    }
}

/// Python's `str(v)`: a string as it is, everything else as its repr -
/// Python's `str` of a bool/number/null/container IS its `repr`, the string
/// being the only exception. Total: Python's `str` never raises, so a list or
/// dict value renders (as [`py_repr`]) instead of erroring.
fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::Array(_) | Value::Object(_) => py_repr(v),
    }
}

/// Python's `repr()` of a JSON value - the element form inside a list/dict:
/// strings through [`flowtilla_models::pyfmt::py_repr_str`] (single quotes,
/// the standard escapes), bools `True`/`False`, null `None`, numbers the way
/// `str` prints them, lists `[a, b]` and dicts `{k: v}` (the key order is the
/// file's, which `serde_json`'s `preserve_order` keeps - Python's insertion
/// order), joined with ", ".
fn py_repr(v: &Value) -> String {
    match v {
        Value::Null => "None".to_string(),
        Value::Bool(b) => {
            if *b {
                "True".to_string()
            } else {
                "False".to_string()
            }
        }
        Value::Number(n) => number_to_str(n),
        Value::String(s) => flowtilla_models::pyfmt::py_repr_str(s),
        Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(py_repr).collect();
            format!("[{}]", parts.join(", "))
        }
        Value::Object(map) => {
            let parts: Vec<String> = map
                .iter()
                .map(|(k, val)| format!("{}: {}", flowtilla_models::pyfmt::py_repr_str(k), py_repr(val)))
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
    }
}

fn number_to_str(n: &Number) -> String {
    if let Some(i) = n.as_i64() {
        return i.to_string();
    }
    if let Some(u) = n.as_u64() {
        return u.to_string();
    }
    match n.as_f64() {
        Some(f) => flowtilla_models::pyfmt::repr(f),
        None => "0".to_string(),
    }
}

// ---- render_prometheus ------------------------------------------------------

/// The model states, in emission order. Basalt: serve/prometheus.py 15.
const STATES: [&str; 6] = ["idle", "reading", "generating", "loading", "asleep", "unloaded"];

/// Why [`render_prometheus`] could not render: the metrics dict or the
/// snapshot carries a value that Python's `int()`/`float()` coercion would
/// reject (a list where an int is read, a string `float()` cannot parse, ...).
/// The message is the reason Python raises. Python's `str()` never raises and
/// its integers are exact, so those never land here: a list/dict value
/// renders as its repr and an integer beyond i64 through its exact digits.
/// The real router's dicts never carry an error case.
#[derive(Debug, Clone)]
pub struct PromError {
    message: String,
}

impl PromError {
    /// The reason Python's coercion would raise.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for PromError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for PromError {}

impl From<String> for PromError {
    fn from(message: String) -> Self {
        Self { message }
    }
}

/// Render one or more `(metrics_dict, prom_stats_snapshot)` pairs in Prometheus
/// 0.0.4 text format. Basalt: serve/prometheus.py 170-358, in full and in
/// order; the metrics dict is read with Python's `.get(..) or default`
/// semantics, the hardware families are emitted once per scrape (`hw_emitted`)
/// and the `ram_parts` rule runs at the end.
///
/// # Errors
///
/// [`PromError`] where Python raises: `int()`/`float()` of a value Python's
/// `TypeError`/`ValueError` rejects (a list where an int is read, a string
/// `float()` cannot parse, ...). It never panics - the port is total wherever
/// Python is: `str()` of a list/dict renders the python repr and an integer
/// beyond i64 renders through its exact digits. The real router's dicts never
/// carry an error case.
pub fn render_prometheus(entries: &[(Value, PromStatsInput)]) -> Result<String, PromError> {
    render_entries(entries).map_err(PromError::from)
}

fn render_entries(entries: &[(Value, PromStatsInput)]) -> Result<String, String> {
    let mut b = Builder::new();
    let mut hw_emitted = false;
    for (m, p) in entries {
        // `engine = m.get("engine") or {}` ... `model = str(engine.get("model") or "default")`
        let model = str_or(field(sub(m, "engine"), "model"), "default");
        let ml = vec![("model_name", model)];
        render_requests_and_tokens(m, p, &mut b, &ml)?;
        render_engine_facts(m, p, &mut b, &ml)?;
        render_conversation_and_gaps(m, p, &mut b, &ml)?;
        render_gpus(m, &mut b, &ml, hw_emitted)?;
        hw_emitted = true;
    }
    render_ram_parts(entries, &mut b)?;
    Ok(b.render())
}

/// Requests and tokens, the finished reasons, the draft counters and the
/// three latency histograms. Basalt: serve/prometheus.py 176-210.
fn render_requests_and_tokens(
    m: &Value,
    p: &PromStatsInput,
    b: &mut Builder,
    ml: &[(&str, String)],
) -> Result<(), String> {
    let live = sub(m, "live");
    let slots = sub(live, "slots");
    let totals = sub(m, "totals");

    let running = int_or(field(slots, "active"), 0)?;
    let waiting = int_or(field(live, "queued"), 0)?;
    b.add(
        "basalt_requests_running",
        "gauge",
        "Number of requests currently running.",
        ml,
        running,
    );
    b.add(
        "basalt_requests_waiting",
        "gauge",
        "Number of requests waiting to be processed.",
        ml,
        waiting,
    );

    let prompt_tok = int_or(field(totals, "prompt"), 0)?;
    let reused_tok = int_or(field(totals, "reused"), 0)?;
    let gen_tok = int_or(field(totals, "written"), 0)?;
    b.add(
        "basalt_prompt_tokens_total",
        "counter",
        "Number of prefill tokens processed.",
        ml,
        // Python passes the same `prompt_tok` to both families; `Num` is no
        // longer Copy (BigInt holds a String), so the first use clones.
        prompt_tok.clone(),
    );
    b.add(
        "basalt_generation_tokens_total",
        "counter",
        "Number of generation tokens processed.",
        ml,
        gen_tok,
    );
    b.add(
        "basalt_prefix_cache_hit_tokens_total",
        "counter",
        "Number of prefix cache hit tokens.",
        ml,
        reused_tok,
    );
    b.add(
        "basalt_prefix_cache_query_tokens_total",
        "counter",
        "Number of prefix cache queried tokens.",
        ml,
        prompt_tok,
    );

    // `sorted(finished.items())`: the reasons in order, whatever order the
    // snapshot recorded them in.
    let mut finished = p.finished.clone();
    finished.sort();
    for (reason, count) in finished {
        let mut reason_ml = ml.to_vec();
        reason_ml.push(("finished_reason", reason));
        b.add(
            "basalt_requests_finished_total",
            "counter",
            "Count of finished requests by finish reason.",
            &reason_ml,
            Num::Int(count),
        );
    }

    b.add(
        "basalt_draft_tokens_total",
        "counter",
        "Total number of speculative draft tokens proposed.",
        ml,
        Num::Int(p.drafts_offered),
    );
    b.add(
        "basalt_draft_tokens_accepted_total",
        "counter",
        "Total number of speculative draft tokens accepted.",
        ml,
        Num::Int(p.drafts_accepted),
    );

    b.add_histogram(
        "basalt_time_to_first_token_seconds",
        "Histogram of time to first token in seconds.",
        ml,
        &p.ttft,
    );
    b.add_histogram(
        "basalt_request_duration_seconds",
        "Histogram of end to end request latency in seconds.",
        ml,
        &p.e2e,
    );
    b.add_histogram(
        "basalt_time_per_output_token_seconds",
        "Histogram of time per output token in seconds.",
        ml,
        &p.tpot,
    );
    Ok(())
}

fn render_conversation_saves(engine: &Value, b: &mut Builder, ml: &[(&str, String)]) -> Result<(), String> {
    if let Some(saves) = field(engine, "conversation_saves").filter(|value| value.is_object()) {
        if let Some(value) = present(field(saves, "saved")) {
            b.add(
                "flowtilla_conversation_saves_total",
                "counter",
                "Conversations the router saved through the engine's own API before ending it.",
                ml,
                py_int(value)?,
            );
        }
        if let Some(value) = present(field(saves, "failed")) {
            b.add(
                "flowtilla_conversation_save_failures_total",
                "counter",
                "Conversations the router could not save before ending the engine.",
                ml,
                py_int(value)?,
            );
        }
        if let Some(value) = present(field(saves, "tokens")) {
            b.add(
                "flowtilla_conversation_saved_tokens_total",
                "counter",
                "Tokens in the conversations the router saved.",
                ml,
                py_int(value)?,
            );
        }
        if let Some(value) = present(field(saves, "seconds")) {
            b.add(
                "flowtilla_conversation_save_seconds_total",
                "counter",
                "Seconds the router spent saving conversations before ending engines.",
                ml,
                Num::Float(py_float(value)?),
            );
        }
    }
    Ok(())
}

/// The engine-specific gauges and counters, the spill families and the
/// expert total, then the two snapshot-side families.
/// Basalt: serve/prometheus.py 212-239, then [`render_snapshot_draft_facts`].
fn render_engine_facts(m: &Value, p: &PromStatsInput, b: &mut Builder, ml: &[(&str, String)]) -> Result<(), String> {
    let engine = sub(m, "engine");
    let live = sub(m, "live");
    let totals = sub(m, "totals");

    render_conversation_saves(engine, b, ml)?;

    let cur_state = str_or(field(live, "state"), "idle");
    for st in STATES {
        let mut state_ml = ml.to_vec();
        state_ml.push(("state", st.to_string()));
        b.add(
            "basalt_model_state",
            "gauge",
            "Current model state (1 for active state).",
            &state_ml,
            Num::Int(i64::from(cur_state == st)),
        );
    }
    b.add(
        "basalt_decode_tokens_per_second",
        "gauge",
        "Current live decode throughput in tokens per second.",
        ml,
        Num::Float(float_or(field(live, "tok_s"), 0.0)?),
    );
    b.add(
        "basalt_prefill_tokens_per_second",
        "gauge",
        "Current live prefill throughput in tokens per second.",
        ml,
        Num::Float(float_or(field(live, "prefill_tok_s_mean"), 0.0)?),
    );
    b.add(
        "basalt_max_context_tokens",
        "gauge",
        "Configured maximum context length in tokens.",
        ml,
        int_or(field(engine, "max_context"), 0)?,
    );
    b.add(
        "basalt_prompt_seconds_total",
        "counter",
        "Total time spent in prompt processing in seconds.",
        ml,
        Num::Float(float_or(field(totals, "prompt_ms"), 0.0)? / 1000.0),
    );
    b.add(
        "basalt_decode_seconds_total",
        "counter",
        "Total time spent in token generation in seconds.",
        ml,
        Num::Float(float_or(field(totals, "decode_ms"), 0.0)? / 1000.0),
    );

    // `spill = engine.get("spill")`; a dict reads its "bytes" and "experts",
    // anything else is the value itself; each family only when not None.
    let spill = field(engine, "spill");
    let spill_bytes = match spill {
        Some(Value::Object(o)) => o.get("bytes"),
        _ => None,
    };
    let spill_experts = match spill {
        Some(Value::Object(o)) => o.get("experts"),
        Some(other) => Some(other),
        None => None,
    };
    if let Some(v) = present(spill_experts) {
        b.add(
            "basalt_experts_spilled",
            "gauge",
            "Number of routed experts spilled to disk.",
            ml,
            py_int(v)?,
        );
    }
    if let Some(v) = present(spill_bytes) {
        b.add(
            "basalt_experts_spilled_bytes",
            "gauge",
            "Bytes of routed experts spilled to disk.",
            ml,
            py_int(v)?,
        );
    }
    if let Some(v) = present(field(engine, "expert_total")) {
        b.add(
            "basalt_experts",
            "gauge",
            "Total number of routed experts.",
            ml,
            py_int(v)?,
        );
    }

    render_snapshot_draft_facts(p, b, ml);
    Ok(())
}

/// The two snapshot-side families, at serve/prometheus.py 241-258: the
/// expert-lookup tiers and the per-position draft counters. Infallible - the
/// values are already parsed into [`PromStatsInput`].
fn render_snapshot_draft_facts(p: &PromStatsInput, b: &mut Builder, ml: &[(&str, String)]) {
    // `lookups = p.get("expert_lookups")`; a dict renders the four tiers in
    // the reference's order, only when the tier's value is not None
    // (serve/prometheus.py 241-247).
    if let Some(lookups) = &p.expert_lookups {
        for tier in ["vram", "peer", "ram", "ssd"] {
            if let Some(count) = lookups.iter().find(|(t, _)| t == tier).map(|(_, v)| *v) {
                let mut tier_ml = ml.to_vec();
                tier_ml.push(("tier", tier.to_string()));
                b.add(
                    "basalt_expert_lookups_total",
                    "counter",
                    "Total routed expert lookups served by tier since the engine started.",
                    &tier_ml,
                    Num::Int(count),
                );
            }
        }
    }
    // `accept_pos`: the 1-based positions, offered first then accepted per
    // position (serve/prometheus.py 249-258); an empty list renders nothing
    // (`if accept_pos:`).
    if let Some(pairs) = p.accept_pos.as_ref().filter(|pairs| !pairs.is_empty()) {
        for (pos, (accepted, offered)) in pairs.iter().enumerate() {
            let mut position_ml = ml.to_vec();
            position_ml.push(("position", (pos + 1).to_string()));
            b.add(
                "basalt_draft_position_offered_total",
                "counter",
                "Total speculative draft tokens proposed at each 1-based draft position since the engine started.",
                &position_ml,
                Num::Int(*offered),
            );
            b.add(
                "basalt_draft_position_accepted_total",
                "counter",
                "Total speculative draft tokens accepted at each 1-based draft position since the engine started.",
                &position_ml,
                Num::Int(*accepted),
            );
        }
    }
}

fn add_conversation_int(
    conv: &Value,
    b: &mut Builder,
    ml: &[(&str, String)],
    key: &str,
    family: (&'static str, &'static str, &'static str),
) -> Result<(), String> {
    if let Some(v) = present(field(conv, key)) {
        b.add(family.0, family.1, family.2, ml, py_int(v)?);
    }
    Ok(())
}

fn add_conversation_mib(
    conv: &Value,
    b: &mut Builder,
    ml: &[(&str, String)],
    key: &str,
    family: (&'static str, &'static str, &'static str),
) -> Result<(), String> {
    if let Some(v) = present(field(conv, key)) {
        b.add(family.0, family.1, family.2, ml, py_int_mib(v)?);
    }
    Ok(())
}

fn render_conversation_parking_details(conv: &Value, b: &mut Builder, ml: &[(&str, String)]) -> Result<(), String> {
    let family: (&'static str, &'static str, &'static str) = (
        "basalt_conversation_parking_decisions_total",
        "counter",
        "Conversation-cache parks by the decision that ended them, in the engine's CONV words: which admission gate refused, or the path that never asked admission.",
    );
    for decision in [
        "refused_no_telemetry",
        "refused_guard",
        "refused_short",
        "not_stored",
        "yield_short",
    ] {
        if present(field(conv, decision)).is_some() {
            let mut decision_ml = ml.to_vec();
            decision_ml.push(("decision", decision.to_string()));
            add_conversation_int(conv, b, &decision_ml, decision, family)?;
        }
    }
    add_conversation_mib(
        conv,
        b,
        ml,
        "locked_mib",
        (
            "basalt_conversation_cache_locked_bytes",
            "gauge",
            "Bytes of parked K/V the conversation cache holds page-locked right now.",
        ),
    )?;
    add_conversation_mib(
        conv,
        b,
        ml,
        "lock_skipped_mib",
        (
            "basalt_conversation_cache_lock_skipped_bytes_total",
            "counter",
            "Bytes of parked K/V the lock cap or the OS left unlocked since the engine started.",
        ),
    )?;
    Ok(())
}

fn render_conversation_disk_files(conv: &Value, b: &mut Builder, ml: &[(&str, String)]) -> Result<(), String> {
    if present(field(conv, "disk_files")).is_some() {
        add_conversation_int(
            conv,
            b,
            ml,
            "disk_files",
            (
                "basalt_conversation_disk_conversations",
                "gauge",
                "Conversations of this model the disk tier keeps.",
            ),
        )?;
        // Python reads conv["disk_bytes"] unguarded once disk_files is present (a KeyError when the engine omits it); Flowtilla skips the one family instead of failing the whole render - a deliberate deviation (the engine always sends both).
        add_conversation_int(
            conv,
            b,
            ml,
            "disk_bytes",
            (
                "basalt_conversation_disk_bytes",
                "gauge",
                "Bytes of this model's conversation files on disk.",
            ),
        )?;
    }
    Ok(())
}

fn render_conversation_disk_details(conv: &Value, b: &mut Builder, ml: &[(&str, String)]) -> Result<(), String> {
    let families: [(&'static str, &'static str, &'static str, &'static str); 12] = [
        (
            "disk_counted",
            "basalt_conversation_disk_counted_bytes",
            "gauge",
            "Bytes the disk tier's budget holds, every setting's files included.",
        ),
        (
            "disk_budget",
            "basalt_conversation_disk_budget_bytes",
            "gauge",
            "The disk tier's byte budget (--conversation-cache-disk-mib).",
        ),
        (
            "disk_written",
            "basalt_conversation_disk_writes_total",
            "counter",
            "Conversations the disk tier wrote since the engine started.",
        ),
        (
            "disk_written_bytes",
            "basalt_conversation_disk_written_bytes_total",
            "counter",
            "Bytes the disk tier's writes put in its folder since the engine started.",
        ),
        (
            "disk_whole_bytes",
            "basalt_conversation_disk_whole_bytes_total",
            "counter",
            "Bytes those conversations hold, the shared files they reuse counted in full.",
        ),
        (
            "disk_read_bytes",
            "basalt_conversation_disk_read_bytes_total",
            "counter",
            "Bytes read back from the disk tier since the engine started.",
        ),
        (
            "disk_restored",
            "basalt_conversation_disk_restores_total",
            "counter",
            "Conversations the disk tier read back since the engine started.",
        ),
        (
            "disk_evicted",
            "basalt_conversation_disk_evictions_total",
            "counter",
            "Conversations the disk tier evicted for its budget since the engine started.",
        ),
        (
            "disk_dropped",
            "basalt_conversation_disk_dropped_total",
            "counter",
            "Conversation files the disk tier dropped since the engine started.",
        ),
        (
            "disk_streamed",
            "basalt_conversation_disk_streamed_writes_total",
            "counter",
            "Of the disk tier's writes, those written a piece at a time from the session, with no image of the conversation in RAM.",
        ),
        (
            "disk_streamed_bytes",
            "basalt_conversation_disk_streamed_written_bytes_total",
            "counter",
            "Bytes those streamed writes put in the disk tier's folder.",
        ),
        (
            "disk_kv_in_files",
            "basalt_conversation_disk_kv_in_files_reads_total",
            "counter",
            "Of the disk tier's reads, those whose K/V stayed in its files until the model took it.",
        ),
    ];
    for (key, name, kind, help) in families {
        add_conversation_int(conv, b, ml, key, (name, kind, help))?;
    }
    let family: (&'static str, &'static str, &'static str) = (
        "basalt_conversation_disk_refusals_total",
        "counter",
        "Times a disk-tier gate refused a write before it began, by gate: the budget, the volume's free space, or the write queue.",
    );
    for gate in ["budget", "volume", "queue"] {
        let key = format!("disk_refused_{gate}");
        if present(field(conv, &key)).is_some() {
            let mut gate_ml = ml.to_vec();
            gate_ml.push(("gate", gate.to_string()));
            add_conversation_int(conv, b, &gate_ml, &key, family)?;
        }
    }
    Ok(())
}

/// The conversation-cache families, the snapshot-side restore counters and
/// the decode-gap families. Basalt: `serve/prometheus.py::render_prometheus`.
fn render_conversation_and_gaps(
    m: &Value,
    p: &PromStatsInput,
    b: &mut Builder,
    ml: &[(&str, String)],
) -> Result<(), String> {
    let conv = sub(m, "conversation");
    if let Some(v) = present(field(conv, "parked")) {
        b.add(
            "basalt_conversation_cache_parked",
            "gauge",
            "Number of conversations currently parked in the conversation cache.",
            ml,
            py_int(v)?,
        );
    }
    if let Some(v) = present(field(conv, "bytes")) {
        b.add(
            "basalt_conversation_cache_bytes",
            "gauge",
            "Bytes currently held in the conversation cache.",
            ml,
            py_int(v)?,
        );
    }
    if let Some(v) = present(field(conv, "evictions")) {
        b.add(
            "basalt_conversation_cache_evictions_total",
            "counter",
            "Conversations evicted from the conversation cache since the engine started.",
            ml,
            py_int(v)?,
        );
    }
    if let Some(v) = present(field(conv, "refused")) {
        b.add(
            "basalt_conversation_parking_refused_total",
            "counter",
            "Conversation-cache parkings refused by RAM admission since the engine started.",
            ml,
            py_int(v)?,
        );
    }

    render_conversation_parking_details(conv, b, ml)?;
    render_conversation_disk_files(conv, b, ml)?;
    render_conversation_disk_details(conv, b, ml)?;

    // `ct = p.get("conversation_totals")`; a dict renders the three restore
    // counters (serve/prometheus.py::render_prometheus).
    if let Some(ct) = &p.conversation_totals {
        render_conversation_totals(ct, b, ml);
    }

    if let Some(gaps @ Value::Object(_)) = field(m, "gaps") {
        if let Some(Value::Object(counts)) = field(gaps, "counts").filter(|x| truthy(x)) {
            for (cause, count) in counts {
                let mut cause_ml = ml.to_vec();
                cause_ml.push(("cause", cause.clone()));
                b.add(
                    "basalt_decode_gaps_over_bar_total",
                    "counter",
                    "Decode gaps over the bar by cause since the engine started.",
                    &cause_ml,
                    py_int(count)?,
                );
            }
        }
        if let Some(Value::Object(slots)) = field(gaps, "slots").filter(|x| truthy(x)) {
            for (slot, gap) in slots {
                let mut slot_ml = ml.to_vec();
                slot_ml.push(("slot", slot.clone()));
                b.add(
                    "basalt_decode_gap_last_ms",
                    "gauge",
                    "The slot's last decode gap in milliseconds.",
                    &slot_ml,
                    Num::Float(py_float(gap)?),
                );
            }
        }
        b.add(
            "basalt_decode_gap_max_ms",
            "gauge",
            "The largest decode gap over the bar since the engine started, in milliseconds.",
            ml,
            Num::Float(float_or(field(gaps, "gap_max_ms"), 0.0)?),
        );
        b.add(
            "basalt_engine_decode_busy_seconds_total",
            "counter",
            "Engine time inside the model's decode calls, in seconds: the decode windows only (no prompt reads, no first window of a request, no waits or writes). With basalt_engine_decode_tokens_total it gives the decode rate of the windows.",
            ml,
            Num::Float(float_or(field(gaps, "decode_busy_s"), 0.0)?),
        );
        b.add(
            "basalt_engine_decode_tokens_total",
            "counter",
            "Tokens from the windows counted in basalt_engine_decode_busy_seconds_total.",
            ml,
            int_or(field(gaps, "decode_tokens"), 0)?,
        );
    }
    Ok(())
}

/// The three conversation-cache restore counters of the snapshot dict, at
/// serve/prometheus.py 275-284's position (after the conversation-cache
/// families, before the gaps): each key was read with `.get(..) or 0` /
/// `or 0.0` at parse time, the seconds through /1000.0 here. Infallible - the
/// values are already parsed into [`ConversationTotals`].
fn render_conversation_totals(ct: &ConversationTotals, b: &mut Builder, ml: &[(&str, String)]) {
    b.add(
        "basalt_conversation_cache_restores_total",
        "counter",
        "Conversation-cache restores since the engine started.",
        ml,
        Num::Int(ct.restores),
    );
    b.add(
        "basalt_conversation_cache_restored_tokens_total",
        "counter",
        "Total tokens restored from the conversation cache since the engine started.",
        ml,
        Num::Int(ct.restored_tokens),
    );
    b.add(
        "basalt_conversation_cache_restore_seconds_total",
        "counter",
        "Total time spent restoring from the conversation cache in seconds since the engine started.",
        ml,
        Num::Float(ct.restored_ms / 1000.0),
    );
}

/// The per-model GPU families (expert slots, vram parts - for EVERY entry) and
/// the once-per-scrape hardware families (memory, utilization, temperature,
/// power, host RAM). Basalt: serve/prometheus.py 307-343.
fn render_gpus(m: &Value, b: &mut Builder, ml: &[(&str, String)], hw_emitted: bool) -> Result<(), String> {
    let hw = sub(m, "hardware");
    let statics: &[Value] = match field(sub(m, "hardware_static"), "gpus") {
        Some(Value::Array(a)) => a,
        _ => &[],
    };
    let gpus: &[Value] = match field(hw, "gpus") {
        Some(Value::Array(a)) => a,
        _ => &[],
    };

    for (i, g) in gpus.iter().enumerate() {
        let gname = gpu_name(g, statics, i);
        let mut mgl = ml.to_vec();
        mgl.push(("gpu", i.to_string()));
        mgl.push(("name", gname));
        if let Some(v) = present(field(g, "expert_slots")) {
            b.add(
                "basalt_gpu_expert_slots",
                "gauge",
                "Number of routed expert slots currently held on the GPU.",
                &mgl,
                py_int(v)?,
            );
        }
        if let Some(Value::Object(vp)) = field(g, "vram_parts") {
            for part in ["experts", "kv", "other"] {
                if let Some(v) = present(vp.get(part)) {
                    let mut mgl_part = mgl.clone();
                    mgl_part.push(("part", part.to_string()));
                    b.add(
                        "basalt_gpu_memory_part_bytes",
                        "gauge",
                        "GPU memory breakdown in bytes by part.",
                        &mgl_part,
                        py_int(v)?,
                    );
                }
            }
        }
    }

    if !hw_emitted {
        render_host_hardware(hw, gpus, statics, b)?;
    }
    Ok(())
}

/// The host / GPU hardware metrics, emitted once per scrape.
/// Basalt: serve/prometheus.py 323-343.
fn render_host_hardware(hw: &Value, gpus: &[Value], statics: &[Value], b: &mut Builder) -> Result<(), String> {
    for (i, g) in gpus.iter().enumerate() {
        let gname = gpu_name(g, statics, i);
        let gl = vec![("gpu", i.to_string()), ("name", gname)];
        if let Some(v) = present(field(g, "mem_used")) {
            b.add(
                "basalt_gpu_memory_used_bytes",
                "gauge",
                "GPU memory used in bytes.",
                &gl,
                py_int(v)?,
            );
        }
        if let Some(v) = present(field(g, "mem_total")) {
            b.add(
                "basalt_gpu_memory_total_bytes",
                "gauge",
                "GPU memory total in bytes.",
                &gl,
                py_int(v)?,
            );
        }
        if let Some(v) = present(field(g, "util")) {
            b.add(
                "basalt_gpu_utilization_ratio",
                "gauge",
                "GPU utilization ratio (0 to 1).",
                &gl,
                Num::Float(py_float(v)? / 100.0),
            );
        }
        if let Some(v) = present(field(g, "temp")) {
            b.add(
                "basalt_gpu_temperature_celsius",
                "gauge",
                "GPU temperature in Celsius.",
                &gl,
                Num::Float(py_float(v)?),
            );
        }
        if let Some(v) = present(field(g, "power")) {
            b.add(
                "basalt_gpu_power_watts",
                "gauge",
                "GPU power draw in Watts.",
                &gl,
                Num::Float(py_float(v)?),
            );
        }
    }
    if let Some(v) = present(field(hw, "ram_used")) {
        b.add(
            "basalt_ram_used_bytes",
            "gauge",
            "Host RAM used in bytes.",
            &[],
            py_int(v)?,
        );
    }
    if let Some(v) = present(field(hw, "ram_total")) {
        b.add(
            "basalt_ram_total_bytes",
            "gauge",
            "Host RAM total in bytes.",
            &[],
            py_int(v)?,
        );
    }
    Ok(())
}

/// `g.get("name") or (hw_static_gpus[i].get("name") if i < len else None) or
/// f"gpu{i}"`. Basalt: serve/prometheus.py 311, 326. Total: every branch is a
/// string or [`py_str`], which never raises.
fn gpu_name(g: &Value, statics: &[Value], i: usize) -> String {
    if let Some(v) = field(g, "name").filter(|x| truthy(x)) {
        return py_str(v);
    }
    if let Some(v) = statics.get(i).and_then(|sg| field(sg, "name")).filter(|x| truthy(x)) {
        return py_str(v);
    }
    format!("gpu{i}")
}

/// The host RAM breakdown, emitted once per scrape at the end, preferring the
/// entry with the larger `experts` count (a tie keeps the first).
/// Basalt: serve/prometheus.py 345-356.
fn render_ram_parts(entries: &[(Value, PromStatsInput)], b: &mut Builder) -> Result<(), String> {
    let mut ram_parts: Option<&Value> = None;
    for (m, _) in entries {
        if let Some(rp @ Value::Object(_)) = field(sub(m, "hardware"), "ram_parts") {
            let better = match ram_parts {
                None => true,
                Some(prev) => experts_greater(field(rp, "experts"), field(prev, "experts"))?,
            };
            if better {
                ram_parts = Some(rp);
            }
        }
    }
    if let Some(Value::Object(rp)) = ram_parts {
        for part in ["experts", "page_cache", "other"] {
            if let Some(v) = present(rp.get(part)) {
                b.add(
                    "basalt_ram_part_bytes",
                    "gauge",
                    "Host RAM breakdown in bytes by part.",
                    &[("part", part.to_string())],
                    py_int(v)?,
                );
            }
        }
    }
    Ok(())
}

/// The `ram_parts` rule's comparison, `(rp.get("experts") or 0) >
/// (ram_parts.get("experts") or 0)` (serve/prometheus.py 350): when both sides
/// are integers they compare as integers - Python compares them exactly, and
/// an f64 cannot tell 2**53 from 2**53+1 apart - and every other case (a
/// mixed int/float pair, floats, missing keys) goes through [`float_or`] as
/// before.
fn experts_greater(a: Option<&Value>, b: Option<&Value>) -> Result<bool, String> {
    if let (Some(x), Some(y)) = (a, b) {
        if let (Some(xi), Some(yi)) = (int_value(x), int_value(y)) {
            return Ok(xi > yi);
        }
    }
    Ok(float_or(a, 0.0)? > float_or(b, 0.0)?)
}

/// A JSON number that is an integer (not a float), as an `i128`: exact for
/// the whole u64 range, so two integers compare without going through a
/// lossy f64. `None` for floats, bools and anything else.
fn int_value(v: &Value) -> Option<i128> {
    match v {
        Value::Number(n) => n.as_i64().map(i128::from).or_else(|| n.as_u64().map(i128::from)),
        Value::Null | Value::Bool(_) | Value::String(_) | Value::Array(_) | Value::Object(_) => None,
    }
}
