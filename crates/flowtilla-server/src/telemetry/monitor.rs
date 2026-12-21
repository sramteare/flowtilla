//! The request monitor ring: the recent calls' input, output, reasoning and
//! raw response, kept per model in memory (`docs/plan.md`, lane F, TM5).
//!
//! Python: `basalt @ 0db0a4faa, serve/monitor.py` in full - the constants
//! (15-20), the helpers `_truncate` (23-24), `_line` (27-30), `_schema_type`
//! (33-47), `_offered` (50-70) and `_argument_text` (73-79), and `Monitor`
//! (82-322) plus the module-level `clear` (325-327) and `gather` (330-341).
//! The record fields, their names and their order are the Python's exactly;
//! the snapshots answer what `summary` (298-300), `detail` (302-310) and
//! `snapshot` (312-322) do, and the JSON texts are byte-identical to
//! `json.dumps(obj, ensure_ascii=False)` (`py_dumps`), pretty ones to
//! `json.dumps(obj, ensure_ascii=False, indent=2)`.
//!
//! The ring is a plain data structure: no lock, no thread, no clock, no id
//! generator of its own - the caller hands `begin`/`eat`/`finish` their
//! timestamps (`Stamp`) and ids, so a test replays a scripted sequence exactly.
//! `MonitorConfig::enabled` is the one switch (USER, 2026-12-10: the monitor is
//! on by default); a disabled ring records nothing and every method is a no-op.

use serde_json::{json, Map, Value};

/// Requests kept in memory, per model.
/// Python: `serve/monitor.py` 15.
pub const RECORDS: usize = 100;
/// Per field (input, output, reasoning, response, each tool call's arguments).
/// Python: `serve/monitor.py` 16.
pub const CHARS: usize = 131_072;
/// Offered tools kept per request.
/// Python: `serve/monitor.py` 17.
pub const TOOLS: usize = 128;
/// Parameters kept per tool.
/// Python: `serve/monitor.py` 18.
pub const TOOL_PARAMS: usize = 64;
/// Characters of a tool's or parameter's description, one line.
/// Python: `serve/monitor.py` 19.
pub const TOOL_TEXT: usize = 240;
/// Tool calls kept per request.
/// Python: `serve/monitor.py` 20.
pub const TOOL_CALLS: usize = 64;

/// The two timestamps the caller drives the ring with: `unix` stands for
/// `time.time()` and `counter` for `time.perf_counter()` (the Python reads
/// both live; the port takes them as arguments so a replay is deterministic).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stamp {
    /// `time.time()`.
    pub unix: f64,
    /// `time.perf_counter()`.
    pub counter: f64,
}

/// The one switch of the monitor; on by default (USER, 2026-12-10: the
/// monitor is "on by default", one switch turns it off).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MonitorConfig {
    /// When false, `begin`/`eat`/`reply`/`finish` do nothing and the ring stays empty.
    pub enabled: bool,
}

impl Default for MonitorConfig {
    fn default() -> Self {
        Self { enabled: true }
    }
}

/// Which API a streamed item speaks.
/// Python: `serve/monitor.py` 149 (`capture`'s `api`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Api {
    /// The `OpenAI` chat chunks (deltas).
    Openai,
    /// The `Anthropic` events, a (name, data) pair.
    Anthropic,
    /// The `Responses` API events.
    Responses,
}

/// One streamed item: an object for the `OpenAI` and `Responses` APIs, the
/// `(name, data)` pair of `Anthropic`. The Python guards each branch with
/// `isinstance` (`serve/monitor.py` 189, 197, 213) and skips the item when the
/// shape does not fit the API; the same happens here.
#[derive(Debug)]
pub enum StreamItem<'a> {
    /// A plain JSON value (an object is expected for the two JSON APIs).
    Json(&'a Value),
    /// The `Anthropic` pair (name, data).
    Anthropic(&'a Value, &'a Value),
}

/// One folded tool call.
/// Python: `serve/monitor.py` 165-182 (`_call`).
#[derive(Clone, Debug)]
pub struct Call {
    /// The call id once one arrives (the Python stores it verbatim).
    pub id: Value,
    /// The call name once one arrives.
    pub name: Value,
    /// The arguments, concatenated and truncated.
    pub arguments: String,
    /// Characters in `arguments`, kept so a fragment appends in O(fragment)
    /// instead of recounting the whole accumulated text.
    args_chars: usize,
}

impl Default for Call {
    fn default() -> Self {
        Self {
            id: Value::String(String::new()),
            name: Value::String(String::new()),
            arguments: String::new(),
            args_chars: 0,
        }
    }
}

/// A tool-call slot: the API's index or item id, read as Python reads it - as
/// a dict key (`record["_slots"].get(slot)`, `serve/monitor.py` 168): `None`
/// is a slot of its own (the Python's `None` key), a bool is its int (`True`
/// == 1, the same key), an integral float IS its integer (1.0 == 1 hashes to
/// slot 1), a non-integral float is a slot of its own (1.5 keys on itself),
/// and a container is not a slot at all (Python's `.get` raises `TypeError`
/// there - uncaught past `_eat`'s parse guard at 230 - and the port drops the
/// item rather than tear the stream down).
#[derive(Clone, Debug, PartialEq)]
enum Slot {
    Int(i64),
    Str(String),
    Null,
    /// A non-integral float index, its own slot: Python dicts key it on
    /// itself (`1.5` is not `1`), so the fold must keep it apart.
    Float(f64),
}

impl Slot {
    fn of(value: &Value) -> Option<Self> {
        match value {
            Value::Null => Some(Self::Null),
            Value::Bool(b) => Some(Self::Int(i64::from(*b))),
            Value::String(s) => Some(Self::Str(s.clone())),
            Value::Number(n) => n
                .as_i64()
                .map(Self::Int)
                .or_else(|| n.as_u64().and_then(|u| i64::try_from(u).ok()).map(Self::Int))
                .or_else(|| n.as_f64().map(float_slot)),
            Value::Array(_) | Value::Object(_) => None,
        }
    }
}

/// A float index as Python's dict key reads it (`serve/monitor.py` 168: the
/// slot is looked up with the value as given - the index taken verbatim at
/// 196 (`part.get("index", 0)`), 207, 210 and `output_index` at 221, 223,
/// 226): an integral float IS its integer - `1.0 == 1` and hashes the same,
/// so it folds into the slot `1` opened - and a non-integral one is its own
/// slot. The decimal text parses back to the integer with no `f64 as i64`
/// cast (and its lint), the workspace's whole readers' way; a float whose text
/// does not parse - non-integral, or past the integer range - is a float slot,
/// as Python's dict keys it on its own.
fn float_slot(value: f64) -> Slot {
    match value.to_string().parse::<i64>() {
        Ok(int) => Slot::Int(int),
        Err(_) => Slot::Float(value),
    }
}

/// Which of the five bounded texts were cut (`_truncate` returns the flag).
/// The Python keeps five `*_truncated` bools; clippy's
/// `struct_excessive_bools` wants them packed, so they live in one byte.
#[derive(Debug, Default, Clone, Copy)]
pub struct Truncations(u8);

impl Truncations {
    pub const INPUT: u8 = 1 << 0;
    pub const OUTPUT: u8 = 1 << 1;
    pub const REASONING: u8 = 1 << 2;
    pub const RESPONSE: u8 = 1 << 3;
    pub const TOOL_CALLS: u8 = 1 << 4;

    /// Set one flag to `on` (`serve/monitor.py` 267 assigns
    /// `record["response_truncated"] = cut` on every reply, so a short reply
    /// clears what a long one set).
    fn set(&mut self, bit: u8, on: bool) {
        if on {
            self.0 |= bit;
        } else {
            self.0 &= !bit;
        }
    }

    /// Raise one flag and keep the others (`serve/monitor.py` 182:
    /// `record["tool_calls_truncated"] = record["tool_calls_truncated"] or cut`).
    fn set_or(&mut self, bit: u8, on: bool) {
        if on {
            self.0 |= bit;
        }
    }

    #[must_use]
    pub fn has(&self, bit: u8) -> bool {
        self.0 & bit != 0
    }
}

/// One recorded request; the field set, names and order are the Python's
/// (`serve/monitor.py` 92-115), `finished_at`/`state`/`http_status`/`timings`
/// evolve exactly as `finish` (127-146), `_eat` (184-247) and `json` (249-278)
/// evolve it.
#[derive(Debug)]
pub struct Record {
    /// The request id (the caller's; the Python uses `uuid4().hex[:12]`).
    pub id: String,
    /// The request path.
    pub path: String,
    /// `req.model` or the service's model.
    pub model: Value,
    /// `time.time()` at begin.
    pub started_at: f64,
    /// `time.time()` at finish, until then `None`.
    pub finished_at: Option<f64>,
    /// `queued` / `generating` / `completed` / `error`.
    pub state: String,
    /// `bool(req.stream)`.
    pub stream: bool,
    /// `req.response_format.type` when it is an object.
    pub response_format: Option<Value>,
    /// The request body pretty-printed, truncated.
    pub input: String,
    /// The streamed text.
    pub output: String,
    /// Characters in `output`, kept so an item appends in O(delta) instead of
    /// recounting the whole accumulated text.
    output_chars: usize,
    /// The streamed reasoning.
    pub reasoning: String,
    /// Characters in `reasoning`, kept as for `output_chars`.
    reasoning_chars: usize,
    /// The JSON reply body.
    pub response: String,
    /// Which of the bounded texts were cut.
    pub truncated: Truncations,
    /// The offered tools (`serve/monitor.py` 50-70), bounded.
    pub tools: Vec<Value>,
    /// The folded tool calls, bounded.
    pub tool_calls: Vec<Call>,
    slots: Vec<(Slot, usize)>,
    /// `{"message": ...}` of an error reply.
    pub error: Option<Value>,
    /// The HTTP status.
    pub http_status: Option<i64>,
    /// The last usage seen.
    pub usage: Value,
    /// The last timings seen.
    pub timings: Value,
    /// Finish minus begin.
    pub wallclock_s: Option<f64>,
    /// The first content/reasoning/call.
    pub first_token_s: Option<f64>,
    clock: f64,
    cleared: bool,
    /// Whether `finish` closed this request. The Python keeps the record on its
    /// own thread's `trace` and `finish` sets it back to `None` (`serve/monitor.py`
    /// 127-146), so `capture` (151-154) and `json` (251-253) find nothing to record
    /// afterwards; this flag is that `None`.
    closed: bool,
}

/// The monitor of one model.
#[derive(Debug)]
pub struct MonitorRing {
    model: Value,
    config: MonitorConfig,
    records: Vec<Record>,
}

impl MonitorRing {
    /// The served name this ring holds (`MonitorRing::new`'s `svc_model`):
    /// the hub selects a ring by the served name a feed message names.
    #[must_use]
    pub fn served_name(&self) -> &str {
        self.model.as_str().unwrap_or("")
    }

    /// A ring for one service whose `model` answers `req.model` when the
    /// request names none.
    #[must_use]
    pub fn new(svc_model: Value, config: MonitorConfig) -> Self {
        Self {
            model: svc_model,
            config,
            records: Vec::new(),
        }
    }

    /// Whether this ring records (USER, 2026-12-10).
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.config.enabled
    }

    /// The records kept, oldest first.
    #[must_use]
    pub fn records(&self) -> &[Record] {
        &self.records
    }

    /// How many records the ring holds.
    #[must_use]
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Whether the ring holds nothing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Open one request (`serve/monitor.py` 92-115): the record joins the ring
    /// (`deque(maxlen=RECORDS)` - a 101st record drops the oldest, in flight
    /// or not, and that one finishes as a no-op).
    pub fn begin(&mut self, id: &str, path: &str, req: &Value, stamp: Stamp) {
        if !self.config.enabled {
            return;
        }
        let raw = py_dumps(req, Some(2));
        let (input, input_truncated) = truncate(&raw);
        let model = match req.get("model") {
            Some(value) if py_truthy(value) => value.clone(),
            _ => self.model.clone(),
        };
        let response_format = req
            .get("response_format")
            .filter(|fmt| fmt.is_object())
            .and_then(|fmt| fmt.get("type"))
            .cloned();
        let stream = req.get("stream").is_some_and(py_truthy);
        let tools = offered(req.get("tools").unwrap_or(&Value::Null));
        let mut record = Record {
            id: id.to_owned(),
            path: path.to_owned(),
            model,
            started_at: stamp.unix,
            finished_at: None,
            state: "queued".to_owned(),
            stream,
            response_format,
            input,
            output: String::new(),
            output_chars: 0,
            reasoning: String::new(),
            reasoning_chars: 0,
            response: String::new(),
            truncated: Truncations::default(),
            tools,
            tool_calls: Vec::new(),
            slots: Vec::new(),
            error: None,
            http_status: None,
            usage: Value::Object(Map::new()),
            timings: Value::Object(Map::new()),
            wallclock_s: None,
            first_token_s: None,
            clock: stamp.counter,
            cleared: false,
            closed: false,
        };
        record.truncated.set(Truncations::INPUT, input_truncated);
        if self.records.len() >= RECORDS {
            self.records.remove(0);
        }
        self.records.push(record);
    }

    /// Fold one streamed item into the record with this id
    /// (`serve/monitor.py` 149-163 `capture` and 184-247 `_eat`); an unknown
    /// id is what `capture` does without a record: nothing is recorded. A record
    /// `finish` already closed stays untouched, as Python's `capture` does once
    /// `trace.record` is `None` (`serve/monitor.py` 151-154).
    ///
    /// `stamp` is the caller's `time.perf_counter()` at this chunk (as `finish`
    /// takes its own): `first_token_s` is measured against THAT chunk's counter
    /// and the record's OWN `clock`, never a ring-wide counter another request's
    /// `begin` may have moved (`serve/monitor.py` 245-247).
    pub fn eat(&mut self, id: &str, api: Api, item: &StreamItem<'_>, stamp: Stamp) {
        if !self.config.enabled {
            return;
        }
        let Some(index) = self.find(id) else { return };
        if self.records[index].closed {
            return;
        }
        let Some(parsed) = parse_item(api, item) else { return };
        if parsed.content.is_empty()
            && parsed.reasoning.is_empty()
            && parsed.usage.is_none()
            && parsed.timings.is_none()
            && parsed.calls.is_empty()
        {
            return;
        }
        let had_calls = !parsed.calls.is_empty();
        let record = &mut self.records[index];
        for call in parsed.calls {
            fold_call(record, call.slot, call.id, call.name, &call.arguments, call.whole);
        }
        if !parsed.content.is_empty() {
            let cut = append_bounded(&mut record.output, &mut record.output_chars, &parsed.content);
            record.truncated.set(Truncations::OUTPUT, cut);
        }
        if !parsed.reasoning.is_empty() {
            let cut = append_bounded(&mut record.reasoning, &mut record.reasoning_chars, &parsed.reasoning);
            record.truncated.set(Truncations::REASONING, cut);
        }
        if let Some(usage) = parsed.usage {
            record.usage = usage;
        }
        if let Some(timings) = parsed.timings {
            record.timings = timings;
        }
        let first = !parsed.content.is_empty() || !parsed.reasoning.is_empty() || had_calls;
        if first && record.first_token_s.is_none() {
            record.first_token_s = Some(py_round(stamp.counter - record.clock, 3));
            "generating".clone_into(&mut record.state);
        }
    }

    /// The JSON reply for the request (`serve/monitor.py` 249-278 `json`):
    /// the compact body, the status, the folded replied calls, usage and
    /// timings. A record `finish` already closed stays untouched, as Python's
    /// `json` does once `trace.record` is `None` (`serve/monitor.py` 251-253).
    pub fn reply(&mut self, id: &str, code: i64, obj: &Value) {
        if !self.config.enabled {
            return;
        }
        let Some(index) = self.find(id) else { return };
        if self.records[index].closed {
            return;
        }
        let raw = py_dumps(obj, None);
        let (body, cut) = truncate(&raw);
        let mut error: Option<Value> = None;
        if code >= 400 {
            if let Some(obj_map) = obj.as_object() {
                match obj_map.get("error") {
                    Some(Value::Object(detail)) => {
                        let message = detail
                            .get("message")
                            .filter(|v| py_truthy(v))
                            .or_else(|| detail.get("type").filter(|v| py_truthy(v)))
                            .cloned()
                            .unwrap_or_else(|| Value::String("error".to_owned()));
                        error = Some(json!({"message": message}));
                    }
                    Some(value) if py_truthy(value) => {
                        error = Some(json!({"message": py_str(value)}));
                    }
                    _ => {}
                }
            }
        }
        let record = &mut self.records[index];
        record.http_status = Some(code);
        record.response = body;
        record.truncated.set(Truncations::RESPONSE, cut);
        if let Some(error) = error {
            record.error = Some(error);
            "error".clone_into(&mut record.state);
        }
        if let Some(obj_map) = obj.as_object() {
            if record.tool_calls.is_empty() {
                for (n, (call_id, name, arguments)) in replied_calls(obj_map).into_iter().enumerate() {
                    let name = match name {
                        Some(value) if py_truthy(&value) => value,
                        _ => Value::String("tool".to_owned()),
                    };
                    fold_call(
                        record,
                        Slot::Int(i64::try_from(n).unwrap_or(i64::MAX)),
                        call_id,
                        Some(name),
                        &arguments,
                        true,
                    );
                }
            }
            if let Some(usage) = obj_map.get("usage").filter(|v| v.is_object()) {
                record.usage = usage.clone();
            }
            if let Some(timings) = obj_map.get("timings").filter(|v| v.is_object()) {
                record.timings = timings.clone();
            }
        }
    }

    /// Close a record (`serve/monitor.py` 127-146 `finish`): safe twice, and a
    /// no-op once the record left the ring (dropped by the cap or cleared).
    pub fn finish(&mut self, id: &str, stamp: Stamp, last_timings: Option<&Value>) {
        if !self.config.enabled {
            return;
        }
        let Some(index) = self.find(id) else { return };
        let record = &mut self.records[index];
        if record.closed {
            return;
        }
        if record.cleared {
            self.records.remove(index);
            return;
        }
        if record.finished_at.is_none() {
            record.finished_at = Some(stamp.unix);
            record.wallclock_s = Some(py_round(stamp.counter - record.clock, 3));
            if record.http_status.is_none() && record.state != "error" {
                record.http_status = Some(200);
            }
            if record.state != "error" {
                "completed".clone_into(&mut record.state);
            }
            // `if not record["timings"]` (`serve/monitor.py` 142): every
            // non-empty value survives the finish, a dict or not.
            if !py_truthy(&record.timings) {
                if let Some(last) = last_timings.filter(|v| v.is_object()) {
                    record.timings = last.clone();
                }
            }
        }
        record.closed = true;
    }

    /// Forget the finished requests; those still running stay until they
    /// finish and are dropped then (`serve/monitor.py` 117-125).
    pub fn clear(&mut self) -> usize {
        let mut running = Vec::new();
        for mut record in std::mem::take(&mut self.records) {
            if record.finished_at.is_none() {
                record.cleared = true;
                running.push(record);
            }
        }
        let remaining = running.len();
        self.records = running;
        remaining
    }

    /// This model's answer (`serve/monitor.py` 312-322): without an id the
    /// summaries newest first and the `in_flight` the caller knows (the
    /// Python's `len(svc.live_reqs)`), with an id the one detail or `None`.
    #[must_use]
    pub fn snapshot(&self, in_flight: usize, request_id: Option<&str>) -> Option<Value> {
        if let Some(request_id) = request_id.filter(|id| !id.is_empty()) {
            return self
                .records
                .iter()
                .rev()
                .find(|record| record.id == request_id)
                .map(Record::detail);
        }
        let requests: Vec<Value> = self.records.iter().rev().map(Record::summary).collect();
        Some(json!({"requests": requests, "in_flight": Value::from(in_flight)}))
    }

    /// The newest record with this id, matching `snapshot`'s id walk (which is
    /// `serve/monitor.py` 317-321 newest first): the ring does not enforce
    /// unique ids, and every read of an id must name the same record.
    fn find(&self, id: &str) -> Option<usize> {
        self.records.iter().rposition(|record| record.id == id)
    }
}

impl Record {
    /// The list row (`serve/monitor.py` 298-300 `summary`): every field but
    /// the long texts, the tools, the calls and the private ones, in the
    /// record's own order.
    #[must_use]
    pub fn summary(&self) -> Value {
        let mut row = Map::new();
        row.insert("id".to_owned(), Value::String(self.id.clone()));
        row.insert("path".to_owned(), Value::String(self.path.clone()));
        row.insert("model".to_owned(), self.model.clone());
        row.insert("started_at".to_owned(), Value::from(self.started_at));
        row.insert(
            "finished_at".to_owned(),
            self.finished_at.map_or(Value::Null, Value::from),
        );
        row.insert("state".to_owned(), Value::String(self.state.clone()));
        row.insert("stream".to_owned(), Value::from(self.stream));
        row.insert(
            "response_format".to_owned(),
            self.response_format.clone().unwrap_or(Value::Null),
        );
        row.insert(
            "input_truncated".to_owned(),
            Value::from(self.truncated.has(Truncations::INPUT)),
        );
        row.insert(
            "output_truncated".to_owned(),
            Value::from(self.truncated.has(Truncations::OUTPUT)),
        );
        row.insert(
            "reasoning_truncated".to_owned(),
            Value::from(self.truncated.has(Truncations::REASONING)),
        );
        row.insert(
            "response_truncated".to_owned(),
            Value::from(self.truncated.has(Truncations::RESPONSE)),
        );
        row.insert(
            "tool_calls_truncated".to_owned(),
            Value::from(self.truncated.has(Truncations::TOOL_CALLS)),
        );
        row.insert("error".to_owned(), self.error.clone().unwrap_or(Value::Null));
        row.insert(
            "http_status".to_owned(),
            self.http_status.map_or(Value::Null, Value::from),
        );
        row.insert("usage".to_owned(), self.usage.clone());
        row.insert("timings".to_owned(), self.timings.clone());
        row.insert(
            "wallclock_s".to_owned(),
            self.wallclock_s.map_or(Value::Null, Value::from),
        );
        row.insert(
            "first_token_s".to_owned(),
            self.first_token_s.map_or(Value::Null, Value::from),
        );
        Value::Object(row)
    }

    /// The full record (`serve/monitor.py` 302-310 `detail`), with the
    /// `predicted_per_second` the detail adds when `timings` lacks it.
    #[must_use]
    pub fn detail(&self) -> Value {
        let mut out = Map::new();
        out.insert("id".to_owned(), Value::String(self.id.clone()));
        out.insert("path".to_owned(), Value::String(self.path.clone()));
        out.insert("model".to_owned(), self.model.clone());
        out.insert("started_at".to_owned(), Value::from(self.started_at));
        out.insert(
            "finished_at".to_owned(),
            self.finished_at.map_or(Value::Null, Value::from),
        );
        out.insert("state".to_owned(), Value::String(self.state.clone()));
        out.insert("stream".to_owned(), Value::from(self.stream));
        out.insert(
            "response_format".to_owned(),
            self.response_format.clone().unwrap_or(Value::Null),
        );
        out.insert("input".to_owned(), Value::String(self.input.clone()));
        out.insert(
            "input_truncated".to_owned(),
            Value::from(self.truncated.has(Truncations::INPUT)),
        );
        out.insert("output".to_owned(), Value::String(self.output.clone()));
        out.insert(
            "output_truncated".to_owned(),
            Value::from(self.truncated.has(Truncations::OUTPUT)),
        );
        out.insert("reasoning".to_owned(), Value::String(self.reasoning.clone()));
        out.insert(
            "reasoning_truncated".to_owned(),
            Value::from(self.truncated.has(Truncations::REASONING)),
        );
        out.insert("response".to_owned(), Value::String(self.response.clone()));
        out.insert(
            "response_truncated".to_owned(),
            Value::from(self.truncated.has(Truncations::RESPONSE)),
        );
        out.insert("tools".to_owned(), Value::Array(self.tools.clone()));
        out.insert(
            "tool_calls".to_owned(),
            Value::Array(
                self.tool_calls
                    .iter()
                    .map(|call| {
                        let mut row = Map::new();
                        row.insert("id".to_owned(), call.id.clone());
                        row.insert("name".to_owned(), call.name.clone());
                        row.insert("arguments".to_owned(), Value::String(call.arguments.clone()));
                        Value::Object(row)
                    })
                    .collect(),
            ),
        );
        out.insert(
            "tool_calls_truncated".to_owned(),
            Value::from(self.truncated.has(Truncations::TOOL_CALLS)),
        );
        out.insert("error".to_owned(), self.error.clone().unwrap_or(Value::Null));
        out.insert(
            "http_status".to_owned(),
            self.http_status.map_or(Value::Null, Value::from),
        );
        out.insert("usage".to_owned(), self.usage.clone());
        out.insert("timings".to_owned(), detail_timings(&self.timings));
        out.insert(
            "wallclock_s".to_owned(),
            self.wallclock_s.map_or(Value::Null, Value::from),
        );
        out.insert(
            "first_token_s".to_owned(),
            self.first_token_s.map_or(Value::Null, Value::from),
        );
        Value::Object(out)
    }
}

/// `serve/monitor.py` 302-310: `timings` with `predicted_per_second` added
/// when absent and `generated` / `decode_ms` allow it (`round(x, 1)`).
fn detail_timings(timings: &Value) -> Value {
    let Some(map) = timings.as_object().cloned() else {
        return if py_truthy(timings) {
            timings.clone()
        } else {
            Value::Object(Map::new())
        };
    };
    let mut map = map;
    if !map.contains_key("predicted_per_second") {
        let generated = map.get("generated").and_then(Value::as_f64);
        let decode_ms = map.get("decode_ms").and_then(Value::as_f64);
        if let (Some(generated), Some(decode_ms)) = (generated, decode_ms) {
            if decode_ms.partial_cmp(&0.0).is_some_and(std::cmp::Ordering::is_ne) {
                map.insert(
                    "predicted_per_second".to_owned(),
                    Value::from(py_round(generated / (decode_ms / 1000.0), 1)),
                );
            }
        }
    }
    Value::Object(map)
}

/// What the routes read: every configured model's monitor answer and the
/// clear over all of them - `serve/monitor.py` 325-341 behind the handler's
/// two doors. The hub that stores the rings implements this (with its own
/// lock); a test implements it over plain rings.
pub trait MonitorHub: Send + Sync {
    /// `serve/monitor.py` 330-341 `gather` over every model: `Some` with the
    /// list or the found detail, `None` when `request_id` is set and no model
    /// holds the record. Answered asynchronously: a hub that stores its rings
    /// behind an actor answers over a channel, and the handler awaits it
    /// without holding a worker. The id is owned so the future borrows
    /// nothing from the request.
    fn gather(&self, request_id: Option<String>) -> futures_util::future::BoxFuture<'_, Option<Value>>;

    /// `serve/monitor.py` 325-327 `clear` over every model: `{"remaining": n}`.
    /// Answered asynchronously like [`MonitorHub::gather`].
    fn clear(&self) -> futures_util::future::BoxFuture<'_, Value>;
}

/// The monitor's answer over every model (`serve/monitor.py` 330-341): with
/// an id the first model that holds the record, its detail; without one every
/// model's summaries in one list, newest first by `started_at` (the order the
/// parts came in is kept on a tie, as `sorted(..., reverse=True)` does), the
/// `in_flight` summed and `capacity` `RECORDS` per model.
#[must_use]
pub fn gather(models: &[Model<'_>], request_id: Option<&str>) -> Option<Value> {
    if let Some(request_id) = request_id.filter(|id| !id.is_empty()) {
        return models
            .iter()
            .find_map(|model| model.ring.snapshot(model.in_flight, Some(request_id)));
    }
    let mut requests: Vec<Value> = models
        .iter()
        .filter_map(|model| model.ring.snapshot(model.in_flight, None))
        .flat_map(|part| part["requests"].as_array().cloned().unwrap_or_default())
        .collect();
    requests.sort_by(|a, b| {
        let (Some(x), Some(y)) = (a["started_at"].as_f64(), b["started_at"].as_f64()) else {
            return std::cmp::Ordering::Equal;
        };
        y.partial_cmp(&x).unwrap_or(std::cmp::Ordering::Equal)
    });
    let in_flight: usize = models.iter().map(|model| model.in_flight).sum();
    Some(json!({
        "requests": requests,
        "in_flight": Value::from(in_flight),
        "capacity": Value::from(RECORDS * models.len()),
    }))
}

/// One model with what the handler reads beside its ring: the `in_flight`
/// the Python takes from `len(svc.live_reqs)` (`serve/monitor.py` 312-322).
#[derive(Debug)]
pub struct Model<'a> {
    /// The model's ring.
    pub ring: &'a MonitorRing,
    /// `len(svc.live_reqs)`.
    pub in_flight: usize,
}

/// `clear` over every model (`serve/monitor.py` 325-327): the count left are
/// those still in flight.
#[must_use]
pub fn clear(models: &mut [MonitorRing]) -> Value {
    let remaining: usize = models.iter_mut().map(MonitorRing::clear).sum();
    json!({"remaining": Value::from(remaining)})
}

/// `serve/monitor.py` 23-24: cut at `CHARS` characters (Python counts Unicode
/// scalar values, not bytes) and say whether anything was cut.
fn truncate(value: &str) -> (String, bool) {
    let mut rest = value.chars();
    let kept: String = rest.by_ref().take(CHARS).collect();
    (kept, rest.next().is_some())
}

/// Append `delta` to a bounded text already holding `chars` characters,
/// keeping the first `CHARS` characters of the whole and reporting whether
/// anything was cut - the same text and flag `truncate` on the concatenation
/// would give, in O(delta): the stored count says how much room is left, so
/// the accumulated text is never cloned or rescanned (`serve/monitor.py`
/// `_TextBuf.append` appends until the field reaches `CHARS` and then marks
/// it truncated).
fn append_bounded(buf: &mut String, chars: &mut usize, delta: &str) -> bool {
    if *chars >= CHARS {
        return true;
    }
    let room = CHARS - *chars;
    let mut taken = 0usize;
    let mut cut = false;
    for c in delta.chars() {
        if taken >= room {
            cut = true;
            break;
        }
        buf.push(c);
        taken += 1;
    }
    *chars += taken;
    cut
}

/// Python's whitespace for `str.split()` with no argument
/// (`serve/monitor.py` 29): the Unicode `White_Space` property - what
/// [`char::is_whitespace`] tests - plus U+001C-U+001F, the file, group, record
/// and unit separators, which are whitespace to Python and not to Rust.
fn py_whitespace(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{1c}' | '\u{1d}' | '\u{1e}' | '\u{1f}')
}

/// `serve/monitor.py` 27-30: a description cut to one bounded line.
fn line(value: Option<&Value>) -> String {
    let text = value.map_or(String::new(), |v| if py_truthy(v) { py_str(v) } else { String::new() });
    let collapsed: Vec<&str> = text
        .split(|c: char| py_whitespace(c))
        .filter(|word| !word.is_empty())
        .collect();
    let joined = collapsed.join(" ");
    let count = joined.chars().count();
    if count <= TOOL_TEXT {
        return joined;
    }
    let kept: String = joined.chars().take(TOOL_TEXT - 1).collect();
    let trimmed = kept.trim_end();
    trimmed.to_owned() + "…"
}

/// `serve/monitor.py` 33-47: the schema type's one-line word.
fn schema_type(spec: &Value) -> String {
    let Some(obj) = spec.as_object() else {
        return String::new();
    };
    let mut kind = obj.get("type").cloned().unwrap_or(Value::Null);
    if let Value::Array(parts) = &kind {
        kind = Value::String(parts.iter().map(py_str).collect::<Vec<_>>().join(" | "));
    }
    if !py_truthy(&kind) {
        let options = obj
            .get("anyOf")
            .filter(|v| py_truthy(v))
            .or_else(|| obj.get("oneOf").filter(|v| py_truthy(v)));
        if let Some(Value::Array(options)) = options {
            kind = Value::String(
                options
                    .iter()
                    .map(schema_type)
                    .filter(|t| !t.is_empty())
                    .collect::<Vec<_>>()
                    .join(" | "),
            );
        } else if obj.contains_key("enum") {
            kind = Value::String("enum".to_owned());
        }
    }
    if kind == Value::String("array".to_owned()) {
        if let Some(items) = obj.get("items").filter(|v| v.is_object()) {
            if items.get("type").is_some_and(py_truthy) {
                kind = Value::String(format!("array of {}", schema_type(items)));
            }
        }
    }
    if py_truthy(&kind) {
        py_str(&kind)
    } else {
        String::new()
    }
}

/// `serve/monitor.py` 50-70: the request's tools as `[{name, description,
/// params: [{name, type, required, description}]}]`, bounded.
fn offered(tools: &Value) -> Vec<Value> {
    let mut out = Vec::new();
    let Some(list) = tools.as_array() else {
        return out;
    };
    for tool in list.iter().take(TOOLS) {
        let Some(tool_map) = tool.as_object() else { continue };
        let inner = tool_map.get("function").filter(|f| f.is_object());
        let function: &Map<String, Value> = inner.and_then(Value::as_object).unwrap_or(tool_map);
        let name = function
            .get("name")
            .filter(|v| py_truthy(v))
            .or_else(|| tool_map.get("type").filter(|v| py_truthy(v)));
        let Some(name) = name else { continue };
        let schema = function
            .get("parameters")
            .filter(|v| py_truthy(v))
            .or_else(|| function.get("input_schema").filter(|v| py_truthy(v)))
            .cloned()
            .unwrap_or(Value::Object(Map::new()));
        let props = schema
            .as_object()
            .and_then(|map| map.get("properties"))
            .and_then(Value::as_object);
        let needed = schema.get("required").and_then(Value::as_array);
        let params: Vec<Value> = props
            .into_iter()
            .flat_map(|map| map.iter().take(TOOL_PARAMS))
            .map(|(pname, spec)| {
                let spec_map = spec.as_object().cloned().unwrap_or_default();
                let wanted = Value::String(pname.clone());
                let required = needed.is_some_and(|list| list.contains(&wanted));
                let mut param = Map::new();
                param.insert("name".to_owned(), Value::String(pname.clone()));
                param.insert("type".to_owned(), Value::String(schema_type(spec)));
                param.insert("required".to_owned(), Value::from(required));
                param.insert(
                    "description".to_owned(),
                    Value::String(line(spec_map.get("description"))),
                );
                Value::Object(param)
            })
            .collect();
        let mut row = Map::new();
        row.insert("name".to_owned(), Value::String(py_str(name)));
        row.insert(
            "description".to_owned(),
            Value::String(line(function.get("description"))),
        );
        row.insert("params".to_owned(), Value::Array(params));
        out.push(Value::Object(row));
    }
    out
}

/// `serve/monitor.py` 73-79: a replied call's arguments as text - a string
/// stays itself, anything else is the pretty `json.dumps`.
fn argument_text(value: &Value) -> String {
    if let Value::String(s) = value {
        s.clone()
    } else {
        py_dumps(value, Some(2))
    }
}

/// `serve/monitor.py` 165-182: fold one tool-call fragment into the record's
/// call for `slot`.
fn fold_call(
    record: &mut Record,
    slot: Slot,
    call_id: Option<Value>,
    name: Option<Value>,
    arguments: &str,
    whole: bool,
) {
    let index = if let Some((_, index)) = record.slots.iter().find(|(s, _)| *s == slot) {
        *index
    } else {
        if record.tool_calls.len() >= TOOL_CALLS {
            return;
        }
        record.tool_calls.push(Call::default());
        let index = record.tool_calls.len() - 1;
        record.slots.push((slot, index));
        index
    };
    let call = &mut record.tool_calls[index];
    if let Some(call_id) = call_id {
        call.id = call_id;
    }
    if let Some(name) = name {
        call.name = name;
    }
    if !arguments.is_empty() {
        let cut = if whole {
            let (kept, cut) = truncate(arguments);
            call.args_chars = kept.chars().count();
            call.arguments = kept;
            cut
        } else {
            append_bounded(&mut call.arguments, &mut call.args_chars, arguments)
        };
        record.truncated.set_or(Truncations::TOOL_CALLS, cut);
    }
}

/// One parsed call fragment (`serve/monitor.py` 187-236: the `calls` tuples
/// and their fold).
struct CallFrag {
    slot: Slot,
    id: Option<Value>,
    name: Option<Value>,
    arguments: String,
    whole: bool,
}

/// What one item carries (`serve/monitor.py` 184-247 `_eat`'s parse part);
/// `None` is the `except (AttributeError, IndexError, TypeError, KeyError):
/// return` - the item is skipped whole, content and all.
struct Parsed {
    content: String,
    reasoning: String,
    usage: Option<Value>,
    timings: Option<Value>,
    calls: Vec<CallFrag>,
}

/// The truthy text of `key` (`... or ""`); a truthy non-string is what the
/// Python would crash on (`str + int`) - the port reads it as empty, the one
/// documented divergence (see the run report).
fn text_of(map: &Map<String, Value>, key: &str) -> String {
    map.get(key)
        .filter(|v| py_truthy(v))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned()
}

/// `map.get(key)` as a slot, the caller's `default` when the key is absent -
/// the Python's `.get(key, default)` with the value taken verbatim: the index
/// at `serve/monitor.py` 196 (`part.get("index", 0)`) and 207, 210
/// (`data.get("index", 0)`), so a missing index is the integer 0 and a float
/// index folds as [`float_slot`] reads it. `None` is a value that is not a
/// slot at all (a container: Python's `.get` raises `TypeError` on the key).
fn slot_of(map: &Map<String, Value>, key: &str, default: Slot) -> Option<Slot> {
    match map.get(key) {
        None => Some(default),
        Some(value) => Slot::of(value),
    }
}

/// `map.get(key)` as a slot, falling back to `fallback[fallback_key]` when
/// the key is absent - the Python's `.get(key, fallback.get(other))`: the
/// `output_index` at `serve/monitor.py` 221 and 226
/// (`item.get("output_index", it.get("id"))`) and 223
/// (`item.get("output_index", item.get("item_id"))`), so a missing index is
/// the item's id (or `None` when the item has none - a slot of its own).
fn slot_at(map: &Map<String, Value>, key: &str, fallback: &Map<String, Value>, fallback_key: &str) -> Option<Slot> {
    match map.get(key) {
        Some(value) => Slot::of(value),
        None => Slot::of(fallback.get(fallback_key).unwrap_or(&Value::Null)),
    }
}

fn parse_item(api: Api, item: &StreamItem<'_>) -> Option<Parsed> {
    match api {
        Api::Openai => parse_openai(item),
        Api::Anthropic => parse_anthropic(item),
        Api::Responses => parse_responses(item),
    }
}

fn parse_openai(item: &StreamItem<'_>) -> Option<Parsed> {
    let StreamItem::Json(value) = item else {
        return None;
    };
    let obj = value.as_object()?;
    let empty = Map::new();
    let default_choices = vec![Value::Object(Map::new())];
    let choice_list: &Vec<Value> = match obj.get("choices").filter(|c| py_truthy(c)) {
        Some(Value::Array(list)) => list,
        Some(_) => return None,
        None => &default_choices,
    };
    let choice: &Map<String, Value> = match choice_list.first() {
        Some(Value::Object(choice)) => choice,
        None => &empty,
        Some(_) => return None,
    };
    let delta_value = choice.get("delta").filter(|d| py_truthy(d));
    let delta: &Map<String, Value> = match delta_value {
        None => &empty,
        Some(Value::Object(d)) => d,
        Some(_) => return None,
    };
    let mut calls = Vec::new();
    if let Some(tool_calls) = delta.get("tool_calls").filter(|v| py_truthy(v)) {
        let parts = tool_calls.as_array()?;
        for part in parts {
            let part = part.as_object()?;
            let slot = slot_of(part, "index", Slot::Int(0))?;
            let function_value = part.get("function").filter(|v| py_truthy(v));
            let function: &Map<String, Value> = match function_value {
                None => &empty,
                Some(Value::Object(f)) => f,
                Some(_) => return None,
            };
            calls.push(CallFrag {
                slot,
                id: part.get("id").filter(|v| py_truthy(v)).cloned(),
                name: function.get("name").filter(|v| py_truthy(v)).cloned(),
                arguments: text_of(function, "arguments"),
                whole: false,
            });
        }
    }
    Some(Parsed {
        content: text_of(delta, "content"),
        reasoning: text_of(delta, "reasoning_content"),
        usage: obj.get("usage").filter(|v| py_truthy(v)).cloned(),
        timings: obj.get("timings").filter(|v| py_truthy(v)).cloned(),
        calls,
    })
}

fn parse_anthropic(item: &StreamItem<'_>) -> Option<Parsed> {
    let StreamItem::Anthropic(name, data) = item else {
        return None;
    };
    let empty = Map::new();
    let name = name.as_str().unwrap_or("");
    let data: &Map<String, Value> = match data.as_object() {
        Some(data) => data,
        None => &empty,
    };
    let delta_value = data.get("delta").filter(|d| py_truthy(d));
    let delta: &Map<String, Value> = match delta_value {
        None => &empty,
        Some(Value::Object(d)) => d,
        Some(_) => return None,
    };
    let kind = delta.get("type").and_then(Value::as_str).unwrap_or("");
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut calls = Vec::new();
    if kind == "text_delta" {
        content = text_of(delta, "text");
    } else if kind == "thinking_delta" {
        reasoning = text_of(delta, "thinking");
    } else if kind == "input_json_delta" {
        let slot = slot_of(data, "index", Slot::Int(0))?;
        calls.push(CallFrag {
            slot,
            id: None,
            name: None,
            arguments: text_of(delta, "partial_json"),
            whole: false,
        });
    }
    let block_value = data.get("content_block").filter(|v| py_truthy(v));
    let block: &Map<String, Value> = match block_value {
        None => &empty,
        Some(Value::Object(b)) => b,
        Some(_) => return None,
    };
    if name == "content_block_start" && block.get("type").and_then(Value::as_str) == Some("tool_use") {
        let slot = slot_of(data, "index", Slot::Int(0))?;
        calls.push(CallFrag {
            slot,
            id: block.get("id").filter(|v| py_truthy(v)).cloned(),
            name: block.get("name").filter(|v| py_truthy(v)).cloned(),
            arguments: String::new(),
            whole: false,
        });
    }
    let usage = if name == "message_delta" {
        data.get("usage").filter(|v| py_truthy(v)).cloned()
    } else {
        None
    };
    Some(Parsed {
        content,
        reasoning,
        usage,
        timings: None,
        calls,
    })
}

fn parse_responses(item: &StreamItem<'_>) -> Option<Parsed> {
    let StreamItem::Json(value) = item else {
        return None;
    };
    let obj = value.as_object()?;
    let empty = Map::new();
    let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut usage: Option<Value> = None;
    let mut calls = Vec::new();
    if kind == "response.output_text.delta" {
        content = text_of(obj, "delta");
    } else if kind == "response.reasoning_text.delta" {
        reasoning = text_of(obj, "delta");
    } else if kind == "response.output_item.added" || kind == "response.output_item.done" {
        let nested = obj.get("item").filter(|v| py_truthy(v));
        let it: &Map<String, Value> = match nested {
            Some(Value::Object(it)) => it,
            None => &empty,
            Some(_) => return None,
        };
        if it.get("type").and_then(Value::as_str) == Some("function_call") {
            let slot = slot_at(obj, "output_index", it, "id")?;
            let id = it
                .get("call_id")
                .filter(|v| py_truthy(v))
                .or_else(|| it.get("id").filter(|v| py_truthy(v)))
                .cloned();
            calls.push(CallFrag {
                slot,
                id,
                name: it.get("name").filter(|v| py_truthy(v)).cloned(),
                arguments: if kind == "response.output_item.done" {
                    text_of(it, "arguments")
                } else {
                    String::new()
                },
                whole: kind == "response.output_item.done",
            });
        }
    } else if kind == "response.function_call_arguments.delta" {
        let slot = slot_at(obj, "output_index", obj, "item_id")?;
        calls.push(CallFrag {
            slot,
            id: None,
            name: None,
            arguments: text_of(obj, "delta"),
            whole: false,
        });
    } else if kind == "response.completed" || kind == "response.incomplete" {
        let response = obj.get("response").filter(|v| py_truthy(v));
        let response: &Map<String, Value> = match response {
            Some(Value::Object(r)) => r,
            None => &empty,
            Some(_) => return None,
        };
        usage = response.get("usage").filter(|v| py_truthy(v)).cloned();
    }
    Some(Parsed {
        content,
        reasoning,
        usage,
        timings: None,
        calls,
    })
}

/// `serve/monitor.py` 280-295 `_replied_calls`: the `(id, name, arguments)` of
/// the tool calls in a finished reply of any of the three APIs. The Python's
/// generator stops at the first shape that raises (after what it already
/// yielded); the same early bail is here.
fn replied_calls(obj: &Map<String, Value>) -> Vec<(Option<Value>, Option<Value>, String)> {
    let mut out = Vec::new();
    let empty = Map::new();
    if let Some(choices) = obj.get("choices").filter(|v| py_truthy(v)) {
        let Some(choices) = choices.as_array() else {
            return out;
        };
        for choice in choices {
            let Some(choice) = choice.as_object() else {
                return out;
            };
            let message_value = choice.get("message").filter(|v| py_truthy(v));
            let message: &Map<String, Value> = match message_value {
                Some(Value::Object(m)) => m,
                None => &empty,
                Some(_) => return out,
            };
            if let Some(tool_calls) = message.get("tool_calls").filter(|v| py_truthy(v)) {
                let Some(tool_calls) = tool_calls.as_array() else {
                    return out;
                };
                for call in tool_calls {
                    let Some(call) = call.as_object() else {
                        return out;
                    };
                    let function_value = call.get("function").filter(|v| py_truthy(v));
                    let function: &Map<String, Value> = match function_value {
                        Some(Value::Object(f)) => f,
                        None => &empty,
                        Some(_) => return out,
                    };
                    out.push((
                        call.get("id").filter(|v| py_truthy(v)).cloned(),
                        function.get("name").filter(|v| py_truthy(v)).cloned(),
                        argument_text(function.get("arguments").unwrap_or(&Value::Null)),
                    ));
                }
            }
        }
    }
    // `for block in obj.get("content") or []` (`serve/monitor.py` 288-290): a
    // truthy scalar makes the loop raise `TypeError`, which ends the generator -
    // the `output` walk below never runs.
    let content = obj.get("content").filter(|v| py_truthy(v));
    if matches!(content, Some(Value::Bool(_) | Value::Number(_))) {
        return out;
    }
    // A string or a dict walked there yields characters and keys, none of them a
    // block: nothing recorded, and the walk carries on to the next key.
    if let Some(Value::Array(blocks)) = content {
        for block in blocks {
            if let Some(block) = block.as_object() {
                if block.get("type").and_then(Value::as_str) == Some("tool_use") {
                    out.push((
                        block.get("id").filter(|v| py_truthy(v)).cloned(),
                        block.get("name").filter(|v| py_truthy(v)).cloned(),
                        argument_text(block.get("input").unwrap_or(&Value::Null)),
                    ));
                }
            }
        }
    }
    let output = obj.get("output").filter(|v| py_truthy(v));
    if matches!(output, Some(Value::Bool(_) | Value::Number(_))) {
        return out;
    }
    if let Some(Value::Array(parts)) = output {
        for part in parts {
            if let Some(part) = part.as_object() {
                if part.get("type").and_then(Value::as_str) == Some("function_call") {
                    let call_id = part
                        .get("call_id")
                        .filter(|v| py_truthy(v))
                        .or_else(|| part.get("id").filter(|v| py_truthy(v)))
                        .cloned();
                    out.push((
                        call_id,
                        part.get("name").filter(|v| py_truthy(v)).cloned(),
                        argument_text(part.get("arguments").unwrap_or(&Value::Null)),
                    ));
                }
            }
        }
    }
    out
}

/// `CPython`'s truthiness of a JSON value.
fn py_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n
            .as_f64()
            .is_some_and(|f| f.partial_cmp(&0.0).is_some_and(std::cmp::Ordering::is_ne)),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// `CPython`'s `str(value)` of a JSON value (containers the way `str` of a
/// `dict`/`list` words them - the `repr`, single-quoted). A float is Python's
/// `repr` of it (`1e+16`, `1e-05`, `200.0`); an integer keeps its exact digits.
fn py_str(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Bool(true) => "True".to_owned(),
        Value::Bool(false) => "False".to_owned(),
        Value::Null => "None".to_owned(),
        Value::Number(n) if n.is_f64() => match n.as_f64() {
            Some(float) => flowtilla_models::pyfmt::repr(float),
            None => n.to_string(),
        },
        Value::Number(n) => n.to_string(),
        Value::Array(_) | Value::Object(_) => py_repr(value),
    }
}

/// `CPython`'s `repr` of a `dict`/`list`/scalar: `{'a': 1}`, `[1, 'x']`, strings
/// quoted preferring `'` and escaped by
/// [`flowtilla_models::pyfmt::py_repr_str`] - the one place the escape set of
/// `str.isprintable()` lives (its doc names the non-printables it leaves raw).
fn py_repr(value: &Value) -> String {
    if let Value::String(s) = value {
        return flowtilla_models::pyfmt::py_repr_str(s);
    }
    if let Value::Array(items) = value {
        let parts: Vec<String> = items.iter().map(py_repr).collect();
        return format!("[{}]", parts.join(", "));
    }
    if let Value::Object(map) = value {
        let parts: Vec<String> = map
            .iter()
            .map(|(k, v)| format!("{}: {}", flowtilla_models::pyfmt::py_repr_str(k), py_repr(v)))
            .collect();
        return format!("{{{}}}", parts.join(", "));
    }
    py_str(value)
}

/// `CPython`'s `json.dumps(obj, ensure_ascii=False)`: compact with the
/// `", "`/`": "` separators under `indent=None`, `indent`-spaced nesting
/// otherwise; floats with the `repr` format (`1e+16`, `1e-05`, `200.0`).
#[must_use]
pub fn py_dumps(value: &Value, indent: Option<usize>) -> String {
    let mut out = String::new();
    write_value(&mut out, value, indent, 0);
    out
}

fn write_value(out: &mut String, value: &Value, indent: Option<usize>, depth: usize) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(n) => {
            if n.is_f64() {
                if let Some(f) = n.as_f64() {
                    out.push_str(&py_float(f));
                }
            } else {
                out.push_str(&n.to_string());
            }
        }
        Value::String(s) => write_string(out, s),
        Value::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_break(out, indent, depth + 1, i);
                write_value(out, item, indent, depth + 1);
            }
            write_close(out, indent, depth);
            out.push(']');
        }
        Value::Object(map) => {
            if map.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push('{');
            for (i, (key, item)) in map.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_break(out, indent, depth + 1, i);
                write_string(out, key);
                out.push_str(": ");
                write_value(out, item, indent, depth + 1);
            }
            write_close(out, indent, depth);
            out.push('}');
        }
    }
}

/// The gap after `[`/`{` and after every `,`: `json.dumps` with an `indent`
/// breaks the line and indents (also before the first item); compact, its
/// item separator is `", "` and the first item sits right after the bracket.
fn write_break(out: &mut String, indent: Option<usize>, level: usize, index: usize) {
    match indent {
        Some(width) => {
            out.push('\n');
            out.push_str(&" ".repeat(width * level));
        }
        None if index > 0 => out.push(' '),
        None => {}
    }
}

fn write_close(out: &mut String, indent: Option<usize>, depth: usize) {
    if let Some(width) = indent {
        out.push('\n');
        out.push_str(&" ".repeat(width * depth));
    }
}

fn write_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\u{c}' => out.push_str("\\f"),
            '\r' => out.push_str("\\r"),
            c if u32::from(c) < 0x20 => {
                use std::fmt::Write as _;
                write!(out, "\\u{:04x}", u32::from(c)).ok();
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// `CPython`'s float formatting through `json.dumps` (its `float.__repr__`):
/// the shortest round trip, fixed form while the decimal point sits in
/// `(-4, 16]` and exponential form outside it, always with a sign and at
/// least two exponent digits.
fn py_float(value: f64) -> String {
    if value.is_nan() {
        return "NaN".to_owned();
    }
    if value.is_infinite() {
        return if value.is_sign_negative() {
            "-Infinity"
        } else {
            "Infinity"
        }
        .to_owned();
    }
    let negative = value.is_sign_negative();
    let sign = if negative { "-" } else { "" };
    if value.partial_cmp(&0.0).is_some_and(std::cmp::Ordering::is_eq) {
        return format!("{sign}0.0");
    }
    let exp_form = format!("{value:e}");
    let (digits_part, exponent): (&str, i32) = match exp_form.split_once('e') {
        Some((m, e)) => (m, e.parse().unwrap_or(0)),
        None => (exp_form.as_str(), 0),
    };
    let digits: String = digits_part.chars().filter(char::is_ascii_digit).collect();
    let decpt = exponent + 1;
    let body = if decpt <= -4 || decpt > 16 {
        let mut mantissa = String::new();
        mantissa.extend(digits.chars().take(1));
        if digits.len() > 1 {
            mantissa.push('.');
            mantissa.push_str(&digits[1..]);
        }
        let e = decpt - 1;
        let esign = if e < 0 { '-' } else { '+' };
        format!("{mantissa}e{esign}{:02}", e.abs())
    } else if decpt <= 0 {
        let zeros = usize::try_from(-decpt).unwrap_or(usize::MAX);
        format!("0.{}{digits}", "0".repeat(zeros))
    } else if usize::try_from(decpt).is_ok_and(|d| d >= digits.len()) {
        let zeros = usize::try_from(decpt).unwrap_or(0).saturating_sub(digits.len());
        format!("{digits}{}.0", "0".repeat(zeros))
    } else {
        let split = usize::try_from(decpt).unwrap_or(0);
        format!("{}.{}", &digits[..split], &digits[split..])
    };
    format!("{sign}{body}")
}

/// `CPython`'s `round(value, digits)`: the exactly-rounded decimal (ties to
/// even, as both sides round the binary value) read back as the nearest
/// double.
fn py_round(value: f64, digits: usize) -> f64 {
    let rounded = format!("{value:.digits$}");
    rounded.parse().unwrap_or(value)
}
