//! The `OpenAI` Responses goldens (task LD6): `POST /v1/responses` collected and
//! streamed, and the `POST /v1/responses/{id}` stateless 404, answered against
//! the Python conformance goldens in `conformance/golden/python/`.
//!
//! Each test scripts the engine's answer - the thinking, the answer and any
//! tool call a mock would have produced, at the granularity the streamed
//! goldens carry - into a [`GoldenBackend`], drives the scenario's requests
//! through the real route, and compares the answers, normalised by
//! `conformance/normalize.json`, with the golden's recorded bodies and statuses.
//! A step's golden body is an array of frames when the step streamed (the
//! request's `stream`, truthy as `serve/handler.py` 1053 reads it) and one JSON
//! body otherwise, so the comparison follows the golden's own shape.
//!
//! Requests run in-process through axum's tower `oneshot` (reqwest is banned
//! here), as the `OpenAI` chat goldens in `openai_lc1.rs` do.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::collections::HashMap;
use std::future::Future;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use axum::body::to_bytes;
use flowtilla_engine::backend::{
    Backend, Exit, Generation as EngineGeneration, LaunchSpec, ParkCheck, ParkOutcome, Ready, SpawnReport,
};
use flowtilla_engine::capabilities::Capabilities;
use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::generate::{
    channel, Delta, FinishReason, GenRequest, GenStream, Lease as EngineLease, Timings, ToolCallDelta, Usage,
};
use flowtilla_engine::outcome::EngineResult;
use flowtilla_router::api::ReplicaBackend;
use flowtilla_server::testing::TestServer;
use serde_json::{json, Value};

/// The model every golden names: the mock's alias, the one a single-model
/// server serves.
const MODEL: &str = "basalt";

// The scripted engine.

/// One scripted answer: the thinking and the answer the engine decoded, the tool
/// call it made when it made one, and what its `DONE` line cost. The backend
/// replays `reasoning` then `content` a character at a time - the granularity
/// the streamed goldens carry - then the call as its announce and its argument
/// pieces, and ends on `finish` with `usage`.
#[derive(Clone)]
struct Script {
    reasoning: &'static str,
    content: &'static str,
    /// The tool call: the engine's tool name and its argument pieces, each one
    /// `ToolCallDelta` fragment; `None` for an answer with no call.
    call: Option<(&'static str, &'static [&'static str])>,
    usage: Usage,
    finish: FinishReason,
}

const fn usage(prompt: u32, completion: u32) -> Usage {
    Usage {
        prompt_tokens: prompt,
        completion_tokens: completion,
        cached_tokens: 0,
    }
}

/// The mock's default script (`serve/engine/mock.py`): a thinking block and an
/// answer.
const DEFAULT_SCRIPT: Script = Script {
    reasoning: "Thinking about it.",
    content: "Hello from the mock engine.",
    call: None,
    usage: usage(246, 56),
    finish: FinishReason::Stop,
};

/// The script of `064`/`082`/`083`: a call to `get_weather`. `pieces` are the
/// argument fragments, `usage` and `finish` what the `DONE` line cost.
const fn weather(pieces: &'static [&'static str], usage: Usage, finish: FinishReason) -> Script {
    Script {
        reasoning: "",
        content: "",
        call: Some(("get_weather", pieces)),
        usage,
        finish,
    }
}

/// The script of `068`/`085`: a call to the custom tool `write_file` whose
/// input is `input`.
const fn write_file(input: &'static [&'static str], usage: Usage) -> Script {
    Script {
        reasoning: "",
        content: "",
        call: Some(("write_file", input)),
        usage,
        finish: FinishReason::ToolCalls,
    }
}

/// A backend that answers every generation with a script: the `GoldenBackend`
/// is the engine of these tests, so the reply it decodes is the one the golden
/// recorded, and the route, the `Responses` translation (`flowtilla_api::
/// responses`) and the assembler are what is measured.
///
/// The lifecycle rides the fake engine behind it (as in `openai_lc1.rs`); only
/// `generate` is its own, replaying the script of the request in arrival order -
/// the last script repeats, as the mock's does when more requests come than
/// there are scripts (`serve/engine/mock.py` 62-66).
struct GoldenBackend {
    inner: Arc<FakeBackend>,
    scripts: Vec<Script>,
    turn: AtomicUsize,
    /// Call ids are unique per call for the life of the server, as the
    /// engine's `new_id("call")` is (`serve/engine/dialects/qwen3_coder.py`
    /// names each call fresh): a scenario's second turn gets a fresh id, and
    /// the harness numbering of the goldens follows it.
    calls: AtomicUsize,
}

impl GoldenBackend {
    fn new(scripts: Vec<Script>) -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(FakeBackend::builder(MODEL).build()),
            scripts,
            turn: AtomicUsize::new(0),
            calls: AtomicUsize::new(0),
        })
    }
}

impl Backend for GoldenBackend {
    fn start(
        &self,
        spec: &LaunchSpec,
        generation: EngineGeneration,
        on_spawn: SpawnReport,
    ) -> impl Future<Output = EngineResult<Ready>> + Send {
        self.inner.start(spec, generation, on_spawn)
    }

    fn unload(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.unload()
    }

    fn park(&self, fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        self.inner.park(fits)
    }

    fn wake(&self, free_mib: &[(u32, u64)]) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.wake(free_mib)
    }

    fn evict(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.evict()
    }

    fn sleep(&self, fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        self.inner.sleep(fits)
    }

    fn wake_from_sleep(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.wake_from_sleep()
    }

    fn vram(&self, reserve_mib: u64) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.vram(reserve_mib)
    }

    fn exited(&self) -> impl Future<Output = Exit> + Send {
        self.inner.exited()
    }

    fn generate(
        &self,
        _lease: EngineLease,
        _request: GenRequest,
    ) -> impl Future<Output = EngineResult<GenStream>> + Send {
        let picked = self.turn.fetch_add(1, Ordering::Relaxed);
        let call_id = format!("call_{:024x}", self.calls.fetch_add(1, Ordering::Relaxed) + 1);
        let script = self.scripts[picked.min(self.scripts.len() - 1)].clone();
        async move {
            let (stream, producer) = channel();
            tokio::spawn(async move {
                // The thinking first, a character per step, then the answer: the
                // granularity the streamed goldens carry (`serve/api/responses.py`
                // feeds the Assembler one engine event at a time).
                for ch in script.reasoning.chars() {
                    let delta = Delta {
                        reasoning: ch.to_string(),
                        ..Delta::default()
                    };
                    if producer.delta(&delta).is_err() {
                        break;
                    }
                }
                for ch in script.content.chars() {
                    let delta = Delta {
                        content: ch.to_string(),
                        ..Delta::default()
                    };
                    if producer.delta(&delta).is_err() {
                        break;
                    }
                }
                // The call as its announce (id and name, no arguments) and then
                // one fragment per argument piece, as the engine's dialect
                // parser streams them (`serve/frontend.py` 1466).
                if let Some((name, pieces)) = script.call {
                    let announce = ToolCallDelta {
                        index: 0,
                        id: Some(call_id.clone()),
                        name: Some(name.to_string()),
                        arguments: String::new(),
                    };
                    let mut delta = Delta::default();
                    delta.tool_calls.push(announce);
                    if producer.delta(&delta).is_err() {
                        return;
                    }
                    for piece in pieces {
                        let fragment = ToolCallDelta {
                            index: 0,
                            id: None,
                            name: None,
                            arguments: (*piece).to_string(),
                        };
                        let mut delta = Delta::default();
                        delta.tool_calls.push(fragment);
                        if producer.delta(&delta).is_err() {
                            return;
                        }
                    }
                }
                producer.done(script.finish, script.usage, Timings::default());
                producer.end();
            });
            Ok(stream)
        }
    }

    fn capabilities(&self) -> Capabilities {
        self.inner.capabilities()
    }

    fn death_note(&self) -> Option<String> {
        self.inner.death_note()
    }

    fn weights_bytes(&self) -> Option<u64> {
        self.inner.weights_bytes()
    }

    fn launch_fingerprint(&self) -> String {
        self.inner.launch_fingerprint()
    }
}

// The normaliser: `conformance/normalize.json`'s rules, as the Python
// conformance harness applies them (`prototype/basalt-conformance`
// `normalize.rs`), copied from `openai_lc1.rs`.

/// One `id_patterns` entry: a literal prefix and a character class, the shape
/// every pattern in `normalize.json` has (`^resp_[0-9a-f]+$` and friends).
struct IdPattern {
    prefix: String,
    charset: String,
}

/// Whether every character of `rest` lies in a `start-end` range of `charset`.
fn charset_matches(rest: &str, charset: &str) -> bool {
    let chars: Vec<char> = charset.chars().collect();
    !rest.is_empty()
        && rest.chars().all(|c| {
            chars
                .chunks(3)
                .any(|range| range.len() == 3 && range[0] <= c && c <= range[2])
        })
}

/// Parse one pattern: `^prefix[charset]+$`.
fn parse_pattern(pattern: &str) -> Option<IdPattern> {
    let body = pattern.strip_prefix('^')?.strip_suffix('$')?;
    let open = body.find('[')?;
    let close = body.find(']')?;
    if close < open {
        return None;
    }
    Some(IdPattern {
        prefix: body[..open].to_string(),
        charset: body[open + 1..close].to_string(),
    })
}

fn matches(pattern: &IdPattern, value: &str) -> bool {
    value
        .strip_prefix(&pattern.prefix)
        .is_some_and(|rest| charset_matches(rest, &pattern.charset))
}

/// The normaliser of one scenario: its `mask_keys` blanked to `<masked>` and
/// its ids numbered `<id:N>` in first-seen order. The id map is held across the
/// scenario's steps, so a second request's answer carries `<id:2>` as the
/// golden does.
struct Normalizer {
    mask_keys: Vec<String>,
    patterns: Vec<IdPattern>,
    ids: HashMap<String, usize>,
    next_id: usize,
}

impl Normalizer {
    fn load() -> Self {
        let rules = load_json("normalize.json");
        let mask_keys = rules
            .get("mask_keys")
            .and_then(Value::as_array)
            .map(|keys| keys.iter().filter_map(Value::as_str).map(String::from).collect())
            .unwrap_or_default();
        let patterns = rules
            .get("id_patterns")
            .and_then(Value::as_array)
            .map(|pats| {
                pats.iter()
                    .filter_map(Value::as_str)
                    .filter_map(parse_pattern)
                    .collect()
            })
            .unwrap_or_default();
        Self {
            mask_keys,
            patterns,
            ids: HashMap::new(),
            next_id: 0,
        }
    }

    fn normalize(&mut self, value: &Value) -> Value {
        match value {
            Value::String(text) => match self.id_of(text) {
                Some(n) => Value::String(format!("<id:{n}>")),
                None => Value::String(text.clone()),
            },
            Value::Array(items) => Value::Array(items.iter().map(|item| self.normalize(item)).collect()),
            Value::Object(map) => {
                let mut out = serde_json::Map::new();
                // The golden's `<id:N>` numbers follow sorted-key order (the
                // harness records its ids that way), so the walk - and with it
                // the numbering - sorts the keys.
                let mut entries: Vec<(&String, &Value)> = map.iter().collect();
                entries.sort_by(|a, b| a.0.cmp(b.0));
                for (key, val) in entries {
                    if self.mask_keys.iter().any(|masked| masked == key) {
                        let kind = match val {
                            Value::Null => "null",
                            Value::Bool(_) => "bool",
                            Value::Number(_) => "number",
                            Value::String(_) => "string",
                            Value::Array(_) => "array",
                            Value::Object(_) => "object",
                        };
                        out.insert(key.clone(), Value::String(format!("<masked:{kind}>")));
                    } else {
                        out.insert(key.clone(), self.normalize(val));
                    }
                }
                Value::Object(out)
            }
            Value::Null | Value::Bool(_) | Value::Number(_) => value.clone(),
        }
    }

    fn id_of(&mut self, text: &str) -> Option<usize> {
        if !self.patterns.iter().any(|pattern| matches(pattern, text)) {
            return None;
        }
        if let Some(&seen) = self.ids.get(text) {
            return Some(seen);
        }
        self.next_id += 1;
        self.ids.insert(text.to_string(), self.next_id);
        Some(self.next_id)
    }
}

// The SSE reader: the reference harness's (`prototype/basalt-conformance`
// `sse.rs`), each frame as `{"event": ..., "data": ...}` with `data` parsed as
// JSON or kept as the text it was.

fn parse_sse(body: &str) -> Vec<Value> {
    let mut events = Vec::new();
    let mut event: Option<String> = None;
    let mut data: Option<String> = None;
    let mut data_seen = false;
    for line in sse_lines(body) {
        if line.is_empty() {
            if data_seen {
                events.push(event_value(event.as_deref(), data.take().unwrap_or_default()));
            }
            event = None;
            data = None;
            data_seen = false;
            continue;
        }
        if line.starts_with(':') {
            continue;
        }
        let (field, value) = match line.split_once(':') {
            Some((f, v)) => (f, v.strip_prefix(' ').unwrap_or(v)),
            None => (line, ""),
        };
        match field {
            "event" => event = Some(value.to_string()),
            "data" => {
                data_seen = true;
                match data.take() {
                    Some(mut held) => {
                        held.push('\n');
                        held.push_str(value);
                        data = Some(held);
                    }
                    None => data = Some(value.to_string()),
                }
            }
            _ => {}
        }
    }
    if data_seen {
        events.push(event_value(event.as_deref(), data.unwrap_or_default()));
    }
    events
}

fn event_value(event: Option<&str>, data: String) -> Value {
    let parsed = serde_json::from_str::<Value>(&data).unwrap_or_else(|_| Value::String(data));
    json!({ "event": event, "data": parsed })
}

fn sse_lines(body: &str) -> Vec<&str> {
    let bytes = body.as_bytes();
    let mut out = Vec::new();
    let mut start = 0;
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\n' || bytes[i] == b'\r' {
            out.push(&body[start..i]);
            if bytes[i] == b'\r' && i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                i += 1;
            }
            start = i + 1;
        }
        i += 1;
    }
    if start < body.len() {
        out.push(&body[start..]);
    }
    out
}

// The rig.

fn conformance_path(rel: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../conformance")
        .join(rel)
}

fn load_json(rel: &str) -> Value {
    let path = conformance_path(rel);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("bad json in {}: {e}", path.display()))
}

/// A server whose scripted engine is up, with the scenario's model served.
async fn raised(backend: Arc<GoldenBackend>) -> TestServer {
    let server = TestServer::start(&[MODEL], vec![backend as Arc<dyn ReplicaBackend>])
        .await
        .expect("server");
    server.raise().await.expect("the engines start");
    server
}

/// The reason the IR-2 mark carries - the sentence a failing pin repeats.
const IR2_REASON: &str = "IR-2 reasoning_tokens (engine Usage has no field yet)";

/// The steps the mark covers, and no others: the engine's `Usage` carries no
/// reasoning token count yet (IR-2, `docs/followups.md`), so while every
/// other byte of these steps compares byte for byte,
/// `usage.output_tokens_details.reasoning_tokens` holds 0 here against the
/// count the Python's service loop measured (`serve/service.py` 2011). The
/// pin lives in [`compare_scenario`]: a marked step whose full body already
/// matches fails, so the entry comes off the day the count lands, and every
/// unmarked step keeps the full comparison - a mark moved to another step
/// fails there.
const IR2_STEPS: &[(&str, usize)] = &[
    ("060", 0),
    ("061", 0),
    ("062", 0),
    ("065", 0),
    ("067", 2),
    ("064", 0),
    ("064", 1),
    ("068", 0),
    ("085", 0),
    ("080", 0),
    ("081", 0),
];

/// The scenarios the suite replays: the ids [`IR2_STEPS`] may name.
const SCENARIO_IDS: &[&str] = &[
    "060", "061", "062", "063", "064", "065", "066", "067", "068", "080", "081", "082", "083", "084", "085", "086",
    "087", "088", "089",
];

/// Take `usage.output_tokens_details.reasoning_tokens` out wherever that JSON
/// path appears - the one field [`IR2_STEPS`] marks - and say how many leaves
/// came out, so the mark can insist the field was really there to skip.
fn strip_reasoning_tokens(value: &Value) -> (Value, usize) {
    match value {
        Value::Array(items) => {
            let mut count = 0;
            let out: Vec<Value> = items
                .iter()
                .map(|item| {
                    let (stripped, leaves) = strip_reasoning_tokens(item);
                    count += leaves;
                    stripped
                })
                .collect();
            (Value::Array(out), count)
        }
        Value::Object(map) => {
            let mut count = 0;
            let mut map = map.clone();
            if let Some(Value::Object(usage)) = map.get_mut("usage") {
                if let Some(Value::Object(details)) = usage.get_mut("output_tokens_details") {
                    count += usize::from(details.remove("reasoning_tokens").is_some());
                }
            }
            let mut stripped: Vec<(String, Value)> = Vec::with_capacity(map.len());
            for (key, child) in map {
                let (child, leaves) = strip_reasoning_tokens(&child);
                count += leaves;
                stripped.push((key, child));
            }
            (Value::Object(stripped.into_iter().collect()), count)
        }
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => (value.clone(), 0),
    }
}

/// The mark's own honesty check: the list names one real replayed scenario
/// per entry, `064` twice for its two steps, and no step twice - a widened
/// or doubled entry is caught before the scenarios even run.
#[test]
fn the_ir2_list_names_each_step_once() {
    assert_eq!(
        IR2_STEPS.len(),
        11,
        "the marked steps: the ten scenarios, 064 through its two steps"
    );
    let mut sorted = IR2_STEPS.to_vec();
    sorted.sort_unstable();
    let before = sorted.len();
    sorted.dedup();
    assert_eq!(sorted.len(), before, "no step is marked twice");
    for (id, _step) in IR2_STEPS {
        assert!(SCENARIO_IDS.contains(id), "{id} is a scenario the suite replays");
    }
}

/// Drive one scenario (named by `id`, as [`IR2_STEPS`] knows it) against the
/// server and compare every step's answer - normalised - with the golden's
/// recorded body and status. The golden's own shape decides the reading: an
/// array of frames when the step streamed, one JSON body otherwise. A step
/// with `raw_body` sends those bytes as they are. A marked step skips only
/// [`IR2_REASON`]'s field and must still need the skipping.
async fn compare_scenario(
    id: &str,
    server: &TestServer,
    scenario: &Value,
    golden: &Value,
    normalizer: &mut Normalizer,
) {
    let steps = scenario["steps"].as_array().expect("the scenario has steps");
    let goldens = golden["steps"].as_array().expect("the golden has steps");
    assert_eq!(steps.len(), goldens.len(), "one golden step per scenario step");
    for (index, (step, golden_step)) in steps.iter().zip(goldens).enumerate() {
        let path = step["path"].as_str().expect("the step has a path");
        let want_status = u16::try_from(golden_step["status"].as_u64().expect("a status")).expect("a u16 status");
        let request = match step.get("raw_body") {
            Some(Value::String(raw)) => raw.clone().into_bytes(),
            _ => step["body"].to_string().into_bytes(),
        };
        let streamed = step.get("body").and_then(|body| body.get("stream")).is_some_and(truthy);
        assert_eq!(
            streamed,
            golden_step["body"].is_array(),
            "step {index}: the golden's shape and the request's `stream` agree"
        );
        let req = server.build_post(path, request, &[("content-type", "application/json")]);
        let response = server.response(req).await;
        assert_eq!(response.status().as_u16(), want_status, "step {index} status");
        let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
        let answer = if streamed {
            let frames = parse_sse(&String::from_utf8_lossy(&bytes));
            Value::Array(frames.iter().map(|frame| normalizer.normalize(frame)).collect())
        } else {
            let body: Value = serde_json::from_slice(&bytes).expect("a json body");
            normalizer.normalize(&body)
        };
        let wanted = &golden_step["body"];
        if IR2_STEPS.contains(&(id, index)) {
            let (mine, ours) = strip_reasoning_tokens(&answer);
            let (theirs, theirs_count) = strip_reasoning_tokens(wanted);
            assert!(
                ours >= 1 && theirs_count >= 1,
                "step {index}: {IR2_REASON}, so the marked field has to be on both sides"
            );
            assert_ne!(
                answer, *wanted,
                "step {index}: the answer already matches with the field compared - {IR2_REASON} is done here, take this step out of IR2_STEPS"
            );
            assert_eq!(mine, theirs, "step {index}: everything but {IR2_REASON}");
        } else {
            assert_eq!(answer, *wanted, "step {index}: the answer");
        }
    }
}

/// Python's truthiness, the way `serve/handler.py` 1053 reads `stream`.
fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_none_or(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

// The goldens.

/// `060-responses-text`: a plain question, answered with the mock's thinking
/// and its answer, collected into one response.
#[tokio::test]
async fn golden_060_responses_text() {
    let server = raised(GoldenBackend::new(vec![DEFAULT_SCRIPT])).await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        "060",
        &server,
        &load_json("scenarios/060-responses-text.json"),
        &load_json("golden/python/060-responses-text.json"),
        &mut normalizer,
    )
    .await;
}

/// `061-responses-stream`: the same answer streamed - the opening events, the
/// thinking and the answer a character at a time, then `response.completed`.
#[tokio::test]
async fn golden_061_responses_stream() {
    let server = raised(GoldenBackend::new(vec![DEFAULT_SCRIPT])).await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        "061",
        &server,
        &load_json("scenarios/061-responses-stream.json"),
        &load_json("golden/python/061-responses-stream.json"),
        &mut normalizer,
    )
    .await;
}

/// `062-responses-instructions`: `instructions` join the conversation; the
/// answer is the mock's, the request echoed back as sent.
#[tokio::test]
async fn golden_062_responses_instructions() {
    let server = raised(GoldenBackend::new(vec![Script {
        usage: usage(262, 56),
        ..DEFAULT_SCRIPT
    }]))
    .await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        "062",
        &server,
        &load_json("scenarios/062-responses-instructions.json"),
        &load_json("golden/python/062-responses-instructions.json"),
        &mut normalizer,
    )
    .await;
}

/// `063-responses-max-output-tokens`: the cap cuts the answer short - an
/// `incomplete` message item and `incomplete_details`.
#[tokio::test]
async fn golden_063_responses_max_output_tokens() {
    let server = raised(GoldenBackend::new(vec![Script {
        reasoning: "",
        content: "Thinking a",
        call: None,
        usage: usage(40, 10),
        finish: FinishReason::Length,
    }]))
    .await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        "063",
        &server,
        &load_json("scenarios/063-responses-max-output-tokens.json"),
        &load_json("golden/python/063-responses-max-output-tokens.json"),
        &mut normalizer,
    )
    .await;
}

/// `064-responses-tool`: a function call, collected and streamed - the
/// arguments stream as the engine's incremental pieces and the item closes
/// `completed` because its text parses whole.
#[tokio::test]
async fn golden_064_responses_tool() {
    let call = weather(
        &["{", "\"city\":", "\"", "P", "a", "r", "i", "s", "\"", "}"],
        usage(1301, 96),
        FinishReason::ToolCalls,
    );
    let server = raised(GoldenBackend::new(vec![call.clone(), call])).await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        "064",
        &server,
        &load_json("scenarios/064-responses-tool.json"),
        &load_json("golden/python/064-responses-tool.json"),
        &mut normalizer,
    )
    .await;
}

/// `065-responses-reasoning`: `reasoning.effort` low; the thinking arrives as a
/// `reasoning` item beside the answer.
#[tokio::test]
async fn golden_065_responses_reasoning() {
    let server = raised(GoldenBackend::new(vec![Script {
        usage: usage(175, 56),
        ..DEFAULT_SCRIPT
    }]))
    .await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        "065",
        &server,
        &load_json("scenarios/065-responses-reasoning.json"),
        &load_json("golden/python/065-responses-reasoning.json"),
        &mut normalizer,
    )
    .await;
}

/// `066-responses-id-404`: the server keeps no responses, so the `POST` to a
/// response id answers the stateless 404 before anything else (`serve/handler.py`
/// 669-671).
#[tokio::test]
async fn golden_066_responses_id_404() {
    let server = raised(GoldenBackend::new(vec![DEFAULT_SCRIPT])).await;
    let mut normalizer = Normalizer::load();
    let golden = load_json("golden/python/066-responses-id-404.json");
    compare_scenario(
        "066",
        &server,
        &load_json("scenarios/066-responses-id-404.json"),
        &golden,
        &mut normalizer,
    )
    .await;
    // The prefix branch (`serve/handler.py` 668-671): every POST whose path
    // starts with `/v1/responses/` answers this same stateless 404, at any
    // depth - a `/x/cancel` two-segment path included.
    let req = server.build_post(
        "/v1/responses/resp_abc123/cancel",
        b"{}".to_vec(),
        &[("content-type", "application/json")],
    );
    let response = server.response(req).await;
    assert_eq!(
        404,
        response.status().as_u16(),
        "a two-segment path under /v1/responses/ is the stateless 404 (handler 668-671)"
    );
    let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
    let body: Value = serde_json::from_slice(&bytes).expect("a json body");
    assert_eq!(golden["steps"][0]["body"], body, "the same body as the one-segment 404");
}

/// The trailing slash is not the prefix branch: `request_path` strips the
/// slashes before anything is compared (`serve/handler.py` 109-113), so
/// `POST /v1/responses/` is `POST /v1/responses` and the plain route answers
/// it - here the missing-`input` 400 the same body gets on the plain path
/// (the wording `067-responses-errors` step 1 pins).
#[tokio::test]
async fn a_trailing_slash_is_the_plain_route() {
    let server = raised(GoldenBackend::new(Vec::new())).await;
    let req = server.build_post(
        "/v1/responses/",
        json!({ "model": MODEL }).to_string().into_bytes(),
        &[("content-type", "application/json")],
    );
    let response = server.response(req).await;
    assert_eq!(
        400,
        response.status().as_u16(),
        "the plain /v1/responses answer, not the stateless 404"
    );
    let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
    let body: Value = serde_json::from_slice(&bytes).expect("a json body");
    assert_eq!(
        "input is required: a string or an array of input items",
        body["error"]["message"].as_str().expect("the error message"),
        "the missing-input 400 of the plain route (golden 067 step 1)"
    );
}

/// `067-responses-errors`: the errors before the answer - Python's `json` words
/// for a broken body, the missing `input`, the single-model fallback answering
/// an unknown name (`serve/handler.py` 806-810), an unsupported item type, and
/// the empty model name's 404.
#[tokio::test]
async fn golden_067_responses_errors() {
    let server = raised(GoldenBackend::new(vec![DEFAULT_SCRIPT])).await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        "067",
        &server,
        &load_json("scenarios/067-responses-errors.json"),
        &load_json("golden/python/067-responses-errors.json"),
        &mut normalizer,
    )
    .await;
}

/// `068-responses-custom-tool`: a custom tool call, collected: its pieces join
/// into the item's `input`.
#[tokio::test]
async fn golden_068_responses_custom_tool() {
    let server = raised(GoldenBackend::new(vec![write_file(&["hello file"], usage(1329, 101))])).await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        "068",
        &server,
        &load_json("scenarios/068-responses-custom-tool.json"),
        &load_json("golden/python/068-responses-custom-tool.json"),
        &mut normalizer,
    )
    .await;
}

/// `080-responses-input-items`: an `input` of conversation items; the answer is
/// a thinking pass and its reply.
#[tokio::test]
async fn golden_080_responses_input_items() {
    let server = raised(GoldenBackend::new(vec![Script {
        reasoning: "Easy.",
        content: "Two plus two is four.",
        call: None,
        usage: usage(328, 37),
        finish: FinishReason::Stop,
    }]))
    .await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        "080",
        &server,
        &load_json("scenarios/080-responses-input-items.json"),
        &load_json("golden/python/080-responses-input-items.json"),
        &mut normalizer,
    )
    .await;
}

/// `081-responses-tool-round-trip`: the conversation carries a `function_call`
/// and its output; the answer names the tool's result.
#[tokio::test]
async fn golden_081_responses_tool_round_trip() {
    let server = raised(GoldenBackend::new(vec![Script {
        reasoning: "Done.",
        content: "Sunny and 21C in Paris.",
        call: None,
        usage: usage(1483, 39),
        finish: FinishReason::Stop,
    }]))
    .await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        "081",
        &server,
        &load_json("scenarios/081-responses-tool-round-trip.json"),
        &load_json("golden/python/081-responses-tool-round-trip.json"),
        &mut normalizer,
    )
    .await;
}

/// `082-responses-tool-choice-required`: a forced call the model cuts short -
/// the item closes `incomplete` inside a `completed` response.
#[tokio::test]
async fn golden_082_responses_tool_choice_required() {
    let server = raised(GoldenBackend::new(vec![weather(
        &["{"],
        usage(1138, 26),
        FinishReason::Stop,
    )]))
    .await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        "082",
        &server,
        &load_json("scenarios/082-responses-tool-choice-required.json"),
        &load_json("golden/python/082-responses-tool-choice-required.json"),
        &mut normalizer,
    )
    .await;
}

/// `083-responses-tool-choice-named`: the same forced call named as an object;
/// the answer is `082`'s.
#[tokio::test]
async fn golden_083_responses_tool_choice_named() {
    let server = raised(GoldenBackend::new(vec![weather(
        &["{"],
        usage(1138, 27),
        FinishReason::Stop,
    )]))
    .await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        "083",
        &server,
        &load_json("scenarios/083-responses-tool-choice-named.json"),
        &load_json("golden/python/083-responses-tool-choice-named.json"),
        &mut normalizer,
    )
    .await;
}

/// `084-responses-tool-choice-none`: `tool_choice: none` offers no tools; the
/// answer is a plain message.
#[tokio::test]
async fn golden_084_responses_tool_choice_none() {
    let server = raised(GoldenBackend::new(vec![Script {
        reasoning: "",
        content: "The weather is sunny.",
        call: None,
        usage: usage(46, 22),
        finish: FinishReason::Stop,
    }]))
    .await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        "084",
        &server,
        &load_json("scenarios/084-responses-tool-choice-none.json"),
        &load_json("golden/python/084-responses-tool-choice-none.json"),
        &mut normalizer,
    )
    .await;
}

/// `085-responses-custom-tool-stream`: a custom call streamed - the input
/// arrives as one `custom_tool_call_input.delta` and closes whole.
#[tokio::test]
async fn golden_085_responses_custom_tool_stream() {
    let server = raised(GoldenBackend::new(vec![write_file(
        &["hello stream"],
        usage(1329, 103),
    )]))
    .await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        "085",
        &server,
        &load_json("scenarios/085-responses-custom-tool-stream.json"),
        &load_json("golden/python/085-responses-custom-tool-stream.json"),
        &mut normalizer,
    )
    .await;
}

/// `086-responses-incomplete-stream`: the cap cuts the answer short mid-stream -
/// an `incomplete` message item and `response.incomplete`.
#[tokio::test]
async fn golden_086_responses_incomplete_stream() {
    let server = raised(GoldenBackend::new(vec![Script {
        reasoning: "",
        content: "This a",
        call: None,
        usage: usage(40, 6),
        finish: FinishReason::Length,
    }]))
    .await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        "086",
        &server,
        &load_json("scenarios/086-responses-incomplete-stream.json"),
        &load_json("golden/python/086-responses-incomplete-stream.json"),
        &mut normalizer,
    )
    .await;
}

/// `087-responses-previous-response-id`: a stateless server refuses
/// `previous_response_id` (`serve/api/responses.py` `check_request`).
#[tokio::test]
async fn golden_087_responses_previous_response_id() {
    let server = raised(GoldenBackend::new(vec![DEFAULT_SCRIPT])).await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        "087",
        &server,
        &load_json("scenarios/087-responses-previous-response-id.json"),
        &load_json("golden/python/087-responses-previous-response-id.json"),
        &mut normalizer,
    )
    .await;
}

/// `088-responses-background`: a stateless server refuses `background`.
#[tokio::test]
async fn golden_088_responses_background() {
    let server = raised(GoldenBackend::new(vec![DEFAULT_SCRIPT])).await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        "088",
        &server,
        &load_json("scenarios/088-responses-background.json"),
        &load_json("golden/python/088-responses-background.json"),
        &mut normalizer,
    )
    .await;
}

/// `089-responses-max-output-tokens`: a `max_output_tokens` that is not a
/// positive whole number is refused.
#[tokio::test]
async fn golden_089_responses_max_output_tokens() {
    let server = raised(GoldenBackend::new(vec![DEFAULT_SCRIPT])).await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        "089",
        &server,
        &load_json("scenarios/089-responses-max-output-tokens.json"),
        &load_json("golden/python/089-responses-max-output-tokens.json"),
        &mut normalizer,
    )
    .await;
}
