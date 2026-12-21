//! The Anthropic Messages goldens (task LD5): `POST /v1/messages` and
//! `POST /v1/messages/count_tokens`, streamed and not, the `/v1/v1` aliases and
//! the `?beta=true` query, answered against the Python conformance goldens in
//! `conformance/golden/python/`.
//!
//! Each test scripts the engine's answer - the thinking, the content and the
//! tool-call fragments a mock would have produced, and the counts of its `DONE`
//! line - into a [`GoldenBackend`], drives the scenario's requests through the
//! real routes, and compares the answers, normalised by `conformance/normalize.json`,
//! with the goldens' recorded bodies. The route, the `Anthropic` translation
//! (`flowtilla_api::anthropic`) and the event writer are what is under test;
//! the engine behind them is the script.
//!
//! The streamed `message_start` and the count route carry the prompt's token
//! count the server knows before the reply (IR-4: the model's `ModelText` port,
//! `docs/followups.md`), so the rig scripts a fixed count into the config's
//! `model_text` for the scenarios whose goldens pin one.
//!
//! Requests run in-process through axum's tower `oneshot` (reqwest is banned
//! here), as the LC1 chat-golden tests do.

#![allow(
    clippy::disallowed_types,
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::option_option,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::collections::{BTreeMap, HashMap};
use std::future::Future;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use axum::body::to_bytes;
use flowtilla_engine::backend::{
    Backend, Exit, Generation as EngineGeneration, LaunchSpec, ParkCheck, ParkOutcome, Ready, SpawnReport,
};
use flowtilla_engine::capabilities::Capabilities;
use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::generate::{
    channel, ChatMessage, Delta, FinishReason, GenRequest, GenStream, Lease as EngineLease, ReasoningSpec, Timings,
    ToolCallDelta, ToolSpec, Usage,
};
use flowtilla_engine::outcome::{EngineError, EngineResult};
use flowtilla_engine::shaping::{cut, finish_stops, StopMatcher};
use flowtilla_models::parse::{Event, EventKind};
use flowtilla_router::api::{ModelId, ReplicaBackend, ReplicaId};
use flowtilla_server::facts::EngineFacts;
use flowtilla_server::model_text::ModelText;
use flowtilla_server::testing::{fake_backend, TestServer};
use serde_json::{json, Value};

/// The model every golden names: the mock's alias, the one a single-model
/// server serves.
const MODEL: &str = "basalt";

// The scripted engine.

/// One tool call the script answers with: the name and the argument pieces,
/// the granularity the streamed goldens carry (`{`, `"city":`, one character
/// of the value at a time). The id is minted per generation, as the engine's
/// parser mints one per call, so no two turns repeat an id.
#[derive(Clone)]
struct Call {
    index: u32,
    name: &'static str,
    args: &'static [&'static str],
}

/// The `get_weather` call every tool golden replays.
const WEATHER: Call = Call {
    index: 0,
    name: "get_weather",
    args: &["{", "\"city\":", "\"", "P", "a", "r", "i", "s", "\"", "}"],
};

/// The `get_time` call of the two-call golden.
const TIME: Call = Call {
    index: 1,
    name: "get_time",
    args: &["{", "\"zone\":", "\"", "U", "T", "C", "\"", "}"],
};

/// One scripted answer: the thinking and the content the engine decoded, the
/// tool calls it parsed, and what its `DONE` line cost. The backend replays
/// `reasoning` then `content` a character at a time - the granularity the
/// streamed goldens carry - then each call's argument pieces in order, and
/// ends on `finish` with `usage`.
#[derive(Clone)]
struct Script {
    reasoning: &'static str,
    content: &'static str,
    calls: &'static [Call],
    usage: Usage,
    finish: FinishReason,
    /// A mid-stream failure: after the deltas, the engine reports this error
    /// instead of its `DONE` line.
    error: Option<EngineError>,
}

/// The mock's default script (`serve/engine/mock.py`): a thinking block and an
/// answer, split at the `</think>` the engine's parser reads.
const DEFAULT_SCRIPT: Script = Script {
    reasoning: "Thinking about it.",
    content: "Hello from the mock engine.",
    calls: &[],
    usage: Usage {
        prompt_tokens: 246,
        completion_tokens: 56,
        cached_tokens: 0,
        reasoning_tokens: 0,
    },
    error: None,
    finish: FinishReason::Stop,
};

/// The default answer at the prompt size the scenario's body renders to - the
/// usage is the script's, the text the mock's.
const fn default_at(prompt: u32, completion: u32) -> Script {
    Script {
        usage: Usage {
            prompt_tokens: prompt,
            completion_tokens: completion,
            cached_tokens: 0,
            reasoning_tokens: 0,
        },
        ..DEFAULT_SCRIPT
    }
}

/// A reply that only makes the `get_weather` call.
const fn weather(prompt: u32, completion: u32) -> Script {
    Script {
        reasoning: "",
        content: "",
        calls: &[WEATHER],
        usage: Usage {
            prompt_tokens: prompt,
            completion_tokens: completion,
            cached_tokens: 0,
            reasoning_tokens: 0,
        },
        error: None,
        finish: FinishReason::ToolCalls,
    }
}

/// A backend that answers every generation with a script: the `GoldenBackend`
/// is the engine of these tests, so the reply it decodes is the one the golden
/// recorded, and the route's translation and writers are what is measured.
///
/// The lifecycle rides the fake engine behind it (as LC1's does); only
/// `generate` is its own, replaying the script of the request in arrival
/// order, and the last script repeats when more requests come than there are
/// scripts (`serve/engine/mock.py` 62-66).
struct GoldenBackend {
    inner: Arc<FakeBackend>,
    scripts: Vec<Script>,
    turn: AtomicUsize,
    /// The mint for tool-call ids: unique per call per generation, as the
    /// parser's ids are.
    calls: AtomicUsize,
    /// A `generate` that fails at once with this error, before any event: the
    /// engine call of a granted turn ending in failure - the error Python's
    /// `primed` meets (`serve/prompt.py` 136-162).
    fail_generate: Option<EngineError>,
}

impl GoldenBackend {
    fn new(scripts: Vec<Script>) -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(FakeBackend::builder(MODEL).build()),
            scripts,
            turn: AtomicUsize::new(0),
            calls: AtomicUsize::new(0),
            fail_generate: None,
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

    fn vram(&self, reserve_mib: Option<u64>) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.vram(reserve_mib)
    }

    fn exited(&self) -> impl Future<Output = Exit> + Send {
        self.inner.exited()
    }

    fn generate(
        &self,
        _lease: EngineLease,
        request: GenRequest,
    ) -> impl Future<Output = EngineResult<GenStream>> + Send {
        let picked = self.turn.fetch_add(1, Ordering::Relaxed);
        let script = self.scripts[picked.min(self.scripts.len() - 1)].clone();
        let id_base = self.calls.fetch_add(script.calls.len(), Ordering::Relaxed) as u64;
        let failed = self.fail_generate.clone();
        async move {
            // The engine call of a granted turn failing before any event.
            if let Some(error) = failed {
                return Err(error);
            }
            let (stream, producer) = channel();
            tokio::spawn(async move {
                // The reply is scripted as the events the engine's sink
                // decodes - one character per event - and run through the
                // engine's OWN stop matcher (`shaping::stops::cut`, the
                // `Service.run` cut of `serve/service.py` 1751-1764), over
                // the request's own stop strings: the chunks the goldens pin
                // (074's held-back `"m "` at the cut) are the matcher's, not
                // the script's, and only the real thing reproduces them. A
                // request without stops runs the identity `cut`, as the sink
                // runs it.
                let mut matcher = (!request.stop.is_empty()).then(|| StopMatcher::new(request.stop.clone()));
                let mut events: Vec<Event> = Vec::new();
                for ch in script.reasoning.chars() {
                    events.push(Event {
                        kind: EventKind::Reasoning,
                        text: ch.to_string(),
                        call: None,
                    });
                }
                for ch in script.content.chars() {
                    events.push(Event {
                        kind: EventKind::Content,
                        text: ch.to_string(),
                        call: None,
                    });
                }
                let mut out = cut(matcher.as_mut(), events);
                // The held tail after the last batch, released as content
                // (S2377-2378); nothing follows a hit.
                if let Some(tail) = finish_stops(matcher.as_mut()) {
                    out.push(tail);
                }
                // The token-by-token replay yields after every step: a real
                // engine is paced by its own output, and this channel is
                // bounded - a producer that ran ahead of the reader would
                // take the `TooSlow` cancel the turn reports as a lost
                // client, which is a race, not a script.
                for ev in out {
                    let delta = match ev.kind {
                        EventKind::Reasoning => Delta {
                            reasoning: ev.text,
                            ..Delta::default()
                        },
                        EventKind::Content => Delta {
                            content: ev.text,
                            ..Delta::default()
                        },
                        // No script makes a tool event through the matcher:
                        // the pieces below are the engine's own fragments.
                        EventKind::ToolCall | EventKind::ToolStart | EventKind::ToolArgs => continue,
                    };
                    if producer.delta(&delta).is_err() {
                        break;
                    }
                    tokio::task::yield_now().await;
                }
                // The tool calls ride as the engine's fragments. No golden
                // pins a stop sequence against a tool reply, and the real
                // `cut` flushes a held tail before any non-content event -
                // a tool event's arguments are a parsed `Value`, not the raw
                // pieces, so that seam is not modelled here (a reply's own
                // stop strings cut its text, which is what the goldens pin).
                for (n, call) in script.calls.iter().enumerate() {
                    let id = format!("call_{:020x}", id_base + n as u64);
                    for (piece, arguments) in call.args.iter().enumerate() {
                        let delta = Delta {
                            tool_calls: vec![ToolCallDelta {
                                index: call.index,
                                id: (piece == 0).then(|| id.clone()),
                                name: (piece == 0).then(|| call.name.to_owned()),
                                arguments: (*arguments).to_owned(),
                            }],
                            ..Delta::default()
                        };
                        if producer.delta(&delta).is_err() {
                            break;
                        }
                        tokio::task::yield_now().await;
                    }
                }
                // The mid-stream failure, in place of the `DONE` line: the
                // end is reported whatever ended the production
                // (`Producer::end`'s own contract).
                if let Some(error) = script.error {
                    producer.error(error);
                    producer.end();
                    return;
                }
                // The fake measures no timings: the zeros stand for what an
                // engine has not measured, and the body omits them. The end
                // carries the stop string the matcher hit (IR-1), as the
                // engine's `DONE` line does (`serve/service.py` 2383).
                let hit = matcher.as_ref().and_then(StopMatcher::hit).map(str::to_owned);
                producer.done_stopped(script.finish, script.usage, Timings::default(), hit);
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

// The scripted tokenizer.

/// A [`ModelText`] port that counts every prompt as `n` tokens: the prompt is
/// rendered to `n` characters and every character counts as one token, so the
/// route's render-then-tokenize count is `n` whatever the request held (IR-4:
/// `docs/followups.md`, the real port is LC5's).
struct FixedCount {
    n: u32,
    /// The `response_format` of the last `render`/`count_tokens` ask: `None`
    /// before any ask, else what the route handed the port (`Some(None)` for
    /// plain text).
    seen: Mutex<Option<Option<Value>>>,
}

impl FixedCount {
    fn new(n: u32) -> Self {
        Self {
            n,
            seen: Mutex::new(None),
        }
    }

    /// The `response_format` the port was last asked with, or `None` if it
    /// was never asked at all.
    fn seen(&self) -> Option<Option<Value>> {
        self.seen.lock().expect("seen lock").clone()
    }

    fn record(&self, response_format: Option<&Value>) {
        *self.seen.lock().expect("seen lock") = Some(response_format.cloned());
    }
}

impl ModelText for FixedCount {
    fn tokenize(&self, text: &str, _parse_special: bool) -> Vec<u32> {
        (0..text.chars().count())
            .map(|i| u32::try_from(i).unwrap_or(u32::MAX))
            .collect()
    }

    fn detokenize(&self, ids: &[u32]) -> Result<String, String> {
        Ok(ids.iter().map(|_| "x").collect())
    }

    fn render(
        &self,
        _messages: &[ChatMessage],
        _tools: &[ToolSpec],
        _reasoning: &ReasoningSpec,
        response_format: Option<&Value>,
    ) -> Result<String, String> {
        self.record(response_format);
        Ok("x".repeat(self.n as usize))
    }

    fn count_tokens(
        &self,
        _messages: &[ChatMessage],
        _tools: &[ToolSpec],
        _reasoning: &ReasoningSpec,
        response_format: Option<&Value>,
    ) -> Result<u32, String> {
        self.record(response_format);
        Ok(self.n)
    }
}

// The normaliser: `conformance/normalize.json`'s rules, as the Python
// conformance harness applies them (`prototype/basalt-conformance`
// `normalize.rs`).

/// One `id_patterns` entry: a literal prefix and a character class, the shape
/// every pattern in `normalize.json` has (`^msg_[0-9A-Za-z]+$` and friends).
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
///
/// The walk of an object keys its entries in sorted order: this workspace's
/// `serde_json` runs with `preserve_order`, so a parsed body keeps the wire's
/// key order, and the goldens number the ids the harness's sorted walk saw
/// them in - `055` numbers a collected reply's `tool_use` id `<id:1>` and its
/// message id `<id:2>`, while `content` sorts before `id` and the message
/// dict on the wire puts `id` first.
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
                let mut keys: Vec<&String> = map.keys().collect();
                keys.sort();
                let mut out = serde_json::Map::new();
                for key in keys {
                    let val = &map[key];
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

/// A server whose scripted engine is up, with the scenario's model served
/// and, where `input_tokens` names one, the model's text port counting every
/// prompt as that many tokens.
async fn raised_with(backend: Arc<GoldenBackend>, input_tokens: Option<u32>) -> TestServer {
    let server = TestServer::start_with(&[MODEL], vec![backend as Arc<dyn ReplicaBackend>], |cfg| {
        if let Some(n) = input_tokens {
            cfg.model_text.insert(ModelId(1), Arc::new(FixedCount::new(n)));
        }
    })
    .await
    .expect("server");
    server.raise().await.expect("the engines start");
    // The port above is keyed by the one model's id: `IdSource` counts from 0
    // and hands 1 first (`crates/flowtilla-router/src/core/types.rs`
    // `next_model`), so the first model a fresh `Setup::resident` registers is
    // `ModelId(1)` - the id the port must be keyed under, as the ported-count
    // goldens (streamed `message_start`, count_tokens) here show.
    server
}

/// Drive one scenario against the server and compare every step's answer -
/// normalised - with the golden's recorded body and status. A step whose
/// golden body is an array of frames is read as SSE; a `raw_body` step sends
/// its body bytes as they stand (the bad-JSON step of `059`).
async fn compare_scenario(server: &TestServer, scenario: &Value, golden: &Value, normalizer: &mut Normalizer) {
    let steps = scenario["steps"].as_array().expect("the scenario has steps");
    let goldens = golden["steps"].as_array().expect("the golden has steps");
    assert_eq!(steps.len(), goldens.len(), "one golden step per scenario step");
    for (index, (step, golden_step)) in steps.iter().zip(goldens).enumerate() {
        let path = step["path"].as_str().expect("the step has a path");
        let body = match step.get("raw_body") {
            Some(raw) => raw.as_str().expect("a text raw_body").to_owned().into_bytes(),
            None => step["body"].to_string().into_bytes(),
        };
        let want_status = u16::try_from(golden_step["status"].as_u64().expect("a status")).expect("a u16 status");
        let req = server.build_post(path, body, &[]);
        let response = server.response(req).await;
        assert_eq!(response.status().as_u16(), want_status, "step {index} status");
        let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
        let text = String::from_utf8_lossy(&bytes).into_owned();
        if golden_step["body"].is_array() {
            let frames = parse_sse(&text);
            let normalised: Vec<Value> = frames.iter().map(|frame| normalizer.normalize(frame)).collect();
            assert_eq!(
                Value::Array(normalised),
                golden_step["body"],
                "step {index}: the streamed answer"
            );
        } else {
            let answer: Value = serde_json::from_str(&text)
                .unwrap_or_else(|e| panic!("step {index}: the answer is not JSON: {e}: {text}"));
            let normalised = normalizer.normalize(&answer);
            assert_eq!(normalised, golden_step["body"], "step {index}: the answer");
        }
    }
}

/// One scenario, end to end: the named golden and scenario files, replayed
/// against a server with `scripts` as its engine and - where `input_tokens`
/// names one - a text port counting the prompt.
async fn replay(scripts: Vec<Script>, input_tokens: Option<u32>, name: &str) {
    let backend = GoldenBackend::new(scripts);
    let server = raised_with(backend, input_tokens).await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        &server,
        &load_json(&format!("scenarios/{name}.json")),
        &load_json(&format!("golden/python/{name}.json")),
        &mut normalizer,
    )
    .await;
}

// The goldens.

/// `050-messages-text`: a plain question, answered with the mock's thinking
/// and its answer, collected into one `message`.
#[tokio::test]
async fn golden_050_messages_text() {
    replay(vec![DEFAULT_SCRIPT], None, "050-messages-text").await;
}

/// `051-messages-stream`: the same answer streamed - the opening frame with
/// the prompt's count, the thinking and the text blocks a character at a
/// time, the counts on the `message_delta`, then `message_stop`.
#[tokio::test]
async fn golden_051_messages_stream() {
    replay(vec![DEFAULT_SCRIPT], Some(246), "051-messages-stream").await;
}

/// `052-messages-max-tokens`: the cap cuts the reply short - the text block
/// holds half a thought, `stop_reason` "max_tokens".
#[tokio::test]
async fn golden_052_messages_max_tokens() {
    replay(
        vec![Script {
            reasoning: "",
            content: "Thinking a",
            calls: &[],
            usage: Usage {
                prompt_tokens: 40,
                completion_tokens: 10,
                cached_tokens: 0,
                reasoning_tokens: 0,
            },
            error: None,
            finish: FinishReason::Length,
        }],
        None,
        "052-messages-max-tokens",
    )
    .await;
}

/// `053-messages-stop-sequences`: a reply that ends on a stop sequence - the
/// mock's canned text cut at `"mock"` by the request's own stop string through
/// the engine's stop matcher, and the `DONE` line's stop string answered as
/// `stop_reason: "stop_sequence"` (`serve/api/anthropic.py` 96-98).
#[tokio::test]
async fn golden_053_messages_stop_sequences() {
    replay(
        vec![Script {
            reasoning: "Thinking about it.",
            content: "Hello from the mock engine.",
            calls: &[],
            usage: Usage {
                prompt_tokens: 246,
                completion_tokens: 47,
                cached_tokens: 0,
                reasoning_tokens: 0,
            },
            error: None,
            finish: FinishReason::Stop,
        }],
        None,
        "053-messages-stop-sequences",
    )
    .await;
}

/// `054-messages-system`: a top-level `system` joins the messages ahead of
/// the turns; the answer itself is the mock's, at the bigger prompt.
#[tokio::test]
async fn golden_054_messages_system() {
    replay(vec![default_at(262, 56)], None, "054-messages-system").await;
}

/// `055-messages-tool`: a reply that is one `tool_use` block, collected and
/// streamed - the call's block opens with its id and name and its arguments
/// ride the `input_json_delta` pieces the engine decoded.
#[tokio::test]
async fn golden_055_messages_tool() {
    replay(
        vec![weather(1301, 96), weather(1301, 96)],
        Some(1301),
        "055-messages-tool",
    )
    .await;
}

/// `056-messages-thinking`: a `thinking` block the request asked for; the
/// answer is the mock's at the prompt that thinking words render to.
#[tokio::test]
async fn golden_056_messages_thinking() {
    replay(vec![default_at(175, 56)], None, "056-messages-thinking").await;
}

/// `057-messages-count-tokens`: the count route answers the prompt's tokens
/// without running the model.
#[tokio::test]
async fn golden_057_messages_count_tokens() {
    replay(vec![DEFAULT_SCRIPT], Some(246), "057-messages-count-tokens").await;
}

/// `058-messages-alias`: the same two routes under the `/v1/v1` aliases the
/// Python folds back onto `/v1/messages`.
#[tokio::test]
async fn golden_058_messages_alias() {
    replay(vec![DEFAULT_SCRIPT], Some(246), "058-messages-alias").await;
}

/// `059-messages-errors`: the errors the routes answer before and instead of
/// a generation - Python's own bad-JSON text, the missing messages, the
/// single-model fallback an unknown name gets, a part type the translation
/// drops, and the `""` model the fallback does not cover.
#[tokio::test]
async fn golden_059_messages_errors() {
    replay(vec![DEFAULT_SCRIPT], None, "059-messages-errors").await;
}

/// `070-messages-tool-result`: the tool call, then its result sent back and
/// the answer that follows it.
#[tokio::test]
async fn golden_070_messages_tool_result() {
    replay(
        vec![
            weather(1301, 96),
            Script {
                reasoning: "Checked.",
                content: "Sunny and 21C in Paris.",
                calls: &[],
                usage: Usage {
                    prompt_tokens: 1483,
                    completion_tokens: 42,
                    cached_tokens: 0,
                    reasoning_tokens: 0,
                },
                error: None,
                finish: FinishReason::Stop,
            },
        ],
        None,
        "070-messages-tool-result",
    )
    .await;
}

/// `071-messages-tool-choice`: the call under `"auto"`, under `"any"` and
/// under a named choice the prompt size drops for.
#[tokio::test]
async fn golden_071_messages_tool_choice() {
    replay(
        vec![weather(1301, 96), weather(1301, 96), weather(252, 96)],
        None,
        "071-messages-tool-choice",
    )
    .await;
}

/// `072-messages-two-tool-calls`: two calls in one reply, collected and
/// streamed - each call its own block, opened when its first piece comes.
#[tokio::test]
async fn golden_072_messages_two_tool_calls() {
    let two = Script {
        reasoning: "",
        content: "",
        calls: &[WEATHER, TIME],
        usage: Usage {
            prompt_tokens: 1468,
            completion_tokens: 187,
            cached_tokens: 0,
            reasoning_tokens: 0,
        },
        error: None,
        finish: FinishReason::ToolCalls,
    };
    replay(vec![two], Some(1468), "072-messages-two-tool-calls").await;
}

/// `073-messages-thinking-tool-use`: thinking first, then the call - the
/// thinking block closes and the `tool_use` block opens.
#[tokio::test]
async fn golden_073_messages_thinking_tool_use() {
    replay(
        vec![Script {
            reasoning: "Thinking about it.",
            content: "",
            calls: &[WEATHER],
            usage: Usage {
                prompt_tokens: 1301,
                completion_tokens: 124,
                cached_tokens: 0,
                reasoning_tokens: 0,
            },
            error: None,
            finish: FinishReason::ToolCalls,
        }],
        None,
        "073-messages-thinking-tool-use",
    )
    .await;
}

/// `074-messages-stream-stop-sequences`: the streamed stop-sequence reply -
/// the golden pins the stop matcher's held-back chunk at the cut (`"m "` rides
/// one delta), which only the engine's own matcher reproduces.
#[tokio::test]
async fn golden_074_messages_stream_stop_sequences() {
    replay(
        vec![Script {
            reasoning: "Thinking about it.",
            content: "Hello from the mock engine.",
            calls: &[],
            usage: Usage {
                prompt_tokens: 246,
                completion_tokens: 47,
                cached_tokens: 0,
                reasoning_tokens: 0,
            },
            error: None,
            finish: FinishReason::Stop,
        }],
        Some(246),
        "074-messages-stream-stop-sequences",
    )
    .await;
}

/// `075-messages-stream-max-tokens`: the streamed cap cut - the text block's
/// half thought and the `max_tokens` finish.
#[tokio::test]
async fn golden_075_messages_stream_max_tokens() {
    replay(
        vec![Script {
            reasoning: "",
            content: "Thinking a",
            calls: &[],
            usage: Usage {
                prompt_tokens: 40,
                completion_tokens: 10,
                cached_tokens: 0,
                reasoning_tokens: 0,
            },
            error: None,
            finish: FinishReason::Length,
        }],
        Some(40),
        "075-messages-stream-max-tokens",
    )
    .await;
}

/// `076-messages-beta-query`: all three routes with `?beta=true` on the path
/// - the query rides along and changes nothing.
#[tokio::test]
async fn golden_076_messages_beta_query() {
    replay(vec![DEFAULT_SCRIPT], Some(246), "076-messages-beta-query").await;
}

/// `077-messages-system-blocks`: a `system` given as content blocks; the
/// answer is the mock's at the prompt those blocks render to.
#[tokio::test]
async fn golden_077_messages_system_blocks() {
    replay(vec![default_at(281, 56)], None, "077-messages-system-blocks").await;
}

/// `078-messages-count-tokens-tools`: the count route renders the tools it
/// was offered into the prompt it counts.
#[tokio::test]
async fn golden_078_messages_count_tokens_tools() {
    replay(vec![DEFAULT_SCRIPT], Some(1301), "078-messages-count-tokens-tools").await;
}

/// `079-messages-tool-choice-forced`: a forced call the engine never made -
/// the raw tool markup stands as text with `end_turn` - and a named choice
/// no offered tool answers to.
#[tokio::test]
async fn golden_079_messages_tool_choice_forced() {
    let markup = "<tool_call>\n<function=get_weather>\nI will check the weather now.";
    replay(
        vec![
            Script {
                reasoning: "I will check the weather now.\n",
                content: markup,
                calls: &[],
                usage: Usage {
                    prompt_tokens: 1301,
                    completion_tokens: 105,
                    cached_tokens: 0,
                    reasoning_tokens: 0,
                },
                error: None,
                finish: FinishReason::Stop,
            },
            Script {
                reasoning: "",
                content: markup,
                calls: &[],
                usage: Usage {
                    prompt_tokens: 1138,
                    completion_tokens: 30,
                    cached_tokens: 0,
                    reasoning_tokens: 0,
                },
                error: None,
                finish: FinishReason::Stop,
            },
        ],
        None,
        "079-messages-tool-choice-forced",
    )
    .await;
}

/// The `/v1/v1` aliases fold before the method table (`serve/handler.py` 465
/// `request_path` over 99-113): a GET on each is a GET on the canonical path,
/// so the 405 names the FOLDED path - `/v1/messages answers a POST, not a
/// GET` - with `Allow: POST` (handler 608-610), the same answer the mounted
/// pair gives (`routes/mod.rs`'s `fallback`, through
/// `method_not_allowed_fallback`).
#[tokio::test]
async fn a_get_on_a_v1_v1_alias_answers_405_with_allow_post() {
    let server = TestServer::start(&[MODEL], vec![fake_backend(MODEL)])
        .await
        .expect("server");
    for (path, folded) in [
        ("/v1/v1/messages", "/v1/messages"),
        ("/v1/v1/messages/count_tokens", "/v1/messages/count_tokens"),
    ] {
        let (status, body, headers) = server.get_headers(path).await;
        assert_eq!(status, 405, "GET {path}: {body}");
        assert_eq!(
            headers.get("allow").and_then(|v| v.to_str().ok()),
            Some("POST"),
            "the 405 on {path} names the method: {headers:?}"
        );
        assert_eq!(
            body["error"]["message"],
            format!("{folded} answers a POST, not a GET"),
            "{path}: the folded text - {body}"
        );
    }
}

// The engine errors: the table in `routes::error_map.rs`, replayed through the
// route. Python's `_anthropic` has no try of its own (`serve/handler.py`
// 1591-1641), so every error before the stream opens reaches the `do_POST`
// arms (851-877) - the PLAIN two-key body on any path but `/v1/responses` -
// and the stream loop's own arms (1633-1638) are the api_error frames.

/// The request every error test drives: the plain question.
fn ask(stream: bool) -> Value {
    let mut body = json!({"model": MODEL, "messages": [{"role": "user", "content": "hi"}]});
    if stream {
        body["stream"] = json!(true);
    }
    body
}

/// A backend whose `generate` fails at once with `error`: the engine call of a
/// granted turn failing before any event.
fn failing_generate(error: EngineError) -> Arc<GoldenBackend> {
    let mut backend = GoldenBackend::new(vec![DEFAULT_SCRIPT]);
    Arc::get_mut(&mut backend).expect("the only handle").fail_generate = Some(error);
    backend
}

/// A collected engine 5xx: not a death and not the request's fault - the
/// `do_POST` `EngineError` arm's 500 `server_error` with `str(e)`
/// (`serve/handler.py` 851-856), whatever the shared table says.
#[tokio::test]
async fn a_collected_engine_5xx_answers_500_server_error() {
    let backend = GoldenBackend::new(vec![Script {
        error: Some(EngineError::Failed {
            status: Some(500),
            kind: "server_error".to_string(),
            message: "engine broke".to_string(),
        }),
        ..DEFAULT_SCRIPT
    }]);
    let server = raised_with(backend, None).await;
    let (status, body) = server.post("/v1/messages", ask(false)).await;
    assert_eq!(status, 500, "the EngineError arm: {body}");
    assert_eq!(
        body,
        json!({"error": {"type": "server_error", "message": "engine broke"}}),
        "the plain two-key body (handler.py 851-856)"
    );
}

/// A collected engine 4xx: the engine's refusal of THIS request is a plain
/// `ValueError` in Python (`request_err`, `serve/engine/process.py` 200-209),
/// so the `ValueError` arm answers 400 `invalid_request_error` - whatever the
/// engine's own 4xx was (`serve/handler.py` 863-867).
#[tokio::test]
async fn a_collected_engine_4xx_answers_400_invalid_request_error() {
    for engine_status in [400_u16, 413] {
        let backend = GoldenBackend::new(vec![Script {
            error: Some(EngineError::Failed {
                status: Some(engine_status),
                kind: "payload_too_large".to_string(),
                message: "the prompt is too large".to_string(),
            }),
            ..DEFAULT_SCRIPT
        }]);
        let server = raised_with(backend, None).await;
        let (status, body) = server.post("/v1/messages", ask(false)).await;
        assert_eq!(status, 400, "engine {engine_status}: {body}");
        assert_eq!(
            body,
            json!({"error": {"type": "invalid_request_error", "message": "the prompt is too large"}}),
            "the engine's own 4xx is the request's 400 (handler.py 863-867)"
        );
    }
}

/// A collected death: the `EngineDied` arm's 503 with the restart hint
/// (`serve/handler.py` 874-875 over `_died` 449-451).
#[tokio::test]
async fn a_collected_death_answers_503_hinted() {
    let backend = GoldenBackend::new(vec![Script {
        error: Some(EngineError::Died {
            note: "the process ended".to_string(),
        }),
        ..DEFAULT_SCRIPT
    }]);
    let server = raised_with(backend, None).await;
    let (status, body) = server.post("/v1/messages", ask(false)).await;
    assert_eq!(status, 503, "the EngineDied arm: {body}");
    assert_eq!(
        body,
        json!({"error": {"type": "server_error", "message": "the process ended; the next request restarts it"}}),
        "the hinted words (handler.py 874-875, 449-451)"
    );
}

/// A start-time engine 5xx, collected and streamed alike: `primed` re-raises
/// it before the headers (`serve/prompt.py` 136-162), so both ways answer the
/// `do_POST` arm's real 500 - the stream never opens.
#[tokio::test]
async fn a_start_time_5xx_answers_500_before_the_headers() {
    let backend = failing_generate(EngineError::Failed {
        status: Some(500),
        kind: "server_error".to_string(),
        message: "engine broke".to_string(),
    });
    let server = raised_with(backend, None).await;
    for stream in [false, true] {
        let (status, body) = server.post("/v1/messages", ask(stream)).await;
        assert_eq!(status, 500, "stream {stream}: {body}");
        assert_eq!(
            body,
            json!({"error": {"type": "server_error", "message": "engine broke"}}),
            "stream {stream}: the real status, the plain body (handler.py 851-856)"
        );
    }
}

/// A start-time engine 4xx: the re-raised `ValueError` - 400
/// `invalid_request_error`, collected and streamed alike
/// (`serve/prompt.py` 136-162 over `serve/handler.py` 863-867).
#[tokio::test]
async fn a_start_time_4xx_answers_400_before_the_headers() {
    let backend = failing_generate(EngineError::Failed {
        status: Some(413),
        kind: "payload_too_large".to_string(),
        message: "the prompt is too large".to_string(),
    });
    let server = raised_with(backend, None).await;
    for stream in [false, true] {
        let (status, body) = server.post("/v1/messages", ask(stream)).await;
        assert_eq!(status, 400, "stream {stream}: {body}");
        assert_eq!(
            body,
            json!({"error": {"type": "invalid_request_error", "message": "the prompt is too large"}}),
            "stream {stream}: the request's 400 whatever the engine's 4xx (handler.py 863-867)"
        );
    }
}

/// A start-time death, streamed: `primed` HOLDS it to raise inside the replay
/// (`serve/prompt.py` 136-162), so the answer opens 200 and the death rides
/// the stream as the loop's own arm writes it (handler 1633-1635): the
/// `api_error` frame with the hinted words, and NO `message_start` - the
/// generator yields it only once a real event follows the count
/// (`serve/api/anthropic.py` 22-27, 44-47).
#[tokio::test]
async fn a_start_time_death_streamed_is_only_the_api_error_frame() {
    let backend = failing_generate(EngineError::Died {
        note: "the engine died mid-turn".to_string(),
    });
    let server = raised_with(backend, None).await;
    let req = server.build_post("/v1/messages", ask(true).to_string().into_bytes(), &[]);
    let response = server.response(req).await;
    assert_eq!(response.status().as_u16(), 200, "the stream opens");
    let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
    let frames = parse_sse(&String::from_utf8_lossy(&bytes));
    assert_eq!(
        frames,
        vec![json!({
            "event": "error",
            "data": {
                "type": "error",
                "error": {
                    "type": "api_error",
                    "message": "the engine died mid-turn; the next request restarts it"
                }
            }
        })],
        "only the api_error frame (handler.py 1633-1635)"
    );
}

/// `count_tokens` on a model that is known but not loaded: Python picks the
/// service by name without loading it (`serve/handler.py` 801-812,
/// `service_for`) and counts with its host-side tokenizer (1584-1589), so the
/// cold model answers 200 with its count - never a 503 or a load. The 503 the
/// route keeps is for a model with no text port at all (IR-4), which Python
/// never has.
#[tokio::test]
async fn count_tokens_on_a_cold_model_counts_without_loading() {
    let backend = GoldenBackend::new(vec![DEFAULT_SCRIPT]);
    let server = TestServer::start_cold_with(&[MODEL], vec![backend as Arc<dyn ReplicaBackend>], |cfg| {
        cfg.model_text.insert(ModelId(1), Arc::new(FixedCount::new(7)));
    })
    .await
    .expect("the server starts");
    let (status, body) = server.post("/v1/messages/count_tokens", ask(false)).await;
    assert_eq!((200, json!({"input_tokens": 7})), (status, body), "a cold model counts");
}

/// A server whose one engine holds its start on `gate` and whose `generate`
/// then fails with `error`: with a short queue beat the stream's headers go
/// out while the load waits, so the start-time error lands after them.
async fn gated_cold(error: EngineError, gate: &Arc<flowtilla_engine::fake_api::Gate>) -> TestServer {
    let backend = Arc::new(GoldenBackend {
        inner: Arc::new(FakeBackend::builder(MODEL).gate_start(Arc::clone(gate)).build()),
        scripts: vec![DEFAULT_SCRIPT],
        turn: AtomicUsize::new(0),
        calls: AtomicUsize::new(0),
        fail_generate: Some(error),
    });
    TestServer::start_cold_with(&[MODEL], vec![backend as Arc<dyn ReplicaBackend>], |cfg| {
        cfg.control_wait = std::time::Duration::from_secs(5);
        cfg.queue_beat = std::time::Duration::from_millis(50);
    })
    .await
    .expect("the server starts")
}

/// The streamed answer to a request on `server` while `gate` is released a
/// moment after the headers went out: the status and the raw SSE text.
async fn streamed_after_a_beat(server: &TestServer, gate: &Arc<flowtilla_engine::fake_api::Gate>) -> (u16, String) {
    let release = Arc::clone(gate);
    let opener = tokio::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        release.release();
    });
    let req = server.build_post("/v1/messages", ask(true).to_string().into_bytes(), &[]);
    let response = server.response(req).await;
    let status = response.status().as_u16();
    let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
    opener.await.expect("the gate opens");
    let raw = String::from_utf8_lossy(&bytes).into_owned();
    // The beat committed the headers before the error existed: Python's
    // `_take_turn` writes `_sse()` and the keep-alive comment on the beat
    // (`serve/handler.py` 358-362), so the error frame follows that comment.
    assert!(
        raw.starts_with(": keep-alive\n\n"),
        "the beat's comment opens the body: {raw}"
    );
    (status, raw)
}

/// A start-time engine failure after a queue beat committed the headers:
/// Python's `primed` re-raises it before `_anthropic`'s loop, do_POST's
/// `EngineError` arm builds the plain body (`serve/handler.py` 851-856) and
/// `_json` sends it through `_stream_error` (418-430): the bare frame with
/// `server_error`, written with `ensure_ascii=False` - not the loop's
/// api_error frame.
#[tokio::test]
async fn a_start_time_failure_after_a_beat_is_the_bare_server_error_frame() {
    let gate = flowtilla_engine::fake_api::Gate::new();
    let server = gated_cold(
        EngineError::Failed {
            status: Some(500),
            kind: "server_error".to_string(),
            message: "the engine broke on \u{65e5}\u{672c}".to_string(),
        },
        &gate,
    )
    .await;
    let (status, raw) = streamed_after_a_beat(&server, &gate).await;
    assert_eq!(200, status, "the beat committed the headers");
    assert_eq!(
        parse_sse(&raw),
        vec![json!({
            "event": "error",
            "data": {"type": "error", "error": {"type": "server_error", "message": "the engine broke on \u{65e5}\u{672c}"}}
        })],
        "handler.py 418-430 over 851-856: {raw}"
    );
    assert!(
        raw.contains("\u{65e5}\u{672c}"),
        "ensure_ascii=False keeps the text raw: {raw}"
    );
}

/// A start-time engine refusal after a queue beat: the plain `ValueError` of
/// `request_err` (`serve/engine/process.py` 200-209) reaches do_POST's
/// `ValueError` arm (`serve/handler.py` 863-867) and rides `_stream_error`:
/// the bare frame with `invalid_request_error`.
#[tokio::test]
async fn a_start_time_refusal_after_a_beat_is_the_bare_invalid_request_frame() {
    let gate = flowtilla_engine::fake_api::Gate::new();
    let server = gated_cold(
        EngineError::Failed {
            status: Some(400),
            kind: "invalid_request_error".to_string(),
            message: "prompt (9 tokens) exceeds the context".to_string(),
        },
        &gate,
    )
    .await;
    let (status, raw) = streamed_after_a_beat(&server, &gate).await;
    assert_eq!(200, status, "the beat committed the headers");
    assert_eq!(
        parse_sse(&raw),
        vec![json!({
            "event": "error",
            "data": {"type": "error", "error": {"type": "invalid_request_error", "message": "prompt (9 tokens) exceeds the context"}}
        })],
        "handler.py 418-430 over 863-867: {raw}"
    );
}

/// A start-time death, collected: the held error rides the collect and reaches
/// the `do_POST` `EngineDied` arm - 503 with the hinted words
/// (`serve/prompt.py` 136-162 over `serve/handler.py` 874-875).
#[tokio::test]
async fn a_start_time_death_collected_answers_503_hinted() {
    let backend = failing_generate(EngineError::Died {
        note: "the engine died mid-turn".to_string(),
    });
    let server = raised_with(backend, None).await;
    let (status, body) = server.post("/v1/messages", ask(false)).await;
    assert_eq!(status, 503, "the EngineDied arm: {body}");
    assert_eq!(
        body,
        json!({"error": {"type": "server_error", "message": "the engine died mid-turn; the next request restarts it"}}),
        "the hinted words (handler.py 874-875, 449-451)"
    );
}

/// A death mid-stream: the answer opened, so the death rides the stream as the
/// loop's `EngineDied` arm writes it - the `api_error` frame with the hinted
/// words, after the frames the reply already wrote (handler 1633-1635).
#[tokio::test]
async fn a_mid_stream_death_is_the_api_error_frame_hinted() {
    let backend = GoldenBackend::new(vec![Script {
        error: Some(EngineError::Died {
            note: "died mid reply".to_string(),
        }),
        ..DEFAULT_SCRIPT
    }]);
    let server = raised_with(backend, None).await;
    let req = server.build_post("/v1/messages", ask(true).to_string().into_bytes(), &[]);
    let response = server.response(req).await;
    assert_eq!(response.status().as_u16(), 200);
    let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
    let frames = parse_sse(&String::from_utf8_lossy(&bytes));
    assert_eq!(
        frames.first().and_then(|f| f["event"].as_str()),
        Some("message_start"),
        "the reply opened before the death"
    );
    assert_eq!(
        frames.last(),
        Some(&json!({"event": "error", "data": {"type": "error", "error": {
            "type": "api_error",
            "message": "died mid reply; the next request restarts it"
        }}})),
        "the last frame is the hinted api_error (handler.py 1633-1635)"
    );
}

/// An engine failure mid-stream: the loop's `ValueError` arm - the
/// `api_error` frame with `str(e)`, no hint (handler 1636-1638).
#[tokio::test]
async fn a_mid_stream_engine_failure_is_the_api_error_str_e() {
    let backend = GoldenBackend::new(vec![Script {
        error: Some(EngineError::Failed {
            status: Some(500),
            kind: "server_error".to_string(),
            message: "engine broke".to_string(),
        }),
        ..DEFAULT_SCRIPT
    }]);
    let server = raised_with(backend, None).await;
    let req = server.build_post("/v1/messages", ask(true).to_string().into_bytes(), &[]);
    let response = server.response(req).await;
    assert_eq!(response.status().as_u16(), 200);
    let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
    let frames = parse_sse(&String::from_utf8_lossy(&bytes));
    assert_eq!(
        frames.last(),
        Some(&json!({"event": "error", "data": {"type": "error", "error": {
            "type": "api_error",
            "message": "engine broke"
        }}})),
        "the last frame is the api_error with str(e) (handler.py 1636-1638)"
    );
}

/// The stream loop's error frames are `json.dumps(err)`'s - `ensure_ascii`
/// True (handler 1634, 1637): non-ASCII in the message rides as a backslash-u
/// escape, where the content frames and `_stream_error` keep the text raw.
#[tokio::test]
async fn a_non_ascii_mid_stream_message_is_escaped() {
    let backend = GoldenBackend::new(vec![Script {
        error: Some(EngineError::Died {
            note: "morte \u{e0} Paris".to_string(),
        }),
        ..DEFAULT_SCRIPT
    }]);
    let server = raised_with(backend, None).await;
    let req = server.build_post("/v1/messages", ask(true).to_string().into_bytes(), &[]);
    let response = server.response(req).await;
    assert_eq!(response.status().as_u16(), 200);
    let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
    let raw = String::from_utf8_lossy(&bytes).into_owned();
    assert!(
        raw.contains("morte \\u00e0 Paris"),
        "the escaped message is in the raw frame: {raw}"
    );
    assert!(!raw.contains('\u{e0}'), "the raw byte is escaped, not written as it is");
}

// `count_tokens` with media: Python runs the media checks and then counts the
// encoded media (`serve/handler_raw.py::_count_tokens`,
// `serve/service_prompt.py::ServicePrompt.count_media_tokens`); this server
// cannot encode media on this route, so a request that passes the checks is
// refused instead of answered with a short count, and one that fails them is
// refused with the generation route's own words.

const COUNT_TOKENS_NO_VISION: &str = "this server was started without image input (--vision), so it cannot read images";
const COUNT_TOKENS_SYSTEM_IMAGE: &str = "a system prompt cannot hold an image";
const COUNT_TOKENS_NO_VIDEO: &str = "this model reads no video";
const COUNT_TOKENS_VIDEO_OFF: &str = "this server cannot read video: FFmpeg not found";
const COUNT_TOKENS_MEDIA_UNSUPPORTED: &str =
    "counting tokens for a request with images or videos is not supported by this server yet";

/// A raised server whose model answers `vision` / `reads_video` from its
/// engine facts (the `ModelId(1)` the first resident model registers under)
/// and counts every prompt as 7 tokens.
async fn count_tokens_server(vision: Option<bool>, reads_video: Option<bool>) -> TestServer {
    count_tokens_server_with_port(vision, reads_video, true).await
}

/// A raised server like [`count_tokens_server`], but with no `model_text`
/// port for the model at all: the port lookup answers 503.
async fn count_tokens_server_without_port(vision: Option<bool>, reads_video: Option<bool>) -> TestServer {
    count_tokens_server_with_port(vision, reads_video, false).await
}

async fn count_tokens_server_with_port(vision: Option<bool>, reads_video: Option<bool>, with_port: bool) -> TestServer {
    let server = TestServer::start_with(&[MODEL], vec![fake_backend(MODEL)], move |cfg| {
        let mut facts = EngineFacts::none();
        if let Some(vision) = vision {
            facts = facts.with_vision(BTreeMap::from([(ModelId(1), vision)]));
        }
        if let Some(reads_video) = reads_video {
            facts = facts.with_reads_video(BTreeMap::from([(ModelId(1), reads_video)]));
        }
        cfg.engine_facts = facts;
        if with_port {
            cfg.model_text.insert(ModelId(1), Arc::new(FixedCount::new(7)));
        }
    })
    .await
    .expect("server");
    server.raise().await.expect("the engines start");
    server
}

/// A raised server like [`count_tokens_server`], with the model's replica's
/// `VIDEO ` line watch set to `line` and the model's replica booked
/// (`EngineFacts::with_video` / `with_replicas`, as `mv1b_status`'s
/// `wired_facts` fills them), so `count_tokens` reads the encoder's video
/// state through `model_video_state`. The sender rides out so the watch
/// stays live for the test's request.
async fn count_tokens_server_with_video_line(
    vision: Option<bool>,
    reads_video: Option<bool>,
    line: &str,
) -> (TestServer, tokio::sync::watch::Sender<Option<String>>) {
    let (tx, rx) = tokio::sync::watch::channel(Some(line.to_string()));
    let server = TestServer::start_with(&[MODEL], vec![fake_backend(MODEL)], move |cfg| {
        let mut facts = EngineFacts::none();
        if let Some(vision) = vision {
            facts = facts.with_vision(BTreeMap::from([(ModelId(1), vision)]));
        }
        if let Some(reads_video) = reads_video {
            facts = facts.with_reads_video(BTreeMap::from([(ModelId(1), reads_video)]));
        }
        facts = facts
            .with_video(BTreeMap::from([(ReplicaId(1), rx)]))
            .with_replicas(BTreeMap::from([(ModelId(1), ReplicaId(1))]));
        cfg.engine_facts = facts;
        cfg.model_text.insert(ModelId(1), Arc::new(FixedCount::new(7)));
    })
    .await
    .expect("server");
    server.raise().await.expect("the engines start");
    (server, tx)
}

fn count_tokens_image() -> Value {
    json!({"model": MODEL, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "hi"},
        {"type": "image", "source": {"type": "url", "url": "data:image/png;base64,iVBORw0KGgo="}}
    ]}]})
}

fn count_tokens_system_image() -> Value {
    json!({"model": MODEL,
        "system": [
            {"type": "text", "text": "be nice"},
            {"type": "image", "source": {"type": "url", "url": "data:image/png;base64,iVBORw0KGgo="}}
        ],
        "messages": [{"role": "user", "content": "hi"}]})
}

fn count_tokens_video() -> Value {
    json!({"model": MODEL, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "hi"},
        {"type": "video", "source": {"type": "url", "url": "data:video/mp4;base64,AAAA"}}
    ]}]})
}

fn assert_count_tokens_refusal(status: u16, body: &Value, message: &str) {
    assert_eq!(400, status, "the media refusal: {body}");
    assert_eq!(
        *body,
        json!({"error": {"type": "invalid_request_error", "message": message}}),
        "the full refusal body"
    );
}

/// An image on a model whose vision fact is `Some(false)` answers the
/// no-vision refusal (`serve/service_prompt.py::ServicePrompt._check_images`).
#[tokio::test]
async fn count_tokens_with_an_image_on_a_model_without_vision_is_refused() {
    let server = count_tokens_server(Some(false), None).await;
    let (status, body) = server.post("/v1/messages/count_tokens", count_tokens_image()).await;
    assert_count_tokens_refusal(status, &body, COUNT_TOKENS_NO_VISION);
}

/// An image in the `system` prompt with vision on answers the system-image
/// refusal (`serve/service_prompt.py::ServicePrompt._check_images`).
#[tokio::test]
async fn count_tokens_with_an_image_in_the_system_prompt_is_refused() {
    let server = count_tokens_server(Some(true), None).await;
    let (status, body) = server
        .post("/v1/messages/count_tokens", count_tokens_system_image())
        .await;
    assert_count_tokens_refusal(status, &body, COUNT_TOKENS_SYSTEM_IMAGE);
}

/// A video on a model that reads no video answers its refusal
/// (`serve/service_prompt.py::ServicePrompt._check_videos`).
#[tokio::test]
async fn count_tokens_with_a_video_on_a_model_that_reads_no_video_is_refused() {
    let server = count_tokens_server(Some(true), Some(false)).await;
    let (status, body) = server.post("/v1/messages/count_tokens", count_tokens_video()).await;
    assert_count_tokens_refusal(status, &body, COUNT_TOKENS_NO_VIDEO);
}

/// An image with vision on passes the media checks and answers the
/// not-supported refusal, not a short count.
#[tokio::test]
async fn count_tokens_with_an_image_and_vision_on_is_refused_as_unsupported() {
    let server = count_tokens_server(Some(true), None).await;
    let (status, body) = server.post("/v1/messages/count_tokens", count_tokens_image()).await;
    assert_count_tokens_refusal(status, &body, COUNT_TOKENS_MEDIA_UNSUPPORTED);
}

/// A request without media is unchanged: 200 with the port's count.
#[tokio::test]
async fn count_tokens_without_media_still_counts() {
    let server = count_tokens_server(Some(true), None).await;
    let (status, body) = server.post("/v1/messages/count_tokens", ask(false)).await;
    assert_eq!(
        (200, json!({"input_tokens": 7})),
        (status, body),
        "no media counts as before"
    );
}

/// A video with vision on and `reads_video` on passes the media checks and
/// answers the not-supported refusal, not a short count.
#[tokio::test]
async fn count_tokens_with_a_video_and_vision_and_reads_video_on_is_refused_as_unsupported() {
    let server = count_tokens_server(Some(true), Some(true)).await;
    let (status, body) = server.post("/v1/messages/count_tokens", count_tokens_video()).await;
    assert_count_tokens_refusal(status, &body, COUNT_TOKENS_MEDIA_UNSUPPORTED);
}

/// A video with vision and `reads_video` on but the replica's `VIDEO ` line
/// `off FFmpeg not found` answers the encoder's refusal
/// (`serve/service_prompt.py::ServicePrompt._video_state_check`, via
/// `routes/media.rs`'s `VIDEO_STATE`), not the not-supported refusal.
#[tokio::test]
async fn count_tokens_with_a_video_and_an_encoder_that_cannot_read_video_is_refused() {
    let (server, _tx) = count_tokens_server_with_video_line(Some(true), Some(true), "off FFmpeg not found").await;
    let (status, body) = server.post("/v1/messages/count_tokens", count_tokens_video()).await;
    assert_count_tokens_refusal(status, &body, COUNT_TOKENS_VIDEO_OFF);
}

/// A video with vision and `reads_video` on and the replica's `VIDEO ` line
/// `on FFmpeg 8` passes the encoder check and answers the not-supported
/// refusal.
#[tokio::test]
async fn count_tokens_with_a_video_and_an_encoder_that_reads_video_is_refused_as_unsupported() {
    let (server, _tx) = count_tokens_server_with_video_line(Some(true), Some(true), "on FFmpeg 8").await;
    let (status, body) = server.post("/v1/messages/count_tokens", count_tokens_video()).await;
    assert_count_tokens_refusal(status, &body, COUNT_TOKENS_MEDIA_UNSUPPORTED);
}

/// An image with vision on but no text port answers the port lookup's 503
/// before any media check: the turn Python takes first
/// (`serve/handler_raw.py::_count_tokens`, `self._take_turn()`), not the
/// media 400.
#[tokio::test]
async fn count_tokens_with_an_image_and_no_text_port_answers_503_before_the_media_refusal() {
    let server = count_tokens_server_without_port(Some(true), None).await;
    let (status, body) = server.post("/v1/messages/count_tokens", count_tokens_image()).await;
    assert_eq!(
        (
            503,
            json!({"error": {"type": "server_error", "message": "the model's tokenizer is not loaded here"}})
        ),
        (status, body),
        "the missing port answers before the media refusal"
    );
}

// `response_format` on `/v1/messages/count_tokens`, against the golden
// corpus `tools/text_route_format_fixtures.py` generates: a bad format is
// the 400 `invalid_request_error` with Python's text (the bad
// `stop_sequences` first, where the request holds both), and a good one
// reaches `ModelText::count_tokens`.

/// The text-route format corpus, read from the server crate's test data.
fn text_route_format_corpus() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/text_route_format/corpus.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("bad json in {}: {e}", path.display()))
}

#[tokio::test]
async fn count_tokens_checks_the_response_format() {
    let port = Arc::new(FixedCount::new(7));
    let backend = GoldenBackend::new(vec![DEFAULT_SCRIPT]);
    let server = TestServer::start_cold_with(&[MODEL], vec![backend as Arc<dyn ReplicaBackend>], |cfg| {
        cfg.model_text.insert(ModelId(1), port.clone() as Arc<dyn ModelText>);
    })
    .await
    .expect("the server starts");
    let corpus = text_route_format_corpus();
    for row in corpus["refusals"].as_array().expect("refusals") {
        if row["route"].as_str() != Some("count_tokens") {
            continue;
        }
        let name = row["name"].as_str().unwrap_or("<unnamed>");
        let (status, body) = server.post("/v1/messages/count_tokens", row["request"].clone()).await;
        assert_eq!(status, 400, "{name}: {body}");
        assert_eq!(body["error"]["type"], "invalid_request_error", "{name}: {body}");
        assert_eq!(body["error"]["message"], row["error"], "{name}: {body}");
    }
    for row in corpus["prompts"].as_array().expect("prompts") {
        if row["route"].as_str() != Some("count_tokens") {
            continue;
        }
        let name = row["name"].as_str().unwrap_or("<unnamed>");
        let (status, body) = server.post("/v1/messages/count_tokens", row["request"].clone()).await;
        assert_eq!(
            (status, body.clone()),
            (200, json!({"input_tokens": 7})),
            "{name}: {body}"
        );
        assert_eq!(
            port.seen(),
            Some(Some(row["response_format"].clone())),
            "{name}: the format reaches `ModelText::count_tokens`"
        );
    }
}
