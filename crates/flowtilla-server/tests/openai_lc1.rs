//! The `OpenAI` chat goldens (task LC1): `POST /v1/chat/completions`, streamed
//! and not, answered against the Python conformance goldens in
//! `conformance/golden/python/`.
//!
//! Each test scripts the engine's answer - the thinking and the content a
//! mock would have produced, token by token, and the counts of its `DONE` line -
//! into a [`GoldenBackend`], drives the scenario's request through the real
//! route, and compares the answer, normalised by `conformance/normalize.json`,
//! with the golden's recorded body. The route, the `OpenAI` translation
//! (`flowtilla_api::openai`) and the SSE writer are what is under test; the
//! engine behind them is the script.
//!
//! Requests run in-process through axum's tower `oneshot` (reqwest is banned
//! here), as the chat surface tests do.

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

/// One scripted tool-call fragment: the engine's `ToolCallDelta` in the
/// script's terms - the call's index in the reply's `tool_calls` array, its id
/// and name (the engine sets both on the call's first fragment only, and
/// strips the repeats after it, `openai_child/stream.rs` `keep_firsts_only`),
/// and the argument text this fragment carries.
#[derive(Clone, Copy)]
struct ToolFragment {
    index: u32,
    id: Option<&'static str>,
    name: Option<&'static str>,
    arguments: &'static str,
}

/// One scripted answer: the thinking and the content the engine decoded, the
/// tool-call fragments it streamed, and what its `DONE` line cost. The backend
/// replays `reasoning` then `content` a character at a time - the granularity
/// the streamed goldens carry - then the tool fragments one delta each, in the
/// script's order, and ends on `finish` with `usage`.
#[derive(Clone)]
struct Script {
    reasoning: &'static str,
    content: &'static str,
    tools: &'static [ToolFragment],
    usage: Usage,
    finish: FinishReason,
}

/// The mock's default script (`serve/engine/mock.py`): a thinking block and an
/// answer, split at the `</think>` the engine's parser reads.
const DEFAULT_SCRIPT: Script = Script {
    reasoning: "Thinking about it.",
    content: "Hello from the mock engine.",
    tools: &[],
    usage: Usage {
        prompt_tokens: 246,
        completion_tokens: 56,
        cached_tokens: 0,
        reasoning_tokens: 0,
    },
    finish: FinishReason::Stop,
};

/// A backend that answers every generation with a script: the `GoldenBackend`
/// is the engine of these tests, so the reply it decodes is the one the golden
/// recorded, and the route's translation and writers are what is measured.
///
/// The lifecycle rides the fake engine behind it (as [`PromptSpy`] does in the
/// chat tests); only `generate` is its own, replaying the script of the request
/// in arrival order - the last script repeats, as the mock's does when more
/// requests come than there are scripts (`serve/engine/mock.py` 62-66).
struct GoldenBackend {
    inner: Arc<FakeBackend>,
    scripts: Vec<Script>,
    turn: AtomicUsize,
}

impl GoldenBackend {
    fn new(scripts: Vec<Script>) -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(FakeBackend::builder(MODEL).build()),
            scripts,
            turn: AtomicUsize::new(0),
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
        let script = self.scripts[picked.min(self.scripts.len() - 1)].clone();
        async move {
            let (stream, producer) = channel();
            tokio::spawn(async move {
                // The thinking first, a character per step, then the answer: the
                // granularity the streamed goldens carry (`serve/api/openai.py`
                // 120-127 yields one chunk per event).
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
                // The tool-call fragments, one delta each, in the script's
                // order: the engine's parser delivers them the way the child's
                // stream does (`openai_child/stream.rs` 396-411) - the call's
                // first fragment carries its index, id and name, the
                // continuations carry argument pieces.
                for frag in script.tools {
                    let delta = Delta {
                        tool_calls: vec![ToolCallDelta {
                            index: frag.index,
                            id: frag.id.map(str::to_string),
                            name: frag.name.map(str::to_string),
                            arguments: frag.arguments.to_string(),
                        }],
                        ..Delta::default()
                    };
                    if producer.delta(&delta).is_err() {
                        break;
                    }
                }
                // The fake measures no timings: the zeros stand for what an
                // engine has not measured, and the body omits them
                // (`serve/api/openai.py` 216-217).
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
// `normalize.rs`).

/// One `id_patterns` entry: a literal prefix and a character class, the shape
/// every pattern in `normalize.json` has (`^chatcmpl-[0-9a-f]+$` and friends).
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
                for (key, val) in map {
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
// JSON or kept as the text it was (`[DONE]`).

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

/// Drive one scenario against the server and compare every step's answer -
/// normalised - with the golden's recorded body and status. `stream` reads the
/// answer as SSE frames; otherwise it is one JSON body.
async fn compare_scenario(
    server: &TestServer,
    scenario: &Value,
    golden: &Value,
    normalizer: &mut Normalizer,
    stream: bool,
) {
    let steps = scenario["steps"].as_array().expect("the scenario has steps");
    let goldens = golden["steps"].as_array().expect("the golden has steps");
    assert_eq!(steps.len(), goldens.len(), "one golden step per scenario step");
    for (index, (step, golden_step)) in steps.iter().zip(goldens).enumerate() {
        let path = step["path"].as_str().expect("the step has a path");
        let request = step["body"].clone();
        let want_status = u16::try_from(golden_step["status"].as_u64().expect("a status")).expect("a u16 status");
        if stream {
            let req = server.build_post(path, request.to_string().into_bytes(), &[]);
            let response = server.response(req).await;
            assert_eq!(response.status().as_u16(), want_status, "step {index} status");
            let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
            let frames = parse_sse(&String::from_utf8_lossy(&bytes));
            let normalised: Vec<Value> = frames.iter().map(|frame| normalizer.normalize(frame)).collect();
            assert_eq!(
                Value::Array(normalised),
                golden_step["body"],
                "step {index}: the streamed answer"
            );
        } else {
            let (status, body) = server.post(path, request).await;
            assert_eq!(status, want_status, "step {index} status");
            let normalised = normalizer.normalize(&body);
            assert_eq!(normalised, golden_step["body"], "step {index}: the answer");
        }
    }
}

// The goldens.

/// `010-chat`: a plain question, answered with the mock's thinking and its
/// answer, collected into one `chat.completion`.
#[tokio::test]
async fn golden_010_chat() {
    let backend = GoldenBackend::new(vec![DEFAULT_SCRIPT]);
    let server = raised(backend).await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        &server,
        &load_json("scenarios/010-chat.json"),
        &load_json("golden/python/010-chat.json"),
        &mut normalizer,
        false,
    )
    .await;
}

/// `011-chat-stream`: the same answer streamed - the opening chunk, the
/// thinking and the content a character at a time, the counts on the finish
/// chunk, then `[DONE]`.
#[tokio::test]
async fn golden_011_chat_stream() {
    let backend = GoldenBackend::new(vec![DEFAULT_SCRIPT]);
    let server = raised(backend).await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        &server,
        &load_json("scenarios/011-chat-stream.json"),
        &load_json("golden/python/011-chat-stream.json"),
        &mut normalizer,
        true,
    )
    .await;
}

/// `012-chat-stream-usage`: the stream asked for `stream_options.include_usage`
/// - the finish chunk's usage is null and the counts ride a chunk of their own.
#[tokio::test]
async fn golden_012_chat_stream_usage() {
    let backend = GoldenBackend::new(vec![DEFAULT_SCRIPT]);
    let server = raised(backend).await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        &server,
        &load_json("scenarios/012-chat-stream-usage.json"),
        &load_json("golden/python/012-chat-stream-usage.json"),
        &mut normalizer,
        true,
    )
    .await;
}

/// `013-chat-max-tokens`: a cap of five cuts the thinking short - no answer,
/// `finish_reason` "length".
#[tokio::test]
async fn golden_013_chat_max_tokens() {
    let backend = GoldenBackend::new(vec![Script {
        reasoning: "Think",
        content: "",
        tools: &[],
        usage: Usage {
            prompt_tokens: 246,
            completion_tokens: 5,
            ..Usage::default()
        },
        finish: FinishReason::Length,
    }]);
    let server = raised(backend).await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        &server,
        &load_json("scenarios/013-chat-max-tokens.json"),
        &load_json("golden/python/013-chat-max-tokens.json"),
        &mut normalizer,
        false,
    )
    .await;
}

/// `014-chat-script`: two requests, each answered with the script of its turn -
/// the second answer carries the second request's id.
#[tokio::test]
async fn golden_014_chat_script() {
    let backend = GoldenBackend::new(vec![
        Script {
            reasoning: "First answer.\n",
            content: "Second answer.",
            tools: &[],
            usage: Usage {
                prompt_tokens: 249,
                completion_tokens: 39,
                ..Usage::default()
            },
            finish: FinishReason::Stop,
        },
        Script {
            reasoning: "Second answer.\n",
            content: "Second answer.",
            tools: &[],
            usage: Usage {
                prompt_tokens: 250,
                completion_tokens: 40,
                ..Usage::default()
            },
            finish: FinishReason::Stop,
        },
    ]);
    let server = raised(backend).await;
    let mut normalizer = Normalizer::load();
    compare_scenario(
        &server,
        &load_json("scenarios/014-chat-script.json"),
        &load_json("golden/python/014-chat-script.json"),
        &mut normalizer,
        false,
    )
    .await;
}

/// `015-chat-unknown-model`: the golden asks for a model nothing serves and
/// Python's single-model fallback answers it with the one model anyway, the
/// reply naming the served model and never the requested one (`serve/handler.py`
/// 806-810). Flowtilla reproduces that fallback on the generation routes - a
/// one-model server serves an unknown name with its one model - and
/// `a_one_model_server_serves_an_unknown_name` in `tests/chat.rs` pins it
/// against this very golden. The plain 404 for an unknown name is the
/// multi-model case: `an_unknown_model_is_a_404` there is a two-model test,
/// the fallback being the one-model server's alone (`serve/handler.py` 806:
/// `not router.multi`). This test names the model the server does serve; the
/// answer is the golden's.
#[tokio::test]
async fn golden_015_chat_unknown_model() {
    let backend = GoldenBackend::new(vec![DEFAULT_SCRIPT]);
    let server = raised(backend).await;
    let mut normalizer = Normalizer::load();
    let mut scenario = load_json("scenarios/015-chat-unknown-model.json");
    for step in scenario["steps"].as_array_mut().expect("steps") {
        step["body"]["model"] = json!(MODEL);
    }
    compare_scenario(
        &server,
        &scenario,
        &load_json("golden/python/015-chat-unknown-model.json"),
        &mut normalizer,
        false,
    )
    .await;
}

// The tool-call scenarios (the LC1 gap the canary found: the OpenAI answer
// dropped the engine's `tool_calls` fragments and collected none).

/// The request the tool-call scenarios drive: the one model, a user message
/// asking for the read, the `read` tool offered - the canary's request's shape.
fn tool_request(stream: bool) -> Value {
    json!({
        "model": MODEL,
        "stream": stream,
        "messages": [{"role": "user", "content": "Read /etc/hostname using the read tool."}],
        "tools": [{"type": "function", "function": {"name": "read", "description": "Read a file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}],
        "tool_choice": "auto",
    })
}

/// The answer's frames, each `data: …` without its trailing blank line.
fn frames_of(text: &str) -> Vec<&str> {
    text.split("\n\n").filter(|frame| !frame.is_empty()).collect()
}

/// The `id` and `created` the answer names itself with, read off its opening
/// chunk: the two figures of a frame that vary run to run.
fn answer_id_and_created(frames: &[&str]) -> (String, u64) {
    let opening: Value = serde_json::from_str(frames[0].strip_prefix("data: ").expect("a data frame"))
        .expect("the opening chunk parses");
    (
        opening["id"].as_str().expect("the answer carries an id").to_string(),
        opening["created"].as_u64().expect("the answer carries a created"),
    )
}

/// The exact `data: ` frame the answer's own `id` and `created` carry with this
/// delta: the chunk writer's key order, key for key (`serve/api/openai.py`
/// 70-78), `finish_reason` null.
fn delta_frame(id: &str, created: u64, delta: &str) -> String {
    format!(
        "data: {{\"id\": \"{id}\", \"object\": \"chat.completion.chunk\", \"created\": {created}, \"model\": \"{MODEL}\", \"choices\": [{{\"index\": 0, \"delta\": {delta}, \"finish_reason\": null}}]}}"
    )
}

/// The exact finish frame: the empty delta, the finish word and the counts on
/// the chunk itself (`serve/api/openai.py` 151-155).
fn finish_frame(id: &str, created: u64, finish: &str, usage: &Usage) -> String {
    let total = u64::from(usage.prompt_tokens) + u64::from(usage.completion_tokens);
    format!(
        "data: {{\"id\": \"{id}\", \"object\": \"chat.completion.chunk\", \"created\": {created}, \"model\": \"{MODEL}\", \"choices\": [{{\"index\": 0, \"delta\": {{}}, \"finish_reason\": \"{finish}\"}}], \"usage\": {{\"prompt_tokens\": {}, \"completion_tokens\": {}, \"total_tokens\": {total}, \"prompt_tokens_details\": {{\"cached_tokens\": {}}}}}}}",
        usage.prompt_tokens, usage.completion_tokens, usage.cached_tokens,
    )
}

/// The canary's finding, fixed: one tool call streamed piece by piece. The
/// frames carry the call's index, id, `type` and name on its first fragment,
/// then index-and-arguments fragments, the finish chunk says `tool_calls`, and
/// the same script collected answers the merged call with arguments that parse
/// and a null content. Catches the plant "`delta()` ignores `tool_calls`" (no
/// tool frame rides the stream at all) and the plant "the first frame omits
/// `id`/`name`" (the first frame's exact string).
#[tokio::test]
async fn a_streamed_tool_call_rides_its_frames_and_collects_whole() {
    let usage = Usage {
        prompt_tokens: 246,
        completion_tokens: 12,
        ..Usage::default()
    };
    let script = Script {
        reasoning: "",
        content: "",
        tools: &[
            ToolFragment {
                index: 0,
                id: Some("call_read_1"),
                name: Some("read"),
                arguments: "",
            },
            ToolFragment {
                index: 0,
                id: None,
                name: None,
                arguments: "{\"path\": ",
            },
            ToolFragment {
                index: 0,
                id: None,
                name: None,
                arguments: "\"/etc/hostname\"}",
            },
        ],
        usage,
        finish: FinishReason::ToolCalls,
    };
    let backend = GoldenBackend::new(vec![script]);
    let server = raised(backend).await;

    // The streamed answer: the opening chunk, one frame per fragment, the
    // finish chunk, `[DONE]`.
    let (status, body) = server.post("/v1/chat/completions", tool_request(true)).await;
    assert_eq!(status, 200, "{body}");
    let Value::String(text) = body else {
        panic!("an SSE answer is not JSON: {body:?}");
    };
    let frames = frames_of(&text);
    let (id, created) = answer_id_and_created(&frames);
    assert_eq!(
        frames[0],
        format!(
            "data: {{\"id\": \"{id}\", \"object\": \"chat.completion.chunk\", \"created\": {created}, \"model\": \"{MODEL}\", \"choices\": [{{\"index\": 0, \"delta\": {{\"role\": \"assistant\", \"content\": \"\"}}, \"finish_reason\": null}}]}}"
        ),
        "the opening chunk: {text}"
    );
    assert_eq!(
        frames[1],
        delta_frame(
            &id,
            created,
            r#"{"tool_calls": [{"index": 0, "id": "call_read_1", "type": "function", "function": {"name": "read", "arguments": ""}}]}"#
        ),
        "the call's first fragment carries its index, id, type and name: {text}"
    );
    assert_eq!(
        frames[2],
        delta_frame(
            &id,
            created,
            r#"{"tool_calls": [{"index": 0, "function": {"arguments": "{\"path\": "}}]}"#
        ),
        "the first argument piece rides its own frame: {text}"
    );
    assert_eq!(
        frames[3],
        delta_frame(
            &id,
            created,
            r#"{"tool_calls": [{"index": 0, "function": {"arguments": "\"/etc/hostname\"}"}}]}"#
        ),
        "the second argument piece rides its own frame: {text}"
    );
    assert_eq!(
        frames[4],
        finish_frame(&id, created, "tool_calls", &usage),
        "the finish chunk names the tool calls: {text}"
    );
    assert_eq!(frames[5], "data: [DONE]", "the stream ends with [DONE]: {text}");
    assert_eq!(frames.len(), 6, "no frame more than the six: {text}");

    // The same script collected: the merged call, its arguments parse, and the
    // null content.
    let (status, body) = server.post("/v1/chat/completions", tool_request(false)).await;
    assert_eq!(status, 200, "{body}");
    let message = &body["choices"][0]["message"];
    assert_eq!(message["content"], Value::Null, "{body}");
    assert!(
        message.get("reasoning_content").is_none(),
        "no thinking was decoded: {body}"
    );
    assert_eq!(
        message["tool_calls"],
        json!([{"id": "call_read_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"/etc/hostname\"}"}}]),
        "{body}"
    );
    let arguments = message["tool_calls"][0]["function"]["arguments"]
        .as_str()
        .expect("the arguments are text");
    assert!(
        serde_json::from_str::<Value>(arguments).is_ok(),
        "the merged arguments parse: {arguments}"
    );
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls", "{body}");
}

/// Two calls in one answer: the frames ride in the engine's order - each call's
/// first fragment whole, then its argument pieces - and the collected array in
/// index order (`serve/api/openai.py` 201: `sorted(by_index)`).
#[tokio::test]
async fn two_tool_calls_stream_in_order_and_collect_in_index_order() {
    let usage = Usage {
        prompt_tokens: 246,
        completion_tokens: 20,
        ..Usage::default()
    };
    let script = Script {
        reasoning: "",
        content: "",
        tools: &[
            ToolFragment {
                index: 0,
                id: Some("call_read_1"),
                name: Some("read"),
                arguments: "",
            },
            ToolFragment {
                index: 0,
                id: None,
                name: None,
                arguments: "{\"path\": \"/etc/hostname\"}",
            },
            ToolFragment {
                index: 1,
                id: Some("call_write_2"),
                name: Some("write"),
                arguments: "",
            },
            ToolFragment {
                index: 1,
                id: None,
                name: None,
                arguments: "{\"path\": \"/tmp/out.txt\", \"text\": \"hi\"}",
            },
        ],
        usage,
        finish: FinishReason::ToolCalls,
    };
    let backend = GoldenBackend::new(vec![script]);
    let server = raised(backend).await;

    let (status, body) = server.post("/v1/chat/completions", tool_request(true)).await;
    assert_eq!(status, 200, "{body}");
    let Value::String(text) = body else {
        panic!("an SSE answer is not JSON: {body:?}");
    };
    let frames = frames_of(&text);
    let (id, created) = answer_id_and_created(&frames);
    assert_eq!(
        frames[1],
        delta_frame(
            &id,
            created,
            r#"{"tool_calls": [{"index": 0, "id": "call_read_1", "type": "function", "function": {"name": "read", "arguments": ""}}]}"#
        ),
        "the first call's first fragment: {text}"
    );
    assert_eq!(
        frames[2],
        delta_frame(
            &id,
            created,
            r#"{"tool_calls": [{"index": 0, "function": {"arguments": "{\"path\": \"/etc/hostname\"}"}}]}"#
        ),
        "the first call's argument piece: {text}"
    );
    assert_eq!(
        frames[3],
        delta_frame(
            &id,
            created,
            r#"{"tool_calls": [{"index": 1, "id": "call_write_2", "type": "function", "function": {"name": "write", "arguments": ""}}]}"#
        ),
        "the second call's first fragment: {text}"
    );
    assert_eq!(
        frames[4],
        delta_frame(
            &id,
            created,
            r#"{"tool_calls": [{"index": 1, "function": {"arguments": "{\"path\": \"/tmp/out.txt\", \"text\": \"hi\"}"}}]}"#
        ),
        "the second call's argument piece: {text}"
    );
    assert_eq!(
        frames[5],
        finish_frame(&id, created, "tool_calls", &usage),
        "the finish chunk names the tool calls: {text}"
    );
    assert_eq!(frames[6], "data: [DONE]", "the stream ends with [DONE]: {text}");

    // The collected array: index 0 first, index 1 after, whatever order the
    // fragments arrived in.
    let (status, body) = server.post("/v1/chat/completions", tool_request(false)).await;
    assert_eq!(status, 200, "{body}");
    let message = &body["choices"][0]["message"];
    assert_eq!(message["content"], Value::Null, "{body}");
    assert_eq!(
        message["tool_calls"],
        json!([
            {"id": "call_read_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"/etc/hostname\"}"}},
            {"id": "call_write_2", "type": "function", "function": {"name": "write", "arguments": "{\"path\": \"/tmp/out.txt\", \"text\": \"hi\"}"}}
        ]),
        "{body}"
    );
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls", "{body}");
}

/// The call the output ended inside: the fragments never form JSON and the
/// finish is `stop`, so the stream still carries the fragments it got, but the
/// collected message drops the call - no `tool_calls` key at all - as Python's
/// collect does (`serve/api/openai.py` 202-203: a finish other than
/// `tool_calls` keeps only the calls whose arguments parse). Catches the plant
/// "the ended-inside call is kept".
#[tokio::test]
async fn a_call_the_output_ended_inside_stays_streamed_but_leaves_the_collected() {
    let usage = Usage {
        prompt_tokens: 246,
        completion_tokens: 8,
        ..Usage::default()
    };
    let script = Script {
        reasoning: "",
        content: "",
        tools: &[
            ToolFragment {
                index: 0,
                id: Some("call_read_1"),
                name: Some("read"),
                arguments: "",
            },
            ToolFragment {
                index: 0,
                id: None,
                name: None,
                arguments: "{\"path\": \"/etc/host",
            },
        ],
        usage,
        finish: FinishReason::Stop,
    };
    let backend = GoldenBackend::new(vec![script]);
    let server = raised(backend).await;

    // The stream: what the engine got out is what the client sees.
    let (status, body) = server.post("/v1/chat/completions", tool_request(true)).await;
    assert_eq!(status, 200, "{body}");
    let Value::String(text) = body else {
        panic!("an SSE answer is not JSON: {body:?}");
    };
    let frames = frames_of(&text);
    let (id, created) = answer_id_and_created(&frames);
    assert_eq!(
        frames[1],
        delta_frame(
            &id,
            created,
            r#"{"tool_calls": [{"index": 0, "id": "call_read_1", "type": "function", "function": {"name": "read", "arguments": ""}}]}"#
        ),
        "the call's first fragment: {text}"
    );
    assert_eq!(
        frames[2],
        delta_frame(
            &id,
            created,
            r#"{"tool_calls": [{"index": 0, "function": {"arguments": "{\"path\": \"/etc/host"}}]}"#
        ),
        "the fragment the output ended inside: {text}"
    );
    assert_eq!(
        frames[3],
        finish_frame(&id, created, "stop", &usage),
        "the finish chunk says stop: {text}"
    );
    assert_eq!(frames[4], "data: [DONE]", "the stream ends with [DONE]: {text}");

    // The collected message: the call is gone, the answer carries no
    // `tool_calls` at all.
    let (status, body) = server.post("/v1/chat/completions", tool_request(false)).await;
    assert_eq!(status, 200, "{body}");
    let message = &body["choices"][0]["message"];
    assert_eq!(message["content"], Value::Null, "{body}");
    assert!(
        message.get("tool_calls").is_none(),
        "the call the output ended inside is dropped: {body}"
    );
    assert_eq!(body["choices"][0]["finish_reason"], "stop", "{body}");
}

/// The finish upgrade (`serve/api/openai.py` 149-150): the engine's `DONE`
/// says `stop`, but the reply holds one streamed call that has had its
/// completion - the duplicate whole-call fragment carrying its id, which
/// Python's `finished` set records (`serve/api/openai.py` 138-139) - so the
/// finish chunk and the collected body both answer `tool_calls`. Catches the
/// plant "remove the finish upgrade" (the finish chunk would say `stop`).
#[tokio::test]
async fn a_whole_call_upgrades_a_stop_finish_to_tool_calls() {
    let usage = Usage {
        prompt_tokens: 246,
        completion_tokens: 10,
        ..Usage::default()
    };
    let script = Script {
        reasoning: "",
        content: "",
        tools: &[
            ToolFragment {
                index: 0,
                id: Some("call_read_1"),
                name: Some("read"),
                arguments: "",
            },
            ToolFragment {
                index: 0,
                id: None,
                name: None,
                arguments: "{\"path\": \"/etc/hostname\"}",
            },
            // The call's completion: a whole-call fragment carrying its id -
            // swallowed, never merged, and it marks the streamed call finished.
            ToolFragment {
                index: 0,
                id: Some("call_read_1"),
                name: Some("read"),
                arguments: "{\"path\": \"/etc/hostname\"}",
            },
        ],
        usage,
        finish: FinishReason::Stop,
    };
    let backend = GoldenBackend::new(vec![script]);
    let server = raised(backend).await;

    // Streamed: the finish chunk says tool_calls though the engine said stop.
    let (status, body) = server.post("/v1/chat/completions", tool_request(true)).await;
    assert_eq!(status, 200, "{body}");
    let Value::String(text) = body else {
        panic!("an SSE answer is not JSON: {body:?}");
    };
    let frames = frames_of(&text);
    let (id, created) = answer_id_and_created(&frames);
    assert_eq!(
        frames[1],
        delta_frame(
            &id,
            created,
            r#"{"tool_calls": [{"index": 0, "id": "call_read_1", "type": "function", "function": {"name": "read", "arguments": ""}}]}"#
        ),
        "the call's first fragment: {text}"
    );
    assert_eq!(
        frames[2],
        delta_frame(
            &id,
            created,
            r#"{"tool_calls": [{"index": 0, "function": {"arguments": "{\"path\": \"/etc/hostname\"}"}}]}"#
        ),
        "the call's argument piece: {text}"
    );
    assert_eq!(
        frames[3],
        finish_frame(&id, created, "tool_calls", &usage),
        "the upgraded finish chunk answers tool_calls: {text}"
    );
    assert_eq!(frames[4], "data: [DONE]", "the stream ends with [DONE]: {text}");
    assert_eq!(frames.len(), 5, "no frame more than the five: {text}");

    // Collected: the call rides, with the effective finish.
    let (status, body) = server.post("/v1/chat/completions", tool_request(false)).await;
    assert_eq!(status, 200, "{body}");
    let message = &body["choices"][0]["message"];
    assert_eq!(message["content"], Value::Null, "{body}");
    assert_eq!(
        message["tool_calls"],
        json!([{"id": "call_read_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"/etc/hostname\"}"}}]),
        "{body}"
    );
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls", "{body}");
}

/// The retro review's finding (MEDIUM, retro of PR #160): a streamed call cut
/// off before its completion, whose merged arguments happen to parse as JSON
/// (the review's example: `{"x</tool_call>":""}`). Python answers `stop`: the
/// upgrade needs every streamed call finished (`serve/api/openai.py` 149:
/// `streamed.keys() <= finished`), and the completion fragment - the later
/// duplicate carrying the call's id - never came. The stream rides the
/// fragments it got, the finish chunk says `stop`, and the collected body
/// keeps the call because its arguments parse (`openai_collect` filters by
/// `_is_json` when the finish is not `tool_calls`, 201-202).
#[tokio::test]
async fn a_cut_off_streamed_call_whose_arguments_parse_stays_stop() {
    let usage = Usage {
        prompt_tokens: 246,
        completion_tokens: 10,
        ..Usage::default()
    };
    let script = Script {
        reasoning: "",
        content: "",
        tools: &[
            ToolFragment {
                index: 0,
                id: Some("call_read_1"),
                name: Some("read"),
                arguments: "",
            },
            ToolFragment {
                index: 0,
                id: None,
                name: None,
                arguments: "{\"x</tool_call>\":\"\"}",
            },
        ],
        usage,
        finish: FinishReason::Stop,
    };
    let backend = GoldenBackend::new(vec![script]);
    let server = raised(backend).await;

    // Streamed: the fragments ride, but the finish chunk says stop - the call
    // was cut off before its completion, though its arguments parse.
    let (status, body) = server.post("/v1/chat/completions", tool_request(true)).await;
    assert_eq!(status, 200, "{body}");
    let Value::String(text) = body else {
        panic!("an SSE answer is not JSON: {body:?}");
    };
    let frames = frames_of(&text);
    let (id, created) = answer_id_and_created(&frames);
    assert_eq!(
        frames[1],
        delta_frame(
            &id,
            created,
            r#"{"tool_calls": [{"index": 0, "id": "call_read_1", "type": "function", "function": {"name": "read", "arguments": ""}}]}"#
        ),
        "the call's first fragment: {text}"
    );
    assert_eq!(
        frames[2],
        delta_frame(
            &id,
            created,
            r#"{"tool_calls": [{"index": 0, "function": {"arguments": "{\"x</tool_call>\":\"\"}"}}]}"#
        ),
        "the argument piece the output ended inside: {text}"
    );
    assert_eq!(
        frames[3],
        finish_frame(&id, created, "stop", &usage),
        "a cut-off streamed call is not whole, though its arguments parse: {text}"
    );
    assert_eq!(frames[4], "data: [DONE]", "the stream ends with [DONE]: {text}");
    assert_eq!(frames.len(), 5, "no frame more than the five: {text}");

    // Collected: the finish says stop, and the call rides anyway - its
    // arguments parse, which is what `openai_collect` keeps on a finish that
    // is not `tool_calls`.
    let (status, body) = server.post("/v1/chat/completions", tool_request(false)).await;
    assert_eq!(status, 200, "{body}");
    let message = &body["choices"][0]["message"];
    assert_eq!(message["content"], Value::Null, "{body}");
    assert_eq!(
        message["tool_calls"],
        json!([{"id": "call_read_1", "type": "function", "function": {"name": "read", "arguments": "{\"x</tool_call>\":\"\"}"}}]),
        "{body}"
    );
    assert_eq!(body["choices"][0]["finish_reason"], "stop", "{body}");
}

/// A call whole in one fragment: `tool_call` of an id never streamed arrives
/// as one fragment carrying id, name and arguments (`serve/api/openai.py`
/// 140-144; the shaping sink's one-fragment shape,
/// `shaping/sink/deltas.rs` 88-96). It is whole without a completion, so the
/// engine's `stop` upgrades to `tool_calls` - streamed and collected alike.
#[tokio::test]
async fn a_whole_call_in_one_fragment_upgrades_a_stop_finish() {
    let usage = Usage {
        prompt_tokens: 246,
        completion_tokens: 10,
        ..Usage::default()
    };
    let script = Script {
        reasoning: "",
        content: "",
        tools: &[ToolFragment {
            index: 0,
            id: Some("call_read_1"),
            name: Some("read"),
            arguments: "{\"path\": \"/etc/hostname\"}",
        }],
        usage,
        finish: FinishReason::Stop,
    };
    let backend = GoldenBackend::new(vec![script]);
    let server = raised(backend).await;

    // Streamed: the whole call rides its one fragment, and the finish chunk
    // says tool_calls though the engine said stop.
    let (status, body) = server.post("/v1/chat/completions", tool_request(true)).await;
    assert_eq!(status, 200, "{body}");
    let Value::String(text) = body else {
        panic!("an SSE answer is not JSON: {body:?}");
    };
    let frames = frames_of(&text);
    let (id, created) = answer_id_and_created(&frames);
    assert_eq!(
        frames[1],
        delta_frame(
            &id,
            created,
            r#"{"tool_calls": [{"index": 0, "id": "call_read_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"/etc/hostname\"}"}}]}"#
        ),
        "the whole call rides its first fragment: {text}"
    );
    assert_eq!(
        frames[2],
        finish_frame(&id, created, "tool_calls", &usage),
        "the whole call upgrades the finish: {text}"
    );
    assert_eq!(frames[3], "data: [DONE]", "the stream ends with [DONE]: {text}");
    assert_eq!(frames.len(), 4, "no frame more than the four: {text}");

    // Collected: the call rides with the effective finish.
    let (status, body) = server.post("/v1/chat/completions", tool_request(false)).await;
    assert_eq!(status, 200, "{body}");
    let message = &body["choices"][0]["message"];
    assert_eq!(message["content"], Value::Null, "{body}");
    assert_eq!(
        message["tool_calls"],
        json!([{"id": "call_read_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"/etc/hostname\"}"}}]),
        "{body}"
    );
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls", "{body}");
}

/// The swallow arm (`serve/api/openai.py` 138-139): a whole-call fragment
/// carrying the id of a call that already streamed is that call's duplicate
/// completion - no second header frame, no doubled arguments, and the collected
/// call is the fragment merge alone. Catches the plant "remove the swallow" (a
/// second header frame would ride and the arguments would double).
#[tokio::test]
async fn a_duplicate_whole_call_is_swallowed_not_merged_twice() {
    let usage = Usage {
        prompt_tokens: 246,
        completion_tokens: 10,
        ..Usage::default()
    };
    let script = Script {
        reasoning: "",
        content: "",
        tools: &[
            // The call streams: its header, then its arguments.
            ToolFragment {
                index: 0,
                id: Some("call_read_1"),
                name: Some("read"),
                arguments: "",
            },
            ToolFragment {
                index: 0,
                id: None,
                name: None,
                arguments: "{\"path\": \"/etc/hostname\"}",
            },
            // The engine's whole-call completion for the same id: swallowed.
            ToolFragment {
                index: 0,
                id: Some("call_read_1"),
                name: Some("read"),
                arguments: "{\"path\": \"/etc/hostname\"}",
            },
        ],
        usage,
        finish: FinishReason::Stop,
    };
    let backend = GoldenBackend::new(vec![script]);
    let server = raised(backend).await;

    // Streamed: only the fragments' frames ride; the duplicate writes nothing.
    let (status, body) = server.post("/v1/chat/completions", tool_request(true)).await;
    assert_eq!(status, 200, "{body}");
    let Value::String(text) = body else {
        panic!("an SSE answer is not JSON: {body:?}");
    };
    let frames = frames_of(&text);
    let (id, created) = answer_id_and_created(&frames);
    assert_eq!(
        frames[1],
        delta_frame(
            &id,
            created,
            r#"{"tool_calls": [{"index": 0, "id": "call_read_1", "type": "function", "function": {"name": "read", "arguments": ""}}]}"#
        ),
        "the call's first fragment: {text}"
    );
    assert_eq!(
        frames[2],
        delta_frame(
            &id,
            created,
            r#"{"tool_calls": [{"index": 0, "function": {"arguments": "{\"path\": \"/etc/hostname\"}"}}]}"#
        ),
        "the call's argument piece: {text}"
    );
    assert_eq!(
        frames[3],
        finish_frame(&id, created, "tool_calls", &usage),
        "the duplicate wrote no header frame - the finish chunk follows the fragments: {text}"
    );
    assert_eq!(frames[4], "data: [DONE]", "the stream ends with [DONE]: {text}");
    assert_eq!(frames.len(), 5, "the duplicate wrote no frame: {text}");

    // Collected: the call is the fragment merge - arguments and name not
    // doubled by the swallowed duplicate.
    let (status, body) = server.post("/v1/chat/completions", tool_request(false)).await;
    assert_eq!(status, 200, "{body}");
    let message = &body["choices"][0]["message"];
    assert_eq!(message["content"], Value::Null, "{body}");
    assert_eq!(
        message["tool_calls"],
        json!([{"id": "call_read_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"/etc/hostname\"}"}}]),
        "the swallowed duplicate did not merge: {body}"
    );
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls", "{body}");
}
