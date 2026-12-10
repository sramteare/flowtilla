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
    channel, Delta, FinishReason, GenRequest, GenStream, Lease as EngineLease, Timings, Usage,
};
use flowtilla_engine::outcome::EngineResult;
use flowtilla_router::api::ReplicaBackend;
use flowtilla_server::testing::TestServer;
use serde_json::{json, Value};

/// The model every golden names: the mock's alias, the one a single-model
/// server serves.
const MODEL: &str = "basalt";

// The scripted engine.

/// One scripted answer: the thinking and the content the engine decoded, and
/// what its `DONE` line cost. The backend replays `reasoning` then `content` a
/// character at a time - the granularity the streamed goldens carry - and ends
/// on `finish` with `usage`.
#[derive(Clone)]
struct Script {
    reasoning: &'static str,
    content: &'static str,
    usage: Usage,
    finish: FinishReason,
}

/// The mock's default script (`serve/engine/mock.py`): a thinking block and an
/// answer, split at the `</think>` the engine's parser reads.
const DEFAULT_SCRIPT: Script = Script {
    reasoning: "Thinking about it.",
    content: "Hello from the mock engine.",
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
