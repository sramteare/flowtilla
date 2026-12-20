//! Task LC2 run (c2): `POST /v1/completions`, OpenAI's raw text completion,
//! answered against the Python conformance goldens 030 and 031 and against the
//! `echo` / `suffix` / `max_tokens` / 400 / shown-model rules of
//! `basalt-live-main @ 0db0a4faa, serve/handler.py` 1381-1481 (`_completions`)
//! and 795-812 (the `raw_model_optional` model resolution).
//!
//! A [`Scripted`] engine stands where the mock would be: it keeps the
//! [`GenRequest`] the route's translation handed it - which is what most of
//! these tests read back - and replays its script's text a character at a time,
//! the granularity golden 031's frames carry. The route, its translation
//! (`flowtilla_api::openai::request::completions_request`) and its
//! `text_completion` writers are what is measured.
//!
//! Requests run in-process through axum's tower `oneshot`, as the other
//! `OpenAI` surface tests do.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::future::Future;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use axum::body::to_bytes;
use flowtilla_engine::backend::{
    Backend, Exit, Generation as EngineGeneration, LaunchSpec, ParkCheck, ParkOutcome, Ready, SpawnReport,
};
use flowtilla_engine::capabilities::Capabilities;
use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::generate::{
    channel, Delta, FinishReason, GenRequest, GenStream, Lease as EngineLease, Prompt, Timings, Usage,
};
use flowtilla_engine::outcome::EngineResult;
use flowtilla_router::api::ReplicaBackend;
use flowtilla_server::testing::TestServer;
use serde_json::{json, Value};

/// The model golden 030 and 031 name, and the alias a single-model server
/// answers a nameless request with.
const MODEL: &str = "basalt";

// The scripted engine.

/// One scripted raw answer: the text the engine decoded - whole, the request
/// having asked for `raw`, so nothing was split from it - and what its `DONE`
/// line cost.
#[derive(Clone)]
struct Script {
    content: &'static str,
    usage: Usage,
    finish: FinishReason,
}

/// The counts golden 030 and 031's `DONE` line carried: the four tokens of the
/// prompt "Once" and the fifty-five of the reply.
const GOLDEN_USAGE: Usage = Usage {
    prompt_tokens: 4,
    completion_tokens: 55,
    cached_tokens: 0,
    reasoning_tokens: 0,
};

/// The reply both completions goldens recorded: the thinking and its close tag
/// ride inside the one text - golden 030's `text` holds `</think>` where the
/// chat goldens split it into `reasoning_content`. Its 55 characters are golden
/// 031's 55 frames.
const GOLDEN_TEXT: &str = "Thinking about it.</think>\n\nHello from the mock engine.";

/// Golden 030 and 031's script.
const GOLDEN_SCRIPT: Script = Script {
    content: GOLDEN_TEXT,
    usage: GOLDEN_USAGE,
    finish: FinishReason::Stop,
};

/// A one-character answer with the golden's counts, for the tests that pin the
/// shape of the reply rather than its text.
const SHORT_SCRIPT: Script = Script {
    content: "b",
    usage: GOLDEN_USAGE,
    finish: FinishReason::Stop,
};

/// The engine of these tests: every generation gets its script, one character
/// per step, and the first [`GenRequest`] it was given is kept so the test can
/// read the route's translation back. `OnceLock` rather than a lock: one
/// request per test, and the workspace ban on shared locks holds.
///
/// The lifecycle rides the fake engine behind it; only `generate` is its own,
/// the last script repeating when more requests come than there are scripts.
struct Scripted {
    inner: Arc<FakeBackend>,
    scripts: Vec<Script>,
    seen: OnceLock<GenRequest>,
    turn: AtomicUsize,
}

impl Scripted {
    fn new(model: &str, scripts: Vec<Script>) -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(FakeBackend::builder(model).build()),
            scripts,
            seen: OnceLock::new(),
            turn: AtomicUsize::new(0),
        })
    }

    /// The translation the engine took, or `None` while it was asked for nothing.
    fn seen(&self) -> Option<GenRequest> {
        self.seen.get().cloned()
    }
}

impl Backend for Scripted {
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
        let _ = self.seen.set(request);
        let picked = self.turn.fetch_add(1, Ordering::Relaxed);
        let script = self
            .scripts
            .get(picked.min(self.scripts.len() - 1))
            .expect("a script")
            .clone();
        async move {
            let (stream, producer) = channel();
            tokio::spawn(async move {
                // One character per step: golden 031 carries one frame per
                // decoded character.
                for ch in script.content.chars() {
                    let delta = Delta {
                        content: ch.to_string(),
                        ..Delta::default()
                    };
                    if producer.delta(&delta).is_err() {
                        break;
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

// The answers read.

/// The frames of an SSE body as their `data:` payloads: JSON where the payload
/// parses as JSON - every frame of these answers does, `[DONE]` included being
/// the one that does not - and its text otherwise. These answers name no
/// `event:`, so the payload is the whole frame; a keep-alive comment carries no
/// `data:` field at all and is not a frame.
fn sse_frames(body: &str) -> Vec<Value> {
    body.split("\n\n")
        .filter_map(|block| block.strip_prefix("data: "))
        .map(|data| serde_json::from_str(data).unwrap_or_else(|_| Value::String(data.to_string())))
        .collect()
}

/// Whether `text` is an answer id of the raw family: `cmpl-` and 24 lower-case
/// hex digits (`serve/handler.py` 1409 `"cmpl-" + uuid.uuid4().hex[:24]`).
fn is_cmpl_id(text: &str) -> bool {
    text.strip_prefix("cmpl-")
        .is_some_and(|hex| hex.len() == 24 && hex.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()))
}

/// `conformance/normalize.json` over these bodies, masked the typed way
/// `flowtilla-conformance`'s `normalize.rs` masks (LC4 @ 0497b03: the marker names
/// the JSON type it blanked, `<masked:{kind}>`): `created` is the second the answer
/// was made, so a JSON number blanking to `<masked:number>`, and an answer id is
/// the turn's number, so it becomes `<id:1>` - its shape asserted on the way, which
/// is what pins the `cmpl-` prefix.
fn normalize(value: &mut Value) {
    match value {
        Value::Object(map) => {
            for (key, held) in map {
                if key == "created" {
                    assert!(held.is_number(), "created {held} is not a JSON number");
                    *held = json!("<masked:number>");
                } else if key == "id" {
                    let id = held.as_str().unwrap_or_default();
                    assert!(is_cmpl_id(id), "{id} is not `cmpl-` and 24 hex digits");
                    *held = json!("<id:1>");
                } else {
                    normalize(held);
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                normalize(item);
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => {}
    }
}

/// The one id a streamed answer carries: every frame names the same answer,
/// `self.live.id` having been drawn once per request
/// (`serve/handler.py` 1410), and the id is the raw family's.
fn only_id(frames: &[Value]) -> &str {
    let ids: Vec<&str> = frames
        .iter()
        .filter_map(|frame| frame.get("id").and_then(Value::as_str))
        .collect();
    assert!(
        !ids.is_empty(),
        "every frame names the answer it belongs to: {frames:?}"
    );
    assert!(
        ids.windows(2).all(|pair| pair[0] == pair[1]),
        "one id across the whole stream: {ids:?}"
    );
    assert!(is_cmpl_id(ids[0]), "{} is not `cmpl-` and 24 hex digits", ids[0]);
    ids[0]
}

// The rig.

fn load_json(rel: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../conformance")
        .join(rel);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("bad json in {}: {e}", path.display()))
}

/// A server with these engines up, one per model.
async fn raised(models: &[&str], engines: Vec<Arc<Scripted>>) -> TestServer {
    let backends: Vec<Arc<dyn ReplicaBackend>> = engines
        .into_iter()
        .map(|engine| engine as Arc<dyn ReplicaBackend>)
        .collect();
    let server = TestServer::start(models, backends).await.expect("server");
    server.raise().await.expect("the engines start");
    server
}

/// The single-model server the two goldens ran against.
async fn one_model(engine: &Arc<Scripted>) -> TestServer {
    raised(&[MODEL], vec![Arc::clone(engine)]).await
}

/// One streamed `POST /v1/completions`, read whole into its frames.
async fn streamed(server: &TestServer, body: Value) -> Vec<Value> {
    let request = server.build_post("/v1/completions", body.to_string().into_bytes(), &[]);
    let response = server.response(request).await;
    assert_eq!(response.status(), 200, "a stream answers 200");
    let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
    sse_frames(&String::from_utf8_lossy(&bytes))
}

// The goldens.

/// Golden 030: a raw prompt answered as one `text_completion` whose `text` is
/// the whole reply - the thinking, its close tag and the answer together - with
/// the three counts and a `null` `stop_reason`, and no
/// `prompt_tokens_details` in the usage (`serve/handler.py` 1450-1455). The
/// engine is asked for a raw text, the prompt alone.
#[tokio::test]
async fn golden_030_completions_is_one_text_completion() {
    let engine = Scripted::new(MODEL, vec![GOLDEN_SCRIPT]);
    let server = one_model(&engine).await;
    let body = load_json("scenarios/030-completions.json")["steps"][0]["body"].clone();
    let (status, answer) = server.post("/v1/completions", body).await;
    assert_eq!(status, 200, "{answer}");
    let mut got = answer.clone();
    normalize(&mut got);
    let want = load_json("golden/python/030-completions.json")["steps"][0]["body"].clone();
    assert_eq!(got, want, "the collected answer of {}", answer["id"]);
    let seen = engine.seen().expect("the engine was asked");
    assert!(seen.reasoning.raw, "a raw completion asks for no thinking split");
    assert_eq!(
        seen.input,
        Prompt::Text("Once".to_string()),
        "the prompt alone is the engine's text"
    );
}

/// Golden 031: the same answer streamed - one `text_completion.chunk` per
/// decoded character, the finish word and the counts on the frame that ends it,
/// then `[DONE]` (`serve/handler.py` 1455-1474).
#[tokio::test]
async fn golden_031_completions_stream_is_one_frame_per_character() {
    let engine = Scripted::new(MODEL, vec![GOLDEN_SCRIPT]);
    let server = one_model(&engine).await;
    let body = load_json("scenarios/031-completions-stream.json")["steps"][0]["body"].clone();
    let frames = streamed(&server, body).await;
    let id = only_id(&frames).to_string();
    let mut got = Value::Array(frames);
    normalize(&mut got);
    let want: Vec<Value> = load_json("golden/python/031-completions-stream.json")["steps"][0]["body"]
        .as_array()
        .expect("the golden's frames")
        .iter()
        .map(|frame| frame["data"].clone())
        .collect();
    assert_eq!(got, Value::Array(want), "the streamed answer of {id}");
    let got_frames = got.as_array().expect("an array of frames");
    assert_eq!(
        got_frames.len(),
        57,
        "55 characters, the finish frame and `[DONE]` of {id}"
    );
    assert_eq!(
        got_frames.last(),
        Some(&json!("[DONE]")),
        "the stream of {id} ends with `[DONE]`"
    );
}

// The echo, the suffix and the rest of what the route reads for its writer.

/// `echo` with a `suffix`, collected: the reply holds the prompt, the text and
/// the suffix (`serve/handler.py` 1450), while the engine reads the prompt and
/// the suffix joined - the one infill text Python tokenizes at 1424.
#[tokio::test]
async fn echo_wraps_the_prompt_and_the_suffix_around_a_collected_reply() {
    let engine = Scripted::new(MODEL, vec![SHORT_SCRIPT]);
    let server = one_model(&engine).await;
    let body = json!({"model": MODEL, "prompt": "A", "suffix": "Z", "echo": true});
    let (status, answer) = server.post("/v1/completions", body).await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["object"], "text_completion", "a collected raw answer: {answer}");
    assert_eq!(answer["choices"][0]["text"], "AbZ", "the echo wraps the reply");
    assert_eq!(answer["choices"][0]["finish_reason"], "stop", "{answer}");
    assert!(
        answer["choices"][0].get("stop_reason").is_some(),
        "the choice carries a `stop_reason`: {answer}"
    );
    assert!(
        answer["choices"][0]["stop_reason"].is_null(),
        "no stop sequence is reported yet: {answer}"
    );
    assert_eq!(answer["usage"]["prompt_tokens"], 4, "{answer}");
    assert_eq!(answer["usage"]["completion_tokens"], 55, "{answer}");
    assert_eq!(answer["usage"]["total_tokens"], 59, "{answer}");
    assert!(
        answer["usage"].get("prompt_tokens_details").is_none(),
        "a raw usage holds the three counts and nothing else: {answer}"
    );
    let seen = engine.seen().expect("the engine was asked");
    assert_eq!(
        seen.input,
        Prompt::Text("AZ".to_string()),
        "the engine reads the prompt and the infill suffix as one text"
    );
}

/// `echo` with a `suffix`, streamed: the prompt leads the first frame and the
/// suffix closes the last (`serve/handler.py` 1463-1473) - the head is spent by
/// the first frame that carries it and never repeated, and a piece frame
/// carries neither `stop_reason` nor `usage`.
#[tokio::test]
async fn echo_leads_the_stream_with_the_prompt_and_closes_it_with_the_suffix() {
    let engine = Scripted::new(
        MODEL,
        vec![Script {
            content: "bc",
            ..GOLDEN_SCRIPT
        }],
    );
    let server = one_model(&engine).await;
    let body = json!({"model": MODEL, "prompt": "A", "suffix": "Z", "echo": true, "stream": true});
    let frames = streamed(&server, body).await;
    assert_eq!(frames.len(), 4, "two pieces, the last frame and `[DONE]`: {frames:?}");
    assert_eq!(
        frames[0]["choices"][0]["text"], "Ab",
        "the prompt leads the first frame"
    );
    assert_eq!(frames[1]["choices"][0]["text"], "c", "and leads no other frame");
    assert_eq!(frames[2]["choices"][0]["text"], "Z", "the suffix closes the stream");
    assert_eq!(frames[2]["choices"][0]["finish_reason"], "stop", "{}", frames[2]);
    assert!(frames[2]["choices"][0]["stop_reason"].is_null(), "{}", frames[2]);
    assert_eq!(frames[2]["usage"]["prompt_tokens"], 4, "{}", frames[2]);
    assert_eq!(frames[2]["usage"]["completion_tokens"], 55, "{}", frames[2]);
    assert_eq!(frames[2]["usage"]["total_tokens"], 59, "{}", frames[2]);
    assert!(
        frames[0]["choices"][0].get("stop_reason").is_none() && frames[0].get("usage").is_none(),
        "a piece frame carries neither `stop_reason` nor `usage`: {}",
        frames[0]
    );
    assert_eq!(frames[3], json!("[DONE]"), "the stream ends with `[DONE]`");
}

/// The completions route reads `max_tokens` first and `max_completion_tokens`
/// second (`serve/handler.py` 1402 `_checked_max_tokens(req, "max_tokens",
/// "max_completion_tokens")`) - the order the chat route has the other way
/// round, so only the route knows which key the request meant.
#[tokio::test]
async fn max_tokens_names_the_cap_before_max_completion_tokens() {
    let engine = Scripted::new(MODEL, vec![SHORT_SCRIPT]);
    let server = one_model(&engine).await;
    let body = json!({"model": MODEL, "prompt": "Once", "max_tokens": 5, "max_completion_tokens": 9});
    let (status, answer) = server.post("/v1/completions", body).await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(
        engine.seen().expect("the engine was asked").max_new,
        5,
        "`max_tokens` names the cap: {answer}"
    );
}

/// The 400s `_completions` raises before anything joins or streams
/// (`serve/handler.py` 1388-1400), each in the raiser's own words, carried by
/// the `invalid_request_error` of 863-867.
#[tokio::test]
async fn a_bad_prompt_or_suffix_is_the_raisers_own_400() {
    let server = one_model(&Scripted::new(MODEL, vec![SHORT_SCRIPT])).await;
    for (field, value, message) in [
        (
            "prompt",
            json!([1]),
            "prompt: a string or a list of strings (one completion; a list of one is taken)",
        ),
        (
            "prompt",
            json!(["a", "b"]),
            "prompt: a list names exactly one prompt (n is not supported)",
        ),
        ("prompt", json!(7), "prompt: a string or a list of strings"),
        ("suffix", json!(3), "suffix: a string"),
    ] {
        let mut body = json!({"model": MODEL, "prompt": "Once"});
        body[field] = value;
        let (status, answer) = server.post("/v1/completions", body).await;
        assert_eq!(status, 400, "{field}: {answer}");
        assert_eq!(answer["error"]["message"], message, "{field}: {answer}");
        assert_eq!(answer["error"]["type"], "invalid_request_error", "{field}: {answer}");
    }
}

/// `/v1/completions` is a `raw_model_optional` route (`serve/handler.py`
/// 798-801): a request naming no model is served by `router.shown()` - here on
/// a two-model server, where the chat route answers "model is required" - and
/// the answer names the model that served it (`serve/handler.py` 805, 1457
/// `self.svc.model`).
#[tokio::test]
async fn a_raw_completion_that_names_no_model_goes_to_the_shown_one() {
    let shown = Scripted::new("A", vec![SHORT_SCRIPT]);
    let other = Scripted::new("B", vec![SHORT_SCRIPT]);
    let server = raised(&["A", "B"], vec![Arc::clone(&shown), Arc::clone(&other)]).await;
    let (status, answer) = server.post("/v1/completions", json!({"prompt": "Once"})).await;
    assert_eq!(status, 200, "{answer}");
    assert_eq!(answer["model"], "A", "the shown model answers, and the answer says so");
    assert!(shown.seen().is_some(), "the shown model's engine took the request");
    assert!(other.seen().is_none(), "the other model was never asked");
}
