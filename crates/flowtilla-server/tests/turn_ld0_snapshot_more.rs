//! LD0's snapshot gaps: the paths `tests/turn_ld0_snapshot.rs` does not reach.
//!
//! Three of them, each a case the per-answer writer had to keep byte-identical
//! and the first file could not or did not cover:
//!
//! - **A refusal that lands after the stream's headers.** The queue's beat
//!   commits the headers, and the grant is refused afterwards, so there is no
//!   status code left and the refusal rides the writer. The Rust LD0 replaced
//!   wrote `data: {body}` then `data: [DONE]` and nothing before them; the new
//!   one goes through `AnswerWriter::failed`, and the bytes must be the same.
//!   `tests/mutants_m4.rs`'s grant-time-out row arms its beat far above its
//!   bound precisely so the refusal stays a real status, so no existing test
//!   reaches this.
//! - **The engine error kinds a generation can meet.** Every `EngineError` arm
//!   but `Unsupported` (`Backend::generate` never raises it, and the backends
//!   raise it for sleep, wake, slots, metrics and park only), each on a
//!   collected answer and as a mid-stream failure, so the status, the `type`
//!   and the message are pinned for all of them and not only for the two the
//!   first file scripts. `include_usage` together with a mid-stream error is
//!   here too: a stream that dies never reaches the chunk that would carry the
//!   usage.
//! - **The answer id's family.** `tests/turn_ld0_snapshot.rs` masks an id as
//!   `"<masked:string>"` whatever its prefix, so a `cmpl-` id on a chat answer
//!   would have passed as a right one's. The mask here takes the route's own
//!   prefix - `chatcmpl-` on `/v1/chat/completions`, `cmpl-` on
//!   `/v1/completions` (`serve/handler.py:1409`) - and fails on any other.
//!
//! Built the same way as `tests/turn_ld0_snapshot.rs`, rig and mask included and
//! copied rather than edited: a [`Scripted`] engine over `FakeBackend` replays
//! the case's script, and `TestServer` runs the real router and the real app
//! with axum's tower `oneshot` (reqwest is banned here). The same two fields of
//! an answer are masked the same way (`id` as `"<masked:string>"`, `created` as
//! `"created": <masked:number>`) and every other byte is compared raw.
//!
//! # Which literals come from where
//!
//! Every literal in [`ANSWERS`] is pasted from a run of this file. The two
//! snapshot files LD0 must not change are byte-unchanged, so their cases are
//! not re-run here; the strict mask covers the new cases, and
//! [`the_answer_id_carries_the_route_s_own_family`] checks the raw prefix on
//! both routes directly.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::future::Future;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::body::to_bytes;
use axum::http::header::{CONTENT_TYPE, RETRY_AFTER};
use axum::http::{HeaderMap, HeaderName};
use flowtilla_engine::backend::{
    Backend, Exit, Generation as EngineGeneration, LaunchSpec, ParkCheck, ParkOutcome, Ready, SpawnReport,
};
use flowtilla_engine::capabilities::Capabilities;
use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::generate::{
    channel, Delta, FinishReason, GenRequest, GenStream, Lease as EngineLease, Producer, Timings, Usage,
};
use flowtilla_engine::outcome::{EngineError, EngineResult, ShortCard};
use flowtilla_router::api::ReplicaBackend;
use flowtilla_server::testing::TestServer;
use serde_json::{json, Value};

/// The model every case names: the one a single-model server serves.
const MODEL: &str = "basalt";

/// The chat route and the raw one, in the order the cases drive them.
const CHAT: &str = "/v1/chat/completions";
const COMPLETIONS: &str = "/v1/completions";

/// What every scripted `Done` costs. The fake engine measures no timings, so
/// the zeros stand for what an engine has not measured and the answer omits
/// them (`serve/api/openai.py` 216-217).
const USAGE: Usage = Usage {
    prompt_tokens: 7,
    completion_tokens: 3,
    cached_tokens: 0,
    reasoning_tokens: 0,
};

/// The queue's beat of the case whose refusal lands after the headers, and how
/// long the engine takes to refuse.
///
/// The beat writes one comment and commits the headers, and the engine refuses
/// [`LATE_REFUSAL`] after the request: between the first beat and the second,
/// with [`LATE_REFUSAL`] a third of a second clear of it and the second beat a
/// second clear of the refusal. So the stream carries exactly one
/// `: keep-alive` and then the refusal, and neither order nor count is a race on
/// a loaded box - which is why the beat is a second and not the 50 ms that would
/// have made the comment's *count* `floor(after / beat)`.
const SHORT_BEAT: Duration = Duration::from_secs(1);
const LATE_REFUSAL: Duration = Duration::from_millis(1400);

// The scripted engine.

/// One case's engine: what it decodes and how it ends, or the error the engine
/// call itself refuses with.
#[derive(Clone)]
enum Script {
    /// One character at a time, then the engine's `Done`.
    Text {
        /// The answer.
        content: &'static str,
    },
    /// The engine call itself refuses `after` the grant, with the engine's own
    /// error: what a collected answer meets, and - past a short queue's beat -
    /// what a stream meets after its headers went out.
    Refuse {
        /// How long the engine takes to refuse.
        after: Duration,
        /// What it refuses with.
        error: EngineError,
    },
    /// One step, then the engine fails the request with its own error mid-stream.
    Fail {
        /// What the engine fails with.
        error: EngineError,
    },
}

/// The engine of these tests: every generation gets its script, and the last
/// script repeats when more requests come than there are scripts. The lifecycle
/// rides the fake engine behind it; only `generate` is its own.
struct Scripted {
    inner: Arc<FakeBackend>,
    scripts: Vec<Script>,
    turn: AtomicUsize,
}

impl Scripted {
    fn new(scripts: Vec<Script>) -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(FakeBackend::builder(MODEL).build()),
            scripts,
            turn: AtomicUsize::new(0),
        })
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
        _request: GenRequest,
    ) -> impl Future<Output = EngineResult<GenStream>> + Send {
        let picked = self.turn.fetch_add(1, Ordering::Relaxed);
        let script = self.scripts[picked.min(self.scripts.len() - 1)].clone();
        async move {
            match script {
                Script::Refuse { after, error } => {
                    tokio::time::sleep(after).await;
                    Err(error)
                }
                other @ (Script::Text { .. } | Script::Fail { .. }) => {
                    let (stream, producer) = channel();
                    tokio::spawn(async move {
                        replay(&other, &producer);
                        producer.end();
                    });
                    Ok(stream)
                }
            }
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

/// One script's events into the engine's half of the channel.
fn replay(script: &Script, producer: &Producer) {
    match script {
        Script::Text { content } => {
            for ch in content.chars() {
                if !step(producer, &ch.to_string()) {
                    return;
                }
            }
            producer.done(FinishReason::Stop, USAGE, Timings::default());
        }
        Script::Fail { error } => {
            if !step(producer, "o") {
                return;
            }
            producer.error(error.clone());
        }
        Script::Refuse { .. } => {}
    }
}

/// One decoded step, `false` when the consumer is gone and the reply stops.
fn step(producer: &Producer, content: &str) -> bool {
    producer
        .delta(&Delta {
            content: content.to_string(),
            ..Delta::default()
        })
        .is_ok()
}

// The mask: the two fields a second run cannot repeat, and the route's own id
// family.

/// The answer-id prefix a route answers with: `chatcmpl-` on the chat route and
/// `cmpl-` on the raw one (`serve/handler.py:1409`, the raw family's prefix on
/// the same 24 hex digits).
fn prefix_of(route: &str) -> &'static str {
    match route {
        CHAT => "chatcmpl-",
        COMPLETIONS => "cmpl-",
        other => panic!("no answer id for the route {other}"),
    }
}

/// The earliest answer id in `rest` and the family it carries: a quoted
/// `chatcmpl-` or `cmpl-`, 24 lower-case hex digits and the closing quote.
/// `"cmpl-` never matches inside `"chatcmpl-` - the character before its `cmpl-`
/// is a `t`, not a quote - so the two searches cannot overlap.
fn id_at(rest: &str) -> Option<(usize, &'static str)> {
    let chat = rest.find("\"chatcmpl-");
    let cmpl = rest.find("\"cmpl-");
    let (open, found) = match (chat, cmpl) {
        (Some(a), Some(b)) if a <= b => (a, "chatcmpl-"),
        (Some(_) | None, Some(b)) => (b, "cmpl-"),
        (Some(a), None) => (a, "chatcmpl-"),
        (None, None) => return None,
    };
    Some((open, found))
}

/// Every answer id in `raw` as `"<masked:string>"`, and a failure for any id
/// that does not carry `prefix`: a wrong family's answer is not a right one's,
/// and masking either as the other would let one pass for it.
fn mask_ids(raw: &str, prefix: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some((open, found)) = id_at(rest) {
        assert_eq!(
            found, prefix,
            "an id of the {found} family on an answer whose route answers {prefix}"
        );
        out.push_str(&rest[..open]);
        out.push_str("\"<masked:string>\"");
        let tail = &rest[open + 1..];
        let close = tail.find('"').expect("the id value is quoted");
        rest = &tail[close + 1..];
    }
    out.push_str(rest);
    out
}

/// Every `"created": <number>` in `raw` as `"created": <masked:number>`.
fn mask_created(raw: &str) -> String {
    const KEY: &str = "\"created\": ";
    let bytes = raw.as_bytes();
    let mut out = String::with_capacity(raw.len());
    let mut i = 0;
    while i < bytes.len() {
        if raw[i..].starts_with(KEY) {
            let mut j = i + KEY.len();
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + KEY.len() {
                out.push_str("<masked:number>");
                i = j;
                continue;
            }
        }
        let ch = raw[i..].chars().next().expect("a char of the answer");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// The two fields that change between runs, masked; every other byte raw.
fn mask(raw: &str, route: &str) -> String {
    mask_created(&mask_ids(raw, prefix_of(route)))
}

// The rig.

/// One answer as it went on the wire: the status, the two headers that matter
/// and the whole body, masked.
struct Snapshot {
    status: u16,
    content_type: String,
    retry_after: Option<String>,
    body: String,
}

/// Drive one request and record what came back.
async fn drive(server: &TestServer, path: &str, body: Value) -> Snapshot {
    let request = server.build_post(path, body.to_string().into_bytes(), &[]);
    let response = server.response(request).await;
    let status = response.status().as_u16();
    let headers = response.headers().clone();
    let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
    Snapshot {
        status,
        content_type: header_of(&headers, &CONTENT_TYPE),
        retry_after: headers
            .get(RETRY_AFTER)
            .and_then(|value| value.to_str().ok())
            .map(String::from),
        body: mask(&String::from_utf8_lossy(&bytes), path),
    }
}

fn header_of(headers: &HeaderMap, name: &HeaderName) -> String {
    headers
        .get(name)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("<none>")
        .to_string()
}

/// One case of the table.
struct Case {
    /// What the dump calls it and what the test names itself by.
    label: &'static str,
    /// The chat route's request body.
    chat: Value,
    /// The completions route's request body.
    completions: Value,
    /// What the engine does.
    script: Script,
    /// The queue's beat the server runs under; `None` is the server's own.
    beat: Option<Duration>,
    /// The bound of every await of a router answer; `None` is the server's own.
    wait: Option<Duration>,
    /// Whether the case is driven collected.
    collected: bool,
    /// Whether the case is driven streamed.
    streamed: bool,
}

/// A server whose one model is served by the case's script, under the two
/// bounds the case asks for.
async fn raised(case: &Case) -> TestServer {
    let engine = Scripted::new(vec![case.script.clone()]);
    let backends = vec![Arc::clone(&engine) as Arc<dyn ReplicaBackend>];
    let beat = case.beat;
    let wait = case.wait;
    let server = TestServer::start_with(&[MODEL], backends, move |cfg| {
        if let Some(beat) = beat {
            cfg.queue_beat = beat;
        }
        if let Some(wait) = wait {
            cfg.control_wait = wait;
        }
    })
    .await
    .expect("server");
    server.raise().await.expect("the engines start");
    server
}

/// The request of one case on one route, streamed or collected.
fn request(base: &Value, stream: bool) -> Value {
    let mut body = base.clone();
    if stream {
        body["stream"] = json!(true);
    }
    body
}

/// Every `EngineError` arm a generation can meet, with the status and the body
/// `flowtilla-api`'s one mapping answers it with. `Unsupported` is not here: the
/// control routes answer it `501 {"status": "unsupported"}`, which is not an
/// error object, and `Backend::generate` never raises it.
fn engine_errors() -> Vec<(&'static str, EngineError)> {
    vec![
        (
            "failed-4xx",
            EngineError::Failed {
                status: Some(400),
                kind: "invalid_request_error".to_string(),
                message: "the engine refused the request".to_string(),
            },
        ),
        (
            "failed-5xx",
            EngineError::Failed {
                status: Some(500),
                kind: "upstream_error".to_string(),
                message: "the engine failed the request".to_string(),
            },
        ),
        (
            "failed-no-status",
            EngineError::Failed {
                status: None,
                kind: "server_error".to_string(),
                message: "the stream ended mid-answer".to_string(),
            },
        ),
        (
            "start",
            EngineError::Start("the engine never reached READY".to_string()),
        ),
        (
            "died",
            EngineError::Died {
                note: "the engine died".to_string(),
            },
        ),
        ("stuck", EngineError::Stuck { pid: 4242 }),
        (
            "wake-blocked",
            EngineError::WakeBlocked {
                short: vec![ShortCard {
                    card: 1,
                    need_mib: 8000,
                    free_mib: 1000,
                    holders: vec!["another model".to_string()],
                }],
            },
        ),
        ("busy", EngineError::Busy),
        ("asleep", EngineError::Asleep),
        (
            "timed-out",
            EngineError::TimedOut {
                op: "start",
                after_s: 30,
            },
        ),
    ]
}

/// The cases: a refusal that lands after the headers on both routes, every
/// engine error a generation can meet on a collected answer and as a
/// mid-stream failure, and `include_usage` together with a mid-stream error.
fn cases() -> Vec<Case> {
    let mut all = Vec::new();
    // A refusal after the headers: the beat commits them at `SHORT_BEAT` and the
    // engine refuses at `LATE_REFUSAL`, so the order is not a race. Collected,
    // the same refusal is the 503 a status code still answers with.
    all.push(Case {
        label: "20-refusal-after-the-headers",
        chat: json!({"model": MODEL, "messages": [{"role": "user", "content": "Hi"}]}),
        completions: json!({"model": MODEL, "prompt": "Hi"}),
        script: Script::Refuse {
            after: LATE_REFUSAL,
            error: EngineError::Died {
                note: "the engine never answered".to_string(),
            },
        },
        beat: Some(SHORT_BEAT),
        wait: Some(Duration::from_secs(10)),
        collected: false,
        streamed: true,
    });
    // Every engine error, collected and mid-stream.
    for (name, error) in engine_errors() {
        all.push(Case {
            label: name,
            chat: json!({"model": MODEL, "messages": [{"role": "user", "content": "Hi"}]}),
            completions: json!({"model": MODEL, "prompt": "Hi"}),
            script: Script::Refuse {
                after: Duration::ZERO,
                error: error.clone(),
            },
            beat: None,
            wait: None,
            collected: true,
            streamed: false,
        });
        all.push(Case {
            label: name,
            chat: json!({"model": MODEL, "messages": [{"role": "user", "content": "Hi"}]}),
            completions: json!({"model": MODEL, "prompt": "Hi"}),
            script: Script::Fail { error: error.clone() },
            beat: None,
            wait: None,
            collected: false,
            streamed: true,
        });
    }
    // `include_usage` with a mid-stream error: the stream dies before the chunk
    // that would carry the usage, so no usage chunk goes out.
    let mut usage_chat = json!({"model": MODEL, "messages": [{"role": "user", "content": "Hi"}]});
    usage_chat["stream_options"] = json!({"include_usage": true});
    let mut usage_completions = json!({"model": MODEL, "prompt": "Hi"});
    usage_completions["stream_options"] = json!({"include_usage": true});
    all.push(Case {
        label: "21-include-usage-midstream-error",
        chat: usage_chat,
        completions: usage_completions,
        script: Script::Fail {
            error: EngineError::Failed {
                status: Some(500),
                kind: "internal_error".to_string(),
                message: "the engine failed the request".to_string(),
            },
        },
        beat: None,
        wait: None,
        collected: false,
        streamed: true,
    });
    all
}

///
/// One answer of one case, as it went on the wire: the status, the two
/// headers that matter and the whole body, with the answer's `id` - checked
/// against the route's own family - and `created` masked and every other
/// byte raw.
struct Answer {
    /// The case's label.
    label: &'static str,
    /// The route it was driven on.
    route: &'static str,
    /// Whether the request asked for a stream.
    stream: bool,
    /// The status line.
    status: u16,
    /// `content-type`, as the answer carries it.
    content_type: &'static str,
    /// `retry-after`, or `None` where the answer carries none.
    retry_after: Option<&'static str>,
    /// The whole body.
    body: &'static str,
}

/// Every answer of every case, in the order [`cases`] drives them. Pasted
/// from a run of this file: the table is the proof that the paths LD0
/// changed send the bytes they always sent.
const ANSWERS: &[Answer] = &[
    Answer {
        label: "20-refusal-after-the-headers",
        route: "/v1/chat/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: ": keep-alive\n\ndata: {\"error\": {\"type\": \"server_error\", \"message\": \"the engine never answered; the next request restarts it\"}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "20-refusal-after-the-headers",
        route: "/v1/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: ": keep-alive\n\ndata: {\"error\": {\"type\": \"server_error\", \"message\": \"the engine never answered; the next request restarts it\"}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "failed-4xx",
        route: "/v1/chat/completions",
        stream: false,
        status: 400,
        content_type: "application/json",
        retry_after: None,
        body: "{\"error\": {\"type\": \"invalid_request_error\", \"message\": \"the engine refused the request\"}}",
    },
    Answer {
        label: "failed-4xx",
        route: "/v1/completions",
        stream: false,
        status: 400,
        content_type: "application/json",
        retry_after: None,
        body: "{\"error\": {\"type\": \"invalid_request_error\", \"message\": \"the engine refused the request\"}}",
    },
    Answer {
        label: "failed-4xx",
        route: "/v1/chat/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"role\": \"assistant\", \"content\": \"\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"o\"}, \"finish_reason\": null}]}\n\ndata: {\"error\": {\"type\": \"invalid_request_error\", \"message\": \"the engine refused the request\"}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "failed-4xx",
        route: "/v1/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"o\", \"finish_reason\": null}]}\n\ndata: {\"error\": {\"type\": \"invalid_request_error\", \"message\": \"the engine refused the request\"}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "failed-5xx",
        route: "/v1/chat/completions",
        stream: false,
        // basalt @ 0db0a4faa serve/handler.py 852-856: 500 `server_error`.
        status: 500,
        content_type: "application/json",
        retry_after: None,
        body: "{\"error\": {\"type\": \"server_error\", \"message\": \"the engine failed the request\"}}",
    },
    Answer {
        label: "failed-5xx",
        route: "/v1/completions",
        stream: false,
        // basalt @ 0db0a4faa serve/handler.py 852-856: 500 `server_error`.
        status: 500,
        content_type: "application/json",
        retry_after: None,
        body: "{\"error\": {\"type\": \"server_error\", \"message\": \"the engine failed the request\"}}",
    },
    Answer {
        label: "failed-5xx",
        route: "/v1/chat/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"role\": \"assistant\", \"content\": \"\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"o\"}, \"finish_reason\": null}]}\n\ndata: {\"error\": {\"type\": \"server_error\", \"message\": \"the engine failed the request\"}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "failed-5xx",
        route: "/v1/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"o\", \"finish_reason\": null}]}\n\ndata: {\"error\": {\"type\": \"server_error\", \"message\": \"the engine failed the request\"}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "failed-no-status",
        route: "/v1/chat/completions",
        stream: false,
        // basalt @ 0db0a4faa serve/handler.py 852-856: 500 `server_error`.
        status: 500,
        content_type: "application/json",
        retry_after: None,
        body: "{\"error\": {\"type\": \"server_error\", \"message\": \"the stream ended mid-answer\"}}",
    },
    Answer {
        label: "failed-no-status",
        route: "/v1/completions",
        stream: false,
        // basalt @ 0db0a4faa serve/handler.py 852-856: 500 `server_error`.
        status: 500,
        content_type: "application/json",
        retry_after: None,
        body: "{\"error\": {\"type\": \"server_error\", \"message\": \"the stream ended mid-answer\"}}",
    },
    Answer {
        label: "failed-no-status",
        route: "/v1/chat/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"role\": \"assistant\", \"content\": \"\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"o\"}, \"finish_reason\": null}]}\n\ndata: {\"error\": {\"type\": \"server_error\", \"message\": \"the stream ended mid-answer\"}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "failed-no-status",
        route: "/v1/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"o\", \"finish_reason\": null}]}\n\ndata: {\"error\": {\"type\": \"server_error\", \"message\": \"the stream ended mid-answer\"}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "start",
        route: "/v1/chat/completions",
        stream: false,
        status: 503,
        content_type: "application/json",
        retry_after: None,
        body: "{\"error\": {\"type\": \"server_error\", \"message\": \"the engine never reached READY; the next request restarts it\"}}",
    },
    Answer {
        label: "start",
        route: "/v1/completions",
        stream: false,
        status: 503,
        content_type: "application/json",
        retry_after: None,
        body: "{\"error\": {\"type\": \"server_error\", \"message\": \"the engine never reached READY; the next request restarts it\"}}",
    },
    Answer {
        label: "start",
        route: "/v1/chat/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"role\": \"assistant\", \"content\": \"\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"o\"}, \"finish_reason\": null}]}\n\ndata: {\"error\": {\"type\": \"server_error\", \"message\": \"the engine never reached READY; the next request restarts it\"}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "start",
        route: "/v1/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"o\", \"finish_reason\": null}]}\n\ndata: {\"error\": {\"type\": \"server_error\", \"message\": \"the engine never reached READY; the next request restarts it\"}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "died",
        route: "/v1/chat/completions",
        stream: false,
        status: 503,
        content_type: "application/json",
        retry_after: None,
        body: "{\"error\": {\"type\": \"server_error\", \"message\": \"the engine died; the next request restarts it\"}}",
    },
    Answer {
        label: "died",
        route: "/v1/completions",
        stream: false,
        status: 503,
        content_type: "application/json",
        retry_after: None,
        body: "{\"error\": {\"type\": \"server_error\", \"message\": \"the engine died; the next request restarts it\"}}",
    },
    Answer {
        label: "died",
        route: "/v1/chat/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"role\": \"assistant\", \"content\": \"\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"o\"}, \"finish_reason\": null}]}\n\ndata: {\"error\": {\"type\": \"server_error\", \"message\": \"the engine died; the next request restarts it\"}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "died",
        route: "/v1/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"o\", \"finish_reason\": null}]}\n\ndata: {\"error\": {\"type\": \"server_error\", \"message\": \"the engine died; the next request restarts it\"}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "stuck",
        route: "/v1/chat/completions",
        stream: false,
        status: 503,
        content_type: "application/json",
        retry_after: None,
        body: "{\"error\": {\"type\": \"server_error\", \"message\": \"the engine (pid 4242) is still releasing GPU/RAM; retry unloading after it exits\"}}",
    },
    Answer {
        label: "stuck",
        route: "/v1/completions",
        stream: false,
        status: 503,
        content_type: "application/json",
        retry_after: None,
        body: "{\"error\": {\"type\": \"server_error\", \"message\": \"the engine (pid 4242) is still releasing GPU/RAM; retry unloading after it exits\"}}",
    },
    Answer {
        label: "stuck",
        route: "/v1/chat/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"role\": \"assistant\", \"content\": \"\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"o\"}, \"finish_reason\": null}]}\n\ndata: {\"error\": {\"type\": \"server_error\", \"message\": \"the engine (pid 4242) is still releasing GPU/RAM; retry unloading after it exits\"}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "stuck",
        route: "/v1/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"o\", \"finish_reason\": null}]}\n\ndata: {\"error\": {\"type\": \"server_error\", \"message\": \"the engine (pid 4242) is still releasing GPU/RAM; retry unloading after it exits\"}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "wake-blocked",
        route: "/v1/chat/completions",
        stream: false,
        status: 503,
        content_type: "application/json",
        retry_after: None,
        body: "{\"error\": {\"type\": \"server_error\", \"message\": \"the model cannot wake: GPU 1 needs 8000 MiB and has 1000 MiB free; held by another model - the model stays asleep until that is free\"}}",
    },
    Answer {
        label: "wake-blocked",
        route: "/v1/completions",
        stream: false,
        status: 503,
        content_type: "application/json",
        retry_after: None,
        body: "{\"error\": {\"type\": \"server_error\", \"message\": \"the model cannot wake: GPU 1 needs 8000 MiB and has 1000 MiB free; held by another model - the model stays asleep until that is free\"}}",
    },
    Answer {
        label: "wake-blocked",
        route: "/v1/chat/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"role\": \"assistant\", \"content\": \"\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"o\"}, \"finish_reason\": null}]}\n\ndata: {\"error\": {\"type\": \"server_error\", \"message\": \"the model cannot wake: GPU 1 needs 8000 MiB and has 1000 MiB free; held by another model - the model stays asleep until that is free\"}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "wake-blocked",
        route: "/v1/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"o\", \"finish_reason\": null}]}\n\ndata: {\"error\": {\"type\": \"server_error\", \"message\": \"the model cannot wake: GPU 1 needs 8000 MiB and has 1000 MiB free; held by another model - the model stays asleep until that is free\"}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "busy",
        route: "/v1/chat/completions",
        stream: false,
        status: 503,
        content_type: "application/json",
        retry_after: None,
        body: "{\"error\": {\"type\": \"server_error\", \"message\": \"the engine is busy\"}}",
    },
    Answer {
        label: "busy",
        route: "/v1/completions",
        stream: false,
        status: 503,
        content_type: "application/json",
        retry_after: None,
        body: "{\"error\": {\"type\": \"server_error\", \"message\": \"the engine is busy\"}}",
    },
    Answer {
        label: "busy",
        route: "/v1/chat/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"role\": \"assistant\", \"content\": \"\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"o\"}, \"finish_reason\": null}]}\n\ndata: {\"error\": {\"type\": \"server_error\", \"message\": \"the engine is busy\"}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "busy",
        route: "/v1/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"o\", \"finish_reason\": null}]}\n\ndata: {\"error\": {\"type\": \"server_error\", \"message\": \"the engine is busy\"}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "asleep",
        route: "/v1/chat/completions",
        stream: false,
        status: 503,
        content_type: "application/json",
        retry_after: None,
        body: "{\"error\": {\"type\": \"server_error\", \"message\": \"the engine is asleep: wake it, then retry\"}}",
    },
    Answer {
        label: "asleep",
        route: "/v1/completions",
        stream: false,
        status: 503,
        content_type: "application/json",
        retry_after: None,
        body: "{\"error\": {\"type\": \"server_error\", \"message\": \"the engine is asleep: wake it, then retry\"}}",
    },
    Answer {
        label: "asleep",
        route: "/v1/chat/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"role\": \"assistant\", \"content\": \"\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"o\"}, \"finish_reason\": null}]}\n\ndata: {\"error\": {\"type\": \"server_error\", \"message\": \"the engine is asleep: wake it, then retry\"}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "asleep",
        route: "/v1/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"o\", \"finish_reason\": null}]}\n\ndata: {\"error\": {\"type\": \"server_error\", \"message\": \"the engine is asleep: wake it, then retry\"}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "timed-out",
        route: "/v1/chat/completions",
        stream: false,
        status: 503,
        content_type: "application/json",
        retry_after: None,
        body: "{\"error\": {\"type\": \"server_error\", \"message\": \"the engine did not finish start within 30 s; the next request restarts it\"}}",
    },
    Answer {
        label: "timed-out",
        route: "/v1/completions",
        stream: false,
        status: 503,
        content_type: "application/json",
        retry_after: None,
        body: "{\"error\": {\"type\": \"server_error\", \"message\": \"the engine did not finish start within 30 s; the next request restarts it\"}}",
    },
    Answer {
        label: "timed-out",
        route: "/v1/chat/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"role\": \"assistant\", \"content\": \"\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"o\"}, \"finish_reason\": null}]}\n\ndata: {\"error\": {\"type\": \"server_error\", \"message\": \"the engine did not finish start within 30 s; the next request restarts it\"}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "timed-out",
        route: "/v1/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"o\", \"finish_reason\": null}]}\n\ndata: {\"error\": {\"type\": \"server_error\", \"message\": \"the engine did not finish start within 30 s; the next request restarts it\"}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "21-include-usage-midstream-error",
        route: "/v1/chat/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"role\": \"assistant\", \"content\": \"\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"o\"}, \"finish_reason\": null}]}\n\ndata: {\"error\": {\"type\": \"server_error\", \"message\": \"the engine failed the request\"}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "21-include-usage-midstream-error",
        route: "/v1/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"o\", \"finish_reason\": null}]}\n\ndata: {\"error\": {\"type\": \"server_error\", \"message\": \"the engine failed the request\"}}\n\ndata: [DONE]\n\n",
    },
];

///
/// Every case, both routes, collected and streamed as the case asks: the
/// bytes the refusal-after-the-headers path, every engine error a
/// generation can meet and `include_usage` with a mid-stream error sent
/// before LD0's per-answer writer, and the bytes it must still send.
#[tokio::test]
async fn the_paths_the_first_snapshot_does_not_reach_send_the_bytes_they_sent() {
    for case in cases() {
        let server = raised(&case).await;
        for (stream, want) in [(false, case.collected), (true, case.streamed)] {
            if !want {
                continue;
            }
            for (route, base) in [(CHAT, case.chat.clone()), (COMPLETIONS, case.completions.clone())] {
                let got = drive(&server, route, request(&base, stream)).await;
                let want_answer = ANSWERS
                    .iter()
                    .find(|want| want.label == case.label && want.route == route && want.stream == stream)
                    .unwrap_or_else(|| panic!("no literal for {} {route} streamed={stream}", case.label));
                let at = format!("{} {route} streamed={stream}", case.label);
                assert_eq!(got.status, want_answer.status, "{at}: the status");
                assert_eq!(got.content_type, want_answer.content_type, "{at}: the content-type");
                assert_eq!(
                    got.retry_after.as_deref(),
                    want_answer.retry_after,
                    "{at}: the retry-after"
                );
                assert_eq!(got.body, want_answer.body, "{at}: the body");
            }
        }
    }
}

/// The answer id carries the route's own family, on the raw bytes and not on a
/// masked one: `chatcmpl-` on the chat route and `cmpl-` on the raw one
/// (`serve/handler.py:1409`).
///
/// [`tests/turn_ld0_snapshot.rs`] masks an id as `"<masked:string>"` whatever
/// its prefix, so its literals cannot say which family they came from and this
/// check cannot be applied to them without editing that file. It covers the new
/// cases through [`mask_ids`], which fails on a wrong family, and here the two
/// routes' raw ids directly.
#[tokio::test]
async fn the_answer_id_carries_the_route_s_own_family() {
    let case = Case {
        label: "22-id-family",
        chat: json!({"model": MODEL, "messages": [{"role": "user", "content": "Hi"}]}),
        completions: json!({"model": MODEL, "prompt": "Hi"}),
        script: Script::Text { content: "Hi" },
        beat: None,
        wait: None,
        collected: true,
        streamed: false,
    };
    let server = raised(&case).await;
    for (route, base, prefix) in [
        (CHAT, case.chat.clone(), "chatcmpl-"),
        (COMPLETIONS, case.completions.clone(), "cmpl-"),
    ] {
        let request = server.build_post(route, request(&base, false).to_string().into_bytes(), &[]);
        let response = server.response(request).await;
        let bytes = to_bytes(response.into_body(), 1 << 20).await.expect("the body reads");
        let raw = String::from_utf8_lossy(&bytes).to_string();
        let (open, found) = id_at(&raw).expect("the answer carries an id");
        assert_eq!(found, prefix, "{route} answered an id of the wrong family: {raw}");
        let id = raw[open + 1..].split('"').next().expect("the id value is quoted");
        assert!(id.starts_with(prefix), "{route}: {id}");
        // The mask here refuses a wrong family, which is the check the first
        // snapshot's literals cannot carry: theirs are already masked.
        assert_eq!(prefix_of(route), prefix);
    }
}
