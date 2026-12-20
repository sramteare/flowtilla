//! LD0 follow-up: the bytes `/v1/completions` sends under `echo` and `suffix`,
//! and the two headers a stream carries beside `content-type`.
//!
//! `tests/turn_ld0_snapshot.rs` pins the `OpenAI` bytes of the two generation
//! routes on every path a reply can take. It never asks for an `echo` or a
//! `suffix`, and those two fields are the one piece of an answer that LD0's
//! per-answer writer had to carry **state** for: the echoed prompt leads the
//! answer once and no more, and `head_sent` used to live on the `CompletionsFormat`
//! a request built. This file pins what those two fields send - streamed and
//! collected - so the head moving into the writer is proved to change no byte.
//!
//! It also pins `cache-control` and `x-accel-buffering`, which `routes::turn`'s
//! `sse_open` puts on every stream and on nothing else: one streamed case of
//! each route carries them, and a collected answer carries neither.
//!
//! Built the same way as `turn_ld0_snapshot.rs`, rig and mask included and
//! copied rather than edited: a [`Scripted`] engine over `FakeBackend` replays
//! the case's script, and `TestServer` runs the real router and the real app
//! with axum's tower `oneshot` (reqwest is banned here). The same two fields of
//! an answer are masked the same way (`id` as `"<masked:string>"`, `created` as
//! `"created": <masked:number>`) and every other byte is compared raw.
//!
//! A `suffix` on its own is inert - `serve/handler.py:1465-1467` puts the suffix
//! behind the reply only where `echo` asks for the prompt back - so case 11 pins
//! that it changes nothing and case 12 pins what it sends once `echo` is on.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::future::Future;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use axum::body::to_bytes;
use axum::http::header::{CACHE_CONTROL, CONTENT_TYPE, RETRY_AFTER};
use axum::http::{HeaderMap, HeaderName};
use flowtilla_engine::backend::{
    Backend, Exit, Generation as EngineGeneration, LaunchSpec, ParkCheck, ParkOutcome, Ready, SpawnReport,
};
use flowtilla_engine::capabilities::Capabilities;
use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::generate::{
    channel, Delta, FinishReason, GenRequest, GenStream, Lease as EngineLease, Producer, Timings, Usage,
};
use flowtilla_engine::outcome::EngineResult;
use flowtilla_router::api::ReplicaBackend;
use flowtilla_server::testing::TestServer;
use serde_json::{json, Value};

/// The model every case names: the one a single-model server serves.
const MODEL: &str = "basalt";

/// The answer the engine sends back, and the header that says a proxy must not
/// buffer it (`serve/handler.py` 1002).
const NO_BUFFERING: HeaderName = HeaderName::from_static("x-accel-buffering");

/// What every scripted `Done` costs. The fake engine measures no timings, so
/// the zeros stand for what an engine has not measured and the answer omits
/// them (`serve/api/openai.py` 216-217).
const USAGE: Usage = Usage {
    prompt_tokens: 7,
    completion_tokens: 3,
    cached_tokens: 0,
    reasoning_tokens: 0,
};

// The scripted engine.

/// One case's engine: the thinking and the answer it decodes.
#[derive(Clone)]
enum Script {
    /// The thinking a character at a time, then the answer a character at a
    /// time, then the engine's `Done` (`serve/api/openai.py` 120-127 yields one
    /// chunk per event, the granularity the streamed goldens carry).
    Text {
        /// The thinking block, empty for a reply with none.
        reasoning: &'static str,
        /// The answer.
        content: &'static str,
    },
}

/// The engine of these tests: every generation gets its script, one character
/// per step, and the last script repeats when more requests come than there are
/// scripts. The lifecycle rides the fake engine behind it; only `generate` is
/// its own.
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
            let (stream, producer) = channel();
            tokio::spawn(async move {
                replay(&script, &producer);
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

/// One script's events into the engine's half of the channel: the thinking and
/// the answer a character at a time, then the `Done`.
fn replay(script: &Script, producer: &Producer) {
    match script {
        Script::Text { reasoning, content } => {
            for ch in reasoning.chars() {
                if !step(
                    producer,
                    &Delta {
                        reasoning: ch.to_string(),
                        ..Delta::default()
                    },
                ) {
                    return;
                }
            }
            for ch in content.chars() {
                if !step(
                    producer,
                    &Delta {
                        content: ch.to_string(),
                        ..Delta::default()
                    },
                ) {
                    return;
                }
            }
            producer.done(FinishReason::Stop, USAGE, Timings::default());
        }
    }
}

/// One decoded step, `false` when the consumer is gone and the reply stops.
fn step(producer: &Producer, delta: &Delta) -> bool {
    producer.delta(delta).is_ok()
}

// The mask: the two fields a second run cannot repeat.

/// The offset of the earliest answer id in `rest`: a quoted `chatcmpl-` or
/// `cmpl-`, 24 lower-case hex digits and the closing quote. `"cmpl-` never
/// matches inside `"chatcmpl-` - the character before its `cmpl-` is a `t`, not
/// a quote - so the two searches cannot overlap.
fn id_at(rest: &str) -> Option<usize> {
    let chat = rest.find("\"chatcmpl-");
    let cmpl = rest.find("\"cmpl-");
    let open = match (chat, cmpl) {
        (Some(a), Some(b)) => a.min(b),
        (Some(a), None) | (None, Some(a)) => a,
        (None, None) => return None,
    };
    let prefix = if rest[open..].starts_with("\"chatcmpl-") {
        "\"chatcmpl-".len()
    } else {
        "\"cmpl-".len()
    };
    let hex = rest.get(open + prefix..)?;
    let close = hex.find('"')?;
    let digits = hex.get(..close)?;
    (digits.len() == 24 && digits.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())).then_some(open)
}

/// Every answer id in `raw` as `"<masked:string>"`.
fn mask_ids(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(open) = id_at(rest) {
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
fn mask(raw: &str) -> String {
    mask_created(&mask_ids(raw))
}

// The rig.

/// One answer as it went on the wire: the status, the four headers that matter
/// and the whole body, masked.
struct Snapshot {
    status: u16,
    content_type: String,
    retry_after: Option<String>,
    cache_control: String,
    x_accel_buffering: String,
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
        cache_control: header_of(&headers, &CACHE_CONTROL),
        x_accel_buffering: header_of(&headers, &NO_BUFFERING),
        body: mask(&String::from_utf8_lossy(&bytes)),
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
    /// The route the case is driven on.
    route: &'static str,
    /// The request body, before `stream` is added.
    body: Value,
    /// What the engine does.
    script: Script,
}

/// A server whose one model is served by the case's script.
async fn raised(case: &Case) -> TestServer {
    let engine = Scripted::new(vec![case.script.clone()]);
    let backends = vec![Arc::clone(&engine) as Arc<dyn ReplicaBackend>];
    let server = TestServer::start_with(&[MODEL], backends, |_| {})
        .await
        .expect("server");
    server.raise().await.expect("the engines start");
    server
}

/// The request of one case, streamed or collected.
fn request(base: &Value, stream: bool) -> Value {
    let mut body = base.clone();
    if stream {
        body["stream"] = json!(true);
    }
    body
}

/// The cases: the two `echo` fields of `/v1/completions`, each streamed and
/// collected, and one streamed case of the chat route for the headers it
/// carries too.
///
/// Every case is driven collected **first** and streamed second on one server,
/// as `turn_ld0_snapshot.rs` drives it: the echoed prompt has to lead the second
/// answer as well as the first, which is what a head kept per answer - and not
/// per server - gives.
fn cases() -> Vec<Case> {
    let mut echo = json!({"model": MODEL, "prompt": "Hi"});
    echo["echo"] = json!(true);
    let mut suffix = json!({"model": MODEL, "prompt": "Hi"});
    suffix["suffix"] = json!("!");
    let mut both = json!({"model": MODEL, "prompt": "Hi"});
    both["echo"] = json!(true);
    both["suffix"] = json!("!");
    vec![
        Case {
            label: "10-echo",
            route: "/v1/completions",
            body: echo,
            script: Script::Text {
                reasoning: "",
                content: "Hello.",
            },
        },
        Case {
            label: "11-suffix",
            route: "/v1/completions",
            body: suffix,
            script: Script::Text {
                reasoning: "",
                content: "Hello.",
            },
        },
        Case {
            label: "12-echo-suffix",
            route: "/v1/completions",
            body: both,
            script: Script::Text {
                reasoning: "",
                content: "Hello.",
            },
        },
        Case {
            label: "13-chat-headers",
            route: "/v1/chat/completions",
            body: json!({"model": MODEL, "messages": [{"role": "user", "content": "Hi"}]}),
            script: Script::Text {
                reasoning: "",
                content: "Hello.",
            },
        },
    ]
}

///
/// One answer of one case, as it went on the wire: the status, the four
/// headers that matter and the whole body, with the answer's `id` and
/// `created` masked and every other byte raw.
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
    /// `cache-control`: `no-cache` on a stream, and nothing on a collect.
    cache_control: &'static str,
    /// `x-accel-buffering`: `no` on a stream, and nothing on a collect.
    x_accel_buffering: &'static str,
    /// The whole body.
    body: &'static str,
}

/// Every answer of every case, in the order [`cases`] drives them. Pasted
/// from a run of this file: the table is the proof that the echo head the
/// per-answer writer carries sends the bytes it always sent.
const ANSWERS: &[Answer] = &[
    Answer {
        label: "10-echo",
        route: "/v1/completions",
        stream: false,
        status: 200,
        content_type: "application/json",
        retry_after: None,
        cache_control: "<none>",
        x_accel_buffering: "<none>",
        body: "{\"id\": \"<masked:string>\", \"object\": \"text_completion\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"HiHello.\", \"finish_reason\": \"stop\", \"stop_reason\": null}], \"usage\": {\"prompt_tokens\": 7, \"completion_tokens\": 3, \"total_tokens\": 10}}",
    },
    Answer {
        label: "10-echo",
        route: "/v1/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        cache_control: "no-cache",
        x_accel_buffering: "no",
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"HiH\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"e\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"l\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"l\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"o\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \".\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"\", \"finish_reason\": \"stop\", \"stop_reason\": null}], \"usage\": {\"prompt_tokens\": 7, \"completion_tokens\": 3, \"total_tokens\": 10}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "11-suffix",
        route: "/v1/completions",
        stream: false,
        status: 200,
        content_type: "application/json",
        retry_after: None,
        cache_control: "<none>",
        x_accel_buffering: "<none>",
        body: "{\"id\": \"<masked:string>\", \"object\": \"text_completion\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"Hello.\", \"finish_reason\": \"stop\", \"stop_reason\": null}], \"usage\": {\"prompt_tokens\": 7, \"completion_tokens\": 3, \"total_tokens\": 10}}",
    },
    Answer {
        label: "11-suffix",
        route: "/v1/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        cache_control: "no-cache",
        x_accel_buffering: "no",
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"H\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"e\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"l\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"l\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"o\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \".\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"\", \"finish_reason\": \"stop\", \"stop_reason\": null}], \"usage\": {\"prompt_tokens\": 7, \"completion_tokens\": 3, \"total_tokens\": 10}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "12-echo-suffix",
        route: "/v1/completions",
        stream: false,
        status: 200,
        content_type: "application/json",
        retry_after: None,
        cache_control: "<none>",
        x_accel_buffering: "<none>",
        body: "{\"id\": \"<masked:string>\", \"object\": \"text_completion\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"HiHello.!\", \"finish_reason\": \"stop\", \"stop_reason\": null}], \"usage\": {\"prompt_tokens\": 7, \"completion_tokens\": 3, \"total_tokens\": 10}}",
    },
    Answer {
        label: "12-echo-suffix",
        route: "/v1/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        cache_control: "no-cache",
        x_accel_buffering: "no",
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"HiH\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"e\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"l\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"l\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"o\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \".\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"!\", \"finish_reason\": \"stop\", \"stop_reason\": null}], \"usage\": {\"prompt_tokens\": 7, \"completion_tokens\": 3, \"total_tokens\": 10}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "13-chat-headers",
        route: "/v1/chat/completions",
        stream: false,
        status: 200,
        content_type: "application/json",
        retry_after: None,
        cache_control: "<none>",
        x_accel_buffering: "<none>",
        body: "{\"id\": \"<masked:string>\", \"object\": \"chat.completion\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"message\": {\"role\": \"assistant\", \"content\": \"Hello.\"}, \"finish_reason\": \"stop\"}], \"usage\": {\"prompt_tokens\": 7, \"completion_tokens\": 3, \"total_tokens\": 10, \"prompt_tokens_details\": {\"cached_tokens\": 0}}}",
    },
    Answer {
        label: "13-chat-headers",
        route: "/v1/chat/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        cache_control: "no-cache",
        x_accel_buffering: "no",
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"role\": \"assistant\", \"content\": \"\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"H\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"e\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"l\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"l\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"o\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \".\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {}, \"finish_reason\": \"stop\"}], \"usage\": {\"prompt_tokens\": 7, \"completion_tokens\": 3, \"total_tokens\": 10, \"prompt_tokens_details\": {\"cached_tokens\": 0}}}\n\ndata: [DONE]\n\n",
    },
];

///
/// Every case, streamed and collected: the bytes `/v1/completions` sends
/// under `echo` and `suffix`, and the two headers a stream carries on both
/// generation routes.
#[tokio::test]
async fn the_echo_and_suffix_answers_and_the_stream_headers_are_what_they_were() {
    for case in cases() {
        let server = raised(&case).await;
        for stream in [false, true] {
            let got = drive(&server, case.route, request(&case.body, stream)).await;
            let want = ANSWERS
                .iter()
                .find(|want| want.label == case.label && want.route == case.route && want.stream == stream)
                .unwrap_or_else(|| panic!("no literal for {} {} streamed={stream}", case.label, case.route));
            let at = format!("{} {} streamed={stream}", case.label, case.route);
            assert_eq!(got.status, want.status, "{at}: the status");
            assert_eq!(got.content_type, want.content_type, "{at}: the content-type");
            assert_eq!(got.retry_after.as_deref(), want.retry_after, "{at}: the retry-after");
            assert_eq!(got.cache_control, want.cache_control, "{at}: the cache-control");
            assert_eq!(
                got.x_accel_buffering, want.x_accel_buffering,
                "{at}: the x-accel-buffering"
            );
            assert_eq!(got.body, want.body, "{at}: the body");
        }
    }
}
