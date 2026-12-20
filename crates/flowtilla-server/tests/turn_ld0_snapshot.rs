//! LD0 step 1: the bytes `routes::turn` sends on the two `OpenAI` generation
//! routes, pinned **before** the per-answer writer changes them.
//!
//! The task this snapshot guards is LD0: `routes::turn`'s stateless `Format`
//! becomes a per-answer writer so lane D's Anthropic and Responses routes can
//! plug their own framing, terminator, error frames and idle event in. That
//! changes the shape of the code and must change **no byte** of what
//! `/v1/chat/completions` and `/v1/completions` send. This file is the proof:
//! every case is driven through the real route with a scripted engine and
//! compared byte for byte - the status, the two headers that matter
//! (`content-type`, `retry-after`) and the whole body, SSE framing, blank
//! lines, key order and spacing included - against a literal pasted from the
//! first run on the unchanged code.
//!
//! Two fields of an answer change between runs and are masked the way LC4's
//! typed mask spells them (`flowtilla-conformance`'s `normalize.rs`
//! `masked_marker`, `<masked:{kind}>`): the answer's `id`, a JSON string, and
//! `created`, the second the answer was made, a JSON number. Nothing else is
//! masked - those two are the only bytes a second run of the same request
//! cannot repeat, and every other byte is compared raw.
//!
//! The rig is `tests/openai_lc1.rs`'s and `tests/openai_lc2_completions.rs`'s
//! copied, not edited: a [`Scripted`] engine over `FakeBackend` replays the
//! case's script, and `TestServer` runs the real router and the real app with
//! axum's tower `oneshot` (reqwest is banned here).
//!
//! No case here reaches a refusal that lands **after** a stream's headers went
//! out: that needs the queue's beat to fire and the refusal to arrive after
//! it, and the number of beat comments in between is a race on a loaded box.
//! No existing test reaches it either (`tests/mutants_m4.rs`'s
//! `a_stream_whose_grant_times_out_carries_the_refusal_body` arms its beat far
//! above its bound precisely so the refusal stays a real status), so the report
//! says so and the case is left out. The frames a post-header refusal rides -
//! `failed`'s, then the terminator - are pinned by cases 04 and 05 and by
//! `tests/turn_ld0_writer.rs`.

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
use flowtilla_engine::outcome::{EngineError, EngineResult};
use flowtilla_router::api::ReplicaBackend;
use flowtilla_server::testing::TestServer;
use serde_json::{json, Value};

/// The model every case names: the one a single-model server serves.
const MODEL: &str = "basalt";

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

/// One case's engine: what it decodes and how it ends, or that the engine call
/// itself refuses.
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
    /// One step, then the engine fails the request.
    Error,
    /// One step, then the engine side goes away with no `Done`: the reply is
    /// cut and the route must not answer it as a whole one.
    Gone,
    /// The answer a character at a time, then the `Done` with `finish`.
    Finish {
        /// The answer.
        content: &'static str,
        /// Why the reply ended.
        finish: FinishReason,
    },
    /// The engine call refuses `after` the grant, with the engine's own error.
    Refuse {
        /// How long the engine takes to refuse.
        after: Duration,
        /// What it refuses with.
        error: EngineError,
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
            match script {
                Script::Refuse { after, error } => {
                    tokio::time::sleep(after).await;
                    Err(error)
                }
                other @ (Script::Text { .. } | Script::Error | Script::Gone | Script::Finish { .. }) => {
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

/// One script's events into the engine's half of the channel: the thinking and
/// the answer a character at a time, or the one step and the end a case asks
/// for.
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
        Script::Error => {
            let _ = step(
                producer,
                &Delta {
                    content: "o".to_string(),
                    ..Delta::default()
                },
            );
            producer.error(EngineError::Failed {
                status: Some(500),
                kind: "internal_error".to_string(),
                message: "the engine failed the request".to_string(),
            });
        }
        Script::Gone => {
            let _ = step(
                producer,
                &Delta {
                    content: "o".to_string(),
                    ..Delta::default()
                },
            );
        }
        Script::Finish { content, finish } => {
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
            producer.done(*finish, USAGE, Timings::default());
        }
        Script::Refuse { .. } => {}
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

/// The eight cases of the task, each on both routes.
///
/// Case 08 is the refusal **before** the headers: the engine call runs out its
/// bound (`ServerConfig::control_wait`, 250 ms on a test server) long before
/// the queue's ten-second beat commits anything, so the answer is the real
/// status and not a stream. Its body is `routes::turn`'s own sentence, the one
/// the per-answer `error_body` now writes.
fn cases() -> Vec<Case> {
    let chat = json!({"model": MODEL, "messages": [{"role": "user", "content": "Hi"}]});
    let completions = json!({"model": MODEL, "prompt": "Hi"});
    let mut chat_usage = chat.clone();
    chat_usage["stream_options"] = json!({"include_usage": true});
    let mut completions_usage = completions.clone();
    completions_usage["stream_options"] = json!({"include_usage": true});
    vec![
        Case {
            label: "01-text",
            chat: chat.clone(),
            completions: completions.clone(),
            script: Script::Text {
                reasoning: "",
                content: "Hello.",
            },
            beat: None,
            wait: None,
        },
        Case {
            label: "02-reasoning",
            chat: chat.clone(),
            completions: completions.clone(),
            script: Script::Text {
                reasoning: "Think.",
                content: "Hello.",
            },
            beat: None,
            wait: None,
        },
        Case {
            label: "03-include-usage",
            chat: chat_usage.clone(),
            completions: completions_usage.clone(),
            script: Script::Text {
                reasoning: "",
                content: "Hello.",
            },
            beat: None,
            wait: None,
        },
        Case {
            label: "04-engine-error",
            chat: chat.clone(),
            completions: completions.clone(),
            script: Script::Error,
            beat: None,
            wait: None,
        },
        Case {
            label: "05-engine-gone",
            chat: chat.clone(),
            completions: completions.clone(),
            script: Script::Gone,
            beat: None,
            wait: None,
        },
        Case {
            label: "06-cancel",
            chat: chat.clone(),
            completions: completions.clone(),
            script: Script::Finish {
                content: "Cut.",
                finish: FinishReason::Cancel,
            },
            beat: None,
            wait: None,
        },
        Case {
            label: "07-length",
            chat: chat.clone(),
            completions: completions.clone(),
            script: Script::Finish {
                content: "Trunc",
                finish: FinishReason::Length,
            },
            beat: None,
            wait: None,
        },
        Case {
            label: "08-refused-before-headers",
            chat: chat.clone(),
            completions: completions.clone(),
            script: Script::Refuse {
                after: Duration::from_secs(30),
                error: EngineError::Died {
                    note: "the engine never answered".to_string(),
                },
            },
            beat: None,
            wait: None,
        },
        Case {
            label: "09-engine-refused-the-call",
            chat: chat.clone(),
            completions: completions.clone(),
            script: Script::Refuse {
                after: Duration::ZERO,
                error: EngineError::Failed {
                    status: Some(400),
                    kind: "invalid_request_error".to_string(),
                    message: "the engine refused the request".to_string(),
                },
            },
            beat: None,
            // Above the 250 ms a test server arms, so the engine's own error
            // comes back and not the bound's.
            wait: Some(Duration::from_secs(10)),
        },
    ]
}

///
/// One answer of one case, as it went on the wire on the unchanged code:
/// the status, the two headers that matter and the whole body, with the
/// answer's `id` and `created` masked and every other byte raw.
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

/// Every answer of every case, in the order [`cases`] and the routes
/// drive them. Pasted from the first run on the code as LD0 found it:
/// this table is the proof that the per-answer writer changes no byte.
const ANSWERS: &[Answer] = &[
    Answer {
        label: "01-text",
        route: "/v1/chat/completions",
        stream: false,
        status: 200,
        content_type: "application/json",
        retry_after: None,
        body: "{\"id\": \"<masked:string>\", \"object\": \"chat.completion\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"message\": {\"role\": \"assistant\", \"content\": \"Hello.\"}, \"finish_reason\": \"stop\"}], \"usage\": {\"prompt_tokens\": 7, \"completion_tokens\": 3, \"total_tokens\": 10, \"prompt_tokens_details\": {\"cached_tokens\": 0}}}",
    },
    Answer {
        label: "01-text",
        route: "/v1/chat/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"role\": \"assistant\", \"content\": \"\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"H\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"e\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"l\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"l\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"o\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \".\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {}, \"finish_reason\": \"stop\"}], \"usage\": {\"prompt_tokens\": 7, \"completion_tokens\": 3, \"total_tokens\": 10, \"prompt_tokens_details\": {\"cached_tokens\": 0}}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "01-text",
        route: "/v1/completions",
        stream: false,
        status: 200,
        content_type: "application/json",
        retry_after: None,
        body: "{\"id\": \"<masked:string>\", \"object\": \"text_completion\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"Hello.\", \"finish_reason\": \"stop\", \"stop_reason\": null}], \"usage\": {\"prompt_tokens\": 7, \"completion_tokens\": 3, \"total_tokens\": 10}}",
    },
    Answer {
        label: "01-text",
        route: "/v1/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"H\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"e\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"l\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"l\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"o\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \".\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"\", \"finish_reason\": \"stop\", \"stop_reason\": null}], \"usage\": {\"prompt_tokens\": 7, \"completion_tokens\": 3, \"total_tokens\": 10}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "02-reasoning",
        route: "/v1/chat/completions",
        stream: false,
        status: 200,
        content_type: "application/json",
        retry_after: None,
        body: "{\"id\": \"<masked:string>\", \"object\": \"chat.completion\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"message\": {\"role\": \"assistant\", \"content\": \"Hello.\", \"reasoning_content\": \"Think.\"}, \"finish_reason\": \"stop\"}], \"usage\": {\"prompt_tokens\": 7, \"completion_tokens\": 3, \"total_tokens\": 10, \"prompt_tokens_details\": {\"cached_tokens\": 0}}}",
    },
    Answer {
        label: "02-reasoning",
        route: "/v1/chat/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"role\": \"assistant\", \"content\": \"\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"reasoning_content\": \"T\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"reasoning_content\": \"h\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"reasoning_content\": \"i\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"reasoning_content\": \"n\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"reasoning_content\": \"k\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"reasoning_content\": \".\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"H\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"e\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"l\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"l\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"o\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \".\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {}, \"finish_reason\": \"stop\"}], \"usage\": {\"prompt_tokens\": 7, \"completion_tokens\": 3, \"total_tokens\": 10, \"prompt_tokens_details\": {\"cached_tokens\": 0}}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "02-reasoning",
        route: "/v1/completions",
        stream: false,
        status: 200,
        content_type: "application/json",
        retry_after: None,
        body: "{\"id\": \"<masked:string>\", \"object\": \"text_completion\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"Think.Hello.\", \"finish_reason\": \"stop\", \"stop_reason\": null}], \"usage\": {\"prompt_tokens\": 7, \"completion_tokens\": 3, \"total_tokens\": 10}}",
    },
    Answer {
        label: "02-reasoning",
        route: "/v1/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"T\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"h\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"i\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"n\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"k\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \".\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"H\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"e\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"l\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"l\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"o\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \".\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"\", \"finish_reason\": \"stop\", \"stop_reason\": null}], \"usage\": {\"prompt_tokens\": 7, \"completion_tokens\": 3, \"total_tokens\": 10}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "03-include-usage",
        route: "/v1/chat/completions",
        stream: false,
        status: 200,
        content_type: "application/json",
        retry_after: None,
        body: "{\"id\": \"<masked:string>\", \"object\": \"chat.completion\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"message\": {\"role\": \"assistant\", \"content\": \"Hello.\"}, \"finish_reason\": \"stop\"}], \"usage\": {\"prompt_tokens\": 7, \"completion_tokens\": 3, \"total_tokens\": 10, \"prompt_tokens_details\": {\"cached_tokens\": 0}}}",
    },
    Answer {
        label: "03-include-usage",
        route: "/v1/chat/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"role\": \"assistant\", \"content\": \"\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"H\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"e\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"l\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"l\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"o\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \".\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {}, \"finish_reason\": \"stop\"}], \"usage\": null}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [], \"usage\": {\"prompt_tokens\": 7, \"completion_tokens\": 3, \"total_tokens\": 10, \"prompt_tokens_details\": {\"cached_tokens\": 0}}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "03-include-usage",
        route: "/v1/completions",
        stream: false,
        status: 200,
        content_type: "application/json",
        retry_after: None,
        body: "{\"id\": \"<masked:string>\", \"object\": \"text_completion\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"Hello.\", \"finish_reason\": \"stop\", \"stop_reason\": null}], \"usage\": {\"prompt_tokens\": 7, \"completion_tokens\": 3, \"total_tokens\": 10}}",
    },
    Answer {
        label: "03-include-usage",
        route: "/v1/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"H\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"e\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"l\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"l\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"o\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \".\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"\", \"finish_reason\": \"stop\", \"stop_reason\": null}], \"usage\": {\"prompt_tokens\": 7, \"completion_tokens\": 3, \"total_tokens\": 10}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "04-engine-error",
        route: "/v1/chat/completions",
        stream: false,
        // basalt @ 0db0a4faa serve/handler.py 852-856: 500 `server_error`.
        status: 500,
        content_type: "application/json",
        retry_after: None,
        body: "{\"error\": {\"type\": \"server_error\", \"message\": \"the engine failed the request\"}}",
    },
    Answer {
        label: "04-engine-error",
        route: "/v1/chat/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"role\": \"assistant\", \"content\": \"\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"o\"}, \"finish_reason\": null}]}\n\ndata: {\"error\": {\"type\": \"server_error\", \"message\": \"the engine failed the request\"}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "04-engine-error",
        route: "/v1/completions",
        stream: false,
        // basalt @ 0db0a4faa serve/handler.py 852-856: 500 `server_error`.
        status: 500,
        content_type: "application/json",
        retry_after: None,
        body: "{\"error\": {\"type\": \"server_error\", \"message\": \"the engine failed the request\"}}",
    },
    Answer {
        label: "04-engine-error",
        route: "/v1/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"o\", \"finish_reason\": null}]}\n\ndata: {\"error\": {\"type\": \"server_error\", \"message\": \"the engine failed the request\"}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "05-engine-gone",
        route: "/v1/chat/completions",
        stream: false,
        status: 503,
        content_type: "application/json",
        retry_after: None,
        // LD0b round 2: a collected engine death is worded by `_died` (basalt @
        // 0db0a4faa serve/handler.py 449-451, 876-877), so it carries the restart
        // hint while the router runs - the same words the streamed case below
        // already carried.
        body: "{\"error\": {\"type\": \"server_error\", \"message\": \"the engine ended the reply without reporting its end; the next request restarts it\"}}",
    },
    Answer {
        label: "05-engine-gone",
        route: "/v1/chat/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"role\": \"assistant\", \"content\": \"\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"o\"}, \"finish_reason\": null}]}\n\ndata: {\"error\": {\"type\": \"server_error\", \"message\": \"the engine ended the reply without reporting its end; the next request restarts it\"}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "05-engine-gone",
        route: "/v1/completions",
        stream: false,
        status: 503,
        content_type: "application/json",
        retry_after: None,
        // LD0b round 2: the collected death's `_died` hint, as on chat above.
        body: "{\"error\": {\"type\": \"server_error\", \"message\": \"the engine ended the reply without reporting its end; the next request restarts it\"}}",
    },
    Answer {
        label: "05-engine-gone",
        route: "/v1/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"o\", \"finish_reason\": null}]}\n\ndata: {\"error\": {\"type\": \"server_error\", \"message\": \"the engine ended the reply without reporting its end; the next request restarts it\"}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "06-cancel",
        route: "/v1/chat/completions",
        stream: false,
        status: 503,
        content_type: "application/json",
        retry_after: None,
        body: "{\"error\": {\"type\": \"server_error\", \"message\": \"the engine cancelled the request before the reply ended\"}}",
    },
    Answer {
        label: "06-cancel",
        route: "/v1/chat/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"role\": \"assistant\", \"content\": \"\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"C\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"u\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"t\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \".\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {}, \"finish_reason\": \"stop\"}], \"usage\": {\"prompt_tokens\": 7, \"completion_tokens\": 3, \"total_tokens\": 10, \"prompt_tokens_details\": {\"cached_tokens\": 0}}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "06-cancel",
        route: "/v1/completions",
        stream: false,
        status: 503,
        content_type: "application/json",
        retry_after: None,
        body: "{\"error\": {\"type\": \"server_error\", \"message\": \"the engine cancelled the request before the reply ended\"}}",
    },
    Answer {
        label: "06-cancel",
        route: "/v1/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"C\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"u\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"t\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \".\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"\", \"finish_reason\": \"stop\", \"stop_reason\": null}], \"usage\": {\"prompt_tokens\": 7, \"completion_tokens\": 3, \"total_tokens\": 10}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "07-length",
        route: "/v1/chat/completions",
        stream: false,
        status: 200,
        content_type: "application/json",
        retry_after: None,
        body: "{\"id\": \"<masked:string>\", \"object\": \"chat.completion\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"message\": {\"role\": \"assistant\", \"content\": \"Trunc\"}, \"finish_reason\": \"length\"}], \"usage\": {\"prompt_tokens\": 7, \"completion_tokens\": 3, \"total_tokens\": 10, \"prompt_tokens_details\": {\"cached_tokens\": 0}}}",
    },
    Answer {
        label: "07-length",
        route: "/v1/chat/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"role\": \"assistant\", \"content\": \"\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"T\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"r\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"u\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"n\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {\"content\": \"c\"}, \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"chat.completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"delta\": {}, \"finish_reason\": \"length\"}], \"usage\": {\"prompt_tokens\": 7, \"completion_tokens\": 3, \"total_tokens\": 10, \"prompt_tokens_details\": {\"cached_tokens\": 0}}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "07-length",
        route: "/v1/completions",
        stream: false,
        status: 200,
        content_type: "application/json",
        retry_after: None,
        body: "{\"id\": \"<masked:string>\", \"object\": \"text_completion\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"Trunc\", \"finish_reason\": \"length\", \"stop_reason\": null}], \"usage\": {\"prompt_tokens\": 7, \"completion_tokens\": 3, \"total_tokens\": 10}}",
    },
    Answer {
        label: "07-length",
        route: "/v1/completions",
        stream: true,
        status: 200,
        content_type: "text/event-stream",
        retry_after: None,
        body: "data: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"T\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"r\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"u\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"n\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"c\", \"finish_reason\": null}]}\n\ndata: {\"id\": \"<masked:string>\", \"object\": \"text_completion.chunk\", <masked:number>, \"model\": \"basalt\", \"choices\": [{\"index\": 0, \"text\": \"\", \"finish_reason\": \"length\", \"stop_reason\": null}], \"usage\": {\"prompt_tokens\": 7, \"completion_tokens\": 3, \"total_tokens\": 10}}\n\ndata: [DONE]\n\n",
    },
    Answer {
        label: "08-refused-before-headers",
        route: "/v1/chat/completions",
        stream: false,
        status: 503,
        content_type: "application/json",
        retry_after: None,
        body: "{\"error\": {\"type\": \"server_error\", \"message\": \"the engine did not answer within its bound\"}}",
    },
    Answer {
        label: "08-refused-before-headers",
        route: "/v1/chat/completions",
        stream: true,
        status: 503,
        content_type: "application/json",
        retry_after: None,
        body: "{\"error\": {\"type\": \"server_error\", \"message\": \"the engine did not answer within its bound\"}}",
    },
    Answer {
        label: "08-refused-before-headers",
        route: "/v1/completions",
        stream: false,
        status: 503,
        content_type: "application/json",
        retry_after: None,
        body: "{\"error\": {\"type\": \"server_error\", \"message\": \"the engine did not answer within its bound\"}}",
    },
    Answer {
        label: "08-refused-before-headers",
        route: "/v1/completions",
        stream: true,
        status: 503,
        content_type: "application/json",
        retry_after: None,
        body: "{\"error\": {\"type\": \"server_error\", \"message\": \"the engine did not answer within its bound\"}}",
    },
    Answer {
        label: "09-engine-refused-the-call",
        route: "/v1/chat/completions",
        stream: false,
        status: 400,
        content_type: "application/json",
        retry_after: None,
        body: "{\"error\": {\"type\": \"invalid_request_error\", \"message\": \"the engine refused the request\"}}",
    },
    Answer {
        label: "09-engine-refused-the-call",
        route: "/v1/chat/completions",
        stream: true,
        status: 400,
        content_type: "application/json",
        retry_after: None,
        body: "{\"error\": {\"type\": \"invalid_request_error\", \"message\": \"the engine refused the request\"}}",
    },
    Answer {
        label: "09-engine-refused-the-call",
        route: "/v1/completions",
        stream: false,
        status: 400,
        content_type: "application/json",
        retry_after: None,
        body: "{\"error\": {\"type\": \"invalid_request_error\", \"message\": \"the engine refused the request\"}}",
    },
    Answer {
        label: "09-engine-refused-the-call",
        route: "/v1/completions",
        stream: true,
        status: 400,
        content_type: "application/json",
        retry_after: None,
        body: "{\"error\": {\"type\": \"invalid_request_error\", \"message\": \"the engine refused the request\"}}",
    },
];

///
/// Every case, both routes, streamed and collected: the bytes the two
/// `OpenAI` generation routes sent before LD0's per-answer writer, and
/// the bytes it must still send.
#[tokio::test]
async fn the_two_openai_generation_routes_send_the_bytes_they_sent() {
    for case in cases() {
        for (route, base) in [
            ("/v1/chat/completions", case.chat.clone()),
            ("/v1/completions", case.completions.clone()),
        ] {
            let server = raised(&case).await;
            for stream in [false, true] {
                let got = drive(&server, route, request(&base, stream)).await;
                let want = ANSWERS
                    .iter()
                    .find(|want| want.label == case.label && want.route == route && want.stream == stream)
                    .unwrap_or_else(|| panic!("no literal for {} {route} streamed={stream}", case.label));
                let at = format!("{} {route} streamed={stream}", case.label);
                assert_eq!(got.status, want.status, "{at}: the status");
                assert_eq!(got.content_type, want.content_type, "{at}: the content-type");
                assert_eq!(got.retry_after.as_deref(), want.retry_after, "{at}: the retry-after");
                assert_eq!(got.body, want.body, "{at}: the body");
            }
        }
    }
}
