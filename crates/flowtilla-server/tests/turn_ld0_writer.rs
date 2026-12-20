//! LD0 step 4, the half an integration test can carry: the per-answer writer
//! seen from the wire.
//!
//! `routes::turn`'s [`Format`] is a per-answer writer now, and
//! `src/routes/turn.rs`'s `writer_tests` module carries the half that needs a
//! format of the test's own - frames of another API, a counter per answer, an
//! idle event every 50 ms. [`Format`] and `AnswerWriter` are `pub(super)`, so a
//! format of a test's own cannot be registered on a route from out here, and the
//! route table (`src/routes/mod.rs`, the integrator's) mounts none. What an
//! integration test *can* carry is the contract on the wire, over the two
//! `OpenAI` routes whose writers are the ones that must not change a byte:
//!
//! * every frame is one complete `data: ` event, nothing is prefixed onto it and
//!   the stream ends with `[DONE]` exactly once;
//! * a failure after the headers went out rides the stream as one frame of the
//!   writer's and then the terminator;
//! * a refusal before any header went out is the format's error body and not a
//!   stream;
//! * a collected answer is one body and not a stream.
//!
//! The exact bytes of every case are `tests/turn_ld0_snapshot.rs`'s; this file
//! pins the shape they must keep.
//!
//! The rig is `tests/openai_lc1.rs`'s and `tests/openai_lc2_completions.rs`'s
//! copied, not edited: `TestServer` runs the real router and the real app with
//! axum's tower `oneshot` (reqwest is banned here), and the engine is
//! `FakeBackend`.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use axum::body::to_bytes;
use axum::http::header::CONTENT_TYPE;
use axum::response::Response;
use flowtilla_engine::backend::{
    Backend, Exit, Generation as EngineGeneration, LaunchSpec, ParkCheck, ParkOutcome, Ready, SpawnReport,
};
use flowtilla_engine::capabilities::Capabilities;
use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::fake_api::Gate;
use flowtilla_engine::generate::{channel, FinishReason, GenRequest, GenStream, Lease as EngineLease, Timings, Usage};
use flowtilla_engine::outcome::{EngineError, EngineResult};
use flowtilla_router::api::ReplicaBackend;
use flowtilla_server::testing::TestServer;
use serde_json::{json, Value};

/// The model every case names: the one a single-model server serves.
const MODEL: &str = "basalt";

/// The chat request of these cases.
fn chat() -> Value {
    json!({"model": MODEL, "messages": [{"role": "user", "content": "Hi"}]})
}

/// A server whose one model is served by `backend`, with its engine up.
async fn raised(backend: Arc<FakeBackend>) -> TestServer {
    let server = TestServer::start(&[MODEL], vec![backend as Arc<dyn ReplicaBackend>])
        .await
        .expect("server");
    server.raise().await.expect("the engines start");
    server
}

/// How long the [`Failing`] engine lets its held reply stand before it fails
/// it, and the engine's own words for that: what the fake's generate gate
/// answers with when nobody releases it (`flowtilla_engine::fake`, `op`
/// `generate` and the bound's whole seconds), so the failure this case reads is
/// the one the fake engine has always produced.
const GATE_WAIT: Duration = Duration::from_millis(100);

/// A server whose one model is served by a [`Failing`] engine.
async fn raised_failing(backend: Arc<Failing>) -> TestServer {
    let server = TestServer::start(&[MODEL], vec![backend as Arc<dyn ReplicaBackend>])
        .await
        .expect("server");
    server.raise().await.expect("the engines start");
    server
}

/// The fake engine's own failure, after one step: a generation that decodes one
/// token and then holds on a gate nobody releases, so the gate's bound turns the
/// held reply into `GenEvent::Error`.
///
/// The one token first is the whole reason this engine exists: the driver primes
/// a streamed answer on the engine's **first** event
/// (`routes::turn`'s `Format::primed`), so an engine that fails without a word
/// is answered *before* the headers - a real status and no stream at all - and
/// there would be no failure after the headers for this file's case to read.
/// The fake cannot put a count in front of its gate either (its count is spoken
/// only once the gate opens), so the step is scripted here. The lifecycle rides
/// the fake behind it and only `generate` is its own.
struct Failing {
    inner: Arc<FakeBackend>,
    gate: Arc<Gate>,
}

impl Failing {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: FakeBackend::builder(MODEL).build().into(),
            gate: Gate::new(),
        })
    }
}

impl Backend for Failing {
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
        let gate = Arc::clone(&self.gate);
        async move {
            let (stream, producer) = channel();
            tokio::spawn(async move {
                // One step: what puts the failure behind the headers.
                if producer.token("o").is_ok() {
                    if gate.wait_within(GATE_WAIT).await.is_err() {
                        producer.error(EngineError::TimedOut {
                            op: "generate",
                            after_s: GATE_WAIT.as_secs(),
                        });
                    } else {
                        producer.done(FinishReason::Stop, Usage::default(), Timings::default());
                    }
                }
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

/// Drive one request and hand back its status, its `content-type` and its whole
/// body.
async fn drive(server: &TestServer, path: &str, body: Value) -> (u16, String, String) {
    let request = server.build_post(path, body.to_string().into_bytes(), &[]);
    let response = server.response(request).await;
    let status = response.status().as_u16();
    let content_type = response
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("<none>")
        .to_string();
    (status, content_type, whole(response).await)
}

/// The body of an answer, whole.
async fn whole(response: Response) -> String {
    let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
    String::from_utf8_lossy(&bytes).to_string()
}

/// The frames of an SSE body: every block between two blank lines, empty ones
/// dropped.
fn frames_of(body: &str) -> Vec<&str> {
    body.split("\n\n").filter(|frame| !frame.is_empty()).collect()
}

/// A stream's every frame is one complete `data: ` event: the writer prefixed
/// it and the driver wrote it as it stood, so nothing added a second `data: `,
/// no frame is half written, and `[DONE]` - the `OpenAI` writers' terminator -
/// is there exactly once and last.
#[tokio::test]
async fn every_frame_of_a_stream_is_one_whole_data_event() {
    let backend = Arc::new(
        FakeBackend::builder(MODEL)
            .reply(vec!["a".to_string(), "b".to_string()])
            .build(),
    );
    let server = raised(backend).await;
    let mut body = chat();
    body["stream"] = json!(true);
    let (status, content_type, text) = drive(&server, "/v1/chat/completions", body).await;
    assert_eq!(status, 200, "a stream answers 200: {text}");
    assert_eq!(content_type, "text/event-stream", "and SSE: {text}");
    let frames = frames_of(&text);
    assert!(
        frames.len() >= 4,
        "the opening, the steps, the finish and `[DONE]`: {text:?}"
    );
    for (index, frame) in frames.iter().enumerate() {
        assert!(
            frame.starts_with("data: "),
            "frame {index} is one complete `data: ` event, as its writer made it: {frame:?}"
        );
        assert!(
            !frame.starts_with("data: data:"),
            "frame {index} carries one `data: `, not the driver's as well: {frame:?}"
        );
        assert!(
            !frame[6..].contains("\n\n"),
            "frame {index} is whole, blank line included: {frame:?}"
        );
    }
    let done = frames.iter().filter(|frame| **frame == "data: [DONE]").count();
    assert_eq!(done, 1, "`[DONE]` appears exactly once: {text:?}");
    assert_eq!(
        frames.last().copied(),
        Some("data: [DONE]"),
        "and it is the last frame: {text:?}"
    );
}

/// A failure after the headers went out rides the stream as one frame of the
/// writer's and then the terminator: the engine's error body, `data: `-prefixed
/// once, and `[DONE]` after it.
#[tokio::test]
async fn a_failure_after_the_headers_rides_the_stream_as_one_frame_then_the_terminator() {
    // The gate is never released: the engine's own bound turns the held reply
    // into a `GenEvent::Error`, which is the failure this case reads - and the
    // engine sent one token before it, so the headers were out and the failure
    // really is after them. A failure with nothing before it is the engine's
    // first event, which the driver reads before the headers
    // (`routes::turn`'s `Format::primed`) and answers as a status: that arm is
    // `tests/mutants_m4.rs`'s
    // `an_engine_failure_that_arrives_as_the_first_event_is_answered_before_the_headers`.
    let server = raised_failing(Failing::new()).await;
    let mut body = chat();
    body["stream"] = json!(true);
    let (status, content_type, text) = drive(&server, "/v1/chat/completions", body).await;
    assert_eq!(status, 200, "the headers were already out: {text}");
    assert_eq!(content_type, "text/event-stream", "{text}");
    let frames = frames_of(&text);
    let last = frames.last().copied().expect("a stream has frames");
    assert_eq!(last, "data: [DONE]", "the stream ends with the terminator: {text:?}");
    let failed = frames
        .iter()
        .rev()
        .skip(1)
        .find(|frame| frame.contains("\"error\""))
        .copied()
        .expect("the failure rode the stream");
    assert!(
        failed.starts_with("data: ") && !failed.starts_with("data: data:"),
        "the failure is one `data: ` event of the writer's: {failed:?}"
    );
    assert!(
        frames.iter().filter(|frame| **frame == "data: [DONE]").count() == 1,
        "and the terminator appears once: {text:?}"
    );
}

/// A refusal before any header went out is the format's error body and not a
/// stream: the real status, `application/json`, and no SSE framing at all.
#[tokio::test]
async fn a_refusal_before_the_headers_answers_the_error_body_and_no_stream() {
    // Wired but never started: the engine refuses the lease, long before the
    // queue's ten-second beat commits a stream's headers.
    let backend = Arc::new(FakeBackend::builder(MODEL).build());
    let server = TestServer::start(&[MODEL], vec![backend as Arc<dyn ReplicaBackend>])
        .await
        .expect("server");
    let (status, content_type, text) = drive(&server, "/v1/chat/completions", chat()).await;
    assert_eq!(status, 503, "the refusal keeps its status: {text}");
    assert_ne!(
        content_type, "text/event-stream",
        "no SSE headers went out for a refused stream: {text}"
    );
    assert!(
        text.starts_with("{\"error\": {\"type\": \"server_error\", \"message\": "),
        "the body is the error body, and not a frame: {text:?}"
    );
    assert!(
        !text.contains("\n\n") && !text.contains("data: "),
        "no stream framing at all: {text:?}"
    );
}

/// A collected answer is one body and not a stream: `application/json`, the
/// whole `chat.completion`, and no SSE framing.
#[tokio::test]
async fn a_collected_answer_is_one_body_and_not_a_stream() {
    let backend = Arc::new(
        FakeBackend::builder(MODEL)
            .reply(vec!["a".to_string(), "b".to_string()])
            .build(),
    );
    let server = raised(backend).await;
    let (status, content_type, text) = drive(&server, "/v1/chat/completions", chat()).await;
    assert_eq!(status, 200, "{text}");
    assert_eq!(content_type, "application/json", "{text}");
    assert!(
        text.starts_with("{\"id\": \"chatcmpl-") && text.contains("\"object\": \"chat.completion\""),
        "the collected body is the writer's own: {text:?}"
    );
    assert!(
        !text.contains("\n\n") && !text.contains("data: ") && !text.contains("[DONE]"),
        "no stream framing at all: {text:?}"
    );
}
