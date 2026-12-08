//! The pre-PR re-review's C2 tests on the chat route's stream driver
//! (`routes/chat.rs`): the keep-alive timer's restart rule (S3) and what
//! `WRITE_STALL` bounds (S4).
//!
//! Both are about the same select loop, and both are read against the Python:
//! `serve/handler.py` 1068-1070 writes `: keep-alive` for the engine's pings,
//! and `serve/server.py` puts a 60 s timeout on the socket write.
//!
//! The engines these tests drive are scripted backends of their own (the
//! lifecycle riding [`FakeBackend`] behind them, as `tests/openai_lc1.rs`'s
//! `GoldenBackend` and `tests/chat.rs`'s `PromptSpy` do): the two shapes
//! below are ones the fake engine cannot produce - a tool-call fragment, and a
//! reply that never comes - and the route's behaviour on them is what is
//! measured.
//!
//! Requests run in-process through axum's tower `oneshot` (reqwest is banned
//! here), and the clocks are paused (`start_paused`) so a minute of silence and
//! a minute of write stall run as virtual time, as
//! `tests/chat.rs`'s engine-silence tests do.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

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

/// The messages every test sends: one user turn.
fn chat(model: &str) -> Value {
    json!({"model": model, "messages": [{"role": "user", "content": "hi"}]})
}

/// The body with extra fields: `stream`, and whatever a scenario needs.
fn chat_with(model: &str, extra: &[(&str, Value)]) -> Value {
    let mut body = chat(model);
    for (key, value) in extra {
        body[key] = value.clone();
    }
    body
}

/// A server whose engines are up: [`TestServer::start`] marks the replicas
/// resident in the core's books but never starts the engine behind them, and a
/// generation on an engine that is not up is refused.
async fn raised(models: &[&str], backends: Vec<Arc<dyn ReplicaBackend>>) -> TestServer {
    let server = TestServer::start(models, backends).await.expect("the server listens");
    server.raise().await.expect("the engines start");
    server
}

/// A streamed request's headers, read back **unread**: the body is what the
/// client's reading is measured against, and holding the response without
/// polling it is what a client that stopped reading looks like from here.
async fn stream(server: &TestServer, model: &str) -> axum::response::Response {
    let req = server.build_post(
        "/v1/chat/completions",
        chat_with(model, &[("stream", json!(true))]).to_string().into_bytes(),
        &[],
    );
    let answer = tokio::time::timeout(Duration::from_secs(30), server.response(req))
        .await
        .expect("the headers come");
    assert_eq!(answer.status(), 200);
    answer
}

/// Whether the model is free again: `/v1/unload` answers 409 `model_busy` for as
/// long as a turn holds its replica, so a 200 is the witness that the request
/// ended and the turn was released. A few tries, because the router answers
/// from its own task.
async fn free(server: &TestServer, model: &str) -> bool {
    for _ in 0..6 {
        let (status, _) = server
            .post_json("/v1/unload", json!({"model": model}).to_string().into_bytes(), &[])
            .await;
        if status == 200 {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    false
}

// The scripted engine.

/// What a scripted generation does: the two shapes the route's stream driver has
/// to cope with and the fake engine cannot produce.
#[derive(Clone, Copy)]
enum Script {
    /// Tool-call fragments `gap` apart, then the end: events that write no
    /// frame, because the route does not write streamed tool calls or logprobs
    /// yet (S1, a listed LC1 gap).
    Fragments { gap: Duration, steps: usize },
    /// Nothing at all until the route cancels it: a reply held open, as a long
    /// prefill or a wedged engine is from the route's side.
    Held,
}

/// A backend that answers every generation with a [`Script`]: the lifecycle
/// rides the fake engine behind it (as `tests/openai_lc1.rs`'s `GoldenBackend`
/// does), and only `generate` is its own.
struct ScriptedBackend {
    inner: Arc<FakeBackend>,
    script: Script,
}

impl ScriptedBackend {
    fn new(script: Script) -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(FakeBackend::builder("A").build()),
            script,
        })
    }
}

impl Backend for ScriptedBackend {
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
        let script = self.script;
        async move {
            let (stream, producer) = channel();
            match script {
                Script::Fragments { gap, steps } => tokio::spawn(async move {
                    for _ in 0..steps {
                        tokio::time::sleep(gap).await;
                        // A fragment of one tool call: content and reasoning
                        // stay empty, which is the shape the driver writes no
                        // frame for.
                        let delta = Delta {
                            tool_calls: vec![ToolCallDelta {
                                index: 0,
                                id: None,
                                name: None,
                                arguments: "{\"q\":".to_string(),
                            }],
                            ..Delta::default()
                        };
                        if producer.delta(&delta).is_err() {
                            break;
                        }
                    }
                    producer.done(FinishReason::ToolCalls, Usage::default(), Timings::default());
                    producer.end();
                }),
                Script::Held => tokio::spawn(async move {
                    // The engine holds the request and reports nothing until it
                    // is asked to stop, then ends the way an engine ends on a
                    // cancel: the route's `wait_ended` is what waits for it.
                    while !producer.cancelled() {
                        tokio::time::sleep(Duration::from_millis(100)).await;
                    }
                    producer.done_simple(FinishReason::Cancel);
                    producer.end();
                }),
            };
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

// S3: the keep-alive timer's restart rule.

/// The 10 s timer restarts on a frame the route **wrote**, not on an event the
/// engine sent. A stream of tool-call fragments writes nothing at all (the route
/// does not write them yet - S1), so under the old rule the driver restarted its
/// timer with every one of them and the client heard nothing for the whole
/// reply: a proxy's idle timeout would cut a stream that was perfectly alive.
///
/// 45 fragments a second apart are 45 s of an engine talking and a client
/// hearing nothing; the comment must go out every `KEEPALIVE_S` of it.
#[tokio::test(start_paused = true)]
async fn events_that_write_no_frame_still_get_the_keep_alive() {
    use futures_util::StreamExt;
    let backend = ScriptedBackend::new(Script::Fragments {
        gap: Duration::from_secs(1),
        steps: 45,
    });
    let server = raised(&["A"], vec![Arc::clone(&backend) as Arc<dyn ReplicaBackend>]).await;
    let answer = stream(&server, "A").await;
    let mut frames = answer.into_body().into_data_stream();
    let mut seen = String::new();
    let mut beats = 0;
    let mut ended = false;
    while !ended {
        match tokio::time::timeout(Duration::from_secs(60), frames.next()).await {
            Ok(Some(Ok(chunk))) => {
                let text = String::from_utf8_lossy(&chunk).to_string();
                seen.push_str(&text);
                if text.contains(": keep-alive") {
                    beats += 1;
                }
                ended = text.contains("[DONE]");
            }
            Ok(Some(Err(_)) | None) | Err(_) => break,
        }
    }
    assert!(
        beats >= 3,
        "the events that write no frame stopped the keep-alives after {beats}: {seen}"
    );
    assert!(ended, "the reply never ended: {seen}");
}

// S4: what WRITE_STALL bounds.

/// `WRITE_STALL` bounds the channel's enqueue, which is not the client reading.
/// A client that takes the headers and then stops reading leaves the driver's
/// frames in a channel of 64 that a quiet engine fills with one 15-byte comment
/// every 10 s - over ten minutes before the enqueue is ever bounded, and longer
/// still once the socket buffers are counted. Python's bound is 60 s on the
/// socket write, so the request ends when a frame has been waiting for the
/// client with no pull of it for `WRITE_STALL`: the engine is cancelled,
/// released, and the turn ends with it.
#[tokio::test(start_paused = true)]
async fn a_client_that_stops_reading_is_cut_at_the_write_bound() {
    let backend = ScriptedBackend::new(Script::Held);
    let server = raised(&["A"], vec![Arc::clone(&backend) as Arc<dyn ReplicaBackend>]).await;
    // The client reads the headers and then stops: `answer` is held - never
    // dropped, which would be the client leaving - and never polled.
    let answer = stream(&server, "A").await;
    tokio::time::sleep(Duration::from_secs(55)).await;
    assert!(
        !free(&server, "A").await,
        "the request ended before its write bound ran out"
    );
    tokio::time::sleep(Duration::from_secs(10)).await;
    assert!(
        free(&server, "A").await,
        "a client that stopped reading was never cut: the turn holds its replica"
    );
    drop(answer);
}
