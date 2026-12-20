//! LD0b round 2: the collected engine death carries Python's restart hint.
//!
//! A reply the engine left without reporting its end is cut, and the collect
//! answers it 503 (`turn::cut`). Python words that death through `_died`
//! (`basalt @ 0db0a4faa, serve/handler.py` 449-451) on every path, the collect
//! included (876-877): the message is `str(e)` while the router stops and
//! `f"{e}; the next request restarts it"` while it runs. A reply the engine
//! *cancelled* is not a death - a client's cancel restarts nothing - and its
//! sentence stays bare.
//!
//! The running router is what a `TestServer` serves, so these three cases pin
//! the hinted death on the two `OpenAI` routes and the bare cancel. The
//! **stopping** arm is pinned in `src/routes/turn.rs`'s own tests, on `cut`
//! with `stopping = true`: `TestServer` keeps its router handle to itself, and
//! a router that is told to stop drains its in-flight work before the actor
//! publishes the flag, so a wire case would race the collect's own answer
//! against the stop it is meant to be inside - the flag this case needs is the
//! one bool `cut` reads.
//!
//! The rig is `tests/turn_ld0_snapshot.rs`'s copied and shrunk: a [`Scripted`]
//! engine over `FakeBackend` replays the case's script, `TestServer` runs the
//! real router and the real app with axum's tower `oneshot` (reqwest is banned
//! here), and only the collected requests a death can arrive on are driven.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::future::Future;
use std::sync::Arc;

use axum::body::to_bytes;
use axum::response::Response;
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

/// The model every case names: the one a single-model server serves.
const MODEL: &str = "basalt";

/// The two sentences of a reply that did not end whole, and the hint of the one
/// that died of it (`turn::LOST_REPLY`, `turn::CANCELLED_REPLY` and
/// `_died`'s hint, handler 449-451).
const LOST: &str = "the engine ended the reply without reporting its end";
const CANCELLED: &str = "the engine cancelled the request before the reply ended";
const HINT: &str = "; the next request restarts it";

/// What a scripted generation does after its one step.
#[derive(Clone, Copy)]
enum Script {
    /// One step, then the engine side goes away with no `Done`: a death.
    Gone,
    /// One step, then the engine's `Done` with `Cancel`: not a death.
    Cancel,
}

/// The engine of these cases: the lifecycle rides the fake behind it and only
/// `generate` is its own.
struct Scripted {
    inner: Arc<FakeBackend>,
    script: Script,
}

impl Scripted {
    fn new(script: Script) -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(FakeBackend::builder(MODEL).build()),
            script,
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
        let script = self.script;
        async move {
            let (stream, producer) = channel();
            tokio::spawn(async move {
                let delta = Delta {
                    content: "o".to_string(),
                    ..Delta::default()
                };
                let _ = producer.delta(&delta);
                if let Script::Cancel = script {
                    producer.done(
                        FinishReason::Cancel,
                        Usage {
                            prompt_tokens: 7,
                            completion_tokens: 1,
                            cached_tokens: 0,
                            reasoning_tokens: 0,
                        },
                        Timings::default(),
                    );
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

/// A server whose one model is served by an engine replaying `script`, up and
/// resident: the router runs, which is what makes a death's hint the right
/// answer here.
async fn raised(script: Script) -> TestServer {
    let server = TestServer::start(&[MODEL], vec![Scripted::new(script) as Arc<dyn ReplicaBackend>])
        .await
        .expect("the server starts");
    server.raise().await.expect("the engines start");
    server
}

/// The collected request of each route: no `stream`, so the whole reply is read
/// before the answer is worded.
fn ask(path: &str) -> Value {
    match path {
        "/v1/chat/completions" => json!({"model": MODEL, "messages": [{"role": "user", "content": "Hi"}]}),
        _ => json!({"model": MODEL, "prompt": "Hi"}),
    }
}

/// Drive one collected request and hand back its status and its whole body.
async fn drive(server: &TestServer, path: &str) -> (u16, String) {
    let request = server.build_post(path, ask(path).to_string().into_bytes(), &[]);
    let answer: Response = server.response(request).await;
    let status = answer.status().as_u16();
    let bytes = to_bytes(answer.into_body(), 1 << 20).await.expect("the body reads");
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

/// The two `OpenAI` error bodies are the same two keys, so the death's expected
/// bytes are one string per message.
fn err(message: &str) -> String {
    format!("{{\"error\": {{\"type\": \"server_error\", \"message\": \"{message}\"}}}}")
}

/// A collected reply the engine left without reporting its end is the 503 of a
/// death, and a death is worded by `_died`: the hint, because the router runs.
/// The same on both routes, byte for byte.
#[tokio::test]
async fn a_collected_engine_death_carries_the_restart_hint_on_both_openai_routes() {
    for path in ["/v1/chat/completions", "/v1/completions"] {
        let server = raised(Script::Gone).await;
        let (status, body) = drive(&server, path).await;
        assert_eq!(status, 503, "{path}: a cut reply is not a 200: {body}");
        assert_eq!(
            body,
            err(&format!("{LOST}{HINT}")),
            "{path}: the collect words its death through `_died`, so the running router's hint is on it"
        );
    }
}

/// A collected reply the engine cancelled is the same 503 of a reply that did
/// not end whole - and stays bare: a client's cancel is not a death, so there is
/// nothing for the next request to restart.
#[tokio::test]
async fn a_cancelled_collect_stays_bare() {
    for path in ["/v1/chat/completions", "/v1/completions"] {
        let server = raised(Script::Cancel).await;
        let (status, body) = drive(&server, path).await;
        assert_eq!(status, 503, "{path}: a cancelled reply is not a 200: {body}");
        assert_eq!(
            body,
            err(CANCELLED),
            "{path}: the cancel sentence carries no restart hint"
        );
    }
}
