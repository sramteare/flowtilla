#![allow(clippy::unwrap_used, clippy::expect_used)]

//! EU6 item A, item 3: the engine's `ERR context_kv_room` and the coded
//! context refusals, as the client sees them.
//!
//! The stub engine answers every generation with the `EngineError` the
//! session core's `request_err` classification produces for that ERR line
//! (see `crates/flowtilla-engine/tests/basalt_err_kind.rs` for the line to
//! error mapping): a KV-room refusal is a `Failed { 400,
//! invalid_request_error }` carrying the `kv_room_error` wording, and a
//! coded `context_overflow` / `context_no_room` is a `ContextOverflow`.
//! The routes must answer:
//!
//! - `/v1/chat/completions`: 400 `invalid_request_error` with the KV text.
//! - `/v1/responses`: 400 `invalid_request_error`, `param` `input`, and
//!   `code` `context_length_exceeded` (the text names the context).
//! - `/v1/messages`: 400 `invalid_request_error` with Python's
//!   `anthropic_text()` wording when the counts are known.

use std::future::Future;
use std::sync::Arc;

use flowtilla_engine::backend::{
    Backend, Exit, Generation as EngineGeneration, LaunchSpec, ParkCheck, ParkOutcome, Ready, SpawnReport,
};
use flowtilla_engine::capabilities::Capabilities;
use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::generate::{GenRequest, GenStream, Lease as EngineLease};
use flowtilla_engine::outcome::{EngineError, EngineResult};
use flowtilla_router::api::ReplicaBackend;
use flowtilla_server::testing::TestServer;
use serde_json::{json, Value};

const MODEL: &str = "basalt";

/// The `kv_room_error` wording (`serve/prompt.py` 54-56) for the `KV_ROOM` line
/// of `serve/tests/test_engine_err_status.py`: what a `context_kv_room` ERR
/// becomes on the non-Anthropic routes.
const KV_TEXT: &str = "request exceeds the context window: prompt (700000 tokens) exceeds the context the KV pool has room for (elastic KV: 700416 cells of KV (+8017 MiB) would take the expert cache below the 452 slots the next prompt chunk needs (9734 now, 112 MiB free above the reserve)); requests are never truncated";

/// A backend whose `generate` fails at once with one scripted error - the
/// stub engine's `ERR` line, already classified by `request_err`.
struct ErrBackend {
    inner: Arc<FakeBackend>,
    error: EngineError,
}

impl Backend for ErrBackend {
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
        let error = self.error.clone();
        async move { Err(error) }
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

async fn server_with(error: EngineError) -> TestServer {
    let backend: Arc<dyn ReplicaBackend> = Arc::new(ErrBackend {
        inner: Arc::new(FakeBackend::builder(MODEL).build()),
        error,
    });
    let server = TestServer::start(&[MODEL], vec![backend]).await.expect("server");
    server.raise().await.expect("the engines start");
    server
}

/// The stub engine's `ERR context_kv_room prompt=700000: ...` - already
/// classified as the request's error with the pool's reason.
fn kv_room_error() -> EngineError {
    EngineError::Failed {
        status: Some(400),
        kind: "invalid_request_error".to_string(),
        message: KV_TEXT.to_string(),
    }
}

#[tokio::test]
async fn a_kv_room_refusal_is_a_400_invalid_request_error_on_chat() {
    let server = server_with(kv_room_error()).await;
    let (status, body) = server
        .post(
            "/v1/chat/completions",
            json!({"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 20}),
        )
        .await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(
        body,
        json!({"error": {"type": "invalid_request_error", "message": KV_TEXT}}),
        "the KV pool's reason, as a 400"
    );
}

#[tokio::test]
async fn a_kv_room_refusal_is_a_400_context_length_exceeded_on_responses() {
    let server = server_with(kv_room_error()).await;
    let (status, body) = server
        .post(
            "/v1/responses",
            json!({"model": MODEL, "input": "hi", "max_output_tokens": 20}),
        )
        .await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(
        body["error"]["type"],
        Value::String("invalid_request_error".into()),
        "{body}"
    );
    assert_eq!(body["error"]["param"], Value::String("input".into()), "{body}");
    assert_eq!(
        body["error"]["code"],
        Value::String("context_length_exceeded".into()),
        "the text names the context (responses.rs ContextIfNamed): {body}"
    );
    assert_eq!(
        body["error"]["message"],
        Value::String(KV_TEXT.into()),
        "the pool's reason stands: {body}"
    );
}

#[tokio::test]
async fn a_context_no_room_is_anthropic_wording_on_messages() {
    // `ERR context_no_room prompt=5200 context=4096: the prompt cannot fit`
    // - a ContextOverflow with no max_new: prompt > context - 9, so the
    // "prompt is too long" arm of anthropic_text (prompt.py 26-27).
    let server = server_with(EngineError::ContextOverflow {
        prompt: 5200,
        context: 4096,
        max_new: None,
        message: "the prompt cannot fit".to_string(),
    })
    .await;
    let (status, body) = server
        .post(
            "/v1/messages",
            json!({"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 20}),
        )
        .await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(
        body,
        json!({"error": {"type": "invalid_request_error", "message": "prompt is too long: 5200 tokens > 4087 maximum; the prompt cannot fit"}}),
        "Python's anthropic_text, not str(e)"
    );
}

#[tokio::test]
async fn a_context_overflow_is_anthropic_wording_on_messages() {
    // `ERR context_overflow prompt=100 max_new=200 context=256: ...` - the
    // prompt fits the maximum but prompt + max_new does not: the
    // "input length and max_tokens" arm (prompt.py 28-29).
    let server = server_with(EngineError::ContextOverflow {
        prompt: 100,
        context: 256,
        max_new: Some(200),
        message: "the prompt does not fit".to_string(),
    })
    .await;
    let (status, body) = server
        .post(
            "/v1/messages",
            json!({"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 20}),
        )
        .await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(
        body,
        json!({"error": {"type": "invalid_request_error", "message": "input length and `max_tokens` exceed context limit: 100 + 200 > 248; the prompt does not fit"}}),
        "Python's anthropic_text, not str(e)"
    );
}
