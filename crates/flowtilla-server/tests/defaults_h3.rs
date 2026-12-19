//! Hook H3, lane D: the routes read the per-model chat defaults.
//!
//! Every generation route builds its request on `&ChatDefaults::default()`, so
//! the pack's sampling defaults and a model's `--reasoning-effort` never reach
//! any request. Python merges, per model, the pack defaults, then the launch
//! words, then the request's own fields (`basalt @ 0db0a4faa, serve/server.py
//! 440, 509-512`); lane E's R2 booked the merged per-model `ChatDefaults` in
//! `ServerConfig::chat_defaults_of`, and this test pins that the route sites
//! read them.
//!
//! The server books TWO models with DIFFERENT defaults (`ModelId(1)` and
//! `ModelId(2)`: `Ids::next_model` starts at one and never reuses, `Setup::new`
//! books nothing of its own and `TestServer::start_with` books `A` first - the
//! same reading `props_chat_defaults.rs` carries). Each route is then sent a
//! request naming model A and one naming model B, neither naming a sampling or
//! effort field of its own, and the engine's `last_request()` is read back;
//! then one case per route where the request names its own `temperature` and
//! the request's value wins.
//!
//! The ordering's expected values come from the Python goldens, not from this
//! code: `tests/data/chat_defaults/goldens.json`'s `pack_only` names what the
//! merged pack defaults pass through as when nothing overrides them, and
//! `launch_beats_pack` names what happens when the higher-priority source
//! (there the launch words, here the request's own field) wins the field it
//! names while the lower one fills what it leaves out. Each assertion below
//! says which case it follows.
//!
//! Two translations carry no reasoning default of their own, and so assert
//! sampling alone: `/v1/completions` runs raw with no thinking at all
//! (`serve/handler.py` 1430, `run_raw`), and `/v1/messages/count_tokens` never
//! reaches the engine (its reasoning words render into the counted prompt
//! through the `ModelText` port, and the route answers 503 without one).

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::sync::Arc;

use flowtilla_api::openai::request::ChatDefaults;
use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::generate::Sampling;
use flowtilla_router::api::{ModelId, ReplicaBackend};
use flowtilla_server::testing::TestServer;
use serde_json::{json, Value};

/// The first booked model's id: `start_with(&["A", "B"], ...)` books `A` first
/// (`Ids::next_model` starts at one, `Setup::new` books nothing).
const MODEL_A: ModelId = ModelId(1);
/// The second booked model's id, as above one booking later.
const MODEL_B: ModelId = ModelId(2);

/// Model A's booked defaults: effort "high", temperature 0.3, top_k 20.
fn defaults_a() -> ChatDefaults {
    ChatDefaults {
        reasoning_effort: Some("high".into()),
        sampling: Sampling {
            temperature: Some(0.3),
            top_k: Some(20),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// Model B's booked defaults: effort "low", temperature 0.9, top_p 0.5.
fn defaults_b() -> ChatDefaults {
    ChatDefaults {
        reasoning_effort: Some("low".into()),
        sampling: Sampling {
            temperature: Some(0.9),
            top_p: Some(0.5),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// A two-model server whose engines are up, with the two models' defaults
/// booked and the engines' handles back so a test reads `last_request()`.
async fn two_model_server() -> (TestServer, Arc<FakeBackend>, Arc<FakeBackend>) {
    let engine_a = Arc::new(FakeBackend::builder("A").build());
    let engine_b = Arc::new(FakeBackend::builder("B").build());
    let backends: Vec<Arc<dyn ReplicaBackend>> = vec![
        Arc::clone(&engine_a) as Arc<dyn ReplicaBackend>,
        Arc::clone(&engine_b) as Arc<dyn ReplicaBackend>,
    ];
    let server = TestServer::start_with(&["A", "B"], backends, |cfg| {
        cfg.chat_defaults.insert(MODEL_A, defaults_a());
        cfg.chat_defaults.insert(MODEL_B, defaults_b());
    })
    .await
    .expect("server");
    server.raise().await.expect("the engines start");
    (server, engine_a, engine_b)
}

/// A chat body naming `model` and nothing else the defaults could carry.
fn chat_body(model: &str) -> Value {
    json!({"model": model, "messages": [{"role": "user", "content": "hi"}]})
}

/// A completions body naming `model` and nothing else.
fn completions_body(model: &str) -> Value {
    json!({"model": model, "prompt": "hi"})
}

/// A messages body naming `model` and nothing else.
fn messages_body(model: &str) -> Value {
    json!({"model": model, "messages": [{"role": "user", "content": "hi"}]})
}

/// A responses body naming `model` and nothing else.
fn responses_body(model: &str) -> Value {
    json!({"model": model, "input": "hi"})
}

// The chat route: `/v1/chat/completions` (routes/chat.rs `chat_request`).

/// A chat that names no sampling or effort takes the model's booked defaults:
/// model A's temperature 0.3 and top_k 20 with effort "high", model B's
/// temperature 0.9 and top_p 0.5 with effort "low".
#[tokio::test]
async fn chat_reads_the_models_booked_defaults() {
    let (server, engine_a, engine_b) = two_model_server().await;
    let (status, body) = server.post("/v1/chat/completions", chat_body("A")).await;
    assert_eq!(status, 200, "{body}");
    let asked = engine_a.last_request().expect("the engine was asked");
    // Golden `pack_only`: the merged defaults pass through whole when the
    // request names nothing of its own - the pack's words stood as booked.
    assert_eq!(asked.sampling.temperature, Some(0.3), "model A's booked temperature");
    assert_eq!(asked.sampling.top_k, Some(20), "model A's booked top_k");
    assert_eq!(
        asked.reasoning.effort.as_deref(),
        Some("high"),
        "model A's booked reasoning effort"
    );

    let (status, body) = server.post("/v1/chat/completions", chat_body("B")).await;
    assert_eq!(status, 200, "{body}");
    let asked = engine_b.last_request().expect("the engine was asked");
    // Golden `pack_only`, the other model's booking.
    assert_eq!(asked.sampling.temperature, Some(0.9), "model B's booked temperature");
    assert_eq!(asked.sampling.top_p, Some(0.5), "model B's booked top_p");
    assert_eq!(
        asked.reasoning.effort.as_deref(),
        Some("low"),
        "model B's booked reasoning effort"
    );
}

/// A chat that names its own `temperature` keeps it, and the booked defaults
/// fill what it leaves out.
#[tokio::test]
async fn chat_lets_the_requests_own_temperature_win() {
    let (server, engine_a, _engine_b) = two_model_server().await;
    let mut body = chat_body("A");
    body["temperature"] = json!(0.7);
    let (status, answer) = server.post("/v1/chat/completions", body).await;
    assert_eq!(status, 200, "{answer}");
    let asked = engine_a.last_request().expect("the engine was asked");
    // Golden `launch_beats_pack`: the higher-priority source wins the field it
    // names (there the launch's --temperature 0.2 beat the pack's 0.6) and the
    // lower one fills what it leaves out (there the pack's top_k 40 stood).
    assert_eq!(asked.sampling.temperature, Some(0.7), "the request's own temperature");
    assert_eq!(asked.sampling.top_k, Some(20), "the booked top_k fills the gap");
    assert_eq!(
        asked.reasoning.effort.as_deref(),
        Some("high"),
        "the booking's effort stands when the request names none"
    );
}

// The completions route: `/v1/completions` (routes/util.rs `completions_request`).
//
// Completions runs raw with no thinking at all (`serve/handler.py` 1430,
// `run_raw`), so its translation carries no reasoning default and the effort
// assertion has nothing to read; the sampling defaults are the observable half.

/// A completions that names no sampling takes the model's booked defaults.
#[tokio::test]
async fn completions_reads_the_models_booked_defaults() {
    let (server, engine_a, engine_b) = two_model_server().await;
    let (status, body) = server.post("/v1/completions", completions_body("A")).await;
    assert_eq!(status, 200, "{body}");
    let asked = engine_a.last_request().expect("the engine was asked");
    // Golden `pack_only`: the merged defaults pass through whole.
    assert_eq!(asked.sampling.temperature, Some(0.3), "model A's booked temperature");
    assert_eq!(asked.sampling.top_k, Some(20), "model A's booked top_k");

    let (status, body) = server.post("/v1/completions", completions_body("B")).await;
    assert_eq!(status, 200, "{body}");
    let asked = engine_b.last_request().expect("the engine was asked");
    // Golden `pack_only`, the other model's booking.
    assert_eq!(asked.sampling.temperature, Some(0.9), "model B's booked temperature");
    assert_eq!(asked.sampling.top_p, Some(0.5), "model B's booked top_p");
}

/// A completions that names its own `temperature` keeps it, and the booked
/// defaults fill what it leaves out.
#[tokio::test]
async fn completions_lets_the_requests_own_temperature_win() {
    let (server, engine_a, _engine_b) = two_model_server().await;
    let mut body = completions_body("A");
    body["temperature"] = json!(0.7);
    let (status, answer) = server.post("/v1/completions", body).await;
    assert_eq!(status, 200, "{answer}");
    let asked = engine_a.last_request().expect("the engine was asked");
    // Golden `launch_beats_pack`: the request's word wins its field, the
    // booking fills the rest.
    assert_eq!(asked.sampling.temperature, Some(0.7), "the request's own temperature");
    assert_eq!(asked.sampling.top_k, Some(20), "the booked top_k fills the gap");
}

// The messages route: `/v1/messages` (routes/messages.rs `messages_request`).

/// A messages request that names no sampling or effort takes the model's
/// booked defaults.
#[tokio::test]
async fn messages_reads_the_models_booked_defaults() {
    let (server, engine_a, engine_b) = two_model_server().await;
    let (status, body) = server.post("/v1/messages", messages_body("A")).await;
    assert_eq!(status, 200, "{body}");
    let asked = engine_a.last_request().expect("the engine was asked");
    // Golden `pack_only`: the merged defaults pass through whole.
    assert_eq!(asked.sampling.temperature, Some(0.3), "model A's booked temperature");
    assert_eq!(asked.sampling.top_k, Some(20), "model A's booked top_k");
    assert_eq!(
        asked.reasoning.effort.as_deref(),
        Some("high"),
        "model A's booked reasoning effort"
    );

    let (status, body) = server.post("/v1/messages", messages_body("B")).await;
    assert_eq!(status, 200, "{body}");
    let asked = engine_b.last_request().expect("the engine was asked");
    // Golden `pack_only`, the other model's booking.
    assert_eq!(asked.sampling.temperature, Some(0.9), "model B's booked temperature");
    assert_eq!(asked.sampling.top_p, Some(0.5), "model B's booked top_p");
    assert_eq!(
        asked.reasoning.effort.as_deref(),
        Some("low"),
        "model B's booked reasoning effort"
    );
}

/// A messages request that names its own `temperature` keeps it, and the booked
/// defaults fill what it leaves out.
#[tokio::test]
async fn messages_lets_the_requests_own_temperature_win() {
    let (server, engine_a, _engine_b) = two_model_server().await;
    let mut body = messages_body("A");
    body["temperature"] = json!(0.7);
    let (status, answer) = server.post("/v1/messages", body).await;
    assert_eq!(status, 200, "{answer}");
    let asked = engine_a.last_request().expect("the engine was asked");
    // Golden `launch_beats_pack`: the request's word wins its field, the
    // booking fills the rest.
    assert_eq!(asked.sampling.temperature, Some(0.7), "the request's own temperature");
    assert_eq!(asked.sampling.top_k, Some(20), "the booked top_k fills the gap");
}

// The responses route: `/v1/responses` (routes/responses.rs `responses_request`).

/// A responses request that names no sampling or effort takes the model's
/// booked defaults.
#[tokio::test]
async fn responses_reads_the_models_booked_defaults() {
    let (server, engine_a, engine_b) = two_model_server().await;
    let (status, body) = server.post("/v1/responses", responses_body("A")).await;
    assert_eq!(status, 200, "{body}");
    let asked = engine_a.last_request().expect("the engine was asked");
    // Golden `pack_only`: the merged defaults pass through whole.
    assert_eq!(asked.sampling.temperature, Some(0.3), "model A's booked temperature");
    assert_eq!(asked.sampling.top_k, Some(20), "model A's booked top_k");
    assert_eq!(
        asked.reasoning.effort.as_deref(),
        Some("high"),
        "model A's booked reasoning effort"
    );

    let (status, body) = server.post("/v1/responses", responses_body("B")).await;
    assert_eq!(status, 200, "{body}");
    let asked = engine_b.last_request().expect("the engine was asked");
    // Golden `pack_only`, the other model's booking.
    assert_eq!(asked.sampling.temperature, Some(0.9), "model B's booked temperature");
    assert_eq!(asked.sampling.top_p, Some(0.5), "model B's booked top_p");
    assert_eq!(
        asked.reasoning.effort.as_deref(),
        Some("low"),
        "model B's booked reasoning effort"
    );
}

/// A responses request that names its own `temperature` keeps it, and the
/// booked defaults fill what it leaves out.
#[tokio::test]
async fn responses_lets_the_requests_own_temperature_win() {
    let (server, engine_a, _engine_b) = two_model_server().await;
    let mut body = responses_body("A");
    body["temperature"] = json!(0.7);
    let (status, answer) = server.post("/v1/responses", body).await;
    assert_eq!(status, 200, "{answer}");
    let asked = engine_a.last_request().expect("the engine was asked");
    // Golden `launch_beats_pack`: the request's word wins its field, the
    // booking fills the rest.
    assert_eq!(asked.sampling.temperature, Some(0.7), "the request's own temperature");
    assert_eq!(asked.sampling.top_k, Some(20), "the booked top_k fills the gap");
}
