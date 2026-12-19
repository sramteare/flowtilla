//! Task LC2 run (d): `/v1/chat/completions` with no `model` on a one-model
//! server.
//!
//! Python: `basalt-live-main @ 0db0a4faa, serve/router.py:737-741` -
//! `service_for(None)` is `None if self.multi else self.front`, so an unnamed
//! request on a server that is not multi-model resolves to the shown model, and
//! the chat route (`serve/handler.py` 1036-1083) generates on it and names it in
//! the reply. "model is required" (`serve/handler.py` 1006-1019) is the
//! multi-model answer alone - the same rule `routes/util.rs` `post_unmounted`
//! already mirrors for the unmounted POSTs.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::sync::Arc;

use flowtilla_engine::fake::FakeBackend;
use flowtilla_router::api::ReplicaBackend;
use flowtilla_server::testing::{fake_backend, TestServer};
use serde_json::{json, Value};

/// A chat body that names no model: only the messages.
fn chat_without_model() -> Value {
    json!({"messages": [{"role": "user", "content": "hi"}]})
}

/// A server whose engines are up: [`TestServer::start`] marks the replicas
/// resident but never starts the engine behind them, and a generation on an
/// engine that is not up is refused.
async fn raised(models: &[&str], backends: Vec<Arc<dyn ReplicaBackend>>) -> TestServer {
    let server = TestServer::start(models, backends).await.expect("server");
    server.raise().await.expect("the engines start");
    server
}

/// t1: a one-model server serves a chat body that names no model with its shown
/// model, and the reply names the served model (`serve/router.py:737-741`'s
/// `self.front`; `serve/handler.py` 1036-1083 generates and answers on it).
#[tokio::test]
async fn a_one_model_server_serves_a_chat_that_names_no_model() {
    let server = raised(&["A"], vec![fake_backend("A")]).await;
    let (status, body) = server.post("/v1/chat/completions", chat_without_model()).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["model"], "A", "the reply names the shown model it served with");
    assert_eq!(body["object"], "chat.completion", "{body}");
}

/// t2: a JSON `null` `model` is the same absent name - `Value::as_str` reads
/// `null` as `None` - so the one-model server serves it the same way.
#[tokio::test]
async fn a_null_model_is_served_by_the_shown_model_on_a_one_model_server() {
    let server = raised(&["A"], vec![fake_backend("A")]).await;
    let (status, body) = server
        .post(
            "/v1/chat/completions",
            json!({"model": null, "messages": [{"role": "user", "content": "hi"}]}),
        )
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["model"], "A", "a null name resolves to the shown model");
}

/// t3: a multi-model server has nowhere to route an unnamed request, so it stays
/// the "model is required" 404 (`serve/router.py:737-741`'s `None if self.multi`;
/// `serve/handler.py` 1006-1019).
#[tokio::test]
async fn a_multi_model_server_refuses_a_chat_that_names_no_model() {
    let server = raised(&["A", "B"], vec![fake_backend("A"), fake_backend("B")]).await;
    let (status, body) = server.post("/v1/chat/completions", chat_without_model()).await;
    assert_eq!(status, 404, "{body}: an unnamed chat is the model 404 on two models");
    assert_eq!(
        body,
        json!({"error": {
            "message": "model is required",
            "type": "invalid_request_error",
            "param": "model",
            "code": "model_not_found",
        }}),
        "`_unknown_model` with no name (serve/handler.py 1006-1019)"
    );
}

// F1: a `model` that is neither a string nor null.
//
// `Router.service_for` (`serve/router.py:737-746`) returns `None` for any
// non-string name, and the single-model fallback (`serve/handler.py:806`) is
// `isinstance(requested, str)` only - so even a ONE-model server answers the 404
// `_unknown_model` names the value with (`serve/handler.py:1059-1070`, Python's
// `str()` of it). It never reaches `await_generation_name`: a model literally
// named "5" must not serve `"model": 5`.

/// A server whose engines are up, built from concrete [`FakeBackend`]s so a test
/// can read back that the engine was asked for nothing.
async fn raised_fake(models: &[&str], engines: &[Arc<FakeBackend>]) -> TestServer {
    let backends: Vec<Arc<dyn ReplicaBackend>> = engines
        .iter()
        .map(|engine| Arc::clone(engine) as Arc<dyn ReplicaBackend>)
        .collect();
    let server = TestServer::start(models, backends).await.expect("server");
    server.raise().await.expect("the engines start");
    server
}

/// The `_unknown_model` body naming `name` (`serve/handler.py:1006-1019`).
fn unknown_model(name: &str) -> Value {
    json!({"error": {
        "message": format!("The model '{name}' does not exist"),
        "type": "invalid_request_error",
        "param": "model",
        "code": "model_not_found",
    }})
}

/// A `model` of `5` is not a name, so even a one-model server answers the 404
/// naming it - and the engine is asked for nothing.
#[tokio::test]
async fn a_chat_naming_a_non_string_model_is_the_model_404_on_a_one_model_server() {
    let engine = Arc::new(FakeBackend::builder("A").build());
    let server = raised_fake(&["A"], &[Arc::clone(&engine)]).await;
    let (status, body) = server
        .post(
            "/v1/chat/completions",
            json!({"model": 5, "messages": [{"role": "user", "content": "hi"}]}),
        )
        .await;
    assert_eq!(status, 404, "{body}: `\"model\": 5` is a 404, not the shown model");
    assert_eq!(body, unknown_model("5"), "the 404 names Python's `str(5)`");
    assert!(engine.last_request().is_none(), "the engine is asked for nothing");
}

/// The same on an unmounted route that runs `post_unmounted` (`/v1/embeddings`):
/// the model resolves before the family 501, so a non-string name is the model
/// 404 and not the 501.
#[tokio::test]
async fn an_unmounted_route_naming_a_non_string_model_is_the_model_404() {
    let engine = Arc::new(FakeBackend::builder("A").build());
    let server = raised_fake(&["A"], &[Arc::clone(&engine)]).await;
    let (status, body) = server.post("/v1/embeddings", json!({"model": 5, "input": "x"})).await;
    assert_eq!(status, 404, "{body}: the model resolves before the family 501");
    assert_eq!(body, unknown_model("5"), "the 404 names Python's `str(5)`");
    assert!(engine.last_request().is_none(), "the engine is asked for nothing");
}

/// A two-model server where one model is literally named "5": the string `"5"`
/// resolves to it, but the number `5` is not a name and stays the 404 - the
/// model named "5" is never asked to serve `"model": 5`.
#[tokio::test]
async fn a_model_named_five_does_not_serve_a_numeric_five() {
    let a = Arc::new(FakeBackend::builder("A").build());
    let five = Arc::new(FakeBackend::builder("5").build());
    let server = raised_fake(&["A", "5"], &[Arc::clone(&a), Arc::clone(&five)]).await;

    let (status, body) = server
        .post(
            "/v1/chat/completions",
            json!({"model": 5, "messages": [{"role": "user", "content": "hi"}]}),
        )
        .await;
    assert_eq!(status, 404, "{body}: the number `5` is not a name");
    assert_eq!(body, unknown_model("5"), "the 404 names Python's `str(5)`");
    assert!(five.last_request().is_none(), "the model named \"5\" is not asked");

    let (status, body) = server
        .post(
            "/v1/chat/completions",
            json!({"model": "5", "messages": [{"role": "user", "content": "hi"}]}),
        )
        .await;
    assert_eq!(status, 200, "{body}: the string \"5\" names the model");
    assert_eq!(body["model"], "5", "the reply names the model it served");
}
