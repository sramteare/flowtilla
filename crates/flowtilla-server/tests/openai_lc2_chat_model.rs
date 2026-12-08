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
