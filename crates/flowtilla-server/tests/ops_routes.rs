//! `POST /v1/trace` over HTTP: the shown model's flight-recorder dump,
//! driven through the real router actor and the real axum app.
//!
//! Requests run in-process through axum's tower `oneshot` (reqwest is
//! banned here); `TestServer` binds 127.0.0.1:0 for its `url()`.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::fake::{FakeBackend, FakeTrace};
use flowtilla_engine::outcome::EngineError;
use flowtilla_router::api::ReplicaBackend;
use flowtilla_server::testing::TestServer;
use serde_json::json;

const NO_TRACE: &str = "this engine cannot dump a trace";
const TRACE_TIMEOUT: &str = "the engine did not answer the TRACE command";
const NOT_RUNNING: &str = "the engine is not running";
const TRACE_REFUSED: &str = "the engine refused the trace dump";

fn trace_engine(answer: FakeTrace) -> Arc<FakeBackend> {
    Arc::new(FakeBackend::builder("basalt").trace(answer).build())
}

/// A server with one raised model whose engine answers `trace` as scripted.
async fn raised_trace(answer: FakeTrace) -> TestServer {
    let engine = trace_engine(answer);
    let server = TestServer::start_with(
        &["basalt"],
        vec![Arc::clone(&engine) as Arc<dyn ReplicaBackend>],
        |_| {},
    )
    .await
    .expect("the server starts");
    server.raise().await.expect("the engine starts");
    server
}

#[tokio::test]
async fn trace_answers_the_dump_path() {
    let server = raised_trace(FakeTrace::Path("/trace/dump.bin".to_string())).await;
    let (status, body) = server.post("/v1/trace", json!({})).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body, json!({"path": "/trace/dump.bin"}), "{body}");
}

#[tokio::test]
async fn trace_unset_answers_the_engine_without_trace_409() {
    let engine = Arc::new(FakeBackend::builder("basalt").build());
    let server = TestServer::start_with(
        &["basalt"],
        vec![Arc::clone(&engine) as Arc<dyn ReplicaBackend>],
        |_| {},
    )
    .await
    .expect("the server starts");
    server.raise().await.expect("the engine starts");
    let (status, body) = server.post("/v1/trace", json!({})).await;
    assert_eq!(status, 409, "{body}");
    assert_eq!(body["error"]["type"], "server_error", "{body}");
    assert_eq!(body["error"]["message"], NO_TRACE, "{body}");
}

#[tokio::test]
async fn trace_refusal_carries_the_engines_text() {
    let server = raised_trace(FakeTrace::Refused("the ring is empty".to_string())).await;
    let (status, body) = server.post("/v1/trace", json!({})).await;
    assert_eq!(status, 409, "{body}");
    assert_eq!(body["error"]["type"], "server_error", "{body}");
    assert_eq!(body["error"]["message"], "the ring is empty", "{body}");
}

#[tokio::test]
async fn trace_empty_refusal_answers_the_default_409() {
    for refusal in ["", "  "] {
        let server = raised_trace(FakeTrace::Refused(refusal.to_string())).await;
        let (status, body) = server.post("/v1/trace", json!({})).await;
        assert_eq!(status, 409, "refusal {refusal:?}: {body}");
        assert_eq!(body["error"]["type"], "server_error", "{body}");
        assert_eq!(body["error"]["message"], TRACE_REFUSED, "refusal {refusal:?}: {body}");
    }
}

#[tokio::test]
async fn trace_busy_answers_500_with_the_error_text() {
    let server = raised_trace(FakeTrace::Error(EngineError::Busy)).await;
    let (status, body) = server.post("/v1/trace", json!({})).await;
    assert_eq!(status, 500, "{body}");
    assert_eq!(body["error"]["type"], "server_error", "{body}");
    assert_eq!(body["error"]["message"], "the engine is busy", "{body}");
}

#[tokio::test]
async fn trace_engine_timed_out_answers_504() {
    let server = raised_trace(FakeTrace::Error(EngineError::TimedOut {
        op: "trace",
        after_s: 15,
    }))
    .await;
    let (status, body) = server.post("/v1/trace", json!({})).await;
    assert_eq!(status, 504, "{body}");
    assert_eq!(body["error"]["type"], "server_error", "{body}");
    assert_eq!(body["error"]["message"], TRACE_TIMEOUT, "{body}");
}

#[tokio::test]
async fn trace_hang_answers_504_on_the_route_timeout() {
    let engine = trace_engine(FakeTrace::Hang);
    let server = TestServer::start_with(
        &["basalt"],
        vec![Arc::clone(&engine) as Arc<dyn ReplicaBackend>],
        |cfg| {
            cfg.trace_timeout = Duration::from_millis(200);
        },
    )
    .await
    .expect("the server starts");
    server.raise().await.expect("the engine starts");
    // Test-side bound: if the route drops its timeout the request must fail
    // here, not hang the suite.
    let (status, body) = tokio::time::timeout(Duration::from_secs(5), server.post("/v1/trace", json!({})))
        .await
        .expect("the route answers within the test bound");
    assert_eq!(status, 504, "{body}");
    assert_eq!(body["error"]["type"], "server_error", "{body}");
    assert_eq!(body["error"]["message"], TRACE_TIMEOUT, "{body}");
}

#[tokio::test]
async fn trace_with_no_engine_up_answers_503() {
    // Scripted `Path`, but never raised: the fake's alive() check answers
    // Died, which the route answers as the engine-not-running 503.
    let engine = trace_engine(FakeTrace::Path("/trace/dump.bin".to_string()));
    let server = TestServer::start_with(
        &["basalt"],
        vec![Arc::clone(&engine) as Arc<dyn ReplicaBackend>],
        |_| {},
    )
    .await
    .expect("the server starts");
    let (status, body) = server.post("/v1/trace", json!({})).await;
    assert_eq!(status, 503, "{body}");
    assert_eq!(body["error"]["type"], "server_error", "{body}");
    assert_eq!(body["error"]["message"], NOT_RUNNING, "{body}");
}

#[tokio::test]
async fn trace_with_shown_model_but_no_backend_answers_503() {
    // A resident shown model with no backend registered (`Vec::new()`):
    // the view names a replica, but the router holds no backend for it.
    let server = TestServer::start(&["basalt"], Vec::new())
        .await
        .expect("the server starts");
    let (status, body) = server.post("/v1/trace", json!({})).await;
    assert_eq!(status, 503, "{body}");
    assert_eq!(body["error"]["type"], "server_error", "{body}");
    assert_eq!(body["error"]["message"], NOT_RUNNING, "{body}");
}

#[tokio::test]
async fn trace_bad_control_body_is_the_400() {
    let server = TestServer::start(&["basalt"], Vec::new())
        .await
        .expect("the server starts");
    // Unparsable: the decoder's own text, as the other control routes.
    let (status, body) = server.post_json("/v1/trace", b"{bad".to_vec(), &[]).await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(body["error"]["type"], "invalid_request_error", "{body}");
    let decoder_text = serde_json::from_str::<serde_json::Value>("{bad")
        .unwrap_err()
        .to_string();
    assert_eq!(body["error"]["message"], decoder_text, "{body}");
    // A JSON array: the non-object answer.
    let (status, body) = server.post_json("/v1/trace", b"[]".to_vec(), &[]).await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(
        body,
        json!({"error": {"type": "invalid_request_error", "message": "send a JSON object"}}),
        "{body}"
    );
}

#[tokio::test]
async fn the_trace_route_is_control_gated() {
    let server = TestServer::start(&["basalt"], Vec::new())
        .await
        .expect("the server starts");
    // A non-JSON body: the own-page check's 415, before the body is read.
    let (status, _body) = server
        .post_json("/v1/trace", b"{}".to_vec(), &[("content-type", "text/plain")])
        .await;
    assert_eq!(status, 415);
    // A foreign page, no key: the `/v1/` page check (`foreign_page`) 403.
    let (status, body) = server
        .post_json("/v1/trace", b"{}".to_vec(), &[("origin", "http://evil.example.com")])
        .await;
    assert_eq!(status, 403, "{body}");
    assert_eq!(body["error"]["type"], "forbidden", "{body}");
    assert_eq!(
        body["error"]["message"],
        "web pages of http://evil.example.com may not use this server without an API key; \
         start the server with --api-key KEY, or add the page's host with \
         --allowed-host (or its origin with --cors-origin)",
        "{body}"
    );
}

#[tokio::test]
async fn the_trace_route_asks_the_key() {
    let server = TestServer::start_with(&["basalt"], Vec::new(), |cfg| {
        cfg.api_key = "s3cret".to_string();
    })
    .await
    .expect("the server starts");
    // No key: the 401, before any other check.
    let (status, _body) = server.post("/v1/trace", json!({})).await;
    assert_eq!(status, 401);
    // A wrong key: still the 401.
    let (status, _body) = server
        .post_json("/v1/trace", b"{}".to_vec(), &[("authorization", "Bearer wrong")])
        .await;
    assert_eq!(status, 401);
    // The right key but a foreign page: with a key the `/v1/` page check
    // is skipped and the own-page check answers, with its own 403 text.
    let (status, body) = server
        .post_json(
            "/v1/trace",
            b"{}".to_vec(),
            &[
                ("authorization", "Bearer s3cret"),
                ("origin", "http://evil.example.com"),
            ],
        )
        .await;
    assert_eq!(status, 403, "{body}");
    assert_eq!(
        body,
        json!({"error": {"message": "a trace dump can be written only from the server's own page"}}),
        "{body}"
    );
}

#[tokio::test]
async fn a_get_on_the_trace_is_not_200() {
    let server = TestServer::start(&["basalt"], Vec::new())
        .await
        .expect("the server starts");
    let (status, _body) = server.get_json("/v1/trace").await;
    assert_ne!(status, 200);
    assert_eq!(status, 404);
}
