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
use flowtilla_engine::fake_api::Gate;
use flowtilla_engine::outcome::EngineError;
use flowtilla_router::api::ReplicaBackend;
use flowtilla_server::testing::TestServer;
use futures_util::StreamExt;
use serde_json::json;

const BAD_RESERVE: &str = "reserve_mib: a whole number of MiB (0 or more), or null for the start's";
const NO_VRAM: &str = "this engine cannot resize its VRAM use";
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

// -------------------------------------------------------------- POST /v1/vram ----

async fn wait_for(mut cond: impl FnMut() -> bool) -> bool {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while tokio::time::Instant::now() < deadline {
        if cond() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    false
}

/// A raw POST, body unread as JSON: pins Python's `json.dumps` spacing and
/// key order, which the parsed `post` helpers cannot see.
async fn raw_post(server: &TestServer, path: &str, body: &str) -> (u16, String) {
    let req = server.build_post(path, body.as_bytes().to_vec(), &[]);
    let response = server.response(req).await;
    let status = response.status().as_u16();
    let mut bytes = Vec::new();
    let mut stream = response.into_body().into_data_stream();
    while let Some(chunk) = stream.next().await {
        bytes.extend_from_slice(&chunk.expect("the body chunk reads"));
    }
    (status, String::from_utf8(bytes).expect("the body is UTF-8"))
}

fn vram_backend(name: &str) -> Arc<FakeBackend> {
    Arc::new(FakeBackend::builder(name).can_vram(true).build())
}

/// One raised model whose engine can resize its VRAM reserve.
async fn vram_server() -> (TestServer, Arc<FakeBackend>) {
    let engine = vram_backend("basalt");
    let server = TestServer::start_with(
        &["basalt"],
        vec![Arc::clone(&engine) as Arc<dyn ReplicaBackend>],
        |_| {},
    )
    .await
    .expect("the server starts");
    server.raise().await.expect("the engine starts");
    (server, engine)
}

#[tokio::test]
async fn vram_of_an_idle_loaded_model_is_ok_and_reaches_the_engine() {
    let (server, engine) = vram_server().await;
    let (status, body) = raw_post(&server, "/v1/vram", r#"{"reserve_mib": 768}"#).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body, r#"{"status": "ok", "reserve_mib": 768}"#, "{body}");
    assert!(
        wait_for(|| engine.vram_reserve_applied() == Some(Some(768))).await,
        "the reserve never reached the engine: {:?}",
        engine.vram_reserve_applied()
    );
    assert_eq!(engine.vram_calls(), 1);
}

#[tokio::test]
async fn vram_zero_is_accepted() {
    let (server, engine) = vram_server().await;
    let (status, body) = server.post("/v1/vram", json!({"reserve_mib": 0})).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body, json!({"status": "ok", "reserve_mib": 0}), "{body}");
    assert!(wait_for(|| engine.vram_reserve_applied() == Some(Some(0))).await);
}

#[tokio::test]
async fn vram_null_and_absent_send_the_bare_reserve() {
    let (server, engine) = vram_server().await;
    for (body, calls) in [(json!({"reserve_mib": null}), 1), (json!({}), 2)] {
        let (status, answer) = server.post("/v1/vram", body).await;
        assert_eq!(status, 200, "{answer}");
        assert_eq!(answer, json!({"status": "ok", "reserve_mib": null}), "{answer}");
        assert!(
            wait_for(|| engine.vram_reserve_applied() == Some(None) && engine.vram_calls() == calls).await,
            "call {calls} never reached the engine as a bare reserve: {:?}",
            engine.vram_reserve_applied()
        );
    }
}

#[tokio::test]
async fn vram_of_a_cold_model_is_not_loaded_with_the_note() {
    let engine = vram_backend("basalt");
    let server = TestServer::start_cold_with(&["basalt"], vec![engine as Arc<dyn ReplicaBackend>], |_| {})
        .await
        .expect("the server starts");
    let (status, body) = raw_post(&server, "/v1/vram", r#"{"reserve_mib": 896}"#).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        body, r#"{"status": "not loaded", "reserve_mib": 896, "note": "applied when the model loads"}"#,
        "{body}"
    );
}

#[tokio::test]
async fn vram_of_an_asleep_model_is_asleep_with_the_note() {
    let engine = Arc::new(FakeBackend::builder("basalt").can_vram(true).can_sleep(true).build());
    let server = TestServer::start_with(
        &["basalt"],
        vec![Arc::clone(&engine) as Arc<dyn ReplicaBackend>],
        |_| {},
    )
    .await
    .expect("the server starts");
    server.raise().await.expect("the engine starts");
    let (status, body) = server.post("/sleep", json!({})).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["status"], "asleep", "{body}");
    let (status, body) = raw_post(&server, "/v1/vram", r#"{"reserve_mib": 448}"#).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        body, r#"{"status": "asleep", "reserve_mib": 448, "note": "applied when the model wakes"}"#,
        "{body}"
    );
    assert_eq!(engine.vram_calls(), 0, "an asleep reserve is kept, not applied");
}

#[tokio::test]
async fn vram_while_busy_is_pending_and_the_second_replaces_it() {
    let gate = Gate::new();
    let engine = Arc::new(
        FakeBackend::builder("A")
            .can_vram(true)
            .gate_generate(Arc::clone(&gate))
            .build(),
    );
    let server = TestServer::start_with(&["A"], vec![Arc::clone(&engine) as Arc<dyn ReplicaBackend>], |cfg| {
        cfg.queue_beat = Duration::from_secs(1);
    })
    .await
    .expect("the server starts");
    server.raise().await.expect("the engine starts");
    let driver = server.driver();
    let held = tokio::spawn(async move {
        driver
            .post(
                "/v1/chat/completions",
                json!({"model": "A", "messages": [{"role": "user", "content": "hi"}]}),
            )
            .await
    });
    assert!(
        wait_for(|| engine.generating() == 1).await,
        "the request never reached the engine"
    );
    let (status, body) = raw_post(&server, "/v1/vram", r#"{"reserve_mib": 512}"#).await;
    assert_eq!(status, 202, "{body}");
    assert_eq!(
        body, r#"{"status": "pending", "reserve_mib": 512, "replaced": false}"#,
        "{body}"
    );
    let (status, body) = raw_post(&server, "/v1/vram", r#"{"reserve_mib": 1024}"#).await;
    assert_eq!(status, 202, "{body}");
    assert_eq!(
        body, r#"{"status": "pending", "reserve_mib": 1024, "replaced": true}"#,
        "{body}"
    );
    assert_eq!(engine.vram_calls(), 0, "a queued reserve is not applied while busy");
    gate.release();
    let (held_status, _held_body) = tokio::time::timeout(Duration::from_secs(10), held)
        .await
        .expect("the held request finishes")
        .expect("the held request task joins");
    assert_eq!(held_status, 200);
    assert!(
        wait_for(|| engine.vram_calls() == 1 && engine.vram_reserve_applied() == Some(Some(1024))).await,
        "exactly the second reserve must land, once: calls={} applied={:?}",
        engine.vram_calls(),
        engine.vram_reserve_applied()
    );
}

#[tokio::test]
async fn vram_bad_reserves_are_a_400_with_the_python_sentence() {
    let (server, _engine) = vram_server().await;
    for bad in [
        json!({"reserve_mib": true}),
        json!({"reserve_mib": 1.5}),
        json!({"reserve_mib": "512"}),
        json!({"reserve_mib": -1}),
    ] {
        let (status, body) = server.post("/v1/vram", bad.clone()).await;
        assert_eq!(status, 400, "{bad}: {body}");
        assert_eq!(body["error"]["type"], "invalid_request_error", "{bad}: {body}");
        assert_eq!(body["error"]["message"], BAD_RESERVE, "{bad}: {body}");
    }
    // 2^64: a whole number, but too large for a u64.
    let (status, body) = server
        .post_json("/v1/vram", br#"{"reserve_mib": 18446744073709551616}"#.to_vec(), &[])
        .await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(body["error"]["type"], "invalid_request_error", "{body}");
    assert_eq!(body["error"]["message"], BAD_RESERVE, "{body}");
}

#[tokio::test]
async fn vram_of_an_engine_without_the_capability_is_a_400_and_sends_nothing() {
    let engine = Arc::new(FakeBackend::builder("basalt").build());
    let server = TestServer::start_with(
        &["basalt"],
        vec![Arc::clone(&engine) as Arc<dyn ReplicaBackend>],
        |_| {},
    )
    .await
    .expect("the server starts");
    server.raise().await.expect("the engine starts");
    let (status, body) = server.post("/v1/vram", json!({"reserve_mib": 2048})).await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(body["error"]["type"], "invalid_request_error", "{body}");
    assert_eq!(body["error"]["message"], NO_VRAM, "{body}");
    assert_eq!(engine.vram_calls(), 0, "nothing was commanded");
}

#[tokio::test]
async fn the_vram_route_is_control_gated() {
    let server = TestServer::start_with(&["basalt"], Vec::new(), |cfg| {
        cfg.api_key = "s3cret".to_string();
    })
    .await
    .expect("the server starts");
    let (status, _body) = server.post("/v1/vram", json!({"reserve_mib": 512})).await;
    assert_eq!(status, 401);
    let (status, body) = server
        .post_json(
            "/v1/vram",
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
        json!({"error": {"message": "the VRAM reserve can be changed only from the server's own page"}}),
        "{body}"
    );
    let server = TestServer::start(&["basalt"], Vec::new())
        .await
        .expect("the server starts");
    let (status, _body) = server.get_json("/v1/vram").await;
    assert_ne!(status, 200);
    assert_eq!(status, 404);
}

#[tokio::test]
async fn vram_with_two_loaded_models_answers_rows_shown_first() {
    let a = vram_backend("A");
    let b = vram_backend("B");
    let server = TestServer::start_with(
        &["A", "B"],
        vec![
            Arc::clone(&a) as Arc<dyn ReplicaBackend>,
            Arc::clone(&b) as Arc<dyn ReplicaBackend>,
        ],
        |cfg| {
            cfg.co_resident = true;
            cfg.control_wait = Duration::from_secs(5);
        },
    )
    .await
    .expect("the server starts");
    server.raise().await.expect("the engines start");
    let (status, body) = server.post("/v1/vram", json!({"reserve_mib": 640})).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["status"], "ok", "{body}");
    assert_eq!(body["reserve_mib"], 640, "{body}");
    // The shown model (the last registered, B) answers first.
    assert_eq!(
        body["models"],
        json!([
            {"model": "B", "status": "ok", "reserve_mib": 640},
            {"model": "A", "status": "ok", "reserve_mib": 640}
        ]),
        "{body}"
    );
    assert!(wait_for(|| a.vram_reserve_applied() == Some(Some(640))).await);
    assert!(wait_for(|| b.vram_reserve_applied() == Some(Some(640))).await);
}

#[tokio::test]
async fn vram_with_no_backend_on_view_skips_the_capability_question() {
    // Resident shown model, no backend registered: the view names a
    // replica but the router holds no backend, so the check is skipped
    // and the reserve is commanded (the router answers ok).
    let server = TestServer::start(&["basalt"], Vec::new())
        .await
        .expect("the server starts");
    let (status, body) = server.post("/v1/vram", json!({"reserve_mib": 256})).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body, json!({"status": "ok", "reserve_mib": 256}), "{body}");
}

#[tokio::test]
async fn vram_bad_control_body_is_the_400() {
    let (server, _engine) = vram_server().await;
    let (status, body) = server.post_json("/v1/vram", b"[]".to_vec(), &[]).await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(
        body,
        json!({"error": {"type": "invalid_request_error", "message": "send a JSON object"}}),
        "{body}"
    );
}

#[tokio::test]
async fn vram_ignores_extra_fields() {
    let (server, engine) = vram_server().await;
    let (status, body) = server.post("/v1/vram", json!({"reserve_mib": 384, "other": "x"})).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body, json!({"status": "ok", "reserve_mib": 384}), "{body}");
    assert!(wait_for(|| engine.vram_reserve_applied() == Some(Some(384))).await);
}

#[tokio::test]
async fn vram_row_of_an_incapable_model_is_an_error_row() {
    // The shown model is the last registered (B), so the incapable engine
    // is the non-shown A: the shown pre-check passes and A's row is the
    // error row instead.
    let a = Arc::new(FakeBackend::builder("A").build());
    let b = vram_backend("B");
    let server = TestServer::start_with(
        &["A", "B"],
        vec![
            Arc::clone(&a) as Arc<dyn ReplicaBackend>,
            Arc::clone(&b) as Arc<dyn ReplicaBackend>,
        ],
        |cfg| {
            cfg.co_resident = true;
            cfg.control_wait = Duration::from_secs(5);
        },
    )
    .await
    .expect("the server starts");
    server.raise().await.expect("the engines start");
    let (status, body) = server.post("/v1/vram", json!({"reserve_mib": 320})).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["status"], "ok", "{body}");
    assert_eq!(
        body["models"],
        json!([
            {"model": "B", "status": "ok", "reserve_mib": 320},
            {"model": "A", "status": "error", "error": NO_VRAM}
        ]),
        "{body}"
    );
    assert!(wait_for(|| b.vram_reserve_applied() == Some(Some(320))).await);
    assert_eq!(a.vram_calls(), 0, "incapable model is not applied");
}

#[tokio::test]
async fn vram_incapable_busy_co_resident_is_error_and_not_held() {
    let gate = Gate::new();
    // A is incapable; B is busy generating (shown, last registered).
    let a = Arc::new(FakeBackend::builder("A").build());
    let b = Arc::new(
        FakeBackend::builder("B")
            .can_vram(true)
            .gate_generate(Arc::clone(&gate))
            .build(),
    );
    let server = TestServer::start_with(
        &["A", "B"],
        vec![
            Arc::clone(&a) as Arc<dyn ReplicaBackend>,
            Arc::clone(&b) as Arc<dyn ReplicaBackend>,
        ],
        |cfg| {
            cfg.co_resident = true;
            cfg.control_wait = Duration::from_secs(5);
            cfg.queue_beat = Duration::from_secs(1);
        },
    )
    .await
    .expect("the server starts");
    server.raise().await.expect("the engines start");
    let driver = server.driver();
    let held = tokio::spawn(async move {
        driver
            .post(
                "/v1/chat/completions",
                json!({"model": "B", "messages": [{"role": "user", "content": "hi"}]}),
            )
            .await
    });
    assert!(
        wait_for(|| b.generating() == 1).await,
        "B request never reached the engine"
    );
    let (status, body) = server.post("/v1/vram", json!({"reserve_mib": 320})).await;
    assert_eq!(status, 202, "{body}");
    assert_eq!(body["status"], "pending", "{body}");
    assert_eq!(
        body["models"],
        json!([
            {"model": "B", "status": "pending", "reserve_mib": 320, "replaced": false},
            {"model": "A", "status": "error", "error": NO_VRAM}
        ]),
        "{body}"
    );
    assert_eq!(a.vram_calls(), 0);
    // A's next request is not held by the incapable model's skip.
    let (status, _body) = tokio::time::timeout(
        Duration::from_secs(10),
        server.driver().post(
            "/v1/chat/completions",
            json!({"model": "A", "messages": [{"role": "user", "content": "hi"}]}),
        ),
    )
    .await
    .expect("A request answers");
    assert_eq!(status, 200);
    gate.release();
    let (held_status, _) = tokio::time::timeout(Duration::from_secs(10), held)
        .await
        .expect("held joins")
        .expect("held joins");
    assert_eq!(held_status, 200);
    assert!(wait_for(|| b.vram_reserve_applied() == Some(Some(320))).await);
    assert_eq!(a.vram_calls(), 0, "incapable model saw no vram call");
}

#[tokio::test]
async fn vram_co_resident_busy_other_pending_and_third_not_held() {
    let gate = Gate::new();
    let a = vram_backend("A");
    let b = Arc::new(
        FakeBackend::builder("B")
            .can_vram(true)
            .gate_generate(Arc::clone(&gate))
            .build(),
    );
    let c = vram_backend("C");
    let server = TestServer::start_with(
        &["A", "B", "C"],
        vec![
            Arc::clone(&a) as Arc<dyn ReplicaBackend>,
            Arc::clone(&b) as Arc<dyn ReplicaBackend>,
            Arc::clone(&c) as Arc<dyn ReplicaBackend>,
        ],
        |cfg| {
            cfg.co_resident = true;
            cfg.control_wait = Duration::from_secs(5);
            cfg.queue_beat = Duration::from_secs(1);
        },
    )
    .await
    .expect("the server starts");
    server.raise().await.expect("the engines start");
    let driver = server.driver();
    let held = tokio::spawn(async move {
        driver
            .post(
                "/v1/chat/completions",
                json!({"model": "B", "messages": [{"role": "user", "content": "hi"}]}),
            )
            .await
    });
    assert!(wait_for(|| b.generating() == 1).await);
    let (status, body) = server.post("/v1/vram", json!({"reserve_mib": 512})).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["status"], "ok", "{body}");
    let rows: Vec<_> = body["models"]
        .as_array()
        .expect("rows")
        .iter()
        .map(|r| {
            (
                r["model"].as_str().unwrap_or("").to_string(),
                r["status"].as_str().unwrap_or("").to_string(),
            )
        })
        .collect();
    assert!(rows.contains(&("B".to_string(), "pending".to_string())), "{rows:?}");
    assert!(rows.contains(&("A".to_string(), "ok".to_string())), "{rows:?}");
    let (status, _) = tokio::time::timeout(
        Duration::from_secs(10),
        server.driver().post(
            "/v1/chat/completions",
            json!({"model": "A", "messages": [{"role": "user", "content": "hi"}]}),
        ),
    )
    .await
    .expect("A answers");
    assert_eq!(status, 200);
    gate.release();
    let (held_status, _) = tokio::time::timeout(Duration::from_secs(10), held)
        .await
        .expect("held")
        .expect("held");
    assert_eq!(held_status, 200);
    assert!(wait_for(|| b.vram_reserve_applied() == Some(Some(512))).await);
}

#[tokio::test]
async fn a_request_arriving_while_a_resize_is_pending_waits_for_the_apply() {
    let gate = Gate::new();
    let engine = Arc::new(
        FakeBackend::builder("A")
            .can_vram(true)
            .gate_generate(Arc::clone(&gate))
            .build(),
    );
    let server = TestServer::start_with(&["A"], vec![Arc::clone(&engine) as Arc<dyn ReplicaBackend>], |cfg| {
        cfg.queue_beat = Duration::from_secs(1);
        cfg.control_wait = Duration::from_secs(5);
    })
    .await
    .expect("the server starts");
    server.raise().await.expect("the engine starts");
    let driver = server.driver();
    let first = tokio::spawn(async move {
        driver
            .post(
                "/v1/chat/completions",
                json!({"model": "A", "messages": [{"role": "user", "content": "hi"}]}),
            )
            .await
    });
    assert!(wait_for(|| engine.generating() == 1).await);
    let (status, body) = server.post("/v1/vram", json!({"reserve_mib": 512})).await;
    assert_eq!(status, 202, "{body}");
    let second = tokio::spawn(async move {
        server
            .driver()
            .post(
                "/v1/chat/completions",
                json!({"model": "A", "messages": [{"role": "user", "content": "again"}]}),
            )
            .await
    });
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(
        !second.is_finished(),
        "second request must wait while the resize is pending"
    );
    assert_eq!(engine.vram_calls(), 0);
    gate.release();
    let (status, _) = tokio::time::timeout(Duration::from_secs(10), first)
        .await
        .expect("first")
        .expect("first");
    assert_eq!(status, 200);
    let (status, _) = tokio::time::timeout(Duration::from_secs(10), second)
        .await
        .expect("second")
        .expect("second");
    assert_eq!(status, 200);
    assert_eq!(
        engine.vram_reserve_applied(),
        Some(Some(512)),
        "resize applied before the second request completed"
    );
}

// ---------------------------------------------------------- POST /v1/answer_now ----

/// A gated chat request held running in the engine: the request that the
/// answer_now tests steer. The gate keeps it inside the engine, so its
/// entry stands in `prompt` and its `GenRequest` is recorded by the fake.
async fn gated_chat_server() -> (TestServer, Arc<FakeBackend>, Arc<Gate>) {
    let gate = Gate::new();
    let engine = Arc::new(FakeBackend::builder("A").gate_generate(Arc::clone(&gate)).build());
    let server = TestServer::start_with(&["A"], vec![Arc::clone(&engine) as Arc<dyn ReplicaBackend>], |cfg| {
        cfg.queue_beat = Duration::from_secs(1);
    })
    .await
    .expect("the server starts");
    server.raise().await.expect("the engine starts");
    (server, engine, gate)
}

#[tokio::test]
async fn answer_now_steers_a_held_request_by_id_session_and_client_id() {
    let (server, engine, gate) = gated_chat_server().await;
    let driver = server.driver();
    let held = tokio::spawn(async move {
        driver
            .post_json(
                "/v1/chat/completions",
                json!({"model": "A", "messages": [{"role": "user", "content": "hi"}]})
                    .to_string()
                    .into_bytes(),
                &[("x-session-id", "sess-1"), ("x-client-request-id", "client-9")],
            )
            .await
    });
    assert!(
        wait_for(|| engine.generating() == 1).await,
        "the request never reached the engine"
    );
    // By session header: the reply names the request's own id and state.
    let (status, body) = server
        .post_json("/v1/answer_now", b"{}".to_vec(), &[("x-session-id", "sess-1")])
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["object"], "answer_now", "{body}");
    assert_eq!(body["state"], "prompt", "{body}");
    let id = body["request_id"].as_str().expect("the id").to_string();
    assert!(id.starts_with("chatcmpl-"), "{id}");
    // By id, with a bogus body session_id: the id names it, the session
    // is not consulted.
    let (status, body) = server
        .post("/v1/answer_now", json!({"request_id": id, "session_id": "bogus"}))
        .await;
    assert_eq!(
        (status, body["request_id"].as_str()),
        (200, Some(id.as_str())),
        "{body}"
    );
    // By body session_id, headers first falling through to the body.
    let (status, body) = server.post("/v1/answer_now", json!({"session_id": "sess-1"})).await;
    assert_eq!(
        (status, body["request_id"].as_str()),
        (200, Some(id.as_str())),
        "{body}"
    );
    // By the client's x-client-request-id.
    let (status, body) = server.post("/v1/answer_now", json!({"request_id": "client-9"})).await;
    assert_eq!(
        (status, body["request_id"].as_str()),
        (200, Some(id.as_str())),
        "{body}"
    );
    // The 200 set the flag the fake saw on the request it accepted.
    let accepted = engine.last_request().expect("the fake recorded the request");
    assert!(
        accepted
            .answer_now
            .as_ref()
            .is_some_and(flowtilla_engine::generate::AnswerNow::is_set),
        "the flag was not set"
    );
    // The exact 200 bytes: Python's json.dumps spacing and key order.
    let (status, raw) = raw_post(&server, "/v1/answer_now", &format!(r#"{{"request_id": "{id}"}}"#)).await;
    assert_eq!(status, 200);
    assert_eq!(
        raw,
        format!(r#"{{"object": "answer_now", "request_id": "{id}", "state": "prompt"}}"#),
        "{raw}"
    );
    gate.release();
    let (held_status, _held_body) = tokio::time::timeout(Duration::from_secs(10), held)
        .await
        .expect("the held request finishes")
        .expect("the held request task joins");
    assert_eq!(held_status, 200);
    // After it ends: finished, not live, not unknown.
    let (status, body) = server.post("/v1/answer_now", json!({"request_id": id})).await;
    assert_eq!(status, 409, "{body}");
    assert_eq!(body["error"]["type"], "invalid_request_error", "{body}");
    assert_eq!(body["error"]["code"], "not_thinking", "{body}");
    assert_eq!(body["error"]["message"], format!("request {id} has finished"), "{body}");
    assert_eq!(body["error"]["state"], "finished", "{body}");
    // An unknown id is a 404, and a non-string id and no target are 400s.
    let (status, body) = server
        .post("/v1/answer_now", json!({"request_id": "chatcmpl-nope"}))
        .await;
    assert_eq!(status, 404, "{body}");
    assert_eq!(body["error"]["type"], "not_found_error", "{body}");
    assert_eq!(body["error"]["code"], "unknown_request", "{body}");
    let (status, body) = server.post("/v1/answer_now", json!({"request_id": 42})).await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(body["error"]["message"], "request_id: a string", "{body}");
    let (status, body) = server.post("/v1/answer_now", json!({})).await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(body["error"]["code"], "no_target", "{body}");
}

#[tokio::test]
async fn answer_now_answers_queued_for_a_request_behind_a_busy_replica() {
    // Model B's request cannot be granted while A holds the replica on a
    // gated engine: it must answer as `queued` before any grant, which
    // only an entry opened before the join can do.
    let gate = Gate::new();
    let a = Arc::new(FakeBackend::builder("A").gate_generate(Arc::clone(&gate)).build());
    let b = Arc::new(FakeBackend::builder("B").build());
    let server = TestServer::start_with(
        &["A", "B"],
        vec![
            Arc::clone(&a) as Arc<dyn ReplicaBackend>,
            Arc::clone(&b) as Arc<dyn ReplicaBackend>,
        ],
        |cfg| {
            cfg.queue_beat = Duration::from_secs(1);
        },
    )
    .await
    .expect("the server starts");
    server.raise().await.expect("the engines start");
    let driver = server.driver();
    let first = tokio::spawn(async move {
        driver
            .post(
                "/v1/chat/completions",
                json!({"model": "A", "messages": [{"role": "user", "content": "first"}]}),
            )
            .await
    });
    assert!(
        wait_for(|| a.generating() == 1).await,
        "the first request never reached the engine"
    );
    let driver = server.driver();
    let second = tokio::spawn(async move {
        driver
            .post_json(
                "/v1/chat/completions",
                json!({"model": "B", "messages": [{"role": "user", "content": "second"}]})
                    .to_string()
                    .into_bytes(),
                &[("x-session-id", "sess-b")],
            )
            .await
    });
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    let mut queued = None;
    while tokio::time::Instant::now() < deadline {
        let (status, body) = server
            .post_json("/v1/answer_now", b"{}".to_vec(), &[("x-session-id", "sess-b")])
            .await;
        if status == 200 && body["state"] == "queued" {
            queued = Some(body["request_id"].as_str().expect("the id").to_string());
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(queued.is_some(), "the queued request never answered as queued");
    gate.release();
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(10), first)
            .await
            .expect("first finishes")
            .expect("joins")
            .0,
        200
    );
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(10), second)
            .await
            .expect("second finishes")
            .expect("joins")
            .0,
        200
    );
}

#[tokio::test]
async fn answer_now_refuses_a_thinking_off_request() {
    let (server, engine, gate) = gated_chat_server().await;
    let driver = server.driver();
    let held = tokio::spawn(async move {
        driver
            .post_json(
                "/v1/chat/completions",
                json!({"model": "A", "messages": [{"role": "user", "content": "hi"}], "enable_thinking": false})
                    .to_string()
                    .into_bytes(),
                &[("x-session-id", "sess-off")],
            )
            .await
    });
    assert!(
        wait_for(|| engine.generating() == 1).await,
        "the request never reached the engine"
    );
    let (status, body) = server
        .post_json("/v1/answer_now", b"{}".to_vec(), &[("x-session-id", "sess-off")])
        .await;
    assert_eq!(status, 409, "{body}");
    assert_eq!(body["error"]["code"], "not_thinking", "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .is_some_and(|m| m.ends_with("runs with thinking off")),
        "{body}"
    );
    assert_eq!(body["error"]["state"], "prompt", "{body}");
    gate.release();
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(10), held)
            .await
            .expect("held finishes")
            .expect("joins")
            .0,
        200
    );
}

#[tokio::test]
async fn answer_now_does_not_refuse_a_completions_request_as_thinking_off() {
    let gate = Gate::new();
    let engine = Arc::new(FakeBackend::builder("A").gate_generate(Arc::clone(&gate)).build());
    let server = TestServer::start_with(&["A"], vec![Arc::clone(&engine) as Arc<dyn ReplicaBackend>], |cfg| {
        cfg.queue_beat = Duration::from_secs(1);
    })
    .await
    .expect("the server starts");
    server.raise().await.expect("the engine starts");
    let driver = server.driver();
    let held = tokio::spawn(async move {
        driver
            .post_json(
                "/v1/completions",
                json!({"model": "A", "prompt": "hi"}).to_string().into_bytes(),
                &[("x-session-id", "sess-raw")],
            )
            .await
    });
    assert!(
        wait_for(|| engine.generating() == 1).await,
        "the request never reached the engine"
    );
    let (status, body) = server
        .post_json("/v1/answer_now", b"{}".to_vec(), &[("x-session-id", "sess-raw")])
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["state"], "prompt", "{body}");
    assert!(
        body["request_id"].as_str().is_some_and(|id| id.starts_with("cmpl-")),
        "{body}"
    );
    gate.release();
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(10), held)
            .await
            .expect("held finishes")
            .expect("joins")
            .0,
        200
    );
}

#[tokio::test]
async fn answer_now_closes_the_entry_when_the_grant_fails() {
    // The model is configured but never raised: the request joins, the
    // router refuses it, and the entry opened before the join must close -
    // a later lookup is 409 finished, not a live hit.
    let engine = Arc::new(FakeBackend::builder("A").build());
    let server = TestServer::start_with(&["A"], vec![Arc::clone(&engine) as Arc<dyn ReplicaBackend>], |_| {})
        .await
        .expect("the server starts");
    let (status, _body) = server
        .post(
            "/v1/chat/completions",
            json!({"model": "A", "messages": [{"role": "user", "content": "hi"}]}),
        )
        .await;
    assert_eq!(status, 503, "the unraised engine refuses the request");
    let first_id = format!("chatcmpl-{:024x}", 1);
    let (status, body) = server.post("/v1/answer_now", json!({"request_id": first_id})).await;
    assert_eq!(status, 409, "{body}");
    assert_eq!(body["error"]["state"], "finished", "{body}");
    assert_eq!(
        body["error"]["message"],
        format!("request {first_id} has finished"),
        "{body}"
    );
}

#[tokio::test]
async fn the_answer_now_route_is_api_gated_not_own_page() {
    let server = TestServer::start_with(&["basalt"], Vec::new(), |cfg| {
        cfg.api_key = "s3cret".to_string();
    })
    .await
    .expect("the server starts");
    let (status, _body) = server.post("/v1/answer_now", json!({})).await;
    assert_eq!(status, 401);
    // Without a key, a foreign page hears the `/v1/` page check - and NOT
    // the own-page sentence (answer_now is not an own-page route).
    let server = TestServer::start(&["basalt"], Vec::new())
        .await
        .expect("the server starts");
    let (status, body) = server
        .post_json(
            "/v1/answer_now",
            b"{}".to_vec(),
            &[("origin", "http://evil.example.com")],
        )
        .await;
    assert_eq!(status, 403, "{body}");
    assert!(!body.to_string().contains("only from the server's own page"), "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("http://evil.example.com")),
        "{body}"
    );
    let (status, _body) = server.get_json("/v1/answer_now").await;
    assert_ne!(status, 200);
    assert_eq!(status, 404);
}

// ------------------------------------------------- answer_now id and header ----

/// A gated responses request held running in the engine.
async fn gated_responses_server() -> (TestServer, Arc<FakeBackend>, Arc<Gate>) {
    let gate = Gate::new();
    let engine = Arc::new(FakeBackend::builder("A").gate_generate(Arc::clone(&gate)).build());
    let server = TestServer::start_with(&["A"], vec![Arc::clone(&engine) as Arc<dyn ReplicaBackend>], |cfg| {
        cfg.queue_beat = Duration::from_secs(1);
    })
    .await
    .expect("the server starts");
    server.raise().await.expect("the engine starts");
    (server, engine, gate)
}

/// The response's own `id` is the live entry's id: answer_now by it while
/// it runs answers 200, and after it ends the same id hears 409 finished.
#[tokio::test]
async fn responses_id_is_the_same_while_running_and_in_the_body() {
    let (server, engine, gate) = gated_responses_server().await;
    let driver = server.driver();
    let held = tokio::spawn(async move {
        driver
            .post_json(
                "/v1/responses",
                json!({"model": "A", "input": "hi"}).to_string().into_bytes(),
                &[("x-client-request-id", "resp-client-1")],
            )
            .await
    });
    assert!(
        wait_for(|| engine.generating() == 1).await,
        "the request never reached the engine"
    );
    // The client id names the running request and its reply names the
    // response's own id.
    let (status, body) = server
        .post("/v1/answer_now", json!({"request_id": "resp-client-1"}))
        .await;
    assert_eq!(status, 200, "{body}");
    let id = body["request_id"].as_str().expect("the id").to_string();
    assert!(id.starts_with("resp_"), "{id}");
    // By that own id, while it still runs.
    let (status, body) = server.post("/v1/answer_now", json!({"request_id": id})).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["request_id"].as_str(), Some(id.as_str()));
    gate.release();
    let (status, body) = tokio::time::timeout(Duration::from_secs(10), held)
        .await
        .expect("the held request finishes")
        .expect("the held request task joins");
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        body["id"].as_str(),
        Some(id.as_str()),
        "the body carries the id the live entry held: {body}"
    );
    let (status, body) = server.post("/v1/answer_now", json!({"request_id": id})).await;
    assert_eq!(status, 409, "{body}");
    assert_eq!(body["error"]["message"], format!("request {id} has finished"), "{body}");
    assert_eq!(body["error"]["state"], "finished", "{body}");
}

/// A held streamed chat: the `X-Request-Id` header carries the id, the
/// first chunk names the same id, and answer_now by the header works.
#[tokio::test]
async fn streamed_chat_header_and_first_chunk_carry_the_live_id() {
    let (server, engine, gate) = gated_chat_server().await;
    let req = server.build_post(
        "/v1/chat/completions",
        json!({"model": "A", "messages": [{"role": "user", "content": "hi"}], "stream": true})
            .to_string()
            .into_bytes(),
        &[],
    );
    let answer = tokio::time::timeout(Duration::from_secs(10), server.response(req))
        .await
        .expect("the headers come");
    assert_eq!(answer.status(), 200);
    let id = answer
        .headers()
        .get("x-request-id")
        .and_then(|value| value.to_str().ok())
        .expect("X-Request-Id on the streamed headers")
        .to_string();
    assert!(id.starts_with("chatcmpl-"), "{id}");
    let mut frames = answer.into_body().into_data_stream();
    let mut seen = String::new();
    while !seen.contains(&format!("\"id\": \"{id}\"")) && !seen.contains(": keep-alive") {
        match frames.next().await {
            Some(Ok(chunk)) => seen.push_str(&String::from_utf8_lossy(&chunk)),
            Some(Err(_)) | None => break,
        }
    }
    assert!(
        seen.contains(": keep-alive\n\n") || seen.contains(&id),
        "the beat arrived: {seen:?}"
    );
    assert!(
        wait_for(|| engine.generating() == 1).await,
        "the request never reached the engine"
    );
    let (status, body) = server.post("/v1/answer_now", json!({"request_id": id})).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["request_id"].as_str(), Some(id.as_str()));
    gate.release();
    while let Some(chunk) = frames.next().await {
        seen.push_str(&String::from_utf8_lossy(&chunk.expect("the frame reads")));
    }
    assert!(seen.contains(&id), "a chunk names the header's id: {seen:?}");
}

/// A collected answer carries `X-Request-Id` equal to its body's `id`.
#[tokio::test]
async fn collected_chat_header_matches_the_body_id() {
    let engine = Arc::new(FakeBackend::builder("A").build());
    let server = TestServer::start_with(&["A"], vec![Arc::clone(&engine) as Arc<dyn ReplicaBackend>], |_| {})
        .await
        .expect("the server starts");
    server.raise().await.expect("the engine starts");
    let req = server.build_post(
        "/v1/chat/completions",
        json!({"model": "A", "messages": [{"role": "user", "content": "hi"}]})
            .to_string()
            .into_bytes(),
        &[],
    );
    let answer = server.response(req).await;
    assert_eq!(answer.status(), 200);
    let header_id = answer
        .headers()
        .get("x-request-id")
        .and_then(|value| value.to_str().ok())
        .expect("X-Request-Id on the collected answer")
        .to_string();
    let mut bytes = Vec::new();
    let mut stream = answer.into_body().into_data_stream();
    while let Some(chunk) = stream.next().await {
        bytes.extend_from_slice(&chunk.expect("the body chunk reads"));
    }
    let body: serde_json::Value = serde_json::from_slice(&bytes).expect("the body is JSON");
    assert_eq!(body["id"].as_str(), Some(header_id.as_str()), "{body}");
}

/// A thinking-off chat request held queued answers 200 "queued"; once
/// granted it hears 409 "runs with thinking off".
#[tokio::test]
async fn thinking_off_is_not_recorded_until_the_grant() {
    let gate_a = Gate::new();
    let gate_b = Gate::new();
    let a = Arc::new(FakeBackend::builder("A").gate_generate(Arc::clone(&gate_a)).build());
    let b = Arc::new(FakeBackend::builder("B").gate_generate(Arc::clone(&gate_b)).build());
    let server = TestServer::start_with(
        &["A", "B"],
        vec![
            Arc::clone(&a) as Arc<dyn ReplicaBackend>,
            Arc::clone(&b) as Arc<dyn ReplicaBackend>,
        ],
        |cfg| {
            cfg.queue_beat = Duration::from_secs(1);
        },
    )
    .await
    .expect("the server starts");
    server.raise().await.expect("the engines start");
    let driver = server.driver();
    let first = tokio::spawn(async move {
        driver
            .post(
                "/v1/chat/completions",
                json!({"model": "A", "messages": [{"role": "user", "content": "first"}]}),
            )
            .await
    });
    assert!(
        wait_for(|| a.generating() == 1).await,
        "the first request never reached the engine"
    );
    let driver = server.driver();
    let second = tokio::spawn(async move {
        driver
            .post_json(
                "/v1/chat/completions",
                json!({"model": "B", "messages": [{"role": "user", "content": "second"}], "enable_thinking": false})
                    .to_string()
                    .into_bytes(),
                &[("x-session-id", "sess-queued-off")],
            )
            .await
    });
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    let mut queued_id = None;
    while tokio::time::Instant::now() < deadline {
        let (status, body) = server
            .post_json("/v1/answer_now", b"{}".to_vec(), &[("x-session-id", "sess-queued-off")])
            .await;
        if status == 200 && body["state"] == "queued" {
            queued_id = Some(body["request_id"].as_str().expect("the id").to_string());
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let id = queued_id.expect("the queued thinking-off request answered 200 queued");
    gate_a.release();
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(10), first)
            .await
            .expect("first finishes")
            .expect("joins")
            .0,
        200
    );
    assert!(
        wait_for(|| b.generating() == 1).await,
        "the second request was never granted"
    );
    let (status, body) = server.post("/v1/answer_now", json!({"request_id": id})).await;
    assert_eq!(status, 409, "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .is_some_and(|m| m.ends_with("runs with thinking off")),
        "{body}"
    );
    gate_b.release();
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(10), second)
            .await
            .expect("second finishes")
            .expect("joins")
            .0,
        200
    );
}
