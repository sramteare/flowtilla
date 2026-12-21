//! The drain gate (STABILITY (c) part 1): admission stops on drain,
//! active requests are counted until their response body ends, and a
//! draining refusal is each route's own 503 for
//! `EngineDied("the server is stopping")`.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::sync::Arc;
use std::time::Duration;

use axum::body::{to_bytes, Body};
use axum::extract::Request;
use axum::http::{Method, StatusCode};
use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::fake_api::Gate;
use flowtilla_router::api::ReplicaBackend;
use flowtilla_server::routes::drain::DrainState;
use flowtilla_server::testing::{fake_backend, TestServer};
use serde_json::{json, Value};

/// A server whose engines are up, carrying `drain` as its gate state.
/// The short queue beat bounds a held (gated) stream's primed wait, as
/// in the chat gate tests.
async fn raised(models: &[&str], backends: Vec<Arc<dyn ReplicaBackend>>, drain: DrainState) -> TestServer {
    let carried = drain.clone();
    let server = TestServer::start_with(models, backends, move |cfg| {
        cfg.drain = Arc::new(carried);
        cfg.queue_beat = Duration::from_secs(1);
    })
    .await
    .expect("server");
    server.raise().await.expect("the engines start");
    server
}

fn chat(model: &str) -> Value {
    json!({"model": model, "messages": [{"role": "user", "content": "hi"}]})
}

fn messages(model: &str) -> Value {
    json!({"model": model, "messages": [{"role": "user", "content": "hi"}]})
}

/// Bounded poll for a condition that lands from a spawned task.
async fn wait_for(mut cond: impl FnMut() -> bool) -> bool {
    for _ in 0..300 {
        if cond() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    false
}

/// (a) Not draining: a streaming turn is counted while its body is
/// open and released only when the body ends.
#[tokio::test]
async fn a_streaming_turn_counts_until_its_body_ends() {
    let gate = Gate::new();
    let backend = Arc::new(FakeBackend::builder("A").gate_generate(Arc::clone(&gate)).build());
    let drain = DrainState::new();
    let server = raised(
        &["A"],
        vec![Arc::clone(&backend) as Arc<dyn ReplicaBackend>],
        drain.clone(),
    )
    .await;
    assert_eq!(drain.active(), 0);
    assert!(!drain.is_draining());

    let mut request = chat("A");
    request["stream"] = json!(true);
    let req = server.build_post("/v1/chat/completions", request.to_string().into_bytes(), &[]);
    let response = server.response(req).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert!(
        wait_for(|| drain.active() == 1).await,
        "the admitted stream is counted while open: {}",
        drain.active()
    );
    // Handler returned, body still open: the count must stand.
    assert_eq!(drain.active(), 1);

    gate.release();
    let bytes = to_bytes(response.into_body(), 1 << 20).await.expect("body");
    assert!(String::from_utf8_lossy(&bytes).contains("[DONE]"));
    assert!(
        wait_for(|| drain.active() == 0).await,
        "the count releases at body end: {}",
        drain.active()
    );
    assert_eq!(drain.active(), 0);
}

/// (b) Draining: new turn requests get the route's own stopping 503,
/// and nothing is counted.
#[tokio::test]
async fn b_draining_refuses_turns_with_each_routes_503() {
    let drain = DrainState::new();
    let server = raised(&["A"], vec![fake_backend("A")], drain.clone()).await;
    drain.start();
    assert!(drain.is_draining());

    // Chat: shared table, stopping strip -> the bare message.
    let (status, body) = server.post("/v1/chat/completions", chat("A")).await;
    assert_eq!(status, 503, "{body}");
    assert_eq!(
        body,
        json!({"error": {"type": "server_error", "message": "the server is stopping"}}),
        "chat answers the bare stopping words, no restart hint"
    );

    // Messages: the error_map BeforeHeaders cell - the plain two-key
    // body the do_POST arms answer, hinted words stripped while stopping.
    let (status, body) = server.post("/v1/messages", messages("A")).await;
    assert_eq!(status, 503, "{body}");
    assert_eq!(
        body,
        json!({"error": {"type": "server_error", "message": "the server is stopping"}}),
        "messages answers its BeforeHeaders cell"
    );

    // Responses: the four-key body, plain words from the cause.
    let (status, body) = server.post("/v1/responses", json!({"model": "A", "input": "hi"})).await;
    assert_eq!(status, 503, "{body}");
    assert_eq!(
        body,
        json!({"error": {"message": "the server is stopping", "type": "server_error", "param": null, "code": "server_error"}}),
        "responses answers its BeforeHeaders cell"
    );

    // Load: shared table, stopping strip - the bare message, no hint.
    let (status, body) = server.post("/load", json!({})).await;
    assert_eq!(status, 503, "{body}");
    assert_eq!(
        body,
        json!({"error": {"type": "server_error", "message": "the server is stopping"}}),
        "load answers the bare stopping words, no restart hint"
    );

    assert_eq!(drain.active(), 0, "draining refusals are not counted");
}

/// (c) Draining: /health reports the drain at the end of its JSON,
/// still 200, and /v1/models stays open.
#[tokio::test]
async fn c_health_reports_draining_and_models_stays_open() {
    let drain = DrainState::new();
    let server = raised(&["A"], vec![fake_backend("A")], drain.clone()).await;
    let (status, body) = server.get_json("/health").await;
    assert_eq!(status, 200, "{body}");
    assert!(body.get("draining").is_none(), "absent when not draining: {body}");
    assert!(
        body.get("draining_active").is_none(),
        "absent when not draining: {body}"
    );

    drain.start();
    let req = Request::builder()
        .method(Method::GET)
        .uri(format!("{}/health", server.url()))
        .header("host", "127.0.0.1")
        .body(Body::empty())
        .expect("request");
    let response = server.response(req).await;
    assert_eq!(response.status(), StatusCode::OK, "health still answers while draining");
    let text = String::from_utf8(to_bytes(response.into_body(), 1 << 20).await.expect("body").to_vec()).expect("utf-8");
    assert!(
        text.ends_with(", \"draining\": true, \"draining_active\": 0}"),
        "drain keys are at the end: {text}"
    );
    let parsed: Value = serde_json::from_str(&text).expect("health JSON");
    assert_eq!(parsed["draining"], json!(true));
    assert_eq!(parsed["draining_active"], json!(0));

    let (status, _body) = server.get_json("/v1/models").await;
    assert_eq!(status, 200, "models is a GET read, ungated");
}

/// (d) `wait_idle` returns the remaining count at the bound while a guard
/// is held, and 0 as soon as the last guard drops.
#[tokio::test]
async fn d_wait_idle_times_out_held_and_returns_zero_when_idle() {
    assert_eq!(DrainState::new().wait_idle(Duration::from_millis(50)).await, 0);

    let gate = Gate::new();
    let backend = Arc::new(FakeBackend::builder("A").gate_generate(Arc::clone(&gate)).build());
    let drain = DrainState::new();
    let server = raised(
        &["A"],
        vec![Arc::clone(&backend) as Arc<dyn ReplicaBackend>],
        drain.clone(),
    )
    .await;
    let mut request = chat("A");
    request["stream"] = json!(true);
    let req = server.build_post("/v1/chat/completions", request.to_string().into_bytes(), &[]);
    let response = server.response(req).await;
    assert!(wait_for(|| drain.active() == 1).await, "the stream is held");
    assert_eq!(
        drain.wait_idle(Duration::from_millis(150)).await,
        1,
        "a held guard stands through the bound"
    );
    gate.release();
    let _ = to_bytes(response.into_body(), 1 << 20).await.expect("body");
    assert_eq!(
        drain.wait_idle(Duration::from_secs(5)).await,
        0,
        "idle once the body ends"
    );
}

/// (e) A dropped (client-left) streaming body releases its guard.
#[tokio::test]
async fn e_dropping_a_streaming_body_releases_its_guard() {
    let gate = Gate::new();
    let backend = Arc::new(FakeBackend::builder("A").gate_generate(Arc::clone(&gate)).build());
    let drain = DrainState::new();
    let server = raised(
        &["A"],
        vec![Arc::clone(&backend) as Arc<dyn ReplicaBackend>],
        drain.clone(),
    )
    .await;
    let mut request = chat("A");
    request["stream"] = json!(true);
    let req = server.build_post("/v1/chat/completions", request.to_string().into_bytes(), &[]);
    let response = server.response(req).await;
    assert!(wait_for(|| drain.active() == 1).await, "the stream is held");
    drop(response);
    assert!(
        wait_for(|| drain.active() == 0).await,
        "dropping the body releases the guard: {}",
        drain.active()
    );
    gate.release();
}

/// (f) While draining, the route's first gate still answers before the
/// stopping 503: a wrong key gets 401 and a foreign page on a load
/// route gets 403, not the drain refusal.
#[tokio::test]
async fn f_draining_still_answers_auth_and_page_gates_first() {
    let drain = DrainState::new();
    let carried = drain.clone();
    let server = TestServer::start_with(&["A"], vec![fake_backend("A")], move |cfg| {
        cfg.drain = Arc::new(carried);
        cfg.api_key = "s3cret".to_string();
        cfg.queue_beat = Duration::from_secs(1);
    })
    .await
    .expect("server");
    server.raise().await.expect("the engines start");
    drain.start();

    // Wrong key on a turn route: api_gates' 401, not the 503.
    let req = server.build_post(
        "/v1/chat/completions",
        chat("A").to_string().into_bytes(),
        &[("authorization", "Bearer wrong")],
    );
    let (status, body) = server.request(req).await;
    assert_eq!(status, 401, "{body}");
    assert_eq!(
        body,
        json!({"error": {"type": "authentication_error", "message": "missing or wrong API key"}})
    );

    // Correct key but a foreign page on /load: post_gates' own-page 403.
    let req = server.build_post(
        "/load",
        b"{}".to_vec(),
        &[
            ("authorization", "Bearer s3cret"),
            ("origin", "http://evil.example.com"),
        ],
    );
    let (status, body) = server.request(req).await;
    assert_eq!(status, 403, "{body}");
    assert_eq!(drain.active(), 0, "gate refusals are not counted");
}

/// (g) While draining, a POST with a large body over a real socket
/// still receives the full 503: the gate reads the body before
/// refusing, so the connection is not reset mid-send. The body is
/// sent in two halves: no answer may arrive before the second half,
/// which only holds if the gate is draining the body first.
#[tokio::test]
async fn g_draining_large_body_over_a_socket_receives_the_full_503() {
    let drain = DrainState::new();
    let server = raised(&["A"], vec![fake_backend("A")], drain.clone()).await;
    drain.start();
    let port: u16 = server
        .url()
        .rsplit(':')
        .next()
        .expect("port")
        .parse()
        .expect("port number");
    let body = vec![b'x'; 1 << 20];
    let head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    )
    .into_bytes();
    let (early, data) = tokio::task::spawn_blocking(move || {
        use std::io::{Read, Write};
        let mut socket = std::net::TcpStream::connect(("127.0.0.1", port)).expect("the server takes the connection");
        socket.write_all(&head).expect("the head is written");
        let half = body.len() / 2;
        socket.write_all(&body[..half]).expect("the first half is written");
        // The gate is draining: with only half the body sent there is
        // no answer yet. A short read timeout proves the absence; a
        // gate that refused at once would answer here instead.
        socket
            .set_read_timeout(Some(Duration::from_millis(500)))
            .expect("the probe read bound stands");
        let mut probe = [0_u8; 8192];
        let early = match socket.read(&mut probe) {
            Ok(n) => probe[..n].to_vec(),
            Err(_) => Vec::new(),
        };
        socket.write_all(&body[half..]).expect("the second half is written");
        socket
            .set_read_timeout(Some(Duration::from_secs(20)))
            .expect("the read bound stands");
        let mut data = early.clone();
        loop {
            match socket.read(&mut probe) {
                Ok(0) => break,
                Ok(n) => data.extend_from_slice(&probe[..n]),
                Err(e) => panic!("the answer reads: {e}"),
            }
        }
        (early, data)
    })
    .await
    .expect("the blocking read ends");
    assert!(
        early.is_empty(),
        "no answer before the body is complete - the gate must drain first: {:?}",
        String::from_utf8_lossy(&early[..early.len().min(120)])
    );
    let text = String::from_utf8_lossy(&data);
    assert!(
        text.starts_with("HTTP/1.1 503"),
        "the large-body request receives the full 503, not a reset: {:?}",
        &text[..text.len().min(120)]
    );
    assert!(
        text.contains("\"message\": \"the server is stopping\""),
        "the 503 carries the stopping words: {text}"
    );
    assert_eq!(drain.active(), 0);
}
