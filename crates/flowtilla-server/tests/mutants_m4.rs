//! Mutation-test hardening for `flowtilla-server` (task mut-m4): one focused
//! test per surviving mutant group, each naming its mutant(s) as
//! `<file>:<line>:<col>`. Requests ride the same in-process `oneshot` drives
//! the other server test files use.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::fake_api::Gate;
use flowtilla_router::api::{Checked, ReplicaBackend};
use flowtilla_server::testing::{fake_backend, TestServer};
use serde_json::json;

// ---------------------------------------------------------------- fallback ----

/// `routes/mod.rs:231:21: replace == with != in fallback`. A `GET` on a
/// `POST_ONLY_PATHS` route the app does not mount is the `405` with
/// `Allow: POST`; a `POST` on one of them (not under `/v1/`) is the bare
/// `404 not found`. `!=` answers both the other way around.
#[tokio::test]
async fn a_get_on_an_unmounted_post_only_path_answers_405_and_a_post_404() {
    let server = TestServer::start(&["A"], vec![fake_backend("A")])
        .await
        .expect("server");
    let (status, body, headers) = server.get_headers("/v1/completions").await;
    assert_eq!(status, 405, "GET /v1/completions: {body}");
    assert_eq!(
        headers.get("allow").and_then(|v| v.to_str().ok()),
        Some("POST"),
        "the 405 names the method: {headers:?}"
    );
    assert_eq!(
        body["error"]["message"], "/v1/completions answers a POST, not a GET",
        "{body}"
    );
    let (status, body) = server.post_json("/detokenize", b"{}".to_vec(), &[]).await;
    assert_eq!(status, 404, "POST /detokenize: {body}");
    assert_eq!(body, json!({"error": {"message": "not found"}}), "{body}");
}

// ---------------------------------------------------- the control body caps ----

/// `routes/body.rs:80:24: replace > with == in bounded_body_bytes`,
/// `routes/body.rs:80:24: replace > with >= in bounded_body_bytes` and
/// `routes/body.rs:262:15: replace > with >= in announced_within_cap`, all AT
/// the exact boundary: a JSON control body of exactly `CONTROL_BODY_MAX`
/// (65536) bytes passes the announced header check and the read check and
/// reaches the route's own answer; every mutant answers the 413 instead.
#[tokio::test]
async fn a_control_body_of_exactly_the_cap_is_read_not_refused() {
    let server = TestServer::start(&["A"], vec![fake_backend("A")])
        .await
        .expect("server");
    let mut body = br#"{"a":1}"#.to_vec();
    body.resize(65536, b' ');
    assert_eq!(body.len(), 65536);
    let (status, body) = server.post_json("/sleep", body, &[]).await;
    assert_eq!(status, 400, "a 65536-byte body is at the cap, not over it: {body}");
    assert_eq!(
        body["error"]["message"], "send an empty JSON object",
        "the body was read and parsed: {body}"
    );
}

/// `routes/body.rs:259:15: replace < with <= in announced_within_cap`. A
/// `Content-Length: 0` is Python's `0`, which passes: an announced length is
/// invalid when it is not a number or a negative one, and never when it is
/// zero - the mutant answers the 400 "invalid Content-Length" instead.
#[tokio::test]
async fn an_announced_zero_content_length_is_not_invalid() {
    let server = TestServer::start(&["A"], vec![fake_backend("A")])
        .await
        .expect("server");
    let (status, body) = server.post_json("/sleep", Vec::new(), &[("content-length", "0")]).await;
    let text = body.to_string();
    assert!(
        status != 400 && !text.contains("invalid Content-Length"),
        "a zero is not an invalid length: {status} {body}"
    );
}

// ------------------------------------------------------------ starting_health ----

/// `routes/status.rs:52:29: replace && with || in starting_health`. While
/// the registration runs but the first slot already stands up, a model IS
/// shown: `/health` answers the 200, not the start-up 503. `||` answers the
/// 503 (`registering || shown.is_none()` covers the registering half alone).
#[tokio::test]
async fn a_shown_model_while_the_registration_runs_answers_health_200() {
    const SLOTS: [(&str, &str); 2] = [("Alpha", "a.basalt"), ("Beta", "b.basalt")];
    let server = TestServer::start_startup(&SLOTS, |_| {}).await.expect("server");
    server
        .registry()
        .ready(0, Checked::served("Alpha"))
        .expect("the report stands");
    // The published view moves on the actor's pass: the bounded wait the
    // start-up tests use to let the first registration land.
    let mut status = 503;
    let mut body = serde_json::Value::Null;
    for _ in 0..100 {
        let (code, answer) = server.get_json("/health").await;
        status = code;
        body = answer;
        if status == 200 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(status, 200, "Alpha is shown while Beta still checks: {body}");
    assert_eq!(body["status"], "ok", "{body}");
    assert_eq!(body["model"], "Alpha", "{body}");
}

/// `routes/status.rs:52:29: replace && with || in starting_health`, the
/// other half: the registration is over and nothing stood up - no model is
/// shown, but nothing is registering either, so `/health` stands and answers
/// the 200 with a null model. `||` reads the shown half alone and answers
/// the start-up 503 forever.
#[tokio::test]
async fn a_finished_registration_with_nothing_shown_answers_health_200() {
    const SLOTS: [(&str, &str); 2] = [("Alpha", "a.basalt"), ("Beta", "b.basalt")];
    let server = TestServer::start_startup(&SLOTS, |_| {}).await.expect("server");
    let ctl = server.registry();
    ctl.failed(0, "no card").expect("the report stands");
    ctl.failed(1, "no card").expect("the report stands");
    ctl.finish().expect("the report stands");
    let mut status = 503;
    let mut body = serde_json::Value::Null;
    for _ in 0..100 {
        let (code, answer) = server.get_json("/health").await;
        status = code;
        body = answer;
        if status == 200 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(status, 200, "the registration is over, shown or not: {body}");
    assert_eq!(body["status"], "ok", "{body}");
    assert!(body["model"].is_null(), "{body}");
}

// ------------------------------------------------------ the streamed refusal ----

/// `routes/chat.rs:65:34: replace << with >>` (making `CHAT_BODY_MAX` zero).
/// A stream whose grant wait runs out rides `await_reply`'s 503 through
/// `response_body`, which reads the refusal body under `CHAT_BODY_MAX`: with
/// the cap at zero the read fails and the answer goes out with an empty
/// body, no error JSON at all.
#[tokio::test]
async fn a_stream_whose_grant_times_out_carries_the_refusal_body() {
    let gate = Gate::new();
    let a = Arc::new(FakeBackend::builder("A").gate_generate(Arc::clone(&gate)).build());
    let b = Arc::new(FakeBackend::builder("B").build());
    let server = TestServer::start_cold_with(
        &["A", "B"],
        vec![Arc::clone(&a) as Arc<dyn ReplicaBackend>, b as Arc<dyn ReplicaBackend>],
        |cfg| cfg.control_wait = Duration::from_secs(1),
    )
    .await
    .expect("the server listens");
    let driver = server.driver();
    let held = tokio::spawn(async move {
        driver
            .post_json(
                "/v1/chat/completions",
                json!({"model": "A", "messages": [{"role": "user", "content": "hi"}]})
                    .to_string()
                    .into_bytes(),
                &[],
            )
            .await
    });
    let mut reached_engine = false;
    for _ in 0..200 {
        if a.generating() == 1 {
            reached_engine = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(reached_engine, "the held reply never reached the engine");
    // B queues behind the swap the held A request opened: its grant never
    // arrives while the gate holds, and the streamed wait runs out at its
    // bound - the 503 with its body, which the mutant answers bare.
    let (status, body) = server
        .post_json(
            "/v1/chat/completions",
            json!({"model": "B", "messages": [{"role": "user", "content": "hi"}], "stream": true})
                .to_string()
                .into_bytes(),
            &[],
        )
        .await;
    assert_eq!(status, 503, "{body}");
    assert_eq!(
        body["error"]["message"], "the router did not answer within its bound",
        "the refusal body rides the stream: {body}"
    );
    gate.release();
    let _ = tokio::time::timeout(Duration::from_secs(10), held).await;
}
