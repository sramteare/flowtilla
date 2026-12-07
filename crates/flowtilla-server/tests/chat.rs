//! The chat surface tests (task 6b-2): `POST /v1/chat/completions` over the
//! router's grant and the fake engine's generation.
//!
//! The Python these answer for is `serve/tests/test_router.py`'s `Turns` class
//! and `serve/tests/test_parallel.py`'s session tests; the exact names are on
//! the `/// Python:` lines. Requests run in-process through axum's tower
//! `oneshot` (reqwest is banned here); the one test that needs a client that
//! really leaves drops the response body, which is what a disconnect does.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::sync::Arc;
use std::time::Duration;

use axum::extract::Request;
use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::fake_api::Gate;
use flowtilla_router::actor::ReplicaBackend;
use flowtilla_server::testing::{fake_backend, TestServer};
use serde_json::{json, Value};

/// The messages every test sends: one user turn.
fn chat(model: &str) -> Value {
    json!({"model": model, "messages": [{"role": "user", "content": "hi"}]})
}

/// Wait, bounded, for `cond`: the engine's bookkeeping lands from a spawned
/// task, so a test reads it after a poll rather than after a sleep.
async fn wait_for(mut cond: impl FnMut() -> bool) -> bool {
    for _ in 0..300 {
        if cond() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    false
}

/// A server whose engines are up: [`TestServer::start`] marks the replicas
/// resident in the core's books but never starts the engine behind them, and a
/// generation on an engine that is not up is refused.
async fn raised(models: &[&str], backends: Vec<Arc<dyn ReplicaBackend>>) -> TestServer {
    let server = TestServer::start(models, backends).await.expect("server");
    server.raise().await.expect("the engines start");
    server
}

/// Python: `serve/tests/test_router.py::Turns::test_a_reply_comes_back_as_the_answer`
/// (`basalt-card-choice`) - a request's tokens are the answer, joined, with the
/// engine's own finish reason.
#[tokio::test]
async fn a_reply_comes_back_as_the_answer() {
    let server = raised(&["A"], vec![fake_backend("A")]).await;
    let (status, body) = server.post("/v1/chat/completions", chat("A")).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["model"], "A");
    assert_eq!(
        body["choices"][0]["message"]["content"], "Thinking.</think>answer of A",
        "{body}"
    );
    assert_eq!(body["choices"][0]["finish_reason"], "stop", "{body}");
    assert!(
        body["id"].as_str().is_some_and(|id| id.starts_with("chatcmpl-")),
        "{body}"
    );
}

/// Python: `serve/tests/test_router.py::Turns::test_a_stream_answers_chunk_by_chunk`
/// - the SSE frames, the opening role chunk, the tokens and `data: [DONE]`.
#[tokio::test]
async fn a_stream_answers_chunk_by_chunk() {
    let server = raised(&["A"], vec![fake_backend("A")]).await;
    let mut request = chat("A");
    request["stream"] = json!(true);
    let (status, body) = server.post("/v1/chat/completions", request).await;
    assert_eq!(status, 200, "{body}");
    let Value::String(text) = body else {
        panic!("an SSE answer is not JSON: {body:?}");
    };
    let frames: Vec<&str> = text.split("\n\n").filter(|frame| !frame.is_empty()).collect();
    assert!(frames[0].starts_with("data: {"), "{text}");
    assert!(frames[0].contains(r#""object": "chat.completion.chunk""#), "{text}");
    assert!(
        frames[0].contains(r#""role": "assistant""#),
        "the opening chunk names the assistant: {text}"
    );
    // The fake's reply is four tokens, and each rides its own frame.
    for token in ["Thinking.", "</think>", "answer of ", "A"] {
        assert!(
            text.contains(&format!("\"content\": \"{token}\"")),
            "the token {token:?} rides the stream: {text}"
        );
    }
    assert!(
        text.contains(r#""finish_reason": "stop""#),
        "the last chunk names the finish: {text}"
    );
    assert_eq!(
        frames.last().copied(),
        Some("data: [DONE]"),
        "the stream ends with [DONE]: {text}"
    );
}

/// Python: `serve/tests/test_router.py::Turns::test_a_reply_that_reaches_its_cap_keeps_length`
/// - a reply that hits `max_tokens` answers `"length"`, not `"stop"`.
#[tokio::test]
async fn a_reply_that_reaches_its_cap_keeps_length() {
    let backend = Arc::new(
        FakeBackend::builder("A")
            .reply(vec!["one".into(), "two".into(), "three".into()])
            .build(),
    );
    let server = raised(&["A"], vec![Arc::clone(&backend) as Arc<dyn ReplicaBackend>]).await;
    let mut request = chat("A");
    request["max_tokens"] = json!(2);
    let (status, body) = server.post("/v1/chat/completions", request).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        body["choices"][0]["message"]["content"], "onetwo",
        "the cap cut the reply: {body}"
    );
    assert_eq!(body["choices"][0]["finish_reason"], "length", "{body}");
}

/// Python: `serve/tests/test_router.py::Turns::test_an_unknown_model_is_a_404`
/// - a name nothing serves is the caller's 404, not a queue wait.
#[tokio::test]
async fn an_unknown_model_is_a_404() {
    let server = raised(&["A"], vec![fake_backend("A")]).await;
    let (status, body) = server.post("/v1/chat/completions", chat("C")).await;
    assert_eq!(status, 404, "{body}");
    assert!(body["error"]["message"].is_string(), "{body}");
}

/// Python: `serve/tests/test_router.py::Turns::test_a_client_that_leaves_gives_its_place_up`
/// (`basalt-card-choice`) - a client that leaves mid-stream stops the engine,
/// and the engine says so: the request is out of the engine and the turn is
/// over, so the next request is not kept waiting behind it.
#[tokio::test]
async fn a_client_that_leaves_gives_its_place_up() {
    let gate = Gate::new();
    let backend = Arc::new(FakeBackend::builder("A").gate_generate(Arc::clone(&gate)).build());
    let server = raised(&["A"], vec![Arc::clone(&backend) as Arc<dyn ReplicaBackend>]).await;
    let mut request = chat("A");
    request["stream"] = json!(true);
    let req = server.build_post("/v1/chat/completions", request.to_string().into_bytes(), &[]);
    let response = server.response(req).await;
    // The engine took the request and is holding the reply on the gate.
    assert!(
        wait_for(|| backend.generating() == 1).await,
        "the request never reached the engine"
    );
    // The client leaves: dropping the response body is what a disconnect does.
    drop(response);
    // The engine is told to stop, so the held reply lets go.
    gate.release();
    assert!(
        wait_for(|| backend.generating() == 0).await,
        "the engine never released the request: {:?}",
        backend.log().tuples()
    );
    let tuples = backend.log().tuples();
    assert!(
        tuples.contains(&("gen".to_string(), "A".to_string())),
        "the request reached the engine: {tuples:?}"
    );
    assert!(
        tuples.contains(&("done".to_string(), "A".to_string())),
        "the engine reported the end, so the turn could end: {tuples:?}"
    );
    // The place is up: another request is answered, not queued behind the one
    // that left.
    let (status, body) = server.post("/v1/chat/completions", chat("A")).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        body["choices"][0]["message"]["content"], "Thinking.</think>answer of A",
        "{body}"
    );
}

/// Python: `serve/tests/test_parallel.py::ParallelService::test_the_session_header_pins_the_replica`
/// (`basalt-card-choice`) - the session header names the flow, and a pool keeps
/// that flow on the replica it landed on even when another replica is the less
/// busy one (rule P2 step 2: the session's replica wins while it is no more
/// than `PREFERENCE_GAP` further along).
///
/// The witness is each engine's own bookkeeping: two fake engines, one per
/// replica, and the `("gen", model)` pair each records.
#[tokio::test]
async fn the_session_header_pins_the_replica_of_a_pool() {
    let gate = Gate::new();
    let first = Arc::new(FakeBackend::builder("A").gate_generate(Arc::clone(&gate)).build());
    let second = Arc::new(FakeBackend::builder("A").build());
    let server = TestServer::start_pool(
        "A",
        vec![
            Arc::clone(&first) as Arc<dyn ReplicaBackend>,
            Arc::clone(&second) as Arc<dyn ReplicaBackend>,
        ],
    )
    .await
    .expect("server");
    server.raise().await.expect("the engines start");

    // One flow's first turn. It lands on the pool's first replica - a tie goes
    // to the first in pool order - and the engine holds the reply, so the turn
    // is still running when the next one arrives.
    let held = server.response(stream_request(&server, "flow-1")).await;
    assert!(
        wait_for(|| first.generating() == 1).await,
        "the first turn never reached an engine"
    );

    // The same flow's second turn: the pool keeps it on the replica the session
    // names, though the other replica is the least loaded of the two.
    let pinned = server.response(stream_request(&server, "flow-1")).await;
    assert!(
        wait_for(|| first.generating() == 2).await,
        "the session's flow left its replica: first {} second {}",
        first.generating(),
        second.generating()
    );
    assert_eq!(
        second.generating(),
        0,
        "the pool spread a sessioned flow over its replicas"
    );

    // A *different* flow is not pinned: with the first replica holding two
    // turns, the least loaded one is the other, and that is where this goes.
    // Without this the test above could pass on a pool that never spreads.
    let other = server.response(stream_request(&server, "flow-2")).await;
    assert!(
        wait_for(|| second.log().tuples().iter().any(|(kind, _)| kind == "gen")).await,
        "a different flow did not reach the other replica"
    );

    gate.release();
    drop(held);
    drop(pinned);
    drop(other);
}

/// A streamed chat request naming `session`, built but not sent.
fn stream_request(server: &TestServer, session: &str) -> Request {
    let mut request = chat("A");
    request["stream"] = json!(true);
    server.build_post(
        "/v1/chat/completions",
        request.to_string().into_bytes(),
        &[("x-session-id", session)],
    )
}
