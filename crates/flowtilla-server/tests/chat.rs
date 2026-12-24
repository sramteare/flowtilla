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

use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use axum::extract::Request;
use flowtilla_engine::backend::{
    Backend, Exit, Generation as EngineGeneration, LaunchSpec, ParkCheck, ParkOutcome, Ready, SpawnReport,
};
use flowtilla_engine::capabilities::Capabilities;
use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::fake_api::Gate;
use flowtilla_engine::generate::{ContentPart, GenRequest, GenStream, Lease as EngineLease, Prompt};
use flowtilla_engine::outcome::EngineResult;
use flowtilla_router::api::ReplicaBackend;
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

/// The queue beat a case whose engine is held on a gate runs under.
///
/// A streamed answer whose format primes reads the engine's prompt count before
/// its headers go out (`routes::turn`'s `Format::primed`), waiting at most the
/// beat left since the request's birth - and the fake engine speaks its count
/// only **after** its `generate` gate opens (`flowtilla_engine::fake`), so the
/// count cannot come before a gated generation and the wait can only run out on
/// its bound. The beat is what the wait costs such a case, so the case shortens
/// it: a second is far longer than a resident model's grant takes to land on any
/// box - the headers still go out on the driver's own wait and not on the beat
/// path's comment - and far shorter than the 10 s beat these cases would
/// otherwise stand.
const GATED_BEAT: Duration = Duration::from_secs(1);

/// [`raised`] with every model under [`GATED_BEAT`], for a case that holds its
/// engine on a gate.
async fn raised_gated(models: &[&str], backends: Vec<Arc<dyn ReplicaBackend>>) -> TestServer {
    let server = TestServer::start_with(models, backends, |cfg| cfg.queue_beat = GATED_BEAT)
        .await
        .expect("server");
    server.raise().await.expect("the engines start");
    server
}

/// Python: adapted: `serve/tests/test_router.py::Routing::test_every_api_routes_by_name`
/// - a request's tokens are the answer, joined, with the engine's own finish
/// reason; the Python asks every API and both models, this pins the OpenAI
/// shape with the engine's own reply.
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

/// Python: adapted: `Turns`' `test_a_stream_gets_keep_alives_and_then_its_reply` -
/// its reply half read frame by frame: the opening role chunk, the tokens and
/// `data: [DONE]`; the keep-alive half is
/// `the_keep_alive_beat_is_a_whole_comment` above.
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

/// Python: no test; covers `serve/api/openai.py` L52-55, the `finish_reason`
/// map the HTTP layer runs over the engine's `DONE` word: a reply that hits
/// `max_tokens` answers `"length"`, not `"stop"`. (The Python pins the
/// cap-through-a-stop in `Turns`' `test_a_reply_that_reaches_its_cap_during_a_stop_keeps_length`,
/// ported in `tests/failed_loads.rs`; the plain cap-through has no Python row.)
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

/// Python: adapted: `serve/tests/test_router.py::Routing::test_a_wrong_name_is_the_normal_error_with_no_swap`
/// - a name nothing serves is the caller's 404, not a queue wait; the Python
/// walks every API and every wrong name, this pins one chat 404 with its
/// error body. Two models: the single-model fallback (`serve/handler.py`
/// 806-810) is the one-model server's alone, so a wrong name is the 404 here.
#[tokio::test]
async fn an_unknown_model_is_a_404() {
    let server = raised(&["A", "B"], vec![fake_backend("A"), fake_backend("B")]).await;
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
    // The reply is held on a gate, so the prompt count a primed stream waits for
    // never arrives either: the case runs under the short beat that bounds that
    // wait ([`GATED_BEAT`]) so the disconnect it drives is a mid-stream one and
    // not a wait of the full default beat for headers that are already owed.
    let server = raised_gated(&["A"], vec![Arc::clone(&backend) as Arc<dyn ReplicaBackend>]).await;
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

/// Python: adapted: the answer rule of
/// `serve/tests/test_router.py::Routing::test_every_api_routes_by_name`, with
/// a reply longer than the engine's bounded token channel (review item 2): a
/// collected request reads its whole reply - all 100 tokens, `"stop"`, and the
/// count of them - not the first 64 answered as if they were all.
#[tokio::test]
async fn a_hundred_token_reply_is_whole_when_collected() {
    let tokens: Vec<String> = (0..100).map(|n| format!("t{n}")).collect();
    let backend = Arc::new(FakeBackend::builder("A").reply(tokens.clone()).build());
    let server = raised(&["A"], vec![Arc::clone(&backend) as Arc<dyn ReplicaBackend>]).await;
    let (status, body) = server.post("/v1/chat/completions", chat("A")).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        body["usage"]["completion_tokens"], 100,
        "the whole reply was read: {body}"
    );
    assert_eq!(
        body["choices"][0]["message"]["content"],
        tokens.concat(),
        "all 100 tokens arrived"
    );
    assert_eq!(body["choices"][0]["finish_reason"], "stop", "{body}");
}

/// Python: adapted: `serve/handler.py` 1070-1083 - the Python writes
/// `data: [DONE]` after the chunks of every stream that ran (`docs` review
/// item 2): a client that lets the reply pile up behind it still gets the
/// cut-off error and `[DONE]`, never a clean finish or a stream that just
/// stops at a token.
#[tokio::test]
async fn a_stream_with_a_slow_reader_ends_with_a_cut_off_error_and_done() {
    // Longer than the two buffers between the engine and a reader that is not
    // reading: the TOKEN_CHANNEL_CAPACITY-slot token channel and the frame
    // channel. The producer runs out of room, the request is cancelled as too
    // slow, and the cut-off error is the terminal event that must not be lost.
    let tokens: Vec<String> = (0..flowtilla_engine::generate::TOKEN_CHANNEL_CAPACITY + 200)
        .map(|n| format!("t{n}"))
        .collect();
    let backend = Arc::new(FakeBackend::builder("A").reply(tokens).build());
    let server = raised(&["A"], vec![Arc::clone(&backend) as Arc<dyn ReplicaBackend>]).await;
    let mut request = chat("A");
    request["stream"] = json!(true);
    let req = server.build_post("/v1/chat/completions", request.to_string().into_bytes(), &[]);
    // The slow reader: the body is read only after the engine ran to its end,
    // so the reply piles up past both channels.
    let response = server.response(req).await;
    assert!(
        wait_for(|| backend.generating() == 0).await,
        "the engine never finished: {:?}",
        backend.log().tuples()
    );
    let bytes = axum::body::to_bytes(response.into_body(), 8 << 20)
        .await
        .expect("the body reads");
    let text = String::from_utf8_lossy(&bytes).to_string();
    let frames: Vec<&str> = text.split("\n\n").filter(|frame| !frame.is_empty()).collect();
    assert!(
        !frames.iter().any(|frame| frame.contains(r#""finish_reason": "stop""#)),
        "a too-slow reply must not end with a clean finish: {text}"
    );
    assert!(
        frames
            .iter()
            .any(|frame| frame.contains("cut off") && frame.contains("server_error")),
        "the stream carries the cut-off error: {text}"
    );
    assert_eq!(
        frames.last().copied(),
        Some("data: [DONE]"),
        "the stream ends with [DONE]: {text}"
    );
}

/// Python: `serve/tests/test_server.py` L104-115, `MaxTokens`'
/// `test_unset_budget_is_the_rest_of_the_context` (`basalt-card-choice`) -
/// that class stands outside the §1a parity union (test_server.py contributes
/// its router classes only), so no table row carries it. The OpenAI rows of
/// its table: an absent budget, a `0`, a `null` and a `-1` all mean the rest
/// of the context, which this engine answers as the whole reply, uncapped.
#[tokio::test]
async fn unset_budget_is_the_rest_of_the_context() {
    let backend = Arc::new(
        FakeBackend::builder("A")
            .reply(vec!["one".into(), "two".into(), "three".into()])
            .build(),
    );
    let server = raised(&["A"], vec![Arc::clone(&backend) as Arc<dyn ReplicaBackend>]).await;
    for budget in [
        json!({"max_tokens": -1}),
        json!({"max_tokens": 0}),
        json!({}),
        json!({"max_tokens": null}),
        json!({"max_completion_tokens": -1}),
        json!({"max_completion_tokens": null, "max_tokens": null}),
    ] {
        let mut request = chat("A");
        for (key, value) in budget.as_object().expect("a budget object") {
            request[key] = value.clone();
        }
        let (status, body) = server.post("/v1/chat/completions", request).await;
        assert_eq!(status, 200, "{budget}: {body}");
        assert_eq!(
            body["choices"][0]["message"]["content"], "onetwothree",
            "{budget}: the rest of the context is the whole reply: {body}"
        );
        assert_eq!(body["choices"][0]["finish_reason"], "stop", "{budget}: {body}");
    }
}

/// Python: `serve/tests/test_server.py` L116-127, `MaxTokens`'
/// `test_explicit_budget_is_honoured` (`basalt-card-choice`) - outside the §1a
/// parity union like its sibling above, so no table row carries it. The first
/// named key wins and its number is the cap. A `0` in the first key is no
/// budget at all, and `_checked_max_tokens`' `if not picked and v` asks the
/// next key.
#[tokio::test]
async fn explicit_budget_is_honoured() {
    let backend = Arc::new(
        FakeBackend::builder("A")
            .reply(vec!["one".into(), "two".into(), "three".into()])
            .build(),
    );
    let server = raised(&["A"], vec![Arc::clone(&backend) as Arc<dyn ReplicaBackend>]).await;
    for budget in [
        json!({"max_tokens": 2}),
        json!({"max_completion_tokens": 2}),
        json!({"max_completion_tokens": 2, "max_tokens": 3}),
        json!({"max_completion_tokens": 0, "max_tokens": 2}),
    ] {
        let mut request = chat("A");
        for (key, value) in budget.as_object().expect("a budget object") {
            request[key] = value.clone();
        }
        let (status, body) = server.post("/v1/chat/completions", request).await;
        assert_eq!(status, 200, "{budget}: {body}");
        assert_eq!(
            body["choices"][0]["message"]["content"], "onetwo",
            "{budget}: two tokens is two tokens: {body}"
        );
        assert_eq!(body["choices"][0]["finish_reason"], "length", "{budget}: {body}");
    }
}

/// Python: adapted: `serve/handler.py` 120-133 `_checked_max_tokens` raises
/// before any streaming for a budget that is not a whole integer - a bool
/// included, whatever Python's `isinstance` thinks of it - or is below -1,
/// and `serve/handler.py` 845-848 answers the raise as the 400
/// `invalid_request_error` with the checker's own words.
#[tokio::test]
async fn a_budget_that_is_not_a_whole_number_answers_400() {
    let server = raised(&["A"], vec![fake_backend("A")]).await;
    for (budget, message) in [
        (json!({"max_tokens": true}), "max_tokens: expected an integer, not True"),
        (
            json!({"max_tokens": false}),
            "max_tokens: expected an integer, not False",
        ),
        (json!({"max_tokens": "5"}), "max_tokens: expected an integer, not '5'"),
        (json!({"max_tokens": 1.5}), "max_tokens: expected an integer, not 1.5"),
        (
            json!({"max_completion_tokens": true, "max_tokens": 5}),
            "max_completion_tokens: expected an integer, not True",
        ),
        (
            json!({"max_tokens": -2}),
            "max_tokens: expected an integer >= -1, not -2",
        ),
        (
            json!({"max_completion_tokens": 5, "max_tokens": -2}),
            "max_tokens: expected an integer >= -1, not -2",
        ),
    ] {
        let mut request = chat("A");
        for (key, value) in budget.as_object().expect("a budget object") {
            request[key] = value.clone();
        }
        let (status, body) = server.post("/v1/chat/completions", request).await;
        assert_eq!(status, 400, "{budget}: {body}");
        assert_eq!(body["error"]["type"], "invalid_request_error", "{body}");
        assert_eq!(body["error"]["message"], message, "{budget}: {body}");
    }
}

/// Python: adapted: `serve/handler.py` 353-363 - `_take_turn` holds its SSE
/// headers until a full `QUEUE_BEAT_S` of waiting has run, so a stream the
/// join or the load refuses inside one beat is answered with its **real
/// status**, not with a 200 stream carrying an error frame (the opposite row
/// is
/// `serve/tests/test_router.py::Turns::test_a_stream_that_waited_gets_the_error_in_its_own_form`:
/// a request that waits past the beat gets its headers and the error on the
/// stream). The engine here is wired but never started, so the refusal lands
/// long before the beat.
#[tokio::test]
async fn a_stream_refused_at_once_answers_its_real_status() {
    let server = TestServer::start(&["A"], vec![fake_backend("A")])
        .await
        .expect("server");
    let mut request = chat("A");
    request["stream"] = json!(true);
    let req = server.build_post("/v1/chat/completions", request.to_string().into_bytes(), &[]);
    let answer = server.response(req).await;
    assert_eq!(
        answer.status(),
        503,
        "the refusal keeps its status: {:?}",
        answer.status()
    );
    assert_ne!(
        answer.headers()[axum::http::header::CONTENT_TYPE],
        "text/event-stream",
        "no SSE headers went out for a refused stream"
    );
    let bytes = axum::body::to_bytes(answer.into_body(), 8 << 20)
        .await
        .expect("the body reads");
    let body: Value = serde_json::from_slice(&bytes).expect("the refusal is the error object");
    assert_eq!(body["error"]["type"], "server_error", "{body}");
}

/// Python: adapted: rule R4.10 over the streamed door - the load the room
/// check refuses answers 503 with `Retry-After` (`serve/startup.py` 16, caught
/// before every other refusal at `serve/handler.py` 845-846), and a streamed
/// request refused inside its first beat gets exactly that answer: the rig is
/// the one `tests/refusals.rs` builds for the load route - a cold model
/// carrying the need a previous start measured, over a machine reading under
/// the floor.
#[tokio::test]
async fn a_stream_refused_by_the_load_answers_503_with_retry_after() {
    let (_handle, app) = refusal_server();
    let req = axum::extract::Request::builder()
        .method(axum::http::Method::POST)
        .uri("http://127.0.0.1/v1/chat/completions")
        .header(axum::http::header::HOST, "127.0.0.1")
        .header(axum::http::header::CONTENT_TYPE, "application/json")
        .body(axum::body::Body::from(
            chat_with("A", &[("stream", json!(true))]).to_string(),
        ))
        .expect("the request builds");
    let answer = tower::ServiceExt::oneshot(app, req).await.expect("the app answers");
    assert_eq!(answer.status(), 503, "the RAM refusal keeps its status");
    assert_eq!(
        answer
            .headers()
            .get(axum::http::header::RETRY_AFTER)
            .and_then(|v| v.to_str().ok()),
        Some("5"),
        "the streamed refusal carries Retry-After too: {:?}",
        answer.headers()
    );
    assert_ne!(
        answer.headers()[axum::http::header::CONTENT_TYPE],
        "text/event-stream",
        "no SSE headers went out for a refused stream"
    );
}

/// The same refusal for a request that is **not** streamed answers the same
/// 503 + `Retry-After` (the rule is the refusal's, not the stream's).
#[tokio::test]
async fn a_collect_refused_by_the_load_answers_503_with_retry_after() {
    let (_handle, app) = refusal_server();
    let req = axum::extract::Request::builder()
        .method(axum::http::Method::POST)
        .uri("http://127.0.0.1/v1/chat/completions")
        .header(axum::http::header::HOST, "127.0.0.1")
        .header(axum::http::header::CONTENT_TYPE, "application/json")
        .body(axum::body::Body::from(chat("A").to_string()))
        .expect("the request builds");
    let answer = tower::ServiceExt::oneshot(app, req).await.expect("the app answers");
    assert_eq!(answer.status(), 503, "the RAM refusal keeps its status");
    assert_eq!(
        answer
            .headers()
            .get(axum::http::header::RETRY_AFTER)
            .and_then(|v| v.to_str().ok()),
        Some("5"),
        "the refusal asks for a retry (rule R4.10)"
    );
}

/// Python: `serve/tests/test_router.py::Turns::test_a_stream_gets_keep_alives_and_then_its_reply`
/// read down to the bytes (review item 4): the beat is the Python's
/// `b": keep-alive\n\n"` (`serve/handler.py` 360, 1068) - a comment **and** its
/// blank line, one complete SSE event, not a half-written one whose blank line
/// the next beat has to supply.
#[tokio::test]
async fn the_keep_alive_beat_is_a_whole_comment() {
    use futures_util::StreamExt;
    let gate = Gate::new();
    let log = flowtilla_engine::fake_api::FakeLog::new();
    let a = Arc::new(
        FakeBackend::builder("A")
            .log(Arc::clone(&log))
            .gate_generate(Arc::clone(&gate))
            .build(),
    );
    let b = Arc::new(FakeBackend::builder("B").log(Arc::clone(&log)).build());
    let server = TestServer::start_cold_with(
        &["A", "B"],
        vec![
            Arc::clone(&a) as Arc<dyn ReplicaBackend>,
            Arc::clone(&b) as Arc<dyn ReplicaBackend>,
        ],
        |cfg| {
            cfg.queue_beat = Duration::from_millis(20);
            cfg.control_wait = Duration::from_secs(10);
        },
    )
    .await
    .expect("the server listens");
    // A reply held on A: B's stream waits for the swap behind it.
    let driver = server.driver();
    let running = tokio::spawn(async move { driver.post("/v1/chat/completions", chat("A")).await });
    assert!(
        wait_for(|| a.generating() == 1).await,
        "the held reply never reached the engine"
    );
    let mut request = chat("B");
    request["stream"] = json!(true);
    let req = server.build_post("/v1/chat/completions", request.to_string().into_bytes(), &[]);
    let answer = tokio::time::timeout(Duration::from_secs(10), server.response(req))
        .await
        .expect("the headers come");
    assert_eq!(answer.status(), 200);
    let mut frames = answer.into_body().into_data_stream();
    let mut seen = String::new();
    let beat = tokio::time::timeout(Duration::from_secs(10), async {
        while !seen.contains(": keep-alive") {
            match frames.next().await {
                Some(Ok(chunk)) => seen.push_str(&String::from_utf8_lossy(&chunk)),
                Some(Err(_)) | None => break,
            }
        }
    })
    .await;
    assert!(beat.is_ok(), "the queue's keep-alive beat never arrived");
    // The exact bytes: comment line, blank line - `b": keep-alive\n\n"`.
    assert!(
        seen.contains(": keep-alive\n\n"),
        "the beat is a whole comment: {seen:?}"
    );
    gate.release();
    let (status, body) = tokio::time::timeout(Duration::from_secs(10), running)
        .await
        .expect("A's reply ends")
        .expect("no wait");
    assert_eq!(status, 200, "{body}");
}

/// Python: adapted: `serve/tests/test_router.py::Turns::test_a_failed_load_fails_its_batch_once_and_the_queue_goes_on`
/// (`basalt-card-choice`) beside `serve/handler.py` 880-887's `finally`, which
/// calls `router.leave(self.turn)` whatever happened after the grant: a request
/// whose generation the engine refused (the engine is not up, a stale lease,
/// the engine call timed out) still ends its turn, so the replica is free
/// again - `/v1/unload` answers and does not stay 409 `model_busy`.
#[tokio::test]
async fn a_refused_generation_ends_the_turn() {
    // The engine is wired but never started: the grant stands (the replica is
    // resident in the core's books) and the generation is refused.
    let server = TestServer::start(&["A"], vec![fake_backend("A")])
        .await
        .expect("server");
    let (status, body) = server.post("/v1/chat/completions", chat("A")).await;
    assert_eq!(status, 503, "the refused generation answers the death 503: {body}");
    let (status, body) = server
        .post_json("/v1/unload", json!({"model": "A"}).to_string().into_bytes(), &[])
        .await;
    assert_eq!(
        status, 200,
        "a refused generation leaked its turn and pinned the replica: {body}"
    );
}

/// The streamed shape of the same leak (probe `p1_stream_refused`): the refusal
/// rides the stream instead of a status code, and the turn still ends - the
/// replica answers `/v1/unload` afterwards.
#[tokio::test]
async fn a_stream_refused_generation_ends_the_turn() {
    let server = TestServer::start(&["A"], vec![fake_backend("A")])
        .await
        .expect("server");
    let mut request = chat("A");
    request["stream"] = json!(true);
    let (_status, _body) = server.post("/v1/chat/completions", request).await;
    let (status, body) = server
        .post_json("/v1/unload", json!({"model": "A"}).to_string().into_bytes(), &[])
        .await;
    assert_eq!(status, 200, "a refused streamed generation leaked its turn: {body}");
}

/// The collected (non-streamed) shape of
/// `serve/tests/test_router.py::Turns::test_a_client_that_leaves_gives_its_place_up`:
/// the streamed way runs in a task that outlives the handler, but a collect
/// ends inside the handler future itself - so a client that leaves makes hyper
/// drop that future, and the turn must still end: the engine is cancelled,
/// reports its end, and the replica is free again - `/v1/unload` answers and
/// does not stay 409 `model_busy`. The client leaving is here the abort of the
/// task standing in the request, which drops the handler future exactly as a
/// dropped socket does.
#[tokio::test]
async fn a_collect_client_that_leaves_ends_the_turn() {
    let gate = Gate::new();
    let backend = Arc::new(FakeBackend::builder("A").gate_generate(Arc::clone(&gate)).build());
    let server = raised(&["A"], vec![Arc::clone(&backend) as Arc<dyn ReplicaBackend>]).await;
    // The collect runs in a task of its own so the test can abort it: that is
    // the client leaving mid-reply.
    let driver = server.driver();
    let leaving = tokio::spawn(async move { driver.post("/v1/chat/completions", chat("A")).await });
    assert!(
        wait_for(|| backend.generating() == 1).await,
        "the request never reached the engine"
    );
    // The client leaves: the handler future is dropped on its next wake-up.
    leaving.abort();
    // The engine learns of the cancel from the guard and lets go of the reply.
    gate.release();
    assert!(
        wait_for(|| backend.generating() == 0).await,
        "the engine never released the request: {:?}",
        backend.log().tuples()
    );
    // The turn ends whatever the handler became: the replica is free within a
    // bounded wait, and `/v1/unload` answers ok instead of 409 `model_busy`.
    let mut status = 0;
    let mut body = Value::Null;
    for _ in 0..100 {
        (status, body) = server
            .post_json("/v1/unload", json!({"model": "A"}).to_string().into_bytes(), &[])
            .await;
        if status == 200 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert_eq!(status, 200, "the dropped collect pinned its replica: {body}");
}

/// A normal collect still ends its turn - exactly once: the engine saw one
/// generation and reported one end, the router freed the replica (the next
/// collect runs, and `/v1/unload` after it answers ok), and no second end of
/// the same turn disturbs the turn it follows: a queued request runs after the
/// ended one and is answered whole. The router answers a duplicate report of
/// one turn with a log line and nothing else (its tombstone and lease
/// checks), so the second end itself is caught by the guard's own end-once
/// debug assertion: a path that ended the turn and left the guard armed
/// panics this test at the drop.
#[tokio::test]
async fn a_normal_collect_ends_the_turn_once() {
    let backend = Arc::new(
        FakeBackend::builder("A")
            .reply(vec!["one".into(), "two".into()])
            .build(),
    );
    let server = raised(&["A"], vec![Arc::clone(&backend) as Arc<dyn ReplicaBackend>]).await;
    let (status, body) = server.post("/v1/chat/completions", chat("A")).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["choices"][0]["message"]["content"], "onetwo", "{body}");
    assert!(
        wait_for(|| backend.generating() == 0).await,
        "the engine never finished: {:?}",
        backend.log().tuples()
    );
    // One turn, so one generation and one engine end - and the turn ended:
    // the model is free again for the control route.
    let tuples = backend.log().tuples();
    assert_eq!(
        tuples.iter().filter(|t| t.0 == "gen").count(),
        1,
        "one request ran one generation: {tuples:?}"
    );
    assert_eq!(
        tuples.iter().filter(|t| t.0 == "done").count(),
        1,
        "the engine reported the end once: {tuples:?}"
    );
    // The turn followed its request out of the books: a second collect runs on
    // the same replica, and the queue behind it drains - the ends did not
    // double-report and disturb what came after.
    let held = server.driver();
    let first = tokio::spawn(async move { held.post("/v1/chat/completions", chat("A")).await });
    let second = server.post("/v1/chat/completions", chat("A")).await;
    let first = tokio::time::timeout(Duration::from_secs(10), first)
        .await
        .expect("the first request ends")
        .expect("no wait");
    assert_eq!(first.0, 200, "{:?}", first.1);
    assert_eq!(second.0, 200, "{:?}", second.1);
    assert!(
        wait_for(|| backend.log().tuples().iter().filter(|t| t.0 == "done").count() == 3).await,
        "the engine ends: {:?}",
        backend.log().tuples()
    );
    let (status, body) = server
        .post_json("/v1/unload", json!({"model": "A"}).to_string().into_bytes(), &[])
        .await;
    assert_eq!(status, 200, "a normal collect leaked or double-ended its turn: {body}");
}

/// Python: adapted: `serve/tests/test_router.py::Turns::test_a_client_that_leaves_gives_its_place_up`
/// read down to the queue (review C1): a streamed request that leaves while
/// its turn is still **queued** - never granted - leaves the turn at once, as
/// Python's `_take_turn` polls its `cancel` and raises `ClientGone`
/// (`serve/handler.py` 352-357) and the request `finally` does (878-884).
/// Without the leave the phantom turn stays queued and `/v1/unload` of the
/// model answers 409 `model_busy` ("running or queued") until the turn
/// reaches the head - which never comes while the model ahead of it is held.
///
/// The rig is `the_keep_alive_beat_is_a_whole_comment`'s: A's reply is held
/// on the engine, so B's stream queues behind the swap; the client leaving is
/// the drop of the response body, which is what a disconnect does.
#[tokio::test]
async fn a_queued_stream_whose_client_leaves_frees_its_model() {
    use futures_util::StreamExt;
    let gate = Gate::new();
    let a = Arc::new(FakeBackend::builder("A").gate_generate(Arc::clone(&gate)).build());
    let b = Arc::new(FakeBackend::builder("B").build());
    let server = TestServer::start_cold_with(
        &["A", "B"],
        vec![Arc::clone(&a) as Arc<dyn ReplicaBackend>, b as Arc<dyn ReplicaBackend>],
        |cfg| {
            cfg.queue_beat = Duration::from_millis(20);
            // The wait must outlive the disconnect: the fix is proven by the
            // client leaving, not by the bound running out.
            cfg.control_wait = Duration::from_secs(10);
        },
    )
    .await
    .expect("the server listens");
    let driver = server.driver();
    let held = tokio::spawn(async move { driver.post("/v1/chat/completions", chat("A")).await });
    assert!(
        wait_for(|| a.generating() == 1).await,
        "the held reply never reached the engine"
    );
    let req = server.build_post(
        "/v1/chat/completions",
        chat_with("B", &[("stream", json!(true))]).to_string().into_bytes(),
        &[],
    );
    let answer = tokio::time::timeout(Duration::from_secs(10), server.response(req))
        .await
        .expect("the headers come");
    let mut frames = answer.into_body().into_data_stream();
    let mut seen = String::new();
    tokio::time::timeout(Duration::from_secs(10), async {
        while !seen.contains(": keep-alive") {
            match frames.next().await {
                Some(Ok(chunk)) => seen.push_str(&String::from_utf8_lossy(&chunk)),
                Some(Err(_)) | None => break,
            }
        }
    })
    .await
    .expect("the queue's beat arrives: the request is queued");
    // The client leaves: the driver's `tx.closed()` ends the wait, and the
    // queued turn is left with it.
    drop(frames);
    // The queue is free: `/v1/unload` of B answers, not 409 `model_busy`.
    let mut status = 0;
    let mut body = Value::Null;
    for _ in 0..100 {
        (status, body) = server
            .post_json("/v1/unload", json!({"model": "B"}).to_string().into_bytes(), &[])
            .await;
        if status == 200 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert_eq!(status, 200, "the queued stream leaked its turn: {body}");
    // The rig ends: A's held reply is released and answered.
    gate.release();
    let ended = tokio::time::timeout(Duration::from_secs(10), held).await;
    assert!(ended.is_ok(), "the held request never ended after the gate");
}

/// The collect shape of the same leak (review C1): a request whose grant
/// never arrives answers the bounded-wait 503 when `control_wait` runs out -
/// and its queued turn is left with it, as Python's `_end_request` leaves
/// whatever ended the request (`serve/handler.py` 878-884). Without the
/// leave the phantom stays queued and `/v1/unload` of the model answers 409
/// `model_busy`.
#[tokio::test]
async fn a_request_whose_control_wait_runs_out_leaves_its_turn() {
    let gate = Gate::new();
    let a = Arc::new(FakeBackend::builder("A").gate_generate(Arc::clone(&gate)).build());
    let b = Arc::new(FakeBackend::builder("B").build());
    let server = TestServer::start_cold_with(
        &["A", "B"],
        vec![Arc::clone(&a) as Arc<dyn ReplicaBackend>, b as Arc<dyn ReplicaBackend>],
        |cfg| {
            // Short enough that the queued wait runs out inside the test,
            // long enough for A's own load and grant to land first.
            cfg.control_wait = Duration::from_secs(1);
        },
    )
    .await
    .expect("the server listens");
    let driver = server.driver();
    let held = tokio::spawn(async move { driver.post("/v1/chat/completions", chat("A")).await });
    assert!(
        wait_for(|| a.generating() == 1).await,
        "the held reply never reached the engine"
    );
    // B's request queues behind the swap; the grant never comes while A is
    // held, and the wait runs out at its bound.
    let (status, body) = server.post("/v1/chat/completions", chat("B")).await;
    assert_eq!(
        status, 503,
        "the wait that ran out answers the bounded-wait 503: {body}"
    );
    // The turn is left: `/v1/unload` of B answers, not 409 `model_busy`.
    let mut status = 0;
    let mut body = Value::Null;
    for _ in 0..100 {
        (status, body) = server
            .post_json("/v1/unload", json!({"model": "B"}).to_string().into_bytes(), &[])
            .await;
        if status == 200 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert_eq!(status, 200, "the wait that ran out leaked its turn: {body}");
    gate.release();
    let ended = tokio::time::timeout(Duration::from_secs(10), held).await;
    assert!(ended.is_ok(), "the held request never ended after the gate");
}

/// The other side of review C1's invariant: the grant taken is the request's
/// own, and the pre-grant guard owes it no leave. A leave beside the grant
/// would free the replica in the router's books while the engine still
/// decodes - `/v1/unload` would answer instead of 409 `model_busy` - and the
/// turn would be reported twice. The request ends on the engine's word once,
/// and the model is free afterwards.
#[tokio::test]
async fn a_granted_request_is_left_exactly_once() {
    use futures_util::StreamExt;
    let gate = Gate::new();
    let backend = Arc::new(FakeBackend::builder("A").gate_generate(Arc::clone(&gate)).build());
    // The engine is held on a gate, so its prompt count - what a primed stream
    // waits for before its headers - cannot arrive either: the case runs under
    // the short beat that bounds that wait ([`GATED_BEAT`]) instead of the
    // default one it would else stand.
    let server = raised_gated(&["A"], vec![Arc::clone(&backend) as Arc<dyn ReplicaBackend>]).await;
    let req = server.build_post(
        "/v1/chat/completions",
        chat_with("A", &[("stream", json!(true))]).to_string().into_bytes(),
        &[],
    );
    let answer = tokio::time::timeout(Duration::from_secs(10), server.response(req))
        .await
        .expect("the headers come");
    assert_eq!(answer.status(), 200);
    let mut frames = answer.into_body().into_data_stream();
    // The opening frame: the grant landed and the driver runs - the request
    // is on the engine, held on the gate.
    let first = tokio::time::timeout(Duration::from_secs(10), frames.next())
        .await
        .expect("the opening chunk comes")
        .expect("a frame");
    let text = String::from_utf8_lossy(&first.unwrap()).to_string();
    assert!(text.contains("\"role\": \"assistant\""), "the opening chunk: {text}");
    // The request runs: its turn is the request's own. Poll `/v1/unload`
    // through a window - a leave beside the grant would turn the answer to
    // 200 once the router had it.
    for _ in 0..20 {
        let (status, body) = server
            .post_json("/v1/unload", json!({"model": "A"}).to_string().into_bytes(), &[])
            .await;
        assert_eq!(status, 409, "a running request's turn was reported twice: {body}");
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    // The reply runs to its end - `[DONE]` last - and the turn ends once.
    gate.release();
    let mut seen = String::new();
    while !seen.contains("[DONE]") {
        match tokio::time::timeout(Duration::from_secs(10), frames.next()).await {
            Ok(Some(Ok(chunk))) => seen.push_str(&String::from_utf8_lossy(&chunk)),
            _ => break,
        }
    }
    assert!(seen.contains("[DONE]"), "the reply never ended: {seen}");
    let mut status = 0;
    let mut body = Value::Null;
    for _ in 0..100 {
        (status, body) = server
            .post_json("/v1/unload", json!({"model": "A"}).to_string().into_bytes(), &[])
            .await;
        if status == 200 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert_eq!(status, 200, "the request's turn never ended: {body}");
}

/// Review C2: the engine's silence is not the handler's bound. A stream whose
/// engine stays quiet past the old 60 s `WRITE_STALL` survives it - a prefill
/// longer than any handler bound is legitimate, and the Python's stream has no
/// handler-side silence bound at all - gets its `: keep-alive` comments every
/// `KEEPALIVE_S` (`serve/service.py` 73) while the engine is quiet, and ends
/// with the answer and `[DONE]` (`serve/handler.py` 1068-1070, 1074).
///
/// The clock is paused (`start_paused`, the seam `tests/fake_api.rs`'s gate
/// bound and the router's `actor_pid` tests already use): the 70 s of silence
/// and the seven beats run as virtual time, ticked by the fake gate's own
/// 10 ms poll while every task stands parked.
#[tokio::test(start_paused = true)]
async fn a_stream_survives_engine_silence_and_gets_keep_alives() {
    use futures_util::StreamExt;
    let gate = Gate::new();
    let backend = Arc::new(
        FakeBackend::builder("A")
            .gate_generate(Arc::clone(&gate))
            .reply(vec!["hello".into()])
            .build(),
    );
    let server = raised(&["A"], vec![Arc::clone(&backend) as Arc<dyn ReplicaBackend>]).await;
    let req = server.build_post(
        "/v1/chat/completions",
        chat_with("A", &[("stream", json!(true))]).to_string().into_bytes(),
        &[],
    );
    let answer = tokio::time::timeout(Duration::from_secs(30), server.response(req))
        .await
        .expect("the headers come");
    assert_eq!(answer.status(), 200);
    let mut frames = answer.into_body().into_data_stream();
    // The opening chunk, then seven beats of silence - 70 s of virtual time,
    // past the old 60 s bound.
    let mut seen = String::new();
    let mut beats = 0;
    while beats < 7 {
        match tokio::time::timeout(Duration::from_secs(30), frames.next()).await {
            Ok(Some(Ok(chunk))) => {
                let text = String::from_utf8_lossy(&chunk).to_string();
                seen.push_str(&text);
                if text.contains(": keep-alive") {
                    beats += 1;
                }
            }
            Ok(Some(Err(_)) | None) | Err(_) => break,
        }
    }
    assert!(
        beats >= 7,
        "the quiet engine stopped sending keep-alives after {beats}: {seen}"
    );
    // The engine answers now - after the silence.
    gate.release();
    while !seen.contains("[DONE]") {
        match tokio::time::timeout(Duration::from_secs(30), frames.next()).await {
            Ok(Some(Ok(chunk))) => seen.push_str(&String::from_utf8_lossy(&chunk)),
            Ok(Some(Err(_)) | None) | Err(_) => break,
        }
    }
    assert!(seen.contains("hello"), "the reply never came through: {seen}");
    assert!(seen.contains("[DONE]"), "the stream never ended: {seen}");
}

/// Review C2, the collect shape: a non-stream request whose engine stays quiet
/// past the old 60 s bound just waits - the Python's collect reads its whole
/// stream (`serve/handler.py` 1064-1065, `openai_collect` skips the heartbeats,
/// `serve/api/openai.py` 178) - and answers 200 with the whole answer when the
/// engine finally speaks. Same paused clock as the stream test.
#[tokio::test(start_paused = true)]
async fn a_collect_waits_out_engine_silence_and_answers() {
    let gate = Gate::new();
    let backend = Arc::new(
        FakeBackend::builder("A")
            .gate_generate(Arc::clone(&gate))
            .reply(vec!["hello".into()])
            .build(),
    );
    let server = raised(&["A"], vec![Arc::clone(&backend) as Arc<dyn ReplicaBackend>]).await;
    let driver = server.driver();
    let pending = tokio::spawn(async move { driver.post("/v1/chat/completions", chat("A")).await });
    assert!(
        wait_for(|| backend.generating() == 1).await,
        "the request never reached the engine"
    );
    // The silence runs past the old bound - 61 s of virtual time - and the
    // engine answers.
    tokio::time::sleep(Duration::from_secs(61)).await;
    gate.release();
    let (status, body) = tokio::time::timeout(Duration::from_secs(30), pending)
        .await
        .expect("the collect answers")
        .expect("no panic");
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["choices"][0]["message"]["content"], "hello", "{body}");
}

/// The bound that stays (review C2): a client that stops reading still gets
/// the 60 s `WRITE_STALL` on the route's own writes. The reply is longer than
/// the frame channel holds, so the channel fills and the driver's write
/// blocks; past the bound the request ends, the engine's end is reported and
/// the model is free - `/v1/unload` answers instead of staying 409.
#[tokio::test(start_paused = true)]
async fn a_client_that_stops_reading_still_hits_the_write_bound() {
    let tokens: Vec<String> = (0..200).map(|n| format!("t{n}")).collect();
    let backend = Arc::new(FakeBackend::builder("A").reply(tokens).build());
    let server = raised(&["A"], vec![Arc::clone(&backend) as Arc<dyn ReplicaBackend>]).await;
    let req = server.build_post(
        "/v1/chat/completions",
        chat_with("A", &[("stream", json!(true))]).to_string().into_bytes(),
        &[],
    );
    let answer = tokio::time::timeout(Duration::from_secs(30), server.response(req))
        .await
        .expect("the headers come");
    assert_eq!(answer.status(), 200);
    // The client stops reading: `answer` is held - never dropped, which would
    // be the client leaving - and never polled. Past the 60 s write bound the
    // request ends and the model is free.
    tokio::time::sleep(Duration::from_secs(61)).await;
    let mut status = 0;
    let mut body = Value::Null;
    for _ in 0..20 {
        (status, body) = server
            .post_json("/v1/unload", json!({"model": "A"}).to_string().into_bytes(), &[])
            .await;
        if status == 200 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert_eq!(status, 200, "the write bound never ended the stalled stream: {body}");
    drop(answer);
}

/// Python: adapted: `serve/tests/test_router.py::PoolRouting::test_session_follows_last_replica_until_load_gap_is_two`
/// - the session header names the flow, and a pool keeps that flow on the
/// replica it landed on even when another replica is the less busy one (rule
/// P2 step 2: the session's replica wins while it is no more than
/// `PREFERENCE_GAP` further along). The Python walks the gap to the spill at
/// the bound; this pins the pin over HTTP, and the spill at the bound is
/// `tests/pools.rs`'s.
///
/// The witness is each engine's own bookkeeping: two fake engines, one per
/// replica, and the `("gen", model)` pair each records.
#[tokio::test]
async fn the_session_header_pins_the_replica_of_a_pool() {
    let gate = Gate::new();
    let first = Arc::new(FakeBackend::builder("A").gate_generate(Arc::clone(&gate)).build());
    let second = Arc::new(FakeBackend::builder("A").build());
    // The held turns are held on a gate, so no primed stream on the gated
    // replica can be answered its prompt count: the pool runs under the short
    // beat that bounds that wait ([`GATED_BEAT`]) so each held request's headers
    // arrive on it, which is what the pin below is read from.
    let server = TestServer::start_pool_with(
        "A",
        vec![
            Arc::clone(&first) as Arc<dyn ReplicaBackend>,
            Arc::clone(&second) as Arc<dyn ReplicaBackend>,
        ],
        |cfg| cfg.queue_beat = GATED_BEAT,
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

/// A chat body for `model` with extra fields.
fn chat_with(model: &str, extra: &[(&str, Value)]) -> Value {
    let mut body = chat(model);
    for (key, value) in extra {
        body[key] = value.clone();
    }
    body
}

/// Python: `serve/handler.py` 96 `HTTP_BODY_S` and 158 `timeout = HTTP_BODY_S`
/// (`StreamRequestHandler.setup` puts the deadline on the connection, so every
/// body read carries it), and `_read` (226-231): a read that stops arriving
/// becomes `BadBody(408, "the request body stopped arriving")` with
/// `close_connection = True`, which the `except BadBody` arm of a chat path
/// (858-863) answers 408 + `invalid_request_error` and then closes.
///
/// The reviewer's scenario verbatim: `POST /v1/chat/completions` with
/// `Content-Length: 1048576` over a real socket and then no body bytes. Before
/// the fix the handler future parks on the body until the socket closes and
/// the test times out with no answer; after it the stalled read answers 408 at
/// `HTTP_BODY_S` and the connection closes.
///
/// `#[ignore]`d in the everyday run because its bound is the real 60 s wall
/// clock (the nextest `slow-timeout` warns on it); the in-crate reader tests in
/// `src/routes/chat.rs` prove the same bound at a 50 ms idle, and the fix
/// round's plant run executes this full-clock scenario with
/// `--run-ignored ignored-only`.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "the read bound is the real 60 s HTTP_BODY_S; run with --run-ignored ignored-only"]
async fn a_stalled_chat_body_answers_408() {
    let server = raised(&["A"], vec![fake_backend("A")]).await;
    let port: u16 = server
        .url()
        .rsplit(':')
        .next()
        .and_then(|p| p.parse().ok())
        .expect("the test server's port");
    // A blocking socket on a blocking thread: tokio's `io-util` feature is not
    // in this crate's graph, and the server's tasks keep running on the
    // runtime's other workers while this one waits.
    let got = tokio::task::spawn_blocking(move || {
        use std::io::{Read, Write};
        let mut socket = std::net::TcpStream::connect(("127.0.0.1", port)).expect("the server takes the connection");
        socket
            .write_all(
                b"POST /v1/chat/completions HTTP/1.1\r\n\
                   Host: 127.0.0.1\r\n\
                   Content-Type: application/json\r\n\
                   Content-Length: 1048576\r\n\
                   \r\n",
            )
            .expect("the headers are sent");
        // ... and then no body bytes: the handler parks on the body read.
        socket
            .set_read_timeout(Some(Duration::from_secs(75)))
            .expect("the read bound stands");
        let mut got: Vec<u8> = Vec::new();
        let mut buf = [0_u8; 4096];
        loop {
            match socket.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    got.extend_from_slice(&buf[..n]);
                    if String::from_utf8_lossy(&got).contains('}') {
                        break;
                    }
                }
            }
        }
        got
    })
    .await
    .expect("the probe thread joins");
    assert!(
        !got.is_empty(),
        "the stalled body parked the handler: no answer within 75 s"
    );
    let text = String::from_utf8_lossy(&got).to_lowercase();
    assert!(text.starts_with("http/1.1 408"), "the stalled read is a 408: {text}");
    assert!(
        text.contains("the request body stopped arriving"),
        "the BadBody's own words: {text}"
    );
    assert!(text.contains("connection: close"), "Python closes on the stall: {text}");
}

/// Python: `serve/frontend.py` 669-675 (`openai_to_messages`: `_object_list`
/// of `messages`, then "each message must have a string role") and
/// `serve/frontend.py` 554-566 (`_object_list`: `None` is empty, a
/// double-encoded JSON string decodes, anything else that is not a list of
/// objects raises), answered by `serve/handler.py` 863-867's `except
/// ValueError` - 400 `invalid_request_error` with the raiser's own words.
/// Before the fix Rust took `as_array().unwrap_or_default()` and answered 200
/// from an empty or partial prompt.
#[tokio::test]
async fn a_malformed_messages_field_answers_400() {
    let server = raised(&["A"], vec![fake_backend("A")]).await;
    for (messages, message) in [
        (
            json!("hi"),
            "messages must be a list of objects (a string was sent that is not JSON)",
        ),
        (
            r#"{"role": "user"}"#.parse::<Value>().expect("json"),
            "messages must be a list of objects",
        ),
        (json!([{"content": "hi"}]), "each message must have a string role"),
        (
            json!([{"role": "", "content": "hi"}]),
            "each message must have a string role",
        ),
        (
            json!([{"role": 5, "content": "hi"}]),
            "each message must have a string role",
        ),
        (json!([{"content": "hi"}, 5]), "messages must be a list of objects"),
        (json!([5]), "messages must be a list of objects"),
        (json!(5), "messages must be a list of objects"),
        (json!(true), "messages must be a list of objects"),
        (
            r#""{\"role\": \"user\"}""#.parse::<Value>().expect("json"),
            "messages must be a list of objects",
        ),
    ] {
        let mut request = json!({"model": "A"});
        request["messages"] = messages.clone();
        let (status, body) = server.post("/v1/chat/completions", request).await;
        assert_eq!(status, 400, "{messages}: {body}");
        assert_eq!(body["error"]["type"], "invalid_request_error", "{body}");
        assert_eq!(body["error"]["message"], message, "{messages}: {body}");
    }
    // `_object_list`'s acceptance side: `None` is empty and a double-encoded
    // JSON string decodes - both go on to the engine and are answered.
    for messages in [json!(null), json!([]), json!([{"role": "user", "content": "hi"}])] {
        let mut request = json!({"model": "A"});
        request["messages"] = messages.clone();
        let (status, body) = server.post("/v1/chat/completions", request).await;
        assert_eq!(status, 200, "{messages}: {body}");
    }
    let mut request = json!({"model": "A"});
    request["messages"] = json!("[{\"role\": \"user\", \"content\": \"hi\"}]");
    let (status, body) = server.post("/v1/chat/completions", request).await;
    assert_eq!(status, 200, "a double-encoded messages list decodes: {body}");
}

/// Python: `serve/frontend.py` 206-230 `_parts_of` / 75-92 `_text_of` - the
/// content of a message is its string or, in the list form, its text parts
/// (`type` "text"/"input_text"/missing) joined. The fake engine answers from
/// its script whatever the prompt says, so the witness is a backend that
/// remembers the prompt its replica was asked to generate: the parts' text
/// must be in it, not silently dropped as before the fix.
#[tokio::test]
async fn content_parts_text_reaches_the_prompt() {
    let (spy, prompts) = PromptSpy::new(FakeBackend::builder("A").build());
    let server = raised(&["A"], vec![spy as Arc<dyn ReplicaBackend>]).await;
    let request = json!({
        "model": "A",
        "messages": [
            {"role": "user", "content": "plain"},
            {"role": "user", "content": [{"type": "text", "text": "kept-"}, {"type": "text", "text": "parts"}]},
        ],
    });
    let (status, body) = server.post("/v1/chat/completions", request).await;
    assert_eq!(status, 200, "{body}");
    let prompts = prompts.lock().expect("no one holds the log");
    assert_eq!(prompts.len(), 1, "one request, one generation: {prompts:?}");
    assert!(
        prompts[0].contains("plain"),
        "the string content is in the prompt: {:?}",
        prompts[0]
    );
    assert!(
        prompts[0].contains("kept-parts"),
        "the content-parts text reaches the prompt: {:?}",
        prompts[0]
    );
}

/// Python: `serve/handler.py` 1006-1017 `_unknown_model` and
/// `serve/api/responses.py` 46-47 `error_body` - the unknown-model 404 of a
/// chat request is the full `OpenAI` shape
/// `{"error": {"message": ..., "type": "invalid_request_error",
/// "param": "model", "code": "model_not_found"}}`, "model is required" for a
/// request naming no model and `The model 'x' does not exist` for a name
/// nothing serves. Before the fix the Rust answers carried only a type and a
/// message ("model is required") or the bare `model not found`.
///
/// Two models: the single-model fallback (`serve/handler.py` 806-810) is the
/// one-model server's alone - `not router.multi` - so on this server a name
/// nothing serves stays the caller's 404 in the full shape.
#[tokio::test]
async fn the_model_404s_are_the_python_full_shape() {
    let server = raised(&["A", "B"], vec![fake_backend("A"), fake_backend("B")]).await;
    let no_model = json!({"messages": [{"role": "user", "content": "hi"}]});
    let req = server.build_post("/v1/chat/completions", no_model.to_string().into_bytes(), &[]);
    let answer = server.response(req).await;
    assert_eq!(answer.status(), 404, "a request naming no model is the 404");
    let bytes = axum::body::to_bytes(answer.into_body(), 8 << 10)
        .await
        .expect("the body reads");
    let text = String::from_utf8_lossy(&bytes).to_string();
    assert_eq!(
        text,
        "{\"error\": {\"message\": \"model is required\", \"type\": \"invalid_request_error\", \
         \"param\": \"model\", \"code\": \"model_not_found\"}}"
    );
    let req = server.build_post("/v1/chat/completions", chat("nope").to_string().into_bytes(), &[]);
    let answer = server.response(req).await;
    assert_eq!(answer.status(), 404, "a name nothing serves is the 404");
    let bytes = axum::body::to_bytes(answer.into_body(), 8 << 10)
        .await
        .expect("the body reads");
    let text = String::from_utf8_lossy(&bytes).to_string();
    assert_eq!(
        text,
        "{\"error\": {\"message\": \"The model 'nope' does not exist\", \"type\": \"invalid_request_error\", \
         \"param\": \"model\", \"code\": \"model_not_found\"}}"
    );
}

/// Python: `serve/handler.py` 806-810 - the single-model fallback (#456,
/// `docs/inventory.md`'s "single-model fallback", conformance golden
/// `015-chat-unknown-model`): with one model configured, a name nothing
/// answers to cannot route anywhere else, so the one model serves the
/// request, and the reply names the served model, never the requested one
/// (`serve/handler.py` 815: `self.svc.request_ctx.model = self.svc.model`).
/// Many `OpenAI`-compatible clients send a fixed or free-form model id, so
/// they must not break against a one-model server.
#[tokio::test]
async fn a_one_model_server_serves_an_unknown_name() {
    let server = raised(&["A"], vec![fake_backend("A")]).await;
    let (status, body) = server.post("/v1/chat/completions", chat("gpt-4o")).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["model"], "A", "the reply names the served model: {body}");
}

/// The fallback is the one-model server's alone (`serve/handler.py` 806:
/// `not router.multi`): with two models configured, a name nothing serves
/// stays the caller's 404, in the full `OpenAI` shape the moved test pins.
#[tokio::test]
async fn a_two_model_server_still_404s_an_unknown_name() {
    let server = raised(&["A", "B"], vec![fake_backend("A"), fake_backend("B")]).await;
    let (status, body) = server.post("/v1/chat/completions", chat("ghost")).await;
    assert_eq!(status, 404, "{body}");
    assert_eq!(body["error"]["code"], "model_not_found", "{body}");
    assert_eq!(body["error"]["message"], "The model 'ghost' does not exist", "{body}");
}

/// Python: `serve/handler.py` 1053 (`self._take_turn(bool(req.get("stream")),
/// ...)`) and 1061 (`if not req.get("stream")`): `stream` is read as
/// Python truthiness - `1`, `"true"`, even `"false"` (any non-empty string)
/// and a non-empty list stream - while null/false/0/`""`/`[]`/`{}` and a
/// missing field are collected. Before the fix Rust read `as_bool` only, so
/// `{"stream": 1}` was answered as a collected body to a client waiting for
/// SSE frames.
#[tokio::test]
async fn stream_is_read_as_truthiness() {
    let server = raised(&["A"], vec![fake_backend("A")]).await;
    for streamed in [
        json!(true),
        json!(1),
        json!(-1),
        json!(2.5),
        json!("true"),
        json!("false"),
        json!([0]),
        json!({"on": true}),
    ] {
        let mut request = chat("A");
        request["stream"] = streamed.clone();
        let (status, body) = server.post("/v1/chat/completions", request).await;
        assert_eq!(status, 200, "{streamed}: {body}");
        let Value::String(text) = body else {
            panic!("{streamed} must stream, not collect: {body}");
        };
        assert!(
            text.contains("data: [DONE]"),
            "{streamed} is true to Python, so its answer is SSE: {text}"
        );
    }
    for collected in [
        json!(false),
        json!(0),
        json!(0.0),
        json!(""),
        json!([]),
        json!({}),
        json!(null),
    ] {
        let mut request = chat("A");
        request["stream"] = collected.clone();
        let (status, body) = server.post("/v1/chat/completions", request).await;
        assert_eq!(status, 200, "{collected}: {body}");
        assert_eq!(
            body["object"], "chat.completion",
            "{collected} is false to Python, so the answer is a collected body: {body}"
        );
    }
    let (status, body) = server.post("/v1/chat/completions", chat("A")).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["object"], "chat.completion", "a missing stream collects: {body}");
}

/// A backend that records the prompt of every generation its replica is
/// asked for and forwards every operation to the fake engine behind it. The
/// recorder is the one lock in this file: `clippy.toml` bans locks as router
/// state, and this is a test's bookkeeping, as `flowtilla_engine::fake`'s is.
#[allow(clippy::disallowed_types)]
struct PromptSpy {
    inner: Arc<FakeBackend>,
    prompts: Arc<std::sync::Mutex<Vec<String>>>,
}

#[allow(clippy::disallowed_types)]
impl PromptSpy {
    fn new(inner: FakeBackend) -> (Arc<Self>, Arc<std::sync::Mutex<Vec<String>>>) {
        let prompts = Arc::new(std::sync::Mutex::new(Vec::new()));
        (
            Arc::new(Self {
                inner: Arc::new(inner),
                prompts: Arc::clone(&prompts),
            }),
            prompts,
        )
    }
}

impl Backend for PromptSpy {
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
        lease: EngineLease,
        request: GenRequest,
    ) -> impl Future<Output = EngineResult<GenStream>> + Send {
        if let Ok(mut got) = self.prompts.lock() {
            // Record the prompt text whichever way the request carries it. The
            // route now translates through `chat_request`, which hands the
            // conversation as `Prompt::Messages`; rendering each message's
            // content-part texts (the way `message_text` does) and joining the
            // messages with newlines (the way `prompt_of` does) gives
            // `content_parts_text_reaches_the_prompt` the same text to assert
            // on through the new path as it asserted through the old one.
            match &request.input {
                Prompt::Text(text) => {
                    got.push(text.clone());
                }
                Prompt::Messages(messages) => {
                    let rendered: Vec<String> = messages
                        .iter()
                        .map(|message| {
                            message
                                .content
                                .iter()
                                .filter_map(|part| match part {
                                    ContentPart::Text(text) => Some(text.as_str()),
                                    // A document is the render's text (TR2); the
                                    // chat route's translation never carries one.
                                    ContentPart::Image { .. }
                                    | ContentPart::Video { .. }
                                    | ContentPart::Document { .. } => None,
                                })
                                .collect::<String>()
                        })
                        .collect();
                    got.push(rendered.join("\n"));
                }
                Prompt::Tokens(_) => {}
            }
        }
        self.inner.generate(lease, request)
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

// The refusal rig of `tests/refusals.rs`, rebuilt here because the streamed
// door needs it too: a cold model A carrying the need a previous start
// measured, a cold model C whose only card an outside process holds, and the
// machine reading under the RAM floor - the load the room check refuses
// before its engine ever starts.

/// The need a previous start measured for A (R4.1's scalar).
const NEED_MIB: u64 = 60_000;
/// The machine's available RAM, under the floor (R4.6 step 5).
const AVAILABLE_MIB: u64 = 1_000;
/// The outside process holding C's card (R1.1(b)).
const OUTSIDE_PID: u32 = 777;
const OUTSIDE_HELD_MIB: u64 = 8_000;

/// One card of the machine, as NVML reads it.
fn card(index: u32, processes: Vec<flowtilla_hw::hardware::GpuProcess>) -> flowtilla_hw::hardware::CardReading {
    flowtilla_hw::hardware::CardReading {
        nvml_index: index,
        cuda_index: Some(index),
        total_mib: Some(16_384),
        free_mib: Some(12_000),
        processes: Some(processes),
    }
}

/// A two-card machine reading with [`AVAILABLE_MIB`] available: card 0 free,
/// card 1 held over `Config::outside_mib`.
fn reading() -> flowtilla_hw::hardware::Snapshot {
    flowtilla_hw::hardware::Snapshot {
        taken_at: std::time::Instant::now(),
        cards: vec![
            card(0, Vec::new()),
            card(
                1,
                vec![flowtilla_hw::hardware::GpuProcess {
                    pid: OUTSIDE_PID,
                    used_mib: Some(OUTSIDE_HELD_MIB),
                }],
            ),
        ],
        available_ram_mib: Some(AVAILABLE_MIB),
    }
}

/// The refusal server: two cold models and the under-floor reading, as
/// `tests/refusals.rs` builds them for the load route. The state is built
/// through the router's public API (closing task C1): the `Setup` builder
/// books the two cold models and the placed card's placement, and the need a
/// previous start measured for A is the builder's `measured_need`.
fn refusal_server() -> (flowtilla_router::api::RouterHandle, axum::Router) {
    let mut setup = flowtilla_router::api::Setup::new(flowtilla_router::api::Config::default());
    let mut backends: std::collections::BTreeMap<flowtilla_router::api::ReplicaId, Arc<dyn ReplicaBackend>> =
        std::collections::BTreeMap::new();
    let mut models: Vec<(flowtilla_router::api::ModelId, String)> = Vec::new();
    let (a_model, a_replica) = setup.model("A", 0, Vec::new());
    setup.measured_need(a_replica, NEED_MIB);
    backends.insert(a_replica, fake_backend("A"));
    models.push((a_model, "A".to_string()));
    let placement = setup.placement(0, Some(std::collections::BTreeSet::from([1_u32])), None);
    let (c_model, c_replica) = setup.model("C", 1, vec![placement]);
    backends.insert(c_replica, fake_backend("C"));
    models.push((c_model, "C".to_string()));
    let handle = setup.spawn(backends, None, flowtilla_router::api::Hooks::logging());
    handle.hw(reading()).expect("the reading reaches the actor");
    let cfg = flowtilla_server::routes::ServerConfig {
        models,
        card_count: 2,
        control_wait: Duration::from_secs(5),
        ..flowtilla_server::routes::ServerConfig::default()
    };
    let app = flowtilla_server::routes::app(handle.clone(), cfg);
    (handle, app)
}
