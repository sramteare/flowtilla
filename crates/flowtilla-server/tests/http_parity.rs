//! The HTTP-side rows the independent audit found still deferred (task 6b-3):
//! the status routes' `?model=` and the model they name, the three `test_loading`
//! rows whose waits live in the routes, the SSE queue keep-alives, and the two
//! 6b-2 follow-ups - the turn's end on the engine's word and the swap's order
//! over HTTP.
//!
//! Requests run in-process through axum's tower `oneshot` (reqwest is banned
//! here); the one test that has to watch a stream frame by frame reads the
//! response's own body, which is what a client reading a socket does.
//!
//! ## Deferred, with the reason
//!
//! - `tests/test_loading.py::Loading::test_failed_start_up_load_answers_waiting_requests_in_each_apis_shape`
//!   - the Anthropic (`/v1/messages`) and Responses (`/v1/responses`) shapes of
//!     the same failed load: both are APIs this server does not mount yet, and
//!     their routes are the APIs' (phase 3, plan §5). The OpenAI shape is
//!     ported above.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::fake_api::{FakeLog, Gate};
use flowtilla_router::api::ReplicaBackend;
use flowtilla_server::testing::TestServer;
use futures_util::StreamExt;
use serde_json::{json, Value};

/// How long a test stands for an answer that lands from a spawned task or an
/// engine held on a gate: bounded, and long enough that a route which answered
/// early would have answered by now.
const BOUND: Duration = Duration::from_secs(10);

/// The messages every test sends: one user turn.
fn chat(model: &str) -> Value {
    json!({"model": model, "messages": [{"role": "user", "content": "hi"}]})
}

/// Wait, bounded, for `cond`: the router's books and the engines' counters land
/// from spawned tasks, so a test reads them after a poll rather than a sleep.
async fn wait_for(mut cond: impl FnMut() -> bool) -> bool {
    for _ in 0..600 {
        if cond() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    false
}

/// Wait, bounded, for one model's `/metrics` row to say `wanted`. The row is
/// the Python's `/v1/models` entry the assembly carries (`Service.model_entry`,
/// serve/service.py 114-124): `models[].id` names the model, `models[].status.
/// value` its word.
async fn wait_for_value(server: &TestServer, name: &str, wanted: &str) -> bool {
    for _ in 0..600 {
        let (status, body) = server.get_json("/metrics").await;
        let says = status == 200
            && body["models"].as_array().is_some_and(|rows| {
                rows.iter()
                    .any(|row| row["id"] == json!(name) && row["status"]["value"] == json!(wanted))
            });
        if says {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    false
}

/// The engine's `("start", name)` / `("end", name)` pairs, in order - the
/// Python's `Base.order()` (`serve/tests/test_router.py`).
fn order(log: &FakeLog) -> Vec<(String, String)> {
    log.tuples()
        .into_iter()
        .filter(|(kind, _)| kind == "start" || kind == "end")
        .collect()
}

/// Python: tests/test_router.py::Routing::test_status_routes_answer_for_the_loaded_model
/// (adapted: the router half. A `?model=` nothing answers to is the caller's 404
/// on `/metrics` and on `/props`, and `/health` and `/v1/status` name the model
/// the server shows. The Python's `shown()` follows the router's `current` as
/// well as its front (`serve/router.py` 442-446) and the routes read no `current`
/// yet, so the test loads the model the server shows - which is what makes the
/// two routes name it. The engine figures beside them (`/metrics`'
/// `engine.model`, `/props`' context, sampling defaults and chat template) are
/// the Basalt adapter's and stay phase 2.)
#[tokio::test]
async fn status_routes_answer_for_the_loaded_model() {
    let server = TestServer::start(&["A", "B"], vec![fake("A"), fake("B")])
        .await
        .expect("server");
    // [`TestServer::start`] marks the replicas resident but never starts the
    // engine behind them, and a generation on an engine that is not up is
    // refused.
    server.raise().await.expect("the engines start");
    let (status, body) = server.post("/v1/chat/completions", chat("A")).await;
    assert_eq!(status, 200, "{body}");
    for path in ["/health", "/v1/status"] {
        let (status, body) = server.get_json(path).await;
        assert_eq!(status, 200, "{path}: {body}");
        assert_eq!(body["model"], "A", "{path}: the read names the model shown: {body}");
    }
    // `?model=` names `/metrics`' document - the Python answers
    // `router.metrics(service_for(name))` (serve/handler.py 539-543), so the
    // document IS the named model's - and `/props` names it. The document's
    // `models` array is NOT narrowed by `?model=`: it is `Router.models()`,
    // "every configured model, loaded or not" (serve/router.py 756-761).
    let (status, body) = server.get_json("/metrics?model=B").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        body["engine"]["model"], "B",
        "the document is the named model's: {body}"
    );
    let rows = body["models"].as_array().expect("the rows");
    assert_eq!(rows.len(), 2, "the models array lists every configured model: {body}");
    assert_eq!(rows[0]["id"], "A", "{body}");
    assert_eq!(rows[1]["id"], "B", "{body}");
    let (status, body) = server.get_json("/props?model=B").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["model_alias"], "B", "{body}");
    // A name nothing answers to is the caller's 404 on both.
    for path in ["/metrics?model=C", "/props?model=C"] {
        let (status, body) = server.get_json(path).await;
        assert_eq!(status, 404, "{path}: {body}");
        assert_eq!(body, json!({"error": {"message": "model not found"}}), "{path}: {body}");
    }
}

/// Python: tests/test_loading.py::Loading::test_props_sent_mid_load_gets_the_failed_loads_503
/// (adapted: the Python's `GatedEngine` holds its start on `go` and then raises
/// `EngineStartError`, which is this fake's `gate_start` plus `fail_start`;
/// `svc.start_load()` is the `/v1/load` a test sends, and the `/props` that
/// waits for it is the route's own wait - the router publishes no condition
/// variable, so it polls the core's status word under the same bound.)
#[tokio::test]
async fn props_sent_mid_load_gets_the_failed_loads_503() {
    let gate = Gate::new();
    let engine = Arc::new(
        FakeBackend::builder("A")
            .gate_start(Arc::clone(&gate))
            .fail_start("the engine exited before it was ready")
            .build(),
    );
    let server = held_start(&["A"], engine).await;
    let loader = spawn_load(&server, "A");
    assert!(
        wait_for_value(&server, "A", "loading").await,
        "the load never showed as loading"
    );
    let waiter = {
        let reader = server.driver();
        tokio::spawn(async move { reader.get_json("/props?model=A").await })
    };
    // The load the props waited for fails on the gate's release.
    gate.release();
    let (status, body) = bounded(waiter).await;
    assert_eq!(status, 503, "the failed load answers the props: {body}");
    assert_eq!(body["error"]["type"], "server_error", "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("before it was ready"),
        "the props carry the load's own words: {body}"
    );
    let (status, body) = bounded(loader).await;
    assert_eq!(status, 503, "and so does the load itself: {body}");
}

/// Python: tests/test_loading.py::Loading::test_post_load_waits_in_the_same_state
/// (adapted: `POST /load` sent while a load is under way waits in that same
/// state - rule F9's one load, not a second start - and answers 200 once it has
/// ended. The Python reads `/metrics`' `live.state` back to `idle`; the router's
/// row for the model says `loaded`.)
#[tokio::test]
async fn post_load_waits_in_the_same_state() {
    let gate = Gate::new();
    let engine = Arc::new(FakeBackend::builder("A").gate_start(Arc::clone(&gate)).build());
    let server = held_start(&["A"], engine).await;
    let loader = spawn_load(&server, "A");
    assert!(
        wait_for_value(&server, "A", "loading").await,
        "the load never showed as loading"
    );
    gate.release();
    let (status, body) = bounded(loader).await;
    assert_eq!((status, body.clone()), (200, json!({"status": "loaded"})), "{body}");
    assert!(
        wait_for_value(&server, "A", "loaded").await,
        "the model is loaded once the load ended"
    );
}

/// Python: tests/test_loading.py::Loading::test_failed_start_up_load_answers_waiting_requests_in_each_apis_shape
/// (adapted: the OpenAI shape. A request that arrives while the load runs waits
/// in it, and when the load fails every one of them is answered with the load's
/// error in the API's own shape - `server_error` at 503, the engine's words in
/// the message. The Anthropic and Responses shapes stay deferred to phase 3 with
/// the routes that answer them.)
#[tokio::test]
async fn a_failed_load_answers_the_waiting_request_in_the_openai_shape() {
    let gate = Gate::new();
    let engine = Arc::new(
        FakeBackend::builder("A")
            .gate_start(Arc::clone(&gate))
            .fail_start("the engine exited before it was ready")
            .build(),
    );
    let server = held_start(&["A"], engine).await;
    // The request that made the load, and the one that arrived while it ran.
    let first = spawn_chat(&server, "A");
    assert!(
        wait_for_value(&server, "A", "loading").await,
        "the load never showed as loading"
    );
    let second = spawn_chat(&server, "A");
    gate.release();
    for (who, waiting) in [
        ("the request that made the load", first),
        ("the one that waited", second),
    ] {
        let (status, body) = bounded(waiting).await;
        assert_eq!(status, 503, "{who} is answered with the load's 503: {body}");
        assert_eq!(body["error"]["type"], "server_error", "{who}: {body}");
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .contains("before it was ready"),
            "{who} carries the engine's own words: {body}"
        );
    }
}

/// Python: tests/test_router.py::Turns::test_a_stream_gets_keep_alives_and_then_its_reply
/// (adapted: a streamed request whose grant is behind a running one is answered
/// with its SSE headers at once and the queue's keep-alive beat while it waits,
/// then its reply. The Python patches `handler.QUEUE_BEAT_S` to 0.05; here the
/// beat is `ServerConfig::queue_beat`, armed short, and the frames are read off
/// the response's own body - the client's side of the socket.)
#[tokio::test]
async fn a_stream_gets_keep_alives_and_then_its_reply() {
    let held = held_pair().await;
    let (server, a, log, gate) = (held.server, held.a, held.log, held.gate);

    // A is loaded with one reply held back: the Python's
    // `run_with_a_running_request` (`serve/tests/test_router.py` 499-507).
    let running = spawn_chat(&server, "A");
    assert!(
        wait_for(|| a.generating() == 1).await,
        "the held request never reached the engine"
    );

    // The stream for B: its headers are out before the grant, which waits
    // behind A's running turn.
    let mut request = chat("B");
    request["stream"] = json!(true);
    let req = server.build_post("/v1/chat/completions", request.to_string().into_bytes(), &[]);
    let answer = server.response(req).await;
    assert_eq!(answer.status(), 200, "a stream is answered 200 at once");
    assert_eq!(
        answer.headers()["content-type"],
        "text/event-stream",
        "with the SSE headers"
    );

    let mut frames = answer.into_body().into_data_stream();
    // The first thing on the wire is the beat, not a chunk. Bounded, so a route
    // that never writes one fails the test instead of standing here.
    let mut seen = String::new();
    let waited = tokio::time::timeout(BOUND, async {
        while !seen.contains(": keep-alive") {
            match frames.next().await {
                Some(Ok(chunk)) => seen.push_str(&String::from_utf8_lossy(&chunk)),
                Some(Err(_)) | None => break,
            }
        }
    })
    .await;
    assert!(waited.is_ok(), "the queue's keep-alive beat never arrived");
    assert!(
        seen.starts_with(": keep-alive"),
        "the first thing on the wire is the beat, not a chunk: {seen}"
    );

    // The held reply lets go: A's turn ends, the swap opens, B is answered.
    gate.release();
    let (status, body) = bounded(running).await;
    assert_eq!(status, 200, "{body}");
    let mut text = seen;
    loop {
        if text.contains("data: [DONE]") {
            break;
        }
        let next = tokio::time::timeout(BOUND, frames.next())
            .await
            .expect("the stream ends")
            .expect("the stream stays open")
            .expect("the frame is bytes");
        text.push_str(&String::from_utf8_lossy(&next));
    }
    assert!(text.contains("data: [DONE]"), "{text}");
    for token in ["answer of ", "B"] {
        assert!(
            text.contains(&format!("\"content\": \"{token}\"")),
            "the token {token:?} rode the stream: {text}"
        );
    }
    assert_eq!(
        order(&log).last().cloned(),
        Some(("start".to_string(), "B".to_string())),
        "and the swap that followed ended A before it started B: {:?}",
        order(&log)
    );
}

/// The 6b-2 follow-up: the turn ends when the **engine** says the request ended,
/// never when the handler let go. A client that leaves mid-stream must not free
/// the replica while the engine is still decoding - so the next request waits for
/// the engine's release, and the engine's own `("done", A)` is in the log before
/// the swap ends A.
///
/// The plant this pins is in `crates/flowtilla-server/src/routes/chat.rs`: drop
/// the `wait_ended` ahead of `request_ended` and the turn ends on the handler's
/// drop, the swap ends A while the engine still holds the request, and the
/// assertion below fails on `("end", "A")` appearing while the reply is held.
#[tokio::test]
async fn the_turn_ends_on_the_engines_word_not_on_the_handlers_drop() {
    let held = held_pair().await;
    let (server, a, log, gate) = (held.server, held.a, held.log, held.gate);

    let held = spawn_stream(&server, "A").await;
    assert!(
        wait_for(|| a.generating() == 1).await,
        "the held request never reached the engine"
    );
    // The client leaves: dropping the response body is what a disconnect does.
    drop(held);

    // The next request must wait for the engine's release, not for the handler's.
    let next = spawn_chat(&server, "B");
    tokio::time::sleep(Duration::from_millis(300)).await;
    let tuples = log.tuples();
    assert!(
        !tuples.contains(&("end".to_string(), "A".to_string())),
        "the engine still holds the request, so A is not ended yet: {tuples:?}"
    );
    assert!(
        a.generating() == 1,
        "the engine still holds the request: {:?}",
        log.tuples()
    );

    gate.release();
    let (status, body) = bounded(next).await;
    assert_eq!(status, 200, "{body}");
    let at_done = log
        .tuples()
        .iter()
        .position(|pair| pair == &("done".to_string(), "A".to_string()))
        .unwrap_or_else(|| panic!("the engine never released the request: {:?}", log.tuples()));
    let at_end = log
        .tuples()
        .iter()
        .position(|pair| pair == &("end".to_string(), "A".to_string()))
        .unwrap_or_else(|| panic!("the swap never ended A: {:?}", log.tuples()));
    assert!(
        at_done < at_end,
        "the engine released A before the swap ended it: {:?}",
        log.tuples()
    );
}

/// Python: tests/test_router.py::Swap::test_a_swap_ends_one_engine_before_it_starts_the_next
/// (adapted: over HTTP, with the two models' engines sharing one fake event log.
/// `TestServer::start_cold` is what makes the swap happen - `TestServer::start`
/// marks every model resident, so nothing there ever swaps. The Python's
/// `router.swaps` counter is the router's own and the routes do not read it; the
/// engine being down after the swap is `FakeBackend::is_up`.)
#[tokio::test]
async fn a_swap_ends_one_engine_before_it_starts_the_next() {
    let log = FakeLog::new();
    let a = Arc::new(FakeBackend::builder("A").log(Arc::clone(&log)).build());
    let b = Arc::new(FakeBackend::builder("B").log(Arc::clone(&log)).build());
    let server = TestServer::start_cold(&["A", "B"], pair(&a, &b)).await.expect("server");
    let (status, body) = server.post("/v1/chat/completions", chat("A")).await;
    assert_eq!(status, 200, "{body}");
    let (status, body) = server.post("/v1/chat/completions", chat("B")).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        order(&log),
        vec![
            ("start".to_string(), "A".to_string()),
            ("end".to_string(), "A".to_string()),
            ("start".to_string(), "B".to_string()),
        ],
        "one engine ends before the next starts"
    );
    assert!(!a.is_up(), "the swapped-out engine is down");
    assert!(b.is_up(), "and the new one is up");
}

// --------------------------------------------------------------------------------
// The fixtures.
// --------------------------------------------------------------------------------

/// The two-model server both the keep-alive test and the turn's-end test need:
/// A holds every reply on a gate, B serves, and the queue's beat is armed short
/// so the beat is proven without standing for the production 10 s.
struct HeldPair {
    server: TestServer,
    a: Arc<FakeBackend>,
    log: Arc<FakeLog>,
    gate: Arc<Gate>,
}

async fn held_pair() -> HeldPair {
    let gate = Gate::new();
    let log = FakeLog::new();
    let a = Arc::new(
        FakeBackend::builder("A")
            .log(Arc::clone(&log))
            .gate_generate(Arc::clone(&gate))
            .build(),
    );
    let b = Arc::new(FakeBackend::builder("B").log(Arc::clone(&log)).build());
    let server = TestServer::start_cold_with(&["A", "B"], pair(&a, &b), |cfg| {
        cfg.queue_beat = Duration::from_millis(20);
        cfg.control_wait = BOUND;
    })
    .await
    .expect("the server listens");
    HeldPair { server, a, log, gate }
}

/// One fake engine, as the routes take it.
fn fake(model: &str) -> Arc<dyn ReplicaBackend> {
    Arc::new(FakeBackend::builder(model).build())
}

/// Two engines as the routes take them: `a` stays a `FakeBackend` so a test can
/// read its own counters, `b` only serves.
fn pair(a: &Arc<FakeBackend>, b: &Arc<FakeBackend>) -> Vec<Arc<dyn ReplicaBackend>> {
    let first = Arc::clone(a);
    let second = Arc::clone(b);
    vec![first, second]
}

/// A server whose one model's engine start is held on a gate: the load a test
/// sends stands in `loading` until the gate is released, which is the
/// `GatedEngine` of `serve/tests/test_loading.py`.
async fn held_start(models: &[&str], engine: Arc<FakeBackend>) -> TestServer {
    let backend: Arc<dyn ReplicaBackend> = engine;
    TestServer::start_cold_with(models, vec![backend], |cfg| cfg.control_wait = BOUND)
        .await
        .expect("the server listens")
}

/// A `POST /v1/load` of one model, driven from a spawned task.
fn spawn_load(server: &TestServer, model: &str) -> tokio::task::JoinHandle<(u16, Value)> {
    let driver = server.driver();
    let body = json!({"model": model});
    tokio::spawn(async move { driver.post("/v1/load", body).await })
}

/// A chat request, driven from a spawned task.
fn spawn_chat(server: &TestServer, model: &str) -> tokio::task::JoinHandle<(u16, Value)> {
    let driver = server.driver();
    let body = chat(model);
    tokio::spawn(async move { driver.post("/v1/chat/completions", body).await })
}

/// A streamed chat request, returned **unread**: dropping it is what a client
/// that leaves does.
async fn spawn_stream(server: &TestServer, model: &str) -> axum::response::Response {
    let mut request = chat(model);
    request["stream"] = json!(true);
    let req = server.build_post("/v1/chat/completions", request.to_string().into_bytes(), &[]);
    // Bounded: the response is the route's own return, which no longer waits
    // for the grant.
    tokio::time::timeout(BOUND, server.response(req))
        .await
        .expect("the answer arrives")
}

/// Await a spawned request inside the bound, so no test hangs on one.
async fn bounded(waiting: tokio::task::JoinHandle<(u16, Value)>) -> (u16, Value) {
    let waited = tokio::time::timeout(BOUND, waiting).await;
    assert!(waited.is_ok(), "the request never came back within {BOUND:?}");
    waited
        .expect("the bound did not run out")
        .expect("the request's task did not die")
}
