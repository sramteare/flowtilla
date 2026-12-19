//! The start-up registry on the live HTTP surface (task 12c's wiring, task
//! 6b's routes): the server listens before any model exists, the routes that
//! need a model answer the start-up 503 with `Retry-After`, a named request
//! waits for its slot at most the register wait (injected, default
//! `REGISTER_WAIT_S`) and then answers it too, the names resolve through the
//! registry (alias, pack file, served name), and `GET /metrics` reads the
//! core's status words.
//!
//! Requests run in-process through axum's tower `oneshot` (reqwest is banned
//! here); the register-wait bound is injected short so the bounded wait is
//! pinned without standing for the production 60 s.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::time::Duration;

use flowtilla_router::api::Checked;
use flowtilla_server::testing::{fake_backend, TestServer};
use serde_json::json;

const STARTING_0: &str = "the server is starting: 0 of 2 models checked; try again shortly";

/// The slots of `Up.names`: the alias and the model file's name, the config's
/// order.
const SLOTS: [(&str, &str); 2] = [("Alpha", "a.basalt"), ("Beta", "b.basalt")];

/// Read the `Retry-After` of an answer, as the rule names it.
fn retry_after(headers: &axum::http::HeaderMap) -> Option<&str> {
    headers.get("retry-after").and_then(|v| v.to_str().ok())
}

/// Python: serve/tests/test_startup.py::Loading::test_a_route_that_needs_a_model_answers_503_with_retry_after
/// (rule R5.1: `shown()` runs first - `/slots` and `/metrics` answer the
/// start-up 503 with the Python's text and `Retry-After` while nothing is
/// registered) - and `Loading::test_health_and_the_page_state_before_a_model_is_registered`:
/// `/health` is the start-up 503 with Python's own body while every check
/// still runs.
#[tokio::test]
async fn a_route_that_needs_a_model_answers_503_with_retry_after() {
    let server = TestServer::start_startup(&SLOTS, |_| {})
        .await
        .expect("the server listens before any model exists");
    for path in ["/slots", "/metrics"] {
        let (status, body, headers) = server.get_headers(path).await;
        assert_eq!(status, 503, "{path}: {body}");
        assert_eq!(body["error"]["type"], "server_error", "{path}: {body}");
        assert_eq!(body["error"]["message"], STARTING_0, "{path}: {body}");
        assert_eq!(
            retry_after(&headers),
            Some("5"),
            "{path}: the start-up 503 carries the `Retry-After` (rule R4.10)"
        );
    }
    // A control route that needs a model holds for it too (rule R5.1: the
    // shown model is the route's subject, and it is not up yet - the start-up
    // 503, not a 404).
    let (status, body) = server.post_json("/load", b"{}".to_vec(), &[]).await;
    assert_eq!(status, 503, "{body}");
    assert_eq!(body["error"]["message"], STARTING_0);
    // Python: serve/tests/test_startup.py::Loading::test_health_and_the_page_state_before_a_model_is_registered
    // - while the registration runs and no service is shown, `/health` is the
    // start-up 503: Python's own body (`serve/handler.py` 559-562) and the
    // `Retry-After` of rule R4.10.
    let (status, body, headers) = server.get_headers("/health").await;
    assert_eq!(status, 503, "{body}");
    assert_eq!(body["status"], "starting", "{body}");
    assert_eq!(body["service"], "basalt", "{body}");
    assert_eq!(body["api_key"], json!(false), "{body}");
    assert_eq!(
        body["startup"],
        json!({"state": "starting", "total": 2, "checked": 0, "failed": []}),
        "{body}"
    );
    assert_eq!(
        retry_after(&headers),
        Some("5"),
        "the start-up health 503 carries the `Retry-After` (rule R4.10)"
    );
    let (status, body) = server.get_json("/v1/models").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["data"].as_array().expect("a list").len(), 2);
    // The key is checked before the start-up gate, as everywhere.
    let keyed = TestServer::start_startup(&SLOTS, |cfg| {
        cfg.api_key = "test-key".to_string();
    })
    .await
    .expect("keyed server");
    let (status, _) = keyed.get_json("/metrics").await;
    assert_eq!(status, 401, "the missing key outranks the start-up gate");
}

/// Python: serve/tests/test_startup.py::Waiting::test_the_file_name_is_a_route_too_and_an_unknown_name_is_a_404_once_all_are_checked
/// (the registry resolves the pack file's name as well as the alias; a
/// request for a slot that still checks its model waits for it - the Python's
/// blocked `Registry.wait` - and once every slot is checked a name nothing
/// answers to is the caller's 404).
#[tokio::test]
async fn a_named_request_waits_for_its_slot_and_the_file_name_routes() {
    let server = TestServer::start_startup(&SLOTS, |_| {}).await.expect("server");
    let ctl = server.registry();
    ctl.ready(0, Checked::served("Alpha")).expect("the report stands");
    // Let the first registration land (the gate opens when the front does):
    // the test is about the second slot's wait, not this one's arrival.
    for _ in 0..100 {
        let (status, _) = server.get_json("/slots").await;
        if status == 200 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    // Beta's check finishes while the read stands waiting for `b.basalt`.
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(50)).await;
        ctl.ready(1, Checked::served("Beta")).expect("the report stands");
        ctl.finish().expect("the report stands");
    });
    let (status, body) = server.get_json("/slots?model=b.basalt").await;
    assert_eq!(status, 200, "the file name waited and won: {body}");
    assert_eq!(body, serde_json::Value::Array(Vec::new()), "nothing is loaded yet");
    // rule R5.1 / 12c: once every slot is checked, a name nothing answers to
    // is the caller's 404 - and the alias routes as well as the file did.
    let (status, body) = server.get_json("/slots?model=Gamma").await;
    assert_eq!(status, 404, "{body}");
    assert_eq!(body, json!({"error": {"message": "model not found"}}));
    let (status, _) = server.get_json("/slots?model=Alpha").await;
    assert_eq!(status, 200);
}

/// Python: serve/tests/test_startup.py::Waiting::test_the_wait_is_bounded_and_ends_in_503_with_retry_after
/// (at the HTTP layer: the wait for a name stands at most the register wait and
/// then answers the start-up 503 with `Retry-After` and the Python's text). The
/// bound is injected (`ServerConfig::register_wait`, default `REGISTER_WAIT_S`)
/// and set short here, so the test proves the wait is bounded and answers 503 +
/// `Retry-After` without standing for the production 60 s.)
#[tokio::test]
async fn the_http_wait_is_bounded_and_ends_in_503_with_retry_after() {
    let server = TestServer::start_startup(&SLOTS, |cfg| cfg.register_wait = Duration::from_millis(200))
        .await
        .expect("server");
    server
        .registry()
        .ready(0, Checked::served("Alpha"))
        .expect("the report stands");
    for _ in 0..100 {
        let (status, _) = server.get_json("/slots").await;
        if status == 200 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    // Beta's slot never comes up and the finish never comes: the wait runs
    // out at its bound, `Retry-After` and all.
    let (status, body, headers) = server.get_headers("/slots?model=b.basalt").await;
    assert_eq!(status, 503, "{body}");
    assert_eq!(
        body["error"]["message"],
        "the server is starting: 1 of 2 models checked; try again shortly"
    );
    assert_eq!(retry_after(&headers), Some("5"));
}

/// Python: serve/tests/test_router.py::Page::test_the_page_posts_routes_and_reads_values_the_server_has
/// (adapted: the page's own JavaScript is not ours; what is ported is the
/// round trip - the routes post, and the values they read back, `/metrics`
/// included, are the server's). A refused model's `failed` row and the rest
/// of the status matrix are pinned at the core in `flowtilla-router`'s
/// `views` tests. The `/metrics` row is the Python's `/v1/models` entry the
/// assembly carries (`Service.model_entry`, serve/service.py 114-124):
/// `models[].id` names the model, `models[].status.value` its word.
#[tokio::test]
async fn the_page_reads_the_values_the_server_has() {
    let server = TestServer::start(&["A"], vec![fake_backend("A")])
        .await
        .expect("server");
    let (status, body) = server.get_json("/metrics").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        body["models"][0]["id"], "A",
        "the row names the model as the config does"
    );
    assert_eq!(body["models"][0]["status"]["value"], "loaded", "{body}");
    assert!(body["models"][0]["error"].is_null(), "{body}");
    let (status, body) = server.post("/v1/unload", json!({"model": "A"})).await;
    assert_eq!(status, 200, "{body}");
    let (status, body) = server.get_json("/metrics").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        body["models"][0]["status"]["value"], "unloaded",
        "the value moved with the route: {body}"
    );
}

/// The metrics of a start-up server, once a slot stands up: the registered
/// model is on the core's books (`add_service`'s half the actor keeps), and
/// a model with nothing loaded on it reads `unloaded` (F3). The rows are the
/// Python's (`Router._rows` over the registry): the ready slot's model entry
/// and every other slot's placeholder - Beta, still starting when the finish
/// stands, is the placeholder row.
///
/// Python: serve/tests/test_startup.py::Waiting::test_a_request_waits_for_its_model_to_register
/// (the other half of the wake: after the registration the read answers).
#[tokio::test]
async fn a_registered_startup_model_reads_unloaded() {
    let server = TestServer::start_startup(&SLOTS, |_| {}).await.expect("server");
    server
        .registry()
        .ready(0, Checked::served("Alpha"))
        .expect("the report stands");
    server.registry().finish().expect("the report stands");
    for _ in 0..100 {
        let (status, body) = server.get_json("/metrics").await;
        if status == 200 {
            assert_eq!(body["models"].as_array().expect("rows").len(), 2, "{body}");
            assert_eq!(body["models"][0]["id"], "Alpha", "{body}");
            assert_eq!(body["models"][0]["status"]["value"], "unloaded", "{body}");
            assert!(body["models"][0]["parked_mib"].is_null(), "{body}");
            assert_eq!(body["models"][1]["id"], "Beta", "{body}");
            assert_eq!(body["models"][1]["status"]["value"], "starting", "{body}");
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("the metrics never opened with a registered model");
}
