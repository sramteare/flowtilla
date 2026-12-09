//! The task 15b parity sweep of the `test_router.py` class `Routing` rows in
//! `docs/parity/router.csv` that belong to HTTP: what a method mistake answers,
//! what `/v1/models` lists and what a model's `/metrics` history keeps.
//! Requests run in-process through axum's tower `oneshot`, as in
//! `tests/routes.rs`.
//!
//! ## Deferred, with the reason
//!
//! - `Routing::test_count_tokens_needs_no_load`: `/v1/messages/count_tokens`
//!   is an Anthropic-family route, on the APIs' table with the messages
//!   route (phase 3).

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::time::Duration;

use flowtilla_server::testing::{fake_backend, TestServer};
use serde_json::{json, Value};

/// Python: `serve/tests/test_router.py::Routing::test_a_get_on_a_post_only_route_names_the_method`
/// 384-390, from `serve/handler.py` 48-53 `POST_ONLY_PATHS` and its `do_GET`
/// tail 608-614: a GET on a `POST_ONLY_PATHS` route is the 405 with `Allow: POST`
/// and the `answers a POST` body (608-610), and every other non-family path -
/// an unknown path AND a control route with no `do_GET` of its own - is the bare
/// 404 `{"error": {"message": "not found"}}` (612-614).
#[tokio::test]
async fn a_get_on_a_post_only_route_names_the_method() {
    let server = TestServer::start(&["A"], vec![fake_backend("A")])
        .await
        .expect("server");
    // Every POST_ONLY_PATHS entry, copied from Python serve/handler.py 50-53 -
    // mounted or not - answers the 405 with `Allow: POST` and the body
    // "<path> answers a POST, not a GET" (serve/handler.py 608-610). The list is
    // a literal here, not read from the code under test, so the test fails if the
    // server's own POST_ONLY_PATHS drifts from Python's.
    for path in [
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/messages",
        "/v1/messages/count_tokens",
        "/v1/responses",
        "/tokenize",
        "/detokenize",
        "/api/v1/generate",
        "/api/extra/generate/stream",
        "/api/extra/tokencount",
    ] {
        let (status, body, headers) = server.get_headers(path).await;
        assert_eq!(
            status, 405,
            "GET {path}: a GET on a POST-only route is a method mistake: {body}"
        );
        assert_eq!(
            headers.get("allow").and_then(|value| value.to_str().ok()),
            Some("POST"),
            "{path}: the answer names the method the route takes: {headers:?}"
        );
        assert_eq!(
            body["error"]["message"],
            format!("{path} answers a POST, not a GET"),
            "{path}: the 405 carries the `answers a POST` body: {body}"
        );
    }
    let (status, body) = server.get_json("/v1/not-a-route").await;
    assert_eq!(status, 404, "{body}");
    let (status, body) = server.get_json("/not-a-route").await;
    assert_eq!(status, 404, "{body}");
    // A control route has no GET in Python's `do_GET`, so it is not in
    // `POST_ONLY_PATHS` and the tail answers the bare 404, not a method mistake.
    let (status, body) = server.get_json("/sleep").await;
    assert_eq!(status, 404, "GET /sleep: {body}");
    assert_eq!(body, json!({"error": {"message": "not found"}}), "{body}");
}

/// Python: adapted: `tests/test_router.py::Routing::test_models_lists_every_one_loaded_or_not`
/// (adapted: with no chat route the loading half is the `/v1/load` round trip;
/// the list carries both configured models, loaded or not, each row with the
/// OpenAI object's required fields - `created` an integer and an `owned_by`.
/// The Python's row `status.value` and `meta.n_ctx` are the start-up figures
/// the `/v1/models` row grows with the adapter's figures (task 6b-2), and
/// `owned_by` is this server's product, "flowtilla", not "basalt".)
#[tokio::test]
async fn models_lists_every_one_loaded_or_not() {
    let server = TestServer::start(&["A", "B"], vec![fake_backend("A"), fake_backend("B")])
        .await
        .expect("server");
    let (status, body) = server.post("/v1/load", json!({"model": "A"})).await;
    assert_eq!((status, body.clone()), (200, json!({"status": "loaded"})), "{body}");
    let (status, list) = server.get_json("/v1/models").await;
    assert_eq!(status, 200, "{list}");
    assert_eq!(list["object"], "list");
    let data = list["data"]
        .as_array()
        .expect("the model list")
        .iter()
        .map(|row| (row["id"].as_str().unwrap_or_default().to_string(), row.clone()))
        .collect::<std::collections::BTreeMap<_, _>>();
    assert!(data.contains_key("A"), "the loaded one is listed: {list}");
    assert!(data.contains_key("B"), "and so is the one nothing has: {list}");
    for (id, row) in &data {
        assert!(row["created"].is_number(), "{id}: created is an integer: {row}");
        assert_eq!(row["object"], "model", "{id}");
        assert_eq!(row["owned_by"], "flowtilla", "{id}");
    }
}

/// Python: adapted: `tests/test_router.py::Routing::test_history_stays_with_its_model`
/// (adapted: the cold server is what makes the middle chat's swap real - the
/// Python's A-then-B-then-B leaves A's record behind the swap that ended A,
/// and the read is the same `GET /metrics?model=`. The turn's end lands from
/// the actor's own task after the answer is out, so each log is read under a
/// bounded poll; and the record is the core's - the turn and the replica that
/// served it - while the record's engine figures (the path, the tokens, the
/// timings) are the Basalt adapter's and stay phase 2.)
#[tokio::test]
async fn history_stays_with_its_model() {
    let server = TestServer::start_cold(&["A", "B"], vec![fake_backend("A"), fake_backend("B")])
        .await
        .expect("server");
    for name in ["A", "B", "B"] {
        let (status, body) = server.post("/v1/chat/completions", chat(name)).await;
        assert_eq!(status, 200, "{name}: {body}");
    }
    assert!(
        wait_for_requests(&server, "A", 1).await,
        "A's one finished request is in its history, behind the swap that ended it"
    );
    assert!(
        wait_for_requests(&server, "B", 2).await,
        "B's two finished requests are in its history"
    );
}

/// One chat request's body, as the Python's `ROUTES` entries carry it.
fn chat(model: &str) -> Value {
    json!({"model": model, "messages": [{"role": "user", "content": "hi"}]})
}

/// Wait, bounded, for `name`'s `/metrics?model=` `requests` log to hold
/// `wanted` records: the turn's end lands from the actor's own task after the
/// answer is out, so the read polls rather than stands for one answer.
async fn wait_for_requests(server: &TestServer, name: &str, wanted: usize) -> bool {
    let path = format!("/metrics?model={name}");
    for _ in 0..600 {
        let (status, body) = server.get_json(&path).await;
        if status == 200 && body["requests"].as_array().is_some_and(|rows| rows.len() == wanted) {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    false
}
