//! The task 15b parity sweep of the `test_router.py` class `Routing` rows in
//! `docs/parity/router.csv` that belong to HTTP: what a method mistake answers
//! and what `/v1/models` lists. Requests run in-process through axum's tower
//! `oneshot`, as in `tests/routes.rs`.
//!
//! ## Deferred, with the reason
//!
//! - `Routing::test_status_routes_answer_for_the_loaded_model`: the `model`
//!   field of `/health`, the `/v1/status` and `/props` routes and the engine
//!   figures of `/metrics` are figures the Basalt adapter reads from the
//!   engine; the adapter owns them (phase 2).
//! - `Routing::test_count_tokens_needs_no_load`: `/v1/messages/count_tokens`
//!   is an Anthropic-family route, on the APIs' table with the messages
//!   route (phase 3).
//! - `Routing::test_history_stays_with_its_model`: the per-model `requests`
//!   list of `/metrics` is the engine session's request log, another of the
//!   adapter's figures (phase 2).
//! - `Turns::test_a_stream_gets_keep_alives_and_then_its_reply`: the SSE chat
//!   stream and its queue keep-alive beat are the chat routes (task 6b-2).

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use flowtilla_server::testing::{fake_backend, TestServer};
use serde_json::json;

/// Python: adapted: `tests/test_router.py::Routing::test_a_get_on_a_post_only_route_names_the_method`
/// (adapted: the chat routes arrive with task 6b-2, so the probe runs on the
/// POST-only routes that are mounted - every one of them answers the method
/// mistake with 405 and `Allow: POST`, and an unknown path is still 404, not
/// 405 (#1220's point). The Python's own `answers a POST` body is 6b-2's
/// `POST_ONLY_PATHS` message.)
#[tokio::test]
async fn a_get_on_a_post_only_route_names_the_method() {
    let server = TestServer::start(&["A"], vec![fake_backend("A")])
        .await
        .expect("server");
    for path in [
        "/sleep",
        "/wake",
        "/load",
        "/unload",
        "/v1/load",
        "/v1/unload",
        "/models/load",
        "/models/unload",
    ] {
        let (status, _body, headers) = server.get_headers(path).await;
        assert_eq!(status, 405, "{path}: a GET on a POST-only route is a method mistake");
        assert_eq!(
            headers.get("allow").and_then(|value| value.to_str().ok()),
            Some("POST"),
            "{path}: the answer names the method the route takes"
        );
    }
    let (status, body) = server.get_json("/v1/not-a-route").await;
    assert_eq!(status, 404, "{body}");
    let (status, body) = server.get_json("/not-a-route").await;
    assert_eq!(status, 404, "{body}");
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
