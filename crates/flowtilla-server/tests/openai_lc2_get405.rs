//! LC2 run: GET-405 parity on the mounted `POST_ONLY_PATHS` routes.
//!
//! Python: `basalt-live-main @ 0db0a4faa, serve/handler.py` 50-54
//! `POST_ONLY_PATHS` and 610-618 (`do_GET` tail): a GET on ANY `POST_ONLY_PATHS`
//! route - mounted or not - answers 405 with `Allow: POST` and the body
//! `{path} answers a POST, not a GET`. Rust's `fallback` already says this for
//! the paths it reaches, but a route mounted as `.route(p, post(h))` answers a
//! GET with axum's own bare 405 until `app` points `method_not_allowed_fallback`
//! at `fallback` too (`routes/mod.rs`'s `app`).

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use axum::body::Body;
use axum::extract::Request;
use axum::http::{header, Method};
use flowtilla_server::testing::{fake_backend, TestServer};
use serde_json::{json, Value};

/// A one-model server with its engine resident. The routes this file drives
/// (405 and 404 answers) never reach an engine, so the rig needs no
/// [`TestServer::raise`].
async fn server() -> TestServer {
    TestServer::start(&["A"], vec![fake_backend("A")])
        .await
        .expect("server")
}

/// A `PUT` of the path with the server's own `Host`, driven in-process: the rig
/// has a GET/POST driver but no PUT, and a PUT is what a "method with no
/// `do_X`" looks like on the wire.
async fn put(server: &TestServer, path: &str) -> (u16, Value) {
    let host = server.url().trim_start_matches("http://").to_string();
    let req = Request::builder()
        .method(Method::PUT)
        .uri(format!("{}{}", server.url(), path))
        .header(header::HOST, host)
        .body(Body::empty())
        .expect("the request builds");
    server.request(req).await
}

/// A GET on each mounted `POST_ONLY_PATHS` route is the 405 with `Allow: POST`
/// and the Python's `{path} answers a POST, not a GET` body - the same answer
/// `fallback` gives the unmounted ones (`serve/handler.py` 610-618), now reached
/// through `app`'s `method_not_allowed_fallback`.
#[tokio::test]
async fn a_get_on_a_mounted_post_only_path_answers_405_with_allow_post() {
    let server = server().await;
    for path in ["/v1/chat/completions", "/v1/completions", "/tokenize"] {
        let (status, body, headers) = server.get_headers(path).await;
        assert_eq!(status, 405, "GET {path}: {body}");
        assert_eq!(
            headers.get("allow").and_then(|v| v.to_str().ok()),
            Some("POST"),
            "the 405 on {path} names the method: {headers:?}"
        );
        assert_eq!(
            body["error"]["message"],
            format!("{path} answers a POST, not a GET"),
            "{path}: {body}"
        );
    }
}

/// A PUT is a method Python has no `do_PUT` for.
///
/// KNOWN LOW (left unfixed on purpose): Python answers 501 `unsupported` for a
/// method with no `do_X`, while Rust falls through every `fallback` branch and
/// answers the bare 404 `{"error": {"message": "not found"}}` - the same 404 an
/// unknown path gets. This row pins the CURRENT Rust answer (404), identical for
/// a mounted `POST_ONLY_PATHS` path and an unmounted one, so the LOW is stated
/// rather than silently fixed here.
#[tokio::test]
async fn a_put_answers_the_bare_404_like_an_unmounted_path() {
    let server = server().await;
    let (mounted_status, mounted_body) = put(&server, "/v1/completions").await;
    let (unknown_status, unknown_body) = put(&server, "/nope").await;
    assert_eq!(mounted_status, 404, "PUT /v1/completions: {mounted_body}");
    assert_eq!(
        mounted_body,
        json!({"error": {"message": "not found"}}),
        "{mounted_body}"
    );
    assert_eq!(unknown_status, 404, "PUT /nope: {unknown_body}");
    assert_eq!(
        unknown_body,
        json!({"error": {"message": "not found"}}),
        "{unknown_body}"
    );
}
