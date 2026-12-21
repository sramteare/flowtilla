//! The HTML pages' clickjacking header: `Content-Security-Policy:
//! frame-ancestors`, from `serve/security.py::frame_ancestors`, through the
//! full app (`routes::app` via `TestServer`) with an API key set and one
//! trusted origin configured. The `/web/*` and `/fonts/*` files carry no such
//! header, and the key still guards `/api/state/stream`.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::time::Duration;

use axum::body::Body;
use axum::http::{HeaderMap, Method, Request, StatusCode};
use flowtilla_server::testing::TestServer;

const TRUSTED_ORIGIN: &str = "https://chat.example.com/";
const EXPECTED_CSP: &str = "frame-ancestors 'self' http://localhost:* http://127.0.0.1:* https://localhost:* https://127.0.0.1:* https://chat.example.com";

async fn server() -> TestServer {
    TestServer::start_with(&[], vec![], |cfg| {
        cfg.api_key = "secret".to_string();
        cfg.trusted_origins = vec![TRUSTED_ORIGIN.to_string()];
    })
    .await
    .expect("server")
}

async fn get(server: &TestServer, path: &str) -> (StatusCode, HeaderMap) {
    let request = Request::builder()
        .method(Method::GET)
        .uri(format!("{}{path}", server.url()))
        .header("host", "127.0.0.1")
        .body(Body::empty())
        .expect("request");
    let response = tokio::time::timeout(Duration::from_secs(5), server.response(request))
        .await
        .expect("answer");
    let status = response.status();
    let headers = response.headers().clone();
    (status, headers)
}

fn csp(headers: &HeaderMap) -> Option<String> {
    headers
        .get("content-security-policy")
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned)
}

#[tokio::test]
async fn html_pages_carry_frame_ancestors_without_key() {
    let server = server().await;
    for path in ["/", "/api-monitor"] {
        let (status, headers) = get(&server, path).await;
        assert_eq!(status, StatusCode::OK, "{path}");
        assert_eq!(csp(&headers).as_deref(), Some(EXPECTED_CSP), "{path}");
    }
}

#[tokio::test]
async fn web_and_font_files_carry_no_csp_without_key() {
    let server = server().await;
    for path in ["/web/app.css", "/fonts/geist-latin-wght.woff2"] {
        let (status, headers) = get(&server, path).await;
        assert_eq!(status, StatusCode::OK, "{path}");
        assert!(csp(&headers).is_none(), "{path} carries no CSP header");
    }
}

#[tokio::test]
async fn state_stream_still_needs_the_key() {
    let server = server().await;
    let (status, _) = get(&server, "/api/state/stream").await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
}
