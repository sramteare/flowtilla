//! `TM5b`: the request monitor page (`GET /api-monitor`) and the files it loads
//! (`/web/<file>`, `/fonts/<file>`), driven over axum's tower `oneshot` on
//! `web::router()` with the app's `fallback` mounted beside it (the router
//! carries none: `src/routes/web.rs` 203-204).
//!
//! Python: `basalt @ 0db0a4faa, serve/handler.py` 497-503 (the page: 200,
//! `text/html; charset=utf-8`, `Content-Length`, no key, no `Cache-Control`),
//! 480-496 (`/web/<file>`: the four types, `Cache-Control: no-cache`, the
//! 404s), 466-479 (`/fonts/<file>`: `.woff2` only, `font/woff2`,
//! `Cache-Control: max-age=86400`), 110-113 (`request_path`: every trailing
//! `/` stripped, so `/api-monitor//` and `/web/app.css/` are served too).
//! Every 404 is the app fallback's `{"error": {"message": "not found"}}`.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::Duration;

use axum::body::{to_bytes, Body};
use axum::extract::Request;
use axum::http::header::{HeaderName, CACHE_CONTROL, CONTENT_LENGTH, CONTENT_TYPE};
use axum::http::{HeaderMap, StatusCode};
use axum::response::IntoResponse;
use flowtilla_server::routes::web::router;
use sha2::{Digest, Sha256};
use tower::ServiceExt;

/// The final sha256 of the branded `monitor.html` (brief step 1b), pinned
/// here so the pin survives a re-copy of the file.
const PAGE_SHA: &str = "1029a89dfe5dc8806a51dbd098e3370b3e10e52f42ee194daf744e18110e230e";
const MONITOR_JS_SHA: &str = "018f39cc69e567ca7902b67f1a5c697dbcbb1a6a61d00b9450981bfbbf0b197b";
const APP_CSS_SHA: &str = "e83cc80adde57d46a0e857018660a45b7153c85ffa9bc22ce8e59f9e45373450";
const GEIST_SHA: &str = "19f9c92546aa300c312235e3125af1b81394d8db9a4bc4a425cd5b641d2d54e1";
const GEIST_MONO_SHA: &str = "684ad5b531f81d43c1e8c7038262d5db7cdc1f68006e04d6c7769efa8d33c8cc";

/// The `web/` directory the router embeds, read from disk beside the crate.
fn web_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("web")
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hex = String::with_capacity(64);
    for byte in Sha256::digest(bytes) {
        let _ = write!(hex, "{byte:02x}");
    }
    hex
}

fn header_value(headers: &HeaderMap, name: HeaderName) -> Option<String> {
    headers
        .get(name)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned)
}

/// The app's fallback 404 (basalt @ 0db0a4faa, serve/handler.py 470, 487),
/// written as `body.rs`'s `json_response` writes it: the bare
/// `{"error": {"message": "not found"}}` with `Content-Type: application/json`.
/// `web::router()` carries no fallback of its own, so the test mounts it the
/// way the app does.
async fn app_fallback() -> impl IntoResponse {
    (
        StatusCode::NOT_FOUND,
        [(CONTENT_TYPE, "application/json")],
        r#"{"error": {"message": "not found"}}"#,
    )
}

/// One request through a fresh `web::router()` with the app's fallback: the
/// status, the headers and the whole body.
async fn drive(uri: &str, headers: &[(&str, &str)]) -> (StatusCode, HeaderMap, Vec<u8>) {
    let mut builder = Request::builder().uri(uri);
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    let request = builder.body(Body::empty()).expect("a request");
    let app = router().fallback(app_fallback);
    let response = tokio::time::timeout(Duration::from_secs(10), app.oneshot(request))
        .await
        .expect("an answer within 10 s")
        .expect("the router answers");
    let status = response.status();
    let headers = response.headers().clone();
    let bytes = tokio::time::timeout(Duration::from_secs(10), to_bytes(response.into_body(), 16 << 20))
        .await
        .expect("the body within 10 s")
        .expect("the body reads");
    (status, headers, bytes.to_vec())
}

/// Python: `serve/handler.py` 497-503 - the page answers 200 with
/// `text/html; charset=utf-8`, `Content-Length` and the file's bytes, and no
/// `Cache-Control`. The body is the copied `web/monitor.html` on disk, its
/// sha256 is the final table value, and the branding edits are in it: the
/// Flowtilla title and no `Basalt` anywhere (case-insensitive).
#[tokio::test]
async fn page_get_answers_the_monitor_html() {
    let (status, headers, body) = drive("/api-monitor", &[]).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        header_value(&headers, CONTENT_TYPE).as_deref(),
        Some("text/html; charset=utf-8")
    );
    assert_eq!(
        header_value(&headers, CONTENT_LENGTH).as_deref(),
        Some(body.len().to_string().as_str()),
        "Content-Length is the body length"
    );
    assert!(
        headers.get(CACHE_CONTROL).is_none(),
        "the page carries no Cache-Control"
    );
    let disk = std::fs::read(web_dir().join("monitor.html")).expect("the page on disk");
    assert_eq!(body, disk, "the body is the file on disk");
    assert_eq!(sha256_hex(&body), PAGE_SHA, "the final page sha256");
    let text = String::from_utf8(body).expect("the page is utf-8");
    assert!(text.contains("<title>Flowtilla requests</title>"));
    assert!(!text.to_lowercase().contains("basalt"), "no Basalt branding survives");
}

/// Python checks no key before the page branch (`serve/handler.py` 497: "the
/// page is inert without the data, so it needs no key"): a wrong key and no
/// headers at all both answer 200.
#[tokio::test]
async fn page_needs_no_key() {
    let (status, _, _) = drive("/api-monitor", &[("authorization", "Bearer wrong")]).await;
    assert_eq!(status, StatusCode::OK, "a wrong key is no worse than none");
    let (status, _, _) = drive("/api-monitor", &[]).await;
    assert_eq!(status, StatusCode::OK, "no headers at all");
}

/// Python folds the path before the branch (`request_path`, 110-113: every
/// trailing `/` stripped): `/api-monitor/`, `/api-monitor//` and
/// `/api-monitor?x=1` all serve the page's body, and `/web/app.css/` serves
/// the stylesheet's.
#[tokio::test]
async fn folded_paths_serve_the_same_body() {
    let (_, _, page) = drive("/api-monitor", &[]).await;
    for uri in [
        "/api-monitor/",
        "/api-monitor//",
        "/api-monitor?x=1",
        "/api-monitor/?x=1",
        "/api-monitor//?x=1",
    ] {
        let (status, _, body) = drive(uri, &[]).await;
        assert_eq!(status, StatusCode::OK, "{uri}");
        assert_eq!(body, page, "{uri} serves the same body");
    }
    let (_, _, css) = drive("/web/app.css", &[]).await;
    let (status, _, body) = drive("/web/app.css/", &[]).await;
    assert_eq!(status, StatusCode::OK, "/web/app.css/");
    assert_eq!(body, css, "the trailing slash is folded");
}

/// Python folds with `request_path` (basalt @ 0db0a4faa, serve/handler.py
/// 110-113: query dropped, trailing `/` stripped) and serves the page only
/// when the folded path is `/api-monitor`; anything else is the app's 404,
/// the fallback's `{"error": {"message": "not found"}}`.
#[tokio::test]
async fn page_catch_all_serves_only_slash_folds() {
    for uri in [
        "/api-monitor/x",
        "/api-monitor/x/",
        "/api-monitor//x",
        "/api-monitorx",
        "/api-monitor/monitor.html",
    ] {
        let (status, headers, body) = drive(uri, &[]).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{uri}");
        assert_eq!(
            header_value(&headers, CONTENT_TYPE).as_deref(),
            Some("application/json"),
            "{uri}"
        );
        assert_eq!(
            String::from_utf8(body).expect("utf-8"),
            r#"{"error": {"message": "not found"}}"#,
            "{uri}"
        );
    }
}

/// Each of the five served files at the URL the page asks for it: the status,
/// the exact `Content-Type`, the `Cache-Control` and `Content-Length`, and
/// the body's sha256 against the final table column.
#[tokio::test]
async fn every_served_file_answers_its_url() {
    let served: [(&str, &str, Option<&str>, &str); 5] = [
        ("/api-monitor", "text/html; charset=utf-8", None, PAGE_SHA),
        (
            "/web/monitor.js",
            "text/javascript; charset=utf-8",
            Some("no-cache"),
            MONITOR_JS_SHA,
        ),
        ("/web/app.css", "text/css; charset=utf-8", Some("no-cache"), APP_CSS_SHA),
        (
            "/fonts/geist-latin-wght.woff2",
            "font/woff2",
            Some("max-age=86400"),
            GEIST_SHA,
        ),
        (
            "/fonts/geist-mono-latin-wght.woff2",
            "font/woff2",
            Some("max-age=86400"),
            GEIST_MONO_SHA,
        ),
    ];
    for (uri, content_type, cache_control, sha) in served {
        let (status, headers, body) = drive(uri, &[]).await;
        assert_eq!(status, StatusCode::OK, "{uri}");
        assert_eq!(
            header_value(&headers, CONTENT_TYPE).as_deref(),
            Some(content_type),
            "{uri} Content-Type"
        );
        assert_eq!(
            header_value(&headers, CACHE_CONTROL).as_deref(),
            cache_control,
            "{uri} Cache-Control"
        );
        assert_eq!(
            header_value(&headers, CONTENT_LENGTH).as_deref(),
            Some(body.len().to_string().as_str()),
            "{uri} Content-Length"
        );
        assert_eq!(sha256_hex(&body), sha, "{uri} sha256");
    }
}

/// Every `href="…"` / `src="…"` of `monitor.html` starting with `web/` or
/// `fonts/`, and every `url(../fonts/…)` of `app.css`, answers 200 at `/` +
/// the path: a file the page needs and the table lacks fails here.
#[tokio::test]
async fn every_file_the_page_names_is_served() {
    let page = std::fs::read_to_string(web_dir().join("monitor.html")).expect("the page on disk");
    let css = std::fs::read_to_string(web_dir().join("app.css")).expect("the stylesheet on disk");
    let mut named: Vec<String> = Vec::new();
    for attr in ["href=\"", "src=\""] {
        let mut rest = page.as_str();
        while let Some(at) = rest.find(attr) {
            let after = &rest[at + attr.len()..];
            let end = after.find('"').expect("a closed quote");
            let path = &after[..end];
            if path.starts_with("web/") || path.starts_with("fonts/") {
                named.push(format!("/{path}"));
            }
            rest = &after[end..];
        }
    }
    let mut rest = css.as_str();
    while let Some(at) = rest.find("url(../") {
        let after = &rest[at + "url(../".len()..];
        let end = after.find(')').expect("a closed url");
        named.push(format!("/{}", &after[..end]));
        rest = &after[end..];
    }
    assert!(!named.is_empty(), "the page names files to serve");
    for uri in &named {
        let (status, _, _) = drive(uri, &[]).await;
        assert_eq!(status, StatusCode::OK, "{uri} is served");
    }
}

/// Python's 404s, each the app fallback's body: the fonts' license is never
/// served, `.html` is not a `/web/` type (480-496), `.ttf` is not a font here
/// (466-479), a `/` or `\` in the name, a file the table lacks, and Basalt's
/// logo and icon files, which this item does not ship.
#[tokio::test]
async fn unserved_paths_answer_404() {
    for uri in [
        "/web/fonts/OFL.txt",
        "/web/OFL.txt",
        "/fonts/OFL.txt",
        "/web/app.js",
        "/web/..%2Fapp.css",
        "/web/a/b.css",
        "/fonts/geist-latin-wght.ttf",
        "/web/monitor.html",
        "/web/mark.svg",
        "/web/favicon.svg",
        "/web/favicon-32.png",
        "/web/apple-touch-icon.png",
        "/web/.css",
        "/web/../app.css",
        "/fonts/",
    ] {
        let (status, headers, body) = drive(uri, &[]).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{uri}");
        assert_eq!(
            header_value(&headers, CONTENT_TYPE).as_deref(),
            Some("application/json"),
            "{uri}"
        );
        assert_eq!(
            String::from_utf8(body).expect("utf-8"),
            r#"{"error": {"message": "not found"}}"#,
            "{uri}"
        );
    }
}
