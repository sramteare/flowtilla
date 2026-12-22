//! `TM5b`: the shell page (`GET /` and `GET /api-monitor`, one shell serves
//! both views) and the files it loads (`/web/<file>`, `/fonts/<file>`),
//! driven over axum's tower `oneshot` on `web::router()` with the app's
//! `fallback` mounted beside it (the router carries none).
//!
//! Python v0.10.0: `serve/handler.py::make_handler`, `Handler.do_GET` (the
//! shell branch: 200, `text/html; charset=utf-8`, `Content-Length`, no key,
//! no `Cache-Control`; `/web/<file>`: the five types,
//! `Cache-Control: no-cache`, the 404s; `/fonts/<file>`: `.woff2` only,
//! `font/woff2`, `Cache-Control: max-age=86400`) and
//! `Handler.request_path` (every trailing `/` stripped, so
//! `/api-monitor//` and `/web/app.css/` are served too). Every 404 is the
//! app fallback's `{"error": {"message": "not found"}}`.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::collections::BTreeSet;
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

/// The final sha256 of the branded `index.html` (the one shell page, served
/// at both `/` and `/api-monitor`), pinned here so the pin survives a
/// re-copy of the file.
const PAGE_SHA: &str = "b5a0d228a1c8dbb9cf38c3ea700482826a8368e84e6da053059b54c29bf00d33";
const MONITOR_JS_SHA: &str = "f8201663eb221cad97dcd70405a2df5a0d48f5bb4394d265fcd69f0556784708";
const APP_CSS_SHA: &str = "5d83aa4016aaad6d650b3c6dc67259c1d8c4b886d0c9dbc1860b9fe91bea162b";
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

/// The app's fallback 404 (`serve/handler.py::make_handler`, `Handler.do_GET`),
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

/// Python v0.10.0: `serve/handler.py::make_handler`, `Handler.do_GET` - the
/// page answers 200 with `text/html; charset=utf-8`, `Content-Length` and
/// the file's bytes, and no `Cache-Control`. One shell serves both views:
/// `/api-monitor` answers the same `index.html` bytes as `/`. The body is
/// the copied `web/index.html` on disk, its sha256 is the final table
/// value, and the branding edits are in it: the Flowtilla title and no
/// `Basalt` anywhere (case-insensitive).
#[tokio::test]
async fn page_get_answers_the_index_html() {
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
    let disk = std::fs::read(web_dir().join("index.html")).expect("the page on disk");
    assert_eq!(body, disk, "the body is the file on disk");
    assert_eq!(sha256_hex(&body), PAGE_SHA, "the final page sha256");
    let (_, _, root_body) = drive("/", &[]).await;
    assert_eq!(root_body, body, "/api-monitor answers the same index.html bytes as /");
    let text = String::from_utf8(body).expect("the page is utf-8");
    assert!(text.contains("<title>Flowtilla</title>"));
    let without_copy: String = text
        .lines()
        .filter(|line| !line.contains("copy any old one forward"))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        !without_copy.to_lowercase().contains("basalt"),
        "no Basalt branding survives (beyond the old storage-key copy)"
    );
}

/// Python checks no key before the page branch (`Handler.do_GET`: "the page
/// is inert without the data, so it needs no key"): a wrong key and no
/// headers at all both answer 200.
#[tokio::test]
async fn page_needs_no_key() {
    let (status, _, _) = drive("/api-monitor", &[("authorization", "Bearer wrong")]).await;
    assert_eq!(status, StatusCode::OK, "a wrong key is no worse than none");
    let (status, _, _) = drive("/api-monitor", &[]).await;
    assert_eq!(status, StatusCode::OK, "no headers at all");
}

/// Python folds the path before the branch (`Handler.request_path`: every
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

/// Python folds with `Handler.request_path` (query dropped, trailing `/`
/// stripped) and serves the page only when the folded path is
/// `/api-monitor`; anything else is the app's 404, the fallback's
/// `{"error": {"message": "not found"}}`.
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

/// Every `href="…"` / `src="…"` of `index.html` starting with `web/` or
/// `fonts/`, and every `url(../fonts/…)` of `app.css`, answers 200 with the
/// right content type at `/` + the path: a reference to an unshipped file
/// (or a served file under the wrong type) fails here.
#[tokio::test]
async fn every_file_the_page_names_is_served() {
    let page = std::fs::read_to_string(web_dir().join("index.html")).expect("the page on disk");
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
        let expected = match Path::new(uri).extension().and_then(|ext| ext.to_str()) {
            Some("js") => "text/javascript; charset=utf-8",
            Some("css") => "text/css; charset=utf-8",
            Some("woff2") => "font/woff2",
            _ => panic!("index.html references an unexpected file type: {uri}"),
        };
        let (status, headers, _) = drive(uri, &[]).await;
        assert_eq!(status, StatusCode::OK, "{uri} is served");
        assert_eq!(
            header_value(&headers, CONTENT_TYPE).as_deref(),
            Some(expected),
            "{uri} Content-Type"
        );
    }
    // The shell's own scripts are among the named files (not just the CSS
    // and fonts the old monitor page loaded).
    for uri in ["/web/app.js", "/web/monitor.js", "/web/shell.js", "/web/share.js"] {
        assert!(named.contains(&uri.to_string()), "{uri} is named by index.html");
    }
}

/// Extensions a served-path reference may end in: the same set the scan
/// below looks for, matching the `/web/` types and the font type.
const REFERENCE_EXTENSIONS: [&str; 6] = ["js", "css", "png", "svg", "webp", "woff2"];

/// A character allowed in the name part of a served-path reference.
fn is_reference_char(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b'-')
}

/// Every served-path reference in `text`, as the regex
/// `(?:web|fonts)/[A-Za-z0-9_.-]+\.(?:js|css|png|svg|webp|woff2)` would
/// find them. `regex` is not a dev-dependency of `flowtilla-server`, so
/// this hand-written scan walks the bytes: at each `web/` or `fonts/`
/// prefix it takes the longest allowed run and keeps the latest dot in
/// that run whose following segment is one of [`REFERENCE_EXTENSIONS`]
/// (the greedy backtracking the regex would do), then resumes after the
/// match. A reference that is only a template, such as `web/i18n-<code>.js`,
/// has no such dot segment and is not a reference.
fn scan_served_path_references(text: &str) -> Vec<String> {
    let bytes = text.as_bytes();
    let mut found = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let prefix_len = if bytes[i..].starts_with(b"web/") {
            4
        } else if bytes[i..].starts_with(b"fonts/") {
            6
        } else {
            i += 1;
            continue;
        };
        let start = i + prefix_len;
        let mut end = start;
        while end < bytes.len() && is_reference_char(bytes[end]) {
            end += 1;
        }
        // The latest dot in the run whose segment up to the next dot (or
        // the end of the run) is a served extension.
        let mut matched_end = None;
        let mut search_from = start;
        while search_from < end {
            let Some(rel) = bytes[search_from..end].iter().position(|&byte| byte == b'.') else {
                break;
            };
            let dot = search_from + rel;
            let segment_end = bytes[dot + 1..end]
                .iter()
                .position(|&byte| byte == b'.')
                .map_or(end, |rel| dot + 1 + rel);
            if REFERENCE_EXTENSIONS
                .iter()
                .any(|extension| *extension == std::str::from_utf8(&bytes[dot + 1..segment_end]).expect("ascii"))
            {
                matched_end = Some(segment_end);
            }
            search_from = dot + 1;
        }
        match matched_end {
            Some(matched_end) => {
                found.push(String::from_utf8_lossy(&bytes[i..matched_end]).into_owned());
                i = matched_end;
            }
            None => {
                i = if end > i { end } else { i + 1 };
            }
        }
    }
    found
}

/// Served-path references that are legitimately not served, as
/// `(reference, reason)`. None expected: every `web/` or `fonts/`
/// reference a served file makes must answer 200 through the app.
const REFERENCE_ALLOW_LIST: &[(&str, &str)] = &[];

/// Every `.js` and `.css` file the web table serves - read from
/// `crates/flowtilla-server/web/` on disk, the same names the table
/// holds - and every served-path reference in those files (the scan in
/// [`scan_served_path_references`]) answers 200 through the app at `/`
/// + the reference. Unlike [`every_file_the_page_names_is_served`],
/// which only checks what `index.html` names, this catches a script or
/// stylesheet that still loads a file the table does not ship, such as
/// `web/salty.png`.
#[tokio::test]
async fn every_served_file_reference_is_served() {
    let mut files: Vec<PathBuf> = std::fs::read_dir(web_dir())
        .expect("the web directory on disk")
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.is_file()
                && path
                    .extension()
                    .and_then(|extension| extension.to_str())
                    .is_some_and(|extension| extension == "js" || extension == "css")
        })
        .collect();
    files.sort();
    assert!(!files.is_empty(), "the web directory holds .js and .css files");
    let mut referenced: BTreeSet<String> = BTreeSet::new();
    for file in &files {
        let text = std::fs::read_to_string(file).expect("a served .js or .css file on disk");
        for reference in scan_served_path_references(&text) {
            referenced.insert(reference);
        }
    }
    assert!(
        !referenced.is_empty(),
        "the served .js and .css files name other served files"
    );
    for reference in &referenced {
        if let Some((_, reason)) = REFERENCE_ALLOW_LIST.iter().find(|(allowed, _)| allowed == reference) {
            let _ = reason;
            continue;
        }
        let (status, _, _) = drive(&format!("/{reference}"), &[]).await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{reference} is named by a served file and is served"
        );
    }
}

/// Python's 404s (`serve/handler.py::make_handler`, `Handler.do_GET`), each
/// the app fallback's body: the fonts' license is never served, `.html` is
/// not a `/web/` type, `.ttf` is not a font here, a `/` or `\` in the name,
/// a file the table lacks, and Basalt's logo, icon and Salty mascot files,
/// which this item does not ship (`.webp` is a `/web/` type in Python, but
/// no `.webp` file is in the table).
#[tokio::test]
async fn unserved_paths_answer_404() {
    for uri in [
        "/web/fonts/OFL.txt",
        "/web/OFL.txt",
        "/fonts/OFL.txt",
        "/web/..%2Fapp.css",
        "/web/a/b.css",
        "/fonts/geist-latin-wght.ttf",
        "/web/monitor.html",
        "/web/mark.svg",
        "/web/favicon.svg",
        "/web/favicon-32.png",
        "/web/apple-touch-icon.png",
        "/web/salty.png",
        "/web/salty-card-wave.webp",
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
