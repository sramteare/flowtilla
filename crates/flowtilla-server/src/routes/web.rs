//! `TM5b`: the request monitor page (`GET /api-monitor`) and the files it loads
//! (`GET /web/<file>`, `GET /fonts/<file>`), not mounted yet.
//!
//! Python: `basalt @ 0db0a4faa, serve/handler.py` 497-503 - the page answers
//! 200 with `Content-Type: text/html; charset=utf-8`, `Content-Length` and
//! the file's bytes, no `Cache-Control`, and asks no key (497: "the page is
//! inert without the data, so it needs no key"). 480-496 - `/web/<file>`:
//! 404 when the name carries a `/` or `\`, its extension is none of the four
//! types (482-483: `.css`, `.js`, `.svg`, `.png`) or the file is not there
//! (486); else 200 with the extension's type, `Cache-Control: no-cache` and
//! `Content-Length` (490-493). 466-479 - `/fonts/<file>`: 404 when the name
//! carries a `/` or `\`, does not end in `.woff2` or the file is not there
//! (469); else 200 with `font/woff2`, `Cache-Control: max-age=86400` and
//! `Content-Length` (474-476). 110-113 - `request_path`: the path is folded
//! before the branch, every trailing `/` stripped, so `/api-monitor//` and
//! `/web/app.css/` are served too. Every 404 is the app fallback's
//! `{"error": {"message": "not found"}}` (470, 487) through [`json_response`]
//! and [`msg_body`], as the app's `fallback` writes it.
//!
//! Python reads the files from disk at each request (472, 489, 498:
//! `f.read_bytes()`); Flowtilla embeds the served files in the one static
//! table below (`include_bytes!`) and looks them up by name, so a
//! name the table lacks is the 404 like a missing file is. `index.html` and
//! `monitor.html` carry the Flowtilla branding edits (user decision, 2026-12-11):
//! the Flowtilla title and wordmark, Basalt's logo, icon and support lines
//! removed, and the "Back to Basalt" link deleted - so Basalt's logo and icon
//! files (`mark.svg`, `favicon.svg`, `favicon-32.png`, `apple-touch-icon.png`)
//! are deliberately not served; `/web/` answers them 404 like any file the
//! table lacks. `fonts/OFL.txt` is the fonts' license: it ships beside them in
//! the tree and is never served (469, 486).

use axum::body::Bytes;
use axum::extract::{OriginalUri, State};
use axum::http::header::{self, HeaderValue};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::Router;

use super::body::{json_response, msg_body};

/// One served file: its bytes and the content type the table answers it with.
struct Served {
    bytes: &'static [u8],
    content_type: &'static str,
}

/// The files the two pages load, embedded as one table of name, bytes and
/// content type. The pages themselves are reached through `/` (the stats page)
/// and `/api-monitor` (the request monitor); the table keeps every served
/// file in one place.
static TABLE: [(&str, Served); 8] = [
    (
        "index.html",
        Served {
            bytes: include_bytes!("../../web/index.html"),
            content_type: "text/html; charset=utf-8",
        },
    ),
    (
        "monitor.html",
        Served {
            bytes: include_bytes!("../../web/monitor.html"),
            content_type: "text/html; charset=utf-8",
        },
    ),
    (
        "monitor.js",
        Served {
            bytes: include_bytes!("../../web/monitor.js"),
            content_type: "text/javascript; charset=utf-8",
        },
    ),
    (
        "app.js",
        Served {
            bytes: include_bytes!("../../web/app.js"),
            content_type: "text/javascript; charset=utf-8",
        },
    ),
    (
        "logs.js",
        Served {
            bytes: include_bytes!("../../web/logs.js"),
            content_type: "text/javascript; charset=utf-8",
        },
    ),
    (
        "app.css",
        Served {
            bytes: include_bytes!("../../web/app.css"),
            content_type: "text/css; charset=utf-8",
        },
    ),
    (
        "fonts/geist-latin-wght.woff2",
        Served {
            bytes: include_bytes!("../../web/fonts/geist-latin-wght.woff2"),
            content_type: "font/woff2",
        },
    ),
    (
        "fonts/geist-mono-latin-wght.woff2",
        Served {
            bytes: include_bytes!("../../web/fonts/geist-mono-latin-wght.woff2"),
            content_type: "font/woff2",
        },
    ),
];

/// The table entry of a name - Python's `f.is_file()` (469, 486): a name the
/// table lacks is the 404, as a file missing from disk is.
fn lookup(name: &str) -> Option<&'static Served> {
    TABLE.iter().find(|(file, _)| *file == name).map(|(_, served)| served)
}

/// The app's fallback 404 (470, 487): the bare
/// `{"error": {"message": "not found"}}` through the same writers the app's
/// `fallback` uses.
fn not_found() -> Response {
    json_response(StatusCode::NOT_FOUND, &msg_body("not found"))
}

/// The 200 of a served file (473-478, 490-495, 499-503): the content type,
/// the optional `Cache-Control` and the `Content-Length` `send_header`
/// writes. The page carries no `Cache-Control` (499-501 writes none).
fn file_response(served: &Served, content_type: &str, cache_control: Option<&'static str>) -> Response {
    let mut response = (
        StatusCode::OK,
        [(header::CONTENT_TYPE, content_type)],
        Bytes::from_static(served.bytes),
    )
        .into_response();
    let headers = response.headers_mut();
    if let Some(cache_control) = cache_control {
        headers.insert(header::CACHE_CONTROL, HeaderValue::from_static(cache_control));
    }
    if let Ok(value) = HeaderValue::from_str(&served.bytes.len().to_string()) {
        headers.insert(header::CONTENT_LENGTH, value);
    }
    response
}

/// The four `/web/` types (482-483): the extension decides the content type,
/// and an extension outside the four is the 404 (486) - the `.svg` and `.png`
/// types are kept even though the table holds no such file, as Python keeps
/// them.
const WEB_TYPES: [(&str, &str); 4] = [
    (".css", "text/css; charset=utf-8"),
    (".js", "text/javascript; charset=utf-8"),
    (".svg", "image/svg+xml"),
    (".png", "image/png"),
];

/// Python's `os.path.splitext(name)[1]` (485): the extension, the dot
/// included, and `""` for a name with none - a leading dot is no extension,
/// as `splitext` reads it.
fn extension(name: &str) -> &str {
    match name.rfind('.') {
        Some(at) if at > 0 => &name[at..],
        _ => "",
    }
}

/// An HTML page's 200 with its `Content-Security-Policy` header, the value
/// `security::frame_ancestors` gives for the configured trusted origins.
fn html_response(served: &Served, csp: &str) -> Response {
    let mut response = file_response(served, served.content_type, None);
    if let Ok(value) = HeaderValue::from_str(csp) {
        response.headers_mut().insert(header::CONTENT_SECURITY_POLICY, value);
    }
    response
}

/// `GET /` (551-553): the stats page, no key and no `Cache-Control`. Python's
/// `request_path` folds `/` to `""`; the route answers only that folded path
/// (an `/index.html` path stays the 404, as it is not a `/web/` type).
async fn index(State(csp): State<String>) -> Response {
    let Some(served) = lookup("index.html") else {
        return not_found();
    };
    html_response(served, &csp)
}

/// `GET /api-monitor` (497-503): the page, no key and no `Cache-Control`.
/// The routes that land here are `/api-monitor`, `/api-monitor/` and
/// `/api-monitor/{*rest}`, so the folded path - every trailing `/` stripped,
/// as `request_path` does (110-113) - is read from the original URI: a path
/// that folds to something else is the 404, as in Python.
async fn page(State(csp): State<String>, uri: OriginalUri) -> Response {
    if uri.path().trim_end_matches('/') != "/api-monitor" {
        return not_found();
    }
    let Some(served) = lookup("monitor.html") else {
        return not_found();
    };
    html_response(served, &csp)
}

/// `GET /web/<file>` (480-496): the name carries no `/` or `\`, its
/// extension is one of the four types and the table holds the file, else the
/// 404; else 200 with the type, `Cache-Control: no-cache` and
/// `Content-Length`. The name is read raw from the original URI, as Python
/// reads `self.path` undecoded (465, 481), and every trailing `/` is stripped
/// as `request_path` does (110-113), so `/web/app.css/` serves the file.
async fn web_file(uri: OriginalUri) -> Response {
    let relative = uri.path().trim_start_matches('/').trim_end_matches('/');
    let Some(name) = relative.strip_prefix("web/") else {
        return not_found();
    };
    if name.contains('/') || name.contains('\\') {
        return not_found();
    }
    let ext = extension(name);
    let Some((_, content_type)) = WEB_TYPES.iter().find(|(type_ext, _)| *type_ext == ext) else {
        return not_found();
    };
    let Some(served) = lookup(name) else {
        return not_found();
    };
    file_response(served, content_type, Some("no-cache"))
}

/// `GET /fonts/<file>` (466-479): the name carries no `/` or `\`, ends in
/// `.woff2` and the table holds the file, else the 404; else 200 with
/// `font/woff2`, `Cache-Control: max-age=86400` and `Content-Length`. The
/// table key is the file's path under `web/` (`fonts/<name>`), and the
/// trailing `/` fold is as `request_path` (110-113).
async fn font_file(uri: OriginalUri) -> Response {
    let relative = uri.path().trim_start_matches('/').trim_end_matches('/');
    let Some(name) = relative.strip_prefix("fonts/") else {
        return not_found();
    };
    if name.contains('/') || name.contains('\\') || extension(name) != ".woff2" {
        return not_found();
    }
    let Some(served) = lookup(relative) else {
        return not_found();
    };
    file_response(served, "font/woff2", Some("max-age=86400"))
}

/// The routes of the item, for the integrator to merge into the app: none of
/// them asks a key (497's comment), and the app's edge gate (the Host check)
/// fronts them once mounted. No fallback lives here: `Router::merge` refuses
/// two routers with a fallback, and the app's own answers everything else.
/// The two HTML pages carry `Content-Security-Policy` with the value
/// `security::frame_ancestors` gives for `trusted_origins`; the `/web/*` and
/// `/fonts/*` files carry no such header. The computed value is the router's
/// own state, so the merged router still has no app state.
#[must_use = "these routes do nothing unless they are merged into the app"]
pub fn router_with(trusted_origins: &[String]) -> Router {
    Router::new()
        .route("/", get(index))
        .route("/api-monitor", get(page))
        .route("/api-monitor/", get(page))
        .route("/api-monitor/{*rest}", get(page))
        .route("/web/{*rest}", get(web_file))
        .route("/fonts/{*rest}", get(font_file))
        .with_state(crate::security::frame_ancestors(trusted_origins))
}

/// The routes with no trusted origins: `router_with(&[])`.
#[must_use = "these routes do nothing unless they are merged into the app"]
pub fn router() -> Router {
    router_with(&[])
}
