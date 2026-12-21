//! `TM5b`: the shell page (`GET /`, `GET /api-monitor`, `GET /timeline`, `GET /cards` and `GET /engines`) and the files it
//! loads (`GET /web/<file>`, `GET /fonts/<file>`), not mounted yet.
//!
//! Python v0.10.0: `serve/handler.py::make_handler`, `Handler.do_GET` - the
//! `/web/` and `/fonts/` branches and the shell branch. In v0.10.0 `""` and
//! `/api-monitor` both serve the shell `index.html` ("one shell serves both
//! views"): there is no separate `monitor.html`. The shell branch answers 200 with
//! `Content-Type: text/html; charset=utf-8`, `Content-Length` and the file's
//! bytes, no `Cache-Control`, and asks no key ("the page is inert without
//! the data, so it needs no key"). The `/web/<file>` branch answers 404 when
//! the name carries a `/` or `\`, its extension is none of the five types
//! (`.css`, `.js`, `.svg`, `.png`, `.webp`) or the file is not there; else
//! 200 with the extension's type, `Cache-Control: no-cache` and
//! `Content-Length`. The `/fonts/<file>` branch answers 404 when the name
//! carries a `/` or `\`, does not end in `.woff2` or the file is not there;
//! else 200 with `font/woff2`, `Cache-Control: max-age=86400` and
//! `Content-Length`. `Handler.request_path` folds the path before the
//! branch, every trailing `/` stripped, so `/api-monitor//` and
//! `/web/app.css/` are served too. Every 404 is the app fallback's
//! `{"error": {"message": "not found"}}` through [`json_response`] and
//! [`msg_body`], as the app's `fallback` writes it.
//!
//! Python reads the files from disk at each request; Flowtilla embeds the
//! served files in the one static table below (`include_bytes!`) and looks
//! them up by name, so a name the table lacks is the 404 like a missing file
//! is. `index.html` carries the Flowtilla branding edits: the Flowtilla
//! title and wordmark, Basalt's logo, icon and support lines removed - so
//! Basalt's logo and icon files (`mark.svg`, `favicon.svg`,
//! `favicon-32.png`, `apple-touch-icon.png`) and the Salty mascot images
//! (`salty.png`, `salty-card-*.webp`) are deliberately not served; `/web/`
//! answers them 404 like any file the table lacks. `fonts/OFL.txt` is the
//! fonts' license: it ships beside them in the tree and is never served.
//! Python's split-port `api_script` injection has no Flowtilla counterpart:
//! Flowtilla serves on one port, so there is no second-port script to inject.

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

/// The files the shell page loads, embedded as one table of name, bytes and
/// content type. The page itself is reached through `/` and `/api-monitor`
/// (one shell serves both views); the table keeps every served file in one
/// place.
static TABLE: [(&str, Served); 31] = [
    (
        "index.html",
        Served {
            bytes: include_bytes!("../../web/index.html"),
            content_type: "text/html; charset=utf-8",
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
        "bench.js",
        Served {
            bytes: include_bytes!("../../web/bench.js"),
            content_type: "text/javascript; charset=utf-8",
        },
    ),
    (
        "chat.js",
        Served {
            bytes: include_bytes!("../../web/chat.js"),
            content_type: "text/javascript; charset=utf-8",
        },
    ),
    (
        "console-kit.js",
        Served {
            bytes: include_bytes!("../../web/console-kit.js"),
            content_type: "text/javascript; charset=utf-8",
        },
    ),
    (
        "console-panes.js",
        Served {
            bytes: include_bytes!("../../web/console-panes.js"),
            content_type: "text/javascript; charset=utf-8",
        },
    ),
    (
        "overview.js",
        Served {
            bytes: include_bytes!("../../web/overview.js"),
            content_type: "text/javascript; charset=utf-8",
        },
    ),
    (
        "i18n.js",
        Served {
            bytes: include_bytes!("../../web/i18n.js"),
            content_type: "text/javascript; charset=utf-8",
        },
    ),
    (
        "i18n-ar.js",
        Served {
            bytes: include_bytes!("../../web/i18n-ar.js"),
            content_type: "text/javascript; charset=utf-8",
        },
    ),
    (
        "i18n-en.js",
        Served {
            bytes: include_bytes!("../../web/i18n-en.js"),
            content_type: "text/javascript; charset=utf-8",
        },
    ),
    (
        "i18n-es.js",
        Served {
            bytes: include_bytes!("../../web/i18n-es.js"),
            content_type: "text/javascript; charset=utf-8",
        },
    ),
    (
        "i18n-fr.js",
        Served {
            bytes: include_bytes!("../../web/i18n-fr.js"),
            content_type: "text/javascript; charset=utf-8",
        },
    ),
    (
        "i18n-it.js",
        Served {
            bytes: include_bytes!("../../web/i18n-it.js"),
            content_type: "text/javascript; charset=utf-8",
        },
    ),
    (
        "i18n-ko.js",
        Served {
            bytes: include_bytes!("../../web/i18n-ko.js"),
            content_type: "text/javascript; charset=utf-8",
        },
    ),
    (
        "i18n-ru.js",
        Served {
            bytes: include_bytes!("../../web/i18n-ru.js"),
            content_type: "text/javascript; charset=utf-8",
        },
    ),
    (
        "i18n-tr.js",
        Served {
            bytes: include_bytes!("../../web/i18n-tr.js"),
            content_type: "text/javascript; charset=utf-8",
        },
    ),
    (
        "i18n-zh.js",
        Served {
            bytes: include_bytes!("../../web/i18n-zh.js"),
            content_type: "text/javascript; charset=utf-8",
        },
    ),
    (
        "lock.js",
        Served {
            bytes: include_bytes!("../../web/lock.js"),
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
        "marked.js",
        Served {
            bytes: include_bytes!("../../web/marked.js"),
            content_type: "text/javascript; charset=utf-8",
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
        "timeline.js",
        Served {
            bytes: include_bytes!("../../web/timeline.js"),
            content_type: "text/javascript; charset=utf-8",
        },
    ),
    (
        "cards.js",
        Served {
            bytes: include_bytes!("../../web/cards.js"),
            content_type: "text/javascript; charset=utf-8",
        },
    ),
    (
        "controls.js",
        Served {
            bytes: include_bytes!("../../web/controls.js"),
            content_type: "text/javascript; charset=utf-8",
        },
    ),
    (
        "engines.js",
        Served {
            bytes: include_bytes!("../../web/engines.js"),
            content_type: "text/javascript; charset=utf-8",
        },
    ),
    (
        "share.js",
        Served {
            bytes: include_bytes!("../../web/share.js"),
            content_type: "text/javascript; charset=utf-8",
        },
    ),
    (
        "shell.js",
        Served {
            bytes: include_bytes!("../../web/shell.js"),
            content_type: "text/javascript; charset=utf-8",
        },
    ),
    (
        "topbar.js",
        Served {
            bytes: include_bytes!("../../web/topbar.js"),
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

/// The table entry of a name - Python's `f.is_file()` in
/// `serve/handler.py::make_handler` (`Handler.do_GET`): a name the table
/// lacks is the 404, as a file missing from disk is.
fn lookup(name: &str) -> Option<&'static Served> {
    TABLE.iter().find(|(file, _)| *file == name).map(|(_, served)| served)
}

/// The app's fallback 404, written as `serve/handler.py::make_handler`'s
/// `Handler.do_GET` writes it: the bare `{"error": {"message": "not found"}}`
/// through the same writers the app's `fallback` uses.
fn not_found() -> Response {
    json_response(StatusCode::NOT_FOUND, &msg_body("not found"))
}

/// The 200 of a served file: the content type, the optional
/// `Cache-Control` and the `Content-Length` `send_header` writes. The page
/// carries no `Cache-Control`.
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

/// The five `/web/` types in `serve/handler.py::make_handler`
/// (`Handler.do_GET`): the extension decides the content type, and an
/// extension outside the five is the 404 - the `.svg`, `.png` and `.webp`
/// types are kept even though the table holds no such file, as Python keeps
/// them.
const WEB_TYPES: [(&str, &str); 5] = [
    (".css", "text/css; charset=utf-8"),
    (".js", "text/javascript; charset=utf-8"),
    (".svg", "image/svg+xml"),
    (".png", "image/png"),
    (".webp", "image/webp"),
];

/// Python's `os.path.splitext(name)[1]` in `serve/handler.py::make_handler`
/// (`Handler.do_GET`): the extension, the dot included, and `""` for a name
/// with none - a leading dot is no extension, as `splitext` reads it.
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

/// `GET /` in `serve/handler.py::make_handler` (`Handler.do_GET`): the
/// shell page, no key and no `Cache-Control`. Python's
/// `Handler.request_path` folds `/` to `""`; the route answers only that
/// folded path (an `/index.html` path stays the 404, as it is not a `/web/`
/// type).
async fn index(State(csp): State<String>) -> Response {
    let Some(served) = lookup("index.html") else {
        return not_found();
    };
    html_response(served, &csp)
}

/// `GET /api-monitor` in `serve/handler.py::make_handler` (`Handler.do_GET`):
/// the same shell page as `/` ("one shell serves both views"), no key and no
/// `Cache-Control`. The routes that land here are `/api-monitor`,
/// `/api-monitor/` and `/api-monitor/{*rest}`, so the folded path - every
/// trailing `/` stripped, as `Handler.request_path` does - is read from the
/// original URI: a path that folds to something else is the 404, as in
/// Python.
async fn page(State(csp): State<String>, uri: OriginalUri) -> Response {
    if uri.path().trim_end_matches('/') != "/api-monitor" {
        return not_found();
    }
    let Some(served) = lookup("index.html") else {
        return not_found();
    };
    html_response(served, &csp)
}

/// `GET /timeline`, `GET /cards` and `GET /engines` serve the same shell page as `/` and `/api-monitor`.
/// Every trailing `/` is stripped as `Handler.request_path` does.
async fn view_page(State(csp): State<String>, uri: OriginalUri) -> Response {
    if !matches!(uri.path().trim_end_matches('/'), "/timeline" | "/cards" | "/engines") {
        return not_found();
    }
    let Some(served) = lookup("index.html") else {
        return not_found();
    };
    html_response(served, &csp)
}

/// `GET /web/<file>` in `serve/handler.py::make_handler` (`Handler.do_GET`):
/// the name carries no `/` or `\`, its extension is one of the five types
/// and the table holds the file, else the 404; else 200 with the type,
/// `Cache-Control: no-cache` and `Content-Length`. The name is read raw
/// from the original URI, as Python reads `self.path` undecoded, and every
/// trailing `/` is stripped as `Handler.request_path` does, so
/// `/web/app.css/` serves the file.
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

/// `GET /fonts/<file>` in `serve/handler.py::make_handler`
/// (`Handler.do_GET`): the name carries no `/` or `\`, ends in `.woff2` and
/// the table holds the file, else the 404; else 200 with `font/woff2`,
/// `Cache-Control: max-age=86400` and `Content-Length`. The table key is
/// the file's path under `web/` (`fonts/<name>`), and the trailing `/` fold
/// is as `Handler.request_path`.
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
/// them asks a key, and the app's edge gate (the Host check) fronts them
/// once mounted. No fallback lives here: `Router::merge` refuses two routers
/// with a fallback, and the app's own answers everything else. The one HTML
/// page carries `Content-Security-Policy` with the value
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
        .route("/timeline", get(view_page))
        .route("/timeline/", get(view_page))
        .route("/cards", get(view_page))
        .route("/cards/", get(view_page))
        .route("/engines", get(view_page))
        .route("/engines/", get(view_page))
        .route("/web/{*rest}", get(web_file))
        .route("/fonts/{*rest}", get(font_file))
        .with_state(crate::security::frame_ancestors(trusted_origins))
}

/// The routes with no trusted origins: `router_with(&[])`.
#[must_use = "these routes do nothing unless they are merged into the app"]
pub fn router() -> Router {
    router_with(&[])
}
