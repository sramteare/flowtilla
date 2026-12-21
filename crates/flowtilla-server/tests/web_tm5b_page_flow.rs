//! `TM5b` step 5 (the integrator's patch): the page's own requests against the
//! mounted app with an API key set, made the way `web/monitor.js` makes them -
//! the relative `api/monitor` fetches with the `Authorization: Bearer` key from
//! the key form (monitor.js 36, 221, 279), and the Clear button's POST with
//! `Content-Type: application/json`, the `{}` body and the browser's same-host
//! `Origin` (monitor.js 269).
//!
//! Python: `basalt @ 0db0a4faa, serve/handler.py` 497-503 (the page needs no
//! key), 505-513 (`GET /api/monitor` asks the key), 620-632 (the clear's
//! gates: the key, then the `OWN_PAGE_ROUTES` own-page check).
//!
//! The `/api/monitor` answers need TM5's monitor routes mounted in `app()`; the
//! mount is `ServerConfig.live` (TM10b-2b-1), so [`keyed_app`] builds one model's
//! monitor ring and the hub that owns it. The page case needs no mount.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::time::Duration;

use axum::body::{to_bytes, Body};
use axum::extract::Request;
use axum::http::{Method, StatusCode};
use flowtilla_router::api::{Config, Hooks, Setup};
use flowtilla_server::routes::{app, LiveRoutes, ServerConfig};
use flowtilla_server::telemetry::monitor::{MonitorConfig, MonitorRing};
use flowtilla_server::telemetry::Telemetry;
use tower::ServiceExt;

const KEY: &str = "the-page-flow-key";

/// The app with an API key set: the page answers without one, the data asks.
///
/// The data's two cases need the monitor routes mounted, and the mount is
/// `ServerConfig.live` (TM10b-2b-1): one model, so one monitor ring, behind the
/// hub the telemetry thread owns (`main.rs` builds one ring per configured
/// model the same way).
fn keyed_app() -> axum::Router {
    let setup = Setup::new(Config::default());
    let handle = setup.spawn(BTreeMap::new(), None, Hooks::logging());
    let (telemetry, _thread) = Telemetry::start_with_monitors(
        64,
        vec![MonitorRing::new(serde_json::json!("page"), MonitorConfig::default())],
    );
    let cfg = ServerConfig {
        api_key: KEY.to_string(),
        live: LiveRoutes {
            monitor: Some(telemetry.monitor_hub()),
            ..LiveRoutes::default()
        },
        ..ServerConfig::default()
    };
    app(handle, cfg)
}

/// An app with no API key: the edge gate's Host check runs only while no key
/// is set (`routes/gates.rs` 49: `if cfg.api_key.is_empty()` around the
/// `host_allowed` check at 55; `basalt @ 0db0a4faa, serve/handler.py` 205:
/// `if shared.api_key or host_allowed(...)`, the key makes the check moot),
/// so the foreign-Host test below cannot ride on [`keyed_app`].
fn unkeyed_app() -> axum::Router {
    let setup = Setup::new(Config::default());
    let handle = setup.spawn(BTreeMap::new(), None, Hooks::logging());
    app(handle, ServerConfig::default())
}

/// One request through the app: the status and the body as text.
async fn drive(
    app: &axum::Router,
    method: Method,
    uri: &str,
    headers: &[(&str, &str)],
    body: Body,
) -> (StatusCode, String) {
    let mut builder = Request::builder().method(method).uri(uri);
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    let response = tokio::time::timeout(
        Duration::from_secs(10),
        app.clone().oneshot(builder.body(body).expect("a request")),
    )
    .await
    .expect("an answer within 10 s")
    .expect("the router answers");
    let status = response.status();
    let bytes = tokio::time::timeout(Duration::from_secs(10), to_bytes(response.into_body(), 1 << 20))
        .await
        .expect("the body within 10 s")
        .expect("the body reads");
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

/// The page: `GET /api-monitor` with no key at all answers 200 - the shell
/// page is inert without the data, so it needs no key
/// (`serve/handler.py::make_handler`, `Handler.do_GET`). In v0.10.0 there is
/// no separate monitor page: the shell `index.html` serves `/api-monitor`,
/// so the answer is its bytes and its `<title>Flowtilla</title>`.
#[tokio::test]
async fn the_page_answers_without_a_key() {
    let app = keyed_app();
    let (status, body) = drive(&app, Method::GET, "/api-monitor", &[], Body::empty()).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(body.contains("<title>Flowtilla</title>"));
    let disk = std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("web/index.html"))
        .expect("the shell page on disk");
    assert_eq!(body, disk, "the body is the shell index.html on disk");
}

/// The data: `GET /api/monitor` with no key answers 401 - then the page shows
/// its key form (monitor.js 279) - and with the Bearer key from the form, 200.
#[tokio::test]
async fn the_data_answers_the_key_form() {
    let app = keyed_app();
    let (status, _) = drive(&app, Method::GET, "/api/monitor", &[], Body::empty()).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    let bearer = format!("Bearer {KEY}");
    let (status, body) = drive(
        &app,
        Method::GET,
        "/api/monitor",
        &[("authorization", bearer.as_str())],
        Body::empty(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
}

/// The Clear button: a POST with the Bearer key, `Content-Type:
/// application/json`, the `{}` body and the browser's same-host `Origin`
/// answers 200 (the gates of `serve/handler.py` 620-628).
#[tokio::test]
async fn clear_answers_the_browser_post() {
    let app = keyed_app();
    let host = "127.0.0.1:9000";
    let bearer = format!("Bearer {KEY}");
    let origin = format!("http://{host}");
    let (status, body) = drive(
        &app,
        Method::POST,
        "/api/monitor/clear",
        &[
            ("authorization", bearer.as_str()),
            ("content-type", "application/json"),
            ("host", host),
            ("origin", origin.as_str()),
        ],
        Body::from("{}"),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
}

/// The edge gate fronts the mounted page: Python's `parse_request` Host check
/// runs before `do_GET` reaches the page branch (`basalt @ 0db0a4faa,
/// serve/handler.py` 204-215 read here: 205 passes the request when a key is
/// set or `host_allowed` holds, 210-213 answers the 403 `forbidden`; the page
/// branch is 497-503). So `GET /api-monitor` with `Host: evil.example` on the
/// un-keyed app is refused 403 with the gate's body (`routes/gates.rs` 49-76
/// and `security.rs` 299-305 `host_allowed`: a name that is no IP, no
/// localhost and not a listed name fails), and the same request with the
/// loopback Host answers 200 - the refusal is the Host, not the route.
#[tokio::test]
async fn the_page_with_a_foreign_host_is_refused_by_the_edge_gate() {
    let app = unkeyed_app();
    let (status, body) = drive(
        &app,
        Method::GET,
        "/api-monitor",
        &[("host", "evil.example")],
        Body::empty(),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
    assert_eq!(
        body,
        r#"{"error": {"type": "forbidden", "message": "Host 'evil.example' is not allowed (DNS rebinding protection). Reaching the server under this name on purpose? Start the server with --allowed-host NAME, or with --api-key KEY, which turns this check off"}}"#,
        "the gate's body, `err_body` of `flowtilla-api/src/errors.rs` 97-103"
    );
    let (status, body) = drive(
        &app,
        Method::GET,
        "/api-monitor",
        &[("host", "127.0.0.1:9000")],
        Body::empty(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
}

/// A POST on the mounted page answers the fallback: `/api-monitor` has a GET
/// route once mounted, so a POST there goes through the app's
/// `method_not_allowed_fallback(fallback)` (`routes/mod.rs` 216-217) and not
/// an unmatched-path fallback. `do_POST` gates the key first (`basalt @
/// 0db0a4faa, serve/handler.py` 620-626; here `routes/gates.rs` 291-301
/// `api_gates`), so the same POST without the header is 401. With the key the
/// POST falls to `util::post_unmounted` (`routes/mod.rs` 271-275), and on this
/// key-only app - no models configured, nothing shown - the `{}` body names no
/// model and answers the `model is required` 404 of `unknown_model_body(None)`
/// (`routes/util.rs` 155-158), not Python's plain `not found` (848-850),
/// because a server showing nothing has nowhere to route an unnamed POST.
#[tokio::test]
async fn a_post_to_the_page_answers_the_fallback() {
    let app = keyed_app();
    let bearer = format!("Bearer {KEY}");
    let (status, body) = drive(
        &app,
        Method::POST,
        "/api-monitor",
        &[("authorization", bearer.as_str()), ("content-type", "application/json")],
        Body::from("{}"),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    assert_eq!(
        body,
        r#"{"error": {"message": "model is required", "type": "invalid_request_error", "param": "model", "code": "model_not_found"}}"#,
        "the `model is required` 404 of `unknown_model_body(None)`, `flowtilla-api/src/openai/request.rs` 232-244"
    );
    let (status, body) = drive(
        &app,
        Method::POST,
        "/api-monitor",
        &[("content-type", "application/json")],
        Body::from("{}"),
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "{body}");
    assert_eq!(
        body, r#"{"error": {"type": "authentication_error", "message": "missing or wrong API key"}}"#,
        "the key is asked first, as Python's `do_POST` (`serve/handler.py` 620-626)"
    );
}
