//! The web UI surface: the stats page and its assets, and `/api/state/stream`.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::time::Duration;

use axum::body::{to_bytes, Body, BodyDataStream};
use axum::http::{HeaderMap, Method, Request, StatusCode};
use axum::response::Response;
use axum::Router;
use flowtilla_router::api::{Config, Hooks, Setup};
use flowtilla_server::routes::ui_state::{router as ui_state_router, UiStateIntervals, UiStateRoutes};
use flowtilla_server::routes::{web, ServerConfig};
use flowtilla_server::testing::{fake_backend, TestServer};
use futures_util::TryStreamExt;
use serde_json::Value;
use tower::ServiceExt;

async fn web_get(path: &str) -> (StatusCode, HeaderMap, Vec<u8>) {
    let app = Router::new().merge(web::router());
    let request = Request::builder()
        .method(Method::GET)
        .uri(path)
        .body(Body::empty())
        .expect("request");
    let response = app.oneshot(request).await.expect("the router answers");
    let status = response.status();
    let headers = response.headers().clone();
    let body = to_bytes(response.into_body(), 32 << 20).await.expect("body").to_vec();
    (status, headers, body)
}

fn header(headers: &HeaderMap, name: &str) -> Option<String> {
    headers
        .get(name)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned)
}

#[tokio::test]
async fn stats_page_is_served_at_root_and_its_assets_load() {
    let disk = std::fs::read(format!("{}/web/index.html", env!("CARGO_MANIFEST_DIR"))).expect("index on disk");
    let (status, headers, body) = web_get("/").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        header(&headers, "content-type").as_deref(),
        Some("text/html; charset=utf-8")
    );
    assert_eq!(
        header(&headers, "content-length").as_deref(),
        Some(body.len().to_string().as_str())
    );
    assert!(headers.get("cache-control").is_none());
    assert_eq!(body, disk);
    let text = String::from_utf8(body).expect("utf-8");
    assert!(text.contains("<title>Flowtilla</title>"));
    let without_copy: String = text
        .lines()
        .filter(|line| !line.contains("copy any old one forward"))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        !without_copy.to_lowercase().contains("basalt"),
        "no basalt name on the page beyond the old storage-key copy"
    );
    assert!(
        text.contains("\"flowtilla.\" + k.slice(7)"),
        "the old basalt.* storage keys are copied forward"
    );
    assert!(text.contains("web/app.js"));
    assert!(text.contains("web/logs.js"));
    assert!(text.contains("web/overview.js"));
    assert!(text.contains("web/timeline.js"));
    assert!(text.contains("web/cards.js"));
    assert!(text.contains("web/controls.js"));
    assert!(text.contains("web/engines.js"));

    for (path, ctype, body_file) in [
        ("/web/app.js", "text/javascript; charset=utf-8", "app.js"),
        ("/web/logs.js", "text/javascript; charset=utf-8", "logs.js"),
        ("/web/overview.js", "text/javascript; charset=utf-8", "overview.js"),
        ("/web/timeline.js", "text/javascript; charset=utf-8", "timeline.js"),
        ("/web/cards.js", "text/javascript; charset=utf-8", "cards.js"),
        ("/web/controls.js", "text/javascript; charset=utf-8", "controls.js"),
        ("/web/engines.js", "text/javascript; charset=utf-8", "engines.js"),
        ("/web/app.css", "text/css; charset=utf-8", "app.css"),
    ] {
        let (status, headers, body) = web_get(path).await;
        assert_eq!(status, StatusCode::OK, "{path}");
        assert_eq!(header(&headers, "content-type").as_deref(), Some(ctype), "{path}");
        assert_eq!(header(&headers, "cache-control").as_deref(), Some("no-cache"), "{path}");
        let disk = std::fs::read(format!("{}/web/{body_file}", env!("CARGO_MANIFEST_DIR"))).expect("asset on disk");
        assert_eq!(body, disk, "{path}");
    }

    // One shell serves both views: `/api-monitor` answers index.html's bytes.
    let (status, headers, monitor_body) = web_get("/api-monitor").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        header(&headers, "content-type").as_deref(),
        Some("text/html; charset=utf-8")
    );
    assert_eq!(monitor_body, disk, "/api-monitor answers index.html's bytes");

    let (status, headers, timeline_body) = web_get("/timeline").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        header(&headers, "content-type").as_deref(),
        Some("text/html; charset=utf-8")
    );
    assert_eq!(timeline_body, disk, "/timeline answers index.html's bytes");
    for path in [
        "/api-monitor/",
        "/timeline/",
        "/cards",
        "/cards/",
        "/engines",
        "/engines/",
    ] {
        let (status, _, body) = web_get(path).await;
        assert_eq!(status, StatusCode::OK, "{path}");
        assert_eq!(body, disk, "{path} answers index.html's bytes");
    }

    let normalizer = "history.replaceState(null, \"\", q + location.search + location.hash)";
    assert!(text.contains(normalizer));
    assert!(
        text.contains(r"/^\/(api-monitor|timeline|cards|engines)$/"),
        "only the two top-level view paths are normalized"
    );
    let normalizer_offset = text.find(normalizer).expect("path normalizer");
    let first_asset_offset = ["web/", "fonts/", "api/"]
        .iter()
        .filter_map(|needle| text.find(needle))
        .min()
        .expect("first relative asset URL");
    assert!(
        normalizer_offset < first_asset_offset,
        "path normalizer must run before relative URLs are resolved"
    );

    let (status, _, _) = web_get("/web/index.html").await;
    assert_eq!(status, StatusCode::NOT_FOUND, "the page is only at /");
    for path in ["/web/mark.svg", "/web/favicon.svg", "/web/salty.png"] {
        let (status, _, _) = web_get(path).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{path} is not shipped");
    }
}

#[tokio::test]
async fn stats_page_never_needs_the_api_key() {
    let server = TestServer::start_with(&[], vec![], |cfg| {
        cfg.api_key = "secret".to_string();
    })
    .await
    .expect("server");
    let request = Request::builder()
        .method(Method::GET)
        .uri(format!("{}/", server.url()))
        .header("host", "127.0.0.1")
        .header("authorization", "Bearer wrong")
        .body(Body::empty())
        .expect("request");
    let response = tokio::time::timeout(Duration::from_secs(5), server.response(request))
        .await
        .expect("answer");
    assert_eq!(response.status(), StatusCode::OK);
}

struct Frames {
    stream: BodyDataStream,
    buffer: Vec<u8>,
}

impl Frames {
    fn new(response: Response) -> Self {
        Self {
            stream: response.into_body().into_data_stream(),
            buffer: Vec::new(),
        }
    }

    async fn next(&mut self) -> String {
        loop {
            if let Some(end) = self.buffer.windows(2).position(|window| window == b"\n\n") {
                let frame = self.buffer[..end + 2].to_vec();
                self.buffer.drain(..end + 2);
                return String::from_utf8(frame).expect("utf-8 frame");
            }
            let chunk = tokio::time::timeout(Duration::from_secs(5), self.stream.try_next())
                .await
                .expect("a frame within 5 s")
                .expect("stream error")
                .expect("a frame");
            self.buffer.extend_from_slice(&chunk);
        }
    }
}

fn frame_json(frame: &str) -> Value {
    assert!(
        frame.starts_with("event: state\ndata: ") && frame.ends_with("\n\n"),
        "frame {frame:?} is one state event"
    );
    serde_json::from_str(&frame["event: state\ndata: ".len()..frame.len() - 2]).expect("json data")
}

#[tokio::test]
async fn state_stream_is_keyed_and_starts_with_a_frame() {
    let server = TestServer::start_with(&[], vec![], |cfg| {
        cfg.api_key = "secret".to_string();
    })
    .await
    .expect("server");

    let no_key = Request::builder()
        .method(Method::GET)
        .uri(format!("{}/api/state/stream", server.url()))
        .header("host", "127.0.0.1")
        .body(Body::empty())
        .expect("request");
    let response = server.response(no_key).await;
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    let body = to_bytes(response.into_body(), 1 << 20).await.expect("body");
    let body: Value = serde_json::from_slice(&body).expect("json");
    assert_eq!(body["error"]["type"], "authentication_error");

    let keyed = Request::builder()
        .method(Method::GET)
        .uri(format!("{}/api/state/stream", server.url()))
        .header("host", "127.0.0.1")
        .header("authorization", "Bearer secret")
        .body(Body::empty())
        .expect("request");
    let response = tokio::time::timeout(Duration::from_secs(5), server.response(keyed))
        .await
        .expect("answer");
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        header(response.headers(), "content-type").as_deref(),
        Some("text/event-stream")
    );
    assert_eq!(header(response.headers(), "cache-control").as_deref(), Some("no-cache"));
    assert_eq!(header(response.headers(), "x-accel-buffering").as_deref(), Some("no"));
    let mut frames = Frames::new(response);
    let data = frame_json(&frames.next().await);
    assert_eq!(data["live"]["state"], "starting");
    assert!(data["models"].is_array());
    assert!(data["slots"].is_array());
}

#[tokio::test]
async fn state_stream_metrics_frame_carries_the_page_fields() {
    let server = TestServer::start(&["A"], vec![fake_backend("A")])
        .await
        .expect("server");
    let request = Request::builder()
        .method(Method::GET)
        .uri(format!("{}/api/state/stream", server.url()))
        .header("host", "127.0.0.1")
        .body(Body::empty())
        .expect("request");
    let response = tokio::time::timeout(Duration::from_secs(5), server.response(request))
        .await
        .expect("answer");
    assert_eq!(response.status(), StatusCode::OK);
    let mut frames = Frames::new(response);
    let data = frame_json(&frames.next().await);
    for key in [
        "live",
        "engine",
        "requests",
        "history",
        "slots",
        "models",
        "totals",
        "hardware",
        "hardware_static",
        "conversation",
    ] {
        assert!(data.get(key).is_some(), "the frame carries {key}");
    }
    let (_, slots) = server.get_json("/slots").await;
    assert_eq!(data["slots"], slots, "the stream's slots match /slots");
}

#[tokio::test]
async fn state_stream_limits_clients_to_eight() {
    let setup = Setup::new(Config::default());
    let handle = setup.spawn(BTreeMap::new(), None, Hooks::logging());
    let routes = UiStateRoutes::with_intervals(
        handle,
        ServerConfig::default(),
        UiStateIntervals {
            poll: Duration::from_millis(10),
            refresh: Duration::from_millis(50),
            heartbeat: Duration::from_millis(20),
            write_timeout: Duration::from_millis(200),
        },
    );
    let app = ui_state_router(routes);

    let mut open = Vec::new();
    for _ in 0..8 {
        let request = Request::builder()
            .method(Method::GET)
            .uri("/api/state/stream")
            .body(Body::empty())
            .expect("request");
        let response = tokio::time::timeout(Duration::from_secs(5), app.clone().oneshot(request))
            .await
            .expect("answer")
            .expect("response");
        assert_eq!(response.status(), StatusCode::OK);
        open.push(response);
    }
    let request = Request::builder()
        .method(Method::GET)
        .uri("/api/state/stream")
        .body(Body::empty())
        .expect("request");
    let response = tokio::time::timeout(Duration::from_secs(5), app.oneshot(request))
        .await
        .expect("answer")
        .expect("response");
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body = to_bytes(response.into_body(), 1 << 20).await.expect("body");
    let body: Value = serde_json::from_slice(&body).expect("json");
    assert_eq!(body["error"]["message"], "Too many UI streams (maximum 8)");
    drop(open);
}

#[tokio::test]
async fn state_stream_heartbeats_when_idle() {
    let setup = Setup::new(Config::default());
    let handle = setup.spawn(BTreeMap::new(), None, Hooks::logging());
    let routes = UiStateRoutes::with_intervals(
        handle,
        ServerConfig::default(),
        UiStateIntervals {
            poll: Duration::from_millis(10),
            refresh: Duration::from_secs(5),
            heartbeat: Duration::from_millis(30),
            write_timeout: Duration::from_millis(200),
        },
    );
    let app = ui_state_router(routes);
    let request = Request::builder()
        .method(Method::GET)
        .uri("/api/state/stream")
        .body(Body::empty())
        .expect("request");
    let response = tokio::time::timeout(Duration::from_secs(5), app.oneshot(request))
        .await
        .expect("answer")
        .expect("response");
    let mut frames = Frames::new(response);
    let _ = frame_json(&frames.next().await);
    let heartbeat = frames.next().await;
    assert_eq!(heartbeat, ": heartbeat\n\n");
}

#[tokio::test]
async fn state_stream_frame_total_sums_the_loaded_models() {
    let server = TestServer::start(&["A", "B"], vec![fake_backend("A"), fake_backend("B")])
        .await
        .expect("server");
    let request = Request::builder()
        .method(Method::GET)
        .uri(format!("{}/api/state/stream", server.url()))
        .header("host", "127.0.0.1")
        .body(Body::empty())
        .expect("request");
    let response = tokio::time::timeout(Duration::from_secs(5), server.response(request))
        .await
        .expect("answer");
    assert_eq!(response.status(), StatusCode::OK);
    let mut frames = Frames::new(response);
    let data = frame_json(&frames.next().await);
    assert!(data["total"].is_object());
    let slots = data["slots"].as_array().expect("slots");
    assert_eq!(
        data["total"]["slots"].as_u64(),
        Some(u64::try_from(slots.len()).expect("slot count"))
    );
    let busy = slots
        .iter()
        .filter(|slot| slot["is_processing"].as_bool() == Some(true))
        .count();
    assert_eq!(
        data["total"]["busy"].as_u64(),
        Some(u64::try_from(busy).expect("busy count"))
    );
    if let Some(models) = data["live"]["models"].as_array() {
        let expected = models
            .iter()
            .map(|model| model["tok_s"].as_f64().unwrap_or(0.0))
            .sum::<f64>();
        let actual = data["total"]["decode_tok_s"].as_f64().expect("decode_tok_s");
        assert!(
            (actual - expected).abs() <= 0.05,
            "total decode rate {actual} != {expected}"
        );
    }
}
