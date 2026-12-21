//! `/api/state/stream` slot and shutdown behaviour: the permit lives with
//! the producer task (a stalled reader gives its slot back), disconnects
//! free slots, `UiState::close` and the drain signal end open streams, and
//! the key is asked before a slot is taken.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use axum::body::{Body, BodyDataStream};
use axum::http::{Method, Request, StatusCode};
use axum::response::Response;
use axum::Router;
use flowtilla_router::api::{Config, Hooks, Setup};
use flowtilla_server::routes::ui_state::{router as ui_state_router, UiStateIntervals, UiStateRoutes};
use flowtilla_server::routes::{app as routes_app, LiveRoutes, ServerConfig};
use futures_util::TryStreamExt;
use tokio::sync::{watch, OwnedSemaphorePermit, Semaphore};
use tower::ServiceExt;

fn intervals() -> UiStateIntervals {
    UiStateIntervals {
        poll: Duration::from_millis(10),
        refresh: Duration::from_millis(50),
        heartbeat: Duration::from_millis(20),
        write_timeout: Duration::from_millis(150),
    }
}

fn make_app(intervals: UiStateIntervals, cfg: ServerConfig) -> (Router, UiStateRoutes) {
    let setup = Setup::new(Config::default());
    let handle = setup.spawn(BTreeMap::new(), None, Hooks::logging());
    let routes = UiStateRoutes::with_intervals(handle, cfg, intervals);
    (ui_state_router(routes.clone()), routes)
}

async fn get_stream(app: Router) -> Response {
    let request = Request::builder()
        .method(Method::GET)
        .uri("/api/state/stream")
        .body(Body::empty())
        .expect("request");
    tokio::time::timeout(Duration::from_secs(5), app.oneshot(request))
        .await
        .expect("answer")
        .expect("response")
}

async fn get_stream_keyed(app: Router, key: Option<&str>) -> Response {
    let mut builder = Request::builder().method(Method::GET).uri("/api/state/stream");
    if let Some(key) = key {
        builder = builder.header("authorization", format!("Bearer {key}"));
    }
    let request = builder.body(Body::empty()).expect("request");
    tokio::time::timeout(Duration::from_secs(5), app.oneshot(request))
        .await
        .expect("answer")
        .expect("response")
}

/// Wait (bounded, no sleep pacing) until the semaphore shows `want` free.
async fn wait_permits(clients: &Arc<Semaphore>, want: usize, bound: Duration) {
    tokio::time::timeout(bound, async {
        loop {
            if clients.available_permits() == want {
                return;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("the slot count reaches the expected value within the bound");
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

    /// The body ends (no more items) within the bound.
    async fn ends_within(&mut self, bound: Duration) {
        tokio::time::timeout(bound, async {
            loop {
                match self.stream.try_next().await.expect("stream error") {
                    Some(_) => {}
                    None => return,
                }
            }
        })
        .await
        .expect("the body ends within the bound");
    }
}

#[tokio::test]
async fn stream_response_carries_connection_close() {
    let (app, _routes) = make_app(intervals(), ServerConfig::default());
    let response = get_stream(app).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response
            .headers()
            .get(axum::http::header::CONNECTION)
            .and_then(|value| value.to_str().ok()),
        Some("close"),
        "stream_state sets handler.close_connection = True (serve/util/ui_state.py::stream_state)"
    );
}

#[tokio::test]
async fn stalled_reader_gives_its_slot_back() {
    let (app, routes) = make_app(intervals(), ServerConfig::default());
    let _stalled = get_stream(app).await; // body never polled
                                          // The producer's write bound ends it once the 1-slot channel fills;
                                          // the permit returns with the task, not with the still-held body.
    wait_permits(&routes.state().clients(), 8, Duration::from_secs(3)).await;
}

#[tokio::test]
async fn disconnect_gives_the_slot_back() {
    let mut iv = intervals();
    iv.heartbeat = Duration::from_secs(5);
    iv.write_timeout = Duration::from_secs(5);
    let (app, routes) = make_app(iv, ServerConfig::default());
    let mut open = Vec::new();
    for _ in 0..8 {
        let response = get_stream(app.clone()).await;
        assert_eq!(response.status(), StatusCode::OK);
        open.push(response);
    }
    assert_eq!(routes.state().clients().available_permits(), 0);
    open.pop(); // disconnect one client
    tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            if routes.state().clients().available_permits() >= 1 {
                return;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("the dropped stream frees a slot within the bound");
    let response = get_stream(app).await;
    assert_eq!(response.status(), StatusCode::OK);
}

#[tokio::test]
async fn close_ends_every_stream_and_no_worker_restarts() {
    let mut iv = intervals();
    iv.heartbeat = Duration::from_secs(5);
    iv.write_timeout = Duration::from_secs(5);
    let (app, routes) = make_app(iv, ServerConfig::default());
    let mut first = Frames::new(get_stream(app.clone()).await);
    let mut second = Frames::new(get_stream(app.clone()).await);
    let _ = first.next().await;
    let _ = second.next().await;
    assert!(routes.state().is_running());
    routes.state().close();
    first.ends_within(Duration::from_secs(3)).await;
    second.ends_within(Duration::from_secs(3)).await;
    tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            if !routes.state().is_running() {
                return;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("the worker stops within the bound");
    // A stream after close takes a slot but starts no worker and no frame.
    let mut later = Frames::new(get_stream(app).await);
    later.ends_within(Duration::from_secs(3)).await;
    assert!(!routes.state().is_running());
}

#[tokio::test]
async fn drain_signal_ends_open_streams() {
    let setup = Setup::new(Config::default());
    let handle = setup.spawn(BTreeMap::new(), None, Hooks::logging());
    let (drain_tx, drain_rx) = watch::channel(false);
    let cfg = ServerConfig {
        live: LiveRoutes {
            drain: Some(drain_rx),
            ..LiveRoutes::default()
        },
        ..ServerConfig::default()
    };
    let app = routes_app(handle, cfg);
    let mut frames = Frames::new(get_stream(app).await);
    let _ = frames.next().await;
    drain_tx.send(true).expect("drain sender");
    frames.ends_within(Duration::from_secs(3)).await;
}

#[tokio::test]
async fn key_is_asked_before_the_client_limit_and_starts_no_worker() {
    let cfg = ServerConfig {
        api_key: "secret".to_string(),
        ..ServerConfig::default()
    };
    let (app, routes) = make_app(intervals(), cfg);
    // Take all eight slots directly.
    let mut held: Vec<OwnedSemaphorePermit> = Vec::new();
    for _ in 0..8 {
        held.push(routes.state().clients().try_acquire_owned().expect("a slot"));
    }
    // Without the key: 401, not 503.
    let response = get_stream_keyed(app.clone(), None).await;
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    // With the key: the limit answers.
    let response = get_stream_keyed(app.clone(), Some("secret")).await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    drop(held);
    // No stream ever started: a 401 leaves the worker unstarted.
    let response = get_stream_keyed(app, None).await;
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    assert!(!routes.state().is_running());
}

#[tokio::test]
async fn reconnect_gets_the_latest_published_frame() {
    let mut iv = intervals();
    iv.heartbeat = Duration::from_secs(5);
    iv.write_timeout = Duration::from_secs(5);
    let (app, routes) = make_app(iv, ServerConfig::default());
    let mut first = Frames::new(get_stream(app.clone()).await);
    let _ = first.next().await;
    let _ = first.next().await; // the periodic refresh publishes again
    drop(first);
    tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            if routes.state().latest().0 >= 2 {
                return;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("a second frame publishes within the bound");
    let (_, latest) = routes.state().latest();
    let mut again = Frames::new(get_stream(app).await);
    let frame = again.next().await;
    assert!(frame.starts_with("event: state\ndata: "));
    assert_eq!(Some(frame), latest.as_deref().cloned());
}
