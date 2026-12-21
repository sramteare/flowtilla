//! `GET /api/state/stream`: the stats page's live state SSE stream.
//!
//! Python: `basalt @ 0db0a4faa serve/util/ui_state.py` and `serve/handler.py`
//! 548-551. One bounded frame publisher serves every client: a worker polls the
//! router's cheap key every 100 ms, rebuilds the frame when the key moves or
//! one second has passed since the last publish, and stores the latest frame
//! with a version all clients share. A new client gets the latest frame at
//! once; an idle client gets `: heartbeat\n\n` after ten seconds; at most eight
//! streams run at once (503 past that). The route asks the API key first, as
//! `do_GET` does, before taking a client slot or starting the worker.

use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::task::{Context as TaskContext, Poll};
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::extract::{ConnectInfo, Request, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::Response;
use axum::routing::get;
use flowtilla_router::api::{Reply, ReplyWaiter, RouterHandle, Views};
use futures_util::Stream;
use tokio::sync::{mpsc, watch, OwnedSemaphorePermit, Semaphore};
use tokio::time::Instant;

use super::body::{json_response, msg_body};
use super::gates;
use super::{status, ServerConfig, Shared};
use crate::conn::ConnInfo;

/// How many UI streams may run at once: Python's `BoundedSemaphore(8)`
/// (`serve/util/ui_state.py` 12).
pub const MAX_UI_STREAMS: usize = 8;

/// How often the worker examines the router's key (`stop.wait(.1)`).
pub const UI_STATE_POLL: Duration = Duration::from_millis(100);

/// How long one published frame stands before a periodic snapshot is due
/// (`time.monotonic() + 1`, `serve/util/ui_state.py` 37).
pub const UI_STATE_REFRESH: Duration = Duration::from_secs(1);

/// How long an idle stream waits before its `: heartbeat` comment
/// (`timeout=10`, `serve/util/ui_state.py` 64).
pub const UI_STATE_HEARTBEAT: Duration = Duration::from_secs(10);

/// The socket timeout armed on the stream's own socket before the loop:
/// `serve/util/ui_state.py::stream_state` sets `handler.connection.settimeout(5)`
/// first, so a client that stops reading is disconnected (the kernel resets
/// the connection once unsent data has waited this long, `TCP_USER_TIMEOUT`).
pub const UI_STATE_SOCKET_TIMEOUT: Duration = Duration::from_secs(5);

/// The bound on one frame's hand-off to its client: Python puts the same 5 s
/// on the connection before the loop (`serve/util/ui_state.py::stream_state`),
/// so a blocked write raises and the `finally` releases the slot. The Rust
/// body has no socket timeout of its own - when hyper stops polling it (a
/// stalled write), only the producing task can end: it `send_timeout`s each
/// frame with this bound, and on timeout the task ends and its permit goes
/// back with it (the permit rides the producer's job, not the body).
pub const UI_STATE_WRITE_TIMEOUT: Duration = Duration::from_secs(5);

/// The bound on one key read: the router's views are in-process and answer at
/// once; this keeps a wedged actor from parking the publisher.
const KEY_VIEW_BOUND: Duration = Duration::from_secs(2);

/// The publisher's intervals, injectable so a test need not wait the
/// production seconds: the worker poll, the periodic refresh, the idle
/// heartbeat and the per-frame write bound.
#[derive(Debug, Clone, Copy)]
pub struct UiStateIntervals {
    /// How often the worker reads the key.
    pub poll: Duration,
    /// How long a frame stands before the periodic refresh.
    pub refresh: Duration,
    /// How long an idle stream waits before its heartbeat.
    pub heartbeat: Duration,
    /// The bound on one frame's hand-off to the body.
    pub write_timeout: Duration,
}

impl Default for UiStateIntervals {
    fn default() -> Self {
        Self {
            poll: UI_STATE_POLL,
            refresh: UI_STATE_REFRESH,
            heartbeat: UI_STATE_HEARTBEAT,
            write_timeout: UI_STATE_WRITE_TIMEOUT,
        }
    }
}

/// One published frame: its version (monotonic, 0 before the first frame) and
/// the complete SSE frame text.
#[derive(Clone)]
struct Published {
    version: u64,
    frame: Option<Arc<String>>,
}

/// The one bounded frame publisher the streams share.
pub struct UiState {
    shared: Shared,
    published: watch::Sender<Published>,
    stop: watch::Sender<bool>,
    clients: Arc<Semaphore>,
    running: Arc<AtomicBool>,
    closed: AtomicBool,
    intervals: UiStateIntervals,
}

impl UiState {
    fn new(shared: Shared, intervals: UiStateIntervals) -> Self {
        let (published, _) = watch::channel(Published {
            version: 0,
            frame: None,
        });
        let (stop, _) = watch::channel(false);
        Self {
            shared,
            published,
            stop,
            clients: Arc::new(Semaphore::new(MAX_UI_STREAMS)),
            running: Arc::new(AtomicBool::new(false)),
            closed: AtomicBool::new(false),
            intervals,
        }
    }

    /// The eight stream slots, exposed for tests that prove the bound without
    /// standing up eight bodies.
    #[must_use]
    pub fn clients(&self) -> Arc<Semaphore> {
        Arc::clone(&self.clients)
    }

    /// The current frame's version and frame text, when a frame has published.
    #[must_use]
    pub fn latest(&self) -> (u64, Option<Arc<String>>) {
        let published = self.published.borrow();
        (published.version, published.frame.clone())
    }

    /// Whether the frame-publishing worker task is currently running.
    #[must_use]
    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::SeqCst)
    }

    /// Ends the worker and every stream, as `UIState.close` does on server
    /// shutdown. A later start is ignored (Python's `start` checks `stop`).
    pub fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
        self.stop.send_replace(true);
    }

    fn start(self: &Arc<Self>) {
        if self.closed.load(Ordering::SeqCst) || self.running.swap(true, Ordering::SeqCst) {
            return;
        }
        let weak = Arc::downgrade(self);
        let running = Arc::clone(&self.running);
        let mut stop = self.stop.subscribe();
        let poll = self.intervals.poll;
        tokio::spawn(async move {
            let _guard = RunningGuard(running);
            let mut previous: Option<String> = None;
            let mut deadline = Instant::now();
            let mut last_error: Option<String> = None;
            loop {
                if *stop.borrow() {
                    break;
                }
                let Some(state) = weak.upgrade() else {
                    break;
                };
                state.tick(&mut previous, &mut deadline, &mut last_error).await;
                drop(state);
                tokio::select! {
                    () = tokio::time::sleep(poll) => {}
                    changed = stop.changed() => {
                        if changed.is_err() {
                            break;
                        }
                    }
                }
            }
        });
    }

    async fn tick(
        self: &Arc<Self>,
        previous: &mut Option<String>,
        deadline: &mut Instant,
        last_error: &mut Option<String>,
    ) {
        let key = match Self::state_key(&self.shared).await {
            Ok(key) => key,
            Err(error) => {
                note_error(&format!("the UI state key read failed: {error}"), last_error);
                return;
            }
        };
        if previous.as_deref() == Some(key.as_str()) && Instant::now() < *deadline {
            return;
        }
        match status::ui_state_frame(&self.shared).await {
            Ok(json) => {
                *last_error = None;
                *previous = Some(key);
                *deadline = Instant::now() + self.intervals.refresh;
                let frame = Arc::new(format!("event: state\ndata: {json}\n\n"));
                self.published.send_modify(|published| {
                    published.version = published.version.saturating_add(1);
                    published.frame = Some(frame);
                });
            }
            Err(error) => note_error(&format!("the UI state frame did not build: {error}"), last_error),
        }
    }

    /// The cheap key of the page's picture (`serve/util/ui_state.py` 16-28):
    /// the model states, the load progress, the router queue and swap, the
    /// replica and request transitions, and the start-up slots' progress. The
    /// frame is rebuilt when this key moves or the periodic refresh falls due.
    #[allow(clippy::too_many_lines)]
    async fn state_key(shared: &Shared) -> Result<String, String> {
        let statuses = shared
            .handle
            .views(Views::Metrics)
            .map_err(|err| format!("the status read never reached the core ({err})"))?;
        let telemetry = shared
            .handle
            .views(Views::Telemetry)
            .map_err(|err| format!("the telemetry read never reached the core ({err})"))?;
        let slots = shared
            .handle
            .views(Views::Slots)
            .map_err(|err| format!("the slots read never reached the core ({err})"))?;
        let (statuses, telemetry, slots) = tokio::join!(
            key_view("status", statuses),
            key_view("telemetry", telemetry),
            key_view("slots", slots)
        );
        let status_key = match statuses {
            Some(Reply::Metrics(rows)) => {
                let rows: Vec<_> = rows
                    .iter()
                    .map(|status| {
                        (
                            status.name.clone(),
                            status.value.as_str(),
                            status.error.clone(),
                            status.progress_percent,
                            status.parked_mib,
                        )
                    })
                    .collect();
                format!("{rows:?}")
            }
            _ => String::new(),
        };
        let telemetry_key = match telemetry {
            Some(Reply::Telemetry(view)) => {
                let models: Vec<_> = view
                    .models
                    .iter()
                    .map(|model| {
                        let replicas: Vec<_> = model
                            .replicas
                            .iter()
                            .map(|replica| {
                                (
                                    replica.replica,
                                    replica.generation,
                                    replica.loading.map(flowtilla_router::api::LoadKind::as_str),
                                )
                            })
                            .collect();
                        (model.model.clone(), model.pool, replicas)
                    })
                    .collect();
                let queue: Vec<_> = view.queue.iter().map(|turn| (turn.model.clone(), turn.holds)).collect();
                let swap = view.swap.as_ref().map(|swap| {
                    (
                        swap.from.clone(),
                        swap.to.clone(),
                        format!("{:?}", swap.phase),
                        swap.waiting,
                    )
                });
                format!("{models:?}|{queue:?}|{swap:?}|{:?}", view.shown)
            }
            _ => String::new(),
        };
        let slots_key = match slots {
            Some(Reply::Slots(targets)) => {
                let mut parts = Vec::new();
                for target in &targets {
                    parts.push(format!(
                        "{}:{}:{}",
                        target.resident.0, target.replica.0, target.in_flight
                    ));
                    for turn in &target.live {
                        let first_token = turn.live.start.figures.first_token_unix_ns.load(Ordering::Relaxed) != 0;
                        parts.push(format!("t{}:{:?}:{first_token}", turn.turn.0, turn.live.slot));
                    }
                }
                parts.join(",")
            }
            _ => String::new(),
        };
        let startup_key = match &shared.startup {
            Some(startup) => {
                let view = startup.borrow();
                let slots: Vec<_> = view
                    .slots
                    .iter()
                    .map(|slot| {
                        (
                            slot.name.clone(),
                            slot.state,
                            slot.error.clone(),
                            slot.max_context,
                            slot.model,
                            slot.names.clone(),
                        )
                    })
                    .collect();
                format!("{slots:?}|{}|{:?}", view.done, view.front)
            }
            None => String::new(),
        };
        Ok(format!("{status_key}|{telemetry_key}|{slots_key}|{startup_key}"))
    }
}

/// One bounded key view read: the reply, or `None` on a refusal, a gone actor
/// or the bound running out.
async fn key_view(what: &str, waiter: ReplyWaiter) -> Option<Reply> {
    match tokio::time::timeout(KEY_VIEW_BOUND, waiter).await {
        Ok(Ok(reply)) => Some(reply),
        Ok(Err(err)) => {
            tracing::warn!(view = what, "the UI state key read failed ({err})");
            None
        }
        Err(_) => {
            tracing::warn!(view = what, "the UI state key read ran out its bound");
            None
        }
    }
}

/// Logs one failure sentence; the same failure repeated until a success is
/// printed once (Python's `last_error` dedupe).
fn note_error(message: &str, last_error: &mut Option<String>) {
    if last_error.as_deref() != Some(message) {
        eprintln!("[server] warning: UI state update failed ({message})");
        *last_error = Some(message.to_string());
    }
}

/// Clears the worker's running flag when the task ends - normally, by close,
/// by a dropped publisher, or by a panic in the worker.
struct RunningGuard(Arc<AtomicBool>);

impl Drop for RunningGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

/// The route state: the publisher whose shared handle carries the key and the
/// router the frame reads.
#[derive(Clone)]
pub struct UiStateRoutes {
    state: Arc<UiState>,
}

impl UiStateRoutes {
    /// The routes over a router handle and a config, with the production
    /// intervals: the way a route test mounts the stream alone.
    #[must_use = "the routes answer nothing until `router` mounts them"]
    pub fn new(handle: RouterHandle, cfg: ServerConfig) -> Self {
        Self::with_intervals(handle, cfg, UiStateIntervals::default())
    }

    /// [`UiStateRoutes::new`] with the worker and stream intervals injected.
    #[must_use = "the routes answer nothing until `router` mounts them"]
    pub fn with_intervals(handle: RouterHandle, cfg: ServerConfig, intervals: UiStateIntervals) -> Self {
        let startup = handle.startup();
        let shared = Shared {
            handle,
            cfg: Arc::new(cfg),
            startup,
        };
        Self {
            state: Arc::new(UiState::new(shared, intervals)),
        }
    }

    /// The app's route state over the `Shared` it already built. When
    /// `drain` is `Some`, a watcher waits on it and closes the publisher
    /// when the drain flips (or the sender goes away), ending every open
    /// stream instead of letting the drain wait the whole grace bound -
    /// the Rust form of `serve/handler.py::Server.shutdown` calling
    /// `UIState.close` (`serve/util/ui_state.py::UIState.close`). Only
    /// spawned inside a tokio runtime; with no runtime there is no task
    /// to watch on, and `None` spawns nothing (tests mounting the routes
    /// directly close the state themselves).
    pub(crate) fn from_shared(shared: Shared, drain: Option<watch::Receiver<bool>>) -> Self {
        let state = Arc::new(UiState::new(shared, UiStateIntervals::default()));
        if let Some(mut drain) = drain {
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                let watched = Arc::clone(&state);
                handle.spawn(async move {
                    loop {
                        if *drain.borrow_and_update() {
                            break;
                        }
                        if drain.changed().await.is_err() {
                            break;
                        }
                    }
                    watched.close();
                });
            }
        }
        Self { state }
    }

    /// The publisher behind the route, for a test that inspects its client
    /// bound or closes it.
    #[must_use]
    pub fn state(&self) -> &Arc<UiState> {
        &self.state
    }
}

/// The route for the app to merge. A GET only; no fallback lives here.
#[must_use = "these routes do nothing unless they are merged into the app"]
pub fn router(routes: UiStateRoutes) -> axum::Router {
    axum::Router::new()
        .route("/api/state/stream", get(stream_get))
        .with_state(routes)
}

/// `GET /api/state/stream`: key first (`serve/handler.py` 548-551), then one
/// of the eight stream slots, then the SSE loop. A refused key is 401 before a
/// slot is taken or the worker starts; a ninth client is the 503 of
/// `stream_state` (`serve/util/ui_state.py` 52-54), word for word.
async fn stream_get(State(routes): State<UiStateRoutes>, req: Request) -> Response {
    let state = &routes.state;
    if let Some(deny) = gates::check_auth(&state.shared, req.headers()) {
        return deny;
    }
    let Ok(permit) = state.clients.clone().try_acquire_owned() else {
        return json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &msg_body("Too many UI streams (maximum 8)"),
        );
    };
    // The 5 s socket timeout (`serve/util/ui_state.py::stream_state` sets
    // `handler.connection.settimeout(5)` before its loop): arm it on this
    // stream's own socket now that the slot is taken, so a client that
    // stops reading is disconnected.
    if let Some(info) = req.extensions().get::<ConnectInfo<ConnInfo>>() {
        info.0.set_stream_timeout(UI_STATE_SOCKET_TIMEOUT);
    }
    state.start();
    let (frames_tx, frames_rx) = mpsc::channel(1);
    tokio::spawn(ui_stream_task(StreamJob {
        state: Arc::clone(state),
        published: state.published.subscribe(),
        stop: state.stop.subscribe(),
        heartbeat: state.intervals.heartbeat,
        write_timeout: state.intervals.write_timeout,
        frames: frames_tx,
        permit,
    }));
    let stream = UiStream { frames: frames_rx };
    let mut headers = axum::http::HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    // `serve/util/ui_state.py::stream_state` sets `handler.close_connection = True`: the socket closes when the stream ends, so no keep-alive connection outlives it.
    headers.insert(header::CONNECTION, HeaderValue::from_static("close"));
    headers.insert("x-accel-buffering", HeaderValue::from_static("no"));
    let mut response = Response::new(Body::from_stream(stream));
    *response.headers_mut() = headers;
    response
}

/// The body stream of one UI client: the frames the producer task sends.
/// The body holds no client slot - the permit rides the producer task (see
/// [`StreamJob`]), so a stalled write ends the task and returns the slot even
/// while hyper still holds this body. The body ends when the producer ends,
/// and a client that goes away drops the receiver, which ends the producer.
struct UiStream {
    frames: mpsc::Receiver<String>,
}

impl Stream for UiStream {
    type Item = Result<Bytes, std::io::Error>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Option<Self::Item>> {
        let me = self.get_mut();
        match me.frames.poll_recv(cx) {
            Poll::Ready(Some(frame)) => Poll::Ready(Some(Ok(Bytes::from(frame)))),
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    }
}

/// Everything one stream's producer needs. The permit is part of it: the
/// producer ends - and gives the slot back - with it, as Python's
/// `serve/util/ui_state.py::stream_state` `finally` releases `state.clients`
/// when its own loop ends (the 5 s socket timeout makes a blocked write
/// raise). Holding it in the body instead would keep the slot while hyper
/// stops polling a stalled write, locking out every later client with 503.
struct StreamJob {
    /// The publisher kept alive for as long as the client's stream runs, so a
    /// handler's response body outlives the router state extraction.
    state: Arc<UiState>,
    published: watch::Receiver<Published>,
    stop: watch::Receiver<bool>,
    heartbeat: Duration,
    write_timeout: Duration,
    frames: mpsc::Sender<String>,
    permit: OwnedSemaphorePermit,
}

/// The frame producer of one UI client (`serve/util/ui_state.py::stream_state`):
/// sends a new frame whenever the shared version moves, a heartbeat when the
/// stream has been idle for the heartbeat interval, and ends on the stop
/// signal, a gone body or the write bound. The slot returns with the task:
/// the permit is held here, not in the body, so the write bound ending this
/// task gives the slot back even while the body is still held by hyper.
async fn ui_stream_task(job: StreamJob) {
    let StreamJob {
        state: _state,
        mut published,
        mut stop,
        heartbeat,
        write_timeout,
        frames,
        permit: _permit,
    } = job;
    let mut version = 0_u64;
    let mut heartbeat_at = Instant::now() + heartbeat;
    loop {
        if frames.is_closed() || *stop.borrow() {
            break;
        }
        let current = {
            let current = published.borrow_and_update();
            (current.version, current.frame.clone())
        };
        let frame = if current.0 == version {
            let wait = heartbeat_at.saturating_duration_since(Instant::now());
            tokio::select! {
                changed = published.changed() => {
                    if changed.is_err() {
                        break;
                    }
                    continue;
                }
                () = tokio::time::sleep(wait) => Some(": heartbeat\n\n".to_string()),
                changed = stop.changed() => {
                    if changed.is_err() || *stop.borrow() {
                        break;
                    }
                    continue;
                }
                () = frames.closed() => break,
            }
        } else {
            version = current.0;
            match current.1 {
                Some(frame) => Some((*frame).clone()),
                None => continue,
            }
        };
        let Some(frame) = frame else {
            continue;
        };
        heartbeat_at = Instant::now() + heartbeat;
        match frames.send_timeout(frame, write_timeout).await {
            Ok(()) => {}
            Err(mpsc::error::SendTimeoutError::Closed(_) | mpsc::error::SendTimeoutError::Timeout(_)) => break,
        }
    }
}
