//! `GET /api/logs` and `/api/logs/stream`, not mounted yet.
//!
//! The plain read is `serve/handler.py` 1033-1046: `parse_qs` without blank
//! values, the `number()` closure (a negative clamps to 0, a non-number
//! takes its default), `min` with `LOG_FIRST_LINES`/`LOG_MAX_LINES` and
//! `logs.since(after or 0, limit)`. The stream is `serve/api/logs.py`: 400
//! on a bad cursor, 503 past the eight clients of `LogBuffer.clients`
//! (logbuf.py 26), `event: logs` frames with a snapshot JSON per frame, a
//! `: heartbeat` comment after ten idle seconds, a 200 ms poll - the two
//! intervals injected through [`LogsState`] so a test need not wait.

use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context as TaskContext, Poll};
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::extract::{Request, State};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::Response;
use axum::routing::get;
use flowtilla_api::errors::py_string;
use flowtilla_router::api::RouterHandle;
use futures_util::Stream;
use tokio::sync::{mpsc, watch, OwnedSemaphorePermit, Semaphore};

use super::body::{json_response, msg_body};
use super::gates;
use super::unquote_plus;
use super::{ServerConfig, Shared};
use crate::telemetry::logs::{py_isspace, LogRing, SnapshotReply, LOG_FIRST_LINES, LOG_MAX_LINES, MAX_LOG_STREAMS};

/// How often the stream asks the ring for news (api/logs.py 41:
/// `handler.server.log_stop.wait(.2)`).
pub const LOG_STREAM_POLL: Duration = Duration::from_millis(200);

/// How long an idle stream waits before its `: heartbeat` comment
/// (api/logs.py 35: `>= 10`).
pub const LOG_STREAM_HEARTBEAT: Duration = Duration::from_secs(10);

/// The bound on one frame's hand-off to its client: the Python puts the same
/// 5 s on the connection before the SSE loop (basalt @ 0db0a4faa
/// `serve/api/logs.py` 22-24: `handler.connection.settimeout(5)`), so a
/// write blocked that long raises, the loop ends and the `finally` releases
/// the slot (44-50). The Rust body has no socket timeout of its own - when
/// hyper stops polling it (a stalled write), only the producing task can
/// end: it `send_timeout`s each frame with this bound, and on timeout the
/// task ends and its permit goes back with it.
pub const LOG_STREAM_WRITE_TIMEOUT: Duration = Duration::from_secs(5);

/// What the two routes read: the ring handle (its task runs elsewhere,
/// see [`crate::telemetry::logs::RingTask`]), the stream semaphore that is
/// the Python's `BoundedSemaphore(8)` (logbuf.py 26), the stream's two
/// intervals, and the shutdown signal the Python waits on as
/// `handler.server.log_stop` (api/logs.py 25).
#[derive(Clone)]
pub struct LogsState {
    /// The ring the routes read.
    pub logs: Arc<LogRing>,
    /// The eight stream slots; a permit is held for the life of its stream.
    pub clients: Arc<Semaphore>,
    /// The poll period of a stream.
    pub poll: Duration,
    /// The idle wait after which a stream writes its heartbeat.
    pub heartbeat: Duration,
    /// The shutdown signal: a stream ends (`Ready(None)`) once this flips.
    pub stop: watch::Receiver<bool>,
}

impl LogsState {
    /// The state with the production intervals and the eight slots. The
    /// `stop` signal starts unset; the sender is kept by the caller (the
    /// app's shutdown path) and flips when the server stops logging.
    #[must_use]
    pub fn new(logs: Arc<LogRing>, stop: watch::Receiver<bool>) -> Self {
        Self {
            logs,
            clients: Arc::new(Semaphore::new(MAX_LOG_STREAMS)),
            poll: LOG_STREAM_POLL,
            heartbeat: LOG_STREAM_HEARTBEAT,
            stop,
        }
    }
}

/// The state the routes carry beside the ring: the app's `Shared` - what the
/// key gate reads ([`gates::check_auth`]), built the way
/// [`super::monitor::MonitorState::new`] builds its own - so the two log
/// routes run the Python's `_authorized` on a keyed server
/// (`serve/handler.py` 453-462 at 543-548).
#[derive(Clone)]
pub struct LogsRoutes {
    shared: Shared,
    state: LogsState,
}

impl LogsRoutes {
    /// The routes over a router handle and a config: `Shared` is what the app
    /// builds from them (`routes/mod.rs`), start-up receiver and all, and the
    /// state is what the routes answer from.
    #[must_use = "the routes answer nothing until `router` mounts them"]
    pub fn new(handle: RouterHandle, cfg: ServerConfig, state: LogsState) -> Self {
        let startup = handle.startup();
        Self {
            shared: Shared {
                handle,
                cfg: Arc::new(cfg),
                startup,
            },
            state,
        }
    }
}

/// The routes of this module, for the app to merge (not mounted yet).
#[must_use = "these routes do nothing unless they are merged into the app"]
pub fn router(routes: LogsRoutes) -> axum::Router {
    axum::Router::new()
        .route("/api/logs", get(logs_get))
        .route("/api/logs/stream", get(stream_get))
        .with_state(routes)
}

/// The `parse_qs(urlsplit(self.path).query)` the two routes run
/// (handler.py 1035 without blanks, api/logs.py 7 with `keep_blank_values`
/// `True`): split on `&`, the first `=` splits name from value, a pair with
/// no `=` is kept only with blanks kept (then with an empty value), a pair
/// with an empty value is dropped without them, and both sides are decoded
/// by [`unquote_plus`].
fn parse_query(query: &str, keep_blank: bool) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        if let Some((name, value)) = pair.split_once('=') {
            if value.is_empty() && !keep_blank {
                continue;
            }
            out.push((unquote_plus(name), unquote_plus(value)));
        } else if keep_blank {
            out.push((unquote_plus(pair), String::new()));
        }
    }
    out
}

/// The first value of `name`, as `query.get(name, [default])[0]` reads it.
fn value_of<'a>(query: &'a [(String, String)], name: &str) -> Option<&'a str> {
    query.iter().find(|(key, _)| key == name).map(|(_, v)| v.as_str())
}

/// A value as `CPython`'s `json.dumps(value, ensure_ascii=False)` writes it
/// (`serve/handler.py` 439 `_json` and `serve/api/logs.py` 30 both dump with
/// the default separators): the value's own key order - `serde_json` preserves
/// it in this build - one space after every `:` and `,`, [`py_string`]'s
/// escaping for strings, and `serde_json`'s own rendering for numbers, bools
/// and null, which is the Python's for the figures the ring carries (`1000.0`
/// for a whole-second stamp, `40` for an id).
fn py_dumps(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::Object(map) => {
            let parts: Vec<String> = map
                .iter()
                .map(|(key, val)| format!("{}: {}", py_string(key), py_dumps(val)))
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
        serde_json::Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(py_dumps).collect();
            format!("[{}]", parts.join(", "))
        }
        serde_json::Value::String(text) => py_string(text),
        serde_json::Value::Number(number) => number.to_string(),
        serde_json::Value::Bool(flag) => flag.to_string(),
        serde_json::Value::Null => "null".to_string(),
    }
}

/// Python's `int(str)` within i64 (saturating past it - the route clamps
/// what it gets anyway): surrounding whitespace, an optional sign, ASCII
/// decimal digits with single `_` separators between them. An empty
/// body, a bare sign, a leading/trailing/doubled underscore and anything
/// non-numeric are the `ValueError` the callers hand back as their default
/// or their 400.
///
/// `rust_differs`: Python's `int()` also accepts any Unicode decimal digit -
/// `int("١٢")` (Arabic-Indic) and `int("１２")` (fullwidth) are both 12 -
/// but std offers no decimal VALUE for a non-ASCII digit: `char::to_digit`
/// is ASCII-only (it computes `c - '0'` and rejects what does not land below
/// the radix), and `char::is_numeric` only flags a char as numeric (`١`,
/// U+0661, is numeric yet maps nowhere). Accepting those digits needs a
/// Unicode decimal-digit table, and no dependency is added for a query
/// parameter, so a non-ASCII digit is a `ValueError`, exactly like any other
/// non-numeric character (pinned by
/// `logs_tm6_py_int_is_ascii_only_rust_differs`).
fn py_int(text: &str) -> Option<i64> {
    let body = text.trim_matches(py_isspace);
    let (negated, digits) = match body.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, body.strip_prefix('+').unwrap_or(body)),
    };
    let mut value: i64 = 0;
    let mut expect_digit = true;
    for c in digits.chars() {
        if c == '_' {
            if expect_digit {
                return None;
            }
            expect_digit = true;
            continue;
        }
        let d = c.to_digit(10)?;
        value = value.saturating_mul(10).saturating_add(i64::from(d));
        expect_digit = false;
    }
    if expect_digit {
        return None;
    }
    Some(if negated { value.saturating_neg() } else { value })
}

/// `GET /api/logs?after=<id>&limit=<n>`: the newest lines after that id,
/// and the newest id - `serve/handler.py` 1033-1046. The key gate runs
/// first, as `do_GET` runs it (handler.py 543-545:
/// `elif path == "/api/logs": if self._authorized(): self._logs()`): on a
/// keyed server a missing or wrong key is the 401 of `_authorized`
/// (453-462), before the query is read at all.
async fn logs_get(State(routes): State<LogsRoutes>, req: Request) -> Response {
    if let Some(deny) = gates::check_auth(&routes.shared, req.headers()) {
        return deny;
    }
    let state = &routes.state;
    let query = parse_query(req.uri().query().unwrap_or(""), false);
    // The `number()` closure of handler.py 1036-1041: `max(0, int(v))`, the
    // default standing for an absent pair and for a `ValueError`.
    let number = |name: &str, default: Option<i64>| -> Option<i64> {
        match value_of(&query, name) {
            Some(text) => match py_int(text) {
                Some(n) => Some(n.max(0)),
                None => default,
            },
            None => default,
        }
    };
    let after = if value_of(&query, "after").is_some() {
        number("after", None)
    } else {
        None
    };
    let limit = if after.is_none() {
        number("limit", Some(LOG_FIRST_LINES)).unwrap_or(LOG_FIRST_LINES)
    } else {
        number("limit", Some(LOG_MAX_LINES)).unwrap_or(LOG_MAX_LINES)
    }
    .min(LOG_MAX_LINES);
    // `limit` is clamped to 0..=LOG_MAX_LINES above, so this cannot fail.
    let (lines, last) = state
        .logs
        .since(after.unwrap_or(0), usize::try_from(limit).unwrap_or(0))
        .await;
    let body = serde_json::json!({"lines": lines.iter().map(crate::telemetry::logs::LogEntry::to_value).collect::<Vec<_>>(),
                                  "last": last});
    json_response(StatusCode::OK, &py_dumps(&body))
}

/// The 400 of `serve/api/logs.py` 14-16, word for word.
fn bad_stream_request() -> Response {
    json_response(
        StatusCode::BAD_REQUEST,
        &msg_body("after must be non-negative; limit must be 1..500"),
    )
}

/// `GET /api/logs/stream`: bounded, `serve/api/logs.py`. A bad `after` or
/// `limit` (with `keep_blank_values` a bare `after=` is a `ValueError` 400)
/// comes first; then one of the eight slots or the 503; then the SSE loop:
/// an initial frame even when nothing moved, a frame per news or `reset`,
/// `: heartbeat` when idle ran past the interval. The slot rides the frame
/// producer task, not the body: the task ends - and gives the slot back -
/// on the stop signal, on a gone body, on a gone ring task, or on the write
/// bound ([`LOG_STREAM_WRITE_TIMEOUT`]).
async fn stream_get(State(routes): State<LogsRoutes>, req: Request) -> Response {
    // The key gate runs first, as `do_GET` runs it (handler.py 546-548:
    // `elif path == "/api/logs/stream": if self._authorized():
    // stream_logs(self, shared.logs)`): on a keyed server a missing or wrong
    // key is the 401 of `_authorized` (453-462), before the query is read and
    // before one of the eight slots is taken.
    if let Some(deny) = gates::check_auth(&routes.shared, req.headers()) {
        return deny;
    }
    let state = &routes.state;
    let query = parse_query(req.uri().query().unwrap_or(""), true);
    let after = match value_of(&query, "after") {
        None => None,
        Some(text) => match py_int(text) {
            Some(n) => Some(n),
            None => return bad_stream_request(),
        },
    };
    let limit = match value_of(&query, "limit") {
        Some(text) => match py_int(text) {
            Some(n) => n,
            None => return bad_stream_request(),
        },
        None => {
            if after.is_none() {
                LOG_FIRST_LINES
            } else {
                LOG_MAX_LINES
            }
        }
    };
    if after.is_some_and(|a| a < 0) || !(1..=LOG_MAX_LINES).contains(&limit) {
        return bad_stream_request();
    }
    let Ok(permit) = state.clients.clone().try_acquire_owned() else {
        return json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &msg_body("Too many log streams (maximum 8)"),
        );
    };
    // The frames are produced by a task, not by the body: the body only
    // reads them, and the producer's write bound is what a stalled client
    // can trip.
    let (frames_tx, frames_rx) = mpsc::channel(1);
    tokio::spawn(log_stream_task(StreamJob {
        logs: state.logs.clone(),
        after,
        // The check above proved `limit` is 1..=LOG_MAX_LINES.
        limit: usize::try_from(limit).unwrap_or(0),
        instance: value_of(&query, "instance").map(str::to_string),
        poll: state.poll,
        heartbeat: state.heartbeat,
        stop: state.stop.clone(),
        frames: frames_tx,
        permit,
    }));
    let stream = LogStream { frames: frames_rx };
    let mut headers = axum::http::HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    // Proxies pass each event at once (`serve/handler.py` 1048-1056 `_sse`).
    headers.insert("x-accel-buffering", HeaderValue::from_static("no"));
    let mut response = Response::new(Body::from_stream(stream));
    *response.headers_mut() = headers;
    response
}

/// The body stream of one log client: the frames the producer task sends,
/// one per pass of its loop (api/logs.py 24-41). The body ends when the
/// producer ends - the stop signal, a gone ring task, the write bound - and
/// a client that goes away drops the body, which drops the receiver and ends
/// the producer (its permit goes back with the task).
struct LogStream {
    frames: mpsc::Receiver<String>,
}

impl Stream for LogStream {
    type Item = Result<Bytes, std::io::Error>;

    /// The only `Pending` this returns comes from polling the receiver,
    /// which registers the waker: the producer's send is what wakes this
    /// body, and the producer's write bound is what ends it when the client
    /// stops reading.
    fn poll_next(self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Option<Self::Item>> {
        let me = self.get_mut();
        match me.frames.poll_recv(cx) {
            Poll::Ready(Some(frame)) => Poll::Ready(Some(Ok(Bytes::from(frame)))),
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    }
}

/// Everything the frame producer of one log client needs. The permit is part
/// of it: the producer ends - and gives the slot back - with it.
struct StreamJob {
    logs: Arc<LogRing>,
    after: Option<i64>,
    limit: usize,
    instance: Option<String>,
    poll: Duration,
    heartbeat: Duration,
    stop: watch::Receiver<bool>,
    frames: mpsc::Sender<String>,
    permit: OwnedSemaphorePermit,
}

/// The frame producer of one log client: the api/logs.py 24-41 loop as a
/// task, so the write bound can end it. The Python puts a 5 s timeout on the
/// connection before its loop (basalt @ 0db0a4faa `serve/api/logs.py`
/// 22-24: `handler.connection.settimeout(5)`), so a write blocked that long
/// raises, the loop ends and the `finally` releases the slot (44-50); a Rust
/// body that hyper stops polling (a stalled write) would otherwise hold its
/// slot until the connection closes. Each frame is `send_timeout`-ed into
/// the 1-slot channel the body reads with that same bound: a client that
/// stops reading fills the channel, the timeout ends the task, and the
/// permit goes back with it. The task also ends on a gone body (the client
/// left), on a gone ring task, and on the `log_stop` signal (api/logs.py
/// 25).
async fn log_stream_task(job: StreamJob) {
    let StreamJob {
        logs,
        mut after,
        limit,
        mut instance,
        poll,
        heartbeat,
        stop,
        frames,
        permit: _permit,
    } = job;
    let mut initial = true;
    let mut heartbeat_at = tokio::time::Instant::now() + heartbeat;
    let mut first = true;
    loop {
        // The body is gone (the client left): give the slot back.
        if frames.is_closed() {
            break;
        }
        // The loop condition of api/logs.py 25 (`while not
        // handler.server.log_stop.is_set()`).
        if *stop.borrow() {
            break;
        }
        // The wait between passes (api/logs.py 39 `wait(.2)`); the first
        // pass runs at once, as the first poll of the body used to.
        if !first {
            tokio::time::sleep(poll).await;
        }
        first = false;
        // The snapshot ask: a FULL command channel is the ring's
        // backpressure, not the end of the stream - the ring task drains
        // it, so wait one poll period and ask again (the Python's loop runs
        // until `log_stop` whatever the load, api/logs.py 25-41). Only a
        // gone ring task ends the stream. The retry loop re-checks what the
        // loop head checks: a retry that slept through a set stop signal or
        // a gone body would hold this stream's slot while the channel stays
        // full, and the loop head is never reached again.
        let data = loop {
            match logs.snapshot_reply(after, limit, instance.as_deref()) {
                // L2: a dropped reply is the ring task dying AFTER taking
                // the read - the end of the conversation, exactly as
                // `Closed` is. The default snapshot (`instance_id ""`,
                // `next` 0) would go out as the initial frame and read as
                // a ring reset the Python never sends.
                SnapshotReply::Queued(answer) => match answer.await {
                    Ok(data) => break data,
                    Err(_) => return,
                },
                SnapshotReply::Full => {
                    if frames.is_closed() || *stop.borrow() {
                        return;
                    }
                    tokio::time::sleep(poll).await;
                }
                SnapshotReply::Closed => return,
            }
        };
        let frame = if initial || !data.lines.is_empty() || data.reset {
            let json = py_dumps(&data.to_value());
            Some(format!("event: logs\ndata: {json}\n\n"))
        } else if tokio::time::Instant::now() >= heartbeat_at {
            Some(": heartbeat\n\n".to_string())
        } else {
            None
        };
        let Some(frame) = frame else {
            // Nothing to send on this pass (api/logs.py 26-39 writes
            // nothing when the ring is silent).
            continue;
        };
        initial = false;
        if frame.starts_with("event: logs") {
            after = Some(data.next);
            instance = Some(data.instance_id);
        }
        heartbeat_at = tokio::time::Instant::now() + heartbeat;
        match frames.send_timeout(frame, LOG_STREAM_WRITE_TIMEOUT).await {
            Ok(()) => {}
            // The body is gone, or the write stalled past the bound: the
            // task ends and the permit goes back with it.
            Err(mpsc::error::SendTimeoutError::Closed(_) | mpsc::error::SendTimeoutError::Timeout(_)) => break,
        }
    }
}
