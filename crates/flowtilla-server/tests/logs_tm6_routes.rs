//! TM6, the two routes: `GET /api/logs` (basalt @ 0db0a4faa
//! `serve/handler.py` 1033-1046) and `GET /api/logs/stream`
//! (`serve/api/logs.py`), driven over axum's tower `oneshot` through a
//! `LogSource` trait, with the stream's intervals injected short.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::{to_bytes, Body, BodyDataStream};
use axum::extract::Request;
use axum::http::header::CONTENT_TYPE;
use axum::http::StatusCode;
use axum::Router;
use flowtilla_router::api::{Config, Hooks, Setup};
use flowtilla_server::routes::logs::{router, LogsRoutes, LogsState};
use flowtilla_server::routes::ServerConfig;
use flowtilla_server::telemetry::logs::{LogRing, CMD_CHANNEL_CAPACITY, LOG_FIRST_LINES, MAX_LOG_STREAMS};
use futures_util::TryStreamExt;
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, watch, Semaphore};
use tower::ServiceExt;

fn gold() -> Value {
    serde_json::from_str(include_str!("data/logs_tm6/golden.json")).expect("the golden parses")
}

async fn replay(g: &Value, which: &str) -> Arc<LogRing> {
    let (ring, task) = LogRing::with_instance(g["instance_id"].as_str().expect("instance id"));
    tokio::spawn(task.run());
    for a in g["adds"][which].as_array().expect("adds") {
        ring.add(
            a["src"].as_str().expect("src"),
            a["text"].as_str().expect("text"),
            a["t"].as_f64().expect("t"),
        );
        // Let the ring task drain the bounded command channel: a synchronous
        // burst would otherwise meet its backpressure and drop lines.
        tokio::task::yield_now().await;
    }
    ring
}

/// The routes state over a test router handle and a keyless config: the key
/// gate reads the config only (`ServerConfig::default()` carries no key, the
/// Python's keyless server), and the handle rides along as `Shared` needs it -
/// built the way `tests/monitor_tm5_routes.rs` builds a `MonitorState`.
fn over(state: LogsState) -> LogsRoutes {
    let setup = Setup::new(Config::default());
    let handle = setup.spawn(BTreeMap::new(), None, Hooks::logging());
    LogsRoutes::new(handle, ServerConfig::default(), state)
}

/// The routes with defaults (200 ms poll, 10 s heartbeat) on `ring`. The
/// stop signal is never flipped here (its sender drops with the helper), so
/// these streams run their course.
fn app_on(ring: Arc<LogRing>) -> Router {
    let (_stop, stop) = watch::channel(false);
    router(over(LogsState::new(ring, stop)))
}

/// The routes with a short poll and heartbeat for the frame tests.
fn app_fast(ring: Arc<LogRing>) -> Router {
    let (_stop, stop) = watch::channel(false);
    router(over(LogsState {
        logs: ring,
        clients: Arc::new(Semaphore::new(MAX_LOG_STREAMS)),
        poll: Duration::from_millis(20),
        heartbeat: Duration::from_millis(100),
        stop,
    }))
}

/// One GET, its whole body as text (the answer must be a fixed one).
async fn drive_json(app: Router, uri: &str) -> (StatusCode, String) {
    let request = Request::builder().uri(uri).body(Body::empty()).expect("a request");
    let response = tokio::time::timeout(Duration::from_secs(10), app.oneshot(request))
        .await
        .expect("an answer within 10 s")
        .expect("the router answers");
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 10 << 20).await.expect("the body reads");
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

/// One GET whose answer is an open stream: its status, headers and frame
/// source.
async fn drive_stream(app: Router, uri: &str) -> (StatusCode, String, BodyDataStream) {
    let request = Request::builder().uri(uri).body(Body::empty()).expect("a request");
    let response = tokio::time::timeout(Duration::from_secs(10), app.oneshot(request))
        .await
        .expect("an answer within 10 s")
        .expect("the router answers");
    let status = response.status();
    let content_type = response
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("<none>")
        .to_string();
    (status, content_type, response.into_body().into_data_stream())
}

/// The next frame of a stream, as text; the test hangs on a stream that
/// stays silent for 5 s.
async fn next_frame(stream: &mut BodyDataStream) -> String {
    let part = tokio::time::timeout(Duration::from_secs(5), stream.try_next())
        .await
        .expect("a frame within 5 s")
        .expect("no stream error")
        .expect("a frame");
    String::from_utf8(part.to_vec()).expect("utf-8 frames")
}

/// The data JSON of one `event: logs` frame.
fn frame_data(frame: &str) -> Value {
    assert!(
        frame.starts_with("event: logs\ndata: ") && frame.ends_with("\n\n"),
        "frame {frame:?} is one event with one data line"
    );
    let json = &frame["event: logs\ndata: ".len()..frame.len() - 2];
    serde_json::from_str(json).expect("the data line is json")
}

/// Every cell of the recorded `/api/logs` query matrix answers exactly what
/// the Python's `since(after or 0, limit)` answered for the parsed pair
/// (handler.py 1035-1046).
#[tokio::test]
async fn logs_tm6_api_logs_matrix_matches_python() {
    let g = gold();
    let ring = replay(&g, "mixed").await;
    for case in g["api_logs"].as_array().expect("api_logs") {
        let query = case["query"].as_str().expect("query");
        let uri = if query.is_empty() {
            "/api/logs".to_string()
        } else {
            format!("/api/logs?{query}")
        };
        let (status, body) = drive_json(app_on(ring.clone()), &uri).await;
        assert_eq!(status, StatusCode::OK, "query {query:?}");
        let parsed: Value = serde_json::from_str(&body).expect("json answer");
        assert_eq!(parsed, case["result"], "query {query:?}");
    }
}

/// The one hand-derived table from handler.py 1036-1044 (the `number()` of
/// `_logs` is a closure inside the request handler and cannot be run
/// alone), pinned against a ring of 2000 lines where every branch shows:
///
/// | query                 | after      | limit     | lines | cite                       |
/// |-----------------------|------------|-----------|-------|----------------------------|
/// | (none)                | None       | min(300,) | 300   | 1040-1042: absent -> None  |
/// | limit=0               | None       | 0         | 0     | 1040: max(0,0)             |
/// | limit=1000            | None       | 500       | 500   | 1042: min(_, LOG_MAX)      |
/// | limit=abc             | None       | 300       | 300   | 1038-1040: ValueError->def |
/// | after=-3              | 0          | 500       | 500   | 1040: max(0,-3)=0          |
/// | after=-3&limit=abc    | 0          | 500       | 500   | 1041-1044                  |
/// | after=abc             | None       | 300       | 300   | 1040: ValueError->default  |
/// | after=abc&limit=1000  | None       | 500       | 500   | 1042                       |
/// | after=5               | 5          | 500       | 500   | 1041: after present        |
/// | after=5&limit=0       | 5          | 0         | 0     | 1040                       |
#[tokio::test]
async fn logs_tm6_api_logs_number_table() {
    let g = gold();
    let ring = replay(&g, "overflow").await;
    let cells: [(&str, usize); 10] = [
        ("", 300),
        ("limit=0", 0),
        ("limit=1000", 500),
        ("limit=abc", 300),
        ("after=-3", 500),
        ("after=-3&limit=abc", 500),
        ("after=abc", 300),
        ("after=abc&limit=1000", 500),
        ("after=5", 500),
        ("after=5&limit=0", 0),
    ];
    for (query, lines) in cells {
        let uri = if query.is_empty() {
            "/api/logs".to_string()
        } else {
            format!("/api/logs?{query}")
        };
        let (status, body) = drive_json(app_on(ring.clone()), &uri).await;
        assert_eq!(status, StatusCode::OK, "query {query:?}");
        let parsed: Value = serde_json::from_str(&body).expect("json answer");
        assert_eq!(
            parsed["lines"].as_array().expect("lines").len(),
            lines,
            "query {query:?}"
        );
        assert_eq!(parsed["last"], json!(2100), "query {query:?}");
    }
}

/// The stream's 400: a negative `after`, a `limit` outside 1..500 and any
/// non-number, blank included (`keep_blank_values=True` keeps `after=`)
/// (api/logs.py 9-16).
#[tokio::test]
async fn logs_tm6_stream_refuses_bad_after_and_limit() {
    let (ring, ring_task) = LogRing::with_instance("00000000000000000000000000000000");
    tokio::spawn(ring_task.run());
    for query in [
        "after=-1",
        "limit=0",
        "limit=501",
        "limit=-2",
        "limit=abc",
        "after=abc",
        "after=",
        "limit=",
    ] {
        let (status, body) = drive_json(app_on(ring.clone()), &format!("/api/logs/stream?{query}")).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "query {query:?}");
        assert_eq!(
            body, "{\"error\": {\"message\": \"after must be non-negative; limit must be 1..500\"}}",
            "query {query:?}"
        );
    }
}

/// Even an empty ring gets the initial frame (api/logs.py 26-31): `event:
/// logs` with the whole snapshot, and SSE headers.
#[tokio::test]
async fn logs_tm6_stream_answers_an_initial_frame_even_empty() {
    let (ring, ring_task) = LogRing::with_instance("11111111111111111111111111111111");
    tokio::spawn(ring_task.run());
    let (status, content_type, mut stream) = drive_stream(app_fast(ring), "/api/logs/stream").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(content_type, "text/event-stream");
    let data = frame_data(&next_frame(&mut stream).await);
    assert_eq!(data["lines"].as_array().expect("lines").len(), 0);
    assert_eq!(data["last"], json!(0));
    assert_eq!(data["next"], json!(0));
    assert_eq!(data["instance_id"], json!("11111111111111111111111111111111"));
    assert_eq!(data["reset"], json!(false));
    assert_eq!(data["dropped"], json!(false));
}

/// The cursor rides the ring: after the initial frame each later frame
/// carries only the lines above it and moves `after` to the frame's `next`
/// (api/logs.py 29-33).
#[tokio::test]
async fn logs_tm6_stream_frames_carry_new_lines_after_the_cursor() {
    let ring = replay(&gold(), "mixed").await;
    let (status, _ct, mut stream) = drive_stream(app_fast(ring.clone()), "/api/logs/stream").await;
    assert_eq!(status, StatusCode::OK);
    let first = frame_data(&next_frame(&mut stream).await);
    assert_eq!(first["lines"].as_array().expect("lines").len(), 40);
    assert_eq!(first["next"], json!(40));
    ring.add("srv", "[server] third", 9999.0);
    let second = frame_data(&next_frame(&mut stream).await);
    let lines = second["lines"].as_array().expect("lines");
    assert_eq!(lines.len(), 1, "only the line above the cursor");
    assert_eq!(lines[0]["id"], json!(41));
    assert_eq!(lines[0]["msg"], json!("third"));
    assert_eq!(second["next"], json!(41));
}

/// A foreign `instance` on the query resets on the first frame: the ring's
/// whole newest page and `reset` true (api/logs.py 30 over logbuf.py 53).
#[tokio::test]
async fn logs_tm6_stream_reports_reset_for_a_foreign_instance() {
    let g = gold();
    let ring = replay(&g, "overflow").await;
    let other = g["other_instance"].as_str().expect("other");
    let (_status, _ct, mut stream) = drive_stream(
        app_fast(ring),
        &format!("/api/logs/stream?after=5&limit=500&instance={other}"),
    )
    .await;
    let first = frame_data(&next_frame(&mut stream).await);
    assert_eq!(first["reset"], json!(true));
    assert_eq!(first["lines"].as_array().expect("lines").len(), 500);
}

/// A silent ring writes `: heartbeat` once the heartbeat interval ran out,
/// as a comment frame with no data (api/logs.py 35-38).
#[tokio::test]
async fn logs_tm6_stream_writes_a_heartbeat_comment_when_idle() {
    let (ring, ring_task) = LogRing::with_instance("22222222222222222222222222222222");
    tokio::spawn(ring_task.run());
    let (_status, _ct, mut stream) = drive_stream(app_fast(ring), "/api/logs/stream").await;
    let initial = frame_data(&next_frame(&mut stream).await);
    assert_eq!(initial["lines"].as_array().expect("lines").len(), 0);
    let frame = next_frame(&mut stream).await;
    assert_eq!(frame, ": heartbeat\n\n");
}

/// Eight streams hold the eight slots (`LogBuffer.clients`, logbuf.py 26;
/// api/logs.py 17-19): the ninth is refused 503, and a closed stream gives
/// its permit back to a newcomer. The permit rides the frame producer task,
/// so a dropped client's slot comes back when the task notices the gone
/// body (within one poll period), not synchronously with the drop.
#[tokio::test]
async fn logs_tm6_eight_streams_hold_the_slots_and_a_ninth_is_refused() {
    let (ring, ring_task) = LogRing::with_instance("33333333333333333333333333333333");
    tokio::spawn(ring_task.run());
    // ONE state: the eight slots are shared by every client of this app.
    let app = app_on(ring.clone());
    let mut held = Vec::new();
    for _ in 0..MAX_LOG_STREAMS {
        let (status, _ct, stream) = drive_stream(app.clone(), "/api/logs/stream").await;
        assert_eq!(status, StatusCode::OK);
        held.push(stream);
    }
    let (status, body) = drive_json(app.clone(), "/api/logs/stream").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body, "{\"error\": {\"message\": \"Too many log streams (maximum 8)\"}}");
    // Let the eight streams settle into their steady state - first frame
    // sent, each producer looping on the silent ring - so the drop below
    // tests a fully connected client, not one still mid-connection.
    tokio::time::sleep(Duration::from_millis(300)).await;
    drop(held.remove(0));
    let started = Instant::now();
    let mut accepted = None;
    while started.elapsed() < Duration::from_secs(2) {
        let (status, _ct, stream) = drive_stream(app.clone(), "/api/logs/stream").await;
        if status == StatusCode::OK {
            accepted = Some(stream);
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let mut stream = accepted.expect("a closed slot serves the next client");
    let _ = frame_data(&next_frame(&mut stream).await);
}

/// A burst larger than the ring's command channel must not end a log stream:
/// the Python's loop runs until `log_stop` whatever the load - `logs.snapshot`
/// under the ring's lock never fails on load (basalt @ 0db0a4faa
/// `serve/api/logs.py` 25-41) - so a FULL command channel is the async ring's
/// backpressure, not the end: the stream re-arms its poll wait and stays open
/// until the ring task drains the channel.
#[tokio::test]
async fn logs_tm6_a_stream_stays_open_while_the_ring_channel_is_full() {
    let (ring, task) = LogRing::with_instance("99999999999999999999999999999999");
    // The ring task has NOT run: the command channel fills and stays full.
    for i in 0..CMD_CHANNEL_CAPACITY + 10 {
        ring.add("srv", &format!("[server] line {i}"), 1.0);
    }
    let (_status, _ct, mut stream) = drive_stream(app_fast(ring.clone()), "/api/logs/stream").await;
    // The stream's first poll meets the FULL channel: it must stay open. A
    // stream that ends on a full channel completes the body right here; an
    // open one stays pending for the whole window.
    let during = tokio::time::timeout(Duration::from_millis(300), stream.try_next()).await;
    assert!(during.is_err(), "the stream ended while the command channel was full");
    // The ring task starts and drains the channel: the armed poll wait wakes
    // and the ring's newest page arrives.
    tokio::spawn(task.run());
    let frame = next_frame(&mut stream).await;
    let data = frame_data(&frame);
    let first = usize::try_from(LOG_FIRST_LINES).expect("300 fits in usize");
    assert_eq!(
        data["lines"].as_array().expect("lines").len(),
        first,
        "the newest page of the ring"
    );
    assert_eq!(data["instance_id"], json!("99999999999999999999999999999999"));
}

/// A client that stops reading must not hold its slot forever: the Python
/// sets a 5 s timeout on the connection before the SSE loop (basalt @
/// 0db0a4faa `serve/api/logs.py` 22-24: `handler.connection.settimeout(5)`),
/// so a write blocked that long raises, the loop ends and the `finally`
/// releases the slot (44-50). The Rust frames come from a task that
/// `send_timeout`s them with the same bound: the stalled body is never
/// polled, its 1-slot channel fills, the task ends on the timeout and its
/// permit goes back with it. Paused time: seven readers keep their streams
/// healthy, the eighth never reads, and within 6 s the ninth stream is
/// accepted while a tenth is still refused (the healthy ones hold their
/// slots).
#[tokio::test(start_paused = true)]
async fn logs_tm6_a_client_that_stops_reading_gives_its_slot_back() {
    let (ring, ring_task) = LogRing::with_instance("11111111111111111111111111111111");
    tokio::spawn(ring_task.run());
    let app = app_fast(ring.clone());
    let mut readers = Vec::new();
    for _ in 0..MAX_LOG_STREAMS - 1 {
        let (_status, _ct, stream) = drive_stream(app.clone(), "/api/logs/stream").await;
        readers.push(tokio::spawn(async move {
            let mut stream = stream;
            while stream
                .try_next()
                .await
                .expect("a healthy stream does not error")
                .is_some()
            {}
        }));
    }
    // The eighth client connects and then STOPS READING: its body is never
    // polled.
    let (_status, _ct, _stalled) = drive_stream(app.clone(), "/api/logs/stream").await;
    let (status, _body) = drive_json(app.clone(), "/api/logs/stream").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "eight clients hold the slots");
    // News for every stream: the healthy ones drain their frames; the
    // stalled one's producer blocks on its send.
    ring.add("srv", "[server] a line for every stream", 1.0);
    // Auto-advance runs the paused clock through the producers' poll waits
    // and the 5 s write bound, in order.
    tokio::time::sleep(Duration::from_secs(6)).await;
    let (status, _ct, _ninth) = drive_stream(app.clone(), "/api/logs/stream").await;
    assert_eq!(status, StatusCode::OK, "the stalled client's slot came back within 6 s");
    let (status, _body) = drive_json(app, "/api/logs/stream").await;
    assert_eq!(
        status,
        StatusCode::SERVICE_UNAVAILABLE,
        "the seven healthy streams still hold their slots"
    );
    for reader in readers {
        reader.abort();
    }
}

/// The routes on a real `TcpListener` (port 0), so a stream runs at its
/// production cadence over a socket instead of through a `oneshot`.
async fn serve_on(app: Router) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let port = listener.local_addr().expect("a bound address").port();
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("the server serves");
    });
    port
}

/// The production poll (200 ms, api/logs.py 39 `wait(.2)`) with a 1 s
/// heartbeat, so three seconds of silence hold two heartbeats.
fn app_real(ring: Arc<LogRing>) -> Router {
    let (_stop, stop) = watch::channel(false);
    router(over(LogsState {
        logs: ring,
        clients: Arc::new(Semaphore::new(MAX_LOG_STREAMS)),
        poll: Duration::from_millis(200),
        heartbeat: Duration::from_secs(1),
        stop,
    }))
}

/// One piece of the answer, handed from the blocking client task to the test:
/// the head, one body chunk, or the end of the body.
enum SseEvent {
    Head(String),
    Chunk(Vec<u8>),
    /// The server ended the body (the final 0-chunk): the stream is over.
    End,
}

/// The blocking half of [`SseClient`]: connect, one GET, read the head, then
/// decode the chunked body a chunk at a time until the server ends it. Every
/// piece goes out on `tx`; a dropped receiver ends the task.
fn run_sse_client(port: u16, path: &str, tx: &mpsc::UnboundedSender<SseEvent>) {
    let stream = std::net::TcpStream::connect(("127.0.0.1", port)).expect("a connection");
    stream.set_nodelay(true).expect("no buffering delay");
    let mut reader = BufReader::new(stream);
    let request = format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n");
    reader.get_mut().write_all(request.as_bytes()).expect("the request");
    let mut head = String::new();
    loop {
        let read = reader.read_line(&mut head).expect("the head reads");
        assert_ne!(read, 0, "the server closed before a head: {head:?}");
        if head.ends_with("\r\n\r\n") {
            break;
        }
    }
    if tx.send(SseEvent::Head(head)).is_err() {
        return;
    }
    loop {
        let mut line = String::new();
        let read = reader.read_line(&mut line).expect("a chunk size");
        if read == 0 {
            let _ = tx.send(SseEvent::End);
            return;
        }
        let size = usize::from_str_radix(line.trim(), 16).expect("a hex chunk size");
        if size == 0 {
            loop {
                let mut trailer = String::new();
                let read = reader.read_line(&mut trailer).expect("a trailer");
                if read == 0 || trailer == "\r\n" {
                    break;
                }
            }
            let _ = tx.send(SseEvent::End);
            return;
        }
        let mut buf = vec![0u8; size];
        reader.read_exact(&mut buf).expect("the chunk bytes");
        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf).expect("the chunk's CRLF");
        assert_eq!(crlf, *b"\r\n", "a chunk ends with CRLF");
        if tx.send(SseEvent::Chunk(buf)).is_err() {
            return;
        }
    }
}

/// One HTTP/1.1 client over a real socket: it sends the request and decodes
/// the chunked body a chunk at a time, the way a browser reads an SSE answer.
/// The socket reads block, so the whole client runs on the blocking pool and
/// each piece arrives as a value the test awaits under its own deadline.
/// (tokio's dev-dependency has no `io-util`, so its async io traits are not
/// usable.)
struct SseClient {
    events: mpsc::UnboundedReceiver<SseEvent>,
}

impl SseClient {
    /// Connect, send one GET, and check the answer is a 200 with a chunked
    /// body (the head arrives before the first frame).
    async fn get(port: u16, path: &str) -> Self {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let owned = path.to_string();
        tokio::task::spawn_blocking(move || run_sse_client(port, &owned, &tx));
        let head = tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .expect("the head arrives inside the deadline")
            .expect("the client task stayed alive");
        match head {
            SseEvent::Head(head) => {
                let lower = head.to_ascii_lowercase();
                assert!(lower.starts_with("http/1.1 200 "), "the status: {head:?}");
                assert!(
                    lower
                        .lines()
                        .any(|l| l.starts_with("transfer-encoding:") && l.contains("chunked")),
                    "the body is chunked: {head:?}"
                );
            }
            SseEvent::Chunk(_) => panic!("a body chunk came before the head"),
            SseEvent::End => panic!("the server ended the body before any head"),
        }
        Self { events: rx }
    }

    /// The next body chunk, or `None` once the server ended the stream.
    async fn next_chunk(&mut self) -> Option<Vec<u8>> {
        loop {
            match self.events.recv().await {
                Some(SseEvent::Chunk(bytes)) => return Some(bytes),
                Some(SseEvent::End) | None => return None,
                Some(SseEvent::Head(_)) => {}
            }
        }
    }
}

/// The status line of one GET over a fresh connection, read and dropped:
/// the slot test needs to watch a 503 turn into a 200 without asserting.
async fn get_status(port: u16, path: &str) -> u16 {
    let owned = path.to_string();
    tokio::task::spawn_blocking(move || {
        let stream = std::net::TcpStream::connect(("127.0.0.1", port)).expect("a connection");
        let mut reader = BufReader::new(stream);
        let request = format!("GET {owned} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n");
        reader.get_mut().write_all(request.as_bytes()).expect("the request");
        let mut status = String::new();
        reader.read_line(&mut status).expect("the status line");
        status
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .unwrap_or(0)
    })
    .await
    .expect("the probe task")
}

/// The first frame of a real connection. The stream asks the ring for a
/// snapshot and must poll the answer in the same `poll_next`: a `Pending`
/// with no waker registered never wakes, and the client waits forever for a
/// frame the Python writes on its first pass (api/logs.py 27-31).
#[tokio::test]
async fn logs_tm6_stream_sends_its_first_frame_over_a_real_connection() {
    let (ring, ring_task) = LogRing::with_instance("44444444444444444444444444444444");
    tokio::spawn(ring_task.run());
    let port = serve_on(app_real(ring)).await;
    let mut client = SseClient::get(port, "/api/logs/stream").await;
    let started = Instant::now();
    // 5 s only turns a hang into a failure; the claim below is 1 s.
    let chunk = tokio::time::timeout(Duration::from_secs(5), client.next_chunk())
        .await
        .expect("the first frame arrives inside the deadline")
        .expect("the first frame arrives; the stream did not end");
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_secs(1),
        "the first frame took {elapsed:?}; the production poll is 200 ms"
    );
    let frame = String::from_utf8(chunk).expect("utf-8 frames");
    let data = frame_data(&frame);
    assert_eq!(data["instance_id"], json!("44444444444444444444444444444444"));
    assert_eq!(data["lines"].as_array().expect("lines").len(), 0);
}

/// The waker property of the stream, with nothing able to re-poll it: the
/// frame reader is its own task, and `select` only ever polls the join
/// handle - never the stream - so the only wake the reader can get is the
/// one the stream's own `Poll::Pending` registered. A `Pending` that stored
/// the ring's answer without polling it (no waker) parks the reader for
/// good: the 5 s watchdog then fails the test, and the deadline can only
/// ever make this fail, never carry the frame.
#[tokio::test]
async fn logs_tm6_stream_parks_only_on_a_registered_waker() {
    let (ring, ring_task) = LogRing::with_instance("66666666666666666666666666666666");
    tokio::spawn(ring_task.run());
    let (_status, _ct, mut stream) = drive_stream(app_fast(ring), "/api/logs/stream").await;
    let joined = tokio::select! {
        joined = tokio::spawn(async move { stream.try_next().await }) => {
            joined.expect("the frame reader task did not panic")
        }
        () = tokio::time::sleep(Duration::from_secs(5)) => {
            panic!("no frame within 5 s: the stream parked without a registered waker")
        }
    };
    let frame = joined.expect("no stream error").expect("a frame");
    let data = frame_data(std::str::from_utf8(&frame).expect("utf-8 frames"));
    assert_eq!(data["lines"].as_array().expect("lines").len(), 0);
}

/// A silent ring keeps a real connection open at the production cadence:
/// after 3 s of silence the stream is still alive and has carried a
/// heartbeat, and a line added afterwards still arrives as a frame. Ending
/// the stream on an idle poll (api/logs.py 26-39 loops until `log_stop`)
/// would close it after the first frame.
#[tokio::test]
async fn logs_tm6_stream_stays_open_and_heartbeats_while_the_ring_is_silent() {
    let (ring, ring_task) = LogRing::with_instance("55555555555555555555555555555555");
    tokio::spawn(ring_task.run());
    let port = serve_on(app_real(ring.clone())).await;
    let mut client = SseClient::get(port, "/api/logs/stream").await;
    let initial = String::from_utf8(
        tokio::time::timeout(Duration::from_secs(5), client.next_chunk())
            .await
            .expect("the initial frame arrives inside the deadline")
            .expect("the initial frame"),
    )
    .expect("utf-8");
    assert!(
        initial.starts_with("event: logs\ndata: "),
        "the first chunk is the frame"
    );

    let started = Instant::now();
    let mut heartbeats = 0;
    while started.elapsed() < Duration::from_secs(3) {
        let chunk = tokio::time::timeout(Duration::from_secs(5), client.next_chunk())
            .await
            .expect("a chunk inside the deadline")
            .expect("the stream is still open after 3 s of silence");
        if String::from_utf8(chunk).expect("utf-8 frames") == ": heartbeat\n\n" {
            heartbeats += 1;
        }
    }
    assert!(heartbeats >= 1, "no heartbeat in 3 s of silence at a 1 s interval");

    ring.add("srv", "[server] after the silence", 4242.0);
    let frame = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let chunk = client.next_chunk().await.expect("the stream stays open");
            let text = String::from_utf8(chunk).expect("utf-8 frames");
            if text.starts_with("event: logs\ndata: ") {
                return text;
            }
        }
    })
    .await
    .expect("the line added after the silence arrives as a frame within 5 s");
    let data = frame_data(&frame);
    let lines = data["lines"].as_array().expect("lines");
    assert_eq!(lines.len(), 1, "only the line added after the silence");
    assert_eq!(lines[0]["msg"], json!("after the silence"));
}

/// A client that goes away gives its slot back: eight real connections hold
/// the eight slots (a ninth is refused 503), one client drops its connection,
/// and a ninth connects within 2 s - the permit rides the body and the body
/// rides the connection (api/logs.py 17-19 acquires, 44-50 releases in the
/// `finally`). The 1 s heartbeat of `app_real` is what lets the dropped
/// client's blocking reader notice and close its socket inside the budget.
#[tokio::test]
async fn logs_tm6_a_gone_client_gives_its_slot_back() {
    let (ring, ring_task) = LogRing::with_instance("77777777777777777777777777777777");
    tokio::spawn(ring_task.run());
    let port = serve_on(app_real(ring)).await;
    let mut held = Vec::new();
    for _ in 0..MAX_LOG_STREAMS {
        held.push(SseClient::get(port, "/api/logs/stream").await);
    }
    assert_eq!(
        get_status(port, "/api/logs/stream").await,
        503,
        "all eight slots are held"
    );
    held.remove(0);
    let started = Instant::now();
    let mut status = 503;
    while started.elapsed() < Duration::from_secs(2) {
        status = get_status(port, "/api/logs/stream").await;
        if status == 200 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert_eq!(status, 200, "the ninth connected within 2 s of the client going away");
}

/// The stream ends when the server's shutdown signal flips, as Python's loop
/// ends on `log_stop` (api/logs.py 25 `while not ...log_stop.is_set()`): the
/// body completes and the client sees the end of the stream. Served on a real
/// socket at the production poll, so the end arrives on the stream's own wake
/// (one 200 ms pass), not on a test timer.
#[tokio::test]
async fn logs_tm6_stream_ends_when_the_stop_signal_flips() {
    let (ring, ring_task) = LogRing::with_instance("88888888888888888888888888888888");
    tokio::spawn(ring_task.run());
    let (stop_tx, stop) = watch::channel(false);
    let app = router(over(LogsState {
        logs: ring,
        clients: Arc::new(Semaphore::new(MAX_LOG_STREAMS)),
        poll: Duration::from_millis(200),
        heartbeat: Duration::from_secs(1),
        stop,
    }));
    let port = serve_on(app).await;
    let mut client = SseClient::get(port, "/api/logs/stream").await;
    let initial = tokio::time::timeout(Duration::from_secs(5), client.next_chunk())
        .await
        .expect("the initial frame arrives inside the deadline")
        .expect("the initial frame");
    assert!(
        String::from_utf8(initial)
            .expect("utf-8")
            .starts_with("event: logs\ndata: "),
        "the first chunk is the frame"
    );
    stop_tx.send(true).expect("the signal sends");
    let ended = tokio::time::timeout(Duration::from_secs(5), client.next_chunk())
        .await
        .expect("the stream ends inside the deadline");
    assert!(ended.is_none(), "the flipped stop signal ends the stream");
}

/// The `/api/logs` answer and the SSE frame's data are the Python's
/// `json.dumps(..., ensure_ascii=False)` bytes exactly - the default
/// separators (", ", ": "), the Python's key order, `1000.0` for a
/// whole-second stamp - not `serde_json`'s compact, key-sorted output. The
/// golden pins every `/api/logs` answer's bytes and one SSE frame's (gen.py).
#[tokio::test]
async fn logs_tm6_api_logs_and_sse_frame_bytes_match_python() {
    let g = gold();
    let ring = replay(&g, "mixed").await;
    for case in g["api_logs"].as_array().expect("api_logs") {
        let query = case["query"].as_str().expect("query");
        let uri = if query.is_empty() {
            "/api/logs".to_string()
        } else {
            format!("/api/logs?{query}")
        };
        let (status, body) = drive_json(app_on(ring.clone()), &uri).await;
        assert_eq!(status, StatusCode::OK, "query {query:?}");
        assert_eq!(body, case["bytes"].as_str().expect("bytes"), "query {query:?}");
    }
    // One SSE frame: the mixed ring's whole-page first frame (limit=500).
    let (_status, _ct, mut stream) = drive_stream(app_on(ring.clone()), "/api/logs/stream?limit=500").await;
    let frame = next_frame(&mut stream).await;
    let data = frame
        .strip_prefix("event: logs\ndata: ")
        .and_then(|s| s.strip_suffix("\n\n"))
        .expect("the frame is one event with one data line");
    let expected = g["cases"]["mixed_snap_none_l500"]["bytes"].as_str().expect("bytes");
    assert_eq!(data, expected, "the SSE frame's data bytes");
}

/// LOW L1: while the ring's command channel stays FULL the producer retries
/// in its own inner loop, never reaching the loop-head checks - so the
/// retry itself must end the task when the stop signal is set or the body
/// is gone, or a stopped server / gone client keeps its slot behind a full
/// channel forever. Eight streams on a ring task that never runs (the
/// channel stays full): one client goes away, and within 2 s a ninth
/// stream is accepted; the newcomer's own stream stays open on the full
/// channel, as `logs_tm6_a_stream_stays_open_while_the_ring_channel_is_full`
/// pins it.
#[tokio::test]
async fn logs_tm6_a_stream_stuck_on_a_full_channel_gives_its_slot_back_when_the_client_leaves() {
    let (ring, _task) = LogRing::with_instance("eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee");
    // The ring task has NOT run: the command channel fills and stays full.
    for i in 0..CMD_CHANNEL_CAPACITY + 10 {
        ring.add("srv", &format!("[server] line {i}"), 1.0);
    }
    let app = app_fast(ring.clone());
    let mut held = Vec::new();
    for _ in 0..MAX_LOG_STREAMS {
        let (status, _ct, stream) = drive_stream(app.clone(), "/api/logs/stream").await;
        assert_eq!(status, StatusCode::OK);
        held.push(stream);
    }
    let (status, _body) = drive_json(app.clone(), "/api/logs/stream").await;
    assert_eq!(
        status,
        StatusCode::SERVICE_UNAVAILABLE,
        "eight slots are held by producers stuck on the full channel"
    );
    // Settle first: every producer must already be INSIDE the full-channel
    // retry loop (past its loop-head checks) before the client goes away -
    // that is the state L1 is about.
    tokio::time::sleep(Duration::from_millis(300)).await;
    drop(held.remove(0));
    let started = Instant::now();
    let mut accepted = None;
    while started.elapsed() < Duration::from_secs(2) {
        let (status, _ct, stream) = drive_stream(app.clone(), "/api/logs/stream").await;
        if status == StatusCode::OK {
            accepted = Some(stream);
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let mut stream = accepted.expect("the gone client's slot came back despite the full channel");
    let during = tokio::time::timeout(Duration::from_millis(300), stream.try_next()).await;
    assert!(
        during.is_err(),
        "the newcomer's stream ended while the channel was full"
    );
}

/// LOW L2: a snapshot read already QUEUED in the command channel, whose
/// ring task dies before answering, must end the stream - a dropped reply
/// is the end of the conversation exactly as `SnapshotReply::Closed` is.
/// The old `unwrap_or_default()` answered the initial frame with the
/// default snapshot (`instance_id ""`, `next` 0), which the client reads
/// as a ring reset the Python never sends. Construction (single-threaded):
/// the ring future is parked in `recv` and driven by THIS task alone (a
/// boxed future, never spawned), so between its one park-poll and its
/// death no scheduler can poll it; the order is then CHECKED, not
/// assumed - the test waits until [`LogRing::queued_commands`] shows the
/// producer's request in the command channel before the ring dies, so
/// `snapshot_reply` cannot have answered `Closed` and the run really
/// covers a reply dropped with the command queued. A SPAWNED ring task
/// cannot be ordered this way on a current-thread runtime: tokio 1.54's
/// `yield_now` defers this task's wake until the runtime has run out of
/// ready tasks, and the producer's send wakes the parked ring task, which
/// therefore takes and answers the command before this task is polled
/// again - `queued_commands` is then never seen at 1. Dropping the parked
/// ring future drops the channel's receiver, which closes it and drains
/// it: the queued command and the `oneshot` sender inside it die
/// unanswered.
#[tokio::test]
async fn logs_tm6_a_ring_task_dying_with_a_queued_snapshot_ends_the_stream() {
    let (ring, task) = LogRing::with_instance("cccccccccccccccccccccccccccccccc");
    // Park the ring in `recv` without spawning it: with the noop waker the
    // producer's send wakes nothing, and only this task can poll the ring
    // future - which it never does between the park and the drop below.
    let mut ring_task = Box::pin(task.run());
    let mut noop_cx = std::task::Context::from_waker(std::task::Waker::noop());
    assert!(
        std::future::Future::poll(ring_task.as_mut(), &mut noop_cx).is_pending(),
        "the ring task parks in `recv` on its first poll"
    );
    let (_status, _ct, mut stream) = drive_stream(app_fast(ring.clone()), "/api/logs/stream").await;
    // The producer is the only other runnable task, so each yield runs the
    // producer (never the ring future, which no scheduler owns): its
    // request lands in the command channel and it parks awaiting the
    // answer; the loop stops the moment the request is QUEUED, before the
    // ring dies.
    for _ in 0..1000 {
        if ring.queued_commands() >= 1 {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert!(
        ring.queued_commands() >= 1,
        "the stream's snapshot request is queued before the ring task dies"
    );
    // The ring dies here: dropping the parked future drops the receiver,
    // tokio closes and drains the channel, and the queued command with its
    // reply sender inside it dies unanswered.
    drop(ring_task);
    let ended = tokio::time::timeout(Duration::from_secs(5), stream.try_next())
        .await
        .expect("the stream ends inside the deadline");
    match ended {
        Ok(None) => {}
        Ok(Some(bytes)) => panic!(
            "the stream sent a frame instead of ending: {}",
            String::from_utf8_lossy(&bytes)
        ),
        Err(error) => panic!("the stream errored instead of ending: {error}"),
    }
}

/// The `rust_differs` of `py_int` pinned: Python's `int()` reads Unicode
/// decimal digits - `int("١٢")` and `int("１２")` are both 12 - while
/// `py_int` takes only ASCII digits (std gives no decimal value for a
/// non-ASCII digit, and no dependency is added for a query parameter). So
/// `after=١٢` is the `ValueError` that stands for ABSENT (the answer is
/// byte-identical to no `after` at all), and the stream's `limit=１２` is
/// the 400 that Python, reading 12, would never answer.
#[tokio::test]
async fn logs_tm6_py_int_is_ascii_only_rust_differs() {
    let ring = replay(&gold(), "overflow").await;
    let (status, body) = drive_json(app_on(ring.clone()), "/api/logs?after=١٢").await;
    assert_eq!(status, StatusCode::OK);
    let (status0, body0) = drive_json(app_on(ring.clone()), "/api/logs").await;
    assert_eq!(status0, StatusCode::OK);
    assert_eq!(body, body0, "a Unicode-digit `after` is the ValueError default");
    let (status, _body) = drive_json(app_on(ring), "/api/logs/stream?limit=１２").await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "Python's int(\"１２\") = 12 would stream 12 lines"
    );
}
