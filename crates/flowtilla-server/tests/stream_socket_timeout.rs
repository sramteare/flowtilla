//! The two UI streams arm Python's 5 s socket timeout on their own socket
//! (`serve/util/ui_state.py::stream_state`, `serve/api/logs.py` set
//! `handler.connection.settimeout(5)` before their loops); generation
//! streams (`/v1/...`) have no global socket timeout and must stay without
//! one. These tests use the log stream: a UI frame is rebuilt only every
//! second and is small, so it cannot fill the buffers fast enough, while a
//! log snapshot carries up to 500 lines, so pushing lines into the
//! `LogRing` fills the server's send buffer and the client's small receive
//! buffer at once.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::extract::{ConnectInfo, Request, State};
use axum::middleware::from_fn_with_state;
use flowtilla_engine::backend::{LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::fake::FakeBackend;
use flowtilla_router::api::{Config, Hooks, ReplicaBackend, ReplicaId, Setup};
use flowtilla_server::conn::ConnInfo;
use flowtilla_server::routes::logs::{LogsState, LOG_STREAM_SOCKET_TIMEOUT};
use flowtilla_server::routes::ui_state::UI_STATE_SOCKET_TIMEOUT;
use flowtilla_server::routes::{app as routes_app, ServerConfig};
use flowtilla_server::telemetry::logs::LogRing;
use flowtilla_server::testing::{machine_snapshot, TestServer};
use socket2::{Domain, SockAddr, Socket, Type};
use std::io::{Read, Write};
use tokio::sync::{mpsc, watch};

/// A `TestServer` whose `/api/logs/stream` reads `ring`, with the ring's
/// task running. The caller keeps `ring` to push lines into it and keeps
/// the stop sender alive for the test's whole life: dropping it would
/// close the stop channel, and `logs.rs` only reads the stop value via
/// `borrow()` (it never checks whether the channel is closed), so a
/// dropped sender would silently leave streams running instead of
/// signalling shutdown.
async fn log_server() -> (TestServer, Arc<LogRing>, watch::Sender<bool>) {
    let (ring, task) = LogRing::new();
    let (stop_tx, stop_rx) = watch::channel(false);
    let server = TestServer::start_with(&["st"], Vec::new(), |cfg| {
        tokio::spawn(task.run());
        cfg.live.logs = Some(LogsState::new(Arc::clone(&ring), stop_rx));
    })
    .await
    .expect("server");
    (server, ring, stop_tx)
}

/// Push `count` long lines, yielding so the ring task drains its bounded
/// command channel between batches.
async fn push_lines(ring: &Arc<LogRing>, count: usize) {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64());
    for index in 0..count {
        ring.add("srv", &format!("stall-line {index} {}", "x".repeat(1900)), now);
        if index % 100 == 99 {
            tokio::task::yield_now().await;
        }
    }
}

/// Push lines until `until` passes: the background feeder of a stalled
/// client, so frames keep flowing while the client stops reading.
async fn feed_until(ring: Arc<LogRing>, until: Instant) {
    while Instant::now() < until {
        push_lines(&ring, 600).await;
    }
}

/// Open a raw TCP connection with a small receive buffer set BEFORE
/// connect, send `request`, and read the response head. Returns the socket
/// (still open, unread past the head) and the status code. Blocking I/O
/// with read/write timeouts, as the other raw-socket tests do.
fn open_raw(port: u16, request: &str) -> (Socket, u16) {
    let (socket, status, _head) = open_raw_with_head(port, request);
    (socket, status)
}

fn open_raw_with_head(port: u16, request: &str) -> (Socket, u16, String) {
    let mut socket = Socket::new(Domain::IPV4, Type::STREAM, None).expect("socket");
    socket.set_recv_buffer_size(1024).expect("recv buffer");
    socket
        .set_read_timeout(Some(Duration::from_secs(10)))
        .expect("read timeout");
    socket
        .set_write_timeout(Some(Duration::from_secs(10)))
        .expect("write timeout");
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    socket.connect(&SockAddr::from(addr)).expect("connect");
    socket.write_all(request.as_bytes()).expect("write");
    let mut head: Vec<u8> = Vec::new();
    let mut chunk = [0_u8; 1024];
    loop {
        let n = socket.read(&mut chunk).expect("read head");
        assert!(n != 0, "connection closed before the response head");
        head.extend_from_slice(&chunk[..n]);
        if head.windows(4).any(|w| w == b"\r\n\r\n") {
            break;
        }
    }
    let head_text = String::from_utf8_lossy(&head).into_owned();
    let first_line = head_text.lines().next().unwrap_or("");
    let status: u16 = first_line
        .split_whitespace()
        .nth(1)
        .expect("status line")
        .parse()
        .expect("status code");
    (socket, status, head_text)
}

fn get_request(port: u16, path: &str) -> String {
    format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n")
}

/// Wait (bounded) until the server has closed `socket`. The client stopped
/// reading after the head, so its 1024-byte receive buffer holds at most a
/// couple of KiB: a connection closed while it stalled hits EOF/reset
/// within that much draining. A connection still open keeps streaming
/// from the server's queued frames past any small budget, so draining
/// past the budget proves it was not closed (a full drain would unblock
/// hyper's write and let it close the body itself, masking the plant).
fn wait_closed(socket: &mut Socket, bound: Duration) {
    socket
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("read timeout");
    let deadline = Instant::now() + bound;
    let mut drained = 0_usize;
    let mut chunk = [0_u8; 4096];
    loop {
        assert!(
            Instant::now() < deadline,
            "the server did not close the stalled connection within the bound"
        );
        match socket.read(&mut chunk) {
            Ok(0) => return,
            Ok(n) => {
                drained += n;
                assert!(
                    drained <= 16_384,
                    "the stalled connection is still streaming ({drained} bytes drained, not closed)"
                );
            }
            Err(err)
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
                ) =>
            {
                panic!("the stalled connection is still open (no close within 5 s)")
            }
            Err(_) => return,
        }
    }
}

/// (a) A client that stops reading a log stream is disconnected: with the
/// buffers filled by pushed lines, `TCP_USER_TIMEOUT` aborts the socket
/// once sent data has stayed unacknowledged past the 5 s bound. The feed
/// already runs past that bound; `wait_closed`'s own bound covers the rest.
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread")]
async fn stalled_log_client_is_disconnected() {
    let (server, ring, _stop_tx) = log_server().await;
    let port = port_of(&server);
    let (mut stream, status) = open_raw(port, &get_request(port, "/api/logs/stream"));
    assert_eq!(200, status);
    feed_until(ring, Instant::now() + Duration::from_secs(20)).await;
    wait_closed(&mut stream, Duration::from_secs(60));
    drop(stream);
    let (_new, status) = open_raw(port, &get_request(port, "/api/logs/stream"));
    assert_eq!(
        200, status,
        "a new log stream gets 200 after the stalled socket is closed"
    );
}

fn port_of(server: &TestServer) -> u16 {
    server.url().rsplit(':').next().unwrap().parse().unwrap()
}

/// (b) The `/api/logs/stream` response carries `Connection: close`
/// (`serve/api/logs.py::stream_logs` sets `handler.close_connection =
/// True`), so no keep-alive connection outlives the stream with the
/// socket timeout still armed. Slot freeing after a stalled client is
/// covered by (a): a new stream gets 200 once the stalled socket is
/// closed (the old cap/503 form could not fail on the socket timeout and
/// its 503 check could flake).
#[tokio::test(flavor = "multi_thread")]
async fn log_stream_answers_connection_close() {
    let (server, _ring, _stop_tx) = log_server().await;
    let port = port_of(&server);
    // No `Connection: close` on the request: hyper would echo a close for
    // one, masking whether the route itself sets the header.
    let request = format!("GET /api/logs/stream HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n");
    let (_stream, status, head) = open_raw_with_head(port, &request);
    assert_eq!(200, status);
    assert!(
        head.to_lowercase()
            .lines()
            .any(|line| line.trim() == "connection: close"),
        "the log stream response carries connection: close (head: {head})"
    );
}

/// (c) A `/v1` SSE generation stream is NOT given the option, while UI
/// streams on the same server are: captured `ConnectInfo`s read back
/// `TCP_USER_TIMEOUT` 5000 ms for the log stream and for
/// `/api/state/stream` (no API key: the setup uses
/// `ServerConfig::default()`, whose key is empty) and none for the chat
/// stream.
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread")]
async fn generation_stream_is_not_given_the_socket_timeout() {
    let (ring, task) = LogRing::new();
    tokio::spawn(task.run());
    let (_stop_tx, stop_rx) = watch::channel(false);
    let engine = Arc::new(FakeBackend::builder("st").build());
    let mut setup = Setup::new(Config::default());
    let (model, replica, generation) = setup.resident("st", 0, 10_000);
    let mut map: BTreeMap<ReplicaId, Arc<dyn ReplicaBackend>> = BTreeMap::new();
    map.insert(replica, Arc::clone(&engine) as Arc<dyn ReplicaBackend>);
    let handle = setup.spawn(map, None, Hooks::logging());
    handle.hw(machine_snapshot(2)).expect("hw");
    let spec = LaunchSpec::new("st".to_owned(), "/packs/st.basalt".to_owned());
    let report: SpawnReport = Box::new(|_spawned: Spawned| {});
    Arc::clone(&engine)
        .start_op(spec, flowtilla_engine::backend::Generation(generation.0), report)
        .await
        .expect("raise");
    let mut cfg = ServerConfig {
        models: vec![(model, "st".to_owned())],
        ..ServerConfig::default()
    };
    cfg.live.logs = Some(LogsState::new(ring, stop_rx));
    let (tx, mut rx) = mpsc::unbounded_channel::<ConnInfo>();
    let app = routes_app(handle, cfg).layer(from_fn_with_state(
        tx,
        |tx: State<mpsc::UnboundedSender<ConnInfo>>, req: Request, next: axum::middleware::Next| async move {
            if let Some(info) = req.extensions().get::<ConnectInfo<ConnInfo>>() {
                let _ = tx.0.send(info.0.clone());
            }
            next.run(req).await
        },
    ));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let port = listener.local_addr().expect("addr").port();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app.into_make_service_with_connect_info::<ConnInfo>()).await;
    });
    let (_stream, status) = open_raw(port, &get_request(port, "/api/logs/stream"));
    assert_eq!(200, status);
    let (_stream, status) = open_raw(port, &get_request(port, "/api/state/stream"));
    assert_eq!(200, status);
    let body =
        serde_json::json!({"model": "st", "messages": [{"role": "user", "content": "hi"}], "stream": true}).to_string();
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let (_stream, status) = open_raw(port, &request);
    assert_eq!(200, status);
    let mut captured = Vec::new();
    for _ in 0..3 {
        let info = tokio::time::timeout(Duration::from_secs(10), rx.recv())
            .await
            .expect("captured connect info")
            .expect("a capture");
        captured.push(info);
    }
    assert_eq!(
        Some(LOG_STREAM_SOCKET_TIMEOUT),
        captured[0].tcp_user_timeout(),
        "the UI stream is armed"
    );
    assert_eq!(
        Some(UI_STATE_SOCKET_TIMEOUT),
        captured[1].tcp_user_timeout(),
        "the /api/state/stream is armed"
    );
    assert_eq!(
        None,
        captured[2].tcp_user_timeout(),
        "the /v1 generation stream is not armed"
    );
    assert_eq!(Duration::from_secs(5), LOG_STREAM_SOCKET_TIMEOUT);
    assert_eq!(Duration::from_secs(5), UI_STATE_SOCKET_TIMEOUT);
}
