//! The pre-PR review fix round's HTTP tests (`pr-review/c-server-api.md`).
//!
//! Only finding C5 (the control bodies' read deadline) has a test here. The
//! round's other two findings are stopped by the rules of the round, not
//! skipped: C3's single-model fallback and C4's start-up `/health` 503 are
//! pinned by existing tests that expect the old values -
//! `the_model_404s_are_the_python_full_shape` (`chat.rs`) pins the unknown
//! model's 404 on a one-model server, and
//! `a_route_that_needs_a_model_answers_503_with_retry_after` (`startup.rs`)
//! pins `/health`'s 200 while the start-up registry has registered nothing -
//! and an expected value is never changed in a fix round.
//!
//! Requests run in-process through axum's tower `oneshot` (reqwest is banned
//! here); the one stalled-body test drives a real socket, as the chat route's
//! full-clock stall test does, because the bound it proves is the wall-clock
//! one.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::time::Duration;

use flowtilla_server::testing::{fake_backend, TestServer};

/// Python: `serve/handler.py` 96 `HTTP_BODY_S` and 158 `timeout =
/// HTTP_BODY_S` (`StreamRequestHandler.setup` puts the deadline on the
/// connection, so every body read carries it), `_read` (225-231): a read that
/// stops arriving is `BadBody(408, "the request body stopped arriving")` with
/// `close_connection = True`, and the `except BadBody` arm (857-862) answers
/// it 408 + `invalid_request_error`. The drained control routes (`/load`,
/// `/unload`, 631) read under `_control_body` (929), which drops the
/// connection to 2 s (944) and answers the same 408 through its own arm
/// (950-952).
///
/// The reviewer's scenario: `POST /load` with `Content-Length: 100` over a
/// real socket and then no body bytes. Before the fix the handler parks on
/// the plain `to_bytes` for the life of the connection and the probe times
/// out with no answer; after it the bounded read answers 408 at the 2 s
/// `_control_body` bound and the connection closes. The bound is the real
/// one - 2 s is short enough to stand for in the everyday run, so no test
/// seam arms a shorter one (the chat route's in-crate reader tests prove the
/// same reader at a 50 ms idle).
#[tokio::test(flavor = "multi_thread")]
async fn a_stalled_control_body_answers_408_within_its_bound() {
    let server = TestServer::start(&["A"], vec![fake_backend("A")])
        .await
        .expect("server");
    let port: u16 = server
        .url()
        .rsplit(':')
        .next()
        .and_then(|p| p.parse().ok())
        .expect("the test server's port");
    // A blocking socket on a blocking thread: tokio's `io-util` feature is not
    // in this crate's graph, and the server's tasks keep running on the
    // runtime's other workers while this one waits.
    let got = tokio::task::spawn_blocking(move || {
        use std::io::{Read, Write};
        let mut socket = std::net::TcpStream::connect(("127.0.0.1", port)).expect("the server takes the connection");
        socket
            .write_all(
                b"POST /load HTTP/1.1\r\n\
                   Host: 127.0.0.1\r\n\
                   Content-Type: application/json\r\n\
                   Content-Length: 100\r\n\
                   \r\n",
            )
            .expect("the headers are sent");
        // ... and then no body bytes: the handler parks on the body read.
        socket
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("the read bound stands");
        let mut got: Vec<u8> = Vec::new();
        let mut buf = [0_u8; 4096];
        loop {
            match socket.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    got.extend_from_slice(&buf[..n]);
                    if String::from_utf8_lossy(&got).contains('}') {
                        break;
                    }
                }
            }
        }
        got
    })
    .await
    .expect("the probe thread joins");
    assert!(
        !got.is_empty(),
        "the stalled control body parked the handler: no answer within 5 s"
    );
    let text = String::from_utf8_lossy(&got).to_lowercase();
    assert!(
        text.starts_with("http/1.1 408"),
        "the stalled control read is a 408: {text}"
    );
    assert!(
        text.contains("the request body stopped arriving"),
        "the BadBody's own words: {text}"
    );
}
