//! The pre-PR review fix round's LC3 tests: the server's security and bodies
//! (`serve/handler.py`'s `_body`, `_control_body` and `do_POST`'s gate order,
//! `serve/security.py`'s key file).
//!
//! Four findings have a test here - LC3-1 (the announced `Content-Length` is
//! never pre-checked on the JSON control routes), LC3-2 (an unmounted POST
//! skips the key and page gates), LC3-3 (a body the server cannot read answers
//! the caller's 413 cap) and LC3-4 (`_control_body`'s length is parsed as an
//! `i64`). The fifth, S1 (the key file is read whole), is not: `security` is a
//! private module of `flowtilla-server` (`src/lib.rs`), so an integration test
//! cannot reach `api_key_from_file`, and its test lives in that file's
//! `#[cfg(test)] mod tests` beside the ones it belongs to.
//!
//! Requests run in-process through axum's tower `oneshot` (reqwest is banned
//! here) except where the wire itself is the point: LC3-1's "before a byte is
//! read" and LC3-3's truncated body are both facts about a real socket, so
//! those two drive one, as `tests/rv_server.rs` does.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::time::Duration;

use axum::body::Body;
use axum::extract::Request;
use axum::http::{header, Method};
use flowtilla_server::testing::{fake_backend, TestServer};
use serde_json::{json, Value};

/// How long a raw-socket probe stands for an answer: long enough for a handler
/// that answers at once, short enough that a handler parked on the body read -
/// which is what LC3-1 and LC3-3 are about - reads as no answer. Far below the
/// 60 s `HTTP_BODY_S` (`serve/handler.py` 96) a parked handler would wait out.
const PROBE_WAIT: Duration = Duration::from_secs(5);

/// The control cap as the 413s name it (`serve/handler.py` 46, 116-117).
const CAP_TEXT: &str = "64 KiB";

/// The seven routes that read a JSON control body through `_body`
/// (`serve/handler.py` 654-658): `/sleep` and `/wake` (660), `/v1/cards`
/// (736-742's branch) and the four load/unload names (677).
const JSON_CONTROL_ROUTES: [&str; 7] = [
    "/sleep",
    "/wake",
    "/v1/cards",
    "/v1/load",
    "/v1/unload",
    "/models/load",
    "/models/unload",
];

/// The two routes that read their body through `_control_body` and throw it
/// away (`serve/handler.py` 631, 929-961).
const DRAINED_ROUTES: [&str; 2] = ["/load", "/unload"];

/// The server's own port out of its `url()`.
fn port_of(server: &TestServer) -> u16 {
    server
        .url()
        .rsplit(':')
        .next()
        .and_then(|port| port.parse().ok())
        .expect("the test server's port")
}

/// A `POST`'s headers, with the `Content-Length` the test wants announced.
fn post_headers(path: &str, content_length: &str) -> Vec<u8> {
    format!(
        "POST {path} HTTP/1.1\r\n\
         Host: 127.0.0.1\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {content_length}\r\n\
         \r\n"
    )
    .into_bytes()
}

/// One raw request over a real socket: `sent` is written, `half_close` says
/// whether the client is done with it straight after (what a body that ends
/// early looks like on the wire), and the answer comes back as the bytes read
/// within `wait` - empty when none arrived, which is how a parked handler reads.
///
/// A blocking socket on a blocking thread, as `tests/rv_server.rs`'s stall
/// probe: tokio's `io-util` feature is not in this crate's graph, and the
/// server's tasks keep running on the runtime's other workers while this one
/// waits.
async fn wire(port: u16, sent: Vec<u8>, half_close: bool, wait: Duration) -> String {
    let got = tokio::task::spawn_blocking(move || {
        use std::io::{Read, Write};
        let mut socket = std::net::TcpStream::connect(("127.0.0.1", port)).expect("the server takes the connection");
        socket.write_all(&sent).expect("the request is sent");
        if half_close {
            socket
                .shutdown(std::net::Shutdown::Write)
                .expect("the client is done with it");
        }
        socket.set_read_timeout(Some(wait)).expect("the read bound stands");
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
    String::from_utf8_lossy(&got).replace("\r\n", "\n")
}

/// A `POST` whose announced `Content-Length` is `content_length` and whose body
/// is empty, driven in-process. The two are set apart on purpose: a `oneshot`
/// request carries no wire framing, and the point of LC3-1 and LC3-4 is that
/// the *header* decides before, or instead of, the body.
async fn announced(server: &TestServer, path: &str, content_length: &str) -> (u16, Value) {
    let req = Request::builder()
        .method(Method::POST)
        .uri(format!("{}{path}", server.url()))
        .header(header::HOST, format!("127.0.0.1:{}", port_of(server)))
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::CONTENT_LENGTH, content_length)
        .body(Body::empty())
        .expect("the request builds");
    server.request(req).await
}

/// LC3-1 (HIGH). Python: `serve/handler.py` 279-296 `_body` reads the announced
/// `Content-Length` and refuses one over the cap at 290-292 - `close_connection
/// = True` and a 413 - **before** `self._read(length)` at 293, so an oversize
/// costs the server nothing; the `except BadBody` arm (857-862) gives it the
/// `invalid_request_error` type. Every JSON control route reads through it
/// (654-658: `self._body(body_limit)` with `body_limit = CONTROL_BODY_MAX`).
///
/// The Rust read the body first and only then compared its length with the cap,
/// so a client announcing a gigabyte and sending nothing parked the handler for
/// `HTTP_BODY_S` (60 s) instead of being told 413 at once. This is the wire
/// proof: the headers go out, no body byte ever follows, and the connection is
/// left open - so the only thing that can answer is the header check.
#[tokio::test(flavor = "multi_thread")]
async fn an_announced_oversize_body_is_refused_before_a_byte_is_read() {
    let server = TestServer::start(&["A"], vec![fake_backend("A")])
        .await
        .expect("server");
    let port = port_of(&server);
    for path in ["/sleep", "/v1/load"] {
        let answer = wire(port, post_headers(path, "100000000"), false, PROBE_WAIT).await;
        assert!(
            answer.starts_with("HTTP/1.1 413"),
            "{path}: an announced oversize is a 413 at once, not a parked handler: {answer}"
        );
        assert!(
            answer.contains(&format!("the request body is larger than {CAP_TEXT}")),
            "{path}: the `_body` 413's own words: {answer}"
        );
        assert!(
            answer.contains("invalid_request_error"),
            "{path}: the `except BadBody` arm types it: {answer}"
        );
    }
}

/// LC3-1 (HIGH), the same pre-check over every JSON control route, and over the
/// two refusals beside the cap in `_body`'s header half: a `Content-Length`
/// that is not a number and a negative one are the 400 of 286-289.
///
/// On the wire hyper refuses both of those itself before the handler sees them
/// (a probe answers a raw `Content-Length: -1` with hyper's own bodiless 400),
/// so this half is proven in-process, where the request reaches the route as
/// written. Note the deliberate difference from `_control_body`, which the
/// round's LC3-4 test pins: `_body` 288-289 makes a negative figure the 400,
/// while `_control_body` 939's `0 <= length` makes it the 413.
#[tokio::test]
async fn every_json_control_route_refuses_what_its_content_length_announces() {
    let server = TestServer::start(&["A"], vec![fake_backend("A")])
        .await
        .expect("server");
    for path in JSON_CONTROL_ROUTES {
        let (status, body) = announced(&server, path, "100000000").await;
        assert_eq!(status, 413, "{path}: an oversize is announced at the header: {body}");
        assert_eq!(
            body,
            json!({"error": {
                "type": "invalid_request_error",
                "message": format!("the request body is larger than {CAP_TEXT}")
            }}),
            "{path}: the `_body` 413 (serve/handler.py 290-292, 857-862)"
        );
        for bad in ["abc", "-1"] {
            let (status, body) = announced(&server, path, bad).await;
            assert_eq!(
                status, 400,
                "{path} Content-Length {bad:?}: a figure that is not a number is the 400"
            );
            assert_eq!(
                body,
                json!({"error": {
                    "type": "invalid_request_error",
                    "message": "invalid Content-Length"
                }}),
                "{path} Content-Length {bad:?}: serve/handler.py 286-289"
            );
        }
    }
}

/// LC3-2 (HIGH). Python: `serve/handler.py` 621-626 - `do_POST` runs
/// `_authorized` (453-462) and then the `/v1` and tokenizer `_foreign_page`
/// check (301-320) **before** it looks at the path at all, and the 404s (843-851)
/// are the tail of that routing. An unmounted path is in no `OWN_PAGE_ROUTES`
/// (71-86, read at 628), so the own-page check does not run for it - the two
/// gates that do are the key and the page.
///
/// The Rust fallback answered the 404 with only the edge `Host` check in front
/// of it, so on a keyed server `POST /v1/nope` with no key never asked for the
/// key. A GET is not gated, as `do_GET` (610-618) does not gate one.
#[tokio::test]
async fn an_unmounted_post_asks_for_its_key_before_its_404() {
    let keyed = TestServer::start_with(&["A"], vec![fake_backend("A")], |cfg| {
        cfg.api_key = "test-key".to_string();
    })
    .await
    .expect("keyed server");
    for path in ["/v1/nope", "/nope", "/tokenize"] {
        let (status, body) = keyed.post(path, json!({})).await;
        assert_eq!(status, 401, "{path}: every POST is authenticated first: {body}");
        assert_eq!(
            body,
            json!({"error": {
                "type": "authentication_error",
                "message": "missing or wrong API key"
            }}),
            "{path}: `_authorized` (serve/handler.py 453-462)"
        );
    }
    // With the key the 404s stand, in their own shapes (843-851).
    let authorized = [("authorization", "Bearer test-key")];
    let req = keyed.build_post("/v1/nope", b"{}".to_vec(), &authorized);
    let (status, body) = keyed.request(req).await;
    assert_eq!(status, 404, "{body}");
    assert_eq!(
        body["error"]["message"], "Invalid URL (POST /v1/nope)",
        "the `/v1/` 404 is the OpenAI shape (serve/handler.py 847-849)"
    );
    let req = keyed.build_post("/nope", b"{}".to_vec(), &authorized);
    let (status, body) = keyed.request(req).await;
    assert_eq!(status, 404, "{body}");
    assert_eq!(body, json!({"error": {"message": "not found"}}), "the bare 404");
}

/// LC3-2 (HIGH), the page half of the same order: without a key an unmounted
/// `/v1/` or tokenizer POST from another site's page is the 403 of
/// `_foreign_page` (301-320), and a path outside that set is not page-checked.
#[tokio::test]
async fn an_unmounted_post_from_a_foreign_page_is_refused_before_its_404() {
    let server = TestServer::start(&["A"], vec![fake_backend("A")])
        .await
        .expect("server");
    for path in ["/v1/nope", "/tokenize", "/detokenize"] {
        let (status, body) = server
            .post_json(path, b"{}".to_vec(), &[("origin", "https://foreign.invalid")])
            .await;
        assert_eq!(status, 403, "{path}: a foreign page is refused before routing: {body}");
        assert!(
            body["error"]["message"]
                .as_str()
                .is_some_and(|message| message.starts_with("web pages of https://foreign.invalid")),
            "{path}: `_foreign_page`'s own words: {body}"
        );
    }
    // `/nope` is in neither set, so no page check runs and the 404 stands.
    let (status, body) = server
        .post_json("/nope", b"{}".to_vec(), &[("origin", "https://foreign.invalid")])
        .await;
    assert_eq!(status, 404, "{body}");
    assert_eq!(body, json!({"error": {"message": "not found"}}));
    // And a GET is not gated at all (610-618).
    let (status, _) = server.get_json("/v1/nope").await;
    assert_eq!(status, 404, "a GET on an unknown path is the 404, gated or not");
}

/// LC3-3 (MEDIUM). Python: a body that cannot be read is a 400, not the cap's
/// 413. `_body` 293-295 reads the announced length and, when the connection
/// ends first, raises `BadBody(400, "the request body ended before
/// Content-Length bytes arrived")`; `_control_body` 949 compares what it read
/// with what was announced and, when they differ, answers the 400
/// "incomplete control request body" (958-960) - the bare body with no type.
///
/// The Rust read folded both into the caller's over-cap 413, so a client whose
/// connection dropped mid-body was told its body was too large.
#[tokio::test(flavor = "multi_thread")]
async fn a_body_that_ends_early_is_the_400_not_the_caps_413() {
    let server = TestServer::start(&["A"], vec![fake_backend("A")])
        .await
        .expect("server");
    let port = port_of(&server);
    for path in ["/sleep", "/v1/load", "/v1/cards"] {
        let mut sent = post_headers(path, "100");
        sent.extend_from_slice(b"0123456789");
        let answer = wire(port, sent, true, PROBE_WAIT).await;
        assert!(
            answer.starts_with("HTTP/1.1 400"),
            "{path}: a short body is a 400, not the cap's 413: {answer}"
        );
        assert!(
            answer.contains("the request body ended before Content-Length bytes arrived"),
            "{path}: `_body`'s own words (serve/handler.py 294-295): {answer}"
        );
        assert!(
            answer.contains("invalid_request_error"),
            "{path}: the `except BadBody` arm types it (857-862): {answer}"
        );
    }
    for path in DRAINED_ROUTES {
        let mut sent = post_headers(path, "100");
        sent.extend_from_slice(b"0123456789");
        let answer = wire(port, sent, true, PROBE_WAIT).await;
        assert!(
            answer.starts_with("HTTP/1.1 400"),
            "{path}: a short drained body is a 400, not the cap's 413: {answer}"
        );
        assert!(
            answer.contains("incomplete control request body"),
            "{path}: `_control_body`'s own words (serve/handler.py 958-960): {answer}"
        );
        assert!(
            !answer.contains("invalid_request_error"),
            "{path}: that 400 carries no type: {answer}"
        );
    }
}

/// LC3-4 (MEDIUM). Python: `serve/handler.py` 935 reads the announced
/// `Content-Length` with `int()`, which is unbounded, and 939's
/// `0 <= length <= CONTROL_BODY_MAX` is the whole test - so a figure past
/// `i64::MAX` is still a number and, being over the cap, is the 413 of 940.
///
/// The Rust parsed it as an `i64`, so everything from `i64::MAX + 1` up was
/// "not a number" and answered the 400 of 937. The fix reads it as an `i128`
/// and not the `u64` the finding names: 939's `0 <= length` is also what
/// refuses a negative figure, and an unsigned parse cannot read `-1` at all -
/// it would turn the 413 Python gives into the 400, which is the bug moving
/// rather than going. The last two cases below pin that.
#[tokio::test]
async fn a_content_length_past_i64_is_the_cap_and_not_the_400() {
    let server = TestServer::start(&["A"], vec![fake_backend("A")])
        .await
        .expect("server");
    // i64::MAX + 1, u64::MAX, past u64, and i128::MAX: every one of them is a
    // number to Python's `int()` (935) and over the cap, so every one is 940's
    // 413.
    let over_cap = [
        "9223372036854775808",
        "18446744073709551615",
        "99999999999999999999",
        "170141183460469231731687303715884105727",
    ];
    for path in DRAINED_ROUTES {
        for length in over_cap {
            let (status, body) = announced(&server, path, length).await;
            assert_eq!(
                status, 413,
                "{path} Content-Length {length}: over the cap is the 413 (serve/handler.py 939-941)"
            );
            assert_eq!(
                body,
                json!({"error": {"message": format!("control request body is limited to {CAP_TEXT}")}}),
                "{path} Content-Length {length}: the control route's own sentence"
            );
        }
        // A negative figure is a number 939's `0 <= length` refuses: the 413.
        let (status, body) = announced(&server, path, "-1").await;
        assert_eq!(
            status, 413,
            "{path} Content-Length -1: a negative is over the cap, not invalid: {body}"
        );
        // What is not a number at all is still the 400 of 937.
        let (status, body) = announced(&server, path, "abc").await;
        assert_eq!(status, 400, "{path}: {body}");
        assert_eq!(
            body,
            json!({"error": {"message": "invalid Content-Length"}}),
            "{path}: the 400 of serve/handler.py 936-938"
        );
    }
}
