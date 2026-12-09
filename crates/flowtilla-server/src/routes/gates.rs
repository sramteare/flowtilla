//! The gates of a request and of a control POST, in the Python's order: the
//! `Host` check of `parse_request` (`serve/handler.py` 199-213), the
//! preflight `do_OPTIONS` (409-412), `_authorized` (453-462), `_foreign_page`
//! (301-320), `_own_page` (996-1015). The CORS headers of `_cors` (389-409)
//! travel with the preflight and with every answer of the route, as the
//! Python's `_json` (434-444) and the SSE head both call it.

use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, Method, StatusCode};
use axum::middleware::Next;
use axum::response::Response;

use super::body::{err_body, json_response, msg_body};
use super::Shared;
use crate::security;

/// The edge of every request, in the Python's order (`serve/handler.py`
/// 199-213, 409-412): the `Host` check of `parse_request` - with no API key,
/// a `Host` this server does not answer to is the DNS-rebinding 403 - then
/// the preflight `do_OPTIONS`: 204 with the CORS headers and no key check.
/// Every other request runs the route, and every answer carries the CORS
/// headers of `_cors` (389-409), appended as the Python's `_json` and the SSE
/// head append them.
///
/// One header axum adds beside them: mounted with `.layer(...)`, this
/// middleware sits inside each route's method router, and a preflight to a
/// routed path comes back with the `Allow: <methods>` that router appends
/// after this function returns - `do_OPTIONS` sends no such header.
pub(crate) async fn edge(State(shared): State<Shared>, req: Request, next: Next) -> Response {
    let cfg = &shared.cfg;
    let (parts, body) = req.into_parts();
    let path = parts.uri.path().to_string();
    let origin = parts
        .headers
        .get(header::ORIGIN)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    let requested = parts
        .headers
        .get("access-control-request-headers")
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);

    // The Host check, read as bytes: a Host outside ASCII is lossy UTF-8,
    // which is what `host_allowed` takes. `"*"` among the allowed hosts turns
    // the check off (`serve/handler.py` 206: `"*" in shared.allowed_hosts`),
    // and a key makes it moot (205: `if shared.api_key or ...`).
    if cfg.api_key.is_empty() {
        let host = parts
            .headers
            .get(header::HOST)
            .map(|value| String::from_utf8_lossy(value.as_bytes()).into_owned());
        let any_host = cfg.allowed_hosts.iter().any(|name| name == "*");
        if !security::host_allowed(host.as_deref(), &cfg.host_names, any_host) {
            // The Python's body, with the host in the single quotes Python's
            // `!r` puts around a plain string (210-213). The CORS headers
            // travel with it as with every answer: the Python's
            // `parse_request` answers through `_json`, which calls `_cors`
            // (`serve/handler.py` 211, 434-444).
            let host = host.unwrap_or_default();
            let mut forbidden = json_response(
                StatusCode::FORBIDDEN,
                &err_body(
                    "forbidden",
                    &format!(
                        "Host '{host}' is not allowed (DNS rebinding protection). Reaching the server under this name on purpose? Start the server with --allowed-host NAME, or with --api-key KEY, which turns this check off"
                    ),
                ),
            );
            append_cors(
                forbidden.headers_mut(),
                security::cors_headers(&path, origin.as_deref(), requested.as_deref(), &cfg.cors_origins),
            );
            return forbidden;
        }
    }

    // The preflight: no key check, 204, the CORS headers and `Content-Length:
    // 0` (`serve/handler.py` 409-412).
    if parts.method == Method::OPTIONS {
        let mut response = Response::new(Body::empty());
        *response.status_mut() = StatusCode::NO_CONTENT;
        append_cors(
            response.headers_mut(),
            security::cors_headers(&path, origin.as_deref(), requested.as_deref(), &cfg.cors_origins),
        );
        if let Ok(value) = HeaderValue::from_str("0") {
            response.headers_mut().insert(header::CONTENT_LENGTH, value);
        }
        return response;
    }

    let mut response = next.run(Request::from_parts(parts, body)).await;
    append_cors(
        response.headers_mut(),
        security::cors_headers(&path, origin.as_deref(), requested.as_deref(), &cfg.cors_origins),
    );
    response
}

/// The CORS headers of `_cors` (`serve/handler.py` 389-409) onto a response:
/// appended, as `send_header` appends, and a value that is not a valid header
/// value is skipped, as such a value could never go on the wire.
fn append_cors(headers: &mut HeaderMap, cors: Vec<(&'static str, String)>) {
    for (name, value) in cors {
        let (Ok(name), Ok(value)) = (HeaderName::from_bytes(name.as_bytes()), HeaderValue::from_str(&value)) else {
            continue;
        };
        headers.append(name, value);
    }
}

/// `serve/handler.py` 453-462 `_authorized`: the key as raw bytes, compared
/// by [`security::key_matches`] - a key outside ASCII arrives as `UTF-8` from
/// most clients and as `Latin-1` from some, and `to_str` would refuse the
/// non-ASCII ones outright. The `Bearer` prefix matches case-insensitively on
/// bytes (457: `auth.lower().startswith("bearer ")`) and the rest is trimmed
/// of ASCII whitespace as Python's `.strip()` does.
pub(crate) fn check_auth(shared: &Shared, headers: &HeaderMap) -> Option<Response> {
    if shared.cfg.api_key.is_empty() {
        return None;
    }
    let auth: &[u8] = headers.get(header::AUTHORIZATION).map_or(&[], HeaderValue::as_bytes);
    let given: &[u8] = if auth.len() >= 7 && auth[..7].eq_ignore_ascii_case(b"bearer ") {
        trim_ascii_whitespace(&auth[7..])
    } else {
        headers.get("x-api-key").map_or(&[], HeaderValue::as_bytes)
    };
    if security::key_matches(given, &shared.cfg.api_key) {
        return None;
    }
    Some(json_response(
        StatusCode::UNAUTHORIZED,
        &err_body("authentication_error", "missing or wrong API key"),
    ))
}

/// Python's `.strip()` of the key bytes: the ASCII whitespace a header value
/// can carry (space, tab, CR, LF, and the two vertical tabs).
fn trim_ascii_whitespace(bytes: &[u8]) -> &[u8] {
    let mut start = 0;
    let mut end = bytes.len();
    while start < end && bytes[start].is_ascii_whitespace() {
        start += 1;
    }
    while end > start && bytes[end - 1].is_ascii_whitespace() {
        end -= 1;
    }
    &bytes[start..end]
}

/// `serve/handler.py` 301-320 `_foreign_page`: without a key, a `/v1` or
/// tokenizer POST from another site's page needs an allowed Origin, and with
/// one a JSON body. The Origin rule of 307-308: this server's own names and
/// the trusted and the CORS origins together.
fn foreign_page(shared: &Shared, headers: &HeaderMap) -> Option<Response> {
    if !shared.cfg.api_key.is_empty() {
        return None;
    }
    // Both headers are read as bytes, as `edge` reads the Host: an Origin or
    // Host outside ASCII is lossy UTF-8, so it is present and checked - the
    // Python reads any non-empty Origin (`serve/handler.py` 303-304) - and
    // not an absent one that skips the check.
    let origin = headers
        .get(header::ORIGIN)
        .map(|v| String::from_utf8_lossy(v.as_bytes()).into_owned())?;
    let host = headers
        .get(header::HOST)
        .map(|v| String::from_utf8_lossy(v.as_bytes()).into_owned());
    let origins: Vec<String> = shared
        .cfg
        .trusted_origins
        .iter()
        .chain(shared.cfg.cors_origins.iter())
        .cloned()
        .collect();
    if !security::origin_allowed(&origin, host.as_deref(), &shared.cfg.host_names, &origins) {
        return Some(json_response(
            StatusCode::FORBIDDEN,
            &err_body(
                "forbidden",
                &format!(
                    "web pages of {origin} may not use this server without an API key; \
                     start the server with --api-key KEY, or add the page's host with \
                     --allowed-host (or its origin with --cors-origin)"
                ),
            ),
        ));
    }
    if !is_json_content_type(headers) {
        return Some(json_response(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            &msg_body("send application/json"),
        ));
    }
    None
}

/// `serve/handler.py` 996-1015 `_own_page`: a JSON body and no foreign Origin,
/// so another site's page cannot control the model. `what` names the route in
/// the 403 (`OWN_PAGE_ROUTES`, `serve/handler.py` 71-86).
pub(crate) fn own_page(shared: &Shared, what: &str, headers: &HeaderMap) -> Option<Response> {
    if !is_json_content_type(headers) {
        return Some(json_response(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            &msg_body("send application/json"),
        ));
    }
    let origin = headers
        .get(header::ORIGIN)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .trim()
        .trim_end_matches('/');
    if origin.is_empty() {
        return None;
    }
    if same_host(headers, origin) {
        return None;
    }
    let trusted = shared
        .cfg
        .trusted_origins
        .iter()
        .any(|t| origin.to_lowercase() == t.trim().trim_end_matches('/').to_lowercase());
    if trusted {
        return None;
    }
    Some(json_response(
        StatusCode::FORBIDDEN,
        &msg_body(&format!("{what} only from the server's own page")),
    ))
}

/// The Origin is this server's own address: `http(s)://<Host>`
/// (`serve/handler.py` 1002-1008 `same_host`).
fn same_host(headers: &HeaderMap, origin: &str) -> bool {
    let lower = origin.to_lowercase();
    let Some((scheme, rest)) = lower.split_once("://") else {
        return false;
    };
    if scheme != "http" && scheme != "https" {
        return false;
    }
    let host = headers
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .trim()
        .to_lowercase();
    !host.is_empty() && rest == host
}

/// `serve/handler.py` 298-299 `_is_json_content_type`.
fn is_json_content_type(headers: &HeaderMap) -> bool {
    headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .eq_ignore_ascii_case("application/json")
}

/// All three gates of a control POST, in the Python's `do_POST` order
/// (`serve/handler.py` 619-628): key, the `/v1` page check, then the own-page
/// check. `path` decides whether the `/v1` page check runs.
pub(crate) fn post_gates(shared: &Shared, path: &str, what: &str, headers: &HeaderMap) -> Result<(), Response> {
    if let Some(deny) = check_auth(shared, headers) {
        return Err(deny);
    }
    if path.starts_with("/v1/") {
        if let Some(deny) = foreign_page(shared, headers) {
            return Err(deny);
        }
    }
    if let Some(deny) = own_page(shared, what, headers) {
        return Err(deny);
    }
    Ok(())
}

/// The two gates of a POST that is not a control route (`serve/handler.py`
/// 620-627): the key, then the `/v1/` page check. `/v1/chat/completions` is
/// not in `OWN_PAGE_ROUTES` (71-86), so its own-page check does not run - a
/// client's page is expected to post here, which is what makes it a data route
/// and not a control one.
pub(crate) fn api_gates(shared: &Shared, path: &str, headers: &HeaderMap) -> Result<(), Response> {
    if let Some(deny) = check_auth(shared, headers) {
        return Err(deny);
    }
    if path.starts_with("/v1/") || path == "/tokenize" || path == "/detokenize" {
        if let Some(deny) = foreign_page(shared, headers) {
            return Err(deny);
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::too_many_lines)]
mod tests {
    use std::collections::BTreeSet;
    use std::time::Duration;

    use crate::testing::{fake_backend, TestServer};
    use axum::http::{header, Method, StatusCode};
    use serde_json::{json, Value};

    use super::*;

    /// A server with one model and no engine behind it: the Host, Origin and
    /// key tests read the status routes, which need no generation.
    async fn bare(adjust: impl FnOnce(&mut super::super::ServerConfig)) -> TestServer {
        TestServer::start_with(&["basalt"], Vec::new(), adjust)
            .await
            .expect("the server starts")
    }

    /// A server with its one model's engine up: the chat tests that must
    /// answer 200 need a generation to run (`tests/chat.rs`'s `raised`).
    async fn raised_with(adjust: impl FnOnce(&mut super::super::ServerConfig)) -> TestServer {
        let server = TestServer::start_with(&["basalt"], vec![fake_backend("basalt")], adjust)
            .await
            .expect("the server starts");
        server.raise().await.expect("the engines start");
        server
    }

    fn words(items: &[&str]) -> Vec<String> {
        items.iter().map(|w| (*w).to_owned()).collect()
    }

    /// What the start-up wiring (task LC5) computes into `host_names`: the
    /// Python's `serve()` runs `host_names_for(host, shared.allowed_hosts,
    /// shared.trusted_origins)` at serve time (`serve/handler.py` 1685), and
    /// the Python tests set their lists before `serve()`; these do the same.
    fn startup_names(cfg: &super::super::ServerConfig) -> BTreeSet<String> {
        crate::security::host_names_for("127.0.0.1", &cfg.allowed_hosts, &cfg.trusted_origins, None, &[])
    }

    /// The port of a test server's loopback listener (`TestServer::url`'s
    /// tail), as `tests/chat.rs` reads it.
    fn port_of(server: &TestServer) -> u16 {
        server
            .url()
            .rsplit(':')
            .next()
            .and_then(|port| port.parse().ok())
            .expect("the test server's port")
    }

    /// The `Host` a client sends to a test server: its own address.
    fn host_of(server: &TestServer) -> String {
        format!("127.0.0.1:{}", port_of(server))
    }

    /// A request with at most one `Host` header: the test server's own builder
    /// puts the server's address first and any given `Host` beside it, and a
    /// request with two `Host` headers is not what these tests send.
    fn build(
        method: Method,
        server: &TestServer,
        path: &str,
        host: &str,
        headers: &[(&str, &str)],
        body: Vec<u8>,
    ) -> Request {
        let mut builder = Request::builder()
            .method(method)
            .uri(format!("{}{}", server.url(), path))
            .header(header::HOST, host);
        for (name, value) in headers {
            builder = builder.header(*name, *value);
        }
        builder.body(Body::from(body)).expect("the request builds")
    }

    /// The preflight a browser sends (`test_server.py` 2723-2728 `preflight`).
    fn preflight(server: &TestServer, path: &str, origin: &str) -> Request {
        build(
            Method::OPTIONS,
            server,
            path,
            &host_of(server),
            &[
                ("origin", origin),
                ("access-control-request-method", "POST"),
                ("access-control-request-headers", "authorization, content-type"),
            ],
            Vec::new(),
        )
    }

    /// The preflight answer check: 204, and the origin echoed in
    /// `Access-Control-Allow-Origin`.
    fn assert_preflight_answer(response: &Response, origin: &str) {
        assert_eq!(response.status(), StatusCode::NO_CONTENT);
        assert_eq!(
            response
                .headers()
                .get("access-control-allow-origin")
                .and_then(|v| v.to_str().ok()),
            Some(origin)
        );
    }

    /// Python: `serve/tests/test_chunked_body.py` 21-27 `chunked`: the body
    /// as chunks of `size` bytes, each announced with a `;ext=1` extension
    /// (hyper decodes the extension), closed by the zero chunk, `trailers`
    /// and the blank line.
    fn chunked_with(data: &[u8], size: usize, trailers: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut start = 0;
        while start < data.len() {
            let end = (start + size).min(data.len());
            let piece = &data[start..end];
            out.extend_from_slice(format!("{:x};ext=1\r\n", piece.len()).as_bytes());
            out.extend_from_slice(piece);
            out.extend_from_slice(b"\r\n");
            start = end;
        }
        out.extend_from_slice(b"0\r\n");
        out.extend_from_slice(trailers);
        out.extend_from_slice(b"\r\n");
        out
    }

    /// Python: `chunked` with its defaults (size 7, no trailers).
    fn chunked(data: &[u8]) -> Vec<u8> {
        chunked_with(data, 7, b"")
    }

    /// Python: `serve/tests/test_chunked_body.py` 64 `REQ`: the chat body
    /// every chunked test sends.
    fn chat_req() -> Vec<u8> {
        json!({"model": "basalt", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 20})
            .to_string()
            .into_bytes()
    }

    /// Python: `serve/tests/test_chunked_body.py` 43-56 `send`: one raw
    /// request on a real connection - the chunked decoder, the header parses
    /// and the trailer limits are hyper's, so the bytes have to really go on
    /// the wire. `head` is everything from the request line through the final
    /// blank line; the answer is read to the end under a timeout. The
    /// connection is a `tokio::net::TcpStream`, handed to a blocking thread
    /// for the I/O (tokio's `io-util` is not in this crate's graph, as
    /// `tests/chat.rs` notes).
    ///
    /// `shut` closes the write side after the body, as Python's
    /// `shutdown(SHUT_WR)` does - and only for a body whose framing does not
    /// end by itself. DEVIATION from the Python helper, which always closes:
    /// hyper's server does not allow half-close (`half_close(false)` is its
    /// default), and a write side closed before a slow answer is written gets
    /// the connection closed instead - the answer of a request whose body is
    /// complete is lost. A body that ends by its own framing (`Content-Length`
    /// met, the zero chunk and the blank line) needs no close: the server
    /// reads it, answers and closes (`Connection: close`), and the read ends.
    async fn send_raw(port: u16, head: &[u8], body: &[u8], shut: bool) -> (u16, Vec<u8>) {
        let socket = tokio::net::TcpStream::connect(("127.0.0.1", port))
            .await
            .expect("the server takes the connection");
        let std_socket = socket.into_std().expect("the stream becomes a std stream");
        let head = head.to_vec();
        let body = body.to_vec();
        let data = tokio::task::spawn_blocking(move || {
            use std::io::{Read, Write};
            let mut std_socket = std_socket;
            // the fd left tokio in non-blocking mode; the read below wants a
            // blocking socket with a timeout, as Python's `send` has.
            std_socket.set_nonblocking(false).expect("the socket blocks");
            std_socket
                .set_read_timeout(Some(Duration::from_secs(20)))
                .expect("the read bound stands");
            let mut request = Vec::new();
            request.extend_from_slice(&head);
            request.extend_from_slice(&body);
            std_socket.write_all(&request).expect("the bytes are written");
            if shut {
                std_socket
                    .shutdown(std::net::Shutdown::Write)
                    .expect("the write side closes");
            }
            let mut data = Vec::new();
            let mut buf = [0_u8; 8192];
            loop {
                match std_socket.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => data.extend_from_slice(&buf[..n]),
                    Err(e) => panic!("the answer reads: {e}"),
                }
            }
            data
        })
        .await
        .expect("the blocking read ends");
        let status = data
            .split(|b| *b == b' ')
            .nth(1)
            .and_then(|code| std::str::from_utf8(code).ok())
            .and_then(|code| code.parse::<u16>().ok())
            .unwrap_or_else(|| panic!("the answer carries a status line: {:?}", String::from_utf8_lossy(&data)));
        (status, data)
    }

    /// Python: `serve/tests/test_chunked_body.py` 58-61 `chat`: the chat POST
    /// line, the JSON content type and the test's own headers. `shut` is
    /// [`send_raw`]'s: true for a body cut short, false for one that ends by
    /// its framing.
    async fn chat_raw(port: u16, extra: &[u8], body: &[u8], shut: bool) -> (u16, Vec<u8>) {
        let mut head = Vec::new();
        head.extend_from_slice(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Type: application/json\r\n");
        head.extend_from_slice(extra);
        head.extend_from_slice(b"Host: 127.0.0.1\r\nConnection: close\r\n\r\n");
        send_raw(port, &head, body, shut).await
    }

    /// The answer body after the header block, as Python's `send` splits it on
    /// the blank line.
    fn payload_of(data: &[u8]) -> Vec<u8> {
        match data.windows(4).position(|window| window == b"\r\n\r\n") {
            Some(n) => data[n + 4..].to_vec(),
            None => Vec::new(),
        }
    }

    /// The parsed answer body, as Python's `send` parses a JSON payload.
    fn json_payload(data: &[u8]) -> Value {
        serde_json::from_slice(&payload_of(data)).expect("the answer is JSON")
    }

    // --- Host (`test_security.py` OverHttp) -------------------------------

    /// Python: `OverHttp.test_rebinding_name_is_refused_everywhere`
    /// (`test_security.py` 140-150): a rebinding page sends its own name in
    /// `Host`, and every route - and the preflight - is refused with it. The
    /// Python's `/status` is this server's `/v1/status`; its log-line checks
    /// have no Rust form.
    #[tokio::test]
    async fn rebinding_name_is_refused_everywhere() {
        let server = bare(|_| {}).await;
        for (method, path) in [
            (Method::GET, "/v1/status"),
            (Method::GET, "/metrics"),
            (Method::GET, "/"),
            (Method::GET, "/health"),
            (Method::GET, "/api/logs"),
            (Method::POST, "/v1/chat/completions"),
            (Method::OPTIONS, "/v1/models"),
        ] {
            let (body, headers): (Vec<u8>, Vec<(&str, &str)>) = if method == Method::POST {
                (b"{}".to_vec(), vec![("content-type", "application/json")])
            } else {
                (Vec::new(), Vec::new())
            };
            let req = build(
                method.clone(),
                &server,
                path,
                &format!("evil.example.com:{}", port_of(&server)),
                &headers,
                body,
            );
            let (status, value) = server.request(req).await;
            assert_eq!(status, 403, "{method} {path}: {value}");
            if method != Method::OPTIONS {
                let message = value["error"]["message"].as_str().unwrap_or_default();
                assert!(message.contains("--allowed-host"), "{method} {path}: {message}");
            }
        }
    }

    /// Python: `OverHttp.test_local_names_and_ips_pass` (`test_security.py`
    /// 152-156): the names and IPs this server answers to pass. The Python
    /// asks `/status`; `/health` is this server's always-200 read.
    #[tokio::test]
    async fn local_names_and_ips_pass() {
        let server = bare(|_| {}).await;
        for host in [
            format!("127.0.0.1:{}", port_of(&server)),
            format!("localhost:{}", port_of(&server)),
            format!("[::1]:{}", port_of(&server)),
            format!("192.168.1.20:{}", port_of(&server)),
        ] {
            let req = build(Method::GET, &server, "/health", &host, &[], Vec::new());
            let (status, value) = server.request(req).await;
            assert_eq!(status, 200, "{host}: {value}");
        }
    }

    /// Python: `OverHttp.test_no_host_header_passes` (`test_security.py`
    /// 158-165): an HTTP/1.0 client with no `Host` at all passes - the check
    /// answers a `Host` that is there and refuses a bad one.
    #[tokio::test]
    async fn no_host_header_passes() {
        let server = bare(|_| {}).await;
        let (status, data) = send_raw(port_of(&server), b"GET /health HTTP/1.0\r\n\r\n", b"", false).await;
        assert_eq!(
            status,
            200,
            "{:?}",
            String::from_utf8_lossy(&data[..data.len().min(80)])
        );
    }

    /// Python: `OverHttp.test_allowed_hosts_and_wildcard`
    /// (`test_security.py` 167-173): the allowed hosts pass, others are
    /// refused, and `"*"` turns the check off.
    #[tokio::test]
    async fn allowed_hosts_and_wildcard() {
        let server = bare(|cfg| {
            cfg.allowed_hosts = words(&["host.example.com", ".home.arpa"]);
            cfg.host_names = startup_names(cfg);
        })
        .await;
        for (host, want) in [
            ("host.example.com", 200),
            ("nas.home.arpa:8095", 200),
            ("evil.example.com", 403),
        ] {
            let req = build(Method::GET, &server, "/health", host, &[], Vec::new());
            let (status, value) = server.request(req).await;
            assert_eq!(status, want, "{host}: {value}");
        }
        let wildcard = bare(|cfg| {
            cfg.allowed_hosts = words(&["*"]);
            cfg.host_names = startup_names(cfg);
        })
        .await;
        let req = build(Method::GET, &wildcard, "/health", "evil.example.com", &[], Vec::new());
        let (status, value) = wildcard.request(req).await;
        assert_eq!(status, 200, "{value}");
    }

    /// Python: `OverHttp.test_refusal_names_both_ways_out`
    /// (`test_security.py` 175-179): the refusal names both ways out.
    #[tokio::test]
    async fn refusal_names_both_ways_out() {
        let server = bare(|_| {}).await;
        let req = build(Method::GET, &server, "/health", "evil.example.com", &[], Vec::new());
        let (status, value) = server.request(req).await;
        assert_eq!(status, 403);
        let message = value["error"]["message"].as_str().unwrap_or_default();
        assert!(message.contains("--allowed-host"), "{message}");
        assert!(message.contains("--api-key"), "{message}");
    }

    /// Python: `parse_request` answers the Host refusal through `_json`, which
    /// calls `_cors` (`serve/handler.py` 211, 434-444): the refusal carries the
    /// CORS headers, as every other answer of the route does.
    #[tokio::test]
    async fn the_host_refusal_carries_the_cors_headers() {
        let server = bare(|cfg| {
            cfg.cors_origins = words(&["*"]);
        })
        .await;
        let req = build(Method::GET, &server, "/v1/models", "evil.example.com", &[], Vec::new());
        let response = server.response(req).await;
        assert_eq!(response.status(), StatusCode::FORBIDDEN);
        assert_eq!(
            response
                .headers()
                .get("access-control-allow-origin")
                .and_then(|v| v.to_str().ok()),
            Some("*")
        );
    }

    /// Python: `OverHttp.test_with_a_key_the_host_check_is_off`
    /// (`test_security.py` 181-191): a rebinding page cannot authenticate, so
    /// the check is skipped with a key - the key decides instead. The
    /// Python's `/status` is this server's `/v1/status` (the auth-carrying
    /// read).
    #[tokio::test]
    async fn with_a_key_the_host_check_is_off() {
        let server = raised_with(|cfg| {
            cfg.api_key = "s3cret".to_string();
        })
        .await;
        let tunnel = "random-words.trycloudflare.com";
        let req = build(Method::GET, &server, "/v1/status", tunnel, &[], Vec::new());
        let (status, _) = server.request(req).await;
        assert_eq!(status, 401);
        let req = build(
            Method::GET,
            &server,
            "/v1/status",
            tunnel,
            &[("authorization", "Bearer s3cret")],
            Vec::new(),
        );
        let (status, _) = server.request(req).await;
        assert_eq!(status, 200);
        let req = build(Method::GET, &server, "/health", tunnel, &[], Vec::new());
        let (status, _) = server.request(req).await;
        assert_eq!(status, 200);
        let req = build(
            Method::POST,
            &server,
            "/v1/chat/completions",
            tunnel,
            &[("content-type", "application/json"), ("authorization", "Bearer s3cret")],
            chat_req(),
        );
        let (status, value) = server.request(req).await;
        assert_eq!(status, 200, "{value}");
    }

    /// Python: `OverHttp.test_a_trusted_origin_s_host_is_allowed`
    /// (`test_security.py` 193-196): a trusted origin's host is a name this
    /// server answers to.
    #[tokio::test]
    async fn a_trusted_origin_s_host_is_allowed() {
        let server = bare(|cfg| {
            cfg.trusted_origins = words(&["https://host.example.com"]);
            cfg.host_names = startup_names(cfg);
        })
        .await;
        let req = build(Method::GET, &server, "/health", "host.example.com", &[], Vec::new());
        let (status, value) = server.request(req).await;
        assert_eq!(status, 200, "{value}");
    }

    // --- Origin on /v1 without an API key (`test_security.py` OverHttp) ----

    /// Python: `OverHttp.test_curl_and_sdks_without_origin`
    /// (`test_security.py` 198-204): no `Origin` at all - curl and the SDKs -
    /// passes whatever the content type.
    #[tokio::test]
    async fn curl_and_sdks_without_origin() {
        let server = raised_with(|_| {}).await;
        for ctype in [Some("application/json"), Some("text/plain"), None] {
            let headers: Vec<(&str, &str)> = ctype.map_or_else(Vec::new, |ct| vec![("content-type", ct)]);
            let req = build(
                Method::POST,
                &server,
                "/v1/chat/completions",
                &host_of(&server),
                &headers,
                chat_req(),
            );
            let (status, value) = server.request(req).await;
            assert_eq!(status, 200, "{ctype:?}: {value}");
        }
    }

    /// Python: `OverHttp.test_cross_site_page_is_refused`
    /// (`test_security.py` 206-216): a `/v1` POST from another site's page is
    /// refused whatever the content type, and `Origin: null` too. The Python
    /// also asks `/v1/messages` and `/v1/messages/count_tokens`; this server
    /// has no such routes yet, so only the chat route is ported.
    #[tokio::test]
    async fn cross_site_page_is_refused() {
        let server = raised_with(|_| {}).await;
        for ctype in ["application/json", "text/plain"] {
            let req = build(
                Method::POST,
                &server,
                "/v1/chat/completions",
                &host_of(&server),
                &[("content-type", ctype), ("origin", "http://evil.example.com")],
                chat_req(),
            );
            let (status, value) = server.request(req).await;
            assert_eq!(status, 403, "{ctype}: {value}");
            let message = value["error"]["message"].as_str().unwrap_or_default();
            assert!(message.contains("--api-key"), "{ctype}: {message}");
            assert!(message.contains("evil.example.com"), "{ctype}: {message}");
        }
        let req = build(
            Method::POST,
            &server,
            "/v1/chat/completions",
            &host_of(&server),
            &[("content-type", "text/plain"), ("origin", "null")],
            chat_req(),
        );
        let (status, _) = server.request(req).await;
        assert_eq!(status, 403);
    }

    /// The Origin rule reads the header as bytes (`serve/handler.py`
    /// 303-304: any non-empty `Origin` is present): an `Origin` whose bytes
    /// are outside ASCII - the ones `to_str` refuses - is still an `Origin`,
    /// and a foreign one is the 403, not a skipped check.
    /// `HeaderValue::from_bytes` puts the raw bytes on the request.
    #[tokio::test]
    async fn a_non_ascii_origin_is_refused() {
        let server = raised_with(|_| {}).await;
        let req = Request::builder()
            .method(Method::POST)
            .uri(format!("{}{}", server.url(), "/v1/chat/completions"))
            .header(header::HOST, host_of(&server))
            .header(header::CONTENT_TYPE, "application/json")
            .header(
                header::ORIGIN,
                HeaderValue::from_bytes(b"http://\xe9vil.example").expect("the Origin bytes are a header value"),
            )
            .body(Body::from(chat_req()))
            .expect("the request builds");
        let (status, value) = server.request(req).await;
        assert_eq!(status, 403, "{value}");
        let message = value["error"]["message"].as_str().unwrap_or_default();
        assert!(message.contains("--api-key"), "{message}");
    }

    /// Python: `OverHttp.test_own_and_local_pages_pass`
    /// (`test_security.py` 218-226): this server's own page, a local page and
    /// an extension page pass; a page that sends a non-JSON body is the 415.
    #[tokio::test]
    async fn own_and_local_pages_pass() {
        let server = raised_with(|_| {}).await;
        for origin in [
            format!("http://127.0.0.1:{}", port_of(&server)),
            "http://localhost:3000".to_string(),
            "chrome-extension://abcdef".to_string(),
        ] {
            let req = build(
                Method::POST,
                &server,
                "/v1/chat/completions",
                &host_of(&server),
                &[("content-type", "application/json"), ("origin", &origin)],
                chat_req(),
            );
            let (status, value) = server.request(req).await;
            assert_eq!(status, 200, "{origin}: {value}");
        }
        // a browser page sends JSON; text/plain from a page is the cross-site
        // "simple request" shape
        let req = build(
            Method::POST,
            &server,
            "/v1/chat/completions",
            &host_of(&server),
            &[
                ("content-type", "text/plain"),
                ("origin", &format!("http://127.0.0.1:{}", port_of(&server))),
            ],
            chat_req(),
        );
        let (status, value) = server.request(req).await;
        assert_eq!(status, 415, "{value}");
    }

    /// Python: `OverHttp.test_configured_origins_pass`
    /// (`test_security.py` 228-233): the configured origins - the CORS list,
    /// the trusted list and an allowed host's page - all pass.
    #[tokio::test]
    async fn configured_origins_pass() {
        let server = raised_with(|cfg| {
            cfg.cors_origins = words(&["https://chat.example.com"]);
            cfg.trusted_origins = words(&["https://host.example.com"]);
            cfg.allowed_hosts = words(&["webui.lan"]);
            cfg.host_names = startup_names(cfg);
        })
        .await;
        for origin in [
            "https://chat.example.com",
            "https://host.example.com",
            "http://webui.lan:3000",
        ] {
            let req = build(
                Method::POST,
                &server,
                "/v1/chat/completions",
                &host_of(&server),
                &[("content-type", "application/json"), ("origin", origin)],
                chat_req(),
            );
            let (status, value) = server.request(req).await;
            assert_eq!(status, 200, "{origin}: {value}");
        }
    }

    /// Python: `OverHttp.test_with_a_key_the_key_decides`
    /// (`test_security.py` 235-241): with a key the Origin rule does not run -
    /// the key decides.
    #[tokio::test]
    async fn with_a_key_the_key_decides() {
        let server = raised_with(|cfg| {
            cfg.api_key = "s3cret".to_string();
        })
        .await;
        let headers = [("content-type", "text/plain"), ("origin", "http://evil.example.com")];
        let req = build(
            Method::POST,
            &server,
            "/v1/chat/completions",
            &host_of(&server),
            &headers,
            chat_req(),
        );
        let (status, _) = server.request(req).await;
        assert_eq!(status, 401);
        let req = build(
            Method::POST,
            &server,
            "/v1/chat/completions",
            &host_of(&server),
            &[
                ("content-type", "text/plain"),
                ("origin", "http://evil.example.com"),
                ("authorization", "Bearer s3cret"),
            ],
            chat_req(),
        );
        let (status, value) = server.request(req).await;
        assert_eq!(status, 200, "{value}");
    }

    /// Python: `OverHttp.test_cors_rejects_control_chars_in_requested_headers`
    /// (`test_security.py` 330-362): a requested-header list carrying a control
    /// character falls back to the default list. DEVIATION: hyper refuses the
    /// Python's four values at the header parse itself (0x00, 0x0b and 0x7f
    /// are not header value bytes for httparse, and the folded line is an
    /// invalid header name), so on the wire hyper answers its own 400 before
    /// any of this code runs; the fallback itself is proven by the opaque-byte
    /// case below, which reaches the route, and by security.rs's
    /// `cors_requested_control_char_falls_back`.
    #[tokio::test]
    async fn cors_rejects_control_chars_in_requested_headers() {
        let server = bare(|cfg| {
            cfg.cors_origins = words(&["https://chat.example.com"]);
        })
        .await;
        for bad in [
            b"X-Foo\x00Bar".to_vec(),
            b"X-Foo\x0bBar".to_vec(),
            b"X-Foo\x7fBar".to_vec(),
            b"X-Foo\r\n X-Bar".to_vec(),
        ] {
            let mut head = Vec::new();
            head.extend_from_slice(b"OPTIONS /v1/chat/completions HTTP/1.1\r\nOrigin: https://chat.example.com\r\nAccess-Control-Request-Headers: ");
            head.extend_from_slice(&bad);
            head.extend_from_slice(b"\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
            let (status, data) = send_raw(port_of(&server), &head, b"", false).await;
            // hyper itself answers before the route does (see the comment).
            assert_eq!(status, 400, "{bad:?}: {:?}", String::from_utf8_lossy(&data));
        }
        // An opaque byte (0x80 and above) is a valid header value on the wire
        // and outside `_CORS_HEADER_RE`: the route answers the default list,
        // not the requested one. DEVIATION: hyper writes header names in
        // lower case on the wire, where the Python's `send_header` keeps the
        // case it was given, so the check is case-insensitive.
        let mut head = Vec::new();
        head.extend_from_slice(b"OPTIONS /v1/chat/completions HTTP/1.1\r\nOrigin: https://chat.example.com\r\nAccess-Control-Request-Headers: X-Foo \xc3\xa9Bar\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        let (status, data) = send_raw(port_of(&server), &head, b"", false).await;
        assert_eq!(status, 204, "{:?}", String::from_utf8_lossy(&data));
        let text = String::from_utf8_lossy(&data).to_lowercase();
        assert!(
            text.contains("access-control-allow-headers: authorization, content-type"),
            "{text}"
        );
        assert!(!text.contains("x-foo"), "{text}");
    }

    // --- The key over HTTP (`test_security.py` ApiKeyForms) ----------------

    /// Python: `ApiKeyForms.test_a_utf8_key_over_http`
    /// (`test_security.py` 490-509): the key outside ASCII arrives as UTF-8
    /// bytes ("as curl and the web app send") and matches; a wrong key is
    /// refused. Plus the Latin-1 form of a Latin-1-encodable key - the bytes
    /// http.server hands the handler as they are, which `to_str` refuses:
    /// this is the case that pins the raw-byte comparison (a `check_auth`
    /// back to `==` on `to_str` answers 401 here).
    #[tokio::test]
    async fn a_utf8_key_over_http() {
        let server = bare(|cfg| {
            cfg.api_key = "ключ".to_string();
        })
        .await;
        let port = port_of(&server);
        // "Bearer ключ" as UTF-8 bytes, as curl and the web app send it.
        let mut head = b"GET /v1/models HTTP/1.1\r\nAuthorization: Bearer ".to_vec();
        head.extend_from_slice("ключ".as_bytes());
        head.extend_from_slice(b"\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        let (status, data) = send_raw(port, &head, b"", false).await;
        assert_eq!(status, 200, "{:?}", String::from_utf8_lossy(&data));
        // "Bearer ???" - the wrong key.
        let head =
            b"GET /v1/models HTTP/1.1\r\nAuthorization: Bearer ???\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
                .to_vec();
        let (status, _) = send_raw(port, &head, b"", false).await;
        assert_eq!(status, 401);
        // The Latin-1 form of "clé": the bytes `to_str` refuses.
        let latin1 = bare(|cfg| {
            cfg.api_key = "clé".to_string();
        })
        .await;
        let mut head = b"GET /v1/models HTTP/1.1\r\nAuthorization: Bearer ".to_vec();
        head.extend_from_slice(b"cl\xe9");
        head.extend_from_slice(b"\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
        let (status, data) = send_raw(port_of(&latin1), &head, b"", false).await;
        assert_eq!(status, 200, "{:?}", String::from_utf8_lossy(&data));
    }

    // --- CORS (test_server.py) --------------------------------------------

    /// Python: `Cors.test_cors_is_off_by_default` (`test_server.py`
    /// 2730-2736): OPTIONS is answered, but without `cors_origins` no page of
    /// another origin is let in.
    #[tokio::test]
    async fn cors_is_off_by_default() {
        let server = bare(|_| {}).await;
        let response = server
            .response(preflight(&server, "/v1/chat/completions", "https://chat.example.com"))
            .await;
        assert_eq!(response.status(), StatusCode::NO_CONTENT);
        assert!(response.headers().get("access-control-allow-origin").is_none());
        let req = build(
            Method::GET,
            &server,
            "/health",
            &host_of(&server),
            &[("origin", "https://chat.example.com")],
            Vec::new(),
        );
        let response = server.response(req).await;
        assert!(response.headers().get("access-control-allow-origin").is_none());
    }

    /// Python: `Cors.test_cors_for_the_configured_origins_on_the_api_only`
    /// (`test_server.py` 2738-2760): the configured origin is let in on the
    /// API only - the preflight, a normal API answer - and never on the
    /// server's own controls; `"*"` allows every page.
    #[tokio::test]
    async fn cors_for_the_configured_origins_on_the_api_only() {
        let server = bare(|cfg| {
            cfg.cors_origins = words(&["https://chat.example.com"]);
        })
        .await;
        let response = server
            .response(preflight(&server, "/v1/chat/completions", "https://chat.example.com"))
            .await;
        assert_preflight_answer(&response, "https://chat.example.com");
        assert!(response
            .headers()
            .get("access-control-allow-methods")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|methods| methods.contains("OPTIONS")));
        assert!(response
            .headers()
            .get("access-control-allow-headers")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|headers| headers.contains("authorization")));
        // an unlisted origin is let in nowhere
        let response = server
            .response(preflight(&server, "/v1/chat/completions", "https://evil.example.com"))
            .await;
        assert!(response.headers().get("access-control-allow-origin").is_none());
        // never on the server's own controls (/unload, ...)
        let response = server
            .response(preflight(&server, "/unload", "https://chat.example.com"))
            .await;
        assert!(response.headers().get("access-control-allow-origin").is_none());
        // a normal API answer carries them too
        let req = build(
            Method::GET,
            &server,
            "/v1/models",
            &host_of(&server),
            &[("origin", "https://chat.example.com")],
            Vec::new(),
        );
        let response = server.response(req).await;
        assert_eq!(
            response
                .headers()
                .get("access-control-allow-origin")
                .and_then(|v| v.to_str().ok()),
            Some("https://chat.example.com")
        );
        // "*" allows every page
        let wildcard = bare(|cfg| {
            cfg.cors_origins = words(&["*"]);
        })
        .await;
        let response = wildcard
            .response(preflight(&wildcard, "/v1/messages", "https://any.example.com"))
            .await;
        assert_eq!(
            response
                .headers()
                .get("access-control-allow-origin")
                .and_then(|v| v.to_str().ok()),
            Some("*")
        );
    }

    /// Python: `do_OPTIONS`'s own rule (`serve/handler.py` 410-413):
    /// "preflights carry no credentials, so no API key check" - a preflight
    /// to a keyed server is answered, not refused with the 401.
    #[tokio::test]
    async fn a_preflight_to_a_keyed_server_is_answered() {
        let server = bare(|cfg| {
            cfg.api_key = "s3cret".to_string();
            cfg.cors_origins = words(&["https://chat.example.com"]);
        })
        .await;
        let response = server
            .response(preflight(&server, "/v1/chat/completions", "https://chat.example.com"))
            .await;
        assert_preflight_answer(&response, "https://chat.example.com");
    }

    // --- The chat body (test_chunked_body.py, on /v1/chat/completions) ----

    /// Python: `ChunkedBody.test_a_chunked_chat_request_is_read`
    /// (`test_chunked_body.py` 63-66): a chunked chat request is read.
    #[tokio::test]
    async fn a_chunked_chat_request_is_read() {
        let server = raised_with(|_| {}).await;
        let (status, data) = chat_raw(
            port_of(&server),
            b"Transfer-Encoding: chunked\r\n",
            &chunked(&chat_req()),
            false,
        )
        .await;
        assert_eq!(status, 200, "{:?}", String::from_utf8_lossy(&data));
        assert!(
            json_payload(&data)["choices"].is_array(),
            "{:?}",
            String::from_utf8_lossy(&data)
        );
    }

    /// Python: `ChunkedBody.test_chunked_wins_over_content_length`
    /// (`test_chunked_body.py` 68-71): `Transfer-Encoding: chunked` wins over a
    /// `Content-Length`, trailers and all.
    #[tokio::test]
    async fn chunked_wins_over_content_length() {
        let server = raised_with(|_| {}).await;
        let extra = b"Transfer-Encoding: chunked\r\nContent-Length: 3\r\n";
        let body = chunked_with(&chat_req(), 7, b"X-Trailer: 1\r\n");
        let (status, data) = chat_raw(port_of(&server), extra, &body, false).await;
        assert_eq!(status, 200, "{:?}", String::from_utf8_lossy(&data));
    }

    /// Python: `ChunkedBody.test_a_content_length_request_is_unchanged`
    /// (`test_chunked_body.py` 73-75): a plain `Content-Length` request reads
    /// as before.
    #[tokio::test]
    async fn a_content_length_request_is_unchanged() {
        let server = raised_with(|_| {}).await;
        let req = chat_req();
        let extra = format!("Content-Length: {}\r\n", req.len()).into_bytes();
        let (status, data) = chat_raw(port_of(&server), &extra, &req, false).await;
        assert_eq!(status, 200, "{:?}", String::from_utf8_lossy(&data));
        assert!(json_payload(&data)["choices"].is_array());
    }

    /// Python: `ChunkedBody.test_a_short_content_length_body_is_rejected_even_when_it_is_valid_json`
    /// (`test_chunked_body.py` 77-80): a body that ends before its announced
    /// length is the 400 - even valid JSON. hyper enforces the framing, so
    /// the truncated stream is the `Err` the reader answers.
    #[tokio::test]
    async fn a_short_content_length_body_is_rejected_even_when_it_is_valid_json() {
        let server = raised_with(|_| {}).await;
        let req = chat_req();
        let extra = format!("Content-Length: {}\r\n", req.len() + 10).into_bytes();
        // the body is cut short: the write side closes, as Python's `send`
        // does, so hyper learns the body ended and errors it.
        let (status, data) = chat_raw(port_of(&server), &extra, &req, true).await;
        assert_eq!(status, 400, "{:?}", String::from_utf8_lossy(&data));
        let body = json_payload(&data);
        assert!(
            body["error"]["message"]
                .as_str()
                .is_some_and(|message| message.contains("Content-Length")),
            "{body}"
        );
    }

    /// Python: `ChunkedBody.test_chunked_trailers_require_a_blank_line_within_the_limit`
    /// (`test_chunked_body.py` 82-89): the trailers need a blank line within
    /// the limit. DEVIATION: hyper's own trailer limit is 100 fields (16 KiB,
    /// `hyper`'s `DEFAULT_MAX_HEADERS`), above the Python's 64, so 65 trailers
    /// that the Python refuses as incomplete it decodes and the route answers
    /// 200; the two cases that cut the body short (no blank line, EOF) are
    /// hyper's own unreadable body and answer the 400.
    #[tokio::test]
    async fn chunked_trailers_require_a_blank_line_within_the_limit() {
        let server = raised_with(|_| {}).await;
        let port = port_of(&server);
        let base = chunked(&chat_req());
        let head = base[..base.len() - 2].to_vec();
        let mut trailers_65 = b"X-Trailer: 1\r\n".repeat(65);
        trailers_65.extend_from_slice(b"\r\n");
        let mut trailers_64 = b"X-Trailer: 1\r\n".repeat(64);
        trailers_64.extend_from_slice(b"\r\n");
        for (trailers, want, shut) in [
            (b"X-Trailer: 1\r\n".to_vec(), 400, true),
            (Vec::new(), 400, true),
            (trailers_65, 200, false),
            (trailers_64, 200, false),
        ] {
            let mut body = head.clone();
            body.extend_from_slice(&trailers);
            let (status, data) = chat_raw(port, b"Transfer-Encoding: chunked\r\n", &body, shut).await;
            assert_eq!(
                status,
                want,
                "trailers {:?}: {:?}",
                trailers,
                String::from_utf8_lossy(&data)
            );
        }
    }

    /// Python: `ChunkedBody.test_a_bad_chunk_size_is_a_400`
    /// (`test_chunked_body.py` 99-102): a chunk size that is not hex is the
    /// 400 naming the chunk. hyper's decoder refuses it as an unreadable
    /// body, and the reader's 400 carries the Python's sentence.
    #[tokio::test]
    async fn a_bad_chunk_size_is_a_400() {
        let server = raised_with(|_| {}).await;
        let body = b"zz\r\n{}\r\n0\r\n\r\n".to_vec();
        let (status, data) = chat_raw(port_of(&server), b"Transfer-Encoding: chunked\r\n", &body, false).await;
        assert_eq!(status, 400, "{:?}", String::from_utf8_lossy(&data));
        let payload = json_payload(&data);
        assert!(
            payload["error"]["message"]
                .as_str()
                .is_some_and(|message| message.contains("chunk")),
            "{payload}"
        );
    }

    /// Python: `ChunkedBody.test_a_truncated_chunked_body_is_a_400`
    /// (`test_chunked_body.py` 104-106): a chunked body cut short is the 400.
    /// (The Python's sentence there is "the chunked request body ended
    /// early"; hyper's `Err` is one body for both, and the reader answers the
    /// 400 of item 5.)
    #[tokio::test]
    async fn a_truncated_chunked_body_is_a_400() {
        let server = raised_with(|_| {}).await;
        let (status, data) = chat_raw(port_of(&server), b"Transfer-Encoding: chunked\r\n", b"10\r\n{}", true).await;
        assert_eq!(status, 400, "{:?}", String::from_utf8_lossy(&data));
    }

    /// Python: `ChunkedBody.test_an_oversized_chunked_body_is_a_413_and_is_never_allocated`
    /// (`test_chunked_body.py` 108-117): past the cap, the 413. DEVIATION: the
    /// Python checks an announced chunk size before reading it, so a 4 GiB
    /// announcement is a 413 with nothing allocated; hyper waits for the
    /// announced bytes, and a cut-short one is its unreadable body - the 400
    /// of item 5. The bytes that do arrive are counted against the cap and
    /// answer the 413.
    #[tokio::test]
    async fn an_oversized_chunked_body_is_a_413_and_is_never_allocated() {
        let server = raised_with(|cfg| {
            cfg.max_payload = 1000;
        })
        .await;
        let port = port_of(&server);
        // announces 4 GiB and sends nothing: hyper's unreadable body, and the
        // write side closes so hyper learns it.
        let (status, data) = chat_raw(port, b"Transfer-Encoding: chunked\r\n", b"FFFFFFFF\r\n", true).await;
        assert_eq!(status, 400, "{:?}", String::from_utf8_lossy(&data));
        // 3000 bytes in chunks of 500: past the cap of 1000. The Python
        // asserts the status alone here; the 413's sentence names the cap the
        // streaming reader counts against (see `body_too_large`).
        let body = chunked_with(&b"x".repeat(3000), 500, b"");
        let (status, data) = chat_raw(port, b"Transfer-Encoding: chunked\r\n", &body, false).await;
        assert_eq!(status, 413, "{:?}", String::from_utf8_lossy(&data));
    }

    /// Python: `ChunkedBody.test_an_oversized_content_length_body_is_a_413`
    /// (`test_chunked_body.py` 119-126): an announced `Content-Length` above
    /// the cap is the 413 before a byte is read.
    #[tokio::test]
    async fn an_oversized_content_length_body_is_a_413() {
        let server = raised_with(|cfg| {
            cfg.max_payload = 1000;
        })
        .await;
        let (status, data) = chat_raw(port_of(&server), b"Content-Length: 5000\r\n", b"{}", true).await;
        assert_eq!(status, 413, "{:?}", String::from_utf8_lossy(&data));
        let payload = json_payload(&data);
        assert_eq!(
            payload["error"]["message"], "the request body is larger than 0 KiB",
            "{payload}"
        );
    }

    /// Python: `ChunkedBody.test_the_body_cap_defaults_to_256_mib_and_the_413_names_a_custom_one`
    /// (`test_chunked_body.py` 128-137): the cap defaults to 256 MiB, and the
    /// 413 names the cap the server actually runs under.
    #[tokio::test]
    async fn the_body_cap_defaults_to_256_mib_and_the_413_names_a_custom_one() {
        assert_eq!(super::super::ServerConfig::default().max_payload, 256 << 20);
        let server = raised_with(|cfg| {
            cfg.max_payload = 3 << 20;
        })
        .await;
        let (status, data) = chat_raw(port_of(&server), b"Content-Length: 4194304\r\n", b"{}", true).await;
        assert_eq!(status, 413, "{:?}", String::from_utf8_lossy(&data));
        let payload = json_payload(&data);
        assert!(
            payload["error"]["message"]
                .as_str()
                .is_some_and(|message| message.contains("larger than 3 MiB")),
            "{payload}"
        );
        // The streamed 413 names the cap the server runs under too: a chunked
        // body of 3 MiB + 1 byte, past the cap, sent in 64 KiB chunks.
        let big = vec![b'x'; (3 << 20) + 1];
        let (status, data) = chat_raw(
            port_of(&server),
            b"Transfer-Encoding: chunked\r\n",
            &chunked_with(&big, 64 << 10, b""),
            false,
        )
        .await;
        assert_eq!(status, 413, "{:?}", String::from_utf8_lossy(&data));
        let payload = json_payload(&data);
        assert!(
            payload["error"]["message"]
                .as_str()
                .is_some_and(|message| message.contains("larger than 3 MiB")),
            "{payload}"
        );
    }

    /// The default cap's 413 names it: a `Content-Length` one byte over the
    /// default 256 MiB, with no body sent, is the 413 before a byte is read.
    #[tokio::test]
    async fn the_default_cap_is_named_256_mib() {
        let server = raised_with(|_| {}).await;
        let (status, data) = chat_raw(port_of(&server), b"Content-Length: 268435457\r\n", b"", true).await;
        assert_eq!(status, 413, "{:?}", String::from_utf8_lossy(&data));
        let payload = json_payload(&data);
        assert_eq!(
            payload["error"]["message"], "the request body is larger than 256 MiB",
            "{payload}"
        );
    }

    /// Python: `ChunkedBody.test_a_bad_content_length_is_a_400`
    /// (`test_chunked_body.py` 139-143): a `Content-Length` that is not a
    /// number. DEVIATION: hyper itself refuses these at the header parse with
    /// its own 400 (the Python's `invalid Content-Length` sentence never
    /// reaches the wire); the status is the Python's.
    #[tokio::test]
    async fn a_bad_content_length_is_a_400() {
        let server = raised_with(|_| {}).await;
        for value in [b"abc".to_vec(), b"-5".to_vec()] {
            let mut extra = b"Content-Length: ".to_vec();
            extra.extend_from_slice(&value);
            extra.extend_from_slice(b"\r\n");
            let (status, data) = chat_raw(port_of(&server), &extra, b"{}", false).await;
            assert_eq!(status, 400, "{value:?}: {:?}", String::from_utf8_lossy(&data));
        }
    }
}
