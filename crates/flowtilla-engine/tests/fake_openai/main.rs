// Self-tests of the scripted fake, the fixture format and the fixtures.
#![allow(clippy::unwrap_used, clippy::expect_used)]

mod fake;

use fake::{check_header, fixture, sse_steps, start, Route, Step};
use std::fs;
use std::io::{ErrorKind, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

fn connect(port: u16, request: &str, read_timeout: Duration) -> TcpStream {
    let mut s = TcpStream::connect(("127.0.0.1", port)).expect("connect");
    s.set_read_timeout(Some(read_timeout)).expect("read timeout");
    s.write_all(request.as_bytes()).expect("write");
    s.flush().expect("flush");
    s
}

fn read_byte(s: &mut TcpStream) -> Result<Option<u8>, std::io::Error> {
    let mut b = [0u8; 1];
    match s.read(&mut b) {
        Ok(0) => Ok(None),
        Ok(_) => Ok(Some(b[0])),
        Err(e) => Err(e),
    }
}

fn read_line(s: &mut TcpStream) -> Result<Option<String>, std::io::Error> {
    let mut out: Vec<u8> = Vec::new();
    loop {
        match read_byte(s)? {
            None => {
                return Ok(if out.is_empty() {
                    None
                } else {
                    Some(String::from_utf8_lossy(&out).into_owned())
                });
            }
            Some(b'\n') => return Ok(Some(String::from_utf8_lossy(&out).into_owned())),
            Some(b'\r') => {}
            Some(b) => out.push(b),
        }
    }
}

fn read_status(s: &mut TcpStream) -> u16 {
    read_status_and_body(s).0
}

fn read_status_and_body(s: &mut TcpStream) -> (u16, Vec<u8>) {
    let line = read_line(s).expect("status line").expect("status line present");
    let code: u16 = line
        .split(' ')
        .nth(1)
        .expect("status code")
        .parse()
        .expect("numeric status");
    let mut len = 0usize;
    loop {
        let header = read_line(s).expect("header line").expect("header end");
        if header.is_empty() {
            break;
        }
        if let Some((n, v)) = header.split_once(':') {
            if n.trim().eq_ignore_ascii_case("content-length") {
                len = v.trim().parse().expect("numeric content-length");
            }
        }
    }
    let mut body = vec![0u8; len];
    s.read_exact(&mut body).expect("response body");
    (code, body)
}

fn read_chunk(s: &mut TcpStream) -> Result<Option<Vec<u8>>, std::io::Error> {
    let Some(line) = read_line(s)? else {
        return Ok(None);
    };
    let size = usize::from_str_radix(line.trim(), 16).map_err(|e| std::io::Error::new(ErrorKind::InvalidData, e))?;
    if size == 0 {
        let _ = read_line(s)?;
        return Ok(None);
    }
    let mut out = Vec::with_capacity(size);
    while out.len() < size {
        match read_byte(s)? {
            Some(b) => out.push(b),
            None => return Err(std::io::Error::new(ErrorKind::UnexpectedEof, "mid-chunk EOF")),
        }
    }
    let _ = read_line(s)?;
    Ok(Some(out))
}

fn read_all_chunked(s: &mut TcpStream) -> Vec<u8> {
    let mut body = Vec::new();
    while let Some(chunk) = read_chunk(s).expect("chunked body") {
        body.extend_from_slice(&chunk);
    }
    body
}

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/openai_child")
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).expect("read dir") {
        let path = entry.expect("dir entry").path();
        if path.is_dir() {
            walk(&path, out);
        } else {
            out.push(path);
        }
    }
}

#[test]
fn every_fixture_loads_and_carries_the_header() {
    let root = fixture_dir();
    let mut files = Vec::new();
    walk(&root, &mut files);
    files.sort();
    let mut loaded = 0;
    for path in files {
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or_default();
        let rel = path.strip_prefix(&root).expect("relative").display().to_string();
        if ext == "md" {
            continue;
        }
        assert!(ext == "resp" || ext == "sse", "unexpected file {rel}");
        let raw = fs::read(&path).expect("read fixture");
        let text = String::from_utf8_lossy(&raw).into_owned();
        let mut lines = text.lines();
        assert_eq!(
            lines.next().unwrap_or_default(),
            "# unverified: from docs/code",
            "{rel} first line"
        );
        let second = lines.next().unwrap_or_default().to_owned();
        assert!(second.starts_with("# source: "), "{rel} second line: {second}");
        let resp = fixture(&rel);
        assert!((100..600).contains(&resp.status), "{rel} status {}", resp.status);
        loaded += 1;
    }
    assert!(loaded >= 20, "fixtures loaded: {loaded}");
}

#[test]
fn header_check_requires_the_two_annotation_lines() {
    assert!(check_header("# unverified: from docs/code\n# source: x\n").is_ok());
    assert!(check_header("# whatever\n# source: x\n").is_err());
    assert!(check_header("# unverified: from docs/code\n# sources: x\n").is_err());
    assert!(check_header("status: 200\n\n").is_err());
    assert!(check_header("").is_err());
}

#[test]
fn health_answers_loading_twice_then_ok() {
    let loading = vec![Step::Send(fixture("llama_server/health_loading.resp"))];
    let ok = vec![Step::Send(fixture("llama_server/health_ok.resp"))];
    let f = start(vec![Route::get("/health", vec![loading.clone(), loading, ok])]);
    let mut c = connect(
        f.port,
        "GET /health HTTP/1.1\r\nHost: fake\r\n\r\n",
        Duration::from_secs(2),
    );
    assert_eq!(read_status(&mut c), 503);
    c.write_all(b"GET /health HTTP/1.1\r\nHost: fake\r\n\r\n")
        .expect("second request");
    c.flush().expect("flush second");
    assert_eq!(read_status(&mut c), 503);
    c.write_all(b"GET /health HTTP/1.1\r\nHost: fake\r\n\r\n")
        .expect("third request");
    c.flush().expect("flush third");
    assert_eq!(read_status(&mut c), 200);
}

#[test]
fn sse_route_replays_every_event_in_order() {
    let resp = fixture("llama_server/chat_stream_ok.sse");
    let f = start(vec![Route::post("/v1/chat/completions", vec![sse_steps(&resp)])]);
    let mut c = connect(
        f.port,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: fake\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
        Duration::from_secs(5),
    );
    assert_eq!(read_status(&mut c), 200);
    let body = read_all_chunked(&mut c);
    assert_eq!(body, resp.body, "the replayed stream is the fixture body");
    assert!(
        String::from_utf8_lossy(&body).contains("data: [DONE]\n\n"),
        "the stream ends with [DONE]"
    );
    assert!(
        read_line(&mut c).expect("eof check").is_none(),
        "the connection ends after the terminating chunk"
    );
}

#[test]
fn sse_error_mid_stream_arrives_after_the_content() {
    let resp = fixture("vllm/chat_stream_error_mid.sse");
    let f = start(vec![Route::post("/v1/chat/completions", vec![sse_steps(&resp)])]);
    let mut c = connect(
        f.port,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: fake\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
        Duration::from_secs(5),
    );
    assert_eq!(read_status(&mut c), 200);
    let body = String::from_utf8(read_all_chunked(&mut c)).expect("utf8 stream");
    let content = body.find("chatcmpl-1").expect("the first content chunk");
    let error = body.find("BadRequestError").expect("the error event");
    assert!(content < error, "content chunks arrive before the error");
    assert_eq!(body, String::from_utf8_lossy(&resp.body), "replayed stream");
}

#[test]
fn stall_leaves_the_client_reading_nothing() {
    let steps = vec![
        Step::SseHead(200),
        Step::Chunk(b"data: {\"n\":1}\n\n".to_vec()),
        Step::Stall(Duration::from_secs(2)),
        Step::Chunk(b"data: {\"n\":2}\n\n".to_vec()),
    ];
    let f = start(vec![Route::post("/x", vec![steps])]);
    let mut c = connect(
        f.port,
        "POST /x HTTP/1.1\r\nHost: fake\r\nContent-Length: 2\r\n\r\n{}",
        Duration::from_millis(300),
    );
    assert_eq!(read_status(&mut c), 200);
    let first = read_chunk(&mut c).expect("first chunk").expect("a first chunk arrives");
    assert_eq!(String::from_utf8_lossy(&first), "data: {\"n\":1}\n\n");
    let started = Instant::now();
    let Err(e) = read_chunk(&mut c) else {
        panic!("the second chunk arrived during the stall");
    };
    assert!(
        matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut),
        "not a timeout: {e}"
    );
    let waited = started.elapsed();
    assert!(waited >= Duration::from_millis(250), "gave up too early: {waited:?}");
    assert!(
        waited < Duration::from_secs(1),
        "the read timeout never fired: {waited:?}"
    );
}

#[test]
fn a_second_client_is_served_while_a_stream_stalls() {
    let steps = vec![
        Step::SseHead(200),
        Step::Chunk(b"data: {\"n\":1}\n\n".to_vec()),
        Step::Stall(Duration::from_secs(3)),
        Step::Chunk(b"data: {\"n\":2}\n\n".to_vec()),
    ];
    let f = start(vec![
        Route::post("/v1/chat/completions", vec![steps]),
        Route::get("/health", vec![vec![Step::Send(fixture("vllm/health_ok.resp"))]]),
    ]);
    let mut a = connect(
        f.port,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: fake\r\nContent-Length: 2\r\n\r\n{}",
        Duration::from_secs(5),
    );
    assert_eq!(read_status(&mut a), 200);
    let first = read_chunk(&mut a).expect("first chunk").expect("a first chunk arrives");
    assert_eq!(String::from_utf8_lossy(&first), "data: {\"n\":1}\n\n");
    let mut b = connect(
        f.port,
        "GET /health HTTP/1.1\r\nHost: fake\r\nConnection: close\r\n\r\n",
        Duration::from_secs(1),
    );
    assert_eq!(
        read_status(&mut b),
        200,
        "client B must get its health response within 1 s while client A's stream stalls"
    );
}

#[test]
fn close_disconnects_without_the_terminating_chunk() {
    let steps = vec![
        Step::SseHead(200),
        Step::Chunk(b"data: {\"n\":1}\n\n".to_vec()),
        Step::Close,
    ];
    let f = start(vec![Route::post("/x", vec![steps])]);
    let mut c = connect(
        f.port,
        "POST /x HTTP/1.1\r\nHost: fake\r\nContent-Length: 2\r\n\r\n{}",
        Duration::from_secs(2),
    );
    assert_eq!(read_status(&mut c), 200);
    let first = read_chunk(&mut c).expect("first chunk").expect("a first chunk arrives");
    assert_eq!(String::from_utf8_lossy(&first), "data: {\"n\":1}\n\n");
    let mut buf = [0u8; 64];
    let n = c.read(&mut buf).expect("read after the disconnect");
    assert_eq!(n, 0, "EOF, and never a terminating 0\\r\\n\\r\\n chunk");
}

#[test]
fn a_post_body_is_recorded() {
    let f = start(vec![Route::post(
        "/v1/models",
        vec![vec![Step::Send(fixture("vllm/models.resp"))]],
    )]);
    let mut c = connect(
        f.port,
        "POST /v1/models HTTP/1.1\r\nHost: fake\r\nContent-Length: 9\r\nConnection: close\r\n\r\n{\"a\":\"b\"}",
        Duration::from_secs(2),
    );
    assert_eq!(read_status(&mut c), 200);
    let seen = f.requests();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].method, "POST");
    assert_eq!(seen[0].path, "/v1/models");
    assert_eq!(seen[0].body, br#"{"a":"b"}"#);
}

#[test]
fn an_unknown_path_answers_404() {
    let f = start(vec![Route::get(
        "/health",
        vec![vec![Step::Send(fixture("vllm/health_ok.resp"))]],
    )]);
    let mut c = connect(
        f.port,
        "GET /nope HTTP/1.1\r\nHost: fake\r\nConnection: close\r\n\r\n",
        Duration::from_secs(2),
    );
    let (code, body) = read_status_and_body(&mut c);
    assert_eq!(code, 404);
    assert_eq!(String::from_utf8_lossy(&body), "{\"error\":\"not found\"}");
}

#[test]
fn dropping_the_fake_frees_the_port() {
    let f = start(vec![]);
    let port = f.port;
    drop(TcpStream::connect(("127.0.0.1", port)).expect("the fake listens before the drop"));
    let started = Instant::now();
    drop(f);
    loop {
        let Ok(_) = TcpStream::connect(("127.0.0.1", port)) else {
            break;
        };
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "the port is still taken 2 s after the drop"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}
