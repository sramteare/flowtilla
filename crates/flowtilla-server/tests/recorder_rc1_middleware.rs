//! The RC1b capture middleware over HTTP: the layer that records a request
//! without changing it, driven through the real app on loopback (the `TestServer`
//! and axum's tower `oneshot`; reqwest is banned here). The one test that needs a
//! client that really leaves drops the response body, and the framing test reads
//! the wire over a raw socket - the only place `Content-Length` vs chunked is
//! decided (hyper's connection layer, not the app).
//!
//! These prove the recorder's end of the contract: a v1 record per request with
//! the request's bytes and headers, the answer's status, headers and chunks and
//! their ms-since-receipt, `error: null` for an answer that ended and
//! `"client disconnected"` for one that did not; concurrent answers never
//! interleave a line; a body or answer past `record_cap` is cut and flagged; and
//! the whole point: the answer on the wire is byte-for-byte what the unwrapped
//! app would send, a JSON answer keeping its `Content-Length` and a stream
//! keeping its chunking.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::fake_api::Gate;
use flowtilla_router::api::ReplicaBackend;
use flowtilla_server::recorder::record::{is_hop_by_hop, REDACTED};
use flowtilla_server::recorder::{
    Recorder, RecorderConfig, DEFAULT_MAX_BYTES, DEFAULT_RECORD_CAP, DEFAULT_RETAIN_DAYS,
};
use flowtilla_server::testing::{fake_backend, TestServer};
use serde_json::{json, Value};

/// The queue beat a case whose engine is held on a gate runs under (the chat
/// tests' `GATED_BEAT`): far longer than a resident model's grant takes to land
/// and far shorter than the 10 s default, so a gated stream commits its headers
/// on the beat without standing for it.
const GATED_BEAT: Duration = Duration::from_secs(1);

/// A scratch directory under the system temp dir, removed on drop. Every store
/// here lives inside one, outside every git checkout as the store rules require.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("flowtilla_rc1b_mw_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("the scratch dir");
        Self(dir)
    }

    fn join(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A recorder over a store in `scratch`, capped at `cap` bytes per side.
fn make_recorder(scratch: &Scratch, name: &str, cap: u64) -> Arc<Recorder> {
    let config = RecorderConfig {
        store: scratch.join(name),
        retain_days: DEFAULT_RETAIN_DAYS,
        max_bytes: DEFAULT_MAX_BYTES,
        record_cap: usize::try_from(cap).expect("the cap fits in a usize"),
    };
    Arc::new(Recorder::new(config).expect("the recorder starts"))
}

/// Every record line in the store, as JSON, in file then line order.
fn read_records(recorder: &Recorder) -> Vec<Value> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(recorder.store_path())
        .expect("the store reads")
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.extension().is_some_and(|ext| ext == "jsonl"))
        .collect();
    files.sort();
    let mut records = Vec::new();
    for file in files {
        let text = std::fs::read_to_string(&file).expect("the day file reads");
        for line in text.lines().filter(|line| !line.trim().is_empty()) {
            records.push(serde_json::from_str(line).expect("every record line is JSON"));
        }
    }
    records
}

/// Wait, bounded, until `expected` records are on disk and the writer queue is
/// flushed, then read every record. A real HTTP response's record is queued
/// when hyper drops the response body, after the client has read the answer, so
/// the test polls rather than assuming the writer has already caught up.
async fn wait_for_records(recorder: &Recorder, expected: usize) -> Vec<Value> {
    for _ in 0..500 {
        if recorder.flush() {
            let records = read_records(recorder);
            if records.len() >= expected {
                return records;
            }
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("{expected} record(s) did not land in the store");
}

/// Wait, bounded, for `cond`: a record lands from the writer thread and an engine
/// answers from a spawned task, so a test reads them after a poll, not a sleep.
async fn wait_for(mut cond: impl FnMut() -> bool) -> bool {
    for _ in 0..500 {
        if cond() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    false
}

/// The port a [`TestServer`] holds on loopback (its `url`'s tail).
fn port_of(server: &TestServer) -> u16 {
    server
        .url()
        .rsplit(':')
        .next()
        .and_then(|port| port.parse().ok())
        .expect("the url carries a port")
}

/// One header's value off a record's `req_headers`/`resp_headers`, matched
/// case-insensitively: the pairs are `[[name, value], ...]`.
fn header_of(record: &Value, field: &str, name: &str) -> Option<String> {
    record[field].as_array()?.iter().find_map(|pair| {
        let pair = pair.as_array()?;
        let header = pair.first()?.as_str()?;
        let value = pair.get(1)?.as_str()?;
        header.eq_ignore_ascii_case(name).then(|| value.to_owned())
    })
}

/// The recorded answer's chunk pieces joined, in order.
fn chunks_text(record: &Value) -> String {
    record["chunks"].as_array().map_or_else(String::new, |chunks| {
        chunks
            .iter()
            .filter_map(|chunk| chunk.as_array().and_then(|pair| pair.get(1)).and_then(|v| v.as_str()))
            .collect::<Vec<_>>()
            .join("")
    })
}

/// The recorded answer's chunk timestamps (ms since receipt), in order.
fn chunk_times(record: &Value) -> Vec<f64> {
    record["chunks"].as_array().map_or_else(Vec::new, |chunks| {
        chunks
            .iter()
            .filter_map(|chunk| chunk.as_array().and_then(|pair| pair.first()).and_then(Value::as_f64))
            .collect()
    })
}

/// A raised server (engines up) recording through `recorder`.
async fn raised(recorder: Arc<Recorder>, models: &[&str], backends: Vec<Arc<dyn ReplicaBackend>>) -> TestServer {
    let server = TestServer::start_with(models, backends, move |cfg| cfg.recorder = Some(recorder))
        .await
        .expect("the server starts");
    server.raise().await.expect("the engines start");
    server
}

/// The messages every chat test sends: one user turn.
fn chat(model: &str) -> Value {
    json!({"model": model, "messages": [{"role": "user", "content": "hi"}]})
}

/// A raw `GET` with `Connection: close`: the whole response is read (the server
/// closes after it) and split into the header block and the body. The wire's one
/// honest reader - `Content-Length` and chunking are decided here, at hyper's
/// connection layer, and no in-process `oneshot` sees them.
async fn raw_get(port: u16, path: &str) -> (String, Vec<u8>) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpStream;
    let mut stream = tokio::time::timeout(Duration::from_secs(10), TcpStream::connect(("127.0.0.1", port)))
        .await
        .expect("the connect does not hang")
        .expect("the connect");
    let request = format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
    stream.write_all(request.as_bytes()).await.expect("the request writes");
    let mut buf = Vec::new();
    tokio::time::timeout(Duration::from_secs(10), stream.read_to_end(&mut buf))
        .await
        .expect("the response does not hang")
        .expect("the response reads");
    split_response(&buf)
}

/// One raw HTTP/1.1 request with `Connection: close`, reading the whole answer
/// to EOF. This is a real hyper h1 connection (not the in-process `oneshot`
/// helper), the path on which hyper drops a known-length body without polling
/// it to `Ready(None)`.
async fn raw_request(port: u16, method: &str, path: &str, extra_headers: &str, body: &str) -> (String, Vec<u8>) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpStream;
    let mut stream = tokio::time::timeout(Duration::from_secs(10), TcpStream::connect(("127.0.0.1", port)))
        .await
        .expect("the connect does not hang")
        .expect("the connect");
    let request =
        format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n{extra_headers}\r\n{body}");
    stream.write_all(request.as_bytes()).await.expect("the request writes");
    let mut buf = Vec::new();
    tokio::time::timeout(Duration::from_secs(10), stream.read_to_end(&mut buf))
        .await
        .expect("the response does not hang")
        .expect("the response reads");
    split_response(&buf)
}

/// The wire header block's pairs, names lower-cased, in wire order; the status
/// line and the terminating blank line are skipped.
fn wire_header_pairs(headers: &str) -> Vec<(String, String)> {
    headers
        .split("\r\n")
        .skip(1)
        .take_while(|line| !line.is_empty())
        .filter_map(|line| {
            let (name, value) = line.split_once(':')?;
            Some((name.trim().to_ascii_lowercase(), value.trim().to_owned()))
        })
        .collect()
}

/// Split a raw response at the end of its header block.
fn split_response(buf: &[u8]) -> (String, Vec<u8>) {
    match buf.windows(4).position(|window| window == b"\r\n\r\n") {
        Some(end) => (
            String::from_utf8_lossy(&buf[..end + 4]).to_string(),
            buf[end + 4..].to_vec(),
        ),
        None => (String::from_utf8_lossy(buf).to_string(), Vec::new()),
    }
}

/// A raw `POST` whose header block alone is read, then the socket closed - a
/// client that leaves mid-stream, which is also all a framing probe needs: the
/// `transfer-encoding` and `content-type` stand in the header block.
async fn raw_post_headers(port: u16, path: &str, body: &str) -> String {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpStream;
    let mut stream = tokio::time::timeout(Duration::from_secs(10), TcpStream::connect(("127.0.0.1", port)))
        .await
        .expect("the connect does not hang")
        .expect("the connect");
    let request = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(request.as_bytes()).await.expect("the request writes");
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        if let Some(end) = buf.windows(4).position(|window| window == b"\r\n\r\n") {
            return String::from_utf8_lossy(&buf[..end + 4]).to_string();
        }
        let read = tokio::time::timeout(Duration::from_secs(10), stream.read(&mut chunk))
            .await
            .expect("the headers do not hang")
            .expect("the headers read");
        if read == 0 {
            return String::from_utf8_lossy(&buf).to_string();
        }
        buf.extend_from_slice(&chunk[..read]);
    }
}

/// A header block's `Content-Length`, if it carries one.
fn content_length(headers: &str) -> Option<usize> {
    headers.lines().find_map(|line| {
        let (name, value) = line.split_once(':')?;
        name.eq_ignore_ascii_case("content-length")
            .then(|| value.trim().parse().ok())?
    })
}

/// Whether a header block says `Transfer-Encoding: chunked`.
fn is_chunked(headers: &str) -> bool {
    headers.lines().any(|line| {
        line.split_once(':').is_some_and(|(name, value)| {
            name.eq_ignore_ascii_case("transfer-encoding") && value.to_ascii_lowercase().contains("chunked")
        })
    })
}

// --- the record of a normal answer ------------------------------------------

/// A collected (non-streamed) chat answer: one v1 record with the request's bytes
/// and headers, the 200, the answer's headers and its single chunk, `error: null`
/// and nothing truncated - and the answer the client got is the chat completion
/// itself, unchanged.
#[tokio::test]
async fn a_collected_answer_is_recorded_whole() {
    let scratch = Scratch::new("collected");
    let recorder = make_recorder(&scratch, "store", DEFAULT_RECORD_CAP);
    let server = raised(Arc::clone(&recorder), &["A"], vec![fake_backend("A")]).await;
    let request = chat("A");
    let (status, body) = server.post("/v1/chat/completions", request).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        body["object"], "chat.completion",
        "the client still gets the answer: {body}"
    );

    assert!(recorder.flush(), "the writer is alive");
    let records = read_records(&recorder);
    assert_eq!(records.len(), 1, "exactly one record: {records:?}");
    let record = &records[0];
    assert_eq!(record["v"], 1, "{record}");
    assert_eq!(
        record["id"].as_str().map(str::len),
        Some(32),
        "the id is 32 hex: {record}"
    );
    assert!(record["start"].as_str().is_some_and(|s| s.ends_with('Z')), "{record}");
    assert_eq!(record["method"], "POST", "{record}");
    assert_eq!(record["path"], "/v1/chat/completions", "{record}");
    assert_eq!(record["status"], 200, "{record}");
    assert!(
        record["req_body"].as_str().is_some_and(|b| b.contains("\"messages\"")),
        "the request body is recorded: {record}"
    );
    assert_eq!(record["req_body_b64"], false, "{record}");
    assert_eq!(
        header_of(record, "resp_headers", "content-type").as_deref(),
        Some("application/json"),
        "{record}"
    );
    assert!(
        record["chunks"].as_array().is_some_and(|c| !c.is_empty()),
        "the answer has a chunk: {record}"
    );
    assert_eq!(record["chunks_b64"], false, "{record}");
    assert!(record["error"].is_null(), "an answer that ended has no error: {record}");
    assert_eq!(record["truncated"], false, "{record}");
    assert!(record["end_ms"].as_f64().is_some_and(|ms| ms >= 0.0), "{record}");
}

// --- the record of a stream -------------------------------------------------

/// A streamed answer: the chunks ride the record one per frame, each with its
/// ms-since-receipt, in order, ending at `[DONE]`; `error` stays null because the
/// stream ended rather than being cut.
#[tokio::test]
async fn a_stream_is_recorded_chunk_by_chunk() {
    let scratch = Scratch::new("stream");
    let recorder = make_recorder(&scratch, "store", DEFAULT_RECORD_CAP);
    let server = raised(Arc::clone(&recorder), &["A"], vec![fake_backend("A")]).await;
    let mut request = chat("A");
    request["stream"] = json!(true);
    let (status, body) = server.post("/v1/chat/completions", request).await;
    assert_eq!(status, 200, "{body}");

    assert!(recorder.flush(), "the writer is alive");
    let records = read_records(&recorder);
    assert_eq!(records.len(), 1, "{records:?}");
    let record = &records[0];
    assert_eq!(record["status"], 200, "{record}");
    let chunks = record["chunks"].as_array().expect("the chunks are an array");
    assert!(chunks.len() >= 2, "a stream records more than one chunk: {record}");
    let times = chunk_times(record);
    assert_eq!(times.len(), chunks.len(), "every chunk carries a time: {record}");
    assert!(
        times.windows(2).all(|pair| pair[0] <= pair[1]),
        "the chunk times never go backwards: {times:?}"
    );
    let text = chunks_text(record);
    assert!(text.contains("[DONE]"), "the recorded stream ends at [DONE]: {text}");
    assert!(
        text.contains("chat.completion.chunk"),
        "the frames are chat chunks: {text}"
    );
    assert_eq!(record["chunks_b64"], false, "SSE frames are text: {record}");
    assert!(record["error"].is_null(), "{record}");
}

// --- the record of an error -------------------------------------------------

/// An error answer is recorded with its status: a 404 for an unmounted POST, a
/// 405 for a GET on a POST-only route, and a 401 for a keyed server asked without
/// its key - the last with an empty request body, the gate refusing before the
/// body is read.
#[tokio::test]
async fn error_answers_are_recorded_with_their_status() {
    let scratch = Scratch::new("errors");
    let recorder = make_recorder(&scratch, "store", DEFAULT_RECORD_CAP);
    let recorder_for_server = Arc::clone(&recorder);
    let server = TestServer::start_with(&[], Vec::new(), move |cfg| cfg.recorder = Some(recorder_for_server))
        .await
        .expect("the server starts");

    // 404: an unmounted POST.
    let (status, _) = server.post("/v1/nope", json!({"model": "A"})).await;
    assert_eq!(status, 404, "an unmounted POST is the 404");
    // 405: a GET on a POST-only route.
    let (status, _) = server.get_json("/v1/chat/completions").await;
    assert_eq!(status, 405, "a GET on a POST route is the 405");

    assert!(recorder.flush(), "the writer is alive");
    let records = read_records(&recorder);
    assert_eq!(records.len(), 2, "two records: {records:?}");
    let statuses: Vec<u64> = records.iter().filter_map(|r| r["status"].as_u64()).collect();
    assert!(statuses.contains(&404), "the 404 is recorded: {statuses:?}");
    assert!(statuses.contains(&405), "the 405 is recorded: {statuses:?}");
}

/// A keyed server asked without its key: the 401 the gate answers is recorded,
/// with the request body empty - `api_gates` refuses before the handler reads the
/// body, so there is nothing to capture.
#[tokio::test]
async fn a_gate_refusal_is_recorded_with_an_empty_body() {
    let scratch = Scratch::new("gate");
    let recorder = make_recorder(&scratch, "store", DEFAULT_RECORD_CAP);
    let recorder_for_server = Arc::clone(&recorder);
    let server = TestServer::start_with(&["A"], vec![fake_backend("A")], move |cfg| {
        cfg.api_key = "s3cret".to_owned();
        cfg.recorder = Some(recorder_for_server);
    })
    .await
    .expect("the server starts");
    let (status, _) = server.post("/v1/chat/completions", chat("A")).await;
    assert_eq!(status, 401, "the keyed server refuses a keyless request");

    assert!(recorder.flush(), "the writer is alive");
    let records = read_records(&recorder);
    assert_eq!(records.len(), 1, "{records:?}");
    assert_eq!(records[0]["status"], 401, "{records:?}");
    assert_eq!(
        records[0]["req_body"], "",
        "the gate refused before the body was read: {records:?}"
    );
}

/// The wire path redacts: a keyed server asked with its key in every secret
/// spelling answers 200, and the record it files shows `<redacted>` for
/// `authorization`, `x-api-key` and `cookie` - the key's bytes appear nowhere in
/// the day file's raw text, read as bytes.
#[tokio::test]
async fn secret_headers_are_redacted_on_the_wire_path() {
    const KEY: &str = "rc1b-r2-key-7f3a";
    let scratch = Scratch::new("redaction");
    let recorder = make_recorder(&scratch, "store", DEFAULT_RECORD_CAP);
    let recorder_for_server = Arc::clone(&recorder);
    let server = TestServer::start_with(&["A"], vec![fake_backend("A")], move |cfg| {
        cfg.api_key = KEY.to_owned();
        cfg.recorder = Some(recorder_for_server);
    })
    .await
    .expect("the server starts");
    server.raise().await.expect("the engines start");
    let port = port_of(&server);

    let body = chat("A").to_string();
    let extra = format!(
        "Authorization: Bearer {KEY}\r\nx-api-key: {KEY}\r\ncookie: c={KEY}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n",
        body.len()
    );
    let (headers, _wire_body) = raw_request(port, "POST", "/v1/chat/completions", &extra, &body).await;
    assert!(
        headers.starts_with("HTTP/1.1 200"),
        "the keyed server accepts the key: {headers}"
    );

    let records = wait_for_records(&recorder, 1).await;
    let record = &records[0];
    assert_eq!(record["status"], 200, "{record}");
    for name in ["authorization", "x-api-key", "cookie"] {
        assert_eq!(
            header_of(record, "req_headers", name).as_deref(),
            Some(REDACTED),
            "{name} is redacted in the record: {record}"
        );
    }
    // The key's bytes appear nowhere in the day file's raw text.
    let mut files: Vec<PathBuf> = std::fs::read_dir(recorder.store_path())
        .expect("the store reads")
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.extension().is_some_and(|ext| ext == "jsonl"))
        .collect();
    files.sort();
    assert!(!files.is_empty(), "the store holds a day file");
    for file in files {
        let raw = std::fs::read(&file).expect("the day file reads as bytes");
        assert!(
            !raw.windows(KEY.len()).any(|window| window == KEY.as_bytes()),
            "the key leaked into {}: {}",
            file.display(),
            String::from_utf8_lossy(&raw)
        );
    }
}

/// A 5xx is recorded like any other answer: a streamed request to a server whose
/// engine is wired but never started is refused 503 before its first beat, and
/// that 503 stands in the record.
#[tokio::test]
async fn a_5xx_is_recorded() {
    let scratch = Scratch::new("5xx");
    let recorder = make_recorder(&scratch, "store", DEFAULT_RECORD_CAP);
    let recorder_for_server = Arc::clone(&recorder);
    // Wired but NOT raised: the engine is never started, so a stream is refused.
    let server = TestServer::start_with(&["A"], vec![fake_backend("A")], move |cfg| {
        cfg.recorder = Some(recorder_for_server);
    })
    .await
    .expect("the server starts");
    let mut request = chat("A");
    request["stream"] = json!(true);
    let (status, body) = server.post("/v1/chat/completions", request).await;
    assert_eq!(status, 503, "the unstarted engine refuses the stream: {body}");

    assert!(recorder.flush(), "the writer is alive");
    let records = read_records(&recorder);
    assert_eq!(records.len(), 1, "{records:?}");
    assert_eq!(records[0]["status"], 503, "{records:?}");
    assert!(records[0]["error"].is_null(), "the refusal ended cleanly: {records:?}");
}

// --- the record of a client that leaves -------------------------------------

/// A client that leaves mid-stream: the engine holds the reply on a gate, the
/// response body is dropped - what a disconnect is - and the record says
/// `"client disconnected"`, not the null of an answer that ended.
#[tokio::test]
async fn a_client_disconnect_is_recorded() {
    let gate = Gate::new();
    let backend = Arc::new(FakeBackend::builder("A").gate_generate(Arc::clone(&gate)).build());
    let scratch = Scratch::new("disconnect");
    let recorder = make_recorder(&scratch, "store", DEFAULT_RECORD_CAP);
    let recorder_for_server = Arc::clone(&recorder);
    let server = TestServer::start_with(
        &["A"],
        vec![Arc::clone(&backend) as Arc<dyn ReplicaBackend>],
        move |cfg| {
            cfg.recorder = Some(recorder_for_server);
            cfg.queue_beat = GATED_BEAT;
        },
    )
    .await
    .expect("the server starts");
    server.raise().await.expect("the engines start");

    let mut request = chat("A");
    request["stream"] = json!(true);
    let req = server.build_post("/v1/chat/completions", request.to_string().into_bytes(), &[]);
    let response = server.response(req).await;
    assert!(
        wait_for(|| backend.generating() == 1).await,
        "the request never reached the engine"
    );
    // The client leaves: dropping the response body is what a disconnect does.
    drop(response);
    gate.release();

    assert!(recorder.flush(), "the writer is alive");
    let records = read_records(&recorder);
    assert_eq!(records.len(), 1, "{records:?}");
    assert_eq!(
        records[0]["error"].as_str(),
        Some("client disconnected"),
        "a dropped stream records the disconnect: {records:?}"
    );
    assert_eq!(
        records[0]["status"], 200,
        "the headers had gone out as a stream: {records:?}"
    );
}

// --- concurrency -------------------------------------------------------------

/// Concurrent answers never interleave a line: many requests at once, one whole
/// JSON record each, every id distinct. The writer thread owns the store's append
/// path, so two answers writing at once cannot splice a partial line into another.
#[tokio::test]
async fn concurrent_answers_never_interleave_a_line() {
    let scratch = Scratch::new("concurrent");
    let recorder = make_recorder(&scratch, "store", DEFAULT_RECORD_CAP);
    let recorder_for_server = Arc::clone(&recorder);
    let server = TestServer::start_with(&[], Vec::new(), move |cfg| cfg.recorder = Some(recorder_for_server))
        .await
        .expect("the server starts");

    let count = 16;
    let mut joins = Vec::new();
    for index in 0..count {
        let driver = server.driver();
        joins.push(tokio::spawn(async move {
            driver.get_json(&format!("/health?n={index}")).await
        }));
    }
    for join in joins {
        let (status, _) = join.await.expect("the request completes");
        assert_eq!(status, 200, "every health read answers");
    }

    assert!(recorder.flush(), "the writer is alive");
    let records = read_records(&recorder);
    assert_eq!(records.len(), count, "one record per request: {}", records.len());
    let mut ids: Vec<&str> = records.iter().filter_map(|r| r["id"].as_str()).collect();
    let before = ids.len();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), before, "every record has its own id: {ids:?}");
    let paths: Vec<&str> = records.iter().filter_map(|r| r["path"].as_str()).collect();
    assert!(paths.iter().all(|path| path.starts_with("/health?n=")), "{paths:?}");
}

// --- the framing on the wire ------------------------------------------------

/// The JSON answer's framing is unchanged by the recorder: over a real socket a
/// collected answer carries `Content-Length` and never `Transfer-Encoding:
/// chunked`, byte for byte what the same server answers with no recorder at all.
#[tokio::test]
async fn the_json_framing_is_unchanged() {
    let scratch_on = Scratch::new("framing_on");
    let recorder = make_recorder(&scratch_on, "store", DEFAULT_RECORD_CAP);
    let with = TestServer::start_with(&[], Vec::new(), move |cfg| cfg.recorder = Some(recorder))
        .await
        .expect("the server with the recorder");
    let without = TestServer::start_with(&[], Vec::new(), |_| {})
        .await
        .expect("the server without");

    let (headers_on, body_on) = raw_get(port_of(&with), "/health").await;
    let (headers_off, body_off) = raw_get(port_of(&without), "/health").await;

    assert!(
        headers_on.starts_with("HTTP/1.1 200"),
        "the answer is the 200: {headers_on}"
    );
    let length_on = content_length(&headers_on);
    let length_off = content_length(&headers_off);
    assert!(
        length_on.is_some(),
        "a JSON answer carries Content-Length: {headers_on}"
    );
    assert!(!is_chunked(&headers_on), "a JSON answer is never chunked: {headers_on}");
    assert_eq!(length_on, length_off, "the recorder does not change the length");
    assert_eq!(body_on, body_off, "the recorder does not change the body");
    assert_eq!(
        length_on,
        Some(body_on.len()),
        "Content-Length is the body's length: {headers_on}"
    );
    assert!(
        serde_json::from_slice::<Value>(&body_on).is_ok(),
        "the body is the JSON answer"
    );
}

/// The stream's framing is unchanged too: over a real socket a streamed answer is
/// `Transfer-Encoding: chunked` with `Content-Type: text/event-stream` and no
/// `Content-Length` - the recorder's body wrapper delegates `size_hint`, so a
/// stream stays a stream and does not collapse to a known length.
#[tokio::test]
async fn the_stream_framing_stays_chunked() {
    let scratch = Scratch::new("framing_stream");
    let recorder = make_recorder(&scratch, "store", DEFAULT_RECORD_CAP);
    let server = raised(Arc::clone(&recorder), &["A"], vec![fake_backend("A")]).await;
    let mut request = chat("A");
    request["stream"] = json!(true);

    let headers = raw_post_headers(port_of(&server), "/v1/chat/completions", &request.to_string()).await;
    assert!(headers.starts_with("HTTP/1.1 200"), "the stream opens 200: {headers}");
    assert!(is_chunked(&headers), "a stream is chunked: {headers}");
    assert!(
        content_length(&headers).is_none(),
        "a stream carries no Content-Length: {headers}"
    );
    assert!(
        headers.to_ascii_lowercase().contains("text/event-stream"),
        "the stream is SSE: {headers}"
    );
}

// --- the cap ----------------------------------------------------------------

/// A body past `record_cap` is cut and flagged: the request's bytes stop at the
/// cap and the record says `truncated`, while the answer the client gets is the
/// route's own (here a 400 for a body that is not JSON), untouched by the cap.
#[tokio::test]
async fn a_body_past_the_cap_is_truncated() {
    let cap = 32u64;
    let scratch = Scratch::new("cap");
    let recorder = make_recorder(&scratch, "store", cap);
    let recorder_for_server = Arc::clone(&recorder);
    let server = TestServer::start_with(&[], Vec::new(), move |cfg| cfg.recorder = Some(recorder_for_server))
        .await
        .expect("the server starts");

    let req = server.build_post("/v1/chat/completions", vec![b'x'; 200], &[]);
    let (status, _) = server.request(req).await;
    assert_eq!(status, 400, "a body that is not JSON is the 400");

    assert!(recorder.flush(), "the writer is alive");
    let records = read_records(&recorder);
    assert_eq!(records.len(), 1, "{records:?}");
    let record = &records[0];
    assert_eq!(record["truncated"], true, "the cap cut the record: {record}");
    let req_body = record["req_body"].as_str().expect("the body is text");
    assert!(
        req_body.len() <= usize::try_from(cap).expect("the cap fits"),
        "the recorded body stops at the cap ({} > {cap}): {req_body:?}",
        req_body.len()
    );
    assert!(!req_body.is_empty(), "something of the body was recorded: {record}");
}

// --- real hyper connections -------------------------------------------------

/// A completed JSON answer over a real hyper h1 connection (not `oneshot`) is
/// recorded with `error: null`, the body as its chunk, and `resp_headers`
/// matching the wire headers hyper actually sent - including the implicit
/// `content-length` and `date` it adds.
#[tokio::test]
async fn a_real_http_json_answer_is_recorded_as_ended_with_sent_headers() {
    let scratch = Scratch::new("real_json");
    let recorder = make_recorder(&scratch, "store", DEFAULT_RECORD_CAP);
    let recorder_for_server = Arc::clone(&recorder);
    let server = TestServer::start_with(&[], Vec::new(), move |cfg| cfg.recorder = Some(recorder_for_server))
        .await
        .expect("the server starts");

    let (headers, body) = raw_get(port_of(&server), "/health").await;
    assert!(headers.starts_with("HTTP/1.1 200"), "the answer is the 200: {headers}");
    assert!(serde_json::from_slice::<Value>(&body).is_ok(), "the body is JSON");

    let records = wait_for_records(&recorder, 1).await;
    let record = &records[0];
    assert!(
        record["error"].is_null(),
        "a normal completed HTTP answer must record null, not a disconnect: {record}"
    );
    assert_eq!(record["status"], 200, "{record}");
    assert_eq!(
        chunks_text(record).into_bytes(),
        body,
        "the recorded chunk bytes are the wire body: {record}"
    );

    let wire = wire_header_pairs(&headers);
    assert!(
        wire.iter().any(|(name, _)| name == "date"),
        "hyper sent a date: {headers}"
    );
    assert!(
        wire.iter().any(|(name, _)| name == "content-length"),
        "hyper sent an implicit content-length: {headers}"
    );
    for (name, value) in &wire {
        if is_hop_by_hop(name) {
            continue;
        }
        // Both dates are taken a fraction apart; the value is checked for
        // presence, every other header must match the wire exactly.
        if name == "date" {
            assert!(
                header_of(record, "resp_headers", "date").is_some_and(|recorded| !recorded.is_empty()),
                "the date hyper added is recorded: {record}"
            );
        } else {
            assert_eq!(
                header_of(record, "resp_headers", name).as_deref(),
                Some(value.as_str()),
                "wire header {name}: {value} is recorded as sent: {record}"
            );
        }
    }
    assert_eq!(
        header_of(record, "resp_headers", "connection"),
        None,
        "hop-by-hop connection is dropped: {record}"
    );
    let wire_count = wire.iter().filter(|(name, _)| !is_hop_by_hop(name)).count();
    assert_eq!(
        record["resp_headers"].as_array().map(Vec::len),
        Some(wire_count),
        "the record carries every sent non-hop header and no extra one: {record}; wire: {headers}"
    );
}

/// A streamed answer read to completion over a real connection records
/// `error: null` and its chunks ending at `[DONE]`; hyper polls the stream body
/// to `Ready(None)`.
#[tokio::test]
async fn a_real_streamed_answer_is_recorded_as_ended() {
    let scratch = Scratch::new("real_stream");
    let recorder = make_recorder(&scratch, "store", DEFAULT_RECORD_CAP);
    let server = raised(Arc::clone(&recorder), &["A"], vec![fake_backend("A")]).await;
    let mut request = chat("A");
    request["stream"] = json!(true);
    let body = request.to_string();
    let extra = format!("Content-Type: application/json\r\nContent-Length: {}\r\n", body.len());
    let port = port_of(&server);

    let (headers, _wire_body) = raw_request(port, "POST", "/v1/chat/completions", &extra, &body).await;
    assert!(headers.starts_with("HTTP/1.1 200"), "the stream opens 200: {headers}");
    assert!(is_chunked(&headers), "a stream is chunked: {headers}");

    let records = wait_for_records(&recorder, 1).await;
    let record = &records[0];
    assert!(
        record["error"].is_null(),
        "a stream read to its end must record null: {record}"
    );
    assert!(
        chunks_text(record).contains("[DONE]"),
        "the recorded stream reaches [DONE]: {record}"
    );
}

/// HEAD and an OPTIONS preflight are no-body answers: hyper drops their body
/// without polling it to `Ready(None)`, yet they record ended (`error: null`)
/// with no chunks. A fresh JSON body would otherwise look like a disconnect.
#[tokio::test]
async fn head_and_preflight_are_recorded_as_ended_without_chunks() {
    let scratch = Scratch::new("real_no_body");
    let recorder = make_recorder(&scratch, "store", DEFAULT_RECORD_CAP);
    let recorder_for_server = Arc::clone(&recorder);
    let server = TestServer::start_with(&[], Vec::new(), move |cfg| cfg.recorder = Some(recorder_for_server))
        .await
        .expect("the server starts");
    let port = port_of(&server);

    let (head_headers, head_body) = raw_request(port, "HEAD", "/health", "", "").await;
    assert!(
        head_headers.starts_with("HTTP/1.1 200"),
        "HEAD /health answers 200: {head_headers}"
    );
    assert!(head_body.is_empty(), "HEAD sends no body");
    let (options_headers, options_body) = raw_request(port, "OPTIONS", "/v1/models", "", "").await;
    assert!(
        options_headers.starts_with("HTTP/1.1 204"),
        "the preflight answers 204: {options_headers}"
    );
    assert!(options_body.is_empty(), "204 sends no body");

    let records = wait_for_records(&recorder, 2).await;
    let head = records
        .iter()
        .find(|record| record["method"] == "HEAD")
        .expect("the HEAD record landed");
    assert!(head["error"].is_null(), "HEAD records as ended: {head}");
    assert_eq!(head["status"], 200, "{head}");
    assert_eq!(
        head["chunks"].as_array().map(Vec::len),
        Some(0),
        "a no-body HEAD records no chunks: {head}"
    );
    for (name, value) in wire_header_pairs(&head_headers) {
        if is_hop_by_hop(&name) {
            continue;
        }
        if name == "date" {
            assert!(header_of(head, "resp_headers", "date").is_some(), "{head}");
        } else {
            assert_eq!(
                header_of(head, "resp_headers", &name).as_deref(),
                Some(value.as_str()),
                "HEAD wire header {name} is recorded as sent: {head}"
            );
        }
    }
    let head_wire_count = wire_header_pairs(&head_headers)
        .iter()
        .filter(|(name, _)| !is_hop_by_hop(name))
        .count();
    assert_eq!(
        head["resp_headers"].as_array().map(Vec::len),
        Some(head_wire_count),
        "HEAD record headers equal the wire set: {head}; wire: {head_headers}"
    );
    let preflight = records
        .iter()
        .find(|record| record["method"] == "OPTIONS")
        .expect("the OPTIONS record landed");
    assert!(
        preflight["error"].is_null(),
        "the preflight records as ended: {preflight}"
    );
    assert_eq!(preflight["status"], 204, "{preflight}");
    assert_eq!(
        preflight["chunks"].as_array().map(Vec::len),
        Some(0),
        "a 204 preflight records no chunks: {preflight}"
    );
    for (name, value) in wire_header_pairs(&options_headers) {
        if is_hop_by_hop(&name) {
            continue;
        }
        if name == "date" {
            assert!(header_of(preflight, "resp_headers", "date").is_some(), "{preflight}");
        } else {
            assert_eq!(
                header_of(preflight, "resp_headers", &name).as_deref(),
                Some(value.as_str()),
                "OPTIONS wire header {name} is recorded as sent: {preflight}"
            );
        }
    }
    let options_wire_count = wire_header_pairs(&options_headers)
        .iter()
        .filter(|(name, _)| !is_hop_by_hop(name))
        .count();
    assert_eq!(
        preflight["resp_headers"].as_array().map(Vec::len),
        Some(options_wire_count),
        "OPTIONS record headers equal the wire set: {preflight}; wire: {options_headers}"
    );
}

/// A real client that closes its socket mid-stream leaves the response body
/// unpolled to its end; the record says `"client disconnected"` with the status
/// whose headers had gone out.
#[tokio::test]
async fn a_real_client_disconnect_mid_stream_is_recorded() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpStream;

    let gate = Gate::new();
    let backend = Arc::new(FakeBackend::builder("A").gate_generate(Arc::clone(&gate)).build());
    let scratch = Scratch::new("real_disconnect");
    let recorder = make_recorder(&scratch, "store", DEFAULT_RECORD_CAP);
    let recorder_for_server = Arc::clone(&recorder);
    let server = TestServer::start_with(
        &["A"],
        vec![Arc::clone(&backend) as Arc<dyn ReplicaBackend>],
        move |cfg| {
            cfg.recorder = Some(recorder_for_server);
            cfg.queue_beat = GATED_BEAT;
        },
    )
    .await
    .expect("the server starts");
    server.raise().await.expect("the engines start");
    let port = port_of(&server);

    let mut request = chat("A");
    request["stream"] = json!(true);
    let body = request.to_string();
    let wire = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let mut stream = tokio::time::timeout(Duration::from_secs(10), TcpStream::connect(("127.0.0.1", port)))
        .await
        .expect("the connect does not hang")
        .expect("the connect");
    stream.write_all(wire.as_bytes()).await.expect("the request writes");
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        if buf.windows(4).any(|window| window == b"\r\n\r\n") {
            break;
        }
        let read = tokio::time::timeout(Duration::from_secs(10), stream.read(&mut chunk))
            .await
            .expect("the headers do not hang")
            .expect("the headers read");
        assert!(read > 0, "the server answered headers before closing");
        buf.extend_from_slice(&chunk[..read]);
    }
    assert!(
        wait_for(|| backend.generating() == 1).await,
        "the request never reached the engine"
    );
    drop(stream);
    gate.release();

    let records = wait_for_records(&recorder, 1).await;
    assert_eq!(
        records[0]["error"].as_str(),
        Some("client disconnected"),
        "a closed socket mid-stream is a client disconnect: {records:?}"
    );
    assert_eq!(records[0]["status"], 200, "{records:?}");
}

/// A response past `record_cap` is cut and flagged in the record while the
/// client still receives the whole answer; the recorded chunks are the first
/// `cap` bytes.
#[tokio::test]
async fn a_response_past_the_cap_is_truncated_and_forwarded_whole() {
    let cap = 32u64;
    let scratch = Scratch::new("response_cap");
    let recorder = make_recorder(&scratch, "store", cap);
    let recorder_for_server = Arc::clone(&recorder);
    let server = TestServer::start_with(&[], Vec::new(), move |cfg| cfg.recorder = Some(recorder_for_server))
        .await
        .expect("the server starts");

    let (headers, body) = raw_get(port_of(&server), "/health").await;
    assert!(headers.starts_with("HTTP/1.1 200"), "{headers}");
    assert!(
        body.len() > usize::try_from(cap).expect("the cap fits"),
        "the answer is past the cap"
    );
    assert!(
        serde_json::from_slice::<Value>(&body).is_ok(),
        "the client gets the whole JSON answer"
    );

    let records = wait_for_records(&recorder, 1).await;
    let record = &records[0];
    assert_eq!(record["truncated"], true, "the cap cut the response record: {record}");
    assert_eq!(
        chunks_text(record).len(),
        usize::try_from(cap).expect("the cap fits"),
        "the recorded chunks stop at the cap: {record}"
    );
    assert!(record["error"].is_null(), "{record}");
}

/// The graceful stop drains every queued record before the process exits and
/// then closes the queue: `shutdown` waits for the writer, `flush` is refused
/// afterwards, and the store holds the record filed before it.
#[tokio::test]
async fn shutdown_drains_queued_records_and_closes_the_queue() {
    let scratch = Scratch::new("shutdown");
    let recorder = make_recorder(&scratch, "store", DEFAULT_RECORD_CAP);
    let recorder_for_server = Arc::clone(&recorder);
    let server = TestServer::start_with(&[], Vec::new(), move |cfg| cfg.recorder = Some(recorder_for_server))
        .await
        .expect("the server starts");
    let (status, _) = server.get_json("/health").await;
    assert_eq!(status, 200, "the recorded request answers");

    drop(server);
    assert!(
        recorder.shutdown(),
        "the writer drains its queue and acknowledges the stop"
    );
    assert!(recorder.is_closed(), "the recorder is closed after shutdown");
    assert!(!recorder.flush(), "a closed recorder refuses further flushes");
    let records = read_records(&recorder);
    assert_eq!(
        records.len(),
        1,
        "the queued record was written before the stop ended: {records:?}"
    );
    assert!(records[0]["error"].is_null(), "{records:?}");
}
