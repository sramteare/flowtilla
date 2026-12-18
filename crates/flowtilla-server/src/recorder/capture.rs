//! The capture middleware: the layer that records a request without changing it
//! (`RC1b`).
//!
//! Mounted outermost in [`crate::routes::app`] when a recorder is configured, it
//! wraps the request body and the response body in pass-through bodies that
//! observe the bytes as they travel and write one v1 record when the answer
//! ends. The wrapping is the whole trick, and it changes nothing the client sees:
//!
//! * **The request body** is wrapped in [`RequestCapture`], a body that forwards
//!   every frame unchanged and copies the bytes it forwards (up to the record
//!   cap) into a channel the record reads at the end. The handler reads its body
//!   exactly as before - the wrapper is invisible to it - so a gate that refuses
//!   before reading the body records what the server saw (possibly none), and a
//!   handler that reads it all records it all. A handler that reads only part
//!   before its answer ends still records the bytes it read.
//! * **The response body** is wrapped in [`ResponseCapture`], a body that
//!   forwards every frame unchanged, notes each data frame's bytes and the ms
//!   since the request was received (up to the cap), and writes the record when
//!   the stream ends (`error: null`), when the client cancels (`error: "client
//!   disconnected"`), or when the body stream itself errors (`error: "upstream:
//!   ..."`). Hyper may drop a body without polling it to `None` when the body's
//!   own `is_end_stream()` says it is complete; that drop is a normal end, not a
//!   disconnect. Forwarding is unbuffered: each frame goes out the moment it is
//!   polled, and the recorded copy is bounded by the cap.
//!
//! Both wrappers delegate `size_hint` and `is_end_stream` to the body they wrap,
//! so a JSON answer keeps its `Content-Length` and a stream keeps its chunking -
//! the framing on the wire is byte-for-byte what the unwrapped app would send.
//! The record's `resp_headers` are the headers sent on the wire: the app's
//! headers (hop-by-hop dropped, redacted) plus the `date` and implicit
//! `content-length` hyper adds when the app did not set them.
//!
//! The record is assembled and queued to [`Recorder::record`] (a bounded channel
//! send to the writer thread) when the answer ends, so no file I/O is ever on the
//! request path. Nothing here logs a body, a prompt or a key.

use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::time::Instant;

use axum::body::{Body, Bytes};
use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, HeaderValue, Method, StatusCode};
use axum::middleware::Next;
use axum::response::Response;
use http_body::{Body as HttpBody, Frame, SizeHint};

use crate::recorder::{clock, record, Recorder};

/// The error value for an answer the client abandoned before it ended.
const CLIENT_DISCONNECTED: &str = "client disconnected";

/// The capture middleware: `State<Arc<Recorder>>`, the request, the rest of the
/// app. It records the request and its answer and returns the answer unchanged.
///
/// Wired as the outermost layer of [`crate::routes::app`] when a recorder is
/// configured, so every request - generation, control, status, the web UI, and
/// the 404/405/5xx and gate refusals - is recorded, and the response it records
/// is the one the client gets (the edge layer's CORS headers included). A
/// request dropped while awaiting the app (the client left before any response
/// headers were produced) is recorded too, by [`PendingRecord`]'s drop guard.
pub(crate) async fn middleware(State(recorder): State<Arc<Recorder>>, req: Request, next: Next) -> Response {
    let t0 = Instant::now();
    let (secs, millis) = clock::now_utc();
    let start = clock::iso_ms(secs, millis);
    let day = clock::day_name(secs);
    let id = record::random_id();
    let cap = recorder.record_cap();

    let (parts, body) = req.into_parts();
    let method = parts.method.clone();
    let path = parts
        .uri
        .path_and_query()
        .map_or_else(|| parts.uri.path().to_owned(), |pq| pq.as_str().to_owned());
    let req_headers = record::redact_headers(&request_header_pairs(&parts.headers));

    // The request body's bytes travel down this channel to whichever record is
    // written first: the response's, or the pending drop guard's if the client
    // leaves before an answer exists. The sender is unbounded but only the
    // capped prefix is ever sent.
    let (req_tx, req_rx) = channel::<RequestEvent>();
    let meta = CaptureMeta {
        recorder: Arc::clone(&recorder),
        t0,
        id,
        start,
        day,
        method: method.clone(),
        path,
        req_headers,
        req_rx,
        cap,
    };
    let mut pending = PendingRecord(Some(meta));
    let request_body = Body::new(RequestCapture {
        inner: body,
        cap,
        sent: 0,
        total: 0,
        overflowed: false,
        tx: req_tx,
    });
    let response = next.run(Request::from_parts(parts, request_body)).await;

    // The answer exists: take the record out of the drop guard before it can
    // write a pre-header disconnect record.
    let Some(meta) = pending.take() else {
        return Response::new(Body::empty());
    };
    let status = response.status();
    let resp_headers = sent_response_headers(response.headers(), response.body(), &method, status);
    let no_body = response_has_no_body(&method, status);
    let (resp_parts, resp_body) = response.into_parts();
    let response_body = Body::new(ResponseCapture {
        inner: resp_body,
        meta: Some(meta),
        cap,
        pieces: Vec::new(),
        rec_len: 0,
        cap_done: false,
        finalized: false,
        status: status.as_u16(),
        resp_headers,
        no_body,
    });
    Response::from_parts(resp_parts, response_body)
}

/// One event on the request-body channel: a copied capped byte chunk, or the
/// marker that the body ran past the record cap.
enum RequestEvent {
    /// Bytes the handler read, copied up to the cap.
    Data(Vec<u8>),
    /// The body was longer than the cap (the record says `truncated`).
    Truncated,
}

/// The request body wrapper: forwards every frame unchanged, copying the bytes it
/// forwards up to the cap into the channel. `size_hint` and `is_end_stream` are
/// delegated, so the handler's read of the body is exactly the read it would make
/// of the unwrapped body.
struct RequestCapture {
    inner: Body,
    cap: usize,
    /// Bytes already sent to the record side (the cap's counter).
    sent: usize,
    /// Every byte seen, past the cap included (the truncation test is `total > cap`).
    total: usize,
    /// `true` once the truncation marker has been sent.
    overflowed: bool,
    tx: Sender<RequestEvent>,
}

impl RequestCapture {
    /// One forwarded data frame's bytes: count them, send up to the room left,
    /// and mark the record truncated once the body runs past the cap. Mirrors
    /// `recorder.py`'s request side - the body is truncated to the cap and
    /// `truncated` set when it is longer.
    fn capture(&mut self, data: &[u8]) {
        self.total = self.total.saturating_add(data.len());
        let room = self.cap.saturating_sub(self.sent);
        if room > 0 {
            let take = data.len().min(room);
            self.sent += take;
            let _ = self.tx.send(RequestEvent::Data(data[..take].to_vec()));
        }
        if self.total > self.cap && !self.overflowed {
            self.overflowed = true;
            let _ = self.tx.send(RequestEvent::Truncated);
        }
    }
}

impl HttpBody for RequestCapture {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<Frame<Bytes>, axum::Error>>> {
        let this = self.get_mut();
        match std::pin::Pin::new(&mut this.inner).poll_frame(cx) {
            std::task::Poll::Ready(Some(Ok(frame))) => match frame.into_data() {
                Ok(data) => {
                    this.capture(&data);
                    std::task::Poll::Ready(Some(Ok(Frame::data(data))))
                }
                Err(trailer) => std::task::Poll::Ready(Some(Ok(trailer))),
            },
            std::task::Poll::Ready(Some(Err(err))) => std::task::Poll::Ready(Some(Err(err))),
            std::task::Poll::Ready(None) => std::task::Poll::Ready(None),
            std::task::Poll::Pending => std::task::Poll::Pending,
        }
    }

    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }
}

/// Everything a record needs that is known when the request arrives, plus the
/// request-body channel receiver. Taken out of [`PendingRecord`] once the app
/// answers and moved into [`ResponseCapture`]; if the middleware future is
/// dropped before that, the pending guard consumes it and records a pre-header
/// disconnect.
struct CaptureMeta {
    recorder: Arc<Recorder>,
    t0: Instant,
    id: String,
    start: String,
    day: String,
    method: Method,
    path: String,
    req_headers: Vec<(String, String)>,
    req_rx: Receiver<RequestEvent>,
    cap: usize,
}

impl CaptureMeta {
    /// Assemble the v1 record and queue it, draining the request-body channel. A
    /// record is written once: the guard takes this meta when the response exists
    /// and the capture owns it after that.
    fn record(
        self,
        status: Option<u16>,
        resp_headers: Vec<(String, String)>,
        pieces: &[(f64, Vec<u8>)],
        response_truncated: bool,
        error: Option<String>,
    ) {
        let mut req_body = Vec::new();
        let mut req_truncated = false;
        for event in self.req_rx.try_iter() {
            match event {
                RequestEvent::Data(chunk) => req_body.extend_from_slice(&chunk),
                RequestEvent::Truncated => req_truncated = true,
            }
        }
        // The cap was enforced on the way in; keep the comparison explicit in
        // case a future event carries a chunk without the marker.
        req_truncated |= req_body.len() > self.cap;
        let end_ms = self.t0.elapsed().as_secs_f64() * 1000.0;
        let (req_body, req_body_b64) = record::text_or_b64(&req_body);
        let (chunks, chunks_b64) = record::encode_chunks(pieces);
        let record = record::Record {
            v: 1,
            id: self.id,
            start: self.start,
            method: self.method.to_string(),
            path: self.path,
            req_headers: self.req_headers,
            req_body,
            req_body_b64,
            status,
            resp_headers,
            chunks,
            chunks_b64,
            end_ms,
            error,
            truncated: req_truncated || response_truncated,
        };
        self.recorder.record(self.day, record.to_line());
    }
}

/// The drop guard around the await of the inner app: if this future is dropped
/// before it produces a response (the client left before headers), the guard
/// writes the disconnect record `RC1a` writes in the same case, with `status:
/// null`, no response headers and no chunks. Once the response exists the meta is
/// taken out and the guard does nothing.
struct PendingRecord(Option<CaptureMeta>);

impl PendingRecord {
    fn take(&mut self) -> Option<CaptureMeta> {
        self.0.take()
    }
}

impl Drop for PendingRecord {
    fn drop(&mut self) {
        if let Some(meta) = self.0.take() {
            meta.record(None, Vec::new(), &[], false, Some(CLIENT_DISCONNECTED.to_owned()));
        }
    }
}

/// The response body wrapper: forwards every frame unchanged, records each data
/// frame's bytes and their ms-since-receipt up to the cap, and writes the record
/// when the stream ends or is dropped/errors first. `size_hint` and
/// `is_end_stream` are delegated, so the client sees the app's exact framing.
struct ResponseCapture {
    inner: Body,
    meta: Option<CaptureMeta>,
    cap: usize,
    /// `(t_ms, piece)` for each recorded chunk, in order, up to the cap.
    pieces: Vec<(f64, Vec<u8>)>,
    /// Bytes recorded so far (the cap's counter, `recorder.py`'s `_emit`).
    rec_len: usize,
    /// `true` once the cap is reached (the record says `truncated`).
    cap_done: bool,
    /// `true` once the record is written, so `Drop` never writes a second.
    finalized: bool,
    /// The status sent with the response headers.
    status: u16,
    /// The response headers as sent (hop-by-hop dropped, redacted).
    resp_headers: Vec<(String, String)>,
    /// HEAD, 204, 304 and 1xx have no body on the wire; hyper drops their body
    /// without polling it to `None`, and no chunks are recorded for them.
    no_body: bool,
}

impl ResponseCapture {
    /// One forwarded data frame: note its ms-since-receipt and bytes, up to the
    /// cap, mirroring `recorder.py`'s `_stream` (a piece that would fill or pass
    /// the remaining room is cut to the room and marks the record done; a piece
    /// under the room is recorded whole).
    fn record_chunk(&mut self, data: &[u8]) {
        if self.no_body || self.cap_done {
            return;
        }
        let t_ms = self
            .meta
            .as_ref()
            .map_or(0.0, |meta| meta.t0.elapsed().as_secs_f64() * 1000.0);
        let room = self.cap.saturating_sub(self.rec_len);
        if data.len() >= room {
            if room > 0 {
                self.pieces.push((t_ms, data[..room].to_vec()));
                self.rec_len += room;
            }
            self.cap_done = true;
        } else {
            self.pieces.push((t_ms, data.to_vec()));
            self.rec_len += data.len();
        }
    }

    /// Write the record: the request's bytes and headers, the answer's status,
    /// headers and chunks, the end time, the error and the truncation. Queued to
    /// the writer thread; never blocks the answer.
    fn finalize(&mut self, error: Option<String>) {
        if self.finalized {
            return;
        }
        self.finalized = true;
        let Some(meta) = self.meta.take() else {
            return;
        };
        meta.record(
            Some(self.status),
            std::mem::take(&mut self.resp_headers),
            &self.pieces,
            self.cap_done,
            error,
        );
    }
}

impl HttpBody for ResponseCapture {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<Frame<Bytes>, axum::Error>>> {
        let this = self.get_mut();
        match std::pin::Pin::new(&mut this.inner).poll_frame(cx) {
            std::task::Poll::Ready(Some(Ok(frame))) => match frame.into_data() {
                Ok(data) => {
                    this.record_chunk(&data);
                    std::task::Poll::Ready(Some(Ok(Frame::data(data))))
                }
                Err(trailer) => std::task::Poll::Ready(Some(Ok(trailer))),
            },
            std::task::Poll::Ready(Some(Err(err))) => {
                // A body stream error is the answer's own stream failing after
                // headers went out: RC1a's `"upstream: ..."`, not a client cancel.
                let message = err.to_string();
                let detail = if message.is_empty() {
                    "upstream: error".to_owned()
                } else {
                    format!("upstream: {message}")
                };
                this.finalize(Some(detail));
                std::task::Poll::Ready(Some(Err(err)))
            }
            std::task::Poll::Ready(None) => {
                // The answer ended: the record's `error` is null.
                this.finalize(None);
                std::task::Poll::Ready(None)
            }
            std::task::Poll::Pending => std::task::Poll::Pending,
        }
    }

    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }
}

impl Drop for ResponseCapture {
    fn drop(&mut self) {
        if self.finalized {
            return;
        }
        // Hyper drops a body it knows has ended (a known-length body after its
        // last frame, or an empty body at the head) without polling it to
        // `Ready(None)`; that is a normal completion. A drop before the body
        // says it ended is a client cancel or a torn-down connection. A no-body
        // response (HEAD/204/304/1xx) never puts its body on the wire at all.
        let error = if self.no_body || self.inner.is_end_stream() {
            None
        } else {
            Some(CLIENT_DISCONNECTED.to_owned())
        };
        self.finalize(error);
    }
}

/// The request's headers as `[[name, value], ...]` in the order hyper stored
/// them, every value decoded (see [`header_value`]). All received headers are
/// kept - the proxy records `req_headers` unfiltered, redaction aside
/// (`recorder.py` 197, 407).
fn request_header_pairs(headers: &HeaderMap) -> Vec<(String, String)> {
    headers
        .iter()
        .map(|(name, value)| (name.as_str().to_owned(), header_value(value)))
        .collect()
}

/// The response's headers as sent on the wire, as `[[name, value], ...]`:
/// the app's headers with hop-by-hop headers dropped (`recorder.py`'s
/// `resp_pairs`, 229-230), then hyper's `date` and implicit `content-length`
/// (hyper's `Server::encode` appends those when the app did not set them), then
/// redacted as the proxy redacts. Header names are hyper's lower-case names.
fn sent_response_headers(
    headers: &HeaderMap,
    body: &Body,
    method: &Method,
    status: StatusCode,
) -> Vec<(String, String)> {
    let mut pairs: Vec<(String, String)> = headers
        .iter()
        .filter(|(name, _)| !record::is_hop_by_hop(name.as_str()))
        .map(|(name, value)| (name.as_str().to_owned(), header_value(value)))
        .collect();
    let body_end = body.is_end_stream();
    // Hyper's encode skips an explicit content-length on an empty body except
    // for HEAD (its `None` body branch keeps the header for HEAD and skips it
    // otherwise); an empty response can still get the implicit
    // `content-length: 0` below.
    if body_end && method != Method::HEAD {
        pairs.retain(|(name, _)| !name.eq_ignore_ascii_case("content-length"));
    }
    let explicit_length = headers.contains_key(header::CONTENT_LENGTH);
    let explicit_encoding = headers.contains_key(header::TRANSFER_ENCODING);
    if !explicit_encoding && !(explicit_length && !body_end) {
        if let Some(length) = implicit_content_length(body, method, status) {
            pairs.push(("content-length".to_owned(), length));
        }
    }
    if !headers.contains_key(header::DATE) {
        let (secs, _) = clock::now_utc();
        pairs.push(("date".to_owned(), clock::http_date(secs)));
    }
    record::redact_headers(&pairs)
}

/// The `content-length` hyper's h1 encoder adds when the app set neither
/// `content-length` nor `transfer-encoding`: `0` for an empty body where the
/// status and method allow it, the body's exact size when its `size_hint`
/// knows one, and none for an unknown-size stream (hyper writes chunked
/// instead, which is hop-by-hop and not recorded).
fn implicit_content_length(body: &Body, method: &Method, status: StatusCode) -> Option<String> {
    if status.is_informational()
        || (method == Method::CONNECT && status.is_success())
        || status == StatusCode::NO_CONTENT
        || status == StatusCode::NOT_MODIFIED
    {
        return None;
    }
    let length = if body.is_end_stream() {
        0
    } else {
        body.size_hint().exact()?
    };
    // A zero length is only written implicitly when the method is not HEAD.
    if length == 0 && method == Method::HEAD {
        return None;
    }
    Some(length.to_string())
}

/// Whether hyper sends no body at all for this method and status (HEAD, a 2xx
/// CONNECT, 1xx, 204 or 304); its body is dropped without being polled.
fn response_has_no_body(method: &Method, status: StatusCode) -> bool {
    method == Method::HEAD
        || (method == Method::CONNECT && status.is_success())
        || status.is_informational()
        || status == StatusCode::NO_CONTENT
        || status == StatusCode::NOT_MODIFIED
}

/// One header value as a `String`. A value that is valid UTF-8 - every ASCII and
/// UTF-8 header there is - is taken as it stands; a value with bytes outside
/// UTF-8 is decoded latin-1, one char per byte, as `http.server` hands the proxy
/// its header bytes (`recorder.py`'s `self.headers.items()`). A redacted header's
/// value never reaches here as itself: [`record::redact_headers`] replaces it.
fn header_value(value: &HeaderValue) -> String {
    if let Ok(text) = value.to_str() {
        return text.to_owned();
    }
    value
        .as_bytes()
        .iter()
        .map(|&byte| char::from_u32(u32::from(byte)).unwrap_or('\u{FFFD}'))
        .collect()
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::time::Duration;

    use axum::body::Body;
    use axum::extract::Request;
    use axum::http::Request as HttpRequest;
    use axum::response::Response;
    use axum::routing::{get, post};
    use axum::Router;
    use futures_util::StreamExt;
    use tower::ServiceExt;

    use super::middleware;
    use crate::recorder::{Recorder, RecorderConfig, DEFAULT_MAX_BYTES, DEFAULT_RECORD_CAP, DEFAULT_RETAIN_DAYS};

    /// A scratch store under the system temp dir, removed on drop.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("flowtilla_rc1b_capture_{name}_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap_or_else(|err| panic!("the scratch dir: {err}"));
            Self(dir)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn make_recorder(scratch: &Scratch) -> Arc<Recorder> {
        Arc::new(
            Recorder::new(RecorderConfig {
                store: scratch.0.join("store"),
                retain_days: DEFAULT_RETAIN_DAYS,
                max_bytes: DEFAULT_MAX_BYTES,
                record_cap: usize::try_from(DEFAULT_RECORD_CAP).unwrap_or_else(|_| panic!("the cap fits a usize")),
            })
            .unwrap_or_else(|err| panic!("the recorder starts: {err}")),
        )
    }

    fn read_records(recorder: &Recorder) -> Vec<serde_json::Value> {
        let mut files: Vec<PathBuf> = std::fs::read_dir(recorder.store_path())
            .unwrap_or_else(|err| panic!("the store reads: {err}"))
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| path.extension().is_some_and(|ext| ext == "jsonl"))
            .collect();
        files.sort();
        let mut records = Vec::new();
        for file in files {
            let text = std::fs::read_to_string(&file).unwrap_or_else(|err| panic!("the day file reads: {err}"));
            for line in text.lines().filter(|line| !line.trim().is_empty()) {
                records
                    .push(serde_json::from_str(line).unwrap_or_else(|err| panic!("every record line is JSON: {err}")));
            }
        }
        records
    }

    /// A response body stream that fails after headers is recorded as
    /// `"upstream: ..."`, not as a client cancel; the forwarded error still
    /// reaches the body consumer.
    #[tokio::test]
    async fn a_response_stream_error_is_recorded_as_upstream() {
        let scratch = Scratch::new("stream_error");
        let recorder = make_recorder(&scratch);
        let state = Arc::clone(&recorder);
        let app = Router::new()
            .route(
                "/broken",
                get(|| async {
                    let broken = futures_util::stream::iter(vec![
                        Ok::<axum::body::Bytes, std::io::Error>(axum::body::Bytes::from_static(b"first")),
                        Err(std::io::Error::other("engine broke")),
                    ]);
                    Response::new(Body::from_stream(broken))
                }),
            )
            .layer(axum::middleware::from_fn_with_state(state, middleware));

        let req = HttpRequest::builder()
            .uri("/broken")
            .body(Body::empty())
            .unwrap_or_else(|err| panic!("the request builds: {err}"));
        let response = app
            .oneshot(req)
            .await
            .unwrap_or_else(|err| panic!("the app answers: {err}"));
        assert_eq!(response.status(), 200, "headers were sent before the stream failed");
        assert!(
            axum::body::to_bytes(response.into_body(), usize::MAX).await.is_err(),
            "the stream error reaches the body consumer"
        );

        assert!(recorder.flush(), "the writer is alive");
        let records = read_records(&recorder);
        assert_eq!(records.len(), 1, "{records:?}");
        let record = &records[0];
        let error = record["error"]
            .as_str()
            .unwrap_or_else(|| panic!("the record carries its error"));
        assert!(
            error.starts_with("upstream: ") && error.contains("engine broke"),
            "a body stream error is upstream, not a client cancel: {record}"
        );
        assert_eq!(
            record["chunks"]
                .as_array()
                .and_then(|chunks| chunks.first())
                .and_then(|chunk| chunk.get(1))
                .and_then(serde_json::Value::as_str),
            Some("first"),
            "the chunk before the error was recorded: {record}"
        );
    }

    /// Dropping the middleware future before the app answers (a client that
    /// leaves before any response headers) still writes a completed disconnect
    /// record, with `status: null`, no response headers and no chunks.
    #[tokio::test]
    async fn a_request_cancelled_before_headers_records_a_disconnect() {
        let scratch = Scratch::new("pre_header");
        let recorder = make_recorder(&scratch);
        let state = Arc::clone(&recorder);
        let app = Router::new()
            .route("/hang", get(|| async { std::future::pending::<Response>().await }))
            .layer(axum::middleware::from_fn_with_state(state, middleware));

        let req = HttpRequest::builder()
            .uri("/hang")
            .body(Body::empty())
            .unwrap_or_else(|err| panic!("the request builds: {err}"));
        let timed = tokio::time::timeout(Duration::from_millis(30), app.oneshot(req)).await;
        assert!(timed.is_err(), "the hanging app never answers");

        assert!(recorder.flush(), "the writer is alive");
        let records = read_records(&recorder);
        assert_eq!(records.len(), 1, "the dropped request still has a record: {records:?}");
        let record = &records[0];
        assert!(
            record["status"].is_null(),
            "no response headers were produced: {record}"
        );
        assert_eq!(record["method"], "GET", "{record}");
        assert_eq!(record["path"], "/hang", "{record}");
        assert_eq!(record["error"], "client disconnected", "{record}");
        assert_eq!(record["resp_headers"].as_array().map(Vec::len), Some(0), "{record}");
        assert_eq!(record["chunks"].as_array().map(Vec::len), Some(0), "{record}");
    }

    /// A handler that reads only the first request-body chunk still records
    /// those bytes: the capture copies each frame as the handler reads it,
    /// rather than waiting for the request body to be drained or dropped.
    #[tokio::test]
    async fn a_partially_read_request_body_records_what_was_read() {
        let scratch = Scratch::new("partial_request");
        let recorder = make_recorder(&scratch);
        let state = Arc::clone(&recorder);
        let app = Router::new()
            .route(
                "/one",
                post(|req: Request| async move {
                    let mut chunks = req.into_body().into_data_stream();
                    let _first = chunks.next().await;
                    Response::new(Body::from("ok"))
                }),
            )
            .layer(axum::middleware::from_fn_with_state(state, middleware));

        let body = Body::from_stream(futures_util::stream::iter(vec![
            Ok::<axum::body::Bytes, std::io::Error>(axum::body::Bytes::from_static(b"first")),
            Ok(axum::body::Bytes::from_static(b"second")),
        ]));
        let req = HttpRequest::builder()
            .method("POST")
            .uri("/one")
            .body(body)
            .unwrap_or_else(|err| panic!("the request builds: {err}"));
        let response = app
            .oneshot(req)
            .await
            .unwrap_or_else(|err| panic!("the app answers: {err}"));
        let _ = axum::body::to_bytes(response.into_body(), usize::MAX).await;

        assert!(recorder.flush(), "the writer is alive");
        let records = read_records(&recorder);
        assert_eq!(records.len(), 1, "{records:?}");
        let record = &records[0];
        assert_eq!(record["req_body"], "first", "the read chunk is recorded: {record}");
        assert_eq!(record["req_body_b64"], false, "{record}");
    }
}
