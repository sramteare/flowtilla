//! Regression tests for the generic `OpenAI`-HTTP child stream client
//! (`openai_child::stream`), one per finding of the pre-PR review of LB3.
//!
//! What they pin:
//!
//! - the `SseDecoder` bounds the event it accumulates and not only the line it
//!   buffers, so `data:` lines that never dispatch cannot grow memory without
//!   bound (`decoder_bounds_an_event_that_never_dispatches`,
//!   `forward_bounds_an_event_that_never_dispatches`, and
//!   `forward_the_event_bound_lets_a_recorded_stream_finish` for the other side
//!   of the same bound);
//! - a transport failure that ends before the engine answered anything is an
//!   [`EngineError::Failed`], never an [`EngineError::Died`]: the process
//!   supervisor owns the death, and a `Died` here reads to the router as an
//!   engine to restart
//!   (`forward_a_refused_connect_is_a_failed_not_a_death`,
//!   `forward_a_hangup_before_the_answer_is_a_failed_not_a_death`);
//! - the non-200 error body is drained under the consumer's cancel exactly as a
//!   200 stream is, so a cancel cannot wait out the stall bound
//!   (`forward_cancel_during_the_error_body_drain_returns_fast`).
//!
//! The fake runs on plain std threads; every test uses the default
//! current-thread runtime and is bounded by `tokio::time::timeout`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

// The shared fake also serves other test binaries; nothing of it may read as
// dead code here, so the tests below use every part of it.
#[path = "fake_openai/fake.rs"]
mod fake;

use std::net::{SocketAddr, TcpListener};
use std::time::Duration;

use fake::{fixture, sse_steps, start, Route, Step};
use flowtilla_engine::generate::{channel, ChatMessage, ContentPart, FinishReason, GenEvent, GenRequest, Prompt, Role};
use flowtilla_engine::openai_child::stream::{forward, SseDecoder};
use flowtilla_engine::outcome::EngineError;

async fn bounded<T>(future: impl std::future::Future<Output = T>) -> T {
    tokio::time::timeout(Duration::from_secs(20), future)
        .await
        .expect("the test stayed inside its bound")
}

fn chat_req() -> GenRequest {
    GenRequest {
        input: Prompt::Messages(vec![ChatMessage {
            role: Role::User,
            content: vec![ContentPart::Text("hi".to_string())],
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }]),
        max_new: 16,
        ..GenRequest::text(String::new(), 0)
    }
}

async fn collect_until_terminal(stream: &mut flowtilla_engine::generate::GenStream) -> Vec<GenEvent> {
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        let terminal = matches!(event, GenEvent::Done { .. } | GenEvent::Error(_));
        events.push(event);
        if terminal {
            break;
        }
    }
    events
}

fn addr(port: u16) -> SocketAddr {
    SocketAddr::from(([127, 0, 0, 1], port))
}

/// A head bound wide enough that no test below waits on it: only the
/// head-bound cases pass a short one.
const EAGER_HEAD: Duration = Duration::from_secs(30);

fn spawn_forward(
    port: u16,
    req: &GenRequest,
    producer: flowtilla_engine::generate::Producer,
    stall: Duration,
    head: Duration,
) -> tokio::task::JoinHandle<()> {
    let req = std::sync::Arc::new(req.clone());
    tokio::spawn(async move {
        forward(addr(port), "m", &req, producer, stall, head).await;
    })
}

/// A port nothing is listening on: bound, read its number, let it go.
fn dead_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("the test can bind a port");
    listener.local_addr().expect("a bound socket has an address").port()
}

// ---------------------------------------------------------------- item 1

/// One 8 MiB `data:` line is inside the bound; a second one lands on the first
/// with no blank line between them, so the accumulated event passes it. The
/// line bound never fires here: every one of those lines ends.
#[test]
fn decoder_bounds_an_event_that_never_dispatches() {
    let mut decoder = SseDecoder::new();
    let line = format!("data: {}\n", "x".repeat(8 * 1024 * 1024));
    decoder
        .push(line.as_bytes())
        .expect("one 8 MiB `data:` line is inside the bound");
    let err = decoder
        .push(line.as_bytes())
        .expect_err("a second 8 MiB `data:` line passes the event bound");
    let EngineError::Failed { status, kind, message } = &err else {
        panic!("not a Failed: {err:?}");
    };
    assert_eq!(*status, None, "a bound the stream invented carries no status");
    assert_eq!(kind, "stream", "{err:?}");
    assert!(message.contains("16 MiB"), "the message names the limit: {message}");
}

/// One SSE head and `lines` 16 KiB `data:` lines with **no** blank line between
/// them: the event the decoder accumulates is never dispatched, so only a bound
/// on the event itself can end the stream.
///
/// The script is finite rather than endless on purpose. A decoder with no such
/// bound then fails the test below on its own bound, holding the buffer it had
/// reached, instead of running the machine out of memory while the fake keeps
/// writing.
fn never_dispatched_data_steps(lines: usize) -> Vec<Step> {
    let line = format!("data: {}\n", "x".repeat(16 * 1024));
    let mut steps = Vec::with_capacity(lines + 1);
    steps.push(Step::SseHead(200));
    for _ in 0..lines {
        steps.push(Step::Chunk(line.as_bytes().to_vec()));
    }
    steps
}

/// The same bound through `forward`: 16 KiB `data:` lines that never dispatch
/// must end the stream at 16 MiB instead of growing the event for as long as
/// the engine keeps talking. The bound is passed at line 1025; the script has
/// 1200, so the fake is still writing when the stream ends.
#[tokio::test]
async fn forward_bounds_an_event_that_never_dispatches() {
    let run = async {
        let f = start(vec![Route::post(
            "/v1/chat/completions",
            vec![never_dispatched_data_steps(1200)],
        )]);
        let (mut stream, producer) = channel();
        let h = spawn_forward(f.port, &chat_req(), producer, Duration::from_secs(30), EAGER_HEAD);
        let events = collect_until_terminal(&mut stream).await;
        h.await.expect("forward returns");
        match events.last().expect("a terminal event") {
            GenEvent::Error(EngineError::Failed { kind, message, .. }) => {
                assert_eq!(kind, "stream", "{kind}");
                assert!(message.contains("16 MiB"), "the message names the limit: {message}");
            }
            GenEvent::Error(other) => panic!("not the event bound: {other:?}"),
            other @ (GenEvent::Delta(_) | GenEvent::Done { .. }) => {
                panic!("not an error end: {other:?}")
            }
        }
        assert!(stream.wait_ended(Duration::from_secs(1)).await, "ended");
        let seen = f.requests();
        assert_eq!(seen.len(), 1, "the fake logged the POST it was answering");
    };
    bounded(run).await;
}

/// The other side of the same bound: a recorded stream that dispatches an event
/// per blank line still finishes, so bounding the event did not bound the
/// reply. The `GET` route is never asked - the real engine answers `/health`
/// too, and the fake routes only what a test lists - and the one request the
/// fake logged is the whole request the adapter sent.
#[tokio::test]
async fn forward_the_event_bound_lets_a_recorded_stream_finish() {
    let run = async {
        let resp = fixture("llama_server/chat_stream_ok.sse");
        let f = start(vec![
            Route::post("/v1/chat/completions", vec![sse_steps(&resp)]),
            Route::get(
                "/health",
                vec![vec![Step::Send(fixture("llama_server/health_ok.resp"))]],
            ),
        ]);
        let (mut stream, producer) = channel();
        let h = spawn_forward(f.port, &chat_req(), producer, Duration::from_secs(5), EAGER_HEAD);
        let events = collect_until_terminal(&mut stream).await;
        h.await.expect("forward returns");
        assert!(
            matches!(
                events.last(),
                Some(GenEvent::Done {
                    finish_reason: FinishReason::Stop,
                    ..
                })
            ),
            "a dispatching stream still ends Done: {:?}",
            events.last()
        );
        let seen = f.requests();
        assert_eq!(seen.len(), 1, "only the POST was asked");
        let got = &seen[0];
        assert_eq!(got.method, "POST");
        assert_eq!(got.path, "/v1/chat/completions");
        assert_eq!(got.query, "", "the request carries no query");
        assert!(
            got.headers
                .iter()
                .any(|(n, v)| n == "accept" && v == "text/event-stream"),
            "the request asks for a stream: {:?}",
            got.headers
        );
        assert_eq!(got.body.first(), Some(&b'{'), "the body is the JSON request");
    };
    bounded(run).await;
}

// ---------------------------------------------------------------- item 3

/// A connect that is refused is a transport failure, not a death: `probe.rs`
/// maps the same refusal to a `Failed` for the same reason - an engine may bind
/// its port only once the model is loaded - and the owner thread reaps the
/// child on its own tick, so the supervisor, not this client, reports a process
/// that really ended.
#[tokio::test]
async fn forward_a_refused_connect_is_a_failed_not_a_death() {
    let run = async {
        let port = dead_port();
        let (mut stream, producer) = channel();
        let h = spawn_forward(port, &chat_req(), producer, Duration::from_secs(5), EAGER_HEAD);
        let events = collect_until_terminal(&mut stream).await;
        h.await.expect("forward returns");
        match events.last().expect("a terminal event") {
            GenEvent::Error(EngineError::Failed { status, kind, message }) => {
                assert_eq!(*status, None, "no answer came, so no status");
                assert_eq!(kind, "transport", "{kind}");
                assert!(message.contains("127.0.0.1"), "{message}");
            }
            GenEvent::Error(other) => panic!("a refused connect is not a death this client may guess: {other:?}"),
            other @ (GenEvent::Delta(_) | GenEvent::Done { .. }) => {
                panic!("not an error: {other:?}")
            }
        }
        assert!(stream.wait_ended(Duration::from_secs(1)).await, "ended");
    };
    bounded(run).await;
}

/// The fake reads the whole request and hangs up without answering: the
/// connection broke while `send_request` waited for the response head, so no
/// status ever arrived and whether the engine lives is the supervisor's to
/// report.
#[tokio::test]
async fn forward_a_hangup_before_the_answer_is_a_failed_not_a_death() {
    let run = async {
        let f = start(vec![Route::post("/v1/chat/completions", vec![vec![Step::Close]])]);
        let (mut stream, producer) = channel();
        let h = spawn_forward(f.port, &chat_req(), producer, Duration::from_secs(5), EAGER_HEAD);
        let events = collect_until_terminal(&mut stream).await;
        h.await.expect("forward returns");
        match events.last().expect("a terminal event") {
            GenEvent::Error(EngineError::Failed { status, kind, message }) => {
                assert_eq!(*status, None, "no response head came");
                assert_eq!(kind, "transport", "{kind}");
                assert!(!message.is_empty(), "the transport's own words survive");
            }
            GenEvent::Error(other) => {
                panic!("a hangup before the answer is not a death this client may guess: {other:?}")
            }
            other @ (GenEvent::Delta(_) | GenEvent::Done { .. }) => {
                panic!("not an error: {other:?}")
            }
        }
        assert!(stream.wait_ended(Duration::from_secs(1)).await, "ended");
        let seen = f.requests();
        assert_eq!(seen.len(), 1, "the fake logged the POST it never answered");
    };
    bounded(run).await;
}

// ---------------------------------------------------------------- item 4

/// A 500 whose body never completes: the drain is bounded by `stall`, and a
/// cancel must end it at once, as it ends a stalled 200 stream. Without the
/// cancel check the drain holds the turn for the whole stall bound.
#[tokio::test]
async fn forward_cancel_during_the_error_body_drain_returns_fast() {
    let run = async {
        let steps = vec![Step::SseHead(500), Step::Stall(Duration::from_secs(30))];
        let f = start(vec![Route::post("/v1/chat/completions", vec![steps])]);
        let (mut stream, producer) = channel();
        let h = spawn_forward(f.port, &chat_req(), producer, Duration::from_secs(30), EAGER_HEAD);
        // The request is with the fake, whose body is still held back.
        tokio::time::sleep(Duration::from_millis(200)).await;
        stream.cancel();
        let started = std::time::Instant::now();
        tokio::time::timeout(Duration::from_millis(500), h)
            .await
            .expect("forward returned within 500 ms of the cancel")
            .expect("no panic");
        assert!(
            started.elapsed() < Duration::from_millis(500),
            "the error-body drain is cancellable"
        );
        let events = collect_until_terminal(&mut stream).await;
        assert!(
            matches!(
                events.last(),
                Some(GenEvent::Done {
                    finish_reason: FinishReason::Cancel,
                    ..
                })
            ),
            "the cancel ends the stream: {:?}",
            events.last()
        );
        assert!(stream.wait_ended(Duration::from_secs(1)).await, "ended");
        let seen = f.requests();
        assert_eq!(seen.len(), 1, "the fake logged the POST it never finished");
    };
    bounded(run).await;
}
