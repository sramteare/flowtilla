//! Regression tests for the generic `OpenAI`-HTTP child stream client's stall
//! bounds (`openai_child::stream`), one per finding of the pre-PR re-review of
//! the SSE path (C2 re-review, item S2).
//!
//! What they pin: **a body frame that dispatches no event is not progress.**
//!
//! The stall bound used to restart on every frame the body produced, comments
//! included. llama.cpp's keep-alive ping is exactly such a frame - the server
//! writes `":\n\n"` whenever `sse_ping_interval` passes with no result to send
//! (`tools/server/server-context.cpp` L5568-5572 at `b1b770d90`, the commit the
//! fixture `llama_server/chat_stream_ping.sse` cites), and it writes it for as
//! long as the connection lives. An engine that pings forever and never
//! dispatches a `data:` and never sends `[DONE]` therefore never looked silent,
//! and with the chat route carrying no silence bound of its own (review C2) the
//! turn and the replica were held for as long as the engine kept talking.
//!
//! Now only a dispatched data event counts, and the two bounds are the ones
//! `bounds.rs` names: until the first one the request's first-token bound
//! (`FIRST_TOKEN_S`, a long prefill is legitimate), after it the gap between two
//! data events (`STREAM_STALL_S`). A comment, or bytes that complete no event,
//! restart neither.
//!
//! The fake runs on plain std threads; every test uses the default
//! current-thread runtime and is bounded by `tokio::time::timeout`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

// The shared fake also serves other test binaries; nothing of it may read as
// dead code here, so the tests below use every part of it.
#[path = "fake_openai/fake.rs"]
mod fake;

use std::net::SocketAddr;
use std::time::Duration;

use fake::{fixture, sse_steps, start, Route, Step};
use flowtilla_engine::generate::{channel, ChatMessage, ContentPart, FinishReason, GenEvent, GenRequest, Prompt, Role};
use flowtilla_engine::openai_child::stream::forward;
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

fn addr(port: u16) -> SocketAddr {
    SocketAddr::from(([127, 0, 0, 1], port))
}

/// A head bound wide enough that no test below waits on it: S2 is about the
/// bounds *inside* the body, and each test shortens the one it is about.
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

/// The llama.cpp keep-alive ping: a comment line and its blank line, one
/// complete SSE event that dispatches nothing (`SseDecoder` ignores the comment
/// and the spec dispatches nothing when no `data` field was seen).
const PING: &[u8] = b":\n\n";

/// One chat chunk carrying the content `a`: an event that *does* dispatch.
const DATA: &[u8] = b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n";

/// `count` pings `gap` apart: an engine that keeps the connection alive and says
/// nothing else, which is what llama.cpp does between two results of a slow
/// decode (`sse_ping_interval`).
fn pings(count: usize, gap: Duration) -> Vec<Step> {
    let mut steps = Vec::with_capacity(count * 2);
    for _ in 0..count {
        steps.push(Step::Chunk(PING.to_vec()));
        steps.push(Step::Stall(gap));
    }
    steps
}

/// How long the ping scripts above run: 25 pings 100 ms apart. Every test below
/// bounds the stream well inside it, so a stream that only ends when its script
/// does - the old behaviour, where every ping restarted the deadline - says so by
/// ending differently rather than by hanging.
const SCRIPT: Duration = Duration::from_millis(2500);

/// A stream of pings and nothing else: no `data:` ever dispatches, so the
/// first-token bound is the one that runs out. The engine is alive and keeping
/// the connection warm; it has said nothing, and the request ends inside the
/// bound instead of holding the turn for as long as the pings go on.
#[tokio::test]
async fn a_stream_of_pings_is_not_progress() {
    let run = async {
        let mut steps = vec![Step::SseHead(200)];
        steps.extend(pings(25, Duration::from_millis(100)));
        let f = start(vec![
            Route::post("/v1/chat/completions", vec![steps]),
            // The real engine answers `/health` too; this request never asks
            // it, and the route is here to show the fake routes only what a
            // test lists - the one request it logged is the whole request the
            // adapter sent.
            Route::get(
                "/health",
                vec![vec![Step::Send(fixture("llama_server/health_ok.resp"))]],
            ),
        ]);
        let (mut stream, producer) = channel();
        // 1 s of first-token bound against a 2.5 s script: the bound must bite
        // before the script runs out, and the 300 ms stall bound must not,
        // because nothing was ever dispatched to be measured from.
        let h = spawn_forward(
            f.port,
            &chat_req(),
            producer,
            Duration::from_millis(300),
            Duration::from_secs(1),
        );
        let started = std::time::Instant::now();
        let events = collect_until_terminal(&mut stream).await;
        tokio::time::timeout(Duration::from_secs(5), h)
            .await
            .expect("forward returns")
            .expect("no panic");
        let waited = started.elapsed();
        match events.last().expect("a terminal event") {
            GenEvent::Error(EngineError::TimedOut { op, after_s }) => {
                assert_eq!(*op, "first_token", "no event was ever dispatched: {op}");
                assert_eq!(*after_s, 1, "the first-token bound's own whole seconds");
            }
            GenEvent::Error(EngineError::Failed { message, .. }) => {
                panic!("the pings ran the script out instead of the bound: {message}");
            }
            other @ (GenEvent::Error(_) | GenEvent::Delta(_) | GenEvent::Done { .. }) => {
                panic!("not the first-token timeout: {other:?}")
            }
        }
        assert!(
            waited < SCRIPT,
            "the stream ended at {waited:?}, inside the bound and not at the end of the script"
        );
        assert!(stream.wait_ended(Duration::from_secs(1)).await, "ended");
        let seen = f.requests();
        assert_eq!(seen.len(), 1, "the fake logged the POST it was answering");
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

/// The same bound after the first event: one dispatched chunk, then pings every
/// 100 ms. The first event is progress and the gap bound starts from it; the
/// pings are not progress and do not restart it, so the stream ends inside the
/// 300 ms stall the test hands `forward` - the engine talked once and then went
/// quiet between events, which is what `STREAM_STALL_S` is for.
#[tokio::test]
async fn pings_after_the_first_event_do_not_restart_the_bound() {
    let run = async {
        let mut steps = vec![Step::SseHead(200), Step::Chunk(DATA.to_vec())];
        steps.extend(pings(25, Duration::from_millis(100)));
        let f = start(vec![Route::post("/v1/chat/completions", vec![steps])]);
        let (mut stream, producer) = channel();
        let h = spawn_forward(f.port, &chat_req(), producer, Duration::from_millis(300), EAGER_HEAD);
        let started = std::time::Instant::now();
        let events = collect_until_terminal(&mut stream).await;
        tokio::time::timeout(Duration::from_secs(5), h)
            .await
            .expect("forward returns")
            .expect("no panic");
        let waited = started.elapsed();
        assert!(
            matches!(events.first(), Some(GenEvent::Delta(d)) if d.content == "a"),
            "the dispatched chunk is still a delta: {:?}",
            events.first()
        );
        match events.last().expect("a terminal event") {
            GenEvent::Error(EngineError::TimedOut { op, after_s }) => {
                assert_eq!(*op, "stream", "the gap between two events: {op}");
                assert_eq!(*after_s, 0, "300 ms is 0 whole seconds");
            }
            GenEvent::Error(EngineError::Failed { message, .. }) => {
                panic!("the pings ran the script out instead of the bound: {message}");
            }
            other @ (GenEvent::Error(_) | GenEvent::Delta(_) | GenEvent::Done { .. }) => {
                panic!("not the stall timeout: {other:?}")
            }
        }
        assert!(
            waited < SCRIPT,
            "the stream ended at {waited:?}, inside the bound and not at the end of the script"
        );
        assert!(stream.wait_ended(Duration::from_secs(1)).await, "ended");
    };
    bounded(run).await;
}

/// The other side of the same bound: a reply that keeps *dispatching* is never
/// timed out however long it runs, pings and waits between the events
/// notwithstanding. This is `STREAM_STALL_S`'s own contract (`bounds.rs`: "the
/// longest gap between two frames of a reply; a reasoning model may think
/// silently") read down to the events that make it a gap, and it is what keeps
/// the two bounds above from turning a slow engine into a dead one.
///
/// The script is the recorded llama.cpp ping stream (`sse_steps` replays it,
/// ping event included) with a ping and a 100 ms wait put in front of every
/// event, so the engine talks - to nobody - between each of its five events.
#[tokio::test]
async fn a_reply_that_keeps_dispatching_survives_its_pings() {
    let run = async {
        let recorded = sse_steps(&fixture("llama_server/chat_stream_ping.sse"));
        let gap = Duration::from_millis(100);
        // `sse_steps` opens with the head and then one chunk per event; the
        // head stays the head and every event is put behind a ping and a wait,
        // so the engine keeps the connection warm between each of its results.
        let (head, events) = recorded.split_first().expect("the script opens with its head");
        let mut steps = vec![head.clone()];
        for event in events {
            steps.push(Step::Chunk(PING.to_vec()));
            steps.push(Step::Stall(gap));
            steps.push(event.clone());
        }
        let f = start(vec![Route::post("/v1/chat/completions", vec![steps])]);
        let (mut stream, producer) = channel();
        // 400 ms of gap against a 100 ms wait in front of every event: no gap
        // reaches the bound, so the reply runs to its `[DONE]`.
        let h = spawn_forward(f.port, &chat_req(), producer, Duration::from_millis(400), EAGER_HEAD);
        let events = collect_until_terminal(&mut stream).await;
        h.await.expect("forward returns");
        let content: String = events
            .iter()
            .map(|e| match e {
                GenEvent::Delta(d) => d.content.clone(),
                GenEvent::Done { .. } | GenEvent::Error(_) => String::new(),
            })
            .collect();
        assert_eq!(content, "Hello", "the ping is not content and the reply is whole");
        assert!(
            matches!(
                events.last(),
                Some(GenEvent::Done {
                    finish_reason: FinishReason::Stop,
                    ..
                })
            ),
            "the reply ends done: {:?}",
            events.last()
        );
        assert!(stream.wait_ended(Duration::from_secs(1)).await, "ended");
    };
    bounded(run).await;
}

/// A hangup is not a bound: an engine that pings and then closes the connection
/// ends the stream the way it always has - an early end, "the stream ended
/// before it finished" - and not as a timeout. The two tests above end the
/// request on the bound's word; this one pins that the bound did not swallow the
/// engine's own end.
#[tokio::test]
async fn a_hangup_after_the_pings_is_an_early_end() {
    let run = async {
        let mut steps = vec![Step::SseHead(200)];
        steps.extend(pings(3, Duration::from_millis(100)));
        steps.push(Step::Close);
        let f = start(vec![Route::post("/v1/chat/completions", vec![steps])]);
        let (mut stream, producer) = channel();
        let h = spawn_forward(
            f.port,
            &chat_req(),
            producer,
            Duration::from_millis(300),
            Duration::from_secs(5),
        );
        let events = collect_until_terminal(&mut stream).await;
        h.await.expect("forward returns");
        assert!(
            matches!(
                events.last(),
                Some(GenEvent::Error(EngineError::Failed { message, .. }))
                    if message == "the stream ended before it finished"
            ),
            "the hangup ends the stream as an early end: {:?}",
            events.last()
        );
        assert!(stream.wait_ended(Duration::from_secs(1)).await, "ended");
        let seen = f.requests();
        assert_eq!(seen.len(), 1, "the fake logged the POST it cut short");
    };
    bounded(run).await;
}
