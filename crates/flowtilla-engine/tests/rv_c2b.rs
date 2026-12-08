//! Regression tests for the generic `OpenAI`-HTTP child stream client's stall
//! bounds (`openai_child::stream`), one per finding of the pre-PR re-review of
//! the SSE path (C2 re-review, item S2) and of the fix round after it (item R3).
//!
//! What they pin: **a body frame that dispatches no event is not progress - but
//! after the first event it is still liveness, and a run of them is capped.**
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
//! S2 answered that with "only a dispatched data event counts", which was too
//! far: the server pings *while it holds back output* - a long tool argument it
//! parses before emitting - so a healthy reply with more than `STREAM_STALL_S` of
//! pings between two data events was cut with `op: "stream"`. R3 is the rule now,
//! and the two bounds are the ones `bounds.rs` names: until the first event the
//! request's first-token bound (`FIRST_TOKEN_S`, a long prefill is legitimate) is
//! the wait and a ping never counts; after it, **any** frame restarts the gap
//! (`STREAM_STALL_S`), and a run of frames that dispatch nothing is capped at
//! `FIRST_TOKEN_S` past the last event - a deadline only a data event resets - so
//! an engine that pings forever and sends nothing is still ended, after that
//! budget, with `op: "stream"` and that bound named.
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

/// The sentinel that ends an `OpenAI` stream: the decoder's `SseEvent::Done`,
/// which `stream_body` answers with `Done` and not with a timeout.
const DONE: &[u8] = b"data: [DONE]\n\n";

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

/// How long the longest ping script runs: 25 pings 100 ms apart. Every test below
/// bounds the stream well inside it, so a stream that only ends when its script
/// does says so by ending differently rather than by hanging.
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

/// The bound after the first event, under the rule the fix round's R3 put in
/// place: a ping **does** restart the gap, and what ends a ping run is the
/// ping-only cap instead.
///
/// One dispatched chunk, then pings 300 ms apart against a 500 ms gap: every ping
/// lands inside the gap of the one before it, so the gap never runs out while the
/// engine keeps the connection warm - which is the shape a held-back tool
/// argument has, llama.cpp parsing it and pinging until it can emit. The run is
/// capped by the first-token bound instead, and that is the one that ends this
/// stream: 1 s after the event it dispatched, with `FIRST_TOKEN_S`'s own whole
/// seconds named and not the gap's. An engine that pings forever and dispatches
/// nothing is still ended; it is just ended by the bound that says so.
#[tokio::test]
async fn pings_after_the_first_event_restart_the_gap_until_the_ping_only_cap() {
    let run = async {
        // 6 pings 300 ms apart: 1.8 s of run, so the 1 s cap is reached inside the
        // run and not at its end.
        let mut steps = vec![Step::SseHead(200), Step::Chunk(DATA.to_vec())];
        steps.extend(pings(6, Duration::from_millis(300)));
        let f = start(vec![Route::post("/v1/chat/completions", vec![steps])]);
        let (mut stream, producer) = channel();
        // The gap is twice the ping interval, so a ping always restarts it, and
        // the head is 1 s - which is also the ping-only cap, short enough to be
        // reached inside the script through `forward`'s own parameters.
        let h = spawn_forward(
            f.port,
            &chat_req(),
            producer,
            Duration::from_millis(500),
            Duration::from_secs(1),
        );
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
                assert_eq!(*op, "stream", "a ping run is the stream's own: {op}");
                assert_eq!(
                    *after_s, 1,
                    "the ping-only cap is the first-token bound: not the 500 ms gap's 0"
                );
            }
            GenEvent::Error(EngineError::Failed { message, .. }) => {
                panic!("the pings ran the script out instead of the bound: {message}");
            }
            other @ (GenEvent::Error(_) | GenEvent::Delta(_) | GenEvent::Done { .. }) => {
                panic!("not the ping-only cap: {other:?}")
            }
        }
        // The gap ran out at 500 ms under the old rule; the cap cannot fire before
        // its own second, so this is the clock's witness that the pings held the
        // gap open rather than the gap ending the stream.
        assert!(
            waited >= Duration::from_secs(1),
            "the stream ended at {waited:?}, inside the gap and not at the ping-only cap"
        );
        assert!(
            waited < SCRIPT,
            "the stream ended at {waited:?}, inside the bound and not at the end of the script"
        );
        assert!(stream.wait_ended(Duration::from_secs(1)).await, "ended");
    };
    bounded(run).await;
}

/// The other side of the cap, and the reason it is a cap and not the gap: a ping
/// run **longer than the gap bound but shorter than the cap** is not a cut. 10
/// pings 100 ms apart are 1 s against a 300 ms gap - over three gap bounds of an
/// engine that talks to nobody - and inside a 2 s cap; the reply then dispatches
/// again and ends.
///
/// This is llama.cpp's held-back tool argument read straight: the server pings
/// while it parses, the gap restarts on every ping, and the reply is whole. Under
/// the rule R3 reverses the 300 ms gap ran out 0.3 s in, and this reply was cut
/// with `op: "stream"` after its first chunk and before its second.
#[tokio::test]
async fn a_ping_run_longer_than_the_gap_still_lets_the_reply_finish() {
    let run = async {
        let mut steps = vec![Step::SseHead(200), Step::Chunk(DATA.to_vec())];
        steps.extend(pings(10, Duration::from_millis(100)));
        steps.push(Step::Chunk(DATA.to_vec()));
        steps.push(Step::Chunk(DONE.to_vec()));
        let f = start(vec![Route::post("/v1/chat/completions", vec![steps])]);
        let (mut stream, producer) = channel();
        // A 300 ms gap against a 100 ms ping interval, and a 2 s head: the run is
        // past the gap and inside the cap.
        let h = spawn_forward(
            f.port,
            &chat_req(),
            producer,
            Duration::from_millis(300),
            Duration::from_secs(2),
        );
        let started = std::time::Instant::now();
        let events = collect_until_terminal(&mut stream).await;
        h.await.expect("forward returns");
        let waited = started.elapsed();
        let content: String = events
            .iter()
            .map(|e| match e {
                GenEvent::Delta(d) => d.content.clone(),
                GenEvent::Done { .. } | GenEvent::Error(_) => String::new(),
            })
            .collect();
        assert_eq!(content, "aa", "the pings are not content and the reply is whole");
        assert!(
            matches!(
                events.last(),
                Some(GenEvent::Done {
                    finish_reason: FinishReason::Stop,
                    ..
                })
            ),
            "the reply ends done and not on a bound: {:?}",
            events.last()
        );
        // The 1 s of pings were waited through, not skipped to a timeout.
        assert!(
            waited >= Duration::from_millis(900),
            "the stream ended at {waited:?}, inside the ping run and not after it"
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
