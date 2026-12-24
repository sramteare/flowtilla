//! Tests of the generation surface ([`flowtilla_engine::generate`]) on
//! `FakeBackend`: the lease the engine checks, the tokens and the end that come
//! back, and the two ways a request ends without its reply.
//!
//! Python: `serve/tests/test_router.py::SwapEngine.generate` (L74-88) and the
//! `("gen", name)` / `("done", name)` pair every router test reads back.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::time::Duration;

use flowtilla_engine::backend::Backend;
use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::generate::{
    Delta, FinishReason, GenEvent, GenRequest, GenStream, Lease, Timings, Usage, TOKEN_CHANNEL_CAPACITY,
};
use flowtilla_engine::outcome::EngineError;

mod common;

use common::{gen, spec, swallow};

/// How long these tests wait for the engine to release a request. The fake's
/// own bound is 10 s; these assert on the end arriving, not on it being slow.
const RELEASE: Duration = Duration::from_secs(5);

/// A request for `max_new` tokens of nothing in particular.
fn request(max_new: u32) -> GenRequest {
    GenRequest::text(String::new(), max_new)
}

/// A lease on replica `replica`, under generation `generation`.
fn lease(replica: u64, generation: u64) -> Lease {
    Lease { replica, generation }
}

/// Read a generation to its end: the tokens in order and the word the engine
/// stopped on. An engine failure is a test failure, not a value.
async fn drain(stream: &mut GenStream) -> (Vec<String>, Option<FinishReason>) {
    let mut seen = Vec::new();
    let mut finish = None;
    while let Some(event) = stream.next().await {
        match event {
            GenEvent::Delta(delta) => seen.push(delta.content),
            GenEvent::Done { finish_reason, .. } => {
                finish = Some(finish_reason);
                break;
            }
            GenEvent::Error(err) => panic!("the engine failed the request: {err}"),
            GenEvent::Counted { .. } => {}
        }
    }
    (seen, finish)
}

/// An engine that is up, under generation 5.
async fn up(reply: Vec<String>) -> FakeBackend {
    let be = FakeBackend::builder("A").reply(reply).build();
    be.start(&spec("A", &[0]), gen(5), swallow()).await.expect("start");
    be
}

/// Python: `serve/tests/test_router.py::Turns` - the request's tokens are the
/// answer, and the engine's `DONE` line says why it stopped.
#[tokio::test]
async fn the_tokens_and_the_end_come_back_in_order() {
    let be = up(vec!["one".into(), "two".into(), "three".into()]).await;
    let mut stream = be.generate(lease(0, 5), request(0)).await.expect("the engine answers");
    let (seen, finish) = drain(&mut stream).await;
    assert_eq!(seen, vec!["one", "two", "three"]);
    assert_eq!(finish, Some(FinishReason::Stop));
    // The engine has released it: the turn may end.
    assert!(stream.wait_ended(RELEASE).await);
    assert_eq!(be.generating(), 0);
    assert_eq!(
        be.log().tuples(),
        vec![
            ("start".to_string(), "A".to_string()),
            ("gen".to_string(), "A".to_string()),
            ("done".to_string(), "A".to_string()),
        ]
    );
}

/// Python: no test; covers `serve/engine/process.py` L5-23, the wire contract
/// this `Backend` shape re-asks: `GEN <max_new>` asks for the cap and the
/// `DONE`/`BDONE` line answers with its finish word - the cap cuts the reply
/// and the engine says `length`.
#[tokio::test]
async fn a_cap_cuts_the_reply_and_says_length() {
    let be = up(vec!["one".into(), "two".into(), "three".into()]).await;
    let mut stream = be.generate(lease(0, 5), request(2)).await.expect("the engine answers");
    let (seen, finish) = drain(&mut stream).await;
    assert_eq!(seen, vec!["one", "two"]);
    assert_eq!(finish, Some(FinishReason::Length));
}

/// `docs/design.md` §3.2: "a session refuses a lease of an older generation".
/// The engine the router replaced has moved on, and the request that names the
/// generation before it is refused rather than run on the wrong engine.
#[tokio::test]
async fn a_lease_of_an_older_generation_is_refused() {
    let be = up(vec!["one".into()]).await;
    let err = be
        .generate(lease(0, 4), request(0))
        .await
        .expect_err("the lease is stale");
    assert!(
        matches!(err, EngineError::Died { .. }),
        "a stale lease reads as an engine that has moved on: {err}"
    );
    // Nothing was recorded: the request never reached the engine.
    assert_eq!(be.generating(), 0);
    assert!(!be.log().tuples().iter().any(|(kind, _)| kind == "gen"));
}

/// A generation on an engine that was never started is refused too: the lease
/// names a replica whose engine is not up.
#[tokio::test]
async fn a_generation_on_an_engine_that_is_not_up_is_refused() {
    let be = FakeBackend::builder("A").build();
    let err = be
        .generate(lease(0, 1), request(0))
        .await
        .expect_err("the engine is down");
    assert!(matches!(err, EngineError::Died { .. }), "{err}");
    assert_eq!(be.generating(), 0);
}

/// A consumer that stops reading cancels the request, and the engine still
/// reports its end - the `finally` of Python's `SwapEngine.generate`, which runs
/// for every way out.
#[tokio::test]
async fn a_consumer_that_stops_reading_cancels_and_the_engine_still_ends() {
    let be = up(vec!["one".into(), "two".into()]).await;
    let stream = be.generate(lease(0, 5), request(0)).await.expect("the engine answers");
    // Read nothing and let go: dropping the stream is the cancel.
    drop(stream);
    assert!(wait_released(&be).await, "the engine never released the request");
    assert_eq!(be.generating(), 0);
    assert!(be.log().tuples().contains(&("done".to_string(), "A".to_string())));
}

/// The bound of the token channel: a consumer that never reads fills it and is
/// cancelled as too slow rather than allowed to grow the session's memory
/// (`docs/design.md` §3.2, `generate.rs`'s `Stopped::TooSlow`).
#[tokio::test]
async fn a_consumer_that_never_reads_is_cancelled_as_too_slow() {
    let reply: Vec<String> = (0..TOKEN_CHANNEL_CAPACITY + 136).map(|n| format!("t{n}")).collect();
    let be = up(reply).await;
    let stream = be.generate(lease(0, 5), request(0)).await.expect("the engine answers");
    // Never read a token. The channel holds TOKEN_CHANNEL_CAPACITY, so the producer stops at its capacity and
    // reports the end; the request is out of the engine either way.
    assert!(wait_released(&be).await, "the engine never released the request");
    assert_eq!(be.generating(), 0);
    drop(stream);
}

/// The terminal event rides outside the bounded token channel (review item 2):
/// a producer whose channel is full drops its tokens as too slow, but the
/// `DONE`/`error` it reports must still reach the reader - Python's queue is
/// unbounded and its stream always ends (`serve/handler.py` 1070-1083 always
/// writes `[DONE]`), so "ended, and why" may never be the thing that gets lost:
/// a too-slow end arrives as the cut-off error (T4.5).
#[tokio::test]
async fn the_terminal_event_survives_a_full_channel() {
    let (mut stream, producer) = flowtilla_engine::generate::channel();
    for n in 0..TOKEN_CHANNEL_CAPACITY + 136 {
        // The channel holds TOKEN_CHANNEL_CAPACITY; the rest are dropped as too slow, as designed.
        let _ = producer.token(&format!("t{n}"));
    }
    producer.done_simple(FinishReason::Cancel);
    producer.end();
    drop(producer);
    assert!(stream.state().too_slow());
    let mut seen = 0_usize;
    let mut terminal = None;
    while let Some(event) = stream.next().await {
        match event {
            GenEvent::Delta(_) => seen += 1,
            GenEvent::Done { .. } => panic!("a too-slow request ended with a clean finish"),
            GenEvent::Error(err) => {
                terminal = Some(GenEvent::Error(err));
                break;
            }
            GenEvent::Counted { .. } => {}
        }
    }
    assert_eq!(seen, TOKEN_CHANNEL_CAPACITY, "the full channel kept its tokens");
    match terminal {
        Some(GenEvent::Error(EngineError::Failed {
            status: Some(503),
            kind,
            message,
        })) => {
            assert_eq!(kind, "server_error");
            assert!(message.contains("cut off"), "{message}");
        }
        other => panic!("the too-slow end arrives as the cut-off error, got {other:?}"),
    }
}

/// The error half of the same rule: a failure reported onto a full channel is
/// read, not dropped.
#[tokio::test]
async fn the_error_survives_a_full_channel() {
    let (mut stream, producer) = flowtilla_engine::generate::channel();
    for n in 0..TOKEN_CHANNEL_CAPACITY + 136 {
        let _ = producer.token(&format!("t{n}"));
    }
    producer.error(EngineError::Died {
        note: "the engine died".to_string(),
    });
    producer.end();
    drop(producer);
    let mut last = None;
    while let Some(event) = stream.next().await {
        last = Some(event);
    }
    assert!(
        matches!(last, Some(GenEvent::Error(_))),
        "the failure reaches its reader, got {last:?}"
    );
}

/// T4.5 soft stops: a reader that falls a few hundred events behind - a
/// scheduling hiccup at 400 tok/s, not a gone client - still gets the answer
/// that follows the reasoning, and the request is not cancelled. With the old
/// 64-event channel the producer cancelled at event 65 and the answer was lost.
#[tokio::test]
async fn a_reader_300_events_behind_still_gets_the_answer() {
    let (mut stream, producer) = flowtilla_engine::generate::channel();
    for n in 0..300 {
        let delta = Delta {
            reasoning: format!("r{n}"),
            ..Delta::default()
        };
        assert!(producer.delta(&delta).is_ok(), "reasoning delta {n} goes through");
    }
    let answer = Delta {
        content: "the answer".to_string(),
        ..Delta::default()
    };
    assert!(producer.delta(&answer).is_ok(), "the answer goes through");
    producer.done_stopped(FinishReason::Stop, Usage::default(), Timings::default(), None);
    producer.end();
    drop(producer);
    let mut reasoning = 0_usize;
    let mut content = String::new();
    let mut finish = None;
    while let Some(event) = stream.next().await {
        match event {
            GenEvent::Delta(delta) => {
                if !delta.reasoning.is_empty() {
                    reasoning += 1;
                }
                content.push_str(&delta.content);
            }
            GenEvent::Done { finish_reason, .. } => {
                finish = Some(finish_reason);
                break;
            }
            GenEvent::Error(err) => panic!("no error was reported: {err}"),
            GenEvent::Counted { .. } => {}
        }
    }
    assert_eq!(reasoning, 300, "every reasoning delta arrived");
    assert_eq!(content, "the answer", "the answer after the reasoning arrived");
    assert_eq!(finish, Some(FinishReason::Stop));
    assert!(!stream.state().cancelled(), "a lagging reader is not cancelled");
    assert!(!stream.state().too_slow(), "a lagging reader is not too slow");
}

/// A reader that reads - just slower than the engine decodes - gets every token and the engine's own end: 100 events never fill the channel (T4.5).
#[tokio::test]
async fn a_slow_reader_still_gets_the_end() {
    let reply: Vec<String> = (0..100).map(|n| format!("t{n}")).collect();
    let be = up(reply).await;
    let mut stream = be.generate(lease(0, 5), request(0)).await.expect("the engine answers");
    let mut seen = Vec::new();
    let mut finish = None;
    while let Some(event) = stream.next().await {
        // The reader is slow: it naps between tokens, but 100 events never fill the channel.
        tokio::time::sleep(Duration::from_millis(2)).await;
        match event {
            GenEvent::Delta(delta) => seen.push(delta.content),
            GenEvent::Done { finish_reason, .. } => {
                finish = Some(finish_reason);
                break;
            }
            GenEvent::Error(err) => panic!("the engine failed the request: {err}"),
            GenEvent::Counted { .. } => {}
        }
    }
    assert_eq!(seen.len(), 100, "the slow reader read every token");
    assert_eq!(
        finish,
        Some(FinishReason::Stop),
        "the end the engine reported reaches even a slow reader"
    );
    assert!(stream.wait_ended(RELEASE).await);
}

/// Wait, bounded, for the engine's request count to come back to zero.
async fn wait_released(be: &FakeBackend) -> bool {
    for _ in 0..500 {
        if be.generating() == 0 {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    false
}
