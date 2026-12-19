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
use flowtilla_engine::generate::{FinishReason, GenEvent, GenRequest, GenStream, Lease};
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
    let reply: Vec<String> = (0..200).map(|n| format!("t{n}")).collect();
    let be = up(reply).await;
    let stream = be.generate(lease(0, 5), request(0)).await.expect("the engine answers");
    // Never read a token. The channel holds 64, so the producer stops at 64 and
    // reports the end; the request is out of the engine either way.
    assert!(wait_released(&be).await, "the engine never released the request");
    assert_eq!(be.generating(), 0);
    drop(stream);
}

/// The terminal event rides outside the bounded token channel (review item 2):
/// a producer whose channel is full drops its tokens as too slow, but the
/// `DONE`/`error` it reports must still reach the reader - Python's queue is
/// unbounded and its stream always ends (`serve/handler.py` 1070-1083 always
/// writes `[DONE]`), so "ended, and why" may never be the thing that gets lost.
#[tokio::test]
async fn the_terminal_event_survives_a_full_channel() {
    let (mut stream, producer) = flowtilla_engine::generate::channel();
    for n in 0..200 {
        // The channel holds 64; the rest are dropped as too slow, as designed.
        let _ = producer.token(&format!("t{n}"));
    }
    producer.done_simple(FinishReason::Cancel);
    producer.end();
    drop(producer);
    let mut seen = 0_usize;
    let mut finish = None;
    while let Some(event) = stream.next().await {
        match event {
            GenEvent::Delta(_) => seen += 1,
            GenEvent::Done { finish_reason, .. } => {
                finish = Some(finish_reason);
                break;
            }
            GenEvent::Error(err) => panic!("no error was reported: {err}"),
            GenEvent::Counted { .. } => {}
        }
    }
    assert_eq!(seen, 64, "the full channel kept its 64 tokens");
    assert_eq!(
        finish,
        Some(FinishReason::Cancel),
        "the end of a too-slow request still reaches its reader"
    );
}

/// The error half of the same rule: a failure reported onto a full channel is
/// read, not dropped.
#[tokio::test]
async fn the_error_survives_a_full_channel() {
    let (mut stream, producer) = flowtilla_engine::generate::channel();
    for n in 0..200 {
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

/// A reader that reads - just slower than the engine decodes - must still learn
/// how its request ended: the producer runs out of channel and reports the end,
/// and the end waits for the reader at the stream's tail.
#[tokio::test]
async fn a_slow_reader_still_gets_the_end() {
    let reply: Vec<String> = (0..100).map(|n| format!("t{n}")).collect();
    let be = up(reply).await;
    let mut stream = be.generate(lease(0, 5), request(0)).await.expect("the engine answers");
    let mut seen = Vec::new();
    let mut finish = None;
    while let Some(event) = stream.next().await {
        // The reader is slow: it naps between tokens, so the producer outruns
        // it and the channel fills.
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
    assert!(!seen.is_empty(), "the slow reader read its tokens");
    assert_eq!(
        finish,
        Some(FinishReason::Cancel),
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
