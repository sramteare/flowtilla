//! The LA4 fd fix on [`GenStream::drop`]: a drop **after the stream delivered
//! its terminal event** does nothing - the Python's `chunks.close()` on an
//! exhausted generator raises no `GeneratorExit`
//! (`basalt @ 0db0a4faa, serve/handler.py 1123-1130`: the streaming path ends
//! by exhausting the generator, and the only `close()` of that path is the
//! mid-stream `except OSError` one; the responses path's `closing` (L1155)
//! closes an exhausted generator, which Python's `close()` no-ops).
//!
//! * after a delivered [`GenEvent::Done`] (through the channel or through
//!   [`GenState`]'s terminal slot) and after a delivered [`GenEvent::Error`],
//!   a drop keeps [`cancelled`](GenState::cancelled) and
//!   [`consumer_left`](GenState::consumer_left) false;
//! * a drop **before** the end still sets both - unchanged from
//!   `generate_genstate_la4.rs`.
//!
//! Every await is bounded by [`tokio::time::timeout`].

use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::generate::{channel, FinishReason, GenEvent, GenState, GenStream, TOKEN_CHANNEL_CAPACITY};
use flowtilla_engine::outcome::EngineError;

/// How long a bounded read of the stream may take: a stall fails the test at
/// the bound instead of hanging the suite.
const READ: Duration = Duration::from_secs(5);

/// [`GenStream::next`] under [`tokio::time::timeout`].
async fn next_bounded(stream: &mut GenStream) -> Option<GenEvent> {
    match tokio::time::timeout(READ, stream.next()).await {
        Ok(event) => event,
        Err(err) => panic!("the stream stalled: {err}"),
    }
}

/// The end delivered through the channel: the drop after it is silent - no
/// cancel, no leaving.
#[tokio::test]
async fn after_done_a_drop_leaves_no_bits() {
    let (mut stream, producer) = channel();
    let state: Arc<GenState> = Arc::clone(stream.state());
    assert!(producer.token("a").is_ok(), "the channel is open and has room");
    producer.done_simple(FinishReason::Stop);
    assert!(matches!(next_bounded(&mut stream).await, Some(GenEvent::Delta(_))));
    assert!(matches!(next_bounded(&mut stream).await, Some(GenEvent::Done { .. })));
    drop(stream);
    assert!(
        !state.cancelled(),
        "a stream that delivered Done must not report a stop"
    );
    assert!(
        !state.consumer_left(),
        "a stream that delivered Done must not report a leaving"
    );
}

/// The same after the error end: the request has ended, the drop is silent.
#[tokio::test]
async fn after_error_a_drop_leaves_no_bits() {
    let (mut stream, producer) = channel();
    let state: Arc<GenState> = Arc::clone(stream.state());
    assert!(producer.token("a").is_ok(), "the channel is open and has room");
    producer.error(EngineError::Start("the engine died".to_string()));
    assert!(matches!(next_bounded(&mut stream).await, Some(GenEvent::Delta(_))));
    assert!(matches!(next_bounded(&mut stream).await, Some(GenEvent::Error(_))));
    drop(stream);
    assert!(
        !state.cancelled(),
        "a stream that delivered Error must not report a stop"
    );
    assert!(
        !state.consumer_left(),
        "a stream that delivered Error must not report a leaving"
    );
}

/// The terminal event delivered from [`GenState`]'s slot after a full channel
/// dropped it is an end too: the drop after it stays silent on both paths of
/// [`GenStream::next`].
#[tokio::test]
async fn a_done_read_from_the_state_slot_leaves_no_bits() {
    let (mut stream, producer) = channel();
    let state: Arc<GenState> = Arc::clone(stream.state());
    for _ in 0..TOKEN_CHANNEL_CAPACITY {
        assert!(producer.token("x").is_ok(), "the fresh channel holds it");
    }
    producer.done_simple(FinishReason::Stop); // full channel: the slot holds the end
    drop(producer); // close the channel so the tail can reach the slot
    for _ in 0..TOKEN_CHANNEL_CAPACITY {
        assert!(matches!(next_bounded(&mut stream).await, Some(GenEvent::Delta(_))));
    }
    assert!(matches!(next_bounded(&mut stream).await, Some(GenEvent::Done { .. })));
    assert!(next_bounded(&mut stream).await.is_none());
    drop(stream);
    assert!(!state.cancelled(), "the slot's end is an end too");
    assert!(!state.consumer_left(), "the slot's end is an end too");
}

/// The fix's other half: a stream dropped **before** its end is still the
/// consumer leaving - both bits set, as `generate_genstate_la4.rs` tests the
/// never-read stream.
#[tokio::test]
async fn a_drop_before_the_end_still_leaves() {
    let (mut stream, producer) = channel();
    let state: Arc<GenState> = Arc::clone(stream.state());
    assert!(producer.token("a").is_ok(), "the channel is open and has room");
    assert!(matches!(next_bounded(&mut stream).await, Some(GenEvent::Delta(_))));
    drop(stream);
    assert!(state.cancelled(), "a drop before the end is still a stop");
    assert!(
        state.consumer_left(),
        "a drop before the end is still the consumer leaving"
    );
}
