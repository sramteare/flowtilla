//! The LA4 hook on [`GenState`]: a consumer that **left** (its [`GenStream`]
//! dropped - the Python's `chunks.close()`, `serve/handler.py` L1108) is
//! told apart from one that **cancelled** (a `cancel()` while still reading).
//!
//! * a drop sets both bits: [`cancelled`](GenState::cancelled) and
//!   [`consumer_left`](GenState::consumer_left);
//! * [`cancel`](GenState::cancel) sets only the cancel bit;
//! * `cancel()` then a drop sets both, and a drop alone keeps
//!   `cancelled()` - the old plain-cancel behavior every producer and route
//!   reads (`openai_child/stream.rs`, `mock.rs`, the server's `chat.rs`);
//! * the stopped notification follows the pattern documented on
//!   [`stopped_notify`](GenState::stopped_notify): `enable()` the wait
//!   **before** reading the bits (`Notify::notify_waiters` stores no permit),
//!   and the wait is bounded here by [`tokio::time::timeout`], never unbounded.

use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::generate::{channel, GenState};

/// How long a waiter may take to wake: a lost wake-up fails the test at the
/// bound instead of hanging the suite.
const WAKE: Duration = Duration::from_secs(5);

/// A request whose stream is dropped leaves: the consumer is gone, which is
/// also a stop - `cancelled()` stays true, as it was when the drop only
/// called `cancel()`.
#[test]
fn a_dropped_stream_is_cancelled_and_left() {
    let (stream, _producer) = channel();
    let state: Arc<GenState> = Arc::clone(stream.state());
    assert!(!state.cancelled());
    assert!(!state.consumer_left());
    drop(stream);
    assert!(state.cancelled(), "a drop must still read as a stop");
    assert!(state.consumer_left(), "a drop is the consumer leaving");
}

/// A plain `cancel()` asks the still-reading consumer's request to stop and
/// says nothing about it leaving.
#[test]
fn a_cancel_is_not_a_leaving() {
    let (stream, _producer) = channel();
    let state: Arc<GenState> = Arc::clone(stream.state());
    stream.cancel();
    assert!(state.cancelled());
    assert!(!state.consumer_left());
}

/// A cancel followed by the consumer's leaving keeps both bits: the stronger
/// of the two is what the session task's core gets.
#[test]
fn a_cancel_then_a_drop_sets_both_bits() {
    let (stream, _producer) = channel();
    let state: Arc<GenState> = Arc::clone(stream.state());
    stream.cancel();
    assert!(state.cancelled());
    assert!(!state.consumer_left());
    drop(stream);
    assert!(state.cancelled());
    assert!(state.consumer_left());
}

/// The [`stopped_notify`](GenState::stopped_notify) pattern, followed exactly:
/// register (`enable`), read the bits, then wait - and the `leave()` the
/// stream's drop raises wakes the registered wait. Without the `enable()` the
/// drop's `notify_waiters()` would land on no registered wait and this test
/// would sit out its bound.
#[tokio::test]
async fn a_registered_wait_wakes_on_the_streams_leave() {
    let (stream, _producer) = channel();
    let state: Arc<GenState> = Arc::clone(stream.state());

    let mut stopped = std::pin::pin!(state.stopped_notify());
    stopped.as_mut().enable();
    assert!(
        !state.cancelled() && !state.consumer_left(),
        "no stop may have landed before the enable"
    );

    drop(stream);

    assert!(
        tokio::time::timeout(WAKE, stopped.as_mut()).await.is_ok(),
        "the leave did not wake the wait registered before the bits were read"
    );
    assert!(state.cancelled());
    assert!(state.consumer_left());
}

/// The same wait from a blocked task: the waiter parks on the notification
/// and a later `leave()` in the run loop's task wakes it - the session
/// task's `stop_wake` shape, bounded.
#[tokio::test]
async fn a_blocked_waiter_wakes_on_leave() {
    let (stream, _producer) = channel();
    let state: Arc<GenState> = Arc::clone(stream.state());
    let waiter = tokio::spawn(async move {
        let mut stopped = std::pin::pin!(state.stopped_notify());
        stopped.as_mut().enable();
        let clean_before = !state.cancelled() && !state.consumer_left();
        let woke = tokio::time::timeout(WAKE, stopped.as_mut()).await.is_ok();
        (clean_before, woke, state.cancelled(), state.consumer_left())
    });
    // Let the waiter register on the notification and park on it.
    tokio::task::yield_now().await;

    drop(stream);

    let (clean_before, woke, cancelled, left) = match tokio::time::timeout(WAKE, waiter).await {
        Ok(Ok(outcome)) => outcome,
        Ok(Err(err)) => panic!("the waiter task died: {err:?}"),
        Err(err) => panic!("the waiter did not finish after the leave: {err}"),
    };
    assert!(
        clean_before,
        "the waiter read the bits after registering, before any stop"
    );
    assert!(woke, "the leave must wake the registered wait");
    assert!(cancelled);
    assert!(left);
}
