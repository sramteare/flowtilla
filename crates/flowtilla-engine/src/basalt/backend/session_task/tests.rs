//! Unit tests for [`super::session_task`] (the `LE1b` r1a split: the 400-line rule).

use super::*;

/// `LE1b` r1a: `ByteSink` takes the trait's pass defaults - it never replaces the first
/// pass's words and never asks for another one.
#[test]
fn byte_sink_takes_the_pass_defaults() {
    let mut sink = ByteSink::new();
    assert!(
        sink.first_pass().is_none(),
        "ByteSink keeps the request's own first pass"
    );
    assert!(
        sink.next_pass(FinishReason::Stop).is_none(),
        "ByteSink never asks for another pass"
    );
}
