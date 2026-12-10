//! The unit-level drive of `LE1b` r2's pass hooks (`logs/briefs/le1b-r2s3.md` M1): a
//! `ShaperSink` pushed straight through `TokenSink`, where a session would drive it. Loaded
//! with `#[path]` from `tests/basalt_le1b_r2_e2e.rs`, as `data/le1b_r2/fixture.rs` is.

use flowtilla_engine::basalt::backend::session_task::TokenSink;
use flowtilla_engine::generate::FinishReason;

use crate::fixture::{sink_for, think_req, PASS1_N, PROMPT, REPLY};

/// M1: `next_pass` answered `Some` - the session is about to run pass 2 - and the client
/// cancels before that GEN goes out (`session_run_passes.rs` `PassEnd::CancelledBetween` ->
/// `finish_between_passes` -> `sink.finish(Cancel)`). The reply ends as a cancelled one
/// (`basalt @ 0db0a4faa, serve/service.py` 2274-2275 `if cancel.is_set(): finish = "cancel"`),
/// not with the `Continue` the pass BEFORE it left: that pass never ran, so the `end_pass`
/// `finish` takes is the one of the pass that is current - and for a pass that never ran the
/// Shaper has only just had `begin_pass`, so `end_pass(false, cancelled)` is `Done`/"cancel"
/// with no extras.
#[test]
fn a_cancel_between_passes_ends_on_cancel_not_on_the_stale_continue() {
    let mut sink = sink_for(&think_req(), Some(PROMPT));
    // The budget's cap: pass 1 drains at it (S1921-1922, S2145-2149) and the wrap-up close
    // (S2147, S2178-2180) answers `Next::Continue`, which is what makes the session run a
    // second pass at all.
    for id in &REPLY[..PASS1_N] {
        sink.push(*id, None);
    }
    assert!(
        sink.next_pass(FinishReason::Length).is_some(),
        "pass 1 drained at the budget's cap: the session runs pass 2"
    );
    let end = sink.finish(FinishReason::Cancel);
    assert_eq!(
        end.finish,
        FinishReason::Cancel,
        "S2274-2275: a cancelled reply says cancel, whatever the pass before left behind"
    );
}
