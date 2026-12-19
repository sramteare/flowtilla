//! The unit-level drive of `LE1b` r2's pass hooks (`logs/briefs/le1b-r2s3.md` M1): a
//! `ShaperSink` pushed straight through `TokenSink`, where a session would drive it. Loaded
//! with `#[path]` from `tests/basalt_le1b_r2_e2e.rs`, as `data/le1b_r2/fixture.rs` is.
//!
//! C1a round 3b adds the rendered prompt's ids cell (`PromptIdsCell`): `pass_step`/`resume_pass`
//! over the same drive, where the session's background encode answers the cell (run 2 wires it).

use std::sync::{Arc, OnceLock};

use flowtilla_engine::basalt::backend::session_task::{PassStep, PromptIdsCell, TokenSink};
use flowtilla_engine::generate::{FinishReason, GenRequest};

use crate::fixture::{sink_for, sink_with_cell, think_req, MAX_NEW, PASS1_N, PROMPT, REPLY};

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

/// The rendered prompt's ids (C1a round 3b): [`CELL_N`] known ids - the count Python's
/// `len(prompt.ids())` gives the first extension's `base_len` (S2257).
const CELL_N: usize = 37;

/// The cell's ids: arbitrary, but every one of them the test knows.
fn cell_ids() -> Vec<u32> {
    (1000..1000 + CELL_N)
        .map(|id| u32::try_from(id).expect("the fixture's ids fit a u32"))
        .collect()
}

/// A cell the background encode already answered (C1a round 3b): `Ok` of the ids, or the
/// encode's `Err` text.
fn cell_with(value: Result<Arc<[u32]>, String>) -> PromptIdsCell {
    let cell = OnceLock::new();
    cell.set(value).expect("a fresh cell takes one value");
    Arc::new(cell)
}

/// (u1) C1a round 3b: a rendered prompt whose ids are ALREADY in the cell continues exactly as
/// Python's does (`basalt @ 0db0a4faa, serve/service.py` 2257-2260): the words' prompt starts
/// with the prompt's own ids (S2258's `prompt + seg + extra`), and the reply offset is their
/// length - `base_len = len(prompt.ids())`, the shaper's base length set BEFORE the pass end so
/// `reply_at = base_len` lands on the ids (S2260).
#[test]
fn a_rendered_prompt_continues_with_its_ids_and_python_reply_offset() {
    let ids = cell_ids();
    let mut sink = sink_with_cell(&think_req(), cell_with(Ok(Arc::from(ids.as_slice()))));
    for id in &REPLY[..PASS1_N] {
        sink.push(*id, None);
    }
    match sink.pass_step(FinishReason::Length) {
        PassStep::Next(words) => {
            let prompt = words.prompt.expect("a continuation carries the whole prompt");
            assert_eq!(
                &prompt[..CELL_N],
                ids.as_slice(),
                "pass 2's prompt starts with the rendered prompt's own ids (S2258)"
            );
            assert_eq!(
                words.reply_at,
                Some(u32::try_from(CELL_N).expect("37 fits a u32")),
                "Python's `reply_at = base_len = len(prompt.ids())` (S2260)"
            );
        }
        other @ (PassStep::End | PassStep::Wait | PassStep::Fail(_)) => {
            panic!("the ids were ready: the pass continues, not {other:?}")
        }
    }
}

/// (u2) C1a round 3b: the same drive with the cell EMPTY - the encode is still running. The
/// pass may continue (the budget's wrap-up), so `pass_step` parks it (`Wait`, no `end_pass`);
/// the session fills the cell and asks `resume_pass`, and the parked pass continues with the
/// ids and Python's reply offset.
#[test]
fn a_continuation_before_the_ids_waits_then_continues() {
    let ids = cell_ids();
    let cell: PromptIdsCell = Arc::new(OnceLock::new());
    let mut sink = sink_with_cell(&think_req(), Arc::clone(&cell));
    for id in &REPLY[..PASS1_N] {
        sink.push(*id, None);
    }
    assert_eq!(
        sink.pass_step(FinishReason::Length),
        PassStep::Wait,
        "the pass may continue but the ids are not there: it parks without ending"
    );
    cell.set(Ok(Arc::from(ids.as_slice())))
        .expect("the encode fills the cell once");
    match sink.resume_pass() {
        PassStep::Next(words) => {
            let prompt = words.prompt.expect("a continuation carries the whole prompt");
            assert_eq!(
                &prompt[..CELL_N],
                ids.as_slice(),
                "the parked pass continues with the ids the cell answered (S2258)"
            );
            assert_eq!(
                words.reply_at,
                Some(u32::try_from(CELL_N).expect("37 fits a u32")),
                "Python's `reply_at = base_len = len(prompt.ids())` (S2260)"
            );
        }
        other @ (PassStep::End | PassStep::Wait | PassStep::Fail(_)) => {
            panic!("the cell is filled: the parked pass continues, not {other:?}")
        }
    }
}

/// (u3) C1a round 3b: the cell holds the encode's failure - the reply fails with its text,
/// whatever the pass would have done.
#[test]
fn a_failed_encode_fails_the_continuation() {
    let mut sink = sink_with_cell(&think_req(), cell_with(Err("x".to_string())));
    for id in &REPLY[..PASS1_N] {
        sink.push(*id, None);
    }
    assert_eq!(
        sink.pass_step(FinishReason::Length),
        PassStep::Fail("x".to_string()),
        "the cell holds the encode's `Err`: the reply fails with its text"
    );
}

/// (u4) C1a round 3b: a plain reply - thinking off, no budget to wrap, no call opening, no
/// quote - ends whatever the cell holds (`end_pass`'s S2156 guard: nothing to close, no
/// cancel), so an empty cell changes nothing: `End`, not `Wait`.
#[test]
fn a_reply_that_cannot_continue_does_not_wait() {
    // The request's own switch off (`ReasoningSpec.thinking` defaults to true): no budget to
    // wrap, no call opening, no quote.
    let mut req = GenRequest::text(String::new(), MAX_NEW);
    req.reasoning.thinking = false;
    let cell: PromptIdsCell = Arc::new(OnceLock::new());
    let mut sink = sink_with_cell(&req, Arc::clone(&cell));
    for id in &REPLY[..PASS1_N] {
        sink.push(*id, None);
    }
    assert_eq!(
        sink.pass_step(FinishReason::Length),
        PassStep::End,
        "the pass surely ends without ids: no wait, no parked shaper"
    );
}
