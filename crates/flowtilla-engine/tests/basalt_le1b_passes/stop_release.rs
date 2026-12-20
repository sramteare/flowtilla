//! `LE1b` run r1c3: the SINK's stop on a batched engine - review H1 of 5cac8f6. A stop string
//! or an `EndPass` `break` never sets the request's `cancel` (`basalt @ 0db0a4faa,
//! serve/engine/process.py` 1253-1257): `_release_slot_when_done` WAITS for the slot's `BDONE`
//! (P1254-P1255, only a client `cancel` arriving meanwhile cuts it short to the 2.0 s "wait"),
//! frees the slot on it, and only then does `gen.close()` return and the pass loop go on - the
//! Done's figures are the `BDONE`'s, and the next pass takes whatever `pick_slot` gives (the
//! old slot is free again by then, process.py 1584-1640).

use std::sync::{mpsc, Arc};
use std::time::Duration;

use crate::helpers::{collect_all, Ended, Served};
use flowtilla_engine::basalt::backend::session_task::{ByteSink, PassWords, SinkEnd, SinkFacts, SinkMaker, TokenSink};
use flowtilla_engine::generate::{FinishReason, GenEvent, GenRequest};

/// A solo engine (no `--max-running`: no batch slots, so the pass runs on
/// the `SoloCore`, as `stop_bound.rs`'s `SOLO_LATE3`) with the `--late-done`
/// hold: the first solo `DONE` with finish word `cancel` (the soft STOP's
/// DONE) is held 3 s, marking `LATEDONE` in the `--log` file
/// (`fake_ext.py:181-186`), so a cancel raised once the soft `STOP` is on
/// stdin is guaranteed to land before that `DONE`.
const LATE_DONE3: &[&str] = &["--late-done", "3"];

/// The fake words: two slots, `continuous=1` (slot streams), and the first slot's `BDONE` held
/// 3 s - over the 2.0 s `BDONE_WAIT_S`, so a release that took the WAIT path is told from one
/// that waits for the `BDONE` (r1c2 mixed them up).
const LATE3: &[&str] = &["--max-running", "2", "--continuous", "--late-bdone", "3"];

/// `LATE3` plus `--hold-bt-for-bstop` (FLAKE-LE1B-STOP r2): the fake holds its later `BT `
/// lines until the sink's `BSTOP` is queued on its stdin, so the run ends only through the
/// stop, whatever the load.
const LATE3_HOLD: &[&str] = &[
    "--max-running",
    "2",
    "--continuous",
    "--late-bdone",
    "3",
    "--hold-bt-for-bstop",
];

/// The one-slot batched engine (the fake publishes a single slot only with an explicit
/// `--fit`, `fake_batch.py:78-81`, r1c3): the follow-up request has no other slot to take.
const LATE3_ONE: &[&str] = &["--max-running", "1", "--fit", "1", "--continuous", "--late-bdone", "3"];

/// The Shaper's `EndPass` shape: STOPS the engine (`wants_stop` from its 2nd push) and
/// `next_pass` says `Some` once (extend with the ids it got plus `[9, 9]`, cap 3, the reply
/// mark at the first prompt's length), then `None`. The stop arms once.
pub(super) struct EndPassWrap {
    body: ByteSink,
    ids: Vec<u32>,
    first_len: u32,
    pushed: usize,
    stop_armed: bool,
    asked: u32,
}

impl EndPassWrap {
    pub(super) fn new(facts: &SinkFacts) -> Self {
        let ids = facts.prompt_ids.as_ref().map_or_else(Vec::new, |ids| ids.to_vec());
        Self {
            body: ByteSink::new(),
            first_len: u32::try_from(ids.len()).unwrap_or(u32::MAX),
            ids,
            pushed: 0,
            stop_armed: true,
            asked: 0,
        }
    }
}

impl TokenSink for EndPassWrap {
    fn push(
        &mut self,
        id: u32,
        logprobs: Option<flowtilla_engine::basalt::wire::Logprobs>,
    ) -> flowtilla_engine::generate::Delta {
        self.pushed += 1;
        self.ids.push(id);
        self.body.push(id, logprobs)
    }

    fn wants_stop(&self) -> bool {
        self.stop_armed && self.pushed >= 2
    }

    fn first_pass(&mut self) -> Option<PassWords> {
        Some(PassWords {
            prompt: None,
            cap: 8,
            ban_ids: Vec::new(),
            reply_at: Some(self.first_len),
            grammar_at: None,
        })
    }

    fn next_pass(&mut self, engine: FinishReason) -> Option<PassWords> {
        let _ = engine;
        self.asked += 1;
        if self.asked > 1 {
            return None;
        }
        self.stop_armed = false;
        let mut prompt = self.ids.clone();
        prompt.extend_from_slice(&[9, 9]);
        Some(PassWords {
            prompt: Some(prompt),
            cap: 3,
            ban_ids: Vec::new(),
            reply_at: Some(self.first_len),
            grammar_at: None,
        })
    }

    fn finish(&mut self, engine: FinishReason) -> SinkEnd {
        self.body.finish(engine)
    }
}

/// The stop-string shape: the sink's stop and NO next pass (`next_pass` stays the trait's
/// `None`); what the pass owes is the `BDONE` the release waits for.
struct StopWrap {
    body: ByteSink,
    pushed: usize,
}

impl TokenSink for StopWrap {
    fn push(
        &mut self,
        id: u32,
        logprobs: Option<flowtilla_engine::basalt::wire::Logprobs>,
    ) -> flowtilla_engine::generate::Delta {
        self.pushed += 1;
        self.body.push(id, logprobs)
    }

    fn wants_stop(&self) -> bool {
        self.pushed >= 2
    }

    fn finish(&mut self, engine: FinishReason) -> SinkEnd {
        self.body.finish(engine)
    }
}

/// P4.10 soft-stop sink: `wants_stop_soon` from its 3rd push, never `wants_stop`;
/// `next_pass` says `Some` once (cap 3) then `None`, disarming the soft ask for
/// pass 2. The pass ends on the engine's own BDONE/DONE and the reply runs on.
pub(super) struct SoftWrap {
    body: ByteSink,
    ids: Vec<u32>,
    first_len: u32,
    pushed: usize,
    soft_armed: bool,
    asked: u32,
}

impl SoftWrap {
    fn new(facts: &SinkFacts) -> Self {
        let ids = facts.prompt_ids.as_ref().map_or_else(Vec::new, |ids| ids.to_vec());
        Self {
            body: ByteSink::new(),
            first_len: u32::try_from(ids.len()).unwrap_or(u32::MAX),
            ids,
            pushed: 0,
            soft_armed: true,
            asked: 0,
        }
    }
}

impl TokenSink for SoftWrap {
    fn push(
        &mut self,
        id: u32,
        logprobs: Option<flowtilla_engine::basalt::wire::Logprobs>,
    ) -> flowtilla_engine::generate::Delta {
        self.pushed += 1;
        self.ids.push(id);
        self.body.push(id, logprobs)
    }

    fn wants_stop_soon(&self) -> bool {
        self.soft_armed && self.pushed >= 3
    }

    fn first_pass(&mut self) -> Option<PassWords> {
        Some(PassWords {
            prompt: None,
            cap: 8,
            ban_ids: Vec::new(),
            reply_at: Some(self.first_len),
            grammar_at: None,
        })
    }

    fn next_pass(&mut self, engine: FinishReason) -> Option<PassWords> {
        let _ = engine;
        self.asked += 1;
        if self.asked > 1 {
            return None;
        }
        self.soft_armed = false;
        let mut prompt = self.ids.clone();
        prompt.extend_from_slice(&[9, 9]);
        Some(PassWords {
            prompt: Some(prompt),
            cap: 3,
            ban_ids: Vec::new(),
            reply_at: Some(self.first_len),
            grammar_at: None,
        })
    }

    fn finish(&mut self, engine: FinishReason) -> SinkEnd {
        self.body.finish(engine)
    }
}

/// Like `SoftWrap`, but a `Cancel` engine finish ends the reply (the way the
/// real Shaper's `end_of_pass` reads `Cancel` as a client cancel): `next_pass`
/// returns `None` on `Cancel` and otherwise runs one more pass (cap 3). Every
/// engine value `next_pass` saw is recorded in the shared `seen`, so a test can
/// pin that a delivered soft stop never presented it with `Cancel`.
pub(super) struct SoftCancelWrap {
    body: ByteSink,
    ids: Vec<u32>,
    first_len: u32,
    pushed: usize,
    soft_armed: bool,
    asked: u32,
    seen: mpsc::Sender<FinishReason>,
}

impl SoftCancelWrap {
    fn new(facts: &SinkFacts, seen: mpsc::Sender<FinishReason>) -> Self {
        let ids = facts.prompt_ids.as_ref().map_or_else(Vec::new, |ids| ids.to_vec());
        Self {
            body: ByteSink::new(),
            first_len: u32::try_from(ids.len()).unwrap_or(u32::MAX),
            ids,
            pushed: 0,
            soft_armed: true,
            asked: 0,
            seen,
        }
    }
}

impl TokenSink for SoftCancelWrap {
    fn push(
        &mut self,
        id: u32,
        logprobs: Option<flowtilla_engine::basalt::wire::Logprobs>,
    ) -> flowtilla_engine::generate::Delta {
        self.pushed += 1;
        self.ids.push(id);
        self.body.push(id, logprobs)
    }

    fn wants_stop_soon(&self) -> bool {
        self.soft_armed && self.pushed >= 3
    }

    fn first_pass(&mut self) -> Option<PassWords> {
        Some(PassWords {
            prompt: None,
            cap: 8,
            ban_ids: Vec::new(),
            reply_at: Some(self.first_len),
            grammar_at: None,
        })
    }

    fn next_pass(&mut self, engine: FinishReason) -> Option<PassWords> {
        let _ = self.seen.send(engine);
        if engine == FinishReason::Cancel {
            return None;
        }
        self.asked += 1;
        if self.asked > 1 {
            return None;
        }
        self.soft_armed = false;
        let mut prompt = self.ids.clone();
        prompt.extend_from_slice(&[9, 9]);
        Some(PassWords {
            prompt: Some(prompt),
            cap: 3,
            ban_ids: Vec::new(),
            reply_at: Some(self.first_len),
            grammar_at: None,
        })
    }

    fn finish(&mut self, engine: FinishReason) -> SinkEnd {
        self.body.finish(engine)
    }
}

/// P4.10: a sink's soft ask delivers exactly one BSTOP on a batch slot, the
/// tokens the engine still writes reach the stream (a Cancel delivery would
/// swallow them), the pass ends on the BDONE, and the next pass runs to Length.
#[tokio::test]
async fn a_soft_stop_delivers_one_bstop_and_the_next_pass_answers() {
    let maker: SinkMaker = Arc::new(|_request: &GenRequest, facts: &SinkFacts| Box::new(SoftWrap::new(facts)));
    let engine = Served::tee("soft-bstop", maker, LATE3_HOLD);
    let _guard = engine.start(1).await;
    let mut stream = engine.generate_session(vec![97, 98, 99], 8, 1, "conv-soft").await;
    let ended = collect_all(&mut stream).await;
    assert_eq!(engine.stdin_count("BSTOP"), 1, "ONE BSTOP on stdin: {ended:?}");
    assert!(
        ended.text.len() >= 4,
        "the token after the BSTOP still reaches the stream (not a cancel): {:?}",
        ended.text
    );
    assert_eq!(
        ended.finish,
        FinishReason::Length,
        "pass 2 runs to its cap, not a cancel"
    );
    assert_eq!(engine.runs().len(), 2, "two passes: {ended:?}");
    engine.unload().await;
}

/// P4.10 solo: a sink's soft ask writes exactly one STOP and the run ends on
/// the engine's own DONE.
#[tokio::test]
async fn a_soft_stop_on_a_solo_run_writes_one_stop() {
    let maker: SinkMaker = Arc::new(|_request: &GenRequest, facts: &SinkFacts| Box::new(SoftWrap::new(facts)));
    let engine = Served::tee("soft-solo", maker, &["--max-running", "2"]);
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(vec![97, 98, 99], 8, 1).await;
    let ended: Ended = collect_all(&mut stream).await;
    assert_eq!(engine.stop_count(), 1, "ONE STOP on stdin - and it ended: {ended:?}");
    assert!(ended.text.len() >= 3, "the tokens before the stop streamed: {ended:?}");
    // StopSoon, not a hard stop/cancel: the run ended on the engine's own
    // DONE (not Cancel) and the next pass ran to its cap.
    assert_ne!(
        ended.finish,
        FinishReason::Cancel,
        "a soft stop is not a cancel: {ended:?}"
    );
    assert_eq!(
        ended.finish,
        FinishReason::Length,
        "the next pass ran to its cap: {ended:?}"
    );
    assert_eq!(engine.runs().len(), 2, "two runs (pass 1 and the next pass): {ended:?}");
    engine.unload().await;
}

/// P4.10 soft stop on a batch slot: the soft-stopped pass's `BDONE` says
/// `cancel`, but the soft stop was delivered and nobody cancelled, so the
/// sink must see a drained pass (not `Cancel`), run the next pass, and the
/// reply ends `Length` - not the 503-style `Cancel` ending.
#[tokio::test]
async fn a_soft_stop_batch_pass_keeps_the_next_pass_after_a_cancel_bdone() {
    let (seen_tx, seen_rx) = mpsc::channel();
    let maker: SinkMaker =
        Arc::new(move |_request: &GenRequest, facts: &SinkFacts| Box::new(SoftCancelWrap::new(facts, seen_tx.clone())));
    let engine = Served::tee("soft-cancel-bstop", maker, LATE3_HOLD);
    let _guard = engine.start(1).await;
    let mut stream = engine
        .generate_session(vec![97, 98, 99], 8, 1, "conv-soft-cancel")
        .await;
    let ended = collect_all(&mut stream).await;
    assert_eq!(engine.stdin_count("BSTOP"), 1, "ONE BSTOP on stdin: {ended:?}");
    assert_eq!(
        ended.finish,
        FinishReason::Length,
        "pass 2 runs to its cap, not a cancel"
    );
    assert_eq!(engine.runs().len(), 2, "two passes: {ended:?}");
    let mut seen = Vec::new();
    while let Ok(value) = seen_rx.try_recv() {
        seen.push(value);
    }
    assert_eq!(seen.len(), 2, "both pass ends reached next_pass: {seen:?}");
    assert!(
        !seen.contains(&FinishReason::Cancel),
        "the sink saw no Cancel for a delivered soft stop: {seen:?}"
    );
    engine.unload().await;
}

/// P4.10 soft stop on a solo run: the soft-stopped run's `DONE` says
/// `cancel`, but the soft stop was delivered and nobody cancelled, so the
/// sink must see a drained pass (not `Cancel`), run the next pass, and the
/// reply ends `Length`.
#[tokio::test]
async fn a_soft_stop_solo_pass_keeps_the_next_pass_after_a_cancel_done() {
    let (seen_tx, seen_rx) = mpsc::channel();
    let maker: SinkMaker =
        Arc::new(move |_request: &GenRequest, facts: &SinkFacts| Box::new(SoftCancelWrap::new(facts, seen_tx.clone())));
    let engine = Served::tee("soft-cancel-solo", maker, &["--max-running", "2"]);
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(vec![97, 98, 99], 8, 1).await;
    let ended: Ended = collect_all(&mut stream).await;
    assert_eq!(engine.stop_count(), 1, "ONE STOP on stdin: {ended:?}");
    assert_eq!(
        ended.finish,
        FinishReason::Length,
        "the next pass ran to its cap: {ended:?}"
    );
    assert_eq!(engine.runs().len(), 2, "two runs (pass 1 and the next pass): {ended:?}");
    let mut seen = Vec::new();
    while let Ok(value) = seen_rx.try_recv() {
        seen.push(value);
    }
    assert_eq!(seen.len(), 2, "both pass ends reached next_pass: {seen:?}");
    assert!(
        !seen.contains(&FinishReason::Cancel),
        "the sink saw no Cancel for a delivered soft stop: {seen:?}"
    );
    engine.unload().await;
}

/// A real client cancel after a soft stop's `STOP` was already written still
/// ends `Cancel`: the fix that reads a delivered soft stop's `cancel` word as
/// a drained pass must not hide a cancel the client actually raised. Merged
/// from `a_client_cancel_with_a_soft_stop_still_ends_cancel` and
/// `a_client_cancel_with_a_soft_stop_delivers_only_the_cancel`, which after
/// the `--late-done` hold pin the same order: wait until the soft `STOP` is
/// on stdin, then cancel before the held `DONE` can arrive, so both pin
/// finish `Cancel`, the sink seeing `Cancel`, one run, and exactly two
/// `STOP`s (see below).
#[tokio::test]
async fn a_client_cancel_after_the_soft_stop_was_written_ends_cancel() {
    let (seen_tx, seen_rx) = mpsc::channel();
    let maker: SinkMaker =
        Arc::new(move |_request: &GenRequest, facts: &SinkFacts| Box::new(SoftCancelWrap::new(facts, seen_tx.clone())));
    let engine = Served::tee("cancel-after-soft-stop", maker, LATE_DONE3);
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(vec![97, 98, 99], 8, 1).await;
    // Deterministic: the soft `STOP` is on stdin (the sink's `wants_stop_soon`
    // arms on its 3rd push), and the `--late-done` hold keeps the soft
    // STOP's `DONE` `cancel` back for 3 s, so this cancel lands before it.
    assert!(
        wait_for_stop_count(&engine, 1).await,
        "the soft STOP reached stdin: {}",
        engine.stop_count()
    );
    stream.state().cancel();
    let ended = collect_all(&mut stream).await;
    assert!(
        engine.log_has("LATEDONE"),
        "the soft STOP's DONE was held, so the cancel landed before it: {ended:?}"
    );
    assert_eq!(
        ended.finish,
        FinishReason::Cancel,
        "the client's cancel ends it, soft stop or not: {ended:?}"
    );
    let mut seen = Vec::new();
    while let Ok(value) = seen_rx.try_recv() {
        seen.push(value);
    }
    assert!(
        seen.contains(&FinishReason::Cancel),
        "the sink saw the cancel as a cancel, not as a drained pass: {seen:?}"
    );
    assert_eq!(engine.runs().len(), 1, "no next pass after a client cancel: {ended:?}");
    // Exactly TWO `STOP`s: the soft stop's `STOP` (`solo.rs:198-203`,
    // `I::StopSoon` with `Soft::NotSent`) and the drain's `STOP`
    // (`solo.rs:191-196` `I::Cancel` -> `enter_drain`, `solo.rs:320-323`).
    // `enter_drain` sends a `STOP` whenever `can_stop` regardless of
    // `Soft::Sent`, and `I::StopSoon` is ignored once `Draining`
    // (`solo.rs:315`), so no `StopSoon` is delivered alongside or after the
    // cancel - a third `STOP` would mean the soft ask was re-sent.
    assert_eq!(
        engine.stop_count(),
        2,
        "soft STOP + drain STOP, no StopSoon re-sent: {ended:?}"
    );
    engine.unload().await;
}

/// Soft AND hard stop in the same step: only the hard stop's inputs are
/// delivered. A `StopSoon` delivered alongside would write a second `STOP`
/// on the solo run (the soft `STOP`, then the close's `finally` `STOP`).
struct SoftAndHard {
    body: ByteSink,
    pushed: usize,
}

impl TokenSink for SoftAndHard {
    fn push(
        &mut self,
        id: u32,
        logprobs: Option<flowtilla_engine::basalt::wire::Logprobs>,
    ) -> flowtilla_engine::generate::Delta {
        self.pushed += 1;
        self.body.push(id, logprobs)
    }

    fn wants_stop(&self) -> bool {
        self.pushed >= 3
    }

    fn wants_stop_soon(&self) -> bool {
        self.pushed >= 3
    }

    fn finish(&mut self, engine: FinishReason) -> SinkEnd {
        self.body.finish(engine)
    }
}

#[tokio::test]
async fn a_soft_and_hard_stop_in_one_step_delivers_only_the_hard_stop() {
    let maker: SinkMaker = Arc::new(|_request: &GenRequest, _facts: &SinkFacts| {
        Box::new(SoftAndHard {
            body: ByteSink::new(),
            pushed: 0,
        })
    });
    let engine = Served::tee("soft-and-hard", maker, &["--max-running", "2"]);
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(vec![97, 98, 99], 8, 1).await;
    let ended: Ended = collect_all(&mut stream).await;
    assert_eq!(
        engine.stop_count(),
        1,
        "ONE STOP: the hard stop alone, no StopSoon alongside: {ended:?}"
    );
    engine.unload().await;
}

/// P4.10 single-pass soft sink: asks after the first BT's 3 tokens, no
/// next pass. The held second BT carries exactly one more token, yielded
/// only on a `StopSoon` (a `Cancel` delivery swallows it).
struct SoftOnly {
    body: ByteSink,
    pushed: usize,
}

impl TokenSink for SoftOnly {
    fn push(
        &mut self,
        id: u32,
        logprobs: Option<flowtilla_engine::basalt::wire::Logprobs>,
    ) -> flowtilla_engine::generate::Delta {
        self.pushed += 1;
        self.body.push(id, logprobs)
    }

    fn wants_stop_soon(&self) -> bool {
        self.pushed >= 3
    }

    fn finish(&mut self, engine: FinishReason) -> SinkEnd {
        self.body.finish(engine)
    }
}

#[tokio::test]
async fn a_soft_stop_keeps_the_token_the_engine_writes_after_the_bstop() {
    let maker: SinkMaker = Arc::new(|_request: &GenRequest, _facts: &SinkFacts| {
        Box::new(SoftOnly {
            body: ByteSink::new(),
            pushed: 0,
        })
    });
    let engine = Served::tee("soft-only", maker, LATE3_HOLD);
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(vec![97, 98, 99], 8, 1).await;
    let ended = collect_all(&mut stream).await;
    assert_eq!(engine.stdin_count("BSTOP"), 1, "ONE BSTOP: {ended:?}");
    assert_eq!(
        ended.text, "ok, d",
        "the BT after the BSTOP is yielded (StopSoon), not swallowed (Cancel): {ended:?}"
    );
    engine.unload().await;
}

/// Poll `engine.stop_count()` every 50 ms until it reaches `want`, at most
/// 5 s - the soft `STOP` reaching stdin, without racing the fake's decode.
async fn wait_for_stop_count(engine: &Served, want: usize) -> bool {
    for _ in 0..100 {
        if engine.stop_count() == want {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    false
}

/// The stream's first delta under the helpers' bound.
async fn first_delta(stream: &mut flowtilla_engine::generate::GenStream) {
    let first = next_event(stream).await;
    assert!(matches!(first, Some(GenEvent::Delta(_))), "the first token streams");
}

/// Brief test 1: the sink's stop releases WITHOUT the cancel - the release WAITS for the old
/// slot's `BDONE` (P1254-P1255), so the pass END comes after the `LATEBDONE`, the tallied
/// figures are the `BDONE`'s, and the next pass goes out then (`pick_slot` gives it the freed
/// slot or the free one - the slot number is the glue's business, the ORDER is Python's).
#[tokio::test]
async fn a_sink_stop_waits_for_the_old_slots_bdone_then_runs_the_next_pass() {
    let maker: SinkMaker = Arc::new(|_request: &GenRequest, facts: &SinkFacts| Box::new(EndPassWrap::new(facts)));
    let engine = Served::tee("sink-wait-bdone", maker, LATE3);
    let _guard = engine.start(1).await;
    let mut stream = engine.generate_session(vec![97, 98, 99], 8, 1, "conv-r1c3").await;
    let ended = collect_all(&mut stream).await;
    assert!(
        engine.log_has("LATEBDONE"),
        "the release waits for the slot's BDONE: no cancel was ever set (P1253-P1257)"
    );
    assert!(
        engine.log_after("LATEBDONE", "BGEN "),
        "the second pass is admitted only after the held BDONE freed the slot"
    );
    assert_eq!(
        ended.finish,
        FinishReason::Length,
        "the second pass runs to its cap of 3"
    );
    assert!(
        ended.usage.completion_tokens >= 7,
        "the old pass tallies its BDONE's figures, not the admission run's 1: {}",
        ended.usage.completion_tokens
    );
    let runs = engine.runs();
    assert_eq!(runs.len(), 2, "one run line per pass: {runs:?}");
    assert_eq!(runs[0], "BGEN 0 8 reply=3 #1", "the first pass holds its prompt");
    assert!(
        runs[1].ends_with(" 3 reply=3 #2"),
        "the next pass at cap 3 on the reply mark: {:?}",
        runs[1]
    );
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(30), stream.next())
            .await
            .expect("the bound")
            .map(drop),
        None,
        "ONE Done ends the reply"
    );
    engine.unload().await;
}

/// Brief test 2: the same release with NO next pass: the single pass's `Done` goes out after
/// the held `BDONE` and carries its `completion_tokens` - not the 1 of the admission `DONE`.
#[tokio::test]
async fn a_single_pass_stop_string_waits_for_the_bdone_on_a_batched_engine() {
    let maker: SinkMaker = Arc::new(|_request: &GenRequest, _facts: &SinkFacts| {
        Box::new(StopWrap {
            body: ByteSink::new(),
            pushed: 0,
        })
    });
    let engine = Served::tee("stop-wait-bdone", maker, LATE3_HOLD);
    let _guard = engine.start(1).await;
    // "LONGREPLY": the fake's ~55-token reply (fake_batch.py:78-82) and a cap of 48 - the
    // margin no longer decides the order: `--hold-bt-for-bstop` holds the fake's `BT ` lines
    // until the sink's `BSTOP` is queued, so the run ends through the stop whatever the load
    // (FLAKE-LE1B-STOP r2; the 10-token reply at cap 8 once ended "length" in ~50 ms under load).
    let mut stream = engine
        .generate(b"LONGREPLY".iter().map(|&b| u32::from(b)).collect(), 48, 1)
        .await;
    let ended = collect_all(&mut stream).await;
    assert!(
        engine.log_has("LATEBDONE"),
        "the Done waited for the slot's BDONE: the release ran unbounded (P1254)"
    );
    assert!(
        !engine.log_has("HOLDBT-CAP"),
        "the stop arrived before the hold's 10 s cap ran out"
    );
    assert!(
        ended.usage.completion_tokens >= 4,
        "the BDONE's figures, not the admission run's DONE(1): {}",
        ended.usage.completion_tokens
    );
    assert_eq!(
        ended.finish,
        FinishReason::Cancel,
        "the stopped slot's BDONE says cancel"
    );
    engine.unload().await;
}

/// Brief test 3: a CLIENT cancel arriving while the sink's release waits cuts the unbounded
/// drain short (P1253: `drain(inf, stop_ev=cancel)`; P1214-P1215, P1240: the "wait" end) - the
/// `Done{Cancel}` goes out well before the held `BDONE`.
#[tokio::test]
async fn a_client_cancel_still_takes_the_wait_path() {
    let maker: SinkMaker = Arc::new(|_request: &GenRequest, _facts: &SinkFacts| {
        Box::new(StopWrap {
            body: ByteSink::new(),
            pushed: 0,
        })
    });
    let engine = Served::tee("cancel-in-release", maker, LATE3);
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(vec![97, 98, 99], 8, 1).await;
    first_delta(&mut stream).await;
    tokio::time::sleep(Duration::from_millis(500)).await; // the sink's stop is in, the release waits
    stream.state().cancel();
    let ended = collect_all(&mut stream).await;
    assert_eq!(
        ended.finish,
        FinishReason::Cancel,
        "the client's cancel ends the request as a cancelled one"
    );
    assert!(
        !engine.log_has("LATEBDONE"),
        "the cancel cut the unbounded drain short at the 2.0 s wait: Done before the BDONE"
    );
    engine.unload().await;
}

/// L1: on the ONE-slot batched engine the follow-up request needs the slot the stopped pass
/// still holds - the request side is gone at the END, but the CORE keeps the slot's claim to
/// the `BDONE` its release waits for (r1c F1): the follow-up's run line stands AFTER the held
/// `LATEBDONE`. (The fake publishes one batch slot only with an explicit `--fit 1`,
/// `fake_batch.py:78-81`; `--max-running 1` alone presents the engine as slot-less.)
#[tokio::test]
async fn a_follow_up_waits_for_the_slot_the_stopped_pass_held() {
    let maker: SinkMaker = Arc::new(|request: &GenRequest, _facts: &SinkFacts| match &request.input {
        flowtilla_engine::generate::Prompt::Tokens(ids) if ids == &vec![97, 98, 99] => Box::new(StopWrap {
            body: ByteSink::new(),
            pushed: 0,
        }),
        flowtilla_engine::generate::Prompt::Tokens(_)
        | flowtilla_engine::generate::Prompt::Text(_)
        | flowtilla_engine::generate::Prompt::Messages(_) => Box::new(ByteSink::new()),
    });
    let engine = Served::tee("follow-up-slot", maker, LATE3_ONE);
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(vec![97, 98, 99], 8, 1).await;
    first_delta(&mut stream).await;
    let mut follow = engine.generate(vec![113, 114, 115, 116], 4, 1).await;
    let ended = collect_all(&mut stream).await;
    let follow = collect_all(&mut follow).await;
    assert!(engine.log_has("LATEBDONE"), "the stopped pass waited for its BDONE");
    assert_eq!(follow.finish, FinishReason::Length, "the follow-up ran its own run");
    assert!(
        engine.log_after("LATEBDONE", "BGEN "),
        "the follow-up's run line stands after the held BDONE in the log"
    );
    assert!(
        ended.usage.completion_tokens >= 4,
        "the stopped pass tallied its BDONE: {}",
        ended.usage.completion_tokens
    );
    engine.unload().await;
}

/// L2: a batch core's SOLO run (`GEN` on a non-`continuous` batched engine) answers the sink's
/// stop with the finally's ONE `STOP` (P1827-P1829) - r1c2's `Cancel` + `ConsumerLeft` wrote
/// two (`ctl` sent one on the cancel poll, the `generator_exit` arm "whatever else already
/// sent one" sends the finally's).
#[tokio::test]
async fn a_sink_stop_on_a_batch_solo_run_writes_one_stop() {
    let maker: SinkMaker = Arc::new(|_request: &GenRequest, _facts: &SinkFacts| {
        Box::new(StopWrap {
            body: ByteSink::new(),
            pushed: 0,
        })
    });
    let engine = Served::tee("solo-stop-once", maker, &["--max-running", "2"]);
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(vec![97, 98, 99], 8, 1).await;
    let ended: Ended = collect_all(&mut stream).await;
    assert_eq!(engine.stop_count(), 1, "ONE STOP on stdin - and it ended: {ended:?}");
    engine.unload().await;
}

/// Whether the release's `PFREE 1` reached the engine before the fake's held `BDONE`
/// (`LATEBDONE`, 3 s after the slot's end): polls both every 50 ms, at most 5 s.
async fn pfree_before_late_bdone(engine: &Served) -> bool {
    for _ in 0..100 {
        if engine.stdin_has("PFREE 1") {
            return !engine.log_has("LATEBDONE");
        }
        if engine.log_has("LATEBDONE") {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    false
}

/// `r1c4` M1 (re-check, handler.py 376-385/1128-1130): a client hang-up SETS the cancel
/// (`cancel.set()`) and THEN closes the generator. Here the hang-up follows a fired sink stop,
/// whose release already waits for the `BDONE` unbounded (r1c3) - the hang-up's `Cancel` is the
/// `stop_ev` that cuts that wait short at once (P1253-1255), so the `PFREE` comes right after
/// the hang-up, well before the fake's held `BDONE`.
#[tokio::test]
async fn a_hang_up_after_a_sink_stop_takes_the_wait_path() {
    let maker: SinkMaker = Arc::new(|_request: &GenRequest, _facts: &SinkFacts| {
        Box::new(StopWrap {
            body: ByteSink::new(),
            pushed: 0,
        })
    });
    let engine = Served::tee("hang-up-after-stop", maker, LATE3);
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(vec![97, 98, 99], 8, 1).await;
    first_delta(&mut stream).await;
    tokio::time::sleep(Duration::from_millis(200)).await; // the sink's stop is in, the release waits
    drop(stream); // the client hangs up: cancel.set() then close()
    assert!(
        pfree_before_late_bdone(&engine).await,
        "the hang-up's release ended before the held BDONE and PFREE'd the slot"
    );
    engine.unload().await;
}

/// `r1c4` M1 without a sink stop in front: the plain hang-up is the same input pair - Cancel
/// first, then the close - so its release takes the `now + wait_s` path (P1256-1257): `PFREE`
/// at the 2.0 s wait, before the held `BDONE` (3 s). The drop stands 200 ms in: the slot's first window is
/// the admission's `T`, and the hang-up must land in the SLOT stream (the phase whose release
/// the wait path belongs to), not in the admission drain.
#[tokio::test]
async fn a_plain_hang_up_takes_the_wait_path() {
    let maker: SinkMaker = Arc::new(|_request: &GenRequest, _facts: &SinkFacts| Box::new(ByteSink::new()));
    let engine = Served::tee("plain-hang-up", maker, LATE3);
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(vec![97, 98, 99], 8, 1).await;
    first_delta(&mut stream).await;
    tokio::time::sleep(Duration::from_millis(200)).await; // the core is in the slot stream now
    drop(stream); // the client hangs up: cancel.set() then close()
    assert!(
        pfree_before_late_bdone(&engine).await,
        "the hang-up's release ended before the held BDONE and PFREE'd the slot"
    );
    engine.unload().await;
}

/// The stream's next event past the request's one `Counted` (TG1b-2): the engine's prompt
/// count goes out ahead of the first Delta, and what a test below reads is a Delta.
async fn next_event(stream: &mut flowtilla_engine::generate::GenStream) -> Option<GenEvent> {
    loop {
        let event = tokio::time::timeout(std::time::Duration::from_secs(30), stream.next())
            .await
            .expect("the stream answers");
        if !matches!(event, Some(GenEvent::Counted { .. })) {
            return event;
        }
    }
}
