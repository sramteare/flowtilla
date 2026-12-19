//! `LE1b` run r1c F1: the pass loop over a BATCHED engine, and the batch slot's background
//! drain. Python's `gen.close()` (basalt @ 0db0a4faa, serve/service.py 2105-2112) RETURNS from
//! the batch release at "wait" (serve/engine/process.py P1214-P1265): the next pass, or the
//! end, goes on at once while the slot drains in the background - the request never waits for
//! its old slot's `BDONE`.

use std::sync::Arc;
use std::time::Duration;

use crate::helpers::{Ended, KillGuard, Served, TwoPass};
use flowtilla_engine::basalt::backend::session_task::{ByteSink, PassWords, SinkEnd, SinkFacts, SinkMaker, TokenSink};
use flowtilla_engine::generate::{FinishReason, GenEvent, GenRequest, GenStream};

/// The bound of every await here: the release drain reaches "wait" at `BDONE_WAIT_S` = 2.0 s
/// (`batch_release.rs` 26) and the fake's first slot `BDONE` comes at 6.0 s (`--late-bdone 6`),
/// so 10 s is over everything the correct code waits for and under what today waits for.
const BOUND: Duration = Duration::from_secs(10);

/// One await under [`BOUND`].
macro_rules! bounded {
    ($wait:expr) => {
        tokio::time::timeout(BOUND, $wait)
            .await
            .expect("the test stayed inside its bound")
    };
}

/// The fake words of the drain fixture: two slots (the old one may drain while the next run
/// takes the other), `continuous=1` so a run of `max_new` > 1 is admitted with `BADM <slot> 1`
/// and streams on the slot's lines (`fake_batch.py:159-170`), and the first slot `BDONE` kept
/// 6 s - over the 2.0 s `BDONE_WAIT_S` of the release drain (`fake_batch.py:129-141`).
const DRAIN_WORDS: &[&str] = &["--max-running", "2", "--continuous", "--late-bdone", "6"];

/// Read one stream to its end under [`BOUND`]: the r1c streams must end, so an `Error`, a
/// stream that ends without an end, or a wait past the bound fails the test.
async fn read_to_end(stream: &mut GenStream) -> Ended {
    let mut deltas = 0;
    let mut text = String::new();
    loop {
        match next_event(stream).await {
            Some(GenEvent::Delta(delta)) => {
                deltas += 1;
                text.push_str(&delta.content);
            }
            Some(GenEvent::Done {
                finish_reason,
                usage,
                timings,
                ..
            }) => {
                return Ended {
                    deltas,
                    text,
                    finish: finish_reason,
                    usage,
                    prompt_ms: timings.prompt_ms,
                    generate_ms: timings.generate_ms,
                };
            }
            Some(GenEvent::Counted { .. }) => {}
            Some(GenEvent::Error(error)) => panic!("the request failed: {error:?}"),
            None => panic!("the stream ended without the engine's end"),
        }
    }
}

/// The r1c drain fixture: the request's FIRST pass on slot 0, and its `BDONE` 6 s late. The
/// test raises the client's cancel when the reply's first token is out (the core STOPs the slot
/// and the producer is cancelled) and the leaving a beat later while the slot still owes its
/// `BDONE` - the request's core now drains the slot in the background, and Python's
/// `gen.close()` has returned at "wait" (`process.py` P1240, P1261-P1265).
async fn drain_setup(name: &'static str) -> (Served, KillGuard, GenStream) {
    let maker: SinkMaker = Arc::new(|_request: &GenRequest, facts: &SinkFacts| Box::new(TwoPass::new(facts, None)));
    let engine = Served::tee(name, maker, DRAIN_WORDS);
    let guard = engine.start(1).await;
    let stream = engine.generate(vec![97, 98, 99], 8, 1).await;
    (engine, guard, stream)
}

/// The client's cancel over the live stream, then its leaving: the order the session delivers
/// in (`session_run_watch`: the cancel first when both come) puts the core's release drain on
/// the 2.0 s `BDONE_WAIT_S` watch - the drain ends as "wait", the request's End goes, and the
/// slot's `BDONE` is still to come.
///
/// The beats: the admission's `T`/`DONE`/`BADM <slot> 1` and the slot's whole reply stream
/// inside ~0.1 s (`fake_batch.py` decodes at 20 ms a token), so the 500 ms beat ends the
/// stream: the core now stands in the slot stream, and its `BDONE` is the fake's held one. The
/// cancel then puts the core's stop flag up (`BSTOP` at the next poll); the leaving is the
/// `GeneratorExit` that hands the slot to the release drain.
async fn cancel_then_leave(stream: &mut GenStream) {
    let first = next_event(stream).await;
    assert!(
        matches!(first, Some(GenEvent::Delta(_))),
        "the first pass's tokens stream"
    );
    tokio::time::sleep(Duration::from_millis(500)).await;
    stream.state().cancel();
    tokio::time::sleep(Duration::from_millis(350)).await;
    stream.state().leave();
}

/// Brief test 1: the pass's END decides, not `finished()`. The first pass ends through a
/// release drain that hits "wait" (the slot's `BDONE` is late), the request leaves that core at
/// once, and the request ends - with ONE `Done` - before the old slot's `BDONE` has gone out;
/// the old core keeps the slot's routing (its `BDONE` still routes to it), frees the slot when
/// it comes, and the engine answers the next request.
#[tokio::test]
async fn a_next_pass_does_not_wait_for_the_old_slots_bdone() {
    let (engine, _guard, mut stream) = drain_setup("next-pass-not-wait").await;
    cancel_then_leave(&mut stream).await;
    let ended = read_to_end(&mut stream).await;
    assert_eq!(
        ended.finish,
        FinishReason::Cancel,
        "the request ended as a cancelled one"
    );
    assert!(
        !engine.log_has("LATEBDONE"),
        "the request ended at the pass's END: the old slot's BDONE was still to come"
    );
    assert_eq!(next_event(&mut stream).await.map(drop), None, "ONE Done ends the reply");
    // The draining core held the slot's claims until its BDONE; when it comes the slot frees
    // and the engine takes the next request.
    tokio::time::timeout(BOUND, async {
        while !engine.log_has("LATEBDONE") {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .expect("the old slot's BDONE comes");
    let mut second = engine.generate(vec![113], 4, 1).await;
    let second = read_to_end(&mut second).await;
    assert_eq!(
        second.finish,
        FinishReason::Length,
        "the engine answers the next request"
    );
    engine.unload().await;
}

/// Brief test 2: the same setup with the sink wanting a second pass (the `TwoPass` sink asks
/// for one): the between-passes cancel ends the request as `finish_between_passes` does, AT
/// ONCE - `Done{Cancel}` before the old slot's `BDONE`, and no second run is ever written.
#[tokio::test]
async fn a_cancel_between_passes_ends_at_once_on_a_batched_engine() {
    let (engine, _guard, mut stream) = drain_setup("cancel-between-drain").await;
    cancel_then_leave(&mut stream).await;
    let ended = read_to_end(&mut stream).await;
    assert_eq!(
        ended.finish,
        FinishReason::Cancel,
        "Done(Cancel), not a wait for the BDONE"
    );
    assert_eq!(
        ended.usage.completion_tokens, 1,
        "the wait end reports the last line it read - the admission run's `DONE 1` - and nothing of the unseen BDONE"
    );
    assert!(
        !engine.log_has("LATEBDONE"),
        "the Done came before the old slot's BDONE"
    );
    assert_eq!(
        engine.runs().len(),
        1,
        "the cancel between the passes starts no second pass"
    );
    engine.unload().await;
}

/// Brief test 3: the pass loop runs BATCHED: the r1b test 1 shape on the batched fake - a
/// plain two-pass run whose second pass is the first pass's prompt plus its reply plus `[9, 9]`
/// at cap 3 - ends with one `Done` after exactly two `BGEN` runs, the second carrying the
/// reply mark. (A `--max-running` engine WITHOUT `continuous=1` runs each request inline on
/// the control lines - that is not the batched loop; the fake only streams slots when
/// `continuous=1` is in its INFO.)
#[tokio::test]
async fn the_pass_loop_runs_batched() {
    let maker: SinkMaker = Arc::new(|_request: &GenRequest, facts: &SinkFacts| Box::new(TwoPass::new(facts, None)));
    let engine = Served::tee("pass-loop-batched", maker, &["--max-running", "2", "--continuous"]);
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(vec![97, 98, 99], 8, 1).await;
    let ended = read_to_end(&mut stream).await;
    assert_eq!(ended.text, "ok, doneok,", "pass 1's text then pass 2's, one reply");
    assert_eq!(ended.finish, FinishReason::Length, "pass 2 ran into its cap of 3");
    assert_eq!(ended.usage.completion_tokens, 11, "8 + 3 tokens over the two passes");
    let runs = engine.runs();
    assert_eq!(runs.len(), 2, "one BGEN per pass: {runs:?}");
    assert_eq!(
        runs[0], "BGEN 0 8 #1",
        "pass 1 is the request's own run on the held prompt"
    );
    assert_eq!(
        runs[1], "BGEN 0 3 reply=3 #2",
        "the extended prompt at cap 3 on the reply mark"
    );
    engine.unload().await;
}

/// The F3 sink: a `first_pass` that asks with a prompt of its own - `LE1b` r1c F3: the prompt
/// is dropped (pass 1 is the request's own prompt) and the cap, the ban and the reply mark are
/// KEPT.
struct FirstWordsKeep {
    body: ByteSink,
}

impl TokenSink for FirstWordsKeep {
    fn push(
        &mut self,
        id: u32,
        logprobs: Option<flowtilla_engine::basalt::wire::Logprobs>,
    ) -> flowtilla_engine::generate::Delta {
        self.body.push(id, logprobs)
    }

    fn first_pass(&mut self) -> Option<PassWords> {
        Some(PassWords {
            prompt: Some(vec![113, 114, 115]),
            cap: 2,
            ban_ids: vec![5],
            reply_at: Some(3),
            grammar_at: None,
        })
    }

    fn finish(&mut self, engine: FinishReason) -> SinkEnd {
        self.body.finish(engine)
    }
}

/// F3: a `first_pass` whose `prompt` is `Some` keeps its `cap`/`ban_ids`/`reply` and only loses the
/// prompt: the first `GEN` runs the REQUEST's prompt with the pass's cap and ban - today the
/// `filter` in `session_run_steps.rs` drops the whole word set (and debug builds panic on the
/// `debug_assert`).
#[tokio::test]
async fn a_first_pass_prompt_is_dropped_and_its_words_kept() {
    let maker: SinkMaker =
        Arc::new(|_request: &GenRequest, _facts: &SinkFacts| Box::new(FirstWordsKeep { body: ByteSink::new() }));
    let engine = Served::tee("first-pass-keep", maker, &[]);
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(vec![97, 98, 99], 32, 1).await;
    let ended = read_to_end(&mut stream).await;
    let gens = engine.gens();
    assert_eq!(
        gens,
        vec!["GEN 2 logit_bias=5:-100 reply=3 97,98,99".to_string()],
        "cap, ban and reply mark kept, the request's prompt run"
    );
    assert_eq!(ended.usage.completion_tokens, 2, "the first pass's cap of 2");
    assert_eq!(ended.usage.prompt_tokens, 3, "the request's own prompt");
    engine.unload().await;
}

/// The stream's next event past the request's one `Counted` (TG1b-2): the engine's prompt
/// count goes out ahead of the first Delta, and what a test below reads is a Delta.
async fn next_event(stream: &mut GenStream) -> Option<GenEvent> {
    loop {
        let event = bounded!(stream.next());
        if !matches!(event, Some(GenEvent::Counted { .. })) {
            return event;
        }
    }
}
