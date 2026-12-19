//! `LE1b` run r1b: the session's pass loop. One request runs its passes one after the other on
//! the SAME core id and the SAME sink (basalt @ 0db0a4faa, serve/service.py 1918-1930 each pass
//! is a new `engine.generate`, 2105-2112 the pass is `STOP`ped and drained to its DONE before
//! anything else, 2236-2270 the next pass, 2376-2384 the one `done` dict at the end).

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod drain;
mod helpers;
mod interleave;
mod passthrough;
mod stop_bound;
mod stop_release;

use std::sync::Arc;

use flowtilla_engine::basalt::backend::session_task::{ByteSink, SinkFacts, SinkMaker};
use flowtilla_engine::generate::{FinishReason, GenRequest, GenState, Prompt, Usage};
use helpers::{collect_all, FirstWords, Served, TwoPass};

/// The fake's reply to a prompt that does not end inside it: `b"ok, done." + [257]`
/// (`fake_batch.py:79-84`), so a run of `max_new` tokens writes the ids of the first
/// `max_new` bytes of `ok, done.` - here the eight `ok, done` of the first pass.
const PASS1_IDS: &[u32] = &[97, 98, 99, 111, 107, 44, 32, 100, 111, 110, 101];

/// Brief test 1: the engine's stdin shows a second `GEN` whose ids are exactly the extended
/// prompt and whose keys carry ` reply=3` and `max_new` 3; the client gets the deltas of both
/// passes, then ONE `Done`. On a solo engine the next pass also starts BEFORE `pump_solo` takes
/// the queued second request (the request keeps the engine between its passes).
#[tokio::test]
async fn a_second_pass_runs_on_the_extended_prompt() {
    let maker: SinkMaker = Arc::new(|request: &GenRequest, facts: &SinkFacts| {
        let ids = match &request.input {
            Prompt::Tokens(ids) => ids.clone(),
            Prompt::Text(_) | Prompt::Messages(_) => Vec::new(),
        };
        if ids == vec![113] {
            Box::new(ByteSink::new())
        } else {
            Box::new(TwoPass::new(facts, None))
        }
    });
    let engine = Served::tee("second-pass", maker, &[]);
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(vec![97, 98, 99], 8, 1).await;
    let mut second = engine.generate(vec![113], 4, 1).await;
    let ended = collect_all(&mut stream).await;
    // 8 tokens of pass 1 + 3 of pass 2 + the sink's empty tail delta, then ONE Done.
    assert_eq!(
        ended.deltas, 12,
        "the deltas of both passes reach the client, then one Done"
    );
    assert_eq!(ended.text, "ok, doneok,", "pass 1's text then pass 2's, one reply");
    assert_eq!(ended.finish, FinishReason::Length, "pass 2 ran into its cap of 3");
    assert_eq!(ended.usage.completion_tokens, 11, "8 + 3 tokens over the two passes");
    let b_finish = collect_all(&mut second).await.finish;
    assert_eq!(
        b_finish,
        FinishReason::Length,
        "the queued request ran after the passes"
    );
    let gens = engine.gens();
    assert_eq!(
        gens,
        vec![
            "GEN 8 97,98,99".to_string(),
            format!(
                "GEN 3 reply=3 {}",
                PASS1_IDS
                    .iter()
                    .chain(&[9, 9])
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(",")
            ),
            "GEN 4 113".to_string(),
        ],
        "the second pass runs before the queued request takes the engine (solo_q)"
    );
    engine.unload().await;
}

/// Brief test 2: the one `Done` sums the passes as Python does. The fake runs with `--pms`, so a
/// NEW prompt answers `prompt_ms` 500.0 and one that extends an earlier seen prompt 0.4
/// (`fake_batch.py:244`): pass 1 is `DONE 8 3 500.0 160.0 length 0 0 0`, pass 2 - its prompt
/// extends pass 1's - `DONE 3 13 0.4 60.0 length 0 0 0` (`decode_ms` = generated * 20 ms,
/// reused 0). `r1c` F5 adds `--reuse`: the SECOND pass now reports `reused` 11 (its prompt
/// extends pass 1's held stream, `fake_batch.py:159`) while pass 1 reports 0, so first-pass and
/// last-pass figures are told apart and the `cached` pin below says which one the tally takes.
/// Python's arithmetic (`serve/service.py` 2125-2127 sums, 2289-2294 the replacement):
/// `completion_tokens` = 8 + 3 = 11, `generate_ms` = 160.0 + 60.0 = 220.0, `prompt_tokens` /
/// `cached_tokens` / `prompt_ms` = pass 1's: 3 / 0 / 500.0.
#[tokio::test]
async fn the_done_sums_the_passes_as_python_does() {
    let maker: SinkMaker = Arc::new(|_request: &GenRequest, facts: &SinkFacts| Box::new(TwoPass::new(facts, None)));
    let engine = Served::tee("done-sums", maker, &["--pms", "--reuse"]);
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(vec![97, 98, 99], 8, 1).await;
    let ended = collect_all(&mut stream).await;
    assert_eq!(ended.finish, FinishReason::Length, "the last pass's DONE word");
    assert_eq!(
        ended.usage,
        Usage {
            prompt_tokens: 3,
            completion_tokens: 11,
            cached_tokens: 0,
            reasoning_tokens: 0,
        },
        "completion sums the passes, prompt and cached are the first pass's"
    );
    assert_eq!(
        ended.usage.cached_tokens, 0,
        "F5: pass 2 reports reused 11 - the tally answers the FIRST pass that reported (pass 1's 0)"
    );
    assert_eq!(
        ended.prompt_ms, 500.0,
        "prompt_ms is the FIRST pass's, not the last pass's 0.4"
    );
    assert!(
        (ended.generate_ms - 220.0).abs() < 1e-9,
        "generate_ms sums the passes, got {}",
        ended.generate_ms
    );
    engine.unload().await;
}

/// Brief test 3: a sink whose `first_pass` returns cap 2 and `ban_ids` [5] shapes the FIRST `GEN`:
/// `GEN 2 logit_bias=5:-100 97,98,99`, and only that one run goes out.
#[tokio::test]
async fn first_pass_words_shape_the_first_gen() {
    let maker: SinkMaker = Arc::new(|_request: &GenRequest, _facts: &SinkFacts| Box::new(FirstWords::new()));
    let engine = Served::tee("first-pass-words", maker, &[]);
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(vec![97, 98, 99], 32, 1).await;
    let ended = collect_all(&mut stream).await;
    let gens = engine.gens();
    assert_eq!(gens, vec!["GEN 2 logit_bias=5:-100 97,98,99".to_string()]);
    assert_eq!(
        ended.finish,
        FinishReason::Length,
        "the run stopped at the pass's cap of 2"
    );
    assert_eq!(ended.usage.completion_tokens, 2, "two tokens: the first pass's cap");
    assert_eq!(ended.usage.prompt_tokens, 3);
    engine.unload().await;
}

/// Brief test 4: a cancel raised at the pass boundary (the sink takes the request's `GenState`
/// from its `OnceLock` hook inside `next_pass` - the closest moment to between-passes the fake
/// allows) starts NO second `GEN`: the engine saw one run, and the stream ends with a
/// `Done{Cancel}`.
#[tokio::test]
async fn a_cancel_between_passes_starts_no_second_pass() {
    let hook = Arc::new(std::sync::OnceLock::<Arc<GenState>>::new());
    let maker: SinkMaker = {
        let hook = Arc::clone(&hook);
        Arc::new(move |_request: &GenRequest, facts: &SinkFacts| Box::new(TwoPass::new(facts, Some(Arc::clone(&hook)))))
    };
    let engine = Served::tee("cancel-between-passes", maker, &[]);
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(vec![97, 98, 99], 8, 1).await;
    let _ = hook.set(Arc::clone(stream.state()));
    let ended = collect_all(&mut stream).await;
    assert_eq!(
        ended.finish,
        FinishReason::Cancel,
        "a between-passes cancel ends Done(Cancel)"
    );
    assert_eq!(ended.usage.completion_tokens, 8, "the one pass that ran still counts");
    let gens = engine.gens();
    assert_eq!(gens, vec!["GEN 8 97,98,99".to_string()], "no second GEN on stdin");
    engine.unload().await;
}

/// Brief test 5: `no_next_pass` is today's single pass: `ByteSink` -> one `GEN`, the same
/// deltas, the same `Done` figures (the fake's `DONE 10 2 5.0 200.0 stop 0 0 0`).
#[tokio::test]
async fn no_next_pass_is_todays_single_pass() {
    let maker: SinkMaker = Arc::new(|_request: &GenRequest, _facts: &SinkFacts| Box::new(ByteSink::new()));
    let engine = Served::tee("single-pass", maker, &[]);
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(vec![97, 98], 32, 1).await;
    let ended = collect_all(&mut stream).await;
    assert_eq!(ended.deltas, 11, "ten T lines plus the sink's empty tail");
    assert_eq!(ended.text, "ok, done.");
    assert_eq!(ended.finish, FinishReason::Stop);
    assert_eq!(
        ended.usage,
        Usage {
            prompt_tokens: 2,
            completion_tokens: 10,
            cached_tokens: 0,
            reasoning_tokens: 0,
        }
    );
    assert_eq!(ended.prompt_ms, 5.0);
    assert!(
        (ended.generate_ms - 200.0).abs() < 1e-9,
        "10 tokens of 20 ms, got {}",
        ended.generate_ms
    );
    let gens = engine.gens();
    assert_eq!(gens, vec!["GEN 32 97,98".to_string()]);
    engine.unload().await;
}
