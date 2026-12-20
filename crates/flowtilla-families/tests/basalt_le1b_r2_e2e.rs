//! `LE1b` r2 (sink side): the production `ShaperSink` runs the Shaper's passes end to end on
//! the conformance fake. The session's own pass loop is `LE1b` r1b's
//! (`tests/basalt_le1b_passes`); what this file pins is the SINK's half of it -
//! `first_pass`/`next_pass` over LA7's `Shaper` - and the tally taking the sink's own `n`
//! (IR-12, as `tests/basalt_ir12_usage.rs` pins it for a raw sink).
//!
//! The fixture (the tee'd fake, the stream collector, the sink maker) is
//! `data/le1b_r2/fixture.rs`, split out with this file for the rules' 400-line cap.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_engine::generate::{FinishReason, GenRequest, ToolChoice, ToolSpec};
use flowtilla_models::bpe::Bpe;

#[path = "../../flowtilla-engine/tests/data/le1b_r2/fixture.rs"]
mod fixture;
#[path = "../../flowtilla-engine/tests/data/le1b_r2/pass_units.rs"]
mod pass_units;
/// The LA5 corpus reader and the junction tokenizer (s3's), whole - as the same file includes it.
#[path = "../../flowtilla-engine/tests/data/basalt_le4/render_helpers.rs"]
mod render_helpers;
/// The LE4b test models' parts, whole - as `tests/basalt_c1a_render_text.rs` 57-63 includes them:
/// the byte-per-char stand-in tokenizer, the Qwen family's forced opening and the effort hooks.
#[path = "../../flowtilla-engine/tests/data/basalt_le4/render_models.rs"]
mod render_models;

/// C1a round 3b run 2a: the rendered prompt's ids - the session's background encode, the park at
/// a continuation and the resume (`data/le1b_r2/rendered_ids.rs`).
#[path = "../../flowtilla-engine/tests/data/le1b_r2/rendered_ids.rs"]
mod rendered_ids;
#[path = "support/renderers.rs"]
mod renderers;
/// C1a round 3b run 2b-2: the continuation's `reply=` and the prompt's ids against Python's own
/// `PromptText.ids()` on the lc5b tokenizer (`data/le1b_r2/reply_golden.rs`), split out with this
/// file for the rules' 400-line cap.
#[path = "../../flowtilla-engine/tests/data/le1b_r2/reply_golden.rs"]
mod reply_golden;
#[path = "../../flowtilla-engine/tests/data/shaping_la7/shaper_dialect.rs"]
mod shaper_dialect;

#[path = "support/dialects.rs"]
mod dialects;

/// `base_effort` is the base dialect's level and the three corpus helpers are not this file's
/// business either; naming them keeps the two shared modules whole without a dead-code allow, as
/// `tests/basalt_c1a_render_text.rs` 67-71 does.
const _: fn(&str) -> Result<String, String> = render_models::base_effort;
const _: fn() -> Vec<serde_json::Value> = render_helpers::corpus_cases;
const _: fn(&serde_json::Value) -> Option<GenRequest> = render_helpers::request_from_case;
const _: fn() -> Result<Option<Bpe>, String> = render_helpers::pack_bpe_or_skip;

use fixture::{
    collect, ids, maker, second_cap, second_prompt, sink_n, think_req, wire, BAN, BUDGET, CLOSE, FORCE, MAX_NEW,
    PROMPT, REPLY, WRAP_UP,
};

/// The budget's wrap-up end to end: pass 1 runs at the budget's cap (S1921-1922), the pass
/// that drains at it closes the thinking with the dialect's wrap-up (S2147, S2178-2180) and
/// pass 2 goes out on `prompt + seg + extra` (S2258) with `REPLY_KEY` at the prompt's length
/// (S2259-2260). The client sees the thinking, the wrap-up words and the answer in ONE reply,
/// and the `Done` reports the Shaper's `n` over the whole reply, extras included (S2381) -
/// not the tally of the engine's two `generated` figures (S2126).
#[tokio::test]
async fn the_thinking_budget_wrap_up_runs_a_second_pass() {
    let engine = fixture::Served::tee("wrap-up", maker(""), &[]);
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(think_req(), 1).await;
    let ended = collect(&mut stream).await;
    let runs = engine.runs();
    engine.unload().await;
    let extra = ids(WRAP_UP);
    assert_eq!(
        runs,
        vec![
            format!("GEN {BUDGET} {}", wire(PROMPT)),
            format!(
                "GEN {} reply={} {}",
                second_cap(&extra),
                PROMPT.len(),
                wire(&second_prompt(&extra))
            ),
        ],
        "pass 1 at the budget's cap, pass 2 on the extended prompt"
    );
    assert_eq!(ended.dones, 1, "ONE `done` dict for the whole reply (S2379-2384)");
    assert_eq!(ended.finish, FinishReason::Stop, "pass 2 ends on the fake's end id");
    // ORDER (round 3's LOW): the wrap-up words come after pass 1's thinking and before the
    // answer - the thinking and the wrap-up are this reply's reasoning, in that order, and the
    // answer is the second pass's content, never mixed into the thinking.
    let thought_at = ended
        .reasoning
        .find("ok, ")
        .unwrap_or_else(|| panic!("pass 1's thinking reaches the client: {:?}", ended.reasoning));
    let wrap_at = ended
        .reasoning
        .find("I have thought about this long enough")
        .unwrap_or_else(|| panic!("the wrap-up words reach the client: {:?}", ended.reasoning));
    assert!(
        thought_at < wrap_at,
        "the wrap-up comes after the thinking it closes (S2223-2237): {:?}",
        ended.reasoning
    );
    assert!(
        !ended.reasoning.contains("done."),
        "the answer is no part of the thinking: {:?}",
        ended.reasoning
    );
    assert!(
        ended.content.contains("ok, done."),
        "the answer is the second pass's content, after the wrap-up: {:?}",
        ended.content
    );
    assert_eq!(
        ended.usage.completion_tokens,
        sink_n(&extra),
        "the Shaper's `n` over the whole reply, extras included (S2381)"
    );
}

/// A forced call after the thinking: the close carries the forced opening (S2180-2184 with
/// `force`, S2258), so pass 2's prompt ends with it; the opening reaches the client as a
/// tool-call fragment of the close's own events (S2223-2237); and the reply - whose call the
/// parser closes at the finish flush - ends on [`FinishReason::ToolCalls`]
/// (`serve/api/openai.py` 150, `DoneInfo::ends_on_tool_calls`).
#[tokio::test]
async fn a_forced_call_after_the_thinking_extends_the_prompt_with_its_opening() {
    let mut req = think_req();
    req.tools = vec![ToolSpec {
        name: "search".to_string(),
        description: Some("search the web".to_string()),
        parameters_json: r#"{"type":"object","properties":{"q":{"type":"string"}}}"#.to_string(),
    }];
    req.tool_choice = ToolChoice::Named("search".to_string());
    let engine = fixture::Served::tee("forced-call", maker(""), &[]);
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(req, 1).await;
    let ended = collect(&mut stream).await;
    let runs = engine.runs();
    engine.unload().await;
    let close = ids(&format!("{WRAP_UP}{FORCE}"));
    assert_eq!(
        runs,
        vec![
            format!("GEN {BUDGET} {}", wire(PROMPT)),
            format!(
                "GEN {} reply={} {}",
                second_cap(&close),
                PROMPT.len(),
                wire(&second_prompt(&close))
            ),
        ],
        "the close's extras carry the forced opening into pass 2's prompt"
    );
    assert!(
        ended.tools > 0,
        "the forced opening reaches the client as a tool-call fragment"
    );
    assert_eq!(ended.dones, 1, "ONE `done` dict for the whole reply (S2379-2384)");
    // NOT `ToolCalls`, and the fake is why: its `reply()` (`fake_batch.py` 79-85) writes no
    // tool-call text, so the opened call's scan never reaches `ScanState::Done` and
    // `OutputParser::finish` (`parse.rs` 2790-2814) emits no closing `tool_call` for it -
    // the reply ends on the fake's end id instead. What the sink owns here is pinned above
    // (the opening in pass 2's prompt) and below (the fragment the client saw); a call that
    // DOES close ends on `ToolCalls` (`tests/shaping_la8_tool_calls.rs` 195, 350).
    assert_eq!(
        ended.finish,
        FinishReason::Stop,
        "the fake writes no close tag, so the reply ends on its end id"
    );
    assert_eq!(
        ended.usage.completion_tokens,
        sink_n(&close),
        "the Shaper's `n`, the forced opening's ids included (S2381)"
    );
}

/// The per-pass ban: a solo engine's second pass carries the reasoning ban at logit bias
/// -100.0 (S2244-2248), and a batched engine carries none at all (S2241: one bias map serves
/// every slot of the batch).
#[tokio::test]
async fn the_reasoning_ban_goes_out_on_a_solo_engine_and_not_on_a_batched_one() {
    // The wire's bias word: `pass_spec_of` replaces or pushes ONE entry per banned id
    // (`session_map.rs` 101-111, S2246-2248 - a repeated id collapses) and `bias_key`
    // sorts them (`sampling.rs` 285-293).
    let mut uniq = ids(BAN);
    uniq.sort_unstable();
    uniq.dedup();
    let banned = uniq.iter().map(|id| format!("{id}:-100")).collect::<Vec<_>>().join(",");
    let solo = fixture::Served::tee("ban-solo", maker(BAN), &[]);
    let _one = solo.start(1).await;
    let mut first = solo.generate(think_req(), 1).await;
    let solo_end = collect(&mut first).await;
    let solo_runs = solo.runs();
    solo.unload().await;
    let batched = fixture::Served::tee("ban-batched", maker(BAN), &["--max-running", "2"]);
    let _two = batched.start(2).await;
    let mut second = batched.generate(think_req(), 2).await;
    let batch_end = collect(&mut second).await;
    let batch_runs = batched.runs();
    batched.unload().await;
    assert_eq!(
        solo_end.finish,
        FinishReason::Stop,
        "the solo reply ends on the fake's end id: {solo_runs:?}"
    );
    assert_eq!(
        batch_runs.len(),
        2,
        "the batched engine really made the two passes the ban rule is about: {batch_runs:?}"
    );
    assert!(
        !solo_runs[0].contains("logit_bias"),
        "pass 1 carries no ban: the thinking header is banned only AFTER a forced close (S2241-2249)"
    );
    assert!(
        solo_runs
            .get(1)
            .is_some_and(|line| line.contains(&format!("logit_bias={banned}"))),
        "the solo engine's second pass bans the thinking header (S2244-2248): {solo_runs:?}"
    );
    assert!(
        batch_runs.iter().all(|line| !line.contains("logit_bias")),
        "a batched engine keeps no ban (S2241): {batch_runs:?}"
    );
    assert_eq!(
        batch_end.dones, 1,
        "the batched reply also ends in ONE `done`: {batch_runs:?}"
    );
}

/// A text prompt (round 3's M2): the session holds no ids for it, so this sink could never
/// carry it on - `first_pass` leaves the request's own words alone and the reply runs ONE pass
/// at the REQUEST's cap, as it did before `LE1b` r2 (LE4 brings the rendered ids). What the
/// pass ends on is this brief's pin, not Python's: the thinking ends on the fake's end id
/// (S1981-1986), the close writes the bare `\n</think>\n\n` (S2162-2175) and the `Continue`
/// that answers it has no ids to run - Python would carry that text prompt on (S2258), this
/// sink closes it at `Length` (S2191-2192 / S2221-2222), pinned here until LE4.
#[tokio::test]
async fn a_text_prompt_that_needs_a_second_pass_ends_on_length_with_one_pass() {
    let mut req = GenRequest::text("xy".to_string(), MAX_NEW);
    req.reasoning.thinking = true;
    let engine = fixture::Served::tee("text-prompt", maker(""), &["--max-running", "2"]);
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(req, 1).await;
    let ended = collect(&mut stream).await;
    let runs = engine.runs();
    engine.unload().await;
    assert_eq!(
        runs.len(),
        1,
        "ONE pass: the sink has no prompt ids to continue with ({runs:?})"
    );
    let cap = MAX_NEW.to_string();
    assert_eq!(
        runs[0].split(' ').nth(1),
        Some(cap.as_str()),
        "pass 1 goes out with the REQUEST's own cap: a budget would cap a pass this sink could \
         never continue (M2): {runs:?}"
    );
    assert_eq!(
        ended.finish,
        FinishReason::Length,
        "the brief's pin for a text prompt: the `Continue` has no ids to run, so the reply \
         closes at length (S2191-2192 / S2221-2222)"
    );
    assert_eq!(ended.dones, 1, "ONE `done` dict for the reply (S2379-2384)");
    assert_eq!(
        ended.usage.completion_tokens,
        u32::try_from(fixture::count(REPLY.len()) - 1 + fixture::count(ids(CLOSE).len())).unwrap_or(u32::MAX),
        "the Shaper's `n` (S2381): the fake's reply less the end id taken back while the parser \
         still reasons (S1984), plus the bare close's ids (S2162-2175, S2224)"
    );
}
