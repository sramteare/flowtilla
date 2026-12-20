//! LA7 run 8e, part 2: the Python tests' OWN assertions, named, replayed on the Shaper's output.
//!
//! The same port as `shaping_la7_ports.rs` (see its module doc for the rules): each `#[test]`
//! drives its corpus session through the shared replay driver of `data/shaping_la7/corpus.rs`
//! and asserts the Python test's own facts about the Shaper's output - text, tool calls, finish,
//! token counts, pass count - each citing its Python `file:line`. Engine-side asserts (prompts,
//! held windows, cap asks) and HTTP codes are skipped with a comment naming the line. This crate
//! covers `test_budget_wrap.py` L113-183, `test_thinking_budget_dialects.py` L116-147 (Qwen),
//! `test_tool_choice.py` L154-204, `test_answer_now.py` L203/L216 and
//! `test_marker_in_a_quote.py` L85-136. The SKIPPED sessions stay out: `test_budget_wrap.py:137`
//! (both stream variants), `test_thinking_budget_dialects.py:147 [Qwen]` and
//! `test_marker_in_a_quote.py:136`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_engine::shaping::CTX_SLACK;
use flowtilla_engine::shaping::{answer_budget, AnswerRoom, RequestBudget, ShapeEncode, WRAP_SOFT_MAX};
use flowtilla_models::byte_tok::ByteTokenizer;
use serde_json::{json, Value};

#[path = "data/shaping_la7/corpus.rs"]
mod shaping_corpus;
#[path = "data/shaping_la7/driver.rs"]
mod shaping_driver;

#[path = "support/dialects.rs"]
mod dialects;
use shaping_driver::{shape_session, Shaped};

/// `WindowEngine.THOUGHT` once (`test_budget_wrap.py` L25, 30 tokens per copy).
const WE: &str = "Weighing each option in turn. ";
/// `WindowEngine.ANSWER` (`test_budget_wrap.py` L26).
const WE_ANSWER: &str = "The answer is 4.";
/// `BudgetWrap`'s `THOUGHT` once (`test_budget_wrap.py` L17: `CTX`).
const TB_CTX: i64 = 2048;
/// `THOUGHT` once (`test_thinking_budget_dialects.py` L23, "one token per byte").
const BD_THOUGHT: &str = "Let me think step by step about two plus two. ";
/// `ANSWER` (`test_thinking_budget_dialects.py` L24).
const BD_ANSWER: &str = "The answer is 4.";
/// The API's `tool_calls` is `api/openai.py` L150 out of this done's "stop"
/// plus a complete call: the port asserts the done's finish and the call.
const TOOL_CALLS_FINISH: &str = "the API's \"tool_calls\" is api/openai.py L150 out of this done's \"stop\"";
/// `CallingEngine.THOUGHT` once (`test_tool_choice.py` L27, 8 copies there).
const TC_THOUGHT: &str = "I could look this up. ";
/// `CallingEngine.ANSWER` (`test_tool_choice.py` L28).
const TC_ANSWER: &str = "The answer is 4.";
/// `SlowThinker.THOUGHT` once (`test_answer_now.py` L30, 60 copies there).
const AN_THOUGHT: &str = "Weighing the options one by one. ";
/// `SlowThinker.ANSWER` (`test_answer_now.py` L31).
const AN_ANSWER: &str = "The answer is 4.";

/// The run's helper (same as in `shaping_la7_ports.rs`): drive one corpus
/// session by its recorded name through the Shaper and return its output.
fn shape(name: &str) -> Shaped {
    shape_session(name)
}

/// `svc.wrap_up_cost()` (S390-393): the wrap-up's tokens, encoded
/// `parse_special=True` - the same port `shaping_la7_shaper.rs` computes.
fn wrap_cost() -> i64 {
    let tok = ByteTokenizer::new();
    let texts = dialects::qwen_texts();
    let wrap = format!("{}{}", texts.reasoning_wrap_up, texts.answer_lead);
    i64::try_from(ShapeEncode::encode(&tok, &wrap, true).len()).expect("the wrap-up encodes")
}

/// `REASONING_WRAP_UP.split("</think>")[0]` - the `wrap` of the Python tests.
fn wrap_prefix() -> String {
    dialects::qwen_texts()
        .reasoning_wrap_up
        .split("</think>")
        .next()
        .unwrap_or_default()
        .to_string()
}

/// `REASONING_CLOSE.split("</think>")[0]` - `CLOSE` of `test_answer_now.py` L22.
fn close_prefix() -> String {
    dialects::qwen_texts()
        .reasoning_close
        .split("</think>")
        .next()
        .unwrap_or_default()
        .to_string()
}

/// `test_budget_wrap.py`'s `thinking` (L103-111): the reasoning without the
/// server's closing text - the wrap-up sentence with the close's newline
/// kept, else the bare close's newline.
fn thinking_of(said: &str) -> String {
    let texts = dialects::qwen_texts();
    let (wrap, close) = (&texts.reasoning_wrap_up, &texts.reasoning_close);
    if !wrap.is_empty() && wrap.ends_with(close.as_str()) {
        let kept = format!("{}\n", &wrap[..wrap.len() - close.len()]);
        if said.ends_with(kept.as_str()) {
            return said[..said.len() - kept.len()].to_string();
        }
    }
    said.strip_suffix('\n')
        .map_or_else(|| said.to_string(), ToString::to_string)
}

/// `test_budget_wrap.py`'s `clipped_budget` (L147-148): the budget over the
/// CLIPPED cap - `CTX` (L17) `- CTX_SLACK` minus the prompt the engine
/// counted, which for these sessions is the prompt the Shaper was given.
fn clipped_budget(room: AnswerRoom, counted: usize) -> i64 {
    let counted = i64::try_from(counted).expect("a prompt length");
    let max_new = TB_CTX - CTX_SLACK - counted;
    let req = RequestBudget {
        value: None,
        explicit: false,
    };
    answer_budget(room, max_new, wrap_cost(), &req, None).expect("the answer room leaves a budget")
}

/// `test_tool_choice.py` L160: the one call the reply carries, `("search", {"q": "2+2"})`.
fn call_search() -> Vec<(String, Value)> {
    vec![("search".to_string(), json!({"q": "2+2"}))]
}

#[test]
fn test_the_first_pass_stops_on_the_budget_token() {
    let out = shape("test_budget_wrap.py:113 test_the_first_pass_stops_on_the_budget_token");
    let budget = 150 - wrap_cost(); // test_budget_wrap.py:115
    assert_ne!(budget % 7, 0, "test_budget_wrap.py:116 (WINDOW 7, L27)");
    let n = usize::try_from(budget).expect("a positive budget");
    let thought = WE.repeat(40);
    assert_eq!(thinking_of(&out.reasoning), thought[..n], "test_budget_wrap.py:120");
    assert_eq!(out.content, WE_ANSWER, "test_budget_wrap.py:121");
    // skipped: L118 the HTTP code, L122 what the first pass left the engine
    // holding, L123 `assert_extends` (L95-101) - both engine-side.
}

#[test]
fn test_a_clipped_cap_stops_soon_and_keeps_the_window() {
    let out = shape("test_budget_wrap.py:125 test_a_clipped_cap_stops_soon_and_keeps_the_window");
    assert_eq!(out.content, WE_ANSWER, "test_budget_wrap.py:133");
    assert_eq!(out.finish, "stop", "test_budget_wrap.py:134");
    // skipped: L131 the HTTP code (the replay's done is a completion), L135
    // `assert_extends` - engine-side.
}

#[test]
fn test_a_small_answer_room_is_not_spent_on_the_window() {
    let out = shape("test_budget_wrap.py:150 test_a_small_answer_room_is_not_spent_on_the_window");
    let budget = clipped_budget(AnswerRoom::Fixed(40), out.prompt_len); // answer_room 40, L155
    let n = usize::try_from(budget).expect("a positive budget");
    let thought = WE.repeat(200); // `THOUGHT * 5`, test_budget_wrap.py:153
    assert_eq!(thinking_of(&out.reasoning), thought[..n], "test_budget_wrap.py:159");
    assert_eq!(out.content, WE_ANSWER, "test_budget_wrap.py:160");
    assert_eq!(out.finish, "stop", "test_budget_wrap.py:161");
}

#[test]
fn test_a_soft_wrap_keeps_at_most_its_bound_past_the_budget() {
    let out = shape("test_budget_wrap.py:163 test_a_soft_wrap_keeps_at_most_its_bound_past_the_budget");
    let budget = clipped_budget(AnswerRoom::Auto, out.prompt_len);
    let kept = i64::try_from(thinking_of(&out.reasoning).chars().count()).expect("a length");
    assert!(
        budget < kept && kept <= budget + WRAP_SOFT_MAX,
        "test_budget_wrap.py:171 ({budget}, {kept})"
    );
    assert_eq!(out.content, WE_ANSWER, "test_budget_wrap.py:172");
}

#[test]
fn test_soft_stops_need_no_live_tracker() {
    let out = shape("test_budget_wrap.py:174 test_soft_stops_need_no_live_tracker");
    assert!(!out.finish.is_empty(), "test_budget_wrap.py:181 (a done came)");
    // skipped: L182 `assert_extends` - engine-side (what the passes left held).
}

#[test]
fn test_without_stop_soon_the_clipped_cap_still_answers() {
    let out = shape("test_budget_wrap.py:183 test_without_stop_soon_the_clipped_cap_still_answers");
    assert!(
        !out.finish.is_empty(),
        "test_budget_wrap.py:187 (code 200: the run completed)"
    );
    assert_eq!(out.content, WE_ANSWER, "test_budget_wrap.py:188");
}

#[test]
fn test_the_budget_caps_the_pass_and_the_dialect_closes_the_thinking_qwen() {
    let out = shape(
        "test_thinking_budget_dialects.py:116 \
         test_the_budget_caps_the_pass_and_the_dialect_closes_the_thinking [Qwen]",
    );
    assert_eq!(
        out.reasoning,
        format!("{}{}", &BD_THOUGHT.repeat(4)[..20], wrap_prefix()),
        "L123"
    );
    assert_eq!(out.content, BD_ANSWER, "test_thinking_budget_dialects.py:124");
    assert_eq!(out.finish, "stop", "test_thinking_budget_dialects.py:125");
    // skipped: L120 `engine.caps[0] == 20` (pinned by the driver's plan check),
    // L128-129 the second prompt's ids - engine-side.
}

#[test]
fn test_a_call_the_capped_pass_cuts_goes_on_with_nothing_inserted_qwen() {
    let out = shape(
        "test_thinking_budget_dialects.py:131 \
         test_a_call_the_capped_pass_cuts_goes_on_with_nothing_inserted [Qwen]",
    );
    assert_eq!(
        out.reasoning.trim(),
        BD_THOUGHT.repeat(4).trim(),
        "test_thinking_budget_dialects.py:142"
    );
    assert_eq!(
        out.tool_calls,
        call_search(),
        "test_thinking_budget_dialects.py:143-144"
    );
    assert_eq!(
        out.finish, "stop",
        "{TOOL_CALLS_FINISH} test_thinking_budget_dialects.py:145"
    );
    // skipped: L138 `engine.caps[0]` (pinned by the driver's plan check),
    // L140 the second prompt's ids - engine-side.
}

#[test]
fn test_forced_after_the_thinking_required() {
    let out = shape("test_tool_choice.py:154 test_forced_after_the_thinking [tool_choice=required]");
    assert_eq!(out.finish, "stop", "{TOOL_CALLS_FINISH} test_tool_choice.py:160");
    assert_eq!(out.tool_calls, call_search(), "test_tool_choice.py:160");
    assert_eq!(out.reasoning, TC_THOUGHT.repeat(8), "test_tool_choice.py:161");
    // skipped: L164-165 the second prompt's ids - engine-side.
}

#[test]
fn test_forced_after_the_thinking_named_search() {
    let out = shape("test_tool_choice.py:154 test_forced_after_the_thinking [tool_choice=named search]");
    assert_eq!(out.finish, "stop", "{TOOL_CALLS_FINISH} test_tool_choice.py:160");
    assert_eq!(out.tool_calls, call_search(), "test_tool_choice.py:160");
    assert_eq!(out.reasoning, TC_THOUGHT.repeat(8), "test_tool_choice.py:161");
}

#[test]
fn test_forced_without_thinking_ends_the_prompt_required() {
    let out = shape("test_tool_choice.py:167 test_forced_without_thinking_ends_the_prompt [tool_choice=required]");
    assert_eq!(out.finish, "stop", "{TOOL_CALLS_FINISH} test_tool_choice.py:174");
    assert_eq!(out.tool_calls, call_search(), "test_tool_choice.py:174");
    assert_eq!(out.reasoning, "", "test_tool_choice.py:174");
    assert_eq!(out.passes, 1, "test_tool_choice.py:175");
    // skipped: L176-177 the prompt's tail (the engine's prompt array).
}

#[test]
fn test_forced_without_thinking_ends_the_prompt_named_search() {
    let out = shape("test_tool_choice.py:167 test_forced_without_thinking_ends_the_prompt [tool_choice=named search]");
    assert_eq!(out.finish, "stop", "{TOOL_CALLS_FINISH} test_tool_choice.py:174");
    assert_eq!(out.tool_calls, call_search(), "test_tool_choice.py:174");
    assert_eq!(out.reasoning, "", "test_tool_choice.py:174");
    assert_eq!(out.passes, 1, "test_tool_choice.py:175");
}

#[test]
fn test_budget_wrap_up_opens_the_call() {
    let out = shape("test_tool_choice.py:179 test_budget_wrap_up_opens_the_call");
    assert_eq!(out.finish, "stop", "{TOOL_CALLS_FINISH} test_tool_choice.py:181");
    assert_eq!(out.tool_calls, call_search(), "test_tool_choice.py:181");
    // skipped: L183-184 the second prompt's ids - engine-side.
}

#[test]
fn test_auto_absent_and_none_leave_it_to_the_model_absent() {
    let out = shape("test_tool_choice.py:186 test_auto_absent_and_none_leave_it_to_the_model [tool_choice=absent]");
    assert_eq!(out.content, TC_ANSWER, "test_tool_choice.py:192");
    // skipped: L190-191 the HTTP code, L194-197 the later prompts, L198
    // `offered()` - all prompt/HTTP-side.
}

#[test]
fn test_auto_absent_and_none_leave_it_to_the_model_auto() {
    let out = shape("test_tool_choice.py:186 test_auto_absent_and_none_leave_it_to_the_model [tool_choice=auto]");
    assert_eq!(out.content, TC_ANSWER, "test_tool_choice.py:192");
}

#[test]
fn test_auto_absent_and_none_leave_it_to_the_model_none() {
    let out = shape("test_tool_choice.py:186 test_auto_absent_and_none_leave_it_to_the_model [tool_choice=none]");
    assert_eq!(out.content, TC_ANSWER, "test_tool_choice.py:192");
}

#[test]
fn test_cut_by_max_tokens_is_not_a_tool_call() {
    let out = shape("test_tool_choice.py:204 test_cut_by_max_tokens_is_not_a_tool_call");
    assert_eq!(out.finish, "length", "test_tool_choice.py:206");
    assert!(out.tool_calls.is_empty(), "test_tool_choice.py:206");
}

#[test]
fn test_a_window_that_ends_inside_a_character_goes_on_to_a_clean_point() {
    let out = shape("test_answer_now.py:203 test_a_window_that_ends_inside_a_character_goes_on_to_a_clean_point");
    let eur4 = "\u{20ac}".repeat(4);
    assert_eq!(
        out.reasoning,
        format!("{eur4}{}", close_prefix()),
        "test_answer_now.py:212 (CLOSE, L22)"
    );
    assert_eq!(out.content, AN_ANSWER, "test_answer_now.py:212");
    assert_eq!(out.passes, 3, "test_answer_now.py:213");
    // skipped: L211 the HTTP code, L214 the last prompt's tail - engine-side.
}

#[test]
fn test_unasked_reply_is_unchanged() {
    let out = shape("test_answer_now.py:216 test_unasked_reply_is_unchanged");
    assert_eq!(out.reasoning, AN_THOUGHT.repeat(60), "test_answer_now.py:220");
    assert_eq!(out.content, AN_ANSWER, "test_answer_now.py:220");
    assert_eq!(out.passes, 1, "test_answer_now.py:221");
}

#[test]
fn test_the_reply_goes_on_after_a_marker_in_a_quote() {
    let out = shape("test_marker_in_a_quote.py:85 test_the_reply_goes_on_after_a_marker_in_a_quote");
    assert_eq!(out.passes, 2, "test_marker_in_a_quote.py:88");
    assert!(
        out.content
            .contains("the answer is `<|im_end|>` closes the mention. Done."),
        "test_marker_in_a_quote.py:89"
    );
    // skipped: L91-93 the second prompt's tail (the engine's request array).
}

#[test]
fn test_a_plain_end_is_untouched() {
    let out = shape("test_marker_in_a_quote.py:95 test_a_plain_end_is_untouched");
    assert_eq!(out.passes, 1, "test_marker_in_a_quote.py:97");
    assert_eq!(out.content, "all done here.", "test_marker_in_a_quote.py:98");
}

#[test]
fn test_an_end_after_a_closed_quote_is_untouched() {
    let out = shape("test_marker_in_a_quote.py:100 test_an_end_after_a_closed_quote_is_untouched");
    assert_eq!(out.passes, 1, "test_marker_in_a_quote.py:102");
    assert_eq!(out.content, "it is `x`.", "test_marker_in_a_quote.py:103");
}

#[test]
fn test_an_answer_wrapped_in_quotes_ends_at_its_closing_quote_own_line() {
    let out = shape(
        "test_marker_in_a_quote.py:105 test_an_answer_wrapped_in_quotes_ends_at_its_closing_quote \
         [closing quote on its own line]",
    );
    assert_eq!(out.passes, 1, "test_marker_in_a_quote.py:111");
    assert_eq!(
        out.content, "\"* Rain feeds rivers.\n* Rain cools the air.\n\"",
        "test_marker_in_a_quote.py:112"
    );
}

#[test]
fn test_an_answer_wrapped_in_quotes_ends_at_its_closing_quote_right_after() {
    let out = shape(
        "test_marker_in_a_quote.py:105 test_an_answer_wrapped_in_quotes_ends_at_its_closing_quote \
         [closing quote right after the text]",
    );
    assert_eq!(out.passes, 1, "test_marker_in_a_quote.py:111");
    assert_eq!(
        out.content, "\"* Rain feeds rivers.\n* Rain cools the air.\"",
        "test_marker_in_a_quote.py:112"
    );
}

#[test]
fn test_a_marker_quoted_after_a_stray_quote_is_continued() {
    let out = shape("test_marker_in_a_quote.py:114 test_a_marker_quoted_after_a_stray_quote_is_continued");
    assert_eq!(out.passes, 2, "test_marker_in_a_quote.py:116");
    assert_eq!(
        out.content, "QUOTE = '\"'\nEND = \"<|im_end|>\"\nDone.",
        "test_marker_in_a_quote.py:117"
    );
}

#[test]
fn test_each_marker_in_double_quotes_is_continued() {
    let out = shape("test_marker_in_a_quote.py:119 test_each_marker_in_double_quotes_is_continued");
    assert_eq!(out.passes, 3, "test_marker_in_a_quote.py:121");
    assert_eq!(
        out.content, "the format is \"<|im_end|>\" and \"<|im_end|>\" closes it. Done.",
        "test_marker_in_a_quote.py:122"
    );
}

#[test]
fn test_each_marker_in_a_quote_is_continued() {
    let out = shape("test_marker_in_a_quote.py:124 test_each_marker_in_a_quote_is_continued");
    assert_eq!(out.passes, 3, "test_marker_in_a_quote.py:127");
    assert_eq!(
        out.content, "the format is `<|im_end|>` and `<|im_end|>` closes it. Done.",
        "test_marker_in_a_quote.py:128"
    );
}

#[test]
fn test_a_continuation_with_no_room_left_still_ends_the_turn() {
    let out = shape("test_marker_in_a_quote.py:130 test_a_continuation_with_no_room_left_still_ends_the_turn");
    assert!(out.passes <= 2, "test_marker_in_a_quote.py:133");
    assert_eq!(out.finish, "stop", "test_marker_in_a_quote.py:134");
}
