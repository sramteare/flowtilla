//! LA7 run 8e: the Python tests' OWN assertions, named, replayed on the Shaper's output.
//!
//! Each `#[test]` is named after the Python test it ports. It drives the corpus session recorded
//! for that test (corpus session names start with the Python file and line) through the Shaper via
//! the shared replay driver in `data/shaping_la7/corpus.rs` and applies the Python test's own
//! asserts — restricted to what the Shaper produces: content text, reasoning text, tool calls,
//! finish reason, completion/reasoning token counts and pass count. Asserts on engine-side facts
//! (what the engine held, its window, its prompts and caps asks) and HTTP-layer asserts are
//! skipped with a comment naming the Python line; the caps the Shaper asks are already pinned by
//! the driver's own plan check. Every ported assert cites its Python `file:line`. Sessions listed
//! in the replay's SKIPS stay out; the rest of the corpus (the budget wrap of
//! `test_budget_wrap.py`, the Qwen budget dialects, `test_tool_choice.py`, `test_answer_now.py`
//! and `test_marker_in_a_quote.py`) is ported in `shaping_la7_ports_2.rs`. See
//! `logs/runs/la7-r8e-report.md` for the port table.
//!
//! This crate covers `test_server.py`: its stop strings (L558-624), budget (L3154-3216), loop
//! guard (L3225-3256), the turn ended while thinking (L3264), the stop after the wrap-up (L3277)
//! and the answer room (L3284-3381).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_engine::shaping::{wrap_up_fits, AnswerRoom, ShapeEncode};
use flowtilla_models::byte_tok::ByteTokenizer;

#[path = "data/shaping_la7/corpus.rs"]
mod shaping_corpus;
#[path = "data/shaping_la7/driver.rs"]
mod shaping_driver;

#[path = "support/dialects.rs"]
mod dialects;
use shaping_driver::{shape_session, Shaped};

/// `ThinkingEngine.THOUGHT` once, "one token per byte" (`test_server.py` L3070).
const TE: &str = "Let me think step by step about two plus two. ";
/// `ThinkingEngine.ANSWER` (`test_server.py` L3071).
const TE_ANSWER: &str = "The answer is 4.";
/// `StopStrings.ANSWER` (`test_server.py` L511).
const STOPS_ANSWER: &str = "alpha END beta STOP gamma";

/// The run's helper: drive one corpus session by its recorded name through the
/// Shaper (the shared driver of `data/shaping_la7/corpus.rs`) and return its
/// output: content text, reasoning text, tool calls, finish, completion and
/// reasoning tokens and pass count.
fn shape(name: &str) -> Shaped {
    shape_session(name)
}

/// `svc.wrap_up_cost()` (S390-393): the tokens of the wrap-up the server
/// writes, `wrap_up + answer_lead` encoded `parse_special=True` - the same
/// port `shaping_la7_shaper.rs` computes.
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

/// `REASONING_CLOSE.split("</think>")[0]` - the bare close's text.
fn close_prefix() -> String {
    dialects::qwen_texts()
        .reasoning_close
        .split("</think>")
        .next()
        .unwrap_or_default()
        .to_string()
}

/// `THOUGHT[:n] + wrap`: the reasoning a budget- or room-capped thinking shows (L3291 et al.).
fn wrapped(thought: &str, n: usize) -> String {
    format!("{}{}", &thought[..n], wrap_prefix())
}

/// `self.engine.THOUGHT` of the answer-room tests: `ThinkingEngine.THOUGHT * 4`
/// (L3287, L3297, L3321, L3331, L3339, L3349, L3356, L3368, L3384) - L3070's
/// 184-token THOUGHT taken 4 times: "736 reasoning tokens" (L3287).
fn thought_4x() -> String {
    TE.repeat(16)
}

#[test]
fn test_cut_at_the_stop_string() {
    let out = shape("test_server.py:558 test_cut_at_the_stop_string");
    assert_eq!(out.content, "alpha ", "test_server.py:564");
    assert_eq!(out.finish, "stop", "test_server.py:566");
    assert_eq!(out.stop_sequence.as_deref(), Some("END"), "test_server.py:568");
    // skipped: L563 the HTTP code, L569-570 the streamed pieces (no HTTP in the
    // replay); L572 `engine.yielded` (an engine-side fact: what the engine yielded).
}

#[test]
fn test_the_first_of_several() {
    let out = shape("test_server.py:574 test_the_first_of_several");
    assert_eq!(out.content, "alpha END ", "test_server.py:579");
    assert_eq!(out.stop_sequence.as_deref(), Some("beta"), "test_server.py:581");
    // skipped: L578 the post call (HTTP layer).
}

#[test]
fn test_a_prefix_that_is_not_a_stop_is_sent() {
    let out = shape("test_server.py:587 test_a_prefix_that_is_not_a_stop_is_sent");
    assert_eq!(out.content, STOPS_ANSWER, "test_server.py:593");
    assert_eq!(out.finish, "stop", "test_server.py:594");
    assert_eq!(out.stop_sequence, None, "test_server.py:595");
}

#[test]
fn test_stop_sequence_hit_during_parser_finish_updates_finish_reason() {
    let out = shape("test_server.py:624 test_stop_sequence_hit_during_parser_finish_updates_finish_reason");
    assert_eq!(out.finish, "stop", "test_server.py:644");
    assert_eq!(out.content, "abc", "test_server.py:645");
    assert_eq!(out.stop_sequence.as_deref(), Some("\n\n"), "test_server.py:647");
}

#[test]
fn test_off_by_default() {
    let out = shape("test_server.py:3154 test_off_by_default");
    assert_eq!(out.reasoning, TE.repeat(4), "test_server.py:3158");
    assert_eq!(out.content, TE_ANSWER, "test_server.py:3158");
    // skipped: L3159/L3161-3168 `assert_one_reply` (the prompts each pass got -
    // the engine's prompt array).
}

#[test]
fn test_the_budget_wraps_up_the_thinking() {
    let out = shape("test_server.py:3194 test_the_budget_wraps_up_the_thinking");
    assert_eq!(out.reasoning, wrapped(TE, 20), "test_server.py:3200");
    assert_eq!(out.content, TE_ANSWER, "test_server.py:3201");
    assert_eq!(out.finish, "stop", "test_server.py:3202");
    let answer = i64::try_from(TE_ANSWER.len()).expect("a length");
    assert_eq!(
        out.completion_tokens,
        20 + wrap_cost() + answer + 1,
        "test_server.py:3206"
    );
    // skipped: L3205 the second prompt's ids, L3207 `usage.prompt_tokens`
    // (the prompt the engine got).
}

#[test]
fn test_the_budget_caps_the_engine_pass() {
    let out = shape("test_server.py:3209 test_the_budget_caps_the_engine_pass");
    // L3213 code 200: the run completed - the replay's done is a completion, not an error.
    assert!(
        !out.finish.is_empty(),
        "test_server.py:3213 (code 200: the run completed)"
    );
    // skipped: L3214 `engine.caps[0] == 20` - the cap the pass asks; the shared
    // driver pins every pass's planned cap against the recorded `cap_asked`.
}

#[test]
fn test_a_thinking_shorter_than_the_budget_answers_as_one_reply() {
    let out = shape("test_server.py:3216 test_a_thinking_shorter_than_the_budget_answers_as_one_reply");
    assert_eq!(out.reasoning, TE.repeat(4), "test_server.py:3221");
    assert_eq!(out.content, TE_ANSWER, "test_server.py:3221");
    assert_eq!(out.finish, "stop", "test_server.py:3223");
    // skipped: L3222 `engine.caps[0]` (the cap ask, pinned by the driver's plan check).
}

#[test]
fn test_a_token_repeated_in_the_thinking_ends_it() {
    let out = shape("test_server.py:3225 test_a_token_repeated_in_the_thinking_ends_it");
    let said = format!("Let me see. {}", "0".repeat(256));
    assert_eq!(
        out.reasoning,
        format!("{said}{}", close_prefix()),
        "test_server.py:3232"
    );
    assert_eq!(out.content, TE_ANSWER, "test_server.py:3233");
    assert_eq!(out.finish, "stop", "test_server.py:3234");
    // skipped: L3237 the second prompt's ids (the engine's prompt array).
}

#[test]
fn test_a_shorter_run_in_the_thinking_and_any_run_in_the_answer_stay() {
    let out = shape("test_server.py:3239 test_a_shorter_run_in_the_thinking_and_any_run_in_the_answer_stay");
    let thought = format!("Let me see. {}1{}", "0".repeat(255), "0".repeat(255));
    assert_eq!(out.reasoning, thought, "test_server.py:3245");
    assert_eq!(out.content, "0".repeat(600), "test_server.py:3245");
    assert_eq!(out.passes, 1, "test_server.py:3246");
}

#[test]
fn test_the_loop_safeguard_can_be_turned_off() {
    let out = shape("test_server.py:3248 test_the_loop_safeguard_can_be_turned_off");
    assert_eq!(
        out.reasoning,
        format!("Let me see. {}", "0".repeat(400)),
        "test_server.py:3253"
    );
    assert_eq!(out.passes, 1, "test_server.py:3254");
}

#[test]
fn test_a_looped_thinking_that_fills_the_cap_is_length() {
    let out = shape("test_server.py:3256 test_a_looped_thinking_that_fills_the_cap_is_length");
    assert_eq!(out.finish, "length", "test_server.py:3262");
}

#[test]
fn test_a_turn_ended_while_thinking_is_closed_and_answered() {
    let out = shape("test_server.py:3264 test_a_turn_ended_while_thinking_is_closed_and_answered");
    assert_eq!(out.reasoning.trim(), TE.repeat(4).trim(), "test_server.py:3270");
    assert_eq!(out.content, TE_ANSWER, "test_server.py:3271");
    assert_eq!(out.finish, "stop", "test_server.py:3272");
    // skipped: L3275 the second prompt's ids (the engine's prompt array).
}

#[test]
fn test_a_stop_string_is_found_in_the_answer_after_the_wrap_up() {
    let out = shape("test_server.py:3277 test_a_stop_string_is_found_in_the_answer_after_the_wrap_up");
    assert_eq!(out.content, "The ", "test_server.py:3282");
    assert_eq!(out.finish, "stop", "test_server.py:3282");
}

#[test]
fn test_answer_room_wraps_up_long_thinking_without_a_budget() {
    let out = shape("test_server.py:3284 test_answer_room_wraps_up_long_thinking_without_a_budget");
    let te4 = thought_4x();
    let n = usize::try_from(512 - wrap_cost()).expect("a positive room");
    assert_eq!(out.reasoning, wrapped(&te4, n), "test_server.py:3291");
    assert_eq!(out.content, TE_ANSWER, "test_server.py:3292");
    assert_eq!(out.finish, "stop", "test_server.py:3293");
}

#[test]
fn test_answer_room_cuts_a_budget_at_or_near_max_tokens() {
    let out = shape("test_server.py:3295 test_answer_room_cuts_a_budget_at_or_near_max_tokens");
    let te4 = thought_4x();
    let n = usize::try_from(512 - wrap_cost()).expect("a positive room");
    assert_eq!(out.reasoning, wrapped(&te4, n), "test_server.py:3301");
    assert_eq!(out.content, TE_ANSWER, "test_server.py:3302");
}

#[test]
fn test_the_answer_keeps_its_whole_reserve_after_the_wrap_up() {
    let out = shape("test_server.py:3304 test_the_answer_keeps_its_whole_reserve_after_the_wrap_up");
    assert!(out.reasoning.ends_with(&wrap_prefix()), "test_server.py:3313");
    assert_eq!(out.content, "4".repeat(511), "test_server.py:3314");
    assert_eq!(out.finish, "stop", "test_server.py:3314");
    assert_eq!(out.completion_tokens, 1024, "test_server.py:3315");
}

#[test]
fn test_a_cap_too_small_for_the_wrap_up_closes_the_thinking_plainly() {
    let out = shape("test_server.py:3317 test_a_cap_too_small_for_the_wrap_up_closes_the_thinking_plainly");
    let cap = 2 * wrap_cost();
    assert!(!wrap_up_fits(AnswerRoom::Auto, cap, wrap_cost()), "test_server.py:3323");
    let te4 = thought_4x();
    let n = usize::try_from(cap / 2).expect("a positive cap");
    assert_eq!(
        out.reasoning,
        format!("{}{}", &te4[..n], close_prefix()),
        "test_server.py:3327"
    );
    assert_eq!(out.content, TE_ANSWER, "test_server.py:3328");
}

#[test]
fn test_answer_room_zero_reserves_nothing() {
    let out = shape("test_server.py:3330 test_answer_room_zero_reserves_nothing");
    assert_eq!(out.reasoning, thought_4x(), "test_server.py:3335");
}

#[test]
fn test_answer_room_auto_halves_small_caps_without_a_budget_cap_200() {
    let out = shape("test_server.py:3337 test_answer_room_auto_halves_small_caps_without_a_budget [cap=200]");
    let te4 = thought_4x();
    let n = usize::try_from(200 / 2 - wrap_cost()).expect("a positive room");
    assert_eq!(out.reasoning, wrapped(&te4, n), "test_server.py:3345");
    assert_eq!(out.content, TE_ANSWER, "test_server.py:3346");
}

#[test]
fn test_answer_room_auto_halves_small_caps_without_a_budget_cap_400() {
    let out = shape("test_server.py:3337 test_answer_room_auto_halves_small_caps_without_a_budget [cap=400]");
    let te4 = thought_4x();
    let n = usize::try_from(400 / 2 - wrap_cost()).expect("a positive room");
    assert_eq!(out.reasoning, wrapped(&te4, n), "test_server.py:3345");
    assert_eq!(out.content, TE_ANSWER, "test_server.py:3346");
}

#[test]
fn test_answer_room_auto_halves_small_caps_without_a_budget_cap_700() {
    let out = shape("test_server.py:3337 test_answer_room_auto_halves_small_caps_without_a_budget [cap=700]");
    let te4 = thought_4x();
    let n = usize::try_from(700 / 2 - wrap_cost()).expect("a positive room");
    assert_eq!(out.reasoning, wrapped(&te4, n), "test_server.py:3345");
    assert_eq!(out.content, TE_ANSWER, "test_server.py:3346");
}

#[test]
fn test_answer_room_fixed_reserve_lets_the_model_think_more() {
    let out = shape("test_server.py:3348 test_answer_room_fixed_reserve_lets_the_model_think_more");
    assert_eq!(out.reasoning, thought_4x(), "test_server.py:3353");
}

#[test]
fn test_answer_room_preserves_explicit_opt_outs_rbt0_tbt10() {
    let out = shape(
        "test_server.py:3355 test_answer_room_preserves_explicit_opt_outs_and_budget_precedence \
         [reasoning_budget_tokens=0,thinking_budget_tokens=10]",
    );
    assert_eq!(out.reasoning, thought_4x(), "test_server.py:3364");
}

#[test]
fn test_answer_room_preserves_explicit_opt_outs_tbt0_bt10() {
    let out = shape(
        "test_server.py:3355 test_answer_room_preserves_explicit_opt_outs_and_budget_precedence \
         [thinking_budget_tokens=0,thinking.budget_tokens=10]",
    );
    assert_eq!(out.reasoning, thought_4x(), "test_server.py:3364");
}

#[test]
fn test_answer_room_preserves_explicit_opt_outs_bt0() {
    let out = shape(
        "test_server.py:3355 test_answer_room_preserves_explicit_opt_outs_and_budget_precedence \
         [thinking.budget_tokens=0]",
    );
    assert_eq!(out.reasoning, thought_4x(), "test_server.py:3364");
}

#[test]
fn test_answer_room_keeps_smaller_budgets_default0_rbt100() {
    let out = shape(
        "test_server.py:3366 test_answer_room_keeps_smaller_budgets_and_clamps_server_defaults \
         [default=0,fields=reasoning_budget_tokens=100]",
    );
    let te4 = thought_4x();
    assert_eq!(out.reasoning, wrapped(&te4, 100), "test_server.py:3376-3377");
    assert_eq!(out.content, TE_ANSWER, "test_server.py:3378");
    assert!(out.completion_tokens <= 1024, "test_server.py:3379");
}

#[test]
fn test_answer_room_keeps_smaller_budgets_default100() {
    let out = shape(
        "test_server.py:3366 test_answer_room_keeps_smaller_budgets_and_clamps_server_defaults \
         [default=100,fields=none]",
    );
    let te4 = thought_4x();
    assert_eq!(out.reasoning, wrapped(&te4, 100), "test_server.py:3376-3377");
    assert_eq!(out.content, TE_ANSWER, "test_server.py:3378");
    assert!(out.completion_tokens <= 1024, "test_server.py:3379");
}

#[test]
fn test_answer_room_clamps_server_default1000() {
    let out = shape(
        "test_server.py:3366 test_answer_room_keeps_smaller_budgets_and_clamps_server_defaults \
         [default=1000,fields=none]",
    );
    let te4 = thought_4x();
    let n = usize::try_from(512 - wrap_cost()).expect("a positive room");
    assert_eq!(out.reasoning, wrapped(&te4, n), "test_server.py:3376-3377");
    assert_eq!(out.content, TE_ANSWER, "test_server.py:3378");
    assert!(out.completion_tokens <= 1024, "test_server.py:3379");
}

#[test]
fn test_answer_room_keeps_smaller_budgets_default1000_rbt100() {
    let out = shape(
        "test_server.py:3366 test_answer_room_keeps_smaller_budgets_and_clamps_server_defaults \
         [default=1000,fields=reasoning_budget_tokens=100]",
    );
    let te4 = thought_4x();
    assert_eq!(out.reasoning, wrapped(&te4, 100), "test_server.py:3376-3377");
    assert_eq!(out.content, TE_ANSWER, "test_server.py:3378");
    assert!(out.completion_tokens <= 1024, "test_server.py:3379");
}

#[test]
fn test_answer_room_uses_the_engine_clipped_cap_effective_1024() {
    let out = shape("test_server.py:3381 test_answer_room_uses_the_engine_clipped_cap [effective_cap=1024]");
    let te4 = thought_4x();
    let n = usize::try_from(512 - wrap_cost()).expect("a positive room");
    assert_eq!(out.reasoning, wrapped(&te4, n), "test_server.py:3403-3404");
    assert_eq!(out.content, TE_ANSWER, "test_server.py:3405");
    assert!(out.completion_tokens <= 1024, "test_server.py:3406");
}

#[test]
fn test_answer_room_uses_the_engine_clipped_cap_effective_400() {
    let out = shape("test_server.py:3381 test_answer_room_uses_the_engine_clipped_cap [effective_cap=400]");
    let te4 = thought_4x();
    let n = usize::try_from(200 - wrap_cost()).expect("a positive room");
    assert_eq!(out.reasoning, wrapped(&te4, n), "test_server.py:3410-3411");
    assert_eq!(out.content, TE_ANSWER, "test_server.py:3412");
}
