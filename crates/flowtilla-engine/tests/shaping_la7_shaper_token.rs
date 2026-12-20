//! The Traps' token-counting rules, split out of `shaping_la7_shaper.rs` in
//! run 8g by the concern of its test groups: the end token's `n` (S1984,
//! S2002), `thinking_n` counting with the parser state before the feed
//! (S2011) and the loop guard's run of identical thinking tokens
//! (S2006-2011, S2040-2043).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_engine::shaping::{Action, ShapeConfig, ShapeEncode, Shaper};
use flowtilla_models::byte_tok::ByteTokenizer;
use flowtilla_models::parse::OutputParser;

#[path = "data/shaping_la7/shaper_dialect.rs"]
mod shaper_dialect;
use shaper_dialect::{marks, qwen_shape_dialect};
#[path = "data/shaping_la7/shaper_units.rs"]
mod shaper_units;

#[path = "support/dialects.rs"]
mod dialects;
use shaper_units::unit_cfg;

/// The Traps' `n` rule: `n += 1` runs BEFORE the stop-id test, so the end
/// token in the reasoning at a clean point takes itself back (S1984) - and
/// a plain stop in the answer keeps itself (S2002). `n` is the done's
/// `completion_tokens` (S2381).
#[test]
fn the_end_token_in_the_reasoning_is_not_counted_a_plain_stop_keeps_it() {
    let tok = ByteTokenizer::new();
    let end_ids = ShapeEncode::encode(&tok, "<|im_end|>", true);
    assert_eq!(end_ids.len(), 1, "the end token is one id");
    let (mut shaper, opening) = Shaper::new(
        unit_cfg(true),
        qwen_shape_dialect(tok),
        &tok,
        marks(),
        OutputParser::new(true, None, false),
    );
    assert_eq!(opening.len(), 0, "no force: the opening is empty");
    let _plan = shaper.begin_pass();
    let step = shaper.on_token(end_ids[0]).expect("the end token feeds");
    assert_eq!(
        step.action,
        Action::EndPass,
        "the end token in the thinking breaks (S1986)"
    );
    assert!(step.events.is_empty(), "the stop-id branch yields no events");
    let (_evs, done) = shaper.finish();
    assert_eq!(
        done.completion_tokens, 0,
        "n back down: the end token is not part of the reply"
    );
    let (mut shaper, _) = Shaper::new(
        unit_cfg(false),
        qwen_shape_dialect(tok),
        &tok,
        marks(),
        OutputParser::new(false, None, false),
    );
    let _plan = shaper.begin_pass();
    let step = shaper.on_token(end_ids[0]).expect("the end token feeds");
    assert_eq!(step.action, Action::EndPass, "a plain stop breaks too (S2003)");
    let (_evs, done) = shaper.finish();
    assert_eq!(done.completion_tokens, 1, "the plain stop KEEPS n (S2001-2002)");
    assert_eq!(done.finish, "stop", "the plain stop is finish \"stop\"");
}

/// The Traps' before-vs-after rule: `thinking_n` counts with the parser
/// state BEFORE the feed (S2011) - the token whose feed CLOSES the thinking
/// (reasoning before, content after) is still a thinking token. The nine
/// tokens `a</think>` end on the '>' whose feed leaves the reasoning: the
/// done's `reasoning_tokens` (S2382) counts all nine. Counting with the
/// state AFTER the feed counts eight.
#[test]
fn thinking_n_counts_the_state_before_the_feed() {
    let tok = ByteTokenizer::new();
    let (mut shaper, _) = Shaper::new(
        unit_cfg(true),
        qwen_shape_dialect(tok),
        &tok,
        marks(),
        OutputParser::new(true, None, true),
    );
    let _plan = shaper.begin_pass();
    for c in b"a</think>" {
        let step = shaper.on_token(u32::from(*c)).expect("a thinking token");
        assert_eq!(step.action, Action::Continue);
    }
    let (_evs, done) = shaper.finish();
    assert_eq!(
        done.reasoning_tokens, 9,
        "the '>' closed the thinking and counted anyway (S2011)"
    );
}

/// The Traps' loop guard: `run_n` runs on the state BEFORE the feed
/// (S2006-2011), and the break needs the reasoning still open after it
/// (S2040-2043). Two identical reasoning tokens end the thinking with
/// `thinking_loop_tokens` 2; a third one in a new pass is the same id but
/// `run_n` is the guard's only memory of it, and a guard that counted the
/// state AFTER the feed would not see the first token of a pass at all
/// (the parser opens in the reasoning, so it does see it: what the before-
/// feed rule pins is that a transition token's reasoning status is its
/// BEFORE one, the very rule `thinking_n` shares).
#[test]
fn the_loop_guard_breaks_on_the_run_of_identical_thinking_tokens() {
    let tok = ByteTokenizer::new();
    let cfg = ShapeConfig {
        thinking_loop_tokens: 2,
        ..unit_cfg(true)
    };
    let (mut shaper, _) = Shaper::new(
        cfg,
        qwen_shape_dialect(tok),
        &tok,
        marks(),
        OutputParser::new(true, None, false),
    );
    let _plan = shaper.begin_pass();
    let step = shaper.on_token(u32::from(b'a')).expect("the first run token");
    assert_eq!(step.action, Action::Continue, "run_n 1 < 2");
    let step = shaper.on_token(u32::from(b'a')).expect("the second run token");
    assert_eq!(
        step.action,
        Action::EndPass,
        "run_n 2 >= 2 at a clean point breaks (S2043)"
    );
    let (_evs, done) = shaper.finish();
    assert_eq!(done.reasoning_tokens, 2, "both run tokens counted as thinking (S2011)");
}
