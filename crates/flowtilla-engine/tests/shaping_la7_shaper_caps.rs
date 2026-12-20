//! The begin-pass caps the corpus cannot reach, split out of
//! `shaping_la7_shaper.rs` in run 8g by the concern of its test groups:
//! `capped_uses_strict_less_at_begin_pass` pins the S1920 `<` on the exact
//! equality the corpus cannot reach, and `budget_truthiness_follows_python_at_begin_pass`
//! Python's `bool(budget)` (S1920, S1971) on the zero and the sign. The
//! corpus-driven first-pass caps stay in `shaping_la7_shaper.rs`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_engine::shaping::{AnswerRoom, RequestBudget, ShapeCaps, ShapeConfig, ShapePrompt, Shaper};
use flowtilla_models::byte_tok::ByteTokenizer;
use flowtilla_models::parse::OutputParser;

#[path = "data/shaping_la7/shaper_dialect.rs"]
mod shaper_dialect;

#[path = "support/dialects.rs"]
mod dialects;
use shaper_dialect::{marks, qwen_shape_dialect};

/// S1920 tests `budget - thought < cap` with `<`: when the budget sits exactly
/// on the cap the pass is NOT capped, so the cap stays `max_new - n` and not
/// `max(1, budget - thought)`. The answer room of 0 with a budget equal to the
/// cap is the equality; the corpus never reaches it.
#[test]
fn capped_uses_strict_less_at_begin_pass() {
    let tok = ByteTokenizer::new();
    let cfg = ShapeConfig {
        thinking: true,
        max_new: 100,
        answer_room: AnswerRoom::Fixed(0), // no reserve: the budget survives `answer_budget`
        req_budget: RequestBudget {
            value: None,
            explicit: false,
        },
        budget: Some(100),
        thinking_loop_tokens: 256,
        stops: Vec::new(),
        force: None,
        caps: ShapeCaps {
            soft_stops: false,
            ban_allowed: true,
            has_grammar: false,
        },
        prompt: ShapePrompt {
            prompt_len: 4,
            max_context: 0,
            clip_text_prompt: false,
            grammar_at0: 0,
        },
    };
    let (mut shaper, opening) = Shaper::new(
        cfg,
        qwen_shape_dialect(tok),
        &tok,
        marks(),
        OutputParser::new(true, None, false),
    );
    assert_eq!(opening, Vec::new());
    let plan = shaper.begin_pass();
    assert_eq!(plan.cap, 100, "budget == cap does not cap the pass (S1920 `<`)");
    assert!(
        !shaper.reply.budget.capped,
        "the capped flag stays false at the equality"
    );
}

/// Python's `bool(budget)` (S1920, S1971): a budget of 0 is falsy - no cap;
/// a negative budget is truthy and caps the pass (`-3 - thought < cap` is
/// True). A stored budget can hold either (`answer_budget` passes a request
/// budget of 0 through unchanged, S417/S422), so the port must not read
/// `Option` as truthiness. The corpus budgets are all positive, so the port
/// needs the zero and the sign here.
#[test]
fn budget_truthiness_follows_python_at_begin_pass() {
    let tok = ByteTokenizer::new();
    let cfg_with = |budget: Option<i64>| ShapeConfig {
        thinking: true,
        max_new: 100,
        answer_room: AnswerRoom::Fixed(0), // no reserve: the budget survives `answer_budget`
        req_budget: RequestBudget {
            value: None,
            explicit: false,
        },
        budget,
        thinking_loop_tokens: 256,
        stops: Vec::new(),
        force: None,
        caps: ShapeCaps {
            soft_stops: false,
            ban_allowed: true,
            has_grammar: false,
        },
        prompt: ShapePrompt {
            prompt_len: 4,
            max_context: 0,
            clip_text_prompt: false,
            grammar_at0: 0,
        },
    };
    let (mut shaper, _) = Shaper::new(
        cfg_with(Some(0)),
        qwen_shape_dialect(tok),
        &tok,
        marks(),
        OutputParser::new(true, None, false),
    );
    let plan = shaper.begin_pass();
    assert_eq!(
        plan.cap, 100,
        "budget Some(0) is falsy to Python: the pass is NOT capped (S1920 bool(budget))"
    );
    assert!(!shaper.reply.budget.capped, "the falsy budget leaves capped false");
    let (mut shaper, _) = Shaper::new(
        cfg_with(Some(-3)),
        qwen_shape_dialect(tok),
        &tok,
        marks(),
        OutputParser::new(true, None, false),
    );
    let plan = shaper.begin_pass();
    assert!(
        shaper.reply.budget.capped,
        "budget Some(-3) is truthy to Python: -3 - 0 < 100 caps the pass"
    );
    assert_eq!(plan.cap, 1, "the capped pass takes max(1, budget - thought)");
}
