//! The soft-stop drain block of `Shaper::end_pass` (S2150-2155) in isolation
//! (run 8d): a drained soft-engine pass that saw the soft stop closes the
//! thinking at a clean point, `asked = !over` (S2153). The corpus replay lives
//! in `shaping_la7_end.rs`; the other `end_pass` traps in
//! `shaping_la7_end_units.rs` (this one is its own crate to stay under the
//! 400-line file budget).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_engine::shaping::{Action, AnswerRoom, Next, RequestBudget, ShapeCaps, ShapeConfig, ShapePrompt, Shaper};
use flowtilla_models::byte_tok::ByteTokenizer;
use flowtilla_models::parse::OutputParser;

#[path = "data/shaping_la7/dialect.rs"]
mod dialect;

#[path = "support/dialects.rs"]
mod dialects;
use dialect::{marks, qwen_shape_dialect};

/// A unit [`ShapeConfig`] as run 8a's: the trap units spell their own fields.
fn unit_cfg(thinking: bool) -> ShapeConfig {
    ShapeConfig {
        thinking,
        max_new: 64,
        answer_room: AnswerRoom::Fixed(0),
        req_budget: RequestBudget {
            value: None,
            explicit: false,
        },
        budget: None,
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
    }
}

fn start_unit(cfg: ShapeConfig, tok: &ByteTokenizer) -> Shaper<'_, ByteTokenizer, OutputParser> {
    let (shaper, _) = Shaper::new(
        cfg,
        qwen_shape_dialect(*tok),
        tok,
        marks(),
        OutputParser::new(true, None, true),
    );
    shaper
}

fn think_tok(k: i64) -> u32 {
    u32::from(b'a') + u32::try_from(k.rem_euclid(25)).unwrap()
}

/// S2150-2155: a drained soft-engine pass that saw the soft stop closes the
/// thinking at a clean point, and the close is an answer-now unless the budget
/// was already over (`asked = !over`, S2153). Asked -> the plain
/// `reasoning_close` (close.rs `Wrap { asked: true }`); over -> the wrap-up
/// (`Wrap { asked: false }`).
#[test]
fn the_soft_stop_drain_closes_plain_when_asked_and_wrapped_when_over() {
    let tok = ByteTokenizer::new();
    let texts = dialects::qwen_texts();
    let soft_stops = ShapeCaps {
        soft_stops: true,
        ban_allowed: true,
        has_grammar: false,
    };

    // asked (S2153): the answer-now request sets `soft_seen` on a soft engine
    // without setting `over`, so the drained pass wraps with `asked` and closes
    // the thinking with the bare close.
    let asked_cfg = ShapeConfig {
        caps: soft_stops,
        ..unit_cfg(true)
    };
    let mut shaper = start_unit(asked_cfg, &tok);
    let _plan = shaper.begin_pass();
    shaper.answer_now();
    for k in 0..3 {
        let step = shaper.on_token(think_tok(k)).expect("a thinking token");
        assert_ne!(
            step.action,
            Action::EndPass,
            "S2080-2081: the soft stop only flags, it never breaks the loop"
        );
    }
    let (_evs, next) = shaper.end_pass(true, false).expect("the drained soft-stopped pass");
    let extra = match next {
        Next::Continue { extra_ids } => extra_ids,
        Next::Done => panic!("S2150-2153: the asked soft stop wraps and continues"),
    };
    assert_eq!(
        tok.decode(&extra).expect("the close decodes"),
        texts.reasoning_close,
        "S2153 asked = !over -> the plain reasoning_close (close.rs Wrap{{asked:true}})"
    );

    // over (S2071): a soft engine on a clipped text prompt with an answer room runs past its (answer-room)
    // thinking budget; the soft wind sets `soft_seen` AND `over` (S2068-2071), then the drained clean point wraps
    // with `asked = !over` = false and writes the wrap-up.
    let over_cfg = ShapeConfig {
        max_new: 2040,
        answer_room: AnswerRoom::Auto,
        caps: soft_stops,
        prompt: ShapePrompt {
            prompt_len: 4,
            max_context: 0,
            clip_text_prompt: true,
            grammar_at0: 0,
        },
        ..unit_cfg(true)
    };
    let mut shaper = start_unit(over_cfg, &tok);
    let _plan = shaper.begin_pass();
    shaper.on_settled_cap(257, 1783).expect("the clipped text settle");
    // feed the thinking until the soft wind fires (`soft.set()`, S2070): that token sets `soft_seen` and `over`;
    // a few more stay under `over`'s `budget + WRAP_SOFT_MAX` hard bound (S2072), so the pass still drains.
    let mut saw_soft = false;
    for k in 0..2000 {
        let step = shaper.on_token(think_tok(k)).expect("a thinking token");
        assert_ne!(
            step.action,
            Action::EndPass,
            "S2068-2071: the soft wind does not break the pass"
        );
        if step.action == Action::SoftStop {
            saw_soft = true;
            break;
        }
    }
    assert!(
        saw_soft,
        "the answer-room budget reaches its soft wind on a soft engine"
    );
    for k in 0..3 {
        let step = shaper
            .on_token(think_tok(k))
            .expect("a thinking token past the soft stop");
        assert_ne!(
            step.action,
            Action::EndPass,
            "still within WRAP_SOFT_MAX of the budget (S2072)"
        );
    }
    let (_evs, next) = shaper.end_pass(true, false).expect("the drained soft-wound pass");
    let extra = match next {
        Next::Continue { extra_ids } => extra_ids,
        Next::Done => panic!("S2150-2153: the over soft stop wraps and continues"),
    };
    assert_eq!(
        tok.decode(&extra).expect("the close decodes"),
        texts.reasoning_wrap_up,
        "S2153 over -> the wrap-up (close.rs Wrap{{asked:false}})"
    );
}
