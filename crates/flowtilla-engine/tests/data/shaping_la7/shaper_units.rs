//! The unit [`ShapeConfig`] the Traps' unit tests share, split out of
//! `shaping_la7_shaper.rs` in run 8g and loaded with `#[path]` by the crates
//! that spell their traps over it (as `rv_c2b.rs:30` does).

use flowtilla_engine::shaping::{AnswerRoom, RequestBudget, ShapeCaps, ShapeConfig, ShapePrompt};

/// A unit [`ShapeConfig`]: the trap units spell their own interesting
/// fields, everything else at a plain reply's values.
pub fn unit_cfg(thinking: bool) -> ShapeConfig {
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
