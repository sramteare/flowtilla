//! The corpus's Qwen dialect and the reply parser's marks for the run-8a
//! shaper crates, split out of `shaping_la7_shaper.rs` in run 8g and loaded
//! with `#[path]` (as `rv_c2b.rs:30` does); every crate that loads it uses
//! both items, so nothing here reads as dead code.

use flowtilla_engine::shaping::{ShapeDialect, ShapeEncode};
use flowtilla_models::byte_tok::{ByteTokenizer, SPECIALS};
use std::collections::HashMap;

/// The corpus's Qwen dialect: the mock Service's model without one
/// (`serve/models/__init__.py` `dialect_for(None)`), so all 67 sessions run
/// it. `stop_ids` is `dialect.stop_texts` (`serve/models/qwen.py` L12)
/// encoded `parse_special=True` (S156-161).
pub fn qwen_shape_dialect(tok: ByteTokenizer) -> ShapeDialect {
    let mut stop_ids = ShapeEncode::encode(&tok, "<|im_end|>", true);
    stop_ids.extend(ShapeEncode::encode(&tok, "<|endoftext|>", true));
    ShapeDialect {
        texts: crate::dialects::qwen_texts(),
        stop_ids,
        reasoning_ban: String::new(),
        forced_call_ends_reply: false,
        no_think_lead: String::new(),
        none_effort: false,
    }
}

/// The reply parser's marks: `Service.marks` for the mock tokenizer, the
/// specials read as their own text.
pub fn marks() -> HashMap<u32, String> {
    SPECIALS
        .iter()
        .enumerate()
        .map(|(n, s)| (256 + u32::try_from(n).unwrap(), (*s).to_string()))
        .collect()
}
