//! `start`: build the Shaper a run-8a shaper crate drives from a mapped
//! config, split out of `shaping_la7_shaper.rs` in run 8g and loaded with
//! `#[path]` (as `rv_c2b.rs:30` does). The dialect and the marks come from
//! the crate's `shaper_dialect` module.

use crate::shaper_dialect::{marks, qwen_shape_dialect};
use flowtilla_engine::shaping::{ShapeConfig, Shaper};
use flowtilla_models::byte_tok::ByteTokenizer;
use flowtilla_models::parse::{Event, OutputParser};
use serde_json::Value;

pub fn start<'a>(
    cfg: ShapeConfig,
    tok: &'a ByteTokenizer,
    tools: Option<&Value>,
) -> (Shaper<'a, ByteTokenizer, OutputParser>, Vec<Event>) {
    // S1719/S1741: `Service.run` builds the parser with stream_tools=True
    // (its default), so a written call streams `tool_start`/`tool_args`.
    let thinking = cfg.thinking;
    let parser = OutputParser::new(thinking, tools, true);
    Shaper::new(cfg, qwen_shape_dialect(*tok), tok, marks(), parser)
}
