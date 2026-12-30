//! The le1-r2 sink kit: a leaked `ByteTokenizer` over the corpus's Qwen
//! dialect and `OutputParser::new`, the unit request and the drive helpers.
//! Loaded with `#[path]` (as the LA7 crates load `data/shaping_la7/*.rs`).

use flowtilla_engine::basalt::backend::session_task::{SinkFacts, TokenSink};
use flowtilla_engine::generate::{Delta, GenRequest, ReasoningSpec, ToolSpec};
use flowtilla_engine::shaping::{AnswerRoom, ShapeCaps, ShapeEncode, ShapeModel, ShaperSink};
use flowtilla_models::byte_tok::ByteTokenizer;
use flowtilla_models::parse::{OutputParser, CALL_START};

use crate::shaper_dialect::{marks, qwen_shape_dialect};

/// The unit tokenizer (the byte tokenizer is stateless and `Copy`).
pub fn leaked_tok() -> ByteTokenizer {
    ByteTokenizer::new()
}

/// The Qwen opening, exactly what `forced_call`'s `None` branch returns
/// (`flowtilla_models::parse::forced_call`).
fn qwen_forced_opening(name: Option<&str>) -> String {
    match name {
        Some(n) if !n.is_empty() => format!("{CALL_START}\n<function={n}>\n"),
        _ => format!("{CALL_START}\n"),
    }
}

/// The test model: the corpus's Qwen dialect, `OutputParser::new`, the unit
/// caps (hard stops, ban allowed, no grammar), the S277 loop default and a
/// plain no-reserve answer room unless the test names its own.
pub fn model(tok: ByteTokenizer) -> ShapeModel<ByteTokenizer, OutputParser> {
    // `ShapeModel.tok` is a `&'static` borrow: the `Box::leak` the start-up
    // wiring does, one per configured model.
    let tok: &'static ByteTokenizer = Box::leak(Box::new(tok));
    ShapeModel {
        tok,
        dialect: qwen_shape_dialect(*tok),
        marks: marks(),
        parser: OutputParser::new,
        forced_opening: qwen_forced_opening,
        caps: ShapeCaps {
            soft_stops: false,
            ban_allowed: true,
            has_grammar: false,
        },
        thinking_loop_tokens: 256,
        reasoning_budget_tokens: None,
        answer_room: AnswerRoom::Fixed(0),
        grammar_engine: false,
        grammar_bans_thinking: false,
        minimal_off: false,
    }
}

/// The engine facts of an ids prompt: no reported context, a 4-token prompt.
pub fn facts() -> SinkFacts {
    SinkFacts {
        max_context: 0,
        prompt_len: 4,
        prompt_ids: None,
        prompt_ids_later: None,
        prompt_clips: false,
        batched: false,
    }
}

/// The unit request: thinking OFF by the request's own switch (`thinking:
/// false`, IR-6), cap 64, no stops, no tools.
pub fn base_req() -> GenRequest {
    let mut req = GenRequest::text("hi".to_string(), 64);
    req.reasoning = ReasoningSpec {
        thinking: false,
        budget_tokens: None,
        raw: false,
        ..ReasoningSpec::default()
    };
    req
}

/// The unit request with thinking ON (`thinking: true`, the switch on).
pub fn thinking_req() -> GenRequest {
    GenRequest {
        reasoning: ReasoningSpec {
            thinking: true,
            ..ReasoningSpec::default()
        },
        ..base_req()
    }
}

/// The thinking request of the budget-default test: thinking on, cap 256 (room
/// for the wrap-up text the budget close writes, S2168-2200), no request budget.
pub fn budgetless_think_req() -> GenRequest {
    GenRequest {
        max_new: 256,
        ..thinking_req()
    }
}

/// The LA7 tools: `search(q)` and the zero-argument `done()`.
pub fn tools() -> Vec<ToolSpec> {
    vec![
        ToolSpec {
            name: "search".to_string(),
            description: Some("search the web".to_string()),
            parameters_json: r#"{"type":"object","properties":{"q":{"type":"string"}}}"#.to_string(),
        },
        ToolSpec {
            name: "done".to_string(),
            description: None,
            parameters_json: r#"{"type":"object","properties":{}}"#.to_string(),
        },
    ]
}

/// A sink over the request, driven through `TokenSink` only.
pub fn sink_for(m: &ShapeModel<ByteTokenizer, OutputParser>, req: &GenRequest, facts: SinkFacts) -> Box<dyn TokenSink> {
    // `SinkFacts` is not `Copy` since LE1b r1a: this takes it by value and hands the sink a
    // borrow of the same facts.
    let SinkFacts {
        max_context,
        prompt_len,
        prompt_ids,
        prompt_ids_later,
        prompt_clips,
        batched,
    } = facts;
    Box::new(ShaperSink::for_request(
        m,
        req,
        &SinkFacts {
            max_context,
            prompt_len,
            prompt_ids,
            prompt_ids_later,
            prompt_clips,
            batched,
        },
    ))
}

/// The ids of `text` (byte tokens, specials parsed, as the LA7 crates feed).
pub fn ids(tok: ByteTokenizer, text: &str) -> Vec<u32> {
    ShapeEncode::encode(&tok, text, true)
}

/// The dialect's end token as one id.
pub fn end_tok(tok: ByteTokenizer) -> u32 {
    let ids = ids(tok, "<|im_end|>");
    assert_eq!(ids.len(), 1, "the end token is one id");
    ids[0]
}

/// Push `text` byte by byte, returning every non-empty Delta.
pub fn drive(sink: &mut dyn TokenSink, tok: ByteTokenizer, text: &str) -> Vec<Delta> {
    ids(tok, text)
        .into_iter()
        .map(|id| sink.push(id, None))
        .filter(|d| !(d.content.is_empty() && d.reasoning.is_empty() && d.tool_calls.is_empty()))
        .collect()
}

/// Concatenated text of Deltas: `(content, reasoning)`.
pub fn texts(deltas: &[Delta]) -> (String, String) {
    let mut content = String::new();
    let mut reasoning = String::new();
    for d in deltas {
        content.push_str(&d.content);
        reasoning.push_str(&d.reasoning);
    }
    (content, reasoning)
}

/// The raw `Detokenizer(self.tok)` has no marks (S2399): a marked id decodes
/// plainly. (The r4 run's 400-line cap put this kit test beside the kit.)
#[tokio::test]
async fn a_raw_reply_decodes_marked_tokens_plainly() {
    let tok = leaked_tok();
    let mut m = model(tok);
    let a = ids(tok, "a")[0];
    m.marks.insert(a, "MARK-A".to_string());
    let mut req = base_req();
    req.reasoning.raw = true;
    let mut sink = sink_for(&m, &req, facts());
    assert_eq!(sink.push(a, None).content, "a", "raw decodes the id, not the mark");
}
