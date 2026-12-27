//! An Inkling 2 forced call with thinking off on a grammar engine gets the
//! thinking-off grammar (basalt v0.10.0 `serve/service.py::Service.run`, the
//! guard) and the first-pass grammar offset (the same function's
//! `forced_now and has_grammar` block); with `tool_choice: auto` and thinking
//! off, Inkling 2's `none_effort` keeps thinking on (`thinking_on`), so neither
//! happens.

use std::collections::HashMap;
use std::sync::Arc;

use flowtilla_engine::basalt::backend::session_task::{SinkFacts, TokenSink};
use flowtilla_engine::generate::{GenRequest, Prompt, ToolChoice, ToolSpec};
use flowtilla_engine::shaping::{AnswerRoom, ShapeCaps, ShapeEncode, ShapeModel, ShaperSink};
use flowtilla_families::inkling2::dialect::forced_opening;
use flowtilla_families::inkling2::engines::basalt::shape_dialect;
use flowtilla_families::inkling2::parser::Inkling2Parser;
use flowtilla_models::byte_tok::ByteTokenizer;

fn kit() -> ShapeModel<ByteTokenizer, Inkling2Parser> {
    ShapeModel {
        tok: Box::leak(Box::new(ByteTokenizer::new())),
        dialect: shape_dialect(Vec::new()),
        marks: HashMap::new(),
        parser: Inkling2Parser::new,
        forced_opening,
        caps: ShapeCaps {
            soft_stops: false,
            ban_allowed: true,
            has_grammar: false,
        },
        thinking_loop_tokens: 256,
        reasoning_budget_tokens: None,
        answer_room: AnswerRoom::Fixed(0),
        grammar_engine: true,
        grammar_bans_thinking: false,
        minimal_off: false,
    }
}

fn ids_request(
    kit: &ShapeModel<ByteTokenizer, Inkling2Parser>,
    choice: ToolChoice,
    opening: &str,
    tools: &[&str],
) -> (GenRequest, SinkFacts) {
    let ids = ShapeEncode::encode(
        kit.tok,
        &format!("hello world{}{opening}", kit.dialect.no_think_lead),
        true,
    );
    let prompt_len = u32::try_from(ids.len()).unwrap_or(u32::MAX);
    let facts = SinkFacts {
        max_context: 0,
        prompt_len,
        prompt_ids: Some(Arc::from(ids.as_slice())),
        prompt_ids_later: None,
        prompt_clips: false,
        batched: false,
    };
    let mut request = GenRequest::new(Prompt::Tokens(ids), 64);
    request.reasoning.thinking = false;
    request.tools = tools
        .iter()
        .map(|name| ToolSpec::new((*name).to_string(), "{}".to_string()))
        .collect();
    request.tool_choice = choice;
    (request, facts)
}

#[test]
fn a_forced_call_with_thinking_off_sends_think_false_and_the_offset() {
    let model = kit();
    let opening = forced_opening(Some("f"));
    let (request, facts) = ids_request(&model, ToolChoice::Named("f".to_string()), &opening, &["f"]);
    let mut sink = ShaperSink::for_request(&model, &request, &facts);
    assert_eq!(
        sink.guarded_grammar(),
        Some(r#"{"kind":"text","calls":true,"think":false}"#.to_string())
    );
    assert!(sink.forced_call_under_grammar());
    let Some(words) = sink.first_pass() else {
        panic!("the fresh sink has first-pass words");
    };
    let offset = ShapeEncode::encode(model.tok, "hello world", true).len();
    let Ok(offset) = u32::try_from(offset) else {
        panic!("the offset fits a u32");
    };
    assert_eq!(words.grammar_at, Some(offset));
}

/// With two tools, `required` opens unnamed; with one, it names the tool.
#[test]
fn required_is_forced_the_same_way() {
    let model = kit();
    let opening = forced_opening(None);
    let (request, facts) = ids_request(&model, ToolChoice::Required, &opening, &["f", "g"]);
    let mut sink = ShaperSink::for_request(&model, &request, &facts);
    assert_eq!(
        sink.guarded_grammar(),
        Some(r#"{"kind":"text","calls":true,"think":false}"#.to_string())
    );
    assert!(sink.forced_call_under_grammar());
    let Some(words) = sink.first_pass() else {
        panic!("the fresh sink has first-pass words");
    };
    let offset = ShapeEncode::encode(model.tok, "hello world", true).len();
    let Ok(offset) = u32::try_from(offset) else {
        panic!("the offset fits a u32");
    };
    assert_eq!(words.grammar_at, Some(offset));
}

#[test]
fn auto_with_thinking_off_keeps_thinking_and_sends_neither() {
    let model = kit();
    let opening = forced_opening(Some("f"));
    let (request, facts) = ids_request(&model, ToolChoice::Auto, &opening, &["f"]);
    let mut sink = ShaperSink::for_request(&model, &request, &facts);
    assert_eq!(sink.guarded_grammar(), None);
    assert!(!sink.forced_call_under_grammar());
    let first_pass = sink.first_pass();
    assert!(first_pass.is_none_or(|words| words.grammar_at.is_none()));
}
