#![allow(clippy::unwrap_used, clippy::expect_used)]
//! The ERNIE 5.5 Flash goldens: the corpus of `tools/ernie55_fixtures.py`
//! over the Python reference (basalt @ v0.10.0,
//! `serve/models/ernie55.py::Ernie55Template` and
//! `serve/models/ernie55.py::Ernie55Parser`) replayed through the port -
//! the `Ernie55Template` render cases and the `Ernie55Parser` cases.
//!
//! The corpus records what Python's `Ernie55Template.render` and
//! `Ernie55Parser` do with each case (the `cuts` of the Python tests' `parse`
//! helper for the parser); the replay below feeds the same pieces and
//! compares the same figures.

use flowtilla_families::ernie55::dialect::{Ernie55Parser, Ernie55Template, TemplateArgs, TemplateError};
use flowtilla_models::parse::EventKind;
use serde_json::{json, Value};

/// The corpus, relative to this crate's directory (the tests run with the
/// package root as the working directory).
const CORPUS: &str = "tests/data/ernie55/goldens.json";

/// The corpus as its `renders` and `parsers` arrays.
fn corpus() -> (Vec<Value>, Vec<Value>) {
    let text = std::fs::read_to_string(CORPUS).unwrap_or_else(|e| panic!("read {CORPUS}: {e}"));
    let corpus: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{CORPUS}: {e}"));
    let renders = corpus
        .get("renders")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_else(|| panic!("{CORPUS}: no renders"));
    let parsers = corpus
        .get("parsers")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_else(|| panic!("{CORPUS}: no parsers"));
    (renders, parsers)
}

/// The corpus's `kwargs` as [`TemplateArgs`]: each key the template names,
/// absent keys left at the template's own default.
fn args_from(kwargs: &Value) -> TemplateArgs<'_> {
    let obj = kwargs.as_object();
    TemplateArgs {
        add_generation_prompt: obj
            .and_then(|o| o.get("add_generation_prompt"))
            .and_then(Value::as_bool)
            .unwrap_or(true),
        enable_thinking: obj.and_then(|o| o.get("enable_thinking")),
        reasoning_effort: obj.and_then(|o| o.get("reasoning_effort")),
        preserve_thinking: obj.and_then(|o| o.get("preserve_thinking")).and_then(Value::as_bool),
        parallel_tool_calls: obj.and_then(|o| o.get("parallel_tool_calls")),
        sort_keys: obj.and_then(|o| o.get("sort_keys")).and_then(Value::as_bool),
    }
}

/// Python's exception class of a render case as the port's [`TemplateError`]:
/// a `ValueError` (and its `JSONDecodeError` subclass) is the request's
/// fault, a `TypeError` is fatal.
fn template_error(case: &Value) -> TemplateError {
    let message = case.get("message").and_then(Value::as_str).unwrap_or_default();
    match case.get("error").and_then(Value::as_str) {
        Some("TypeError") => TemplateError::Fatal(message.to_string()),
        _ => TemplateError::Request(message.to_string()),
    }
}

/// Every render case of the corpus, byte for byte: the rendered text on the
/// `ok` cases, the exception's class and message on the refused ones.
#[test]
fn the_render_goldens_match() {
    let (renders, _) = corpus();
    let template = Ernie55Template;
    for case in &renders {
        let name = case.get("name").and_then(Value::as_str).unwrap_or_default();
        let messages = case.get("messages").unwrap_or(&Value::Null);
        let kwargs = case.get("kwargs").cloned().unwrap_or_else(|| json!({}));
        let args = args_from(&kwargs);
        let got = template.render(messages, kwargs.get("tools"), &args);
        if case.get("ok").and_then(Value::as_bool) == Some(true) {
            let want = case.get("text").and_then(Value::as_str).unwrap_or_default();
            assert_eq!(
                got.unwrap_or_else(|e| panic!("{name}: the render refused: {e}")),
                want,
                "{name}: the rendered prompt"
            );
        } else {
            let want = template_error(case);
            assert_eq!(got.expect_err("{name}: the render should refuse"), want, "{name}");
        }
    }
    assert_eq!(
        renders.len(),
        52,
        "the corpus carries the render cases: {}",
        renders.len()
    );
}

/// Every parser case of the corpus: the text fed in the case's pieces, the
/// events collected, and the same figures the corpus records - the joined
/// reasoning and content, the finished calls (name and arguments) and each
/// call's streamed `tool_args` text in `tool_start` order.
#[test]
fn the_parser_goldens_match() {
    let (_, parsers) = corpus();
    for case in &parsers {
        let name = case.get("name").and_then(Value::as_str).unwrap_or_default();
        let text = case.get("text").and_then(Value::as_str).unwrap_or_default();
        let thinking = case.get("thinking").and_then(Value::as_bool).unwrap_or(true);
        let stream_tools = case.get("stream_tools").and_then(Value::as_bool).unwrap_or(true);
        let tools = case.get("tools").cloned();
        let cuts: Vec<usize> = case
            .get("cuts")
            .and_then(Value::as_array)
            .map(|list| {
                list.iter()
                    .filter_map(Value::as_u64)
                    .filter_map(|n| usize::try_from(n).ok())
                    .collect()
            })
            .unwrap_or_default();

        let mut parser = Ernie55Parser::new(thinking, tools.as_ref(), stream_tools);
        let mut events = Vec::new();
        let mut last = 0;
        for cut in cuts.iter().copied().chain(std::iter::once(text.chars().count())) {
            let start = byte_of(text, last);
            let end = byte_of(text, cut);
            events.extend(parser.feed(&text[start..end]));
            last = cut;
        }
        events.extend(parser.finish());

        let reasoning: String = events
            .iter()
            .filter(|e| e.kind == EventKind::Reasoning)
            .map(|e| e.text.as_str())
            .collect();
        let content: String = events
            .iter()
            .filter(|e| e.kind == EventKind::Content)
            .map(|e| e.text.as_str())
            .collect();
        let calls: Vec<Value> = events
            .iter()
            .filter(|e| e.kind == EventKind::ToolCall)
            .filter_map(|e| {
                e.call.as_ref()?;
                Some(json!({ "name": e.call.as_ref().unwrap().name, "arguments": e.call.as_ref().unwrap().arguments }))
            })
            .collect();
        // The streamed arguments per call, in `tool_start` order.
        let mut order: Vec<String> = Vec::new();
        let mut streamed: std::collections::HashMap<String, String> = std::collections::HashMap::new();
        for event in &events {
            match event.kind {
                EventKind::ToolStart => {
                    if let Some(call) = &event.call {
                        if !order.contains(&call.id) {
                            order.push(call.id.clone());
                            streamed.insert(call.id.clone(), String::new());
                        }
                    }
                }
                EventKind::ToolArgs => {
                    if let Some(call) = &event.call {
                        streamed.entry(call.id.clone()).or_default().push_str(&event.text);
                    }
                }
                EventKind::Reasoning | EventKind::Content | EventKind::ToolCall => {}
            }
        }
        let streamed: Vec<Value> = order
            .iter()
            .map(|id| json!(streamed.get(id).cloned().unwrap_or_default()))
            .collect();

        assert_eq!(
            case.get("reasoning").and_then(Value::as_str),
            Some(reasoning.as_str()),
            "{name}: the reasoning"
        );
        assert_eq!(
            case.get("content").and_then(Value::as_str),
            Some(content.as_str()),
            "{name}: the content"
        );
        assert_eq!(
            case.get("calls").and_then(Value::as_array),
            Some(&calls),
            "{name}: the calls"
        );
        assert_eq!(
            case.get("streamed").and_then(Value::as_array),
            Some(&streamed),
            "{name}: the streamed arguments"
        );
    }
    assert_eq!(
        parsers.len(),
        144,
        "the corpus carries the parser cases: {}",
        parsers.len()
    );
}

/// The character offset `cut` as a byte offset (the corpus cuts by character,
/// as Python does; the port feeds slices).
fn byte_of(text: &str, cut: usize) -> usize {
    text.char_indices().nth(cut).map_or(text.len(), |(i, _)| i)
}
