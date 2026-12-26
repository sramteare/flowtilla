use std::sync::Arc;

use flowtilla_engine::basalt::backend::session_task::{PassStep, SinkFacts, TokenSink};
use flowtilla_engine::family::KitSettings;
use flowtilla_engine::generate::{Delta, FinishReason, GenRequest, Prompt, ToolChoice, ToolSpec};
use flowtilla_engine::shaping::{AnswerRoom, ShaperSink};
use serde_json::Value;

#[path = "support/glimmer_tok.rs"]
mod glimmer_tok;

/// Rust closes the open message before the forced call; see the Muse Glimmer
/// entry in `docs/followups.md`.
const RUST_DIFFERS: &[&str] = &["self_then_user", "self_then_bare"];

#[derive(Debug, PartialEq)]
struct Call {
    name: String,
    arguments: Value,
}

#[derive(Debug)]
struct View {
    content: String,
    reasoning: String,
    calls: Vec<Call>,
    finish: String,
    reason: FinishReason,
    continuation: Option<String>,
}

#[derive(Default)]
struct CallParts {
    name: String,
    arguments: String,
}

fn settings() -> KitSettings {
    KitSettings {
        thinking_loop_tokens: 64,
        reasoning_budget_tokens: None,
        answer_room: AnswerRoom::Auto,
        grammar_engine: true,
    }
}

fn golden() -> Value {
    serde_json::from_str(include_str!("data/museglimmer/forced_after_thinking.json"))
        .unwrap_or_else(|err| panic!("the Glimmer golden is JSON: {err}"))
}

fn json(text: &str) -> Value {
    serde_json::from_str(text).unwrap_or_else(|err| panic!("call arguments are JSON: {err}: {text}"))
}

fn text_field<'a>(value: &'a Value, field: &str) -> &'a str {
    value[field]
        .as_str()
        .unwrap_or_else(|| panic!("golden {field} is text: {value}"))
}

fn events(case: &Value) -> &[Value] {
    case["events"]
        .as_array()
        .map_or_else(|| panic!("golden events are an array: {case}"), Vec::as_slice)
}

fn golden_text(case: &Value, kind: &str) -> String {
    let mut text = String::new();
    for event in events(case) {
        if event["kind"].as_str() == Some(kind) {
            text.push_str(text_field(event, "text"));
        }
    }
    text
}

fn golden_calls(case: &Value) -> Vec<Call> {
    let mut calls = Vec::new();
    for event in events(case) {
        if event["kind"].as_str() == Some("tool_call") {
            calls.push(Call {
                name: text_field(event, "name").to_string(),
                arguments: event["arguments"].clone(),
            });
        }
    }
    calls
}

fn make_view(deltas: &[Delta], finish: FinishReason, continuation: Option<String>) -> View {
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut parts: Vec<CallParts> = Vec::new();
    for delta in deltas {
        content.push_str(&delta.content);
        reasoning.push_str(&delta.reasoning);
        for call in &delta.tool_calls {
            let index = usize::try_from(call.index).unwrap_or_else(|err| panic!("call index fits: {err}"));
            while parts.len() <= index {
                parts.push(CallParts::default());
            }
            if let Some(name) = &call.name {
                parts[index].name.clone_from(name);
            }
            parts[index].arguments.push_str(&call.arguments);
        }
    }
    let calls = parts
        .into_iter()
        .map(|part| Call {
            name: part.name,
            arguments: json(&part.arguments),
        })
        .collect();
    View {
        content,
        reasoning,
        calls,
        finish: finish.as_str().to_string(),
        reason: finish,
        continuation,
    }
}

fn run_case(golden: &Value, case: &Value) -> View {
    let kit =
        flowtilla_families::museglimmer::engines::basalt::shape_model(&glimmer_tok::glimmer_sections(), settings())
            .unwrap_or_else(|err| panic!("shape_model over glimmer_tok refused: {err}"));
    let prompt = vec![120, 121];
    let mut req = GenRequest::new(Prompt::Tokens(prompt.clone()), 256);
    req.reasoning.thinking = true;
    req.tools = vec![ToolSpec::new(
        "get_weather".to_string(),
        golden["tools"][0]["parameters"].to_string(),
    )];
    req.tool_choice = ToolChoice::Named("get_weather".to_string());
    let facts = SinkFacts {
        max_context: 0,
        prompt_len: u32::try_from(prompt.len()).unwrap_or(u32::MAX),
        prompt_ids: Some(Arc::from(prompt.as_slice())),
        prompt_ids_later: None,
        prompt_clips: false,
        batched: false,
    };
    let mut sink = ShaperSink::for_request(&kit, &req, &facts);
    let mut deltas = Vec::new();
    let pass1 = text_field(case, "pass1");
    let pass1_ids = kit
        .tok
        .encode(pass1, true, &[], &[])
        .unwrap_or_else(|err| panic!("pass 1 encodes: {err}"));
    for id in pass1_ids {
        deltas.push(sink.push(id, None));
    }
    let mut continuation = None;
    match sink.pass_step(FinishReason::Stop) {
        PassStep::Next(words) => {
            let next_prompt = words
                .prompt
                .unwrap_or_else(|| panic!("a continuation carries the whole prompt"));
            let after_prompt = next_prompt
                .get(prompt.len()..)
                .unwrap_or_else(|| panic!("the continuation starts after the request prompt"));
            continuation = Some(
                kit.tok
                    .decode(after_prompt)
                    .unwrap_or_else(|err| panic!("the continuation decodes: {err}")),
            );
            let body = text_field(case, "body");
            let body_ids = kit
                .tok
                .encode(body, true, &[], &[])
                .unwrap_or_else(|err| panic!("pass 2 encodes: {err}"));
            for id in body_ids {
                deltas.push(sink.push(id, None));
            }
            match sink.pass_step(FinishReason::Stop) {
                PassStep::End => {}
                other @ (PassStep::Next(_) | PassStep::Wait | PassStep::Fail(_)) => {
                    panic!("the second pass ends: {other:?}")
                }
            }
        }
        PassStep::End => {}
        other @ (PassStep::Wait | PassStep::Fail(_)) => panic!("the first pass ends: {other:?}"),
    }
    let end = sink.finish(FinishReason::Stop);
    deltas.push(end.delta);
    make_view(&deltas, end.finish, continuation)
}

fn check_case(name: &str) {
    let golden = golden();
    let case = golden["cases"]
        .as_array()
        .and_then(|cases| cases.iter().find(|case| case["name"].as_str() == Some(name)))
        .unwrap_or_else(|| panic!("golden case {name} exists"));
    let view = run_case(&golden, case);
    if RUST_DIFFERS.contains(&name) {
        let force = text_field(&golden, "force");
        let python_bug = events(case)
            .iter()
            .any(|event| event["kind"].as_str() == Some("content") && text_field(event, "text").starts_with(force))
            && !events(case)
                .iter()
                .any(|event| event["kind"].as_str() == Some("tool_call"));
        assert!(python_bug, "Python changed: drop {name} from RUST_DIFFERS");
        let want = Call {
            name: "get_weather".to_string(),
            arguments: json(r#"{"city":"Paris"}"#),
        };
        assert_eq!(view.calls, vec![want], "Rust makes the forced call");
        assert!(
            !view.content.contains("<|message|>"),
            "Rust content: {:?}",
            view.content
        );
        assert!(view.content.is_empty(), "Rust content after a forced call");
        assert_eq!(view.reason, FinishReason::ToolCalls, "the sink ends on the forced call");
        assert_eq!(view.reasoning, golden_text(case, "reasoning"));
        let continuation = view
            .continuation
            .as_deref()
            .unwrap_or_else(|| panic!("Rust asks for a continuation"));
        let golden_continuation = case["continuation"]
            .as_str()
            .unwrap_or_else(|| panic!("golden continuation is present: {case}"));
        let (before_force, after_force) = golden_continuation
            .rsplit_once(force)
            .unwrap_or_else(|| panic!("golden continuation contains the forced call"));
        let expected = format!("{before_force}<|eom|><|start|>assistant{force}{after_force}");
        assert_eq!(continuation, expected.as_str(), "Rust continuation: {continuation:?}");
    } else {
        assert_eq!(view.reasoning, golden_text(case, "reasoning"));
        assert_eq!(view.content, golden_text(case, "content"));
        assert_eq!(view.calls, golden_calls(case));
        assert_eq!(view.finish, text_field(case, "finish"));
        if let Some(golden_continuation) = case["continuation"].as_str() {
            let rust_continuation = view
                .continuation
                .as_deref()
                .unwrap_or_else(|| panic!("Rust asks for a continuation"));
            assert_eq!(rust_continuation, golden_continuation, "continuation");
        } else {
            assert_eq!(view.continuation, None, "Rust does not ask for a continuation");
        }
    }
}

#[test]
fn self_then_call() {
    check_case("self_then_call");
}

#[test]
fn self_then_user() {
    check_case("self_then_user");
}

#[test]
fn self_then_bare() {
    check_case("self_then_bare");
}

#[test]
fn self_ends_turn() {
    check_case("self_ends_turn");
}
