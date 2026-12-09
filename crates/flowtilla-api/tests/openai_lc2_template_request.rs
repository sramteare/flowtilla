//! Task LC2 run (f1): the request half of llama.cpp's `/apply-template` -
//! `template_request` gives the model's chat template what it renders a prompt
//! from: the messages, the tools and the reasoning ask, every refusal in the
//! Python's own words (LC2).
//!
//! Python: `serve/handler.py` 1576-1581 `_apply_template` (basalt-live-main @
//! 0db0a4faa): `openai_to_messages(req)`, `forced_call(req.get("tool_choice"),
//! tools, ...)` (a "none" choice offering no tools) and
//! `svc.thinking_kwargs(kw)`.

#![allow(clippy::doc_markdown, clippy::expect_used, clippy::unwrap_used)]

use flowtilla_api::openai::request::{chat_request, template_request, ChatDefaults};
use flowtilla_engine::generate::{ChatMessage, ContentPart, ReasoningSpec, Role, ToolSpec};
use serde_json::{json, Map, Value};

// The fields map of a JSON object body; anything else is empty.
fn obj(body: Value) -> Map<String, Value> {
    if let Value::Object(map) = body {
        map
    } else {
        Map::new()
    }
}

// A body through `template_request`, panicking on a refusal the test does not
// want.
fn templated(body: Value) -> (Vec<ChatMessage>, Vec<ToolSpec>, ReasoningSpec) {
    match template_request(&obj(body), &ChatDefaults::default()) {
        Ok(ask) => ask,
        Err(e) => panic!("the body must translate: {e}"),
    }
}

// The refusal `template_request` answers a body with, panicking when it takes
// it.
fn refused(body: Value) -> String {
    match template_request(&obj(body), &ChatDefaults::default()) {
        Ok(ask) => panic!("the body must be refused, got {ask:?}"),
        Err(e) => e,
    }
}

// The same body through `chat_request`, its outcome as received.
fn chat(body: Value) -> Result<flowtilla_engine::generate::GenRequest, String> {
    chat_request(&obj(body), None, &ChatDefaults::default(), false)
}

// One tool, in the wrapped `OpenAI` shape.
fn one_tool() -> Value {
    json!({"type": "function", "function": {"name": "get_time", "parameters": {"type": "object"}}})
}

#[test]
fn one_user_message_is_one_turn_with_no_tools_and_the_default_ask() {
    // 1579: openai_to_messages - the conversation as the template gets it; the
    // body named no tools and no reasoning word, so both come back empty.
    let (messages, tools, reasoning) = templated(json!({"messages": [{"role": "user", "content": "hi"}]}));
    assert_eq!(messages.len(), 1);
    assert_eq!(
        messages[0],
        ChatMessage {
            role: Role::User,
            content: vec![ContentPart::Text("hi".to_string())],
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }
    );
    assert!(tools.is_empty(), "a body with no `tools` offers none");
    assert_eq!(
        reasoning,
        ReasoningSpec::default(),
        "no reasoning word is the default ask"
    );
}

#[test]
fn a_none_tool_choice_offers_the_template_no_tools() {
    // 1580 with serve/frontend.py 1020-1021: forced_call returns (None, None)
    // for "none", exactly as the chat request reads it - so the rendered prompt
    // carries no tool schema.
    let body = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [one_tool()],
        "tool_choice": "none",
    });
    let (_, tools, _) = templated(body.clone());
    assert!(tools.is_empty(), "a none choice offers no tools, as in chat_request");
    // The same body without the choice does offer the tool.
    let (_, offered, _) = templated(json!({"messages": [{"role": "user", "content": "hi"}], "tools": [one_tool()]}));
    assert_eq!(offered.len(), 1);
    assert_eq!(offered[0].name, "get_time");
}

#[test]
fn a_bad_messages_field_refuses_with_the_chat_words() {
    // 1579 is the same openai_to_messages the chat route runs, so its first
    // refusal is the chat route's own message.
    let body = json!({"messages": 7});
    let from_chat = chat(body.clone()).expect_err("a number is no message list in chat either");
    assert_eq!(refused(body), from_chat);
}

#[test]
fn the_reasoning_effort_reaches_the_ask_as_chat_reads_it() {
    // 1581: thinking_kwargs(kw) - the effort the template renders with, which
    // is the reasoning word the same body gives the chat request.
    let body = json!({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "low"});
    let (_, _, reasoning) = templated(body.clone());
    assert_eq!(reasoning.effort.as_deref(), Some("low"));
    let req = chat(body).expect("a valid chat body must translate");
    assert_eq!(reasoning, req.reasoning, "one reasoning translation for both routes");
}
