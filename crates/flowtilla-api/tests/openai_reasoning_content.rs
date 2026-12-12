//! LD-R slice a (round 2): pin that the OpenAI translation stores
//! `reasoning_content` - a non-empty string as `Some(text)`, `""` and null as
//! `None` - exactly as Python's frontend drops them. Removing the
//! `.filter(|text| !text.is_empty())` of `messages_to_chat`
//! (`crates/flowtilla-api/src/openai/request.rs`) fails no test today, because
//! the render also drops an empty string; these tests pin the translation
//! itself, not what the renderer makes of it.
//!
//! Python: `serve/frontend.py` 690-695 `openai_to_messages`:
//! `rc = msg.get("reasoning_content")` ... `if rc: out["reasoning_content"] = rc`.
//! A truthy value (a non-empty string) is kept on the message dict the template
//! reads, on ANY role, while `""`, null and a missing key are all dropped, so
//! the template sees the three identically.

#![allow(clippy::doc_markdown, clippy::expect_used, clippy::unwrap_used)]

use flowtilla_api::openai::request::{chat_request, ChatDefaults};
use flowtilla_engine::generate::{ChatMessage, GenRequest, Prompt, Role};
use serde_json::{json, Map, Value};

// The fields map of a JSON object body; anything else is empty.
fn obj(body: Value) -> Map<String, Value> {
    if let Value::Object(map) = body {
        map
    } else {
        Map::new()
    }
}

// The same body through `chat_request`, its outcome as received.
fn chat(body: Value) -> Result<GenRequest, String> {
    chat_request(&obj(body), None, &ChatDefaults::default(), false)
}

// The one message of a one-message body, panicking on a refusal or another
// prompt shape.
fn one_message(body: Value) -> ChatMessage {
    let req = chat(body).expect("a valid chat body must translate");
    match &req.input {
        Prompt::Messages(messages) => {
            assert_eq!(messages.len(), 1, "the body carries one message");
            messages[0].clone()
        }
        Prompt::Text(_) | Prompt::Tokens(_) => panic!("expected messages, got {:?}", req.input),
    }
}

#[test]
fn a_non_empty_reasoning_content_is_stored_on_its_turn() {
    // frontend.py 690-695: `if rc:` keeps a non-empty string on the message
    // dict, on any role - so the assistant's `hmm` is stored as `Some("hmm")`.
    let message = one_message(json!({
        "messages": [{"role": "assistant", "content": "a", "reasoning_content": "hmm"}]
    }));
    assert_eq!(message.reasoning_content.as_deref(), Some("hmm"));

    // The same on a USER turn: the key is carried on ANY role.
    let message = one_message(json!({
        "messages": [{"role": "user", "content": "hi", "reasoning_content": "mine"}]
    }));
    assert_eq!(message.reasoning_content.as_deref(), Some("mine"));
    assert_eq!(message.role, Role::User);
}

#[test]
fn an_empty_or_null_reasoning_content_is_stored_as_none() {
    // frontend.py 692: `if rc:` is false for `""` and for null, so neither is
    // stored and the key is dropped - exactly the missing key.
    let message = one_message(json!({
        "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}]
    }));
    assert_eq!(message.reasoning_content, None, "an empty string is nothing");

    let message = one_message(json!({
        "messages": [{"role": "user", "content": "hi", "reasoning_content": null}]
    }));
    assert_eq!(message.reasoning_content, None, "a null is nothing");

    let message = one_message(json!({"messages": [{"role": "user", "content": "hi"}]}));
    assert_eq!(message.reasoning_content, None, "a missing key is nothing");
}

#[test]
fn a_non_string_reasoning_content_is_refused() {
    // frontend.py 687-689: a non-string, non-null `reasoning_content` is a 400
    // with the Python's words, before anything is stored.
    let err = chat(json!({
        "messages": [{"role": "user", "content": "hi", "reasoning_content": 5}]
    }))
    .expect_err("a number is no reasoning_content");
    assert_eq!(err, "reasoning_content must be a string");
}

#[test]
fn the_chat_request_may_be_rendered() {
    // The route's `render_ok` gate: this translation carries everything Python's
    // render reads - the messages down to a non-empty `reasoning_content` of ANY
    // role - so every chat request may be rendered, with or without the key.
    for body in [
        json!({"messages": [{"role": "user", "content": "hi"}]}),
        json!({"messages": [{"role": "assistant", "content": "a", "reasoning_content": "hmm"}]}),
        json!({"messages": [{"role": "user", "content": "hi", "reasoning_content": ""}]}),
        json!({"messages": [{"role": "user", "content": "hi", "reasoning_content": null}]}),
    ] {
        let req = chat(body.clone()).expect("a valid chat body must translate");
        assert!(req.render_ok, "the chat request may be rendered: {body}");
    }
}
