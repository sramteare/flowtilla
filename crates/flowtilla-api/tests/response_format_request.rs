//! `GenRequest::response_format` from each API mapping, against the golden
//! corpus `tools/response_format_fixtures.py` generates from the Python
//! reference: the chat-shaped format `chat_format` reduced to what
//! `render_format` keeps (`type`, and for a schema `json_schema.schema`).
//!
//! The corpus is `crates/flowtilla-families/tests/data/mistral5/response_format_corpus.json`;
//! never edit it by hand.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_api::anthropic::request::messages_request;
use flowtilla_api::openai::request::{chat_request, ChatDefaults};
use flowtilla_api::responses::request::responses_request;
use flowtilla_engine::generate::GenRequest;
use serde_json::{json, Map, Value};

fn obj(body: Value) -> Map<String, Value> {
    if let Value::Object(map) = body {
        map
    } else {
        panic!("the body must be a JSON object")
    }
}

fn chat(body: Value) -> GenRequest {
    match chat_request(&obj(body), None, &ChatDefaults::default(), false) {
        Ok(req) => req,
        Err(e) => panic!("the chat request must translate: {e}"),
    }
}

fn responses(body: Value) -> GenRequest {
    match responses_request(&obj(body), None, &ChatDefaults::default(), false) {
        Ok(ask) => ask.gen,
        Err(e) => panic!("the responses request must translate: {:?}", e.message),
    }
}

fn anthropic(body: Value) -> GenRequest {
    match messages_request(&obj(body), None, &ChatDefaults::default(), false, true) {
        Ok(req) => req,
        Err(e) => panic!("the anthropic request must translate: {e}"),
    }
}

/// The chat-shaped format reduced to what `render_format` keeps.
fn reduced(chat_format: &Value) -> Option<Value> {
    match chat_format.get("type").and_then(Value::as_str) {
        Some("json_object") => Some(json!({"type": "json_object"})),
        Some("json_schema") => Some(json!({
            "type": "json_schema",
            "json_schema": {"schema": chat_format["json_schema"]["schema"].clone()},
        })),
        _ => None,
    }
}

#[test]
fn each_mapping_carries_the_reduced_response_format() {
    let corpus: Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../flowtilla-families/tests/data/mistral5/response_format_corpus.json"
    )))
    .expect("the corpus is JSON");
    let cases = corpus["cases"].as_array().expect("the corpus holds cases");
    assert!(!cases.is_empty(), "the corpus holds cases");
    for case in cases {
        let name = case["name"].as_str().unwrap_or("<unnamed>");
        let format = case["request_format"].clone();
        let req = match case["api"].as_str().unwrap_or("") {
            "chat" => chat(json!({
                "messages": [{"role": "user", "content": "Give me JSON."}],
                "response_format": format,
                "max_tokens": 16,
            })),
            "responses" => responses(json!({
                "input": "Give me JSON.",
                "text": {"format": format},
            })),
            "anthropic" => anthropic(json!({
                "messages": [{"role": "user", "content": "Give me JSON."}],
                "max_tokens": 16,
                "output_config": {"format": format},
            })),
            other => panic!("{name}: unknown api {other:?}"),
        };
        assert_eq!(
            req.response_format,
            reduced(&case["chat_format"]),
            "{name}: the mapping carries the reduced chat-shaped format"
        );
    }
}

#[test]
fn completions_carry_no_response_format() {
    // Python's raw completions path never calls `format_kwargs`.
    let req = match flowtilla_api::openai::request::completions_request(
        &obj(json!({"prompt": "Give me JSON."})),
        None,
        &ChatDefaults::default(),
        false,
    ) {
        Ok(req) => req,
        Err(e) => panic!("the completions request must translate: {e}"),
    };
    assert_eq!(req.response_format, None, "completions carry no response format");
}
