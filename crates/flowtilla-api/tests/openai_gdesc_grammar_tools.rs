//! The grammar's tool objects on the chat route: `_as_function`
//! (`serve/api/grammar.py` 28-31, applied at 49) passes each request tool
//! through as received - `serve/frontend.py` 716-717 unwraps the `function`
//! object and holds the rest as it came - so a tool sent without a
//! `description` reaches `GenRequest::grammar` with no `description` key.
//! Driven through [`chat_request`] like `mutants_request.rs` does.

use flowtilla_api::openai::request::{chat_request, ChatDefaults};
use flowtilla_engine::generate::GenRequest;
use serde_json::{json, Map, Value};

/// The fields map of a JSON object body.
fn obj(body: Value) -> Map<String, Value> {
    if let Value::Object(map) = body {
        map
    } else {
        Map::new()
    }
}

/// `chat_request` with the server's own defaults, panicking on a refusal.
fn chat(body: Value) -> GenRequest {
    match chat_request(&obj(body), None, &ChatDefaults::default(), false) {
        Ok(req) => req,
        Err(e) => panic!("the request must translate: {e}"),
    }
}

/// The grammar's compact JSON text.
fn grammar_text(req: &GenRequest) -> String {
    match &req.grammar {
        Some(text) => text.clone(),
        None => panic!("the request carries a grammar"),
    }
}

/// The `function` object of the grammar's first tool.
fn first_function(text: &str) -> Map<String, Value> {
    let value: Value = match serde_json::from_str(text) {
        Ok(value) => value,
        Err(e) => panic!("the grammar is JSON: {e}"),
    };
    match value
        .get("tools")
        .and_then(Value::as_array)
        .and_then(|tools| tools.first())
        .and_then(|tool| tool.get("function"))
        .and_then(Value::as_object)
    {
        Some(function) => function.clone(),
        None => panic!("the grammar holds a tool object: {text}"),
    }
}

/// Python: `_as_function` (`serve/api/grammar.py` 28-31, 49) - a tool offered
/// without a description has no `description` key in the grammar's tool.
#[test]
fn a_tool_without_a_description_has_no_description_key() {
    let req = chat(json!({"tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}]}));
    let function = first_function(&grammar_text(&req));
    assert_eq!(function.get("name"), Some(&json!("f")));
    assert!(
        !function.contains_key("description"),
        "the tool object holds no description key, got: {function:?}"
    );
}

/// Python: the tool as received - a sent description reaches the grammar, and
/// the keys keep the order name, description, parameters.
#[test]
fn a_sent_description_reaches_the_grammar_in_order() {
    let req =
        chat(json!({"tools": [{"type": "function", "function": {"name": "f", "description": "d", "parameters": {}}}]}));
    let text = grammar_text(&req);
    let function = first_function(&text);
    assert_eq!(function.get("description"), Some(&json!("d")));
    assert!(
        text.contains(r#"{"name":"f","description":"d","parameters":{"additionalProperties":true}}"#),
        "the key order is name, description, parameters: {text}"
    );
}
