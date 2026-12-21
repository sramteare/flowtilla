//! `response_format` on the two text routes: `template_request` checks the
//! reasoning ask first, then the tool choice, then the request's format with
//! `check_format`, and `count_tokens_request` with `anthropic_format` (after
//! `stop_sequences`), each returning `render_format`'s chat-shaped value.
//!
//! Python: `serve/handler_raw.py::RawRoutes._apply_template` and
//! `serve/handler_raw.py::RawRoutes._count_tokens`. Every expected text and
//! value comes from the golden corpus `tools/text_route_format_fixtures.py`
//! generates; never edit it by hand.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_api::anthropic::request::count_tokens_request;
use flowtilla_api::openai::request::{chat_request, template_request, ChatDefaults};
use serde_json::{json, Map, Value};

const CORPUS: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../flowtilla-server/tests/data/text_route_format/corpus.json"
);

fn corpus() -> Value {
    let text = std::fs::read_to_string(CORPUS).unwrap_or_else(|e| panic!("read {CORPUS}: {e}"));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("parse {CORPUS}: {e}"))
}

fn obj(body: Value) -> Map<String, Value> {
    if let Value::Object(map) = body {
        map
    } else {
        panic!("the request must be a JSON object: {body}")
    }
}

/// The format the route answers for one request, panicking on a refusal.
fn format_of(route: &str, request: Value) -> Option<Value> {
    let fields = obj(request);
    match route {
        "apply-template" => match template_request(&fields, &ChatDefaults::default()) {
            Ok((_messages, _tools, _reasoning, format)) => format,
            Err(e) => panic!("{route} must take the request: {e}"),
        },
        "count_tokens" => match count_tokens_request(&fields, &ChatDefaults::default(), true) {
            Ok((_messages, _tools, _reasoning, format)) => format,
            Err(e) => panic!("{route} must take the request: {e}"),
        },
        other => panic!("unknown route {other:?}"),
    }
}

#[test]
fn every_refusal_row_answers_python_exact_text() {
    let corpus = corpus();
    let rows = corpus["refusals"].as_array().expect("refusals is a list");
    assert!(!rows.is_empty(), "the corpus holds refusals");
    for row in rows {
        let name = row["name"].as_str().unwrap_or("<unnamed>");
        let route = row["route"].as_str().unwrap_or("");
        let fields = obj(row["request"].clone());
        let refused = match route {
            "apply-template" => template_request(&fields, &ChatDefaults::default()).err(),
            "count_tokens" => count_tokens_request(&fields, &ChatDefaults::default(), true).err(),
            other => panic!("{name}: unknown route {other:?}"),
        };
        assert_eq!(
            refused.as_deref(),
            Some(row["error"].as_str().unwrap_or("<no error>")),
            "{name}: the first failing check, in Python's order"
        );
    }
}

#[test]
fn good_formats_come_back_as_render_format() {
    let corpus = corpus();
    let rows = corpus["prompts"].as_array().expect("prompts is a list");
    assert!(!rows.is_empty(), "the corpus holds prompts");
    for row in rows {
        let name = row["name"].as_str().unwrap_or("<unnamed>");
        let route = row["route"].as_str().unwrap_or("");
        let wanted = if row["response_format"].is_null() {
            None
        } else {
            Some(row["response_format"].clone())
        };
        assert_eq!(
            format_of(route, row["request"].clone()),
            wanted,
            "{name}: the format the render is handed"
        );
    }
}

#[test]
fn no_format_is_none_on_both_routes() {
    let corpus = corpus();
    let rows = corpus["prompts"].as_array().expect("prompts is a list");
    for row in rows {
        let name = row["name"].as_str().unwrap_or("<unnamed>");
        let route = row["route"].as_str().unwrap_or("");
        let mut request = obj(row["request"].clone());
        match route {
            "apply-template" => {
                request.remove("response_format");
                assert_eq!(format_of(route, Value::Object(request.clone())), None, "{name}: absent");
                request.insert("response_format".to_string(), json!({"type": "text"}));
                assert_eq!(format_of(route, Value::Object(request)), None, "{name}: text");
            }
            "count_tokens" => {
                request.remove("output_config");
                request.remove("output_format");
                assert_eq!(format_of(route, Value::Object(request)), None, "{name}: absent");
            }
            other => panic!("{name}: unknown route {other:?}"),
        }
    }
}

#[test]
fn chat_request_checks_reasoning_before_tool_choice_and_format() {
    // The chat route's `chat_request` runs `openai_to_messages` first, so
    // the reasoning refusals recorded for the apply-template rows answer
    // before the tool choice and the response format there too.
    let corpus = corpus();
    let rows = corpus["refusals"].as_array().expect("refusals is a list");
    for name in [
        "apply_template_order_effort_before_format",
        "apply_template_order_effort_before_tool_choice",
        "apply_template_order_template_kwargs_before_format",
    ] {
        let row = rows
            .iter()
            .find(|row| row["name"].as_str() == Some(name))
            .unwrap_or_else(|| panic!("the corpus holds {name}"));
        let fields = obj(row["request"].clone());
        assert_eq!(
            chat_request(&fields, None, &ChatDefaults::default(), false).err(),
            Some(row["error"].as_str().unwrap_or("<no error>").to_string()),
            "{name}: the reasoning refusal, in openai_to_messages' order"
        );
    }
}
