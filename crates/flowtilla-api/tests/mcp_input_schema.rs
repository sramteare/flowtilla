//! The MCP `inputSchema` cases from `tests/data/mcp_input_schema/tools.json`,
//! driven through the public chat, Anthropic and Responses request translators.
//! Python: `serve/frontend.py::_tool_list` and `serve/api/responses.py::request_tools`.

#![allow(clippy::doc_markdown)]

use flowtilla_api::anthropic::request::messages_request;
use flowtilla_api::openai::request::{chat_request, ChatDefaults};
use flowtilla_api::responses::request::responses_request;
use flowtilla_engine::generate::ToolSpec;
use serde_json::{json, Map, Value};

fn golden_cases() -> Vec<Value> {
    let data: Value = match serde_json::from_str(include_str!("data/mcp_input_schema/tools.json")) {
        Ok(data) => data,
        Err(error) => panic!("the golden file must be JSON: {error}"),
    };
    let Some(cases) = data["cases"].as_array() else {
        panic!("the golden file must contain a cases array");
    };
    cases.clone()
}

fn case_name(case: &Value) -> &str {
    let Some(name) = case["name"].as_str() else {
        panic!("every golden case must have a name");
    };
    name
}

fn case_route(case: &Value) -> &str {
    let name = case_name(case);
    let Some(route) = case["route"].as_str() else {
        panic!("case {name} must have a route");
    };
    route
}

fn cases_for(route: &str) -> Vec<Value> {
    golden_cases()
        .into_iter()
        .filter(|case| case_route(case) == route)
        .collect()
}

fn translate(case: &Value, route: &str) -> Result<Vec<ToolSpec>, String> {
    let name = case_name(case);
    let mut fields = Map::new();
    fields.insert("tools".to_string(), case["tools"].clone());
    if route == "responses" {
        fields.insert("input".to_string(), json!("q"));
    }
    match route {
        "chat" => chat_request(&fields, None, &ChatDefaults::default(), false).map(|request| request.tools),
        "anthropic" => {
            messages_request(&fields, None, &ChatDefaults::default(), false, true).map(|request| request.tools)
        }
        "responses" => responses_request(&fields, None, &ChatDefaults::default(), false)
            .map(|ask| ask.gen.tools)
            .map_err(|error| error.message),
        _ => panic!("case {name} has an unknown route {route}"),
    }
}

fn check_error(case: &Value, translated: Result<Vec<ToolSpec>, String>) {
    let name = case_name(case);
    let Some(expected_error) = case.get("error").and_then(Value::as_str) else {
        panic!("case {name} has a non-string error");
    };
    let message = match translated {
        Ok(tools) => panic!("case {name} must be refused, it translated to: {tools:?}"),
        Err(message) => message,
    };
    assert!(
        message.contains(expected_error),
        "case {name}: expected the full Python error {expected_error:?}, got {message:?}"
    );
}

fn check_tools(case: &Value, translated: Result<Vec<ToolSpec>, String>) {
    let name = case_name(case);
    let tools = match translated {
        Ok(tools) => tools,
        Err(message) => panic!("case {name} must translate, refused with: {message}"),
    };
    let Some(expected_functions) = case["functions"].as_array() else {
        panic!("case {name} must have a functions array");
    };
    assert_eq!(tools.len(), expected_functions.len(), "case {name}: tool count");
    for (tool, expected) in tools.iter().zip(expected_functions) {
        let Some(expected_name) = expected["name"].as_str() else {
            panic!("case {name}: every expected function must have a name");
        };
        assert_eq!(tool.name.as_str(), expected_name, "case {name}: tool name or order");
        let expected_parameters = match expected.get("parameters") {
            None | Some(Value::Null) => json!({}),
            Some(parameters) => parameters.clone(),
        };
        let parameters = match serde_json::from_str::<Value>(&tool.parameters_json) {
            Ok(parameters) => parameters,
            Err(error) => panic!("case {name}: parameters must be JSON: {error}"),
        };
        assert_eq!(parameters, expected_parameters, "case {name}: parameters");
        if let Some(expected_description) = expected.get("description") {
            assert_eq!(
                tool.description.as_deref(),
                expected_description.as_str(),
                "case {name}: description"
            );
        }
    }
}

fn check_case(case: &Value, route: &str) {
    let translated = translate(case, route);
    if case.get("error").is_some() {
        check_error(case, translated);
    } else {
        check_tools(case, translated);
    }
}

#[test]
fn every_golden_case_is_present() {
    assert_eq!(golden_cases().len(), 17, "every golden case must be present");
}

#[test]
fn chat_cases_match_the_public_translation() {
    let cases = cases_for("chat");
    assert_eq!(cases.len(), 10, "chat golden case count");
    for case in cases {
        check_case(&case, "chat");
    }
}

#[test]
fn anthropic_cases_match_the_public_translation() {
    let cases = cases_for("anthropic");
    assert_eq!(cases.len(), 6, "anthropic golden case count");
    for case in cases {
        check_case(&case, "anthropic");
    }
}

#[test]
fn responses_cases_match_the_public_translation() {
    let cases = cases_for("responses");
    assert_eq!(cases.len(), 1, "responses golden case count");
    for case in cases {
        check_case(&case, "responses");
    }
}
