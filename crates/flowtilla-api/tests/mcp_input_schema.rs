//! The MCP `inputSchema` cases from `tests/data/mcp_input_schema/tools.json`,
//! driven through the public chat, Anthropic and Responses request translators.
//! Python: `serve/frontend.py::_tool_list` and `serve/api/responses.py::request_tools`.

#![allow(clippy::doc_markdown, clippy::too_many_lines)]

use flowtilla_api::anthropic::request::messages_request;
use flowtilla_api::openai::request::{chat_request, ChatDefaults};
use flowtilla_api::responses::request::responses_request;
use flowtilla_engine::generate::ToolSpec;
use serde_json::{json, Map, Value};

#[test]
fn every_mcp_input_schema_golden_case_matches_the_public_translation() {
    let data: Value = match serde_json::from_str(include_str!("data/mcp_input_schema/tools.json")) {
        Ok(data) => data,
        Err(error) => panic!("the golden file must be JSON: {error}"),
    };
    let Some(cases) = data["cases"].as_array() else {
        panic!("the golden file must contain a cases array");
    };
    assert_eq!(cases.len(), 17, "every golden case must be present");

    for case in cases {
        let Some(name) = case["name"].as_str() else {
            panic!("every golden case must have a name");
        };
        let Some(route) = case["route"].as_str() else {
            panic!("case {name} must have a route");
        };
        let mut fields = Map::new();
        fields.insert("tools".to_string(), case["tools"].clone());
        if route == "responses" {
            fields.insert("input".to_string(), json!("q"));
        }
        let translated: Result<Vec<ToolSpec>, String> = match route {
            "chat" => chat_request(&fields, None, &ChatDefaults::default(), false).map(|request| request.tools),
            "anthropic" => {
                messages_request(&fields, None, &ChatDefaults::default(), false, true).map(|request| request.tools)
            }
            "responses" => responses_request(&fields, None, &ChatDefaults::default(), false)
                .map(|ask| ask.gen.tools)
                .map_err(|error| error.message),
            _ => panic!("case {name} has an unknown route {route}"),
        };

        if let Some(expected_error) = case.get("error") {
            let Some(expected_error) = expected_error.as_str() else {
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
            continue;
        }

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
}
