//! LD3 (lane D): the Responses API request going down - a `POST /v1/responses`
//! body as the engine's [`GenRequest`](flowtilla_engine::generate::GenRequest),
//! every refusal a `ResponsesError` with the Python's message, param and code.
//!
//! Two kinds of test live here:
//!
//! * the ports of the request-half tests of basalt @ 0db0a4faa
//!   `serve/tests/test_responses.py`'s `Parsing` class, each named after the
//!   Python one and citing it;
//! * the corpus of `tools/ld3_fixtures.py`
//!   (`tests/data/responses/request/translate.json`), driven through the one
//!   public seam the route calls (`responses::request::responses_request`).
//!
//! The response-half tests (`Server`, `OverHttp`, `ToolRoundTrip`) belong to
//! LD4/LD6 and are listed for them in the LD3 report.
//!
//! Python: basalt @ 0db0a4faa `serve/`.

#![allow(clippy::doc_markdown, clippy::expect_used, clippy::unwrap_used)]

use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use flowtilla_api::openai::request::ChatDefaults;
use flowtilla_api::responses::request::{
    error_body, responses_request, stored_response_not_found, ResponsesAsk, ResponsesError, ToolKind, ToolName,
};
use flowtilla_engine::generate::{ChatMessage, ContentPart, Prompt, Role, ToolCall, ToolChoice};
use serde_json::{json, Map, Value};

// ---- the seams --------------------------------------------------------------------------------

/// The body as the fields map the translation reads; a body that is not an
/// object is no body at all.
fn obj(body: Value) -> Map<String, Value> {
    if let Value::Object(map) = body {
        map
    } else {
        panic!("the body must be a JSON object");
    }
}

/// The translation of a body that must translate.
fn translates(body: Value) -> ResponsesAsk {
    match responses_request(&obj(body), None, &ChatDefaults::default(), false) {
        Ok(ask) => ask,
        Err(error) => panic!(
            "the body must translate, refused with {:?} (param {:?}, code {:?})",
            error.message, error.param, error.code
        ),
    }
}

/// The refusal of a body that must not translate.
fn refuses(body: Value) -> ResponsesError {
    match responses_request(&obj(body), None, &ChatDefaults::default(), false) {
        Ok(ask) => panic!("the body must be refused, it translated to: {:?}", ask.gen),
        Err(error) => error,
    }
}

/// The refusal's param.
fn param_of(body: Value) -> Option<String> {
    refuses(body).param
}

/// The conversation of a translated body.
fn messages(ask: &ResponsesAsk) -> &[ChatMessage] {
    match &ask.gen.input {
        Prompt::Messages(messages) => messages,
        Prompt::Text(_) | Prompt::Tokens(_) => panic!("the Responses request must carry messages"),
    }
}

/// One message's text: its text parts joined, as `_text_of` joins them (the
/// engine renders the parts in order, so joining is what the template reads).
fn text_of(message: &ChatMessage) -> String {
    message
        .content
        .iter()
        .map(|part| match part {
            ContentPart::Text(text) => text.as_str(),
            ContentPart::Image { .. } => "",
        })
        .collect()
}

/// The Python's `assertEqual(input_messages(...), [...])` shape: a message's
/// `(role, text)` pair.
fn role_text(message: &ChatMessage) -> (Role, String) {
    (message.role, text_of(message))
}

/// The roles and texts of a translation's messages.
fn roles_and_texts(ask: &ResponsesAsk) -> Vec<(Role, String)> {
    messages(ask).iter().map(role_text).collect()
}

/// One tool call as `(name, parsed arguments)`: the engine carries the arguments
/// as JSON text, the Python's template as the mapping itself.
fn call_of(call: &ToolCall) -> (String, Value) {
    let arguments = serde_json::from_str::<Value>(&call.arguments)
        .unwrap_or_else(|e| panic!("the tool call arguments must be JSON: {e} in {}", call.arguments));
    (call.name.clone(), arguments)
}

/// Our own reasoning replay of a text, as `serve/api/responses.py` 110-118
/// encodes it.
fn replay_of(text: &str) -> String {
    format!("basalt.r1:{}", STANDARD.encode(json!({"text": text}).to_string()))
}

/// One message of a conversation as the Python's `input_messages` lists it: the
/// role, the joined text, the tool calls (name and parsed arguments) and the
/// call id a tool result answers.
#[derive(Debug, PartialEq)]
struct Row {
    role: Role,
    text: String,
    calls: Vec<(String, Value)>,
    call_id: Option<String>,
}

impl Row {
    fn of(message: &ChatMessage) -> Row {
        Row {
            role: message.role,
            text: text_of(message),
            calls: message.tool_calls.iter().map(call_of).collect(),
            call_id: message.tool_call_id.clone(),
        }
    }
}

// ---- the ports of serve/tests/test_responses.py's Parsing class ---------------------------------------------

/// Python: `test_a_string_input_is_one_user_message` (basalt @ 0db0a4faa
/// `serve/tests/test_responses.py` 34-36): `instructions` leads as a system
/// message and a string `input` is one user message.
#[test]
fn a_string_input_is_one_user_message() {
    let ask = translates(json!({"model": "basalt", "input": "hi", "instructions": "Be brief."}));
    assert_eq!(
        roles_and_texts(&ask),
        vec![(Role::System, "Be brief.".to_string()), (Role::User, "hi".to_string())]
    );
}

/// Python: `test_leading_developer_messages_join_the_system_message_later_ones_become_user`
/// (basalt @ 0db0a4faa `serve/tests/test_responses.py` 38-45): the leading
/// system/developer messages merge into one joined by "\n\n", and a later system
/// turn becomes a user turn (`_late_system_to_user`,
/// basalt @ 0db0a4faa `serve/frontend.py` 557-560).
#[test]
fn leading_developer_messages_join_the_system_message_and_later_ones_become_user() {
    let ask = translates(json!({
        "instructions": "I",
        "input": [
            {"type": "message", "role": "developer",
             "content": [{"type": "input_text", "text": "D1"}, {"type": "input_text", "text": "D2"}]},
            {"role": "user", "content": "u"},
            {"type": "message", "role": "developer", "content": "late"},
        ]
    }));
    assert_eq!(
        roles_and_texts(&ask),
        vec![
            (Role::System, "I\n\nD1D2".to_string()),
            (Role::User, "u".to_string()),
            (Role::User, "late".to_string()),
        ]
    );
}

/// Python: `test_codex_history_becomes_one_assistant_turn_per_answer` (basalt @
/// 0db0a4faa `serve/tests/test_responses.py` 47-72): the Codex replay - a user
/// message, a reasoning item, an assistant answer, two function calls (one
/// namespaced), their outputs in the order they finished, then a second
/// reasoning/call/output run - becomes one assistant turn per answer, the tool
/// results reordered to the calls' order (`_order_tool_results`,
/// basalt @ 0db0a4faa `serve/api/responses.py` 259-275) and the namespaced name
/// flattened to `ns.name`.
#[test]
fn codex_history_becomes_one_assistant_turn_per_answer() {
    let ask = translates(json!({"input": [
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "edit it"}]},
        {"type": "reasoning", "id": "rs_1", "summary": [],
         "content": [{"type": "reasoning_text", "text": "look first"}]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Looking."}]},
        {"type": "function_call", "id": "fc_1", "call_id": "c1", "name": "exec_command",
         "arguments": "{\"cmd\":\"cat a\"}"},
        {"type": "function_call", "id": "fc_2", "call_id": "c2", "name": "spawn_agent",
         "namespace": "multi_agent_v1", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c2", "output": "agent"},
        {"type": "function_call_output", "call_id": "c1",
         "output": [{"type": "input_text", "text": "before"}]},
        {"type": "reasoning", "id": "rs_2", "summary": [{"type": "summary_text", "text": "s"}],
         "content": [{"type": "reasoning_text", "text": "now write"}]},
        {"type": "function_call", "call_id": "c3", "name": "exec_command", "arguments": "{\"cmd\":\"w\"}"},
        {"type": "function_call_output", "call_id": "c3", "output": "ok"},
    ]}));
    let rows: Vec<Row> = messages(&ask).iter().map(Row::of).collect();
    assert_eq!(
        rows,
        vec![
            Row {
                role: Role::User,
                text: "edit it".to_string(),
                calls: vec![],
                call_id: None,
            },
            Row {
                role: Role::Assistant,
                text: "Looking.".to_string(),
                calls: vec![
                    ("exec_command".to_string(), json!({"cmd": "cat a"})),
                    ("multi_agent_v1.spawn_agent".to_string(), json!({})),
                ],
                call_id: None,
            },
            Row {
                role: Role::Tool,
                text: "before".to_string(),
                calls: vec![],
                call_id: Some("c1".to_string()),
            },
            Row {
                role: Role::Tool,
                text: "agent".to_string(),
                calls: vec![],
                call_id: Some("c2".to_string()),
            },
            Row {
                role: Role::Assistant,
                text: String::new(),
                calls: vec![("exec_command".to_string(), json!({"cmd": "w"}))],
                call_id: None,
            },
            Row {
                role: Role::Tool,
                text: "ok".to_string(),
                calls: vec![],
                call_id: Some("c3".to_string()),
            },
        ]
    );
}

/// Python: `test_reasoning_comes_back_from_our_encrypted_content_and_foreign_tokens_are_ignored`
/// (basalt @ 0db0a4faa `serve/tests/test_responses.py` 74-89): our own
/// `basalt.r1:` replay decodes, a foreign `encrypted_content` is ignored, and a
/// damaged one is refused with the Python's param and code.
///
/// [`ChatMessage`] carries no reasoning field (engine-interface request IR-3,
/// `docs/followups.md`), so the decoded text is not stored: what the test can
/// see is that the item is checked, that the two encodings are told apart by the
/// turn grouping they drive, and that the damaged one is refused.
#[test]
fn reasoning_comes_back_from_our_encrypted_content_and_foreign_tokens_are_ignored() {
    let ours = translates(json!({"input": [
        {"role": "user", "content": "q"},
        {"type": "reasoning", "encrypted_content": replay_of("hidden"), "summary": []},
        {"role": "assistant", "content": "a"},
    ]}));
    assert_eq!(
        roles_and_texts(&ours),
        vec![(Role::User, "q".to_string()), (Role::Assistant, "a".to_string())]
    );
    let foreign = translates(json!({"input": [
        {"role": "user", "content": "q"},
        {"type": "reasoning", "encrypted_content": "gAAAAAB-someone-elses", "summary": []},
        {"role": "assistant", "content": "a"},
    ]}));
    assert_eq!(
        roles_and_texts(&foreign),
        vec![(Role::User, "q".to_string()), (Role::Assistant, "a".to_string())]
    );
    // The two are told apart where it shows. An empty-content assistant turn
    // before the reasoning is one a non-empty text closes and an empty one does
    // not, so our replay splits the turn (the call lands in a second assistant
    // message) and a foreign token lets the call join the first.
    let split = translates(json!({"input": [
        {"role": "assistant", "content": ""},
        {"type": "reasoning", "encrypted_content": replay_of("hidden"), "summary": []},
        {"type": "function_call", "call_id": "c", "name": "f", "arguments": "{}"},
    ]}));
    assert_eq!(messages(&split).len(), 2, "our replay splits the turn");
    let joins = translates(json!({"input": [
        {"role": "assistant", "content": ""},
        {"type": "reasoning", "encrypted_content": "gAAAAAB-someone-elses", "summary": []},
        {"type": "function_call", "call_id": "c", "name": "f", "arguments": "{}"},
    ]}));
    assert_eq!(messages(&joins).len(), 1, "a foreign token is ignored");
    // A damaged replay is refused with the Python's param and code.
    let error = refuses(json!({"input": [{"type": "reasoning", "encrypted_content": "basalt.r1:!!"}]}));
    assert_eq!(error.message, "this reasoning item's encrypted_content is damaged");
    assert_eq!(error.param.as_deref(), Some("input[0].encrypted_content"));
    assert_eq!(error.code.as_deref(), Some("invalid_encrypted_content"));
    assert_eq!(error.status, 400);
    assert_eq!(error.kind, "invalid_request_error");
}

/// Python: `test_bad_arguments_from_a_cut_off_call_do_not_refuse_the_conversation`
/// (basalt @ 0db0a4faa `serve/tests/test_responses.py` 85-89 with `_arguments`
/// 121-133): a cut-off call's arguments are kept as text, not refused.
#[test]
fn bad_arguments_from_a_cut_off_call_do_not_refuse_the_conversation() {
    let ask = translates(json!({"input": [
        {"role": "user", "content": "q"},
        {"type": "function_call", "call_id": "c", "name": "f", "arguments": "{\"a"},
        {"type": "function_call_output", "call_id": "c", "output": "x"},
    ]}));
    let calls = &messages(&ask)[1].tool_calls;
    assert_eq!(calls.len(), 1);
    assert_eq!(call_of(&calls[0]), ("f".to_string(), json!({"arguments": "{\"a"})));
    assert_eq!(calls[0].id, "c");
}

/// Python: `test_unsupported_items_are_named` (basalt @ 0db0a4faa
/// `serve/tests/test_responses.py` 91-101): an item reference, an unknown item
/// type, an input file without its bytes and an unknown message role are each
/// refused with the Python's param, and a missing `input` is refused.
#[test]
fn unsupported_items_are_named() {
    let cases: Vec<(Value, &str)> = vec![
        (
            json!({"input": [{"type": "item_reference", "id": "msg_1"}]}),
            "input[0]",
        ),
        (json!({"input": [{"type": "web_search_call"}]}), "input[0].type"),
        (
            json!({"input": [{"role": "user", "content": [{"type": "input_file", "file_id": "f"}]}]}),
            "input[0].content[0].file_id",
        ),
        (json!({"input": [{"role": "robot", "content": "x"}]}), "input[0].role"),
    ];
    for (body, param) in cases {
        assert_eq!(param_of(body.clone()), Some(param.to_string()), "{body}");
    }
    let error = refuses(json!({"model": "basalt"}));
    assert_eq!(error.message, "input is required: a string or an array of input items");
    assert_eq!(error.param.as_deref(), Some("input"));
    assert_eq!(error.code.as_deref(), Some("missing_required_parameter"));
}

/// Python: `test_replayed_additional_tools_items_are_skipped` (basalt @ 0db0a4faa
/// `serve/tests/test_responses.py` 103-110): the tool declarations Codex replays
/// from a session's history are skipped, the request's tools being the live set.
#[test]
fn replayed_additional_tools_items_are_skipped() {
    let ask = translates(json!({"input": [
        {"type": "message", "role": "user", "content": "q"},
        {"type": "additional_tools", "id": "at_1", "role": "developer",
         "tools": [{"type": "namespace", "name": "functions", "description": "",
                    "tools": [{"type": "custom", "name": "exec", "description": "Run JavaScript."}]}]},
        {"type": "message", "role": "assistant", "content": "a"},
    ]}));
    assert_eq!(
        roles_and_texts(&ask),
        vec![(Role::User, "q".to_string()), (Role::Assistant, "a".to_string())]
    );
}

/// Python: `test_tools_namespaces_custom_and_hosted` (basalt @ 0db0a4faa
/// `serve/tests/test_responses.py` 112-125 with `request_tools` 277-343):
/// function, namespace and custom tools are flattened to `ns.name`, a custom
/// tool carries the `input` string schema and the grammar sentence in its
/// description, a hosted tool is skipped and listed, and a `"none"` choice offers
/// no tools while still mapping the names.
#[test]
fn tools_namespaces_custom_and_hosted() {
    let ask = translates(json!({"input": "q", "tools": [
        {"type": "function", "name": "exec_command", "description": "Runs a command.", "strict": false,
         "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}},
        {"type": "namespace", "name": "mcp_fs", "description": "Files.",
         "tools": [{"type": "function", "name": "read", "parameters": {"type": "object"}}]},
        {"type": "custom", "name": "apply_patch", "description": "Patch.",
         "format": {"type": "grammar", "syntax": "lark", "definition": "start: \"x\""}},
        {"type": "web_search"},
    ]}));
    let names: Vec<&str> = ask.gen.tools.iter().map(|tool| tool.name.as_str()).collect();
    assert_eq!(names, ["exec_command", "mcp_fs.read", "apply_patch"]);
    assert_eq!(ask.gen.tools[1].description.as_deref(), Some("Files."));
    assert!(ask.gen.tools[2]
        .description
        .as_deref()
        .is_some_and(|d| d.contains("start: \"x\"")));
    // A custom tool's parameters are the raw-input string schema.
    assert_eq!(
        serde_json::from_str::<Value>(&ask.gen.tools[2].parameters_json).unwrap(),
        json!({"type": "object", "properties": {"input": {"type": "string", "description": "the raw input"}},
               "required": ["input"]})
    );
    let mapped: Vec<(&str, &ToolName)> = ask.names.iter().map(|(flat, name)| (flat.as_str(), name)).collect();
    assert_eq!(mapped[1].1.namespace.as_deref(), Some("mcp_fs"));
    assert_eq!(mapped[1].1.name, "read");
    assert_eq!(mapped[1].1.kind, ToolKind::Function);
    assert_eq!(mapped[2].1.namespace, None);
    assert_eq!(mapped[2].1.kind, ToolKind::Custom);
    assert_eq!(ask.hosted_skipped, ["web_search".to_string()]);
    // A "none" choice offers no tools, but the names are still mapped.
    let none = translates(json!({"input": "q", "tools": [
        {"type": "function", "name": "exec_command", "description": "Runs a command."}], "tool_choice": "none"}));
    assert!(none.gen.tools.is_empty(), "a none choice offers no tools");
    assert_eq!(none.names.len(), 1);
    assert_eq!(none.gen.tool_choice, ToolChoice::None);
}

/// Python: `test_a_function_schema_that_is_not_an_object_is_refused` (basalt @
/// 0db0a4faa `serve/tests/test_responses.py` 127-134 with `request_tools`
/// 297-300): a `parameters` that is not an object is refused, and a missing or
/// null one takes the default object schema.
#[test]
fn a_function_schema_that_is_not_an_object_is_refused() {
    for bad in [json!("x"), json!(["a"]), json!(5), json!(true)] {
        let error = refuses(json!({"input": "q", "tools": [{"type": "function", "name": "f", "parameters": bad}]}));
        assert_eq!(error.param.as_deref(), Some("tools[0].parameters"), "{bad}");
        assert_eq!(
            error.message,
            "tool \"f\": \"parameters\" must be an object (its JSON schema)"
        );
    }
    let ask = translates(json!({"input": "q", "tools": [
        {"type": "function", "name": "f"},
        {"type": "function", "name": "g", "parameters": null},
    ]}));
    let schemas: Vec<Value> = ask
        .gen
        .tools
        .iter()
        .map(|tool| serde_json::from_str::<Value>(&tool.parameters_json).unwrap())
        .collect();
    assert_eq!(
        schemas,
        vec![
            json!({"type": "object", "properties": {}}),
            json!({"type": "object", "properties": {}})
        ]
    );
}

/// Python: `test_effort_and_text_format` (basalt @ 0db0a4faa
/// `serve/tests/test_responses.py` 136-147 with `template_kwargs` 404-408 and
/// `text_format` 346-371): the effort reaches the engine's reasoning spec, and
/// `text.format` reaches the chat path's response format (here seen through the
/// grammar it asks for).
#[test]
fn effort_and_text_format() {
    let effort = |value: Value| {
        translates(json!({"input": "q", "reasoning": {"effort": value}}))
            .gen
            .reasoning
            .effort
    };
    assert_eq!(effort(json!("minimal")).as_deref(), Some("minimal"));
    assert_eq!(effort(json!("none")), None);
    assert_eq!(effort(json!("high")).as_deref(), Some("high"));
    assert_eq!(effort(json!("max")).as_deref(), Some("max"));
    assert_eq!(effort(json!(40)).as_deref(), Some("40"));
    // No effort names a level: the server's default (none here) stands.
    assert_eq!(
        translates(json!({"input": "q", "reasoning": {"summary": "auto"}}))
            .gen
            .reasoning
            .effort,
        None
    );
    let error = refuses(json!({"input": "q", "reasoning": {"effort": "huge"}}));
    assert_eq!(
        error.message,
        "unknown reasoning effort 'huge': use none, low, medium, high or max"
    );
    assert_eq!(error.param.as_deref(), Some("reasoning.effort"));
    // text.format json_schema reaches the grammar as the chat path's schema.
    let schema = json!({"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]});
    let format = json!({"type": "json_schema", "name": "num", "strict": true, "schema": schema});
    let ask = translates(json!({"input": "a number", "text": {"format": format}}));
    let grammar: Value = serde_json::from_str(ask.gen.grammar.as_deref().expect("a json_schema asks for a grammar"))
        .expect("the grammar is JSON");
    assert_eq!(grammar["kind"], json!("json_schema"));
    assert_eq!(grammar["schema"]["type"], json!("object"));
    // text.format text asks for no grammar.
    assert_eq!(
        translates(json!({"input": "q", "text": {"format": {"type": "text"}}}))
            .gen
            .grammar,
        None
    );
}

/// Python: `test_malformed_field_types_raise_responses_error` (basalt @ 0db0a4faa
/// `serve/tests/test_responses.py` 149-186): every malformed field type is
/// refused with the Python's param, through `input_messages` and `request_tools`.
#[test]
fn malformed_field_types_raise_responses_error() {
    let bad_inputs: Vec<(Value, &str)> = vec![
        (
            json!({"input": [{"role": "user", "content": [{"type": "input_text", "text": 123}]}]}),
            "input[0].content[0].text",
        ),
        (
            json!({"input": [{"role": "assistant", "content": [{"type": "refusal", "refusal": ["no"]}]}]}),
            "input[0].content[0].refusal",
        ),
        (
            json!({"input": [{"role": "user", "content": [{"type": "input_image", "image_url": 123}]}]}),
            "input[0].content[0]",
        ),
        (
            json!({"input": [{"type": "reasoning", "content": 5}]}),
            "input[0].content",
        ),
        (
            json!({"input": [{"type": "reasoning", "content": [{"type": "reasoning_text", "text": 42}]}]}),
            "input[0].content[0].text",
        ),
        (
            json!({"input": [{"type": "function_call", "name": "f", "call_id": ["bad"]}]}),
            "input[0].call_id",
        ),
        (
            json!({"input": [{"type": "function_call", "name": "f", "namespace": 7}]}),
            "input[0].namespace",
        ),
        (
            json!({"input": [{"type": "function_call_output", "call_id": {"x": 1}, "output": "ok"}]}),
            "input[0].call_id",
        ),
    ];
    for (body, param) in bad_inputs {
        assert_eq!(param_of(body.clone()), Some(param.to_string()), "{body}");
    }
    let bad_tools: Vec<(Value, &str)> = vec![
        (
            json!({"input": "q", "tools": [{"type": "function", "name": "f", "description": 123}]}),
            "tools[0].description",
        ),
        (
            json!({"input": "q", "tools": [{"type": "custom", "name": "c", "description": ["x"]}]}),
            "tools[0].description",
        ),
        (
            json!({"input": "q", "tools": [{"type": "custom", "name": "c",
                                            "format": {"type": "grammar", "definition": 5}}]}),
            "tools[0].format",
        ),
        (
            json!({"input": "q", "tools": [{"type": "namespace", "name": 7, "tools": []}]}),
            "tools[0].name",
        ),
        (
            json!({"input": "q", "tools": [{"type": "namespace", "name": "", "tools": []}]}),
            "tools[0].name",
        ),
        (
            json!({"input": "q", "tools": [{"type": "namespace", "name": "ns", "description": 9, "tools": []}]}),
            "tools[0].description",
        ),
        (
            json!({"input": "q", "tools": [{"type": "namespace", "name": "ns", "tools": "bad"}]}),
            "tools[0].tools",
        ),
    ];
    for (body, param) in bad_tools {
        assert_eq!(param_of(body.clone()), Some(param.to_string()), "{body}");
    }
}

// ---- the request half of test_errors_use_the_responses_format, and the 404 ------------------------------------------

/// Python: `test_errors_use_the_responses_format` (basalt @ 0db0a4faa
/// `serve/tests/test_responses.py` 293-315), the request half: every refusal the
/// route answers with carries exactly the four keys `message`, `type`, `param`
/// and `code`, and names the param the Python gives. The HTTP plumbing around it
/// (the status line, the socket) is LD5's.
#[test]
fn errors_carry_the_responses_error_shape() {
    let cases: Vec<(Value, &str)> = vec![
        (json!({"model": "basalt"}), "input"),
        (
            json!({"model": "basalt", "input": "x", "previous_response_id": "r"}),
            "previous_response_id",
        ),
        (
            json!({"model": "basalt", "input": "x", "reasoning": {"effort": "huge"}}),
            "reasoning.effort",
        ),
        (
            json!({"model": "basalt", "input": [{"role": "user", "content": [{"type": "input_text", "text": 5}]}]}),
            "input[0].content[0].text",
        ),
        (
            json!({"model": "basalt", "input": [{"type": "function_call", "name": "f", "call_id": ["x"]}]}),
            "input[0].call_id",
        ),
        (
            json!({"model": "basalt", "input": "x", "tools": [{"type": "namespace", "name": "ns", "tools": 3}]}),
            "tools[0].tools",
        ),
    ];
    for (body, param) in cases {
        let error = refuses(body.clone());
        assert_eq!(error.param.as_deref(), Some(param), "{body}");
        assert_eq!(error.status, 400);
        assert_eq!(error.kind, "invalid_request_error");
        // The body is exactly the four keys, in the Python's order.
        let parsed: Value = serde_json::from_str(&error.body()).expect("the body is JSON");
        let keys = parsed["error"].as_object().expect("an error object").len();
        assert_eq!(
            keys,
            4,
            "the error carries message, type, param and code: {}",
            error.body()
        );
        assert_eq!(parsed["error"]["type"], json!("invalid_request_error"));
        assert_eq!(parsed["error"]["param"], json!(param));
    }
    // A refusal with no param and no code writes null for both.
    let bare = error_body("a message", "invalid_request_error", None, None);
    assert_eq!(
        bare,
        "{\"error\": {\"message\": \"a message\", \"type\": \"invalid_request_error\", \"param\": null, \"code\": null}}"
    );
}

/// Python: `test_errors_use_the_responses_format`'s 404 (basalt @ 0db0a4faa
/// `serve/tests/test_responses.py` 308-310 with `serve/handler.py` 669-672): the
/// stateless contract's 404 names `not_found`.
#[test]
fn the_stored_response_route_is_a_404_naming_not_found() {
    let body = stored_response_not_found();
    let parsed: Value = serde_json::from_str(&body).expect("the body is JSON");
    assert_eq!(parsed["error"]["code"], json!("not_found"));
    assert_eq!(parsed["error"]["type"], json!("invalid_request_error"));
    assert_eq!(
        parsed["error"]["message"],
        json!("this server keeps no responses (stateless); send the whole conversation to POST /v1/responses")
    );
    assert!(parsed["error"]["param"].is_null());
}

// ---- the cap, the encrypted ask and the check_request refusals ------------------------------------------

/// `max_output_tokens` (or 0) is the cap, and `check_request` refuses one that is
/// not a positive whole number (basalt @ 0db0a4faa `serve/api/responses.py`
/// 391-393, `serve/handler.py` 1299).
#[test]
fn max_output_tokens_is_the_cap() {
    assert_eq!(translates(json!({"input": "q"})).gen.max_new, 0);
    assert_eq!(
        translates(json!({"input": "q", "max_output_tokens": 512})).gen.max_new,
        512
    );
    for bad in [json!(0), json!(-1), json!(1.5), json!(true), json!("5")] {
        let error = refuses(json!({"input": "q", "max_output_tokens": bad}));
        assert_eq!(
            error.message, "max_output_tokens must be a positive whole number",
            "{bad}"
        );
        assert_eq!(error.param.as_deref(), Some("max_output_tokens"));
    }
}

/// The `include` entry `reasoning.encrypted_content` is the encrypted ask
/// (basalt @ 0db0a4faa `serve/handler.py` 1305-1306).
#[test]
fn the_encrypted_ask_comes_from_include() {
    assert!(!translates(json!({"input": "q"})).encrypted);
    assert!(translates(json!({"input": "q", "include": ["reasoning.encrypted_content"]})).encrypted);
    assert!(!translates(json!({"input": "q", "include": ["message.output_text.logprobs"]})).encrypted);
    // A non-list `include` is empty.
    assert!(!translates(json!({"input": "q", "include": "reasoning.encrypted_content"})).encrypted);
}

/// `check_request` refuses what a stateless server cannot do, each with the
/// Python's param and code (basalt @ 0db0a4faa `serve/api/responses.py`
/// 380-397). A `store: true` is not refused.
#[test]
fn check_request_refuses_what_a_stateless_server_cannot_do() {
    let cases: Vec<(Value, &str, Option<&str>)> = vec![
        (
            json!({"input": "q", "previous_response_id": "resp_1"}),
            "previous_response_id",
            Some("unsupported_parameter"),
        ),
        (
            json!({"input": "q", "conversation": "conv_1"}),
            "conversation",
            Some("unsupported_parameter"),
        ),
        (
            json!({"input": "q", "background": true}),
            "background",
            Some("unsupported_parameter"),
        ),
        (
            json!({"input": "q", "prompt": {"id": "p"}}),
            "prompt",
            Some("unsupported_parameter"),
        ),
    ];
    for (body, param, code) in cases {
        let error = refuses(body.clone());
        assert_eq!(error.param.as_deref(), Some(param), "{body}");
        assert_eq!(error.code.as_deref(), code, "{body}");
    }
    // A false or empty switch is not a refusal.
    translates(json!({"input": "q", "background": false, "store": true}));
    // check_request runs before anything else: a bad previous_response_id beats a
    // bad input.
    let error = refuses(json!({"previous_response_id": "r"}));
    assert_eq!(error.param.as_deref(), Some("previous_response_id"));
}

// ---- the content parts the frozen ContentPart cannot carry -------------------------------------------------------

/// Bytes this translation never reads, as a data: URL.
const PNG_DATA: &str = "data:image/png;base64,AAAA";
const MP4_DATA: &str = "data:video/mp4;base64,AAAA";

// A document and a video part are refused here, where the Python carries them:
// `expand_documents` (basalt @ 0db0a4faa `serve/api/documents.py` 52-70, called
// from `serve/frontend.py` 224-225) turns an `input_file` into its document text
// and page images, and `_parts_of` keeps a video part as a video item
// (`serve/frontend.py` 231-233). ContentPart carries text and images only and
// this stateless translation reads no file, so both are refused instead of
// dropped - a deliberate divergence, not a port: the Python either expands the
// part or refuses it for a media type it does not read, and neither answer is
// one this server can give.
//
// An `input_file` with neither `file_data` nor `file_url` is still the Python's
// own refusal (`unsupported_items_are_named` above): that one is a port.

/// An `input_file` carrying its bytes is refused in a message, naming the part.
#[test]
fn an_input_file_is_refused_in_a_message() {
    let error = refuses(json!({"input": [
        {"role": "user", "content": [{"type": "input_file", "file_data": PNG_DATA, "filename": "a.png"}]},
    ]}));
    assert_eq!(error.message, "input_file content parts are not supported yet");
    assert_eq!(error.param.as_deref(), Some("input[0].content[0]"));
    assert_eq!(error.code.as_deref(), Some("unsupported_parameter"));
    assert_eq!(error.kind, "invalid_request_error");
    assert_eq!(u64::from(error.status), 400);
}

/// The same refusal for an `input_file` a tool result carries as a bare object:
/// `_tool_output` wraps it in a one-element list, so the part is named under the
/// output.
#[test]
fn an_input_file_is_refused_in_a_function_call_output() {
    let error = refuses(json!({"input": [
        {"type": "function_call", "name": "f", "call_id": "c"},
        {"type": "function_call_output", "call_id": "c",
         "output": {"type": "input_file", "file_data": PNG_DATA, "filename": "a.png"}},
    ]}));
    assert_eq!(error.message, "input_file content parts are not supported yet");
    assert_eq!(error.param.as_deref(), Some("input[1].output[0]"));
    assert_eq!(error.code.as_deref(), Some("unsupported_parameter"));
}

/// A video part is refused in a message, naming the part.
#[test]
fn a_video_part_is_refused_in_a_message() {
    let error = refuses(json!({"input": [
        {"role": "user", "content": [{"type": "input_video", "video_url": MP4_DATA}]},
    ]}));
    assert_eq!(error.message, "video content parts are not supported yet");
    assert_eq!(error.param.as_deref(), Some("input[0].content[0]"));
    assert_eq!(error.code.as_deref(), Some("unsupported_parameter"));
    assert_eq!(error.kind, "invalid_request_error");
    assert_eq!(u64::from(error.status), 400);
}

/// The same refusal for a video inside a tool result's content list.
#[test]
fn a_video_part_is_refused_in_a_tool_output_list() {
    let error = refuses(json!({"input": [
        {"type": "function_call", "name": "f", "call_id": "c"},
        {"type": "function_call_output", "call_id": "c",
         "output": [{"type": "input_video", "video_url": MP4_DATA}]},
    ]}));
    assert_eq!(error.message, "video content parts are not supported yet");
    assert_eq!(error.param.as_deref(), Some("input[1].output[0]"));
}

/// Refusing the video also removes the system-merge side effect: a developer
/// message holding only a video used to translate to a system message with no
/// text at all, once the dropped part emptied it. It is refused now, so no
/// message is merged from it.
#[test]
fn a_video_part_is_refused_in_a_developer_message() {
    let error = refuses(json!({"input": [
        {"role": "developer", "content": [{"type": "input_video", "video_url": MP4_DATA}]},
        {"role": "user", "content": "u"},
    ]}));
    assert_eq!(error.message, "video content parts are not supported yet");
    assert_eq!(error.param.as_deref(), Some("input[0].content[0]"));
}

/// The wrap of `_tool_output` is the Python's own set - the image kinds and
/// `input_file` (basalt @ 0db0a4faa `serve/api/responses.py` 149-157) - and no
/// wider: a bare video object is not media, so it is the result written as
/// `json.dumps` writes it and the translation keeps that text. Widening the wrap
/// to every object would turn a video result into a refusal.
#[test]
fn a_video_object_tool_output_is_text_not_refused() {
    let ask = translates(json!({"input": [
        {"type": "function_call", "name": "f", "call_id": "c"},
        {"type": "function_call_output", "call_id": "c",
         "output": {"type": "input_video", "video_url": MP4_DATA}},
    ]}));
    let conversation = messages(&ask);
    assert_eq!(conversation.len(), 2);
    assert_eq!(
        text_of(&conversation[1]),
        "{\"type\": \"input_video\", \"video_url\": \"data:video/mp4;base64,AAAA\"}"
    );
}

// ---- the corpus of tools/ld3_fixtures.py -----------------------------------------------------------------------

/// One canonical content piece: the text a message carries, or an image's URL.
/// The Python's `_parts_of` joins the text of a message without images into one
/// string and keeps a message with images as a list, so both sides are merged
/// and emptied before they are compared.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Canon {
    Text(String),
    Image(String),
}

/// Merge consecutive text and drop empty text, so a joined string and the parts
/// that joined into it compare equal.
fn normalize(parts: Vec<Canon>) -> Vec<Canon> {
    let mut out: Vec<Canon> = Vec::new();
    for part in parts {
        match part {
            Canon::Text(text) if text.is_empty() => {}
            Canon::Text(text) => match out.last_mut() {
                Some(Canon::Text(previous)) => previous.push_str(&text),
                Some(Canon::Image(_)) | None => out.push(Canon::Text(text)),
            },
            Canon::Image(url) => out.push(Canon::Image(url)),
        }
    }
    out
}

/// The fixture's content (a string, or `_parts_of`' list) as canonical pieces.
fn canon_from_fixture(content: &Value) -> Vec<Canon> {
    match content {
        Value::String(text) => vec![Canon::Text(text.clone())],
        Value::Array(items) => items
            .iter()
            .filter_map(|item| match item.get("type").and_then(Value::as_str) {
                Some("text") => Some(Canon::Text(
                    item.get("text").and_then(Value::as_str).unwrap_or("").to_string(),
                )),
                Some("image") => Some(Canon::Image(
                    item.get("source").and_then(Value::as_str).unwrap_or("").to_string(),
                )),
                None | Some(_) => None,
            })
            .collect(),
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::Object(_) => Vec::new(),
    }
}

/// The engine's content parts as canonical pieces.
fn canon_from_parts(parts: &[ContentPart]) -> Vec<Canon> {
    parts
        .iter()
        .map(|part| match part {
            ContentPart::Text(text) => Canon::Text(text.clone()),
            ContentPart::Image { url } => Canon::Image(url.clone()),
        })
        .collect()
}

/// JSON equality that ignores the key order of an object: the fixture's values
/// are Python dicts and the engine's are parsed, and neither order is the point.
fn json_eq(left: &Value, right: &Value) -> bool {
    match (left, right) {
        (Value::Object(left), Value::Object(right)) => {
            left.len() == right.len()
                && left
                    .iter()
                    .all(|(key, value)| right.get(key).is_some_and(|other| json_eq(value, other)))
        }
        (Value::Array(left), Value::Array(right)) => {
            left.len() == right.len() && left.iter().zip(right).all(|(a, b)| json_eq(a, b))
        }
        _ => left == right,
    }
}

/// The role word as the engine's [`Role`].
fn role_of(word: &str) -> Role {
    match word {
        "system" => Role::System,
        "user" => Role::User,
        "assistant" => Role::Assistant,
        "tool" => Role::Tool,
        other => panic!("the fixture names an unknown role {other:?}"),
    }
}

/// One corpus case's conversation against the Python's `input_messages`.
fn check_messages(name: &str, expected: &Value, ask: &ResponsesAsk) {
    let expected = expected
        .as_array()
        .unwrap_or_else(|| panic!("{name}: the fixture's messages must be a list"));
    let got = messages(ask);
    assert_eq!(got.len(), expected.len(), "{name}: the message count");
    for (index, (got, expected)) in got.iter().zip(expected).enumerate() {
        let at = format!("{name}[{index}]");
        assert_eq!(
            got.role,
            role_of(expected["role"].as_str().unwrap_or("?")),
            "{at}: the role"
        );
        assert_eq!(
            normalize(canon_from_parts(&got.content)),
            normalize(canon_from_fixture(&expected["content"])),
            "{at}: the content"
        );
        assert_eq!(
            got.tool_call_id,
            expected.get("_call_id").and_then(Value::as_str).map(String::from),
            "{at}: the tool_call_id"
        );
        let calls = expected["tool_calls"].as_array();
        assert_eq!(
            got.tool_calls.len(),
            calls.map_or(0, Vec::len),
            "{at}: the tool call count"
        );
        for (position, (got, expected)) in got.tool_calls.iter().zip(calls.into_iter().flatten()).enumerate() {
            let call_at = format!("{at}.tool_calls[{position}]");
            assert_eq!(
                got.name,
                expected["function"]["name"].as_str().unwrap_or("?"),
                "{call_at}: the name"
            );
            let arguments = serde_json::from_str::<Value>(&got.arguments).unwrap_or_else(|e| panic!("{call_at}: {e}"));
            assert!(
                json_eq(&arguments, &expected["function"]["arguments"]),
                "{call_at}: the arguments {arguments} vs {}",
                expected["function"]["arguments"]
            );
            assert_eq!(
                got.id,
                expected.get("_call_id").and_then(Value::as_str).unwrap_or(""),
                "{call_at}: the id"
            );
        }
    }
}

/// One corpus case's tools, name map and hosted list against the Python's
/// `request_tools`.
fn check_tools(name: &str, case: &Value, ask: &ResponsesAsk) {
    let expected = case["tools"].as_array();
    let got = &ask.gen.tools;
    assert_eq!(got.len(), expected.map_or(0, Vec::len), "{name}: the tool count");
    for (index, (got, expected)) in got.iter().zip(expected.into_iter().flatten()).enumerate() {
        let at = format!("{name}.tools[{index}]");
        assert_eq!(got.name, expected["name"].as_str().unwrap_or("?"), "{at}: the name");
        assert_eq!(
            got.description.as_deref().unwrap_or(""),
            expected["description"].as_str().unwrap_or(""),
            "{at}: the description"
        );
        let parameters = serde_json::from_str::<Value>(&got.parameters_json).unwrap_or_else(|e| panic!("{at}: {e}"));
        assert!(
            json_eq(&parameters, &expected["parameters"]),
            "{at}: the parameters {parameters} vs {}",
            expected["parameters"]
        );
    }
    let expected_names = case["names"]
        .as_object()
        .unwrap_or_else(|| panic!("{name}: the names must be an object"));
    assert_eq!(ask.names.len(), expected_names.len(), "{name}: the name map count");
    for ((got_flat, got), (expected_flat, expected)) in ask.names.iter().zip(expected_names) {
        assert_eq!(got_flat, expected_flat, "{name}: the name map key");
        let kind = match expected[2].as_str() {
            Some("function") => ToolKind::Function,
            Some("custom") => ToolKind::Custom,
            other => panic!("{name}: the fixture names an unknown tool kind {other:?}"),
        };
        assert_eq!(
            *got,
            ToolName {
                namespace: expected[0].as_str().map(String::from),
                name: expected[1].as_str().unwrap_or("?").to_string(),
                kind,
            },
            "{name}: the name map entry"
        );
    }
    let expected_skipped: Vec<&str> = case["skipped"]
        .as_array()
        .unwrap_or_else(|| panic!("{name}: the skipped list must be a list"))
        .iter()
        .filter_map(Value::as_str)
        .collect();
    let got_skipped: Vec<&str> = ask.hosted_skipped.iter().map(String::as_str).collect();
    assert_eq!(got_skipped, expected_skipped, "{name}: the hosted list");
}

/// One corpus case's `template_kwargs` against the effort the translation sent.
///
/// Python: `template_kwargs` (basalt @ 0db0a4faa `serve/api/responses.py`
/// 404-408) is `effort_kwargs` (`serve/frontend.py` 115-128), which answers `{}`
/// for no effort, `{"enable_thinking": false}` for one that turns thinking off,
/// and `{"reasoning_effort": level}` for a level - a word, or a number 1 to 100
/// the dialect takes as its own. The engine carries that level in
/// [`ReasoningSpec`](flowtilla_engine::generate::ReasoningSpec)'s `effort`, so a
/// recorded `reasoning_effort` is the level and the other two answers are no
/// level.
///
/// The corpus runs at the server's own defaults (`ChatDefaults::default()`: no
/// effort), where "no effort named" and "an effort that turns thinking off" both
/// answer `None`. The difference between them - an effort that turns thinking off
/// does not take the server's default, an absent one does - is not observable at
/// these defaults and is pinned by `effort_and_text_format` instead.
fn check_kwargs(name: &str, case: &Value, ask: &ResponsesAsk) {
    let kwargs = case["kwargs"]
        .as_object()
        .unwrap_or_else(|| panic!("{name}: the fixture's kwargs must be an object"));
    let expected = match kwargs.get("reasoning_effort") {
        Some(Value::String(level)) => Some(level.clone()),
        Some(other) => Some(other.to_string()),
        None => None,
    };
    assert_eq!(
        ask.gen.reasoning.effort, expected,
        "{name}: the effort ({})",
        case["kwargs"]
    );
}

/// One corpus case's `requested_logprobs` against the logprobs the translation
/// sent (basalt @ 0db0a4faa `serve/api/responses.py` 399-408: `top_logprobs` when
/// `include` names `message.output_text.logprobs`, else none).
fn check_logprobs(name: &str, case: &Value, ask: &ResponsesAsk) {
    let expected = case["logprobs"].as_u64().map(|wanted| {
        u8::try_from(wanted).unwrap_or_else(|_| panic!("{name}: the fixture's top_logprobs {wanted} does not fit a u8"))
    });
    assert_eq!(ask.gen.logprobs, expected, "{name}: the logprobs");
}

/// One corpus case's `text_format` against the grammar the translation sent.
///
/// `GenRequest` has no response-format field: the format reaches the engine
/// through `grammar_of`, which folds it together with the request's own grammar,
/// the tools and the tool choice into the one compact grammar (`grammar_spec`).
/// So the comparison is exact only where the format is the whole answer - a
/// request that carries no tools - and there it reads the grammar's own `kind`
/// and `schema` rather than rebuilding them, which keeps `grammar_of` the single
/// source. A request that carries tools is skipped: its grammar is the tools
/// grammar the format is merged into or replaced by, and re-deriving that here
/// would duplicate it. The recorded format's refusals are compared through
/// `first_error`, which is the route's own wrapping of them.
fn check_text_format(name: &str, case: &Value, ask: &ResponsesAsk) {
    if case["request"].get("tools").is_some() {
        return;
    }
    let format = &case["text_format"];
    let grammar = match format.get("type").and_then(Value::as_str) {
        // No format, or a `text` one: the translation sends no grammar.
        None => {
            assert_eq!(ask.gen.grammar, None, "{name}: a text format asks for no grammar");
            return;
        }
        Some("json_object" | "json_schema") => ask
            .gen
            .grammar
            .as_deref()
            .unwrap_or_else(|| panic!("{name}: a {} format asks for a grammar", format["type"])),
        Some(other) => panic!("{name}: the fixture records an unknown text.format.type {other:?}"),
    };
    let parsed: Value = serde_json::from_str(grammar).unwrap_or_else(|e| panic!("{name}: the grammar is JSON: {e}"));
    assert_eq!(parsed["kind"], format["type"], "{name}: the grammar's kind");
    if format["type"] == json!("json_schema") {
        assert!(
            json_eq(&parsed["schema"], &format["json_schema"]["schema"]),
            "{name}: the grammar's schema {} vs {}",
            parsed["schema"],
            format["json_schema"]["schema"]
        );
    }
}

/// The whole corpus: every request translates, or is refused with exactly the
/// first error the route's check order raises, and a translation matches the
/// Python's messages, tools, name map and hosted list piece for piece.
#[test]
fn the_corpus_translates_as_python_does() {
    let corpus: Value =
        serde_json::from_str(include_str!("data/responses/request/translate.json")).expect("the fixture is JSON");
    let cases = corpus["cases"].as_array().expect("the fixture lists cases");
    assert!(
        cases.len() >= 50,
        "the corpus must cover at least 50 requests, has {}",
        cases.len()
    );
    for case in cases {
        let name = case["name"].as_str().unwrap_or("?");
        let request = case["request"].clone();
        let result = responses_request(&obj(request), None, &ChatDefaults::default(), false);
        let expected = &case["first_error"];
        if expected.is_null() {
            let ask = match result {
                Ok(ask) => ask,
                Err(error) => panic!(
                    "{name}: must translate, refused with {:?} (param {:?})",
                    error.message, error.param
                ),
            };
            check_messages(name, &case["messages"], &ask);
            check_tools(name, case, &ask);
            check_kwargs(name, case, &ask);
            check_text_format(name, case, &ask);
            check_logprobs(name, case, &ask);
        } else {
            match result {
                Ok(ask) => panic!("{name}: must be refused, it translated to {:?}", ask.gen),
                Err(error) => {
                    assert_eq!(
                        error.message,
                        expected["message"].as_str().unwrap_or("?"),
                        "{name}: the message"
                    );
                    assert_eq!(
                        error.param,
                        expected["param"].as_str().map(String::from),
                        "{name}: the param"
                    );
                    assert_eq!(
                        error.code,
                        expected["code"].as_str().map(String::from),
                        "{name}: the code"
                    );
                    assert_eq!(
                        u64::from(error.status),
                        expected["status"].as_u64().unwrap_or(0),
                        "{name}: the status"
                    );
                }
            }
        }
    }
}
