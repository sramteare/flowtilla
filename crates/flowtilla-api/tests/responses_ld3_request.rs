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
use flowtilla_engine::generate::{expand_documents, ChatMessage, ContentPart, Prompt, Role, ToolCall, ToolChoice};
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
    // A document part is the text it expands to (TR2): the render's
    // `expand_documents` frames it before the template reads the content.
    expand_documents(&message.content)
        .iter()
        .map(|part| match part {
            ContentPart::Text(text) => text.as_str(),
            ContentPart::Image { .. } | ContentPart::Video { .. } | ContentPart::Document { .. } => "",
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

/// The `reasoning_content` of a translation's messages, in order (TR1: what a
/// reasoning item leaves on the assistant turn it belongs to).
fn reasonings(ask: &ResponsesAsk) -> Vec<Option<String>> {
    messages(ask)
        .iter()
        .map(|message| message.reasoning_content.clone())
        .collect()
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
    // TR1: each reasoning item's text rides the assistant turn it belongs to -
    // `rs_1` on the "Looking." answer, `rs_2` on the empty-content turn the
    // second call opens (`turn()` joins the pending, responses.py 175-183).
    assert_eq!(
        reasonings(&ask),
        vec![
            None,
            Some("look first".to_string()),
            None,
            None,
            Some("now write".to_string()),
            None,
        ]
    );
}

/// Python: `test_reasoning_comes_back_from_our_encrypted_content_and_foreign_tokens_are_ignored`
/// (basalt @ 0db0a4faa `serve/tests/test_responses.py` 74-89): our own
/// `basalt.r1:` replay decodes and its text comes back as the assistant turn's
/// `reasoning_content` (TR1), a foreign `encrypted_content` is ignored, and a
/// damaged one is refused with the Python's param and code.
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
    // The decoded text rides the assistant turn it belongs to.
    assert_eq!(
        reasonings(&ours),
        vec![None, Some("hidden".to_string())],
        "our replay's text comes back on the turn"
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
    assert_eq!(
        reasonings(&foreign),
        vec![None, None],
        "a foreign token carries nothing"
    );
    // The two are told apart where it shows. An empty-content assistant turn
    // before the reasoning is one a non-empty text closes and an empty one does
    // not, so our replay splits the turn (the call lands in a second assistant
    // message, and the reasoning rides it) and a foreign token lets the call
    // join the first.
    let split = translates(json!({"input": [
        {"role": "assistant", "content": ""},
        {"type": "reasoning", "encrypted_content": replay_of("hidden"), "summary": []},
        {"type": "function_call", "call_id": "c", "name": "f", "arguments": "{}"},
    ]}));
    assert_eq!(messages(&split).len(), 2, "our replay splits the turn");
    assert_eq!(
        reasonings(&split),
        vec![None, Some("hidden".to_string())],
        "the split turn's reasoning rides the turn the call opens"
    );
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

/// TR1: the pending reasoning joins onto the assistant turn it belongs to, and
/// only that turn carries it - a non-assistant message clears it
/// (responses.py 197-198), and an empty reasoning item's text is nothing to
/// ride (`if text:`, responses.py 194).
#[test]
fn pending_reasoning_rides_an_assistant_turn_and_a_user_message_clears_it() {
    let joined = translates(json!({"input": [
        {"role": "user", "content": "q"},
        {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "one"}]},
        {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "two"}]},
        {"role": "assistant", "content": "a"},
    ]}));
    assert_eq!(reasonings(&joined), vec![None, Some("onetwo".to_string())]);
    let cleared = translates(json!({"input": [
        {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "one"}]},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a"},
    ]}));
    assert_eq!(reasonings(&cleared), vec![None, None]);
    let empty = translates(json!({"input": [
        {"type": "reasoning", "content": [{"type": "reasoning_text", "text": ""}]},
        {"role": "assistant", "content": "a"},
    ]}));
    assert_eq!(reasonings(&empty), vec![None]);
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

// ---- the document parts (TR2) ------------------------------------------------------------------------------------

/// Bytes this translation reads as a text document, and bytes it does not, as
/// data: URLs. `TXT_DATA` is the corpus's own document: `hello document`.
const TXT_DATA: &str = "data:text/plain;base64,aGVsbG8gZG9jdW1lbnQ=";
/// Bytes this translation never reads, as a data: URL.
const PNG_DATA: &str = "data:image/png;base64,AAAA";
const MP4_DATA: &str = "data:video/mp4;base64,AAAA";

// TR2 ported the text half of `expand_documents` (basalt @ 0db0a4faa
// `serve/api/documents.py` 52-70, called from `serve/frontend.py` 224-225): an
// `input_file` whose `file_data` carries a text document goes down as a
// `ContentPart::Document`, which the render frames into the `<document>` text.
// What the Python reads another way - a PDF, an Office file - and what this port
// cannot read at all - a part named by URL, bytes that are not a text document -
// are refused instead of dropped: a part silently gone would answer a question
// that was asked of the document. A video part is carried: `_parts_of` keeps it
// as a video item (`serve/frontend.py` 216-241) and IR-13's `ContentPart::Video`
// carries it, so a video is compared, not refused.
//
// An `input_file` with neither `file_data` nor `file_url` is still the Python's
// own refusal (`unsupported_items_are_named` above): that one is a port.

/// A text document in a message is carried as a `ContentPart::Document`: its
/// name and its cleaned text, ready for the render to frame (the corpus case
/// `content-input-file-with-data` and the golden prompt beside it).
#[test]
fn a_text_document_is_carried_in_a_message() {
    let ask = translates(json!({"input": [
        {"role": "user", "content": [{"type": "input_file", "file_data": TXT_DATA, "filename": "a.txt"}]},
    ]}));
    assert_eq!(
        document_of(&messages(&ask)[0]),
        Some(("a.txt".to_string(), "hello document".to_string()))
    );
}

/// The same carrying for an `input_file` a tool result carries as a bare object:
/// `_tool_output` wraps it in a one-element list, so the part is the tool turn's
/// content (the corpus case `content-input-file-with-data-in-tool-output`).
#[test]
fn a_text_document_is_carried_in_a_function_call_output() {
    let ask = translates(json!({"input": [
        {"type": "function_call", "name": "f", "call_id": "c"},
        {"type": "function_call_output", "call_id": "c",
         "output": {"type": "input_file", "file_data": TXT_DATA, "filename": "a.txt"}},
    ]}));
    let conversation = messages(&ask);
    assert_eq!(conversation.len(), 2);
    assert_eq!(
        document_of(&conversation[1]),
        Some(("a.txt".to_string(), "hello document".to_string()))
    );
}

/// A text document without a `filename` is named `document`
/// (`_given(spec.get("filename")) or "document"`, documents.py 118), and a bare
/// base64 `file_data` - no data: URL - reads the same (documents.py 185-186).
#[test]
fn a_text_document_without_a_filename_is_named_document() {
    let ask = translates(json!({"input": [
        {"role": "user", "content": [{"type": "input_file", "file_data": STANDARD.encode("hello document")}]},
    ]}));
    assert_eq!(
        document_of(&messages(&ask)[0]),
        Some(("document".to_string(), "hello document".to_string()))
    );
}

/// The document text is `_clean`ed as Python cleans it (documents.py 514-517):
/// CRLF and CR become LF, a line's trailing whitespace goes, a run of three or
/// more newlines becomes two, and the whole is stripped - and a leading BOM is
/// dropped with the `utf-8-sig` decode (242).
#[test]
fn a_text_document_is_cleaned_as_python_cleans_it() {
    let raw = "\u{feff}line one  \r\n\r\n\r\n\r\nline\r\nthree\u{1c}  ";
    let ask = translates(json!({"input": [
        {"role": "user", "content": [
            {"type": "input_file", "file_data": format!("data:text/plain;base64,{}", STANDARD.encode(raw))},
        ]},
    ]}));
    assert_eq!(
        document_of(&messages(&ask)[0]),
        Some(("document".to_string(), "line one\n\nline\nthree".to_string()))
    );
}

/// A percent-encoded data: URL reads through `unquote_to_bytes` (documents.py
/// 189-193): the escapes become their bytes and the media type stays the one
/// the URL names.
#[test]
fn a_percent_encoded_text_document_is_carried() {
    let ask = translates(json!({"input": [
        {"role": "user", "content": [
            {"type": "input_file", "file_data": "data:text/plain,hello%20document", "filename": "a.txt"},
        ]},
    ]}));
    assert_eq!(
        document_of(&messages(&ask)[0]),
        Some(("a.txt".to_string(), "hello document".to_string()))
    );
}

/// An `input_file` carrying bytes that are not a text document is refused in a
/// message, naming the part: image bytes are a media type `_read` does not read
/// (documents.py 246-247), and this port refuses every part it cannot read.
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

/// A message's document part as `(name, text)`, or None when it carries none.
fn document_of(message: &ChatMessage) -> Option<(String, String)> {
    message.content.iter().find_map(|part| match part {
        ContentPart::Document { name, text } => Some((name.clone(), text.clone())),
        ContentPart::Text(_) | ContentPart::Image { .. } | ContentPart::Video { .. } => None,
    })
}

/// A video part is carried in a message as a `ContentPart::Video`: its source and,
/// with none sent, no `fps`/`max_frames` (basalt @ 0db0a4faa
/// `serve/api/responses.py` 98-103, `serve/frontend.py` 216-241; IR-13).
#[test]
fn a_video_part_is_carried_in_a_message() {
    let ask = translates(json!({"input": [
        {"role": "user", "content": [{"type": "input_video", "video_url": MP4_DATA}]},
    ]}));
    assert_eq!(video_of(&messages(&ask)[0]), vec![(MP4_DATA.to_string(), None, None)]);
}

/// The same carrying for a video inside a tool result's content list.
#[test]
fn a_video_part_is_carried_in_a_tool_output_list() {
    let ask = translates(json!({"input": [
        {"type": "function_call", "name": "f", "call_id": "c"},
        {"type": "function_call_output", "call_id": "c",
         "output": [{"type": "input_video", "video_url": MP4_DATA}]},
    ]}));
    assert_eq!(video_of(&messages(&ask)[1]), vec![(MP4_DATA.to_string(), None, None)]);
}

/// A developer message holding only a video now carries it: the Python's
/// `input_messages` accepts the video (basalt @ 0db0a4faa
/// `serve/api/responses.py` 98-103) and `_parts_of` keeps a `developer` turn as a
/// system turn whose content is the video item, not empty text, so no message is
/// merged away from it.
#[test]
fn a_video_part_is_carried_in_a_developer_message() {
    let ask = translates(json!({"input": [
        {"role": "developer", "content": [{"type": "input_video", "video_url": MP4_DATA}]},
        {"role": "user", "content": "u"},
    ]}));
    let conversation = messages(&ask);
    assert_eq!(conversation.len(), 2);
    assert_eq!(conversation[0].role, Role::System);
    assert_eq!(video_of(&conversation[0]), vec![(MP4_DATA.to_string(), None, None)]);
}

/// TR3: several text parts stay separate parts through the translation. The
/// Responses translator (`responses_content`, basalt @ 0db0a4faa
/// `serve/api/responses.py` 56-118) keeps one [`ContentPart::Text`] per text part
/// instead of joining them into one string, as Python's `_text_of` answers a
/// `TextParts` - the joined string carrying `.parts` (`serve/frontend.py` 86-102) -
/// and the Qwen4 encoder tokenizes each part on its own (`serve/models/qwen4.py`
/// 41-42). The engine's Qwen4 render keeps the parts and tokenizes per part
/// (flowtilla-engine `basalt_le4_render_route.rs` pins that against the golden). The
/// golden corpus comparison reads the joined text (`text_of`), because that is the
/// form the template reads; this pins the parts the translation really carries. The
/// leading system/developer message is the one exception - Python's own
/// leading-system merge joins it (`serve/api/responses.py` 250-254, pinned by
/// `leading_developer_messages_join_the_system_message_and_later_ones_become_user`).
#[test]
fn several_text_parts_stay_separate_parts() {
    let ask = translates(json!({
        "input": [
            {"type": "message", "role": "user",
             "content": [{"type": "input_text", "text": "Be brief."},
                         {"type": "input_text", "text": " Then answer."}]},
        ]
    }));
    assert_eq!(
        messages(&ask)[0].content,
        vec![
            ContentPart::Text("Be brief.".to_string()),
            ContentPart::Text(" Then answer.".to_string()),
        ],
        "each text part is its own ContentPart::Text, not one joined string"
    );
}

/// A video's source with the raw `fps`/`max_frames` a message carries, in order.
fn video_of(message: &ChatMessage) -> Vec<(String, Option<Value>, Option<Value>)> {
    message
        .content
        .iter()
        .filter_map(|part| match part {
            ContentPart::Video { url, fps, max_frames } => Some((url.clone(), fps.clone(), max_frames.clone())),
            ContentPart::Text(_) | ContentPart::Image { .. } | ContentPart::Document { .. } => None,
        })
        .collect()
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

/// One canonical content piece: the text a message carries, an image's URL or a
/// video's source.
///
/// Every kind `_parts_of` produces is kept, so a part the Rust cannot carry shows
/// up as a difference instead of vanishing from the comparison. The Python's
/// `_parts_of` (basalt @ 0db0a4faa `serve/frontend.py` 216-241) answers a string
/// for a message with no images or videos, else a list of `text`, `image` and
/// `video` items - a document having become its text and page images first
/// (`serve/api/documents.py` 52-70).
///
/// The two sides are merged and emptied before they are compared: `_parts_of`
/// joins the text of a message without images into one string, while the engine
/// carries the parts.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Canon {
    Text(String),
    Image(String),
    Video(String),
}

/// Merge consecutive text and drop empty text, so a joined string and the parts
/// that joined into it compare equal. An image or a video is never merged into
/// text and never dropped.
fn normalize(parts: Vec<Canon>) -> Vec<Canon> {
    let mut out: Vec<Canon> = Vec::new();
    for part in parts {
        match part {
            Canon::Text(text) if text.is_empty() => {}
            Canon::Text(text) => match out.last_mut() {
                Some(Canon::Text(previous)) => previous.push_str(&text),
                Some(Canon::Image(_) | Canon::Video(_)) | None => out.push(Canon::Text(text)),
            },
            Canon::Image(url) => out.push(Canon::Image(url)),
            Canon::Video(source) => out.push(Canon::Video(source)),
        }
    }
    out
}

/// The fixture's content (a string, or `_parts_of`' list) as canonical pieces.
///
/// A part kind this does not know is a failure, not an empty list: dropping it
/// would let a part the Rust cannot carry - or one the Python grew - pass as if
/// both sides agreed.
fn canon_from_fixture(content: &Value) -> Vec<Canon> {
    match content {
        Value::String(text) => vec![Canon::Text(text.clone())],
        Value::Array(items) => items
            .iter()
            .map(|item| match item.get("type").and_then(Value::as_str) {
                Some("text") => Canon::Text(item.get("text").and_then(Value::as_str).unwrap_or("").to_string()),
                Some("image") => Canon::Image(item.get("source").and_then(Value::as_str).unwrap_or("").to_string()),
                Some("video") => Canon::Video(item.get("source").and_then(Value::as_str).unwrap_or("").to_string()),
                other => panic!("the fixture's content holds a part kind nothing compares: {other:?}"),
            })
            .collect(),
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::Object(_) => Vec::new(),
    }
}

/// The engine's content parts as canonical pieces. A document part is the text
/// it expands to (TR2): [`expand_documents`] frames it - blank lines and all -
/// before the comparison, as the fixture's Python recorded it.
fn canon_from_parts(parts: &[ContentPart]) -> Vec<Canon> {
    expand_documents(parts)
        .iter()
        .map(|part| match part {
            ContentPart::Text(text) => Canon::Text(text.clone()),
            ContentPart::Image { url } => Canon::Image(url.clone()),
            ContentPart::Video { url, .. } => Canon::Video(url.clone()),
            // The expansion leaves no document part; one here is an engine
            // bug, and dropping it would let the part pass as agreement.
            ContentPart::Document { .. } => panic!("a document part survived expand_documents"),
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

/// One way a case's translation differs from the Python's: the comparison that
/// differs, and what differs.
///
/// The comparisons collect differences instead of stopping at the first, so one
/// case reports every way it differs and a `rust_differs` mark can be checked
/// against all of them rather than the first.
#[derive(Debug, PartialEq, Eq)]
struct Diff {
    /// The comparison that differs: one of the fields [`covered`] names.
    field: &'static str,
    /// What differs, for the failure message.
    detail: String,
}

/// Record a difference when two values differ.
fn differs<T: PartialEq + core::fmt::Debug>(
    out: &mut Vec<Diff>,
    field: &'static str,
    what: &str,
    got: &T,
    expected: &T,
) {
    if got != expected {
        out.push(Diff {
            field,
            detail: format!("{what}: {got:?} vs {expected:?}"),
        });
    }
}

/// One corpus case's conversation against the Python's `input_messages`.
///
/// One field has no Rust counterpart and is reported rather than compared.
/// `name` is the tool's name on a tool turn, and `input_messages` never sets
/// one - the fixture's messages carry `role`, `content`, `tool_calls`,
/// `reasoning_content` and the private `_call_id`, and no `name` - so a name
/// here would be one the Rust invented. `reasoning_content` (basalt @ 0db0a4faa
/// `serve/api/responses.py` 182), the thinking of the turn it belongs to, is
/// compared against [`ChatMessage::reasoning_content`] as it stands: the key
/// absent is `None`, and TR1 carries the joined reasoning item texts on it.
fn check_messages(name: &str, expected: &Value, ask: &ResponsesAsk, out: &mut Vec<Diff>) {
    let expected = expected
        .as_array()
        .unwrap_or_else(|| panic!("{name}: the fixture's messages must be a list"));
    let got = messages(ask);
    differs(
        out,
        "messages",
        &format!("{name}: the message count"),
        &got.len(),
        &expected.len(),
    );
    for (index, (got, expected)) in got.iter().zip(expected).enumerate() {
        let at = format!("{name}[{index}]");
        differs(
            out,
            "messages",
            &format!("{at}: the role"),
            &got.role,
            &role_of(expected["role"].as_str().unwrap_or("?")),
        );
        differs(
            out,
            "messages",
            &format!("{at}: the content"),
            &normalize(canon_from_parts(&got.content)),
            &normalize(canon_from_fixture(&expected["content"])),
        );
        differs(
            out,
            "messages",
            &format!("{at}: the tool_call_id"),
            &got.tool_call_id,
            &expected.get("_call_id").and_then(Value::as_str).map(String::from),
        );
        differs(
            out,
            "messages",
            &format!("{at}: the name"),
            &got.name,
            &expected.get("name").and_then(Value::as_str).map(String::from),
        );
        // TR1: the thinking the Python sets on the turn is the reasoning the
        // translation stored on it, compared as it stands - the key absent is
        // `None`, the key present its text.
        differs(
            out,
            "messages.reasoning_content",
            &format!("{at}: the reasoning_content"),
            &got.reasoning_content,
            &expected
                .get("reasoning_content")
                .and_then(Value::as_str)
                .map(String::from),
        );
        let calls = expected["tool_calls"].as_array();
        differs(
            out,
            "messages",
            &format!("{at}: the tool call count"),
            &got.tool_calls.len(),
            &calls.map_or(0, Vec::len),
        );
        for (position, (got, expected)) in got.tool_calls.iter().zip(calls.into_iter().flatten()).enumerate() {
            let call_at = format!("{at}.tool_calls[{position}]");
            differs(
                out,
                "messages",
                &format!("{call_at}: the name"),
                &got.name,
                &expected["function"]["name"].as_str().unwrap_or("?").to_string(),
            );
            let arguments = serde_json::from_str::<Value>(&got.arguments).unwrap_or_else(|e| panic!("{call_at}: {e}"));
            if !json_eq(&arguments, &expected["function"]["arguments"]) {
                out.push(Diff {
                    field: "messages",
                    detail: format!(
                        "{call_at}: the arguments {arguments} vs {}",
                        expected["function"]["arguments"]
                    ),
                });
            }
            differs(
                out,
                "messages",
                &format!("{call_at}: the id"),
                &got.id,
                &expected
                    .get("_call_id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
            );
        }
    }
}

/// One corpus case's tools, name map and hosted list against the Python's
/// `request_tools`.
fn check_tools(name: &str, case: &Value, ask: &ResponsesAsk, out: &mut Vec<Diff>) {
    let expected = case["tools"].as_array();
    let got = &ask.gen.tools;
    differs(
        out,
        "tools",
        &format!("{name}: the tool count"),
        &got.len(),
        &expected.map_or(0, Vec::len),
    );
    for (index, (got, expected)) in got.iter().zip(expected.into_iter().flatten()).enumerate() {
        let at = format!("{name}.tools[{index}]");
        differs(
            out,
            "tools",
            &format!("{at}: the name"),
            &got.name,
            &expected["name"].as_str().unwrap_or("?").to_string(),
        );
        differs(
            out,
            "tools",
            &format!("{at}: the description"),
            &got.description.as_deref().unwrap_or(""),
            &expected["description"].as_str().unwrap_or(""),
        );
        let parameters = serde_json::from_str::<Value>(&got.parameters_json).unwrap_or_else(|e| panic!("{at}: {e}"));
        if !json_eq(&parameters, &expected["parameters"]) {
            out.push(Diff {
                field: "tools",
                detail: format!("{at}: the parameters {parameters} vs {}", expected["parameters"]),
            });
        }
    }
    let expected_names = case["names"]
        .as_object()
        .unwrap_or_else(|| panic!("{name}: the names must be an object"));
    differs(
        out,
        "names",
        &format!("{name}: the name map count"),
        &ask.names.len(),
        &expected_names.len(),
    );
    for ((got_flat, got), (expected_flat, expected)) in ask.names.iter().zip(expected_names) {
        differs(
            out,
            "names",
            &format!("{name}: the name map key"),
            got_flat,
            expected_flat,
        );
        let kind = match expected[2].as_str() {
            Some("function") => ToolKind::Function,
            Some("custom") => ToolKind::Custom,
            other => panic!("{name}: the fixture names an unknown tool kind {other:?}"),
        };
        differs(
            out,
            "names",
            &format!("{name}: the name map entry"),
            got,
            &ToolName {
                namespace: expected[0].as_str().map(String::from),
                name: expected[1].as_str().unwrap_or("?").to_string(),
                kind,
            },
        );
    }
    let expected_skipped: Vec<&str> = case["skipped"]
        .as_array()
        .unwrap_or_else(|| panic!("{name}: the skipped list must be a list"))
        .iter()
        .filter_map(Value::as_str)
        .collect();
    let got_skipped: Vec<&str> = ask.hosted_skipped.iter().map(String::as_str).collect();
    differs(
        out,
        "hosted",
        &format!("{name}: the hosted list"),
        &got_skipped,
        &expected_skipped,
    );
}

/// One corpus case's `template_kwargs` against the reasoning the translation sent.
///
/// Python: `template_kwargs` (basalt @ 0db0a4faa `serve/api/responses.py`
/// 401-406) is `effort_kwargs` (`serve/frontend.py` 115-127), which answers `{}`
/// for no effort, `{"enable_thinking": false}` for one that turns thinking off,
/// and `{"reasoning_effort": level}` for a level - a word, or a number 1 to 100
/// the dialect takes as its own.
///
/// The recorded kwargs are compared as recorded: a `reasoning_effort` is the
/// level the engine's [`ReasoningSpec`](flowtilla_engine::generate::ReasoningSpec)
/// carries, and anything else is no level. `{"enable_thinking": false}` says
/// thinking is OFF for this request: the effort is unset and the server's default
/// must not fill it, while `{}` says nothing was asked and the default does apply.
/// `thinking` is the fixture's own record of Python's `Service.thinking_on`
/// (`serve/service.py` 1383-1389) applied to those kwargs -
/// `kwargs.get("enable_thinking", True) is not False` - compared against the
/// spec's switch, so off and unasked are told apart again; the dialect's
/// `none_effort` exception is out of scope, the corpus assumes a template without
/// its own none level.
fn check_kwargs(name: &str, case: &Value, ask: &ResponsesAsk, out: &mut Vec<Diff>) {
    let kwargs = case["kwargs"]
        .as_object()
        .unwrap_or_else(|| panic!("{name}: the fixture's kwargs must be an object"));
    let recorded = case["kwargs"].clone();
    match kwargs.get("reasoning_effort") {
        // A level the Python named: the engine carries that word.
        Some(level) => {
            let expected = match level {
                Value::String(text) => Some(text.clone()),
                Value::Null | Value::Bool(_) | Value::Number(_) | Value::Array(_) | Value::Object(_) => {
                    Some(level.to_string())
                }
            };
            differs(
                out,
                "kwargs",
                &format!("{name}: the effort ({recorded})"),
                &ask.gen.reasoning.effort,
                &expected,
            );
        }
        // No level named, and the Python says thinking is off: the effort is
        // compared against no level at all, under a field no mark covers - an
        // effort the engine sent for a request that asked for no thinking is not
        // a divergence any mark stands in for.
        None if kwargs.get("enable_thinking").is_some() => differs(
            out,
            "kwargs.effort",
            &format!("{name}: the effort for the thinking the Python turned off ({recorded})"),
            &ask.gen.reasoning.effort,
            &None,
        ),
        None => differs(
            out,
            "kwargs",
            &format!("{name}: the effort ({recorded})"),
            &ask.gen.reasoning.effort,
            &None,
        ),
    }
    // The switch itself: the fixture's `Service.thinking_on` record against the
    // spec's `thinking`.
    let expected = case["thinking"]
        .as_bool()
        .unwrap_or_else(|| panic!("{name}: the fixture must record a thinking for a translated request"));
    differs(
        out,
        "kwargs.thinking",
        &format!("{name}: the thinking ({recorded})"),
        &ask.gen.reasoning.thinking,
        &expected,
    );
}

/// One corpus case's `requested_logprobs` against the logprobs the translation
/// sent (basalt @ 0db0a4faa `serve/api/responses.py` 399-408: `top_logprobs` when
/// `include` names `message.output_text.logprobs`, else none).
fn check_logprobs(name: &str, case: &Value, ask: &ResponsesAsk, out: &mut Vec<Diff>) {
    let expected = case["logprobs"].as_u64().map(|wanted| {
        u8::try_from(wanted).unwrap_or_else(|_| panic!("{name}: the fixture's top_logprobs {wanted} does not fit a u8"))
    });
    differs(
        out,
        "logprobs",
        &format!("{name}: the logprobs"),
        &ask.gen.logprobs,
        &expected,
    );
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
fn check_text_format(name: &str, case: &Value, ask: &ResponsesAsk, out: &mut Vec<Diff>) {
    if case["request"].get("tools").is_some() {
        return;
    }
    let format = &case["text_format"];
    let recorded = match format.get("type").and_then(Value::as_str) {
        // No format, or a `text` one: the translation sends no grammar.
        None => {
            differs(
                out,
                "text_format",
                &format!("{name}: a text format asks for no grammar"),
                &ask.gen.grammar,
                &None,
            );
            return;
        }
        Some("json_object" | "json_schema") => format["type"].as_str().unwrap_or("?").to_string(),
        Some(other) => panic!("{name}: the fixture records an unknown text.format.type {other:?}"),
    };
    let Some(grammar) = ask.gen.grammar.as_deref() else {
        out.push(Diff {
            field: "text_format",
            detail: format!("{name}: a {recorded} format asks for a grammar and the translation sent none"),
        });
        return;
    };
    let parsed: Value = serde_json::from_str(grammar).unwrap_or_else(|e| panic!("{name}: the grammar is JSON: {e}"));
    if parsed["kind"] != format["type"] {
        out.push(Diff {
            field: "text_format",
            detail: format!("{name}: the grammar's kind {} vs {}", parsed["kind"], format["type"]),
        });
    }
    if recorded == "json_schema" && !json_eq(&parsed["schema"], &format["json_schema"]["schema"]) {
        out.push(Diff {
            field: "text_format",
            detail: format!(
                "{name}: the grammar's schema {} vs {}",
                parsed["schema"], format["json_schema"]["schema"]
            ),
        });
    }
}

/// The reasons the generator marks a case `rust_differs`: a difference the Rust
/// cannot match by design, recorded as it is rather than mapped away. (The IR-6
/// "thinking off" mark is gone: LD-IR6 records `thinking` and the translation sets
/// `ReasoningSpec.thinking` from it, so an effort that means off compares normally.
/// The IR-3 `"reasoning_content not carried"` mark is gone too - TR1 gave
/// [`ChatMessage`] the field and the translation carries it, so the cases that
/// bore it compare normally and carry no mark. The two `content-input-file`
/// marks are gone with TR2: the translation reads a text document's `file_data`
/// and carries it as a [`ContentPart::Document`], so those cases compare.)
const DIFFERS_PART: &str = "deliberate refusal: the engine has no file part";
const DIFFERS_SAMPLERS: &str = "more-samplers gate (known gap, LC5 config)";

/// The refusal a [`DIFFERS_PART`] case must answer with: the mark says the Rust
/// refuses on purpose, so it must refuse with the refusal it designed - and with
/// the one for the part its request leads with, which [`expected_part_refusal`]
/// names. A video part is no longer a part the engine cannot carry (IR-13) and a
/// text document is no longer one either (TR2), so only the refusal of a document
/// this port cannot read - a URL, or bytes that are not a text document - remains
/// here.
const REFUSAL_FILE: &str = "input_file content parts are not supported yet";

/// The comparisons a mark allows to differ, and nothing else: a difference outside
/// them is a bug the mark must not hide.
fn covered(mark: &str, case: &Value, diff: &Diff) -> bool {
    match mark {
        // The Rust refuses a request the Python answers. The refusal stands in for
        // the first error only where the Python recorded none: `input_messages`
        // accepts a well-formed document part (basalt @ 0db0a4faa
        // `serve/api/responses.py` 96-97), so any first error it DID record is
        // about something else - a tools list, another content part, an effort, a
        // stop string - and the Rust must give that too. A mark that stood in for
        // every first error would hide exactly that.
        DIFFERS_PART => diff.field == "first_error" && first_error_is_the_part(case),
        DIFFERS_SAMPLERS => diff.field == "first_error",
        other => panic!("the fixture marks a case with a reason nothing covers: {other:?}"),
    }
}

/// Whether a [`DIFFERS_PART`] case's `first_error` is one the mark stands in for.
///
/// True only when the Python recorded no first error at all: it translated the
/// request, and only the engine's frozen parts keep the Rust from answering, so
/// the refusal is the difference and there is nothing else to compare.
///
/// An error the Python's `input_messages` DID raise is never one of these. That
/// step ACCEPTS a well-formed document part - it keeps the part and the
/// template renders it later (basalt @ 0db0a4faa `serve/api/responses.py`
/// 96-97), and the part is refused only by the engine call - so a first error
/// from it is an error about something ELSE in the content, which the Rust must
/// match exactly. Exempting those was the bug: it would let the Rust answer a
/// document request with its own part refusal while the Python had refused a
/// different part of the very same request.
fn first_error_is_the_part(case: &Value) -> bool {
    case["first_error"].is_null()
}

/// The part types that are images, as the Python names them (basalt @ 0db0a4faa
/// `serve/frontend.py` 105). With `input_file` these are the only types a bare
/// `output` object is a content part for; see [`bare_output_refusal`].
const IMAGE_PART_KINDS: [&str; 3] = ["image_url", "input_image", "image"];

/// Whether a part field carries a value, as Python's truthiness does for the data URLs
/// and flags the corpus puts there: missing, null, the empty string and `false` are not.
fn carries(value: Option<&Value>) -> bool {
    let Some(value) = value else { return false };
    if value.is_null() {
        return false;
    }
    if let Some(text) = value.as_str() {
        return !text.is_empty();
    }
    if let Some(flag) = value.as_bool() {
        return flag;
    }
    true
}

/// The refusal for one content part this translation cannot carry: the file one
/// for a document it cannot read as a text document - named by URL, or its bytes
/// a PDF, an Office file or no text - and None for a part it can carry (a video
/// is one, since IR-13; a text document is one too, since TR2 - the corpus's two
/// `content-input-file` cases carry text documents and compare, so no marked case
/// leads with one).
fn refusal_of(part: &Map<String, Value>) -> Option<&'static str> {
    let kind = part.get("type").and_then(Value::as_str)?;
    if kind == "input_file" && (carries(part.get("file_data")) || carries(part.get("file_url"))) {
        return Some(REFUSAL_FILE);
    }
    None
}

/// The refusal for the first unfreezable part of `parts`, in order, or None.
fn refusal_in(parts: &[Value]) -> Option<&'static str> {
    parts.iter().filter_map(Value::as_object).find_map(refusal_of)
}

/// The refusal a tool result's `output` gives when it is a bare object rather than a
/// list: `_tool_output` wraps such an object as a content part only when its type is an
/// image type or `input_file`, and `json.dumps`es it to text for any other type (basalt
/// @ 0db0a4faa `serve/api/responses.py` 150-156). The translation does the same, so a
/// bare video object is text and refuses nothing. Of the types that are wrapped, only a
/// document carrying bytes or a URL is one the frozen [`ContentPart`] cannot hold - an
/// image is one it can.
fn bare_output_refusal(part: &Map<String, Value>) -> Option<&'static str> {
    let kind = part.get("type").and_then(Value::as_str)?;
    if !(IMAGE_PART_KINDS.contains(&kind) || kind == "input_file") {
        return None;
    }
    refusal_of(part)
}

/// Whether a value is truthy to Python, which is what `item.get("type") or (...)`
/// tests: a missing value, null, false, 0, the empty list and the empty object are not,
/// and everything else is.
fn truthy(value: Option<&Value>) -> bool {
    let Some(value) = value else { return false };
    if value.is_null() {
        return false;
    }
    if let Some(flag) = value.as_bool() {
        return flag;
    }
    if let Some(text) = value.as_str() {
        return !text.is_empty();
    }
    if let Some(array) = value.as_array() {
        return !array.is_empty();
    }
    if let Some(object) = value.as_object() {
        return !object.is_empty();
    }
    // Every value left is a number: non-zero is truthy and zero is not.
    value.as_f64().is_some_and(|number| number != 0.0)
}

/// Whether `input_messages` reads this item as a message, and so reads its `content`
/// (basalt @ 0db0a4faa `serve/api/responses.py` 186-188). The kind it computes is
/// `item.get("type") or ("message" if "role" in item else None)` and it reads content
/// only for `"message"`, so a truthy `type` is compared to that string on its own, and
/// a falsy one - missing, null, false, 0, the empty list, the empty object or the empty
/// string - falls back to the item carrying a `role`. An item whose kind is neither is
/// not read for content at all, however much content it carries.
fn is_message_item(item: &Map<String, Value>) -> bool {
    let declared = item.get("type");
    if !truthy(declared) {
        return item.contains_key("role");
    }
    declared.and_then(Value::as_str) == Some("message")
}

/// The refusal a [`DIFFERS_PART`] case with no Python `first_error` must give: the one
/// for the FIRST unfreezable part of its request, in the order the translation meets
/// them - the instructions, then the input items in order, and within an item its parts
/// in order, a tool output's where the item sits.
///
/// Read off the case's recorded request and not off the Rust, so the assertion says
/// which part the request leads with rather than which one the translation happened to
/// reach: refusing a later part, or the other kind of part, is a bug this catches. The
/// shapes it walks are the ones the Python reads - a field carries content parts only
/// when it is a list, since `_content` refuses anything else (basalt @ 0db0a4faa
/// `serve/api/responses.py` 58-64), and a tool output's bare object is a part only for
/// an image type or `input_file`, which is where `_tool_output` wraps one and anywhere
/// else it is `json.dumps`'d text (150-156); see [`bare_output_refusal`].
fn expected_part_refusal(case: &Value) -> Option<&'static str> {
    let request = &case["request"];
    if let Some(Value::Array(parts)) = request.get("instructions") {
        if let Some(refusal) = refusal_in(parts) {
            return Some(refusal);
        }
    }
    let Some(Value::Array(items)) = request.get("input") else {
        return None;
    };
    for item in items {
        let Some(item) = item.as_object() else { continue };
        if is_message_item(item) {
            if let Some(Value::Array(parts)) = item.get("content") {
                if let Some(refusal) = refusal_in(parts) {
                    return Some(refusal);
                }
            }
        } else if item
            .get("type")
            .and_then(Value::as_str)
            .is_some_and(|kind| kind == "function_call_output" || kind == "custom_tool_call_output")
        {
            if let Some(Value::Array(parts)) = item.get("output") {
                if let Some(refusal) = refusal_in(parts) {
                    return Some(refusal);
                }
            }
            if let Some(Value::Object(out)) = item.get("output") {
                if let Some(refusal) = bare_output_refusal(out) {
                    return Some(refusal);
                }
            }
        }
    }
    None
}

/// The two rules above, checked on the shapes that exercise them. The corpus reaches
/// neither: it has no bare video object in a tool result, and no input item whose `type`
/// is falsy rather than missing, so a wrong rule here would pass the corpus unnoticed.
///
/// `_tool_output` wraps a bare `output` object as a content part only for an image type
/// or `input_file`, and `json.dumps`es it to text for any other type (basalt @ 0db0a4faa
/// `serve/api/responses.py` 150-156) - so a bare video object is text, not a part.
#[test]
fn a_bare_output_object_is_a_part_only_when_tool_output_wraps_it() {
    let call = json!({"type": "function_call", "name": "f", "call_id": "c"});
    let bare_video = json!({"request": {"input": [call.clone(), {
        "type": "function_call_output", "call_id": "c",
        "output": {"type": "input_video", "video_url": MP4_DATA},
    }]}});
    assert_eq!(
        expected_part_refusal(&bare_video),
        None,
        "a bare video object is json.dumps'd text, not a content part"
    );
    let bare_file = json!({"request": {"input": [call.clone(), {
        "type": "function_call_output", "call_id": "c",
        "output": {"type": "input_file", "file_data": PNG_DATA},
    }]}});
    assert_eq!(
        expected_part_refusal(&bare_file),
        Some(REFUSAL_FILE),
        "a bare document with bytes that are not a text document is a part the engine cannot carry"
    );
    let bare_image = json!({"request": {"input": [call, {
        "type": "function_call_output", "call_id": "c",
        "output": {"type": "input_image", "image_url": PNG_DATA},
    }]}});
    assert_eq!(
        expected_part_refusal(&bare_image),
        None,
        "a bare image is a content part, but one the engine can carry"
    );
}

/// [`is_message_item`] follows Python's truthiness for `type`: the kind it computes is
/// `item.get("type") or ("message" if "role" in item else None)`, so every falsy type
/// falls back to the role test and a truthy one is compared to `"message"` on its own
/// (basalt @ 0db0a4faa `serve/api/responses.py` 186-188).
#[test]
fn a_message_item_follows_pythons_truthiness_for_type() {
    // Every falsy `type` falls back to the role test, with a role and without one.
    for declared in [json!(null), json!(false), json!(0), json!([]), json!({}), json!("")] {
        let mut with_role = Map::new();
        with_role.insert("role".to_string(), json!("user"));
        with_role.insert("type".to_string(), declared.clone());
        assert!(
            is_message_item(&with_role),
            "a falsy type beside a role is a message, whatever the type: {declared}"
        );

        let mut without_role = Map::new();
        without_role.insert("type".to_string(), declared);
        assert!(
            !is_message_item(&without_role),
            "a falsy type with no role is not a message: {without_role:?}"
        );
    }

    // No `type` key at all is the same fall-back.
    let mut role_only = Map::new();
    role_only.insert("role".to_string(), json!("user"));
    assert!(is_message_item(&role_only), "no type at all, a role: a message");
    assert!(
        !is_message_item(&Map::new()),
        "neither a type nor a role: not a message"
    );

    // A truthy `type` stands on its own, role or no role: only the string "message" is
    // read as a message, so an item Python reads as something else is never scanned.
    for (declared, expected, why) in [
        (json!("message"), true, "the type \"message\""),
        (json!("reasoning"), false, "a truthy type that is not \"message\""),
        (json!(5), false, "a truthy non-string type"),
        (json!(true), false, "the boolean true"),
        (json!({"k": 1}), false, "a non-empty object"),
        (json!([1]), false, "a non-empty list"),
    ] {
        let mut item = Map::new();
        item.insert("type".to_string(), declared.clone());
        item.insert("role".to_string(), json!("user"));
        assert_eq!(is_message_item(&item), expected, "{why}, beside a role");

        let mut bare = Map::new();
        bare.insert("type".to_string(), declared);
        assert_eq!(is_message_item(&bare), expected, "{why}, with no role");
    }
}

/// One corpus case's `forced_call` against the tool choice the translation sent.
///
/// Python: `forced_call` (basalt @ 0db0a4faa `serve/frontend.py` 1014-1034) answers
/// the tools to offer and the text that opens the call the reply must make. The
/// opening is prompt text the route writes (`LD0`/`LD6`) and `GenRequest` carries
/// the choice, so the choice is what is compared.
///
/// The recorded outcome alone cannot answer it: `"none"` and a free choice over a
/// request with no tools both answer `(None, None)`. So the choice is read off the
/// request the generator recorded verbatim - absent or null is free, a word is that
/// word, an object names a tool - and the name a named choice must force is
/// `forced.chosen`, which the generator works out from that request with the same
/// `tool_choice_of` `forced_call` calls (basalt @ 0db0a4faa `serve/frontend.py`
/// 987-1009), not one read back out of the opening it wrote.
///
/// `"required"` over a single tool is not a difference in the *choice*:
/// `forced_call` fills the name in for the opening, but Python's own grammar call
/// passes the request's raw `tool_choice` (`serve/handler.py` 1261-1262), so the
/// engine is asked for `"required"` there too and the name reaches the model through
/// the opening text. What makes `Required` the same ask as naming that tool is that
/// it is the only one offered, so the name is checked where it can be: the tool the
/// Rust offered must be the one Python named (basalt @ 0db0a4faa
/// `serve/frontend.py` 1025-1029).
fn check_forced(name: &str, case: &Value, ask: &ResponsesAsk, out: &mut Vec<Diff>) {
    let Some(forced) = case["forced"].as_object() else {
        // `forced_call` refused: the route wraps it as a `tool_choice` error, which
        // `first_error` carries.
        return;
    };
    // The name the fixture says `forced_call` chose, checked against the opening it
    // wrote before either is used - see `chosen_name` for why the check is needed.
    let chosen = chosen_name(name, forced);
    let expected = match case["request"].get("tool_choice") {
        None | Some(Value::Null) => ToolChoice::Auto,
        Some(Value::String(word)) => match word.as_str() {
            "none" => ToolChoice::None,
            "auto" => ToolChoice::Auto,
            "required" => ToolChoice::Required,
            other => panic!("{name}: the fixture's request names an unknown tool_choice {other:?}"),
        },
        Some(asked) if asked.is_object() => ToolChoice::Named(
            chosen
                .clone()
                .unwrap_or_else(|| panic!("{name}: a named choice forced no name")),
        ),
        Some(other) => panic!("{name}: the fixture's request names a tool_choice of an unknown shape {other}"),
    };
    differs(
        out,
        "tool_choice",
        &format!("{name}: the tool choice"),
        &ask.gen.tool_choice,
        &expected,
    );
    // `required` over a single tool: Python's `forced_call` names that tool in the
    // opening it writes, and the name is what makes `Required` the same ask. So the
    // names the Rust offered are compared against the one it chose - which checks the
    // count and the name at once, since a second tool, no tool or another name all
    // differ. With nothing chosen (more than one tool) there is nothing extra.
    if case["request"]["tool_choice"].as_str() == Some("required") {
        if let Some(named) = chosen.as_deref() {
            let offered: Vec<&str> = ask.gen.tools.iter().map(|tool| tool.name.as_str()).collect();
            let named_only: Vec<&str> = vec![named];
            differs(
                out,
                "tool_choice",
                &format!("{name}: the one tool `required` names is the one offered"),
                &offered,
                &named_only,
            );
        }
    }
}

/// The name the fixture says `forced_call` chose, with the two checks that make it
/// worth comparing against the translation.
///
/// `forced.name` is read back out of the opening the generator recorded, and the
/// opening is built from that very name (`CALL_START + "\n<function={name}>\n"`,
/// basalt @ 0db0a4faa `serve/frontend.py` 858 and 1022-1034), so comparing the
/// opening against `forced.name` alone is circular - the two agree whatever the
/// translation did, and a name the reader invented would agree with itself.
/// `forced.chosen` is worked out from the REQUEST instead, by the same
/// `tool_choice_of` `forced_call` calls (serve/frontend.py 987-1009): the name a
/// named choice asked for, namespace and all, or the one tool a `required` forces.
/// So these two checks say something - the name read back out of the opening must be
/// the name the request forced, and the opening must still contain it.
///
/// None when the request forces no name - auto, none, or a `required` over several
/// tools - which is also when the opening carries none.
fn chosen_name(case: &str, forced: &Map<String, Value>) -> Option<String> {
    let chosen = forced["chosen"].as_str();
    let name = forced["name"].as_str();
    assert_eq!(
        name, chosen,
        "{case}: the name read back out of the opening ({name:?}) is not the name the request forced ({chosen:?})"
    );
    let chosen = chosen?;
    let opening = forced["opening"].as_str().unwrap_or("");
    assert!(
        opening.contains(&format!("<function={chosen}>")),
        "{case}: the recorded opening {opening:?} does not name {chosen:?}"
    );
    Some(chosen.to_string())
}

/// One corpus case's refusal against the route's `first_error`, field for field.
fn check_errors(name: &str, case: &Value, error: &ResponsesError, out: &mut Vec<Diff>) {
    let expected = &case["first_error"];
    differs(
        out,
        "first_error",
        &format!("{name}: the message"),
        &error.message,
        &expected["message"].as_str().unwrap_or("?").to_string(),
    );
    differs(
        out,
        "first_error",
        &format!("{name}: the param"),
        &error.param,
        &expected["param"].as_str().map(String::from),
    );
    differs(
        out,
        "first_error",
        &format!("{name}: the code"),
        &error.code,
        &expected["code"].as_str().map(String::from),
    );
    differs(
        out,
        "first_error",
        &format!("{name}: the status"),
        &u64::from(error.status),
        &expected["status"].as_u64().unwrap_or(0),
    );
    differs(
        out,
        "first_error",
        &format!("{name}: the kind"),
        &error.kind,
        &expected["kind"].as_str().unwrap_or("?"),
    );
}

/// The per-step errors the generator records, against the translation's own error
/// where Rust reaches the same step.
///
/// Rust stops at the first refusal, so a step's recorded error is comparable only
/// where that step is the one it stopped at - the one whose message is
/// `first_error`'s. Two steps the route rewrites are left to `first_error`, which
/// carries the wrapped form: `forced_call` (param `tool_choice`) and `text.format`
/// (param `text.format`, the message's `response_format` rewritten). The rest keep
/// their own param, code, status and kind through unchanged.
///
/// A case whose `first_error` came from a step the generator does not record on
/// its own - the grammar, the reasoning budget, the sampling, the stop strings,
/// the more-samplers gate - has no recorded step to compare, and says nothing.
fn check_steps(name: &str, case: &Value, error: &ResponsesError, out: &mut Vec<Diff>) {
    let first = case["first_error"]["message"].as_str().unwrap_or("");
    let steps = [
        (case["check_request"]["error"].clone(), "check_request", false),
        (case["messages_error"].clone(), "input_messages", false),
        (case["tools_error"].clone(), "request_tools", false),
        (case["forced_error"].clone(), "forced_call", true),
        (case["kwargs_error"].clone(), "template_kwargs", false),
        (case["text_format_error"].clone(), "text_format", true),
        (case["logprobs_error"].clone(), "requested_logprobs", false),
    ];
    for (recorded, step, rewritten) in steps {
        if recorded.is_null() || rewritten || recorded["message"].as_str().unwrap_or("") != first {
            continue;
        }
        let at = format!("{name}: the {step} step");
        differs(
            out,
            "steps",
            &format!("{at} param"),
            &error.param,
            &recorded["param"].as_str().map(String::from),
        );
        differs(
            out,
            "steps",
            &format!("{at} code"),
            &error.code,
            &recorded["code"].as_str().map(String::from),
        );
        differs(
            out,
            "steps",
            &format!("{at} status"),
            &u64::from(error.status),
            &recorded["status"].as_u64().unwrap_or(0),
        );
        differs(
            out,
            "steps",
            &format!("{at} kind"),
            &error.kind,
            &recorded["kind"].as_str().unwrap_or("?"),
        );
    }
}

/// Every way one corpus case's translation differs from the Python's.
fn differences(case: &Value) -> Vec<Diff> {
    let name = case["name"].as_str().unwrap_or("?");
    let mut out = Vec::new();
    let result = responses_request(&obj(case["request"].clone()), None, &ChatDefaults::default(), false);
    match (&result, case["first_error"].is_null()) {
        (Ok(ask), true) => {
            check_messages(name, &case["messages"], ask, &mut out);
            check_tools(name, case, ask, &mut out);
            check_forced(name, case, ask, &mut out);
            check_kwargs(name, case, ask, &mut out);
            check_text_format(name, case, ask, &mut out);
            check_logprobs(name, case, ask, &mut out);
        }
        (Err(error), false) => {
            check_errors(name, case, error, &mut out);
            check_steps(name, case, error, &mut out);
        }
        (Ok(_), false) => out.push(Diff {
            field: "first_error",
            detail: format!(
                "{name}: the Python refused with {:?} and the translation answered",
                case["first_error"]["message"]
            ),
        }),
        (Err(error), true) => out.push(Diff {
            field: "first_error",
            detail: format!(
                "{name}: the Python translated and the translation refused with {:?} (param {:?})",
                error.message, error.param
            ),
        }),
    }
    out
}

/// The whole corpus: every request translates, or is refused with exactly the
/// first error the route's check order raises, and a translation matches the
/// Python's messages, tools, name map, hosted list, forced choice, reasoning,
/// format, logprobs and per-step errors piece for piece.
///
/// A case the generator marks `rust_differs` may differ only in the comparisons
/// its reason covers; every other case must match exactly.
#[test]
fn the_corpus_translates_as_python_does() {
    let cases = corpus();
    assert!(
        cases.len() >= 50,
        "the corpus must cover at least 50 requests, has {}",
        cases.len()
    );
    let mut wrong_refusals: Vec<String> = Vec::new();
    for case in cases {
        let name = case["name"].as_str().unwrap_or("?");
        let diffs = differences(&case);
        match case["rust_differs"].as_str() {
            None => assert!(diffs.is_empty(), "{name}: differs from the Python: {diffs:#?}"),
            Some(mark) => {
                for diff in &diffs {
                    assert!(
                        covered(mark, &case, diff),
                        "{name}: {diff:?} is not covered by the mark {mark:?}"
                    );
                }
                if mark == DIFFERS_PART && case["first_error"].is_null() {
                    // The Python translated this request, so the only refusal the Rust
                    // can give is the one it designed for the part - and it must be the
                    // refusal for the part the request leads with, not for whichever
                    // unfreezable part the translation reached first. Where the Python
                    // refused for something else first, the Rust must give that same
                    // error and the part is never reached - `covered` compares it.
                    let error = refuses(case["request"].clone());
                    let expected = expected_part_refusal(&case).unwrap_or_else(|| {
                        panic!("{name}: marked as a part refusal, but no unfreezable part in its request")
                    });
                    if error.message != expected {
                        // Collected rather than asserted here, so one run names every
                        // marked case whose refusal does not match its request - both
                        // kinds at once, instead of the first alone.
                        wrong_refusals.push(format!(
                            "{name}: the request leads with a part the engine cannot carry and the Rust refused \
                             with {:?}, not the {:?} that part's",
                            error.message, expected
                        ));
                    }
                }
            }
        }
    }
    assert!(
        wrong_refusals.is_empty(),
        "the marked refusals do not name the part each request leads with:\n{}",
        wrong_refusals.join("\n")
    );
}

/// The full list of cases the Rust cannot match by design, and why.
///
/// Pinned two ways, because a list alone proves nothing: these are exactly the
/// cases the fixture marks, and every one of them must really differ - a mark
/// nothing differs on means the comparison that should show it has stopped
/// looking, which is how a mapping that hides a difference slips back in.
#[test]
fn the_rust_differs_marks_are_pinned() {
    const PINNED: &[(&str, &str)] = &[
        ("more-samplers-xtc-probability", DIFFERS_SAMPLERS),
        ("more-samplers-tfs", DIFFERS_SAMPLERS),
    ];
    let cases = corpus();
    let marked: Vec<(&str, &str)> = cases
        .iter()
        .filter_map(|case| {
            let name = case["name"].as_str()?;
            let mark = case["rust_differs"].as_str()?;
            Some((name, mark))
        })
        .collect();
    assert_eq!(marked, PINNED, "the cases the fixture marks rust_differs");
    for (name, mark) in PINNED {
        let case = cases
            .iter()
            .find(|case| case["name"].as_str() == Some(name))
            .unwrap_or_else(|| panic!("{name}: the pinned case is not in the corpus"));
        let diffs = differences(case);
        if *mark == DIFFERS_PART && !case["first_error"].is_null() && !first_error_is_the_part(case) {
            // F1: the Python refused this request for something else before it would
            // have reached the part, so the Rust must give that same error and the
            // part is never reached. The assertion here is the opposite of the one
            // below and just as sharp: nothing may differ, because a difference would
            // mean the Rust jumped ahead of the route's order to refuse the part -
            // which is what this case exists to catch.
            assert!(
                diffs.is_empty(),
                "{name}: the Rust must give the Python's first error, not the part's: {diffs:#?}"
            );
            continue;
        }
        assert!(
            !diffs.is_empty(),
            "{name}: marked rust_differs but nothing differs, so the comparison that should show it has stopped \
             looking"
        );
    }
}

/// The fixture, read once.
fn corpus() -> Vec<Value> {
    let corpus: Value =
        serde_json::from_str(include_str!("data/responses/request/translate.json")).expect("the fixture is JSON");
    corpus["cases"].as_array().expect("the fixture lists cases").clone()
}

/// A video part the Python keeps is a kind the comparison must know: every video
/// case's content canonicalises with its video, so dropping the kind would let the
/// part vanish and the case look like agreement.
#[test]
fn the_corpus_video_cases_keep_their_video_part() {
    let mut seen = 0;
    for case in corpus() {
        let name = case["name"].as_str().unwrap_or("?");
        for message in case["messages"].as_array().into_iter().flatten() {
            let Some(content) = message["content"].as_array() else {
                continue;
            };
            for part in content {
                if part.get("type").and_then(Value::as_str) != Some("video") {
                    continue;
                }
                seen += 1;
                let source = part["source"].as_str().unwrap_or("?");
                assert!(
                    canon_from_fixture(&message["content"]).contains(&Canon::Video(source.to_string())),
                    "{name}: the video part {source} did not survive the comparison"
                );
            }
        }
    }
    assert!(seen > 0, "the corpus must carry at least one video part");
}

/// A part kind the comparison does not know is a failure, not an empty list: a
/// kind that vanished would let a part the Rust cannot carry pass as agreement.
#[test]
#[should_panic(expected = "a part kind nothing compares")]
fn an_unknown_content_part_kind_fails_the_comparison() {
    canon_from_fixture(&json!([{"type": "audio", "audio": "x"}]));
}

/// An `input_file` named by URL is refused as the one with bytes is. It is not a
/// corpus case: outside a `sources()` context the Python answers a bare
/// `ValueError` - no param, no code, no status, no kind - whose text depends on
/// the server's own `--image-url-host` policy (`serve/api/documents.py` 84-91,
/// 125-127), so there is no stable golden to record for it.
#[test]
fn an_input_file_named_by_a_url_is_refused() {
    let error = refuses(json!({"input": [
        {"role": "user", "content": [{"type": "input_file", "file_url": "https://example.com/a.txt"}]},
    ]}));
    assert_eq!(error.message, REFUSAL_FILE);
    assert_eq!(error.param.as_deref(), Some("input[0].content[0]"));
    assert_eq!(error.code.as_deref(), Some("unsupported_parameter"));
}
