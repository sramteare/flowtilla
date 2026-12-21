//! Mutation-test hardening of `openai/request.rs` (task mut-m1): one test per
//! behaviour the surviving mutants of `crates/flowtilla-api/src/openai/request.rs`
//! broke, every value and refusal in the Python's own words (`serve/` @
//! 0db0a4faa, as the module's docs cite it). The mutants and the ones shown
//! equivalent are logged in `logs/mutants-a/equiv-m1.md`.

#![allow(clippy::doc_markdown, clippy::expect_used, clippy::unwrap_used)]

use flowtilla_api::openai::request::{
    chat_request, checked_n, checked_return_progress, logprobs_of, prompt_of, stop_of, stream_options_include_usage,
    ChatDefaults,
};
use flowtilla_engine::generate::{
    ChatMessage, ContentPart, GenRequest, Prompt, Role, Sampling, ToolCall, ToolChoice, ToolSpec,
};
use serde_json::{json, Map, Value};

// ---- helpers --------------------------------------------------------------------------------

/// The fields map of a JSON object body; anything else is empty (as in the
/// module's own tests).
fn obj(body: Value) -> Map<String, Value> {
    if let Value::Object(map) = body {
        map
    } else {
        Map::new()
    }
}

/// chat_request with the server's own defaults and `--gbnf-grammar` off,
/// panicking on a refusal the test does not want.
fn chat(body: Value) -> GenRequest {
    chat_with(body, &ChatDefaults::default(), false)
}

/// chat_request with these defaults and the gbnf option, panicking on a refusal
/// the test does not want.
fn chat_with(body: Value, defaults: &ChatDefaults, gbnf_grammar: bool) -> GenRequest {
    match chat_request(&obj(body), None, defaults, gbnf_grammar) {
        Ok(req) => req,
        Err(e) => panic!("the request must translate: {e}"),
    }
}

/// chat_request's refusal, panicking when the request is answered instead.
fn refusal(body: Value) -> String {
    refusal_with(body, &ChatDefaults::default(), false)
}

/// chat_request's refusal with these defaults and the gbnf option, panicking
/// when the request is answered instead.
fn refusal_with(body: Value, defaults: &ChatDefaults, gbnf_grammar: bool) -> String {
    match chat_request(&obj(body), None, defaults, gbnf_grammar) {
        Err(e) => e,
        Ok(_) => panic!("the request must be refused"),
    }
}

/// The conversation the engine got.
fn request_messages(req: &GenRequest) -> &[ChatMessage] {
    match &req.input {
        Prompt::Messages(messages) => messages,
        Prompt::Text(_) | Prompt::Tokens(_) => panic!("expected messages, got {:?}", req.input),
    }
}

/// The grammar back as JSON (`GenRequest::grammar` carries the compact JSON).
fn grammar_value(req: &GenRequest) -> Value {
    let text = req.grammar.as_deref().expect("the request carries a grammar");
    serde_json::from_str(text).expect("the grammar is compact JSON")
}

/// The tools grammar one plain tool `f` asks for.
/// Python: `_as_function`/`grammar_spec` (serve/api/grammar.py 28-31, 49, serve/frontend.py 716-717) - no description in, no description key out.
fn tools_grammar_one() -> Value {
    json!({
        "kind": "tools",
        "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}],
        "tool_choice": "auto",
    })
}

// ---- the prompt text (message_text / part_text / prompt_of) ----------------------------------------------------

/// Python: `_text_of` (serve/frontend.py 85-91) - a string content is its own
/// text, and `prompt_of` is the messages' text in order.
#[test]
fn prompt_text_is_the_messages_content_text() {
    let messages = [json!({"role": "user", "content": "hi"})];
    assert_eq!(prompt_of(&messages), "hi");
}

/// Python: `_text_of`'s per-part rule - a `text` or `input_text` part (or a part
/// with no type) carries its `text`, joined in order.
#[test]
fn prompt_text_joins_text_parts() {
    let messages = [json!({"role": "user", "content": [{"type": "text", "text": "hi"}]})];
    assert_eq!(prompt_of(&messages), "hi");
    let messages = [json!({
        "role": "user",
        "content": [{"type": "input_text", "text": "a"}, {"type": "text", "text": "b"}],
    })];
    assert_eq!(prompt_of(&messages), "ab");
}

/// Python: `_text_of` - every other part type (an image, a video) carries no
/// text on the text-only path (serve/frontend.py 218-230 is the image path).
#[test]
fn prompt_text_skips_other_part_types() {
    let messages = [json!({"role": "user", "content": [{"type": "image_url", "text": "x"}]})];
    assert_eq!(prompt_of(&messages), "");
}

// ---- the checked words (checked_n / stream_options / return_progress / stop / logprobs) -------

/// Python: `checked_n` (serve/api/openai.py 26-31) - anything but 1 (or absent
/// or null) is a 400.
#[test]
fn only_one_choice_per_request() {
    assert_eq!(checked_n(&obj(json!({"n": 1}))), Ok(()));
    assert_eq!(checked_n(&obj(json!({}))), Ok(()));
    assert_eq!(
        checked_n(&obj(json!({"n": 2}))),
        Err("n: only 1 choice per request, not 2".to_string())
    );
}

/// Python: `checked_stream_options` (serve/api/openai.py 34-49) - the flag ends
/// a stream with the usage chunk only when the request streams.
#[test]
fn stream_options_usage_needs_a_stream() {
    assert_eq!(
        stream_options_include_usage(&obj(json!({"stream_options": {"include_usage": true}}))),
        Ok(false)
    );
    assert_eq!(
        stream_options_include_usage(&obj(json!({"stream": true, "stream_options": {"include_usage": true}}))),
        Ok(true)
    );
}

/// Python: `checked_return_progress` (serve/api/openai.py 17-23) - anything but
/// a boolean is a 400; a boolean is fine.
#[test]
fn return_progress_must_be_a_boolean() {
    assert_eq!(checked_return_progress(&obj(json!({"return_progress": true}))), Ok(()));
    assert_eq!(
        checked_return_progress(&obj(json!({"return_progress": "yes"}))),
        Err("return_progress: expected a boolean, not 'yes'".to_string())
    );
}

/// Python: `stop_strings` (serve/util/text.py 79-95) - a string or a list of
/// strings, empties dropped, at most four.
#[test]
fn stop_strings_are_taken_and_limited() {
    assert_eq!(stop_of(&obj(json!({"stop": "abc"}))), Ok(vec!["abc".to_string()]));
    assert_eq!(
        stop_of(&obj(json!({"stop": ["a", "b", "c", "d"]}))),
        Ok(vec!["a".to_string(), "b".to_string(), "c".to_string(), "d".to_string()])
    );
    assert_eq!(
        stop_of(&obj(json!({"stop": ["a", "b", "c", "d", "e"]}))),
        Err("stop takes at most 4 strings".to_string())
    );
    assert_eq!(stop_of(&obj(json!({"stop": ["", "a"]}))), Ok(vec!["a".to_string()]));
}

/// Python: `logprobs.checked` (serve/api/logprobs.py 18-28) - `logprobs: true`
/// alone asks for the token's own logprob (`Some(0)`); `top_logprobs` needs it
/// and is an integer from 0 to 20.
#[test]
fn the_logprobs_ask() {
    assert_eq!(logprobs_of(&obj(json!({"logprobs": true}))), Ok(Some(0)));
    assert_eq!(
        logprobs_of(&obj(json!({"logprobs": true, "top_logprobs": 5}))),
        Ok(Some(5))
    );
    assert_eq!(
        logprobs_of(&obj(json!({"logprobs": true, "top_logprobs": 50}))),
        Err("top_logprobs: an integer from 0 to 20".to_string())
    );
    assert_eq!(
        logprobs_of(&obj(json!({"top_logprobs": 5}))),
        Err("top_logprobs: requires logprobs to be true".to_string())
    );
    assert_eq!(logprobs_of(&obj(json!({}))), Ok(None));
}

// ---- the messages (messages_to_chat) --------------------------------------------------------------------------------

/// Python: `_late_system_to_user` (serve/frontend.py 548-551) - a system turn
/// after the first becomes a user turn in place; every other role keeps its
/// place.
#[test]
fn roles_keep_their_order_and_a_late_system_becomes_user() {
    let req = chat(json!({"messages": [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "a"},
        {"role": "tool", "content": "t", "tool_call_id": "c1"},
    ]}));
    let roles: Vec<Role> = request_messages(&req).iter().map(|m| m.role).collect();
    assert_eq!(roles, vec![Role::System, Role::User, Role::Assistant, Role::Tool]);

    let req = chat(json!({"messages": [
        {"role": "user", "content": "u"},
        {"role": "system", "content": "s"},
    ]}));
    let roles: Vec<Role> = request_messages(&req).iter().map(|m| m.role).collect();
    assert_eq!(roles, vec![Role::User, Role::User]);
}

/// Python: `openai_to_messages` (serve/frontend.py 686-695) - `reasoning_content`
/// is a string or a 400; null and absent are nothing to check. A non-empty string
/// is stored on the turn (`if rc:`, TR1), a null stores nothing, and a turn that
/// passes keeps its role and its content parts as sent.
#[test]
fn reasoning_content_must_be_a_string_or_nothing() {
    for (reasoning, stored) in [(json!("x"), Some("x".to_string())), (Value::Null, None)] {
        let req = chat(json!({"messages": [
            {"role": "user", "content": "hi", "reasoning_content": reasoning}
        ]}));
        let messages = request_messages(&req);
        assert_eq!(messages.len(), 1, "{reasoning}");
        assert_eq!(messages[0].role, Role::User, "{reasoning}");
        assert_eq!(
            messages[0].content,
            vec![ContentPart::Text("hi".to_string())],
            "{reasoning}"
        );
        assert_eq!(messages[0].reasoning_content, stored, "{reasoning}");
    }
    assert_eq!(
        refusal(json!({"messages": [{"role": "user", "content": "hi", "reasoning_content": 5}]})),
        "reasoning_content must be a string".to_string()
    );
}

/// Python: `_call_id` (serve/frontend.py 683-684) - a tool turn's call id; every
/// other turn carries none, whatever it was sent.
#[test]
fn only_a_tool_turn_carries_its_call_id() {
    let req = chat(json!({"messages": [
        {"role": "assistant", "content": "a", "tool_call_id": "no"},
        {"role": "tool", "content": "t", "tool_call_id": "c1"},
    ]}));
    let messages = request_messages(&req);
    assert_eq!(messages[0].tool_call_id, None);
    assert_eq!(messages[1].tool_call_id.as_deref(), Some("c1"));
}

// ---- the content parts (is_image_part / is_text_part / image_source) ------------------------------------------

/// Python: `_image_source` (serve/frontend.py 158-168) - the `OpenAI` `image_url`
/// (a string, or an object with a `url`) and the Anthropic `image` part's source
/// (a base64 source is a `data:` URL, else its `url` or `path`).
#[test]
fn image_parts_carry_their_source() {
    let req = chat(json!({"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": "http://x/y.png"},
        {"type": "image_url", "image_url": {"url": "http://x/z.png"}},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}},
        {"type": "image", "source": {"type": "url", "url": "http://x/w.png"}},
        {"type": "image", "source": {"path": "/tmp/v.png"}},
    ]}]}));
    assert_eq!(
        request_messages(&req)[0].content,
        vec![
            ContentPart::Image {
                url: "http://x/y.png".to_string()
            },
            ContentPart::Image {
                url: "http://x/z.png".to_string()
            },
            ContentPart::Image {
                url: "data:image/png;base64,AA==".to_string()
            },
            ContentPart::Image {
                url: "http://x/w.png".to_string()
            },
            ContentPart::Image {
                url: "/tmp/v.png".to_string()
            },
        ]
    );
}

/// Python: `_parts_of` - a video part becomes a `_video_item` (basalt @
/// 0db0a4faa `serve/frontend.py` 216-241): its source and the `fps`/`max_frames`
/// the part asks for, here neither, carried as [`ContentPart::Video`].
#[test]
fn video_parts_carry_a_video_part() {
    let req = chat(json!({"messages": [{"role": "user", "content": [
        {"type": "video_url", "video_url": "http://v/x.mp4"},
    ]}]}));
    assert_eq!(
        request_messages(&req)[0].content,
        vec![ContentPart::Video {
            url: "http://v/x.mp4".to_string(),
            fps: None,
            max_frames: None,
        }]
    );
}

/// Python: `_text_of` - `input_text` is a text part's type too.
#[test]
fn input_text_parts_are_text() {
    let req = chat(json!({"messages": [{"role": "user", "content": [
        {"type": "input_text", "text": "hi"},
    ]}]}));
    assert_eq!(
        request_messages(&req)[0].content,
        vec![ContentPart::Text("hi".to_string())]
    );
}

/// TR3: several text parts stay separate parts through the translation. Python's
/// `_text_of` answers a `TextParts` - the joined string carrying `.parts`
/// (basalt @ 0db0a4faa `serve/frontend.py` 86-102) - and the Qwen4 encoder
/// tokenizes each part on its own (`serve/models/qwen4.py` 41-42), so the
/// translator keeps one [`ContentPart::Text`] per text part instead of joining them
/// into the one string. The engine's Qwen4 render then keeps the parts and tokenizes
/// per part (flowtilla-engine `basalt_le4_render_route.rs` pins that against the
/// golden `openai-content_text_parts`); the Jinja kind is the one place the joined
/// string is what the template reads. A join here would collapse the two parts into a
/// single text and fail this test.
#[test]
fn several_text_parts_stay_separate_parts() {
    let req = chat(json!({"messages": [{"role": "user", "content": [
        {"type": "text", "text": "Be brief."},
        {"type": "text", "text": " Then answer."},
    ]}]}));
    assert_eq!(
        request_messages(&req)[0].content,
        vec![
            ContentPart::Text("Be brief.".to_string()),
            ContentPart::Text(" Then answer.".to_string()),
        ],
        "each text part is its own ContentPart::Text, not one joined string"
    );
}

/// TR4: the `OpenAI` route reads `developer` as `system`, where Python itself maps
/// it (basalt @ 0db0a4faa `serve/frontend.py` 685-686: `if role == "developer":
/// role = "system"`), so the mapping stays - unlike the Anthropic route, which keeps
/// the `developer` word (`serve/frontend.py` 781-783, pinned by
/// `anthropic_ld1_request.rs`). The golden `images_corpus.jsonl`'s
/// `chat-image-in-leading-developer` records Python answering this role as `system`.
/// The read-as-system turn is then a system turn for the late-system demotion
/// (`_late_system_to_user`, `serve/frontend.py` 548-551): one after the first
/// becomes a user turn in place.
#[test]
fn a_developer_message_is_read_as_a_system() {
    // A leading developer is the system turn it is read as.
    let req = chat(json!({"messages": [
        {"role": "developer", "content": "You are terse."},
        {"role": "user", "content": "hi"},
    ]}));
    assert_eq!(
        request_messages(&req)[0].role,
        Role::System,
        "developer is a system message on this route (frontend.py 685-686)"
    );
    // A developer after the first is a late system, so the demotion turns it into a
    // user turn in place.
    let req = chat(json!({"messages": [
        {"role": "user", "content": "hi"},
        {"role": "developer", "content": "late"},
    ]}));
    assert_eq!(
        request_messages(&req)[1].role,
        Role::User,
        "a late developer is a late system, demoted to user (frontend.py 548-551)"
    );
}

// ---- the tools (tool_calls_of / tools_of / py_type_name) ----------------------------------------------------------

/// Python: `openai_to_messages`'s tool calls (serve/frontend.py 684-700 with
/// `_checked_tool_call` 654-666) - a list of objects, each a function with a
/// string name and arguments as JSON text (a missing one is `{}`, a missing id
/// empty).
#[test]
fn assistant_tool_calls_are_taken() {
    let req = chat(
        json!({"messages": [{"role": "assistant", "content": "a", "tool_calls": [
            {"id": "c1", "function": {"name": "f", "arguments": "{\"x\": 1}"}},
            {"function": {"name": "g"}},
        ]}]}),
    );
    assert_eq!(
        request_messages(&req)[0].tool_calls,
        vec![
            ToolCall {
                id: "c1".to_string(),
                name: "f".to_string(),
                arguments: "{\"x\": 1}".to_string()
            },
            ToolCall {
                id: String::new(),
                name: "g".to_string(),
                arguments: "{}".to_string()
            },
        ]
    );
    assert_eq!(
        refusal(
            json!({"messages": [{"role": "assistant", "content": "a", "tool_calls": [
                {"function": {"name": ""}},
            ]}]})
        ),
        "each tool call must have a string name".to_string()
    );
}

/// Python: `_tool_list` (serve/frontend.py 701-702 with 607-628) - the wrapped
/// `{"type": "function", "function": {...}}` form, with name, description and
/// the parameters schema as JSON.
#[test]
fn tools_are_taken_as_offered() {
    let req = chat(json!({"tools": [
        {"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object"}}},
    ]}));
    assert_eq!(
        req.tools,
        vec![ToolSpec {
            description: Some("d".to_string()),
            ..ToolSpec::new("f".to_string(), "{\"type\":\"object\"}".to_string())
        }]
    );
}

/// Python: `type(...).__name__` in the checker's message (serve/frontend.py
/// 620-628): a whole number is `int`, a float is `float`.
#[test]
fn tool_parameters_name_their_python_type() {
    assert_eq!(
        refusal(json!({"tools": [{"type": "function", "function": {"name": "f", "parameters": 5}}]})),
        "tools[0] (f): \"parameters\" must be an object (the JSON schema of its parameters), not int".to_string()
    );
    assert_eq!(
        refusal(json!({"tools": [{"type": "function", "function": {"name": "f", "parameters": 1.5}}]})),
        "tools[0] (f): \"parameters\" must be an object (the JSON schema of its parameters), not float".to_string()
    );
}

// ---- the tool choice (tool_choice_of / tool_choice_kind / kind_box / truncate_json) --------------------

/// Python: `tool_choice_of`/`forced_call` (serve/frontend.py 970-1014) - "auto"
/// and "required" are the closed words; required needs at least one tool.
#[test]
fn tool_choice_auto_and_required() {
    let req = chat(json!({
        "tools": [{"type": "function", "function": {"name": "f"}}],
        "tool_choice": "auto",
    }));
    assert_eq!(req.tool_choice, ToolChoice::Auto);
    let req = chat(json!({
        "tools": [{"type": "function", "function": {"name": "f"}}],
        "tool_choice": "required",
    }));
    assert_eq!(req.tool_choice, ToolChoice::Required);
    assert_eq!(
        refusal(json!({"tool_choice": "required"})),
        "tool_choice: required needs at least one tool in the request".to_string()
    );
}

/// Python: `tool_choice_of` - Anthropic's `{"type": "none"}` and `{"type":
/// "any"}` shapes; "none" offers no tools.
#[test]
fn tool_choice_object_forms() {
    let req = chat(json!({
        "tools": [{"type": "function", "function": {"name": "f"}}],
        "tool_choice": {"type": "none"},
    }));
    assert_eq!(req.tool_choice, ToolChoice::None);
    assert_eq!(req.tools, Vec::new());
    let req = chat(json!({
        "tools": [{"type": "function", "function": {"name": "f"}}],
        "tool_choice": {"type": "any"},
    }));
    assert_eq!(req.tool_choice, ToolChoice::Required);
}

/// Python: `tool_choice_of` (serve/frontend.py 993-996) - a namespace makes the
/// named tool `space.name`.
#[test]
fn a_namespaced_choice_names_the_full_tool() {
    assert_eq!(
        refusal(json!({
            "tools": [{"type": "function", "function": {"name": "f"}}],
            "tool_choice": {"type": "function", "function": {"name": "f"}, "namespace": "ns"},
        })),
        "tool_choice: the request has no tool named 'ns.f'".to_string()
    );
}

/// Python: `tool_choice_of`'s refusal (serve/frontend.py 996) - the value as
/// JSON, cut to 120 characters.
#[test]
fn an_unsupported_tool_choice_is_named_as_json() {
    assert_eq!(
        refusal(json!({"tool_choice": 42})),
        "tool_choice: unsupported value 42; use auto, none, required (Anthropic: any) or a named tool".to_string()
    );
    // the 120-character cut lands inside the quoted JSON (Python's
    // `json.dumps(value)[:120]` cuts the same way): the opening quote and 119
    // characters, no closing one.
    let err = refusal(json!({"tool_choice": "x".repeat(200)}));
    assert_eq!(
        err,
        format!(
            "tool_choice: unsupported value \"{}; use auto, none, required (Anthropic: any) or a named tool",
            "x".repeat(119)
        )
    );
}

// ---- the response format and the grammar (check_format / check_refs / require_grammar / grammar) ------

/// Python: `check_format` (serve/api/structured.py 5-39) - a json_schema
/// response format needs a name, a boolean strict and an object root.
#[test]
fn json_schema_response_format_is_checked() {
    let req = chat(json!({"response_format": {
        "type": "json_schema",
        "json_schema": {"name": "s", "strict": true, "schema": {"type": "object"}},
    }}));
    assert_eq!(
        grammar_value(&req),
        json!({"kind": "json_schema", "schema": {"type": "object"}})
    );
    assert_eq!(
        refusal(json!({"response_format": {"type": "json_schema", "json_schema": {
            "name": "s", "strict": "yes", "schema": {"type": "object"},
        }}})),
        "response_format.json_schema.strict must be boolean".to_string()
    );
    assert_eq!(
        refusal(json!({"response_format": {"type": "json_schema", "json_schema": {
            "name": "s", "schema": {"type": "string"},
        }}})),
        "response_format schema must have type object at its root".to_string()
    );
}

/// Python: `check_refs` (serve/api/structured.py 29-38) - every `$ref` in the
/// schema is a local reference.
#[test]
fn schema_references_must_be_local() {
    let schema = json!({"type": "object", "properties": {"a": {"$ref": "#/$defs/x"}}});
    let req = chat(json!({"response_format": {
        "type": "json_schema",
        "json_schema": {"name": "s", "schema": schema.clone()},
    }}));
    assert_eq!(grammar_value(&req), json!({"kind": "json_schema", "schema": schema}));
    assert_eq!(
        refusal(json!({"response_format": {"type": "json_schema", "json_schema": {
            "name": "s",
            "schema": {"type": "object", "$ref": "http://x/schema"},
        }}})),
        "response_format supports only local schema references (#...)".to_string()
    );
}

/// Python: `require_grammar` (serve/service.py 681-685 with serve/api/grammar.py
/// 61-64) - a JSON response format the engine would not enforce is refused; a
/// strict schema forces the grammar even with `--no-grammar`.
#[test]
fn a_json_format_needs_the_grammar_or_strict() {
    let no_grammar = ChatDefaults {
        grammar: false,
        ..ChatDefaults::default()
    };
    assert_eq!(
        refusal_with(json!({"response_format": {"type": "json_object"}}), &no_grammar, false),
        "response_format json_schema and json_object (structured output) need grammar enabled \
         on this server; start it without --no-grammar, or send strict: true"
            .to_string()
    );
    let req = chat(json!({"response_format": {"type": "json_object"}}));
    assert_eq!(grammar_value(&req), json!({"kind": "json_object"}));
    let req = chat_with(
        json!({"response_format": {
            "type": "json_schema",
            "json_schema": {"name": "s", "strict": true, "schema": {"type": "object"}},
        }}),
        &no_grammar,
        false,
    );
    assert_eq!(
        grammar_value(&req),
        json!({"kind": "json_schema", "schema": {"type": "object"}})
    );
}

/// Python: `_explicit_grammar` (serve/handler.py 1331-1340) - the request's own
/// grammar wins, as the compact JSON the engine takes.
#[test]
fn the_requests_own_grammar_wins() {
    let req = chat_with(json!({"grammar": "root <- x"}), &ChatDefaults::default(), true);
    assert_eq!(grammar_value(&req), json!({"kind": "gbnf", "bnf": "root <- x"}));
}

/// Python: `_explicit_grammar` - a request cannot hold tools and a grammar of
/// its own.
#[test]
fn grammar_and_tools_refuse_together() {
    assert_eq!(
        refusal_with(
            json!({"grammar": "root <- x", "tools": [{"type": "function", "function": {"name": "f"}}]}),
            &ChatDefaults::default(),
            true,
        ),
        "grammar, grammar_schema: a request cannot hold both tools and a grammar".to_string()
    );
}

/// Python: `_request_grammar` (serve/handler.py 1254-1258) - a null field is the
/// absent case.
#[test]
fn a_null_grammar_schema_is_no_grammar() {
    let req = chat_with(json!({"grammar_schema": null}), &ChatDefaults::default(), true);
    assert_eq!(req.grammar, None);
}

/// Python: `grammar_spec` (serve/api/grammar.py 34-58) - offered tools ask for
/// the tools grammar under tool_choice auto.
#[test]
fn tools_ask_for_a_tools_grammar() {
    let req = chat(json!({"tools": [{"type": "function", "function": {"name": "f"}}]}));
    let mut expected = tools_grammar_one();
    expected["tools"][0]["function"]["parameters"]["additionalProperties"] = json!(true);
    // `chat_params_missing` in grammar_open/cases.json.
    assert_eq!(grammar_value(&req), expected);
}

/// Python: `grammar_spec`'s `_strict` (serve/api/grammar.py 19-25, 52-58) - a
/// tool with `strict: true` forces the tools grammar even with `--no-grammar`.
#[test]
fn strict_tools_force_the_tools_grammar() {
    let no_grammar = ChatDefaults {
        grammar: false,
        ..ChatDefaults::default()
    };
    let req = chat_with(
        json!({"tools": [{"type": "function", "function": {"name": "f", "strict": true}}]}),
        &no_grammar,
        false,
    );
    let mut expected = tools_grammar_one();
    expected["tools"][0]["function"]["strict"] = json!(true);
    // `chat_strict_true` in grammar_open/cases.json.
    assert_eq!(grammar_value(&req), expected);
}

/// Python: `grammar_spec` (serve/api/grammar.py 52-58) - without `--grammar` and
/// without strict, offered tools ask for no grammar.
#[test]
fn tools_without_strict_and_grammar_off_ask_for_no_grammar() {
    let no_grammar = ChatDefaults {
        grammar: false,
        ..ChatDefaults::default()
    };
    let req = chat_with(
        json!({"tools": [{"type": "function", "function": {"name": "f"}}]}),
        &no_grammar,
        false,
    );
    assert_eq!(req.grammar, None);
}

/// Python: `grammar_spec` (serve/api/grammar.py 47-49) - a JSON format with tools
/// under tool_choice auto holds the answer to tool calls or the JSON value.
#[test]
fn a_json_format_with_tools_merges_the_answer() {
    let req = chat(json!({
        "response_format": {"type": "json_object"},
        "tools": [{"type": "function", "function": {"name": "f"}}],
    }));
    // `chat_params_missing` in grammar_open/cases.json.
    assert_eq!(
        grammar_value(&req),
        json!({
            "kind": "json_object",
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {"additionalProperties": true}}}],
        })
    );
}

// ---- the sampling words (sampling_of / number_field / whole_field / number / mirostat) --------------

/// Python: `checked_sampling` (serve/config.py 574-597) - the request's named
/// words reach the engine as sent.
#[test]
fn a_named_sampling_word_reaches_the_request() {
    let req = chat(json!({"temperature": 0.7}));
    assert_eq!(req.sampling.temperature, Some(0.7));
}

/// Python: `checked_sampling` - a temperature below zero is the 400.
#[test]
fn a_negative_temperature_is_refused() {
    assert_eq!(
        refusal(json!({"temperature": -1})),
        "temperature: expected a number >= 0 (0 = greedy), not -1".to_string()
    );
}

/// Python: `checked_sampling` - `top_p` is above zero and at most one.
#[test]
fn top_p_is_above_zero_and_at_most_one() {
    assert_eq!(
        refusal(json!({"top_p": 0})),
        "top_p: expected 0 < top_p <= 1, not 0".to_string()
    );
    let req = chat(json!({"top_p": 0.5}));
    assert_eq!(req.sampling.top_p, Some(0.5));
}

/// Python: `checked_sampling` - `top_k` is an integer >= -1 (0 or -1: off).
#[test]
fn top_k_takes_zero_and_minus_one() {
    let req = chat(json!({"top_k": 0}));
    assert_eq!(req.sampling.top_k, Some(0));
    let req = chat(json!({"top_k": -1}));
    assert_eq!(req.sampling.top_k, Some(-1));
    let req = chat(json!({"top_k": 5}));
    assert_eq!(req.sampling.top_k, Some(5));
    assert_eq!(
        refusal(json!({"top_k": -2})),
        "top_k: expected an integer >= 0 (0 or -1 = off: every token), not -2".to_string()
    );
}

/// Python: `checked_sampling` - the repetition penalty is a number above zero.
#[test]
fn repetition_penalty_must_be_above_zero() {
    assert_eq!(
        refusal(json!({"repetition_penalty": 0})),
        "repetition_penalty: expected a number > 0 (1 = off), not 0".to_string()
    );
    assert_eq!(
        refusal(json!({"repetition_penalty": -1})),
        "repetition_penalty: expected a number > 0 (1 = off), not -1".to_string()
    );
    let req = chat(json!({"repetition_penalty": 1.5}));
    assert_eq!(req.sampling.repeat_penalty, Some(1.5));
}

/// Python: `checked_sampling` (serve/config.py 585-587) - mirostat above zero is
/// refused with Python's one text, which names no value; 0, a negative and null
/// pass.
#[test]
fn mirostat_above_zero_is_refused() {
    assert_eq!(
        refusal(json!({"mirostat": 1})),
        "mirostat: not supported (its state spans the reply, which the speculative windows cannot \
         follow); use top_k/top_p/min_p or the horde list filters"
            .to_string()
    );
    let req = chat(json!({"mirostat": 0, "temperature": 0.3}));
    assert_eq!(req.sampling.temperature, Some(0.3));
    let req = chat(json!({"mirostat": -1, "temperature": 0.3}));
    assert_eq!(req.sampling.temperature, Some(0.3));
    let req = chat(json!({"mirostat": null, "temperature": 0.3}));
    assert_eq!(req.sampling.temperature, Some(0.3));
}

/// Python: `_num` (serve/config.py 511-516) is true for any `int`, so a JSON
/// integer past `i64` is a number: `temperature` takes `18446744073709551615`,
/// the float `float(v)` reads of it (2**64). The port read an `i64` or an `f64`
/// and refused it, which is the bug `number`'s `u64` arm closes.
#[test]
fn a_temperature_beyond_i64_is_a_number() {
    let huge = serde_json::from_str::<Value>("18446744073709551615").expect("a u64");
    let req = chat(json!({"temperature": huge}));
    assert_eq!(req.sampling.temperature, Some(1.844_674_407_370_955_2e19));
}

// ---- the server's sampling defaults (with_defaults) ---------------------------------------------------------

/// Python: `Service.with_defaults` (serve/service.py 344-354) - the server's
/// sampling defaults fill what the request leaves out.
#[test]
fn server_defaults_fill_what_the_request_leaves_out() {
    let defaults = ChatDefaults {
        sampling: Sampling {
            temperature: Some(0.9),
            ..Sampling::default()
        },
        ..ChatDefaults::default()
    };
    let req = chat_with(json!({}), &defaults, false);
    assert_eq!(req.sampling.temperature, Some(0.9));
}

/// Python: `Service.with_defaults`'s `GREEDY_DROPS` (serve/service.py 64,
/// 375-378) - a greedy request (temperature 0) takes no default penalty; its own
/// values still win.
#[test]
fn a_greedy_request_drops_the_default_penalties() {
    let defaults = ChatDefaults {
        sampling: Sampling {
            presence_penalty: Some(1.0),
            ..Sampling::default()
        },
        ..ChatDefaults::default()
    };
    let req = chat_with(json!({"temperature": 0.7}), &defaults, false);
    assert_eq!(req.sampling.presence_penalty, Some(1.0));
    let req = chat_with(json!({"temperature": 0}), &defaults, false);
    assert_eq!(req.sampling.presence_penalty, None);
}

/// Python: `Service.with_defaults` - the request's own logit bias wins; the
/// server's stands where the request names none.
#[test]
fn the_requests_logit_bias_wins() {
    let defaults = ChatDefaults {
        sampling: Sampling {
            logit_bias: vec![(5, 2.0)],
            ..Sampling::default()
        },
        ..ChatDefaults::default()
    };
    let req = chat_with(json!({"logit_bias": {"7": 1.0}}), &defaults, false);
    assert_eq!(req.sampling.logit_bias, vec![(7, 1.0)]);
    let req = chat_with(json!({}), &defaults, false);
    assert_eq!(req.sampling.logit_bias, vec![(5, 2.0)]);
}

// ---- the logit bias (logit_bias_of) ---------------------------------------------------------------------------------

/// Python: `logit_bias.normalize` (serve/api/logit_bias.py 11-40) - ids are
/// non-negative whole numbers within the vocabulary's bound, biases -100..100,
/// sorted by id; a null map is no bias. An id is the key's digits and nothing
/// else (20-22: `[0-9]+` then `int(key)`), so a leading zero is a zero and
/// `"007"` is token 7, while a sign is no id at all.
#[test]
fn logit_bias_ids_and_biases_are_checked() {
    let req = chat(json!({"logit_bias": {"7": 3.5, "2": -2.5}}));
    assert_eq!(req.sampling.logit_bias, vec![(2, -2.5), (7, 3.5)]);
    let req = chat(json!({"logit_bias": {"007": 1.0}}));
    assert_eq!(req.sampling.logit_bias, vec![(7, 1.0)]);
    assert_eq!(
        refusal(json!({"logit_bias": {"+7": 1.0}})),
        "logit_bias: '+7' is not a token id (a non-negative whole number)".to_string()
    );
    assert_eq!(
        refusal(json!({"logit_bias": {"2147483648": 1.0}})),
        "logit_bias: token id 2147483648 is outside the model's vocabulary".to_string()
    );
    assert_eq!(
        refusal(json!({"logit_bias": {"7": 200.0}})),
        "logit_bias: the bias of token 7 must be a number from -100 to 100".to_string()
    );
    assert_eq!(
        refusal(json!({"logit_bias": 5})),
        "logit_bias: expected an object mapping token ids to biases".to_string()
    );
    let req = chat(json!({"logit_bias": null}));
    assert_eq!(req.sampling.logit_bias, Vec::new());
}

// ---- the reasoning words (reasoning_of / effort_kind / llama_budget / budget_tokens) ------------------

/// Python: `openai_to_messages` (serve/frontend.py 719-720) - `reasoning.effort`
/// is the request's effort.
#[test]
fn the_reasoning_object_carries_an_effort() {
    let req = chat(json!({"reasoning": {"effort": "high"}}));
    assert_eq!(req.reasoning.effort.as_deref(), Some("high"));
}

/// Python: `openai_to_messages` (serve/frontend.py 727-728) - the template's
/// `reasoning_effort` updates the kwargs.
#[test]
fn the_template_effort_is_read() {
    let req = chat(json!({"chat_template_kwargs": {"reasoning_effort": "high"}}));
    assert_eq!(req.reasoning.effort.as_deref(), Some("high"));
}

/// Python: `openai_to_messages` (serve/frontend.py 721-735) - an off switch from
/// any field beats the server's default effort.
#[test]
fn an_off_switch_beats_the_server_effort() {
    let defaults = ChatDefaults {
        reasoning_effort: Some("high".to_string()),
        ..ChatDefaults::default()
    };
    let req = chat_with(json!({"enable_thinking": false}), &defaults, false);
    assert_eq!(req.reasoning.effort, None);
    let req = chat_with(json!({"chat_template_kwargs": {"thinking": false}}), &defaults, false);
    assert_eq!(req.reasoning.effort, None);
}

/// Python: `effort_kwargs` (serve/frontend.py 104-116) - the EFFORT words, the
/// numeric dialect levels (1..100) and the unknown-value 400.
#[test]
fn effort_words_map_to_levels() {
    for (word, level) in [
        ("minimal", "minimal"),
        ("low", "low"),
        ("medium", "medium"),
        ("high", "high"),
        ("xhigh", "max"),
        ("max", "max"),
        ("maximum", "max"),
        ("50", "50"),
    ] {
        let req = chat(json!({"reasoning_effort": word}));
        assert_eq!(req.reasoning.effort.as_deref(), Some(level), "{word} must name {level}");
    }
    assert_eq!(
        refusal(json!({"reasoning_effort": "bogus"})),
        "unknown reasoning effort 'bogus': use none, low, medium, high or max".to_string()
    );
}

/// Python: `Service.reasoning_budget` (serve/service.py 345-366) - the thinking
/// budget in tokens, Anthropic's `thinking.budget_tokens` coming last. Python
/// returns `None` for 0 or less and `ReasoningSpec::budget_tokens` keeps that as
/// the explicit opt-out `Some(0)`, which does not fall back to the server's
/// default (LA7's change on phase 1).
#[test]
fn thinking_budgets_are_read() {
    let req = chat(json!({"reasoning_budget_tokens": 1000}));
    assert_eq!(req.reasoning.budget_tokens, Some(1000));
    let req = chat(json!({"reasoning_budget_tokens": 0}));
    assert_eq!(req.reasoning.budget_tokens, Some(0));
    let req = chat(json!({"thinking": {"budget_tokens": 500}}));
    assert_eq!(req.reasoning.budget_tokens, Some(500));
    let req = chat(json!({"thinking": {"budget_tokens": 0}}));
    assert_eq!(req.reasoning.budget_tokens, Some(0));
}
