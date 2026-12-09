//! LD8 (lane D), the Anthropic half: the captured live `POST /v1/messages` request
//! shapes translate as the Python does.
//!
//! The bodies are the five redacted requests captured from real clients, copied
//! byte for byte into `tests/data/anthropic/live`; the expectations are
//! `tools/ld8_fixtures.py`'s recording of what the real Python translation of
//! basalt @ 0db0a4faa answers for each of them - the same steps
//! `tools/ld1_fixtures.py` records for the golden corpus, run through the very
//! functions it imports (`ld1.record`), never re-implemented.
//!
//! The comparison is the one `anthropic_ld1_request.rs` makes for the corpus:
//! [`messages_request`] against the recorded first failing check, and against
//! the recorded conversation, tools, tool choice, cap, stop strings, logprobs
//! and reasoning when every check passes. A case the expectations mark
//! `rust_differs` is skipped and its name printed, as the corpus test skips it;
//! any other difference is a bug the test fails on.
//!
//! Translation only: the HTTP route, the template rendering and the engine run
//! belong to LD5 and LD6.

use flowtilla_api::anthropic::request::messages_request;
use flowtilla_api::openai::request::ChatDefaults;
use flowtilla_engine::generate::{
    ChatMessage, ContentPart, GenRequest, Prompt, ReasoningSpec, Role, ToolChoice, ToolSpec,
};
use serde_json::{json, Map, Value};

/// The captured request bodies, and the expectations beside them.
const LIVE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/anthropic/live");

/// The expectations file, which is not a captured request and never compared as one.
const EXPECTED: &str = "expected.json";

// ---- the recorded expectations -----------------------------------------------------------------

/// The captured request bodies of the live directory, by file stem - the file
/// name without its `.json` extension, which is the key the expectations are
/// written under; [`EXPECTED`] itself is not one of them.
fn live_files() -> Vec<String> {
    let entries =
        std::fs::read_dir(LIVE).unwrap_or_else(|error| panic!("the live directory must be readable: {error}"));
    let mut files: Vec<String> = entries
        .filter_map(Result::ok)
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| name != EXPECTED)
        .filter(|name| {
            std::path::Path::new(name)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
        })
        .map(|name| name.strip_suffix(".json").unwrap_or(&name).to_string())
        .collect();
    files.sort();
    files
}

/// The expectations file's `files` object: one recorded case per captured file.
fn expected_files() -> Map<String, Value> {
    let text = std::fs::read_to_string(format!("{LIVE}/{EXPECTED}"))
        .unwrap_or_else(|error| panic!("the expectations must be readable: {error}"));
    let parsed: Value =
        serde_json::from_str(&text).unwrap_or_else(|error| panic!("the expectations must be JSON: {error}"));
    parsed["files"]
        .as_object()
        .cloned()
        .unwrap_or_else(|| panic!("the expectations must hold a files object"))
}

// ---- helpers, the corpus test's own ------------------------------------------------------------

/// The body as the fields map the translation reads; a body that is not an object
/// is no body at all.
fn obj(body: Value) -> Map<String, Value> {
    if let Value::Object(map) = body {
        map
    } else {
        panic!("the body must be a JSON object, got: {body}")
    }
}

/// The conversation the engine got.
fn messages_of(request: &GenRequest) -> &Vec<ChatMessage> {
    match &request.input {
        Prompt::Messages(messages) => messages,
        Prompt::Text(_) | Prompt::Tokens(_) => panic!("the prompt must be the conversation"),
    }
}

/// One content part as the expectations record it.
fn part_json(part: &ContentPart) -> Value {
    match part {
        ContentPart::Text(text) => json!({"type": "text", "text": text}),
        ContentPart::Image { url } => json!({"type": "image", "url": url}),
    }
}

/// A [`Role`] in the Python's word.
fn role_word(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
}

/// The conversation as the expectations record it.
fn messages_json(messages: &[ChatMessage]) -> Value {
    Value::Array(
        messages
            .iter()
            .map(|message| {
                json!({
                    "role": role_word(message.role),
                    "content": Value::Array(message.content.iter().map(part_json).collect::<Vec<_>>()),
                    "tool_calls": Value::Array(message.tool_calls.iter().map(|call| json!({
                        "name": call.name,
                        // The expectations record the arguments as a mapping; the
                        // engine carries them as the JSON text of the same mapping.
                        "arguments": parsed(&call.arguments),
                        "id": call.id,
                    })).collect::<Vec<_>>()),
                    "tool_call_id": message.tool_call_id,
                })
            })
            .collect(),
    )
}

/// A JSON text the expectations compare as a value.
fn parsed(text: &str) -> Value {
    serde_json::from_str(text).unwrap_or_else(|error| panic!("the text must be JSON: {error}: {text}"))
}

/// The tools as the expectations record them; a [`ToolSpec`] with no description
/// is the empty string the Python's tool dict carries.
fn tools_json(tools: &[ToolSpec]) -> Value {
    Value::Array(
        tools
            .iter()
            .map(|tool| {
                json!({
                    "name": tool.name,
                    "description": tool.description.as_deref().unwrap_or(""),
                    "parameters": parsed(&tool.parameters_json),
                })
            })
            .collect(),
    )
}

/// A value with its object keys sorted, so a comparison never depends on the
/// order the two sides happened to write them in.
fn canonical(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            entries.sort_by_key(|(left, _)| *left);
            Value::Object(
                entries
                    .into_iter()
                    .map(|(key, value)| (key.clone(), canonical(value)))
                    .collect(),
            )
        }
        Value::Array(items) => Value::Array(items.iter().map(canonical).collect()),
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => value.clone(),
    }
}

/// The steps of basalt @ 0db0a4faa `serve/handler.py` 1591-1610 `_anthropic`
/// after `anthropic_to_messages`, in the order it runs them.
const STEPS: [&str; 8] = [
    "forced",
    "max_tokens",
    "format",
    "grammar",
    "budget",
    "sampling",
    "logprobs",
    "stop",
];

/// The first failing check's text of `_anthropic`, or `None` when every check
/// passes. `variant` names the `anthropic_to_messages` step ("on" or "off").
fn first_error(case: &Value, variant: &str) -> Option<String> {
    std::iter::once(variant)
        .chain(STEPS)
        .filter_map(|step| case[step].get("error"))
        .filter_map(Value::as_str)
        .map(str::to_string)
        .next()
}

/// The expectations' `--grammar` and `--reasoning-effort` for one case
/// (`ChatDefaults.grammar`, `ChatDefaults.reasoning_effort`).
fn defaults_of(case: &Value) -> ChatDefaults {
    ChatDefaults {
        grammar: case["grammar_on"].as_bool().unwrap_or(true),
        reasoning_effort: case["default_effort"].as_str().map(String::from),
        ..ChatDefaults::default()
    }
}

/// The reasoning the expectations' kwargs and budget name, mapped the way
/// `openai::request::reasoning_of` maps `enable_thinking: false` and
/// `reasoning_effort`: an off leaves the effort unset (P0a's [`ReasoningSpec`]
/// has no field of its own for the switch), and a level is the level.
fn expected_reasoning(case: &Value, variant: &str, defaults: &ChatDefaults) -> ReasoningSpec {
    let kwargs = &case[variant]["kwargs"];
    let off = kwargs.get("enable_thinking").and_then(Value::as_bool) == Some(false);
    let level = kwargs.get("reasoning_effort").map(|value| match value {
        Value::String(text) => text.clone(),
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::Array(_) | Value::Object(_) => value.to_string(),
    });
    ReasoningSpec {
        effort: if off {
            None
        } else {
            level.or_else(|| defaults.reasoning_effort.clone())
        },
        budget_tokens: case["budget"]["value"]
            .as_u64()
            .and_then(|tokens| u32::try_from(tokens).ok())
            .or_else(|| explicit_opt_out(&case["req"])),
        raw: false,
    }
}

/// A request that names a budget of 0 or less: `Service.reasoning_budget`
/// (basalt @ 0db0a4faa `serve/service.py` 371) answers `None` for it, and LC1's
/// `budget_tokens` answers the explicit opt-out `Some(0)` so the server default
/// is not read. The expectations record the Python's `None`; the words differ in
/// that one field.
fn explicit_opt_out(req: &Value) -> Option<u32> {
    for key in ["reasoning_budget_tokens", "thinking_budget_tokens", "reasoning_budget"] {
        if let Some(value) = req.get(key).filter(|value| !value.is_null()) {
            return non_positive(value);
        }
    }
    non_positive(
        req.get("thinking")?
            .as_object()?
            .get("budget_tokens")
            .filter(|v| !v.is_null())?,
    )
}

/// `Some(0)` for a budget value that is a whole number of 0 or less.
fn non_positive(value: &Value) -> Option<u32> {
    value.as_i64().filter(|whole| *whole <= 0).map(|_| 0)
}

/// The tools `forced_call` offered: the request's, or none for `"none"`.
fn offered_tools(case: &Value) -> Value {
    Value::Array(case["forced"]["value"]["tools"].as_array().cloned().unwrap_or_default())
}

/// The [`ToolChoice`] the expectations' `tool_choice_of` names.
fn expected_choice(case: &Value) -> ToolChoice {
    let choice = &case["choice"]["value"];
    let kind = choice["kind"]
        .as_str()
        .unwrap_or_else(|| panic!("the case must name a tool_choice kind"));
    match kind {
        "auto" => ToolChoice::Auto,
        "none" => ToolChoice::None,
        "required" => ToolChoice::Required,
        "named" => ToolChoice::Named(choice["name"].as_str().unwrap_or("").to_string()),
        other => panic!("unknown tool_choice kind: {other}"),
    }
}

/// The cap the expectations name: `0` and `-1` are the rest of the context,
/// which the engine reads as `0` - the value LC1's `max_new_of` answers for
/// those.
fn expected_max_new(case: &Value) -> u32 {
    let wanted = case["max_tokens"]["value"].as_i64().unwrap_or(0);
    u32::try_from(wanted.max(0)).unwrap_or(u32::MAX)
}

/// A JSON array of strings, for the expectations' stop step.
fn string_list(value: &Value) -> Vec<String> {
    value
        .as_array()
        .map(|items| {
            items
                .iter()
                .map(|item| {
                    item.as_str()
                        .unwrap_or_else(|| panic!("a stop must be a string"))
                        .to_string()
                })
                .collect()
        })
        .unwrap_or_default()
}

// ---- the tests ----------------------------------------------------------------------------------

/// Every captured file has an entry in the expectations, and every entry has a
/// captured file: the expectations cover exactly the shapes that were captured.
#[test]
fn every_live_file_has_an_entry_and_vice_versa() {
    let files = live_files();
    assert!(!files.is_empty(), "the live directory must hold captured requests");
    let entries: Vec<String> = expected_files().keys().cloned().collect();
    for file in &files {
        assert!(
            entries.iter().any(|entry| entry == file),
            "the live file {file} has no entry in {EXPECTED}"
        );
    }
    for entry in &entries {
        assert!(
            files.iter().any(|file| file == entry),
            "the {EXPECTED} entry {entry} has no live file"
        );
    }
}

/// Every captured body through [`messages_request`], for `think_unasked` true
/// and false: the first failing check's text when the Python refuses, and the
/// conversation, tools, tool choice, cap, stop strings, logprobs, reasoning and
/// session when it translates - the comparison
/// `the_corpus_translates_as_the_python_does` makes for the golden corpus.
#[test]
fn the_live_shapes_translate_as_the_python_does() {
    let entries = expected_files();
    let files = live_files();
    assert!(!files.is_empty(), "the live directory must hold captured requests");
    let mut skipped = Vec::new();
    for file in &files {
        let case = entries
            .get(file)
            .unwrap_or_else(|| panic!("the live file {file} has no entry in {EXPECTED}"));
        let name = case["name"]
            .as_str()
            .unwrap_or_else(|| panic!("every entry must be named"));
        assert_eq!(name, file.as_str(), "the entry's name is its live file's stem");
        if let Some(followup) = case.get("rust_differs").and_then(Value::as_str) {
            skipped.push(format!("{name} ({followup})"));
            continue;
        }
        let fields = obj(case["req"].clone());
        let defaults = defaults_of(case);
        for (variant, think_unasked) in [("on", true), ("off", false)] {
            let expected = first_error(case, variant);
            let translated = messages_request(&fields, Some("sess".to_string()), &defaults, false, think_unasked);
            match (&expected, &translated) {
                (Some(error), Err(message)) => assert_eq!(message, error, "{name}: the first failing check"),
                (Some(error), Ok(request)) => {
                    panic!("{name}: the expectations refuse with {error}, it translated to {request:?}")
                }
                (None, Err(message)) => panic!("{name}: the expectations translate, it refused with {message}"),
                (None, Ok(request)) => {
                    let expected_messages = canonical(&case[variant]["messages"]);
                    assert_eq!(
                        canonical(&messages_json(messages_of(request))),
                        expected_messages,
                        "{name}: the conversation"
                    );
                    assert_eq!(
                        canonical(&tools_json(&request.tools)),
                        canonical(&offered_tools(case)),
                        "{name}: the tools offered"
                    );
                    assert_eq!(request.tool_choice, expected_choice(case), "{name}: the tool choice");
                    assert_eq!(request.max_new, expected_max_new(case), "{name}: the cap");
                    assert_eq!(
                        request.stop,
                        string_list(&case["stop"]["value"]),
                        "{name}: the stop strings"
                    );
                    assert_eq!(
                        request.logprobs,
                        case["logprobs"]["value"]
                            .as_u64()
                            .and_then(|top| u8::try_from(top).ok()),
                        "{name}: the logprobs"
                    );
                    assert_eq!(
                        request.reasoning,
                        expected_reasoning(case, variant, &defaults),
                        "{name}: the reasoning"
                    );
                    assert_eq!(request.session.as_deref(), Some("sess"), "{name}: the session");
                }
            }
        }
    }
    if !skipped.is_empty() {
        println!("skipped, rust_differs: {}", skipped.join(", "));
    }
}
