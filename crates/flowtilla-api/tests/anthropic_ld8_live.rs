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
//! the recorded conversation, tools, tool choice, cap, stop strings, logprobs,
//! reasoning and grammar when every check passes. A case the expectations mark
//! `rust_differs` is skipped and its name printed, as the corpus test skips it;
//! any other difference is a bug the test fails on.
//!
//! The translation runs on the captured file itself, and the file is first proved
//! to be the body the expectations recorded ([`live_body`]): editing a capture
//! without regenerating `expected.json` fails that, rather than translating a body
//! nothing recorded.
//!
//! Every file is compared twice over - once under the expectations' own
//! `default_effort` and once under the `high` recording beside it
//! ([`recorded_cases`]) - because with no server default at all the
//! `think_unasked` on and off pair answers one and the same effort for a request
//! that names no level, and a translation that swaps the two flags would pass.
//!
//! [`the_live_shapes_count_tokens_as_the_python_does`] is the corpus test's
//! `the_corpus_counts_tokens_as_the_python_does` ported to these files: the same
//! conversation and tools, the same reasoning words and no budget, and the first
//! failing check of `basalt @ 0db0a4faa serve/handler.py` 1584-1589.
//!
//! Translation only: the HTTP route, the template rendering and the engine run
//! belong to LD5 and LD6.

use flowtilla_api::anthropic::request::{count_tokens_request, messages_request};
use flowtilla_api::openai::request::ChatDefaults;
use flowtilla_engine::generate::{
    document_frame, ChatMessage, ContentPart, GenRequest, Prompt, ReasoningSpec, Role, ToolChoice, ToolSpec,
};
use serde_json::{json, Map, Value};

#[path = "support/grammar_v010.rs"]
mod grammar_v010;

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

/// The captured body of one live file, read from the file and proved to be the
/// body the expectations recorded.
///
/// The translation runs on what is on disk, not on the copy inside [`EXPECTED`]:
/// a capture edited without regenerating the expectations fails here instead of
/// translating a body nothing recorded, and "the expectations hold the request that
/// was captured" is then a fact this test proves rather than one it assumes. The
/// comparison is of the parsed JSON, so the file's own key order and whitespace are
/// not the point.
fn live_body(file: &str, case: &Value) -> Value {
    let text = std::fs::read_to_string(format!("{LIVE}/{file}.json"))
        .unwrap_or_else(|error| panic!("the live file {file}.json must be readable: {error}"));
    let body: Value =
        serde_json::from_str(&text).unwrap_or_else(|error| panic!("the live file {file}.json must be JSON: {error}"));
    assert_eq!(
        canonical(&body),
        canonical(&case["req"]),
        "{file}.json is not the body {EXPECTED} recorded under {file}: regenerate the expectations"
    );
    body
}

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
        // The Anthropic translation refuses a document block, so it never
        // produces one; were one ever to appear, it records as the text it
        // expands to (TR2).
        ContentPart::Document { name, text } => json!({"type": "text", "text": document_frame(name, text)}),
        // Not the image shape (that would record a video as an image): the
        // mapper refuses video (MV1a's next step fills it), so the fixture
        // holds no video entry to match, and this records its own kind.
        ContentPart::Video { url, .. } => json!({"type": "video", "url": url}),
    }
}

/// A [`Role`] in the Python's word.
fn role_word(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::Developer => "developer",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
}

/// The conversation as the expectations record it.
///
/// `reasoning_content` is recorded the way Python's `anthropic_to_messages`
/// sets it (basalt @ 0db0a4faa serve/frontend.py 816-817), as LD1's copy does:
/// the key present exactly when the message carries thinking blocks - a
/// wordless one joins to the empty string, and no block leaves the key absent -
/// so it is compared only where the expectations recorded it.
fn messages_json(messages: &[ChatMessage]) -> Value {
    Value::Array(
        messages
            .iter()
            .map(|message| {
                let mut entry = Map::new();
                entry.insert("role".to_string(), json!(role_word(message.role)));
                entry.insert(
                    "content".to_string(),
                    Value::Array(message.content.iter().map(part_json).collect::<Vec<_>>()),
                );
                entry.insert(
                    "tool_calls".to_string(),
                    Value::Array(
                        message
                            .tool_calls
                            .iter()
                            .map(|call| {
                                json!({
                                    "name": call.name,
                                    // The expectations record the arguments as a mapping; the
                                    // engine carries them as the JSON text of the same mapping.
                                    "arguments": parsed(&call.arguments),
                                    "id": call.id,
                                })
                            })
                            .collect::<Vec<_>>(),
                    ),
                );
                entry.insert("tool_call_id".to_string(), json!(message.tool_call_id));
                if let Some(reasoning) = &message.reasoning_content {
                    entry.insert("reasoning_content".to_string(), json!(reasoning));
                }
                Value::Object(entry)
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

/// The first failing check of basalt @ 0db0a4faa `serve/handler.py` 1584-1589
/// `_count_tokens`: the messages, the tool choice and the stop, and nothing else.
/// A bad cap, format, grammar, budget or sampling is not a 400 on that route,
/// because `_count_tokens` never calls those.
fn count_error(case: &Value, variant: &str) -> Option<String> {
    [variant, "forced", "stop"]
        .iter()
        .filter_map(|step| case[*step].get("error"))
        .filter_map(Value::as_str)
        .map(str::to_string)
        .next()
}

/// The reasoning `_count_tokens` renders with: the level the kwargs and the
/// server's default name, the ask's thinking switch, and no budget at all.
/// `_count_tokens` (basalt @ 0db0a4faa `serve/handler.py` 1584-1589) never calls
/// `Service.reasoning_budget`, so a budget the request names is not a 400 here and
/// does not reach the prompt either.
fn expected_count_reasoning(case: &Value, variant: &str, defaults: &ChatDefaults) -> ReasoningSpec {
    ReasoningSpec {
        budget_tokens: None,
        raw: false,
        ..expected_reasoning(case, variant, defaults)
    }
}

/// The recorded cases of one file: the one `ld1.record` answered under the
/// expectations' own `default_effort`, and the whole of `ld1.record` again under
/// the server's `--reasoning-effort high`, which `tools/ld8_fixtures.py` records
/// beside it as `high`.
///
/// The second is what makes the `think_unasked` pair tellable apart. With no server
/// default at all, a request that asks nothing about thinking and names no level of
/// its own answers no effort either way - `{}` falls back to a default that is not
/// there, and `{"enable_thinking": false}` leaves the effort unset - so a
/// translation that handed the two flags over the wrong way would pass. Under `high`
/// the two answer a level and no level, and the swap fails.
fn recorded_cases<'a>(name: &str, case: &'a Value) -> Vec<(&'static str, &'a Value)> {
    let high = case.get("high").unwrap_or_else(|| {
        panic!("{name}: the expectations must record the case a second time under --reasoning-effort high")
    });
    assert_eq!(
        high["default_effort"].as_str(),
        Some("high"),
        "{name}: the second recording is not the one under --reasoning-effort high"
    );
    vec![("", case), ("high", high)]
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
/// `reasoning_effort`: an off leaves the effort unset, and a level is the level.
/// `thinking` is the expectations' own record - Python's `Service.thinking_on`
/// (basalt @ 0db0a4faa `serve/service.py` 1383-1389) applied to the kwargs
/// `anthropic_to_messages` built, `kwargs.get("enable_thinking", True) is not
/// False`; the dialect's `none_effort` exception is out of scope, the captures
/// assume a template without its own none level.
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
        thinking: case[variant]["thinking"].as_bool().unwrap_or_else(|| {
            panic!(
                "{}: the expectations must record a thinking for a translated request",
                case["name"]
            )
        }),
        raw: false,
        // The Anthropic route never names preserve_reasoning (ReasoningSpec's
        // own doc): None, the template's default.
        preserve: None,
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

/// The `tool_choice` a grammar spec spells for one [`ToolChoice`]: the word for the
/// three choices that are words, and the function object for a named one - the
/// shape `openai::request::grammar_spec` writes into the spec
/// [`GenRequest::grammar`] carries.
fn grammar_choice(choice: &ToolChoice) -> Value {
    match choice {
        ToolChoice::Auto => json!("auto"),
        ToolChoice::None => json!("none"),
        ToolChoice::Required => json!("required"),
        ToolChoice::Named(tool) => json!({"type": "function", "function": {"name": tool}}),
    }
}

/// The grammar the translation sent against the grammar the route's `grammar_for`
/// answers - `basalt @ 0db0a4faa serve/handler.py` 1600-1601 into
/// `serve/service.py` 715-719 into `serve/api/grammar.py` 34-58 - which
/// `tools/ld8_fixtures.py` records as `grammar_for`.
///
/// `kind` and `tools` are compared exactly, and so is the whole spec once its one
/// differently spelled field is put beside the other: `grammar_spec` puts the
/// request's RAW `tool_choice` in the spec (`serve/api/grammar.py` 54) while
/// `openai::request::grammar_of` puts its normalized [`ToolChoice`], the difference
/// `tools/ld1_fixtures.py` 48-53 names for Anthropic's `{"type": "any"}` and
/// `{"type": "tool", "name": N}` - `anthropic-opencode`'s `{"type": "auto"}` is the
/// same difference, and the only one these five files carry. So the recorded spec is
/// compared with its `tool_choice` read as the normalized choice `tool_choice_of`
/// answered, and everything else about it - a tools grammar that is missing, another
/// kind, another tool, another choice, a grammar where the route answers none - is a
/// difference this fails on.
/// The recorded tools' parameters are also opened like Basalt v0.10.0's `_as_function`.
fn check_grammar(name: &str, case: &Value, grammar: Option<&str>) {
    let recorded = &case["grammar_for"];
    let expected = if recorded.is_null() {
        Value::Null
    } else {
        let mut spec = recorded
            .as_object()
            .cloned()
            .unwrap_or_else(|| panic!("{name}: the recorded grammar must be an object or null"));
        spec.insert("tool_choice".to_string(), grammar_choice(&expected_choice(case)));
        grammar_v010::open_like_v010(&mut spec);
        canonical(&Value::Object(spec))
    };
    let got = grammar.map_or(Value::Null, parsed);
    assert_eq!(
        canonical(&got),
        expected,
        "{name}: the grammar the route's grammar_for answers"
    );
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
/// conversation, tools, tool choice, cap, stop strings, logprobs, reasoning,
/// grammar and session when it translates - the comparison
/// `the_corpus_translates_as_the_python_does` makes for the golden corpus.
///
/// Each file is compared under both of its recordings ([`recorded_cases`]), the
/// expectations' own `default_effort` and `high`, and the body compared is the one
/// on disk ([`live_body`]).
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
        let fields = obj(live_body(file, case));
        for (recording, recorded) in recorded_cases(name, case) {
            let at = if recording.is_empty() {
                name.to_string()
            } else {
                format!("{name} under --reasoning-effort {recording}")
            };
            let defaults = defaults_of(recorded);
            for (variant, think_unasked) in [("on", true), ("off", false)] {
                let expected = first_error(recorded, variant);
                let translated = messages_request(&fields, Some("sess".to_string()), &defaults, false, think_unasked);
                match (&expected, &translated) {
                    (Some(error), Err(message)) => assert_eq!(message, error, "{at}: the first failing check"),
                    (Some(error), Ok(request)) => {
                        panic!("{at}: the expectations refuse with {error}, it translated to {request:?}")
                    }
                    (None, Err(message)) => panic!("{at}: the expectations translate, it refused with {message}"),
                    (None, Ok(request)) => {
                        let expected_messages = canonical(&recorded[variant]["messages"]);
                        assert_eq!(
                            canonical(&messages_json(messages_of(request))),
                            expected_messages,
                            "{at}: the conversation"
                        );
                        assert_eq!(
                            canonical(&tools_json(&request.tools)),
                            canonical(&offered_tools(recorded)),
                            "{at}: the tools offered"
                        );
                        assert_eq!(request.tool_choice, expected_choice(recorded), "{at}: the tool choice");
                        assert_eq!(request.max_new, expected_max_new(recorded), "{at}: the cap");
                        assert_eq!(
                            request.stop,
                            string_list(&recorded["stop"]["value"]),
                            "{at}: the stop strings"
                        );
                        assert_eq!(
                            request.logprobs,
                            recorded["logprobs"]["value"]
                                .as_u64()
                                .and_then(|top| u8::try_from(top).ok()),
                            "{at}: the logprobs"
                        );
                        assert_eq!(
                            request.reasoning,
                            expected_reasoning(recorded, variant, &defaults),
                            "{at}: the reasoning"
                        );
                        check_grammar(name, case, request.grammar.as_deref());
                        assert_eq!(request.session.as_deref(), Some("sess"), "{at}: the session");
                    }
                }
            }
        }
    }
    if !skipped.is_empty() {
        println!("skipped, rust_differs: {}", skipped.join(", "));
    }
}

/// Every captured body through [`count_tokens_request`], for `think_unasked` true
/// and false: the same conversation and the same tools it offers, the same
/// reasoning words and no budget, and the first failing check of
/// `basalt @ 0db0a4faa serve/handler.py` 1584-1589 - the comparison
/// `the_corpus_counts_tokens_as_the_python_does` makes for the golden corpus.
///
/// A bad cap, grammar, budget or sampling is not a 400 on this route, so
/// those steps are not compared here; [`count_error`] names the checks that are.
#[test]
fn the_live_shapes_count_tokens_as_the_python_does() {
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
        let fields = obj(live_body(file, case));
        let defaults = defaults_of(case);
        for (variant, think_unasked) in [("on", true), ("off", false)] {
            let expected = count_error(case, variant);
            let counted = count_tokens_request(&fields, &defaults, think_unasked);
            match (&expected, &counted) {
                (Some(error), Err(message)) => assert_eq!(message, error, "{name}: the first failing check"),
                (Some(error), Ok((messages, tools, _, _))) => {
                    panic!(
                        "{name}: the expectations refuse with {error}, it counted {} messages and {} tools",
                        messages.len(),
                        tools.len()
                    )
                }
                (None, Err(message)) => panic!("{name}: the expectations count, it refused with {message}"),
                (None, Ok((messages, tools, reasoning, _))) => {
                    assert_eq!(
                        canonical(&messages_json(messages)),
                        canonical(&case[variant]["messages"]),
                        "{name}: the conversation"
                    );
                    assert_eq!(
                        canonical(&tools_json(tools)),
                        canonical(&offered_tools(case)),
                        "{name}: the tools offered"
                    );
                    assert_eq!(
                        *reasoning,
                        expected_count_reasoning(case, variant, &defaults),
                        "{name}: the reasoning words"
                    );
                }
            }
        }
    }
    if !skipped.is_empty() {
        println!("skipped, rust_differs: {}", skipped.join(", "));
    }
}
