//! LD8 (lane D), the Responses half: the captured live `POST /v1/responses`
//! request shapes translate as the Python does.
//!
//! The bodies are the redacted requests captured from real clients, copied byte
//! for byte into `tests/data/responses/live`; the expectations are
//! `tools/ld8_fixtures.py`'s recording of what the real Python translation of
//! basalt @ 0db0a4faa answers for each of them - the same steps
//! `tools/ld3_fixtures.py` records for the golden corpus, run through the very
//! functions it imports (`ld3.run_case`), never re-implemented.
//!
//! The comparison is the one `responses_ld3_request.rs` makes for the corpus:
//! [`responses_request`] against the recorded first error field for field when
//! the Python refuses, and against the recorded messages, tools, name map,
//! hosted list, forced choice, reasoning, format and logprobs piece for piece
//! when it translates. A case the expectations mark `rust_differs` may differ
//! only in the comparisons its reason covers; any other difference is a bug the
//! test fails on.
//!
//! The grammar is compared for every case, marked or not ([`check_grammar`]),
//! against the grammar the route's own `grammar_for` answers, which
//! `tools/ld8_fixtures.py` records as `grammar_for`; [`check_text_format`]
//! compares the response FORMAT and stops where the format is not the whole
//! answer, which is why it skips a request that carries tools.
//!
//! The translation runs on the captured file itself, and the file is first proved
//! to be the body the expectations recorded ([`live_body`]): editing a capture
//! without regenerating `expected.json` fails that, rather than translating a body
//! nothing recorded.
//!
//! Translation only: the HTTP route, the assembler and the engine run belong to
//! LD4, LD5 and LD6.

use flowtilla_api::openai::request::ChatDefaults;
use flowtilla_api::responses::request::{responses_request, ResponsesAsk, ResponsesError, ToolKind, ToolName};
use flowtilla_engine::generate::{ChatMessage, ContentPart, Prompt, Role, ToolChoice};
use serde_json::{json, Map, Value};

/// The captured request bodies, and the expectations beside them.
const LIVE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/responses/live");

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

// ---- the seams ---------------------------------------------------------------------------------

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
    assert!(
        json_eq(&body, &case["request"]),
        "{file}.json is not the body {EXPECTED} recorded under {file}: regenerate the expectations\n\
         the file holds {body}\nthe expectations hold {}",
        case["request"]
    );
    body
}

/// The body as the fields map the translation reads; a body that is not an
/// object is no body at all.
fn obj(body: Value) -> Map<String, Value> {
    if let Value::Object(map) = body {
        map
    } else {
        panic!("the body must be a JSON object");
    }
}

/// The refusal of a body that must not translate.
fn refuses(body: Value) -> ResponsesError {
    match responses_request(&obj(body), None, &ChatDefaults::default(), false) {
        Ok(ask) => panic!("the body must be refused, it translated to: {:?}", ask.gen),
        Err(error) => error,
    }
}

/// The conversation of a translated body.
fn messages(ask: &ResponsesAsk) -> &[ChatMessage] {
    match &ask.gen.input {
        Prompt::Messages(messages) => messages,
        Prompt::Text(_) | Prompt::Tokens(_) => panic!("the Responses request must carry messages"),
    }
}

// ---- the corpus comparison ---------------------------------------------------------------------

/// One canonical content piece: the text a message carries, an image's URL or a
/// video's source.
///
/// Every kind `_parts_of` produces is kept, so a part the Rust cannot carry
/// shows up as a difference instead of vanishing from the comparison. The
/// Python's `_parts_of` (basalt @ 0db0a4faa `serve/frontend.py` 216-241)
/// answers a string for a message with no images or videos, else a list of
/// `text`, `image` and `video` items - a document having become its text and
/// page images first (`serve/api/documents.py` 52-70).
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

/// The expectations' content (a string, or `_parts_of`' list) as canonical
/// pieces.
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
                other => panic!("the expectations' content holds a part kind nothing compares: {other:?}"),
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

/// JSON equality that ignores the key order of an object: the expectations'
/// values are Python dicts and the engine's are parsed, and neither order is
/// the point.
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
        other => panic!("the expectations name an unknown role {other:?}"),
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

/// One case's conversation against the Python's `input_messages`.
///
/// Two fields have no Rust counterpart and are reported rather than compared.
/// `reasoning_content` (basalt @ 0db0a4faa `serve/api/responses.py` 182) is the
/// thinking of the turn it belongs to, and [`ChatMessage`] has no field for it
/// (engine interface `IR-3`, `docs/followups.md`), so a case that carries one is
/// marked. `name` is the tool's name on a tool turn, and `input_messages` never
/// sets one - the expectations' messages carry `role`, `content`, `tool_calls`,
/// `reasoning_content` and the private `_call_id`, and no `name` - so a name
/// here would be one the Rust invented.
fn check_messages(name: &str, expected: &Value, ask: &ResponsesAsk, out: &mut Vec<Diff>) {
    let expected = expected
        .as_array()
        .unwrap_or_else(|| panic!("{name}: the expectations' messages must be a list"));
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
        // This Diff is structural, not a comparison: `ChatMessage` has no field
        // for the reasoning, so there is nothing on the Rust side to set against
        // the Python's and the mark covers the absence. When the engine grows
        // one, this must compare the two - the Python's `reasoning_content`
        // against that field - and not go on reporting a difference that can now
        // be checked.
        if let Some(reasoning) = expected.get("reasoning_content").and_then(Value::as_str) {
            out.push(Diff {
                field: "messages.reasoning_content",
                detail: format!(
                    "{at}: the Python carries reasoning_content {reasoning:?}; the engine has no field \
                     for it (`IR-3`)",
                ),
            });
        }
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

/// One case's tools, name map and hosted list against the Python's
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
            other => panic!("{name}: the expectations name an unknown tool kind {other:?}"),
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

/// One case's `template_kwargs` against the reasoning the translation sent.
///
/// Python: `template_kwargs` (basalt @ 0db0a4faa `serve/api/responses.py`
/// 404-408) is `effort_kwargs` (`serve/frontend.py` 115-128), which answers `{}`
/// for no effort, `{"enable_thinking": false}` for one that turns thinking off,
/// and `{"reasoning_effort": level}` for a level - a word, or a number 1 to 100
/// the dialect takes as its own.
///
/// The recorded kwargs are compared as recorded: a `reasoning_effort` is the
/// level the engine's `ReasoningSpec` carries, and anything else is no level.
/// That last is where the two answers of the Python's differ and the Rust cannot
/// follow: `{"enable_thinking": false}` says thinking is OFF for this request
/// and the server's default must not fill it, while `{}` says nothing was asked
/// and the default does apply. `ReasoningSpec` has only `effort: Option<String>`,
/// so "off" and "unasked" are the same `None` here and the distinction is lost -
/// `IR-6`, filed by the integrator. A case whose kwargs turn thinking off is
/// therefore marked `rust_differs` rather than mapped to `None`, which would let
/// the loss pass as agreement.
fn check_kwargs(name: &str, case: &Value, ask: &ResponsesAsk, out: &mut Vec<Diff>) {
    let kwargs = case["kwargs"]
        .as_object()
        .unwrap_or_else(|| panic!("{name}: the expectations' kwargs must be an object"));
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
        // No level named, and the Python says thinking is off. The `IR-6`
        // difference is reported - `ReasoningSpec` has no field for off - but the
        // effort itself is still compared, against no level at all. Without that
        // comparison this arm would pass whatever the Rust sent, an effort and
        // none alike, and the mark would cover a check that never looked.
        //
        // The two diffs carry different fields on purpose: `covered` lets the
        // `IR-6` mark stand for the whole of `"kwargs"`, so an effort diff filed
        // under that field would be covered too and this arm could not fail. An
        // effort the engine sent for a request that asked for no thinking is not
        // `IR-6` - the engine cannot say "off", it can only say nothing - so it
        // is filed under `"kwargs.effort"`, which no mark covers.
        None if kwargs.get("enable_thinking").is_some() => {
            differs(
                out,
                "kwargs.effort",
                &format!("{name}: the effort for the thinking the Python turned off ({recorded})"),
                &ask.gen.reasoning.effort,
                &None,
            );
            out.push(Diff {
                field: "kwargs",
                detail: format!(
                    "{name}: the Python turned thinking off ({recorded}); ReasoningSpec has no field for off \
                     (`IR-6`)",
                ),
            });
        }
        None => differs(
            out,
            "kwargs",
            &format!("{name}: the effort ({recorded})"),
            &ask.gen.reasoning.effort,
            &None,
        ),
    }
}

/// One case's `requested_logprobs` against the logprobs the translation sent
/// (basalt @ 0db0a4faa `serve/api/responses.py` 399-408: `top_logprobs` when
/// `include` names `message.output_text.logprobs`, else none).
fn check_logprobs(name: &str, case: &Value, ask: &ResponsesAsk, out: &mut Vec<Diff>) {
    let expected = case["logprobs"].as_u64().map(|wanted| {
        u8::try_from(wanted)
            .unwrap_or_else(|_| panic!("{name}: the expectations' top_logprobs {wanted} does not fit a u8"))
    });
    differs(
        out,
        "logprobs",
        &format!("{name}: the logprobs"),
        &ask.gen.logprobs,
        &expected,
    );
}

/// One case's `text_format` against the grammar the translation sent.
///
/// `GenRequest` has no response-format field: the format reaches the engine
/// through `grammar_of`, which folds it together with the request's own grammar,
/// the tools and the tool choice into the one compact grammar (`grammar_spec`).
/// So the comparison is exact only where the format is the whole answer - a
/// request that carries no tools - and there it reads the grammar's own `kind`
/// and `schema` rather than rebuilding them, which keeps `grammar_of` the single
/// source. A request that carries tools is skipped: its grammar is the tools
/// grammar the format is merged into or replaced by, and re-deriving that here
/// would duplicate it - [`check_grammar`] compares that grammar against the one
/// the route answers, for every case whatever it carries. The recorded format's
/// refusals are compared through `first_error`, which is the route's own wrapping
/// of them.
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
        Some(other) => panic!("{name}: the expectations record an unknown text.format.type {other:?}"),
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

/// The `tool_choice` a grammar spec spells for one [`ToolChoice`]: the word for the
/// three choices that are words, and the function object for a named one - the
/// shape `openai::request::grammar_spec` writes into the spec
/// [`flowtilla_engine::generate::GenRequest::grammar`] carries.
fn grammar_choice(choice: &ToolChoice) -> Value {
    match choice {
        ToolChoice::Auto => json!("auto"),
        ToolChoice::None => json!("none"),
        ToolChoice::Required => json!("required"),
        ToolChoice::Named(tool) => json!({"type": "function", "function": {"name": tool}}),
    }
}

/// One case's grammar against the grammar the route's `grammar_for` answers -
/// `serve/handler.py` 1260-1262 into `serve/service.py` 715-719 into
/// `serve/api/grammar.py` 34-58 - which `tools/ld8_fixtures.py` records as
/// `grammar_for`. Filed under its own field, which no mark covers: a grammar the
/// translation got wrong is not a divergence any mark stands in for.
///
/// `kind`, `tools` and the whole spec are compared exactly, once its one
/// differently spelled field is put beside the other. `grammar_spec` puts the
/// request's RAW `tool_choice` in the spec (`serve/api/grammar.py` 54) while
/// `openai::request::grammar_of` puts its normalized [`ToolChoice`] - the
/// difference `tools/ld1_fixtures.py` 48-53 names for Anthropic's `{"type": "any"}`
/// and `{"type": "tool", "name": N}`, and the one a Responses `tool_choice` object
/// would name too. So the recorded spec is compared with its `tool_choice` read as
/// the normalized choice [`requested_choice`] answers; everything else about it is
/// a difference this fails on - a tools grammar that is missing, another kind,
/// another tool, another choice, a grammar where the route answers none.
fn check_grammar(name: &str, case: &Value, ask: &ResponsesAsk, out: &mut Vec<Diff>) {
    let recorded = &case["grammar_for"];
    let expected: Option<Value> = if recorded.is_null() {
        None
    } else {
        let mut spec = recorded
            .as_object()
            .cloned()
            .unwrap_or_else(|| panic!("{name}: the recorded grammar must be an object or null"));
        spec.insert("tool_choice".to_string(), grammar_choice(&requested_choice(name, case)));
        Some(Value::Object(spec))
    };
    let got: Option<Value> =
        ask.gen.grammar.as_deref().map(|text| {
            serde_json::from_str(text).unwrap_or_else(|error| panic!("{name}: the grammar is JSON: {error}"))
        });
    let same = match (&got, &expected) {
        (None, None) => true,
        (Some(got), Some(expected)) => json_eq(got, expected),
        _ => false,
    };
    if !same {
        out.push(Diff {
            field: "grammar",
            detail: format!(
                "{name}: the grammar the route's grammar_for answers: {} vs {}",
                got.map_or("none".to_string(), |value| value.to_string()),
                expected.map_or("none".to_string(), |value| value.to_string())
            ),
        });
    }
}

/// The reasons the generator marks a case `rust_differs`: a difference the Rust
/// cannot match by design, recorded as it is rather than mapped away.
const DIFFERS_IR3: &str = "IR-3 reasoning_content not carried";
const DIFFERS_IR6: &str = "IR-6 thinking off (filed by the integrator)";
const DIFFERS_PART: &str = "deliberate refusal: the engine has no file or video part";
const DIFFERS_SAMPLERS: &str = "more-samplers gate (known gap, LC5 config)";

/// The two refusals a [`DIFFERS_PART`] case must answer with: the mark says the
/// Rust refuses on purpose, so it must refuse with the refusal it designed - and
/// with the one for the part its request leads with, which
/// [`expected_part_refusal`] names.
const REFUSAL_FILE: &str = "input_file content parts are not supported yet";
const REFUSAL_VIDEO: &str = "video content parts are not supported yet";

/// The comparisons a mark allows to differ, and nothing else: a difference
/// outside them is a bug the mark must not hide.
fn covered(mark: &str, case: &Value, diff: &Diff) -> bool {
    match mark {
        // The Python puts the thinking of a turn on the message; the engine has
        // no field for it.
        DIFFERS_IR3 => diff.field == "messages.reasoning_content",
        // The Python says thinking is off for this request; the engine's effort
        // cannot say off.
        DIFFERS_IR6 => diff.field == "kwargs",
        // The Rust refuses a request the Python answers. The refusal stands in
        // for the first error only where the Python recorded none: `input_messages`
        // accepts a well-formed video or file part (basalt @ 0db0a4faa
        // `serve/api/responses.py` 98-103), so any first error it DID record is
        // about something else - a tools list, another content part, an effort, a
        // stop string - and the Rust must give that too. A mark that stood in for
        // every first error would hide exactly that.
        DIFFERS_PART => diff.field == "first_error" && first_error_is_the_part(case),
        DIFFERS_SAMPLERS => diff.field == "first_error",
        other => panic!("the expectations mark a case with a reason nothing covers: {other:?}"),
    }
}

/// Whether a [`DIFFERS_PART`] case's `first_error` is one the mark stands in
/// for.
///
/// True only when the Python recorded no first error at all: it translated the
/// request, and only the engine's frozen parts keep the Rust from answering, so
/// the refusal is the difference and there is nothing else to compare.
///
/// An error the Python's `input_messages` DID raise is never one of these. That
/// step ACCEPTS a well-formed video or file part - it keeps the part and the
/// template renders it later (basalt @ 0db0a4faa `serve/api/responses.py`
/// 98-103), and the part is refused only by the engine call - so a first error
/// from it is an error about something ELSE in the content, which the Rust must
/// match exactly. Exempting those was the bug: it would let the Rust answer a
/// video request with its own part refusal while the Python had refused a
/// different part of the very same request.
fn first_error_is_the_part(case: &Value) -> bool {
    case["first_error"].is_null()
}

/// The part types that are videos, as the Python names them (basalt @ 0db0a4faa
/// `serve/frontend.py` 106). An image is a part the frozen [`ContentPart`]
/// carries, so only these and a document are the ones it cannot.
const VIDEO_PART_KINDS: [&str; 3] = ["video_url", "input_video", "video"];

/// The part types that are images, as the Python names them (basalt @ 0db0a4faa
/// `serve/frontend.py` 105). With `input_file` these are the only types a bare
/// `output` object is a content part for; see [`bare_output_refusal`].
const IMAGE_PART_KINDS: [&str; 3] = ["image_url", "input_image", "image"];

/// Whether a part field carries a value, as Python's truthiness does for the
/// data URLs and flags the corpus puts there: missing, null, the empty string
/// and `false` are not.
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

/// The refusal for one content part the engine cannot carry: the video one for a
/// video, the file one for a document carrying its bytes or a URL, and None for
/// a part the frozen [`ContentPart`] can hold.
fn refusal_of(part: &Map<String, Value>) -> Option<&'static str> {
    let kind = part.get("type").and_then(Value::as_str)?;
    if VIDEO_PART_KINDS.contains(&kind) {
        return Some(REFUSAL_VIDEO);
    }
    if kind == "input_file" && (carries(part.get("file_data")) || carries(part.get("file_url"))) {
        return Some(REFUSAL_FILE);
    }
    None
}

/// The refusal for the first unfreezable part of `parts`, in order, or None.
fn refusal_in(parts: &[Value]) -> Option<&'static str> {
    parts.iter().filter_map(Value::as_object).find_map(refusal_of)
}

/// The refusal a tool result's `output` gives when it is a bare object rather
/// than a list: `_tool_output` wraps such an object as a content part only when
/// its type is an image type or `input_file`, and `json.dumps`es it to text for
/// any other type (basalt @ 0db0a4faa `serve/api/responses.py` 150-156). The
/// translation does the same, so a bare video object is text and refuses
/// nothing. Of the types that are wrapped, only a document carrying bytes or a
/// URL is one the frozen [`ContentPart`] cannot hold - an image is one it can.
fn bare_output_refusal(part: &Map<String, Value>) -> Option<&'static str> {
    let kind = part.get("type").and_then(Value::as_str)?;
    if !(IMAGE_PART_KINDS.contains(&kind) || kind == "input_file") {
        return None;
    }
    refusal_of(part)
}

/// Whether a value is truthy to Python, which is what `item.get("type") or (...)`
/// tests: a missing value, null, false, 0, the empty list and the empty object
/// are not, and everything else is.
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

/// Whether `input_messages` reads this item as a message, and so reads its
/// `content` (basalt @ 0db0a4faa `serve/api/responses.py` 186-188). The kind it
/// computes is `item.get("type") or ("message" if "role" in item else None)` and
/// it reads content only for `"message"`, so a truthy `type` is compared to that
/// string on its own, and a falsy one - missing, null, false, 0, the empty list,
/// the empty object or the empty string - falls back to the item carrying a
/// `role`. An item whose kind is neither is not read for content at all, however
/// much content it carries.
fn is_message_item(item: &Map<String, Value>) -> bool {
    let declared = item.get("type");
    if !truthy(declared) {
        return item.contains_key("role");
    }
    declared.and_then(Value::as_str) == Some("message")
}

/// The refusal a [`DIFFERS_PART`] case with no Python `first_error` must give:
/// the one for the FIRST unfreezable part of its request, in the order the
/// translation meets them - the instructions, then the input items in order, and
/// within an item its parts in order, a tool output's where the item sits.
///
/// Read off the case's recorded request and not off the Rust, so the assertion
/// says which part the request leads with rather than which one the translation
/// happened to reach: refusing a later part, or the other kind of part, is a bug
/// this catches. The shapes it walks are the ones the Python reads - a field
/// carries content parts only when it is a list, since `_content` refuses
/// anything else (basalt @ 0db0a4faa `serve/api/responses.py` 58-64), and a tool
/// output's bare object is a part only for an image type or `input_file`, which
/// is where `_tool_output` wraps one and anywhere else it is `json.dumps`'d text
/// (150-156); see [`bare_output_refusal`].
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

/// One case's `forced_call` against the tool choice the translation sent.
///
/// Python: `forced_call` (basalt @ 0db0a4faa `serve/frontend.py` 1014-1034)
/// answers the tools to offer and the text that opens the call the reply must
/// make. The opening is prompt text the route writes (`LD0`/`LD6`) and
/// `GenRequest` carries the choice, so the choice is what is compared.
///
/// The recorded outcome alone cannot answer it: `"none"` and a free choice over a
/// request with no tools both answer `(None, None)`. So the choice is read off
/// the request the generator recorded verbatim - absent or null is free, a word
/// is that word, an object names a tool - and the name a named choice must force
/// is `forced.chosen`, which the generator works out from that request with the
/// same `tool_choice_of` `forced_call` calls (basalt @ 0db0a4faa
/// `serve/frontend.py` 987-1009), not one read back out of the opening it wrote.
///
/// `"required"` over a single tool is not a difference in the *choice*:
/// `forced_call` fills the name in for the opening, but Python's own grammar call
/// passes the request's raw `tool_choice` (`serve/handler.py` 1261-1262), so the
/// engine is asked for `"required"` there too and the name reaches the model
/// through the opening text. What makes `Required` the same ask as naming that
/// tool is that it is the only one offered, so the name is checked where it can
/// be: the tool the Rust offered must be the one Python named (basalt @
/// 0db0a4faa `serve/frontend.py` 1025-1029).
fn check_forced(name: &str, case: &Value, ask: &ResponsesAsk, out: &mut Vec<Diff>) {
    let Some(forced) = case["forced"].as_object() else {
        // `forced_call` refused: the route wraps it as a `tool_choice` error,
        // which `first_error` carries.
        return;
    };
    // The name the expectations say `forced_call` chose, checked against the
    // opening it wrote before either is used - see `chosen_name` for why the
    // check is needed.
    let chosen = chosen_name(name, forced);
    let expected = requested_choice(name, case);
    differs(
        out,
        "tool_choice",
        &format!("{name}: the tool choice"),
        &ask.gen.tool_choice,
        &expected,
    );
    // `required` over a single tool: Python's `forced_call` names that tool in
    // the opening it writes, and the name is what makes `Required` the same ask.
    // So the names the Rust offered are compared against the one it chose - which
    // checks the count and the name at once, since a second tool, no tool or
    // another name all differ. With nothing chosen (more than one tool) there is
    // nothing extra.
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

/// The [`ToolChoice`] the recorded request asks for: absent or null is free, a
/// word is that word, an object names a tool - and the name a named choice must
/// force is `forced.chosen`, which the generator works out from that request with
/// the same `tool_choice_of` `forced_call` calls (basalt @ 0db0a4faa
/// `serve/frontend.py` 987-1009), not one read back out of the opening it wrote.
///
/// [`check_forced`] compares the translation's own choice against it;
/// [`check_grammar`] reads the same choice out of the grammar spec, where
/// `grammar_spec` would have spelled the request's raw value.
fn requested_choice(name: &str, case: &Value) -> ToolChoice {
    let chosen = case["forced"].as_object().and_then(|forced| chosen_name(name, forced));
    match case["request"].get("tool_choice") {
        None | Some(Value::Null) => ToolChoice::Auto,
        Some(Value::String(word)) => match word.as_str() {
            "none" => ToolChoice::None,
            "auto" => ToolChoice::Auto,
            "required" => ToolChoice::Required,
            other => panic!("{name}: the expectations' request names an unknown tool_choice {other:?}"),
        },
        Some(asked) if asked.is_object() => {
            ToolChoice::Named(chosen.unwrap_or_else(|| panic!("{name}: a named choice forced no name")))
        }
        Some(other) => panic!("{name}: the expectations' request names a tool_choice of an unknown shape {other}"),
    }
}

/// The name the expectations say `forced_call` chose, with the two checks that
/// make it worth comparing against the translation.
///
/// `forced.name` is read back out of the opening the generator recorded, and the
/// opening is built from that very name (`CALL_START + "\n<function={name}>\n"`,
/// basalt @ 0db0a4faa `serve/frontend.py` 858 and 1022-1034), so comparing the
/// opening against `forced.name` alone is circular - the two agree whatever the
/// translation did, and a name the reader invented would agree with itself.
/// `forced.chosen` is worked out from the REQUEST instead, by the same
/// `tool_choice_of` `forced_call` calls (`serve/frontend.py` 987-1009): the name
/// a named choice asked for, namespace and all, or the one tool a `required`
/// forces. So these two checks say something - the name read back out of the
/// opening must be the name the request forced, and the opening must still
/// contain it.
///
/// None when the request forces no name - auto, none, or a `required` over
/// several tools - which is also when the opening carries none.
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

/// One case's refusal against the route's `first_error`, field for field.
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

/// The per-step errors the generator records, against the translation's own
/// error where Rust reaches the same step.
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

/// Every way one case's translation differs from the Python's.
///
/// `body` is the captured file ([`live_body`]), proved to be the request the case
/// recorded; the expectations' own copy is what the recorded steps are read from.
fn differences(case: &Value, body: &Value) -> Vec<Diff> {
    let name = case["name"].as_str().unwrap_or("?");
    let mut out = Vec::new();
    let result = responses_request(&obj(body.clone()), None, &ChatDefaults::default(), false);
    match (&result, case["first_error"].is_null()) {
        (Ok(ask), true) => {
            check_messages(name, &case["messages"], ask, &mut out);
            check_tools(name, case, ask, &mut out);
            check_forced(name, case, ask, &mut out);
            check_kwargs(name, case, ask, &mut out);
            check_text_format(name, case, ask, &mut out);
            check_grammar(name, case, ask, &mut out);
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

/// Every captured body through [`responses_request`]: the first error field for
/// field when the Python refuses, and the conversation, tools, name map, hosted
/// list, forced choice, reasoning, format, grammar and logprobs piece for piece
/// when it translates - the comparison `the_corpus_translates_as_python_does`
/// makes for the golden corpus.
///
/// A case the generator marks `rust_differs` may differ only in the comparisons
/// its reason covers; every other case must match exactly.
///
/// The body compared is the one on disk, proved to be the request the case
/// recorded ([`live_body`]).
#[test]
fn the_live_shapes_translate_as_the_python_does() {
    let entries = expected_files();
    let files = live_files();
    assert!(!files.is_empty(), "the live directory must hold captured requests");
    let mut wrong_refusals: Vec<String> = Vec::new();
    for file in &files {
        let case = entries
            .get(file)
            .unwrap_or_else(|| panic!("the live file {file} has no entry in {EXPECTED}"));
        let name = case["name"]
            .as_str()
            .unwrap_or_else(|| panic!("every entry must be named"));
        assert_eq!(name, file.as_str(), "the entry's name is its live file's stem");
        let body = live_body(file, case);
        let diffs = differences(case, &body);
        match case["rust_differs"].as_str() {
            None => assert!(diffs.is_empty(), "{name}: differs from the Python: {diffs:#?}"),
            Some(mark) => {
                for diff in &diffs {
                    assert!(
                        covered(mark, case, diff),
                        "{name}: {diff:?} is not covered by the mark {mark:?}"
                    );
                }
                if mark == DIFFERS_PART && case["first_error"].is_null() {
                    // The Python translated this request, so the only refusal the
                    // Rust can give is the one it designed for the part - and it
                    // must be the refusal for the part the request leads with, not
                    // for whichever unfreezable part the translation reached
                    // first. Where the Python refused for something else first, the
                    // Rust must give that same error and the part is never reached
                    // - `covered` compares it.
                    let error = refuses(body);
                    let expected = expected_part_refusal(case).unwrap_or_else(|| {
                        panic!("{name}: marked as a part refusal, but no unfreezable part in its request")
                    });
                    if error.message != expected {
                        // Collected rather than asserted here, so one run names
                        // every marked case whose refusal does not match its
                        // request - both kinds at once, instead of the first alone.
                        wrong_refusals.push(format!(
                            "{name}: the request leads with a part the engine cannot carry and the Rust \
                             refused with {:?}, not the {:?} that part's",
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
