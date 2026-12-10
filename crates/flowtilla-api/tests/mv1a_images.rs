//! MV1a (lane D): the image parts of all three request APIs - a `/v1/chat/completions`,
//! `/v1/messages` and `/v1/responses` body that carries an image part translates into the engine's
//! [`ContentPart::Image`] exactly as the Python's frontend does, in prompt order, with every
//! refusal in the Python's own words and status.
//!
//! Python: basalt @ 0db0a4faa `serve/frontend.py` 105 (`IMAGE_PARTS`), 164-166 (`_has_image`),
//! 169-186 (`_image_source`), 217-241 (`_parts_of`), 679-745 (`openai_to_messages`), 773-837
//! (`anthropic_to_messages`); `serve/api/responses.py` 56-118 (`_content`), 152-157
//! (`_tool_output`), 165-262 (`input_messages`).
//!
//! The corpus is `tests/data/mv1a/images_corpus.jsonl`, generated from the Python by
//! `$BASALT/.venv/bin/python -I crates/flowtilla-api/tests/data/mv1a/gen_mv1a_corpus.py --basalt
//! $BASALT`; never edit it by hand (its README says the same).
//!
//! Video parts are out of scope (they wait for IR-13); the corpus sends none and the existing
//! refusals stand where they are.

#![allow(clippy::doc_markdown, clippy::unwrap_used, clippy::expect_used)]

use flowtilla_api::anthropic::request::messages_request;
use flowtilla_api::openai::request::{chat_request, ChatDefaults};
use flowtilla_api::responses::request::{responses_request, ResponsesError};
use flowtilla_engine::generate::{ChatMessage, ContentPart, Prompt, Role};
use serde_json::{json, Map, Value};

/// The golden corpus, generated from the Python by `gen_mv1a_corpus.py`.
const CORPUS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/mv1a/images_corpus.jsonl");

// ---- the corpus records -----------------------------------------------------------------------------------------

/// One corpus case: the api, the request, the Python's answer, and the marker a case whose
/// difference sits in a file this lane does not own carries.
struct Case {
    name: String,
    api: String,
    req: Map<String, Value>,
    out: Value,
    rust_differs: Option<String>,
}

/// The corpus's cases, in file order.
fn cases() -> Vec<Case> {
    let text = std::fs::read_to_string(CORPUS).unwrap_or_else(|error| panic!("the corpus must be readable: {error}"));
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let parsed: Value = serde_json::from_str(line).expect("every corpus line must be a JSON object");
            Case {
                name: parsed["name"].as_str().expect("every case must be named").to_string(),
                api: parsed["api"]
                    .as_str()
                    .expect("every case must name its api")
                    .to_string(),
                req: parsed["req"]
                    .as_object()
                    .cloned()
                    .expect("the request must be a JSON object"),
                out: parsed["out"].clone(),
                rust_differs: parsed.get("rust_differs").and_then(Value::as_str).map(String::from),
            }
        })
        .collect()
}

// ---- the canonical content parts --------------------------------------------------------------------------------

/// One content piece as the comparison sees it: the text of a text part, or an image's source.
///
/// The image source is kept as the raw recorded `Value`, not a string: the Python writes whatever
/// `_image_source` (basalt @ 0db0a4faa `serve/frontend.py` 169-186) answered - `url or ""` passes a
/// number or a bool through untouched - and only a `Value::String` can be the engine's
/// [`ContentPart::Image`] url, so a non-string source shows as a difference instead of vanishing
/// into an empty string.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Canon {
    Text(String),
    Image(Value),
}

/// Merge consecutive text and drop empty text, so a joined string and the parts that joined into
/// it compare equal - the normalization `responses_ld3_request.rs` uses for the same reason:
/// `_parts_of` (basalt @ 0db0a4faa `serve/frontend.py` 217-241) answers a content without media as
/// the one string `_text_of` joins, while the engine carries the parts, and an image never joins
/// into text and is never dropped, so the order and byte-content of every url still compare.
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

/// The recorded content of a Python message (a string, or `_parts_of`' list) as canonical pieces.
///
/// A part kind the corpus holds is a failure, not an empty list: the generator refuses to record
/// one (its `norm_content` raises on a kind beyond text and image), so a corpus line carrying one
/// here means it was edited by hand.
fn canon_from_recorded(content: &Value) -> Vec<Canon> {
    match content {
        Value::String(text) => vec![Canon::Text(text.clone())],
        Value::Array(items) => items
            .iter()
            .map(|item| match item.get("type").and_then(Value::as_str) {
                Some("text") => Canon::Text(item.get("text").and_then(Value::as_str).unwrap_or("").to_string()),
                Some("image") => Canon::Image(item.get("source").cloned().unwrap_or(Value::Null)),
                other => panic!("the corpus holds a part kind nothing compares: {other:?}"),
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
            ContentPart::Image { url } => Canon::Image(Value::String(url.clone())),
            // Not the image shape (that would compare a video as an image): the
            // corpus records no video and the mapper refuses one (MV1a's next
            // step fills it), so a video here has nothing to compare against -
            // a failure, not a silent drop, as `canon_from_recorded` reasons.
            ContentPart::Video { .. } => panic!("the engine carries a video part nothing compares"),
        })
        .collect()
}

/// The role word of a recorded message as the engine's [`Role`].
fn role_of(word: &str) -> Role {
    match word {
        "system" => Role::System,
        "user" => Role::User,
        "assistant" => Role::Assistant,
        "tool" => Role::Tool,
        other => panic!("the corpus names an unknown role {other:?}"),
    }
}

// ---- the seams ---------------------------------------------------------------------------------------------------

/// The conversation a translated body carries.
fn messages_of(input: &Prompt) -> &[ChatMessage] {
    match input {
        Prompt::Messages(messages) => messages,
        Prompt::Text(_) | Prompt::Tokens(_) => panic!("the prompt must be the conversation"),
    }
}

/// What one api's translation answered: the engine's messages, or the refusal. The refusals of the
/// chat and messages routes carry the message alone (the route wraps it as a 400
/// `invalid_request_error`, basalt @ 0db0a4faa `serve/handler.py` 845-848); the Responses one
/// carries its own status, kind, param and code (basalt @ 0db0a4faa `serve/api/responses.py` 36-49).
enum Outcome {
    Messages(Vec<ChatMessage>),
    Refused {
        message: String,
        param: Option<String>,
        code: Option<String>,
        status: u16,
        kind: String,
    },
}

/// The case through its api's own entry point - the one public seam each route calls, the same the
/// request corpus tests of LD1 and LD3 drive.
fn translate(case: &Case) -> Outcome {
    match case.api.as_str() {
        "openai" => match chat_request(&case.req, None, &ChatDefaults::default(), false) {
            Ok(request) => Outcome::Messages(messages_of(&request.input).to_vec()),
            Err(message) => Outcome::Refused {
                message,
                param: None,
                code: None,
                status: 400,
                kind: "invalid_request_error".to_string(),
            },
        },
        "anthropic" => match messages_request(&case.req, None, &ChatDefaults::default(), false, true) {
            Ok(request) => Outcome::Messages(messages_of(&request.input).to_vec()),
            Err(message) => Outcome::Refused {
                message,
                param: None,
                code: None,
                status: 400,
                kind: "invalid_request_error".to_string(),
            },
        },
        "responses" => match responses_request(&case.req, None, &ChatDefaults::default(), false) {
            Ok(ask) => Outcome::Messages(messages_of(&ask.gen.input).to_vec()),
            Err(error) => refused_error(error),
        },
        other => panic!("the corpus names an unknown api {other:?}"),
    }
}

/// A [`ResponsesError`] as the outcome, its message, param, code, status and kind.
fn refused_error(error: ResponsesError) -> Outcome {
    Outcome::Refused {
        message: error.message,
        param: error.param,
        code: error.code,
        status: error.status,
        kind: error.kind.to_string(),
    }
}

// ---- the comparisons ---------------------------------------------------------------------------------------------

/// One way a case differs from the Python: what differs, for the failure message.
#[derive(Debug, PartialEq, Eq)]
struct Diff {
    detail: String,
}

/// Record a difference when two values differ.
fn differs<T: PartialEq + core::fmt::Debug>(out: &mut Vec<Diff>, what: &str, got: &T, expected: &T) {
    if got != expected {
        out.push(Diff {
            detail: format!("{what}: {got:?} vs {expected:?}"),
        });
    }
}

/// The translated messages against the recorded ones: the role, the content parts in order (text
/// vs image, every url byte-equal) and the tool turn's `tool_call_id`. `reasoning_content` and the
/// tool calls are LD1's and LD3's comparisons, not this one's: the corpus does not record them.
fn check_messages(name: &str, expected: &[Value], got: &[ChatMessage], out: &mut Vec<Diff>) {
    differs(out, &format!("{name}: the message count"), &got.len(), &expected.len());
    for (index, (got, expected)) in got.iter().zip(expected).enumerate() {
        let at = format!("{name}[{index}]");
        differs(
            out,
            &format!("{at}: the role"),
            &got.role,
            &role_of(expected["role"].as_str().unwrap_or("?")),
        );
        differs(
            out,
            &format!("{at}: the content parts"),
            &normalize(canon_from_parts(&got.content)),
            &normalize(canon_from_recorded(&expected["content"])),
        );
        differs(
            out,
            &format!("{at}: the tool_call_id"),
            &got.tool_call_id,
            &expected.get("tool_call_id").and_then(Value::as_str).map(String::from),
        );
    }
}

/// The refusal against the recorded one: the message and status in the Python's exact words, and
/// for the Responses the param and code too (basalt @ 0db0a4faa `serve/api/responses.py` 36-49;
/// the chat and messages refusals carry no param and no code, which the record pins as null).
fn check_refusal(name: &str, expected: &Value, got: &Outcome, out: &mut Vec<Diff>) {
    let Outcome::Refused {
        message,
        param,
        code,
        status,
        kind,
    } = got
    else {
        panic!("{name}: the corpus refuses, the translation translated instead");
    };
    differs(
        out,
        &format!("{name}: the refusal message"),
        message,
        &expected["message"].as_str().unwrap_or("").to_string(),
    );
    differs(
        out,
        &format!("{name}: the refusal status"),
        &i64::from(*status),
        &expected["status"].as_i64().unwrap_or(0),
    );
    differs(
        out,
        &format!("{name}: the refusal kind"),
        kind,
        &expected["kind"].as_str().unwrap_or("").to_string(),
    );
    differs(
        out,
        &format!("{name}: the refusal param"),
        param,
        &expected.get("param").and_then(Value::as_str).map(String::from),
    );
    differs(
        out,
        &format!("{name}: the refusal code"),
        code,
        &expected.get("code").and_then(Value::as_str).map(String::from),
    );
}

/// One case against the Python's record: the messages or the refusal, collecting every way the
/// translation differs instead of stopping at the first.
fn check_case(case: &Case) -> Vec<Diff> {
    let mut out = Vec::new();
    let got = translate(case);
    if let Some(refusal) = case.out.get("refuse") {
        check_refusal(&case.name, refusal, &got, &mut out);
        return out;
    }
    match &got {
        Outcome::Messages(messages) => {
            let expected = case.out["messages"]
                .as_array()
                .unwrap_or_else(|| panic!("{}: the record must hold messages", case.name));
            check_messages(&case.name, expected, messages, &mut out);
        }
        Outcome::Refused { message, .. } => {
            out.push(Diff {
                detail: format!(
                    "{}: the corpus translates, the translation refused with {message:?}",
                    case.name
                ),
            });
        }
    }
    out
}

/// The cases the corpus marks: the difference sits in a file this lane does not own.
fn marked(cases: &[Case]) -> Vec<String> {
    cases
        .iter()
        .filter(|case| case.rust_differs.is_some())
        .map(|case| case.name.clone())
        .collect()
}

// ---- the golden corpus -------------------------------------------------------------------------------------------

/// Every case of the corpus: the api's translation against the Python's own translator, the
/// content parts in order (text vs image, every url byte-equal) or the refusal's exact status,
/// kind, message and - for the Responses - param and code.
///
/// A case the corpus marks `rust_differs` is skipped and its name printed: its difference sits in
/// `openai/request.rs`, a file MV1a does not own, and `the_corpus_marks_the_openai_differences`
/// pins the marked list so one can never be added silently.
#[test]
fn the_corpus_translates_images_as_the_python_does() {
    let cases = cases();
    let per_api = |api: &str| cases.iter().filter(|case| case.api == api).count();
    assert!(per_api("openai") >= 40, "the chat grid must hold its cases");
    assert!(per_api("anthropic") >= 30, "the messages grid must hold its cases");
    assert!(per_api("responses") >= 25, "the responses grid must hold its cases");
    let mut skipped = Vec::new();
    let mut failures: Vec<String> = Vec::new();
    for case in &cases {
        if case.rust_differs.is_some() {
            skipped.push(format!(
                "{} ({})",
                case.name,
                case.rust_differs.as_deref().unwrap_or("?")
            ));
            continue;
        }
        let diffs = check_case(case);
        for diff in diffs {
            failures.push(diff.detail);
        }
    }
    assert!(
        failures.is_empty(),
        "{} difference(s) between the translation and the Python:\n{}",
        failures.len(),
        failures.join("\n")
    );
    if !skipped.is_empty() {
        println!("skipped, rust_differs: {}", skipped.join(", "));
    }
}

/// Every unmarked case of one api, for a run that names the api. The three grids exercise three
/// different entry points, and a nextest filter must be able to say which one is being checked.
#[test]
fn the_chat_corpus_translates_images_as_the_python_does() {
    let failures: Vec<String> = cases()
        .iter()
        .filter(|case| case.api == "openai" && case.rust_differs.is_none())
        .flat_map(check_case)
        .map(|diff| diff.detail)
        .collect();
    assert!(failures.is_empty(), "chat:\n{}", failures.join("\n"));
}

#[test]
fn the_messages_corpus_translates_images_as_the_python_does() {
    let failures: Vec<String> = cases()
        .iter()
        .filter(|case| case.api == "anthropic" && case.rust_differs.is_none())
        .flat_map(check_case)
        .map(|diff| diff.detail)
        .collect();
    assert!(failures.is_empty(), "messages:\n{}", failures.join("\n"));
}

#[test]
fn the_responses_corpus_translates_images_as_the_python_does() {
    let failures: Vec<String> = cases()
        .iter()
        .filter(|case| case.api == "responses" && case.rust_differs.is_none())
        .flat_map(check_case)
        .map(|diff| diff.detail)
        .collect();
    assert!(failures.is_empty(), "responses:\n{}", failures.join("\n"));
}

/// The divergences the corpus marks because their fix sits in `openai/request.rs`, the file MV1a
/// does not own: `image_source` (its `parts_of` writes the frozen [`ContentPart::Image`] url under
/// all three APIs - chat directly, Anthropic through `anthropic::request::content_parts`). Python's
/// `_image_source` (basalt @ 0db0a4faa `serve/frontend.py` 169-186) keeps what the JSON part
/// carried: `url or ""` passes a number or a bool through, `f"data:{media_type};base64,{data}"`
/// renders a `None` or a number as its `str()`, and only the missing key falls to the default -
/// while `image_source` reads every one of those fields `and_then(Value::as_str)`, so a non-string
/// becomes the empty string or the `image/png` default. A case may only join this list with a
/// `rust_differs` marker in `gen_mv1a_corpus.py`, so a divergence can never pass through unmarked;
/// the names and reasons are the report's STOP list for the `openai/request.rs` lane.
#[test]
fn the_corpus_marks_the_openai_differences() {
    let marked: Vec<String> = cases()
        .iter()
        .filter_map(|case| case.rust_differs.as_ref().map(|why| format!("{}: {why}", case.name)))
        .collect();
    let why = "openai/request.rs image_source: a non-string url, media_type or data";
    assert_eq!(
        marked,
        vec![
            "chat-image-url-number",
            "chat-image-url-true",
            "chat-image-url-object-number",
            "chat-source-base64-null-media-type",
            "chat-source-base64-number-media-type",
            "chat-source-base64-null-data",
            "chat-source-base64-number-data",
            "chat-source-url-number",
            "chat-source-path-number",
            "anth-image-base64-null-media-type",
            "anth-image-base64-number-media-type",
            "anth-image-base64-null-data",
            "anth-image-base64-number-data",
            "anth-image-url-source-number",
            "anth-image-path-source-number",
            "anth-image-url-kind-number",
        ]
        .iter()
        .map(|name| format!("{name}: {why}"))
        .collect::<Vec<String>>(),
        "the marked cases are the differences this task reports and does not fix"
    );
}

/// The 16 marked cases differ today, byte for byte as the report says: each row names the case,
/// the source the Python's `_image_source` puts into the item (basalt @ 0db0a4faa
/// `serve/frontend.py` 169-186) and what `openai/request.rs`'s `image_source` answers instead (the
/// empty string, or the `image/png` default inside the `data:` URL). The case runs through its
/// api's own seam: it must still answer its current value, not the Python's - so the day the other
/// lane fixes `image_source`, this test names the cases whose marks can come off and the corpus
/// comparison picks them up again.
#[test]
fn the_marked_cases_differ_as_reported_until_openai_is_fixed() {
    let expected: [(&str, &str); 16] = [
        ("chat-image-url-number", "5"),
        ("chat-image-url-true", "true"),
        ("chat-image-url-object-number", "7"),
        ("chat-source-base64-null-media-type", "data:None;base64,AAECAw"),
        ("chat-source-base64-number-media-type", "data:5;base64,AAECAw"),
        ("chat-source-base64-null-data", "data:image/png;base64,None"),
        ("chat-source-base64-number-data", "data:image/png;base64,5"),
        ("chat-source-url-number", "5"),
        ("chat-source-path-number", "5"),
        ("anth-image-base64-null-media-type", "data:None;base64,AAECAw"),
        ("anth-image-base64-number-media-type", "data:5;base64,AAECAw"),
        ("anth-image-base64-null-data", "data:image/png;base64,None"),
        ("anth-image-base64-number-data", "data:image/png;base64,5"),
        ("anth-image-url-source-number", "5"),
        ("anth-image-path-source-number", "5"),
        ("anth-image-url-kind-number", "5"),
    ];
    let names: Vec<String> = marked(&cases());
    let mut differs: Vec<String> = Vec::new();
    for (name, wanted) in expected {
        assert!(names.iter().any(|m| m == name), "{name}: the corpus must mark it");
        let case = cases()
            .into_iter()
            .find(|case| case.name == name)
            .expect("a marked case");
        assert!(
            case.out["messages"][0]["content"][0]["source"] != Value::Null,
            "{name}: the record holds the Python's source for the comparison"
        );
        let Outcome::Messages(messages) = translate(&case) else {
            panic!("{name}: the translation must translate");
        };
        let first_image = messages
            .iter()
            .flat_map(|m| &m.content)
            .find_map(|part| match part {
                ContentPart::Image { url } => Some(url.clone()),
                // A video is not the image the mark names: the mapper refuses
                // one (MV1a's next step fills it); were one ever produced the
                // `expect` below still fails the case rather than pass on it.
                ContentPart::Text(_) | ContentPart::Video { .. } => None,
            })
            .expect("a marked case carries an image");
        if first_image == wanted {
            differs.push(format!("{name}: answers the Python's {wanted}"));
        }
    }
    assert!(
        differs.is_empty(),
        "these marked cases now answer the Python's value - the openai/request.rs lane has fixed \
         image_source, drop the marks from gen_mv1a_corpus.py and let the corpus compare them:\n{}",
        differs.join("\n")
    );
}

/// Every refusal of the Responses grid names its param: the part the Python blames, down the
/// `input[i].content[j]` / `input[i].output[j]` / `instructions[j]` path
/// (basalt @ 0db0a4faa `serve/api/responses.py` 56-118). The corpus records it and the comparison
/// above checks it; this pins that the grid really covers the three positions.
#[test]
fn the_responses_refusals_name_their_param() {
    let mut positions: Vec<String> = cases()
        .iter()
        .filter(|case| case.api == "responses")
        .filter_map(|case| case.out.get("refuse"))
        .filter_map(|refusal| refusal["param"].as_str())
        .map(|param| param.split(['.', '[']).next().unwrap_or_default().to_string())
        .collect();
    positions.sort();
    positions.dedup();
    assert_eq!(positions, vec!["input", "instructions"]);
}

/// A refusal's exact message, straight from the seam, for the three spellings the task names: the
/// Responses `file_id` image, and the two text refusals that sit beside an image part in the chat
/// and messages routes (basalt @ 0db0a4faa `serve/api/responses.py` 88-98,
/// `serve/frontend.py` 226-233).
#[test]
fn the_image_refusals_answer_in_the_pythons_words() {
    let refused = |body: Value| match responses_request(&obj(body), None, &ChatDefaults::default(), false) {
        Ok(ask) => panic!("the body must be refused, it translated to: {:?}", ask.gen),
        Err(error) => error,
    };
    let file_id = refused(json!({"model": "basalt", "input": [
        {"type": "message", "role": "user", "content": [{"type": "input_image", "file_id": "f1"}]}]}));
    assert_eq!(
        file_id.message,
        "only images given as image_url (a data: or http(s) URL) are supported; this server keeps no files"
    );
    assert_eq!(file_id.param.as_deref(), Some("input[0].content[0]"));
    assert_eq!(file_id.code.as_deref(), Some("unsupported_parameter"));
    assert_eq!(file_id.status, 400);
    assert_eq!(file_id.kind, "invalid_request_error");

    let chat = json!({"model": "basalt", "messages": [{"role": "user", "content": [
        {"type": "text", "text": 5}, {"type": "image_url", "image_url": "http://x/a.png"}]}]});
    assert_eq!(
        chat_request(&obj(chat), None, &ChatDefaults::default(), false).unwrap_err(),
        "content text must be a string"
    );
    let messages = json!({"model": "basalt", "max_tokens": 16, "messages": [{"role": "user", "content": [
        {"type": "text", "text": 5},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAECAw"}}]}]});
    assert_eq!(
        messages_request(&obj(messages), None, &ChatDefaults::default(), false, true).unwrap_err(),
        "content text must be a string"
    );
}

/// The body as the fields map the translation reads; a body that is not an object is no body at all.
fn obj(body: Value) -> Map<String, Value> {
    if let Value::Object(map) = body {
        map
    } else {
        panic!("the body must be a JSON object, got: {body}")
    }
}
