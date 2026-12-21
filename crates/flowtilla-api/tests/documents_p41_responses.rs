//! P4.1 W2: Responses `input_file` parts through the shared document
//! reader (`documents::expand_documents`), against the `"responses"`
//! section of the goldens `tools/p41_documents_fixtures.py` made from
//! the Python. Each case runs through `responses::request::responses_request`
//! and compares role and content, or the error text plus param and code.
//! A `rust_differs` case compares its `rust_error` with param and code
//! null, and is pinned by name.

#![allow(clippy::doc_markdown, clippy::expect_used, clippy::unwrap_used)]

use flowtilla_api::openai::request::ChatDefaults;
use flowtilla_api::responses::request::responses_request;
use flowtilla_engine::generate::{expand_documents, ChatMessage, ContentPart, Prompt, Role};
use serde_json::{Map, Value};

fn cases() -> Vec<Value> {
    let data: Value =
        serde_json::from_str(include_str!("data/documents/p41_documents.json")).expect("the golden file is JSON");
    data["responses"]
        .as_array()
        .expect("the golden file has a responses list")
        .clone()
}

fn obj(body: Value) -> Map<String, Value> {
    if let Value::Object(map) = body {
        map
    } else {
        panic!("the req must be a JSON object");
    }
}

fn messages_of(
    result: &Result<flowtilla_api::responses::request::ResponsesAsk, flowtilla_api::responses::request::ResponsesError>,
) -> &[ChatMessage] {
    match &result.as_ref().expect("the case must translate").gen.input {
        Prompt::Messages(messages) => messages,
        Prompt::Text(_) | Prompt::Tokens(_) => panic!("the Responses request must carry messages"),
    }
}

/// One canonical content piece: the text a message carries, an image's URL or
/// a video's source.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Canon {
    Text(String),
    Image(String),
    Video(String),
}

/// Merge consecutive text and drop empty text, so a joined string and the
/// parts that joined into it compare equal.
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

/// The golden's content as canonical pieces.
fn canon_from_fixture(content: &Value) -> Vec<Canon> {
    match content {
        Value::String(text) => vec![Canon::Text(text.clone())],
        Value::Array(items) => items
            .iter()
            .map(|item| match item.get("type").and_then(Value::as_str) {
                Some("text") => Canon::Text(item.get("text").and_then(Value::as_str).unwrap_or("").to_string()),
                Some("image") => Canon::Image(item.get("source").and_then(Value::as_str).unwrap_or("").to_string()),
                Some("video") => Canon::Video(item.get("source").and_then(Value::as_str).unwrap_or("").to_string()),
                other => panic!("the golden's content holds a part kind nothing compares: {other:?}"),
            })
            .collect(),
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::Object(_) => Vec::new(),
    }
}

/// The engine's content parts as canonical pieces. A leftover document part
/// is the text it expands to: [`expand_documents`] frames it - blank lines
/// and all - before the comparison, as the Python recorded it.
fn canon_from_parts(parts: &[ContentPart]) -> Vec<Canon> {
    expand_documents(parts)
        .iter()
        .map(|part| match part {
            ContentPart::Text(text) => Canon::Text(text.clone()),
            ContentPart::Image { url } => Canon::Image(url.clone()),
            ContentPart::Video { url, .. } => Canon::Video(url.clone()),
            ContentPart::Document { .. } => panic!("a document part survived expand_documents"),
        })
        .collect()
}

fn role_of(word: &str) -> Role {
    match word {
        "system" => Role::System,
        "user" => Role::User,
        "assistant" => Role::Assistant,
        "tool" => Role::Tool,
        other => panic!("the golden names an unknown role {other:?}"),
    }
}

fn option_of(value: &Value) -> Option<String> {
    value.as_str().map(String::from)
}

#[test]
fn responses_section_is_not_empty() {
    assert!(!cases().is_empty(), "no responses cases: a vacuous pass");
}

#[test]
fn responses_match_the_python_goldens() {
    for case in cases() {
        let name = case["name"].as_str().expect("case has a name");
        let result = responses_request(&obj(case["req"].clone()), None, &ChatDefaults::default(), false);
        if let Some(rust_error) = case.get("rust_differs") {
            assert!(rust_error.is_string(), "case {name}: rust_differs is a reason");
            let rust_error = case["rust_error"].as_str().expect("rust_differs case has rust_error");
            let Err(error) = result else {
                panic!("case {name}: must refuse with the rust_error, it translated")
            };
            assert_eq!(error.message, rust_error, "case {name}");
            assert_eq!(error.param, None, "case {name}");
            assert_eq!(error.code, None, "case {name}");
            continue;
        }
        if let Some(expected_messages) = case["out"].get("messages") {
            let got_messages = messages_of(&result);
            let expected = expected_messages.as_array().expect("messages is a list");
            assert_eq!(got_messages.len(), expected.len(), "case {name}: message count");
            for (got, expected) in got_messages.iter().zip(expected) {
                assert_eq!(
                    got.role,
                    role_of(expected["role"].as_str().expect("expected message has a role")),
                    "case {name}: role"
                );
                assert_eq!(
                    normalize(canon_from_parts(&got.content)),
                    normalize(canon_from_fixture(&expected["content"])),
                    "case {name}: content"
                );
            }
            continue;
        }
        if let Some(expected_error) = case["out"].get("error").and_then(Value::as_str) {
            let Err(error) = result else {
                panic!("case {name}: must refuse with {expected_error:?}, it translated")
            };
            assert_eq!(error.message, expected_error, "case {name}");
            assert_eq!(error.param, option_of(&case["out"]["param"]), "case {name}");
            assert_eq!(error.code, option_of(&case["out"]["code"]), "case {name}");
            continue;
        }
        panic!("case {name}: out has neither messages nor error");
    }
}

#[test]
fn rust_differs_cases_are_pinned() {
    let all = cases();
    let mut names: Vec<&str> = all
        .iter()
        .filter(|case| case.get("rust_differs").is_some())
        .map(|case| case["name"].as_str().expect("case has a name"))
        .collect();
    names.sort_unstable();
    assert_eq!(names, ["docx_input_file", "file_url_input_file", "pdf_input_file"]);
}
