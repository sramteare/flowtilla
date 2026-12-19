//! MV1a (lane D): the image parts of all three request APIs - a `/v1/chat/completions`,
//! `/v1/messages` and `/v1/responses` body that carries an image part translates into the engine's
//! [`ContentPart::Image`] exactly as the Python's frontend does, in prompt order, with every
//! refusal in the Python's own words and status.
//!
//! Python: basalt @ 0db0a4faa `serve/frontend.py` 105-107 (`IMAGE_PARTS`, `VIDEO_PARTS`,
//! `VIDEO_OPTIONS`), 164-166 (`_has_image`), 169-179 (`_image_source`), 182-215 (`_video_source`,
//! `_video_item`), 217-241 (`_parts_of`), 678-744 (`openai_to_messages`), 774-837
//! (`anthropic_to_messages`); `serve/api/responses.py` 56-107 (`_content`), 152-158
//! (`_tool_output`), 161-250 (`input_messages`).
//!
//! The corpus is `tests/data/mv1a/images_corpus.jsonl`, generated from the Python by
//! `$BASALT/.venv/bin/python -I crates/flowtilla-api/tests/data/mv1a/gen_mv1a_corpus.py --basalt
//! $BASALT`; never edit it by hand (its README says the same). Its records are what Python
//! produced and nothing re-derived: a message dict exactly as the translator returned it, and a
//! refusal as the exception raised carried it - so the comparison below takes its shape from the
//! record: every key the recorded message holds is compared against the engine's own value for
//! that key, a key the translator did not return (the popped `tool_call_id`, basalt @ 0db0a4faa
//! `serve/frontend.py` 658-661, `serve/api/responses.py` 271-274) is not compared, and a refusal
//! record built from a `ResponsesError` compares every attribute it holds while one built from a
//! plain `ValueError` compares the exception's own name - the Rust seams refuse with the
//! ValueError-equivalent, so the record must say `ValueError` - and its message. The per-route
//! HTTP envelope of a `ValueError` (the 400 `invalid_request_error`, serve/handler.py 863-867) is
//! pinned by the route goldens of LD1/LD5/LD6, not here.
//!
//! Video parts are in scope now that IR-13 has landed: a body that carries a video part translates
//! into the engine's [`ContentPart::Video`] - its source and the raw `fps`/`max_frames` the part
//! asks for - through the same one `normalize`, both sides compared as JSON.

#![allow(clippy::doc_markdown, clippy::unwrap_used, clippy::expect_used)]

use flowtilla_api::anthropic::request::messages_request;
use flowtilla_api::openai::request::{chat_request, ChatDefaults};
use flowtilla_api::responses::request::{responses_request, ResponsesError};
use flowtilla_engine::generate::{document_frame, ChatMessage, ContentPart, Prompt, Role, ToolCall};
use serde_json::{json, Map, Value};

/// The golden corpus, generated from the Python by `gen_mv1a_corpus.py`.
const CORPUS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/mv1a/images_corpus.jsonl");

// ---- the corpus records -----------------------------------------------------------------------------------------

/// One corpus case: the api, the request, the Python's answer, and the mark a skipped case carries:
/// `declared_equivalence` for a non-string source whose two answers are equivalent at the engine,
/// or `rust_differs` (the older, fixable kind), which no case carries anymore.
struct Case {
    name: String,
    api: String,
    req: Map<String, Value>,
    out: Value,
    declared_equivalence: Option<String>,
    rust_differs: Option<String>,
}

impl Case {
    /// Whether the corpus marks the case, so the comparison skips it.
    fn marked(&self) -> bool {
        self.declared_equivalence.is_some() || self.rust_differs.is_some()
    }

    /// The mark's text, whichever mark it is.
    fn mark(&self) -> Option<&str> {
        self.declared_equivalence.as_deref().or(self.rust_differs.as_deref())
    }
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
                declared_equivalence: parsed
                    .get("declared_equivalence")
                    .and_then(Value::as_str)
                    .map(String::from),
                rust_differs: parsed.get("rust_differs").and_then(Value::as_str).map(String::from),
            }
        })
        .collect()
}

// ---- the canonical content parts --------------------------------------------------------------------------------
//
// The ONE normalization of this comparison. It is a single function applied to BOTH sides - the
// recorded content and the engine's parts both pass through `normalize` before they compare - and
// nothing here is ever applied to one side alone.

/// One content piece as the comparison sees it: the text of a text part, an
/// image's source, or a video's source with its `fps`/`max_frames`.
///
/// The image and video sources are kept as the raw recorded `Value`, not a
/// string: the Python writes whatever `_image_source` / `_video_source` (basalt @
/// 0db0a4faa `serve/frontend.py` 169-179, 182-215) answered - `url or path or ""`
/// passes a number or a bool through untouched - and only a `Value::String` can
/// be the engine's [`ContentPart::Image`] or [`ContentPart::Video`] url, so a
/// non-string source shows as a difference instead of vanishing into an empty
/// string. A video's `fps`/`max_frames` are the raw copied JSON values too
/// (`_video_item`'s `item[key] = h[key]`, 239-241): `None` is the key absent,
/// which is how a JSON `null` comes out, and a present value compares as JSON.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Canon {
    Text(String),
    Image(Value),
    Video {
        source: Value,
        fps: Option<Value>,
        max_frames: Option<Value>,
    },
}

/// Merge consecutive text and drop empty text, so a joined string and the parts that joined into
/// it compare equal - the normalization `responses_ld3_request.rs` uses for the same reason:
/// `_parts_of` (basalt @ 0db0a4faa `serve/frontend.py` 217-241) answers a content without media as
/// the one string `_text_of` (86-102) joins, while the engine carries the parts, and an image or a
/// video never joins into text and is never dropped, so the order and byte-content of every url
/// still compare. The one normalization of this file, and both sides come through it.
fn normalize(parts: Vec<Canon>) -> Vec<Canon> {
    let mut out: Vec<Canon> = Vec::new();
    for part in parts {
        match part {
            Canon::Text(text) if text.is_empty() => {}
            Canon::Text(text) => match out.last_mut() {
                Some(Canon::Text(previous)) => previous.push_str(&text),
                Some(Canon::Image(_) | Canon::Video { .. }) | None => out.push(Canon::Text(text)),
            },
            media @ (Canon::Image(_) | Canon::Video { .. }) => out.push(media),
        }
    }
    out
}

/// The recorded content of a Python message as canonical pieces, or the reason the record is not
/// one. The generator records it as the translator returned it: the string `_text_of` joined
/// (basalt @ 0db0a4faa `serve/frontend.py` 86-102) or the list of items `_parts_of` built (217-241,
/// and `serve/api/responses.py` 107 passes `_content`'s parts through it too), and every item that
/// list holds is `{"type": "text", "text": <string>}` (`part.get("text") or ""`, frontend 235),
/// `{"type": "image", "source": ...}` (230) or `{"type": "video", "source": ..., "fps"?,
/// "max_frames"?}` (216-241) - `fps`/`max_frames` present only when the part carried a non-null
/// value, so a key the record omits and a JSON `null` both canonicalise to `None`. A content that
/// is neither a string nor a list, a part kind beyond these three (the translators answer only
/// these for a content that carries media), or a text part whose text is not a string is therefore
/// a record that was edited by hand: `Err` names the case and the comparison fails it - a text part
/// is never coerced to the empty string and dropped.
fn canon_from_recorded(name: &str, content: &Value) -> Result<Vec<Canon>, String> {
    match content {
        Value::String(text) => Ok(vec![Canon::Text(text.clone())]),
        Value::Array(items) => items
            .iter()
            .map(|item| match item.get("type").and_then(Value::as_str) {
                Some("text") => match item.get("text") {
                    Some(Value::String(text)) => Ok(Canon::Text(text.clone())),
                    other => Err(format!(
                        "{name}: the corpus holds a text part whose text is not a string: {other:?} - the \
                         translators answer `part.get(\"text\") or \"\"`, a string, so this record was edited by hand"
                    )),
                },
                Some("image") => Ok(Canon::Image(item.get("source").cloned().unwrap_or(Value::Null))),
                Some("video") => Ok(Canon::Video {
                    source: item.get("source").cloned().unwrap_or(Value::Null),
                    fps: item.get("fps").cloned(),
                    max_frames: item.get("max_frames").cloned(),
                }),
                other => Err(format!(
                    "{name}: the corpus holds a part kind nothing compares: {other:?}"
                )),
            })
            .collect(),
        other @ (Value::Null | Value::Bool(_) | Value::Number(_) | Value::Object(_)) => Err(format!(
            "{name}: the record holds a content as the translator returned it, a string or a list: {other:?}"
        )),
    }
}

/// The engine's content parts as canonical pieces.
fn canon_from_parts(parts: &[ContentPart]) -> Vec<Canon> {
    parts
        .iter()
        .map(|part| match part {
            ContentPart::Text(text) => Canon::Text(text.clone()),
            ContentPart::Image { url } => Canon::Image(Value::String(url.clone())),
            // The engine carries the video's url and the raw `fps`/`max_frames`; a
            // `None` is the key absent (a JSON `null` the part carried never reaches
            // here, exactly as `_video_item` leaves it out), so both sides agree on
            // absent vs present as `Option<Value>`.
            ContentPart::Video { url, fps, max_frames } => Canon::Video {
                source: Value::String(url.clone()),
                fps: fps.clone(),
                max_frames: max_frames.clone(),
            },
            // A document is the text it expands to (TR2); these routes never
            // carry one, and were one ever to appear, its frame is its text.
            ContentPart::Document { name, text } => Canon::Text(document_frame(name, text)),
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

/// What one api's translation answered: the engine's messages, or the refusal in the shape the
/// seam itself gives. The chat and messages seams refuse with a message alone - the 400
/// `invalid_request_error` the route wraps it in (basalt @ 0db0a4faa `serve/handler.py` 863-867)
/// is the route's, pinned by the route goldens of LD1/LD5/LD6, and is claimed nowhere here; the
/// Responses seam refuses with its own error, carrying its status, kind, param and code (basalt @
/// 0db0a4faa `serve/api/responses.py` 36-44).
enum Outcome {
    Messages(Vec<ChatMessage>),
    Refused { message: String },
    ResponsesRefused(ResponsesError),
}

/// The case through its api's own entry point - the one public seam each route calls, the same the
/// request corpus tests of LD1 and LD3 drive.
fn translate(case: &Case) -> Outcome {
    match case.api.as_str() {
        "openai" => match chat_request(&case.req, None, &ChatDefaults::default(), false) {
            Ok(request) => Outcome::Messages(messages_of(&request.input).to_vec()),
            Err(message) => Outcome::Refused { message },
        },
        "anthropic" => match messages_request(&case.req, None, &ChatDefaults::default(), false, true) {
            Ok(request) => Outcome::Messages(messages_of(&request.input).to_vec()),
            Err(message) => Outcome::Refused { message },
        },
        "responses" => match responses_request(&case.req, None, &ChatDefaults::default(), false) {
            Ok(ask) => Outcome::Messages(messages_of(&ask.gen.input).to_vec()),
            Err(error) => Outcome::ResponsesRefused(error),
        },
        other => panic!("the corpus names an unknown api {other:?}"),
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

/// The engine's tool calls in the shape the record holds: the call dict as the translator returned
/// it, `{"function": {"name", "arguments"}}` - `_order_chat_tool_results` (basalt @ 0db0a4faa
/// `serve/frontend.py` 658-661) and `_order_tool_results` (`serve/api/responses.py` 271-274) pop
/// `_call_id` off every call before the translation returns, so the returned call carries no id and
/// the engine's own id is not compared here (LD1 and LD3 pin the call ids, as the tool turn's
/// `tool_call_id` is not). `arguments`: the record holds the value the translator parsed (its
/// `json.loads`, `serve/frontend.py` 697-703) and the engine carries the JSON text, so the text is
/// parsed back for the comparison. Text that parses to no object would mean the record holds
/// `_checked_tool_call`'s `{"arguments": <raw>}` wrap (`serve/frontend.py` 670-674) - the grid
/// sends no such call, so a nameable failure, not a guess, if one ever arrives.
fn rust_tool_calls(calls: &[ToolCall]) -> Value {
    Value::Array(
        calls
            .iter()
            .map(|call| {
                let arguments = match serde_json::from_str::<Value>(&call.arguments) {
                    Ok(object @ Value::Object(_)) => object,
                    parsed => panic!(
                        "the engine carries arguments text the record cannot hold: {:?} parsed to {parsed:?}",
                        call.arguments
                    ),
                };
                json!({"function": {"name": call.name, "arguments": arguments}})
            })
            .collect(),
    )
}

/// The translated messages against the recorded ones. The record is the Python's message dict as
/// it was returned, so its keys set the comparison: the role, the content parts in order (text vs
/// image, every url byte-equal, through the one `normalize` both sides pass) and the `tool_calls`
/// where the message returned any. A `tool_call_id` the record holds (none does - the pop above)
/// compares too; a key the record does not hold is nothing this comparison claims.
fn check_messages(name: &str, expected: &[Value], got: &[ChatMessage], out: &mut Vec<Diff>) {
    differs(out, &format!("{name}: the message count"), &got.len(), &expected.len());
    for (index, (got, expected)) in got.iter().zip(expected).enumerate() {
        let at = format!("{name}[{index}]");
        let expected = expected
            .as_object()
            .unwrap_or_else(|| panic!("{at}: a recorded message is the translator's dict, a JSON object: {expected}"));
        for (key, want) in expected {
            match key.as_str() {
                "role" => differs(
                    out,
                    &format!("{at}: the role"),
                    &got.role,
                    &role_of(want.as_str().unwrap_or("?")),
                ),
                "content" => match canon_from_recorded(&at, want) {
                    Ok(recorded) => differs(
                        out,
                        &format!("{at}: the content parts"),
                        &normalize(canon_from_parts(&got.content)),
                        &normalize(recorded),
                    ),
                    Err(why) => out.push(Diff { detail: why }),
                },
                "tool_calls" => differs(
                    out,
                    &format!("{at}: the tool_calls"),
                    &rust_tool_calls(&got.tool_calls),
                    want,
                ),
                "tool_call_id" => differs(
                    out,
                    &format!("{at}: the tool_call_id"),
                    &got.tool_call_id,
                    &want.as_str().map(String::from),
                ),
                other => panic!(
                    "{at}: the record holds a key nothing compares here: {other:?} - the grid grew a message shape \
                     (reasoning_content and the like are LD1's and LD3's comparisons), extend the grid or the lane, \
                     never the corpus by hand"
                ),
            }
        }
    }
}

/// The refusal against the recorded one - what the Python's exception itself carried, in its exact
/// words. A record built from a `ResponsesError` holds the attributes the object carries (basalt @
/// 0db0a4faa `serve/api/responses.py` 36-44): status, kind, param, code and message, and every one
/// of them compares against the Rust error's own. A record built from any other `ValueError` holds
/// that exception's type name and message: the Rust seams refuse with values, not Python
/// exceptions, and the per-route HTTP envelope of a `ValueError` (the 400 `invalid_request_error`
/// the chat and messages routes wrap it in, `serve/handler.py` 863-867) is pinned by the route
/// goldens of LD1/LD5/LD6, not here - so that record compares that Rust refused, the exception's
/// own name (`is_value_error`: the Rust refusal is the ValueError-equivalent, so the record must
/// name a ValueError) and the message, and nothing else.
fn check_refusal(name: &str, expected: &Value, got: &Outcome, out: &mut Vec<Diff>) {
    let recorded_message = || expected["message"].as_str().unwrap_or("");
    if expected.get("exception").is_some() {
        let message = match got {
            Outcome::Refused { message } | Outcome::ResponsesRefused(ResponsesError { message, .. }) => message,
            Outcome::Messages(_) => {
                out.push(Diff {
                    detail: format!("{name}: the corpus refuses, the translation translated instead"),
                });
                return;
            }
        };
        let exception = expected["exception"].as_str().unwrap_or("");
        if !is_value_error(exception) {
            out.push(Diff {
                detail: format!(
                    "{name}: the record refused with a {exception:?}, not a ValueError: the Rust seams' refusal is \
                     the ValueError-equivalent, so this name describes an exception nothing on the Rust side \
                     answers - confirm its Rust-side equivalent and map it in `is_value_error`, never by hand in \
                     the corpus"
                ),
            });
        }
        differs(
            out,
            &format!("{name}: the refusal message"),
            message,
            &recorded_message().to_string(),
        );
        return;
    }
    let ResponsesError {
        message,
        param,
        code,
        status,
        kind,
    } = match got {
        Outcome::ResponsesRefused(error) => error,
        Outcome::Refused { message } => {
            out.push(Diff {
                detail: format!(
                    "{name}: the record holds a ResponsesError, the translation refused with the plain {message:?}"
                ),
            });
            return;
        }
        Outcome::Messages(_) => {
            out.push(Diff {
                detail: format!("{name}: the corpus refuses, the translation translated instead"),
            });
            return;
        }
    };
    differs(
        out,
        &format!("{name}: the refusal message"),
        message,
        &recorded_message().to_string(),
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
        &kind.to_string(),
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

/// Whether a recorded exception name is one the Rust refusal answers. The Rust seams refuse with
/// plain values and the routes wrap them exactly as the handler wraps a `ValueError` (basalt @
/// 0db0a4faa `serve/handler.py` 863-867), so `ValueError` is the name; a `ValueError` SUBCLASS the
/// generator's `except ValueError` arm could record joins this list once its Rust-side answer has
/// been confirmed here - `ResponsesError` is such a subclass (basalt @ 0db0a4faa
/// `serve/api/responses.py` 36) yet the generator catches it in its own arm and records its
/// attributes, so nothing comes through under that name.
fn is_value_error(exception: &str) -> bool {
    exception == "ValueError"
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
        refused @ (Outcome::Refused { .. } | Outcome::ResponsesRefused(_)) => {
            let message = match refused {
                Outcome::Refused { message } | Outcome::ResponsesRefused(ResponsesError { message, .. }) => {
                    message.as_str()
                }
                Outcome::Messages(_) => unreachable!("the arm's pattern refused"),
            };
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

// ---- the golden corpus -------------------------------------------------------------------------------------------

/// Every case of the corpus: the api's translation against the Python's own translator, every key
/// of the recorded message (the content parts in order, text vs image, every url byte-equal) or the
/// refusal the exception was recorded as - the `ResponsesError`'s every attribute, the plain
/// `ValueError` its message and the fact that Rust refused.
///
/// A case the corpus marks is skipped and its name printed: its `declared_equivalence` sits in the
/// frozen [`ContentPart::Image`], a difference no file can fix, and
/// `the_corpus_marks_the_declared_equivalences` pins the marked list so one can never be added
/// silently.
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
        if case.marked() {
            skipped.push(format!("{} ({})", case.name, case.mark().unwrap_or("?")));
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
        println!("skipped, marked: {}", skipped.join(", "));
    }
}

/// Every unmarked case of one api, for a run that names the api. The three grids exercise three
/// different entry points, and a nextest filter must be able to say which one is being checked.
#[test]
fn the_chat_corpus_translates_images_as_the_python_does() {
    let failures: Vec<String> = cases()
        .iter()
        .filter(|case| case.api == "openai" && !case.marked())
        .flat_map(check_case)
        .map(|diff| diff.detail)
        .collect();
    assert!(failures.is_empty(), "chat:\n{}", failures.join("\n"));
}

#[test]
fn the_messages_corpus_translates_images_as_the_python_does() {
    let failures: Vec<String> = cases()
        .iter()
        .filter(|case| case.api == "anthropic" && !case.marked())
        .flat_map(check_case)
        .map(|diff| diff.detail)
        .collect();
    assert!(failures.is_empty(), "messages:\n{}", failures.join("\n"));
}

#[test]
fn the_responses_corpus_translates_images_as_the_python_does() {
    let failures: Vec<String> = cases()
        .iter()
        .filter(|case| case.api == "responses" && !case.marked())
        .flat_map(check_case)
        .map(|diff| diff.detail)
        .collect();
    assert!(failures.is_empty(), "responses:\n{}", failures.join("\n"));
}

/// The corpus's `declared_equivalence` text, the same words `gen_mv1a_corpus.py` writes.
const DECLARED_EQUIVALENCE: &str = "a non-string source: Python keeps the raw value and load_image refuses it with \
                                    USAGE (basalt @ 0db0a4faa serve/engine/image_source.py 577); Rust answers \"\", \
                                    which the pre-dispatch check refuses with the same USAGE (MV1a step 3)";

/// The cases the corpus marks `declared_equivalence`: the ten whose image source is a raw number
/// or bool, which the frozen [`ContentPart::Image`] (a `String`) can never carry - the Python's
/// `_image_source` (basalt @ 0db0a4faa `serve/frontend.py` 169-179) passes the raw truthy value through
/// and the engine's `load_image` refuses it with the USAGE, while Rust answers `""` and MV1a step
/// 3's pre-dispatch check refuses with the same USAGE: the two answers are equivalent at the
/// engine, so no file can clear these marks. The base64 half of the old `rust_differs` list is
/// fixed - `image_source` formats a present `media_type`/`data` with Python's `str()`, as the
/// f-string does - so the fixable `rust_differs` mark must now be empty. A case may only join
/// either list with its mark in `gen_mv1a_corpus.py`, so one can never be added silently.
#[test]
fn the_corpus_marks_the_declared_equivalences() {
    let cases = cases();
    let declared: Vec<String> = cases
        .iter()
        .filter_map(|case| {
            case.declared_equivalence
                .as_ref()
                .map(|why| format!("{}: {why}", case.name))
        })
        .collect();
    assert_eq!(
        declared,
        [
            "chat-image-url-number",
            "chat-image-url-true",
            "chat-image-url-object-number",
            "chat-source-url-number",
            "chat-source-url-number-with-path",
            "chat-source-path-number",
            "anth-image-url-source-number",
            "anth-image-url-source-number-with-path",
            "anth-image-path-source-number",
            "anth-image-url-kind-number",
        ]
        .iter()
        .map(|name| format!("{name}: {DECLARED_EQUIVALENCE}"))
        .collect::<Vec<String>>(),
        "the marked cases are the declared equivalences, each with the generator's own words"
    );
    let fixable: Vec<String> = cases
        .iter()
        .filter_map(|case| case.rust_differs.as_ref().map(|why| format!("{}: {why}", case.name)))
        .collect();
    assert!(
        fixable.is_empty(),
        "the generic rust_differs mark must stay empty now that image_source formats the base64 \
         source as the f-string does - a new one names a real divergence:\n{}",
        fixable.join("\n")
    );
}

/// Every case the corpus still marks, run through its api's own seam: Rust's CURRENT answer,
/// pinned. For all ten declared equivalences the canonical part Rust produces today is the one
/// empty image url - whatever `image_source` answers now is what the mark stands on. So the test
/// fires both ways: a mark whose answer changes (a `data:` URL `image_source` starts building, a
/// raw value, a refusal, no image at all) fails naming the case, and the corpus comparison above
/// keeps every unmarked case byte-exact. Nothing here hand-types the Python's answer: the expected
/// part is the empty string, the value Rust computes today, never the number or bool the Python
/// kept.
#[test]
fn the_marked_cases_answer_what_rust_answers_today() {
    let cases = cases();
    let mut failures: Vec<String> = Vec::new();
    for case in cases.iter().filter(|case| case.marked()) {
        let name = case.name.as_str();
        // The record must still hold the Python's image part beside the mark: an index into a
        // `Value::Null` is `Value::Null`, so a wrong shape fails here, named, and not in the seam.
        if case.out["messages"][0]["content"][0]["type"] != json!("image") {
            failures.push(format!("{name}: the record must hold the Python's image part"));
        }
        let messages = match translate(case) {
            Outcome::Messages(messages) => messages,
            Outcome::Refused { message } | Outcome::ResponsesRefused(ResponsesError { message, .. }) => {
                failures.push(format!(
                    "{name}: the translation refused with {message:?}, a marked case must still translate"
                ));
                continue;
            }
        };
        let urls: Vec<String> = messages
            .iter()
            .flat_map(|m| &m.content)
            .filter_map(|part| match part {
                ContentPart::Image { url } => Some(url.clone()),
                // A video is not the image the mark names: the mapper refuses one (MV1a's next
                // step fills it); were one ever produced, the comparison below still fails the
                // case by name rather than pass on it. A document is the render's text (TR2),
                // never an image.
                ContentPart::Text(_) | ContentPart::Video { .. } | ContentPart::Document { .. } => None,
            })
            .collect();
        if urls != vec![String::new()] {
            failures.push(format!(
                "{name}: answers {urls:?}, the mark stands on the one empty image url Rust computes today"
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "these marked cases no longer answer what Rust answers today - look the marks in \
         gen_mv1a_corpus.py over:\n{}",
        failures.join("\n")
    );
}

/// Every refusal of the Responses grid names its param: the part the Python blames, down the
/// `input[i].content[j]` / `input[i].output[j]` / `instructions[j]` path
/// (basalt @ 0db0a4faa `serve/api/responses.py` 56-107). The corpus records it and the comparison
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
/// and messages routes (basalt @ 0db0a4faa `serve/api/responses.py` 89-97,
/// `serve/frontend.py` 236-239).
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
