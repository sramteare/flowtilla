//! The `OpenAI` chat API: the request's fields, the prompt, and the answer and
//! SSE shapes (single source, `docs/plan.md` §3, closing task C3).
//!
//! Python: `serve/handler.py` 1036-1083 `_openai` with `serve/frontend.py`'s
//! `openai_to_messages` and its `_object_list`/`_parts_of`/`_text_of`, and
//! `serve/api/openai.py`'s writers (`openai_collect` and the chunk writer). The
//! bodies here are those writers' text, byte for byte and key order for key
//! order, so a client sees the same bytes from either server.
//!
//! Translation only, as `docs/plan.md` §3 asks of this crate: no axum type, no
//! router state, no socket and no timeout. The HTTP that surrounds it - reading
//! the body under the payload cap and the socket deadline, the status line, the
//! `Retry-After`, the stream's channel and its write stall - stays in
//! `crates/flowtilla-server/src/routes/chat.rs`, which calls these.

use serde_json::Value;

use flowtilla_engine::generate::FinishReason;

use crate::errors::py_string;

/// `data: [DONE]` (`serve/handler.py` 1074): the frame that ends a streamed
/// answer, whatever ran before it.
pub const DONE_FRAME: &str = "data: [DONE]\n\n";

// The request.

/// Python's `bool(value)` on a JSON value (`serve/handler.py` 1053, 1061
/// read `stream` this way): everything is true except `null`/`false`, a
/// number equal to zero, an empty string, an empty list and an empty object.
#[must_use]
pub fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(on) => *on,
        // `bool(-0.0)` is false too, and `-0.0 == 0.0` compares true here.
        Value::Number(n) => n.as_f64().is_some_and(|number| number != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(fields) => !fields.is_empty(),
    }
}

/// The token cap: `max_completion_tokens` then `max_tokens`, Python's
/// `_checked_max_tokens` (`serve/handler.py` 120-133) whole: a `None` is no
/// budget, `0` is no budget either - `if not picked and v` skips it and asks
/// the next key - `-1` is the rest of the context, which the engine reads as
/// "no cap", and a bool, a non-integer or a number below -1 raises: the 400
/// `serve/handler.py` 845-848 answers, with the checker's own words in
/// `Err`. The first key with a value that is not `0` names the cap, and the
/// keys after it are still checked.
///
/// # Errors
///
/// The checker's own message for a value that is not a whole integer `>= -1`,
/// which is the 400 `invalid_request_error` the route answers with.
pub fn max_new_of(fields: &serde_json::Map<String, Value>) -> Result<u32, String> {
    let mut picked: i64 = 0;
    for key in ["max_completion_tokens", "max_tokens"] {
        let Some(value) = fields.get(key) else { continue };
        if value.is_null() {
            continue;
        }
        // Python's `isinstance(v, int) and not isinstance(v, bool)`: a whole
        // JSON number, no float and no bool - whatever `json.loads` made of
        // `true`. A number over `i64` is a whole positive one for this check.
        let whole = match value {
            Value::Number(n) => n
                .as_i64()
                .or_else(|| n.as_u64().map(|big| i64::try_from(big).unwrap_or(i64::MAX))),
            Value::Null | Value::Bool(_) | Value::String(_) | Value::Array(_) | Value::Object(_) => None,
        };
        let Some(wanted) = whole else {
            return Err(format!("{key}: expected an integer, not {}", py_repr(value)));
        };
        if wanted < -1 {
            return Err(format!("{key}: expected an integer >= -1, not {wanted}"));
        }
        if picked == 0 && wanted != 0 {
            picked = wanted;
        }
    }
    // `-1` is the rest of the context, and the rest of the context is what 0
    // says to the engine; a cap over `u32` is the largest one it can carry.
    Ok(u32::try_from(picked.max(0)).unwrap_or(u32::MAX))
}

/// A JSON value as the Python's `f"{v!r}"` names it in the checker's message:
/// `True`/`False`, a quoted string, a number as it stands (the structured
/// values keep their JSON shape - Python's `repr` would put single quotes in
/// them, and no budget is ever one).
#[must_use]
pub fn py_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::String(text) => format!("'{text}'"),
        Value::Number(n) => n.to_string(),
        Value::Array(_) | Value::Object(_) => value.to_string(),
    }
}

/// The `messages` field as Python's `openai_to_messages` takes it
/// (`serve/frontend.py` 669-675): `_object_list` (`serve/frontend.py`
/// 554-562) first - a missing or `null` field is empty, a double-encoded JSON
/// string decodes, and anything else that is not a list of objects raises
/// `messages must be a list of objects` (a string that is not JSON says so) -
/// then, per message in order, the role must be a non-empty string
/// (`serve/frontend.py` 673-675, "each message must have a string role") and
/// the content one of the shapes [`message_text`] accepts. Every raise is the
/// 400 `invalid_request_error` of `serve/handler.py` 863-867, with the
/// raiser's own words.
///
/// # Errors
///
/// The `ValueError` text of Python's `openai_to_messages` and `_object_list`,
/// which is the message of the 400 the route answers with.
pub fn messages_of(fields: &serde_json::Map<String, Value>) -> Result<Vec<Value>, String> {
    let items: Vec<Value> = match fields.get("messages") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(items)) => items.clone(),
        Some(Value::String(text)) => match serde_json::from_str::<Value>(text) {
            Ok(Value::Array(items)) => items,
            Ok(_) => return Err("messages must be a list of objects".to_string()),
            Err(_) => {
                return Err("messages must be a list of objects (a string was sent that is not JSON)".to_string())
            }
        },
        Some(Value::Bool(_) | Value::Number(_) | Value::Object(_)) => {
            return Err("messages must be a list of objects".to_string())
        }
    };
    // `_object_list`'s `all(isinstance(m, dict))` scans the whole list before
    // the caller reads the first role: one non-object item is the list's own
    // error, whatever the roles say.
    if !items.iter().all(Value::is_object) {
        return Err("messages must be a list of objects".to_string());
    }
    for message in &items {
        let has_role = message
            .get("role")
            .and_then(Value::as_str)
            .is_some_and(|role| !role.is_empty());
        if !has_role {
            return Err("each message must have a string role".to_string());
        }
        message_text(message)?;
    }
    Ok(items)
}

/// One message's text, with the shape rules of Python's `_parts_of`/`_text_of`
/// (`serve/frontend.py` 206-216, 75-92): a string, or a list (or a single
/// object) whose text parts [`part_text`] joins, is its text; a missing or
/// `null` content is no text at all (the empty string to the template - the
/// prompt here is text only); anything else raises the 400 the caller answers.
///
/// # Errors
///
/// The `ValueError` text of Python's `_parts_of` for a content that is none of
/// the shapes it takes.
fn message_text(message: &Value) -> Result<Option<String>, String> {
    match message.get("content") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.clone())),
        Some(Value::Object(part)) => Ok(Some(part_text(part)?)),
        Some(Value::Array(parts)) => {
            let mut text = String::new();
            for part in parts {
                // A non-object part contributes nothing (`_text_of`'s
                // `isinstance(part, dict)`).
                if let Value::Object(part) = part {
                    text.push_str(&part_text(part)?);
                }
            }
            Ok(Some(text))
        }
        Some(Value::Bool(_) | Value::Number(_)) => Err("content must be a string, list, or object".to_string()),
    }
}

/// The text of one content part - `_text_of`'s per-part rule
/// (`serve/frontend.py` 85-91): a `type` of `"text"`, `"input_text"` or
/// missing/`null` carries the part's `text`, a missing or `null` one empty; a
/// `text` that is neither is the raise; every other part type (an image, a
/// video, a part named by a non-string `type`) carries no text here, as the
/// text-only template path skips it (`serve/frontend.py` 218-230 is the
/// image path, and the prompt here has no images yet).
///
/// # Errors
///
/// The `ValueError` text of Python's `_text_of` for a part whose `text` is not
/// a string.
fn part_text(part: &serde_json::Map<String, Value>) -> Result<String, String> {
    let carries_text = match part.get("type") {
        None | Some(Value::Null) => true,
        Some(Value::String(kind)) => kind == "text" || kind == "input_text",
        Some(Value::Bool(_) | Value::Number(_) | Value::Array(_) | Value::Object(_)) => false,
    };
    if !carries_text {
        return Ok(String::new());
    }
    match part.get("text") {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(text)) => Ok(text.clone()),
        Some(_) => Err("content text must be a string".to_string()),
    }
}

/// The prompt text.
///
/// Flowtilla choice: the chat template is the Basalt adapter's (phase 2,
/// `docs/plan.md` §5), and the fake engine answers from its scripted reply
/// whatever the prompt says. This is the messages' text in order, so a real
/// template can replace it without touching the route. A message with no
/// content contributes nothing; a message with content contributes its
/// string or its parts' text ([`message_text`]).
#[must_use]
pub fn prompt_of(messages: &[Value]) -> String {
    messages
        .iter()
        .filter_map(|message| message_text(message).ok().flatten())
        .collect::<Vec<_>>()
        .join("\n")
}

/// The 404 of a model name that serves nothing, in the shape of the API
/// called: `_unknown_model` (`serve/handler.py` 1006-1017) answers the chat
/// path through `serve/api/responses.py` 46-47 `error_body` - `{"error":
/// {"message": ..., "type": "invalid_request_error", "param": "model",
/// "code": "model_not_found"}}`, in that key order - with `model is required`
/// where the request names no model and `The model '<name>' does not exist`
/// where it names one nothing serves.
#[must_use]
pub fn unknown_model_body(name: Option<&str>) -> String {
    let message = match name {
        None => "model is required".to_string(),
        Some(name) => format!("The model '{name}' does not exist"),
    };
    format!(
        "{{\"error\": {{\"message\": {}, \"type\": {}, \"param\": {}, \"code\": {}}}}}",
        py_string(&message),
        py_string("invalid_request_error"),
        py_string("model"),
        py_string("model_not_found")
    )
}

// The answer.

/// The answer's `id`: `chatcmpl-` plus 24 hex characters
/// (`serve/handler.py` 1051). The turn id stands in for the uuid - it is
/// never reused (`docs/design.md` §3.2), so the answer is as unique and as
/// stable across a retry as Python's.
///
/// `turn` is the router's turn number (`TurnId`'s own `u64`): the id shape
/// needs the number, not the router's type.
#[must_use]
pub fn completion_id(turn: u64) -> String {
    format!("chatcmpl-{turn:024x}")
}

/// The `OpenAI` `finish_reason`: `"length"` for the cap and the room,
/// `"tool_calls"` for a reply that ended on a whole tool call, `"stop"` for
/// everything else (`serve/api/openai.py` 52-55 and 150).
#[must_use]
pub fn openai_finish(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Length => "length",
        FinishReason::ToolCalls => "tool_calls",
        FinishReason::Stop | FinishReason::Cancel | FinishReason::Error => "stop",
    }
}

/// One `chat.completion.chunk`, in the Python's key order
/// (`serve/api/openai.py` 70-78). `delta` and `finish` are JSON fragments.
#[must_use]
pub fn chunk(id: &str, model: &str, created: u64, delta: &str, finish: &str) -> String {
    format!(
        "{{\"id\": {}, \"object\": {}, \"created\": {}, \"model\": {}, \"choices\": [{{\"index\": 0, \"delta\": {}, \"finish_reason\": {}}}]}}",
        py_string(id),
        py_string("chat.completion.chunk"),
        created,
        py_string(model),
        delta,
        finish
    )
}

/// The whole answer of a request that is not streamed
/// (`serve/api/openai.py` 173-219 `openai_collect`): the tokens joined, the
/// last chunk's finish reason, and the counts.
#[must_use]
pub fn completion_body(id: &str, model: &str, created: u64, content: &str, finish: &str, tokens: u64) -> String {
    // Python: `"".join(content) or None` - an empty reply is a null content,
    // not an empty string.
    let content = if content.is_empty() {
        "null".to_string()
    } else {
        py_string(content)
    };
    format!(
        "{{\"id\": {}, \"object\": {}, \"created\": {}, \"model\": {}, \"choices\": [{{\"index\": 0, \"message\": {{\"role\": {}, \"content\": {}}}, \"finish_reason\": {}}}], \"usage\": {{\"prompt_tokens\": 0, \"completion_tokens\": {tokens}, \"total_tokens\": {tokens}}}}}",
        py_string(id),
        py_string("chat.completion"),
        created,
        py_string(model),
        py_string("assistant"),
        content,
        py_string(finish),
    )
}
