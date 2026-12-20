//! The request's messages as the frontend's message dicts (`LE4b`, split out of
//! `render.rs` for the 400-line cap): basalt @ 0db0a4faa, serve/frontend.py
//! `openai_to_messages` 676-720, `_checked_tool_call` 662-673 and
//! `_order_chat_tool_results` 640-661.

use std::collections::{HashMap, HashSet};

use serde_json::{json, Map, Value};

use crate::generate::{document_frame, expand_documents, ChatMessage, ContentPart, Role, ToolCall};

/// The messages as the frontend's message dicts (basalt @ 0db0a4faa,
/// serve/frontend.py 687-712): `role`, `content` as text or parts, `tool_calls`
/// on the turns that made calls (each checked as `_checked_tool_call` does,
/// frontend.py 662-673) and `tool_call_id` on tool results - never `name`, which
/// `openai_to_messages` does not copy (frontend.py 684-711), and a non-empty
/// `reasoning_content` on ANY role's turn (frontend.py 690-695) - `None` and `""`
/// are the key absent, exactly as Python drops them. The
/// tool-result runs are then put in the assistant's call order and every call id
/// dropped, exactly as `_order_chat_tool_results` does before the template
/// (serve/frontend.py 640-661), so the encoder never sees a call id.
pub(super) fn messages_json(msgs: &[ChatMessage], join_text: bool) -> Result<Value, String> {
    let mut messages = msgs
        .iter()
        .map(|m| message_json(m, join_text))
        .collect::<Result<Vec<Value>, String>>()?;
    order_chat_tool_results(&mut messages);
    Ok(Value::Array(messages))
}

/// The literal marking of one render (basalt @ 0db0a4faa, serve/service.py
/// 1373-1381): an array's messages go through [`mark_think_literals`], a
/// non-array passes through unchanged with nothing marked.
#[must_use]
pub fn marked_messages(
    messages: &Value,
    tools: Option<&Value>,
    tags: &[(String, char)],
) -> (Value, Option<Value>, bool) {
    match messages {
        Value::Array(msgs) => {
            let (marked, marked_tools, changed) = flowtilla_models::literals::mark_think_literals(msgs, tools, tags);
            (Value::Array(marked), marked_tools, changed)
        }
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) | Value::Object(_) => {
            (messages.clone(), tools.cloned(), false)
        }
    }
}

/// The `role` word of a message dict, for the run scan below.
fn role_of(message: &Value) -> Option<&str> {
    message.get("role").and_then(Value::as_str)
}

/// `_order_chat_tool_results` (basalt @ 0db0a4faa, serve/frontend.py 640-661):
/// restore a complete, unambiguous run of tool results to its assistant's call
/// order, then pop every call id. A run is reordered only when its result ids are
/// exactly the preceding assistant's call ids - the same length, every one a
/// non-empty string, neither list with a duplicate, the two sets equal; otherwise
/// the run keeps the order the client sent. The ids are then dropped from the
/// results and the calls, so the encoder's own reordering (which sorts a run
/// whenever every result matches, counts apart) never runs.
fn order_chat_tool_results(messages: &mut [Value]) {
    let n = messages.len();
    let mut i = 0;
    while i < n {
        if role_of(&messages[i]) != Some("tool") {
            i += 1;
            continue;
        }
        let start = i;
        let mut j = i + 1;
        while j < n && role_of(&messages[j]) == Some("tool") {
            j += 1;
        }
        // The preceding assistant's call ids (empty when the run has no
        // assistant before it).
        let call_ids: Vec<String> = if start > 0 && role_of(&messages[start - 1]) == Some("assistant") {
            messages[start - 1]
                .get("tool_calls")
                .and_then(Value::as_array)
                .map_or_else(Vec::new, |calls| {
                    calls
                        .iter()
                        .filter_map(|c| c.get("id").and_then(Value::as_str).map(str::to_string))
                        .collect()
                })
        } else {
            Vec::new()
        };
        // The run's result ids ("" where a result carries no `tool_call_id`, so
        // the run is left alone - Python's `None` is not a str there too).
        let result_ids: Vec<String> = messages[start..j]
            .iter()
            .map(|m| m.get("tool_call_id").and_then(Value::as_str).unwrap_or("").to_string())
            .collect();
        if complete_unambiguous_run(&call_ids, &result_ids) {
            let rank: HashMap<&str, usize> = call_ids
                .iter()
                .enumerate()
                .map(|(pos, id)| (id.as_str(), pos))
                .collect();
            messages[start..j].sort_by_key(|m| {
                let cid = m.get("tool_call_id").and_then(Value::as_str).unwrap_or("");
                rank.get(cid).copied().unwrap_or(usize::MAX)
            });
        }
        i = j;
    }
    for message in messages {
        strip_call_ids(message);
    }
}

/// The reordering condition of serve/frontend.py 650-654: equal lengths, every id
/// a non-empty string, no duplicate on either side, and the two sets equal.
fn complete_unambiguous_run(call_ids: &[String], result_ids: &[String]) -> bool {
    if call_ids.len() != result_ids.len() {
        return false;
    }
    if !call_ids.iter().all(|id| !id.is_empty()) || !result_ids.iter().all(|id| !id.is_empty()) {
        return false;
    }
    let calls: HashSet<&str> = call_ids.iter().map(String::as_str).collect();
    let results: HashSet<&str> = result_ids.iter().map(String::as_str).collect();
    calls.len() == call_ids.len() && results.len() == result_ids.len() && calls == results
}

/// Pop the call ids of one message: `tool_call_id` off a tool result, `id` off
/// each of its assistant's tool calls (serve/frontend.py 657-661).
fn strip_call_ids(message: &mut Value) {
    let Some(obj) = message.as_object_mut() else {
        return;
    };
    obj.remove("tool_call_id");
    if let Some(calls) = obj.get_mut("tool_calls").and_then(Value::as_array_mut) {
        for call in calls {
            if let Some(co) = call.as_object_mut() {
                co.remove("id");
            }
        }
    }
}

/// One message as its dict. The content is one text when it is a single text
/// part, and for the Jinja kind several text parts join into the one string
/// `TextParts` is (serve/frontend.py 75-102); the Qwen4 kind keeps the per-part
/// list its encoder tokenizes on its own (serve/models/qwen4.py 41-42).
fn message_json(m: &ChatMessage, join_text: bool) -> Result<Value, String> {
    let mut map = Map::new();
    map.insert("role".to_string(), json!(role_word(m.role)));
    map.insert("content".to_string(), content_json(&m.content, join_text));
    if !m.tool_calls.is_empty() {
        let calls = m.tool_calls.iter().map(tool_call_json).collect::<Result<Vec<_>, _>>()?;
        map.insert("tool_calls".to_string(), Value::Array(calls));
    }
    if let Some(id) = &m.tool_call_id {
        map.insert("tool_call_id".to_string(), json!(id));
    }
    if let Some(text) = &m.reasoning_content {
        if !text.is_empty() {
            map.insert("reasoning_content".to_string(), json!(text));
        }
    }
    Ok(Value::Object(map))
}

/// The role word `openai_to_messages` writes (basalt @ 0db0a4faa,
/// serve/frontend.py 687). The Anthropic route keeps the `developer` word as
/// sent (781-783), so a [`Role::Developer`] turn reaches the template with
/// that word: the Qwen4 encoder renders it as a system turn
/// (`serve/models/qwen4_encoding.py` 156-158) and the `DeepSeek41` encoder
/// refuses it (`Unknown role: developer`, `deepseek41_encoding.py` 714).
fn role_word(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::Developer => "developer",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
}

/// The content as text or parts: no parts is the empty text
/// (`_parts_of(None)`, serve/frontend.py 220-227), one text part is that text,
/// and several text parts are the one joined string for the Jinja kind
/// (`TextParts`, serve/frontend.py 86-102) or the per-part list for the Qwen4
/// kind. A part list that holds an image is the route's item list either way
/// (serve/frontend.py 228-241): a text item as `{"type": "text", "text": ...}`
/// and an image as `{"type": "image", "source": url}`.
///
/// The document parts go first through [`expand_documents`], as `_parts_of`
/// expands them before the shape is settled (serve/frontend.py 223-224).
fn content_json(parts: &[ContentPart], join_text: bool) -> Value {
    let expanded = expand_documents(parts);
    match &expanded[..] {
        [] => json!(""),
        [ContentPart::Text(text)] => json!(text),
        many if join_text && many.iter().all(|p| matches!(p, ContentPart::Text(_))) => {
            let joined: String = many
                .iter()
                .map(|p| match p {
                    ContentPart::Text(text) => text.as_str(),
                    ContentPart::Image { .. } | ContentPart::Video { .. } | ContentPart::Document { .. } => "",
                })
                .collect();
            json!(joined)
        }
        many => Value::Array(many.iter().map(part_json).collect()),
    }
}

/// One content part as the route's item.
fn part_json(part: &ContentPart) -> Value {
    match part {
        ContentPart::Text(text) => json!({"type": "text", "text": text}),
        // Reached only if a document part outlives [`expand_documents`]; the
        // frame it names is the text document's item (`_text_item`,
        // serve/api/documents.py 553-554).
        ContentPart::Document { name, text } => json!({"type": "text", "text": document_frame(name, text)}),
        ContentPart::Image { url } => json!({"type": "image", "source": url}),
        // `_video_item` (serve/frontend.py 205-215): the source, then each of
        // `VIDEO_OPTIONS` (107: fps, max_frames) the client set, unchanged.
        ContentPart::Video { url, fps, max_frames } => {
            let mut item = Map::new();
            item.insert("type".to_string(), json!("video"));
            item.insert("source".to_string(), json!(url));
            for (key, value) in [("fps", fps), ("max_frames", max_frames)] {
                if let Some(value) = value.as_ref().filter(|v| !v.is_null()) {
                    item.insert(key.to_string(), value.clone());
                }
            }
            Value::Object(item)
        }
    }
}

/// One tool call as the dict the template reads (basalt @ 0db0a4faa,
/// serve/frontend.py 700-711): `{"function": {"name", "arguments"}}` plus the
/// `id` the tool-result reordering reads and then drops. The arguments always
/// reach the template as a mapping: the request's text is parsed
/// (whitespace-only is `{}`, text that does not parse stays as written,
/// frontend.py 700-706), and `_checked_tool_call` (662-673) wraps anything that
/// is not an object as `{"arguments": value}`.
///
/// # Errors
///
/// An empty function name: `_checked_tool_call`'s `ValueError`, a 400.
fn tool_call_json(call: &ToolCall) -> Result<Value, String> {
    if call.name.is_empty() {
        return Err("each tool call must have a string name".to_string());
    }
    let raw = call.arguments.as_str();
    let parsed = if raw.trim().is_empty() {
        json!({})
    } else {
        serde_json::from_str::<Value>(raw).unwrap_or_else(|_| json!(raw))
    };
    let arguments = match parsed {
        Value::Object(_) => parsed,
        Value::Null => json!({}),
        Value::Bool(_) | Value::Number(_) | Value::String(_) | Value::Array(_) => json!({ "arguments": parsed }),
    };
    Ok(json!({
        "id": call.id,
        "function": {"name": call.name, "arguments": arguments},
    }))
}
