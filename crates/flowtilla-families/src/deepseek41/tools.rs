//! The tool and tool-call helpers of the DeepSeek-V4.1 chat format, ported
//! from basalt @ 0db0a4faa `serve/models/deepseek41_encoding.py` 78-180:
//! OpenAI-format tool lists and tool calls to their internal spelling and
//! back, the DSML parameter decode, and the Python-`json.dumps` serializer
//! they share.

use std::fmt::Write as _;

use serde_json::{Map, Value};

use crate::deepseek41::encoding::EncodeError;
use flowtilla_models::pyfmt;

/// Serialize a value to a JSON string (basalt @ 0db0a4faa
/// `serve/models/deepseek41_encoding.py` 78-83).
///
/// Python's `except` fallback to `ensure_ascii=True` cannot fire on a JSON
/// value: every `serde_json::Value` serializes with `ensure_ascii=False`.
#[must_use]
pub fn to_json(value: &Value) -> String {
    py_json_dumps(value)
}

/// Extract function definitions with namespace-qualified names (basalt @ 0db0a4faa
/// `serve/models/deepseek41_encoding.py` 86-101).
///
/// # Errors
///
/// [`EncodeError`] carrying the exact message of the Python `ValueError`
/// that [`tool_name_for_encoding`] raises; a malformed input carries the
/// Python `KeyError` key, or a message naming the value Python would have
/// refused with a `TypeError` (no corpus case reaches those).
pub fn tools_from_openai_format(tools: &Value) -> Result<Vec<Value>, EncodeError> {
    let mut functions = Vec::new();
    for tool in as_array(tools, "tools")? {
        let mut function = as_object(require(tool, "function")?, "function")?.clone();
        if let Some(namespace) = tool.get("namespace").filter(|v| !v.is_null()) {
            function.insert("namespace".to_owned(), namespace.clone());
        }
        let name = tool_name_for_encoding(&function)?;
        function.insert("name".to_owned(), Value::String(name));
        let namespace = function.remove("namespace");
        if let Some(namespace) = namespace.as_ref().filter(|v| v.is_object()) {
            if let Some(description) = namespace.get("description").filter(|v| py_truthy(v)) {
                let prefix = py_str_or_err(description)?;
                let own = match function.get("description").filter(|v| py_truthy(v)) {
                    None => String::new(),
                    Some(value) => py_str_or_err(value)?,
                };
                function.insert("description".to_owned(), Value::String(format!("{prefix}\n{own}")));
            }
        }
        functions.push(Value::Object(function));
    }
    Ok(functions)
}

/// Convert OpenAI-format tool calls to internal format (basalt @ 0db0a4faa
/// `serve/models/deepseek41_encoding.py` 127-140).
///
/// # Errors
///
/// [`EncodeError`] carrying the exact message of the Python `ValueError`
/// that [`split_tool_name`] raises; a malformed call carries the Python
/// `KeyError` key, or a message naming the value Python would have refused
/// with a `TypeError` (no corpus case reaches those).
pub fn tool_calls_from_openai_format(tool_calls: &Value) -> Result<Vec<Value>, EncodeError> {
    let mut calls = Vec::new();
    for tool_call in as_array(tool_calls, "tool_calls")? {
        let function = as_object(require(tool_call, "function")?, "function")?;
        // Python: `tool_call.get("namespace") or function.get("namespace")`.
        let namespace = tool_call
            .get("namespace")
            .filter(|v| py_truthy(v))
            .or_else(|| function.get("namespace"));
        let (namespace, name) = split_tool_name(require_in(function, "name")?, namespace)?;
        let mut call = Map::new();
        call.insert("name".to_owned(), Value::String(name));
        call.insert("arguments".to_owned(), require_in(function, "arguments")?.clone());
        if let Some(namespace) = namespace {
            call.insert("namespace".to_owned(), namespace);
        }
        calls.push(Value::Object(call));
    }
    Ok(calls)
}

/// Convert internal tool calls to `OpenAI` format (basalt @ 0db0a4faa
/// `serve/models/deepseek41_encoding.py` 142-157).
///
/// # Errors
///
/// [`EncodeError`] carrying the Python `KeyError` key of a malformed call.
pub fn tool_calls_to_openai_format(tool_calls: &Value) -> Result<Vec<Value>, EncodeError> {
    let mut calls = Vec::new();
    for tool_call in as_array(tool_calls, "tool_calls")? {
        let mut function = Map::new();
        function.insert("name".to_owned(), require(tool_call, "name")?.clone());
        function.insert("arguments".to_owned(), require(tool_call, "arguments")?.clone());
        let mut call = Map::new();
        call.insert("type".to_owned(), Value::String("function".to_owned()));
        call.insert("function".to_owned(), Value::Object(function));
        if let Some(namespace) = tool_call.get("namespace").filter(|v| !v.is_null()) {
            call.insert("namespace".to_owned(), namespace.clone());
        }
        calls.push(Value::Object(call));
    }
    Ok(calls)
}

/// Decode DSML parameters back to a tool call dict (basalt @ 0db0a4faa
/// `serve/models/deepseek41_encoding.py` 159-180). `tool_args` maps a
/// parameter name to its `[value, is_string]` pair, the DSML decode's
/// `(value, is_string_flag)` tuple; `is_string` is the string `"true"` or
/// `"false"`, and only `"true"` JSON-encodes the value.
///
/// # Errors
///
/// [`EncodeError`] carrying the exact message of the Python `ValueError`
/// that [`split_tool_name`] raises, or the message of a `tool_args` value
/// Python could not unpack (no corpus case reaches those).
pub fn decode_dsml_to_arguments(tool_name: &str, tool_args: &Value) -> Result<Value, EncodeError> {
    let mut parts = Vec::new();
    for (key, pair) in as_object(tool_args, "tool_args")? {
        let pair = pair
            .as_array()
            .filter(|pair| pair.len() == 2)
            .ok_or_else(|| EncodeError(format!("tool argument '{key}' must be a [value, is_string] pair")))?;
        let value = if pair[1].as_str() == Some("true") {
            to_json(&pair[0])
        } else {
            py_str(&pair[0])
        };
        parts.push(format!("{}: {value}", to_json(&Value::String(key.clone()))));
    }
    let arguments = format!("{{{}}}", parts.join(", "));
    let (namespace, name) = split_tool_name(&Value::String(tool_name.to_owned()), None)?;
    let mut call = Map::new();
    call.insert("name".to_owned(), Value::String(name));
    call.insert("arguments".to_owned(), Value::String(arguments));
    if let Some(namespace) = namespace {
        call.insert("namespace".to_owned(), namespace);
    }
    Ok(Value::Object(call))
}

/// Split a qualified name and validate any explicit namespace (basalt @ 0db0a4faa
/// `serve/models/deepseek41_encoding.py` 103-117). The JSON `null` namespace
/// is Python's `None`.
fn split_tool_name(name: &Value, namespace: Option<&Value>) -> Result<(Option<Value>, String), EncodeError> {
    let name = name
        .as_str()
        .ok_or_else(|| EncodeError(format!("Tool name must be a string, not {}", py_repr(name))))?;
    // Python's `None` is the JSON null; a null namespace is no namespace.
    let mut namespace = namespace.filter(|v| !v.is_null()).cloned();
    let name = match name.split_once("::") {
        Some((prefix, bare)) => {
            if let Some(ns) = &namespace {
                if *ns != Value::String((*prefix).to_owned()) {
                    return Err(EncodeError(format!(
                        "Conflicting tool namespaces: {} != {prefix}",
                        py_str(ns)
                    )));
                }
            }
            namespace = Some(Value::String((*prefix).to_owned()));
            bare.to_owned()
        }
        None => name.to_owned(),
    };
    if name.contains("::") {
        return Err(EncodeError(format!("Tool name must not contain '::': {name}")));
    }
    if let Some(Value::String(namespace)) = namespace.as_ref() {
        if namespace.contains("::") {
            return Err(EncodeError(format!(
                "Tool namespace must not contain '::': {namespace}"
            )));
        }
    }
    Ok((namespace, name))
}

/// The encoding name of a function definition (basalt @ 0db0a4faa
/// `serve/models/deepseek41_encoding.py` 119-125).
fn tool_name_for_encoding(tool: &Map<String, Value>) -> Result<String, EncodeError> {
    let namespace = match tool.get("namespace") {
        Some(Value::Object(ns)) => Some(require_in(ns, "name")?),
        other => other,
    };
    let (namespace, name) = split_tool_name(require_in(tool, "name")?, namespace)?;
    Ok(match namespace {
        None => name,
        Some(namespace) => format!("{}::{name}", py_str(&namespace)),
    })
}

/// Python's `str()` of a JSON value: a string itself, everything else its
/// [`py_repr`].
fn py_str(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::Array(_) | Value::Object(_) => py_repr(value),
    }
}

/// Python's `repr()` of a JSON value: strings via [`pyfmt::py_repr_str`],
/// numbers as Python spells them, containers with single-quoted items.
fn py_repr(value: &Value) -> String {
    match value {
        Value::String(s) => pyfmt::py_repr_str(s),
        Value::Null => "None".to_owned(),
        Value::Bool(true) => "True".to_owned(),
        Value::Bool(false) => "False".to_owned(),
        Value::Number(n) => py_number(n),
        Value::Array(items) => {
            let items: Vec<String> = items.iter().map(py_repr).collect();
            format!("[{}]", items.join(", "))
        }
        Value::Object(entries) => {
            let entries: Vec<String> = entries
                .iter()
                .map(|(key, value)| format!("{}: {}", pyfmt::py_repr_str(key), py_repr(value)))
                .collect();
            format!("{{{}}}", entries.join(", "))
        }
    }
}

/// A string Python's `+` or f-string would have taken as it is, or the
/// message of the `TypeError` Python raises on anything else (no corpus case
/// reaches it).
fn py_str_or_err(value: &Value) -> Result<String, EncodeError> {
    value
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| EncodeError(format!("expected a string, not {}", py_repr(value))))
}

/// Python's truthiness of a JSON value, for the `or` of
/// [`tool_calls_from_openai_format`].
fn py_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(entries) => !entries.is_empty(),
    }
}

/// A number as Python spells it: ints as ints, floats via [`pyfmt::repr`].
fn py_number(n: &serde_json::Number) -> String {
    if let Some(i) = n.as_i64() {
        i.to_string()
    } else if let Some(u) = n.as_u64() {
        u.to_string()
    } else {
        pyfmt::repr(n.as_f64().unwrap_or(0.0))
    }
}

/// `json.dumps(value, ensure_ascii=False)`: default separators `", "` and
/// `": "`, keys in insertion order, ints as ints, floats via [`pyfmt::repr`],
/// strings escaped the Python way. The crate's [`flowtilla_models::jinja::py_json_dumps`]
/// takes a minijinja value and has no `serde_json::Value` form, so this
/// module keeps its own small serializer.
fn py_json_dumps(value: &Value) -> String {
    let mut out = String::new();
    write_json(value, &mut out);
    out
}

fn write_json(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&py_number(n)),
        Value::String(s) => push_json_escaped(out, s),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_json(item, out);
            }
            out.push(']');
        }
        Value::Object(entries) => {
            out.push('{');
            for (i, (key, value)) in entries.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                push_json_escaped(out, key);
                out.push_str(": ");
                write_json(value, out);
            }
            out.push('}');
        }
    }
}

/// The seven characters `json.dumps` escapes with a letter (Python's
/// `ESCAPE_ASCII`), with their escapes.
const JSON_SHORT_ESCAPES: [(char, &str); 7] = [
    ('"', "\\\""),
    ('\\', "\\\\"),
    ('\n', "\\n"),
    ('\r', "\\r"),
    ('\t', "\\t"),
    ('\u{8}', "\\b"),
    ('\u{c}', "\\f"),
];

/// A string as `json.dumps` escapes it with `ensure_ascii=False`: the seven
/// short escapes above, the other control characters as lowercase `\u00xx`,
/// everything else raw. Nothing HTML is escaped.
fn push_json_escaped(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        if let Some((_, escape)) = JSON_SHORT_ESCAPES.iter().find(|(ch, _)| *ch == c) {
            out.push_str(escape);
        } else if u32::from(c) < 0x20 {
            let _ = write!(out, "\\u{:04x}", u32::from(c));
        } else {
            out.push(c);
        }
    }
    out.push('"');
}

/// Python's `for item in value` over a list argument; the message names what
/// Python would have refused with a `TypeError` (no corpus case reaches it).
fn as_array<'a>(value: &'a Value, what: &str) -> Result<&'a [Value], EncodeError> {
    value
        .as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| EncodeError(format!("'{what}' must be a list")))
}

/// Python's subscript of a dict argument; the message names what Python
/// would have refused with a `TypeError` (no corpus case reaches it).
fn as_object<'a>(value: &'a Value, what: &str) -> Result<&'a Map<String, Value>, EncodeError> {
    value
        .as_object()
        .ok_or_else(|| EncodeError(format!("'{what}' must be an object")))
}

/// Python's `value[key]`; a missing key carries the `KeyError`'s message.
fn require<'a>(value: &'a Value, key: &str) -> Result<&'a Value, EncodeError> {
    value.get(key).ok_or_else(|| EncodeError(format!("'{key}'")))
}

/// Python's `mapping[key]` on a dict; a missing key carries the `KeyError`'s
/// message.
fn require_in<'a>(map: &'a Map<String, Value>, key: &str) -> Result<&'a Value, EncodeError> {
    map.get(key).ok_or_else(|| EncodeError(format!("'{key}'")))
}

// ---- R1b ----

/// Python truthiness of a JSON value: null and false are falsy, the empty
/// string, array and object are falsy, and the number 0 is falsy. Suffixed to
/// stay distinct from helpers the parallel rounds may add to this module.
fn py_truthy_r1b(value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::Null => false,
        serde_json::Value::Bool(flag) => *flag,
        serde_json::Value::Number(number) => number.as_f64().is_none_or(|f| f != 0.0),
        serde_json::Value::String(text) => !text.is_empty(),
        serde_json::Value::Array(items) => !items.is_empty(),
        serde_json::Value::Object(map) => !map.is_empty(),
    }
}

/// The dict-key form of a JSON value: a string stays as it is, anything else
/// uses its JSON text. Python keys by the value itself; the corpus only uses
/// string ids.
fn json_key_r1b(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::String(text) => text.clone(),
        serde_json::Value::Null
        | serde_json::Value::Bool(_)
        | serde_json::Value::Number(_)
        | serde_json::Value::Array(_)
        | serde_json::Value::Object(_) => value.to_string(),
    }
}

/// Merge tool messages into the preceding user message as `tool_result`
/// content blocks; other roles pass through unchanged.
///
/// basalt @ 0db0a4faa `serve/models/deepseek41_encoding.py` 187-233
#[must_use]
pub fn merge_tool_messages(messages: &serde_json::Value) -> serde_json::Value {
    let mut merged: Vec<serde_json::Value> = Vec::new();
    for msg in messages.as_array().into_iter().flatten() {
        // Python deep-copies every message before touching it.
        let msg = msg.clone();
        let role = msg.get("role").and_then(serde_json::Value::as_str).unwrap_or("");
        if role == "tool" {
            let content = msg
                .get("content")
                .cloned()
                .unwrap_or(serde_json::Value::String(String::new()));
            // A tool message carrying content_blocks and a non-string content
            // encodes the blocks themselves as the tool result's content.
            let content = match msg.get("content_blocks") {
                Some(blocks)
                    if py_truthy_r1b(blocks) && !msg.get("content").is_some_and(serde_json::Value::is_string) =>
                {
                    blocks.clone()
                }
                _ => content,
            };
            let tool_block = serde_json::json!({
                "type": "tool_result",
                "tool_use_id": msg
                    .get("tool_call_id")
                    .cloned()
                    .unwrap_or(serde_json::Value::String(String::new())),
                "content": content,
            });
            // Fold into the previous message when it is already a merged
            // user message; otherwise start a new one.
            let folds_in = merged.last().is_some_and(|last| {
                last.get("role").and_then(serde_json::Value::as_str) == Some("user")
                    && last.get("content_blocks").is_some()
            });
            if folds_in {
                if let Some(blocks) = merged
                    .last_mut()
                    .and_then(|last| last.get_mut("content_blocks"))
                    .and_then(serde_json::Value::as_array_mut)
                {
                    blocks.push(tool_block);
                }
            } else {
                merged.push(serde_json::json!({
                    "role": "user",
                    "content_blocks": [tool_block],
                }));
            }
        } else if role == "user" {
            // A user message always ends up with content_blocks: keep the
            // given blocks, or wrap the content as one text block.
            let content_blocks = match msg.get("content_blocks") {
                Some(blocks) if !blocks.is_null() => blocks.clone(),
                _ => {
                    let content = msg
                        .get("content")
                        .cloned()
                        .unwrap_or(serde_json::Value::String(String::new()));
                    if content.is_array() {
                        content
                    } else {
                        serde_json::json!([{"type": "text", "text": content}])
                    }
                }
            };
            // Extend the previous message when it is a user message without
            // a task (an unmerged user turn); otherwise append this one.
            let folds_in = merged.last().is_some_and(|last| {
                last.get("role").and_then(serde_json::Value::as_str) == Some("user")
                    && last.get("content_blocks").is_some()
                    && last.get("task").is_none_or(serde_json::Value::is_null)
            });
            if folds_in {
                if let (Some(blocks), Some(extra)) = (
                    merged
                        .last_mut()
                        .and_then(|last| last.get_mut("content_blocks"))
                        .and_then(serde_json::Value::as_array_mut),
                    content_blocks.as_array(),
                ) {
                    blocks.extend(extra.iter().cloned());
                }
            } else {
                // Keep the structured content and every message-level field.
                let mut new_msg = msg;
                if let Some(map) = new_msg.as_object_mut() {
                    map.insert("content_blocks".to_string(), content_blocks);
                }
                merged.push(new_msg);
            }
        } else {
            merged.push(msg);
        }
    }
    serde_json::Value::Array(merged)
}

/// Put the `tool_result` blocks of each user message back into the
/// `tool_calls` order of the preceding assistant message.
///
/// basalt @ 0db0a4faa `serve/models/deepseek41_encoding.py` 236-269
#[must_use]
pub fn sort_tool_results_by_call_order(messages: &serde_json::Value) -> serde_json::Value {
    let mut last_tool_call_order: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    // Python mutates the caller's list in place and returns it; the port
    // clones, mutates the clone and returns that.
    let mut out = messages.clone();
    for msg in out.as_array_mut().into_iter().flatten() {
        let role = msg.get("role").and_then(serde_json::Value::as_str).unwrap_or("");
        if role == "assistant" && msg.get("tool_calls").is_some_and(py_truthy_r1b) {
            // A new assistant turn with tool calls resets the order map.
            last_tool_call_order.clear();
            if let Some(calls) = msg.get("tool_calls").and_then(serde_json::Value::as_array) {
                for (idx, call) in calls.iter().enumerate() {
                    // Python: `tc.get("id") or tc.get("function", {}).get("id", "")`.
                    let tc_id = [
                        call.get("id"),
                        call.get("function").and_then(|function| function.get("id")),
                    ]
                    .into_iter()
                    .flatten()
                    .find(|value| py_truthy_r1b(value));
                    if let Some(tc_id) = tc_id {
                        last_tool_call_order.insert(json_key_r1b(tc_id), idx);
                    }
                }
            }
        } else if role == "user" && msg.get("content_blocks").is_some_and(py_truthy_r1b) {
            if let Some(blocks) = msg.get("content_blocks").and_then(serde_json::Value::as_array) {
                let is_tool_result = |block: &serde_json::Value| {
                    block.get("type").and_then(serde_json::Value::as_str) == Some("tool_result")
                };
                let tool_count = blocks.iter().filter(|b| is_tool_result(b)).count();
                // Only a message with several results and a known call order
                // is reordered; a single result is left where it is.
                if tool_count > 1 && !last_tool_call_order.is_empty() {
                    let mut sorted: Vec<serde_json::Value> =
                        blocks.iter().filter(|b| is_tool_result(b)).cloned().collect();
                    // Python's `sorted` is stable, as `sort_by_key` is.
                    sorted.sort_by_key(|block| {
                        last_tool_call_order
                            .get(
                                block
                                    .get("tool_use_id")
                                    .and_then(serde_json::Value::as_str)
                                    .unwrap_or(""),
                            )
                            .copied()
                            .unwrap_or(0)
                    });
                    let mut next = 0usize;
                    // The sorted results take the slots the tool_result
                    // blocks occupied; every other block keeps its place.
                    let new_blocks: Vec<serde_json::Value> = blocks
                        .iter()
                        .map(|block| {
                            if is_tool_result(block) {
                                let taken = sorted[next].clone();
                                next += 1;
                                taken
                            } else {
                                block.clone()
                            }
                        })
                        .collect();
                    if let Some(map) = msg.as_object_mut() {
                        map.insert("content_blocks".to_string(), serde_json::Value::Array(new_blocks));
                    }
                }
            }
        }
    }
    out
}

/// Convert `<image>path</image>` text into standard content blocks: one text
/// block per run between the images and one `image_url` block per tag.
///
/// basalt @ 0db0a4faa `serve/models/deepseek41_encoding.py` 276-300
///
/// # Errors
///
/// [`EncodeError`](crate::deepseek41::encoding::EncodeError) carries the exact
/// message of Python's `ValueError`: `Malformed <image>path</image> tag` when
/// a tag marker survives the match pass, and `Image path must not be empty`
/// for an empty path.
pub fn parse_tagged_text(text: &str) -> Result<serde_json::Value, crate::deepseek41::encoding::EncodeError> {
    // Python's IMAGE_TAG_PATTERN is `re.compile(r"<image>(.*?)</image>",
    // re.DOTALL)` (basalt @ 0db0a4faa serve/models/deepseek41_encoding.py 42);
    // the regex is not ported as a const, this is the same pattern.
    let pattern = fancy_regex::Regex::new(r"(?s)<image>(.*?)</image>")
        .map_err(|err| crate::deepseek41::encoding::EncodeError(err.to_string()))?;
    let matches: Vec<fancy_regex::Captures> = pattern
        .captures_iter(text)
        .map(|found| found.map_err(|err| crate::deepseek41::encoding::EncodeError(err.to_string())))
        .collect::<Result<Vec<_>, _>>()?;
    let remaining = pattern.replace_all(text, "");
    if remaining.contains("<image>") || remaining.contains("</image>") {
        return Err(crate::deepseek41::encoding::EncodeError(
            "Malformed <image>path</image> tag".to_string(),
        ));
    }
    if matches.is_empty() {
        return Ok(serde_json::Value::String(text.to_string()));
    }
    let mut blocks: Vec<serde_json::Value> = Vec::new();
    let mut cursor = 0usize;
    for caps in &matches {
        // Group 0 is the whole `<image>path</image>` match; it always
        // participates for this pattern.
        let Some(found) = caps.get(0) else { continue };
        if found.start() > cursor {
            blocks.push(serde_json::json!({"type": "text", "text": &text[cursor..found.start()]}));
        }
        let path = caps.get(1).map_or("", |group| group.as_str());
        if path.is_empty() {
            return Err(crate::deepseek41::encoding::EncodeError(
                "Image path must not be empty".to_string(),
            ));
        }
        blocks.push(serde_json::json!({
            "type": "image_url",
            "image_url": {"url": path},
        }));
        cursor = found.end();
    }
    if cursor < text.len() {
        blocks.push(serde_json::json!({"type": "text", "text": &text[cursor..]}));
    }
    Ok(serde_json::Value::Array(blocks))
}
