//! Ported from deepseek-ai/DeepSeek-V4.1-Flash-1017 encoding/encoding.py (MIT License, Copyright (c) 2023 DeepSeek; see NOTICE), as vendored by Basalt (basalt @ 0db0a4faa serve/models/deepseek41_encoding.py).
//!
//! The special tokens, task tokens and message templates of the V4.1 chat
//! format, plus the error and option types the later rounds share. The
//! templates keep their `{placeholders}` verbatim; the rendering rounds fill
//! them in by hand.

// Special tokens (basalt @ 0db0a4faa serve/models/deepseek41_encoding.py
// 31-41). The image tag regex is not a const; the images round owns it.
pub const BOS_TOKEN: &str = "<｜begin▁of▁sentence｜>";
pub const EOS_TOKEN: &str = "<｜end▁of▁sentence｜>";
pub const THINKING_START_TOKEN: &str = "<think>";
pub const THINKING_END_TOKEN: &str = "</think>";
pub const DSML_TOKEN: &str = "｜DSML｜";

pub const USER_SP_TOKEN: &str = "<｜User｜>";
pub const ASSISTANT_SP_TOKEN: &str = "<｜Assistant｜>";
pub const LATEST_REMINDER_SP_TOKEN: &str = "<｜latest_reminder｜>";

pub const IMAGE_PLACEHOLDER: &str = "<｜deepseek_image｜>";

/// The task special tokens of the internal classification tasks, in the
/// Python's dict order (basalt @ 0db0a4faa `serve/models/deepseek41_encoding.py`
/// 45-53).
pub const DS_TASK_SP_TOKENS: [(&str, &str); 6] = [
    ("action", "<｜action｜>"),
    ("query", "<｜query｜>"),
    ("authority", "<｜authority｜>"),
    ("domain", "<｜domain｜>"),
    ("title", "<｜title｜>"),
    ("read_url", "<｜read_url｜>"),
];

/// The special token for an internal task name, `None` when the name is not
/// one of the six (Python's `DS_TASK_SP_TOKENS.get(name)`).
#[must_use]
pub fn task_token(name: &str) -> Option<&'static str> {
    DS_TASK_SP_TOKENS
        .iter()
        .find(|(task, _)| *task == name)
        .map(|(_, token)| *token)
}

/// Whether `name` is one of the six internal task names (Python's
/// `VALID_TASKS`).
#[must_use]
pub fn is_valid_task(name: &str) -> bool {
    task_token(name).is_some()
}

// Message templates (basalt @ 0db0a4faa serve/models/deepseek41_encoding.py
// 59-71); the `{placeholders}` stay verbatim.
pub const SYSTEM_MSG_TEMPLATE: &str = "{content}";
pub const USER_MSG_TEMPLATE: &str = "{content}";
pub const LATEST_REMINDER_MSG_TEMPLATE: &str = "{content}";
/// The Python builds this one as `"{reasoning}{content}{tool_calls}" + eos_token`.
pub const ASSISTANT_MSG_TEMPLATE: &str = "{reasoning}{content}{tool_calls}<｜end▁of▁sentence｜>";
pub const ASSISTANT_MSG_WO_EOS_TEMPLATE: &str = "{reasoning}{content}{tool_calls}";
pub const THINKING_TEMPLATE: &str = "{reasoning_content}";
pub const RESPONSE_FORMAT_TEMPLATE: &str =
    "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{schema}";
pub const TOOL_OUTPUT_TEMPLATE: &str = "<tool_result>{content}</tool_result>";

/// Carries the exact message of the Python exception; `Display` prints it.
#[derive(Debug)]
pub struct EncodeError(pub String);

impl std::fmt::Display for EncodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for EncodeError {}

/// The two values `encode_messages` accepts for `thinking_mode` (Python 599).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Thinking,
    Chat,
}

impl Mode {
    /// The mode named by `s` (basalt @ 0db0a4faa `serve/models/deepseek41_encoding.py`
    /// 599-600).
    ///
    /// # Errors
    ///
    /// Any other string: Python raises a `ValueError` whose message is
    /// `Invalid thinking_mode` followed by the offending value in backticks.
    pub fn parse(s: &str) -> Result<Mode, EncodeError> {
        match s {
            "thinking" => Ok(Mode::Thinking),
            "chat" => Ok(Mode::Chat),
            other => Err(EncodeError(format!("Invalid thinking_mode `{other}`"))),
        }
    }
}

/// The keyword arguments of `encode_messages` (basalt @ 0db0a4faa
/// `serve/models/deepseek41_encoding.py` 815-822).
#[derive(Debug)]
pub struct EncodeOptions {
    /// Python has no default for this (a required argument); [`Default`]
    /// picks [`Mode::Thinking`].
    pub thinking_mode: Mode,
    /// Python's `reasoning_effort`: a string or an int, `None` when absent.
    pub reasoning_effort: Option<serde_json::Value>,
    /// Python default `True`.
    pub drop_thinking: bool,
    /// Python default `True`.
    pub add_default_bos_token: bool,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            thinking_mode: Mode::Thinking,
            reasoning_effort: None,
            drop_thinking: true,
            add_default_bos_token: true,
        }
    }
}

// ---- R1d ----

// TEMP until R1a: the real `to_json` lives in `deepseek41_tools.rs`
// (basalt @ 0db0a4faa `serve/models/deepseek41_encoding.py` 78-83,
// `json.dumps(value, ensure_ascii=False)` with an `ensure_ascii=True`
// retry) and the integration step swaps this stand-in for it. It is NOT
// built on `crate::jinja::py_json_dumps` as first planned: that function
// takes a `minijinja::Value`, the crate's order-preserving converter for it
// is private, minijinja's own serde conversion sorts keys (`BTreeMap`), and
// copying the private machinery would trip the jscpd gate. This stand-in is
// self-contained: `", "`/`": "` separators, insertion order, ints exact,
// floats via [`crate::pyfmt::repr`], Python-style string escapes.
fn to_json(v: &serde_json::Value) -> String {
    let mut out = String::new();
    dump_json(v, &mut out);
    out
}

const JSON_ESCAPES: [(char, &str); 7] = [
    ('"', "\\\""),
    ('\\', "\\\\"),
    ('\n', "\\n"),
    ('\r', "\\r"),
    ('\t', "\\t"),
    ('\u{8}', "\\b"),
    ('\u{c}', "\\f"),
];

fn dump_json(v: &serde_json::Value, out: &mut String) {
    use std::fmt::Write as _;
    match v {
        serde_json::Value::Null => out.push_str("null"),
        serde_json::Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else if let Some(f) = n.as_f64() {
                out.push_str(&crate::pyfmt::repr(f));
            }
        }
        serde_json::Value::String(s) => {
            out.push('"');
            for c in s.chars() {
                match JSON_ESCAPES.iter().find(|(ch, _)| *ch == c) {
                    Some((_, esc)) => out.push_str(esc),
                    None if u32::from(c) < 0x20 => {
                        let _ = write!(out, "\\u{:04x}", u32::from(c));
                    }
                    None => out.push(c),
                }
            }
            out.push('"');
        }
        serde_json::Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                dump_json(item, out);
            }
            out.push(']');
        }
        serde_json::Value::Object(map) => {
            out.push('{');
            for (i, (key, item)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                dump_json(&serde_json::Value::String(key.clone()), out);
                out.push_str(": ");
                dump_json(item, out);
            }
            out.push('}');
        }
    }
}

/// The DSML tag names, each with its leading space (basalt @ 0db0a4faa
/// `serve/models/deepseek41_encoding.py` 431-433).
pub const TOOL_CALLS_BLOCK_NAME: &str = " calls";
pub const TOOL_CALL_TAG_NAME: &str = " invoke";
pub const TOOL_PARAMETER_TAG_NAME: &str = " parameter";

/// The numeric budget of each effort name, in the Python dict's order
/// (basalt @ 0db0a4faa `serve/models/deepseek41_encoding.py` 451-455).
pub const REASONING_EFFORT_MAPPINGS: [(&str, i64); 3] = [("low", 50), ("high", 75), ("max", 100)];

/// The effort name used when the request gives none (basalt @ 0db0a4faa
/// `serve/models/deepseek41_encoding.py` 456).
pub const DEFAULT_REASONING_EFFORT: &str = "high";

/// The effort prefix with its `{budget}` placeholder kept verbatim; the
/// rendering fills it in by hand (basalt @ 0db0a4faa
/// `serve/models/deepseek41_encoding.py` 446-449).
pub const REASONING_EFFORT_TEMPLATE: &str =
    "Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n";

/// The tools section of the system prompt with its placeholders kept
/// verbatim; [`render_tools`] fills them in by hand (basalt @ 0db0a4faa
/// `serve/models/deepseek41_encoding.py` 483-507).
pub const TOOLS_TEMPLATE: &str = r#"## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<{dsml_token}{tc_block_name}>" block like the following:

<{dsml_token}{tc_block_name}>
<{dsml_token}{tool_call_tag_name} name="$TOOL_NAME">
<{dsml_token}{tool_parameter_tag_name} name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</{dsml_token}{tool_parameter_tag_name}>
...
</{dsml_token}{tool_call_tag_name}>
<{dsml_token}{tool_call_tag_name} name="$TOOL_NAME2">
...
</{dsml_token}{tool_call_tag_name}>
</{dsml_token}{tc_block_name}>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by {thinking_start_token}), you MUST output your complete reasoning inside {thinking_start_token}...{thinking_end_token} BEFORE any tool calls or final response.

Otherwise, output directly after {thinking_end_token} with tool calls or final response.

### Available Tool Schemas

{tool_schemas}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
"#;

/// Python's `str()` of an effort value, for the error message of
/// [`render_reasoning_effort`] (basalt @ 0db0a4faa
/// `serve/models/deepseek41_encoding.py` 467-471). Scalars follow Python;
/// containers fall back to JSON (Python's `repr` quotes their strings
/// singly — an untested corner).
fn py_str(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::Null => "None".to_string(),
        serde_json::Value::Bool(true) => "True".to_string(),
        serde_json::Value::Bool(false) => "False".to_string(),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                i.to_string()
            } else if let Some(u) = n.as_u64() {
                u.to_string()
            } else if let Some(f) = n.as_f64() {
                crate::pyfmt::repr(f)
            } else {
                String::new()
            }
        }
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Array(_) | serde_json::Value::Object(_) => to_json(v),
    }
}

/// Python's `list(REASONING_EFFORT_MAPPINGS)` as the error message shows it,
/// `['low', 'high', 'max']` (basalt @ 0db0a4faa
/// `serve/models/deepseek41_encoding.py` 470).
fn effort_names_repr() -> String {
    let names: Vec<String> = REASONING_EFFORT_MAPPINGS
        .iter()
        .map(|(name, _)| format!("'{name}'"))
        .collect();
    format!("[{}]", names.join(", "))
}

/// The budget of a valid effort (Python's check, basalt @ 0db0a4faa
/// `serve/models/deepseek41_encoding.py` 467): an integer within
/// [1, 100], or a name of [`REASONING_EFFORT_MAPPINGS`].
fn effort_budget(effort: &serde_json::Value) -> Option<i64> {
    match effort {
        serde_json::Value::Number(n) => {
            let i = n.as_i64()?;
            if (1..=100).contains(&i) {
                Some(i)
            } else {
                None
            }
        }
        serde_json::Value::String(s) => REASONING_EFFORT_MAPPINGS
            .iter()
            .find(|(name, _)| name == s)
            .map(|(_, budget)| *budget),
        serde_json::Value::Null
        | serde_json::Value::Bool(_)
        | serde_json::Value::Array(_)
        | serde_json::Value::Object(_) => None,
    }
}

/// The V4.1 numeric reasoning effort prefix: rendered only at message index
/// 0 in thinking mode (basalt @ 0db0a4faa `serve/models/deepseek41_encoding.py`
/// 459-476). `effort` is `None` for Python's `None` (a JSON null), which
/// takes [`DEFAULT_REASONING_EFFORT`].
///
/// # Errors
///
/// An effort that is neither an integer within [1, 100] nor a name of
/// [`REASONING_EFFORT_MAPPINGS`]: Python raises a `ValueError` whose exact
/// message [`EncodeError`] carries.
pub fn render_reasoning_effort(
    index: i64,
    thinking_mode: &str,
    effort: Option<&serde_json::Value>,
) -> Result<String, EncodeError> {
    let default = serde_json::Value::String(DEFAULT_REASONING_EFFORT.to_string());
    let effort = effort.unwrap_or(&default);
    let Some(budget) = effort_budget(effort) else {
        return Err(EncodeError(format!(
            "Invalid reasoning effort for deepseek_v41: {}, should be int within [1,100] or {}",
            py_str(effort),
            effort_names_repr()
        )));
    };
    if index == 0 && thinking_mode == "thinking" {
        Ok(REASONING_EFFORT_TEMPLATE.replace("{budget}", &budget.to_string()))
    } else {
        Ok(String::new())
    }
}

/// Render tool schemas into the V4.1 system prompt format (basalt @ 0db0a4faa
/// `serve/models/deepseek41_encoding.py` 511-523).
#[must_use]
pub fn render_tools(tools: &[serde_json::Value]) -> String {
    let schemas: Vec<String> = tools.iter().map(to_json).collect();
    TOOLS_TEMPLATE
        .replace("{dsml_token}", DSML_TOKEN)
        .replace("{tc_block_name}", TOOL_CALLS_BLOCK_NAME)
        .replace("{tool_call_tag_name}", TOOL_CALL_TAG_NAME)
        .replace("{tool_parameter_tag_name}", TOOL_PARAMETER_TAG_NAME)
        .replace("{thinking_start_token}", THINKING_START_TOKEN)
        .replace("{thinking_end_token}", THINKING_END_TOKEN)
        .replace("{tool_schemas}", &schemas.join("\n"))
}

/// Encode tool call arguments into V4.1 DSML parameter format (basalt @
/// 0db0a4faa `serve/models/deepseek41_encoding.py` 526-561). `arguments` is
/// normally a JSON object; a JSON string is parsed (up to twice, so a
/// double-encoded object works too), and a value that is still not an object
/// is wrapped as `{"arguments": <the original>}`. String values are written
/// as-is with `string="true"`, every other type as JSON with `string="false"`.
///
/// # Errors
///
/// A `tool_call` without an `arguments` key: Python raises a `KeyError` whose
/// message [`EncodeError`] carries.
pub fn encode_arguments_to_dsml(tool_call: &serde_json::Value) -> Result<String, EncodeError> {
    let raw = tool_call
        .get("arguments")
        .ok_or_else(|| EncodeError("'arguments'".to_string()))?;
    let mut arguments = raw.clone();
    if !arguments.is_object() {
        // Tolerate JSON strings, including double-encoded ones.
        for _ in 0..2 {
            match &arguments {
                serde_json::Value::String(s) => match serde_json::from_str::<serde_json::Value>(s) {
                    Ok(parsed) => arguments = parsed,
                    Err(_) => break,
                },
                serde_json::Value::Null
                | serde_json::Value::Bool(_)
                | serde_json::Value::Number(_)
                | serde_json::Value::Array(_)
                | serde_json::Value::Object(_) => break,
            }
        }
        if !arguments.is_object() {
            arguments = serde_json::json!({ "arguments": raw });
        }
    }
    let mut parts: Vec<String> = Vec::new();
    if let Some(map) = arguments.as_object() {
        for (key, value) in map {
            let is_str = value.is_string();
            let rendered = if is_str {
                value.as_str().map_or_else(String::new, ToString::to_string)
            } else {
                to_json(value)
            };
            parts.push(format!(
                "<{DSML_TOKEN}{TOOL_PARAMETER_TAG_NAME} name=\"{key}\" string=\"{is_str}\">{rendered}</{DSML_TOKEN}{TOOL_PARAMETER_TAG_NAME}>"
            ));
        }
    }
    Ok(parts.join("\n"))
}

/// Find the index of the last user message, -1 when there is none (basalt @
/// 0db0a4faa `serve/models/deepseek41_encoding.py` 564-584). A
/// mid-conversation system message counts as a user message; a user message
/// whose `content_blocks` hold only tool results does not start a new turn.
#[must_use]
pub fn find_last_user_index(messages: &[serde_json::Value]) -> i64 {
    let mut last_user_index = -1;
    for idx in (0..messages.len()).rev() {
        let msg = &messages[idx];
        let role = msg.get("role").and_then(serde_json::Value::as_str);
        let counts_as_user = role == Some("user") || (role == Some("system") && idx > 0);
        if !counts_as_user {
            continue;
        }
        let only_tool_results = match msg.get("content_blocks") {
            Some(serde_json::Value::Array(list)) if !list.is_empty() => !list.iter().any(|block| {
                matches!(
                    block.get("type").and_then(serde_json::Value::as_str),
                    Some("text" | "image" | "image_url")
                )
            }),
            _ => false,
        };
        if only_tool_results {
            continue;
        }
        last_user_index = i64::try_from(idx).unwrap_or(-1);
        break;
    }
    last_user_index
}

// ---- R2b ----

// TEMP until R2a: the rendering round owns `render_message`; until it lands
// this stand-in keeps the encoder entry points compiling. Every corpus case
// that reaches it panics - the expected red run of this round. The panic
// message carries the marker the parity test counts on.
fn render_message(
    index: i64,
    messages: &[serde_json::Value],
    thinking_mode: &str,
    drop_thinking: bool,
    reasoning_effort: Option<&serde_json::Value>,
) -> Result<String, EncodeError> {
    let _ = (index, messages, thinking_mode, drop_thinking, reasoning_effort);
    panic!("render_message: TEMP until R2a")
}

/// Reject image placeholder tokens in the textual fields of one message, the
/// check Python runs before merging can discard them (basalt @ 0db0a4faa
/// `serve/models/deepseek41_encoding.py` 358-370, 830-831).
fn reject_image_sp_tokens(msg: &serde_json::Value) -> Result<(), EncodeError> {
    for (field, message) in [
        (
            "content",
            format!(
                "Message content contains image special token '{IMAGE_PLACEHOLDER}'. \
                 Images should be provided as image content blocks."
            ),
        ),
        (
            "reasoning_content",
            format!("reasoning_content contains image special token '{IMAGE_PLACEHOLDER}'"),
        ),
    ] {
        if msg
            .get(field)
            .and_then(serde_json::Value::as_str)
            .is_some_and(|text| text.contains(IMAGE_PLACEHOLDER))
        {
            return Err(EncodeError(message));
        }
    }
    Ok(())
}

/// Python truthiness, for the `tools` check of the drop override (the R1b
/// helper of `deepseek41_tools.rs` is private to that module).
#[must_use]
fn py_truthy_r2b(value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::Null => false,
        serde_json::Value::Bool(flag) => *flag,
        serde_json::Value::Number(number) => number.as_f64().is_some_and(|f| f != 0.0),
        serde_json::Value::String(text) => !text.is_empty(),
        serde_json::Value::Array(items) => !items.is_empty(),
        serde_json::Value::Object(map) => !map.is_empty(),
    }
}

#[must_use]
fn mode_str(mode: Mode) -> &'static str {
    match mode {
        Mode::Thinking => "thinking",
        Mode::Chat => "chat",
    }
}

/// Drop `reasoning_content` and the non-essential messages before the last
/// user message (basalt @ 0db0a4faa `serve/models/deepseek41_encoding.py`
/// 754-772).
#[must_use]
fn drop_thinking_messages(messages: &[serde_json::Value]) -> Vec<serde_json::Value> {
    let last_user_index = find_last_user_index(messages);
    let mut result: Vec<serde_json::Value> = Vec::new();
    for (pos, msg) in messages.iter().enumerate() {
        let index = i64::try_from(pos).unwrap_or(i64::MAX);
        let role = msg.get("role").and_then(serde_json::Value::as_str).unwrap_or("");
        let keeps = matches!(
            role,
            "user" | "system" | "tool" | "latest_reminder" | "direct_search_results"
        ) || index >= last_user_index;
        if keeps {
            result.push(msg.clone());
        } else if role == "assistant" {
            // Python shallow-copies the assistant message and pops the key.
            let mut msg = msg.clone();
            if let Some(map) = msg.as_object_mut() {
                map.remove("reasoning_content");
            }
            result.push(msg);
        }
    }
    result
}

/// Encode preprocessed text-only messages into the V4.1 prompt format
/// (basalt @ 0db0a4faa `serve/models/deepseek41_encoding.py` 775-812).
fn encode_messages_text(
    messages: &[serde_json::Value],
    thinking_mode: &str,
    context: Option<&[serde_json::Value]>,
    drop_thinking: bool,
    add_default_bos_token: bool,
    reasoning_effort: Option<&serde_json::Value>,
) -> Result<String, EncodeError> {
    let context: &[serde_json::Value] = context.unwrap_or(&[]);
    let full_messages: Vec<serde_json::Value> = context.iter().chain(messages.iter()).cloned().collect();
    let mut prompt = String::new();
    if add_default_bos_token && context.is_empty() {
        prompt.push_str(BOS_TOKEN);
    }
    // Any message carrying tools turns the drop off for the whole prompt.
    let mut effective_drop_thinking = drop_thinking;
    if full_messages
        .iter()
        .any(|msg| msg.get("tools").is_some_and(py_truthy_r2b))
    {
        effective_drop_thinking = false;
    }
    let drops = thinking_mode == "thinking" && effective_drop_thinking;
    let dropped_full = if drops {
        drop_thinking_messages(&full_messages)
    } else {
        Vec::new()
    };
    let (render_list, num_to_render, context_len): (&[serde_json::Value], i64, i64) = if drops {
        let dropped_context = drop_thinking_messages(context);
        let full_len = i64::try_from(dropped_full.len()).unwrap_or(i64::MAX);
        let num_to_render = full_len - i64::try_from(dropped_context.len()).unwrap_or(i64::MAX);
        (dropped_full.as_slice(), num_to_render, full_len - num_to_render)
    } else {
        (
            full_messages.as_slice(),
            i64::try_from(messages.len()).unwrap_or(i64::MAX),
            i64::try_from(context.len()).unwrap_or(i64::MAX),
        )
    };
    for idx in 0..num_to_render {
        prompt.push_str(&render_message(
            idx + context_len,
            render_list,
            thinking_mode,
            effective_drop_thinking,
            reasoning_effort,
        )?);
    }
    Ok(prompt)
}

/// The body of the `encode_messages` entry points (basalt @ 0db0a4faa
/// `serve/models/deepseek41_encoding.py` 815-849).
fn encode_core(
    messages: &serde_json::Value,
    context: Option<&serde_json::Value>,
    opts: &EncodeOptions,
) -> Result<(String, Vec<serde_json::Value>), EncodeError> {
    let Some(message_list) = messages.as_array() else {
        return Err(EncodeError(
            "encode_messages: `messages` must be a JSON array".to_owned(),
        ));
    };
    let context_list: Vec<serde_json::Value> = match context {
        None => Vec::new(),
        Some(serde_json::Value::Array(list)) => list.clone(),
        Some(_) => {
            return Err(EncodeError(
                "encode_messages: `context` must be a JSON array".to_owned(),
            ))
        }
    };
    // Python validates before merging, which can discard message-level fields.
    for msg in context_list.iter().chain(message_list.iter()) {
        reject_image_sp_tokens(msg)?;
    }
    let merged_context = crate::deepseek41_tools::merge_tool_messages(&serde_json::Value::Array(context_list));
    let merged_messages = crate::deepseek41_tools::merge_tool_messages(messages);
    let context_len = merged_context.as_array().map_or(0, Vec::len);
    let mut combined: Vec<serde_json::Value> = Vec::new();
    if let Some(list) = merged_context.as_array() {
        combined.extend(list.iter().cloned());
    }
    if let Some(list) = merged_messages.as_array() {
        combined.extend(list.iter().cloned());
    }
    let sorted = crate::deepseek41_tools::sort_tool_results_by_call_order(&serde_json::Value::Array(combined));
    let sorted_list: &[serde_json::Value] = sorted.as_array().map_or(&[], Vec::as_slice);
    let message_tail = &sorted_list[context_len.min(sorted_list.len())..];
    // Python processes the merged context only when it is non-empty.
    let processed_context: Vec<serde_json::Value> = if context_len == 0 {
        Vec::new()
    } else {
        crate::deepseek41_images::process_image_messages(&merged_context)?.0
    };
    let (processed_messages, images) =
        crate::deepseek41_images::process_image_messages(&serde_json::Value::Array(message_tail.to_vec()))?;
    let prompt = encode_messages_text(
        &processed_messages,
        mode_str(opts.thinking_mode),
        if processed_context.is_empty() {
            None
        } else {
            Some(processed_context.as_slice())
        },
        opts.drop_thinking,
        opts.add_default_bos_token,
        opts.reasoning_effort.as_ref(),
    )?;
    Ok((prompt, images))
}

/// Encode `messages` into the V4.1 prompt string, with no `context`
/// (basalt @ 0db0a4faa `serve/models/deepseek41_encoding.py` 815-849).
///
/// # Errors
///
/// [`EncodeError`] carrying the Python message for every refusal the Python
/// raises (`ValueError`, `KeyError`), plus the deliberate refusal of a
/// `messages` that is not a JSON array (Python: an uncaught `TypeError`).
pub fn encode_messages(messages: &serde_json::Value, opts: &EncodeOptions) -> Result<String, EncodeError> {
    encode_messages_with_context(messages, None, opts)
}

/// [`encode_messages`] with the Python `context` argument (basalt @
/// 0db0a4faa `serve/models/deepseek41_encoding.py` 815-849).
///
/// # Errors
///
/// As [`encode_messages`], plus the deliberate refusal of a `context` that
/// is neither `None` nor a JSON array.
pub fn encode_messages_with_context(
    messages: &serde_json::Value,
    context: Option<&serde_json::Value>,
    opts: &EncodeOptions,
) -> Result<String, EncodeError> {
    let (prompt, _) = encode_core(messages, context, opts)?;
    Ok(prompt)
}

/// [`encode_messages`] returning the prompt with the collected image records
/// (Python's `return_multi_modal_data` branch, basalt @ 0db0a4faa
/// `serve/models/deepseek41_encoding.py` 815-849).
///
/// # Errors
///
/// As [`encode_messages`].
pub fn encode_messages_with_images(
    messages: &serde_json::Value,
    opts: &EncodeOptions,
) -> Result<(String, serde_json::Value), EncodeError> {
    encode_messages_with_images_and_context(messages, None, opts)
}

/// [`encode_messages_with_images`] with the Python `context` argument
/// (basalt @ 0db0a4faa `serve/models/deepseek41_encoding.py` 815-849).
///
/// # Errors
///
/// As [`encode_messages`].
pub fn encode_messages_with_images_and_context(
    messages: &serde_json::Value,
    context: Option<&serde_json::Value>,
    opts: &EncodeOptions,
) -> Result<(String, serde_json::Value), EncodeError> {
    let (prompt, images) = encode_core(messages, context, opts)?;
    Ok((prompt, serde_json::json!({ "images": images })))
}
