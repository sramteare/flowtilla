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

/// Fill `template` in one pass: scan the template once, substituting each
/// `{name}` listed in `values` with its value verbatim, so a value carrying
/// template placeholders is never re-expanded (basalt @ 0db0a4faa
/// `serve/models/deepseek41_encoding.py` 629, 656, 664, 675-683, 697-711
/// fill the same templates with Python's single-pass `str.format`). A
/// `{...}` segment whose name is not listed stays verbatim, matching the
/// chained `str::replace` this replaces (which ignored unknown placeholders);
/// none of the templates above carries one.
fn fill_template(template: &str, values: &[(&str, &str)]) -> String {
    let mut filled = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        filled.push_str(&rest[..open]);
        rest = &rest[open + 1..];
        let Some(close) = rest.find('}') else {
            filled.push('{');
            continue;
        };
        let name = &rest[..close];
        rest = &rest[close + 1..];
        if let Some((_, value)) = values.iter().find(|(placeholder, _)| *placeholder == name) {
            filled.push_str(value);
        } else {
            filled.push('{');
            filled.push_str(name);
            filled.push('}');
        }
    }
    filled.push_str(rest);
    filled
}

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
                flowtilla_models::pyfmt::repr(f)
            } else {
                String::new()
            }
        }
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Array(_) | serde_json::Value::Object(_) => crate::deepseek41::tools::to_json(v),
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
        Ok(fill_template(
            REASONING_EFFORT_TEMPLATE,
            &[("budget", &budget.to_string())],
        ))
    } else {
        Ok(String::new())
    }
}

/// Render tool schemas into the V4.1 system prompt format (basalt @ 0db0a4faa
/// `serve/models/deepseek41_encoding.py` 511-523).
#[must_use]
pub fn render_tools(tools: &[serde_json::Value]) -> String {
    let schemas: Vec<String> = tools.iter().map(crate::deepseek41::tools::to_json).collect();
    fill_template(
        TOOLS_TEMPLATE,
        &[
            ("dsml_token", DSML_TOKEN),
            ("tc_block_name", TOOL_CALLS_BLOCK_NAME),
            ("tool_call_tag_name", TOOL_CALL_TAG_NAME),
            ("tool_parameter_tag_name", TOOL_PARAMETER_TAG_NAME),
            ("thinking_start_token", THINKING_START_TOKEN),
            ("thinking_end_token", THINKING_END_TOKEN),
            ("tool_schemas", &schemas.join("\n")),
        ],
    )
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
                crate::deepseek41::tools::to_json(value)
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

/// The system special token (basalt @ 0db0a4faa
/// `serve/models/deepseek41_encoding.py` 429).
pub const SYSTEM_SP_TOKEN: &str = "<｜System｜>";

/// One tool call's DSML block with its placeholders kept verbatim (basalt @
/// 0db0a4faa `serve/models/deepseek41_encoding.py` 435-437).
pub const TOOL_CALL_TEMPLATE: &str =
    "<{dsml_token}{tool_call_tag_name} name=\"{name}\">\n{arguments}\n</{dsml_token}{tool_call_tag_name}>";

/// The tool calls block with its placeholders kept verbatim (basalt @
/// 0db0a4faa `serve/models/deepseek41_encoding.py` 438-440).
pub const TOOL_CALLS_TEMPLATE: &str = "<{dsml_token}{tc_block_name}>\n{tool_calls}\n</{dsml_token}{tc_block_name}>";

/// Python truthiness of a JSON value: null and false are falsy, the empty
/// string, array and object are falsy, and the number 0 is falsy. Shared by
/// the message rendering and the encoder's `tools` check; the r2b round's
/// identical `py_truthy_r2b` is consolidated into this one.
fn py_truthy_r2a(value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::Null | serde_json::Value::Bool(false) => false,
        serde_json::Value::Bool(true) => true,
        serde_json::Value::String(text) => !text.is_empty(),
        serde_json::Value::Array(items) => !items.is_empty(),
        serde_json::Value::Object(map) => !map.is_empty(),
        serde_json::Value::Number(number) => number.as_f64().is_none_or(|f| f != 0.0),
    }
}

/// Python's `value or ""` for the message text: a truthy string is itself,
/// everything falsy is the empty string. A truthy non-string would make
/// Python's `+=` raise a `TypeError`; the corpus never carries one.
fn text_or_empty(value: Option<&serde_json::Value>) -> &str {
    match value {
        Some(v) if py_truthy_r2a(v) => v.as_str().unwrap_or_default(),
        _ => "",
    }
}

/// Python's `str()` of an optional field: absent is `None`.
fn py_str_opt(value: Option<&serde_json::Value>) -> String {
    match value {
        Some(v) => py_str(v),
        None => "None".to_string(),
    }
}

/// The name a tool call carries in its DSML block: the call's `name`, with
/// the `namespace` prefixed as `ns::name` when present (basalt @ 0db0a4faa
/// `serve/models/deepseek41_encoding.py` 119-125). The calls rendered here
/// come from [`tool_calls_from_openai_format`], whose names are bare and
/// whose namespace is a `::`-free string or absent; the dict unwrap and the
/// `::` refusal mirror `_split_tool_name` for hand-built calls.
fn tool_call_dsml_name(tool_call: &serde_json::Value) -> Result<String, EncodeError> {
    let namespace = match tool_call.get("namespace") {
        Some(serde_json::Value::Object(ns)) => Some(ns.get("name").ok_or_else(|| EncodeError("'name'".to_string()))?),
        Some(serde_json::Value::Null) | None => None,
        Some(other) => Some(other),
    };
    let name = tool_call.get("name").ok_or_else(|| EncodeError("'name'".to_string()))?;
    let Some(name) = name.as_str() else {
        return Err(EncodeError(format!("Tool name must be a string, not {}", py_str(name))));
    };
    match namespace {
        None => Ok(name.to_string()),
        Some(ns) => {
            if ns.as_str().is_some_and(|s| s.contains("::")) {
                return Err(EncodeError(format!(
                    "Tool namespace must not contain '::': {}",
                    py_str(ns)
                )));
            }
            Ok(format!("{}::{name}", py_str(ns)))
        }
    }
}

/// Python's `list(VALID_TASKS)` as the invalid-task error shows it. Python's
/// `set` order is hash-randomised; this prints the [`DS_TASK_SP_TOKENS`]
/// order, the only deterministic one (no corpus case reaches the error).
fn task_names_repr_r2a() -> String {
    use std::fmt::Write as _;
    let mut repr = String::from("[");
    for (position, (task, _)) in DS_TASK_SP_TOKENS.iter().enumerate() {
        if position > 0 {
            repr.push_str(", ");
        }
        let _ = write!(repr, "'{task}'");
    }
    repr.push(']');
    repr
}

/// The system message's prompt part: the mid-conversation system token, the
/// content template, the tools section and the response format (basalt @
/// 0db0a4faa `serve/models/deepseek41_encoding.py` 625-633).
fn render_system_msg(msg: &serde_json::Value, index: i64, tools: Option<&Vec<serde_json::Value>>) -> String {
    let mut part = String::new();
    if index > 0 {
        part.push_str(SYSTEM_SP_TOKEN);
    }
    part.push_str(&fill_template(
        SYSTEM_MSG_TEMPLATE,
        &[("content", text_or_empty(msg.get("content")))],
    ));
    if let Some(tools) = tools {
        part.push_str("\n\n");
        part.push_str(&render_tools(tools));
    }
    if let Some(schema) = msg.get("response_format").filter(|v| py_truthy_r2a(v)) {
        part.push_str("\n\n");
        let schema_json = crate::deepseek41::tools::to_json(schema);
        part.push_str(&fill_template(RESPONSE_FORMAT_TEMPLATE, &[("schema", &schema_json)]));
    }
    part
}

/// The user message's `content_blocks` rendering: text parts and tool
/// results joined with blank lines, unsupported block types marked in place
/// (basalt @ 0db0a4faa `serve/models/deepseek41_encoding.py` 640-659).
fn render_content_blocks(blocks: &[serde_json::Value]) -> String {
    let mut parts: Vec<String> = Vec::new();
    for block in blocks {
        let block_type = block.get("type").and_then(serde_json::Value::as_str);
        if block_type == Some("text") {
            parts.push(text_or_empty(block.get("text")).to_string());
        } else if block_type == Some("tool_result") {
            let empty = serde_json::Value::String(String::new());
            let tool_content = block.get("content").unwrap_or(&empty);
            let rendered = match tool_content.as_array() {
                Some(items) => {
                    let mut text_parts: Vec<String> = Vec::new();
                    for b in items {
                        if b.get("type").and_then(serde_json::Value::as_str) == Some("text") {
                            text_parts.push(text_or_empty(b.get("text")).to_string());
                        } else {
                            text_parts.push(format!("[Unsupported {}]", py_str_opt(b.get("type"))));
                        }
                    }
                    text_parts.join("\n\n")
                }
                None => py_str(tool_content),
            };
            parts.push(fill_template(TOOL_OUTPUT_TEMPLATE, &[("content", &rendered)]));
        } else {
            parts.push(format!("[Unsupported {}]", py_str_opt(block.get("type"))));
        }
    }
    parts.join("\n\n")
}

/// The assistant message's prompt part: the tool calls block, the thinking
/// part and the assistant template (basalt @ 0db0a4faa
/// `serve/models/deepseek41_encoding.py` 669-711).
fn render_assistant_msg(
    msg: &serde_json::Value,
    index: i64,
    messages: &[serde_json::Value],
    mode_str: &str,
    drop_thinking: bool,
    last_user_idx: i64,
    tool_calls: Option<&Vec<serde_json::Value>>,
) -> Result<String, EncodeError> {
    let mut thinking_part = String::new();
    let mut tc_content = String::new();
    if let Some(calls) = tool_calls {
        let mut tc_list: Vec<String> = Vec::new();
        for tc in calls {
            let name = tool_call_dsml_name(tc)?;
            let arguments = encode_arguments_to_dsml(tc)?;
            tc_list.push(fill_template(
                TOOL_CALL_TEMPLATE,
                &[
                    ("dsml_token", DSML_TOKEN),
                    ("tool_call_tag_name", TOOL_CALL_TAG_NAME),
                    ("name", &name),
                    ("arguments", &arguments),
                ],
            ));
        }
        tc_content.push_str("\n\n");
        tc_content.push_str(&fill_template(
            TOOL_CALLS_TEMPLATE,
            &[
                ("dsml_token", DSML_TOKEN),
                ("tc_block_name", TOOL_CALLS_BLOCK_NAME),
                ("tool_calls", &tc_list.join("\n")),
            ],
        ));
    }
    let summary_content = text_or_empty(msg.get("content"));
    let rc = text_or_empty(msg.get("reasoning_content"));
    let prev_has_task = if index > 0 {
        usize::try_from(index - 1)
            .ok()
            .and_then(|i| messages.get(i))
            .is_some_and(|m| m.get("task").is_some_and(|v| !v.is_null()))
    } else {
        false
    };
    if mode_str == "thinking" && !prev_has_task && (!drop_thinking || index > last_user_idx) {
        thinking_part = fill_template(THINKING_TEMPLATE, &[("reasoning_content", rc)]);
        thinking_part.push_str(THINKING_END_TOKEN);
    }
    let wo_eos = msg.get("wo_eos").is_some_and(py_truthy_r2a);
    if wo_eos {
        Ok(fill_template(
            ASSISTANT_MSG_WO_EOS_TEMPLATE,
            &[
                ("reasoning", &thinking_part),
                ("content", summary_content),
                ("tool_calls", &tc_content),
            ],
        ))
    } else {
        Ok(fill_template(
            ASSISTANT_MSG_TEMPLATE,
            &[
                ("reasoning", &thinking_part),
                ("content", summary_content),
                ("tool_calls", &tc_content),
            ],
        ))
    }
}

/// The tokens appended after the message body: the task special token, or
/// the assistant header with the thinking token for the normal generation
/// (basalt @ 0db0a4faa `serve/models/deepseek41_encoding.py` 720-745).
fn append_generation_tail(
    prompt: &mut String,
    msg: &serde_json::Value,
    role_name: Option<&str>,
    index: i64,
    mode_str: &str,
    drop_thinking: bool,
    last_user_idx: i64,
) -> Result<(), EncodeError> {
    if let Some(task_value) = msg.get("task").filter(|v| !v.is_null()) {
        let Some(name) = task_value.as_str() else {
            return Err(EncodeError(format!(
                "Invalid task: '{}'. Valid tasks are: {}",
                py_str(task_value),
                task_names_repr_r2a()
            )));
        };
        if !is_valid_task(name) {
            return Err(EncodeError(format!(
                "Invalid task: '{name}'. Valid tasks are: {}",
                task_names_repr_r2a()
            )));
        }
        let token = task_token(name).ok_or_else(|| EncodeError(format!("Invalid task: '{name}'")))?;
        if name == "action" {
            prompt.push_str(ASSISTANT_SP_TOKEN);
            prompt.push_str(if mode_str == "thinking" {
                THINKING_START_TOKEN
            } else {
                THINKING_END_TOKEN
            });
            prompt.push_str(token);
        } else {
            prompt.push_str(token);
        }
    } else if role_name == Some("user") || (role_name == Some("system") && index > 0) {
        prompt.push_str(ASSISTANT_SP_TOKEN);
        if mode_str == "thinking" && (!drop_thinking || index >= last_user_idx) {
            prompt.push_str(THINKING_START_TOKEN);
        } else {
            prompt.push_str(THINKING_END_TOKEN);
        }
    }
    Ok(())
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

/// Render the message at `index` of `messages` into its V4.1 encoded string
/// form (basalt @ 0db0a4faa `serve/models/deepseek41_encoding.py` 587-747).
///
/// `index` is Python's signed `int`: the range check and its message cover a
/// negative index, [`find_last_user_index`] returns `i64`, and
/// [`render_reasoning_effort`] takes `i64`. `thinking_mode` is [`Mode`]; the
/// invalid-mode `ValueError` (Python 599-600) is raised by [`Mode::parse`]
/// before this call. `drop_thinking` is Python's `drop_thinking=True`
/// default; `reasoning_effort` is its `Union[str, int, None]` (JSON null is
/// `None`).
///
/// # Errors
///
/// - `index` outside `[0, messages.len())`: `Message index out of range:
///   {index}`.
/// - a `tool` message: the merge-tool-messages hint (Python 663-664).
/// - an unknown `role`: `Unknown role: {role}` (Python 712-713).
/// - a `task` outside the six names: `Invalid task: ...` (Python 722-724).
/// - malformed `tools`/`tool_calls` (the converters), an invalid
///   `reasoning_effort` ([`render_reasoning_effort`]), or a tool call without
///   `arguments` ([`encode_arguments_to_dsml`]).
pub fn render_message(
    index: i64,
    messages: &[serde_json::Value],
    thinking_mode: Mode,
    drop_thinking: bool,
    reasoning_effort: Option<&serde_json::Value>,
) -> Result<String, EncodeError> {
    let Some(msg) = usize::try_from(index).ok().and_then(|i| messages.get(i)) else {
        return Err(EncodeError(format!("Message index out of range: {index}")));
    };
    let mode_str = match thinking_mode {
        Mode::Thinking => "thinking",
        Mode::Chat => "chat",
    };
    let last_user_idx = find_last_user_index(messages);

    let role_name = msg.get("role").and_then(serde_json::Value::as_str);

    let converted_tools = match msg.get("tools") {
        Some(v) if py_truthy_r2a(v) => Some(crate::deepseek41::tools::tools_from_openai_format(v)?),
        _ => None,
    };
    let converted_tool_calls = match msg.get("tool_calls") {
        Some(v) if py_truthy_r2a(v) => Some(crate::deepseek41::tools::tool_calls_from_openai_format(v)?),
        _ => None,
    };

    let reasoning_effort_prompt = render_reasoning_effort(index, mode_str, reasoning_effort)?;
    let mut prompt = String::new();
    if index == 0 && (!reasoning_effort_prompt.is_empty() || role_name == Some("system")) {
        prompt.push_str(SYSTEM_SP_TOKEN);
    }
    prompt.push_str(&reasoning_effort_prompt);

    if role_name == Some("system") {
        prompt.push_str(&render_system_msg(msg, index, converted_tools.as_ref()));
    } else if role_name == Some("user") {
        prompt.push_str(USER_SP_TOKEN);
        match msg
            .get("content_blocks")
            .filter(|v| py_truthy_r2a(v))
            .and_then(serde_json::Value::as_array)
        {
            Some(blocks) => prompt.push_str(&render_content_blocks(blocks)),
            None => prompt.push_str(text_or_empty(msg.get("content"))),
        }
    } else if role_name == Some("latest_reminder") {
        prompt.push_str(LATEST_REMINDER_SP_TOKEN);
        prompt.push_str(&fill_template(
            LATEST_REMINDER_MSG_TEMPLATE,
            &[("content", &py_str_opt(msg.get("content")))],
        ));
    } else if role_name == Some("tool") {
        return Err(EncodeError(
            "deepseek_v41 merges tool messages into user; please preprocess with merge_tool_messages()".to_string(),
        ));
    } else if role_name == Some("assistant") {
        prompt.push_str(&render_assistant_msg(
            msg,
            index,
            messages,
            mode_str,
            drop_thinking,
            last_user_idx,
            converted_tool_calls.as_ref(),
        )?);
    } else {
        return Err(EncodeError(format!("Unknown role: {}", py_str_opt(msg.get("role")))));
    }

    if let Some(next) = usize::try_from(index + 1).ok().and_then(|i| messages.get(i)) {
        let next_role = next.get("role").and_then(serde_json::Value::as_str);
        if next_role != Some("assistant") && next_role != Some("latest_reminder") {
            return Ok(prompt);
        }
    }

    append_generation_tail(
        &mut prompt,
        msg,
        role_name,
        index,
        mode_str,
        drop_thinking,
        last_user_idx,
    )?;

    Ok(prompt)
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
        .any(|msg| msg.get("tools").is_some_and(py_truthy_r2a))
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
    let mode = Mode::parse(thinking_mode)?;
    for idx in 0..num_to_render {
        prompt.push_str(&render_message(
            idx + context_len,
            render_list,
            mode,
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
    let merged_context = crate::deepseek41::tools::merge_tool_messages(&serde_json::Value::Array(context_list));
    let merged_messages = crate::deepseek41::tools::merge_tool_messages(messages);
    let context_len = merged_context.as_array().map_or(0, Vec::len);
    let mut combined: Vec<serde_json::Value> = Vec::new();
    if let Some(list) = merged_context.as_array() {
        combined.extend(list.iter().cloned());
    }
    if let Some(list) = merged_messages.as_array() {
        combined.extend(list.iter().cloned());
    }
    let sorted = crate::deepseek41::tools::sort_tool_results_by_call_order(&serde_json::Value::Array(combined));
    let sorted_list: &[serde_json::Value] = sorted.as_array().map_or(&[], Vec::as_slice);
    let message_tail = &sorted_list[context_len.min(sorted_list.len())..];
    // Python processes the merged context only when it is non-empty.
    let processed_context: Vec<serde_json::Value> = if context_len == 0 {
        Vec::new()
    } else {
        crate::deepseek41::images::process_image_messages(&merged_context)?.0
    };
    let (processed_messages, images) =
        crate::deepseek41::images::process_image_messages(&serde_json::Value::Array(message_tail.to_vec()))?;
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
