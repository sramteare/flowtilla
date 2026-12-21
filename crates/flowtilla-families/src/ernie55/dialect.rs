//! The ERNIE 5.5 Flash dialect of BASALT: the `Ernie55` class of
//! `serve/models/ernie55.py::Ernie55` (basalt @ v0.10.0) - the protocol
//! constants, the class attributes, the pure functions, the prompt renderer
//! ([`Ernie55Template`], Baidu's `encoding_ernie.py` in pure Python, no Jinja)
//! and the output parser of the dialect ([`Ernie55Parser`]).
//!
//! A reply is optional reasoning ending in `</ernie:think>` (or in the start
//! of a call block), the answer, then `<ernie:tool_call>` holding
//! `<invoke name="N"><parameter name="K">V</parameter>...</invoke>` elements:
//! string values are written raw, non-string values as JSON (resolved via the
//! tool schema when present). The template renders the conversation in
//! ERNIE 5.5's chat protocol without Jinja: a system header block
//! (`< |ERNIE_MASK|>` + the system setting + the global setting with the effort
//! and the parallel-tool-calls word + the tool list), then the turns, then
//! the assistant opening.
//!
//! Every citation is to basalt @ v0.10.0 `serve/models/ernie55.py` unless
//! it names another file.

use std::collections::HashMap;

use flowtilla_engine::shaping::{PState, ShapeParser};
use flowtilla_models::dialect_base::Caps;
use flowtilla_models::effort::EffortInput;
use flowtilla_models::parse::{
    decode_param, hold_back, py_json_dumps_text, py_json_dumps_text_value, py_lstrip, py_strip, text_kinds,
    tool_properties, Event, EventKind, ParserState, ToolCall,
};
use serde_json::{json, Map, Value};

// ---------------------------------------------------------------- class attributes

/// Python `Ernie55.name` (`serve/models/ernie55.py::Ernie55.name`).
pub const NAME: &str = "ernie55";

/// Python `PAD` (`serve/models/ernie55.py::PAD`).
pub const PAD: &str = "<|ERNIE_PAD|>";

/// Python `BEGIN` (`serve/models/ernie55.py::BEGIN`).
pub const BEGIN: &str = "<|ERNIE_BEGIN|>";

/// Python `MASK` (`serve/models/ernie55.py::MASK`): the prompt's first token and a stop text.
pub const MASK: &str = "<|ERNIE_MASK|>";

/// Python `START` (`serve/models/ernie55.py::START`): opens a turn.
pub const START: &str = "<|ernie:im_start|>";

/// Python `END` (`serve/models/ernie55.py::END`): closes a turn, a stop text.
pub const END: &str = "<|ernie:im_end|>";

/// Python `SYS_START` (`serve/models/ernie55.py::SYS_START`): opens the system setting block.
pub const SYS_START: &str = "<ernie:system_setting>";

/// Python `SYS_END` (`serve/models/ernie55.py::SYS_END`).
pub const SYS_END: &str = "</ernie:system_setting>";

/// Python `GLOBAL_START` (`serve/models/ernie55.py::GLOBAL_START`): opens the global setting block.
pub const GLOBAL_START: &str = "<ernie:global_setting>";

/// Python `GLOBAL_END` (`serve/models/ernie55.py::GLOBAL_END`).
pub const GLOBAL_END: &str = "</ernie:global_setting>";

/// Python `TOOL_LIST_START` (`serve/models/ernie55.py::TOOL_LIST_START`).
pub const TOOL_LIST_START: &str = "<ernie:tool_list>";

/// Python `TOOL_LIST_END` (`serve/models/ernie55.py::TOOL_LIST_END`).
pub const TOOL_LIST_END: &str = "</ernie:tool_list>";

/// Python `OUTPUT` (`serve/models/ernie55.py::OUTPUT`): opens a tool result.
pub const OUTPUT: &str = "<ernie:tool_output>";

/// Python `OUTPUT_END` (`serve/models/ernie55.py::OUTPUT_END`).
pub const OUTPUT_END: &str = "</ernie:tool_output>";

/// Python `CALL` (`serve/models/ernie55.py::CALL`): opens a tool call block.
pub const CALL: &str = "<ernie:tool_call>";

/// Python `CALL_END` (`serve/models/ernie55.py::CALL_END`): closes a tool call block.
pub const CALL_END: &str = "</ernie:tool_call>";

/// Python `THINK` (`serve/models/ernie55.py::THINK`): opens the reasoning.
pub const THINK: &str = "<ernie:think>";

/// Python `THINK_END` (`serve/models/ernie55.py::THINK_END`): closes the reasoning; also the
/// dialect's `reasoning_close` (`serve/models/ernie55.py::Ernie55.reasoning_close`).
pub const THINK_END: &str = "</ernie:think>";

/// Python `Dialect.image_pad` (`serve/models/__init__.py::Dialect`), inherited
/// unchanged by `Ernie55`: the dialect sets no image pad, so the base's
/// `<|image_pad|>` stands.
pub const IMAGE_PAD: &str = "<|image_pad|>";

/// Python `Dialect.image_start` (`serve/models/__init__.py::Dialect`),
/// inherited unchanged by `Ernie55`.
pub const IMAGE_START: &str = "<|vision_start|>";

/// Python `OWN_TOKENS` (`serve/models/ernie55.py::OWN_TOKENS`): the dialect's own tokens, each
/// marked with a private-use character while a message is rendered
/// (`literal_tags`).
pub const OWN_TOKENS: [&str; 17] = [
    PAD,
    BEGIN,
    MASK,
    START,
    END,
    SYS_START,
    SYS_END,
    GLOBAL_START,
    GLOBAL_END,
    TOOL_LIST_START,
    TOOL_LIST_END,
    OUTPUT,
    OUTPUT_END,
    CALL,
    CALL_END,
    THINK,
    THINK_END,
];

/// Python `MARK0` (`serve/models/ernie55.py::MARK0`): the marks of the dialect's own tokens start
/// here, `chr(MARK0 + k)` over [`OWN_TOKENS`]' order.
pub const MARK0: u32 = 0xF2500;

/// Python `INVOKE_START` (`serve/models/ernie55.py::INVOKE_START`): opens an invoke element.
pub const INVOKE_START: &str = "<invoke";

/// Python `INVOKE_END` (`serve/models/ernie55.py::INVOKE_END`): closes an invoke element.
pub const INVOKE_END: &str = "</invoke>";

/// Python `PARAM_START` (`serve/models/ernie55.py::PARAM_START`): opens a parameter.
pub const PARAM_START: &str = "<parameter";

/// Python `PARAM_END` (`serve/models/ernie55.py::PARAM_END`): closes a parameter.
pub const PARAM_END: &str = "</parameter>";

/// Python `REASONING_EFFORTS` (`serve/models/ernie55.py::REASONING_EFFORTS`): the levels the template takes.
pub const REASONING_EFFORTS: [&str; 3] = ["low", "medium", "high"];

/// Python `Ernie55.stop_texts` (`serve/models/ernie55.py::Ernie55.stop_texts`): the turn's end and the mask.
pub const STOP_TEXTS: [&str; 2] = [END, MASK];

/// Python `Ernie55.reasoning_close` (`serve/models/ernie55.py::Ernie55.reasoning_close`): [`THINK_END`].
pub const REASONING_CLOSE: &str = THINK_END;

/// Python `Dialect.reasoning_wrap_up` (`serve/models/__init__.py::Dialect`),
/// inherited unchanged by `Ernie55`: the dialect has no wrap-up.
pub const REASONING_WRAP_UP: &str = "";

/// Python `Dialect.answer_lead` (`serve/models/__init__.py::Dialect`), inherited
/// unchanged by `Ernie55`.
pub const ANSWER_LEAD: &str = "";

/// Python `Ernie55.forced_call_ends_reply` (`serve/models/ernie55.py::Ernie55.forced_call_ends_reply`): a named
/// `tool_choice` ends the reply after its one call.
pub const FORCED_CALL_ENDS_REPLY: bool = true;

/// Python `Ernie55.call_newlines` (`serve/models/ernie55.py::Ernie55.call_newlines`): a call follows the
/// thinking's close or the answer directly - no newlines are written between
/// them.
pub const CALL_NEWLINES: usize = 0;

/// Python `Dialect.reasoning_ban` (`serve/models/__init__.py::Dialect`), inherited
/// unchanged by `Ernie55`: the dialect bans nothing.
pub const REASONING_BAN: &str = "";

/// Python `Dialect.nothink_lead` (`serve/models/__init__.py::Dialect`), inherited
/// unchanged by `Ernie55`.
pub const NOTHINK_LEAD: &str = "";

/// Python `Ernie55.caps` (`serve/models/ernie55.py::Ernie55.caps`) as the [`Caps`] of
/// [`flowtilla_models::dialect_base::Caps`]: tools with several calls per turn, a reasoning
/// effort, a system role and `preserve_thinking`.
pub const CAPS: Caps = Caps {
    supports_tool_calls: true,
    supports_parallel_tool_calls: true,
    supports_reasoning_effort: true,
    supports_system_role: true,
    supports_preserve_reasoning: true,
};

// ---------------------------------------------------------------- pure functions

/// Python `Ernie55.effort_level` (`serve/models/ernie55.py::Ernie55.effort_level`): the frontend's level
/// as the template takes it - `"high"`, `"max"` and `"xhigh"` all become
/// `"high"` (the template's own top level), every other string goes on
/// unchanged, and an `int` is the dialect's `ValueError`.
///
/// # Errors
///
/// Python's `ValueError` message for an int:
/// `f"unknown reasoning effort {level!r}: use none, low, medium, high or max"`,
/// whose `{level!r}` of an int is its decimal.
pub fn effort_level(level: &EffortInput) -> Result<String, String> {
    match level {
        // Python returns `None` unchanged; a `String` cannot hold `None`, so
        // answer the empty string, as the other families do.
        EffortInput::Null => Ok(String::new()),
        EffortInput::Int(n) => Err(format!(
            "unknown reasoning effort {n}: use none, low, medium, high or max"
        )),
        EffortInput::Str(s) => Ok(if matches!(s.as_str(), "high" | "max" | "xhigh") {
            "high".to_string()
        } else {
            s.clone()
        }),
    }
}

/// Python `Ernie55.forced_opening` (`serve/models/ernie55.py::Ernie55.forced_opening`): the text that opens a
/// call to tool `name` (`None` or empty: any tool), for a forced tool choice -
/// [`CALL`], a newline, `<invoke name="`, plus the name and its `">` when one
/// tool is named.
#[must_use]
pub fn forced_opening(name: Option<&str>) -> String {
    let head = format!("{CALL}\n<invoke name=\"");
    match name {
        Some(n) if !n.is_empty() => format!("{head}{n}\">"),
        _ => head,
    }
}

/// Python `Ernie55.literal_tags` (`serve/models/ernie55.py::Ernie55.literal_tags`): the frontend's literal
/// tags ([`flowtilla_models::dialect_base::literal_tags`]) plus the dialect's own tokens
/// mapped to `chr(MARK0 + k)` over [`OWN_TOKENS`]' order, every tag sorted
/// longest-first by code-point count (Python's stable `sorted`). The dict
/// merge gives a control that IS one of the dialect's own tokens its [`MARK0`]
/// mark at its own position.
#[must_use]
#[allow(clippy::cast_possible_truncation)] // [`OWN_TOKENS`] has 17 entries: the mark index never passes 16
pub fn literal_tags(controls: &[&str]) -> Vec<(String, char)> {
    let mut tags = flowtilla_models::dialect_base::literal_tags(controls);
    OWN_TOKENS.iter().enumerate().for_each(|(k, tok)| {
        let mark = char::from_u32(MARK0 + k as u32).unwrap_or(char::REPLACEMENT_CHARACTER);
        if let Some(slot) = tags.iter_mut().find(|(tag, _)| tag == tok) {
            slot.1 = mark;
        } else {
            tags.push(((*tok).to_string(), mark));
        }
    });
    tags.sort_by_key(|pair| std::cmp::Reverse(pair.0.chars().count()));
    tags
}

// ---------------------------------------------------------------- template helpers

/// Python's scalar spelling of a value (`None`, `True`/`False`, a number),
/// or `None` for a string or container.
fn py_scalar(v: &Value) -> Option<String> {
    match v {
        Value::Null => Some("None".to_string()),
        Value::Bool(true) => Some("True".to_string()),
        Value::Bool(false) => Some("False".to_string()),
        Value::Number(n) => Some(if let Some(i) = n.as_i64() {
            i.to_string()
        } else if let Some(u) = n.as_u64() {
            u.to_string()
        } else if let Some(f) = n.as_f64() {
            flowtilla_models::pyfmt::repr(f)
        } else {
            String::new()
        }),
        Value::String(_) | Value::Array(_) | Value::Object(_) => None,
    }
}

/// Python's `str()` of a value, for the template's `str(fn["name"])`,
/// `str(k)` and `str(item.get("text", ""))`
/// (`serve/models/ernie55.py::Ernie55Template.render`): a string itself,
/// everything else its `repr` ([`py_repr_value`]).
fn py_str(v: &Value) -> String {
    match v.as_str() {
        Some(s) => s.to_string(),
        None => py_repr_value(v),
    }
}

/// Python's `repr` of a value, for the template's `ValueError` texts
/// (`{role!r}`, `{effort!r}`, `serve/models/ernie55.py::Ernie55Template.render`)
/// and for the containers `str()` falls back to: scalars by [`py_scalar`],
/// a string single-quoted, a list `[a, b]` and a dict `{'k': v}` with the
/// keys in their stored order.
fn py_repr_value(v: &Value) -> String {
    if let Some(scalar) = py_scalar(v) {
        return scalar;
    }
    let mut out = String::new();
    match v {
        Value::String(s) => out.push_str(&flowtilla_models::pyfmt::py_repr_str(s)),
        Value::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                out.push_str(&py_repr_value(item));
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (index, (key, item)) in map.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                out.push_str(&flowtilla_models::pyfmt::py_repr_str(key));
                out.push_str(": ");
                out.push_str(&py_repr_value(item));
            }
            out.push('}');
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
    out
}

/// Python's truthiness of a JSON value (`if calls`, `call.get("function") or
/// call`, `serve/models/ernie55.py::Ernie55Template.render`).
fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
        Value::Number(n) => n.as_f64().is_none_or(|f| f.abs().to_bits() != 0),
    }
}

/// Python's `enable_thinking in (False, 0, "false")` (`serve/models/ernie55.py::Ernie55Template.render`) and the
/// same test of `parallel_tool_calls` (109): the value the frontend's switch
/// reads as off. Python's `in` compares with `==`, so `False`, `0` and `0.0`
/// are all off; `True`, `1` and every other value are not.
fn is_off_value(v: &Value) -> bool {
    match v {
        Value::Bool(b) => !b,
        Value::Number(n) => n.as_f64() == Some(0.0),
        Value::String(s) => s == "false",
        Value::Null | Value::Array(_) | Value::Object(_) => false,
    }
}

/// Python `_content_text` (`serve/models/ernie55.py::_content_text`): a message's content as text -
/// a string as it is, a part list's text items joined (each `str()`-ed), and
/// anything else (including `None`) the empty text.
fn content_text(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(items)) => items
            .iter()
            .filter(|item| item.get("type").and_then(Value::as_str) == Some("text"))
            .map(|item| py_str(item.get("text").unwrap_or(&Value::String(String::new()))))
            .collect(),
        _ => String::new(),
    }
}

/// Python `_json(value, sort_keys)` (`serve/models/ernie55.py::_json`):
/// `json.dumps(value, ensure_ascii=False, sort_keys=sort_keys)` - the value as
/// Python's JSON writer spells it, its object keys sorted when asked (Python
/// sorts strings by code point, which is the byte order of their UTF-8).
fn py_json(value: &Value, sort_keys: bool) -> String {
    if sort_keys {
        py_json_dumps_text_value(&sort_keys_value(value))
    } else {
        py_json_dumps_text_value(value)
    }
}

/// The value with every object's keys sorted (Python's `sort_keys=True`).
fn sort_keys_value(value: &Value) -> Value {
    match value {
        Value::Array(items) => Value::Array(items.iter().map(sort_keys_value).collect()),
        Value::Object(map) => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            entries.sort_by(|a, b| a.0.cmp(b.0));
            let mut out = Map::new();
            for (k, v) in entries {
                out.insert(k.clone(), sort_keys_value(v));
            }
            Value::Object(out)
        }
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => value.clone(),
    }
}

/// `json.dumps(text, ensure_ascii=False)[1:-1]` (`serve/models/ernie55.py::Ernie55Template.render`):
/// the text as Python's JSON writer escapes it, without the surrounding
/// quotes.
fn json_str_inner(text: &str) -> String {
    let dumped = py_json_dumps_text(text);
    dumped[1..dumped.len() - 1].to_string()
}

/// Python `json.loads`' whitespace (`" \t\n\r"`), the only characters it
/// skips around a value - not the `str.strip()` set.
fn json_ws_trimmed(s: &str) -> &str {
    s.trim_matches([' ', '\t', '\n', '\r'])
}

/// The non-finite constant a non-text parameter's raw value is, exactly as
/// Python's `json.loads` would read it (`serve/tool_calls.py::_decode_param`):
/// the JSON-whitespace-trimmed raw text is `NaN`, `Infinity` or `-Infinity`.
/// A text-kind schema keeps the raw text, so it never applies there.
fn nonfinite_constant(raw: &str, schema: &Value) -> Option<&'static str> {
    if text_kinds(schema).0 {
        return None;
    }
    match json_ws_trimmed(raw) {
        "NaN" => Some("NaN"),
        "Infinity" => Some("Infinity"),
        "-Infinity" => Some("-Infinity"),
        _ => None,
    }
}

/// Python `_decode_param` (`serve/tool_calls.py::_decode_param`) for the
/// parser, over [`flowtilla_models::parse::decode_param`]: that helper
/// rejects the non-finite constants `serde_json` cannot parse and falls back
/// to the raw text, while Python decodes them to floats. `serde_json` has no
/// non-finite `Number` (`Number::from_f64` returns `None` for them), so the
/// decoded argument is carried as the constant's spelling, as a string - the
/// models fallback's shape - while [`decoded_stream`] writes Python's bare
/// token. Every other value is the models helper's, `py_strip` included.
fn decode_param_py(raw: &str, schema: &Value) -> Value {
    match nonfinite_constant(raw, schema) {
        Some(token) => Value::String(token.to_string()),
        None => decode_param(raw, schema),
    }
}

/// `json.dumps(decoded, ensure_ascii=False)` for a parameter, with Python's
/// bare `NaN` / `Infinity` / `-Infinity` for the non-finite constants
/// [`decode_param_py`] carries as strings.
fn decoded_stream(raw: &str, schema: &Value, decoded: &Value) -> String {
    match nonfinite_constant(raw, schema) {
        Some(token) => token.to_string(),
        None => py_json_dumps_text_value(decoded),
    }
}

// ---------------------------------------------------------------- the template

/// A Python exception of [`Ernie55Template::render`]: the handler answers a
/// `ValueError` a 400 and lets anything else through as a 500.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TemplateError {
    /// Python's `ValueError` - and its `json.JSONDecodeError`, a subclass
    /// (`serve/models/ernie55.py::Ernie55Template.render`): the request's fault, a 400.
    Request(String),
    /// Python's `TypeError` (`serve/models/ernie55.py::Ernie55Template.render`): tool-call arguments that are
    /// neither a JSON object nor a JSON object string.
    Fatal(String),
}

impl std::fmt::Display for TemplateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Request(message) | Self::Fatal(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for TemplateError {}

/// The keyword arguments of [`Ernie55Template::render`] beyond `messages` and
/// `tools`: the template's own switches, each `None` for the template's own
/// default (Python's signature, `serve/models/ernie55.py::Ernie55Template.render`).
#[derive(Debug, Clone)]
pub struct TemplateArgs<'a> {
    /// `add_generation_prompt` (default `true`).
    pub add_generation_prompt: bool,
    /// `enable_thinking`: [`is_off_value`] reads it (default `true`).
    pub enable_thinking: Option<&'a Value>,
    /// `reasoning_effort`: `None` (or a JSON null) is the template's `"high"`
    /// (`serve/models/ernie55.py::Ernie55Template.render`).
    pub reasoning_effort: Option<&'a Value>,
    /// `preserve_thinking` (default `true`).
    pub preserve_thinking: Option<bool>,
    /// `parallel_tool_calls`: [`is_off_value`] reads it (default `true`).
    pub parallel_tool_calls: Option<&'a Value>,
    /// `sort_keys` (default `true`).
    pub sort_keys: Option<bool>,
}

impl Default for TemplateArgs<'_> {
    fn default() -> Self {
        Self {
            add_generation_prompt: true,
            enable_thinking: None,
            reasoning_effort: None,
            preserve_thinking: None,
            parallel_tool_calls: None,
            sort_keys: None,
        }
    }
}

/// Python `Ernie55Template` (`serve/models/ernie55.py::Ernie55Template.render`): renders conversations in
/// ERNIE 5.5's chat protocol without Jinja, matching Baidu's
/// `encoding_ernie.py`. The struct carries no state; it names the Python
/// class.
#[derive(Debug, Default, Clone, Copy)]
pub struct Ernie55Template;

impl Ernie55Template {
    /// Python `Ernie55Template.render` (`serve/models/ernie55.py::Ernie55Template.render`): the conversation
    /// as the template writes it.
    ///
    /// `messages` is the conversation as the frontend's message dicts (a JSON
    /// array of message objects); a value that is not a non-empty array is
    /// refused as Python refuses it. `tools` is the list of function tools;
    /// `None` and the empty list write no tool list, and a tool that is an
    /// object without a `function` or `type` key is wrapped as
    /// `{"type": "function", "function": t}` (`serve/models/ernie55.py::Ernie55Template.render`) - the other
    /// tools (including the non-objects) go on as they are.
    ///
    /// # Errors
    ///
    /// [`TemplateError::Request`] for the empty or non-list messages, an
    /// effort outside [`REASONING_EFFORTS`], an unsupported role, and tool-call
    /// arguments that do not parse; [`TemplateError::Fatal`] for arguments that
    /// parse to something other than an object and for a call with no name.
    pub fn render(
        &self,
        messages: &Value,
        tools: Option<&Value>,
        args: &TemplateArgs,
    ) -> Result<String, TemplateError> {
        let msgs = match messages {
            Value::Array(list) if !list.is_empty() => list,
            Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) | Value::Array(_) | Value::Object(_) => {
                return Err(TemplateError::Request(
                    "messages must be a non-empty list of message dictionaries".to_string(),
                ))
            }
        };
        let thinking_off = args.enable_thinking.is_some_and(is_off_value);
        let sort_keys = args.sort_keys.unwrap_or(true);
        let preserve = args.preserve_thinking.unwrap_or(true);
        let parallel_off = args.parallel_tool_calls.is_some_and(is_off_value);

        // The system header block (`serve/models/ernie55.py::Ernie55Template.render`).
        let mut parts = render_header(
            msgs,
            tools,
            thinking_off,
            parallel_off,
            args.reasoning_effort,
            sort_keys,
        )?;

        // The index of the last user message, so `preserve_thinking=False`
        // drops earlier turns' thoughts (`serve/models/ernie55.py::Ernie55Template.render`).
        let last_user: i64 = msgs
            .iter()
            .rposition(|m| m.get("role").and_then(Value::as_str) == Some("user"))
            .map_or(-1, |i| i64::try_from(i).unwrap_or(i64::MAX));

        // The conversation turns (`serve/models/ernie55.py::Ernie55Template.render`).
        let mut body: Vec<String> = Vec::new();
        let n = msgs.len();
        for (i, msg) in msgs.iter().enumerate() {
            let role = msg.get("role");
            let Some(role_word) = role
                .and_then(Value::as_str)
                .filter(|r| matches!(*r, "system" | "user" | "assistant" | "tool"))
            else {
                return Err(TemplateError::Request(format!(
                    "unsupported role {}",
                    py_repr_value(role.unwrap_or(&Value::Null))
                )));
            };
            let mut text = content_text(msg.get("content"));
            // A user turn, and a system turn past the first (the first one is
            // the system header's): the turn block (`serve/models/ernie55.py::Ernie55Template.render`). The first system
            // turn writes nothing here - its text went into the header, and
            // Python's if/elif chain has no branch for it.
            if role_word == "user" || (role_word == "system" && i > 0) {
                body.push(format!("{START}{role_word}\n{text}{END}\n"));
            } else if role_word == "assistant" {
                render_assistant_turn(
                    &mut body,
                    msg,
                    &mut text,
                    i,
                    last_user,
                    thinking_off,
                    preserve,
                    sort_keys,
                )?;
                body.push(format!("{END}\n"));
            } else if role_word == "tool" {
                // A tool result (`serve/models/ernie55.py::Ernie55Template.render`): consecutive results share one tool
                // turn block.
                if i == 0 || msgs[i - 1].get("role").and_then(Value::as_str) != Some("tool") {
                    body.push(format!("{START}tool"));
                }
                body.push(format!("\n{OUTPUT}{text}{OUTPUT_END}"));
                if i == n - 1 || msgs[i + 1].get("role").and_then(Value::as_str) != Some("tool") {
                    body.push(format!("{END}\n"));
                }
            }
        }

        let joined = body.join("");
        let body_str = joined.trim_matches('\n');
        if !body_str.is_empty() {
            parts.push(body_str.to_string());
        }

        if args.add_generation_prompt {
            let prefix = if thinking_off {
                format!("{THINK}{THINK_END}")
            } else {
                THINK.to_string()
            };
            parts.push(format!("\n{START}assistant\n{prefix}"));
        }

        Ok(parts.join(""))
    }
}

/// The system header block of [`Ernie55Template::render`] (`serve/models/ernie55.py::Ernie55Template.render`):
/// the mask and the system turn's open, the first message's system setting when
/// it is a system, the global setting with the effort and the parallel word,
/// and the tool list. The wrapped tools (`serve/models/ernie55.py::Ernie55Template.render`): `tools or []`, each bare
/// function object wrapped; a `tools` that is not an array reads as no tools
/// here (Python would iterate it; the seam never sends one).
#[allow(clippy::too_many_arguments)]
fn render_header(
    msgs: &[Value],
    tools: Option<&Value>,
    thinking_off: bool,
    parallel_off: bool,
    reasoning_effort: Option<&Value>,
    sort_keys: bool,
) -> Result<Vec<String>, TemplateError> {
    let mut parts: Vec<String> = vec![MASK.to_string(), START.to_string(), "system\n".to_string()];
    if msgs[0].get("role").and_then(Value::as_str) == Some("system") {
        let sys_text = content_text(msgs[0].get("content"));
        parts.extend([
            SYS_START.to_string(),
            "\n".to_string(),
            sys_text,
            "\n".to_string(),
            SYS_END.to_string(),
            "\n".to_string(),
        ]);
    }

    let wrapped_tools: Vec<Value> = match tools {
        Some(Value::Array(list)) => list
            .iter()
            .map(|t| match t {
                Value::Object(map) if !map.contains_key("function") && !map.contains_key("type") => {
                    json!({ "type": "function", "function": t })
                }
                Value::Null
                | Value::Bool(_)
                | Value::Number(_)
                | Value::String(_)
                | Value::Array(_)
                | Value::Object(_) => t.clone(),
            })
            .collect(),
        _ => Vec::new(),
    };

    parts.push(GLOBAL_START.to_string());
    if !thinking_off {
        // `effort = "high" if reasoning_effort is None else reasoning_effort`
        // (105): a JSON null reads as Python's `None`.
        let high = json!("high");
        let effort = reasoning_effort.filter(|v| !v.is_null()).unwrap_or(&high);
        let valid = matches!(effort, Value::String(s) if REASONING_EFFORTS.contains(&s.as_str()));
        if !valid {
            return Err(TemplateError::Request(format!(
                "reasoning_effort must be one of ('low', 'medium', 'high'), got {}",
                py_repr_value(effort)
            )));
        }
        parts.push(format!("\nreasoning_effort={}", effort.as_str().unwrap_or_default()));
    }
    if !wrapped_tools.is_empty() && !parallel_off {
        parts.push("\nparallel_tool_calls=True".to_string());
    }
    parts.push("\n".to_string());
    parts.push(GLOBAL_END.to_string());

    if !wrapped_tools.is_empty() {
        let tools_json: Vec<String> = wrapped_tools.iter().map(|t| py_json(t, sort_keys)).collect();
        parts.extend([
            "\n".to_string(),
            TOOL_LIST_START.to_string(),
            "\n[".to_string(),
            tools_json.join(", "),
            "]\n".to_string(),
            TOOL_LIST_END.to_string(),
        ]);
    }
    parts.push(END.to_string());
    parts.push("\n".to_string());
    Ok(parts)
}

/// The assistant turn of [`Ernie55Template::render`] (`serve/models/ernie55.py::Ernie55Template.render`):
/// the reasoning (the `thoughts` key, then `reasoning_content`, then an inline
/// `<ernie:think>...</ernie:think>` span of the text), the kept thought, the
/// answer, and the turn's tool calls. `text` is taken and may be rewritten by
/// the inline extraction.
#[allow(clippy::too_many_arguments)]
fn render_assistant_turn(
    body: &mut Vec<String>,
    msg: &Value,
    text: &mut String,
    i: usize,
    last_user: i64,
    thinking_off: bool,
    preserve: bool,
    sort_keys: bool,
) -> Result<(), TemplateError> {
    // The reasoning: `thoughts`, then `reasoning_content`, each a string or
    // not; else an inline span of the text (`serve/models/ernie55.py::Ernie55Template.render`).
    let mut reasoning: Option<String> = None;
    for key in ["thoughts", "reasoning_content"] {
        if let Some(Value::String(s)) = msg.get(key) {
            reasoning = Some(s.clone());
            break;
        }
    }
    let reasoning = match reasoning {
        Some(r) => r,
        None => {
            if let Some(first) = text.find(THINK_END) {
                let start = text[..first].rfind(THINK);
                let span = text[start.map_or(0, |s| s + THINK.len())..first].to_string();
                let end = text.rfind(THINK_END).map_or(text.len(), |e| e + THINK_END.len());
                *text = text[end..].to_string();
                span
            } else {
                String::new()
            }
        }
    };

    // The kept thought (`serve/models/ernie55.py::Ernie55Template.render`): thinking on and (preserved or after the
    // last user turn); the reasoning as it is, when it is not all blank.
    let keep_thought = !thinking_off && (preserve || i64::try_from(i).unwrap_or(i64::MAX) > last_user);
    body.push(format!("{START}assistant\n{THINK}"));
    if keep_thought && !py_strip(&reasoning).is_empty() {
        body.push(reasoning);
    }
    body.push(format!("{THINK_END}{}", std::mem::take(text)));

    // The turn's calls (`serve/models/ernie55.py::Ernie55Template.render`).
    let calls: &[Value] = match msg.get("tool_calls") {
        Some(Value::Array(list)) if !list.is_empty() => list,
        _ => &[],
    };
    if calls.is_empty() {
        return Ok(());
    }
    body.push(format!("{CALL}\n"));
    for call in calls {
        let fn_obj = call.get("function").filter(|v| truthy(v)).unwrap_or(call);
        let name = match fn_obj.get("name") {
            Some(v) => py_str(v),
            // Python's `fn["name"]` KeyError (`serve/models/ernie55.py::Ernie55Template.render`).
            None => return Err(TemplateError::Fatal("'name'".to_string())),
        };
        body.push(format!("<invoke name=\"{name}\">"));
        // `fn.get("arguments")`: missing or `None` is `{}`; a blank string
        // is `{}` too, and only a non-blank string is parsed.
        let mut arguments = match fn_obj.get("arguments") {
            None | Some(Value::Null) => Value::Object(Map::new()),
            Some(value) => value.clone(),
        };
        if let Value::String(s) = &arguments {
            if py_strip(s).is_empty() {
                arguments = Value::Object(Map::new());
            } else {
                arguments = match parse_py_json(s) {
                    PyJson::Value(v) => v,
                    PyJson::Error(message) => return Err(TemplateError::Request(message)),
                    // Python's `json.loads` accepts NaN and Infinity, which are
                    // not objects: the TypeError below reads them so.
                    PyJson::NotObject => {
                        return Err(TemplateError::Fatal(
                            "tool call arguments must be a JSON object or JSON object string".to_string(),
                        ))
                    }
                };
            }
        }
        let Some(obj) = arguments.as_object() else {
            return Err(TemplateError::Fatal(
                "tool call arguments must be a JSON object or JSON object string".to_string(),
            ));
        };
        let mut keys: Vec<&String> = obj.keys().collect();
        if sort_keys {
            keys.sort();
        }
        for k in keys {
            let val = &obj[k];
            let val_text = match val {
                Value::String(s) => s.clone(),
                Value::Null | Value::Bool(_) | Value::Number(_) | Value::Array(_) | Value::Object(_) => {
                    py_json(val, sort_keys)
                }
            };
            body.push(format!("<parameter name=\"{k}\">{val_text}{PARAM_END}"));
        }
        body.push(format!("{INVOKE_END}\n"));
    }
    body.push(CALL_END.to_string());
    Ok(())
}

// ---------------------------------------------------------------- the template's json.loads

/// The answer of [`parse_py_json`]: a value, Python's `json.loads` error
/// message, or a value Python reads but `serde_json` cannot (NaN, Infinity, a
/// lone-surrogate string, an overflowing number) - none of them a JSON object,
/// so the template's `TypeError` reads them so.
enum PyJson {
    /// The parsed value.
    Value(Value),
    /// Python's `json.JSONDecodeError` message (a `ValueError`).
    Error(String),
    /// Python reads it; it is not a JSON object.
    NotObject,
}

/// Python's `json.loads(text)` (`serve/models/ernie55.py::Ernie55Template.render`) as far as the template needs:
/// the value when it parses, Python's error message when it does not (the C
/// scanner's words at its position, [`py_json_loads_error`]), and
/// [`PyJson::NotObject`] for the values Python accepts that `serde_json`
/// rejects - every one of them something other than a JSON object.
fn parse_py_json(text: &str) -> PyJson {
    match py_json_loads_error(text) {
        Some(message) => PyJson::Error(message),
        None => match serde_json::from_str::<Value>(text) {
            Ok(v) => PyJson::Value(v),
            Err(_) => PyJson::NotObject,
        },
    }
}

/// Python's `json.loads(text)` failure message for `text`, or `None` when the
/// text parses: the C scanner's words (`Expecting value`, `Extra data`, ...)
/// at the position it fails, line and column counted in code points as
/// `CPython` counts them. The scanner mirrors the C scanner's grammar for the
/// cases the dialect's arguments carry; a text Python accepts that
/// `serde_json` rejects ([`parse_py_json`]'s `NotObject`) never reaches here.
fn py_json_loads_error(text: &str) -> Option<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut scan = JsonScan {
        chars: &chars,
        pos: 0,
        message: "",
    };
    match scan.value() {
        Ok(()) => {
            scan.skip_ws();
            if scan.pos < scan.chars.len() {
                scan.message = "Extra data";
                Some(scan.error(scan.pos))
            } else {
                None
            }
        }
        Err(at) => Some(scan.error(at)),
    }
}

/// The scanner of [`py_json_loads_error`]: one position over the text's code
/// points, the C scanner's grammar, and the message of the failure it carries
/// (set by [`JsonScan::fail`] with the position the `Err` carries).
struct JsonScan<'a> {
    chars: &'a [char],
    pos: usize,
    /// The message of the failure carried in an `Err`.
    message: &'static str,
}

impl JsonScan<'_> {
    /// Python's `WHITESPACE` (`" \t\n\r"`, the C scanner's `WS`).
    fn skip_ws(&mut self) {
        while matches!(self.chars.get(self.pos), Some(' ' | '\t' | '\n' | '\r')) {
            self.pos += 1;
        }
    }

    /// The carried failure at a code-point position: the C scanner's `errmsg`.
    fn error(&self, at: usize) -> String {
        let mut line = 1;
        let mut line_start = 0;
        for (i, c) in self.chars.iter().enumerate().take(at) {
            if *c == '\n' {
                line += 1;
                line_start = i + 1;
            }
        }
        let column = at - line_start + 1;
        format!("{}: line {line} column {column} (char {at})", self.message)
    }

    /// A failure: the message and the position the `Err` carries.
    fn fail(&mut self, message: &'static str, at: usize) -> Result<(), usize> {
        self.message = message;
        Err(at)
    }

    /// The C scanner's `scan_once`: one value at the position (whitespace
    /// skipped first).
    fn value(&mut self) -> Result<(), usize> {
        self.skip_ws();
        let Some(&c) = self.chars.get(self.pos) else {
            return self.fail("Expecting value", self.pos);
        };
        match c {
            '"' => self.string(),
            '{' => self.object(),
            '[' => self.array(),
            't' => self.literal("true"),
            'f' => self.literal("false"),
            'n' => self.literal("null"),
            'N' => self.literal("NaN"),
            'I' => self.literal("Infinity"),
            '-' | '0'..='9' => self.number(),
            _ => self.fail("Expecting value", self.pos),
        }
    }

    /// A `true`/`false`/`null`/`NaN`/`Infinity` literal: the whole word or the
    /// `Expecting value` at its start (the C scanner matches the word and
    /// raises there on a mismatch).
    fn literal(&mut self, word: &str) -> Result<(), usize> {
        let start = self.pos;
        for expected in word.chars() {
            match self.chars.get(self.pos) {
                Some(&c) if c == expected => self.pos += 1,
                _ => return self.fail("Expecting value", start),
            }
        }
        Ok(())
    }

    /// The C scanner's `NUMBER_RE` with its `-Infinity` special case:
    /// `-?(0|[1-9]\d*)(\.\d+)?([eE][-+]?\d+)?`, and `-Infinity` whole. A
    /// number that does not match reads as the longest prefix that does (so
    /// `1.` is `1` with `Extra data` after it); one that matches nothing at
    /// all (`-`, `-x`, a truncated `-Infinity`) is the `Expecting value` at its start.
    fn number(&mut self) -> Result<(), usize> {
        let start = self.pos;
        if self.chars.get(self.pos) == Some(&'-') {
            self.pos += 1;
            // `-Infinity` whole (Python's constant); `-I` or a truncated `-Infinity` is not.
            if self.chars[self.pos..].starts_with(&['I', 'n', 'f', 'i', 'n', 'i', 't', 'y']) {
                self.pos += "Infinity".chars().count();
                return Ok(());
            }
        }
        match self.chars.get(self.pos) {
            Some('0') => self.pos += 1,
            Some('1'..='9') => {
                self.pos += 1;
                while matches!(self.chars.get(self.pos), Some(d) if d.is_ascii_digit()) {
                    self.pos += 1;
                }
            }
            _ => return self.fail("Expecting value", start),
        }
        if self.chars.get(self.pos) == Some(&'.')
            && matches!(self.chars.get(self.pos + 1), Some(d) if d.is_ascii_digit())
        {
            self.pos += 1;
            while matches!(self.chars.get(self.pos), Some(d) if d.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        if matches!(self.chars.get(self.pos), Some('e' | 'E')) {
            let mut exp = self.pos + 1;
            if matches!(self.chars.get(exp), Some('+' | '-')) {
                exp += 1;
            }
            if matches!(self.chars.get(exp), Some(d) if d.is_ascii_digit()) {
                self.pos = exp;
                while matches!(self.chars.get(self.pos), Some(d) if d.is_ascii_digit()) {
                    self.pos += 1;
                }
            }
        }
        Ok(())
    }

    /// The C scanner's `scanstring`: the quoted string at the position, its
    /// escapes and its control characters as the scanner reads them.
    fn string(&mut self) -> Result<(), usize> {
        let open = self.pos;
        self.pos += 1; // the opening quote
        loop {
            match self.chars.get(self.pos) {
                None => return self.fail("Unterminated string starting at", open),
                Some('"') => {
                    self.pos += 1;
                    return Ok(());
                }
                Some('\\') => {
                    let esc = self.pos;
                    match self.chars.get(self.pos + 1) {
                        Some(_c @ ('"' | '\\' | '/' | 'b' | 'f' | 'n' | 'r' | 't')) => self.pos += 2,
                        Some('u') => {
                            self.pos += 2;
                            let mut hex = 0;
                            while hex < 4 {
                                match self.chars.get(self.pos) {
                                    Some(d) if d.is_ascii_hexdigit() => {
                                        self.pos += 1;
                                        hex += 1;
                                    }
                                    _ => return self.fail("Invalid \\uXXXX escape", esc + 1),
                                }
                            }
                        }
                        _ => return self.fail("Invalid \\escape", esc),
                    }
                }
                Some(&c) if (c as u32) < 0x20 => return self.fail("Invalid control character at", self.pos),
                Some(_) => self.pos += 1,
            }
        }
    }

    /// The C scanner's object: `{`, the key-value pairs, `}`.
    fn object(&mut self) -> Result<(), usize> {
        self.pos += 1; // the `{`
        self.skip_ws();
        if self.chars.get(self.pos) == Some(&'}') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            if self.chars.get(self.pos) != Some(&'"') {
                return self.fail("Expecting property name enclosed in double quotes", self.pos);
            }
            self.string()?;
            self.skip_ws();
            if self.chars.get(self.pos) != Some(&':') {
                return self.fail("Expecting ':' delimiter", self.pos);
            }
            self.pos += 1;
            self.value()?;
            self.skip_ws();
            match self.chars.get(self.pos) {
                Some('}') => {
                    self.pos += 1;
                    return Ok(());
                }
                Some(',') => {
                    let comma = self.pos;
                    self.pos += 1;
                    self.skip_ws();
                    if self.chars.get(self.pos) == Some(&'}') {
                        return self.fail("Illegal trailing comma before end of object", comma);
                    }
                }
                _ => return self.fail("Expecting ',' delimiter", self.pos),
            }
        }
    }

    /// The C scanner's array: `[`, the values, `]`.
    fn array(&mut self) -> Result<(), usize> {
        self.pos += 1; // the `[`
        self.skip_ws();
        if self.chars.get(self.pos) == Some(&']') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            self.value()?;
            self.skip_ws();
            match self.chars.get(self.pos) {
                Some(']') => {
                    self.pos += 1;
                    return Ok(());
                }
                Some(',') => {
                    let comma = self.pos;
                    self.pos += 1;
                    self.skip_ws();
                    if self.chars.get(self.pos) == Some(&']') {
                        return self.fail("Illegal trailing comma before end of array", comma);
                    }
                }
                _ => return self.fail("Expecting ',' delimiter", self.pos),
            }
        }
    }
}

// ---------------------------------------------------------------- output parser

/// Where inside a call the parser is: the Python `self.sub` string
/// (`serve/models/ernie55.py::Ernie55Parser`): `between | invoke | value`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Sub {
    /// `"between"`: between two elements of a call block.
    Between,
    /// `"invoke"`: inside an invoke element, between its parameters.
    Invoke,
    /// `"value"`: inside a parameter value.
    Value,
}

/// Python `INVOKE_HEAD` (`serve/models/ernie55.py::INVOKE_HEAD`) as a prefix
/// scanner: the text starts with `<invoke`, one or more spaces or tabs,
/// `name="`, a name without a quote, `>` or a newline, and ends `">`; the
/// name and the bytes consumed. `PARAM_HEAD`
/// (`serve/models/ernie55.py::PARAM_HEAD`) is the same scan over
/// `<parameter`.
fn scan_attr_head(s: &str, tag: &str) -> Option<(String, usize)> {
    let rest = s.strip_prefix(tag)?;
    let mut ws = 0;
    for (idx, c) in rest.char_indices() {
        if c == ' ' || c == '\t' {
            ws = idx + c.len_utf8();
        } else {
            break;
        }
    }
    if ws == 0 {
        return None;
    }
    let rest = &rest[ws..];
    let rest = rest.strip_prefix("name=\"")?;
    let quote = rest.find('"')?;
    let name = &rest[..quote];
    if name.contains(['>', '\r', '\n']) {
        return None;
    }
    let after = &rest[quote + 1..];
    if !after.starts_with('>') {
        return None;
    }
    Some((name.to_string(), tag.len() + ws + "name=\"".len() + quote + 1 + 1))
}

/// Python `_head_prefix` (`serve/models/ernie55.py::_head_prefix`): true when
/// `s` may still grow into `<start name="...">`.
fn head_prefix(s: &str, start: &str) -> bool {
    if start.starts_with(s) {
        return true;
    }
    if !s.starts_with(start) || s.contains('>') || s.contains('\n') || s.contains('\r') {
        return false;
    }
    let rest = &s[start.len()..];
    let Some(first) = rest.chars().next() else {
        return false;
    };
    if first != ' ' && first != '\t' {
        return false;
    }
    let attr = rest.trim_start_matches([' ', '\t']);
    if attr.is_empty() || "name=\"".starts_with(attr) {
        return true;
    }
    let Some(tail) = attr.strip_prefix("name=\"") else {
        return false;
    };
    match tail.find('"') {
        None => true,
        Some(q) => q + 1 == tail.len(),
    }
}

/// Incremental parser of the model's text (basalt @ 0db0a4faa
/// `serve/models/ernie55.py::Ernie55Parser`): `state` is `"reasoning"`, `"content"` or
/// `"call"`; text is held back while it may still be the start of a protocol
/// marker. A call's arguments are streamed as JSON: a string value as it
/// arrives, any other value once it is whole and decoded against the tool
/// schema.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)] // the four bools are the Python's four parser switches, each its own
pub struct Ernie55Parser {
    state: ParserState,
    buf: String,
    stream_tools: bool,
    /// Python's `self.props` (`serve/models/ernie55.py::Ernie55Parser`): each tool's parameter schemas
    /// by name ([`tool_properties`]); a tool whose `name` is not a string
    /// carries no name a call can match, so it is left out.
    props: HashMap<String, Map<String, Value>>,
    sub: Sub,
    call: Option<ToolCall>,
    args: Map<String, Value>,
    /// Python's `self.first` (`serve/models/ernie55.py::Ernie55Parser`): no argument written yet.
    first: bool,
    key: String,
    /// Python's `self.schema` (`serve/models/ernie55.py::Ernie55Parser`): the current parameter's
    /// schema, `None` (the JSON null) when the tool or the parameter has none.
    schema: Value,
    text_value: bool,
    raw: String,
    /// Python's `self.block_called`: an invoke head was seen in this call
    /// block.
    block_called: bool,
    next_id: u64,
}

impl Ernie55Parser {
    /// `Ernie55Parser(thinking=..., tools=..., stream_tools=...)`
    /// (`serve/models/ernie55.py::Ernie55Parser.__init__`).
    #[must_use]
    pub fn new(thinking: bool, tools: Option<&Value>, stream_tools: bool) -> Self {
        let props = tools.and_then(Value::as_array).map_or_else(HashMap::new, |list| {
            list.iter()
                .filter(|t| t.is_object())
                .filter_map(|t| {
                    t.get("name")
                        .and_then(Value::as_str)
                        .map(|name| (name.to_string(), tool_properties(t)))
                })
                .collect()
        });
        Self {
            state: if thinking {
                ParserState::Reasoning
            } else {
                ParserState::Content
            },
            buf: String::new(),
            stream_tools,
            props,
            sub: Sub::Between,
            call: None,
            args: Map::new(),
            first: true,
            key: String::new(),
            schema: Value::Null,
            text_value: false,
            raw: String::new(),
            block_called: false,
            next_id: 0,
        }
    }

    /// Python `feed` (`serve/models/ernie55.py::Ernie55Parser.feed`): the events of one delta; the loop
    /// runs while a state changed and more may follow in the buffer.
    pub fn feed(&mut self, delta: &str) -> Vec<Event> {
        self.buf.push_str(delta);
        let mut out: Vec<Event> = Vec::new();
        loop {
            let more = match self.state {
                ParserState::Reasoning => self.reasoning(&mut out),
                ParserState::Content => self.content(&mut out),
                ParserState::Call => self.call_block(&mut out),
            };
            if !more {
                return out;
            }
        }
    }

    /// Python `finish` (`serve/models/ernie55.py::Ernie55Parser.finish`):
    /// end of generation, flush what is held. A call cut off mid-way is
    /// closed into valid JSON WITHOUT a `"tool_call"`; a call block that
    /// never called reads back as the opener plus what is held, unless an
    /// invoke was seen (`block_called`).
    pub fn finish(&mut self) -> Vec<Event> {
        let mut out: Vec<Event> = Vec::new();
        if self.state == ParserState::Call {
            // Python emits the cut-off call's tail while `self.call` is still
            // set, so the events carry it; the call is dropped after.
            if self.call.is_some() {
                if self.sub == Sub::Value {
                    self.raw.push_str(&self.buf);
                    if self.text_value {
                        let inner = json_str_inner(&self.buf);
                        self.emit_args(&mut out, &(inner + "\""));
                    } else {
                        let decoded = decode_param_py(&self.raw, &self.schema);
                        self.emit_args(&mut out, &decoded_stream(&self.raw, &self.schema, &decoded));
                    }
                }
                self.emit_args(&mut out, "}");
                self.call = None;
            } else if !self.block_called {
                out.push(Event {
                    kind: EventKind::Content,
                    text: format!("{CALL}{}", self.buf),
                    call: None,
                });
            }
        } else if !self.buf.is_empty() {
            let kind = if self.state == ParserState::Reasoning {
                EventKind::Reasoning
            } else {
                EventKind::Content
            };
            out.push(Event {
                kind,
                text: std::mem::take(&mut self.buf),
                call: None,
            });
        }
        self.buf = String::new();
        out
    }

    /// The parser's state: Python `self.state` (`serve/models/ernie55.py::Ernie55Parser`).
    #[must_use]
    pub fn state(&self) -> ParserState {
        self.state
    }

    /// The text the parser holds back: Python `self.buf` (`serve/models/ernie55.py::Ernie55Parser`).
    #[must_use]
    pub fn buf(&self) -> &str {
        &self.buf
    }

    /// Python `_args` (`serve/models/ernie55.py::Ernie55Parser._args`): one streamed piece of the current
    /// call's JSON, when there is a piece and the call streams.
    fn emit_args(&self, out: &mut Vec<Event>, piece: &str) {
        if piece.is_empty() || !self.stream_tools {
            return;
        }
        out.push(Event {
            kind: EventKind::ToolArgs,
            text: piece.to_string(),
            call: self.call.clone(),
        });
    }

    /// Python `_end_call` (`serve/models/ernie55.py::Ernie55Parser._end_call`): close the streamed JSON and
    /// announce the finished call.
    fn end_call(&mut self, out: &mut Vec<Event>) {
        self.emit_args(out, "}");
        let Some(call) = self.call.take() else {
            return;
        };
        out.push(Event {
            kind: EventKind::ToolCall,
            text: String::new(),
            call: Some(ToolCall {
                name: call.name,
                arguments: Value::Object(self.args.clone()),
                id: call.id,
            }),
        });
    }

    /// The id of the next announced call: Python's `ToolCall` id is a random
    /// uuid (`serve/tool_calls.py::ToolCall`), the crate has no `uuid`, so it counts like
    /// the other ported parsers do.
    fn next_id(&mut self) -> String {
        self.next_id += 1;
        format!("call_{:024x}", self.next_id)
    }

    /// Emit the buffered text that cannot still grow into a marker, as
    /// `kind`, holding back the longest marker prefix.
    fn emit_held(&mut self, out: &mut Vec<Event>, kind: EventKind) {
        let tags: [&str; 3] = [THINK, THINK_END, CALL];
        let keep = hold_back(&self.buf, &tags);
        if self.buf.len() <= keep {
            return;
        }
        let cut = self.buf.len() - keep;
        let text = self.buf[..cut].to_string();
        self.buf = self.buf[cut..].to_string();
        out.push(Event { kind, text, call: None });
    }

    /// Python `_reasoning` (`serve/models/ernie55.py::Ernie55Parser._reasoning`): advance the reasoning state;
    /// `true` when the state changed. The earliest of the three markers wins;
    /// a `<ernie:think>` inside the reasoning is consumed and the state stays
    /// (the Python's `if tag == THINK_END ... elif tag == CALL`).
    fn reasoning(&mut self, out: &mut Vec<Event>) -> bool {
        let mut found: Vec<(usize, &'static str)> = Vec::new();
        for tag in [THINK, THINK_END, CALL] {
            if let Some(i) = self.buf.find(tag) {
                found.push((i, tag));
            }
        }
        if let Some(&(at, tag)) = found.iter().min_by_key(|(i, _)| *i) {
            if at > 0 {
                out.push(Event {
                    kind: EventKind::Reasoning,
                    text: self.buf[..at].to_string(),
                    call: None,
                });
            }
            self.buf = self.buf[at + tag.len()..].to_string();
            if tag == THINK_END {
                self.state = ParserState::Content;
            } else if tag == CALL {
                self.state = ParserState::Call;
                self.sub = Sub::Between;
                self.block_called = false;
            }
            return true;
        }
        self.emit_held(out, EventKind::Reasoning);
        false
    }

    /// Python `_content` (`serve/models/ernie55.py::Ernie55Parser._content`): advance the answer state; `true`
    /// when the state changed. A `<ernie:think>` reopens the reasoning; a
    /// stray `</ernie:think>` is consumed and the state stays.
    fn content(&mut self, out: &mut Vec<Event>) -> bool {
        let mut found: Vec<(usize, &'static str)> = Vec::new();
        for tag in [THINK, THINK_END, CALL] {
            if let Some(i) = self.buf.find(tag) {
                found.push((i, tag));
            }
        }
        if let Some(&(at, tag)) = found.iter().min_by_key(|(i, _)| *i) {
            if at > 0 {
                out.push(Event {
                    kind: EventKind::Content,
                    text: self.buf[..at].to_string(),
                    call: None,
                });
            }
            self.buf = self.buf[at + tag.len()..].to_string();
            if tag == THINK {
                self.state = ParserState::Reasoning;
            } else if tag == CALL {
                self.state = ParserState::Call;
                self.sub = Sub::Between;
                self.block_called = false;
            }
            return true;
        }
        self.emit_held(out, EventKind::Content);
        false
    }

    /// Python `_call` (`serve/models/ernie55.py::Ernie55Parser._call`): advance inside a call; `true` when
    /// more may follow in the buffer.
    fn call_block(&mut self, out: &mut Vec<Event>) -> bool {
        match self.sub {
            Sub::Between => self.between(out),
            Sub::Invoke => self.invoke(out),
            Sub::Value => self.value(out),
        }
    }

    /// Open the invoke headed by `name`, with `rest` as the remaining
    /// buffer: announce the call when streaming and open its streamed JSON.
    fn open_invoke(&mut self, out: &mut Vec<Event>, name: String, rest: &str) {
        let call = ToolCall {
            name,
            arguments: Value::Object(Map::new()),
            id: self.next_id(),
        };
        self.call = Some(call.clone());
        self.args = Map::new();
        self.first = true;
        self.sub = Sub::Invoke;
        self.block_called = true;
        self.buf = rest.to_string();
        if self.stream_tools {
            out.push(Event {
                kind: EventKind::ToolStart,
                text: String::new(),
                call: Some(call),
            });
        }
        self.emit_args(out, "{");
    }

    /// The `"between"` sub-state (`serve/models/ernie55.py::Ernie55Parser._call`):
    /// the call block's close, the next invoke head, or text that is not a
    /// call block at all.
    fn between(&mut self, out: &mut Vec<Event>) -> bool {
        let s = py_lstrip(&self.buf).to_string();
        if let Some(rest) = s.strip_prefix(CALL_END) {
            self.buf = rest.to_string();
            self.state = ParserState::Content;
            return true;
        }
        if let Some((name, end)) = scan_attr_head(&s, INVOKE_START) {
            self.open_invoke(out, name, &s[end..]);
            return true;
        }
        // Not a call block: the opener is text - unless the text may still
        // grow into one of the two heads. Once a call was seen, the text is
        // kept in the buffer for the content state instead of re-emitting
        // the opener.
        if !(s.is_empty() || CALL_END.starts_with(s.as_str()) || head_prefix(&s, INVOKE_START)) {
            if self.block_called {
                self.buf = s;
            } else {
                out.push(Event {
                    kind: EventKind::Content,
                    text: CALL.to_string(),
                    call: None,
                });
            }
            self.state = ParserState::Content;
            self.sub = Sub::Between;
            return true;
        }
        false
    }

    /// The `"invoke"` sub-state (`serve/models/ernie55.py::Ernie55Parser._call`):
    /// the invoke's close, a call-block close inside the invoke, or the next
    /// parameter head. A head that may still grow waits; anything else is
    /// malformed: the streamed JSON is closed without a tool call and the
    /// parser recovers at the text.
    fn invoke(&mut self, out: &mut Vec<Event>) -> bool {
        let s = py_lstrip(&self.buf).to_string();
        if let Some(rest) = s.strip_prefix(INVOKE_END) {
            self.buf = rest.to_string();
            self.sub = Sub::Between;
            self.end_call(out);
            return true;
        }
        if let Some(rest) = s.strip_prefix(CALL_END) {
            self.end_call(out);
            self.buf = rest.to_string();
            self.state = ParserState::Content;
            self.sub = Sub::Between;
            return true;
        }
        if let Some((key, end)) = scan_attr_head(&s, PARAM_START) {
            self.key = key;
            self.schema = self
                .call
                .as_ref()
                .and_then(|c| self.props.get(&c.name))
                .and_then(|m| m.get(&self.key))
                .cloned()
                .unwrap_or(Value::Null);
            let (text, is_null) = text_kinds(&self.schema);
            self.text_value = text && !is_null;
            self.raw = String::new();
            let piece = format!(
                "{}{}:",
                if self.first { "" } else { "," },
                py_json_dumps_text(&self.key)
            );
            self.emit_args(out, &piece);
            self.first = false;
            if self.text_value {
                self.emit_args(out, "\"");
            }
            self.buf = s[end..].to_string();
            self.sub = Sub::Value;
            return true;
        }
        if s.is_empty()
            || INVOKE_END.starts_with(s.as_str())
            || CALL_END.starts_with(s.as_str())
            || head_prefix(&s, PARAM_START)
        {
            return false;
        }
        // Malformed tag or unexpected text inside an invoke: close the
        // streamed JSON (no tool call) and recover.
        self.emit_args(out, "}");
        self.call = None;
        if scan_attr_head(&s, INVOKE_START).is_some() || head_prefix(&s, INVOKE_START) {
            self.buf = s;
            self.sub = Sub::Between;
            return true;
        }
        self.buf = s;
        self.state = ParserState::Content;
        self.sub = Sub::Between;
        true
    }

    /// The `"value"` sub-state (`serve/models/ernie55.py::Ernie55Parser._call`):
    /// a parameter value, its
    /// close the decoded argument, the text streamed as it arrives while it
    /// may still grow.
    fn value(&mut self, out: &mut Vec<Event>) -> bool {
        if let Some(end) = self.buf.find(PARAM_END) {
            let chunk = &self.buf[..end];
            self.raw.push_str(chunk);
            let decoded = decode_param_py(&self.raw, &self.schema);
            self.args.insert(self.key.clone(), decoded.clone());
            if self.text_value {
                let inner = json_str_inner(chunk);
                self.emit_args(out, &(inner + "\""));
            } else {
                self.emit_args(out, &decoded_stream(&self.raw, &self.schema, &decoded));
            }
            self.buf = self.buf[end + PARAM_END.len()..].to_string();
            self.sub = Sub::Invoke;
            return true;
        }
        let keep = hold_back(&self.buf, &[PARAM_END]);
        let cut = self.buf.len() - keep;
        let text = self.buf[..cut].to_string();
        self.raw.push_str(&text);
        self.buf = self.buf[cut..].to_string();
        if self.text_value {
            let inner = json_str_inner(&text);
            self.emit_args(out, &inner);
        }
        false
    }
}

impl ShapeParser for Ernie55Parser {
    fn ends_in_a_quote(&self) -> bool {
        // `ends_in_a_quote` reads the parser's `line` through a `getattr`
        // default of `""`, and the ERNIE parser holds no `line`
        // (`serve/models/ernie55.py::Ernie55Parser`), so every answer
        // answers false.
        false
    }

    fn state(&self) -> PState {
        match Ernie55Parser::state(self) {
            ParserState::Reasoning => PState::Reasoning,
            ParserState::Content => PState::Content,
            ParserState::Call => PState::Call,
        }
    }

    fn buf(&mut self) -> &str {
        Ernie55Parser::buf(self)
    }

    fn finish(&mut self) -> Vec<Event> {
        Ernie55Parser::finish(self)
    }

    fn feed(&mut self, delta: &str, _final_: bool) -> Vec<Event> {
        // Python's `Ernie55Parser.feed` (`serve/models/ernie55.py::Ernie55Parser.feed`)
        // takes no final flag: the parser holds text back while it may still
        // be the start of a protocol marker and `finish`
        // (`serve/models/ernie55.py::Ernie55Parser.finish`) flushes what is
        // left, whatever the run's end says.
        Ernie55Parser::feed(self, delta)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use serde_json::json;

    fn render(messages: &Value, kwargs: &TemplateArgs) -> Result<String, TemplateError> {
        Ernie55Template.render(messages, None, kwargs)
    }

    fn feed_all(parser: &mut Ernie55Parser, text: &str) -> Vec<Event> {
        let mut out = parser.feed(text);
        out.extend(parser.finish());
        out
    }

    fn texts(events: &[Event], kind: EventKind) -> Vec<String> {
        let mut picked: Vec<String> = Vec::new();
        for event in events {
            if event.kind == kind {
                picked.push(event.text.clone());
            }
        }
        picked
    }

    fn tools() -> Value {
        json!([{
            "name": "calc",
            "parameters": {
                "type": "object",
                "properties": {
                    "expr": {"type": "string"},
                    "precision": {"type": "integer"},
                    "verbose": {"type": "boolean"},
                    "tags": {"type": "array", "items": {"type": "string"}}
                }
            }
        }])
    }

    // ------------------------------------------------------------ the template

    /// Python `test_simple_thinking_default`.
    #[test]
    fn simple_thinking_default() {
        let out = render(&json!([{"role": "user", "content": "hi"}]), &TemplateArgs::default()).unwrap();
        let want = format!(
            "{MASK}{START}system\n{GLOBAL_START}\nreasoning_effort=high\n{GLOBAL_END}{END}\n{START}user\nhi{END}\n{START}assistant\n{THINK}"
        );
        assert_eq!(out, want);
    }

    /// Python `test_thinking_off`: the empty thinking block opens the
    /// answer, and the global setting carries no effort.
    #[test]
    fn thinking_off() {
        let off = json!(false);
        let args = TemplateArgs {
            enable_thinking: Some(&off),
            ..TemplateArgs::default()
        };
        let out = render(&json!([{"role": "user", "content": "hi"}]), &args).unwrap();
        let want = format!(
            "{MASK}{START}system\n{GLOBAL_START}\n{GLOBAL_END}{END}\n{START}user\nhi{END}\n{START}assistant\n{THINK}{THINK_END}"
        );
        assert_eq!(out, want);
    }

    /// Python `test_system_and_efforts`: the system setting block and
    /// each effort; a bogus effort is the template's `ValueError`.
    #[test]
    fn system_and_efforts() {
        let msgs = json!([{"role": "system", "content": "Be terse."}, {"role": "user", "content": "2+2?"}]);
        for eff in ["low", "medium", "high"] {
            let effort = json!(eff);
            let args = TemplateArgs {
                reasoning_effort: Some(&effort),
                ..TemplateArgs::default()
            };
            let out = render(&msgs, &args).unwrap();
            assert!(out.contains(&format!("{SYS_START}\nBe terse.\n{SYS_END}\n")));
            assert!(out.contains(&format!("{GLOBAL_START}\nreasoning_effort={eff}\n{GLOBAL_END}")));
        }
        let bogus = json!("bogus");
        let args = TemplateArgs {
            reasoning_effort: Some(&bogus),
            ..TemplateArgs::default()
        };
        let err = render(&msgs, &args).expect_err("a bogus effort is refused");
        assert_eq!(
            err,
            TemplateError::Request(
                "reasoning_effort must be one of ('low', 'medium', 'high'), got 'bogus'".to_string()
            )
        );
    }

    /// Python `test_tools_and_round_trip`: the tool list, the
    /// parallel word, the assistant turn with its reasoning and calls, and
    /// consecutive tool results sharing one turn block.
    #[test]
    fn tools_and_round_trip() {
        let tools = json!([{
            "name": "get_weather",
            "description": "Weather lookup",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}
            }
        }]);
        let msgs = json!([
            {"role": "user", "content": "Weather in Berlin and Munich?"},
            {"role": "assistant", "content": "Checking.", "reasoning_content": "call both cities", "tool_calls": [
                {"function": {"name": "get_weather", "arguments": {"city": "Berlin", "days": 2}}},
                {"function": {"name": "get_weather", "arguments": "{\"city\": \"Munich\", \"days\": 1}"}}
            ]},
            {"role": "tool", "content": "15C"},
            {"role": "tool", "content": "17C"}
        ]);
        let out = Ernie55Template
            .render(&msgs, Some(&tools), &TemplateArgs::default())
            .unwrap();
        assert!(out.contains("\nparallel_tool_calls=True\n"));
        assert!(out.contains(&format!("\n{TOOL_LIST_START}\n[")));
        assert!(out.contains(&format!("]\n{TOOL_LIST_END}{END}\n")));
        assert!(out.contains(&format!(
            "{START}assistant\n{THINK}call both cities{THINK_END}Checking.{CALL}\n<invoke name=\"get_weather\"><parameter name=\"city\">Berlin</parameter><parameter name=\"days\">2</parameter></invoke>\n<invoke name=\"get_weather\"><parameter name=\"city\">Munich</parameter><parameter name=\"days\">1</parameter></invoke>\n{CALL_END}{END}\n"
        )));
        assert!(out.contains(&format!(
            "{START}tool\n{OUTPUT}15C{OUTPUT_END}\n{OUTPUT}17C{OUTPUT_END}{END}\n{START}assistant\n{THINK}"
        )));
    }

    /// Python `test_preserve_thinking_switch`: the switch keeps or
    /// drops an earlier turn's thought.
    #[test]
    fn preserve_thinking_switch() {
        let msgs = json!([
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "ans1", "reasoning_content": "THOUGHT-ONE"},
            {"role": "user", "content": "second"}
        ]);
        let keep = TemplateArgs {
            preserve_thinking: Some(true),
            ..TemplateArgs::default()
        };
        let out = render(&msgs, &keep).unwrap();
        assert!(out.contains("THOUGHT-ONE"));
        let drop = TemplateArgs {
            preserve_thinking: Some(false),
            ..TemplateArgs::default()
        };
        let out = render(&msgs, &drop).unwrap();
        assert!(!out.contains("THOUGHT-ONE"));
        assert!(out.contains(&format!("{START}assistant\n{THINK}{THINK_END}ans1{END}\n")));
    }

    /// Python `test_no_generation_prompt`.
    #[test]
    fn no_generation_prompt() {
        let args = TemplateArgs {
            add_generation_prompt: false,
            ..TemplateArgs::default()
        };
        let out = render(&json!([{"role": "user", "content": "hi"}]), &args).unwrap();
        assert!(out.ends_with(&format!("{START}user\nhi{END}")));
    }

    /// The refusals: the empty or non-list messages, the unsupported role, the
    /// tool-call arguments that are neither an object nor an object string.
    #[test]
    fn template_refusals() {
        let err = render(&json!([]), &TemplateArgs::default()).expect_err("empty messages");
        assert_eq!(
            err,
            TemplateError::Request("messages must be a non-empty list of message dictionaries".to_string())
        );
        let err = render(&json!("nope"), &TemplateArgs::default()).expect_err("not a list");
        assert_eq!(
            err,
            TemplateError::Request("messages must be a non-empty list of message dictionaries".to_string())
        );
        let err = render(
            &json!([{"role": "developer", "content": "hi"}]),
            &TemplateArgs::default(),
        )
        .expect_err("the role");
        assert_eq!(err, TemplateError::Request("unsupported role 'developer'".to_string()));
        let msgs = json!([{"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "f", "arguments": "[1, 2]"}}
        ]}]);
        let err = render(&msgs, &TemplateArgs::default()).expect_err("array arguments");
        assert_eq!(
            err,
            TemplateError::Fatal("tool call arguments must be a JSON object or JSON object string".to_string())
        );
        let msgs = json!([{"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "f", "arguments": "not json"}}
        ]}]);
        let err = render(&msgs, &TemplateArgs::default()).expect_err("unparsable arguments");
        assert_eq!(
            err,
            TemplateError::Request("Expecting value: line 1 column 1 (char 0)".to_string())
        );
    }

    /// The inline `<ernie:think>...</ernie:think>` span of an assistant
    /// message's text is its reasoning (`serve/models/ernie55.py::Ernie55Template.render`), and the text keeps
    /// what follows the last close.
    #[test]
    fn inline_think_is_the_reasoning() {
        let msgs = json!([{"role": "assistant", "content": format!("{THINK}inner{THINK_END}answer")}]);
        let out = render(&msgs, &TemplateArgs::default()).unwrap();
        assert!(out.contains(&format!("{START}assistant\n{THINK}inner{THINK_END}answer{END}\n")));
    }

    /// The bare function objects are wrapped as the tool list reads them, and
    /// the parallel word drops with the switch off (`serve/models/ernie55.py::Ernie55Template.render`).
    #[test]
    fn tool_wrapping_and_parallel_off() {
        let msgs = json!([{"role": "user", "content": "hi"}]);
        let tools = json!([{"name": "f"}]);
        let out = Ernie55Template
            .render(&msgs, Some(&tools), &TemplateArgs::default())
            .unwrap();
        assert!(out.contains(&format!(
            "{TOOL_LIST_START}\n[{{\"function\": {{\"name\": \"f\"}}, \"type\": \"function\"}}]\n{TOOL_LIST_END}"
        )));
        let off = json!(false);
        let args = TemplateArgs {
            parallel_tool_calls: Some(&off),
            ..TemplateArgs::default()
        };
        let out = Ernie55Template.render(&msgs, Some(&tools), &args).unwrap();
        assert!(!out.contains("parallel_tool_calls"));
    }

    // ------------------------------------------------------------ the parser

    /// Python `test_reasoning_and_content`.
    #[test]
    fn reasoning_and_content() {
        let mut p = Ernie55Parser::new(true, None, true);
        let events = feed_all(&mut p, &format!("step 1\nstep 2{THINK_END}The answer is 42."));
        assert_eq!(texts(&events, EventKind::Reasoning), vec!["step 1\nstep 2"]);
        assert_eq!(texts(&events, EventKind::Content), vec!["The answer is 42."]);
        assert!(events.iter().all(|e| e.kind != EventKind::ToolCall));
    }

    /// Python `test_no_thinking_mode`.
    #[test]
    fn no_thinking_mode() {
        let mut p = Ernie55Parser::new(false, None, true);
        let events = feed_all(&mut p, "Direct answer.");
        assert_eq!(texts(&events, EventKind::Reasoning), Vec::<String>::new());
        assert_eq!(texts(&events, EventKind::Content), vec!["Direct answer."]);
    }

    /// Python `test_parallel_tool_calls_streaming_all_splits`: the
    /// two calls, their schema-decoded arguments and their streamed JSON, at
    /// several split boundaries.
    #[test]
    fn parallel_tool_calls() {
        let text = format!(
            "let me compute{THINK_END}Running tools.{CALL}\n<invoke name=\"calc\"><parameter name=\"expr\">123</parameter><parameter name=\"precision\">4</parameter><parameter name=\"verbose\">true</parameter><parameter name=\"tags\">[\"a\", \"b\"]</parameter></invoke>\n<invoke name=\"calc\"><parameter name=\"expr\">2+2</parameter></invoke>\n{CALL_END}"
        );
        let tools = tools();
        for cuts in [vec![], vec![1, 2, 3], vec![7, 19, 40, 88]] {
            let mut p = Ernie55Parser::new(true, Some(&tools), true);
            let mut events = Vec::new();
            let mut last = 0;
            for cut in cuts.iter().copied().chain(std::iter::once(text.chars().count())) {
                let end = text.char_indices().nth(cut).map_or(text.len(), |(i, _)| i);
                events.extend(p.feed(&text[last..end]));
                last = end;
            }
            events.extend(p.finish());
            let calls: Vec<&Event> = events.iter().filter(|e| e.kind == EventKind::ToolCall).collect();
            assert_eq!(calls.len(), 2, "cuts {cuts:?}");
            assert_eq!(calls[0].call.as_ref().unwrap().name, "calc");
            assert_eq!(
                calls[0].call.as_ref().unwrap().arguments,
                json!({"expr": "123", "precision": 4, "verbose": true, "tags": ["a", "b"]})
            );
            assert_eq!(calls[1].call.as_ref().unwrap().arguments, json!({"expr": "2+2"}));
            let streamed: String = texts(&events, EventKind::ToolArgs).concat();
            assert_eq!(streamed.matches("{\"expr\"").count(), 2, "cuts {cuts:?}");
        }
    }

    /// Python `test_thinking_directly_into_call`.
    #[test]
    fn thinking_directly_into_call() {
        let tools = tools();
        let mut p = Ernie55Parser::new(true, Some(&tools), true);
        let text = format!(
            "need calc{CALL}\n<invoke name=\"calc\"><parameter name=\"expr\">x</parameter></invoke>\n{CALL_END}"
        );
        let events = feed_all(&mut p, &text);
        assert_eq!(texts(&events, EventKind::Reasoning), vec!["need calc"]);
        assert_eq!(texts(&events, EventKind::Content), Vec::<String>::new());
        let calls: Vec<&Event> = events.iter().filter(|e| e.kind == EventKind::ToolCall).collect();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].call.as_ref().unwrap().arguments, json!({"expr": "x"}));
    }

    /// Python `test_non_call_block_falls_back_to_content`: the opener
    /// is content, then the rest is the answer again.
    #[test]
    fn non_call_block_falls_back_to_content() {
        let mut p = Ernie55Parser::new(true, None, true);
        let events = feed_all(&mut p, &format!("{THINK_END}{CALL}not an invoke"));
        assert_eq!(texts(&events, EventKind::Reasoning), Vec::<String>::new());
        let content: String = texts(&events, EventKind::Content).concat();
        assert_eq!(content, format!("{CALL}not an invoke"));
        assert!(events.iter().all(|e| e.kind != EventKind::ToolCall));
    }

    /// Python `test_truncated_call_closes_streamed_json`: the cut-off
    /// call closes its JSON without a `tool_call`.
    #[test]
    fn truncated_call_closes_streamed_json() {
        let tools = tools();
        let mut p = Ernie55Parser::new(true, Some(&tools), true);
        // The first three letters of "hello", split so `typos` does not read
        // the cut-off fragment as a misspelling.
        let cut = "he".to_owned() + "l";
        let text = format!("{THINK_END}{CALL}\n<invoke name=\"calc\"><parameter name=\"expr\">{cut}");
        let events = feed_all(&mut p, &text);
        assert!(events.iter().all(|e| e.kind != EventKind::ToolCall));
        let streamed: String = texts(&events, EventKind::ToolArgs).concat();
        assert_eq!(streamed, format!("{{\"expr\":\"{cut}\"}}"));
        assert_eq!(serde_json::from_str::<Value>(&streamed).unwrap(), json!({"expr": cut}));
    }

    /// Python `test_reopened_and_stray_think_tags_never_leak`: the
    /// think tags never reach the answer, at every split boundary.
    #[test]
    fn reopened_and_stray_think_tags_never_leak() {
        let cases = [
            (true, format!("{THINK}thought 1{THINK_END}part 1{THINK}thought 2{THINK_END}part 2{THINK_END}"),
             "thought 1thought 2", "part 1part 2"),
            (false, format!("pre{THINK}hidden thought{THINK_END}post{THINK_END}"),
             "hidden thought", "prepost"),
            (true, format!("r1{THINK_END}c1{CALL}\n<invoke name=\"calc\"><parameter name=\"expr\">1</parameter></invoke>\n{CALL_END}{THINK}r2{THINK_END}c2"),
             "r1r2", "c1c2"),
            (false, format!("{CALL}not-a-call{THINK}hidden{THINK_END}after"),
             "hidden", &format!("{CALL}not-a-callafter")),
            (false, format!("{CALL}<invoke name=\"broken\"{THINK}hidden{THINK_END}after"),
             "hidden", &format!("{CALL}<invoke name=\"broken\"after")),
        ];
        let tools = tools();
        for (thinking, text, exp_r, exp_c) in cases {
            for step in [1, 2, 3, 7, 1000] {
                let mut p = Ernie55Parser::new(thinking, Some(&tools), true);
                let mut events = Vec::new();
                let mut last = 0;
                let mut cut = step;
                while cut < text.chars().count() {
                    let end = text.char_indices().nth(cut).map_or(text.len(), |(i, _)| i);
                    events.extend(p.feed(&text[last..end]));
                    last = end;
                    cut += step;
                }
                events.extend(p.feed(&text[last..]));
                events.extend(p.finish());
                let r: String = texts(&events, EventKind::Reasoning).concat();
                let c: String = texts(&events, EventKind::Content).concat();
                assert_eq!(r, exp_r, "step {step}");
                assert_eq!(c, exp_c, "step {step}");
                assert!(!r.contains(THINK) && !r.contains(THINK_END), "step {step}");
                assert!(!c.contains(THINK) && !c.contains(THINK_END), "step {step}");
            }
        }
    }

    /// The dialect's functions (Python `test_registry_and_properties`): the
    /// effort mapping, the forced opening. The dialect's pure constants
    /// (`NAME`, `STOP_TEXTS`, `REASONING_CLOSE`, `FORCED_CALL_ENDS_REPLY`,
    /// `CALL_NEWLINES`, `CAPS`) are public and read by the family `SPEC`
    /// and the engine kit, which the registry tests pin.
    #[test]
    fn registry_and_properties() {
        assert_eq!(
            effort_level(&EffortInput::Str("low".to_string())),
            Ok("low".to_string())
        );
        assert_eq!(
            effort_level(&EffortInput::Str("max".to_string())),
            Ok("high".to_string())
        );
        assert_eq!(
            effort_level(&EffortInput::Str("xhigh".to_string())),
            Ok("high".to_string())
        );
        assert_eq!(
            effort_level(&EffortInput::Int(50)),
            Err("unknown reasoning effort 50: use none, low, medium, high or max".to_string())
        );
        assert_eq!(forced_opening(Some("foo")), format!("{CALL}\n<invoke name=\"foo\">"));
        assert_eq!(forced_opening(None), format!("{CALL}\n<invoke name=\""));
    }

    /// The literal tags carry the dialect's own tokens at their `MARK0` marks,
    /// sorted longest-first (`serve/models/ernie55.py::Ernie55.literal_tags`).
    #[test]
    fn literal_tags_carry_the_own_tokens() {
        let tags = literal_tags(&[]);
        // `<|vision_start|>` (16 chars) is the frontend's longest; the ERNIE
        // tokens' longest is `<ernie:system_setting>` (22) and
        // `</ernie:system_setting>` (23).
        assert!(tags
            .iter()
            .any(|(t, m)| t == THINK && *m == char::from_u32(MARK0 + 15).unwrap()));
        assert!(tags
            .iter()
            .any(|(t, m)| t == THINK_END && *m == char::from_u32(MARK0 + 16).unwrap()));
        // The frontend's `<think>` mark survives.
        assert!(tags.iter().any(|(t, m)| t == "<think>" && *m == '\u{F0E01}'));
        for w in tags.windows(2) {
            assert!(w[0].0.chars().count() >= w[1].0.chars().count());
        }
    }

    /// The JSON error scanner: the C scanner's words at its positions.
    #[test]
    fn json_error_messages() {
        let cases = [
            ("not json", "Expecting value: line 1 column 1 (char 0)"),
            ("", "Expecting value: line 1 column 1 (char 0)"),
            ("  ", "Expecting value: line 1 column 3 (char 2)"),
            ("[1,", "Expecting value: line 1 column 4 (char 3)"),
            ("{\"a\": }", "Expecting value: line 1 column 7 (char 6)"),
            ("1 2", "Extra data: line 1 column 3 (char 2)"),
            ("1.", "Extra data: line 1 column 2 (char 1)"),
            ("[1 x]", "Expecting ',' delimiter: line 1 column 4 (char 3)"),
            ("{\"a\" 1}", "Expecting ':' delimiter: line 1 column 6 (char 5)"),
            (
                "{\"a\": 1,}",
                "Illegal trailing comma before end of object: line 1 column 8 (char 7)",
            ),
            (
                "[1,]",
                "Illegal trailing comma before end of array: line 1 column 3 (char 2)",
            ),
            ("[", "Expecting value: line 1 column 2 (char 1)"),
            (
                "{",
                "Expecting property name enclosed in double quotes: line 1 column 2 (char 1)",
            ),
            ("\"abc", "Unterminated string starting at: line 1 column 1 (char 0)"),
            ("\"a\\u00zz\"", "Invalid \\uXXXX escape: line 1 column 4 (char 3)"),
            ("-x", "Expecting value: line 1 column 1 (char 0)"),
            ("-Infinityx", "Extra data: line 1 column 10 (char 9)"),
            (
                "{\n bad}",
                "Expecting property name enclosed in double quotes: line 2 column 2 (char 3)",
            ),
        ];
        for (text, want) in cases {
            assert_eq!(py_json_loads_error(text).as_deref(), Some(want), "text {text:?}");
        }
        // The values Python reads: no error.
        for text in [
            "1",
            "null",
            "true",
            "false",
            "NaN",
            "Infinity",
            "-Infinity",
            "1e999",
            " 1 ",
            "{}",
            "[]",
            "{\"a\": 1}",
        ] {
            assert_eq!(py_json_loads_error(text), None, "text {text:?}");
        }
    }

    /// Python's `str()` / `repr()` of the JSON values the template feeds
    /// them: scalars in Python's spelling, containers as a Python repr
    /// (single quotes, `, ` separators), never JSON.
    #[test]
    fn py_str_and_repr_spellings() {
        assert_eq!(py_str(&json!(null)), "None");
        assert_eq!(py_str(&json!(true)), "True");
        assert_eq!(py_str(&json!(false)), "False");
        assert_eq!(py_str(&json!(3)), "3");
        assert_eq!(py_str(&json!(1.5)), "1.5");
        assert_eq!(py_str(&json!("plain")), "plain");
        assert_eq!(py_str(&json!([1, "a", null, true, 1.5])), "[1, 'a', None, True, 1.5]");
        assert_eq!(py_str(&json!({"k": 1, "s": "v"})), "{'k': 1, 's': 'v'}");
        assert_eq!(py_str(&json!({"nested": {"n": [1]}})), "{'nested': {'n': [1]}}");
        assert_eq!(py_repr_value(&json!("it's")), "\"it's\"");
    }

    /// The non-finite constants of `json.loads`: JSON whitespace around
    /// them is Python's, `str.strip()` characters are not, a text-kind
    /// schema keeps the raw text, and the streamed form is the bare token.
    #[test]
    fn decode_param_nonfinite_constants() {
        let integer = json!({"type": "integer"});
        let text = json!({"type": "string"});
        assert_eq!(nonfinite_constant(" NaN ", &integer), Some("NaN"));
        assert_eq!(nonfinite_constant("-Infinity", &integer), Some("-Infinity"));
        assert_eq!(nonfinite_constant("\u{1c}NaN", &integer), None);
        assert_eq!(nonfinite_constant("NaN", &text), None);
        assert_eq!(decode_param_py("NaN", &integer), json!("NaN"));
        assert_eq!(
            decoded_stream("NaN", &integer, &decode_param_py("NaN", &integer)),
            "NaN"
        );
        assert_eq!(decoded_stream(" 7 ", &integer, &decode_param_py(" 7 ", &integer)), "7");
    }
}
