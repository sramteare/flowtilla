//! Port of the V4.1 completion parser: `parse_tool_calls` and
//! `parse_message_from_completion_text` (basalt @ 0db0a4faa
//! `serve/models/deepseek41_encoding.py` 856-956).
//!
//! The parser reads a completion text that carries a DSML tool-call block and
//! rebuilds the assistant message: reasoning, summary and tool calls. The two
//! helpers it delegates to (`decode_dsml_to_arguments`,
//! `tool_calls_to_openai_format`) belong to the tools round; until then this
//! module carries private stand-ins marked `TEMP until R1a`.

use crate::deepseek41_encoding::{
    EncodeError, BOS_TOKEN, DSML_TOKEN, EOS_TOKEN, THINKING_END_TOKEN, THINKING_START_TOKEN,
};
use serde_json::{json, Value};
use std::fmt::Write as _;

// The DSML block and tag tokens of the parser. The Python builds them from
// `dsml_token` plus the three tag names (" calls", " invoke", " parameter";
// basalt @ 0db0a4faa `serve/models/deepseek41_encoding.py` 431-433, 865-869,
// 922); these const literals mirror those f-strings.
const TOOL_CALLS_START_TOKEN: &str = "\n\n<｜DSML｜ calls";
const TOOL_CALLS_END_TOKEN: &str = "</｜DSML｜ calls>";
const TOOL_CALL_START_TOKEN: &str = "<｜DSML｜ invoke";
const TOOL_CALL_END_TOKEN: &str = "</｜DSML｜ invoke";
const TOOL_PARAMETER_START_TOKEN: &str = "<｜DSML｜ parameter";
const TOOL_PARAMETER_END_TOKEN: &str = "/｜DSML｜ parameter";

/// The two characters the Python compares the inter-tag content against
/// (`">\n"`).
const ARROW_NEWLINE: &[char] = &['>', '\n'];

/// Python's `_read_until_stop` (basalt @ 0db0a4faa
/// `serve/models/deepseek41_encoding.py` 402-424): the leftmost of the stop
/// tokens at or after `index`, the index just past it, the code points before
/// it, and the matched token (`None` when none is found). Ties go to the
/// earlier stop in `stop`, like Python's strict `<` comparison. Offsets are
/// code points, as in Python.
fn read_until_stop(index: usize, chars: &[char], stop: &[&'static str]) -> (usize, Vec<char>, Option<&'static str>) {
    let mut min_pos = chars.len();
    let mut matched: Option<&'static str> = None;
    for s in stop {
        if let Some(pos) = find_from(chars, index, s) {
            if pos < min_pos {
                min_pos = pos;
                matched = Some(s);
            }
        }
    }
    if let Some(s) = matched {
        (min_pos + s.chars().count(), chars[index..min_pos].to_vec(), Some(s))
    } else {
        let content = if index < chars.len() {
            chars[index..].to_vec()
        } else {
            Vec::new()
        };
        (chars.len(), content, None)
    }
}

/// The first occurrence of `needle` at or after `from` (Python's
/// `text.find(needle, from)`), as a code-point index, or `None`.
fn find_from(chars: &[char], from: usize, needle: &str) -> Option<usize> {
    if from > chars.len() {
        return None;
    }
    let needle: Vec<char> = needle.chars().collect();
    if needle.len() > chars.len() - from {
        return None;
    }
    (from..=chars.len() - needle.len()).find(|&i| chars[i..i + needle.len()] == needle[..])
}

/// The `str` of a scanned content slice; the Python interpolates the content
/// string into its error messages.
fn render(chars: &[char]) -> String {
    chars.iter().copied().collect()
}

/// Python's `\s` for str patterns: the Unicode `White_Space` property plus
/// the four C0 separators U+001C-U+001F, which Python counts as whitespace
/// and Rust's `char::is_whitespace` does not.
fn is_py_whitespace(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{1c}' | '\u{1d}' | '\u{1e}' | '\u{1f}')
}

/// The Python `re.findall(r'^\s*name="(.*?)">\n$', tool_name_content,
/// flags=re.DOTALL)` (basalt @ 0db0a4faa
/// `serve/models/deepseek41_encoding.py` 884) as a hand-rolled scanner. The
/// pattern is anchored at the start and ends at `$`, so it matches at most
/// once: the result is the captured tool name or `None`. The capture ends
/// where `">\n` ends the content or - Python's `$` also matches before a
/// single trailing newline - where `">\n\n` ends it; the two suffixes are
/// mutually exclusive, so the non-greedy scan has a single outcome.
fn scan_tool_name(content: &[char]) -> Option<String> {
    let prefix = ['n', 'a', 'm', 'e', '=', '"'];
    let mut i = 0;
    while i < content.len() && is_py_whitespace(content[i]) {
        i += 1;
    }
    if content.len() < i + prefix.len() || content[i..i + prefix.len()] != prefix {
        return None;
    }
    let start = i + prefix.len();
    if content.len() >= start + 3 && content[content.len() - 3..] == ['"', '>', '\n'] {
        return Some(render(&content[start..content.len() - 3]));
    }
    if content.len() >= start + 4 && content[content.len() - 4..] == ['"', '>', '\n', '\n'] {
        return Some(render(&content[start..content.len() - 4]));
    }
    None
}

const PARAM_PREFIX: &[char] = &[' ', 'n', 'a', 'm', 'e', '=', '"'];
const PARAM_SEPARATOR: &[char] = &['"', ' ', 's', 't', 'r', 'i', 'n', 'g', '=', '"'];
const PARAM_FLAG_TRUE: &[char] = &['t', 'r', 'u', 'e', '"', '>'];
const PARAM_FLAG_FALSE: &[char] = &['f', 'a', 'l', 's', 'e', '"', '>'];

/// The Python `re.findall(r'^ name="(.*?)" string="(true|false)">(.*?)<$',
/// param_content, flags=re.DOTALL)` (basalt @ 0db0a4faa
/// `serve/models/deepseek41_encoding.py` 894) as a hand-rolled scanner. The
/// pattern is anchored at the start and ends at `$`, so it matches at most
/// once: the result is the (param name, string flag, value) triple or `None`.
/// Like Python's non-greedy captures with backtracking, the name capture is
/// the shortest prefix that lets the rest match (on failure the scan resumes
/// one code point later), and the value capture the shortest prefix ending in
/// `<` at the end of the content (one trailing newline allowed, as above).
fn scan_param(content: &[char]) -> Option<(String, String, String)> {
    if content.len() < PARAM_PREFIX.len() || content[..PARAM_PREFIX.len()] != *PARAM_PREFIX {
        return None;
    }
    let mut name_end = PARAM_PREFIX.len();
    while name_end + PARAM_SEPARATOR.len() <= content.len() {
        if content[name_end..name_end + PARAM_SEPARATOR.len()] == *PARAM_SEPARATOR {
            let after = name_end + PARAM_SEPARATOR.len();
            let (flag, value_start) = if content[after..].starts_with(PARAM_FLAG_TRUE) {
                ("true", after + 6)
            } else if content[after..].starts_with(PARAM_FLAG_FALSE) {
                ("false", after + 7)
            } else {
                name_end += 1;
                continue;
            };
            let mut value_end = value_start;
            while value_end < content.len() {
                let end_ok = value_end + 1 == content.len()
                    || (value_end + 2 == content.len() && content[value_end + 1] == '\n');
                if content[value_end] == '<' && end_ok {
                    return Some((
                        render(&content[PARAM_PREFIX.len()..name_end]),
                        flag.to_string(),
                        render(&content[value_start..value_end]),
                    ));
                }
                value_end += 1;
            }
        }
        name_end += 1;
    }
    None
}

/// Python's `to_json` for the string values `decode_dsml_to_arguments`
/// re-quotes (basalt @ 0db0a4faa `serve/models/deepseek41_encoding.py`
/// 78-84, called with `ensure_ascii=False`): a JSON string with `"` and `\`
/// escaped, the five short control escapes and `\u00xx` for the other C0
/// controls; every other code point passes through verbatim.
fn py_json_string(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for c in value.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\u{0c}' => out.push_str("\\f"),
            '\r' => out.push_str("\\r"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Python's `_split_tool_name` as `decode_dsml_to_arguments` calls it, with no
/// explicit namespace (basalt @ 0db0a4faa
/// `serve/models/deepseek41_encoding.py` 103-116): a `::` prefix becomes the
/// namespace, and a `::` left in the bare name is an error. The "Conflicting
/// tool namespaces" and "Tool namespace must not contain '::'" raises need an
/// explicit namespace argument, which this call site never passes.
fn split_tool_name(name: &str) -> Result<(Option<String>, String), EncodeError> {
    match name.split_once("::") {
        Some((prefix, bare)) => {
            if bare.contains("::") {
                return Err(EncodeError(format!("Tool name must not contain '::': {bare}")));
            }
            Ok((Some(prefix.to_string()), bare.to_string()))
        }
        None => Ok((None, name.to_string())),
    }
}

// TEMP until R1a: the real helpers land in deepseek41_tools (basalt @
// 0db0a4faa `serve/models/deepseek41_encoding.py` 142-180); the integration
// step swaps these stand-ins for the real ones.

/// Stand-in for Python's `decode_dsml_to_arguments` (basalt @ 0db0a4faa
/// `serve/models/deepseek41_encoding.py` 159-180): the tool-call dict with
/// `name`, `arguments` (a JSON string) and, when the name carried a `::`
/// namespace, `namespace`. `tool_args` holds the (param name, value, string
/// flag) triples in insertion order; a `true` flag re-quotes the value with
/// `py_json_string`, a `false` flag splices the raw text in.
fn decode_dsml_to_arguments(tool_name: &str, tool_args: &[(String, String, String)]) -> Result<Value, EncodeError> {
    let mut parts: Vec<String> = Vec::with_capacity(tool_args.len());
    for (key, value, string) in tool_args {
        let rendered = if string == "true" {
            py_json_string(value)
        } else {
            value.clone()
        };
        parts.push(format!("{}: {rendered}", py_json_string(key)));
    }
    let arguments = format!("{{{}}}", parts.join(", "));
    let (namespace, name) = split_tool_name(tool_name)?;
    let mut tool_call = json!({ "name": name, "arguments": arguments });
    if let Some(namespace) = namespace {
        tool_call["namespace"] = json!(namespace);
    }
    Ok(tool_call)
}

/// `tool_call[key]` in Python: the value, or the `KeyError` message (the
/// quoted key) as an `EncodeError`.
fn required_field<'a>(tool_call: &'a Value, key: &str) -> Result<&'a Value, EncodeError> {
    tool_call.get(key).ok_or_else(|| EncodeError(format!("'{key}'")))
}

/// Stand-in for Python's `tool_calls_to_openai_format` (basalt @ 0db0a4faa
/// `serve/models/deepseek41_encoding.py` 142-156): each internal tool-call
/// dict becomes `{"type": "function", "function": {"name": ..., "arguments":
/// ...}}`, plus `namespace` when the internal call carries one.
fn tool_calls_to_openai_format(tool_calls: &[Value]) -> Result<Vec<Value>, EncodeError> {
    let mut calls = Vec::with_capacity(tool_calls.len());
    for tool_call in tool_calls {
        let name = required_field(tool_call, "name")?;
        let arguments = required_field(tool_call, "arguments")?;
        let mut call = json!({
            "type": "function",
            "function": { "name": name, "arguments": arguments },
        });
        if let Some(namespace) = tool_call.get("namespace").filter(|v| !v.is_null()) {
            call["namespace"] = namespace.clone();
        }
        calls.push(call);
    }
    Ok(calls)
}

/// Parse the V4.1 DSML tool calls from `text` starting at the code-point
/// index `index` (basalt @ 0db0a4faa `serve/models/deepseek41_encoding.py`
/// 856-909): the index just past what was read, the last stop token seen
/// (`None` when the text ran out) and the tool-call dicts.
///
/// # Errors
///
/// The Python `ValueError`s with their exact messages: `Tool call format
/// error: ...`, `Missing special token in tool calls`, `Tool name format
/// error: ...`, `Parameter format error: ...`, `Duplicate parameter name:
/// ...`, plus whatever `decode_dsml_to_arguments` raises.
pub fn parse_tool_calls(index: usize, text: &str) -> Result<(usize, Option<&'static str>, Vec<Value>), EncodeError> {
    let chars: Vec<char> = text.chars().collect();
    let mut tool_calls: Vec<Value> = Vec::new();
    let mut stop_token: Option<&'static str> = None;
    let mut index = index;

    while index < chars.len() {
        let (next, content, stop) = read_until_stop(index, &chars, &[TOOL_CALL_START_TOKEN, TOOL_CALLS_END_TOKEN]);
        index = next;
        stop_token = stop;
        if content.as_slice() != ARROW_NEWLINE {
            return Err(EncodeError(format!(
                "Tool call format error: expected '>\\n' but got '{}'",
                render(&content)
            )));
        }
        if stop_token == Some(TOOL_CALLS_END_TOKEN) {
            break;
        }
        if stop_token.is_none() {
            return Err(EncodeError("Missing special token in tool calls".to_string()));
        }

        let (next, tool_name_content, stop) =
            read_until_stop(index, &chars, &[TOOL_PARAMETER_START_TOKEN, TOOL_CALL_END_TOKEN]);
        index = next;
        stop_token = stop;

        let tool_name = scan_tool_name(&tool_name_content)
            .ok_or_else(|| EncodeError(format!("Tool name format error: '{}'", render(&tool_name_content))))?;

        let mut tool_args: Vec<(String, String, String)> = Vec::new();
        while stop_token == Some(TOOL_PARAMETER_START_TOKEN) {
            // Python assigns `stop_token` from this read too, but the read
            // below overwrites it before any read, so the value stays
            // dropped (the loop condition reads the overwrite).
            let (next, param_content, _) = read_until_stop(index, &chars, &[TOOL_PARAMETER_END_TOKEN]);
            index = next;

            let (param_name, string, param_value) = scan_param(&param_content)
                .ok_or_else(|| EncodeError(format!("Parameter format error: '{}'", render(&param_content))))?;
            if tool_args.iter().any(|(name, _, _)| *name == param_name) {
                return Err(EncodeError(format!("Duplicate parameter name: '{param_name}'")));
            }
            tool_args.push((param_name, param_value, string));

            let (next, content, stop) =
                read_until_stop(index, &chars, &[TOOL_PARAMETER_START_TOKEN, TOOL_CALL_END_TOKEN]);
            index = next;
            stop_token = stop;
            if content.as_slice() != ARROW_NEWLINE {
                return Err(EncodeError(format!(
                    "Parameter format error: expected '>\\n' but got '{}'",
                    render(&content)
                )));
            }
        }

        tool_calls.push(decode_dsml_to_arguments(&tool_name, &tool_args)?);
    }

    Ok((index, stop_token, tool_calls))
}

/// Parse a model completion text into the structured assistant message of the
/// V4.1 format (basalt @ 0db0a4faa `serve/models/deepseek41_encoding.py`
/// 912-956): the object with `role`, `content`, `reasoning_content` and
/// OpenAI-format `tool_calls`. Any `thinking_mode` other than `thinking`
/// behaves like chat mode, as in Python.
///
/// # Errors
///
/// The Python `ValueError`s and `AssertionError`s with their exact messages:
/// `Invalid thinking format: missing </think>`, `Invalid format: missing EOS
/// token`, `Unexpected content after tool calls`, `Unexpected content at
/// end`, `Unexpected special token '...' in content`, plus whatever
/// `parse_tool_calls` raises.
pub fn parse_message_from_completion_text(text: &str, thinking_mode: &str) -> Result<Value, EncodeError> {
    let chars: Vec<char> = text.chars().collect();
    let mut reasoning_content = String::new();
    let mut tool_calls: Vec<Value> = Vec::new();
    let mut index = 0usize;
    // Python initialises `stop_token` and `summary_content` to None/"" up
    // front; both are overwritten before any read on every path, so they are
    // declared here without a dead initial value.
    let mut stop_token;

    let is_thinking = thinking_mode == "thinking";
    let mut is_tool_calling = false;

    if is_thinking {
        let (next, content, stop) = read_until_stop(index, &chars, &[THINKING_END_TOKEN, TOOL_CALLS_START_TOKEN]);
        index = next;
        stop_token = stop;
        reasoning_content = render(&content);
        if stop_token != Some(THINKING_END_TOKEN) {
            return Err(EncodeError("Invalid thinking format: missing </think>".to_string()));
        }
    }

    let (next, content, stop) = read_until_stop(index, &chars, &[EOS_TOKEN, TOOL_CALLS_START_TOKEN]);
    index = next;
    stop_token = stop;
    let summary_content = render(&content);
    if stop == Some(TOOL_CALLS_START_TOKEN) {
        is_tool_calling = true;
    } else if stop != Some(EOS_TOKEN) {
        return Err(EncodeError("Invalid format: missing EOS token".to_string()));
    }

    if is_tool_calling {
        // Python assigns `stop_token` here too, but the EOS read below
        // overwrites it before any read, so the value stays dropped.
        let (next, _, calls) = parse_tool_calls(index, text)?;
        index = next;
        tool_calls = calls;

        let (next, tool_ends_text, stop) = read_until_stop(index, &chars, &[EOS_TOKEN]);
        index = next;
        stop_token = stop;
        if !tool_ends_text.is_empty() {
            return Err(EncodeError("Unexpected content after tool calls".to_string()));
        }
    }

    if index != chars.len() || !matches!(stop_token, None | Some(EOS_TOKEN)) {
        return Err(EncodeError("Unexpected content at end".to_string()));
    }

    for sp_token in [
        BOS_TOKEN,
        EOS_TOKEN,
        THINKING_START_TOKEN,
        THINKING_END_TOKEN,
        DSML_TOKEN,
    ] {
        if summary_content.contains(sp_token) || reasoning_content.contains(sp_token) {
            return Err(EncodeError(format!("Unexpected special token '{sp_token}' in content")));
        }
    }

    let openai_tool_calls = tool_calls_to_openai_format(&tool_calls)?;
    Ok(json!({
        "role": "assistant",
        "content": summary_content,
        "reasoning_content": reasoning_content,
        "tool_calls": openai_tool_calls,
    }))
}
