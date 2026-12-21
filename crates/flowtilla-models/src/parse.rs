//! Pure building blocks of BASALT's output parser: the parts of
//! `serve/frontend.py:842-1200` (the `ToolCall` and `Event` types, the call
//! tags, and the pure functions the parser is built on) plus `JsonPrefix`
//! (1202-1327), `CodeTracker` (1328-1442), `ends_in_a_quote` (1444-1465)
//! and `OutputParser` (1466-1982).
//!
//! # Offsets
//!
//! Python indexes strings by code point. Here every offset a function takes
//! or returns is a UTF-8 **byte** offset on a `char` boundary, except the
//! negative results that mirror Python's `-1` (nothing found) and `-2`
//! (candidate awaiting more output) sentinels.

use std::collections::HashMap;
use std::sync::OnceLock;

use fancy_regex::Regex;
use serde_json::{Map, Value};

/// Python `ValueError` raised by the ported functions; every Python `raise`
/// becomes an `Err` of this.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValueError(pub String);

impl ValueError {
    #[must_use]
    pub fn new(msg: impl Into<String>) -> Self {
        Self(msg.into())
    }
}

impl std::fmt::Display for ValueError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ValueError {}

/// A finished tool call: Python `ToolCall` (frontend.py:841-845). The `id`
/// is Python's `"call_" + uuid4().hex[:24]`; there is no `uuid` crate, so the
/// caller supplies ids. The id stays out of equality (the Python compares
/// calls by name and arguments in tests).
#[derive(Debug, Clone)]
pub struct ToolCall {
    pub name: String,
    /// A JSON object.
    pub arguments: Value,
    pub id: String,
}

impl PartialEq for ToolCall {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name && self.arguments == other.arguments
    }
}

impl Eq for ToolCall {}

/// The `kind` of a Python `Event` (frontend.py:848-852): the five spellings
/// `Event("` uses in frontend.py: `"reasoning"`, `"content"`, `"tool_call"`,
/// `"tool_start"` (1563), `"tool_args"` (1550, 1712).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventKind {
    /// `"reasoning"`
    Reasoning,
    /// `"content"`
    Content,
    /// `"tool_call"`
    ToolCall,
    /// `"tool_start"`
    ToolStart,
    /// `"tool_args"`
    ToolArgs,
}

/// A parser output event: Python `Event` (frontend.py:847-852).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Event {
    pub kind: EventKind,
    pub text: String,
    pub call: Option<ToolCall>,
}

/// Python `THINK_END` (frontend.py:855).
pub const THINK_END: &str = "</think>";
/// Python `THINK_QUOTE_WINDOW` (frontend.py:857).
pub const THINK_QUOTE_WINDOW: usize = 4;
/// Python `CALL_START` (frontend.py:858).
pub const CALL_START: &str = "<tool_call>";
/// Python `CALL_END` (frontend.py:859).
pub const CALL_END: &str = "</tool_call>";
/// Python `PARAM_END` (frontend.py:862).
pub const PARAM_END: &str = "</parameter>";

/// Python `FUNC_END` (frontend.py:863).
pub const FUNC_END: &str = "</function>";
/// Python `PARAM_START` (frontend.py:864).
pub const PARAM_START: &str = "<parameter=";
/// Python `FUNC_START` (frontend.py:865).
pub const FUNC_START: &str = "<function=";

/// Python `_QUOTED_OPEN` (frontend.py:866).
///
/// # Panics
///
/// Panics if the static pattern does not compile, which it never does (the
/// Python compiles it at import time too).
#[must_use]
pub fn quoted_open() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| compile(r"<function=[^<>\s\x1c-\x1f]+>[\s\x1c-\x1f]*(?:<parameter=|</function>)"))
}

/// Python `_DQUOTE` (frontend.py:867): a double quote behind an even run of
/// backslashes.
///
/// # Panics
///
/// Panics if the static pattern does not compile, which it never does (the
/// Python compiles it at import time too).
#[must_use]
pub fn dquote() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| compile(r#"(?<!\\)(?:\\\\)*""#))
}

/// Python `_QUOTE_OPENERS` (frontend.py:868): a quote right after one of
/// these opens a quotation.
pub const QUOTE_OPENERS: [char; 6] = [' ', '\t', '(', '[', '{', ':'];

/// `usize` to `i64` without a cast; saturating at `i64::MAX`, unreachable
/// for texts a process can hold.
fn off(n: usize) -> i64 {
    i64::try_from(n).unwrap_or(i64::MAX)
}

/// `len()` as an `i64`, for arithmetic that mixes offsets with `-1`.
fn ilen(s: &str) -> i64 {
    off(s.len())
}

/// Python `text.find(needle, from)` on byte offsets; -1 when absent. Tags
/// start with `<`, a byte no multi-byte character continues with, so a byte
/// search from the same position finds the same match as Python's code-point
/// search.
fn find_from(hay: &str, needle: &str, from: i64) -> i64 {
    let start = usize::try_from(from).map_or(hay.len(), |f| f.min(hay.len()));
    hay.get(start..)
        .and_then(|s| s.find(needle))
        .map_or(-1, |i| off(start + i))
}

/// Python `text.find(char, from)` on byte offsets; -1 when absent.
fn find_char_from(hay: &str, needle: char, from: i64) -> i64 {
    let start = usize::try_from(from).map_or(hay.len(), |f| f.min(hay.len()));
    hay.get(start..)
        .and_then(|s| s.find(needle))
        .map_or(-1, |i| off(start + i))
}

/// Python `text[from:]`: the suffix from a byte offset; empty past the end.
fn slice_from(text: &str, from: i64) -> &str {
    usize::try_from(from)
        .ok()
        .and_then(|f| text.get(f..))
        .unwrap_or_default()
}

/// Python `text[from:to]` on byte offsets; empty for an out-of-range window.
fn slice_between(text: &str, from: i64, to: i64) -> &str {
    match (usize::try_from(from), usize::try_from(to)) {
        (Ok(f), Ok(t)) if f <= t => text.get(f..t).map_or("", |s| s),
        _ => "",
    }
}

/// The call scan's window `buf[sp..]`, read as Python's `value[self.sp:]`
/// reads it: a window past the end or off a `char` boundary reads as `""`.
/// `set_buf` maps `sp` through the character count, so such a window only
/// occurs where Python's slice comes out empty, plus in the one inexact case
/// there: a `sp` left past the end stays that many BYTES past, exact while
/// the text appended later is ASCII; multi-byte text appended later can
/// leave it inside a character, where Python would still read a suffix.
fn rest_of(buf: &str, sp: usize) -> &str {
    buf.get(sp..).unwrap_or("")
}

/// The Python's `str.isspace()` character set: Rust's `char::is_whitespace`
/// plus U+001C, U+001D, U+001E and U+001F, which Python's argument-less
/// `str.strip`, `str.lstrip` and `str.rstrip` and a str regex `\s` also
/// count as whitespace while Rust's `trim*` and `char::is_whitespace` do
/// not. Every argument-less Python strip and `isspace` in this port goes
/// through these, never through `trim*` directly.
#[must_use]
pub fn py_is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Python `text.strip()` with no argument: [`py_is_space`] characters
/// trimmed from both ends.
pub fn py_strip(s: &str) -> &str {
    s.trim_matches(py_is_space)
}

/// Python `text.lstrip()` with no argument.
pub fn py_lstrip(s: &str) -> &str {
    s.trim_start_matches(py_is_space)
}

/// Python `text.rstrip()` with no argument.
pub fn py_rstrip(s: &str) -> &str {
    s.trim_end_matches(py_is_space)
}

/// Python truthiness of a JSON value (`or` / `if value` in the ported code).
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

/// A JSON string equal to `want`.
fn type_is(v: &Value, want: &str) -> bool {
    matches!(v, Value::String(s) if s == want)
}

/// Python `_tail` (frontend.py:871-874): the end of `text` that may still be
/// the start of `tag`: its last `len(tag) - 1` characters. Python slices
/// with a possibly negative start (`text[len(text) - len(tag) + 1:]`), so a
/// text shorter than `len(tag) - 1` keeps its last
/// `2 * chars(text) - len(tag) + 1` characters (all of it when the tag is
/// more than twice as long) - not the whole text either way.
#[must_use]
pub fn tail(text: &str, tag: &str) -> String {
    let keep = tag.chars().count().saturating_sub(1);
    if keep == 0 {
        return String::new();
    }
    let n = text.chars().count();
    let from = if n >= keep {
        n - keep
    } else {
        n.saturating_sub(keep - n)
    };
    match text.char_indices().nth(from) {
        Some((start, _)) => text[start..].to_string(),
        None => String::new(),
    }
}

/// Python `_full_close_end` (frontend.py:876-883): for the `PARAM_END` at
/// `at`, the byte offset just past the `FUNC_END` and `close` that follow it
/// (whitespace between), or -1 when the three are not all there.
#[must_use]
pub fn full_close_end(text: &str, at: i64, close: &str) -> i64 {
    let after = usize::try_from(at)
        .ok()
        .and_then(|a| a.checked_add(PARAM_END.len()))
        .and_then(|p| text.get(p..))
        .map_or("", py_lstrip);
    if !after.starts_with(FUNC_END) {
        return -1;
    }
    let rest = py_lstrip(after.strip_prefix(FUNC_END).unwrap_or_default());
    if rest.starts_with(close) {
        ilen(text) - ilen(rest) + ilen(close)
    } else {
        -1
    }
}

/// Python `_closes_again` (frontend.py:885-900): for the output after a
/// whole `PARAM_END FUNC_END close`: `Some(true)` when it reaches another
/// whole close before any `opener` opens (the first close was then text
/// inside the value); `Some(false)` for a real end; `None` while the output
/// so far cannot tell.
#[must_use]
pub fn closes_again(rest: &str, final_: bool, close: &str, opener: &str) -> Option<bool> {
    if py_strip(rest).is_empty() {
        return if final_ { Some(false) } else { None };
    }
    let opens = find_from(rest, opener, 0);
    let mut at = find_from(rest, PARAM_END, 0);
    while at >= 0 && (opens < 0 || at < opens) {
        if full_close_end(rest, at, close) >= 0 {
            return Some(true);
        }
        at = find_from(rest, PARAM_END, at + 1);
    }
    if final_ || opens >= 0 {
        Some(false)
    } else {
        None
    }
}

/// Python `len(_QUOTED_OPEN.findall(text, 0, end))`: whole matches inside
/// the prefix `text[..end]`.
fn quoted_open_count(text: &str, end: usize) -> i64 {
    match text.get(..end) {
        Some(part) => off(quoted_open().find_iter(part).flatten().count()),
        None => 0,
    }
}

/// Python `text.count(needle, 0, end)`: non-overlapping occurrences before
/// byte offset `end`.
fn count_before(text: &str, needle: &str, end: usize) -> i64 {
    let Some(part) = text.get(..end) else {
        return 0;
    };
    let mut n: i64 = 0;
    let mut from = 0usize;
    while let Some(i) = part.get(from..).and_then(|s| s.find(needle)) {
        n += 1;
        from += i + needle.len();
    }
    n
}

/// Python `_param_end_info` (frontend.py:902-940): like `param_end`, also
/// returning whether a -2 result can only resolve on a future tag or
/// `final`. A non-dict `close`/`opener` spelling is as the text spells the
/// call's tags.
#[must_use]
pub fn param_end_info(text: &str, final_: bool, name: Option<&str>, close: &str, opener: &str) -> (i64, bool) {
    let mut at = find_from(text, PARAM_END, 0);
    let mut fallback: i64 = -1;
    while at >= 0 {
        let after = py_lstrip(slice_from(text, at + ilen(PARAM_END)));
        let mut candidate: i64 = -1;
        let mut wait_tags = false;
        if after.starts_with(PARAM_START) {
            let gt = find_char_from(after, '>', 0);
            if gt < 0 {
                candidate = if final_ { at } else { -2 };
            } else if name.is_none_or(|n| py_strip(slice_between(after, ilen(PARAM_START), gt)) != n) {
                candidate = at;
            }
        } else if after.starts_with(FUNC_END) {
            let end = full_close_end(text, at, close);
            if end >= 0 {
                match closes_again(slice_from(text, end), final_, close, opener) {
                    None => {
                        candidate = -2;
                        wait_tags = true;
                    }
                    Some(true) => candidate = -1,
                    Some(false) => candidate = at,
                }
            } else {
                let tail_text = py_lstrip(after.strip_prefix(FUNC_END).unwrap_or_default());
                // the close may still be arriving: what follows it decides
                if final_ || !(tail_text.is_empty() || close.starts_with(tail_text)) {
                    candidate = at;
                } else {
                    candidate = -2;
                }
            }
        } else if after.is_empty() || PARAM_START.starts_with(after) || FUNC_END.starts_with(after) {
            candidate = if final_ { at } else { -2 };
        }
        if candidate != -1 {
            let quoted = match usize::try_from(at) {
                Ok(u) => quoted_open_count(text, u),
                Err(_) => 0,
            };
            let closed = match usize::try_from(at) {
                Ok(u) => count_before(text, FUNC_END, u),
                Err(_) => 0,
            };
            if quoted <= closed {
                return (candidate, wait_tags);
            }
            if fallback < 0 {
                fallback = at;
            }
        }
        at = find_from(text, PARAM_END, at + 1);
    }
    // an unclosed quoted function must not hide the enclosing call at end of output
    if final_ {
        return (fallback, false);
    }
    if fallback >= 0 {
        (-2, true)
    } else {
        (-1, false)
    }
}

/// Python `param_end` (frontend.py:942-947): a structural parameter close,
/// keeping quoted calls, a reopened parameter and a quoted whole call close
/// inside its value. -1: none yet; -2: candidate awaiting more output.
/// `final_` falls back to the plain structural close.
#[must_use]
pub fn param_end(text: &str, final_: bool, name: Option<&str>) -> i64 {
    param_end_info(text, final_, name, CALL_END, CALL_START).0
}

/// Python `call_end` (frontend.py:949-985): where a call body ends: the
/// `CALL_END` after its own `FUNC_END` (found via `param_end`); -1 when
/// incomplete. A body not in the call format ends at the first `CALL_END`.
#[must_use]
pub fn call_end(text: &str, final_: bool) -> i64 {
    let s = py_lstrip(text);
    let mut pos = ilen(text) - ilen(s);
    if !s.starts_with(FUNC_START) {
        return if FUNC_START.starts_with(s) {
            -1
        } else {
            find_from(text, CALL_END, 0)
        };
    }
    let mut gt = find_char_from(text, '>', pos);
    if gt < 0 {
        return -1;
    }
    pos = gt + 1;
    loop {
        let rest = slice_from(text, pos);
        let s = py_lstrip(rest);
        pos += ilen(rest) - ilen(s);
        if s.starts_with(PARAM_START) {
            gt = find_char_from(text, '>', pos);
            if gt < 0 {
                return -1;
            }
            let pname = py_strip(slice_between(text, pos + ilen(PARAM_START), gt));
            let end = param_end(slice_from(text, gt + 1), final_, Some(pname));
            if end < 0 {
                return -1;
            }
            pos = gt + 1 + end + ilen(PARAM_END);
        } else if s.starts_with(FUNC_END) {
            let rest = slice_from(text, pos + ilen(FUNC_END));
            let s = py_lstrip(rest);
            if s.starts_with(CALL_END) {
                return pos + ilen(FUNC_END) + ilen(rest) - ilen(s);
            }
            if CALL_END.starts_with(s) {
                return -1;
            }
            return find_from(text, CALL_END, pos);
        } else if s.is_empty() || PARAM_START.starts_with(s) || FUNC_END.starts_with(s) {
            return -1;
        } else {
            return find_from(text, CALL_END, pos);
        }
    }
}

/// The Python `tool_choice_of` result tuple: `("auto", None)` is `Auto`,
/// `("none", None)` is `Off`, `("required", None)` is `Required` and
/// `("named", n)` is `Named(n)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoice {
    /// `"auto"`
    Auto,
    /// `"none"`
    Off,
    /// `"required"`
    Required,
    /// `("named", name)`
    Named(String),
}

/// Python `json.dumps(value)[:120]` for the error message. The separator
/// style follows `serde_json`, not Python's `json.dumps`; only the
/// message text differs.
fn dump_trunc(value: &Value) -> String {
    match serde_json::to_string(value) {
        Ok(s) => s.chars().take(120).collect(),
        Err(_) => "null".to_string(),
    }
}

/// Python `tool_choice_of` (frontend.py:987-1011): a client's `tool_choice`
/// in any API's shape.
///
/// # Errors
///
/// Python `ValueError`: a named choice without the tool's name, or a value
/// this does not know.
pub fn tool_choice_of(tool_choice: &Value) -> Result<ToolChoice, ValueError> {
    if tool_choice.is_null() {
        return Ok(ToolChoice::Auto);
    }
    if let Some(s) = tool_choice.as_str() {
        match s {
            "auto" => return Ok(ToolChoice::Auto),
            "none" => return Ok(ToolChoice::Off),
            "required" => return Ok(ToolChoice::Required),
            _ => {}
        }
    } else if let Some(obj) = tool_choice.as_object() {
        if let Some(kind) = obj.get("type").and_then(Value::as_str) {
            match kind {
                "auto" => return Ok(ToolChoice::Auto),
                "none" => return Ok(ToolChoice::Off),
                "any" | "required" => return Ok(ToolChoice::Required),
                "function" | "tool" | "custom" => {
                    let inner = obj
                        .get("function")
                        .and_then(Value::as_object)
                        .and_then(|f| f.get("name"));
                    let name = match inner {
                        Some(v) if truthy(v) => Some(v),
                        _ => obj.get("name"),
                    };
                    if let Some(n) = name.and_then(Value::as_str) {
                        if !n.is_empty() {
                            let full = match obj.get("namespace").and_then(Value::as_str) {
                                Some(sp) if !sp.is_empty() => format!("{sp}.{n}"),
                                _ => n.to_string(),
                            };
                            return Ok(ToolChoice::Named(full));
                        }
                    }
                    return Err(ValueError::new("tool_choice: a named choice needs the tool's name"));
                }
                _ => {}
            }
        }
    }
    Err(ValueError::new(format!(
        "tool_choice: unsupported value {}; use auto, none, required (Anthropic: any) or a named tool",
        dump_trunc(tool_choice)
    )))
}

/// Python `forced_call` (frontend.py:1013-1035): `tool_choice` to the tools
/// to offer and the text that opens the call the reply must make. A
/// `tools` value that is not `null` or an array of objects is treated as
/// holding no tool names (Python would crash there).
///
/// # Errors
///
/// Python `ValueError`: a forced choice with no tools, or naming a tool the
/// request lacks.
pub fn forced_call(
    tool_choice: &Value,
    tools: &Value,
    opening: Option<&dyn Fn(&str) -> String>,
) -> Result<(Option<Value>, Option<String>), ValueError> {
    let choice = tool_choice_of(tool_choice)?;
    let mut name: Option<String> = match &choice {
        ToolChoice::Named(n) => Some(n.clone()),
        ToolChoice::Auto | ToolChoice::Off | ToolChoice::Required => None,
    };
    if choice == ToolChoice::Off {
        return Ok((None, None));
    }
    if choice == ToolChoice::Auto {
        return Ok((if tools.is_null() { None } else { Some(tools.clone()) }, None));
    }
    let names: Vec<Option<&Value>> = tools
        .as_array()
        .map_or_else(Vec::new, |arr| arr.iter().map(|t| t.get("name")).collect());
    if choice == ToolChoice::Required {
        if names.is_empty() {
            return Err(ValueError::new(
                "tool_choice: required needs at least one tool in the request",
            ));
        }
        if names.len() == 1 {
            name = names[0].and_then(Value::as_str).map(str::to_string);
        }
    } else {
        let n = match &name {
            Some(s) => s.clone(),
            None => String::new(),
        };
        if !names.iter().any(|e| e.is_some_and(|v| v == n.as_str())) {
            return Err(ValueError::new(format!(
                "tool_choice: the request has no tool named {n:?}"
            )));
        }
    }
    if let Some(f) = opening {
        let n: &str = match &name {
            Some(s) => s.as_str(),
            None => "",
        };
        return Ok((Some(tools.clone()), Some(f(n))));
    }
    let open = match &name {
        Some(s) if !s.is_empty() => format!("{CALL_START}\n<function={s}>\n"),
        _ => format!("{CALL_START}\n"),
    };
    Ok((Some(tools.clone()), Some(open)))
}

/// Python `_is_string_choice_union` (tool_calls.py:211-233): a `oneOf`/`anyOf`
/// of finite string `const`/`enum` branches that can be written as raw text.
fn is_string_choice_union(schema: &Value) -> bool {
    let Some(obj) = schema.as_object() else {
        return false;
    };
    let forms = ["oneOf", "anyOf"].iter().filter(|k| obj.contains_key(**k)).count();
    if forms != 1
        || obj
            .keys()
            .any(|k| !matches!(k.as_str(), "oneOf" | "anyOf" | "title" | "description"))
    {
        return false;
    }
    let form = if obj.contains_key("oneOf") { "oneOf" } else { "anyOf" };
    let Some(branches) = obj.get(form).and_then(Value::as_array) else {
        return false;
    };
    if branches.is_empty() {
        return false;
    }
    let mut seen: Vec<&str> = Vec::new();
    for branch in branches {
        let Some(b) = branch.as_object() else {
            return false;
        };
        if b.keys()
            .any(|k| !matches!(k.as_str(), "type" | "enum" | "const" | "title" | "description"))
        {
            return false;
        }
        let bt = match b.get("type") {
            None => "string",
            Some(Value::String(t)) => t.as_str(),
            Some(_) => return false,
        };
        if bt != "string" || b.contains_key("enum") == b.contains_key("const") {
            return false;
        }
        let values: Vec<&str> = if let Some(arr) = b.get("enum").and_then(Value::as_array) {
            if arr.is_empty() {
                return false;
            }
            let mut out = Vec::with_capacity(arr.len());
            for v in arr {
                let Some(s) = v.as_str() else {
                    return false;
                };
                out.push(s);
            }
            out
        } else if let Some(Value::String(s)) = b.get("const") {
            vec![s.as_str()]
        } else {
            return false;
        };
        for value in values {
            if value.is_empty()
                || value.chars().any(|c| (c as u32) < 32 || c == '\u{7f}' || c == '<')
                || (form == "oneOf" && seen.contains(&value))
            {
                return false;
            }
            seen.push(value);
        }
    }
    true
}

/// Python `_is_bare_type_union` (tool_calls.py:236-258): a `oneOf`/`anyOf`
/// whose branches carry only `type`/`title`/`description` and name `"string"`.
fn is_bare_type_union(schema: &Value) -> (bool, bool) {
    let Some(obj) = schema.as_object() else {
        return (false, false);
    };
    let forms: Vec<&str> = ["oneOf", "anyOf"]
        .into_iter()
        .filter(|k| obj.contains_key(*k))
        .collect();
    if forms.len() != 1
        || ["type", "enum", "const", "properties", "items", "allOf"]
            .iter()
            .any(|k| obj.contains_key(*k))
    {
        return (false, false);
    }
    let Some(branches) = obj.get(forms[0]).and_then(Value::as_array) else {
        return (false, false);
    };
    if branches.is_empty() {
        return (false, false);
    }
    let (mut text, mut is_null) = (false, false);
    for b in branches {
        let Some(bobj) = b.as_object() else {
            return (false, false);
        };
        if bobj
            .keys()
            .any(|k| !matches!(k.as_str(), "type" | "title" | "description"))
        {
            return (false, false);
        }
        let types: Vec<&str> = match bobj.get("type") {
            Some(Value::String(t)) => vec![t.as_str()],
            Some(Value::Array(a)) if !a.is_empty() => {
                let mut out = Vec::with_capacity(a.len());
                for v in a {
                    let Some(s) = v.as_str() else {
                        return (false, false);
                    };
                    out.push(s);
                }
                out
            }
            _ => return (false, false),
        };
        text |= types.contains(&"string");
        is_null |= types.contains(&"null");
    }
    if text {
        (true, is_null)
    } else {
        (false, false)
    }
}

/// Python `_text_kinds` (tool_calls.py:261-295): `(text, null)` for a
/// parameter schema - whether the grammar lets the model write it as raw
/// text, and whether null is one of its types.
#[must_use]
pub fn text_kinds(schema: &Value) -> (bool, bool) {
    let Some(obj) = schema.as_object() else {
        return (false, false);
    };
    if let Some(arr) = obj.get("enum").and_then(Value::as_array) {
        if !arr.is_empty() {
            return (arr.iter().all(Value::is_string), false);
        }
    }
    match obj.get("type") {
        Some(Value::String(t)) => return (t == "string", t == "null"),
        Some(Value::Array(a)) => {
            return (
                a.iter().any(|v| type_is(v, "string")),
                a.iter().any(|v| type_is(v, "null")),
            );
        }
        _ => {}
    }
    if obj.get("type").is_some_and(|v| !v.is_null())
        || ["enum", "const", "properties", "items"]
            .iter()
            .any(|k| obj.contains_key(*k))
    {
        return (false, false);
    }
    if is_string_choice_union(schema) {
        return (true, false);
    }
    let (bare_text, bare_null) = is_bare_type_union(schema);
    if bare_text {
        return (true, bare_null);
    }
    let unions: Vec<&Vec<Value>> = ["anyOf", "oneOf", "allOf"]
        .iter()
        .filter_map(|k| obj.get(*k).and_then(Value::as_array))
        .collect();
    let alts = match unions.first() {
        Some(a) if unions.len() == 1 => *a,
        _ => return (false, false),
    };
    if alts.is_empty() || (obj.contains_key("allOf") && alts.len() != 1) {
        return (false, false);
    }
    let mut text = false;
    let mut is_null = false;
    for b in alts {
        let bt = b.as_object().and_then(|o| o.get("type"));
        let types: Vec<&Value> = match bt {
            Some(Value::Array(a)) => a.iter().collect(),
            Some(v) => vec![v],
            None => vec![&Value::Null],
        };
        if types.is_empty()
            || types.iter().any(|x| !type_is(x, "string") && !type_is(x, "null"))
            || [
                "enum",
                "const",
                "anyOf",
                "oneOf",
                "allOf",
                "properties",
                "items",
                "$ref",
            ]
            .iter()
            .any(|k| b.as_object().is_some_and(|o| o.contains_key(*k)))
        {
            return (false, false);
        }
        text |= types.iter().any(|x| type_is(x, "string"));
        is_null |= types.iter().any(|x| type_is(x, "null"));
    }
    (text, is_null)
}

/// Python `_decode_param` (tool_calls.py:297-309): a parameter's raw text
/// as its declared value: kept as text when the schema allows a string
/// (`null` is `None` only where null is a type), else JSON-decoded when it
/// parses (text when it does not).
#[must_use]
pub fn decode_param(value: &str, schema: &Value) -> Value {
    let (text, is_null) = text_kinds(schema);
    if text {
        if is_null && py_strip(value) == "null" {
            return Value::Null;
        }
        return Value::String(value.to_string());
    }
    match serde_json::from_str::<Value>(value) {
        Ok(v) => {
            if string_object_union(schema) && !v.is_object() && !v.is_string() {
                return Value::String(value.to_string());
            }
            v
        }
        Err(_) => Value::String(value.to_string()),
    }
}

/// Python `_starts_json_object` (tool_calls.py:312-315): whether a value
/// begins a JSON object (`{` followed by `"` or `}`, whitespace aside).
fn starts_json_object(value: &str) -> bool {
    let s = value.trim_start_matches([' ', '\t', '\r', '\n']);
    s.starts_with('{')
        && s[1..]
            .trim_start_matches([' ', '\t', '\r', '\n'])
            .chars()
            .next()
            .is_some_and(|c| c == '"' || c == '}')
}

/// Python `_object_text_types` (tool_calls.py:345-370): resolve refs in a
/// string-or-object union and collect its leaf types; empty for an
/// ambiguous branch. Returns `(schema, types)` with refs inlined.
fn object_text_types(root: &Value, schema: &Value, depth: usize) -> (Value, Vec<String>) {
    let resolved = deref(root, schema);
    let schema = match resolved {
        Some(v) => v.clone(),
        None => Value::Null,
    };
    let Some(obj) = schema.as_object() else {
        return (schema, Vec::new());
    };
    if depth > 16 {
        return (schema, Vec::new());
    }
    let t = obj.get("type");
    if type_is(t.unwrap_or(&Value::Null), "object") {
        return (schema, vec!["object".to_string()]);
    }
    if type_is(t.unwrap_or(&Value::Null), "string")
        && !["enum", "const", "anyOf", "oneOf", "allOf", "properties", "items"]
            .iter()
            .any(|k| obj.contains_key(*k))
    {
        return (schema, vec!["string".to_string()]);
    }
    if let Some(Value::Array(types)) = t {
        if types.iter().any(|v| type_is(v, "string"))
            && types.iter().all(|v| type_is(v, "string") || type_is(v, "object"))
            && !["enum", "const", "anyOf", "oneOf", "allOf"]
                .iter()
                .any(|k| obj.contains_key(*k))
        {
            let collected: Vec<String> = types.iter().filter_map(Value::as_str).map(str::to_string).collect();
            return (schema, collected);
        }
    }
    if t.is_some_and(|v| !v.is_null())
        || ["enum", "const", "properties", "items"]
            .iter()
            .any(|k| obj.contains_key(*k))
    {
        return (schema, Vec::new());
    }
    for k in ["oneOf", "anyOf", "allOf"] {
        let Some(branches) = obj.get(k).and_then(Value::as_array) else {
            continue;
        };
        if branches.is_empty() || (k == "allOf" && branches.len() != 1) {
            continue;
        }
        let found: Vec<(Value, Vec<String>)> = branches.iter().map(|b| object_text_types(root, b, depth + 1)).collect();
        if found.iter().all(|(_, types)| !types.is_empty()) {
            let mut rebuilt = obj.clone();
            rebuilt.insert(
                k.to_string(),
                Value::Array(found.iter().map(|(b, _)| b.clone()).collect()),
            );
            let mut union: Vec<String> = Vec::new();
            for (_, types) in &found {
                for ty in types {
                    if !union.contains(ty) {
                        union.push(ty.clone());
                    }
                }
            }
            return (Value::Object(rebuilt), union);
        }
        return (schema, Vec::new());
    }
    (schema, Vec::new())
}

/// Python `_string_object_union` (tool_calls.py:373-375).
fn string_object_union(schema: &Value) -> bool {
    let (_, types) = object_text_types(&Value::Object(Map::new()), schema, 0);
    types.len() == 2 && types.iter().all(|t| t == "string" || t == "object") && !text_kinds(schema).0
}

/// Python `_resolve_mixed_parameter` (tool_calls.py:378-382): resolve nested
/// refs for mixed-parameter decoding, retaining the union's structure.
fn resolve_mixed_parameter(root: &Value, schema: &Value) -> Value {
    let (mixed, types) = object_text_types(root, schema, 0);
    if types.len() == 2 && types.iter().all(|t| t == "string" || t == "object") && !text_kinds(&mixed).0 {
        mixed
    } else {
        schema.clone()
    }
}

/// Python `_may_reopen` (tool_calls.py:318-322): text may contain a
/// repeated parameter tag; a JSON object may not. A missing (`None`)
/// schema reopens, like a text one.
#[must_use]
pub fn may_reopen(schema: Option<&Value>, value: &str) -> bool {
    let Some(schema) = schema.filter(|v| !v.is_null()) else {
        return true;
    };
    text_kinds(schema).0 || (string_object_union(schema) && !starts_json_object(value))
}

/// Python `_deref` (frontend.py:1080-1097): follows local `$ref` links
/// (`#/a/b`) to the schema they name; `None` if one does not resolve. A
/// resolved JSON null reads as Python's missing-key `None` (its `get` cannot
/// tell the two).
fn deref<'a>(root: &'a Value, schema: &'a Value) -> Option<&'a Value> {
    if schema.is_null() {
        return None;
    }
    let mut schema = schema;
    for _ in 0..32 {
        let ref_s = schema.as_object().and_then(|o| o.get("$ref")).and_then(Value::as_str);
        let Some(ref_s) = ref_s else {
            return Some(schema);
        };
        if !ref_s.starts_with("#/") {
            return None;
        }
        let mut cur = root;
        for part in ref_s[2..].split('/') {
            let part = part.replace("~1", "/").replace("~0", "~");
            cur = if let Some(o) = cur.as_object() {
                o.get(&part)?
            } else {
                let a = cur.as_array()?;
                if part.is_empty() || !part.chars().all(|c| c.is_ascii_digit()) {
                    return None;
                }
                a.get(part.parse::<usize>().ok()?)?
            };
            if cur.is_null() {
                return None;
            }
        }
        schema = cur;
    }
    Some(schema)
}

/// Python `_union_variants` (frontend.py:1099-1110): the object variants of
/// a `oneOf`/`anyOf` union, nested unions flattened.
fn union_variants<'a>(root: &'a Value, schema: &'a Value, out: &mut Vec<&'a Value>, depth: usize) {
    let Some(schema) = deref(root, schema) else {
        return;
    };
    if depth > 8 {
        return;
    }
    let Some(obj) = schema.as_object() else {
        return;
    };
    let mut unions: Vec<&Vec<Value>> = Vec::new();
    for k in ["oneOf", "anyOf"] {
        if let Some(a) = obj.get(k).and_then(Value::as_array) {
            unions.push(a);
        }
    }
    for alts in &unions {
        for alt in *alts {
            union_variants(root, alt, out, depth + 1);
        }
    }
    if unions.is_empty() && obj.get("properties").is_some_and(Value::is_object) {
        out.push(schema);
    }
}

/// A schema that is a dict whose `enum` is a list of all strings; its enum
/// list (Python's `all(isinstance(e, str) ...)` over an empty list is true).
fn string_enum(v: &Value) -> Option<&Vec<Value>> {
    let arr = v.as_object()?.get("enum").and_then(Value::as_array)?;
    if arr.iter().all(Value::is_string) {
        Some(arr)
    } else {
        None
    }
}

/// Python `_tool_properties` (tool_calls.py:398-430): a tool's parameter
/// schemas by name; a union-sent parameter (`{"properties": {}, "oneOf":
/// [...]}`) takes the properties of every variant, string enums united.
/// Each property is resolved through `_resolve_mixed_parameter`, and a
/// `properties` value present but not an object returns `{}` at once.
#[must_use]
pub fn tool_properties(tool: &Value) -> Map<String, Value> {
    let no_params = Value::Object(Map::new());
    let params: &Value = match tool.get("parameters") {
        Some(p) if tool.is_object() && truthy(p) => p,
        _ => &no_params,
    };
    let Some(params_obj) = params.as_object() else {
        return Map::new();
    };
    let props = params_obj.get("properties");
    if let Some(Value::Object(m)) = props {
        if !m.is_empty() {
            return m
                .iter()
                .map(|(k, v)| (k.clone(), resolve_mixed_parameter(params, v)))
                .collect();
        }
    } else if props.is_some_and(|v| !v.is_null()) {
        return Map::new();
    }
    let mut variants: Vec<&Value> = Vec::new();
    for k in ["oneOf", "anyOf"] {
        if let Some(arr) = params.get(k).and_then(Value::as_array) {
            for alt in arr {
                union_variants(params, alt, &mut variants, 0);
            }
        }
    }
    let mut merged = Map::new();
    for v in &variants {
        let Some(vprops) = v
            .as_object()
            .and_then(|o| o.get("properties"))
            .and_then(Value::as_object)
        else {
            continue;
        };
        for (name, prop) in vprops {
            let value = match deref(params, prop) {
                Some(d) => d.clone(),
                None => Value::Object(Map::new()),
            };
            match merged.get(name) {
                None => {
                    merged.insert(name.clone(), value);
                }
                Some(cur) => {
                    if *cur == value {
                        continue;
                    }
                    if let (Some(a), Some(b)) = (string_enum(cur), string_enum(&value)) {
                        let mut en: Vec<Value> = a.clone();
                        for e in b {
                            if !a.contains(e) {
                                en.push(e.clone());
                            }
                        }
                        let mut m = match cur.clone() {
                            Value::Object(m) => m,
                            Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) | Value::Array(_) => {
                                Map::new()
                            }
                        };
                        m.insert("enum".to_string(), Value::Array(en));
                        merged.insert(name.clone(), Value::Object(m));
                    } else if cur.as_object().is_some_and(|m| m.len() == 1 && m.contains_key("anyOf")) {
                        let mut arr = match cur.get("anyOf").and_then(Value::as_array) {
                            Some(a) => a.clone(),
                            None => Vec::new(),
                        };
                        if !arr.contains(&value) {
                            arr.push(value.clone());
                        }
                        let mut m = Map::new();
                        m.insert("anyOf".to_string(), Value::Array(arr));
                        merged.insert(name.clone(), Value::Object(m));
                    } else {
                        let mut m = Map::new();
                        m.insert("anyOf".to_string(), Value::Array(vec![cur.clone(), value.clone()]));
                        merged.insert(name.clone(), Value::Object(m));
                    }
                }
            }
        }
    }
    merged
        .into_iter()
        .map(|(k, v)| (k, resolve_mixed_parameter(params, &v)))
        .collect()
}

/// Python `parse_tool_call` (frontend.py:1136-1175): `FUNC_START NAME ...
/// FUNC_END` to a `ToolCall`; `new_id` supplies the `call_...` id. Values
/// are JSON-decoded when the schema says non-string (without a schema:
/// when they parse as JSON objects, arrays, numbers or booleans).
///
/// # Errors
///
/// Python `ValueError`: a body that is not a `<function=NAME>` call, or a
/// `<parameter=` opener with no closing `>` (Python's `str.index` raise,
/// verbatim message).
pub fn parse_tool_call(
    body: &str,
    schema: Option<&Value>,
    new_id: &mut dyn FnMut() -> String,
) -> Result<ToolCall, ValueError> {
    let body = py_strip(body);
    if !body.starts_with(FUNC_START) {
        return Err(malformed(body));
    }
    let Some(name_end) = body.find('>') else {
        return Err(malformed(body));
    };
    let name = &body[FUNC_START.len()..name_end];
    let mut rest = &body[name_end + 1..];
    let props = tool_properties(match schema {
        Some(s) => s,
        None => &Value::Null,
    });
    let mut args = Map::new();
    while let Some(rel) = rest.find(PARAM_START) {
        rest = &rest[rel + PARAM_START.len()..];
        let Some(pg) = rest.find('>') else {
            return Err(ValueError::new("substring not found".to_string()));
        };
        let pname = &rest[..pg];
        rest = &rest[pg + 1..];
        let prop = props.get(pname).filter(|v| !v.is_null());
        let keep_reopen = may_reopen(prop, rest);
        // the body stops before its CALL_END: put it back, so a quoted whole
        // close inside a value is told from the real one the same way as in
        // the output; non-string schema types cannot contain a reopened tag,
        // so a repeated <parameter=X> ends the first one instead of merging
        // them into a string (#523)
        let with_close = format!("{rest}\n{CALL_END}");
        let mut end = param_end(
            &with_close,
            true,
            if keep_reopen { Some(py_strip(pname)) } else { None },
        );
        if end >= ilen(rest) {
            end = -1;
        }
        let (mut value, next_rest): (&str, &str) = if end >= 0 {
            match usize::try_from(end) {
                Ok(e) => (&rest[..e], slice_from(rest, end + ilen(PARAM_END))),
                Err(_) => (rest, ""),
            }
        } else {
            (rest, "")
        };
        if let Some(v) = value.strip_prefix('\n') {
            value = v;
        }
        if let Some(v) = value.strip_suffix('\n') {
            value = v;
        }
        args.insert(pname.to_string(), decode_param(value, prop.unwrap_or(&Value::Null)));
        rest = next_rest;
    }
    Ok(ToolCall {
        name: name.to_string(),
        arguments: Value::Object(args),
        id: new_id(),
    })
}

/// Python's `raise ValueError("malformed tool call: " + body[:80])`.
fn malformed(body: &str) -> ValueError {
    ValueError::new(format!(
        "malformed tool call: {}",
        body.chars().take(80).collect::<String>()
    ))
}

/// Python `_hold_prefixes` (frontend.py:1177-1186): proper non-empty
/// prefixes of `tags`, grouped by their last character and ordered longest
/// first.
fn hold_prefixes(tags: &[&str]) -> HashMap<char, Vec<String>> {
    let mut buckets: HashMap<char, Vec<String>> = HashMap::new();
    for tag in tags {
        let chars: Vec<char> = tag.chars().collect();
        for n in 1..chars.len() {
            let p: String = chars[..n].iter().collect();
            let list = buckets.entry(chars[n - 1]).or_default();
            if !list.contains(&p) {
                list.push(p);
            }
        }
    }
    for list in buckets.values_mut() {
        list.sort_by_key(|p| std::cmp::Reverse(p.chars().count()));
    }
    buckets
}

/// Python `hold_back` (frontend.py:1188-1200): the length (here: in bytes,
/// on a `char` boundary) of the longest suffix of `text` that is a proper
/// prefix of one of `tags`: what a streaming parser holds back until it
/// knows whether a tag follows.
#[must_use]
pub fn hold_back(text: &str, tags: &[&str]) -> usize {
    if text.is_empty() || tags.is_empty() {
        return 0;
    }
    let Some(last) = text.chars().next_back() else {
        return 0;
    };
    let prefixes = hold_prefixes(tags);
    let Some(bucket) = prefixes.get(&last) else {
        return 0;
    };
    for p in bucket {
        if text.ends_with(p.as_str()) {
            return p.len();
        }
    }
    0
}

/// Compiles one of the static patterns; the Python raises at import when a
/// pattern does not compile, so panicking mirrors it.
fn compile(pattern: &str) -> Regex {
    match Regex::new(pattern) {
        Ok(re) => re,
        Err(err) => panic!("the static pattern {pattern} does not compile: {err}"),
    }
}

// ---------------------------------------------------------------- JsonPrefix

/// A state of `JsonPrefix` (frontend.py:1202-1327): the values of Python's
/// `state` field (1213). Python's comment forgets to list `"word"`, but
/// `feed` enters it (1299).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JsonState {
    /// `"value"`
    Value,
    /// `"first_key"`
    FirstKey,
    /// `"first_value"`
    FirstValue,
    /// `"key"`
    Key,
    /// `"colon"`
    Colon,
    /// `"after"`
    After,
    /// `"string"`
    String,
    /// `"escape"`
    Escape,
    /// `"unicode"`
    Unicode,
    /// `"word"`: a number or literal read so far
    Word,
    /// `"end"`: a whole value was read at the top level
    End,
    /// `"bad"`: what follows cannot be JSON
    Bad,
}

/// A JSON value read as it streams: Python `JsonPrefix`
/// (frontend.py:1202-1327). `safe` is the length of the longest prefix read
/// so far that text appended after it closes into valid JSON without
/// inventing a key or a value, and `closer` is that text. Python indexes
/// `pos` and `safe` by code point; here they are UTF-8 byte offsets.
/// `serve/models/inkling2.py:173-177,261` reads `safe` and `closer`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonPrefix {
    /// The open containers, `{` or `[` (Python 1212).
    pub stack: Vec<char>,
    /// The machine state (Python 1213).
    pub state: JsonState,
    /// The string read is a key (Python 1214).
    pub key: bool,
    /// A number or literal read so far (Python 1215).
    pub word: String,
    /// Digits of a `\u` escape read (Python 1216).
    pub hex: usize,
    /// Characters (here: bytes) read (Python 1217).
    pub pos: usize,
    /// The byte offset of the safe cut (Python 1218: a character index).
    pub safe: usize,
    /// The text that closes a value cut at `safe` (Python 1219).
    pub closer: String,
}

impl Default for JsonPrefix {
    fn default() -> Self {
        Self {
            stack: Vec::new(),
            state: JsonState::Value,
            key: false,
            word: String::new(),
            hex: 0,
            pos: 0,
            safe: 0,
            closer: String::new(),
        }
    }
}

impl JsonPrefix {
    /// Python `JsonPrefix()` (frontend.py:1211-1219).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// A cut point behind the text read so far: `safe` lands at `at`, and
    /// `closer` closes the open containers (and reopens the string when
    /// `open_string`): Python `_mark` (frontend.py:1221-1224).
    fn mark(&mut self, at: usize, open_string: bool) {
        self.safe = at;
        let mut closer = String::new();
        if open_string {
            closer.push('"');
        }
        closer.extend(self.stack.iter().rev().map(|c| if *c == '{' { '}' } else { ']' }));
        self.closer = closer;
    }

    /// A whole value ended at `at`: `JsonPrefix._after_value`
    /// (frontend.py:1226-1228).
    fn after_value(&mut self, at: usize) {
        self.state = if self.stack.is_empty() {
            JsonState::End
        } else {
            JsonState::After
        };
        self.mark(at, false);
    }

    /// Read the next piece of text: Python `JsonPrefix.feed`
    /// (frontend.py:1230-1327). `pos`, `safe` and the `_mark` offsets are
    /// byte offsets where Python indexes by code point. The per-state body
    /// lives in the `read_*` methods below; each takes the character at `i`
    /// and returns the new `i`.
    pub fn feed(&mut self, text: &str) {
        let base = self.pos;
        let n = text.len();
        self.pos += n;
        let mut i = 0usize;
        while i < n && !matches!(self.state, JsonState::End | JsonState::Bad) {
            let Some(c) = text[i..].chars().next() else {
                break; // unreachable: i < n
            };
            let cw = c.len_utf8();
            i = match self.state {
                JsonState::String => self.read_string(text, base, i, n, c, cw),
                JsonState::Escape => self.read_escape(base, i, c, cw),
                JsonState::Unicode => self.read_unicode(base, i, c, cw),
                JsonState::Word => self.read_word(text, base, i, n),
                JsonState::Value
                | JsonState::FirstValue
                | JsonState::FirstKey
                | JsonState::Key
                | JsonState::Colon
                | JsonState::After => {
                    if matches!(c, ' ' | '\t' | '\r' | '\n') {
                        i + cw
                    } else {
                        self.read_structure(base, i, c, cw)
                    }
                }
                // excluded by the loop guard
                JsonState::End | JsonState::Bad => break,
            };
        }
    }

    /// Python `JsonPrefix.feed`'s `"string"` branch (frontend.py:1235-1246):
    /// Python `_PLAIN` (`[^"\\]*`, 1208) is the plain text that cannot end
    /// the string, and inside a value string every plain piece is a cut
    /// point that reopens it.
    fn read_string(&mut self, text: &str, base: usize, i: usize, n: usize, c: char, cw: usize) -> usize {
        let j = text[i..].find(['"', '\\']).map_or(n, |k| i + k);
        if j > i {
            if !self.key {
                self.mark(base + j, true);
            }
            return j;
        }
        if c == '"' {
            let at = base + i + cw;
            if self.key {
                self.state = JsonState::Colon;
            } else {
                self.after_value(at);
            }
        } else {
            self.state = JsonState::Escape;
        }
        i + cw
    }

    /// The `"escape"` branch (frontend.py:1247-1258).
    fn read_escape(&mut self, base: usize, i: usize, c: char, cw: usize) -> usize {
        let at = base + i + cw;
        if c == 'u' {
            self.state = JsonState::Unicode;
            self.hex = 0;
            return i + cw;
        }
        if matches!(c, '"' | '\\' | '/' | 'b' | 'f' | 'n' | 'r' | 't') {
            // a valid single-letter escape: the string goes on
            self.state = JsonState::String;
            if !self.key {
                self.mark(at, true);
            }
        } else {
            self.state = JsonState::Bad;
        }
        i + cw
    }

    /// The `"unicode"` branch (frontend.py:1259-1270).
    fn read_unicode(&mut self, base: usize, i: usize, c: char, cw: usize) -> usize {
        if c.is_ascii_hexdigit() {
            let at = i + cw;
            self.hex += 1;
            if self.hex == 4 {
                self.state = JsonState::String;
                if !self.key {
                    self.mark(base + at, true);
                }
            }
            return at;
        }
        self.state = JsonState::Bad;
        i
    }

    /// The `"word"` branch (frontend.py:1271-1285): Python `_WORD`
    /// (`[0-9A-Za-z.+-]*`, 1209) matches a number or literal, and only an
    /// ended one is a value.
    fn read_word(&mut self, text: &str, base: usize, i: usize, n: usize) -> usize {
        let j = text[i..]
            .find(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '.' | '+' | '-')))
            .map_or(n, |k| i + k);
        self.word.push_str(&text[i..j]);
        if j < n {
            // the word ended: a whole number or literal is a value
            if json_word_ok(&self.word) {
                self.after_value(base + j);
            } else {
                self.state = JsonState::Bad;
            }
        }
        j
    }

    /// The `"value"`/`"first_value"`, `"first_key"`/`"key"`, `"colon"` and
    /// after-a-value branches (frontend.py:1288-1327).
    fn read_structure(&mut self, base: usize, i: usize, c: char, cw: usize) -> usize {
        if matches!(self.state, JsonState::Value | JsonState::FirstValue) {
            if self.state == JsonState::FirstValue && c == ']' {
                self.stack.pop();
                self.after_value(base + i + cw);
            } else if matches!(c, '{' | '[') {
                self.stack.push(c);
                self.state = if c == '{' {
                    JsonState::FirstKey
                } else {
                    JsonState::FirstValue
                };
                self.mark(base + i + cw, false);
            } else if c == '"' {
                self.state = JsonState::String;
                self.key = false;
                self.mark(base + i + cw, true);
            } else if c == '-' || c.is_ascii_digit() || matches!(c, 't' | 'f' | 'n') {
                self.state = JsonState::Word;
                self.word.clear();
                return i; // Python keeps the character for the word scan
            } else {
                self.state = JsonState::Bad;
            }
            return i + cw;
        }
        if matches!(self.state, JsonState::FirstKey | JsonState::Key) {
            if self.state == JsonState::FirstKey && c == '}' {
                self.stack.pop();
                self.after_value(base + i + cw);
            } else if c == '"' {
                self.state = JsonState::String;
                self.key = true;
            } else {
                self.state = JsonState::Bad;
            }
            return i + cw;
        }
        if self.state == JsonState::Colon {
            self.state = if c == ':' { JsonState::Value } else { JsonState::Bad };
            return i + cw;
        }
        // after a value (frontend.py:1318-1327). Python takes `self.stack[-1]`
        // bare: the machine never reaches this state with an empty stack,
        // because `_after_value` (1226-1228) sets it only while the stack is
        // not empty - ending the feed mirrors Python raising there.
        let Some(top) = self.stack.last().copied() else {
            return usize::MAX;
        };
        if c == ',' {
            self.state = if top == '{' { JsonState::Key } else { JsonState::Value };
        } else if c == if top == '{' { '}' } else { ']' } {
            self.stack.pop();
            self.after_value(base + i + cw);
        } else {
            self.state = JsonState::Bad;
        }
        i + cw
    }
}

/// Python `json.loads(self.word)` (frontend.py:1279-1283) over the alphabet
/// `_WORD` matches: JSON numbers per the grammar - with no range check,
/// since Python turns `1e999` into `inf` - and Python's constants
/// `true`, `false`, `null`, `NaN`, `Infinity`, `-Infinity` (its `json.loads`
/// rejects lowercase `nan` and `+Infinity`, while `serde_json` rejects the
/// three constants and overflowing exponents).
fn json_word_ok(word: &str) -> bool {
    if matches!(word, "true" | "false" | "null" | "NaN" | "Infinity" | "-Infinity") {
        return true;
    }
    let b = word.as_bytes();
    let mut k = 0usize;
    if b.first() == Some(&b'-') {
        k = 1;
    }
    match b.get(k) {
        Some(b'0') => k += 1,
        Some(b'1'..=b'9') => {
            k += 1;
            while b.get(k).is_some_and(u8::is_ascii_digit) {
                k += 1;
            }
        }
        _ => return false,
    }
    if b.get(k) == Some(&b'.') {
        k += 1;
        let digits = k;
        while b.get(k).is_some_and(u8::is_ascii_digit) {
            k += 1;
        }
        if k == digits {
            return false;
        }
    }
    if matches!(b.get(k), Some(b'e' | b'E')) {
        k += 1;
        if matches!(b.get(k), Some(b'+' | b'-')) {
            k += 1;
        }
        let digits = k;
        while b.get(k).is_some_and(u8::is_ascii_digit) {
            k += 1;
        }
        if k == digits {
            return false;
        }
    }
    k == b.len()
}

// --------------------------------------------------------------- CodeTracker

/// The indented-code-block pair of `CodeTracker`: Python's `_prev_blank` and
/// `_indented` (frontend.py:1335). Python keeps them as two flat attributes;
/// here they travel as one pair (the answer's indented block state).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IndentState {
    /// `_prev_blank`: the last finished line was blank (Python 1335).
    pub prev_blank: bool,
    /// `_indented`: the last finished line was part of an indented block
    /// (Python 1335).
    pub indented: bool,
}

/// What the answer text that has gone out leaves open: Python `CodeTracker`
/// (frontend.py:1328-1442), the base `class OutputParser(CodeTracker)`
/// (1466) inherits. A tag opening inside code is a quoted example, text.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CodeTracker {
    /// The open code fence: its characters, e.g. `"```"` (Python 1334).
    pub fence: String,
    /// The current, unfinished line (Python 1334).
    pub line: String,
    /// Backtick runs the current paragraph holds (Python 1334).
    pub par_runs: usize,
    /// The run that opened the last span ended its line (Python 1334).
    pub par_open: bool,
    /// The indented-block pair, `_prev_blank` and `_indented` (Python 1335).
    pub indent: IndentState,
    /// The fence is the thinking's, still open where the answer began
    /// (Python 1336).
    pub fence_inherited: bool,
    /// The answer wrote a line of the inherited block since the thinking
    /// ended (Python 1337).
    pub block_cont: bool,
    /// Unescaped double quotes on the lines the text has finished
    /// (Python 1338).
    pub dquotes: usize,
}

/// Python `CodeTracker._snap()` (frontend.py:1349-1351): the tuple `_track`
/// reads back through `_restore`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CodeTrackerSnap {
    /// `fence`
    pub fence: String,
    /// `line`
    pub line: String,
    /// `par_runs`
    pub par_runs: usize,
    /// `par_open`
    pub par_open: bool,
    /// `_prev_blank` and `_indented`
    pub indent: IndentState,
    /// `fence_inherited`
    pub fence_inherited: bool,
    /// `block_cont`
    pub block_cont: bool,
    /// `dquotes`
    pub dquotes: usize,
}

impl CodeTracker {
    /// Python `CodeTracker()` - the class attributes of frontend.py:1334-1338.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Forget the current line and the open spans; `keep_fence` keeps the
    /// fence the text is inside, and it becomes the thinking's: Python
    /// `_reset_track` (frontend.py:1339-1347).
    pub fn reset_track(&mut self, keep_fence: bool) {
        if !keep_fence {
            self.fence.clear();
        }
        self.fence_inherited = !self.fence.is_empty();
        self.line.clear();
        self.par_runs = 0;
        self.par_open = false;
        self.indent = IndentState::default();
        self.block_cont = false;
        self.dquotes = 0;
    }

    /// Python `_snap` (frontend.py:1349-1351).
    #[must_use]
    pub fn snap(&self) -> CodeTrackerSnap {
        CodeTrackerSnap {
            fence: self.fence.clone(),
            line: self.line.clone(),
            par_runs: self.par_runs,
            par_open: self.par_open,
            indent: self.indent,
            fence_inherited: self.fence_inherited,
            block_cont: self.block_cont,
            dquotes: self.dquotes,
        }
    }

    /// Python `_restore` (frontend.py:1353-1356).
    pub fn restore(&mut self, snap: CodeTrackerSnap) {
        self.fence = snap.fence;
        self.line = snap.line;
        self.par_runs = snap.par_runs;
        self.par_open = snap.par_open;
        self.indent = snap.indent;
        self.fence_inherited = snap.fence_inherited;
        self.block_cont = snap.block_cont;
        self.dquotes = snap.dquotes;
    }

    /// Follow the answer text that has gone out: the open code fence (`` ``` ``
    /// or `~~~`), the current line, the backtick runs of the paragraph, and
    /// the unescaped double quotes of the finished lines: Python `_track`
    /// (frontend.py:1357-1415). Python returns the text for the caller's
    /// convenience; here the caller keeps the text it passed.
    pub fn track<'a>(&mut self, text: &'a str) -> &'a str {
        let parts: Vec<&str> = text.split('\n').collect();
        let last = parts.len() - 1; // `split` always yields at least one part
        for (k, part) in parts.iter().enumerate() {
            if k == last {
                self.line.push_str(part);
                continue;
            }
            let mut line = std::mem::take(&mut self.line);
            line.push_str(part);
            self.dquotes += dquote().find_iter(&line).flatten().count();
            let s = py_lstrip(&line);
            let was_fenced = !self.fence.is_empty();
            if let Some(fc) = self.fence.chars().next() {
                // CommonMark: a fence closes only against a line of at least
                // as many of the same character as opened it, with no
                // trailing non-whitespace text (frontend.py:1366-1369). The
                // fence is always runs of one ASCII character, so its byte
                // and char lengths agree.
                let run = s.chars().take_while(|&c| c == fc).count();
                let closes = run >= self.fence.len() && py_strip(&s[run..]).is_empty();
                if closes && (!self.fence_inherited || self.block_cont) {
                    // the thinking's block, picked up by the answer and
                    // closed where it wrote it (frontend.py:1370-1374)
                    self.fence.clear();
                    self.fence_inherited = false;
                } else if let Some(mc) = fence_marker(s) {
                    // the answer opens a block of its own (frontend.py:1375-1379)
                    let opener = s.chars().take_while(|&c| c == mc).count();
                    if !s[opener..].contains(marker_run(mc)) {
                        s[..opener].clone_into(&mut self.fence);
                        self.fence_inherited = false;
                    }
                }
            } else if let Some(mc) = fence_marker(s) {
                let run = s.chars().take_while(|&c| c == mc).count();
                if !s[run..].contains(marker_run(mc)) {
                    s[..run].clone_into(&mut self.fence);
                    self.fence_inherited = false;
                }
            } else if s.is_empty() {
                self.par_runs = 0;
                self.par_open = false; // a paragraph ends here
            } else {
                // A span stays open only while the run that opened it ENDED
                // its line (frontend.py:1391-1396).
                let runs = Self::backtick_runs(&line);
                self.par_runs += runs;
                if runs > 0 {
                    // a line without backticks does not move the last run
                    self.par_open = line.ends_with('`');
                }
            }
            if self.fence_inherited && !s.is_empty() {
                // a line of the block the answer picked up, or of its own
                // prose (frontend.py:1397-1399)
                self.block_cont = line.chars().next().is_some_and(py_is_space);
            }
            // An indented code block starts after a blank line and runs
            // until a line that is not indented (frontend.py:1401-1410).
            if was_fenced || !self.fence.is_empty() {
                self.indent.prev_blank = false;
                self.indent.indented = false;
            } else if s.is_empty() {
                self.indent.prev_blank = true;
            } else if line.starts_with("    ") || line.starts_with('\t') {
                self.indent.indented = self.indent.prev_blank || self.indent.indented;
                self.indent.prev_blank = false;
            } else {
                self.indent.prev_blank = false;
                self.indent.indented = false;
            }
        }
        text
    }

    /// How many runs of backticks the line holds: Python `_backtick_runs`
    /// (frontend.py:1417-1427).
    #[must_use]
    pub fn backtick_runs(line: &str) -> usize {
        let mut runs = 0usize;
        let mut in_run = false;
        for ch in line.chars() {
            if ch == '`' {
                if !in_run {
                    runs += 1;
                    in_run = true;
                }
            } else {
                in_run = false;
            }
        }
        runs
    }

    /// The current line is part of an indented code block: Python
    /// `_in_indented_block` (frontend.py:1429-1431).
    #[must_use]
    pub fn in_indented_block(&self) -> bool {
        (self.indent.prev_blank || self.indent.indented)
            && (self.line.starts_with("    ") || self.line.starts_with('\t'))
    }

    /// The text so far leaves the next character inside a code fence, an
    /// indented code block, or inline code; a fence the thinking left open
    /// does not count: Python `_in_code` (frontend.py:1433-1442).
    #[must_use]
    pub fn in_code(&self, fences: bool) -> bool {
        if (fences && !self.fence.is_empty() && !self.fence_inherited) || self.in_indented_block() {
            return true;
        }
        let line_runs = Self::backtick_runs(&self.line);
        if self.par_runs % 2 == 1 && self.par_open {
            return line_runs.is_multiple_of(2);
        }
        line_runs % 2 == 1
    }
}

/// The Python `s[:3] in ("```", "~~~")` test of frontend.py:1375, 1380: a
/// line that opens (or closes) a code fence, through its marker character.
fn fence_marker(s: &str) -> Option<char> {
    if s.starts_with("```") {
        Some('`')
    } else if s.starts_with("~~~") {
        Some('~')
    } else {
        None
    }
}

/// `s[0] * 3` of frontend.py:1377, 1382 for a marker character.
fn marker_run(mc: char) -> &'static str {
    if mc == '`' {
        "```"
    } else {
        "~~~"
    }
}

/// The answer so far ends just inside a quote the model opened: Python
/// `ends_in_a_quote` (frontend.py:1444-1465). Python reads it from the
/// parser with `getattr(parser, "line", "")` and
/// `getattr(parser, "dquotes", 0)` - both are `CodeTracker` fields - so the
/// port takes exactly those two values (the case of a parser with no `line`
/// at all, which never ends in a quote, cannot arise for `OutputParser`).
#[must_use]
pub fn ends_in_a_quote(line: &str, dquotes: usize) -> bool {
    let Some(quote) = line.chars().next_back() else {
        return false;
    };
    if !matches!(quote, '"' | '\'' | '`') {
        return false;
    }
    if line.chars().rev().take_while(|&c| c == quote).count() != 1 {
        return false; // ``` or "" is no opening quote
    }
    let rest = &line[..line.len() - quote.len_utf8()];
    let before = rest.chars().next_back();
    if quote != '`' && matches!(before, Some('.' | '!' | '?')) {
        return false; // it closes the sentence's quote
    }
    if quote == '"'
        && !matches!(before, Some(c) if QUOTE_OPENERS.contains(&c) || c == '=' || c == ',')
        && (dquotes + dquote().find_iter(line).flatten().count()).is_multiple_of(2)
    {
        return false; // it closes a quote an earlier line opened
    }
    line.chars().filter(|&c| c == quote).count() % 2 == 1
}

// ---------------------------------------------------------------- OutputParser

/// The class attributes of Python's `OutputParser` (frontend.py:1484-1492),
/// spelled out so a Python subclass can override them. `Qwen4Parser` (the
/// next run) sets `trim_newlines = False`, `by_id = True` and the three tags
/// as marks; `Default` is the base class's spelling.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParserConfig {
    /// `trim_newlines` (1484): the newlines after `</think>` and before a
    /// call are not the answer's text.
    pub trim_newlines: bool,
    /// `by_id` (1487-1492): the tags are the Detokenizer's marks of control
    /// tokens, so no tag is ever a mention.
    pub by_id: bool,
    /// `think_close` (1485): the tag as the fed text spells it.
    pub think_close: String,
    /// `call_open` (1485).
    pub call_open: String,
    /// `call_close` (1485).
    pub call_close: String,
}

impl Default for ParserConfig {
    fn default() -> Self {
        Self {
            trim_newlines: true,
            by_id: false,
            think_close: THINK_END.to_string(),
            call_open: CALL_START.to_string(),
            call_close: CALL_END.to_string(),
        }
    }
}

/// Python's `self.state` string (frontend.py:1469): `"reasoning"`,
/// `"content"`, `"call"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParserState {
    /// `"reasoning"`
    Reasoning,
    /// `"content"`
    Content,
    /// `"call"`
    Call,
}

/// Python's `self.ss` string inside the scan (frontend.py:1506):
/// `"name" -> "between" -> "str" | "raw" -> ... -> "done"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScanState {
    /// `"name"`
    Name,
    /// `"between"`
    Between,
    /// `"str"`
    Str,
    /// `"raw"`
    Raw,
    /// `"done"`
    Done,
}

/// What one iteration of `feed`'s loop does next: the Python's `continue`
/// inside its `while True` (`Again`), or its `return out` (`Stop`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FeedStep {
    Stop,
    Again,
}

/// Python's `_call_*` attributes (frontend.py:1494-1499) and `sfirst` (1508),
/// which belongs to the streamed call: the incremental tracking of the open
/// call's tags while text is fed in the `Call` state. Python's reset makes
/// `sfirst` `True`, so the struct has no `Default`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct CallTrack {
    /// `_call_has_end`
    has_end: bool,
    /// `_call_check`
    check: bool,
    /// `sfirst` (1508): the streamed JSON still has no first key
    first: bool,
    /// `_call_tail`
    tail: String,
    /// `_call_open_tail`
    open_tail: String,
}

/// The scan switches and offsets of `OutputParser`: `stream_tools`
/// (frontend.py:1479), `_scan_tail` (1500) kept as the `view` flag (its
/// Python value is always exactly `buf[sp..]`), and the call-body offsets
/// `sp` (1505) and `svstart` (1513). Python holds them flat; grouping them
/// keeps the struct under clippy's bool budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ScanPos {
    /// `stream_tools` (1479): also report a call while it is written
    /// (`tool_start`, `tool_args` pieces) before `tool_call`
    stream_tools: bool,
    /// `_scan_tail` (1500) as a flag: whether the scan reads `buf[sp..]`
    /// directly
    view: bool,
    /// `sp` (1505): consumed part of `buf` (the call body)
    sp: usize,
    /// `svstart` (1513): where the open string value starts in `buf`
    vstart: usize,
}

/// Python's `_param_*` attributes (frontend.py:1501-1503) and `sval_started`
/// (1509), which belongs to the open parameter: the incremental tracking of
/// `PARAM_END` in the parameter being streamed.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct ParamScan {
    /// `_param_has_end`
    has_end: bool,
    /// `_param_wait_tags`
    wait_tags: bool,
    /// `sval_started`: the open string value has passed its leading newline
    val_started: bool,
    /// `_param_tail`
    tail: String,
}

/// Incremental parser of model text: feed deltas, get events; a split tag is
/// held until complete: Python `OutputParser(CodeTracker)`
/// (frontend.py:1466-1982). Python's `buf` property (1522-1544) is the pair
/// [`OutputParser::buf`] / [`OutputParser::set_buf`], the `state` and `ss`
/// strings are the [`ParserState`] and [`ScanState`] enums, and the class
/// attributes are [`ParserConfig`]. Python keeps `thinking` only as the
/// `__init__` argument that picks the initial state (frontend.py:1469), and
/// so does this port.
///
/// Python indexes strings by code point; every offset here (`sp`, `svstart`)
/// is a UTF-8 **byte** offset on a `char` boundary.
///
/// Two Python fields are elided into derived state, byte-for-byte equivalent:
/// `_scan_tail` (1500) always holds exactly `buf[sp..]`, so only the `view`
/// flag of `ScanPos` is kept and the scan reads that window in place; and the
/// scan's per-feed `PARAM_END not in rest` re-check is answered from
/// `param.has_end`, which stays equivalent to `PARAM_END in buf[sp..]`
/// whenever the `Str` state streams through the view.
#[derive(Debug, Clone)]
pub struct OutputParser {
    /// The overridable class attributes (see [`ParserConfig`]).
    config: ParserConfig,
    /// `state` (1469)
    state: ParserState,
    /// The `buf` property's text (1522); fed deltas wait in `call_parts`
    /// while the state is `Call` until the buffer is read or written.
    buf: String,
    /// `lead` (1470): leading newlines are dropped, not text
    lead: bool,
    /// `think_open` (1475): a call ended the thinking before its `</think>`
    think_open: bool,
    /// `rtail` (1476): the last reasoning characters sent (the mention
    /// check's context)
    rtail: String,
    /// `schemas` (1477): the tools by name
    schemas: HashMap<String, Value>,
    /// The `CodeTracker` base (1328-1442): fences, the current line, quotes.
    code: CodeTracker,
    /// `_call_parts` (1494): the deltas buffered in the `Call` state
    call_parts: Vec<String>,
    /// `stream_tools` (1479), `_scan_tail` (1500) as the `view` flag, and
    /// the call-body offsets `sp` (1505) and `svstart` (1513)
    scan: ScanPos,
    /// `ss` (1506): the streaming view's state
    ss: ScanState,
    /// `scall` (1507): the `ToolCall` being streamed
    scall: Option<ToolCall>,
    /// `sdeclared` (1510): the open call's declared parameters
    sdeclared: Map<String, Value>,
    /// `spname` (1511): the open parameter's name
    spname: String,
    /// `_call_has_end`, `_call_check`, `_call_tail`, `_call_open_tail`
    call: CallTrack,
    /// `_param_has_end`, `_param_wait_tags`, `sval_started`, `_param_tail`
    param: ParamScan,
    /// The Python's uuid id source (`"call_" + uuid4().hex[:24]`, 845): a
    /// counter in hex; the id stays out of equality.
    next_id: u64,
}

impl OutputParser {
    /// Python `__init__` (frontend.py:1469-1482) with the base class's
    /// attributes: `thinking` decides the initial state, `tools` is the JSON
    /// array of tool objects (schemas by name) and `stream_tools` also
    /// reports `tool_start` and `tool_args` while a call is written.
    #[must_use]
    pub fn new(thinking: bool, tools: Option<&Value>, stream_tools: bool) -> Self {
        Self::with_config(ParserConfig::default(), thinking, tools, stream_tools)
    }

    /// `__init__` with the attributes a Python subclass overrides. A `tools`
    /// value that is not a JSON array behaves as no tools (Python crashes
    /// there).
    #[must_use]
    pub fn with_config(config: ParserConfig, thinking: bool, tools: Option<&Value>, stream_tools: bool) -> Self {
        let mut schemas = HashMap::new();
        if let Some(list) = tools.and_then(Value::as_array) {
            for tool in list {
                if let Some(name) = tool.get("name").and_then(Value::as_str) {
                    schemas.insert(name.to_string(), tool.clone());
                }
            }
        }
        let mut me = Self {
            config,
            state: if thinking {
                ParserState::Reasoning
            } else {
                ParserState::Content
            },
            buf: String::new(),
            lead: false,
            think_open: false,
            rtail: String::new(),
            schemas,
            code: CodeTracker::new(),
            call_parts: Vec::new(),
            scan: ScanPos {
                stream_tools,
                view: false,
                sp: 0,
                vstart: 0,
            },
            ss: ScanState::Name,
            scall: None,
            sdeclared: Map::new(),
            spname: String::new(),
            call: CallTrack {
                has_end: false,
                check: false,
                first: true,
                tail: String::new(),
                open_tail: String::new(),
            },
            param: ParamScan::default(),
            next_id: 0,
        };
        me.code.reset_track(false); // _reset_track (1481)
        me.reset_scan(); // _reset_scan (1482)
        me
    }

    /// Python `_reset_scan` (frontend.py:1504-1520).
    fn reset_scan(&mut self) {
        self.scan.sp = 0;
        self.ss = ScanState::Name;
        self.scall = None;
        self.sdeclared = Map::new();
        self.spname.clear();
        self.scan.vstart = 0;
        self.call_parts.clear();
        self.call.has_end = false;
        self.call.check = false;
        self.call.first = true;
        self.call.tail.clear();
        self.call.open_tail.clear();
        self.scan.view = false;
        self.param = ParamScan::default();
    }

    /// The `buf` property's getter (frontend.py:1522-1527): materialize the
    /// buffered call parts into the buffer and return it.
    pub fn buf(&mut self) -> &str {
        self.flush_call_parts();
        &self.buf
    }

    /// The parser's state, Python's `self.state`.
    #[must_use]
    pub fn state(&self) -> ParserState {
        self.state
    }

    /// The code tracker's current, unfinished line: Python `self.line` of the
    /// `CodeTracker` mixin, `BASALT/serve/frontend.py:1334`.
    #[must_use]
    pub fn code_line(&self) -> &str {
        &self.code.line
    }

    /// The unescaped double quotes on the finished lines: Python
    /// `self.dquotes` of the `CodeTracker` mixin,
    /// `BASALT/serve/frontend.py:1337`.
    #[must_use]
    pub fn code_dquotes(&self) -> usize {
        self.code.dquotes
    }

    /// The answer so far ends just inside a quote the model opened: Python
    /// `ends_in_a_quote(parser)` (`BASALT/serve/frontend.py:1444`), which
    /// reads `parser.line` and `parser.dquotes` - here the code tracker's.
    #[must_use]
    pub fn ends_in_a_quote(&self) -> bool {
        ends_in_a_quote(&self.code.line, self.code.dquotes)
    }

    /// The call scan's window `buf[sp..]` (see [`rest_of`]): `""` when `sp`
    /// is past the end or off a `char` boundary, as Python's `value[self.sp:]`
    /// reads those.
    fn rest(&self) -> &str {
        rest_of(&self.buf, self.scan.sp)
    }

    /// The `buf` property's setter (frontend.py:1529-1544): store the text
    /// and, in the `Call` state, re-derive the incremental tag scans from it.
    ///
    /// Python's setter keeps `sp` a CODE-POINT index and slices the new text
    /// with it: `value[self.sp:]` is `""` past the end and never fails. Rust
    /// keeps `sp` as a byte offset into the OLD buffer, so map it through the
    /// character count: the byte offset of that character in the new buffer
    /// when it has that many characters, otherwise the new buffer's length
    /// plus the characters `sp` runs past its end - exact while the text
    /// appended later is ASCII.
    pub fn set_buf(&mut self, value: String) {
        let char_index = match self.buf.get(..self.scan.sp) {
            Some(old) => old.chars().count(),
            None => self.buf.chars().count() + self.scan.sp.saturating_sub(self.buf.len()),
        };
        self.buf = value;
        let new_char_count = self.buf.chars().count();
        self.scan.sp = match self.buf.char_indices().nth(char_index) {
            Some((k, _)) => k,
            None => self.buf.len() + (char_index - new_char_count),
        };
        self.call_parts.clear();
        if self.state == ParserState::Call {
            self.call.has_end = self.buf.contains(&self.config.call_close);
            self.call.check = self.call.has_end;
            self.call.tail = tail(&self.buf, &self.config.call_close);
            self.call.open_tail = tail(&self.buf, &self.config.call_open);
            self.scan.view = false;
            let rem = rest_of(&self.buf, self.scan.sp);
            self.param.has_end = rem.contains(PARAM_END);
            self.param.wait_tags = false;
            self.param.tail = byte_tail(rem, PARAM_END.len() - 1);
        }
    }

    /// The property's half that joins `_call_parts` into the buffer and
    /// clears them (frontend.py:1524-1526, 1530-1531).
    fn flush_call_parts(&mut self) {
        if !self.call_parts.is_empty() {
            for part in self.call_parts.drain(..) {
                self.buf.push_str(&part);
            }
        }
    }

    /// The Python's `"call_" + uuid4().hex[:24]` (frontend.py:845): there is
    /// no uuid crate, so the id comes from a counter; the corpus never
    /// compares ids, and `ToolCall::eq` ignores them.
    fn next_call_id(&mut self) -> String {
        self.next_id += 1;
        format!("call_{:024x}", self.next_id)
    }

    /// Python `_scan` (frontend.py:1546-1697): advance the streaming view of
    /// the call body. Each `ss` branch of the Python's `while True` is one
    /// method; `false` is its `return out`.
    fn scan(&mut self, final_: bool) -> Vec<Event> {
        if !final_ && self.param.wait_tags {
            return Vec::new();
        }
        let close = self.config.call_close.clone();
        let open = self.config.call_open.clone();
        let mut out: Vec<Event> = Vec::new();
        loop {
            let again = match self.ss {
                ScanState::Done => return out,
                ScanState::Name => self.scan_name(&mut out),
                ScanState::Between => self.scan_between(&mut out),
                ScanState::Str => self.scan_str(&mut out, final_, &close, &open),
                ScanState::Raw => self.scan_raw(&mut out, final_, &close, &open),
            };
            if !again {
                return out;
            }
        }
    }

    /// `_scan`'s `"name"` branch (frontend.py:1556-1572): find the
    /// `<function=NAME>` opener, announce the call and open its JSON.
    fn scan_name(&mut self, out: &mut Vec<Event>) -> bool {
        self.flush_call_parts();
        let rest = rest_of(&self.buf, self.scan.sp);
        let Some(a) = rest.find(FUNC_START) else {
            return false;
        };
        let Some(rel) = rest[a + FUNC_START.len()..].find('>') else {
            return false;
        };
        let b = a + FUNC_START.len() + rel;
        let name = rest[a + FUNC_START.len()..b].to_string();
        let id = self.next_call_id();
        self.scall = Some(ToolCall {
            name: name.clone(),
            arguments: Value::Object(Map::new()),
            id,
        });
        self.sdeclared = match self.schemas.get(&name) {
            Some(tool) => tool_properties(tool),
            None => tool_properties(&Value::Null),
        };
        out.push(Event {
            kind: EventKind::ToolStart,
            text: String::new(),
            call: self.scall.clone(),
        });
        Self::push_args(out, self.scall.as_ref(), "{".to_string());
        self.scan.sp += b + 1;
        self.ss = ScanState::Between;
        true
    }

    /// `_scan`'s `"between"` branch (frontend.py:1573-1613): the next
    /// `<parameter=` or `</function>` of the streamed call.
    fn scan_between(&mut self, out: &mut Vec<Event>) -> bool {
        self.flush_call_parts();
        while let Some(c) = self.rest().chars().next() {
            if !py_is_space(c) {
                break;
            }
            self.scan.sp += c.len_utf8();
        }
        let rest = rest_of(&self.buf, self.scan.sp);
        if rest.starts_with(PARAM_START) {
            let Some(b) = rest.find('>') else {
                return false; // the parameter name's `>` is arriving
            };
            let pname = rest[PARAM_START.len()..b].to_string();
            let mut s = String::new();
            if !self.call.first {
                s.push(',');
            }
            s.push_str(&py_json_string(&pname, true));
            s.push(':');
            Self::push_args(out, self.scall.as_ref(), s);
            self.call.first = false;
            self.scan.sp += b + 1;
            self.spname = pname;
            let (text, null) = match self.sdeclared.get(&self.spname) {
                Some(p) => text_kinds(p),
                None => text_kinds(&Value::Null),
            };
            if text && !null {
                Self::push_args(out, self.scall.as_ref(), "\"".to_string());
                self.ss = ScanState::Str;
                self.param.val_started = false;
                self.param.wait_tags = false;
                self.scan.view = true; // _scan_tail = after_hdr
                self.sync_param_window();
            } else {
                self.ss = ScanState::Raw;
                self.scan.view = false; // _scan_tail = None
                let after_hdr = rest_of(&self.buf, self.scan.sp);
                self.param.has_end = after_hdr.contains(PARAM_END);
                self.param.wait_tags = false;
                self.param.tail = byte_tail(after_hdr, PARAM_END.len() - 1);
            }
        } else if rest.starts_with(FUNC_END) {
            Self::push_args(out, self.scall.as_ref(), "}".to_string());
            self.scan.sp += FUNC_END.len();
            self.ss = ScanState::Done;
            self.scan.view = false;
            self.param.has_end = false;
            self.param.wait_tags = false;
            self.param.tail.clear();
        } else {
            return false; // a tag still arriving: wait
        }
        true
    }

    /// `_scan`'s `"str"` branch (frontend.py:1614-1664): stream the open
    /// string parameter, escaped as JSON text.
    fn scan_str(&mut self, out: &mut Vec<Event>, final_: bool, close: &str, open: &str) -> bool {
        self.flush_call_parts();
        if !final_ && self.scan.view && !self.param.has_end {
            if !self.start_str_value() {
                return false;
            }
            let rest = rest_of(&self.buf, self.scan.sp);
            let mut safe = rest.len() - hold_back(rest, &[PARAM_END]);
            if safe > 0 && rest.as_bytes()[safe - 1] == b'\n' {
                safe -= 1; // maybe the newline before </parameter
            }
            if safe > 0 {
                let mut s = String::new();
                py_json_escape(&rest[..safe], true, &mut s);
                Self::push_args(out, self.scall.as_ref(), s);
                self.scan.sp += safe;
            }
            self.param.tail = byte_tail(rest_of(&self.buf, self.scan.sp), PARAM_END.len() - 1);
            return false;
        }
        if !self.start_str_value() {
            return false;
        }
        let (mut end, wait_tags) = if self.param.has_end || self.rest().contains(PARAM_END) {
            param_end_info(
                rest_of(&self.buf, self.scan.vstart),
                final_,
                Some(&self.spname),
                close,
                open,
            )
        } else {
            (-1, false)
        };
        if end >= 0 {
            end -= off(self.scan.sp) - off(self.scan.vstart);
        }
        if end >= 0 {
            let eu = usize::try_from(end).unwrap_or_else(|_| rest_of(&self.buf, self.scan.sp).len());
            let raw = slice_between(rest_of(&self.buf, self.scan.sp), 0, off(eu));
            let value = raw.strip_suffix('\n').unwrap_or(raw);
            let mut s = String::new();
            py_json_escape(value, true, &mut s);
            s.push('"');
            Self::push_args(out, self.scall.as_ref(), s);
            self.scan.sp += eu + PARAM_END.len();
            self.ss = ScanState::Between;
            self.param.has_end = false;
            self.param.wait_tags = false;
            self.scan.view = true; // _scan_tail = buf[self.scan.sp:]
            return true; // Python's `continue` (1651)
        }
        // an undecided </parameter is held from its start
        let rest = rest_of(&self.buf, self.scan.sp);
        let mut safe = if end == -2 {
            rest.find(PARAM_END).unwrap_or(0)
        } else {
            rest.len() - hold_back(rest, &[PARAM_END])
        };
        if safe > 0 && rest.as_bytes()[safe - 1] == b'\n' {
            safe -= 1; // maybe the newline before </parameter
        }
        if safe > 0 {
            let mut s = String::new();
            py_json_escape(&rest[..safe], true, &mut s);
            Self::push_args(out, self.scall.as_ref(), s);
            self.scan.sp += safe;
        }
        let rem = rest_of(&self.buf, self.scan.sp);
        self.param.has_end = rem.contains(PARAM_END);
        self.param.wait_tags = !final_ && end == -2 && wait_tags;
        self.param.tail = byte_tail(rem, PARAM_END.len() - 1);
        self.scan.view = !self.param.has_end;
        false // Python's `return out` (1664): the undecided tag waits for data
    }

    /// `_scan`'s `"raw"` branch (frontend.py:1665-1695): decode the open
    /// raw parameter once its end is decided.
    fn scan_raw(&mut self, out: &mut Vec<Event>, final_: bool, close: &str, open: &str) -> bool {
        if !final_ && !self.param.has_end {
            return false;
        }
        self.flush_call_parts();
        let rest = rest_of(&self.buf, self.scan.sp);
        let keep_reopen = may_reopen(self.sdeclared.get(&self.spname), rest);
        let (end, wait_tags) = if self.param.has_end || rest.contains(PARAM_END) {
            param_end_info(
                rest,
                final_,
                if keep_reopen { Some(&self.spname) } else { None },
                close,
                open,
            )
        } else {
            (-1, false)
        };
        if end < 0 {
            if !final_ {
                if end == -1 {
                    self.param.has_end = false;
                    self.param.wait_tags = false;
                    self.param.tail = byte_tail(rest, PARAM_END.len() - 1);
                } else if wait_tags {
                    self.param.wait_tags = true;
                    self.param.tail = byte_tail(rest, PARAM_END.len() - 1);
                }
            }
            return false;
        }
        let eu = usize::try_from(end).unwrap_or(rest.len());
        let raw = slice_between(rest, 0, off(eu));
        let value = raw.strip_prefix('\n').unwrap_or(raw);
        let value = value.strip_suffix('\n').unwrap_or(value);
        let decoded = match self.sdeclared.get(&self.spname) {
            Some(p) => decode_param(value, p),
            None => decode_param(value, &Value::Null),
        };
        Self::push_args(out, self.scall.as_ref(), py_dumps(&decoded, false));
        self.scan.sp += eu + PARAM_END.len();
        self.ss = ScanState::Between;
        self.param.has_end = false;
        self.param.wait_tags = false;
        self.scan.view = true; // _scan_tail = buf[self.scan.sp:]
        true
    }

    /// Python `_scan`'s `args(s)` closure (frontend.py:1551-1553).
    fn push_args(out: &mut Vec<Event>, scall: Option<&ToolCall>, text: String) {
        if !text.is_empty() {
            out.push(Event {
                kind: EventKind::ToolArgs,
                text,
                call: scall.cloned(),
            });
        }
    }

    /// The leading-newline block `_scan`'s `str` state runs twice
    /// (frontend.py:1632-1638, 1642-1648). `false` means no character has
    /// arrived: the scan returns.
    fn start_str_value(&mut self) -> bool {
        if self.param.val_started {
            return true;
        }
        if self.scan.sp >= self.buf.len() {
            return false;
        }
        if self.rest().starts_with('\n') {
            self.scan.sp += 1; // the leading newline is not part of the value
        }
        self.param.val_started = true;
        self.scan.vstart = self.scan.sp;
        true
    }

    /// Keep `param.has_end`/`param.tail` equivalent to the window `buf[sp..]`
    /// when a string parameter's window opens: Python leaves `_param_has_end`
    /// `False` there (1593-1595) but re-checks the window on every scan
    /// (`PARAM_END not in rest`, 1639); the flag answers that re-check.
    fn sync_param_window(&mut self) {
        let rem = rest_of(&self.buf, self.scan.sp);
        self.param.has_end = rem.contains(PARAM_END);
        self.param.tail = byte_tail(rem, PARAM_END.len() - 1);
    }

    /// Python `_close_scan` (frontend.py:1699-1713): close the JSON of a
    /// streamed call that ended without a clean `</function>`.
    fn close_scan(&mut self) -> Vec<Event> {
        let mut out = Vec::new();
        if self.scall.is_none() || self.ss == ScanState::Done {
            return out;
        }
        let mut tail_s = String::new();
        if self.ss == ScanState::Str {
            tail_s.push('"');
        } else if self.ss == ScanState::Raw {
            self.flush_call_parts();
            tail_s.push_str(&py_json_string(self.rest().trim_matches('\n'), true));
        }
        tail_s.push('}');
        out.push(Event {
            kind: EventKind::ToolArgs,
            text: tail_s,
            call: self.scall.clone(),
        });
        self.ss = ScanState::Done;
        out
    }

    /// Python `_reasoning` (frontend.py:1715-1721): a reasoning event for
    /// text going out; remembers its last characters for the mention check
    /// and tracks its fences and inline spans.
    fn reasoning(&mut self, text: &str) -> Event {
        if !text.is_empty() {
            let joined = format!("{}{}", self.rtail, text);
            self.rtail = last_chars(&joined, THINK_QUOTE_WINDOW);
            self.code.track(text);
        }
        Event {
            kind: EventKind::Reasoning,
            text: text.to_string(),
            call: None,
        }
    }

    /// Python `_quoted_think_end` (frontend.py:1723-1761): whether the
    /// `think_close` at `i` is the model mentioning the tag while it thinks;
    /// `None` while the character after it has not arrived.
    fn quoted_think_end(&self, i: usize) -> Option<bool> {
        let close_len = self.config.think_close.len();
        let before_here = &self.buf[..i];
        let context = if before_here.chars().count() >= 2 {
            before_here.to_string()
        } else {
            format!("{}{}", self.rtail, before_here)
        };
        // A tag inside a quoted string the thinking opened on its line can
        // sit far from its opening quote. A backtick is no such sign: a real
        // close often follows a stray one.
        let line = format!("{}{}", self.code.line, before_here);
        let line = line.rsplit('\n').next().unwrap_or("");
        if !line.trim_matches(|c| c == ' ' || c == '\t').is_empty()
            && self.code.fence.is_empty()
            && ['"', '\'']
                .iter()
                .any(|q| line.chars().filter(|&c| c == *q).count() % 2 == 1)
        {
            let after_here = &self.buf[i + close_len..];
            if after_here.is_empty() || "\\n".starts_with(after_here) {
                return None; // the typed escape, or the character behind it, has not arrived
            }
            if after_here.starts_with("\\n") {
                return Some(true); // a typed escape inside the string
            }
        }
        let Some(quote @ ('"' | '\'' | '`')) = context.chars().next_back() else {
            // a real end is followed by a line break, never by a typed escape
            if context.ends_with("\\n")
                && context
                    .chars()
                    .rev()
                    .take(THINK_QUOTE_WINDOW)
                    .any(|c| matches!(c, '"' | '\'' | '`'))
            {
                let after = &self.buf[i + close_len..];
                if after.is_empty() {
                    return None;
                }
                return Some(!after.starts_with(['\r', '\n']));
            }
            return Some(false);
        };
        let after = &self.buf[i + close_len..];
        if after.is_empty() {
            return None;
        }
        if after.starts_with(quote) {
            if quote == '`' {
                // a fence opening right behind the tag is the answer starting
                // a code block, not a quotation
                let run = after.chars().take_while(|&c| c == '`').count();
                if run == after.chars().count() && run < 3 {
                    return None; // it may still be a pair of quotes
                }
                if run >= 3 {
                    return Some(false);
                }
            }
            return Some(true); // the tag inside a pair of quotes
        }
        // only a quote that opens a quotation quotes the tag; one that closes
        // a sentence precedes the real end
        let opens = match context.chars().rev().nth(1) {
            None => true,
            Some(c) => c == '\n' || QUOTE_OPENERS.contains(&c),
        };
        Some(opens && !after.starts_with(['\r', '\n']))
    }

    /// Python `_call_end` (frontend.py:1766-1771): where the open call's body
    /// ends in the buffer (at its close tag); -1: not yet.
    fn call_end(&mut self, final_: bool) -> i64 {
        self.flush_call_parts();
        if self.config.by_id {
            self.buf.find(&self.config.call_close).map_or(-1, off)
        } else {
            call_end(&self.buf, final_)
        }
    }

    /// Python `_open_call` (frontend.py:1773-1782): enter the call whose
    /// opening tag is at `buf[i]`. The property setter runs while the state
    /// is still the one before the call, so the scan fields come from the
    /// lines that follow it.
    fn open_call(&mut self, i: usize) {
        let cut = i + self.config.call_open.len();
        let rest = self.buf[cut..].to_string();
        self.set_buf(rest);
        self.state = ParserState::Call;
        self.call.has_end = self.buf.contains(&self.config.call_close);
        self.call.check = self.call.has_end;
        self.call.tail = tail(&self.buf, &self.config.call_close);
        self.call.open_tail = tail(&self.buf, &self.config.call_open);
        self.scan.view = true; // _scan_tail = _buf, with sp still 0
    }

    /// Python `feed` (frontend.py:1786-1951); its keyword argument `final` is
    /// positional here. The prologue is [`OutputParser::feed_track`] and each
    /// state of the Python's `while True` is one method.
    pub fn feed(&mut self, delta: &str, final_: bool) -> Vec<Event> {
        let mut out: Vec<Event> = Vec::new();
        if !self.feed_track(delta, final_) {
            return out;
        }
        loop {
            let step =
                if self.state == ParserState::Reasoning || (self.state == ParserState::Content && self.think_open) {
                    let think_close = self.config.think_close.clone();
                    let call_open = self.config.call_open.clone();
                    self.feed_reasoning(&mut out, &think_close, &call_open)
                } else if self.state == ParserState::Content {
                    let call_open = self.config.call_open.clone();
                    self.feed_content(&mut out, &call_open)
                } else {
                    let call_close = self.config.call_close.clone();
                    self.feed_call(&mut out, final_, &call_close)
                };
            if step == FeedStep::Stop {
                return out;
            }
        }
    }

    /// The `feed` prologue (frontend.py:1787-1825): the incremental tag
    /// tracking while the state is `Call`, and the buffering of the delta.
    /// `false` is the Python's early `return []`.
    fn feed_track(&mut self, delta: &str, final_: bool) -> bool {
        if self.state == ParserState::Call {
            if !delta.is_empty() {
                let close = self.config.call_close.clone();
                let open = self.config.call_open.clone();
                let mut chunk_end = std::mem::take(&mut self.call.tail);
                chunk_end.push_str(delta);
                let got_call_end = chunk_end.contains(&close);
                if got_call_end {
                    self.call.has_end = true;
                    self.call.check = true;
                }
                self.call.tail = tail(&chunk_end, &close);
                let mut chunk_open = std::mem::take(&mut self.call.open_tail);
                chunk_open.push_str(delta);
                let got_call_start = chunk_open.contains(&open);
                if self.call.has_end && got_call_start {
                    self.call.check = true;
                }
                self.call.open_tail = tail(&chunk_open, &open);
                self.call_parts.push(delta.to_string());
                if self.scan.stream_tools {
                    if self.param.wait_tags {
                        let mut pchunk = std::mem::take(&mut self.param.tail);
                        pchunk.push_str(delta);
                        let got_param_end = pchunk.contains(PARAM_END);
                        self.param.tail = byte_tail(&pchunk, PARAM_END.len() - 1);
                        if got_param_end || got_call_end || got_call_start {
                            self.param.wait_tags = false;
                        }
                    } else if self.ss == ScanState::Raw {
                        if !self.param.has_end {
                            let mut pchunk = std::mem::take(&mut self.param.tail);
                            pchunk.push_str(delta);
                            if pchunk.contains(PARAM_END) {
                                self.param.has_end = true;
                            }
                            self.param.tail = byte_tail(&pchunk, PARAM_END.len() - 1);
                        }
                    } else if self.scan.view && self.ss == ScanState::Str && !self.param.has_end {
                        // Python: `self._scan_tail += delta` (1816-1817): the
                        // view needs no copy, but its fast path re-checks
                        // `PARAM_END not in rest` on every scan, so the held
                        // tail is fed through here instead.
                        let mut pchunk = std::mem::take(&mut self.param.tail);
                        pchunk.push_str(delta);
                        if pchunk.contains(PARAM_END) {
                            self.param.has_end = true;
                        }
                        self.param.tail = byte_tail(&pchunk, PARAM_END.len() - 1);
                    }
                }
                if !self.scan.stream_tools && !final_ && !self.call.check {
                    return false;
                }
            } else if !self.scan.stream_tools && !final_ && !self.call.check {
                return false;
            }
        } else {
            self.flush_call_parts();
            self.buf.push_str(delta);
        }
        true
    }

    /// The `feed` loop's reasoning branch (frontend.py:1829-1879): also
    /// taken for `"content"` while `think_open` (the call ended the thinking
    /// early, and the text until its `</think>` is still the thinking's).
    fn feed_reasoning(&mut self, out: &mut Vec<Event>, think_close: &str, call_open: &str) -> FeedStep {
        if self.lead {
            // newlines after the call
            let skipped = self.buf.len() - self.buf.trim_start_matches('\n').len();
            if skipped == self.buf.len() {
                self.set_buf(String::new());
                return FeedStep::Stop;
            }
            self.buf.drain(..skipped);
            self.lead = false;
        }
        let i = self.buf.find(think_close);
        let c = self.buf.find(call_open);
        if let Some(c) = c.filter(|c| i.is_none_or(|i| c < &i)) {
            // a call the model wrote inside its thinking ends the thinking
            // (1830-1852): at the start of a line, outside code, with the
            // `\n<function=` behind it
            let snap = self.code.snap();
            self.code.track(&self.buf[..c]);
            let opens = !self.code.in_code(true) && py_strip(&self.code.line).is_empty();
            self.code.restore(snap);
            let rest = if opens {
                py_lstrip(&self.buf[c + call_open.len()..])
            } else {
                ""
            };
            let holding = opens && rest.len() < FUNC_START.len() && FUNC_START.starts_with(rest);
            let real = opens && rest.starts_with(FUNC_START);
            if holding {
                return FeedStep::Stop; // the name has not arrived: hold until it does
            }
            if !real {
                // a tag the thinking mentions in a sentence, in code, or
                // without a name behind it is text the model writes about
                let cut = c + call_open.len();
                let text = self.buf[..cut].to_string();
                out.push(self.reasoning(&text));
                self.buf.drain(..cut);
                return FeedStep::Again;
            }
            if c > 0 {
                let text = self.buf[..c].to_string();
                out.push(self.reasoning(&text));
            }
            self.state = ParserState::Content;
            self.lead = false;
            self.think_open = true;
            self.code.reset_track(false);
            self.open_call(c);
            return FeedStep::Again;
        }
        let Some(i) = i else {
            let keep = hold_back(&self.buf, &[think_close, call_open]);
            if self.buf.len() > keep {
                let end = self.buf.len() - keep;
                let text = self.buf[..end].to_string();
                out.push(self.reasoning(&text));
                self.buf.drain(..end);
            }
            return FeedStep::Stop;
        };
        let quoted = if self.config.by_id {
            Some(false)
        } else {
            self.quoted_think_end(i)
        };
        match quoted {
            None => {
                // held like a partial tag until the character after it is here
                if i > 0 {
                    let text = self.buf[..i].to_string();
                    out.push(self.reasoning(&text));
                }
                self.buf.drain(..i);
                FeedStep::Stop
            }
            Some(true) => {
                // a quoted tag is reasoning text
                let cut = i + think_close.len();
                let text = self.buf[..cut].to_string();
                out.push(self.reasoning(&text));
                self.buf.drain(..cut);
                FeedStep::Again
            }
            Some(false) => {
                if i > 0 {
                    let text = self.buf[..i].to_string();
                    out.push(self.reasoning(&text));
                }
                self.buf.drain(..i + think_close.len());
                self.state = ParserState::Content;
                self.lead = self.config.trim_newlines;
                self.think_open = false;
                // the answer's own text starts here; `</think>` ends the
                // thinking's last line
                self.code.track("\n");
                self.code.reset_track(true);
                FeedStep::Again
            }
        }
    }

    /// The `feed` loop's content branch (frontend.py:1880-1923): the answer's
    /// text, its partial tags held, its openers quoted by code or prose.
    fn feed_content(&mut self, out: &mut Vec<Event>, call_open: &str) -> FeedStep {
        if self.lead {
            // newlines after </think> or a call
            let skipped = self.buf.len() - self.buf.trim_start_matches('\n').len();
            if skipped == self.buf.len() {
                self.set_buf(String::new());
                return FeedStep::Stop;
            }
            self.buf.drain(..skipped);
            self.lead = false;
        }
        let Some(i) = self.buf.find(call_open) else {
            // hold a partial tag and the newlines before it: a following
            // tool call drops them
            let mut j = self.buf.len() - hold_back(&self.buf, &[call_open]);
            while self.config.trim_newlines && j > 0 && self.buf.as_bytes()[j - 1] == b'\n' {
                j -= 1;
            }
            if j > 0 {
                let text = self.buf[..j].to_string();
                let tracked = self.code.track(&text).to_string();
                out.push(Event {
                    kind: EventKind::Content,
                    text: tracked,
                    call: None,
                });
                self.buf.drain(..j);
            }
            return FeedStep::Stop;
        };
        if !self.config.by_id {
            // an opener inside a code fence or inline code is a quoted
            // example: text, decided by the text before it
            let snap = self.code.snap();
            self.code.track(&self.buf[..i]);
            let in_code = self.code.in_code(true);
            self.code.restore(snap);
            if in_code {
                let cut = i + call_open.len();
                let text = self.buf[..cut].to_string();
                let tracked = self.code.track(&text).to_string();
                out.push(Event {
                    kind: EventKind::Content,
                    text: tracked,
                    call: None,
                });
                self.buf.drain(..cut);
                return FeedStep::Again;
            }
            let rest = py_lstrip(&self.buf[i + call_open.len()..]);
            if rest.len() < FUNC_START.len() && FUNC_START.starts_with(rest) {
                return FeedStep::Stop; // the name has not arrived: hold until it does
            }
            if !rest.starts_with(FUNC_START) {
                // a tag the answer names but no call follows: the text it
                // writes, like a quoted one
                let cut = i + call_open.len();
                let text = self.buf[..cut].to_string();
                let tracked = self.code.track(&text).to_string();
                out.push(Event {
                    kind: EventKind::Content,
                    text: tracked,
                    call: None,
                });
                self.buf.drain(..cut);
                return FeedStep::Again;
            }
        }
        if i > 0 && (!py_strip(&self.buf[..i]).is_empty() || !self.config.trim_newlines) {
            let src = &self.buf[..i];
            let text = if self.config.trim_newlines {
                src.trim_end_matches('\n').to_string()
            } else {
                src.to_string()
            };
            let tracked = self.code.track(&text).to_string();
            out.push(Event {
                kind: EventKind::Content,
                text: tracked,
                call: None,
            });
        }
        self.open_call(i);
        FeedStep::Again
    }

    /// The `feed` loop's call branch (frontend.py:1924-1950): close the open
    /// call when its close tag is through, streaming its pieces first.
    fn feed_call(&mut self, out: &mut Vec<Event>, final_: bool, call_close: &str) -> FeedStep {
        let i = if self.call.has_end && (final_ || self.call.check) {
            self.call_end(final_)
        } else {
            -1
        };
        if i < 0 && !final_ {
            self.call.check = false;
        }
        if self.scan.stream_tools {
            if i >= 0 {
                // scan only the call, closed: its close tag tells a quoted
                // close inside a value
                self.flush_call_parts();
                let cut = usize::try_from(i + ilen(call_close)).unwrap_or(self.buf.len());
                let whole = std::mem::take(&mut self.buf);
                self.buf = whole[..cut].to_string();
                self.scan.view = false;
                self.param.has_end = true;
                self.param.wait_tags = false;
                out.extend(self.scan(true));
                out.extend(self.close_scan());
                self.buf = whole;
            } else {
                out.extend(self.scan(final_));
            }
        }
        if i < 0 {
            return FeedStep::Stop;
        }
        let iu = usize::try_from(i).unwrap_or(self.buf.len());
        let body = self.buf[..iu].to_string();
        self.buf.drain(..iu + call_close.len()); // Python writes _buf directly (1939)
        self.complete_call(out, &body, call_close);
        FeedStep::Again
    }

    /// The call branch's `parse_tool_call` block (frontend.py:1940-1950):
    /// a malformed body goes out as text, a call as a `tool_call` event.
    fn complete_call(&mut self, out: &mut Vec<Event>, body: &str, call_close: &str) {
        let stripped = py_strip(body);
        let name_part = stripped
            .char_indices()
            .nth(FUNC_START.len())
            .map_or("", |(k, _)| &stripped[k..]);
        let name = name_part.split('>').next().unwrap_or("");
        let schema = self.schemas.get(name).cloned();
        let mut next_id = || {
            self.next_id += 1;
            format!("call_{:024x}", self.next_id)
        };
        match parse_tool_call(body, schema.as_ref(), &mut next_id) {
            Err(_) => {
                // not a call: the text the model wrote, in the state the
                // thinking left
                let mut text = self.config.call_open.clone();
                text.push_str(body);
                text.push_str(call_close);
                out.push(Event {
                    kind: if self.think_open {
                        EventKind::Reasoning
                    } else {
                        EventKind::Content
                    },
                    text,
                    call: None,
                });
                self.reset_scan();
                self.state = ParserState::Content;
                self.lead = true;
            }
            Ok(mut call) => {
                if let Some(streamed) = &self.scall {
                    call.id.clone_from(&streamed.id);
                }
                out.push(Event {
                    kind: EventKind::ToolCall,
                    text: String::new(),
                    call: Some(call),
                });
                self.reset_scan();
                self.state = ParserState::Content;
                self.lead = true;
            }
        }
    }

    /// Python `finish` (frontend.py:1953-1982): end of generation; flush what
    /// is held (an unterminated call becomes content; an announced one is
    /// left unfinished with no `tool_call`).
    pub fn finish(&mut self) -> Vec<Event> {
        let mut out = self.feed("", true);
        if self.state == ParserState::Call && self.scan.stream_tools {
            if let Some(streamed) = self.scall.clone() {
                if self.ss == ScanState::Done {
                    // only the close tag is missing (1958-1966)
                    self.flush_call_parts();
                    let body = self.buf.clone();
                    let schema = self.schemas.get(&streamed.name).cloned();
                    match parse_tool_call(&body, schema.as_ref(), &mut String::new) {
                        Ok(mut call) => {
                            call.id.clone_from(&streamed.id);
                            out.push(Event {
                                kind: EventKind::ToolCall,
                                text: String::new(),
                                call: Some(call),
                            });
                        }
                        Err(_) => {
                            out.push(Event {
                                kind: EventKind::ToolCall,
                                text: String::new(),
                                call: Some(streamed),
                            });
                        }
                    }
                }
                self.set_buf(String::new());
                self.reset_scan();
                return out;
            }
        }
        let thinks = self.state == ParserState::Reasoning || (self.state == ParserState::Content && self.think_open);
        let held = self.buf().to_string();
        if thinks && held == self.config.think_close {
            // the output ends on a held tag: the thinking's end
            self.set_buf(String::new());
            self.state = ParserState::Content;
            self.think_open = false;
        } else if !held.is_empty() {
            let text = if self.state == ParserState::Call {
                let mut t = self.config.call_open.clone();
                t.push_str(&held);
                t
            } else {
                held
            };
            out.push(Event {
                kind: if thinks {
                    EventKind::Reasoning
                } else {
                    EventKind::Content
                },
                text,
                call: None,
            });
            self.set_buf(String::new());
        }
        out
    }
}

/// Python's `text[-n:]`: the last `n` characters of `text`.
fn last_chars(text: &str, n: usize) -> String {
    let start = text.char_indices().rev().nth(n.saturating_sub(1)).map_or(0, |(i, _)| i);
    text[start..].to_string()
}

/// The last `n` bytes of `text`, snapped up to a `char` boundary: Python's
/// `text[-n:]` keeps `n` characters. Only held tag tails are stored through
/// here, and a tag is ASCII: the prefix of a split tag ends at the text's
/// last byte and is at most `n` bytes, so it survives intact, and the bytes a
/// snap drops are non-ASCII and can never match one.
fn byte_tail(text: &str, n: usize) -> String {
    let mut start = text.len().saturating_sub(n);
    while !text.is_char_boundary(start) {
        start += 1;
    }
    text[start..].to_string()
}

/// Python `json.dumps(text)[1:-1]`: the escaped body of a JSON string.
/// `ensure_ascii` escapes every character beyond `~` as `\uXXXX` (astral
/// characters as a surrogate pair), exactly as Python's `json.encoder` does;
/// without it only `"`, `\` and the control characters are escaped.
fn py_json_escape(text: &str, ensure_ascii: bool, out: &mut String) {
    use std::fmt::Write as _;
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c if ensure_ascii && (c as u32) > 0x7e => {
                let cp = c as u32;
                if let Some(astral) = cp.checked_sub(0x1_0000) {
                    let _ = write!(
                        out,
                        "\\u{:04x}\\u{:04x}",
                        0xd800 + (astral >> 10),
                        0xdc00 + (astral & 0x3ff)
                    );
                } else {
                    let _ = write!(out, "\\u{cp:04x}");
                }
            }
            c => out.push(c),
        }
    }
}

/// Python `json.dumps(text)`: the JSON string, quoted.
fn py_json_string(text: &str, ensure_ascii: bool) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    py_json_escape(text, ensure_ascii, &mut out);
    out.push('"');
    out
}

/// Python `json.dumps(text)` with its default `ensure_ascii=True`: the text as
/// a quoted JSON string.
#[must_use]
pub fn py_json_dumps_ascii(text: &str) -> String {
    py_json_string(text, true)
}

/// Python `json.dumps(text, ensure_ascii=False)`: the text as a quoted JSON
/// string with non-ASCII kept raw (the Gemma 4 parser's key and string-value
/// writer, gemma4.py 146-147, 270).
#[must_use]
pub fn py_json_dumps_text(text: &str) -> String {
    py_json_string(text, false)
}

/// Python `json.dumps(value, ensure_ascii=False, separators=(",", ":"))`: the
/// value as JSON with no space around the separators (the Gemma 4 parser's
/// streamed argument value, gemma4.py 147; the Muse Glimmer parser's streamed
/// arguments, museglimmer.py:143), which `serde_json::to_string` does not
/// produce either.
#[must_use]
pub fn py_json_dumps_compact(value: &Value) -> String {
    let mut out = String::new();
    py_dump_into(value, false, ",", ":", &mut out);
    out
}

/// Python `json.dumps(value, ensure_ascii=False)` with the default
/// separators (`", "` and `": "`): non-ASCII kept raw, keys in insertion
/// order, ints as ints, floats as Python's `repr`, which
/// `serde_json::to_string` does not produce. The writer behind the Mistral 5
/// prompt's tools, settings and call arguments
/// (`serve/models/mistral5.py::Mistral5Template.render_spans`).
#[must_use]
pub fn py_json_dumps_value(value: &Value) -> String {
    py_dumps(value, false)
}

/// Python `json.dumps(value)` with `ensure_ascii=ensure_ascii` and Python's
/// default separators (`", "` and `": "`), which `serde_json::to_string`
/// does not produce.
fn py_dumps(value: &Value, ensure_ascii: bool) -> String {
    let mut out = String::new();
    py_dump_into(value, ensure_ascii, ", ", ": ", &mut out);
    out
}

/// Python `json.dumps(value, ensure_ascii=False)` with Python's default
/// separators (`", "` and `": "`): the value as JSON the way Python's writer
/// spells it (the ERNIE 5.5 renderer's tool list and non-string parameter
/// values, `serve/models/ernie55.py::_json`, and the parser's decoded
/// argument value, `serve/models/ernie55.py::Ernie55Parser._call`).
#[must_use]
pub fn py_json_dumps_text_value(value: &Value) -> String {
    py_dumps(value, false)
}

fn py_dump_into(value: &Value, ensure_ascii: bool, item_sep: &str, key_sep: &str, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if n.is_f64() {
                if let Some(f) = n.as_f64() {
                    py_float(f, out);
                }
            } else {
                out.push_str(&n.to_string());
            }
        }
        Value::String(s) => {
            out.push('"');
            py_json_escape(s, ensure_ascii, out);
            out.push('"');
        }
        Value::Array(items) => {
            out.push('[');
            for (k, item) in items.iter().enumerate() {
                if k > 0 {
                    out.push_str(item_sep);
                }
                py_dump_into(item, ensure_ascii, item_sep, key_sep, out);
            }
            out.push(']');
        }
        Value::Object(props) => {
            out.push('{');
            for (k, (key, item)) in props.iter().enumerate() {
                if k > 0 {
                    out.push_str(item_sep);
                }
                out.push('"');
                py_json_escape(key, ensure_ascii, out);
                out.push('"');
                out.push_str(key_sep);
                py_dump_into(item, ensure_ascii, item_sep, key_sep, out);
            }
            out.push('}');
        }
    }
}

/// Python `float.__repr__`, what `json.dumps` prints for a float: the
/// shortest round-trip digits, in exponential notation below `1e-4` and from
/// `1e16` up (exponent signed, at least two digits), the plain form always
/// carrying a decimal point.
fn py_float(x: f64, out: &mut String) {
    use std::fmt::Write as _;
    if x.is_nan() {
        out.push_str("NaN");
        return;
    }
    if x.is_infinite() {
        if x < 0.0 {
            out.push('-');
        }
        out.push_str("Infinity");
        return;
    }
    let sci = format!("{x:e}"); // the shortest digits, e.g. "-1.25e-7"
    let (mant, exp) = match sci.split_once('e') {
        Some((m, e)) => (m, e.parse::<i32>().unwrap_or(0)),
        None => (sci.as_str(), 0),
    };
    if (-4..16).contains(&exp) {
        let plain = format!("{x}");
        out.push_str(&plain);
        if !plain.contains('.') {
            out.push_str(".0");
        }
    } else {
        let (neg, digits) = mant.strip_prefix('-').map_or((false, mant), |d| (true, d));
        let mut chars = digits.chars();
        let first = chars.next().unwrap_or('0');
        let rest: String = chars.collect();
        if neg {
            out.push('-');
        }
        let _ = write!(out, "{first}");
        if !rest.is_empty() {
            let _ = write!(out, "{rest}");
        }
        let _ = write!(out, "e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.unsigned_abs());
    }
}

#[cfg(test)]
mod tests {
    use super::py_json_dumps_value;
    use serde_json::json;

    #[test]
    fn py_json_dumps_value_matches_python() {
        let value = json!({"b": 1, "a": [1.5, 1e-7, 1e16, -0.0, 1.0, 1_000_000_000_000_000_000i64, -9_223_372_036_854_775_808i64, 18_446_744_073_709_551_615u64, true, null]});
        assert_eq!(
            py_json_dumps_value(&value),
            r#"{"b": 1, "a": [1.5, 1e-07, 1e+16, -0.0, 1.0, 1000000000000000000, -9223372036854775808, 18446744073709551615, true, null]}"#
        );
        let text = json!("tab\t nl\n cr\r \u{1} \u{7f} \u{85} \u{2028} é 東 🙂 \" \\");
        assert_eq!(
            py_json_dumps_value(&text),
            "\"tab\\t nl\\n cr\\r \\u0001 \u{7f} \u{85} \u{2028} é 東 🙂 \\\" \\\\\""
        );
        assert_eq!(py_json_dumps_value(&json!([])), "[]");
        assert_eq!(py_json_dumps_value(&json!({})), "{}");
    }
}
