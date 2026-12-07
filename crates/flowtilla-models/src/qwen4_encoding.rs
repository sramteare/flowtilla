//! `ChatML` segment encoder for Qwen4-35B-A3B.
//!
//! Ports `serve/models/qwen4_encoding.py` (`Qwen4ChatEncoder.encode`) and
//! `serve/models/qwen4.py` (`Qwen4Template.render_spans`) from BASALT. The
//! prompt is produced as a list of [`Segment`]s whose concatenation is the
//! prompt text; only protocol delimiters are `allow_special=true`, so data
//! cannot inject control tokens.
//!
//! Number fidelity: `serde_json` without `arbitrary_precision` reads `-0` as
//! `-0.0` (Python: int `0`) and integers past `u64::MAX` as `f64` (Python:
//! exact), so the prompt differs in those cases. This is a known difference
//! shared with the request parser upstream.

use std::collections::HashMap;

use std::fmt::Write;

use serde_json::{Map, Value};

use crate::pyfmt;

// canonical control-token strings (Python 23-35). The tool_response pair is
// "no longer in use" in the Python too; it stays exported like a module
// constant there.
pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";
pub const TOOL_CALL_O: &str = "<tool_call>";
pub const TOOL_CALL_C: &str = "</tool_call>";
pub const TOOL_RESP_O: &str = "<tool_response>";
pub const TOOL_RESP_C: &str = "</tool_response>";
pub const THINK_O: &str = "<think>";
pub const THINK_C: &str = "</think>";
pub const VISION_START: &str = "<|vision_start|>";
pub const VISION_END: &str = "<|vision_end|>";
pub const IMAGE_PAD: &str = "<|image_pad|>";
pub const VIDEO_PAD: &str = "<|video_pad|>";
pub const AUDIO_START: &str = "<|audio_start|>";
pub const AUDIO_END: &str = "<|audio_end|>";
pub const AUDIO_PAD: &str = "<|audio_pad|>";

// SUPPORTED_ROLES / SUPPORTED_REASONING_EFFORTS (Python 69-71).
// DEFAULT_TOOL_SYSTEM = "" (Python 68) is the empty string literal below.
const SUPPORTED_ROLES: [&str; 4] = ["system", "user", "assistant", "tool"];
const SUPPORTED_REASONING_EFFORTS: [&str; 4] = ["xhigh", "high", "low", "off"];

/// One prompt piece: text plus the two tokenizer flags and a debug tag
/// (`EncodeSegment`, Python 43-64).
#[derive(Debug)]
pub struct Segment {
    pub text: String,
    pub allow_special: bool,
    pub trainable: bool,
    pub tag: String,
}

/// Keyword arguments of `Qwen4ChatEncoder.encode` / `Qwen4Template.render_spans`.
#[derive(Debug)]
pub struct EncodeOptions {
    /// Python default in `encode()`: `False`; in `render_spans`: `True`.
    pub add_generation_prompt: bool,
    pub enable_thinking: Option<bool>,
    /// `None` is Python's `None`.
    pub reasoning_effort: Option<String>,
    /// Python default `True`; `None` behaves like `True` (Python 152-153).
    pub preserve_thinking: Option<bool>,
}

impl Default for EncodeOptions {
    /// The `render_spans` defaults (qwen4.py:35).
    fn default() -> Self {
        Self {
            add_generation_prompt: true,
            enable_thinking: None,
            reasoning_effort: None,
            preserve_thinking: Some(true),
        }
    }
}

/// The Python exception's message; `Display` prints it.
#[derive(Debug)]
pub struct EncodeError(pub String);

impl std::fmt::Display for EncodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for EncodeError {}

impl EncodeError {
    fn new(msg: impl Into<String>) -> Self {
        Self(msg.into())
    }
}

fn err(msg: impl Into<String>) -> EncodeError {
    EncodeError::new(msg)
}

/// `type(x).__name__` for the value's Python type (`None` -> `NoneType`).
fn py_typename(v: &Value) -> &'static str {
    match v {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) => {
            if n.is_i64() || n.is_u64() {
                "int"
            } else {
                "float"
            }
        }
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// Python truthiness: `if x:` / `x or y`.
fn is_truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_none_or(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// The Python's `str.isspace()` char set: Rust's `char::is_whitespace` plus
/// U+001C, U+001D, U+001E and U+001F, which `str.strip`, `str.lstrip` and
/// `str.rstrip` remove too.
fn py_is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Python's `str.strip()`: [`py_is_space`] chars trimmed from both ends.
fn py_strip(s: &str) -> &str {
    s.trim_matches(py_is_space)
}

/// A JSON number as Python writes it: ints as ints, floats via `repr`.
/// `NaN`/`Infinity`/`-Infinity` cannot occur from JSON input (`serde_json`
/// refuses those literals).
fn py_number(n: &serde_json::Number) -> String {
    if let Some(i) = n.as_i64() {
        i.to_string()
    } else if let Some(u) = n.as_u64() {
        u.to_string()
    } else {
        pyfmt::repr(n.as_f64().unwrap_or(0.0))
    }
}

/// `repr()` of a Python str (only used in error messages, which the corpus
/// compares as refusals, not text; non-printable non-ASCII is left raw).
fn py_repr_str(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\x{:02x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// `repr()` of the value a request holds (`{x!r}` in the Python messages).
fn py_repr(v: &Value) -> String {
    match v {
        Value::Null => "None".to_string(),
        Value::Bool(b) => if *b { "True" } else { "False" }.to_string(),
        Value::Number(n) => py_number(n),
        Value::String(s) => py_repr_str(s),
        Value::Array(a) => {
            let items: Vec<String> = a.iter().map(py_repr).collect();
            format!("[{}]", items.join(", "))
        }
        Value::Object(o) => {
            let items: Vec<String> = o
                .iter()
                .map(|(k, v)| format!("{}: {}", py_repr_str(k), py_repr(v)))
                .collect();
            format!("{{{}}}", items.join(", "))
        }
    }
}

/// `str(x)`: strings verbatim, everything else `repr` (Python 401, 441).
fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other @ (Value::Null | Value::Bool(_) | Value::Number(_) | Value::Array(_) | Value::Object(_)) => {
            py_repr(other)
        }
    }
}

/// `True` / `False` / `None` for `{x=}` f-strings (Python 128-131).
fn py_bool_repr(v: Option<bool>) -> &'static str {
    match v {
        Some(true) => "True",
        Some(false) => "False",
        None => "None",
    }
}

/// `str(tuple)` of the supported-name lists in the Python error messages.
fn tuple_repr(names: &[&str]) -> String {
    let items: Vec<String> = names.iter().map(|n| py_repr_str(n)).collect();
    format!("({})", items.join(", "))
}

/// `json.dumps(v, ensure_ascii=False)` (Python `_as_text` 509-512 and
/// `_render_tools_block` 546): default separators `", "` and `": "`, keys in
/// insertion order (`preserve_order`), ints as ints, floats via
/// [`pyfmt::repr`], and strings escaped the Python way: `\"`, `\\`, `\n`,
/// `\r`, `\t`, `\b`, `\f`, other chars below U+0020 as lowercase `\u00xx`,
/// everything else raw (non-ASCII included).
fn py_json_dumps(v: &Value) -> String {
    let mut out = String::new();
    write_json_dumps(v, &mut out);
    out
}

fn py_json_escaped(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn write_json_dumps(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&py_number(n)),
        Value::String(s) => out.push_str(&py_json_escaped(s)),
        Value::Array(a) => {
            out.push('[');
            for (i, item) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_json_dumps(item, out);
            }
            out.push(']');
        }
        Value::Object(o) => {
            out.push('{');
            for (i, (k, val)) in o.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&py_json_escaped(k));
                out.push_str(": ");
                write_json_dumps(val, out);
            }
            out.push('}');
        }
    }
}

/// `m.get("role")` on a message (the messages are dicts by every caller's
/// validation; the `None` of a missing key keeps the Python value).
fn role_of(m: &Value) -> Option<&Value> {
    m.as_object().and_then(|o| o.get("role"))
}

fn role_is(m: &Value, name: &str) -> bool {
    role_of(m).and_then(Value::as_str) == Some(name)
}

/// BASALT's `Qwen4ChatEncoder` instance (Python 67-103): both attributes are
/// the constructor constants, never reassigned.
struct Qwen4Encoder {
    /// Python 98-100: raise on un-parseable tool arguments.
    strict_arguments: bool,
    /// Python 101-103.
    reorder_tool_results: bool,
}

impl Qwen4Encoder {
    fn new() -> Self {
        Self {
            strict_arguments: true,
            reorder_tool_results: true,
        }
    }

    /// `normalize_thinking_controls` (Python 105-131). Returns the effective
    /// effort, always one of `SUPPORTED_REASONING_EFFORTS`. The Python check
    /// that `enable_thinking` is a bool cannot fire: `Option<bool>` cannot
    /// hold anything else.
    fn normalize_thinking_controls(
        enable_thinking: Option<bool>,
        reasoning_effort: Option<&str>,
    ) -> Result<&str, EncodeError> {
        // Python 116-122
        if let Some(e) = reasoning_effort {
            if !SUPPORTED_REASONING_EFFORTS.contains(&e) {
                return Err(err(format!(
                    "unsupported reasoning_effort value: {}, expected one of {}",
                    py_repr_str(e),
                    tuple_repr(&SUPPORTED_REASONING_EFFORTS)
                )));
            }
        }
        // THINKING_MAPPING (Python 76-95); `.get(key, None)`, and a `None`
        // value raises together with a missing key (Python 124-130).
        let effective = match (enable_thinking, reasoning_effort) {
            (None, e) => Some(e.unwrap_or("high")),
            (Some(false), None | Some("off")) => Some("off"),
            (Some(false), Some(_)) | (Some(true), Some("off")) => None,
            (Some(true), None) => Some("high"),
            (Some(true), Some(e)) => Some(e),
        };
        effective.ok_or_else(|| {
            err(format!(
                "conflict thinking settings: enable_thinking={} reasoning_effort={} ",
                py_bool_repr(enable_thinking),
                reasoning_effort.map_or_else(|| "None".to_string(), py_repr_str)
            ))
        })
    }

    /// `normalize_messages` (Python 133-187). The input is consumed by value
    /// (Python's `copy.deepcopy` at 155); the Python type check on
    /// `preserve_thinking` (147-150) cannot fire on `Option<bool>`.
    fn normalize_messages(
        &self,
        mut msgs: Vec<Value>,
        preserve_thinking: Option<bool>,
    ) -> Result<Vec<Value>, EncodeError> {
        // Python 152-153: None means True.
        let preserve_thinking = preserve_thinking.unwrap_or(true);

        for m in &mut msgs {
            // m.get("role") at Python 159: a non-dict is an AttributeError.
            let type_name = py_typename(m);
            let Some(obj) = m.as_object_mut() else {
                return Err(err(format!("'{type_name}' object has no attribute 'get'")));
            };
            // `developer` role is rendered as a system turn (Python 160-161).
            if obj.get("role").and_then(Value::as_str) == Some("developer") {
                obj.insert("role".to_string(), Value::String("system".to_string()));
            }
            // m["role"] at Python 162: a missing key is a KeyError whose
            // str(e) is just the key.
            let role = obj.get("role").ok_or_else(|| err("'role'".to_string()))?;
            if !role.as_str().is_some_and(|s| SUPPORTED_ROLES.contains(&s)) {
                // Python 163-165 (and the same message at 318-321 in encode).
                return Err(err(format!(
                    "unsupported message role: {}, expected {}",
                    py_repr(role),
                    tuple_repr(&SUPPORTED_ROLES)
                )));
            }
            // reasoning content could be passed as `reasoning` (Python 167-170).
            if !obj.contains_key("reasoning_content") {
                if let Some(v) = obj.remove("reasoning") {
                    obj.insert("reasoning_content".to_string(), v);
                }
            }
        }

        if !preserve_thinking {
            // Python 173-183: with no user turn (`next` default -1) no
            // assistant index is below it, so nothing is cleared.
            let last_user = msgs.iter().rposition(|m| role_is(m, "user"));
            if let Some(last_user) = last_user {
                for (i, m) in msgs.iter_mut().enumerate() {
                    if i < last_user && role_is(m, "assistant") {
                        if let Some(obj) = m.as_object_mut() {
                            obj.insert("reasoning_content".to_string(), Value::Array(vec![]));
                        }
                    }
                }
            }
        }

        // Python 185-186.
        if self.reorder_tool_results {
            msgs = Self::reorder_tool_results(&msgs);
        }
        Ok(msgs)
    }

    /// `Qwen4ChatEncoder.encode` (Python 189-253).
    fn encode(
        &self,
        messages: Vec<Value>,
        tools: Option<&Value>,
        add_generation_prompt: bool,
        enable_thinking: Option<bool>,
        reasoning_effort: Option<&str>,
        preserve_thinking: Option<bool>,
    ) -> Result<Vec<Segment>, EncodeError> {
        // Python 210-213.
        let reasoning_effort = Self::normalize_thinking_controls(enable_thinking, reasoning_effort)?;
        let mut msgs = self.normalize_messages(messages, preserve_thinking)?;

        let mut segs: Vec<Segment> = Vec::new();
        let tools_norm = Self::normalize_tools(tools)?;

        // reasoning effort instructions in system messages (Python 219-222):
        // REASONING_INSTRUCTIONS.get(effort) - the effective effort is always
        // one of the four keys, but keep the `.get` shape.
        let effort_instructions = SUPPORTED_REASONING_EFFORTS
            .contains(&reasoning_effort)
            .then(|| format!("Reasoning effort is set to {reasoning_effort}."));
        if let Some(instr) = effort_instructions {
            let mut m = Map::new();
            m.insert("role".to_string(), Value::String("system".to_string()));
            m.insert("content".to_string(), Value::String(instr));
            msgs.insert(0, Value::Object(m));
        }

        // decide where tools go, synthesising a leading system turn if needed
        // (Python 225-233). DEFAULT_TOOL_SYSTEM is "".
        let mut tools_target: Option<usize> = None;
        if !tools_norm.is_empty() {
            if !msgs.is_empty() && role_is(&msgs[0], "system") {
                tools_target = Some(0);
            } else {
                let mut m = Map::new();
                m.insert("role".to_string(), Value::String("system".to_string()));
                m.insert("content".to_string(), Value::String(String::new()));
                msgs.insert(0, Value::Object(m));
                tools_target = Some(0);
            }
        }

        // Python 235-250. The roles passed normalize_messages, so the last
        // arm is the Python "kept here since no harm" raise.
        for (i, m) in msgs.iter().enumerate() {
            let role = role_of(m);
            if role.and_then(Value::as_str) == Some("system") {
                Self::render_system(
                    &mut segs,
                    m,
                    if Some(i) == tools_target {
                        Some(&tools_norm)
                    } else {
                        None
                    },
                )?;
            } else if role.and_then(Value::as_str) == Some("user") {
                Self::render_user(&mut segs, m)?;
            } else if role.and_then(Value::as_str) == Some("assistant") {
                self.render_assistant(&mut segs, m, reasoning_effort == "off")?;
            } else if role.and_then(Value::as_str) == Some("tool") {
                Self::render_tool(&mut segs, m)?;
            } else {
                return Err(err(format!(
                    "unsupported message role: {}, expected {}",
                    role.map_or_else(|| "None".to_string(), py_repr),
                    tuple_repr(&SUPPORTED_ROLES)
                )));
            }
        }

        // Python 252-262: no padding newline after the generation prompt.
        if add_generation_prompt {
            sp(&mut segs, format!("{IM_START}assistant\n"), "gen", false);
            sp(&mut segs, THINK_O.to_string(), "gen", false);
            if reasoning_effort == "off" {
                sp(&mut segs, THINK_C.to_string(), "gen", false);
            }
        }
        Ok(segs)
    }

    /// `_tool_call_id_index` (Python 386-412): opaque call ids to (1-based
    /// rendered position, function name). Duplicate ids keep their first
    /// occurrence; the Python `None` of a missing/null name is `None`.
    fn tool_call_id_index(tool_calls: Option<&Value>) -> HashMap<String, (usize, Option<Value>)> {
        let mut index = HashMap::new();
        // Python 405-406: not a list -> empty index (also None).
        let Value::Array(items) = tool_calls.unwrap_or(&Value::Null) else {
            return index;
        };
        for (i, tool_call) in items.iter().enumerate() {
            // Python 408-409: non-dict entries still advance the position.
            let position = i + 1;
            let Some(tc) = tool_call.as_object() else {
                continue;
            };
            let Some(call_id) = tc.get("id") else {
                continue;
            };
            // Python 400: `if call_id is None: continue` - a JSON null is
            // Python None; every other value keys the index by str().
            if call_id.is_null() {
                continue;
            }
            let key = py_str(call_id);
            if index.contains_key(&key) {
                continue;
            }
            let name = if let Some(f) = tc.get("function").and_then(Value::as_object) {
                f.get("name")
            } else {
                tc.get("name")
            };
            let name = name.filter(|n| !n.is_null()).cloned();
            index.insert(key, (position, name));
        }
        index
    }

    /// `_reorder_tool_results` (Python 413-464). Messages are dicts by the
    /// caller's validation, so the `.get` calls cannot fail here.
    fn reorder_tool_results(messages: &[Value]) -> Vec<Value> {
        let mut out: Vec<Value> = Vec::new();
        let mut id_index = HashMap::new();
        let n = messages.len();
        let mut i = 0usize;
        while i < n {
            let m = &messages[i];
            if role_is(m, "assistant") {
                id_index = Self::tool_call_id_index(obj_get(m, "tool_calls"));
                out.push(m.clone());
                i += 1;
                continue;
            }
            if !role_is(m, "tool") {
                out.push(m.clone());
                i += 1;
                continue;
            }
            // Python 440-451: collect one run of consecutive tool messages.
            let mut run: Vec<(Option<usize>, usize, Option<Value>)> = Vec::new();
            let mut unresolved = false;
            let mut off = 0usize;
            while i < n && role_is(&messages[i], "tool") {
                let tm = &messages[i];
                // Python 443: cid = tm.get("tool_call_id", tm.get("id")) -
                // the inner get is the default, so a present-but-null
                // tool_call_id yields None and the run stays unresolved.
                let cid = obj_get(tm, "tool_call_id").or_else(|| obj_get(tm, "id"));
                let matched = cid
                    .filter(|c| !c.is_null())
                    .and_then(|c| id_index.get(&py_str(c)))
                    .map(|(pos, name)| (*pos, name.clone()));
                match matched {
                    None => {
                        unresolved = true;
                        run.push((None, off, None));
                    }
                    Some((pos, name)) => run.push((Some(pos), off, name)),
                }
                off += 1;
                i += 1;
            }
            if unresolved {
                // Python 452-453: an unmatched run keeps its original order.
                out.extend(messages[i - run.len()..i].iter().cloned());
            } else {
                // Python 454-463: stable sort by (call position, run offset);
                // every entry matched, so every position is Some. `off` is
                // the entry's position inside the original run, Python's
                // `tm` slot of the tuple.
                run.sort_by_key(|(pos, off, _)| (pos.unwrap_or(0), *off));
                let base = i - run.len();
                for (_, off, name) in run {
                    let mut resolved = messages[base + off].clone();
                    // The matched call is authoritative; a `None` name (Python
                    // is not None) sets nothing.
                    if let (Some(name), Some(obj)) = (name, resolved.as_object_mut()) {
                        obj.insert("tool".to_string(), name.clone());
                        if obj.contains_key("name") {
                            obj.insert("name".to_string(), name);
                        }
                    }
                    out.push(resolved);
                }
            }
        }
        out
    }

    /// `_tc_fields` (Python 465-470): `(name, arguments)` of one tool call.
    /// A non-dict `tc` is where Python raises implicitly: `in` on a non-dict,
    /// non-str, non-list value is a `TypeError`, and every fall-through ends in
    /// `.get` on something without attributes (`"function" in` on a str is a
    /// substring check; on a list, an element check).
    fn tc_fields(tc: &Value) -> Result<(Value, Option<&Value>), EncodeError> {
        match tc {
            Value::Object(o) => {
                if let Some(Value::Object(f)) = o.get("function") {
                    let name = f.get("name").cloned().unwrap_or_else(|| Value::String(String::new()));
                    return Ok((name, f.get("arguments")));
                }
                let name = o.get("name").cloned().unwrap_or_else(|| Value::String(String::new()));
                Ok((name, o.get("arguments")))
            }
            Value::String(s) => {
                if s.contains("function") {
                    Err(err("string indices must be integers, not 'str'"))
                } else {
                    Err(err("'str' object has no attribute 'get'"))
                }
            }
            Value::Array(a) => {
                if a.iter().any(|e| e.as_str() == Some("function")) {
                    Err(err("list indices must be integers or slices, not str"))
                } else {
                    Err(err("'list' object has no attribute 'get'"))
                }
            }
            other @ (Value::Null | Value::Bool(_) | Value::Number(_)) => Err(err(format!(
                "argument of type '{}' is not iterable",
                py_typename(other)
            ))),
        }
    }

    /// `_normalize_arguments` (Python 471-507): arguments to an ordered list
    /// of `(key, value)` pairs.
    fn normalize_arguments(&self, arguments: &Value) -> Result<Vec<(String, Value)>, EncodeError> {
        // Python 480-481: None -> [].
        if arguments.is_null() {
            return Ok(Vec::new());
        }
        let parsed;
        let arguments = if let Value::String(s) = arguments {
            // Python 483-490: strip, empty -> [], else json.loads. Python's
            // json.loads accepts NaN, Infinity, -Infinity and overflowing
            // numbers like 1e400, and json.dumps then writes NaN / Infinity.
            // serde_json refuses them, so this port refuses such arguments:
            // a known difference, listed as a follow-up.
            let trimmed = py_strip(s);
            if trimmed.is_empty() {
                return Ok(Vec::new());
            }
            if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
                parsed = v;
                &parsed
            } else {
                {
                    if self.strict_arguments {
                        // Python 488-489: {arguments!r} is still the raw string.
                        return Err(err(format!("tool arguments not valid JSON: {}", py_repr_str(s))));
                    }
                    return Ok(vec![(String::new(), arguments.clone())]);
                }
            }
        } else {
            arguments
        };
        // Python 491-507: the parsed-or-original value is dispatched once; a
        // JSON string that parsed to a str hits the "unsupported type" raise.
        match arguments {
            Value::Object(o) => Ok(o.iter().map(|(k, v)| (k.clone(), v.clone())).collect()),
            Value::Array(items) => {
                let mut pairs: Vec<(String, Value)> = Vec::new();
                for item in items {
                    if let Value::Object(o) = item {
                        pairs.extend(o.iter().map(|(k, v)| (k.clone(), v.clone())));
                    } else if self.strict_arguments {
                        // Python 498-501; the non-strict `continue` is dead
                        // because strict_arguments is always True (Python 98).
                        return Err(err(format!(
                            "list argument element must be dict, got {}",
                            py_repr(item)
                        )));
                    }
                }
                Ok(pairs)
            }
            other @ (Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_)) => {
                if self.strict_arguments {
                    // Python 504-506: {type(arguments)} prints <class '...'>.
                    Err(err(format!(
                        "unsupported arguments type: <class '{}'>",
                        py_typename(other)
                    )))
                } else {
                    Ok(vec![(String::new(), other.clone())])
                }
            }
        }
    }

    /// `_as_text` (Python 508-512).
    fn as_text(v: &Value) -> String {
        match v {
            Value::String(s) => s.clone(),
            other @ (Value::Null | Value::Bool(_) | Value::Number(_) | Value::Array(_) | Value::Object(_)) => {
                py_json_dumps(other)
            }
        }
    }

    /// `_reasoning_to_text` (Python 514-540). A text part's `text` that is
    /// not a str joins into `"".join`'s `TypeError` at Python 539 - even a
    /// falsy one like 0 - so any non-str is an error here.
    fn reasoning_to_text(reasoning: Option<&Value>) -> Result<String, EncodeError> {
        // Python 526-527: None (a JSON null included) -> "".
        let Some(reasoning) = reasoning.filter(|r| !r.is_null()) else {
            return Ok(String::new());
        };
        match reasoning {
            Value::String(s) => Ok(s.clone()), // Python 528-529
            Value::Array(parts) => {
                let mut out = String::new();
                for part in parts {
                    match part {
                        Value::String(s) => out.push_str(s),
                        Value::Object(o) => {
                            // Python 533-535: part.get("type") in (None, "text").
                            if o.get("type").is_none_or(|t| t.is_null() || t == "text") {
                                match o.get("text") {
                                    None => {} // part.get("text", "")
                                    Some(Value::String(s)) => out.push_str(s),
                                    // Python 539: "".join raises a TypeError on
                                    // any non-str element, falsy ones included.
                                    Some(other) => {
                                        return Err(err(format!(
                                            "sequence item: expected str instance, {} found",
                                            py_typename(other)
                                        )))
                                    }
                                }
                            } else {
                                // Python 536-537: stringified defensively as data.
                                out.push_str(&Self::as_text(part));
                            }
                        }
                        // Python 536-537: stringified defensively as data.
                        other @ (Value::Null | Value::Bool(_) | Value::Number(_) | Value::Array(_)) => {
                            out.push_str(&Self::as_text(other));
                        }
                    }
                }
                Ok(out)
            }
            other @ (Value::Null | Value::Bool(_) | Value::Number(_) | Value::Object(_)) => Ok(Self::as_text(other)), // Python 540
        }
    }

    /// `_tool_call_segments` (Python 356-385). The body stays one data
    /// segment on purpose (see the Python comment): splitting `<function=`
    /// from the name would move BPE boundaries.
    fn tool_call_segments(&self, tc: &Value, trainable: bool) -> Result<Vec<Segment>, EncodeError> {
        let (name, arguments) = Self::tc_fields(tc)?;
        let pairs = self.normalize_arguments(arguments.unwrap_or(&Value::Null))?;
        // name goes into `"".join(body)` at Python 382 unstringified: a
        // non-str name is a TypeError, and even a falsy one (None, 0).
        let Some(name) = name.as_str() else {
            return Err(err(format!(
                "sequence item 1: expected str instance, {} found",
                py_typename(&name)
            )));
        };
        let mut body = String::new();
        body.push_str("<function=");
        body.push_str(name);
        body.push_str(">\n");
        for (k, v) in &pairs {
            // _as_text of a key (always a str) is the key itself.
            body.push_str("<parameter=");
            body.push_str(&Self::as_text(&Value::String(k.clone())));
            body.push_str(">\n");
            body.push_str(&Self::as_text(v));
            body.push_str("\n</parameter");
            body.push_str(">\n");
        }
        body.push_str("</function>\n");
        Ok(vec![
            Segment {
                text: format!("{TOOL_CALL_O}\n"),
                allow_special: true,
                trainable,
                tag: "tc/open".to_string(),
            },
            Segment {
                text: body,
                allow_special: false,
                trainable,
                tag: "tc/body".to_string(),
            },
            Segment {
                text: TOOL_CALL_C.to_string(),
                allow_special: true,
                trainable,
                tag: "tc/close".to_string(),
            },
        ])
    }

    /// `_render_system` (Python 270-283).
    fn render_system(segs: &mut Vec<Segment>, m: &Value, tools_norm: Option<&[Value]>) -> Result<(), EncodeError> {
        sp(segs, format!("{IM_START}system\n"), "sys/role", false);
        let mut content_segs: Vec<Segment> = Vec::new();
        Self::render_content(&mut content_segs, obj_get(m, "content"), "sys/content", false)?;
        let any_text = content_segs.iter().any(|s| !s.text.is_empty());
        segs.extend(content_segs);
        if let Some(tools) = tools_norm.filter(|t| !t.is_empty()) {
            // Zero-text cache anchors must not introduce a separator.
            if any_text {
                sp(segs, "\n\n".to_string(), "sys/sep", false);
            }
            Self::render_tools_block(segs, tools);
        }
        sp(segs, format!("{IM_END}\n"), "sys/role", false);
        Ok(())
    }

    /// `_render_user` (Python 285-289).
    fn render_user(segs: &mut Vec<Segment>, m: &Value) -> Result<(), EncodeError> {
        sp(segs, format!("{IM_START}user\n"), "user/role", false);
        Self::render_content(segs, obj_get(m, "content"), "user/content", false)?;
        sp(segs, format!("{IM_END}\n"), "user/role", false);
        Ok(())
    }

    /// `_render_tool` (Python 291-297): association ids and legacy
    /// `<tool_response>` wrappers are not rendered.
    fn render_tool(segs: &mut Vec<Segment>, m: &Value) -> Result<(), EncodeError> {
        sp(segs, format!("{IM_START}tool\n"), "tool/role", false);
        Self::render_content(segs, obj_get(m, "content"), "tool/content", false)?;
        sp(segs, format!("\n{IM_END}\n"), "tool/role", false);
        Ok(())
    }

    /// `_render_assistant` (Python 299-355).
    fn render_assistant(&self, segs: &mut Vec<Segment>, m: &Value, thinking_off: bool) -> Result<(), EncodeError> {
        sp(segs, format!("{IM_START}assistant\n"), "asst/role", false);
        let content = obj_get(m, "content");
        let reasoning = obj_get(m, "reasoning_content");
        // Python 304: `tool_calls = m.get("tool_calls") or []` - falsy values
        // (None, "", 0, {}, []) become []; a truthy non-list iterates (dict
        // keys, str chars) and every element fails `tc_fields`; other types
        // fail the for loop itself.
        let empty: Vec<Value> = Vec::new();
        let tool_calls: Vec<Value> = match obj_get(m, "tool_calls") {
            None => empty,
            Some(Value::Array(a)) => a.clone(),
            Some(other) if !is_truthy(other) => empty,
            Some(Value::Object(o)) => o.keys().map(|k| Value::String(k.clone())).collect(),
            Some(Value::String(s)) => s.chars().map(|c| Value::String(c.to_string())).collect(),
            Some(other) => return Err(err(format!("'{}' object is not iterable", py_typename(other)))),
        };

        // render the content block (text and/or images) into its own segment
        // list (Python 307-309).
        let mut content_block: Vec<Segment> = Vec::new();
        Self::render_content(&mut content_block, content, "asst/content", true)?;

        // Canonicalize only the outer data-text boundaries of the content
        // field (Python 318-326): lstrip the first non-empty data segment,
        // rstrip the last - each with the Python's whole strip set
        // (`py_is_space`), one side only - stopping at media/control
        // segments.
        for segment in &mut content_block {
            if segment.text.is_empty() {
                continue;
            }
            if segment.allow_special {
                break;
            }
            segment.text = segment.text.trim_start_matches(py_is_space).to_string();
            if !segment.text.is_empty() {
                break;
            }
        }
        for segment in content_block.iter_mut().rev() {
            if segment.text.is_empty() {
                continue;
            }
            if segment.allow_special {
                break;
            }
            segment.text = segment.text.trim_end_matches(py_is_space).to_string();
            if !segment.text.is_empty() {
                break;
            }
        }

        // Every historical assistant turn has exactly one tight think block
        // (Python 328-342).
        let reasoning_text = py_strip(&Self::reasoning_to_text(reasoning)?).to_string();
        let think_c_trainable = !(thinking_off && reasoning_text.is_empty());
        sp(segs, THINK_O.to_string(), "asst/think", false);
        dt(segs, reasoning_text, "asst/think", true);
        sp(segs, THINK_C.to_string(), "asst/think", think_c_trainable);

        // Python 344-348.
        if !content_block.is_empty() {
            segs.extend(content_block);
        }
        for tc in &tool_calls {
            segs.extend(self.tool_call_segments(tc, true)?);
        }

        sp(segs, IM_END.to_string(), "asst/role", true);
        sp(segs, "\n".to_string(), "asst/role", false);
        Ok(())
    }

    /// `_render_tools_block` (Python 541-572).
    fn render_tools_block(segs: &mut Vec<Segment>, tools_norm: &[Value]) {
        sp(
            segs,
            "# Tools\n\n\
             You may call one or more functions to assist with the user query.\n\n\
             You are provided with function signatures within <tools></tools> XML tags:\n\
             <tools>\n"
                .to_string(),
            "tools/prose",
            false,
        );
        for t in tools_norm {
            dt(segs, py_json_dumps(t), "tools/schema", false);
            sp(segs, "\n".to_string(), "tools/sep", false);
        }
        sp(
            segs,
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n".to_string(),
            "tools/prose2",
            false,
        );
        sp(segs, format!("{TOOL_CALL_O}\n"), "tools/ex", false);
        dt(
            segs,
            "<function={function-name}>\n<parameter={parameter-name}>\n\
             {parameter-value}\n</parameter"
                .to_string()
                + ">\n</function>\n",
            "tools/ex",
            false,
        );
        sp(segs, TOOL_CALL_C.to_string(), "tools/ex", false);
    }

    /// `_normalize_tools` (Python 573-588).
    fn normalize_tools(tools: Option<&Value>) -> Result<Vec<Value>, EncodeError> {
        // Python 575-576: `if not tools: return []` - None, [] and "" too.
        let iterated: Vec<Value> = match tools {
            None => return Ok(Vec::new()),
            Some(Value::Array(a)) => a.clone(),
            Some(other) if !is_truthy(other) => return Ok(Vec::new()),
            Some(Value::Object(o)) => o.keys().map(|k| Value::String(k.clone())).collect(),
            Some(Value::String(s)) => s.chars().map(|c| Value::String(c.to_string())).collect(),
            Some(other) => {
                return Err(err(format!("'{}' object is not iterable", py_typename(other))));
            }
        };
        let mut out = Vec::new();
        for t in iterated {
            match t {
                // Python 578-585.
                Value::Object(ref o)
                    if o.get("type").and_then(Value::as_str) == Some("function") && o.contains_key("function") =>
                {
                    out.push(t);
                }
                Value::Object(ref o) if o.contains_key("function") => {
                    let mut wrapped = Map::new();
                    wrapped.insert("type".to_string(), Value::String("function".to_string()));
                    wrapped.insert(
                        "function".to_string(),
                        o.get("function").cloned().unwrap_or(Value::Null),
                    );
                    out.push(Value::Object(wrapped));
                }
                Value::Object(_) => {
                    // bare function schema
                    let mut wrapped = Map::new();
                    wrapped.insert("type".to_string(), Value::String("function".to_string()));
                    wrapped.insert("function".to_string(), t.clone());
                    out.push(Value::Object(wrapped));
                }
                other @ (Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) | Value::Array(_)) => {
                    return Err(err(format!("unsupported tool spec: {}", py_repr(&other))));
                }
            }
        }
        Ok(out)
    }

    /// `_render_content` (Python 589-618): text plus multimodal passthrough.
    fn render_content(
        segs: &mut Vec<Segment>,
        content: Option<&Value>,
        tag: &str,
        trainable: bool,
    ) -> Result<(), EncodeError> {
        let Some(content) = content.filter(|c| !c.is_null()) else {
            return Ok(()); // Python 590-591: None (a JSON null included) -> nothing
        };
        match content {
            Value::String(s) => {
                dt(segs, s.clone(), tag, trainable);
                Ok(())
            }
            Value::Array(parts) => {
                for part in parts {
                    match part {
                        Value::String(s) => dt(segs, s.clone(), tag, trainable),
                        Value::Object(o) => {
                            let ptype = o.get("type");
                            let ptype_str = ptype.and_then(Value::as_str);
                            if ptype_str == Some("text") {
                                // Python 601: `part.get("text", "")`. A non-str
                                // text flows into a data segment; Python only
                                // fails at render_spans' "".join, and only for
                                // truthy ones (falsy are skipped by `_dt`'s
                                // `if not text`), so fail eagerly here.
                                match o.get("text") {
                                    None | Some(Value::String(_) | Value::Null) => {
                                        let text = o.get("text").and_then(Value::as_str).unwrap_or_default();
                                        dt(segs, text.to_string(), tag, trainable);
                                    }
                                    Some(other) => {
                                        if is_truthy(other) {
                                            return Err(err(format!(
                                                "sequence item: expected str instance, {} found",
                                                py_typename(other)
                                            )));
                                        }
                                    }
                                }
                            } else if ptype_str.is_some_and(|t| t == "image" || t == "image_url") {
                                sp(
                                    segs,
                                    format!("{VISION_START}{IMAGE_PAD}{VISION_END}"),
                                    &format!("{tag}/image"),
                                    false,
                                );
                            } else if ptype_str.is_some_and(|t| t == "video" || t == "video_url") {
                                sp(
                                    segs,
                                    format!("{VISION_START}{VIDEO_PAD}{VISION_END}"),
                                    &format!("{tag}/video"),
                                    false,
                                );
                            } else if ptype_str.is_some_and(|t| t == "audio" || t == "audio_url") {
                                sp(
                                    segs,
                                    format!("{AUDIO_START}{AUDIO_PAD}{AUDIO_END}"),
                                    &format!("{tag}/audio"),
                                    false,
                                );
                            } else {
                                // Python 613-615: unknown part type raises.
                                return Err(err(format!(
                                    "unsupported content part type: {}",
                                    ptype.map_or_else(|| "None".to_string(), py_repr)
                                )));
                            }
                        }
                        // Python 597: part.get("type") on a non-dict is an
                        // AttributeError.
                        other @ (Value::Null | Value::Bool(_) | Value::Number(_) | Value::Array(_)) => {
                            return Err(err(format!("'{}' object has no attribute 'get'", py_typename(other))))
                        }
                    }
                }
                Ok(())
            }
            // Python 618: any other content is stringified as data.
            other @ (Value::Null | Value::Bool(_) | Value::Number(_) | Value::Object(_)) => {
                dt(segs, Self::as_text(other), tag, trainable);
                Ok(())
            }
        }
    }
}

/// `m.get(key)` on a validated message dict.
fn obj_get<'a>(m: &'a Value, key: &str) -> Option<&'a Value> {
    m.as_object().and_then(|o| o.get(key))
}

/// `_sp`: scaffolding, special tokens recognized (Python 256-263); an empty
/// text is skipped. `trainable` is Python's keyword default at the call site.
fn sp(segs: &mut Vec<Segment>, text: String, tag: &str, trainable: bool) {
    if text.is_empty() {
        return;
    }
    segs.push(Segment {
        text,
        allow_special: true,
        trainable,
        tag: tag.to_string(),
    });
}

/// `_dt`: data, special tokens NOT recognized -> anti-injection (Python
/// 265-271); an empty text is skipped.
fn dt(segs: &mut Vec<Segment>, text: String, tag: &str, trainable: bool) {
    if text.is_empty() {
        return;
    }
    segs.push(Segment {
        text,
        allow_special: false,
        trainable,
        tag: tag.to_string(),
    });
}

/// `Qwen4ChatEncoder.encode`. `messages` is a JSON array (any element may be
/// any JSON value, as Python takes whatever the request holds), and `tools`
/// is None for Python None.
///
/// # Errors
///
/// [`EncodeError`] for every `ValueError`, `TypeError`, `KeyError` or
/// `AttributeError` the Python raises.
pub fn encode(messages: &Value, tools: Option<&Value>, opts: &EncodeOptions) -> Result<Vec<Segment>, EncodeError> {
    // The Python deep-copies the request list and iterates it: a non-list is
    // a TypeError there ("for m in msgs").
    let msgs = messages
        .as_array()
        .ok_or_else(|| err(format!("'{}' object is not iterable", py_typename(messages))))?;
    Qwen4Encoder::new().encode(
        msgs.clone(),
        tools,
        opts.add_generation_prompt,
        opts.enable_thinking,
        opts.reasoning_effort.as_deref(),
        opts.preserve_thinking,
    )
}

/// Output of `Qwen4Template.render_spans`: the joined prompt, the byte spans
/// of the data segments and the cut offsets between segments. Python's
/// offsets are code points; these are UTF-8 BYTE offsets into `prompt`.
#[derive(Debug)]
pub struct Rendered {
    pub prompt: String,
    pub plain: Vec<(usize, usize)>,
    pub cuts: Vec<usize>,
}

/// `Qwen4Template.render_spans` (qwen4.py 35-58). The `frontend.TextParts`
/// branch at qwen4.py:41-42 cannot apply: the input is plain JSON, and the
/// comprehension only reads `m["content"]`/`m.get`.
///
/// # Errors
///
/// [`EncodeError`] for every `ValueError`, `TypeError`, `KeyError` or
/// `AttributeError` raised inside the Python's try (qwen4.py:46-47 catches
/// exactly those). Also refused here, as a deliberate choice: a non-list
/// `messages`, a non-dict message and a truthy non-str text part. In Python
/// those fail OUTSIDE the try (qwen4.py:41-58: the comprehension before it,
/// the segment loop after it), so Python answers them with an uncaught
/// error rather than a request refusal.
pub fn render_spans(messages: &Value, tools: Option<&Value>, opts: &EncodeOptions) -> Result<Rendered, EncodeError> {
    // qwen4.py:41 iterates messages and calls m.get on every element before
    // encode is reached.
    let arr = messages
        .as_array()
        .ok_or_else(|| err(format!("'{}' object is not iterable", py_typename(messages))))?;
    for m in arr {
        if !m.is_object() {
            return Err(err(format!("'{}' object has no attribute 'get'", py_typename(m))));
        }
    }
    let segments = encode(messages, tools, opts)?;
    // qwen4.py:48-58: empty segments contribute nothing (no text, no cut).
    let mut prompt = String::new();
    let mut plain: Vec<(usize, usize)> = Vec::new();
    let mut cuts: Vec<usize> = Vec::new();
    let mut at = 0usize;
    for seg in &segments {
        if seg.text.is_empty() {
            continue;
        }
        if !seg.allow_special {
            plain.push((at, at + seg.text.len()));
        }
        prompt.push_str(&seg.text);
        at += seg.text.len();
        cuts.push(at);
    }
    cuts.pop(); // Python's cuts[:-1]
    Ok(Rendered { prompt, plain, cuts })
}

#[cfg(test)]
mod tests {
    use super::py_json_dumps;
    use serde_json::{json, Map, Value};

    #[test]
    fn py_json_dumps_nested_and_ordered() {
        // Key order of the request is kept, separators are ", " and ": ".
        let mut outer = Map::new();
        outer.insert("z".to_string(), json!([1, {"b": 2, "a": [true, null]}]));
        outer.insert("a".to_string(), json!({}));
        assert_eq!(
            py_json_dumps(&Value::Object(outer)),
            r#"{"z": [1, {"b": 2, "a": [true, null]}], "a": {}}"#
        );
    }

    #[test]
    fn py_json_dumps_non_ascii_is_raw() {
        assert_eq!(py_json_dumps(&json!({"d": "東京, ok\n"})), "{\"d\": \"東京, ok\\n\"}");
    }

    #[test]
    fn py_json_dumps_control_chars() {
        // \b \f \t \n \r have short escapes; other chars < U+0020 use
        // lowercase \u00xx.
        assert_eq!(py_json_dumps(&json!("a\u{8}\u{c}\u{1b}b")), "\"a\\b\\f\\u001bb\"");
    }

    #[test]
    fn py_json_dumps_numbers() {
        // 1e-05 as Python writes it, 2.0 keeps its .0, ints stay ints.
        assert_eq!(py_json_dumps(&json!(1e-05)), "1e-05");
        assert_eq!(py_json_dumps(&json!(2.0)), "2.0");
        assert_eq!(py_json_dumps(&json!(u64::MAX)), "18446744073709551615");
        assert_eq!(py_json_dumps(&json!(-3)), "-3");
    }
}
