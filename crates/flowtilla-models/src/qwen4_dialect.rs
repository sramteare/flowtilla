//! The Qwen4 dialect of BASALT's output parser: the control-token marks of
//! `serve/models/qwen4.py:18-20` (whose characters come from
//! `serve/frontend.py:258-265`), `_as_text` (61-75), `_event_text` (78-85),
//! `Qwen4Parser` (88-106) and the model's `effort_level` (129-133).
//!
//! The parser itself is [`crate::parse::OutputParser`], configured through
//! [`ParserConfig`]; this module only swaps the class attributes to marks and
//! puts every event's text back through [`as_text`], so a control token the
//! reply holds as (escaped) text reads as its tag's text.

use std::fmt::Write as _;

use serde_json::{Map, Value};

use crate::parse::{Event, OutputParser, ParserConfig};

/// The mark of `<think>`: `frontend.py:258` (`THINK_TAGS`).
pub const THINK_OPEN_MARK: char = '\u{F0E01}';
/// The mark of `</think>`: `frontend.py:258` (`THINK_TAGS`).
pub const THINK_CLOSE_MARK: char = '\u{F0E02}';
/// The mark of `</tool_call>`: `frontend.py:263` (`TOOL_LITERAL_TAGS`).
pub const TOOL_CALL_CLOSE_MARK: char = '\u{F0E07}';
/// The mark of `<tool_call>`: `frontend.py:263` (`TOOL_LITERAL_TAGS`).
pub const TOOL_CALL_OPEN_MARK: char = '\u{F0E08}';

/// Python `MARKED` (qwen4.py:18): the tags of the controls the Detokenizer
/// hands this model's parser, in the dict order `MARK` and `TAG_OF` inherit.
pub const MARKED: [(&str, char); 4] = [
    ("<think>", THINK_OPEN_MARK),
    ("</think>", THINK_CLOSE_MARK),
    ("<tool_call>", TOOL_CALL_OPEN_MARK),
    ("</tool_call>", TOOL_CALL_CLOSE_MARK),
];

/// Python `MARK` (qwen4.py:19) as a lookup: a tag's mark, `None` for a tag
/// the dialect does not mark.
#[must_use]
pub fn mark(tag: &str) -> Option<char> {
    MARKED.iter().find(|(t, _)| *t == tag).map(|&(_, m)| m)
}

/// Python `TAG_OF` (qwen4.py:20) as a lookup in the same (`MARKED`) order: a
/// mark's tag, `None` for any other character.
#[must_use]
pub fn tag_of(mark: char) -> Option<&'static str> {
    MARKED.iter().find(|(_, m)| *m == mark).map(|&(t, _)| t)
}

/// `json.dumps(mark)[1:-1]` for one character with Python's default
/// `ensure_ascii=True`: its UTF-16 units as lowercase `\uXXXX` escapes
/// (astral characters as a surrogate pair), computed from the units.
fn escaped_form(mark: char) -> String {
    let mut out = String::new();
    let mut units = [0u16; 2];
    for unit in mark.encode_utf16(&mut units) {
        let _ = write!(out, "\\u{unit:04x}");
    }
    out
}

/// Python `_as_text` (qwen4.py:61-75): a string, or the JSON of one, with
/// each mark back as its tag's text - the mark itself, and the mark's
/// JSON-escaped form, per tag in `MARKED` order. A map's keys and values are
/// both converted, a list's items; any other value stays as it is.
#[must_use]
pub fn as_text(v: &Value) -> Value {
    match v {
        Value::String(s) => Value::String(as_text_str(s)),
        Value::Object(map) => {
            let mut out = Map::with_capacity(map.len());
            for (k, x) in map {
                out.insert(as_text_str(k), as_text(x));
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(as_text).collect()),
        Value::Null | Value::Bool(_) | Value::Number(_) => v.clone(),
    }
}

/// `_as_text` on a plain string: the same replacements in the same order
/// (qwen4.py:63-70).
#[must_use]
pub fn as_text_str(s: &str) -> String {
    let mut v = s.to_string();
    for (tag, m) in MARKED {
        let mark = m.to_string();
        if v.contains(mark.as_str()) {
            v = v.replace(mark.as_str(), tag);
        }
        let escaped = escaped_form(m);
        if v.contains(escaped.as_str()) {
            v = v.replace(escaped.as_str(), tag);
        }
    }
    v
}

/// Python `_event_text` (qwen4.py:78-85): the event as the client reads it -
/// the call's name and arguments, and the text, through `as_text`.
fn event_text(mut e: Event) -> Event {
    if let Some(call) = &mut e.call {
        call.name = as_text_str(&call.name);
        call.arguments = as_text(&call.arguments);
    }
    if !e.text.is_empty() {
        e.text = as_text_str(&e.text);
    }
    e
}

/// Python `Qwen4Parser` (qwen4.py:88-106): the `OutputParser` with the marks
/// of `</think>`, `<tool_call>` and `</tool_call>` as its tags
/// (`trim_newlines = False`, `by_id = True`), every event put back through
/// `_event_text`.
#[derive(Debug, Clone)]
pub struct Qwen4Parser {
    inner: OutputParser,
}

impl Qwen4Parser {
    /// `Qwen4Parser(thinking=..., tools=..., stream_tools=...)` as the model
    /// class builds it (qwen4.py:126-127), with the class attributes of
    /// qwen4.py:98-100.
    #[must_use]
    pub fn new(thinking: bool, tools: Option<&Value>, stream_tools: bool) -> Self {
        let config = ParserConfig {
            trim_newlines: false,
            by_id: true,
            think_close: mark("</think>").map_or(String::new(), String::from),
            call_open: mark("<tool_call>").map_or(String::new(), String::from),
            call_close: mark("</tool_call>").map_or(String::new(), String::from),
        };
        Self {
            inner: OutputParser::with_config(config, thinking, tools, stream_tools),
        }
    }

    /// Python `feed` (qwen4.py:102-103).
    pub fn feed(&mut self, delta: &str, final_: bool) -> Vec<Event> {
        self.inner.feed(delta, final_).into_iter().map(event_text).collect()
    }

    /// Python `finish` (qwen4.py:105-106).
    pub fn finish(&mut self) -> Vec<Event> {
        self.inner.finish().into_iter().map(event_text).collect()
    }

    /// The `buf` property's setter, passed through: it returns no events.
    pub fn set_buf(&mut self, value: String) {
        self.inner.set_buf(value);
    }
}

/// The `level` argument of Python's `effort_level` (qwen4.py:129): what the
/// frontend holds - an `int`, which the encoder rejects, or a string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EffortInput {
    /// A Python `int`.
    Int(i64),
    /// A Python `str`.
    Str(String),
}

/// Python `effort_level` (qwen4.py:129-133): the frontend's level as the
/// encoder takes it - it knows xhigh, high and low, so medium is high, its
/// default; an int is what Python's `ValueError` rejects, and any other
/// string is returned unchanged.
///
/// # Errors
///
/// Python's `ValueError` message for an int:
/// `f"unknown reasoning effort {level!r}: use none, low, medium, high or max"`,
/// whose `{level!r}` of an int is its decimal.
pub fn effort_level(level: &EffortInput) -> Result<String, String> {
    match level {
        EffortInput::Int(n) => Err(format!(
            "unknown reasoning effort {n}: use none, low, medium, high or max"
        )),
        EffortInput::Str(s) => Ok(match s.as_str() {
            "max" | "xhigh" => "xhigh",
            "high" | "medium" => "high",
            "low" => "low",
            other => other,
        }
        .to_string()),
    }
}
