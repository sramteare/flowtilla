//! The Qwen4 dialect of BASALT's output parser: the control-token marks of
//! `serve/models/qwen4.py:18-20` (whose characters come from
//! `serve/frontend.py:258-265`), `_as_text` (61-75), `_event_text` (78-85),
//! `Qwen4Parser` (88-106) and the model's `effort_level` (129-133).
//!
//! The parser itself is [`flowtilla_models::parse::OutputParser`], configured through
//! [`ParserConfig`]; this module only swaps the class attributes to marks and
//! puts every event's text back through [`as_text`], so a control token the
//! reply holds as (escaped) text reads as its tag's text.

use std::fmt::Write as _;

use serde_json::{Map, Value};

use flowtilla_engine::shaping::{PState, ShapeParser};
use flowtilla_models::parse::{Event, OutputParser, ParserConfig, ParserState};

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

/// Python `Qwen4.video_max_tokens` (basalt @ 0db0a4faa `serve/models/qwen4.py:117`):
/// the video processor's own budget (`video_preprocessor_config.json`'s
/// `longest_edge`), the dialect's word in the resolution chain
/// `video.rs::video_max_tokens` (server option, then this, then 8192).
pub const VIDEO_MAX_TOKENS: i64 = 12288;

/// Python `Qwen4.video_text` (basalt @ 0db0a4faa `serve/models/qwen4.py:122-124`):
/// Qwen4's processor replaces only the marker's pad, so the template's own
/// `<|vision_start|>` and `<|vision_end|>` stay around the groups the parent
/// (`serve/models/qwen.py:33-36`) writes.
#[must_use]
pub fn video_text(times: &[f64], rows: usize) -> String {
    format!(
        "<|vision_start|>{}<|vision_end|>",
        flowtilla_models::qwen_dialect::video_text(times, rows)
    )
}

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

    /// The parser's state, passed through: Python's `self.state`
    /// (`BASALT/serve/frontend.py:1469`).
    #[must_use]
    pub fn state(&self) -> ParserState {
        self.inner.state()
    }

    /// The `buf` property's getter, passed through. It keeps `&mut self`
    /// only because `OutputParser::buf` takes it: reading the buffer
    /// materializes the buffered call parts into it, as Python's property
    /// does.
    pub fn buf(&mut self) -> &str {
        self.inner.buf()
    }

    /// The code tracker's current, unfinished line, passed through: Python
    /// `self.line` of the `CodeTracker` mixin,
    /// `BASALT/serve/frontend.py:1334`.
    #[must_use]
    pub fn code_line(&self) -> &str {
        self.inner.code_line()
    }

    /// The unescaped double quotes on the finished lines, passed through:
    /// Python `self.dquotes` of the `CodeTracker` mixin,
    /// `BASALT/serve/frontend.py:1337`.
    #[must_use]
    pub fn code_dquotes(&self) -> usize {
        self.inner.code_dquotes()
    }

    /// The answer so far ends just inside a quote the model opened, passed
    /// through: Python `ends_in_a_quote(parser)`
    /// (`BASALT/serve/frontend.py:1444`).
    #[must_use]
    pub fn ends_in_a_quote(&self) -> bool {
        self.inner.ends_in_a_quote()
    }
}

impl ShapeParser for Qwen4Parser {
    fn feed(&mut self, delta: &str, final_: bool) -> Vec<Event> {
        Qwen4Parser::feed(self, delta, final_)
    }

    fn finish(&mut self) -> Vec<Event> {
        Qwen4Parser::finish(self)
    }

    fn state(&self) -> PState {
        match Qwen4Parser::state(self) {
            ParserState::Reasoning => PState::Reasoning,
            ParserState::Content => PState::Content,
            ParserState::Call => PState::Call,
        }
    }

    fn buf(&mut self) -> &str {
        Qwen4Parser::buf(self)
    }

    fn ends_in_a_quote(&self) -> bool {
        Qwen4Parser::ends_in_a_quote(self)
    }
}

pub use flowtilla_models::effort::EffortInput;

/// Python `effort_level` (qwen4.py:129-133): `max` and `xhigh` become `xhigh`, `high` and `medium` become `high`, `low` stays `low`, any other string is returned unchanged; non-string levels go through [`flowtilla_models::dialect_base::effort_not_text`].
///
/// # Errors
///
/// Non-string levels: [`flowtilla_models::dialect_base::effort_not_text`].
pub fn effort_level(level: &EffortInput) -> Result<String, String> {
    match level {
        EffortInput::Null | EffortInput::Int(_) => flowtilla_models::dialect_base::effort_not_text(level),
        EffortInput::Str(s) => Ok(match s.as_str() {
            "max" | "xhigh" => "xhigh",
            "high" | "medium" => "high",
            "low" => "low",
            other => other,
        }
        .to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effort_level_null_is_empty_string() {
        assert_eq!(effort_level(&EffortInput::Null), Ok(String::new()));
    }
}
