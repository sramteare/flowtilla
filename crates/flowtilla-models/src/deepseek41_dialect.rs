//! The DeepSeek-V4.1 dialect of BASALT: the `DeepSeek41` class of
//! `serve/models/deepseek41.py` (basalt @ 0db0a4faa) - the DSML call
//! constants, the class attributes, the pure functions, the encoder
//! template ([`DeepseekTemplate`]) and the output parser of the dialect.
//!
//! Every citation is to basalt @ 0db0a4faa.

use serde_json::{json, Map, Value};

use crate::deepseek41_encoding::{encode_messages, EncodeError, EncodeOptions, Mode};
use crate::deepseek41_tools::to_json;
use crate::parse::{Event, EventKind, ParserState, ToolCall};
use crate::qwen_dialect::Caps;

// ---------------------------------------------------------------- class attributes

/// Python `DeepSeek41.name` (basalt @ 0db0a4faa `serve/models/deepseek41.py:238`).
pub const NAME: &str = "deepseek41";

/// Python `EOS` (basalt @ 0db0a4faa `serve/models/deepseek41.py:18`): the
/// encoder's end-of-sentence token, `enc.eos_token`.
pub const EOS: &str = crate::deepseek41_encoding::EOS_TOKEN;

/// Python `THINK_END` (basalt @ 0db0a4faa `serve/models/deepseek41.py:19`):
/// the encoder's thinking-end token, `enc.thinking_end_token`.
pub const THINK_END: &str = crate::deepseek41_encoding::THINKING_END_TOKEN;

/// Python `CALLS_START` (basalt @ 0db0a4faa `serve/models/deepseek41.py:20`):
/// `<` + the DSML token + the encoder's `calls` block name + `>`.
pub const CALLS_START: &str = concat!("<", "｜DSML｜", " calls", ">");

/// Python `CALLS_END` (basalt @ 0db0a4faa `serve/models/deepseek41.py:21`).
pub const CALLS_END: &str = concat!("</", "｜DSML｜", " calls", ">");

/// Python `INVOKE_START` (basalt @ 0db0a4faa `serve/models/deepseek41.py:22`).
pub const INVOKE_START: &str = concat!("<", "｜DSML｜", " invoke");

/// Python `INVOKE_END` (basalt @ 0db0a4faa `serve/models/deepseek41.py:23`).
pub const INVOKE_END: &str = concat!("</", "｜DSML｜", " invoke", ">");

/// Python `PARAM_START` (basalt @ 0db0a4faa `serve/models/deepseek41.py:24`).
pub const PARAM_START: &str = concat!("<", "｜DSML｜", " parameter");

/// Python `PARAM_END` (basalt @ 0db0a4faa `serve/models/deepseek41.py:25`).
pub const PARAM_END: &str = concat!("</", "｜DSML｜", " parameter", ">");

/// Python `CALLS_GAP` (basalt @ 0db0a4faa `serve/models/deepseek41.py:26`):
/// the blank line between the answer and the call block.
pub const CALLS_GAP: &str = "\n\n";

/// Python `INVOKE_PREFIX` (basalt @ 0db0a4faa `serve/models/deepseek41.py:29`):
/// `INVOKE_START` plus ` name="`, the text a held-back invoke head starts with.
pub const INVOKE_PREFIX: &str = concat!("<", "｜DSML｜", " invoke", " name=\"");

/// Python `PARAM_PREFIX` (basalt @ 0db0a4faa `serve/models/deepseek41.py:30`):
/// `PARAM_START` plus ` name="`.
pub const PARAM_PREFIX: &str = concat!("<", "｜DSML｜", " parameter", " name=\"");

/// Python `DSML_MARK` (basalt @ 0db0a4faa `serve/models/deepseek41.py:31`):
/// the private-use mark that stands for the DSML marker while a message renders.
pub const DSML_MARK: char = '\u{F2000}';

/// Python `EFFORTS` (basalt @ 0db0a4faa `serve/models/deepseek41.py:34`): the
/// frontend's reasoning levels as the encoder's scale; `medium` maps to
/// `None`, the encoder's default (its `high`).
pub const EFFORTS: [(&str, Option<&str>); 4] = [
    ("low", Some("low")),
    ("medium", None),
    ("high", Some("high")),
    ("max", Some("max")),
];

/// Python `DeepSeek41.caps` (basalt @ 0db0a4faa
/// `serve/models/deepseek41.py:241-242`), as the `Caps` of
/// [`crate::qwen_dialect`]: DSML tools with several invokes per block,
/// effort 1-100 or low/high/max, a system message, and `drop_thinking`.
pub const CAPS: Caps = Caps {
    supports_tool_calls: true,
    supports_parallel_tool_calls: true,
    supports_reasoning_effort: true,
    supports_system_role: true,
    supports_preserve_reasoning: true,
};

/// Python `DeepSeek41.in_engine_vision` (basalt @ 0db0a4faa
/// `serve/models/deepseek41.py:253`).
pub const IN_ENGINE_VISION: bool = true;

/// Python `DeepSeek41.image_pad` (basalt @ 0db0a4faa
/// `serve/models/deepseek41.py:254`): the encoder's image placeholder.
pub const IMAGE_PAD: &str = crate::deepseek41_encoding::IMAGE_PLACEHOLDER;

/// Python `DeepSeek41.image_start` (basalt @ 0db0a4faa
/// `serve/models/deepseek41.py:255`): the empty string.
pub const IMAGE_START: &str = "";

/// Python `DeepSeek41.stop_texts` (basalt @ 0db0a4faa
/// `serve/models/deepseek41.py:256`): the end-of-sentence token alone.
pub const STOP_TEXTS: [&str; 1] = [EOS];

/// Python `DeepSeek41.reasoning_close` (basalt @ 0db0a4faa
/// `serve/models/deepseek41.py:257`): a newline plus `THINK_END`.
pub const REASONING_CLOSE: &str = "\n</think>";

/// Python `DeepSeek41.forced_call_ends_reply` (basalt @ 0db0a4faa
/// `serve/models/deepseek41.py:258`).
pub const FORCED_CALL_ENDS_REPLY: bool = true;

/// Python `DeepSeek41.nothink_lead` (basalt @ 0db0a4faa
/// `serve/models/deepseek41.py:259`): `CALLS_GAP`.
pub const NOTHINK_LEAD: &str = CALLS_GAP;

// ---------------------------------------------------------------- pure functions

/// The `level` argument of Python's `effort_level` (basalt @ 0db0a4faa
/// `serve/models/deepseek41.py:244-245`): what the frontend holds - `None`,
/// an `int` or a `str`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EffortInput {
    /// Python's `None`.
    Null,
    /// A Python `int`.
    Int(i64),
    /// A Python `str`.
    Str(String),
}

/// Python `DeepSeek41.effort_level` (basalt @ 0db0a4faa
/// `serve/models/deepseek41.py:244-245`): the identity - the frontend's level
/// reaches the encoder unchanged, `None`, `int` or `str` alike.
#[must_use]
pub fn effort_level(level: &EffortInput) -> EffortInput {
    level.clone()
}

/// Python's truthiness of a JSON value, for the `not` of `template_kwargs`:
/// `None`, `False`, `0`, `""`, `[]` and `{}` are false, everything else true.
/// A number is false only when it is zero - Python's `not 0.0` is true, so a
/// float counts by its value, `0.0` being false like `0`.
fn py_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// Python `json.dumps(text)` with its default `ensure_ascii=True`: the text as
/// a quoted JSON string - the seven short escapes, the other control characters
/// as lowercase `\u00xx`, and every character above `~` as `\uXXXX` (astral
/// characters as a surrogate pair). The `finish` path emits a held non-string
/// value this way; `to_json` (`ensure_ascii=False`) would leave it raw.
fn py_json_dumps_ascii(text: &str) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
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
            c if (c as u32) > 0x7e => {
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
    out.push('"');
    out
}

/// Python `str.lstrip()` with no argument: the leading whitespace Python
/// strips. Python counts the separators U+001C..U+001F as whitespace; Rust's
/// `char::is_whitespace` (the Unicode `White_Space` property) does not, so they
/// are added here.
fn py_lstrip(text: &str) -> &str {
    text.trim_start_matches(|c: char| c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}'))
}

/// Python `DeepSeek41.template_kwargs` (basalt @ 0db0a4faa
/// `serve/models/deepseek41.py:247-252`): the frontend's template kwargs as
/// the encoder's template names them - `preserve_reasoning` (keep earlier
/// turns' thinking in the prompt) becomes `drop_thinking`, its negation; a
/// dict without the key is returned unchanged.
///
/// Python's `out.pop` leaves the other keys in order and appends the new one,
/// so the removal is a `shift_remove` (the `serde_json` `preserve_order` feature).
#[must_use]
pub fn template_kwargs(kwargs: &Map<String, Value>) -> Map<String, Value> {
    if !kwargs.contains_key("preserve_reasoning") {
        return kwargs.clone();
    }
    let mut out = kwargs.clone();
    if let Some(value) = out.shift_remove("preserve_reasoning") {
        out.insert("drop_thinking".to_string(), Value::Bool(!py_truthy(&value)));
    }
    out
}

/// Python `DeepSeek41.forced_opening` (basalt @ 0db0a4faa
/// `serve/models/deepseek41.py:271-273`): the text that opens a call to tool
/// `name` (`None` or empty: any tool), for a forced tool choice. The name is
/// spelled out as the frontend holds it, quotes and all.
#[must_use]
pub fn forced_opening(name: Option<&str>) -> String {
    let head = format!("{CALLS_START}\n{INVOKE_START} name=\"");
    match name {
        Some(n) if !n.is_empty() => format!("{head}{n}\">\n"),
        _ => head,
    }
}

/// Python `DeepSeek41.literal_tags` (basalt @ 0db0a4faa
/// `serve/models/deepseek41.py:267-269`): the frontend's literal tags
/// ([`crate::qwen_dialect::literal_tags`], basalt @ 0db0a4faa
/// `serve/frontend.py:271-275`) plus the DSML token mapped to `DSML_MARK`,
/// every tag sorted longest-first by code-point count (Python's stable
/// `sorted`). The dict merge gives a control that IS the DSML token its
/// `DSML_MARK` at its own position.
#[must_use]
pub fn literal_tags(controls: &[&str]) -> Vec<(String, char)> {
    let mut tags = crate::qwen_dialect::literal_tags(controls);
    match tags
        .iter_mut()
        .find(|(tag, _)| tag == crate::deepseek41_encoding::DSML_TOKEN)
    {
        Some(slot) => slot.1 = DSML_MARK,
        None => tags.push((crate::deepseek41_encoding::DSML_TOKEN.to_string(), DSML_MARK)),
    }
    tags.sort_by_key(|pair| std::cmp::Reverse(pair.0.chars().count()));
    tags
}

// ---------------------------------------------------------------- output parser

/// Where inside a call block the parser is: the Python `self.sub` string
/// (`"between"`, `"invoke"` or `"value"`, basalt @ 0db0a4faa
/// serve/models/deepseek41.py 79).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Sub {
    /// `"between"`: between two elements of a call block.
    Between,
    /// `"invoke"`: inside an invoke element, between its parameters.
    Invoke,
    /// `"value"`: inside a parameter value.
    Value,
}

/// The length of the longest suffix of `text` that is a proper prefix of one
/// of `tags` (basalt @ 0db0a4faa serve/frontend.py 1186-1199, `hold_back`):
/// what a streaming parser holds back until it knows whether a tag follows.
fn hold_back(text: &str, tags: &[&str]) -> usize {
    if text.is_empty() || tags.is_empty() {
        return 0;
    }
    let mut best: Option<&str> = None;
    for tag in tags {
        for end in 1..tag.chars().count() {
            let Some((cut, _)) = tag.char_indices().nth(end) else {
                break;
            };
            let prefix = &tag[..cut];
            if text.ends_with(prefix) {
                let longer = best.is_none() || prefix.len() > best.map_or(0, str::len);
                if longer {
                    best = Some(prefix);
                }
            }
        }
    }
    best.map_or(0, str::len)
}

/// The parameter value as Python's `_value` reads it (basalt @ 0db0a4faa
/// serve/models/deepseek41.py 62-68): a string parameter's text as it is,
/// otherwise its JSON parse, or the text when the text is not JSON.
fn value_of(text: &str, is_string: bool) -> Value {
    if is_string {
        return Value::String(text.to_string());
    }
    match serde_json::from_str::<Value>(text) {
        Ok(parsed) => parsed,
        Err(_) => Value::String(text.to_string()),
    }
}

/// `json.dumps(text, ensure_ascii=False)[1:-1]` (basalt @ 0db0a4faa
/// serve/models/deepseek41.py 193, 224): the text as Python's JSON writer
/// escapes it, without the surrounding quotes.
fn json_str_inner(text: &str) -> String {
    let dumped = to_json(&Value::String(text.to_string()));
    dumped[1..dumped.len() - 1].to_string()
}

/// Python `INVOKE_HEAD` (basalt @ 0db0a4faa serve/models/deepseek41.py 23) as
/// a prefix scanner: the text starts with `<｜DSML｜ invoke name="`, holds a
/// name without a quote and ends `">`; the name and the bytes consumed.
fn scan_invoke_head(s: &str) -> Option<(String, usize)> {
    let rest = s.strip_prefix(INVOKE_PREFIX)?;
    let quote = rest.find('"')?;
    if !rest[quote + 1..].starts_with('>') {
        return None;
    }
    Some((rest[..quote].to_string(), INVOKE_PREFIX.len() + quote + 2))
}

/// Python `PARAM_HEAD` (basalt @ 0db0a4faa serve/models/deepseek41.py 24) as
/// a prefix scanner: the text starts with `<｜DSML｜ parameter name="`, holds
/// a name without a quote and ends `" string="` plus `true">` or `false">`;
/// the name, whether the value is a string, and the bytes consumed.
fn scan_param_head(s: &str) -> Option<(String, bool, usize)> {
    let rest = s.strip_prefix(PARAM_PREFIX)?;
    let quote = rest.find('"')?;
    let after = &rest[quote + 1..];
    let after = after.strip_prefix(" string=\"")?;
    let (is_string, head_len) = if after.starts_with("true\">") {
        (true, "true\">".len())
    } else if after.starts_with("false\">") {
        (false, "false\">".len())
    } else {
        return None;
    };
    let end = PARAM_PREFIX.len() + quote + 1 + " string=\"".len() + head_len;
    Some((rest[..quote].to_string(), is_string, end))
}

/// Incremental parser of the model's text (basalt @ 0db0a4faa
/// serve/models/deepseek41.py 71-233): `state` is reasoning, content or call;
/// text is held back while it may still be the start of a marker.
#[derive(Debug, Clone)]
pub struct DeepseekParser {
    state: ParserState,
    buf: String,
    stream_tools: bool,
    sub: Sub,
    call: Option<ToolCall>,
    args: Map<String, Value>,
    /// Python's `self.first` ("no argument written yet", deepseek41.py 82) as
    /// the count of parameter keys written into the current call.
    args_written: usize,
    pname: String,
    pstring: bool,
    pvalue: String,
    block_called: bool,
    next_id: u64,
}

impl DeepseekParser {
    /// `DeepseekParser(thinking=..., tools=..., stream_tools=...)` (basalt @
    /// 0db0a4faa serve/models/deepseek41.py 75-84); the Python class never
    /// reads `tools`, so the argument only keeps the surface.
    #[must_use]
    pub fn new(thinking: bool, tools: Option<&Value>, stream_tools: bool) -> Self {
        let _ = tools;
        Self {
            state: if thinking {
                ParserState::Reasoning
            } else {
                ParserState::Content
            },
            buf: String::new(),
            stream_tools,
            sub: Sub::Between,
            call: None,
            args: Map::new(),
            args_written: 0,
            pname: String::new(),
            pstring: true,
            pvalue: String::new(),
            block_called: false,
            next_id: 0,
        }
    }

    /// Python `feed` (basalt @ 0db0a4faa serve/models/deepseek41.py 202-213):
    /// the events of one delta; the loop runs while a state changed and more
    /// may follow in the buffer.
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

    /// Python `finish` (basalt @ 0db0a4faa serve/models/deepseek41.py 215-233):
    /// the events of the end of generation. A call cut off mid-way is closed
    /// without a `tool_call`; text that was only the start of a marker is text.
    pub fn finish(&mut self) -> Vec<Event> {
        let mut out: Vec<Event> = Vec::new();
        match self.state {
            ParserState::Call => {
                if self.call.is_some() {
                    if self.sub == Sub::Value {
                        self.pvalue.push_str(&self.buf);
                        if self.pstring {
                            self.emit_args(&mut out, &(json_str_inner(&self.buf) + "\""));
                        } else {
                            self.emit_args(&mut out, &py_json_dumps_ascii(&self.pvalue));
                        }
                    }
                    self.emit_args(&mut out, "}");
                    self.call = None;
                } else if !self.block_called {
                    out.push(Event {
                        kind: EventKind::Content,
                        text: format!("{CALLS_START}{}", self.buf),
                        call: None,
                    });
                }
            }
            ParserState::Reasoning | ParserState::Content => {
                if !self.buf.is_empty() {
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
            }
        }
        self.buf = String::new();
        out
    }

    /// The parser's state: Python `self.state` (basalt @ 0db0a4faa
    /// serve/models/deepseek41.py 76).
    #[must_use]
    pub fn state(&self) -> ParserState {
        self.state
    }

    /// The text the parser holds back: Python `self.buf` (basalt @ 0db0a4faa
    /// serve/models/deepseek41.py 77). Unlike the `OutputParser` property it
    /// materializes nothing, so it takes `&self`.
    #[must_use]
    pub fn buf(&self) -> &str {
        &self.buf
    }

    /// Python `_args` (basalt @ 0db0a4faa serve/models/deepseek41.py 87-89):
    /// one streamed piece of the current call's JSON, when there is a piece
    /// and the call streams.
    fn emit_args(&self, out: &mut Vec<Event>, piece: &str) {
        if !piece.is_empty() && self.stream_tools {
            let call = self.call.clone();
            out.push(Event {
                kind: EventKind::ToolArgs,
                text: piece.to_string(),
                call,
            });
        }
    }

    /// Python `_end_call` (basalt @ 0db0a4faa serve/models/deepseek41.py
    /// 91-94): close the streamed JSON and announce the finished call.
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
    /// uuid (frontend.py:841-845), the crate has no `uuid`, so it counts like
    /// `OutputParser` does (parse.rs:1975-1978).
    fn next_id(&mut self) -> String {
        self.next_id += 1;
        format!("call_{:024x}", self.next_id)
    }

    /// Python `_reasoning` (basalt @ 0db0a4faa serve/models/deepseek41.py
    /// 97-115): advance the reasoning state; `true` when the state changed.
    fn reasoning(&mut self, out: &mut Vec<Event>) -> bool {
        let end = self.buf.find(THINK_END);
        let calls = self.buf.find(CALLS_START);
        let think_first = match (end, calls) {
            (Some(e), Some(c)) => e < c,
            (Some(_), None) => true,
            (None, _) => false,
        };
        if think_first {
            if let Some(e) = end {
                if e > 0 {
                    out.push(Event {
                        kind: EventKind::Reasoning,
                        text: self.buf[..e].to_string(),
                        call: None,
                    });
                }
                self.buf = self.buf[e + THINK_END.len()..].to_string();
                self.state = ParserState::Content;
                return true;
            }
        }
        if let Some(c) = calls {
            // The thinking ran straight into the calls: what precedes them,
            // without its trailing whitespace, is reasoning.
            let text = self.buf[..c].trim_end();
            if !text.is_empty() {
                out.push(Event {
                    kind: EventKind::Reasoning,
                    text: text.to_string(),
                    call: None,
                });
            }
            self.buf = self.buf[c + CALLS_START.len()..].to_string();
            self.state = ParserState::Call;
            self.sub = Sub::Between;
            self.block_called = false;
            return true;
        }
        let gap_start = format!("{CALLS_GAP}{CALLS_START}");
        let keep = hold_back(&self.buf, &[THINK_END, &gap_start, CALLS_START]);
        if self.buf.len() > keep {
            let cut = self.buf.len() - keep;
            out.push(Event {
                kind: EventKind::Reasoning,
                text: self.buf[..cut].to_string(),
                call: None,
            });
            self.buf = self.buf[cut..].to_string();
        }
        false
    }

    /// Python `_content` (basalt @ 0db0a4faa serve/models/deepseek41.py
    /// 117-129): advance the answer state; `true` when the state changed.
    fn content(&mut self, out: &mut Vec<Event>) -> bool {
        if let Some(c) = self.buf.find(CALLS_START) {
            let text = self.buf[..c].trim_end_matches('\n');
            if !text.is_empty() {
                out.push(Event {
                    kind: EventKind::Content,
                    text: text.to_string(),
                    call: None,
                });
            }
            self.buf = self.buf[c + CALLS_START.len()..].to_string();
            self.state = ParserState::Call;
            self.sub = Sub::Between;
            self.block_called = false;
            return true;
        }
        let keep = hold_back(&self.buf, &[&format!("{CALLS_GAP}{CALLS_START}"), CALLS_START]);
        if self.buf.len() > keep {
            let cut = self.buf.len() - keep;
            out.push(Event {
                kind: EventKind::Content,
                text: self.buf[..cut].to_string(),
                call: None,
            });
            self.buf = self.buf[cut..].to_string();
        }
        false
    }

    /// Python `_call` (basalt @ 0db0a4faa serve/models/deepseek41.py 132-199):
    /// advance inside the call block; `true` when more may follow in the
    /// buffer.
    fn call_block(&mut self, out: &mut Vec<Event>) -> bool {
        match self.sub {
            Sub::Between => self.between(out),
            Sub::Invoke => self.invoke(out),
            Sub::Value => self.value(out),
        }
    }

    /// The `"between"` sub-state (basalt @ 0db0a4faa
    /// serve/models/deepseek41.py 133-157): the call block's close, the next
    /// invoke head, or text that is not a call block at all.
    fn between(&mut self, out: &mut Vec<Event>) -> bool {
        let s = py_lstrip(&self.buf).to_string();
        if let Some(rest) = s.strip_prefix(CALLS_END) {
            self.buf = rest.to_string();
            self.state = ParserState::Content;
            return true;
        }
        if let Some((name, end)) = scan_invoke_head(&s) {
            self.call = Some(ToolCall {
                name,
                arguments: Value::Object(Map::new()),
                id: self.next_id(),
            });
            self.args = Map::new();
            self.args_written = 0;
            self.sub = Sub::Invoke;
            self.block_called = true;
            self.buf = s[end..].to_string();
            if self.stream_tools {
                let call = self.call.clone();
                out.push(Event {
                    kind: EventKind::ToolStart,
                    text: String::new(),
                    call,
                });
            }
            self.emit_args(out, "{");
            return true;
        }
        let waiting = CALLS_END.starts_with(s.as_str())
            || INVOKE_PREFIX.starts_with(s.as_str())
            || (s.starts_with(INVOKE_PREFIX) && !s.contains('>') && !s.contains('\n'));
        if !s.is_empty() && !waiting {
            // Not a call block: the opener is text, or - after a first call -
            // the stray text is the answer again.
            if self.block_called {
                self.buf = s;
            } else {
                out.push(Event {
                    kind: EventKind::Content,
                    text: CALLS_START.to_string(),
                    call: None,
                });
            }
            self.state = ParserState::Content;
            self.sub = Sub::Between;
            return true;
        }
        false
    }

    /// The `"invoke"` sub-state (basalt @ 0db0a4faa
    /// serve/models/deepseek41.py 158-186): the invoke's close, the next
    /// parameter head, a tag still arriving, or malformed text.
    fn invoke(&mut self, out: &mut Vec<Event>) -> bool {
        let s = py_lstrip(&self.buf).to_string();
        if let Some(rest) = s.strip_prefix(INVOKE_END) {
            self.buf = rest.to_string();
            self.sub = Sub::Between;
            self.end_call(out);
            return true;
        }
        if let Some((name, is_string, end)) = scan_param_head(&s) {
            self.pname = name;
            self.pstring = is_string;
            self.pvalue = String::new();
            let key = to_json(&Value::String(self.pname.clone()));
            let piece = if self.args_written == 0 {
                format!("{key}:")
            } else {
                format!(",{key}:")
            };
            self.emit_args(out, &piece);
            self.args_written += 1;
            if self.pstring {
                self.emit_args(out, "\"");
            }
            self.buf = s[end..].to_string();
            self.sub = Sub::Value;
            return true;
        }
        let waiting = s.is_empty()
            || INVOKE_END.starts_with(s.as_str())
            || PARAM_PREFIX.starts_with(s.as_str())
            || (s.starts_with(PARAM_PREFIX) && !s.contains('>') && !s.contains('\n'));
        if waiting {
            // A tag still arriving.
            return false;
        }
        // A malformed tag or unexpected text inside an invoke: close the
        // streamed JSON (no tool_call) and recover.
        self.emit_args(out, "}");
        self.call = None;
        if s.starts_with(CALLS_END)
            || CALLS_END.starts_with(s.as_str())
            || s.starts_with(INVOKE_START)
            || INVOKE_START.starts_with(s.as_str())
        {
            self.buf = s;
            self.sub = Sub::Between;
            return true;
        }
        self.state = ParserState::Content;
        self.sub = Sub::Between;
        true
    }

    /// The `"value"` sub-state (basalt @ 0db0a4faa
    /// serve/models/deepseek41.py 187-199): a parameter value, streamed as it
    /// arrives while it may still grow.
    fn value(&mut self, out: &mut Vec<Event>) -> bool {
        if let Some(end) = self.buf.find(PARAM_END) {
            let text = self.buf[..end].to_string();
            self.pvalue.push_str(&text);
            let parsed = value_of(&self.pvalue, self.pstring);
            self.args.insert(self.pname.clone(), parsed.clone());
            if self.pstring {
                self.emit_args(out, &(json_str_inner(&text) + "\""));
            } else {
                self.emit_args(out, &to_json(&parsed));
            }
            self.buf = self.buf[end + PARAM_END.len()..].to_string();
            self.sub = Sub::Invoke;
            return true;
        }
        let keep = hold_back(&self.buf, &[PARAM_END]);
        let cut = self.buf.len() - keep;
        let text = self.buf[..cut].to_string();
        self.buf = self.buf[cut..].to_string();
        self.pvalue.push_str(&text);
        if self.pstring {
            self.emit_args(out, &json_str_inner(&text));
        }
        false
    }
}

// ---------------------------------------------------------------- encoder template

/// Python `EFFORTS` of `DeepseekTemplate.render` (basalt @ 0db0a4faa
/// `serve/models/deepseek41.py:34,53`): `EFFORTS.get(reasoning_effort,
/// reasoning_effort)` - the four frontend levels map through [`EFFORTS`]
/// (`medium` becomes the encoder's default), every other value (`None`, an
/// int, an unknown string) goes on unchanged.
fn mapped_effort(reasoning_effort: Option<&Value>) -> Option<Value> {
    match reasoning_effort {
        None => None,
        Some(value @ Value::String(name)) => match EFFORTS.iter().find(|(level, _)| *level == name.as_str()) {
            Some((_, mapped)) => mapped.map(|level| Value::String((*level).to_owned())),
            None => Some(value.clone()),
        },
        Some(value) => Some(value.clone()),
    }
}

/// Python `DeepseekTemplate` (basalt @ 0db0a4faa `serve/models/deepseek41.py:37-60`):
/// renders messages with the V4.1 encoder, taking the same keyword arguments
/// as the Jinja template. The struct carries no state; it names the Python
/// class.
#[derive(Debug, Default, Clone, Copy)]
pub struct DeepseekTemplate;

impl DeepseekTemplate {
    /// Python `DeepseekTemplate.render` (basalt @ 0db0a4faa
    /// `serve/models/deepseek41.py:39-60`): the encoder's
    /// [`encode_messages`] behind the template's keywords.
    ///
    /// `messages` is the conversation as the encoder names it (a JSON array
    /// of message objects); each message is copied, as Python does. `tools`
    /// is the list of function tools, folded as
    /// `{"type": "function", "function": t}` into the first message when it
    /// is a system, else a new empty system message in front of the rest;
    /// `None` and the empty list fold nothing. `enable_thinking` is
    /// Python's three-valued flag: only `false` selects the chat mode,
    /// `None` and `true` the thinking mode. `reasoning_effort` is the
    /// frontend's level, mapped through [`EFFORTS`] ([`mapped_effort`]) or
    /// passed on unchanged. `drop_thinking` is the encoder's own flag.
    /// `add_generation_prompt` guards the cut alone: when false and the
    /// conversation ends in a `user`, `tool` or `system` turn, a trailing
    /// assistant start followed by `<think>` or `</think>` is removed from
    /// the rendered text.
    ///
    /// # Errors
    ///
    /// [`EncodeError`] of [`encode_messages`], carried through unchanged;
    /// a `messages` that is not a JSON array is refused by the encoder as
    /// well (Python raises while copying the messages).
    pub fn render(
        &self,
        messages: &Value,
        tools: Option<&Value>,
        add_generation_prompt: bool,
        enable_thinking: Option<bool>,
        reasoning_effort: Option<&Value>,
        drop_thinking: bool,
    ) -> Result<String, EncodeError> {
        let options = || EncodeOptions {
            thinking_mode: if enable_thinking == Some(false) {
                Mode::Chat
            } else {
                Mode::Thinking
            },
            reasoning_effort: mapped_effort(reasoning_effort),
            drop_thinking,
            add_default_bos_token: true,
        };
        let Value::Array(list) = messages else {
            return encode_messages(messages, &options());
        };
        let mut msgs = list.clone();
        // `if tools:` - Python truthiness; the empty list folds nothing.
        if let Some(Value::Array(tools)) =
            tools.filter(|tools| matches!(tools, Value::Array(tools) if !tools.is_empty()))
        {
            let wrapped: Vec<Value> = tools
                .iter()
                .map(|tool| json!({ "type": "function", "function": tool }))
                .collect();
            let into_system =
                msgs.first().and_then(|first| first.get("role")).and_then(Value::as_str) == Some("system");
            if into_system {
                if let Some(first) = msgs.first_mut().and_then(Value::as_object_mut) {
                    first.insert("tools".to_owned(), Value::Array(wrapped));
                }
            } else {
                msgs.insert(0, json!({ "role": "system", "content": "", "tools": wrapped }));
            }
        }
        let mut text = encode_messages(&Value::Array(msgs.clone()), &options())?;
        if !add_generation_prompt {
            let ends_open = msgs
                .last()
                .and_then(|last| last.get("role"))
                .and_then(Value::as_str)
                .is_some_and(|role| matches!(role, "user" | "tool" | "system"));
            if ends_open {
                let head = crate::deepseek41_encoding::ASSISTANT_SP_TOKEN;
                if let Some(cut) = text.rfind(head) {
                    let rest = &text[cut + head.len()..];
                    if rest == crate::deepseek41_encoding::THINKING_START_TOKEN || rest == THINK_END {
                        text = text[..cut].to_owned();
                    }
                }
            }
        }
        Ok(text)
    }
}
