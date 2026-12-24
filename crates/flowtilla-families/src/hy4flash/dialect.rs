use fancy_regex::Regex;
use serde_json::{Map, Value};
use std::sync::OnceLock;

use flowtilla_models::dialect_base::Caps;
use flowtilla_models::effort::EffortInput;
use flowtilla_models::parse::{
    decode_param, hold_back, py_json_dumps_text, py_json_dumps_value, py_lstrip, py_strip, text_kinds, tool_properties,
    Event, EventKind, ParserState, ToolCall,
};

/// The token suffix used by the official release.
pub const OFFICIAL_SUFFIX: &str = ":opensource";
/// The first mark assigned to this dialect's own tokens.
pub const MARK0: u32 = 0xF2100;
/// The architecture name from `serve/models/hy4flash.py::Hy4Flash.name`.
pub const NAME: &str = "hy4flash";
/// The call-newline count from `serve/models/hy4flash.py::Hy4Flash.call_newlines`.
pub const CALL_NEWLINES: usize = 0;
/// Whether the encoder places vision rows in the model's own grid.
pub const IN_ENGINE_VISION: bool = true;
/// The capabilities from `serve/models/hy4flash.py::Hy4Flash.caps`.
pub const CAPS: Caps = Caps {
    supports_tool_calls: true,
    supports_parallel_tool_calls: true,
    supports_reasoning_effort: true,
    supports_system_role: true,
    supports_preserve_reasoning: true,
};

const SUFFIX_ERROR: &str = "this chat template has no HYTK token suffix: not a Hy4-flash template";
const SUFFIX_PATTERN: &str = r#"\{%-?\s*set\s+HYTK\s*=\s*(?:'([^'\n]*)'|"([^"\n]*)")"#;

fn suffix_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| match Regex::new(SUFFIX_PATTERN) {
        Ok(re) => re,
        Err(err) => panic!("the static Hy4-flash suffix pattern does not compile: {err}"),
    })
}

/// The token suffix a template names (its HYTK variable).
///
/// # Errors
///
/// Returns Python's `ValueError` message when the template has no HYTK assignment.
pub fn suffix_of(source: &str) -> Result<String, String> {
    let Ok(Some(captures)) = suffix_re().captures(source) else {
        return Err(SUFFIX_ERROR.to_string());
    };
    let suffix = captures
        .get(1)
        .or_else(|| captures.get(2))
        .map(|m| m.as_str())
        .unwrap_or_default();
    Ok(suffix.to_string())
}

/// The template's special tokens for one suffix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tags {
    pub suffix: String,
    pub start: String,
    pub middle: String,
    pub end: String,
    pub image_start: String,
    pub image_pad: String,
    pub image_end: String,
    pub video_start: String,
    pub video_pad: String,
    pub video_end: String,
    pub reasoning_mode: String,
    pub think: String,
    pub think_end: String,
    pub calls: String,
    pub calls_end: String,
    pub call: String,
    pub call_end: String,
    pub key: String,
    pub key_end: String,
    pub value: String,
    pub value_end: String,
    pub response: String,
    pub response_end: String,
}

impl Tags {
    /// Python's `Tags.__init__`.
    #[must_use]
    pub fn new(suffix: &str) -> Self {
        Self {
            suffix: suffix.to_string(),
            start: format!("<｜hy_start{suffix}｜>"),
            middle: format!("<｜hy_middle{suffix}｜>"),
            end: format!("<｜hy_end{suffix}｜>"),
            image_start: format!("<｜hy_image▁start{suffix}｜>"),
            image_pad: format!("<｜hy_image▁pad{suffix}｜>"),
            image_end: format!("<｜hy_image▁end{suffix}｜>"),
            video_start: format!("<｜hy_video▁start{suffix}｜>"),
            video_pad: format!("<｜hy_video▁pad{suffix}｜>"),
            video_end: format!("<｜hy_video▁end{suffix}｜>"),
            reasoning_mode: format!("<｜reasoning_mode{suffix}｜>"),
            think: format!("<think{suffix}>"),
            think_end: format!("</think{suffix}>"),
            calls: format!("<tool_calls{suffix}>"),
            calls_end: format!("</tool_calls{suffix}>"),
            call: format!("<tool_call{suffix}>"),
            call_end: format!("</tool_call{suffix}>"),
            key: format!("<arg_key{suffix}>"),
            key_end: format!("</arg_key{suffix}>"),
            value: format!("<arg_value{suffix}>"),
            value_end: format!("</arg_value{suffix}>"),
            response: format!("<tool_response{suffix}>"),
            response_end: format!("</tool_response{suffix}>"),
        }
    }

    /// Python's `Tags.all`, in `vars(self)` order without `suffix`.
    #[must_use]
    pub fn all(&self) -> Vec<&str> {
        vec![
            &self.start,
            &self.middle,
            &self.end,
            &self.image_start,
            &self.image_pad,
            &self.image_end,
            &self.video_start,
            &self.video_pad,
            &self.video_end,
            &self.reasoning_mode,
            &self.think,
            &self.think_end,
            &self.calls,
            &self.calls_end,
            &self.call,
            &self.call_end,
            &self.key,
            &self.key_end,
            &self.value,
            &self.value_end,
            &self.response,
            &self.response_end,
        ]
    }
}

/// Python's `Hy4Flash.effort_level`.
///
/// # Errors
///
/// An integer is rejected with Python's `ValueError` message.
pub fn effort_level(level: &EffortInput) -> Result<String, String> {
    match level {
        EffortInput::Int(n) => Err(format!(
            "unknown reasoning effort {n}: use none, low, medium, high or max"
        )),
        EffortInput::Str(s) if s == "max" => Ok("max".to_string()),
        EffortInput::Str(_) | EffortInput::Null => Ok("high".to_string()),
    }
}

/// Python's `Hy4Flash.template_kwargs` mapping, including dict insertion order.
#[must_use]
pub fn template_kwargs(kwargs: &Map<String, Value>) -> Map<String, Value> {
    let mut out = kwargs.clone();
    let thinking = out.shift_remove("enable_thinking").unwrap_or(Value::Bool(true));
    if thinking == Value::Bool(false) {
        out.insert("reasoning_effort".to_string(), Value::String("no_think".to_string()));
    }
    if let Some(value) = out.shift_remove("preserve_reasoning") {
        out.insert("preserved_thinking".to_string(), value);
    }
    out
}

/// Python's `Hy4Flash.forced_opening`.
#[must_use]
pub fn forced_opening(tags: &Tags, name: Option<&str>) -> String {
    format!("{}{}{}", tags.calls, tags.call, name.unwrap_or_default())
}

/// Python's `Hy4Flash.literal_tags`, with Python dict merge and stable sorting semantics.
#[must_use]
pub fn literal_tags(tags: &Tags, controls: &[&str]) -> Vec<(String, char)> {
    let mut out = flowtilla_models::dialect_base::literal_tags(controls);
    for (k, tok) in tags.all().into_iter().enumerate() {
        let mark = u32::try_from(k)
            .ok()
            .and_then(|k| MARK0.checked_add(k))
            .and_then(char::from_u32)
            .unwrap_or(char::REPLACEMENT_CHARACTER);
        match out.iter_mut().find(|(tag, _)| tag == tok) {
            Some(slot) => slot.1 = mark,
            None => out.push((tok.to_string(), mark)),
        }
    }
    out.sort_by_key(|pair| std::cmp::Reverse(pair.0.chars().count()));
    out
}

fn encode_inner(text: &str) -> String {
    let dumped = py_json_dumps_text(text);
    dumped[1..dumped.len() - 1].to_string()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Sub {
    Between,
    Name,
    Args,
    Key,
    Open,
    Value,
}

/// The incremental parser from `serve/models/hy4flash.py::Hy4Parser`.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct Hy4Parser {
    t: Tags,
    state: ParserState,
    buf: String,
    stream_tools: bool,
    props: Map<String, Value>,
    sub: Sub,
    call: Option<ToolCall>,
    args: Map<String, Value>,
    first: bool,
    key: String,
    schema: Value,
    text_value: bool,
    raw_parts: Vec<String>,
    block_called: bool,
    next_id: u64,
}

impl Hy4Parser {
    /// Python's `Hy4Parser.__init__`.
    #[must_use]
    pub fn new(tags: Tags, thinking: bool, tools: Option<&Value>, stream_tools: bool) -> Self {
        let mut props = Map::new();
        if let Some(Value::Array(items)) = tools {
            for tool in items {
                if let Some(name) = tool.get("name").and_then(Value::as_str) {
                    props.insert(name.to_string(), Value::Object(tool_properties(tool)));
                }
            }
        }
        let state = if thinking {
            ParserState::Reasoning
        } else {
            ParserState::Content
        };
        Self {
            t: tags,
            state,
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
            raw_parts: Vec::new(),
            block_called: false,
            next_id: 0,
        }
    }

    /// Python's `Hy4Parser.feed`.
    pub fn feed(&mut self, delta: &str) -> Vec<Event> {
        if self.buf.is_empty() && !delta.is_empty() && !delta.contains('<') {
            if self.state == ParserState::Call {
                if self.sub == Sub::Value {
                    self.raw_parts.push(delta.to_string());
                    if self.text_value && self.stream_tools {
                        return vec![Event {
                            kind: EventKind::ToolArgs,
                            text: encode_inner(delta),
                            call: self.call.clone(),
                        }];
                    }
                    return Vec::new();
                }
            } else {
                let kind = if self.state == ParserState::Reasoning {
                    EventKind::Reasoning
                } else {
                    EventKind::Content
                };
                return vec![Event {
                    kind,
                    text: delta.to_string(),
                    call: None,
                }];
            }
        }
        self.buf.push_str(delta);
        let mut out = Vec::new();
        loop {
            let more = match self.state {
                ParserState::Reasoning => self.reasoning(&mut out),
                ParserState::Content => self.content(&mut out),
                ParserState::Call => self.call_step(&mut out),
            };
            if !more {
                return out;
            }
        }
    }

    /// Python's `Hy4Parser.finish`.
    pub fn finish(&mut self) -> Vec<Event> {
        let mut out = Vec::new();
        let buf = self.buf.clone();
        if self.state == ParserState::Call {
            if self.call.is_some() {
                if self.sub == Sub::Value {
                    if !buf.is_empty() {
                        self.raw_parts.push(buf.clone());
                    }
                    if self.stream_tools {
                        if self.text_value {
                            let piece = encode_inner(&buf) + "\"";
                            self.args_event(&mut out, &piece);
                        } else {
                            let raw = self.raw_parts.concat();
                            let decoded = decode_param(&raw, &self.schema);
                            let piece = py_json_dumps_value(&decoded);
                            self.args_event(&mut out, &piece);
                        }
                    }
                    self.raw_parts.clear();
                }
                self.args_event(&mut out, "}");
                self.call = None;
            } else if !self.block_called {
                let prefix = if self.sub == Sub::Name {
                    format!("{}{}", self.t.calls, self.t.call)
                } else {
                    self.t.calls.clone()
                };
                out.push(Event {
                    kind: EventKind::Content,
                    text: prefix + &buf,
                    call: None,
                });
            }
        } else if !buf.is_empty() {
            let kind = if self.state == ParserState::Reasoning {
                EventKind::Reasoning
            } else {
                EventKind::Content
            };
            out.push(Event {
                kind,
                text: buf,
                call: None,
            });
        }
        self.buf.clear();
        out
    }

    /// The parser state exposed by `serve/models/hy4flash.py::Hy4Parser`.
    #[must_use]
    pub fn state(&self) -> ParserState {
        self.state
    }

    /// The buffered text exposed by `serve/models/hy4flash.py::Hy4Parser`.
    #[must_use]
    pub fn buf(&mut self) -> &str {
        &self.buf
    }

    fn args_event(&self, out: &mut Vec<Event>, piece: &str) {
        if !piece.is_empty() && self.stream_tools {
            out.push(Event {
                kind: EventKind::ToolArgs,
                text: piece.to_string(),
                call: self.call.clone(),
            });
        }
    }

    fn end_call(&mut self, out: &mut Vec<Event>) {
        self.args_event(out, "}");
        if let Some(call) = self.call.take() {
            out.push(Event {
                kind: EventKind::ToolCall,
                text: String::new(),
                call: Some(ToolCall {
                    arguments: Value::Object(std::mem::take(&mut self.args)),
                    ..call
                }),
            });
        }
    }

    fn new_call(&mut self, name: &str) -> ToolCall {
        ToolCall {
            name: name.to_string(),
            arguments: Value::Object(Map::new()),
            id: crate::kit::next_call_id(&mut self.next_id),
        }
    }

    fn reasoning(&mut self, out: &mut Vec<Event>) -> bool {
        let buf = self.buf.clone();
        if buf.is_empty() {
            return false;
        }
        if !buf.contains('<') {
            out.push(Event {
                kind: EventKind::Reasoning,
                text: buf,
                call: None,
            });
            self.buf.clear();
            return false;
        }
        let end = buf.find(&self.t.think_end);
        let calls = buf.find(&self.t.calls);
        if let Some(end) = end {
            if calls.is_none_or(|calls| end < calls) {
                if end > 0 {
                    out.push(Event {
                        kind: EventKind::Reasoning,
                        text: buf[..end].to_string(),
                        call: None,
                    });
                }
                self.buf = buf[end + self.t.think_end.len()..].to_string();
                self.state = ParserState::Content;
                return true;
            }
        }
        if let Some(calls) = calls {
            if calls > 0 {
                out.push(Event {
                    kind: EventKind::Reasoning,
                    text: buf[..calls].to_string(),
                    call: None,
                });
            }
            self.buf = buf[calls + self.t.calls.len()..].to_string();
            self.state = ParserState::Call;
            self.sub = Sub::Between;
            self.block_called = false;
            return true;
        }
        let keep = hold_back(&buf, &[&self.t.think_end, &self.t.calls]);
        if buf.len() > keep {
            let upto = buf.len() - keep;
            out.push(Event {
                kind: EventKind::Reasoning,
                text: buf[..upto].to_string(),
                call: None,
            });
            self.buf = buf[upto..].to_string();
        }
        false
    }

    fn content(&mut self, out: &mut Vec<Event>) -> bool {
        let buf = self.buf.clone();
        if buf.is_empty() {
            return false;
        }
        if !buf.contains('<') {
            out.push(Event {
                kind: EventKind::Content,
                text: buf,
                call: None,
            });
            self.buf.clear();
            return false;
        }
        if let Some(calls) = buf.find(&self.t.calls) {
            if calls > 0 {
                out.push(Event {
                    kind: EventKind::Content,
                    text: buf[..calls].to_string(),
                    call: None,
                });
            }
            self.buf = buf[calls + self.t.calls.len()..].to_string();
            self.state = ParserState::Call;
            self.sub = Sub::Between;
            self.block_called = false;
            return true;
        }
        let keep = hold_back(&buf, &[&self.t.calls]);
        if buf.len() > keep {
            let upto = buf.len() - keep;
            out.push(Event {
                kind: EventKind::Content,
                text: buf[..upto].to_string(),
                call: None,
            });
            self.buf = buf[upto..].to_string();
        }
        false
    }

    fn call_step(&mut self, out: &mut Vec<Event>) -> bool {
        match self.sub {
            Sub::Value => self.value(out),
            Sub::Between => self.between(out),
            Sub::Name => self.name(out),
            Sub::Args => self.args_step(out),
            Sub::Key => self.key_step(out),
            Sub::Open => self.open(out),
        }
    }

    fn value(&mut self, out: &mut Vec<Event>) -> bool {
        let buf = self.buf.clone();
        if !buf.contains('<') {
            if !buf.is_empty() {
                self.raw_parts.push(buf.clone());
                if self.text_value && self.stream_tools {
                    out.push(Event {
                        kind: EventKind::ToolArgs,
                        text: encode_inner(&buf),
                        call: self.call.clone(),
                    });
                }
                self.buf.clear();
            }
            return false;
        }
        if let Some(end) = buf.find(&self.t.value_end) {
            let text = buf[..end].to_string();
            if !text.is_empty() {
                self.raw_parts.push(text.clone());
            }
            let raw = self.raw_parts.concat();
            self.raw_parts.clear();
            let decoded = decode_param(&raw, &self.schema);
            self.args.insert(self.key.clone(), decoded.clone());
            if self.stream_tools {
                if self.text_value {
                    let piece = encode_inner(&text) + "\"";
                    self.args_event(out, &piece);
                } else {
                    let piece = py_json_dumps_value(&decoded);
                    self.args_event(out, &piece);
                }
            }
            self.buf = buf[end + self.t.value_end.len()..].to_string();
            self.sub = Sub::Args;
            return true;
        }
        let keep = hold_back(&buf, &[&self.t.value_end]);
        let cut = buf.len() - keep;
        if cut > 0 {
            let text = buf[..cut].to_string();
            self.buf = buf[cut..].to_string();
            self.raw_parts.push(text.clone());
            if self.text_value && self.stream_tools {
                out.push(Event {
                    kind: EventKind::ToolArgs,
                    text: encode_inner(&text),
                    call: self.call.clone(),
                });
            }
        }
        false
    }

    fn between(&mut self, out: &mut Vec<Event>) -> bool {
        let buf = self.buf.clone();
        let s = py_lstrip(&buf).to_string();
        if s.starts_with(&self.t.calls_end) {
            self.buf = s[self.t.calls_end.len()..].to_string();
            self.state = ParserState::Content;
            return true;
        }
        if s.starts_with(&self.t.call) {
            self.buf = s[self.t.call.len()..].to_string();
            self.sub = Sub::Name;
            return true;
        }
        if !(s.is_empty() || self.t.calls_end.starts_with(&s) || self.t.call.starts_with(&s)) {
            if self.block_called {
                self.buf = s;
            } else {
                out.push(Event {
                    kind: EventKind::Content,
                    text: self.t.calls.clone(),
                    call: None,
                });
            }
            self.state = ParserState::Content;
            self.sub = Sub::Between;
            return true;
        }
        false
    }

    fn name(&mut self, out: &mut Vec<Event>) -> bool {
        let buf = self.buf.clone();
        let marks = [
            buf.find(&self.t.key).map(|i| (i, self.t.key.as_str())),
            buf.find(&self.t.call_end).map(|i| (i, self.t.call_end.as_str())),
            buf.find(&self.t.calls_end).map(|i| (i, self.t.calls_end.as_str())),
            buf.find(&self.t.call).map(|i| (i, self.t.call.as_str())),
        ];
        let Some((end, tag)) = marks
            .into_iter()
            .flatten()
            .min_by(|(ai, at), (bi, bt)| ai.cmp(bi).then_with(|| at.cmp(bt)))
        else {
            return false;
        };
        if tag == self.t.calls_end {
            self.buf = buf[end + self.t.calls_end.len()..].to_string();
            self.state = ParserState::Content;
            self.sub = Sub::Between;
            return true;
        }
        if tag == self.t.call {
            self.buf = buf[end + self.t.call.len()..].to_string();
            return true;
        }
        let name = py_strip(&buf[..end]).to_string();
        let call = self.new_call(&name);
        self.call = Some(call.clone());
        self.args = Map::new();
        self.first = true;
        self.sub = Sub::Args;
        self.block_called = true;
        self.buf = buf[end..].to_string();
        if self.stream_tools {
            out.push(Event {
                kind: EventKind::ToolStart,
                text: String::new(),
                call: Some(call),
            });
        }
        self.args_event(out, "{");
        true
    }

    fn args_step(&mut self, out: &mut Vec<Event>) -> bool {
        let buf = self.buf.clone();
        let s = py_lstrip(&buf).to_string();
        if s.starts_with(&self.t.call_end) {
            self.buf = s[self.t.call_end.len()..].to_string();
            self.sub = Sub::Between;
            self.end_call(out);
            return true;
        }
        if s.starts_with(&self.t.key) {
            self.buf = s[self.t.key.len()..].to_string();
            self.sub = Sub::Key;
            self.key.clear();
            return true;
        }
        if s.is_empty() || self.t.call_end.starts_with(&s) || self.t.key.starts_with(&s) {
            return false;
        }
        self.args_event(out, "}");
        self.call = None;
        if s.starts_with(&self.t.calls_end)
            || self.t.calls_end.starts_with(&s)
            || s.starts_with(&self.t.call)
            || self.t.call.starts_with(&s)
        {
            self.buf = s;
            self.sub = Sub::Between;
            return true;
        }
        self.state = ParserState::Content;
        self.sub = Sub::Between;
        true
    }

    fn key_step(&mut self, out: &mut Vec<Event>) -> bool {
        let buf = self.buf.clone();
        let marks = [
            buf.find(&self.t.key_end).map(|i| (i, self.t.key_end.as_str())),
            buf.find(&self.t.call_end).map(|i| (i, self.t.call_end.as_str())),
            buf.find(&self.t.calls_end).map(|i| (i, self.t.calls_end.as_str())),
        ];
        let Some((end, tag)) = marks
            .into_iter()
            .flatten()
            .min_by(|(ai, at), (bi, bt)| ai.cmp(bi).then_with(|| at.cmp(bt)))
        else {
            return false;
        };
        if tag == self.t.key_end {
            self.key = buf[..end].to_string();
            self.buf = buf[end + self.t.key_end.len()..].to_string();
            self.sub = Sub::Open;
            return true;
        }
        self.args_event(out, "}");
        self.call = None;
        if tag == self.t.calls_end {
            self.buf = buf[end + self.t.calls_end.len()..].to_string();
            self.state = ParserState::Content;
            self.sub = Sub::Between;
        } else {
            self.buf = buf[end + self.t.call_end.len()..].to_string();
            self.sub = Sub::Between;
        }
        true
    }

    fn open(&mut self, out: &mut Vec<Event>) -> bool {
        let buf = self.buf.clone();
        let s = py_lstrip(&buf).to_string();
        if !s.starts_with(&self.t.value) {
            if !s.is_empty() && !self.t.value.starts_with(&s) {
                self.buf = s;
                self.sub = Sub::Args;
                return true;
            }
            return false;
        }
        self.buf = s[self.t.value.len()..].to_string();
        self.sub = Sub::Value;
        self.raw_parts.clear();
        self.schema = self
            .call
            .as_ref()
            .and_then(|call| self.props.get(&call.name))
            .and_then(Value::as_object)
            .and_then(|properties| properties.get(&self.key))
            .cloned()
            .unwrap_or(Value::Null);
        let (text, null) = text_kinds(&self.schema);
        self.text_value = text && !null;
        if self.stream_tools {
            let piece = format!(
                "{}{}:",
                if self.first { "" } else { "," },
                py_json_dumps_text(&self.key)
            );
            self.args_event(out, &piece);
        }
        self.first = false;
        if self.text_value {
            self.args_event(out, "\"");
        }
        true
    }
}
