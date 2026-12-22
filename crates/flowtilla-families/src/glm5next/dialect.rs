use serde_json::{Map, Value};

use flowtilla_models::dialect_base::Caps;
use flowtilla_models::effort::EffortInput;
use flowtilla_models::parse::{
    decode_param, hold_back, py_json_dumps_text, py_json_dumps_value, py_strip, tool_properties, Event, EventKind,
    ParserState, ToolCall,
};

/// The call opener from `serve/models/glm5next.py::CALL`.
pub const CALL: &str = "<tool_call>";
/// The call closer from `serve/models/glm5next.py::CALL_END`.
pub const CALL_END: &str = "</tool_call>";
/// The argument-key opener from `serve/models/glm5next.py::KEY`.
pub const KEY: &str = "<arg_key>";
/// The argument-key closer from `serve/models/glm5next.py::KEY_END`.
pub const KEY_END: &str = "</arg_key>";
/// The argument-value opener from `serve/models/glm5next.py::VALUE`.
pub const VALUE: &str = "<arg_value>";
/// The argument-value closer from `serve/models/glm5next.py::VALUE_END`.
pub const VALUE_END: &str = "</arg_value>";
/// The thinking opener from `serve/models/glm5next.py::THINK`.
pub const THINK: &str = "<think>";
/// The thinking closer from `serve/models/glm5next.py::THINK_END`.
pub const THINK_END: &str = "</think>";
/// The tool-response opener from `serve/models/glm5next.py::RESPONSE`.
pub const RESPONSE: &str = "<tool_response>";
/// The tool-response closer from `serve/models/glm5next.py::RESPONSE_END`.
pub const RESPONSE_END: &str = "</tool_response>";

/// The reply stop from `serve/models/glm5next.py::Glm5Next.stop_texts`.
pub const STOP_REPLY: &str = "<|endoftext|>";
/// The user-role stop from `serve/models/glm5next.py::Glm5Next.stop_texts`.
pub const STOP_USER: &str = "<|user|>";
/// The observation-role stop from `serve/models/glm5next.py::Glm5Next.stop_texts`.
pub const STOP_OBSERVATION: &str = "<|observation|>";
/// The stop-text tuple from `serve/models/glm5next.py::Glm5Next.stop_texts`.
pub const STOP_TEXTS: [&str; 3] = [STOP_REPLY, STOP_USER, STOP_OBSERVATION];
/// The held-marker tuple from `serve/models/glm5next.py::HOLD`.
pub const HOLD: [&str; 11] = [
    CALL,
    CALL_END,
    KEY,
    KEY_END,
    VALUE,
    VALUE_END,
    THINK,
    THINK_END,
    STOP_REPLY,
    STOP_USER,
    STOP_OBSERVATION,
];
const CALL_END_HOLD: [&str; 1] = [CALL_END];
const VALUE_HOLD: [&str; 1] = [VALUE_END];

/// The architecture name from `serve/models/glm5next.py::Glm5Next.name`.
pub const NAME: &str = "glm5next";
/// The reasoning closer from `serve/models/glm5next.py::Glm5Next.reasoning_close`.
pub const REASONING_CLOSE: &str = THINK_END;
/// The call-newline count from `serve/models/glm5next.py::Glm5Next.call_newlines`.
pub const CALL_NEWLINES: usize = 1;
/// The image pad from `serve/models/glm5next.py::Glm5Next.image_pad`.
pub const IMAGE_PAD: &str = "<|image|>";
/// The image start from `serve/models/glm5next.py::Glm5Next.image_start`.
pub const IMAGE_START: &str = "<|begin_of_image|>";
/// The video pad from `serve/models/glm5next.py::Glm5Next.video_pad`.
pub const VIDEO_PAD: &str = "<|video|>";
/// The video marker from `serve/models/glm5next.py::Glm5Next.video_marker`.
pub const VIDEO_MARKER: &str = "<|begin_of_video|><|video|><|end_of_video|>";
/// The capabilities from `serve/models/glm5next.py::Glm5Next.caps`.
pub const CAPS: Caps = Caps {
    supports_tool_calls: true,
    supports_parallel_tool_calls: true,
    supports_reasoning_effort: true,
    supports_system_role: true,
    supports_preserve_reasoning: true,
};

/// Python `serve/models/glm5next.py::Glm5Next.effort_level`.
///
/// # Errors
///
/// Unknown levels return the Python dictionary lookup's error message.
pub fn effort_level(level: &EffortInput) -> Result<String, String> {
    match level {
        EffortInput::Int(n) => Ok(if *n <= 2048 { "low" } else { "high" }.to_string()),
        EffortInput::Str(s) => match s.as_str() {
            "minimal" | "low" => Ok("low".to_string()),
            "medium" | "high" => Ok("high".to_string()),
            "max" => Ok("max".to_string()),
            other => Err(flowtilla_models::pyfmt::py_repr_str(other)),
        },
        EffortInput::Null => Err("None".to_string()),
    }
}

fn py_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_none_or(|f| f.abs().to_bits() != 0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// Python's `serve/models/glm5next.py::Glm5Next.template_kwargs` mapping.
#[must_use]
pub fn template_kwargs(kwargs: &Map<String, Value>) -> Map<String, Value> {
    if !kwargs.contains_key("preserve_reasoning") {
        return kwargs.clone();
    }
    let mut out = kwargs.clone();
    if let Some(value) = out.shift_remove("preserve_reasoning") {
        out.insert("clear_thinking".to_string(), Value::Bool(!py_truthy(&value)));
    }
    out
}

/// Python's `serve/models/glm5next.py::Glm5Next.forced_opening`.
#[must_use]
pub fn forced_opening(name: Option<&str>) -> String {
    match name {
        Some(name) if !name.is_empty() => format!("{CALL}{name}{KEY}"),
        _ => CALL.to_string(),
    }
}

fn py_fixed_1(value: f64) -> String {
    if value.is_nan() {
        "nan".to_string()
    } else {
        format!("{value:.1}")
    }
}

/// Python's `serve/models/glm5next.py::Glm5Next.video_text`.
#[must_use]
pub fn video_text(times: &[f64], _rows: usize) -> String {
    let mut out = String::new();
    for &time in times {
        out.push('<');
        out.push_str(&py_fixed_1(time));
        out.push_str(" seconds>");
        out.push_str(VIDEO_MARKER);
    }
    out
}

/// Python's `serve/models/glm5next.py::Glm5Next.literal_tags`.
#[must_use]
pub fn literal_tags(controls: &[&str]) -> Vec<(String, char)> {
    flowtilla_models::dialect_base::literal_tags(controls)
}

/// The incremental parser from `serve/models/glm5next.py::GlmParser`.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct GlmParser {
    state: ParserState,
    buf: String,
    stream_tools: bool,
    props: Map<String, Value>,
    call: Option<ToolCall>,
    args: Map<String, Value>,
    key: String,
    schema: Option<Value>,
    raw_parts: Vec<String>,
    first: bool,
    lead: bool,
    calls_seen: bool,
    next_id: u64,
}

impl GlmParser {
    /// Python's `serve/models/glm5next.py::GlmParser.__init__`.
    #[must_use]
    pub fn new(thinking: bool, tools: Option<&Value>, stream_tools: bool) -> Self {
        let mut props = Map::new();
        if let Some(Value::Array(items)) = tools {
            for tool in items {
                if let Some(name) = tool.get("name").and_then(Value::as_str) {
                    props.insert(name.to_string(), Value::Object(tool_properties(tool)));
                }
            }
        }
        Self {
            state: if thinking {
                ParserState::Reasoning
            } else {
                ParserState::Content
            },
            buf: String::new(),
            stream_tools,
            props,
            call: None,
            args: Map::new(),
            key: String::new(),
            schema: None,
            raw_parts: Vec::new(),
            first: true,
            lead: true,
            calls_seen: false,
            next_id: 0,
        }
    }

    /// Python's `serve/models/glm5next.py::GlmParser.feed`.
    pub fn feed(&mut self, delta: &str) -> Vec<Event> {
        if self.buf.is_empty() && !delta.is_empty() && !delta.contains('<') {
            match self.state {
                ParserState::Call => {
                    if !self.key.is_empty() {
                        self.raw_parts.push(delta.to_string());
                        return Vec::new();
                    }
                }
                ParserState::Reasoning => {
                    return vec![Event {
                        kind: EventKind::Reasoning,
                        text: delta.to_string(),
                        call: None,
                    }];
                }
                ParserState::Content => {
                    if !self.lead && !delta.ends_with('\n') {
                        return vec![Event {
                            kind: EventKind::Content,
                            text: delta.to_string(),
                            call: None,
                        }];
                    }
                }
            }
        }
        self.buf.push_str(delta);
        let mut out = Vec::new();
        loop {
            let moved = match self.state {
                ParserState::Reasoning => self.reasoning(&mut out),
                ParserState::Content => self.content(&mut out),
                ParserState::Call => self.call_step(&mut out),
            };
            if !moved {
                return out;
            }
        }
    }

    /// Python's `serve/models/glm5next.py::GlmParser.finish`.
    pub fn finish(&mut self) -> Vec<Event> {
        let mut out = Vec::new();
        while self.state == ParserState::Call && self.call_step(&mut out) {}
        if self.state == ParserState::Call {
            if self.stream_tools && self.call.is_some() && !self.first {
                out.push(Event {
                    kind: EventKind::ToolArgs,
                    text: "}".to_string(),
                    call: self.call.clone(),
                });
            }
            self.call = None;
            self.args = Map::new();
            self.key = String::new();
            self.schema = None;
            self.raw_parts = Vec::new();
            self.first = true;
            self.buf = String::new();
            self.state = ParserState::Content;
        }
        if !self.buf.is_empty() {
            let upto = self.buf.len();
            self.emit(&mut out, upto);
        }
        out
    }

    /// The parser state exposed by `serve/models/glm5next.py::GlmParser`.
    #[must_use]
    pub fn state(&self) -> ParserState {
        self.state
    }

    /// The buffered text exposed by `serve/models/glm5next.py::GlmParser`.
    #[must_use]
    pub fn buf(&self) -> &str {
        &self.buf
    }

    /// The call-seen flag exposed by `serve/models/glm5next.py::GlmParser`.
    #[must_use]
    pub fn calls_seen(&self) -> bool {
        self.calls_seen
    }

    fn text(&mut self, out: &mut Vec<Event>, kind: EventKind, upto: usize) {
        if upto > 0 {
            let text = self.buf[..upto].to_string();
            self.buf = self.buf[upto..].to_string();
            out.push(Event { kind, text, call: None });
        }
    }

    fn emit(&mut self, out: &mut Vec<Event>, upto: usize) {
        if upto > 0 && self.state == ParserState::Content {
            self.lead = false;
        }
        let kind = match self.state {
            ParserState::Reasoning => EventKind::Reasoning,
            ParserState::Content | ParserState::Call => EventKind::Content,
        };
        self.text(out, kind, upto);
    }

    fn start(&mut self, out: &mut Vec<Event>) {
        if self.stream_tools {
            out.push(Event {
                kind: EventKind::ToolStart,
                text: String::new(),
                call: self.call.clone(),
            });
        }
    }

    fn frag(&mut self, out: &mut Vec<Event>, name: &str, value: &Value) {
        if !self.stream_tools {
            return;
        }
        let piece = format!("{}: {}", py_json_dumps_text(name), py_json_dumps_value(value));
        let lead = if self.first { "{" } else { ", " };
        out.push(Event {
            kind: EventKind::ToolArgs,
            text: format!("{lead}{piece}"),
            call: self.call.clone(),
        });
        self.first = false;
    }

    fn commit(&mut self, out: &mut Vec<Event>) {
        let raw = self.raw_parts.concat();
        let text = raw.trim_matches('\n').to_string();
        let value = match &self.schema {
            Some(schema) if schema.as_object().is_some_and(|object| !object.is_empty()) => decode_param(&text, schema),
            _ => Value::String(text),
        };
        let key = self.key.clone();
        self.args.insert(key.clone(), value.clone());
        self.frag(out, &key, &value);
        self.key = String::new();
        self.schema = None;
        self.raw_parts = Vec::new();
    }

    fn end_call(&mut self, out: &mut Vec<Event>) {
        if let Some(call) = self.call.clone() {
            if self.stream_tools {
                out.push(Event {
                    kind: EventKind::ToolArgs,
                    text: if self.first { "{}" } else { "}" }.to_string(),
                    call: Some(call.clone()),
                });
            }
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
        self.call = None;
        self.args = Map::new();
        self.first = true;
    }

    fn new_call(&mut self, name: &str) -> ToolCall {
        self.next_id += 1;
        ToolCall {
            name: name.to_string(),
            arguments: Value::Object(Map::new()),
            id: format!("call_{:024x}", self.next_id),
        }
    }

    fn drop_open(&mut self) {
        if self.buf.starts_with(THINK) {
            self.buf = self.buf[THINK.len()..].to_string();
        }
    }

    fn reasoning(&mut self, out: &mut Vec<Event>) -> bool {
        if self.buf.is_empty() {
            return false;
        }
        if !self.buf.contains('<') {
            out.push(Event {
                kind: EventKind::Reasoning,
                text: std::mem::take(&mut self.buf),
                call: None,
            });
            return false;
        }
        self.drop_open();
        if let Some(end) = self.buf.find(THINK_END) {
            self.emit(out, end);
            self.buf = self.buf[THINK_END.len()..].to_string();
            self.state = ParserState::Content;
            return true;
        }
        let keep = hold_back(&self.buf, &HOLD);
        let upto = self.buf.len() - keep;
        self.emit(out, upto);
        false
    }

    fn content(&mut self, out: &mut Vec<Event>) -> bool {
        if self.lead {
            self.buf = self.buf.trim_start_matches('\n').to_string();
            if self.buf.is_empty() {
                return false;
            }
        }
        if self.buf.is_empty() {
            return false;
        }
        if !self.buf.contains('<') {
            if !self.buf.ends_with('\n') {
                self.lead = false;
                out.push(Event {
                    kind: EventKind::Content,
                    text: std::mem::take(&mut self.buf),
                    call: None,
                });
                return false;
            }
            let upto = self.buf.trim_end_matches('\n').len();
            if upto > 0 {
                self.lead = false;
                let text = self.buf[..upto].to_string();
                self.buf = self.buf[upto..].to_string();
                out.push(Event {
                    kind: EventKind::Content,
                    text,
                    call: None,
                });
            }
            return false;
        }
        let call = self.buf.find(CALL);
        let think = self.buf.find(THINK);
        if let Some(think_at) = think {
            if call.is_none_or(|call_at| think_at < call_at) {
                self.emit(out, think_at);
                self.buf = self.buf[THINK.len()..].to_string();
                self.state = ParserState::Reasoning;
                return true;
            }
        }
        if let Some(call_at) = call {
            let head = self.buf[..call_at].trim_end_matches('\n').to_string();
            if !head.is_empty() {
                self.lead = false;
            }
            out.push(Event {
                kind: EventKind::Content,
                text: head,
                call: None,
            });
            self.buf = self.buf[call_at + CALL.len()..].to_string();
            self.state = ParserState::Call;
            self.calls_seen = true;
            return true;
        }
        let keep = hold_back(&self.buf, &HOLD);
        let candidate_end = self.buf.len() - keep;
        let upto = self.buf[..candidate_end].trim_end_matches('\n').len();
        self.emit(out, upto);
        false
    }

    fn call_step(&mut self, out: &mut Vec<Event>) -> bool {
        let buf = self.buf.clone();
        if !self.key.is_empty() {
            if !buf.contains('<') {
                if !buf.is_empty() {
                    self.raw_parts.push(buf);
                    self.buf = String::new();
                }
                return false;
            }
            let Some(end) = buf.find(VALUE_END) else {
                let keep = hold_back(&buf, &VALUE_HOLD);
                let cut = buf.len() - keep;
                if cut > 0 {
                    self.raw_parts.push(buf[..cut].to_string());
                    self.buf = buf[cut..].to_string();
                }
                return false;
            };
            if end > 0 {
                self.raw_parts.push(buf[..end].to_string());
            }
            self.buf = buf[end + VALUE_END.len()..].to_string();
            self.commit(out);
            return true;
        }

        let key_at = buf.find(KEY);
        let call_end_at = buf.find(CALL_END);
        if call_end_at.is_none() && key_at.is_some_and(|key| key >= buf.len() - hold_back(&buf, &CALL_END_HOLD)) {
            return false;
        }

        if self.call.is_none() {
            if key_at.is_none() && call_end_at.is_none() {
                return false;
            }
            if let Some(end_at) = call_end_at {
                if key_at.is_none_or(|key| end_at < key) {
                    let name = py_strip(&buf[..end_at]).to_string();
                    self.call = Some(self.new_call(&name));
                    self.buf = buf[end_at + CALL_END.len()..].to_string();
                    self.start(out);
                    self.end_call(out);
                    self.state = ParserState::Content;
                    return true;
                }
            }
            let Some(key_at) = key_at else {
                return false;
            };
            let name = py_strip(&buf[..key_at]).to_string();
            self.call = Some(self.new_call(&name));
            self.start(out);
            self.buf = buf[key_at..].to_string();
            return true;
        }

        if let Some(end_at) = call_end_at {
            if key_at.is_none_or(|key| end_at < key) {
                self.buf = buf[end_at + CALL_END.len()..].to_string();
                self.end_call(out);
                self.state = ParserState::Content;
                return true;
            }
        }
        let Some(key_at) = key_at else {
            return false;
        };
        let after_key = key_at + KEY.len();
        let Some(end) = buf[after_key..].find(KEY_END).map(|relative| after_key + relative) else {
            return false;
        };
        let name = py_strip(&buf[after_key..end]).to_string();
        let Some(at) = buf[end..].find(VALUE).map(|relative| end + relative) else {
            return false;
        };
        self.key = name;
        let call_name = self.call.as_ref().map_or_else(String::new, |call| call.name.clone());
        self.schema = self
            .props
            .get(&call_name)
            .and_then(|properties| properties.get(&self.key))
            .filter(|schema| !schema.is_null())
            .cloned();
        self.buf = buf[at + VALUE.len()..].to_string();
        true
    }
}
