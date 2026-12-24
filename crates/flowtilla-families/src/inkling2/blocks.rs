use std::sync::OnceLock;

use fancy_regex::Regex;
use serde_json::{Map, Value};

use flowtilla_models::dialect_shared::hold_back;
use flowtilla_models::parse::{py_json_dumps_compact, py_strip, Event, EventKind, JsonPrefix, ToolCall};

use super::dialect::{END, HEADER, TEXT, THINK, TOOL_ERROR, TOOL_JSON, TOOL_TEXT};

static NAME_RE: OnceLock<Regex> = OnceLock::new();
static ARGS_RE: OnceLock<Regex> = OnceLock::new();

fn name_re() -> &'static Regex {
    NAME_RE.get_or_init(|| {
        Regex::new(r#"^\s*\{\s*"name"\s*:\s*("(?:[^"\\]|\\.)*")"#)
            .unwrap_or_else(|error| panic!("invalid static tool-name regex: {error}"))
    })
}

fn args_re() -> &'static Regex {
    ARGS_RE.get_or_init(|| {
        Regex::new(r#""args"\s*:"#).unwrap_or_else(|error| panic!("invalid static tool-args regex: {error}"))
    })
}

fn earliest(text: &str, markers: &[&str]) -> Option<usize> {
    markers.iter().filter_map(|marker| text.find(*marker)).min()
}

/// The block structure of the model's text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockState {
    Between,
    Reasoning,
    Content,
    Name,
    Call,
    LiteralCall,
}

/// The incremental Inkling 2 block parser.
#[derive(Debug)]
pub struct Blocks {
    state: BlockState,
    buf: String,
    stream_tools: bool,
    calls: bool,
    call: Option<ToolCall>,
    head: String,
    raw: String,
    streamed: usize,
    json: JsonPrefix,
    fed: usize,
    started: bool,
    next_id: u64,
}

impl Blocks {
    /// Python's `serve/models/inkling2.py::_Blocks.__init__` (lines 40-51).
    #[must_use]
    pub fn new(_thinking: bool, tools: Option<&Value>, stream_tools: bool) -> Self {
        let calls = matches!(tools, Some(Value::Array(items)) if !items.is_empty());
        Self {
            state: BlockState::Between,
            buf: String::new(),
            stream_tools,
            calls,
            call: None,
            head: String::new(),
            raw: String::new(),
            streamed: 0,
            json: JsonPrefix::new(),
            fed: 0,
            started: false,
            next_id: 0,
        }
    }

    /// Python's `serve/models/inkling2.py::_Blocks.feed` (lines 233-246).
    pub fn feed(&mut self, delta: &str) -> Vec<Event> {
        self.buf.push_str(delta);
        let mut out = Vec::new();
        loop {
            let more = match self.state {
                BlockState::Between => self.between(&mut out),
                BlockState::Reasoning => self.text(&mut out, EventKind::Reasoning),
                BlockState::Content => self.text(&mut out, EventKind::Content),
                BlockState::Name => self.name_step(&mut out),
                BlockState::Call | BlockState::LiteralCall => self.call_step(&mut out),
            };
            if !more {
                return out;
            }
        }
    }

    /// Python's `serve/models/inkling2.py::_Blocks.finish` (lines 248-274).
    pub fn finish(&mut self) -> Vec<Event> {
        let mut out = Vec::new();
        if self.state == BlockState::Call {
            let pending = std::mem::take(&mut self.buf);
            if self.whole() {
                self.start(&mut out);
                self.stream_args(&mut out);
                self.end_call(&mut out);
            } else if self.stream_tools && self.call.is_some() && self.started {
                self.stream_args(&mut out);
                let close = if self.streamed == 0 {
                    "{}".to_string()
                } else {
                    self.json.closer.clone()
                };
                if !close.is_empty() {
                    out.push(Event {
                        kind: EventKind::ToolArgs,
                        text: close,
                        call: self.call.clone(),
                    });
                }
            } else if self.call.as_ref().is_some_and(|call| call.name.is_empty()) && !self.started {
                let mut text = TOOL_JSON.to_string();
                text.push_str(&self.raw);
                text.push_str(&pending);
                out.push(Event {
                    kind: EventKind::Content,
                    text,
                    call: None,
                });
            }
            self.call = None;
        } else if self.state == BlockState::Name {
            if !py_strip(&self.buf).is_empty() {
                out.push(Event {
                    kind: EventKind::Content,
                    text: self.buf.clone(),
                    call: None,
                });
            }
        } else if !self.buf.is_empty() && self.buf != HEADER {
            let kind = if self.state == BlockState::Reasoning {
                EventKind::Reasoning
            } else {
                EventKind::Content
            };
            let text = if self.buf.starts_with(HEADER) {
                self.buf[HEADER.len()..].to_string()
            } else {
                self.buf.clone()
            };
            out.push(Event { kind, text, call: None });
        }
        self.buf.clear();
        out
    }

    /// The current parser state.
    #[must_use]
    pub fn state(&self) -> BlockState {
        self.state
    }

    /// The buffered text.
    #[must_use]
    pub fn buf(&self) -> &str {
        &self.buf
    }

    /// Python's `serve/models/inkling2.py::_Blocks._text` (lines 54-72).
    fn text(&mut self, out: &mut Vec<Event>, kind: EventKind) -> bool {
        let end = self.buf.find(END);
        let cut = earliest(self.buf.as_str(), &[HEADER, TOOL_JSON]);
        if let Some(cut) = cut {
            if end.is_none_or(|end| cut < end) {
                if cut > 0 {
                    out.push(Event {
                        kind,
                        text: self.buf[..cut].to_string(),
                        call: None,
                    });
                }
                self.buf = self.buf[cut..].to_string();
                self.state = BlockState::Between;
                return true;
            }
        }
        if let Some(end) = end {
            if end > 0 {
                out.push(Event {
                    kind,
                    text: self.buf[..end].to_string(),
                    call: None,
                });
            }
            self.buf = self.buf[end + END.len()..].to_string();
            self.state = BlockState::Between;
            return true;
        }
        let keep = hold_back(&self.buf, &[END, HEADER, TOOL_JSON]);
        let cut = self.buf.len() - keep;
        if cut > 0 {
            out.push(Event {
                kind,
                text: self.buf[..cut].to_string(),
                call: None,
            });
            self.buf = self.buf[cut..].to_string();
        }
        false
    }

    /// Python's `serve/models/inkling2.py::_Blocks._between` (lines 74-112).
    fn between(&mut self, out: &mut Vec<Event>) -> bool {
        if self.buf.is_empty() {
            return false;
        }
        if self.buf.starts_with(END) {
            self.buf = self.buf[END.len()..].to_string();
            return true;
        }
        if self.buf.starts_with(TOOL_JSON) {
            self.open_call(out, "");
            self.buf = self.buf[TOOL_JSON.len()..].to_string();
            return true;
        }
        if !self.buf.starts_with(HEADER) {
            if [HEADER, TOOL_JSON, END]
                .iter()
                .any(|marker| marker.starts_with(self.buf.as_str()))
            {
                return false;
            }
            let stray = earliest(self.buf.as_str(), &[HEADER, TOOL_JSON, END]);
            let (text, has_stray) = match stray {
                Some(at) => (self.buf[..at].to_string(), true),
                None => (self.buf.clone(), false),
            };
            let keep = if has_stray {
                0
            } else {
                hold_back(&text, &[HEADER, TOOL_JSON, END])
            };
            let cut = text.len() - keep;
            if cut > 0 {
                out.push(Event {
                    kind: EventKind::Content,
                    text: text[..cut].to_string(),
                    call: None,
                });
            }
            self.buf = self.buf[cut..].to_string();
            return has_stray;
        }
        let rest = self.buf[HEADER.len()..].to_string();
        if let Some(stripped) = rest.strip_prefix(TOOL_JSON) {
            self.open_call(out, "");
            self.buf = stripped.to_string();
            return true;
        }
        for (tag, state) in [
            (THINK, BlockState::Reasoning),
            (TEXT, BlockState::Content),
            (TOOL_ERROR, BlockState::Content),
            (TOOL_TEXT, BlockState::Content),
        ] {
            if let Some(stripped) = rest.strip_prefix(tag) {
                self.buf = stripped.to_string();
                self.state = state;
                return true;
            }
            if tag.starts_with(rest.as_str()) {
                return false;
            }
        }
        if rest.starts_with("<|") {
            if [TOOL_JSON, END].iter().any(|tag| tag.starts_with(rest.as_str())) {
                return false;
            }
            self.buf = rest;
            self.state = BlockState::Content;
            return true;
        }
        self.buf = rest;
        self.state = if self.calls {
            BlockState::Name
        } else {
            BlockState::Content
        };
        true
    }

    /// Python's `serve/models/inkling2.py::_Blocks._name` (lines 115-129).
    fn name_step(&mut self, out: &mut Vec<Event>) -> bool {
        let at = self.buf.find(TOOL_JSON);
        let end = self.buf.find(END);
        let cut = earliest(self.buf.as_str(), &[END, HEADER]);
        if let Some(cut) = cut {
            if at.is_none_or(|at| cut < at) {
                if cut > 0 {
                    out.push(Event {
                        kind: EventKind::Content,
                        text: self.buf[..cut].to_string(),
                        call: None,
                    });
                }
                let skip = if end == Some(cut) { END.len() } else { 0 };
                self.buf = self.buf[cut + skip..].to_string();
                self.state = BlockState::Between;
                return true;
            }
        }
        let Some(at) = at else {
            return false;
        };
        let name = py_strip(&self.buf[..at]).to_string();
        self.open_call(out, &name);
        self.buf = self.buf[at + TOOL_JSON.len()..].to_string();
        true
    }

    /// Python's `serve/models/inkling2.py::_Blocks._open_call` (lines 131-139).
    fn open_call(&mut self, out: &mut Vec<Event>, name: &str) {
        if !self.calls {
            out.push(Event {
                kind: EventKind::Content,
                text: TOOL_JSON.to_string(),
                call: None,
            });
            self.state = BlockState::LiteralCall;
            return;
        }
        let call = self.new_call(name);
        self.call = Some(call);
        self.state = BlockState::Call;
        self.head.clear();
        self.raw.clear();
        self.streamed = 0;
        self.started = false;
        self.json = JsonPrefix::new();
        self.fed = 0;
        self.start(out);
    }

    /// Python's `serve/models/inkling2.py::_Blocks._start` (lines 141-156).
    fn start(&mut self, out: &mut Vec<Event>) {
        if self.started {
            return;
        }
        if self.call.as_ref().is_none_or(|call| call.name.is_empty()) {
            let Some(captures) = name_re().captures(&self.raw).ok().flatten() else {
                return;
            };
            let Some(group) = captures.get(1) else {
                return;
            };
            let Ok(name) = serde_json::from_str::<String>(group.as_str()) else {
                return;
            };
            let Some(call) = self.call.as_mut() else {
                return;
            };
            call.name = name;
        }
        if !self.stream_tools {
            return;
        }
        self.started = true;
        out.push(Event {
            kind: EventKind::ToolStart,
            text: String::new(),
            call: self.call.clone(),
        });
    }

    /// Python's `serve/models/inkling2.py::_Blocks._args_text` (lines 158-165).
    fn args_text(&mut self) -> Option<String> {
        if self.head.is_empty() {
            let found = args_re().find(&self.raw).ok().flatten()?;
            self.head = self.raw[..found.end()].to_string();
        }
        Some(self.raw[self.head.len()..].to_string())
    }

    /// Python's `serve/models/inkling2.py::_Blocks._stream_args` (lines 167-177).
    fn stream_args(&mut self, out: &mut Vec<Event>) {
        let Some(args) = self.args_text() else {
            return;
        };
        self.json.feed(&args[self.fed..]);
        self.fed = args.len();
        if self.started && self.json.safe > self.streamed {
            let safe = self.json.safe;
            out.push(Event {
                kind: EventKind::ToolArgs,
                text: args[self.streamed..safe].to_string(),
                call: self.call.clone(),
            });
            self.streamed = safe;
        }
    }

    /// Python's `serve/models/inkling2.py::_Blocks._call` (lines 179-197).
    fn call_step(&mut self, out: &mut Vec<Event>) -> bool {
        let end = self.buf.find(END);
        let (take, rest) = if let Some(end) = end {
            (self.buf[..end].to_string(), self.buf[end + END.len()..].to_string())
        } else {
            let keep = hold_back(&self.buf, &[END]);
            let cut = self.buf.len() - keep;
            (self.buf[..cut].to_string(), self.buf[cut..].to_string())
        };
        self.buf = rest;
        if self.state == BlockState::LiteralCall {
            if !take.is_empty() {
                out.push(Event {
                    kind: EventKind::Content,
                    text: take,
                    call: None,
                });
            }
            if end.is_some() {
                self.state = BlockState::Between;
            }
            return end.is_some();
        }
        self.raw.push_str(&take);
        self.start(out);
        self.stream_args(out);
        if end.is_none() {
            return false;
        }
        self.end_call(out);
        self.state = BlockState::Between;
        true
    }

    /// Python's `serve/models/inkling2.py::_Blocks._end_call` (lines 199-221).
    fn end_call(&mut self, out: &mut Vec<Event>) {
        let obj = serde_json::from_str::<Value>(&self.raw).ok();
        let object = obj.as_ref().and_then(Value::as_object);
        let Some(call) = self.call.clone() else {
            return;
        };
        let mut name = object
            .and_then(|map| map.get("name"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if name.is_empty() {
            name.clone_from(&call.name);
        }
        let mut args = match object {
            Some(map) => map.get("args").cloned().unwrap_or_else(|| Value::Object(Map::new())),
            None => Value::Object(Map::new()),
        };
        if !args.is_object() {
            args = Value::Object(Map::new());
        }
        if name.is_empty() || (call.name.is_empty() && object.is_none()) {
            let mut text = TOOL_JSON.to_string();
            text.push_str(&self.raw);
            out.push(Event {
                kind: EventKind::Content,
                text,
                call: None,
            });
            self.call = None;
            return;
        }
        let call_id = call.id.clone();
        if let Some(current) = self.call.as_mut() {
            current.name.clone_from(&name);
        }
        for event in out.iter_mut() {
            if let Some(event_call) = event.call.as_mut() {
                if event_call.id == call_id {
                    event_call.name.clone_from(&name);
                }
            }
        }
        if self.stream_tools {
            if !self.started {
                self.started = true;
                out.push(Event {
                    kind: EventKind::ToolStart,
                    text: String::new(),
                    call: self.call.clone(),
                });
            }
            if self.streamed == 0 {
                out.push(Event {
                    kind: EventKind::ToolArgs,
                    text: py_json_dumps_compact(&args),
                    call: self.call.clone(),
                });
            }
        }
        out.push(Event {
            kind: EventKind::ToolCall,
            text: String::new(),
            call: Some(ToolCall {
                name,
                arguments: args,
                id: call_id,
            }),
        });
        self.call = None;
    }

    /// Python's `serve/models/inkling2.py::_Blocks._whole` (lines 223-230).
    fn whole(&self) -> bool {
        let Ok(Value::Object(object)) = serde_json::from_str::<Value>(&self.raw) else {
            return false;
        };
        if !matches!(object.get("args"), Some(Value::Object(_))) {
            return false;
        }
        match object.get("name") {
            Some(Value::String(name)) => !name.is_empty(),
            _ => self.call.as_ref().is_some_and(|call| !call.name.is_empty()),
        }
    }

    fn new_call(&mut self, name: &str) -> ToolCall {
        self.next_id += 1;
        ToolCall {
            name: name.to_string(),
            arguments: Value::Object(Map::new()),
            id: format!("call_{:024x}", self.next_id),
        }
    }
}
