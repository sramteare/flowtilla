//! The Mistral 5 reply parser (basalt v0.10.0 `serve/models/mistral5.py`):
//! `[THINK]` reasoning the model opens itself and closes with `[/THINK]`, and
//! calls written `[TOOL_CALLS]NAME[ARGS]` then their arguments as one JSON
//! object, up to the next call or the reply's end. Text that may still grow
//! into a marker is held back.

use serde_json::{Map, Value};

use flowtilla_engine::shaping::{PState, ShapeParser};
use flowtilla_models::parse::{hold_back, py_strip, Event, EventKind, ToolCall};

/// Python `THINK` (`serve/models/mistral5.py::THINK`).
pub const THINK: &str = "[THINK]";
/// Python `THINK_END` (`serve/models/mistral5.py::THINK_END`).
pub const THINK_END: &str = "[/THINK]";
/// Python `CALL` (`serve/models/mistral5.py::CALL`).
pub const CALL: &str = "[TOOL_CALLS]";
/// Python `ARGS` (`serve/models/mistral5.py::ARGS`).
pub const ARGS: &str = "[ARGS]";
/// Python `EOS` (`serve/models/mistral5.py::EOS`).
pub const EOS: &str = "</s>";
/// Python `HOLD` (`serve/models/mistral5.py::HOLD`).
pub const HOLD: [&str; 5] = [THINK, THINK_END, CALL, ARGS, EOS];
/// Python `_CALL_HOLD` (`serve/models/mistral5.py::_CALL_HOLD`).
pub const CALL_HOLD: [&str; 2] = [CALL, EOS];

/// Python's `self.state` (`serve/models/mistral5.py::Mistral5Parser`): `"reasoning"`,
/// `"content"` or `"call"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mistral5State {
    /// `"reasoning"`
    Reasoning,
    /// `"content"`
    Content,
    /// `"call"`
    Call,
}

/// Incremental parser of the model's text (`serve/models/mistral5.py::Mistral5Parser`).
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)] // the five bools are the Python's five parser flags, each its own
pub struct Mistral5Parser {
    state: Mistral5State,
    buf: String,
    stream_tools: bool,
    call: Option<ToolCall>,
    name_done: bool,
    args: Vec<String>,
    in_str: bool,
    esc: bool,
    lead: bool,
    next_id: u64,
}

impl Mistral5Parser {
    /// `Mistral5Parser(thinking=..., tools=..., stream_tools=...)`
    /// (`serve/models/mistral5.py::Mistral5Parser.__init__`). The Python class
    /// never reads `thinking` or `tools` (the state always starts at
    /// `"content"`), so the arguments only keep the surface.
    #[must_use]
    pub fn new(thinking: bool, tools: Option<&Value>, stream_tools: bool) -> Self {
        let _ = thinking;
        let _ = tools;
        Self {
            state: Mistral5State::Content,
            buf: String::new(),
            stream_tools,
            call: None,
            name_done: false,
            args: Vec::new(),
            in_str: false,
            esc: false,
            lead: true,
            next_id: 0,
        }
    }

    /// Python `_emit` (`serve/models/mistral5.py::Mistral5Parser._emit`): an
    /// event for `text`, unless it is empty; while `lead` (nothing of the
    /// answer written yet), leading newlines of content are format.
    fn emit(&mut self, out: &mut Vec<Event>, kind: EventKind, text: &str) {
        if text.is_empty() {
            return;
        }
        let text = if kind == EventKind::Content && self.lead {
            let stripped = text.trim_start_matches('\n');
            if stripped.is_empty() {
                return;
            }
            self.lead = false;
            stripped
        } else {
            text
        };
        out.push(Event {
            kind,
            text: text.to_string(),
            call: None,
        });
    }

    /// Python `_end_call` (`serve/models/mistral5.py::Mistral5Parser._end_call`):
    /// the call's arguments, joined and stripped, as a JSON object; arguments
    /// that do not parse go back out as the text the model wrote. The
    /// `tool_call` reuses the `tool_start`/`tool_args` call's id.
    ///
    /// `rust_differs`: this decodes with `serde_json::from_str` where Python
    /// uses `json.loads`, so six shapes differ. `-0` is the integer `0` in
    /// Python but the float `-0.0` here. `NaN`, `Infinity` and
    /// `-Infinity` are accepted by Python and rejected here, so such
    /// arguments go back out as content text. Integers beyond the i64/u64
    /// range parse here as f64 (this `serde_json` has no
    /// `arbitrary_precision`) where Python keeps them exact, so the
    /// `tool_call` carries the f64. A lone `\u` surrogate escape is accepted
    /// by Python and rejected here, so such arguments go back out as
    /// content text. Numbers beyond f64 (such as `1e400`, inf in Python)
    /// are rejected here, so such arguments go back out as content text.
    /// Nesting beyond 128 levels is accepted by Python and rejected here,
    /// so such arguments go back out as content text.
    fn end_call(&mut self, out: &mut Vec<Event>) {
        let joined = self.args.join("");
        let raw = py_strip(&joined).to_string();
        let parsed: Option<Value> = if raw.is_empty() {
            Some(Value::Object(Map::new()))
        } else {
            serde_json::from_str::<Value>(&raw).ok()
        };
        let Some(call) = &self.call else {
            self.call = None;
            self.name_done = false;
            self.args = Vec::new();
            self.in_str = false;
            self.esc = false;
            return;
        };
        let (name, id) = (call.name.clone(), call.id.clone());
        if matches!(parsed, Some(Value::Object(_))) {
            out.push(Event {
                kind: EventKind::ToolCall,
                text: String::new(),
                call: Some(ToolCall {
                    name,
                    arguments: parsed.unwrap_or(Value::Null),
                    id,
                }),
            });
        } else {
            let text = format!("{CALL}{name}{ARGS}{raw}");
            self.emit(out, EventKind::Content, &text);
        }
        self.call = None;
        self.name_done = false;
        self.args = Vec::new();
        self.in_str = false;
        self.esc = false;
    }

    /// Python `_next_call` (`serve/models/mistral5.py::Mistral5Parser._next_call`):
    /// where the next call starts in a call's arguments: the first `[TOOL_CALLS]`
    /// outside a JSON string (`-1`: none). The string state is kept across
    /// calls for the text passed.
    fn next_call(&mut self, buf: &str) -> isize {
        let mut in_str = self.in_str;
        let mut esc = self.esc;
        for (i, c) in buf.char_indices() {
            if in_str {
                if esc {
                    esc = false;
                } else if c == '\\' {
                    esc = true;
                } else if c == '"' {
                    in_str = false;
                }
            } else if c == '"' {
                in_str = true;
            } else if c == '[' && buf[i..].starts_with(CALL) {
                self.in_str = false;
                self.esc = false;
                return isize::try_from(i).unwrap_or(isize::MAX);
            }
        }
        self.in_str = in_str;
        self.esc = esc;
        -1
    }

    /// Python `_step` (`serve/models/mistral5.py::Mistral5Parser._step`): one
    /// state step, returning whether more may follow in the buffer.
    fn step(&mut self, out: &mut Vec<Event>) -> bool {
        if self.buf.is_empty() {
            return false;
        }
        let buf = std::mem::take(&mut self.buf);
        match self.state {
            Mistral5State::Reasoning => {
                if let Some(end) = buf.find(THINK_END) {
                    self.emit(out, EventKind::Reasoning, &buf[..end]);
                    self.buf = buf[end + THINK_END.len()..].to_string();
                    self.state = Mistral5State::Content;
                    return true;
                }
                let keep = hold_back(&buf, &HOLD);
                let cut = buf.len() - keep;
                self.emit(out, EventKind::Reasoning, &buf[..cut]);
                self.buf = buf[cut..].to_string();
                false
            }
            Mistral5State::Content => {
                let think = buf.find(THINK);
                let call = buf.find(CALL);
                if let Some(think_at) = think {
                    if call.is_none_or(|call_at| think_at < call_at) {
                        self.emit(out, EventKind::Content, &buf[..think_at]);
                        self.buf = buf[think_at + THINK.len()..].to_string();
                        self.state = Mistral5State::Reasoning;
                        return true;
                    }
                }
                if let Some(call_at) = call {
                    let text: &str = if self.lead {
                        buf[..call_at].trim_end_matches('\n')
                    } else {
                        &buf[..call_at]
                    };
                    self.emit(out, EventKind::Content, text);
                    self.buf = buf[call_at + CALL.len()..].to_string();
                    self.state = Mistral5State::Call;
                    return true;
                }
                let keep = hold_back(&buf, &HOLD);
                let cut = buf.len() - keep;
                self.emit(out, EventKind::Content, &buf[..cut]);
                self.buf = buf[cut..].to_string();
                false
            }
            Mistral5State::Call => {
                if !self.name_done {
                    let Some(at) = buf.find(ARGS) else {
                        self.buf = buf;
                        return false;
                    };
                    let name = py_strip(&buf[..at]).to_string();
                    let call = ToolCall {
                        name,
                        arguments: Value::Object(Map::new()),
                        id: self.next_id(),
                    };
                    self.call = Some(call.clone());
                    self.name_done = true;
                    self.buf = buf[at + ARGS.len()..].to_string();
                    if self.stream_tools {
                        out.push(Event {
                            kind: EventKind::ToolStart,
                            text: String::new(),
                            call: Some(call),
                        });
                    }
                    return true;
                }
                let nxt = self.next_call(&buf);
                let piece: &str = if nxt >= 0 {
                    &buf[..usize::try_from(nxt).unwrap_or(0)]
                } else {
                    let keep = hold_back(&buf, &CALL_HOLD);
                    &buf[..buf.len() - keep]
                };
                if !piece.is_empty() {
                    self.args.push(piece.to_string());
                    if self.stream_tools {
                        if let Some(call) = &self.call {
                            out.push(Event {
                                kind: EventKind::ToolArgs,
                                text: piece.to_string(),
                                call: Some(call.clone()),
                            });
                        }
                    }
                }
                let rest = buf[piece.len()..].to_string();
                if nxt >= 0 {
                    self.buf = rest;
                    self.end_call(out);
                    self.buf = self.buf[CALL.len()..].to_string();
                    return true;
                }
                self.buf = rest;
                false
            }
        }
    }

    /// Python `feed` (`serve/models/mistral5.py::Mistral5Parser.feed`): the
    /// events of one delta.
    pub fn feed(&mut self, delta: &str) -> Vec<Event> {
        self.buf.push_str(delta);
        let mut out: Vec<Event> = Vec::new();
        while self.step(&mut out) {}
        out
    }

    /// Python `finish` (`serve/models/mistral5.py::Mistral5Parser.finish`): end
    /// of generation: the state in flight ends here.
    pub fn finish(&mut self) -> Vec<Event> {
        let mut out: Vec<Event> = Vec::new();
        while self.step(&mut out) {}
        if self.state == Mistral5State::Call {
            if self.name_done {
                let rest = std::mem::take(&mut self.buf);
                self.args.push(rest);
                self.end_call(&mut out);
            } else {
                let rest = std::mem::take(&mut self.buf);
                let text = format!("{CALL}{rest}");
                self.emit(&mut out, EventKind::Content, &text);
            }
            self.state = Mistral5State::Content;
        }
        if !self.buf.is_empty() {
            let kind = match self.state {
                Mistral5State::Reasoning => EventKind::Reasoning,
                Mistral5State::Content | Mistral5State::Call => EventKind::Content,
            };
            let rest = std::mem::take(&mut self.buf);
            self.emit(&mut out, kind, &rest);
        }
        out
    }

    /// The parser's state: Python `self.state` (`serve/models/mistral5.py::Mistral5Parser`).
    #[must_use]
    pub fn state(&self) -> Mistral5State {
        self.state
    }

    /// The text the parser holds back: Python `self.buf` (`serve/models/mistral5.py::Mistral5Parser`).
    #[must_use]
    pub fn buf(&self) -> &str {
        &self.buf
    }

    /// The id of the next announced call: Python's `ToolCall` id is a random
    /// uuid, the crate has no `uuid`, so it counts like `GlimmerParser::next_id`
    /// does (ids are not compared, except for the sharing rule).
    fn next_id(&mut self) -> String {
        self.next_id += 1;
        format!("call_{:024x}", self.next_id)
    }
}

impl ShapeParser for Mistral5Parser {
    fn feed(&mut self, delta: &str, _final_: bool) -> Vec<Event> {
        // Python's `Mistral5Parser.feed(delta)` takes no final flag: it holds
        // text back while it may still be the start of a marker and `finish`
        // flushes what is left.
        Mistral5Parser::feed(self, delta)
    }

    fn finish(&mut self) -> Vec<Event> {
        Mistral5Parser::finish(self)
    }

    fn state(&self) -> PState {
        match Mistral5Parser::state(self) {
            Mistral5State::Reasoning => PState::Reasoning,
            Mistral5State::Content => PState::Content,
            Mistral5State::Call => PState::Call,
        }
    }

    fn buf(&mut self) -> &str {
        Mistral5Parser::buf(self)
    }

    fn ends_in_a_quote(&self) -> bool {
        // The Python parser has no `line`, like `GlimmerParser`: a parser
        // without a `line` never ends in a quote.
        false
    }
}
