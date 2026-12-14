//! Later rounds port the dialect output parser (basalt @ 0db0a4faa `serve/models/deepseek41.py`).

// ---- R4 ----

// TEMP until R3: the DSML marker strings of
// basalt @ 0db0a4faa serve/models/deepseek41.py 15-26 (the token names from
// serve/models/deepseek41_encoding.py 31-35, 431-433). The integration step
// swaps them for the R3 constants of the same names.
const THINK_END_R4: &str = "</think>";
const CALLS_START_R4: &str = "<｜DSML｜ calls>";
const CALLS_END_R4: &str = "</｜DSML｜ calls>";
const INVOKE_START_R4: &str = "<｜DSML｜ invoke";
const INVOKE_END_R4: &str = "</｜DSML｜ invoke>";
const PARAM_END_R4: &str = "</｜DSML｜ parameter>";
const CALLS_GAP_R4: &str = "\n\n";
const INVOKE_PREFIX_R4: &str = "<｜DSML｜ invoke name=\"";
const PARAM_PREFIX_R4: &str = "<｜DSML｜ parameter name=\"";

use serde_json::{Map, Value};

use crate::deepseek41_tools::to_json;
use crate::parse::{Event, EventKind, ParserState, ToolCall};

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
    let rest = s.strip_prefix(INVOKE_PREFIX_R4)?;
    let quote = rest.find('"')?;
    if !rest[quote + 1..].starts_with('>') {
        return None;
    }
    Some((rest[..quote].to_string(), INVOKE_PREFIX_R4.len() + quote + 2))
}

/// Python `PARAM_HEAD` (basalt @ 0db0a4faa serve/models/deepseek41.py 24) as
/// a prefix scanner: the text starts with `<｜DSML｜ parameter name="`, holds
/// a name without a quote and ends `" string="` plus `true">` or `false">`;
/// the name, whether the value is a string, and the bytes consumed.
fn scan_param_head(s: &str) -> Option<(String, bool, usize)> {
    let rest = s.strip_prefix(PARAM_PREFIX_R4)?;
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
    let end = PARAM_PREFIX_R4.len() + quote + 1 + " string=\"".len() + head_len;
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
                            self.emit_args(&mut out, &to_json(&Value::String(self.pvalue.clone())));
                        }
                    }
                    self.emit_args(&mut out, "}");
                    self.call = None;
                } else if !self.block_called {
                    out.push(Event {
                        kind: EventKind::Content,
                        text: format!("{CALLS_START_R4}{}", self.buf),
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
        let end = self.buf.find(THINK_END_R4);
        let calls = self.buf.find(CALLS_START_R4);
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
                self.buf = self.buf[e + THINK_END_R4.len()..].to_string();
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
            self.buf = self.buf[c + CALLS_START_R4.len()..].to_string();
            self.state = ParserState::Call;
            self.sub = Sub::Between;
            self.block_called = false;
            return true;
        }
        let gap_start = format!("{CALLS_GAP_R4}{CALLS_START_R4}");
        let keep = hold_back(&self.buf, &[THINK_END_R4, &gap_start, CALLS_START_R4]);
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
        if let Some(c) = self.buf.find(CALLS_START_R4) {
            let text = self.buf[..c].trim_end_matches('\n');
            if !text.is_empty() {
                out.push(Event {
                    kind: EventKind::Content,
                    text: text.to_string(),
                    call: None,
                });
            }
            self.buf = self.buf[c + CALLS_START_R4.len()..].to_string();
            self.state = ParserState::Call;
            self.sub = Sub::Between;
            self.block_called = false;
            return true;
        }
        let keep = hold_back(&self.buf, &[&format!("{CALLS_GAP_R4}{CALLS_START_R4}"), CALLS_START_R4]);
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
        let s = self.buf.trim_start().to_string();
        if let Some(rest) = s.strip_prefix(CALLS_END_R4) {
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
        let waiting = CALLS_END_R4.starts_with(s.as_str())
            || INVOKE_PREFIX_R4.starts_with(s.as_str())
            || (s.starts_with(INVOKE_PREFIX_R4) && !s.contains('>') && !s.contains('\n'));
        if !s.is_empty() && !waiting {
            // Not a call block: the opener is text, or - after a first call -
            // the stray text is the answer again.
            if self.block_called {
                self.buf = s;
            } else {
                out.push(Event {
                    kind: EventKind::Content,
                    text: CALLS_START_R4.to_string(),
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
        let s = self.buf.trim_start().to_string();
        if let Some(rest) = s.strip_prefix(INVOKE_END_R4) {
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
            || INVOKE_END_R4.starts_with(s.as_str())
            || PARAM_PREFIX_R4.starts_with(s.as_str())
            || (s.starts_with(PARAM_PREFIX_R4) && !s.contains('>') && !s.contains('\n'));
        if waiting {
            // A tag still arriving.
            return false;
        }
        // A malformed tag or unexpected text inside an invoke: close the
        // streamed JSON (no tool_call) and recover.
        self.emit_args(out, "}");
        self.call = None;
        if s.starts_with(CALLS_END_R4)
            || CALLS_END_R4.starts_with(s.as_str())
            || s.starts_with(INVOKE_START_R4)
            || INVOKE_START_R4.starts_with(s.as_str())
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
        if let Some(end) = self.buf.find(PARAM_END_R4) {
            let text = self.buf[..end].to_string();
            self.pvalue.push_str(&text);
            let parsed = value_of(&self.pvalue, self.pstring);
            self.args.insert(self.pname.clone(), parsed.clone());
            if self.pstring {
                self.emit_args(out, &(json_str_inner(&text) + "\""));
            } else {
                self.emit_args(out, &to_json(&parsed));
            }
            self.buf = self.buf[end + PARAM_END_R4.len()..].to_string();
            self.sub = Sub::Invoke;
            return true;
        }
        let keep = hold_back(&self.buf, &[PARAM_END_R4]);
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
