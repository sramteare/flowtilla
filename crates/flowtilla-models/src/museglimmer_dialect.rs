//! The Muse Glimmer dialect (basalt v0.10.0 `serve/models/museglimmer.py`):
//! the model's Jinja chat template, and a reply made of messages to
//! recipients. The prompt ends with `<|start|>assistant`; the model writes
//! each message's header ` to=RECIPIENT<|message|>`, its body, then `<|eom|>`
//! (more messages follow, each opened with `<|start|>assistant`) or `<|eot|>`
//! (the turn is over). Recipient `self` is reasoning, `user` the answer,
//! `commentary` text shown while the model goes on working, and any other
//! name a tool call whose body is a block of `<atem:invoke>` elements with
//! `<atem:parameter>` children.
//!
//! The template takes `reasoning_effort` as low, medium, high or xhigh (a
//! reasoning strength of 8, 32, 256 or 512) and has no switch that turns the
//! reasoning off.

use fancy_regex::Regex;
use serde_json::{Map, Value};
use std::sync::OnceLock;

use crate::parse::{decode_param, hold_back, tool_properties, Event, EventKind, ToolCall};
use crate::pyfmt;
use crate::qwen4_dialect::EffortInput;
use crate::qwen_dialect::Caps;

// ------------------------------------------------------------- constants

/// Python `BOS` (basalt v0.10.0 museglimmer.py:27).
pub const BOS: &str = "<|begin_of_text|>";
/// Python `START` (basalt v0.10.0 museglimmer.py:28).
pub const START: &str = "<|start|>";
/// Python `MESSAGE` (basalt v0.10.0 museglimmer.py:29).
pub const MESSAGE: &str = "<|message|>";
/// Python `EOM` (basalt v0.10.0 museglimmer.py:30).
pub const EOM: &str = "<|eom|>";
/// Python `EOT` (basalt v0.10.0 museglimmer.py:31).
pub const EOT: &str = "<|eot|>";
/// Python `END_TEXT` (basalt v0.10.0 museglimmer.py:32).
pub const END_TEXT: &str = "<|end_of_text|>";
/// Python `ROLE` (basalt v0.10.0 museglimmer.py:33).
pub const ROLE: &str = "assistant";
/// Python `CALLS` (basalt v0.10.0 museglimmer.py:34).
pub const CALLS: &str = "<atem:function_calls>";
/// Python `CALLS_END` (basalt v0.10.0 museglimmer.py:35).
pub const CALLS_END: &str = "</atem:function_calls>";
/// Python `INVOKE_END` (basalt v0.10.0 museglimmer.py:36).
pub const INVOKE_END: &str = "</atem:invoke>";
/// Python `PARAM_END` (basalt v0.10.0 museglimmer.py:37).
pub const PARAM_END: &str = "</atem:parameter>";
/// Python `IMAGE_PAD` (basalt v0.10.0 museglimmer.py:38).
pub const IMAGE_PAD: &str = "<|patch|>";
/// Python `VIDEO_PAD` (basalt v0.10.0 museglimmer.py:39).
pub const VIDEO_PAD: &str = "<|video|>";
/// Python `IMAGE_START` (basalt v0.10.0 museglimmer.py:40).
pub const IMAGE_START: &str = "<|image_start|>";
/// Python `IMAGE_END` (basalt v0.10.0 museglimmer.py:40).
pub const IMAGE_END: &str = "<|image_end|>";
/// Python `VID_START` (basalt v0.10.0 museglimmer.py:41).
pub const VID_START: &str = "<|vid_start|>";
/// Python `VID_END` (basalt v0.10.0 museglimmer.py:41).
pub const VID_END: &str = "<|vid_end|>";
/// Python `VID_SEP` (basalt v0.10.0 museglimmer.py:41).
pub const VID_SEP: &str = "<|vid_frame_separator|>";
/// Python `OWN_TOKENS` (basalt v0.10.0 museglimmer.py:42).
pub const OWN_TOKENS: [&str; 8] = [BOS, END_TEXT, START, MESSAGE, EOM, EOT, IMAGE_PAD, VIDEO_PAD];
/// Python `MARK0` (basalt v0.10.0 museglimmer.py:43): the marks of the
/// dialect's own tokens while a message is rendered.
pub const MARK0: u32 = 0xF2600;
/// Python `EFFORTS` (basalt v0.10.0 museglimmer.py:44): the reasoning
/// strengths of the four effort levels, in the template's order.
pub const EFFORTS: [(&str, i64); 4] = [("low", 8), ("medium", 32), ("high", 256), ("xhigh", 512)];

// ------------------------------------------------------ class attributes

/// Python `MuseGlimmer.name` (basalt v0.10.0 museglimmer.py:238).
pub const NAME: &str = "museglimmer";
/// Python `MuseGlimmer.stop_texts` (basalt v0.10.0 museglimmer.py:239).
pub const STOP_TEXTS: [&str; 2] = [EOT, END_TEXT];
/// Python `MuseGlimmer.reasoning_close` (basalt v0.10.0 museglimmer.py:241):
/// reasoning that reached its budget ends its message; the next message opens
/// and the model names its recipient. `concat!` takes literals only, so the
/// three fragments are spelled out; `EOM`, `START` and `ROLE` above hold the
/// same strings (the corpus test pins all four).
pub const REASONING_CLOSE: &str = concat!("<|eom|>", "<|start|>", "assistant");
/// Python `MuseGlimmer.answer_lead` (basalt v0.10.0 museglimmer.py:242).
pub const ANSWER_LEAD: &str = "";
/// Python `MuseGlimmer.call_newlines` (basalt v0.10.0 museglimmer.py:243).
pub const CALL_NEWLINES: i64 = 0;
/// Python `MuseGlimmer.video_marker` (basalt v0.10.0 museglimmer.py:247).
pub const VIDEO_MARKER: &str = VIDEO_PAD;
/// Python `MuseGlimmer.in_engine_vision` (basalt v0.10.0 museglimmer.py:248).
pub const IN_ENGINE_VISION: bool = true;
/// Python `MuseGlimmer.vision_layers_key` (basalt v0.10.0 museglimmer.py:249):
/// the tower is stored with the text tensors (v.*).
pub const VISION_LAYERS_KEY: &str = "museglimmer.vision.block_count";
/// Python `MuseGlimmer.caps` (basalt v0.10.0 museglimmer.py:252-253):
/// `chat_template.jinja` has tools and several calls per turn, four effort
/// levels, system messages, and every assistant message's `reasoning_content`
/// kept in the prompt.
pub const CAPS: Caps = Caps {
    supports_tool_calls: true,
    supports_parallel_tool_calls: true,
    supports_reasoning_effort: true,
    supports_system_role: true,
    supports_preserve_reasoning: true,
};

// --------------------------------------------------------------- helpers

/// Python `MuseGlimmer.effort_level` (basalt v0.10.0 museglimmer.py:255-264):
/// the frontend's level as the template takes it - low, medium and high are
/// its own, max is its xhigh; a number is the level of the nearest reasoning
/// strength (8, 32, 256, 512). A tie goes to the FIRST of [`EFFORTS`] in
/// order (low, medium, high, xhigh), as Python's `min` keeps the first
/// minimum of the dict's iteration order.
#[must_use]
pub fn effort_level(level: &EffortInput) -> String {
    match level {
        EffortInput::Int(n) => {
            let mut best = EFFORTS[0];
            for cand in &EFFORTS[1..] {
                let near = (i128::from(cand.1) - i128::from(*n)).abs();
                let best_near = (i128::from(best.1) - i128::from(*n)).abs();
                if near < best_near {
                    best = *cand;
                }
            }
            best.0.to_string()
        }
        EffortInput::Str(s) => match s.as_str() {
            "max" | "xhigh" => "xhigh".to_string(),
            "none" | "minimal" => "low".to_string(),
            other => other.to_string(),
        },
    }
}

/// Python `MuseGlimmer.template_kwargs` (basalt v0.10.0 museglimmer.py:266-272):
/// the template has no switch that turns the reasoning off: off is its lowest
/// strength. `enable_thinking` is popped and read as Python reads it: only
/// the JSON `false` turns the reasoning off (`is False`); `preserve_reasoning`
/// is dropped because the template keeps every message's `reasoning_content`.
#[must_use]
pub fn template_kwargs(kwargs: &Map<String, Value>) -> Map<String, Value> {
    let mut out = kwargs.clone();
    let thinking = out.shift_remove("enable_thinking").unwrap_or(Value::Bool(true));
    if thinking == Value::Bool(false) {
        out.insert("reasoning_effort".to_string(), Value::String("low".to_string()));
    }
    out.shift_remove("preserve_reasoning");
    out
}

/// Python `MuseGlimmer.forced_opening` (basalt v0.10.0 museglimmer.py:291-295):
/// after the prompt's (or a closed reasoning's) `<|start|>assistant`: the
/// header of a message to the tool, `None` for no tool at all.
#[must_use]
pub fn forced_opening(name: Option<&str>) -> String {
    let Some(name) = name else {
        return " to=".to_string();
    };
    format!(" to={name}{MESSAGE}{CALLS}\n<atem:invoke name=\"{name}\">\n")
}

/// Python `video_text` (basalt v0.10.0 museglimmer.py:193-197): one video in
/// place of the template's `<|video|>`: `<|vid_start|>`, per two-frame group
/// `Time: {t:.1f}s` and a `<|video|>` per row, the groups joined by
/// `<|vid_frame_separator|>`, then `<|vid_end|>`. `times`: each group's first
/// frame's time in seconds. `f"{t:.1f}"` is Python's correctly rounded
/// one-decimal format, which Rust's `{t:.1}` gives (round-half-to-even on the
/// exact binary value; only a NaN would differ, and a frame time is never
/// one).
#[must_use]
pub fn video_text(times: &[f64], rows: usize) -> String {
    let pad = VIDEO_PAD.repeat(rows);
    let groups: Vec<String> = times.iter().map(|t| format!("Time: {t:.1}s{pad}")).collect();
    format!("{VID_START}{}{VID_END}", groups.join(VID_SEP))
}

/// Python `image_ids` (basalt v0.10.0 museglimmer.py:186-190): one picture as
/// `MuseGlimmerProcessor` writes it in place of the template's `<|patch|>`:
/// `<|image_start|>`'s id, a `pad` per row, `<|image_end|>`'s id. Two
/// pictures back to back stay two runs. The Python takes the tokenizer and
/// looks the two ids up; here the caller does that (the fixture has no
/// tokenizer for this dialect) and passes the ids in.
#[must_use]
pub fn image_ids(start: u32, end: u32, pad: u32, rows: usize) -> Vec<u32> {
    let mut out = vec![start];
    out.resize(out.len() + rows, pad);
    out.push(end);
    out
}

/// Python `MuseGlimmer.literal_tags` (basalt v0.10.0 museglimmer.py:286-289):
/// [`crate::qwen_dialect::literal_tags`] - which IS Python's
/// `frontend.literal_tags` - with the dialect's own tokens merged in with
/// Python dict semantics (a key already present keeps its position and takes
/// the new mark, a new key goes to the end), then sorted by length in
/// characters, longest first, stable.
#[must_use]
pub fn literal_tags(controls: &[&str]) -> Vec<(String, char)> {
    let mut tags = crate::qwen_dialect::literal_tags(controls);
    for (mark, tok) in (MARK0..).zip(OWN_TOKENS) {
        let ch = char::from_u32(mark).unwrap_or(char::REPLACEMENT_CHARACTER);
        match tags.iter_mut().find(|(t, _)| t == tok) {
            Some(slot) => slot.1 = ch,
            None => tags.push(((*tok).to_string(), ch)),
        }
    }
    tags.sort_by_key(|pair| std::cmp::Reverse(pair.0.chars().count()));
    tags
}

// ----------------------------------------------------------- parse_calls

/// Compiles one of the static patterns; the Python raises at import when a
/// pattern does not compile, so panicking mirrors it.
fn compile(pattern: &str) -> Regex {
    match fancy_regex::RegexBuilder::new(pattern).build() {
        Ok(re) => re,
        Err(err) => panic!("the static pattern {pattern} does not compile: {err}"),
    }
}

/// Python `_INVOKE` (basalt v0.10.0 museglimmer.py:45).
///
/// # Panics
///
/// Panics if the static pattern does not compile, which it never does.
fn invoke_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| compile(r#"<atem:invoke\b[^>]*?\bname="([^"]+)">"#))
}

/// Python `_PARAM` (basalt v0.10.0 museglimmer.py:46): `re.S` is `(?s)`.
///
/// # Panics
///
/// Panics if the static pattern does not compile, which it never does.
fn param_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| compile(r#"(?s)<atem:parameter\b[^>]*?\bname="([^"]+)"[^>]*?>(.*?)</atem:parameter>"#))
}

/// Python `_unattr` (basalt v0.10.0 museglimmer.py:50-53): a name as the
/// template's `esc_attr` wrote it, back to its text. Python's order, `&amp;`
/// last, so `&amp;lt;` reads as `&lt;` and not `<`.
fn unattr(s: &str) -> String {
    s.replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

/// Python `parse_calls` (basalt v0.10.0 museglimmer.py:56-70): the calls of a
/// tool message's body: `[(name, arguments)]`, or `None` when it holds no
/// whole invoke (an invoke without its `</atem:invoke>` ends the scan, like
/// Python's `break`). The parameter values go through
/// [`crate::parse::decode_param`] with the tool's property schema; a key the
/// schema does not declare reads as Python's `None` schema, JSON-decoded.
#[must_use]
pub fn parse_calls(body: &str, tools: &Map<String, Value>) -> Option<Vec<(String, Map<String, Value>)>> {
    let mut calls: Vec<(String, Map<String, Value>)> = Vec::new();
    for caps in invoke_re().captures_iter(body).flatten() {
        // The patterns are static literals: a match always has both groups,
        // and an iteration error never happens; the `let else`s keep it total.
        let Some(m) = caps.get(0) else { continue };
        let Some(rel) = body[m.end()..].find(INVOKE_END) else {
            break;
        };
        let end = m.end() + rel;
        let Some(name_cap) = caps.get(1) else { continue };
        let name = unattr(name_cap.as_str());
        let tool = tools.get(name.as_str()).cloned().unwrap_or(Value::Null);
        let props = tool_properties(&tool);
        let mut args: Map<String, Value> = Map::new();
        for p in param_re().captures_iter(&body[m.end()..end]).flatten() {
            let (Some(key_cap), Some(val_cap)) = (p.get(1), p.get(2)) else {
                continue;
            };
            let key = unattr(key_cap.as_str());
            let schema = props.get(key.as_str()).cloned().unwrap_or(Value::Null);
            args.insert(key, decode_param(val_cap.as_str(), &schema));
        }
        calls.push((name, args));
    }
    if calls.is_empty() {
        None
    } else {
        Some(calls)
    }
}

// ------------------------------------------------------------------ json

/// Python's `json.dumps(value, ensure_ascii=False, separators=(",", ":"))`,
/// what `_emit_calls` writes a call's arguments as: keys in insertion order
/// (`preserve_order`), ints as ints, floats via their Python repr, strings
/// escaped the Python way with nothing HTML-escaped.
fn py_json_compact(value: &Value) -> String {
    let mut out = String::new();
    py_dump_into(value, &mut out);
    out
}

fn py_dump_into(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if n.is_f64() {
                if let Some(f) = n.as_f64() {
                    out.push_str(&pyfmt::repr(f));
                }
            } else {
                out.push_str(&n.to_string());
            }
        }
        Value::String(s) => py_json_escaped(s, out),
        Value::Array(a) => {
            out.push('[');
            for (k, item) in a.iter().enumerate() {
                if k > 0 {
                    out.push(',');
                }
                py_dump_into(item, out);
            }
            out.push(']');
        }
        Value::Object(o) => {
            out.push('{');
            for (k, (key, item)) in o.iter().enumerate() {
                if k > 0 {
                    out.push(',');
                }
                py_json_escaped(key, out);
                out.push(':');
                py_dump_into(item, out);
            }
            out.push('}');
        }
    }
}

/// A string as `json.dumps` with `ensure_ascii=False` escapes it: `\"`, `\\`,
/// `\n`, `\r`, `\t`, `\b`, `\f`, the other control characters as lowercase
/// `\u00xx`, and everything else raw (non-ASCII included).
fn py_json_escaped(s: &str, out: &mut String) {
    use std::fmt::Write as _;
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
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

// ---------------------------------------------------------------- parser

/// Python's `self.state` (basalt v0.10.0 museglimmer.py:74-79): `"header"` (a
/// message's header is arriving), `"reasoning"` or `"content"` (a text
/// message's body) or `"call"` (a tool message's body, read whole at its
/// end).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlimmerState {
    /// `"header"`
    Header,
    /// `"reasoning"`
    Reasoning,
    /// `"content"`
    Content,
    /// `"call"`
    Call,
}

/// Incremental parser of the model's reply (basalt v0.10.0
/// serve/models/museglimmer.py 73-183): the reply's messages; text is held
/// back while it may still be the start of a marker.
#[derive(Debug, Clone)]
pub struct GlimmerParser {
    state: GlimmerState,
    buf: String,
    stream_tools: bool,
    tools: Map<String, Value>,
    recipient: String,
    next_id: u64,
}

impl GlimmerParser {
    /// `GlimmerParser(thinking=..., tools=..., stream_tools=...)` (basalt @
    /// museglimmer.py:78-83). The Python class never reads `thinking` (the
    /// state always starts at `"header"`), so the argument only keeps the
    /// surface. `tools`: a JSON array of tool objects with a `name`, as
    /// `DeepseekParser::new` takes them; the Python keeps every dict whose
    /// `name` is truthy, and a non-string name could never be looked up by
    /// the regex's string name, so only non-empty string names enter the map.
    #[must_use]
    pub fn new(thinking: bool, tools: Option<&Value>, stream_tools: bool) -> Self {
        let _ = thinking;
        let mut map = Map::new();
        if let Some(Value::Array(arr)) = tools {
            for t in arr {
                if let Some(name) = t.as_object().and_then(|o| o.get("name")).and_then(Value::as_str) {
                    if !name.is_empty() {
                        map.insert(name.to_string(), t.clone());
                    }
                }
            }
        }
        Self {
            state: GlimmerState::Header,
            buf: String::new(),
            stream_tools,
            tools: map,
            recipient: String::new(),
            next_id: 0,
        }
    }

    /// Python `_header` (basalt @ museglimmer.py:85-110): consumes one
    /// message header, returning whether more may follow in the buffer. A
    /// header that cannot be one (an end, or too long) makes the text the
    /// answer's. Python's `len(b) > 512` counts characters.
    fn header(&mut self) -> bool {
        if self.buf.starts_with(START) {
            self.buf = self.buf[START.len()..].to_string();
            return true;
        }
        let Some(at) = self.buf.find(MESSAGE) else {
            // A header that cannot be one (an end, or too long): the text is
            // the answer's.
            let stray = [self.buf.find(EOM), self.buf.find(EOT)].into_iter().flatten().min();
            if stray.is_some() || self.buf.chars().count() > 512 {
                self.state = GlimmerState::Content;
                self.recipient = "user".to_string();
                return true;
            }
            return false;
        };
        let mut head = self.buf[..at].trim().to_string();
        if let Some(rest) = head.strip_prefix(ROLE) {
            head = rest.trim().to_string();
        }
        let recipient = if let Some(rest) = head.strip_prefix("to=") {
            rest.trim().to_string()
        } else {
            head
        };
        self.buf = self.buf[at + MESSAGE.len()..].to_string();
        self.recipient = recipient;
        self.state = if self.recipient == "self" {
            GlimmerState::Reasoning
        } else if self.recipient == "user"
            || self.recipient == "commentary"
            || self.recipient.is_empty()
            || self.tools.is_empty()
        {
            GlimmerState::Content
        } else {
            GlimmerState::Call
        };
        true
    }

    /// Python `_end` (basalt @ museglimmer.py:112-118): where the current
    /// message ends: `(index, marker length)`, or `(-1, 0)` while it goes on.
    /// The earliest marker wins, ties to the first of EOM, EOT, START as
    /// Python's `min` of the tuples does; a `<|start|>` ends the message
    /// without consuming itself (length 0): the next message opens on it.
    fn end(&self) -> (isize, usize) {
        let mut best: Option<(usize, usize)> = None;
        for m in [EOM, EOT, START] {
            if let Some(i) = self.buf.find(m) {
                let cand = (i, m.len());
                if best.is_none_or(|b| cand < b) {
                    best = Some(cand);
                }
            }
        }
        let Some((i, n)) = best else {
            return (-1, 0);
        };
        let n = if self.buf[i..].starts_with(START) { 0 } else { n };
        (isize::try_from(i).unwrap_or(isize::MAX), n)
    }

    /// Python `_text` (basalt @ museglimmer.py:120-132): a text message's
    /// body; text is held back while it may still be the start of a marker.
    fn text(&mut self, out: &mut Vec<Event>) -> bool {
        let (i, n) = self.end();
        let kind = if self.state == GlimmerState::Reasoning {
            EventKind::Reasoning
        } else {
            EventKind::Content
        };
        if i >= 0 {
            let i = usize::try_from(i).unwrap_or(0);
            if i > 0 {
                out.push(Event {
                    kind,
                    text: self.buf[..i].to_string(),
                    call: None,
                });
            }
            let rest = self.buf[i + n..].to_string();
            self.buf = rest;
            self.state = GlimmerState::Header;
            return true;
        }
        let keep = hold_back(&self.buf, &[EOM, EOT, START]);
        if self.buf.chars().count() > keep {
            // The held-back suffix is an ASCII tag prefix, so its byte length
            // is its character length and the cut is on a char boundary.
            let cut = self.buf.len() - keep;
            out.push(Event {
                kind,
                text: self.buf[..cut].to_string(),
                call: None,
            });
            self.buf = self.buf[cut..].to_string();
        }
        false
    }

    /// Python `_emit_calls` (basalt @ museglimmer.py:134-145): the calls of a
    /// tool message's body; a message to a tool with no call in it is text.
    fn emit_calls(&mut self, out: &mut Vec<Event>, body: &str) {
        let Some(calls) = parse_calls(body, &self.tools) else {
            if !body.is_empty() {
                out.push(Event {
                    kind: EventKind::Content,
                    text: body.to_string(),
                    call: None,
                });
            }
            return;
        };
        for (name, args) in calls {
            let arguments = Value::Object(args);
            let call = ToolCall {
                name,
                arguments: arguments.clone(),
                id: self.next_id(),
            };
            if self.stream_tools {
                out.push(Event {
                    kind: EventKind::ToolStart,
                    text: String::new(),
                    call: Some(call.clone()),
                });
                out.push(Event {
                    kind: EventKind::ToolArgs,
                    text: py_json_compact(&arguments),
                    call: Some(call.clone()),
                });
            }
            out.push(Event {
                kind: EventKind::ToolCall,
                text: String::new(),
                call: Some(call),
            });
        }
    }

    /// Python `_call` (basalt @ museglimmer.py:147-153): a tool message's
    /// body, read whole at its end.
    fn call_block(&mut self, out: &mut Vec<Event>) -> bool {
        let (i, n) = self.end();
        if i < 0 {
            return false;
        }
        let i = usize::try_from(i).unwrap_or(0);
        let body = self.buf[..i].to_string();
        self.emit_calls(out, &body);
        let rest = self.buf[i + n..].to_string();
        self.buf = rest;
        self.state = GlimmerState::Header;
        true
    }

    /// Python `feed` (basalt @ museglimmer.py:155-166): the events of one
    /// delta; the loop runs while a state changed and more may follow in the
    /// buffer.
    pub fn feed(&mut self, delta: &str) -> Vec<Event> {
        self.buf.push_str(delta);
        let mut out: Vec<Event> = Vec::new();
        loop {
            let more = match self.state {
                GlimmerState::Header => self.header(),
                GlimmerState::Call => self.call_block(&mut out),
                GlimmerState::Reasoning | GlimmerState::Content => self.text(&mut out),
            };
            if !more {
                return out;
            }
        }
    }

    /// Python `finish` (basalt @ museglimmer.py:168-183): end of generation:
    /// the message in flight ends here. A tool message whose invoke is whole
    /// is still a call.
    pub fn finish(&mut self) -> Vec<Event> {
        let mut out: Vec<Event> = Vec::new();
        match self.state {
            GlimmerState::Call => {
                let body = std::mem::take(&mut self.buf);
                self.emit_calls(&mut out, &body);
            }
            GlimmerState::Reasoning | GlimmerState::Content => {
                if !self.buf.is_empty() {
                    let kind = if self.state == GlimmerState::Reasoning {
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
            GlimmerState::Header => {
                if !self.buf.trim().is_empty() && !self.buf.contains(MESSAGE) {
                    let mut text = std::mem::take(&mut self.buf);
                    if let Some(rest) = text.strip_prefix(START) {
                        text = rest.to_string();
                    }
                    let trimmed = text.trim();
                    if !(trimmed.is_empty() || trimmed.starts_with("to=") || trimmed.starts_with(ROLE)) {
                        out.push(Event {
                            kind: EventKind::Content,
                            text,
                            call: None,
                        });
                    }
                }
            }
        }
        self.buf = String::new();
        out
    }

    /// The parser's state: Python `self.state` (basalt @ museglimmer.py:79).
    #[must_use]
    pub fn state(&self) -> GlimmerState {
        self.state
    }

    /// The text the parser holds back: Python `self.buf` (basalt @
    /// museglimmer.py:80).
    #[must_use]
    pub fn buf(&self) -> &str {
        &self.buf
    }

    /// The recipient of the message in flight: Python `self.recipient`
    /// (basalt @ museglimmer.py:83).
    #[must_use]
    pub fn recipient(&self) -> &str {
        &self.recipient
    }

    /// The id of the next announced call: Python's `ToolCall` id is a random
    /// uuid (frontend.py:841-845), the crate has no `uuid`, so it counts like
    /// `DeepseekParser::next_id` does (ids are not compared).
    fn next_id(&mut self) -> String {
        self.next_id += 1;
        format!("call_{:024x}", self.next_id)
    }
}
