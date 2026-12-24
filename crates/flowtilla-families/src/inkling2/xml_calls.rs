//! XML-written tool calls in the answer text (`serve/models/inkling2.py::_XmlCalls`).

use std::sync::OnceLock;

use fancy_regex::{Captures, Regex};
use serde_json::{Map, Value};

use flowtilla_models::dialect_shared::hold_back;
use flowtilla_models::parse::{
    decode_param, py_json_dumps_compact, py_lstrip, py_rstrip, tool_properties, CodeTracker, Event, EventKind, ToolCall,
};

const XML_OPENERS: [&str; 5] = ["<tool_call>", "<function_calls>", "<invoke name=", "<functions.", "{"];
const PARAM_END: &str = "</parameter>";

static INVOKE_RE: OnceLock<Regex> = OnceLock::new();
static PARAM_RE: OnceLock<Regex> = OnceLock::new();
static FUNCTION_RE: OnceLock<Regex> = OnceLock::new();

fn invoke_re() -> &'static Regex {
    INVOKE_RE.get_or_init(|| {
        Regex::new(r#"^<invoke\s+name=(["'])([^"'<>]*)\1\s*>"#)
            .unwrap_or_else(|error| panic!("invalid static invoke regex: {error}"))
    })
}

fn param_re() -> &'static Regex {
    PARAM_RE.get_or_init(|| {
        Regex::new(r#"^<parameter\s+name=(["'])([^"'<>]*)\1(?:\s+string=(["'])(true|false)\3)?\s*>"#)
            .unwrap_or_else(|error| panic!("invalid static parameter regex: {error}"))
    })
}

fn function_re() -> &'static Regex {
    FUNCTION_RE.get_or_init(|| {
        Regex::new(r#"^<functions\.([^"'<>\s]+)>"#)
            .unwrap_or_else(|error| panic!("invalid static functions regex: {error}"))
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Wait {
    More,
    No,
}

#[derive(Debug, Clone)]
struct TagMatch {
    end: usize,
    groups: [Option<String>; 5],
}

fn tag_match(captures: &Captures<'_>) -> Option<TagMatch> {
    let end = captures.get(0)?.end();
    let mut groups: [Option<String>; 5] = Default::default();
    for (index, group) in groups.iter_mut().enumerate() {
        *group = captures.get(index).map(|found| found.as_str().to_string());
    }
    Some(TagMatch { end, groups })
}

/// Python `serve/models/inkling2.py::_open_tag`.
fn open_tag(rest: &str, pattern: &Regex, head: &str) -> (Option<TagMatch>, Option<Wait>) {
    let captures = pattern.captures(rest).ok().flatten();
    if let Some(matched) = captures.as_ref().and_then(tag_match) {
        return (Some(matched), None);
    }
    if head.starts_with(rest) || (rest.starts_with(head) && !rest.contains('>') && rest.chars().count() < 400) {
        (None, Some(Wait::More))
    } else {
        (None, Some(Wait::No))
    }
}

/// Python `serve/models/inkling2.py::_skip`, with a byte offset.
fn skip(s: &str, pos: usize) -> usize {
    s.len() - py_lstrip(&s[pos..]).len()
}

#[derive(Debug, Clone)]
enum JsonWhole {
    Whole(Value, usize),
    More,
    No,
}

/// Python `serve/models/inkling2.py::_json_whole`.
fn json_whole(s: &str) -> JsonWhole {
    let mut stream = serde_json::Deserializer::from_str(s).into_iter::<Value>();
    match stream.next() {
        Some(Ok(value)) => JsonWhole::Whole(value, stream.byte_offset()),
        Some(Err(_)) | None => {
            if (!s.contains('}') && !s.contains(']')) || json_may_grow(s) {
                JsonWhole::More
            } else {
                JsonWhole::No
            }
        }
    }
}

/// Python `serve/models/inkling2.py::_json_may_grow`.
fn json_may_grow(s: &str) -> bool {
    let mut depth = 0;
    let mut quote = false;
    let mut esc = false;
    for ch in s.chars() {
        if quote {
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                quote = false;
            }
        } else if ch == '"' {
            quote = true;
        } else if matches!(ch, '{' | '[' | '(') {
            depth += 1;
        } else if matches!(ch, '}' | ']' | ')') {
            depth -= 1;
        }
    }
    quote || depth > 0
}

#[derive(Debug, Clone)]
enum Params {
    Xml(Vec<(String, String, Option<String>)>),
    Json(Map<String, Value>),
}

#[derive(Debug, Clone)]
enum Parsed {
    Call(Vec<(String, Params)>, usize),
    More { wait_gt: bool },
    No,
}

/// Python `serve/models/inkling2.py::_json_call`.
fn json_call(s: &str, tools: &Map<String, Value>, final_: bool) -> Parsed {
    match json_whole(s) {
        JsonWhole::More => {
            if final_ {
                Parsed::No
            } else {
                Parsed::More { wait_gt: false }
            }
        }
        JsonWhole::No => Parsed::No,
        JsonWhole::Whole(value, end) => {
            let Value::Object(object) = value else {
                return Parsed::No;
            };
            let name = object.get("name").and_then(Value::as_str);
            let args = if object.contains_key("arguments") {
                object.get("arguments")
            } else {
                object.get("args")
            };
            let (Some(name), Some(args)) = (name, args.and_then(Value::as_object)) else {
                return Parsed::No;
            };
            if tools.contains_key(name) {
                Parsed::Call(vec![(name.to_string(), Params::Json(args.clone()))], end)
            } else {
                Parsed::No
            }
        }
    }
}

/// Python `serve/models/inkling2.py::_function_wait`.
fn function_wait(rest: &str) -> Wait {
    if (rest.starts_with("<functions.") && !rest.contains('>') && rest.chars().count() < 400)
        || "<functions.".starts_with(rest)
    {
        Wait::More
    } else {
        Wait::No
    }
}

#[derive(Debug, Clone)]
enum ParamsResult {
    Whole(Vec<(String, String, Option<String>)>, usize),
    More { wait_gt: bool },
    No,
}

/// Python `serve/models/inkling2.py::_params`.
fn params(s: &str, mut pos: usize, close: &str, final_: bool) -> ParamsResult {
    let mut values = Vec::new();
    loop {
        pos = skip(s, pos);
        if s[pos..].starts_with(close) {
            return ParamsResult::Whole(values, pos + close.len());
        }
        if close.starts_with(&s[pos..]) {
            return if final_ {
                ParamsResult::No
            } else {
                ParamsResult::More { wait_gt: false }
            };
        }
        let (matched, wait) = open_tag(&s[pos..], param_re(), "<parameter name=");
        let Some(matched) = matched else {
            return if final_ || wait == Some(Wait::No) {
                ParamsResult::No
            } else {
                ParamsResult::More { wait_gt: false }
            };
        };
        let Some(key) = matched.groups[2].clone() else {
            return ParamsResult::No;
        };
        let flag = matched.groups[4].clone();
        let start = pos + matched.end;
        let mut at = start;
        let end = loop {
            let Some(relative) = s[at..].find(PARAM_END) else {
                return if final_ {
                    ParamsResult::No
                } else {
                    ParamsResult::More { wait_gt: true }
                };
            };
            let found = at + relative;
            let tail = &s[skip(s, found + PARAM_END.len())..];
            if tail.starts_with("<parameter ") || tail.starts_with(close) {
                break found;
            }
            if tail.is_empty() {
                return if final_ {
                    ParamsResult::No
                } else {
                    ParamsResult::More { wait_gt: false }
                };
            }
            if "<parameter ".starts_with(tail) || close.starts_with(tail) {
                return if final_ {
                    ParamsResult::No
                } else {
                    ParamsResult::More { wait_gt: false }
                };
            }
            at = found + 1;
        };
        values.push((key, s[start..end].to_string(), flag));
        pos = end + PARAM_END.len();
    }
}

/// Python's wrapper closing at `serve/models/inkling2.py::parse_xml`.
fn close_wrappers(s: &str, mut pos: usize, wrap: &[&str], final_: bool) -> Result<usize, Parsed> {
    for tag in wrap.iter().rev() {
        let close = tag.replace('<', "</");
        let rest = &s[pos..];
        if rest.starts_with(&close) {
            pos = skip(s, pos + close.len());
        } else if close.starts_with(rest) && !final_ {
            return Err(Parsed::More { wait_gt: false });
        }
    }
    Ok(pos)
}

/// Python `serve/models/inkling2.py::parse_xml`.
fn parse_xml(s: &str, tools: &Map<String, Value>, final_: bool) -> Parsed {
    let mut pos = 0;
    let mut wrap = Vec::new();
    let mut calls = Vec::new();
    for tag in ["<tool_call>", "<function_calls>"] {
        if s[pos..].starts_with(tag) {
            wrap.push(tag);
            pos = skip(s, pos + tag.len());
        } else if tag.starts_with(&s[pos..]) {
            return if final_ {
                Parsed::No
            } else {
                Parsed::More { wait_gt: false }
            };
        }
    }
    loop {
        if s[pos..].starts_with('{') {
            match json_call(&s[pos..], tools, final_) {
                Parsed::Call(found, end) => {
                    if let Some((name, params)) = found.into_iter().next() {
                        calls.push((name, params));
                    }
                    pos = skip(s, pos + end);
                    if pos >= s.len() {
                        if !final_ {
                            return Parsed::More { wait_gt: false };
                        }
                        break;
                    }
                    continue;
                }
                Parsed::More { wait_gt } => return Parsed::More { wait_gt },
                Parsed::No => {
                    if !calls.is_empty() {
                        break;
                    }
                    return Parsed::No;
                }
            }
        }
        let (matched, wait) = open_tag(&s[pos..], invoke_re(), "<invoke name=");
        let mut close = "</invoke>".to_string();
        let (name, at) = if let Some(matched) = matched {
            let Some(name) = matched.groups[2].clone() else {
                return Parsed::No;
            };
            (name, pos + matched.end)
        } else {
            let function = function_re().captures(&s[pos..]).ok().flatten();
            let function = function.as_ref().and_then(tag_match);
            if let Some(function) = function {
                let Some(name) = function.groups[1].clone() else {
                    return Parsed::No;
                };
                close = format!("</functions.{name}>");
                (name, pos + function.end)
            } else {
                let wait = if wait == Some(Wait::No) {
                    function_wait(&s[pos..])
                } else {
                    wait.unwrap_or(Wait::No)
                };
                if !calls.is_empty() {
                    if wait == Wait::More && !final_ {
                        return Parsed::More { wait_gt: false };
                    }
                    break;
                }
                return if final_ || wait == Wait::No {
                    Parsed::No
                } else {
                    Parsed::More { wait_gt: false }
                };
            }
        };
        if !tools.contains_key(&name) {
            return Parsed::No;
        }
        match params(s, at, &close, final_) {
            ParamsResult::Whole(values, new_pos) => {
                calls.push((name, Params::Xml(values)));
                pos = skip(s, new_pos);
                if pos >= s.len() {
                    if !final_ {
                        return Parsed::More { wait_gt: false };
                    }
                    break;
                }
            }
            ParamsResult::More { wait_gt } => return Parsed::More { wait_gt },
            ParamsResult::No => return Parsed::No,
        }
    }
    match close_wrappers(s, pos, &wrap, final_) {
        Ok(end) => Parsed::Call(calls, end),
        Err(result) => result,
    }
}

#[derive(Debug, Default)]
struct XmlFlags {
    pend: bool,
    wait_gt: bool,
    lead: bool,
}

/// Turns the XML-written calls in the answer text into call events (`serve/models/inkling2.py::_XmlCalls`).
#[derive(Debug)]
pub struct XmlCalls {
    tools: Map<String, Value>,
    stream_tools: bool,
    buf: String,
    flags: XmlFlags,
    track: CodeTracker,
    /// The block layer counts from 1, so the two layers of one `Inkling2Parser`
    /// never share an id; ids stay `call_` + 24 hex digits.
    next_id: u64,
}

impl XmlCalls {
    /// Python `serve/models/inkling2.py::_XmlCalls.__init__`.
    #[must_use]
    pub fn new(tools: Map<String, Value>, stream_tools: bool) -> Self {
        let mut track = CodeTracker::new();
        track.reset_track(false);
        Self {
            tools,
            stream_tools,
            buf: String::new(),
            flags: XmlFlags::default(),
            track,
            next_id: 1 << 63,
        }
    }

    /// Python `serve/models/inkling2.py::_XmlCalls._call`.
    fn call(&mut self, name: &str, params: Params) -> Vec<Event> {
        let arguments = match params {
            Params::Json(args) => Value::Object(args),
            Params::Xml(values) => {
                let null = Value::Null;
                let props = tool_properties(self.tools.get(name).unwrap_or(&null));
                let mut args = Map::new();
                for (key, text, flag) in values {
                    let value = match flag.as_deref() {
                        Some("true") => Value::String(text),
                        Some("false") => match serde_json::from_str::<Value>(&text) {
                            Ok(value) => value,
                            Err(_) => Value::String(text),
                        },
                        _ => decode_param(&text, props.get(&key).unwrap_or(&null)),
                    };
                    args.insert(key, value);
                }
                Value::Object(args)
            }
        };
        self.next_id += 1;
        let call = ToolCall {
            name: name.to_string(),
            arguments,
            id: format!("call_{:024x}", self.next_id),
        };
        let mut out = Vec::new();
        if self.stream_tools {
            out.push(Event {
                kind: EventKind::ToolStart,
                text: String::new(),
                call: Some(call.clone()),
            });
            out.push(Event {
                kind: EventKind::ToolArgs,
                text: py_json_dumps_compact(&call.arguments),
                call: Some(call.clone()),
            });
        }
        out.push(Event {
            kind: EventKind::ToolCall,
            text: String::new(),
            call: Some(call),
        });
        out
    }

    fn content(track: &mut CodeTracker, out: &mut Vec<Event>, text: &str) {
        if !text.is_empty() {
            let text = track.track(text);
            out.push(Event {
                kind: EventKind::Content,
                text: text.to_string(),
                call: None,
            });
        }
    }

    /// Python `serve/models/inkling2.py::_XmlCalls.push`.
    pub fn push(&mut self, text: &str, final_: bool) -> Vec<Event> {
        if self.flags.pend && self.flags.wait_gt && !final_ && !text.contains('>') {
            self.buf.push_str(text);
            return Vec::new();
        }
        self.buf.push_str(text);
        let mut out = Vec::new();
        while !self.buf.is_empty() {
            if self.flags.lead && !self.flags.pend {
                self.buf = py_lstrip(&self.buf).to_string();
                self.flags.lead = self.buf.is_empty();
                if self.buf.is_empty() {
                    break;
                }
            }
            if !self.flags.pend {
                let found = XML_OPENERS
                    .iter()
                    .filter_map(|op| self.buf.find(op).map(|index| (index, *op)))
                    .collect::<Vec<_>>();
                let Some((index, opener)) = found.into_iter().min() else {
                    let keep = hold_back(&self.buf, &XML_OPENERS);
                    let cut = self.buf.len() - keep;
                    let keep = py_rstrip(&self.buf[..cut]).len();
                    Self::content(&mut self.track, &mut out, &self.buf[..keep]);
                    self.buf = self.buf[keep..].to_string();
                    break;
                };
                let snap = self.track.snap();
                self.track.track(&self.buf[..index]);
                let quoted = self.track.in_code(true);
                self.track.restore(snap);
                if quoted {
                    let end = index + opener.len();
                    Self::content(&mut self.track, &mut out, &self.buf[..end]);
                    self.buf = self.buf[end..].to_string();
                    continue;
                }
                let cut = py_rstrip(&self.buf[..index]).len();
                Self::content(&mut self.track, &mut out, &self.buf[..cut]);
                self.buf = self.buf[cut..].to_string();
                self.flags.pend = true;
                self.flags.wait_gt = false;
            }
            let body = py_lstrip(&self.buf).to_string();
            let ws = self.buf.len() - body.len();
            match parse_xml(&body, &self.tools, final_) {
                Parsed::More { wait_gt } => {
                    self.flags.wait_gt = wait_gt;
                    break;
                }
                Parsed::No => {
                    self.flags.pend = false;
                    self.flags.wait_gt = false;
                    let Some(opener) = XML_OPENERS.iter().copied().find(|op| body.starts_with(op)) else {
                        break;
                    };
                    let cut = ws + opener.len();
                    Self::content(&mut self.track, &mut out, &self.buf[..cut]);
                    self.buf = self.buf[cut..].to_string();
                }
                Parsed::Call(calls, consumed) => {
                    self.flags.pend = false;
                    self.flags.wait_gt = false;
                    for (name, params) in calls {
                        out.extend(self.call(&name, params));
                    }
                    self.buf = body[consumed..].to_string();
                    self.flags.lead = true;
                    self.track.reset_track(false);
                }
            }
        }
        if final_ && !self.buf.is_empty() {
            Self::content(&mut self.track, &mut out, &self.buf);
            self.buf.clear();
            self.flags.pend = false;
            self.flags.wait_gt = false;
        }
        out
    }
}
