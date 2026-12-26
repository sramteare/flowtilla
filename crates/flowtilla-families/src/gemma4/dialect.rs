//! The Gemma 4 dialect of BASALT: the `Gemma4` class of
//! `serve/models/gemma4.py` (basalt @ 0db0a4faa) - the channel and call
//! constants, the class attributes, the pure functions and the output parser
//! of the dialect ([`Gemma4Parser`]).
//!
//! A reply is optional reasoning, `<|channel>thought\n...<channel|>`, then the
//! answer, then any number of calls
//! `<|tool_call>call:NAME{key:value,...}<tool_call|>`. A string value is
//! wrapped in `<|"|>`, a number, `true`, `false` and `null` are bare, and
//! `[...]` and `{...}` nest by the same rules (an object's keys are bare, or
//! wrapped when the model writes them as the declarations do). After its calls
//! the model writes `<|tool_response>` and stops to wait for the results. The
//! template has a thinking switch and no levels; it asks for a thought channel
//! with `<|think|>` in the first system turn and, with thinking off, ends the
//! prompt with the empty channel.
//!
//! Every citation is to basalt @ 0db0a4faa `serve/models/gemma4.py` unless it
//! names another file.

use serde_json::{Map, Value};

use flowtilla_engine::shaping::{PState, ShapeParser};
use flowtilla_models::dialect_base::Caps;
use flowtilla_models::dialect_shared::hold_back;
use flowtilla_models::effort::EffortInput;
use flowtilla_models::parse::{
    py_is_space, py_json_dumps_compact, py_json_dumps_text, py_strip, Event, EventKind, ParserState, ToolCall,
};

// ---------------------------------------------------------------- class attributes

/// Python `Gemma4.name` (gemma4.py:389).
pub const NAME: &str = "gemma4";

/// Python `Gemma4.grammar_bans_thinking` (basalt v0.10.0 `serve/models/gemma4.py::Gemma4`):
/// with thinking off the prompt holds the empty channel; a request's grammar forbids reopening it.
pub const GRAMMAR_BANS_THINKING: bool = true;

/// Python `BOS` (gemma4.py:21): the template's `bos_token`; the dialect's
/// `template_kwargs` hands it to the template, which opens the prompt with it.
pub const BOS: &str = "<bos>";

/// Python `CHANNEL` (gemma4.py:22): the channel marker around a reasoning
/// block.
pub const CHANNEL: &str = "<|channel>";

/// Python `HEAD` (gemma4.py:23): `CHANNEL` plus `thought\n`, what opens the
/// model's thinking.
pub const HEAD: &str = "<|channel>thought\n";

/// Python `THOUGHT` (gemma4.py:25): `CHANNEL` plus `thought`, without the
/// newline `HEAD` adds.
pub const THOUGHT: &str = "<|channel>thought";

/// Python `CLOSE` (gemma4.py:24): closes the thinking; also the dialect's
/// `reasoning_close` (gemma4.py:391).
pub const CLOSE: &str = "<channel|>";

/// Python `CALL` (gemma4.py:25): opens a tool call.
pub const CALL: &str = "<|tool_call>";

/// Python `CALL_END` (gemma4.py:26): closes a tool call.
pub const CALL_END: &str = "<tool_call|>";

/// Python `QUOTE` (gemma4.py:27): wraps a string value (and a wrapped key).
pub const QUOTE: &str = "<|\"|>";

/// Python `END_TURN` (gemma4.py:28): the turn's end, a stop text.
pub const END_TURN: &str = "<turn|>";

/// Python `EOS` (gemma4.py:29): the end of text, a stop text.
pub const EOS: &str = "<eos>";

/// Python `RESPONSE` (gemma4.py:30): what the model writes after its calls to
/// wait for the results, a stop text.
pub const RESPONSE: &str = "<|tool_response>";

/// Python `IMAGE` (gemma4.py:31): the block's open around an image's pad; the
/// dialect's `image_start` (gemma4.py:394).
pub const IMAGE: &str = "<|image>";

/// Python `IMAGE_PAD` (gemma4.py:32): the prompt token that stands for one row
/// of an image's embeddings; also the dialect's `image_pad` (gemma4.py:393).
pub const IMAGE_PAD: &str = "<|image|>";

/// Python `IMAGE_END` (gemma4.py:33): the block's close around an image's pad.
pub const IMAGE_END: &str = "<image|>";

/// Python `OWN_TOKENS` (gemma4.py:34-35): the dialect's own tokens, each marked
/// with a private-use character while a message is rendered (`literal_tags`).
pub const OWN_TOKENS: [&str; 22] = [
    BOS,
    EOS,
    "<pad>",
    "<|turn>",
    END_TURN,
    "<|think|>",
    CHANNEL,
    CLOSE,
    "<|tool>",
    "<tool|>",
    CALL,
    CALL_END,
    RESPONSE,
    "<tool_response|>",
    QUOTE,
    IMAGE,
    IMAGE_PAD,
    IMAGE_END,
    "<|audio>",
    "<|audio|>",
    "<audio|>",
    "<|video|>",
];

/// Python `MARK0` (gemma4.py:36): the marks of the dialect's own tokens start
/// here, `chr(MARK0 + k)` over [`OWN_TOKENS`]' order.
pub const MARK0: u32 = 0xF2500;

/// Python `Gemma4.stop_texts` (gemma4.py:390): the turn's end, the end of text
/// and the wait for the calls' results.
pub const STOP_TEXTS: [&str; 3] = [END_TURN, EOS, RESPONSE];

/// Python `Gemma4.reasoning_close` (gemma4.py:391): [`CLOSE`].
pub const REASONING_CLOSE: &str = CLOSE;

/// Python `Gemma4.call_newlines` (gemma4.py:392): a call follows the thinking's
/// close or the answer directly - no newlines are written between them.
pub const CALL_NEWLINES: usize = 0;

/// Python `Gemma4.in_engine_vision` (gemma4.py:395): the engine's encoder reads
/// the picture at the size the processor gives it; no sidecar.
pub const IN_ENGINE_VISION: bool = true;

/// Python `Dialect.reasoning_ban` (`serve/models/__init__.py`:24), inherited
/// unchanged by `Gemma4`: the dialect bans nothing.
pub const REASONING_BAN: &str = "";

/// Python `Dialect.forced_call_ends_reply` (`serve/models/__init__.py`:25),
/// inherited unchanged by `Gemma4`.
pub const FORCED_CALL_ENDS_REPLY: bool = false;

/// Python `Dialect.nothink_lead` (`serve/models/__init__.py`:26), inherited
/// unchanged by `Gemma4`.
pub const NOTHINK_LEAD: &str = "";

/// Python `Gemma4.caps` (gemma4.py:398-399) as the [`Caps`] of
/// [`flowtilla_models::dialect_base`]: tools with several calls per turn, a thinking
/// switch with no levels (so no effort), a system role and
/// `preserve_thinking`.
pub const CAPS: Caps = Caps {
    supports_tool_calls: true,
    supports_parallel_tool_calls: true,
    supports_reasoning_effort: false,
    supports_system_role: true,
    supports_preserve_reasoning: true,
};

// ---------------------------------------------------------------- pure functions

/// Python `Gemma4.effort_level` (gemma4.py:401-404): every string level reaches the template unchanged; non-string levels go through [`flowtilla_models::dialect_base::effort_not_text`].
///
/// # Errors
///
/// Non-string levels: [`flowtilla_models::dialect_base::effort_not_text`].
pub fn effort_level(level: &EffortInput) -> Result<String, String> {
    match level {
        EffortInput::Null | EffortInput::Int(_) => flowtilla_models::dialect_base::effort_not_text(level),
        EffortInput::Str(s) => Ok(s.clone()),
    }
}

/// Python `Gemma4.template_kwargs` (gemma4.py:407-414): the frontend's template
/// kwargs as the model's template takes them - the base class's rename of
/// `preserve_reasoning` to `preserve_thinking`
/// ([`flowtilla_models::dialect_base::template_kwargs`]), then the template's thinking
/// switch: `reasoning_effort` is dropped (the template has no levels),
/// `enable_thinking` is set to `true` unless the kwargs already name it (the
/// template's own default is off), and `bos_token` is [`BOS`], which opens the
/// prompt.
///
/// The engine's render seam builds the kwargs itself (the request's thinking as
/// `enable_thinking`, no effort), so this is the dialect's word for the record;
/// the render arm of the Basalt adapter spells the same kwargs.
#[must_use]
pub fn template_kwargs(kwargs: &Map<String, Value>) -> Map<String, Value> {
    let mut out = flowtilla_models::dialect_base::template_kwargs(kwargs);
    out.shift_remove("reasoning_effort");
    out.entry("enable_thinking".to_string()).or_insert(Value::Bool(true));
    out.insert("bos_token".to_string(), Value::String(BOS.to_string()));
    out
}

/// Python `Gemma4.forced_opening` (gemma4.py:427-428): the text that opens a
/// call to tool `name` (`None`: any tool), for a forced tool choice - [`CALL`]
/// plus `call:`, plus the name and its `{` when one tool is named.
#[must_use]
pub fn forced_opening(name: Option<&str>) -> String {
    match name {
        Some(n) if !n.is_empty() => format!("{CALL}call:{n}{{"),
        _ => format!("{CALL}call:"),
    }
}

/// Python `Gemma4.literal_tags` (gemma4.py:422-425): the frontend's literal
/// tags ([`flowtilla_models::dialect_base::literal_tags`]) plus the dialect's own tokens
/// mapped to `chr(MARK0 + k)` over [`OWN_TOKENS`]' order, every tag sorted
/// longest-first by code-point count (Python's stable `sorted`). The dict
/// merge gives a control that IS one of the dialect's own tokens its [`MARK0`]
/// mark at its own position.
#[must_use]
#[allow(clippy::cast_possible_truncation)] // [`OWN_TOKENS`] has 22 entries: the mark index never passes 21
pub fn literal_tags(controls: &[&str]) -> Vec<(String, char)> {
    let mut tags = flowtilla_models::dialect_base::literal_tags(controls);
    for (k, tok) in OWN_TOKENS.iter().enumerate() {
        let mark = char::from_u32(MARK0 + k as u32).unwrap_or(char::REPLACEMENT_CHARACTER);
        match tags.iter_mut().find(|(tag, _)| tag == tok) {
            Some(slot) => slot.1 = mark,
            None => tags.push(((*tok).to_string(), mark)),
        }
    }
    tags.sort_by_key(|pair| std::cmp::Reverse(pair.0.chars().count()));
    tags
}

// ---------------------------------------------------------------- the value scan

/// A Python `ValueError` of the value scan (gemma4.py:48, 77, 98, 108, 117):
/// the message Python raises with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValueError(pub String);

impl std::fmt::Display for ValueError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for ValueError {}

/// Python `_WORDS` (gemma4.py:38): the bare words a value may be.
fn word_value(raw: &str) -> Option<Value> {
    match raw {
        "true" => Some(Value::Bool(true)),
        "false" => Some(Value::Bool(false)),
        "null" => Some(Value::Null),
        _ => None,
    }
}

/// Python `_NUMBER` (gemma4.py:37) as a full-match test: `-?\d+(\.\d+)?([eE][+-]?\d+)?`.
/// The port matches ASCII digits only - a model's call never carries a
/// non-ASCII digit, and Python's `\d` on a str would (a documented deviation
/// the vLLM and llama.cpp Gemma parsers share).
fn number_full_match(raw: &str) -> bool {
    let b = raw.as_bytes();
    let mut i = 0;
    if i < b.len() && b[i] == b'-' {
        i += 1;
    }
    let digits_start = i;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    if i == digits_start {
        return false;
    }
    if i < b.len() && b[i] == b'.' {
        i += 1;
        let frac_start = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        if i == frac_start {
            return false;
        }
    }
    if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
        i += 1;
        if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
            i += 1;
        }
        let exp_start = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        if i == exp_start {
            return false;
        }
    }
    i == b.len()
}

/// A number as Python's `int(raw)` / `float(raw)` reads it (gemma4.py:116): a
/// run with `.`, `e` or `E` a float, the rest an int. Python's int is unbounded;
/// the port keeps it as `i64`, then `u64`, and one bigger than both as the
/// `f64` it parses to (a documented deviation). A float the `f64` cannot hold
/// (`1e999`, an infinity) becomes `null` - Python would keep the infinity and
/// `json.dumps` it as `Infinity`.
fn number_value(raw: &str) -> Value {
    let float = raw.contains('.') || raw.contains('e') || raw.contains('E');
    if float {
        return serde_json::Number::from_f64(raw.parse::<f64>().unwrap_or(0.0)).map_or(Value::Null, Value::Number);
    }
    if let Ok(n) = raw.parse::<i64>() {
        return Value::Number(n.into());
    }
    if let Ok(n) = raw.parse::<u64>() {
        return Value::Number(n.into());
    }
    serde_json::Number::from_f64(raw.parse::<f64>().unwrap_or(0.0)).map_or(Value::Null, Value::Number)
}

/// Python `_colon` (gemma4.py:41-49): the index of the `:` ending the bare key
/// at `s[i..]`, or `None` while it may still arrive; a key holds none of the
/// structure characters, so one before the colon is a [`ValueError`].
fn colon(s: &str, i: usize) -> Result<Option<usize>, ValueError> {
    for (offset, c) in s[i..].char_indices() {
        if c == ':' {
            return Ok(Some(i + offset));
        }
        if matches!(c, ',' | '{' | '}' | '[' | ']') {
            return Err(ValueError("an object key is not followed by :".to_string()));
        }
    }
    Ok(None)
}

/// Python `_skip_ws` (gemma4.py:51-54): the index of the first non-space
/// character at `s[i..]`.
fn skip_ws(s: &str, mut i: usize) -> usize {
    while let Some(c) = s[i..].chars().next() {
        if !py_is_space(c) {
            break;
        }
        i += c.len_utf8();
    }
    i
}

/// Python `_UNICODE_ESCAPE` as used by `_json_str` (gemma4.py:60-71): a `\u`
/// followed by four hex digits. The four digits after a `\u` at `s[i..]`
/// (where `s[i]` is the backslash): `Ok(None)` while they may still arrive,
/// `Ok(Some((unit, next)))` when all four are hex digits, or an error when a
/// character that is present is not a hex digit.
fn unicode_escape(s: &str, i: usize) -> Result<Option<(u32, usize)>, ValueError> {
    // `i` is at the backslash; the four digits start two bytes later.
    let mut unit: u32 = 0;
    for k in 0..4 {
        let Some(c) = s[i + 2 + k..].chars().next() else {
            return Ok(None);
        };
        let Some(digit) = c.to_digit(16) else {
            return Err(ValueError("invalid JSON string: Invalid \\uXXXX escape".to_string()));
        };
        unit = unit * 16 + digit;
    }
    Ok(Some((unit, i + 2 + 4)))
}

/// Python `_json_str` (gemma4.py:60-71): parse a JSON double-quoted string at
/// `s[i..]`, returning `(value, end)` or `None` while it may still grow
/// (unterminated, or cut off inside an escape, including a `\u` escape whose
/// fourth hex digit may still arrive). A complete but invalid escape is a
/// [`ValueError`], as Python's `json.JSONDecodeError` mapped through
/// `invalid JSON string: {msg}`.
fn json_str(s: &str, i: usize) -> Result<Option<(String, usize)>, ValueError> {
    let mut out = String::new();
    let mut pos = i + 1;
    while let Some(c) = s[pos..].chars().next() {
        match c {
            '"' => return Ok(Some((out, pos + 1))),
            '\\' => {
                let Some(esc) = s[pos + 1..].chars().next() else {
                    return Ok(None);
                };
                match esc {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    '/' => out.push('/'),
                    'b' => out.push('\u{8}'),
                    'f' => out.push('\u{c}'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'u' => {
                        let Some((unit, next)) = unicode_escape(s, pos)? else {
                            return Ok(None);
                        };
                        pos = next;
                        if (0xd800..0xdc00).contains(&unit) {
                            // A high surrogate pairs only with a following
                            // `\u` low surrogate; a lone surrogate has no
                            // `char` in Rust and is kept as U+FFFD.
                            if s[pos..].starts_with("\\u") {
                                match unicode_escape(s, pos)? {
                                    Some((low, after)) if (0xdc00..0xe000).contains(&low) => {
                                        let combined = 0x10000 + ((unit - 0xd800) << 10) + (low - 0xdc00);
                                        out.push(char::from_u32(combined).unwrap_or(char::REPLACEMENT_CHARACTER));
                                        pos = after;
                                    }
                                    Some((_low, _after)) => {
                                        // Not a low surrogate: Python's decoder
                                        // leaves this escape for the next step
                                        // (it may itself pair with a following
                                        // low surrogate), so push U+FFFD for
                                        // the high surrogate only and do not
                                        // advance past the second escape; the
                                        // loop decodes it.
                                        out.push(char::REPLACEMENT_CHARACTER);
                                    }
                                    None => return Ok(None),
                                }
                            } else {
                                out.push(char::REPLACEMENT_CHARACTER);
                            }
                        } else if (0xdc00..0xe000).contains(&unit) {
                            out.push(char::REPLACEMENT_CHARACTER);
                        } else {
                            out.push(char::from_u32(unit).unwrap_or(char::REPLACEMENT_CHARACTER));
                        }
                        continue;
                    }
                    _ => {
                        return Err(ValueError("invalid JSON string: Invalid \\escape".to_string()));
                    }
                }
                pos += 1 + esc.len_utf8();
                continue;
            }
            c if (c as u32) < 0x20 => {
                return Err(ValueError("invalid JSON string: Invalid control character".to_string()));
            }
            c => out.push(c),
        }
        pos += c.len_utf8();
    }
    Ok(None)
}

/// Python `_value` (gemma4.py:52-117): `(value, end)` of the value written at
/// `s[i..]`, or `None` while the text may still grow into one. A bare value
/// ends before the `,`, `}` or `]` that follows it. Text that cannot be a value
/// is a [`ValueError`].
fn value(s: &str, i: usize) -> Result<Option<(Value, usize)>, ValueError> {
    let i = skip_ws(s, i);
    if i >= s.len() {
        return Ok(None);
    }
    if let Some(rest) = s[i..].strip_prefix(QUOTE) {
        let rest_at = i + QUOTE.len();
        return match rest.find(QUOTE) {
            Some(j) => Ok(Some((Value::String(rest[..j].to_string()), rest_at + j + QUOTE.len()))),
            None => Ok(None),
        };
    }
    if s[i..].starts_with('"') {
        return json_str(s, i).map(|r| r.map(|(text, end)| (Value::String(text), end)));
    }
    if s[i..].starts_with('[') {
        return array(s, i);
    }
    if s[i..].starts_with('{') {
        return object(s, i);
    }
    // A bare value: it ends before the first `,`, `}` or `]` after `i`.
    let mut ends: Vec<usize> = [',', '}', ']']
        .iter()
        .filter_map(|c| s[i..].find(*c).map(|k| i + k))
        .collect();
    if ends.is_empty() {
        return Ok(None);
    }
    ends.sort_unstable();
    let end = ends[0];
    let raw = py_strip(&s[i..end]);
    if let Some(word) = word_value(raw) {
        return Ok(Some((word, end)));
    }
    if number_full_match(raw) {
        return Ok(Some((number_value(raw), end)));
    }
    Err(ValueError(format!(
        "{} is no value",
        flowtilla_models::pyfmt::py_repr_str(raw)
    )))
}

/// The `[...]` branch of Python `_value` (gemma4.py:60-77).
fn array(s: &str, i: usize) -> Result<Option<(Value, usize)>, ValueError> {
    let mut pos = i + 1;
    let mut items: Vec<Value> = Vec::new();
    loop {
        pos = skip_ws(s, pos);
        if pos >= s.len() {
            return Ok(None);
        }
        if s[pos..].starts_with(']') {
            return Ok(Some((Value::Array(items), pos + 1)));
        }
        let Some((item, next)) = value(s, pos)? else {
            return Ok(None);
        };
        items.push(item);
        pos = skip_ws(s, next);
        if pos >= s.len() {
            return Ok(None);
        }
        if s[pos..].starts_with(',') {
            pos += 1;
        } else if !s[pos..].starts_with(']') {
            return Err(ValueError("an array item is followed by neither , nor ]".to_string()));
        }
    }
}

/// The `{...}` branch of Python `_value` (gemma4.py:78-108).
fn object(s: &str, i: usize) -> Result<Option<(Value, usize)>, ValueError> {
    let mut pos = i + 1;
    let mut obj = Map::new();
    loop {
        pos = skip_ws(s, pos);
        if pos >= s.len() {
            return Ok(None);
        }
        if s[pos..].starts_with('}') {
            return Ok(Some((Value::Object(obj), pos + 1)));
        }
        // The key: wrapped in QUOTE, a JSON string, or bare up to its colon.
        let key;
        if let Some(rest) = s[pos..].strip_prefix(QUOTE) {
            let rest_at = pos + QUOTE.len();
            let Some(j) = rest.find(QUOTE) else {
                return Ok(None);
            };
            key = rest[..j].to_string();
            pos = rest_at + j + QUOTE.len();
        } else if s[pos..].starts_with('"') {
            let Some((decoded, next)) = json_str(s, pos)? else {
                return Ok(None);
            };
            key = decoded;
            pos = next;
        } else {
            let Some(j) = colon(s, pos)? else {
                return Ok(None);
            };
            key = py_strip(&s[pos..j]).to_string();
            pos = j;
        }
        pos = skip_ws(s, pos);
        if pos >= s.len() {
            return Ok(None);
        }
        if !s[pos..].starts_with(':') {
            return Err(ValueError("an object key is not followed by :".to_string()));
        }
        let Some((val, next)) = value(s, pos + 1)? else {
            return Ok(None);
        };
        obj.insert(key, val);
        pos = skip_ws(s, next);
        if pos >= s.len() {
            return Ok(None);
        }
        if s[pos..].starts_with(',') {
            pos += 1;
        } else if !s[pos..].starts_with('}') {
            return Err(ValueError("an object value is followed by neither , nor }".to_string()));
        }
    }
}

// ---------------------------------------------------------------- output parser

/// Where inside a call the parser is: the Python `self.sub` string
/// (gemma4.py:132): `name | key | value | string | after | tail | skip`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Sub {
    /// `"name"`: reading the call's name up to its `{` or `<tool_call|>`.
    Name,
    /// `"key"`: reading an argument key.
    Key,
    /// `"value"`: reading a whole (non-string) argument value.
    Value,
    /// `"string"`: inside a string value, as it arrives.
    String,
    /// `"after"`: after a value, at the `,` or `}` that follows it.
    After,
    /// `"tail"`: the call's own end follows its closing brace.
    Tail,
    /// `"skip"`: the rest of a call that made no sense.
    Skip,
}

/// `json.dumps(text, ensure_ascii=False)[1:-1]` (gemma4.py:291, 345): the text
/// as Python's JSON writer escapes it, without the surrounding quotes.
fn json_str_inner(text: &str) -> String {
    let dumped = py_json_dumps_text(text);
    dumped[1..dumped.len() - 1].to_string()
}

/// Python `_thought_opening` (gemma4.py:211-227): `(consumed length, next
/// state)` of a thought opening at `text`'s start, or `None` to wait for an
/// incomplete marker. The state is `None` for Python's `""` - no opening.
/// A `HEAD` opens reasoning; a `THOUGHT` followed by `CLOSE` or `CALL_END`
/// consumes that marker too and goes to content (a `CALL` is left for the
/// content parser), while a `THOUGHT` followed by a partial marker waits.
fn thought_opening(text: &str) -> Option<(usize, Option<ParserState>)> {
    if text.starts_with(HEAD) {
        return Some((HEAD.len(), Some(ParserState::Reasoning)));
    }
    if HEAD.starts_with(text) {
        return None;
    }
    if let Some(following) = text.strip_prefix(THOUGHT) {
        for marker in [CLOSE, CALL, CALL_END] {
            if following.starts_with(marker) {
                let consumed = THOUGHT.len() + if marker == CALL { 0 } else { marker.len() };
                return Some((consumed, Some(ParserState::Content)));
            }
            if marker.starts_with(following) {
                return None;
            }
        }
    }
    Some((0, None))
}

/// Incremental parser of the model's text (basalt @ 0db0a4faa
/// serve/models/gemma4.py 120-353): `state` is `"reasoning"`, `"content"` or
/// `"call"`; text is held back while it may still be the start of a marker. A
/// call's arguments are streamed as JSON, a string value as it arrives and any
/// other value once it is whole; a call that stops making sense is closed
/// without a `"tool_call"` and its text is dropped up to its end.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)] // the four bools are the Python's four parser switches, each its own
pub struct Gemma4Parser {
    state: ParserState,
    buf: String,
    stream_tools: bool,
    /// Python's `self.calls` (gemma4.py:130): no tools offered (none in the
    /// request, or `tool_choice` `"none"`): no calls.
    calls: bool,
    /// Python's `self.fresh` (gemma4.py:131): the thinking's own opening may
    /// still arrive (a prompt may have written it).
    fresh: bool,
    sub: Sub,
    call: Option<ToolCall>,
    args: Map<String, Value>,
    /// Python's `self.first` (gemma4.py:135): no argument written yet.
    first: bool,
    key: String,
    next_id: u64,
}

impl Gemma4Parser {
    /// `Gemma4Parser(thinking=..., tools=..., stream_tools=...)` (gemma4.py
    /// 126-136). `tools` is only read for its truthiness (`self.calls`): a
    /// `Some` non-empty array offers calls, anything else none.
    #[must_use]
    pub fn new(thinking: bool, tools: Option<&Value>, stream_tools: bool) -> Self {
        let calls = matches!(tools, Some(Value::Array(items)) if !items.is_empty());
        Self {
            state: if thinking {
                ParserState::Reasoning
            } else {
                ParserState::Content
            },
            buf: String::new(),
            stream_tools,
            calls,
            fresh: thinking,
            sub: Sub::Name,
            call: None,
            args: Map::new(),
            first: true,
            key: String::new(),
            next_id: 0,
        }
    }

    /// Python `feed` (gemma4.py:323-334): the events of one delta; the loop
    /// runs while a state changed and more may follow in the buffer.
    pub fn feed(&mut self, delta: &str) -> Vec<Event> {
        self.buf.push_str(delta);
        flowtilla_models::dialect_shared::feed_loop(|out| match self.state {
            ParserState::Reasoning => self.reasoning(out),
            ParserState::Content => self.content(out),
            ParserState::Call => self.call_block(out),
        })
    }

    /// Python `finish` (gemma4.py:336-353): end of generation, flush what is
    /// held. A call cut off mid-way is closed into valid JSON without a
    /// `"tool_call"` (a string value keeps the text it has; a key or a nested
    /// value not yet whole is left out); text that was only the start of a
    /// marker is text.
    pub fn finish(&mut self) -> Vec<Event> {
        let mut out: Vec<Event> = Vec::new();
        match self.state {
            ParserState::Call => {
                if self.call.is_some() {
                    if self.sub == Sub::String {
                        let held = self.buf.clone();
                        self.args_string_push(&held);
                        self.emit_args(&mut out, &(json_str_inner(&held) + "\""));
                    }
                    self.emit_args(&mut out, "}");
                    self.call = None;
                } else if self.sub == Sub::Name && !py_strip(&self.buf).is_empty() {
                    out.push(flowtilla_models::dialect_shared::opener_text_event(CALL, &self.buf));
                }
            }
            ParserState::Reasoning | ParserState::Content => {
                flowtilla_models::dialect_shared::finish_held_text(&mut self.buf, self.state, &mut out);
            }
        }
        self.buf = String::new();
        out
    }

    /// The parser's state: Python `self.state` (gemma4.py:127).
    #[must_use]
    pub fn state(&self) -> ParserState {
        self.state
    }

    /// The text the parser holds back: Python `self.buf` (gemma4.py:128).
    #[must_use]
    pub fn buf(&self) -> &str {
        &self.buf
    }

    /// Python `_args` (gemma4.py:139-141): one streamed piece of the current
    /// call's JSON, when there is a piece and the call streams.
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

    /// Python `_put` (gemma4.py:143-148): writes the pending key and `value`
    /// into the arguments, streaming the pair as JSON.
    fn put(&mut self, out: &mut Vec<Event>, value: &Value) {
        self.args.insert(self.key.clone(), value.clone());
        let piece = format!(
            "{}{}:{}",
            if self.first { "" } else { "," },
            py_json_dumps_text(&self.key),
            py_json_dumps_compact(value)
        );
        self.emit_args(out, &piece);
        self.first = false;
    }

    /// Python `_close` (gemma4.py:150-155): the call's arguments closed into
    /// valid JSON; no `"tool_call"` follows.
    fn close(&mut self, out: &mut Vec<Event>) {
        if self.call.is_some() {
            self.emit_args(out, "}");
            self.call = None;
        }
        self.sub = Sub::Skip;
    }

    /// Python `_begin` (gemma4.py:204-209): a call opens. The id the Python's
    /// `ToolCall` default factory makes (`"call_" + uuid4().hex[:24]`,
    /// frontend.py:845) is counted here, as the other ported parsers do.
    fn begin(&mut self, out: &mut Vec<Event>, name: &str) {
        self.next_id += 1;
        self.call = Some(ToolCall {
            name: name.to_string(),
            arguments: Value::Object(Map::new()),
            id: format!("call_{:024x}", self.next_id),
        });
        self.args = Map::new();
        self.first = true;
        if self.stream_tools {
            let call = self.call.clone();
            out.push(Event {
                kind: EventKind::ToolStart,
                text: String::new(),
                call,
            });
        }
        self.emit_args(out, "{");
    }

    /// Python `_end` (gemma4.py:211-214): the call's arguments closed and the
    /// finished call announced.
    fn end(&mut self, out: &mut Vec<Event>) {
        self.emit_args(out, "}");
        if flowtilla_models::dialect_shared::end_call_event(&mut self.call, &self.args, out) {
            self.sub = Sub::Tail;
        }
    }

    /// The pending string argument grows by `text` (gemma4.py:290, 344).
    fn args_string_push(&mut self, text: &str) {
        let entry = self
            .args
            .entry(self.key.clone())
            .or_insert_with(|| Value::String(String::new()));
        if let Value::String(s) = entry {
            s.push_str(text);
        }
    }

    /// Python `_reasoning` (gemma4.py:158-175): advance the reasoning state;
    /// `true` when the state changed.
    fn reasoning(&mut self, out: &mut Vec<Event>) -> bool {
        if self.fresh {
            let Some((length, state)) = thought_opening(&self.buf) else {
                return false;
            };
            self.buf = self.buf[length..].to_string();
            self.fresh = false;
            if state == Some(ParserState::Content) {
                self.state = ParserState::Content;
                return true;
            }
        }
        if let Some(end) = self.buf.find(CLOSE) {
            if end > 0 {
                out.push(Event {
                    kind: EventKind::Reasoning,
                    text: self.buf[..end].to_string(),
                    call: None,
                });
            }
            self.buf = self.buf[end + CLOSE.len()..].to_string();
            self.state = ParserState::Content;
            return true;
        }
        flowtilla_models::dialect_shared::emit_reasoning_tail(&mut self.buf, out, &[CLOSE])
    }

    /// Python `_content` (gemma4.py:177-201): advance the answer state; `true`
    /// when the state changed.
    fn content(&mut self, out: &mut Vec<Event>) -> bool {
        let tags: &[&str] = if self.calls { &[CHANNEL, CALL] } else { &[CHANNEL] };
        let mut found: Vec<(usize, &str)> = Vec::new();
        for tag in tags {
            if let Some(i) = self.buf.find(tag) {
                found.push((i, tag));
            }
        }
        if found.is_empty() {
            let keep = hold_back(&self.buf, tags);
            if self.buf.len() > keep {
                let cut = self.buf.len() - keep;
                out.push(Event {
                    kind: EventKind::Content,
                    text: self.buf[..cut].to_string(),
                    call: None,
                });
                self.buf = self.buf[cut..].to_string();
            }
            return false;
        }
        found.sort_by_key(|(i, _)| *i);
        let (at, tag) = found[0];
        if at > 0 {
            out.push(Event {
                kind: EventKind::Content,
                text: self.buf[..at].to_string(),
                call: None,
            });
        }
        let rest = &self.buf[at..];
        if tag == CALL {
            self.buf = rest[CALL.len()..].to_string();
            self.state = ParserState::Call;
            self.sub = Sub::Name;
            return true;
        }
        let Some((length, state)) = thought_opening(rest) else {
            self.buf = rest.to_string();
            return false;
        };
        if length > 0 {
            // A thought channel the model opens in its answer.
            self.buf = rest[length..].to_string();
            if let Some(state) = state {
                self.state = state;
            }
            self.fresh = false;
            return true;
        }
        // A channel of another name is text.
        out.push(Event {
            kind: EventKind::Content,
            text: CHANNEL.to_string(),
            call: None,
        });
        self.buf = rest[CHANNEL.len()..].to_string();
        true
    }

    /// Python `_call` (gemma4.py:216-320): advance inside a call; `true` when
    /// more may follow in the buffer.
    fn call_block(&mut self, out: &mut Vec<Event>) -> bool {
        match self.sub {
            Sub::Name => self.call_name(out),
            Sub::Key => self.call_key(out),
            Sub::Value => self.call_value(out),
            Sub::String => self.call_string(out),
            Sub::After => self.call_after(out),
            Sub::Tail => self.call_tail(),
            Sub::Skip => self.call_skip(),
        }
    }

    /// The `"name"` sub-state (gemma4.py:219-240).
    fn call_name(&mut self, out: &mut Vec<Event>) -> bool {
        if !self.buf.starts_with("call:") {
            if "call:".starts_with(self.buf.as_str()) {
                return false;
            }
            // Not a call: text.
            out.push(Event {
                kind: EventKind::Content,
                text: CALL.to_string(),
                call: None,
            });
            self.state = ParserState::Content;
            return true;
        }
        let mut ends: Vec<usize> = [self.buf.find('{'), self.buf.find(CALL_END)]
            .into_iter()
            .flatten()
            .collect();
        if ends.is_empty() {
            return false;
        }
        ends.sort_unstable();
        let at = ends[0];
        let name = py_strip(&self.buf["call:".len()..at]).to_string();
        if name.is_empty() {
            self.buf = self.buf[at..].to_string();
            self.sub = Sub::Skip;
            return true;
        }
        self.begin(out, &name);
        if self.buf[at..].starts_with('{') {
            self.buf = self.buf[at + 1..].to_string();
            self.sub = Sub::Key;
        } else {
            // No braces: a call with no arguments.
            self.buf = self.buf[at..].to_string();
            self.end(out);
        }
        true
    }

    /// The `"key"` sub-state (gemma4.py:241-267).
    fn call_key(&mut self, out: &mut Vec<Event>) -> bool {
        if self.buf.starts_with('}') {
            self.buf = self.buf[1..].to_string();
            self.end(out);
            return true;
        }
        let colon_at;
        if let Some(rest) = self.buf.strip_prefix(QUOTE) {
            let Some(j) = rest.find(QUOTE) else {
                return false;
            };
            let colon = QUOTE.len() + j + QUOTE.len();
            if colon >= self.buf.len() {
                return false;
            }
            self.key = rest[..j].to_string();
            colon_at = colon;
        } else if QUOTE.starts_with(self.buf.as_str()) {
            return false;
        } else {
            match colon(&self.buf, 0) {
                Err(_) => {
                    self.close(out);
                    return true;
                }
                Ok(None) => return false,
                Ok(Some(j)) => {
                    self.key = self.buf[..j].to_string();
                    colon_at = j;
                }
            }
        }
        if !self.buf[colon_at..].starts_with(':') {
            self.close(out);
            return true;
        }
        self.buf = self.buf[colon_at + 1..].to_string();
        self.sub = Sub::Value;
        true
    }

    /// The `"value"` sub-state (gemma4.py:268-285).
    fn call_value(&mut self, out: &mut Vec<Event>) -> bool {
        if self.buf.starts_with(QUOTE) {
            let piece = format!(
                "{}{}:{}",
                if self.first { "" } else { "," },
                py_json_dumps_text(&self.key),
                "\""
            );
            self.emit_args(out, &piece);
            self.first = false;
            self.buf = self.buf[QUOTE.len()..].to_string();
            self.sub = Sub::String;
            self.args.insert(self.key.clone(), Value::String(String::new()));
            return true;
        }
        if QUOTE.starts_with(self.buf.as_str()) {
            return false;
        }
        let Ok(scanned) = value(&self.buf, 0) else {
            self.close(out);
            return true;
        };
        let Some((val, end)) = scanned else {
            return false;
        };
        self.put(out, &val);
        self.buf = self.buf[end..].to_string();
        self.sub = Sub::After;
        true
    }

    /// The `"string"` sub-state (gemma4.py:286-296).
    fn call_string(&mut self, out: &mut Vec<Event>) -> bool {
        let end = self.buf.find(QUOTE);
        let keep = if end.is_some() {
            0
        } else {
            hold_back(&self.buf, &[QUOTE])
        };
        let cut = end.unwrap_or(self.buf.len() - keep);
        let text = self.buf[..cut].to_string();
        self.args_string_push(&text);
        let piece = if end.is_some() {
            json_str_inner(&text) + "\""
        } else {
            json_str_inner(&text)
        };
        self.emit_args(out, &piece);
        if end.is_none() {
            self.buf = self.buf[self.buf.len() - keep..].to_string();
            return false;
        }
        self.buf = self.buf[cut + QUOTE.len()..].to_string();
        self.sub = Sub::After;
        true
    }

    /// The `"after"` sub-state (gemma4.py:297-307).
    fn call_after(&mut self, out: &mut Vec<Event>) -> bool {
        if self.buf.is_empty() {
            return false;
        }
        if self.buf.starts_with(',') {
            self.buf = self.buf[1..].to_string();
            self.sub = Sub::Key;
        } else if self.buf.starts_with('}') {
            self.buf = self.buf[1..].to_string();
            self.end(out);
        } else {
            self.close(out);
        }
        true
    }

    /// The `"tail"` sub-state (gemma4.py:308-314): the call's own end follows
    /// its closing brace.
    fn call_tail(&mut self) -> bool {
        if self.buf.starts_with(CALL_END) {
            self.buf = self.buf[CALL_END.len()..].to_string();
        } else if CALL_END.starts_with(self.buf.as_str()) {
            return false;
        }
        self.state = ParserState::Content;
        true
    }

    /// The `"skip"` sub-state (gemma4.py:315-320): the rest of a call that made
    /// no sense, dropped up to its end.
    fn call_skip(&mut self) -> bool {
        if let Some(end) = self.buf.find(CALL_END) {
            self.buf = self.buf[end + CALL_END.len()..].to_string();
            self.state = ParserState::Content;
            return true;
        }
        let keep = hold_back(&self.buf, &[CALL_END]);
        self.buf = self.buf[self.buf.len() - keep..].to_string();
        false
    }
}

impl ShapeParser for Gemma4Parser {
    fn feed(&mut self, delta: &str, _final_: bool) -> Vec<Event> {
        // Python's `Gemma4Parser.feed(delta)` (gemma4.py 323-334) takes no
        // final flag: the parser holds text back while it may still be the
        // start of a marker and `finish` (gemma4.py 336-353) flushes what is
        // left, whatever the run's end says.
        Gemma4Parser::feed(self, delta)
    }

    fn finish(&mut self) -> Vec<Event> {
        Gemma4Parser::finish(self)
    }

    fn state(&self) -> PState {
        match Gemma4Parser::state(self) {
            ParserState::Reasoning => PState::Reasoning,
            ParserState::Content => PState::Content,
            ParserState::Call => PState::Call,
        }
    }

    fn buf(&mut self) -> &str {
        Gemma4Parser::buf(self)
    }

    fn ends_in_a_quote(&self) -> bool {
        // As the DeepSeek parser: `ends_in_a_quote` (frontend.py 1444-1465)
        // reads the parser's `line` through a `getattr` default of `""`, and
        // the Gemma parser holds no `line` (gemma4.py 120-353), so every
        // answer answers false.
        false
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use serde_json::json;

    fn feed_all(parser: &mut Gemma4Parser, text: &str) -> Vec<Event> {
        let mut out = parser.feed(text);
        out.extend(parser.finish());
        out
    }

    fn texts(events: &[Event], kind: EventKind) -> Vec<String> {
        events
            .iter()
            .filter(|e| e.kind == kind)
            .map(|e| e.text.clone())
            .collect()
    }

    fn tools() -> Value {
        json!([{"name": "f"}])
    }

    #[test]
    fn reasoning_then_content() {
        let mut p = Gemma4Parser::new(true, None, true);
        let events = feed_all(&mut p, "thinking<channel|>the answer");
        assert_eq!(texts(&events, EventKind::Reasoning), vec!["thinking"]);
        assert_eq!(texts(&events, EventKind::Content), vec!["the answer"]);
        assert_eq!(p.state(), ParserState::Content);
    }

    #[test]
    fn the_head_is_consumed_when_it_may_still_arrive() {
        let mut p = Gemma4Parser::new(true, None, true);
        // fresh: the head may still arrive, split across feeds.
        assert!(p.feed("<|channe").is_empty(), "the split head holds back");
        let events = p.feed("l>thought\nhi<channel|>");
        assert_eq!(texts(&events, EventKind::Reasoning), vec!["hi"]);
        assert!(p.finish().is_empty(), "the closed thinking holds nothing");
    }

    #[test]
    fn a_hold_back_marker_is_not_text() {
        let mut p = Gemma4Parser::new(false, None, true);
        // "<|channe" is a proper prefix of the channel marker: held back.
        assert_eq!(texts(&p.feed("answer <|channe"), EventKind::Content), vec!["answer "]);
        let events = p.feed("l>rest");
        // The channel is text (its text does not open a thought), the rest follows.
        assert_eq!(
            texts(&events, EventKind::Content),
            vec!["<|channel>".to_string(), "rest".to_string()]
        );
    }

    #[test]
    fn a_channel_of_another_name_is_text() {
        let mut p = Gemma4Parser::new(false, None, true);
        let events = feed_all(&mut p, "a<|channel>other");
        assert_eq!(
            texts(&events, EventKind::Content),
            vec!["a".to_string(), "<|channel>".to_string(), "other".to_string()]
        );
    }

    #[test]
    fn a_call_parses_into_a_tool_call() {
        let tools = tools();
        let mut p = Gemma4Parser::new(false, Some(&tools), true);
        // The declaration grammar: bare keys, string values wrapped in QUOTE.
        let events = feed_all(&mut p, r#"<|tool_call>call:f{city:<|"|>Paris<|"|>}<tool_call|>"#);
        let calls: Vec<&Event> = events.iter().filter(|e| e.kind == EventKind::ToolCall).collect();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].call.as_ref().unwrap().name, "f");
        assert_eq!(calls[0].call.as_ref().unwrap().arguments, json!({"city": "Paris"}));
        let args: String = texts(&events, EventKind::ToolArgs).concat();
        assert_eq!(args, r#"{"city":"Paris"}"#);
    }

    #[test]
    fn a_string_value_streams_as_it_arrives() {
        let tools = tools();
        let mut p = Gemma4Parser::new(false, Some(&tools), true);
        let mut events = p.feed(r#"<|tool_call>call:f{city:<|"|>Par"#);
        // The string is not closed yet: what arrived streams, the tail waits.
        assert_eq!(texts(&events, EventKind::ToolArgs).concat(), r#"{"city":"Par"#);
        events.extend(p.feed(r#"is<|"|>}<tool_call|>"#));
        events.extend(p.finish());
        let calls: Vec<&Event> = events.iter().filter(|e| e.kind == EventKind::ToolCall).collect();
        assert_eq!(calls[0].call.as_ref().unwrap().arguments, json!({"city": "Paris"}));
        assert_eq!(texts(&events, EventKind::ToolArgs).concat(), r#"{"city":"Paris"}"#);
    }

    #[test]
    fn a_call_with_no_arguments() {
        let tools = tools();
        let mut p = Gemma4Parser::new(false, Some(&tools), true);
        let events = feed_all(&mut p, "<|tool_call>call:f<tool_call|>");
        let calls: Vec<&Event> = events.iter().filter(|e| e.kind == EventKind::ToolCall).collect();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].call.as_ref().unwrap().arguments, json!({}));
    }

    #[test]
    fn bare_values_numbers_bools_null_and_nesting() {
        let tools = tools();
        let mut p = Gemma4Parser::new(false, Some(&tools), true);
        let events = feed_all(
            &mut p,
            r#"<|tool_call>call:f{a:1,b:2.5,c:true,d:null,e:[1,<|"|>x<|"|>],g:{h:false}}<tool_call|>"#,
        );
        let calls: Vec<&Event> = events.iter().filter(|e| e.kind == EventKind::ToolCall).collect();
        assert_eq!(
            calls[0].call.as_ref().unwrap().arguments,
            json!({"a": 1, "b": 2.5, "c": true, "d": null, "e": [1, "x"], "g": {"h": false}})
        );
        // The streamed arguments: compact JSON (`separators=(",", ":")`,
        // gemma4.py 147), the string value as it arrived.
        let args: String = texts(&events, EventKind::ToolArgs).concat();
        assert_eq!(args, r#"{"a":1,"b":2.5,"c":true,"d":null,"e":[1,"x"],"g":{"h":false}}"#);
    }

    #[test]
    fn a_quoted_key_is_read() {
        let tools = tools();
        let mut p = Gemma4Parser::new(false, Some(&tools), true);
        let events = feed_all(&mut p, "<|tool_call>call:f{<|\"|>my key<|\"|>:1}<tool_call|>");
        let calls: Vec<&Event> = events.iter().filter(|e| e.kind == EventKind::ToolCall).collect();
        assert_eq!(calls[0].call.as_ref().unwrap().arguments, json!({"my key": 1}));
    }

    #[test]
    fn a_malformed_call_is_closed_without_a_tool_call() {
        let tools = tools();
        let mut p = Gemma4Parser::new(false, Some(&tools), true);
        let events = feed_all(&mut p, "<|tool_call>call:f{oops}<tool_call|>after");
        assert!(events.iter().all(|e| e.kind != EventKind::ToolCall));
        // The skipped text is dropped up to the call's end, then `after` is
        // content again.
        assert!(texts(&events, EventKind::Content).contains(&"after".to_string()));
    }

    #[test]
    fn a_cut_off_call_closes_into_valid_json() {
        let tools = tools();
        let mut p = Gemma4Parser::new(false, Some(&tools), true);
        let mut events = p.feed(r#"<|tool_call>call:f{a:<|"|>text"#);
        events.extend(p.finish());
        // No tool_call: the call was cut off mid-string; the string keeps the
        // text it has and the JSON closes.
        assert!(events.iter().all(|e| e.kind != EventKind::ToolCall));
        let args: String = texts(&events, EventKind::ToolArgs).concat();
        assert_eq!(args, r#"{"a":"text"}"#);
    }

    #[test]
    fn a_cut_off_key_is_left_out() {
        let tools = tools();
        let mut p = Gemma4Parser::new(false, Some(&tools), true);
        let mut events = p.feed("<|tool_call>call:f{a");
        events.extend(p.finish());
        assert!(events.iter().all(|e| e.kind != EventKind::ToolCall));
        let args: String = texts(&events, EventKind::ToolArgs).concat();
        assert_eq!(args, "{}");
    }

    #[test]
    fn no_tools_means_no_calls() {
        let mut p = Gemma4Parser::new(false, None, true);
        let events = feed_all(&mut p, "<|tool_call>call:f{}<tool_call|>");
        // The call tag is not scanned: it is content.
        assert!(events.iter().all(|e| e.kind == EventKind::Content));
        assert!(events.iter().any(|e| e.text.contains("<|tool_call>")));
    }

    #[test]
    fn a_thought_channel_in_the_answer_reopens_reasoning() {
        let mut p = Gemma4Parser::new(false, None, true);
        let events = feed_all(&mut p, "answer<|channel>thought\nmore thinking<channel|>done");
        assert!(texts(&events, EventKind::Reasoning).contains(&"more thinking".to_string()));
        assert!(texts(&events, EventKind::Content).contains(&"done".to_string()));
    }

    #[test]
    fn a_not_a_call_is_text() {
        let tools = tools();
        let mut p = Gemma4Parser::new(false, Some(&tools), true);
        let events = feed_all(&mut p, "<|tool_call>not a call");
        // The opener is text, then the rest is content again.
        assert_eq!(
            texts(&events, EventKind::Content),
            vec!["<|tool_call>".to_string(), "not a call".to_string()]
        );
    }

    #[test]
    fn forced_opening_shapes() {
        assert_eq!(forced_opening(Some("f")), "<|tool_call>call:f{");
        assert_eq!(forced_opening(None), "<|tool_call>call:");
        assert_eq!(forced_opening(Some("")), "<|tool_call>call:");
    }

    #[test]
    fn effort_level_null_is_empty_string() {
        assert_eq!(effort_level(&EffortInput::Null), Ok(String::new()));
    }

    #[test]
    fn effort_is_the_identity_for_a_string_and_an_error_for_an_int() {
        assert_eq!(
            effort_level(&EffortInput::Str("high".to_string())),
            Ok("high".to_string())
        );
        assert_eq!(
            effort_level(&EffortInput::Int(5)),
            Err("unknown reasoning effort 5: use none, low, medium, high or max".to_string())
        );
    }

    #[test]
    fn template_kwargs_drop_effort_set_the_switch_and_the_bos() {
        let mut kwargs = Map::new();
        kwargs.insert("reasoning_effort".to_string(), json!("high"));
        kwargs.insert("preserve_reasoning".to_string(), json!(true));
        let out = template_kwargs(&kwargs);
        assert_eq!(out.get("enable_thinking"), Some(&json!(true)));
        assert_eq!(out.get("bos_token"), Some(&json!(BOS)));
        assert!(!out.contains_key("reasoning_effort"));
        assert_eq!(out.get("preserve_thinking"), Some(&json!(true)));
        // An existing enable_thinking keeps its value.
        let mut kwargs = Map::new();
        kwargs.insert("enable_thinking".to_string(), json!(false));
        let out = template_kwargs(&kwargs);
        assert_eq!(out.get("enable_thinking"), Some(&json!(false)));
    }

    #[test]
    fn literal_tags_carry_the_own_tokens_and_sort_longest_first() {
        let tags = literal_tags(&[]);
        // The longest tags are the 16-char ones; the stable sort keeps the
        // frontend's `<|vision_start|>` first.
        assert_eq!(tags[0].0, "<|vision_start|>");
        assert!(tags
            .iter()
            .any(|(t, m)| t == "<|channel>" && *m == char::from_u32(MARK0 + 6).unwrap()));
        // The frontend's `<think>` mark survives.
        assert!(tags.iter().any(|(t, m)| t == "<think>" && *m == '\u{F0E01}'));
        for w in tags.windows(2) {
            assert!(w[0].0.chars().count() >= w[1].0.chars().count());
        }
    }

    #[test]
    fn an_own_token_that_is_a_control_takes_its_own_mark() {
        // `<|image|>` is not a frontend literal tag but IS an own token: the
        // own merge gives it the MARK0 mark. A control that is an own token
        // keeps its position and takes the own mark.
        let tags = literal_tags(&["<|image|>"]);
        let (_, mark) = tags.iter().find(|(t, _)| t == "<|image|>").unwrap();
        assert_eq!(*mark, char::from_u32(MARK0 + 16).unwrap());
    }

    #[test]
    fn value_scan_edges() {
        // A bare value ends before the separator that follows it.
        assert_eq!(value("12,x", 0).unwrap(), Some((json!(12), 2)));
        assert_eq!(value("-1.5e3]", 0).unwrap(), Some((json!(-1500.0), 6)));
        // A word is a word only whole; with no terminator it may still grow.
        assert!(value("truely,", 0).is_err());
        assert_eq!(value("truely", 0).unwrap(), None);
        assert_eq!(value("null}", 0).unwrap(), Some((json!(null), 4)));
        // Still growing.
        assert_eq!(value("4", 0).unwrap(), None);
        assert_eq!(value("", 0).unwrap(), None);
        // A quoted value.
        assert_eq!(
            value("<|\"|>hi<|\"|>,", 0).unwrap(),
            Some((json!("hi"), "<|\"|>hi<|\"|>".len()))
        );
        // Nested (the declaration grammar's keys are bare or QUOTE-wrapped;
        // a JSON-quoted key is decoded by `_json_str`).
        let (v, end) = value("{a:[1,2]}", 0).unwrap().unwrap();
        assert_eq!(v, json!({"a": [1, 2]}));
        assert_eq!(end, 9);
        let (vq, _) = value("{\"k\":1}", 0).unwrap().unwrap();
        assert_eq!(vq, json!({"k": 1}));
        // A JSON-quoted key may itself hold a structure character.
        let (vq, _) = value("{\"a,\":1}", 0).unwrap().unwrap();
        assert_eq!(vq, json!({"a,": 1}));
        // A wrapped object key.
        let (v, _) = value("{<|\"|>k<|\"|>:2}", 0).unwrap().unwrap();
        assert_eq!(v, json!({"k": 2}));
    }

    #[test]
    fn a_json_quoted_string_value_decodes_escapes() {
        // Python `_value` (gemma4.py:56-57): `if s[i] == '"': return _json_str(s, i)`.
        let tools = tools();
        let mut p = Gemma4Parser::new(false, Some(&tools), true);
        let mut input = CALL.to_string();
        input.push_str(r#"call:f{city:"a\"b"}"#);
        input.push_str(CALL_END);
        let events = feed_all(&mut p, &input);
        let calls: Vec<&Event> = events.iter().filter(|e| e.kind == EventKind::ToolCall).collect();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].call.as_ref().unwrap().arguments, json!({"city": "a\"b"}));
        assert_eq!(texts(&events, EventKind::ToolArgs).concat(), r#"{"city":"a\"b"}"#);
        // A JSON-string value split across two feeds waits, then parses whole.
        let mut p = Gemma4Parser::new(false, Some(&tools), true);
        let mut first = CALL.to_string();
        first.push_str(r#"call:f{city:"Par"#);
        assert!(p.feed(&first).iter().all(|e| e.kind != EventKind::ToolCall));
        let mut second = String::from(r#"is"}"#);
        second.push_str(CALL_END);
        let mut events = p.feed(&second);
        events.extend(p.finish());
        let calls: Vec<&Event> = events.iter().filter(|e| e.kind == EventKind::ToolCall).collect();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].call.as_ref().unwrap().arguments, json!({"city": "Paris"}));
        // An unterminated JSON string at finish: `value` still waits, so the
        // call closes without a tool_call.
        assert_eq!(value("\"abc", 0).unwrap(), None);
        let mut p = Gemma4Parser::new(false, Some(&tools), true);
        let mut cut = CALL.to_string();
        cut.push_str(r#"call:f{city:"abc"#);
        let mut events = p.feed(&cut);
        events.extend(p.finish());
        assert!(events.iter().all(|e| e.kind != EventKind::ToolCall));
        assert_eq!(texts(&events, EventKind::ToolArgs).concat(), "{}");
    }

    #[test]
    fn a_nested_json_quoted_key_is_decoded() {
        // Python `_value` object branch (gemma4.py:89-93):
        // `elif s[pos] == '"': r = _json_str(s, pos)`.
        let tools = tools();
        let mut p = Gemma4Parser::new(false, Some(&tools), true);
        let mut input = CALL.to_string();
        input.push_str(r#"call:f{meta:{"k":1}}"#);
        input.push_str(CALL_END);
        let events = feed_all(&mut p, &input);
        let calls: Vec<&Event> = events.iter().filter(|e| e.kind == EventKind::ToolCall).collect();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].call.as_ref().unwrap().arguments, json!({"meta": {"k": 1}}));
        assert_eq!(texts(&events, EventKind::ToolArgs).concat(), r#"{"meta":{"k":1}}"#);
    }

    #[test]
    fn a_nested_space_key_is_stripped() {
        // Python `_value` object branch (gemma4.py:80-98): `_skip_ws` before
        // the key, a bare key read with `s[pos:j].strip()`, then `_skip_ws`
        // before the colon.
        let tools = tools();
        let mut p = Gemma4Parser::new(false, Some(&tools), true);
        let mut input = CALL.to_string();
        input.push_str("call:f{meta:{ note : 1 }}");
        input.push_str(CALL_END);
        let events = feed_all(&mut p, &input);
        let calls: Vec<&Event> = events.iter().filter(|e| e.kind == EventKind::ToolCall).collect();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].call.as_ref().unwrap().arguments, json!({"meta": {"note": 1}}));
        assert_eq!(texts(&events, EventKind::ToolArgs).concat(), r#"{"meta":{"note":1}}"#);
        // A tab around the key is whitespace too.
        let (v, _) = value("{\tnote\t:1}", 0).unwrap().unwrap();
        assert_eq!(v, json!({"note": 1}));
    }

    #[test]
    fn thought_without_newline_then_close() {
        // Python `_thought_opening` (gemma4.py:211-227), used in `_reasoning`:
        // a `THOUGHT` followed by `CLOSE` consumes both and goes to content.
        let mut p = Gemma4Parser::new(true, None, true);
        let input = format!("{THOUGHT}{CLOSE}done");
        let events = feed_all(&mut p, &input);
        assert_eq!(texts(&events, EventKind::Reasoning), Vec::<String>::new());
        assert_eq!(texts(&events, EventKind::Content), vec!["done"]);
    }

    #[test]
    fn thought_without_newline_then_call_and_split_opening() {
        // Python `_thought_opening`, used in `_reasoning`: a `THOUGHT`
        // followed by `CALL` consumes only the `THOUGHT` and goes to content,
        // leaving the call for the content parser.
        let tools = tools();
        let mut p = Gemma4Parser::new(true, Some(&tools), true);
        let mut input = THOUGHT.to_string();
        input.push_str(CALL);
        input.push_str(r"call:f{a:1}");
        input.push_str(CALL_END);
        let events = feed_all(&mut p, &input);
        let calls: Vec<&Event> = events.iter().filter(|e| e.kind == EventKind::ToolCall).collect();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].call.as_ref().unwrap().arguments, json!({"a": 1}));
        // A partial opening at the end of a feed waits (the `HEAD` prefix).
        let mut p = Gemma4Parser::new(true, None, true);
        assert!(p.feed(&CHANNEL[..5]).is_empty(), "the split opening holds back");
        let mut rest = CHANNEL[5..].to_string();
        rest.push_str("thought");
        rest.push_str(CLOSE);
        rest.push('x');
        let events = p.feed(&rest);
        assert_eq!(texts(&events, EventKind::Content), vec!["x"]);
        assert_eq!(texts(&events, EventKind::Reasoning), Vec::<String>::new());
        // Another channel name is not a thought opening: it stays text.
        let mut p = Gemma4Parser::new(false, None, true);
        let input = format!("{CHANNEL}thinking");
        let events = feed_all(&mut p, &input);
        assert_eq!(
            texts(&events, EventKind::Content),
            vec![CHANNEL.to_string(), "thinking".to_string()]
        );
    }

    #[test]
    fn hold_back_is_the_longest_proper_prefix_suffix() {
        assert_eq!(hold_back("abc<chan", &["<|channel>"]), 0);
        assert_eq!(hold_back("abc<|chan", &["<|channel>"]), 6);
        assert_eq!(hold_back("abc", &["<|channel>"]), 0);
        assert_eq!(hold_back("", &["<|channel>"]), 0);
        assert_eq!(hold_back("abc<tool_call|", &["<tool_call|>"]), 11);
    }
}
