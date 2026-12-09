//! The Anthropic Messages stream events (lane D, LD2): one step of the engine's
//! reply as the frames a client reads, and the end of the reply as the last
//! three of them.
//!
//! Python: basalt @ 0db0a4faa `serve/api/anthropic.py` 13-109
//! (`anthropic_events`), whose events are `serve/frontend.py` 849-852's
//! `Event`s over 842-845's `ToolCall`. Every frame's data here is that
//! function's `json.dumps(event, ensure_ascii=False)` text - key order for key
//! order - written with the workspace's one JSON string writer, [`py_string`],
//! as `openai::response`'s bodies are.
//!
//! One [`Delta`] of the engine's reply onto the events:
//!
//! | the `Delta`'s | the events |
//! | --- | --- |
//! | `reasoning` text | a `thinking` block, opened when the kind switches, and a `thinking_delta` |
//! | `content` text | a `text` block, opened when the kind switches, and a `text_delta` |
//! | an empty text | nothing at all (`serve/api/anthropic.py` 67-68) |
//! | a `ToolCallDelta` naming a call other than the one open at its index | a `tool_start`: a `tool_use` block opened with its id and name |
//! | its `arguments`, when not empty | a `tool_args` piece: an `input_json_delta` |
//! | a later fragment of the same call, by its id or by carrying none | a `tool_args` piece |
//!
//! Within one `Delta` the order is the reasoning, then the content, then the
//! tool calls in index order - the order the engine decoded them in. A
//! `tool_use` always gets a block of its own, so a second call closes the first
//! (`serve/api/anthropic.py` 72: `if open_kind != want or want == "tool_use"`).
//! The call is the id, not the index: the engine defaults a chunk's missing
//! index to 0 and may repeat the id on every chunk, so two calls can arrive at one
//! index and only their ids tell them apart - which is what basalt keys on too
//! (`serve/api/anthropic.py` 66-67 and 72). A fragment with an id continues the
//! call of that id wherever its index says; one with no id continues the last call
//! opened at its index.
//!
//! A piece feeds the block of the call it continues, and only while that block is
//! the one open: a fragment continuing a call whose block has since been closed
//! has its piece dropped, so one call's arguments never land in another's block.
//! Basalt cannot produce that - its `tool_args` always feed the block open
//! (`serve/api/anthropic.py` 60-62) - but the engine's chunks can.
//!
//! Basalt's `used_tool` flag has no counterpart here: it feeds only the stop
//! word, and [`stop_reason`] reads that from the engine's [`FinishReason`] and
//! from [`End::calls`] - the calls the reply opened and the arguments each
//! gathered - which stands for basalt's `streamed <= finished`
//! (`serve/api/anthropic.py` 97) until IR-5 gives the engine a per-call mark.
//!
//! The one frame that is not part of a reply: [`error_frame`], for a failure
//! after the stream's headers went out (`serve/handler.py` 418-429).
//!
//! Basalt's logprobs - its `want_lp` paths, the entries each delta carries and
//! what is left for `message_delta` - have no place here: the Messages API has
//! none, and a request that asks for them is a followup.
//!
//! logprobs: followup (lane D)

use std::borrow::Cow;
use std::fmt::Write;

use flowtilla_engine::generate::{Delta, FinishReason, Timings, Usage};
use serde_json::{Map, Value};

use crate::errors::py_string;

/// One SSE event: its name and its JSON data text, written as Python's
/// `json.dumps(e, ensure_ascii=False)` writes it (`", "` and `": "`
/// separators, the Python's key order).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    /// The event's name: one of the six the Messages API streams.
    pub event: &'static str,
    /// The event as its `data:` text, without the `data: ` prefix and the blank
    /// line the SSE framing adds around it.
    pub data: String,
}

/// The end of a reply as the writer needs it. `stop_sequence` is None until
/// engine-interface request IR-1 lands.
pub struct End<'a> {
    /// How the engine ended the reply.
    pub reason: FinishReason,
    /// What the generation cost: the prompt's tokens, the reply's, and the part
    /// of the prompt the conversation cache served.
    pub usage: Usage,
    /// How long it took, or None where the engine reported none.
    pub timings: Option<Timings>,
    /// The stop string the engine hit, or None.
    pub stop_sequence: Option<&'a str>,
    /// The argument text of every tool call the reply opened, its pieces joined -
    /// [`EventWriter::calls`]'s. `tool_use` reads them to tell a call that closed
    /// from one the output ended inside; IR-5 gives the engine a per-call mark and
    /// this goes then.
    pub calls: &'a [&'a str],
}

/// The kind of the block open: the three the Messages API streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// A `thinking` block.
    Thinking,
    /// A `text` block.
    Text,
    /// A `tool_use` block.
    ToolUse,
}

/// One tool call the writer has opened: the index its fragments carry, the id of
/// the call when the engine gave one, the content block it opened, and the
/// argument text its blocks gathered.
struct OpenCall {
    index: u32,
    id: Option<String>,
    block: i64,
    arguments: String,
}

/// The frames that hold no decoded text: the two blocks that hold none, empty
/// as the stream opens them, and the last frame of a reply.
const THINKING_BLOCK: &str = "{\"type\": \"thinking\", \"thinking\": \"\", \"signature\": \"\"}";
const TEXT_BLOCK: &str = "{\"type\": \"text\", \"text\": \"\"}";
const MESSAGE_STOP: &str = "{\"type\": \"message_stop\"}";

/// The writer of one reply's frames: the message's id and model, the prompt's
/// token count when the server knew it before the reply, the index of the block
/// open, its kind, and the tool calls already opened.
pub struct EventWriter {
    id: String,
    model: String,
    input_tokens: Option<u32>,
    /// The index of the block open, -1 while none is (`serve/api/anthropic.py`
    /// 26: `index, open_kind, used_tool = -1, None, False`).
    index: i64,
    open: Option<Kind>,
    /// The calls whose block was opened, in the order they were. Basalt keeps
    /// the same set by call id (`streamed`, `serve/api/anthropic.py` 44), and so
    /// does this: the engine numbers a call's fragments with an index it defaults
    /// to 0 when a chunk carries none
    /// (`crates/flowtilla-engine/src/openai_child/stream.rs` `as_u32`), so two
    /// calls can share one index and only their ids tell them apart.
    streamed: Vec<OpenCall>,
}

impl EventWriter {
    /// `input_tokens`: the prompt's count when the server knows it before the
    /// reply (None: written as 0 at the start; the real figure rides
    /// `message_delta`, as it does in Python - `serve/api/anthropic.py` 22-25
    /// opens the stream only once the count is known, and 99-103 writes the
    /// counts of the `done` there).
    #[must_use]
    pub fn new(id: String, model: String, input_tokens: Option<u32>) -> Self {
        Self {
            id,
            model,
            input_tokens,
            index: -1,
            open: None,
            streamed: Vec::new(),
        }
    }

    /// The opening: `message_start`, carrying the message the reply collects
    /// into (`serve/api/anthropic.py` 17-20).
    #[must_use]
    pub fn opening(&mut self) -> Vec<Frame> {
        vec![Frame {
            event: "message_start",
            data: format!(
                "{{\"type\": \"message_start\", \"message\": {{\"id\": {}, \"type\": \"message\", \
                 \"role\": \"assistant\", \"model\": {}, \"content\": [], \"stop_reason\": null, \
                 \"stop_sequence\": null, \"usage\": {{\"input_tokens\": {}, \"output_tokens\": 0}}}}}}",
                py_string(&self.id),
                py_string(&self.model),
                self.input_tokens.unwrap_or(0),
            ),
        }]
    }

    /// One step of the reply as its frames: the reasoning, then the content,
    /// then the tool calls in index order (the table above).
    #[must_use]
    pub fn delta(&mut self, delta: &Delta) -> Vec<Frame> {
        let mut out = Vec::new();
        if !delta.reasoning.is_empty() {
            self.open_block(&mut out, Kind::Thinking, "", "");
            // logprobs: followup (lane D)
            out.push(Frame {
                event: "content_block_delta",
                data: format!(
                    "{{\"type\": \"content_block_delta\", \"index\": {}, \"delta\": \
                     {{\"type\": \"thinking_delta\", \"thinking\": {}}}}}",
                    self.index,
                    py_string(&delta.reasoning),
                ),
            });
        }
        if !delta.content.is_empty() {
            self.open_block(&mut out, Kind::Text, "", "");
            // logprobs: followup (lane D)
            out.push(Frame {
                event: "content_block_delta",
                data: format!(
                    "{{\"type\": \"content_block_delta\", \"index\": {}, \"delta\": \
                     {{\"type\": \"text_delta\", \"text\": {}}}}}",
                    self.index,
                    py_string(&delta.content),
                ),
            });
        }
        for tool in &delta.tool_calls {
            // A fragment with an id continues the call of that id, wherever its
            // index says; one with no id continues the last call opened at its
            // index. Neither found, the fragment opens a call of its own.
            let found = match &tool.id {
                Some(id) => self.streamed.iter().position(|call| call.id.as_ref() == Some(id)),
                None => self.streamed.iter().rposition(|call| call.index == tool.index),
            };
            let at = if let Some(at) = found {
                at
            } else {
                self.open_block(
                    &mut out,
                    Kind::ToolUse,
                    tool.id.as_deref().unwrap_or_default(),
                    tool.name.as_deref().unwrap_or_default(),
                );
                self.streamed.push(OpenCall {
                    index: tool.index,
                    id: tool.id.clone(),
                    block: self.index,
                    arguments: String::new(),
                });
                self.streamed.len() - 1
            };
            if tool.arguments.is_empty() {
                continue;
            }
            // A piece feeds the block its own call opened, and only while that
            // block is still the one open: a fragment continuing a call whose
            // block has since been closed would put one call's arguments into
            // another's, so the piece is dropped. Basalt cannot produce that -
            // its `tool_args` always feed the block open - but the engine's
            // chunks can.
            if self.streamed[at].block != self.index {
                continue;
            }
            self.streamed[at].arguments.push_str(&tool.arguments);
            out.push(Frame {
                event: "content_block_delta",
                data: piece(self.index, &tool.arguments),
            });
        }
        out
    }

    /// The argument text of every call the reply opened, its pieces joined, in the
    /// order they were opened - what [`End::calls`] reads, and what [`stop_reason`]
    /// tells a call that closed from one the output ended inside. Owned, so a
    /// caller can hand it to an `End` while the writer stays mutable for
    /// [`EventWriter::finish`].
    #[must_use]
    pub fn calls(&self) -> Vec<String> {
        self.streamed.iter().map(|call| call.arguments.clone()).collect()
    }

    /// The end of the reply: the block open closed, then `message_delta` with
    /// the stop word and the counts, then `message_stop`
    /// (`serve/api/anthropic.py` 93-109).
    #[must_use]
    pub fn finish(&mut self, end: &End<'_>) -> Vec<Frame> {
        let mut out = Vec::new();
        if self.open.is_some() {
            out.push(self.close());
        }
        out.push(Frame {
            event: "message_delta",
            data: message_delta(end),
        });
        out.push(Frame {
            event: "message_stop",
            data: MESSAGE_STOP.to_owned(),
        });
        out
    }

    /// The block of one kind, opened when the reply needs one: whatever is open
    /// is closed and the index steps, and a `tool_use` always gets a block of
    /// its own (`serve/api/anthropic.py` 72-82). `id` and `name` are the call's
    /// for a `tool_use` and read for nothing else.
    fn open_block(&mut self, out: &mut Vec<Frame>, kind: Kind, id: &str, name: &str) {
        if self.open == Some(kind) && kind != Kind::ToolUse {
            return;
        }
        if self.open.is_some() {
            out.push(self.close());
        }
        self.index += 1;
        self.open = Some(kind);
        out.push(Frame {
            event: "content_block_start",
            data: block_start(self.index, kind, id, name),
        });
    }

    /// The block open closed, whatever its kind.
    fn close(&mut self) -> Frame {
        self.open = None;
        Frame {
            event: "content_block_stop",
            data: format!("{{\"type\": \"content_block_stop\", \"index\": {}}}", self.index),
        }
    }
}

/// "the server" never answers `stop_reason` other than these four words.
///
/// Python: `serve/api/anthropic.py` 96-98 - a stop string first, then
/// `tool_use` for a reply that ended on whole calls, then the `done`'s finish
/// word mapped, and `end_turn` for anything else (a cancel, an error, a
/// disconnect).
///
/// `tool_use` is basalt's `used_tool and streamed <= finished and
/// x["finish"] == "stop"` (basalt @ 0db0a4faa `serve/api/anthropic.py` 96-98):
/// a call was opened, and every one of them closed. The engine's [`Delta`]
/// carries no per-call mark until IR-5, so [`End::calls`] stands in for it - the
/// joined argument text of every call the reply opened, tested the way `collect`
/// keeps a block: text that is not one JSON value is a call the output ended
/// inside. [`FinishReason::ToolCalls`] - which the engine session reports only
/// after its dialect's parser closed the last call
/// (`crates/flowtilla-engine/src/generate.rs` 393-400) - and [`FinishReason::Stop`]
/// both answer it; an end on any other word does not.
#[must_use]
pub fn stop_reason(end: &End<'_>) -> &'static str {
    if end.stop_sequence.is_some() {
        return "stop_sequence";
    }
    let whole = !end.calls.is_empty()
        && end
            .calls
            .iter()
            .all(|arguments| serde_json::from_str::<Value>(arguments).is_ok());
    if whole && matches!(end.reason, FinishReason::Stop | FinishReason::ToolCalls) {
        return "tool_use";
    }
    match end.reason {
        FinishReason::Length => "max_tokens",
        FinishReason::Stop | FinishReason::Cancel | FinishReason::Error | FinishReason::ToolCalls => "end_turn",
    }
}

/// The frame for a failure after the stream's headers went out
/// (`serve/handler.py` 418-429 `_stream_error`, called at 438), in the shape of
/// its `/v1/messages` arm: `event: error` with `body`'s error, or
/// `{"message": ...}` with the body's own text when that error is not an object.
/// `body` is what the server would have answered with - the `{"error": ...}` of
/// `errors::err_body` and `errors::msg_body`. The route frames it as it frames
/// every frame - `event: <name>`, `data: <text>`, a blank line - and the data is
/// `json.dumps(..., ensure_ascii=False)`'s text, the non-ASCII standing as it is.
#[must_use]
pub fn error_frame(body: &Value) -> Frame {
    let error = match body.get("error") {
        Some(error) if error.is_object() => Cow::Borrowed(error),
        // `{"message": str(obj)}` (`serve/handler.py` 421): the body as Python's
        // `str()` writes it.
        _ => {
            let mut message = Map::new();
            message.insert("message".to_owned(), Value::String(py_str(body)));
            Cow::Owned(Value::Object(message))
        }
    };
    Frame {
        event: "error",
        data: format!("{{\"type\": \"error\", \"error\": {}}}", py_value(&error)),
    }
}

/// The `content_block_start` of one kind: the block empty, as basalt opens it
/// (`serve/api/anthropic.py` 77-80). A `tool_use`'s `input` stays empty here -
/// the call's arguments ride as pieces.
fn block_start(index: i64, kind: Kind, id: &str, name: &str) -> String {
    let block = match kind {
        Kind::Thinking => THINKING_BLOCK.to_owned(),
        Kind::Text => TEXT_BLOCK.to_owned(),
        Kind::ToolUse => format!(
            "{{\"type\": \"tool_use\", \"id\": {}, \"name\": {}, \"input\": {{}}}}",
            py_string(id),
            py_string(name),
        ),
    };
    format!("{{\"type\": \"content_block_start\", \"index\": {index}, \"content_block\": {block}}}")
}

/// One `input_json_delta` piece: the call's argument text decoded so far.
fn piece(index: i64, text: &str) -> String {
    format!(
        "{{\"type\": \"content_block_delta\", \"index\": {index}, \"delta\": \
         {{\"type\": \"input_json_delta\", \"partial_json\": {}}}}}",
        py_string(text),
    )
}

/// The `message_delta`: the stop word, the stop string and the counts, with the
/// engine's timings when it reported any (`serve/api/anthropic.py` 99-105).
fn message_delta(end: &End<'_>) -> String {
    // The cached part leaves `input_tokens` for `cache_read_input_tokens`, and
    // the cache serves at most the prompt (`serve/api/anthropic.py` 99-100).
    let reused = end.usage.cached_tokens.min(end.usage.prompt_tokens);
    // logprobs: followup (lane D)
    let mut data = format!(
        "{{\"type\": \"message_delta\", \"delta\": {{\"stop_reason\": {}, \"stop_sequence\": {}}}, \
         \"usage\": {{\"input_tokens\": {}, \"cache_read_input_tokens\": {}, \"output_tokens\": {}}}",
        py_string(stop_reason(end)),
        end.stop_sequence.map_or("null".to_owned(), py_string),
        end.usage.prompt_tokens - reused,
        reused,
        end.usage.completion_tokens,
    );
    // The event left open: `timings` rides before its closing brace, as Python
    // adds it last (`serve/api/anthropic.py` 104-105).
    if let Some(timings) = end.timings {
        // The engine's two figures, in the shape the `OpenAI` collected body
        // writes its `timings` in
        // (`crates/flowtilla-api/src/openai/response.rs` 120-126). That writer
        // sits inside `completion_body`, which answers a whole
        // `chat.completion`, so what is repeated here is its shape, written the
        // way that writer writes it.
        let fragment = format!(
            ", \"timings\": {{\"prompt_ms\": {}, \"generate_ms\": {}}}",
            timings.prompt_ms, timings.generate_ms
        );
        data.push_str(&fragment);
    }
    data.push('}');
    data
}

/// One parsed value as Python's `json.dumps(..., ensure_ascii=False)` writes it:
/// the keys of an object in the order the text had them (`preserve_order` is on
/// in this workspace), one space after every `:` and `,`. [`error_frame`] writes
/// its error with it, and `collect` the input of a call.
pub(crate) fn py_value(value: &Value) -> String {
    match value {
        Value::Object(fields) => {
            let parts: Vec<String> = fields
                .iter()
                .map(|(key, item)| format!("{}: {}", py_string(key), py_value(item)))
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
        Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(py_value).collect();
            format!("[{}]", parts.join(", "))
        }
        Value::String(text) => py_string(text),
        scalars @ (Value::Null | Value::Bool(_) | Value::Number(_)) => scalars.to_string(),
    }
}

/// A value as Python's `str()` writes it: an object's keys in their order with
/// single-quoted strings, `None`, `True`, `False`, and a number as it stands.
/// `_stream_error` writes `str(obj)` into the message when the error it was given
/// is not an object (`serve/handler.py` 421), and `obj` is the body - an object.
fn py_str(value: &Value) -> String {
    match value {
        Value::Null => "None".to_owned(),
        Value::Bool(true) => "True".to_owned(),
        Value::Bool(false) => "False".to_owned(),
        Value::Number(n) => n.to_string(),
        Value::String(text) => py_quote(text),
        Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(py_str).collect();
            format!("[{}]", parts.join(", "))
        }
        Value::Object(fields) => {
            let parts: Vec<String> = fields
                .iter()
                .map(|(key, item)| format!("{}: {}", py_quote(key), py_str(item)))
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
    }
}

/// One string as Python's `str()` quotes it: single quotes, or double when the
/// text holds a single quote and no double, and the escapes Python uses.
fn py_quote(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(text.len() + 2);
    out.push(quote);
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\x{:02x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}
