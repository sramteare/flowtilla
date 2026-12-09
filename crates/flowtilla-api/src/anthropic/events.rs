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
//! | a `ToolCallDelta` whose index is new | a `tool_start`: a `tool_use` block opened with its id and name |
//! | its `arguments`, when not empty | a `tool_args` piece: an `input_json_delta` |
//! | a later `ToolCallDelta` of the same index | a `tool_args` piece |
//!
//! Within one `Delta` the order is the reasoning, then the content, then the
//! tool calls in index order - the order the engine decoded them in. A
//! `tool_use` always gets a block of its own, so a second call closes the first
//! (`serve/api/anthropic.py` 72: `if open_kind != want or want == "tool_use"`).
//!
//! Basalt's `used_tool` flag has no counterpart here: it feeds only the stop
//! word, and [`stop_reason`] reads that from the engine's [`FinishReason`]
//! instead, which reports [`FinishReason::ToolCalls`] only when every call
//! closed (basalt's `streamed <= finished`, `serve/api/anthropic.py` 97).
//!
//! Basalt's logprobs - its `want_lp` paths, the entries each delta carries and
//! what is left for `message_delta` - have no place here: the Messages API has
//! none, and a request that asks for them is a followup.
//!
//! logprobs: followup (lane D)

use flowtilla_engine::generate::{Delta, FinishReason, Timings, Usage};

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

/// The frames that hold no decoded text: the two blocks that hold none, empty
/// as the stream opens them, and the last frame of a reply.
const THINKING_BLOCK: &str = "{\"type\": \"thinking\", \"thinking\": \"\", \"signature\": \"\"}";
const TEXT_BLOCK: &str = "{\"type\": \"text\", \"text\": \"\"}";
const MESSAGE_STOP: &str = "{\"type\": \"message_stop\"}";

/// The writer of one reply's frames: the message's id and model, the prompt's
/// token count when the server knew it before the reply, the index of the block
/// open, its kind, and the tool-call indices already opened.
pub struct EventWriter {
    id: String,
    model: String,
    input_tokens: Option<u32>,
    /// The index of the block open, -1 while none is (`serve/api/anthropic.py`
    /// 26: `index, open_kind, used_tool = -1, None, False`).
    index: i64,
    open: Option<Kind>,
    /// The tool-call indices whose block was opened: a `ToolCallDelta` of an
    /// index already here is a piece of that call, not a new call. Basalt keeps
    /// the same set by call id (`streamed`, `serve/api/anthropic.py` 44); the
    /// engine's index is the call here.
    streamed: Vec<u32>,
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
            if !self.streamed.contains(&tool.index) {
                self.streamed.push(tool.index);
                self.open_block(
                    &mut out,
                    Kind::ToolUse,
                    tool.id.as_deref().unwrap_or_default(),
                    tool.name.as_deref().unwrap_or_default(),
                );
            }
            if !tool.arguments.is_empty() {
                out.push(Frame {
                    event: "content_block_delta",
                    data: piece(self.index, &tool.arguments),
                });
            }
        }
        out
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
/// `tool_use` rests on the engine's contract for [`FinishReason::ToolCalls`]:
/// the engine session reports it only after its dialect's parser closed the
/// last call (`crates/flowtilla-engine/src/generate.rs` 393-400). That stands
/// for basalt's `used_tool and streamed <= finished and x["finish"] == "stop"`
/// (basalt @ 0db0a4faa `serve/api/anthropic.py` 96-98): the engine says the
/// calls are all closed, so the word here need not watch them again.
#[must_use]
pub fn stop_reason(end: &End<'_>) -> &'static str {
    if end.stop_sequence.is_some() {
        return "stop_sequence";
    }
    match end.reason {
        FinishReason::ToolCalls => "tool_use",
        FinishReason::Length => "max_tokens",
        FinishReason::Stop | FinishReason::Cancel | FinishReason::Error => "end_turn",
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
