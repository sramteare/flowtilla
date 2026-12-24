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
//! | a fragment whose id no opened call answers, that brings a name | a `tool_start`: a `tool_use` block opened with its id and name |
//! | its `arguments`, when not empty | a `tool_args` piece: an `input_json_delta` |
//! | a later fragment of the same call, by its id or by carrying none | a `tool_args` piece |
//!
//! Within one `Delta` the order is the reasoning, then the content, then the
//! tool calls in index order - the order the engine decoded them in. A
//! `tool_use` always gets a block of its own, so a second call closes the first
//! (`serve/api/anthropic.py` 72: `if open_kind != want or want == "tool_use"`).
//! The call is not the index: the engine numbers a chunk that carries no index 0
//! (`crates/flowtilla-engine/src/openai_child/stream.rs` `as_u32`), so with an
//! upstream that sends none every call lands at index 0 and only the fragments' own
//! fields tell them apart. A fragment whose id matches a call already opened
//! continues that call, name and all - an upstream may repeat `function.name` on
//! every chunk of one call, and the name would then split it into a block per
//! chunk. A fragment no such call answers is a new one when it brings a name, and a
//! nameless one continues the last call opened at its index; an id no call carries
//! yet adopts the call still waiting for one at its index whose block is open - the
//! engine sends a call's name and its first piece before its id - and that call's
//! block keeps the id it was opened with, a frame already on the wire not being
//! something to rewrite. Basalt keys on the id too
//! (`serve/api/anthropic.py` 66-67 and 72).
//!
//! A call the engine gave no id gets a minted one on the wire ([`minted_id`]):
//! Python always writes the call's real id there (`serve/api/anthropic.py` 79) and
//! a client echoes it back as a `tool_result`'s `tool_use_id`, so an empty one
//! breaks a multi-call tool loop.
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
//! Neither engine word proves a call closed - the child engine maps an upstream's
//! own `finish_reason` straight to [`FinishReason::ToolCalls`]
//! (`crates/flowtilla-engine/src/openai_child/stream.rs` `finish_of`) - so the
//! gathered text is read per call, and [`stop_reason`] says how.
//!
//! The one frame that is not part of a reply: [`error_frame`], for a failure
//! after the stream's headers went out (`serve/handler.py` 418-429).
//!
//! Basalt's logprobs ride on the content deltas and `message_delta` when
//! [`EventWriter::with_logprobs`] is enabled: each delta takes its channel's
//! pending entries, and the entries left at the end ride `message_delta`.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt::Write;

use flowtilla_engine::generate::{Delta, FinishReason, LogprobEntry, LpChannel, Timings, Usage};
use flowtilla_engine::logprob_json::{entries_json, part_json};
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
    want_lp: bool,
    pending_content: Vec<LogprobEntry>,
    pending_reasoning: Vec<LogprobEntry>,
    pending_tool: BTreeMap<u32, Vec<LogprobEntry>>,
    calls: i64,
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
            want_lp: false,
            pending_content: Vec::new(),
            pending_reasoning: Vec::new(),
            pending_tool: BTreeMap::new(),
            calls: -1,
        }
    }

    /// Whether Basalt's logprobs ride on the stream (`serve/api/anthropic.py::anthropic_events`'s `want_lp`).
    #[must_use]
    pub fn with_logprobs(mut self, want: bool) -> Self {
        self.want_lp = want;
        self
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
        if self.want_lp {
            for item in &delta.lp {
                match item.channel {
                    LpChannel::Reasoning => self.pending_reasoning.push(item.entry.clone()),
                    LpChannel::Content => self.pending_content.push(item.entry.clone()),
                    LpChannel::Tool(index) => self.pending_tool.entry(index).or_default().push(item.entry.clone()),
                }
            }
        }
        if !delta.reasoning.is_empty() {
            self.open_block(&mut out, Kind::Thinking, "", "");
            let logprobs = if self.want_lp {
                Some(entries_json(&std::mem::take(&mut self.pending_reasoning)))
            } else {
                None
            };
            let delta = format!(
                "{{\"type\": \"thinking_delta\", \"thinking\": {}}}",
                py_string(&delta.reasoning),
            );
            out.push(Frame {
                event: "content_block_delta",
                data: delta_frame(self.index, &delta, logprobs),
            });
        }
        if !delta.content.is_empty() {
            self.open_block(&mut out, Kind::Text, "", "");
            let logprobs = if self.want_lp {
                Some(entries_json(&std::mem::take(&mut self.pending_content)))
            } else {
                None
            };
            let frame_delta = format!("{{\"type\": \"text_delta\", \"text\": {}}}", py_string(&delta.content));
            out.push(Frame {
                event: "content_block_delta",
                data: delta_frame(self.index, &frame_delta, logprobs),
            });
        }
        for tool in &delta.tool_calls {
            // A fragment whose id matches a call already opened continues that call,
            // whether or not it carries a name: an upstream may repeat
            // `function.name` on every chunk of one call - the child adapter passes
            // it through (`crates/flowtilla-engine/src/openai_child/stream.rs`
            // 391-407) - and the name would then split one call into a block per
            // chunk. What the name says is that a fragment with no call to continue
            // is a new one, the engine setting the id and the name on a call's first
            // fragment only (`crates/flowtilla-engine/src/generate.rs` 168-177): an
            // unknown id behind a name opens a call, and so does no id behind a name.
            // A nameless fragment with an unknown id instead adopts the call still
            // waiting for one at its index, and a nameless fragment with no id
            // continues the last call opened at its index - a chunk that carries no
            // index is numbered 0
            // (`crates/flowtilla-engine/src/openai_child/stream.rs` `as_u32`), so
            // with an upstream that sends none every call lands at index 0 and the id
            // is what tells the calls apart.
            let found = match &tool.id {
                Some(id) => match self.streamed.iter().position(|call| call.id.as_ref() == Some(id)) {
                    Some(at) => Some(at),
                    None if tool.name.is_none() => self.adopting(tool.index, id),
                    None => None,
                },
                None if tool.name.is_none() => self.streamed.iter().rposition(|call| call.index == tool.index),
                None => None,
            };
            let at = if let Some(at) = found {
                at
            } else {
                // The id the block is opened with: the engine's when it gave one, a
                // minted one when it did not. The engine's id, when it arrives later
                // and the call adopts it, is what later fragments match on; the
                // block keeps the id it was opened with, a frame already on the wire
                // not being something to rewrite.
                let opened = tool
                    .id
                    .clone()
                    .unwrap_or_else(|| minted_id(&self.id, self.streamed.len()));
                self.open_block(
                    &mut out,
                    Kind::ToolUse,
                    &opened,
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
            let logprobs = if self.want_lp {
                let entries = u32::try_from(self.calls)
                    .ok()
                    .and_then(|index| self.pending_tool.remove(&index))
                    .unwrap_or_default();
                Some(entries_json(&entries))
            } else {
                None
            };
            out.push(Frame {
                event: "content_block_delta",
                data: piece(self.index, &tool.arguments, logprobs),
            });
        }
        out
    }

    /// The call an id no call carries yet adopts: the last one opened at its index
    /// that is still waiting for an id and whose block is the one open. The engine
    /// sends a call's name and its first piece before its id, so the fragment that
    /// brings the id belongs to that call rather than opening a block of its own -
    /// and the block keeps the minted id it was written with, a frame already on the
    /// wire not being something to rewrite; the engine's id only matches later pieces. None when no call is waiting: the
    /// fragment then opens a call of its own, as basalt opens a block per id it has
    /// not streamed (`serve/api/anthropic.py` 63-65 and 72).
    fn adopting(&mut self, index: u32, id: &str) -> Option<usize> {
        let at = self
            .streamed
            .iter()
            .rposition(|call| call.id.is_none() && call.index == index && call.block == self.index)?;
        self.streamed[at].id = Some(id.to_owned());
        Some(at)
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
        let logprobs = if self.want_lp {
            Some(part_json(
                &self.pending_content,
                &self.pending_reasoning,
                &self.pending_tool,
            ))
        } else {
            None
        };
        out.push(Frame {
            event: "message_delta",
            data: message_delta(end, logprobs),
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
        if kind == Kind::ToolUse {
            self.calls += 1;
        }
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
/// carries no per-call mark until IR-5, so the two engine words stand in for the
/// second half, and [`End::calls`] - the joined argument text of every call the
/// reply opened - answers the first.
///
/// [`FinishReason::ToolCalls`] is no proof that every call closed, whatever its name
/// and whatever `crates/flowtilla-engine/src/generate.rs` 393-400 says of it: the
/// OpenAI-compatible child engine maps an upstream's own `finish_reason` word
/// straight to it (`crates/flowtilla-engine/src/openai_child/stream.rs` `finish_of`),
/// so a cut call arrives under it too. The one thing it may say alone is that a call
/// which gathered no text at all gathered a zero-argument one that closed - an empty
/// or whitespace-only text is whole under it and not under [`FinishReason::Stop`],
/// where it is a call announced and never fed, the golden's `tool-open`, whose
/// `tool_call` never came so basalt's `streamed <= finished` fails and the stream
/// ends `end_turn` (basalt @ 0db0a4faa `serve/api/anthropic.py` 96-98). LD4's
/// Responses side reads the same two words together (`parse || ToolCalls`), so both
/// routes agree.
///
/// [`whole_call`] reads the rest per call: a text that parses as a JSON OBJECT is
/// whole under either word - that is the shape a `tool_use`'s `input` has - and
/// anything else is not, a cut prefix or a text that parses as some other JSON value
/// being a call whose `tool_call` never came. An end on any word but the two is
/// never `tool_use`.
#[must_use]
pub fn stop_reason(end: &End<'_>) -> &'static str {
    if end.stop_sequence.is_some() {
        return "stop_sequence";
    }
    let whole = !end.calls.is_empty()
        && matches!(end.reason, FinishReason::Stop | FinishReason::ToolCalls)
        && end.calls.iter().all(|arguments| whole_call(arguments, end.reason));
    if whole {
        return "tool_use";
    }
    match end.reason {
        FinishReason::Length => "max_tokens",
        FinishReason::Stop | FinishReason::Cancel | FinishReason::Error | FinishReason::ToolCalls => "end_turn",
    }
}

/// One call's gathered text, read as the report of whether the call closed.
///
/// A text that parses as a JSON OBJECT is a call that closed: that is the shape a
/// `tool_use`'s `input` has, and [`stop_reason`] accepts it under either engine word.
/// An empty or whitespace-only text is a call that closed on no arguments at all,
/// which only [`FinishReason::ToolCalls`] may say - under [`FinishReason::Stop`] it
/// is a call announced and never fed, the golden's `tool-open`, whose `tool_call`
/// never came (basalt @ 0db0a4faa `serve/api/anthropic.py` 96-98). Anything else is a
/// call the output ended inside, or one whose arguments are no object: the `tool_call`
/// that would have put its id in basalt's `finished` never came either way, and a
/// text that parses as some other JSON value is no `input` a client can use.
fn whole_call(arguments: &str, reason: FinishReason) -> bool {
    if arguments.trim().is_empty() {
        return matches!(reason, FinishReason::ToolCalls);
    }
    serde_json::from_str::<Value>(arguments).is_ok_and(|value| value.is_object())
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

/// The id a `tool_use` block gets when the engine gave the call none: `"toolu_"`,
/// then the message id's own suffix and the call's ordinal in the reply. Python
/// writes the call's real id here - its `ToolCall` always carries one, the parser's
/// (`serve/api/anthropic.py` 79) - and a client echoes that id back as a
/// `tool_result`'s `tool_use_id`, so an empty one breaks a multi-call tool loop.
/// The message id is a fresh uuid per reply (`serve/api/anthropic.py` 15), so its
/// suffix tells one reply's calls from another's and the ordinal tells them apart
/// within it, and the same reply mints the same ids on every run, which is what a
/// test can pin. There is no uuid crate here to draw a second one from, so the
/// reply's own suffix stands in for it.
fn minted_id(message_id: &str, ordinal: usize) -> String {
    let suffix = message_id.split_once('_').map_or(message_id, |(_, rest)| rest);
    format!("toolu_{suffix}_{ordinal}")
}

/// The `content_block_start` of one kind: the block empty, as basalt opens it
/// (`serve/api/anthropic.py` 77-80). A `tool_use`'s `input` stays empty here -
/// the call's arguments ride as pieces - and `id` is the id the block is opened
/// with, the engine's or [`minted_id`]'s.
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
fn piece(index: i64, text: &str, logprobs: Option<String>) -> String {
    let delta = format!(
        "{{\"type\": \"input_json_delta\", \"partial_json\": {}}}",
        py_string(text),
    );
    delta_frame(index, &delta, logprobs)
}

/// One content delta, with its logprobs after `delta` when they were requested.
fn delta_frame(index: i64, delta: &str, logprobs: Option<String>) -> String {
    let mut data = format!("{{\"type\": \"content_block_delta\", \"index\": {index}, \"delta\": {delta}");
    if let Some(entries) = logprobs {
        let _ = write!(data, ", \"logprobs\": {entries}");
    }
    data.push('}');
    data
}

/// The `message_delta`: the stop word, the stop string and the counts, with the
/// engine's timings when it reported any (`serve/api/anthropic.py` 99-105).
fn message_delta(end: &End<'_>, logprobs: Option<String>) -> String {
    // The cached part leaves `input_tokens` for `cache_read_input_tokens`, and
    // the cache serves at most the prompt (`serve/api/anthropic.py` 99-100).
    let reused = end.usage.cached_tokens.min(end.usage.prompt_tokens);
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
    if let Some(part) = logprobs {
        let _ = write!(data, ", \"logprobs\": {part}");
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
