//! The Responses output Assembler: one request's reply - the engine's
//! [`Delta`](flowtilla_engine::generate::Delta)s and then its end - becomes the
//! response's output items and its typed SSE events with sequence numbers, and
//! the non-streamed answer is the last `response` snapshot.
//!
//! Python: basalt @ 0db0a4faa serve/api/responses.py 410-470 (`__init__`,
//! `event`, `snapshot`, `start`, `in_progress`, `_open`), 471-523 (`index`,
//! `close`, `logprob`), 524-598 (`feed`, `_call_item`), 599-650 (`finish`,
//! `failed`, `collect`). Pure translation: no router, no HTTP, no async.
//!
//! Basalt's logprobs paths are ported too: `want_lp` gates the reasoning and
//! call item/event fields, while content entries ride output-text deltas, done
//! events and parts unconditionally. The `lps*` pending lists and finish
//! leftovers preserve Python's placement of entries that arrive between events.
//! With logprobs, a streamed call's closing-markup entries are already on its
//! `output_item.done` item in Rust, where Python adds them to the item only at
//! finish; the final body is the same.
//!
//! # When a call is whole (deviation, IR-5)
//!
//! Python's `feed` closes a call at its `tool_call` event
//! (`serve/api/responses.py:569-584`), so at `finish` the reply's calls are
//! already closed and only one cut off inside is still open
//! (`serve/api/responses.py:602-604`). The engine's `Delta` carries no per-call
//! "closed" mark - lane D files that as IR-5 - so this port asks the arguments
//! instead, the proxy the Anthropic side (LD2) uses:
//!
//!   * a **function** call is whole when its joined argument text parses as a
//!     JSON object - the arguments are always one, so a cut object cannot parse,
//!     and neither can a cut prefix that happens to parse as some other JSON
//!     value (`1`, `"x"`, `[1]`, `true` all parse and none is an object)
//!     (`whole_call_then_length`, `whole_call_then_cancel`,
//!     `whole_call_then_failed`) - or when its text is empty or whitespace-only
//!     **and** the end is `FinishReason::ToolCalls`, the zero-argument call that
//!     closed. Anything else stays cut under `ToolCalls` too, because that word
//!     does not prove the engine closed the call: `generate.rs`'s doc for the
//!     variant says the session reports it after its dialect's parser closed the
//!     last call, but the OpenAI-compatible child engine maps an upstream
//!     `finish_reason` straight through
//!     (`crates/flowtilla-engine/src/openai_child/stream.rs:267`), so a cut call
//!     can still end under it. An empty text is a call `tool_start` announced
//!     that gathered nothing and never got its `tool_call` event, which Python
//!     closes incomplete (`serve/api/responses.py:602-604`); `ToolCalls` is the
//!     only word that closes it completed. A whole object is not proof either -
//!     the model can finish the JSON and hit the cap before the call's closing
//!     tag - so `two_calls_then_length` is the run where the arguments are whole
//!     and Python still closed the item incomplete, and
//!     `two_calls_cut_mid_object_then_length` the one both read as cut;
//!   * a **custom** call carries free-text input, so the proxy says nothing
//!     about it and the strict rule stands: whole when a later call, text or
//!     reasoning item opens after it, or when the end is
//!     `FinishReason::ToolCalls`, and cut otherwise.
//!
//! Arguments that parse as a JSON object are not proof the engine closed the
//! call either: the model can finish the object and stop before the call's
//! closing tag, so the engine
//! never sends its `tool_call` event. Python closes such a call `incomplete`
//! (`serve/api/responses.py:602-604`; `failed` only marks the item and sends
//! `response.failed`, `:634-642`), while the proxy reads the arguments and
//! closes it `completed` - and on a death closes it before `response.failed`,
//! where Python sends no closing event at all. The goldens
//! `two_calls_then_length`, `parsing_call_without_tool_call_then_stop` and
//! `parsing_call_without_tool_call_then_failed` are those runs.
//!
//! What the proxy cannot move is **when** Rust learns of it. Python closes a
//! whole call at its `tool_call` event, so a keep-alive in between already
//! shows the item completed; here the call is still open until something else
//! opens, so `in_progress` shows it `in_progress`. That stays a deviation, and
//! so do the custom calls: the goldens `whole_call_idle_then_text`,
//! `whole_custom_call_then_length`, `whole_custom_call_then_failed` and
//! `whole_custom_call_then_cancel` carry `"rust_differs"` with the reason, and
//! `the_marked_cases_are_exactly_the_ir5_deviations` pins that list.

use std::collections::{hash_map::RandomState, BTreeMap};
use std::hash::BuildHasher;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use flowtilla_engine::generate::{Delta, FinishReason, LogprobEntry, LpChannel, ToolCallDelta, Usage};
use flowtilla_engine::logprob_json::py_float;
use serde_json::{Map, Number, Value};

use crate::errors::py_string;

/// The prefix of our own reasoning replay strings; others' are ignored.
///
/// Python: `serve/api/responses.py:31`.
const ENCRYPTED_PREFIX: &str = "basalt.r1:";

/// The id source [`random_ids`] turns into a counter: every id the process has
/// handed out, so two sources in one run never meet.
static IDS: AtomicU64 = AtomicU64::new(0);

/// An id source for a running server: `prefix_` plus 32 lowercase hex
/// characters, the shape Python's `new_id` gives from `uuid4().hex`
/// (`serve/api/responses.py:51-52`).
///
/// `std` only, and not a CSPRNG: the hash map's randomly keyed `RandomState`
/// over the wall clock at the call and the process counter above, hashed twice
/// to 128 bits. An output item's id has to be unique and not guessable from
/// outside the response; it is never a capability.
pub fn random_ids() -> impl FnMut(&str) -> String {
    let seed = RandomState::new();
    let born = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|since| since.as_nanos())
        .unwrap_or_default();
    move |prefix: &str| {
        let turn = IDS.fetch_add(1, Ordering::Relaxed);
        let low = seed.hash_one((born, turn, 0u8));
        let high = seed.hash_one((born, turn, 1u8));
        let bits = u128::from(low) | (u128::from(high) << 64);
        format!("{prefix}_{bits:032x}")
    }
}

/// One event: its `type` (also the SSE event name) and its JSON text as
/// Python's `json.dumps(e, ensure_ascii=False)` writes it - the bytes of the
/// `data:` line the route sends under `event: <type>`.
pub struct Event {
    /// The event's type, the SSE event name.
    pub kind: &'static str,
    /// The whole event as `json.dumps(e, ensure_ascii=False)`.
    pub data: String,
}

/// What a call item is: a function the model calls with JSON arguments, or a
/// custom tool whose input is sent whole.
///
/// Python: the `kind` of the `names` table `serve/api/responses.py:313` builds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallKind {
    /// A function tool: its arguments stream as JSON text pieces.
    Function,
    /// A custom tool: its input goes out whole when the call closes.
    Custom,
}

/// The client tool a flat tool name names.
///
/// Defined here and not imported: the layer table (`tools/api-layers.toml`)
/// gives `responses::assembler` no edge to `responses::request` (LD3), which
/// runs in parallel. The route (LD6) converts LD3's tool names into this.
///
/// Python: the `(namespace, name, kind)` triple of `names`
/// (`serve/api/responses.py:313`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallName {
    /// The namespace the tool sits under, when the request put it in one.
    pub namespace: Option<String>,
    /// The tool's own name, without the namespace.
    pub name: String,
    /// What kind of tool it is.
    pub kind: CallKind,
}

/// The per-response facts an Assembler starts from: everything but the id
/// source. Bundled so [`Assembler::new`] stays a short signature.
///
/// Python: the arguments of `serve/api/responses.py:413` `Assembler.__init__`.
#[derive(Debug, Clone)]
pub struct Start<'a> {
    /// The request body, whose echoed fields the response carries as it was sent.
    pub req: &'a Map<String, Value>,
    /// The model the engine ran.
    pub model: &'a str,
    /// The prompt's tokens, the count the engine's end falls back to.
    pub prompt_tokens: u32,
    /// Flat tool name -> the client tool it names.
    pub names: Vec<(String, CallName)>,
    /// The request asked for `reasoning.encrypted_content`.
    pub encrypted: bool,
    /// The response id (`"resp_"` plus 32 hex characters).
    pub id: String,
    /// The response's creation, in unix seconds.
    pub created_at: u64,
    /// Whether the request asked for logprobs (`serve/api/responses.py::Assembler.__init__`'s `want_lp`).
    pub want_lp: bool,
}

/// The open output item's own state, as the Assembler mutates it.
enum Body {
    /// A reasoning item: its text so far.
    Reasoning {
        /// The thinking decoded so far.
        text: String,
    },
    /// A message item: its text so far.
    Message {
        /// The answer decoded so far.
        text: String,
    },
    /// A call item: the call's engine index, its id and name, and the argument
    /// text so far. A custom tool's argument pieces buffer here and its `input`
    /// is read off them only when the call closes whole.
    Call {
        /// The engine's `tool_calls` index of this call.
        index: u32,
        /// What kind of tool the call is.
        kind: CallKind,
        /// The engine's id for the call (`call_id` on the item).
        call_id: String,
        /// The tool's name as the client knows it.
        name: String,
        /// The namespace, when the tool sits under one.
        namespace: Option<String>,
        /// The arguments decoded so far: a function call's arguments, a custom
        /// tool's input pieces.
        arguments: String,
        /// A custom tool's input, empty until the call closes whole.
        input: String,
    },
}

impl Body {
    /// The item's `type` word.
    fn type_name(&self) -> &'static str {
        match self {
            Body::Reasoning { .. } => "reasoning",
            Body::Message { .. } => "message",
            Body::Call {
                kind: CallKind::Function,
                ..
            } => "function_call",
            Body::Call {
                kind: CallKind::Custom, ..
            } => "custom_tool_call",
        }
    }
}

/// An output item the Assembler is still writing.
struct OpenItem {
    /// Its position in the response's `output`.
    index: usize,
    /// Its id, from the caller's id source.
    id: String,
    /// Its `status`: `in_progress` while it is open.
    status: &'static str,
    /// Its state.
    body: Body,
    /// Item-level logprobs for a reasoning or call item when requested.
    logprobs: Option<Vec<Value>>,
    /// The message part's logprobs, accumulated whether or not they were requested.
    part_logprobs: Vec<Value>,
}

impl OpenItem {
    /// The item as the response and the events carry it, key for key in the
    /// Python's order.
    ///
    /// `encrypted` is the request's ask for `reasoning.encrypted_content`, which
    /// only a closing reasoning item carries. `part` is whether a message's
    /// `output_text` part is in its `content`: Python's `_open` deepcopies the
    /// item for `response.output_item.added` before it appends the part
    /// (`serve/api/responses.py:457-462`), so that one event carries `content:
    /// []` and every later one carries the part.
    fn value(&self, encrypted: bool, part: bool) -> Value {
        let mut fields = Map::new();
        fields.insert("id".to_owned(), Value::String(self.id.clone()));
        fields.insert("type".to_owned(), Value::String(self.body.type_name().to_owned()));
        fields.insert("status".to_owned(), Value::String(self.status.to_owned()));
        match &self.body {
            Body::Reasoning { text } => {
                fields.insert("summary".to_owned(), Value::Array(Vec::new()));
                fields.insert(
                    "content".to_owned(),
                    Value::Array(vec![object(vec![
                        ("type", Value::String("reasoning_text".into())),
                        ("text", Value::String(text.clone())),
                    ])]),
                );
                if let Some(logprobs) = &self.logprobs {
                    fields.insert("logprobs".to_owned(), Value::Array(logprobs.clone()));
                }
                if encrypted {
                    fields.insert("encrypted_content".to_owned(), Value::String(encrypted_content(text)));
                }
            }
            Body::Message { text } => {
                fields.insert("role".to_owned(), Value::String("assistant".into()));
                let content = if part {
                    vec![text_part(text, &self.part_logprobs)]
                } else {
                    Vec::new()
                };
                fields.insert("content".to_owned(), Value::Array(content));
            }
            Body::Call {
                kind,
                call_id,
                name,
                namespace,
                arguments,
                input,
                ..
            } => {
                fields.insert("call_id".to_owned(), Value::String(call_id.clone()));
                fields.insert("name".to_owned(), Value::String(name.clone()));
                match kind {
                    CallKind::Function => {
                        fields.insert("arguments".to_owned(), Value::String(arguments.clone()));
                    }
                    CallKind::Custom => {
                        fields.insert("input".to_owned(), Value::String(input.clone()));
                    }
                }
                // Python writes it only when truthy (`serve/api/responses.py:594-595`):
                // an empty namespace is no namespace.
                if let Some(namespace) = namespace.as_ref().filter(|namespace| !namespace.is_empty()) {
                    fields.insert("namespace".to_owned(), Value::String(namespace.clone()));
                }
                if let Some(logprobs) = &self.logprobs {
                    fields.insert("logprobs".to_owned(), Value::Array(logprobs.clone()));
                }
            }
        }
        Value::Object(fields)
    }

    fn push_item_logprobs(&mut self, entries: Vec<Value>) {
        if let Some(logprobs) = self.logprobs.as_mut() {
            logprobs.extend(entries);
        }
    }
}

/// Whether a call's joined argument text is a whole JSON object: the arguments
/// are always one, so a cut object cannot parse and a whole one can - and neither
/// can a JSON value of some other kind, which a cut prefix can leave behind (`1`,
/// `"x"`, `[1]`, `true` all parse and none is an object), nor an empty text. An
/// empty text is whole only under `FinishReason::ToolCalls`: a call `tool_start`
/// announced that gathered nothing and never got its `tool_call` event is what
/// Python closes incomplete (`serve/api/responses.py:602-604`), and a
/// zero-argument call that really closed arrives with `ToolCalls`.
///
/// Half of IR-5's proxy for a function call; `whole_open_call` holds the other
/// half and the rule joining them. `ToolCalls` alone is not the engine having
/// closed the call - the OpenAI-compatible child engine maps an upstream
/// `finish_reason` straight through
/// (`crates/flowtilla-engine/src/openai_child/stream.rs:267`) - so a cut call
/// stays cut under it. The Anthropic side (LD2) applies the same rule, so both
/// routes agree.
fn arguments_parse(arguments: &str) -> bool {
    serde_json::from_str::<Value>(arguments).is_ok_and(|value| value.is_object())
}

/// The Assembler of one response: its output items, its events and the response
/// object the events carry.
pub struct Assembler {
    /// The output items, in order, the open one last. Held outside `response` so
    /// the open item can be written as it is decoded and read back on a snapshot.
    output_items: Vec<Value>,
    /// The response object as stored; its `output` is filled in from
    /// `output_items` on every snapshot.
    response: Map<String, Value>,
    /// The next `sequence_number`.
    seq: u64,
    /// The item being written, when there is one.
    open: Option<OpenItem>,
    /// The prompt's tokens, the count the engine's end falls back to.
    prompt_tokens: u32,
    /// Flat tool name -> the client tool it names.
    names: Vec<(String, CallName)>,
    /// Whether the request asked for `reasoning.encrypted_content`.
    encrypted: bool,
    /// Whether the request asked for logprobs.
    want_lp: bool,
    /// Answer-token entries not yet carried by an output-text event.
    lps: Vec<Value>,
    /// Reasoning-token entries not yet carried by a reasoning event or item.
    lps_reasoning: Vec<Value>,
    /// Call-token entries, keyed by the index Python's `logprob` receives.
    lps_tools: BTreeMap<u32, Vec<Value>>,
    /// Output positions of call items, in Python's `calls` order.
    calls: Vec<usize>,
    /// `prefix_` plus 32 hex characters, from the caller.
    new_id: Box<dyn FnMut(&str) -> String + Send>,
}

impl Assembler {
    /// The Assembler of one response, from the facts in `start` and the
    /// caller's id source `new_id` - `prefix_` plus 32 lowercase hex characters,
    /// [`random_ids`] in a running server and a counter in a test.
    ///
    /// Python: `serve/api/responses.py:413-437` `Assembler.__init__`.
    #[must_use]
    pub fn new(start: Start<'_>, new_id: impl FnMut(&str) -> String + Send + 'static) -> Self {
        Self {
            response: response_object(start.req, start.model, start.id, start.created_at),
            output_items: Vec::new(),
            seq: 0,
            open: None,
            prompt_tokens: start.prompt_tokens,
            names: start.names,
            encrypted: start.encrypted,
            want_lp: start.want_lp,
            lps: Vec::new(),
            lps_reasoning: Vec::new(),
            lps_tools: BTreeMap::new(),
            calls: Vec::new(),
            new_id: Box::new(new_id),
        }
    }

    /// The two events a stream opens with: `response.created` and
    /// `response.in_progress`, each carrying the response as it stands.
    ///
    /// Python: `serve/api/responses.py:444-446` `start`.
    #[must_use]
    pub fn start(&mut self) -> Vec<Event> {
        vec![
            self.event("response.created", vec![("response", self.response_value())]),
            self.event("response.in_progress", vec![("response", self.response_value())]),
        ]
    }

    /// The keep-alive event: SSE comments would not reset a client's idle
    /// timer, so the route sends this every 15 s of quiet.
    ///
    /// Python: `serve/api/responses.py:448-450` `in_progress`.
    #[must_use]
    pub fn in_progress(&mut self) -> Event {
        self.event("response.in_progress", vec![("response", self.response_value())])
    }

    /// One step of the engine's reply: the thinking, then the answer, then the
    /// tool calls by index.
    ///
    /// A reasoning delta opens a `reasoning` item and an answer delta a
    /// `message` item, each closing whatever was open; a tool-call fragment with
    /// an index not yet open announces a call, and a later fragment of the same
    /// index adds to it. A call closes when the next item opens or at
    /// [`Assembler::finish`].
    ///
    /// Python: `serve/api/responses.py:524-586` `feed`.
    #[must_use]
    pub fn delta(&mut self, delta: &Delta) -> Vec<Event> {
        let mut out = Vec::new();
        for entry in &delta.lp {
            self.logprob(entry.channel, &entry.entry);
        }
        if !delta.reasoning.is_empty() {
            out.extend(self.feed_reasoning(&delta.reasoning));
        }
        if !delta.content.is_empty() {
            out.extend(self.feed_content(&delta.content));
        }
        for call in &delta.tool_calls {
            out.extend(self.feed_call(call));
        }
        out
    }

    /// Record one generated token's entries before that token's events are fed.
    fn logprob(&mut self, channel: LpChannel, entry: &LogprobEntry) {
        let entry = logprob_value(entry);
        match channel {
            LpChannel::Content => self.lps.push(entry),
            LpChannel::Reasoning => self.lps_reasoning.push(entry),
            LpChannel::Tool(index) => self.lps_tools.entry(index).or_default().push(entry),
        }
    }

    /// The end of the reply: the open items close, then `response.completed` -
    /// or `response.incomplete` when the token cap ran out. A
    /// [`FinishReason::Cancel`] takes the completed path too: the open items
    /// close and `response.completed` goes out, which is what the Python
    /// Assembler does when it is handed a cancel (`serve/api/responses.py:601,
    /// 628-631`). A running route never hands it one - the skip is
    /// `serve/handler.py:1167` - so the arm exists to keep the mapping total.
    ///
    /// Python: `serve/api/responses.py:599-632` `finish`.
    #[must_use]
    pub fn finish(
        &mut self,
        reason: FinishReason,
        usage: Usage,
        reasoning_tokens: u32,
        completed_at: u64,
    ) -> Vec<Event> {
        // Python: `length = done.get("finish") == "length"` and every other word
        // takes the completed path (`serve/api/responses.py:601,628-631`), a
        // cancel included. This crate's route keeps Python's own skip
        // (`serve/handler.py:1167`: `done["finish"] != "cancel" and not
        // cancel.is_set()`), so a cancel never reaches here in a running server;
        // the arm answers the same as the Python Assembler does when it is
        // handed one, and the mapping stays total.
        let length = match reason {
            FinishReason::Length => true,
            FinishReason::Stop | FinishReason::ToolCalls | FinishReason::Cancel | FinishReason::Error => false,
        };
        // IR-5, see the module doc: a call still open at the end is whole by the
        // proxy - a function call whose arguments parse as a JSON object, or whose
        // text is empty or whitespace-only where the end says the reply ended on a
        // whole tool call, and a custom call only where the end says that - and
        // Python closed it completed at its `tool_call` event
        // (`serve/api/responses.py:569-584,602-604`). Anything else open at the
        // end is incomplete: a cut call, or a message or reasoning under the cap.
        let whole = self.whole_open_call(reason == FinishReason::ToolCalls);
        let status = if self.open_is_call() {
            if whole {
                "completed"
            } else {
                "incomplete"
            }
        } else if length {
            "incomplete"
        } else {
            "completed"
        };
        let mut out = self.close(status, whole);
        self.finish_logprobs();
        // Python: `done.get("prompt_tokens", self.prompt_tokens)` - the engine's
        // count, the counted prompt where it reported none.
        let prompt = if usage.prompt_tokens == 0 {
            self.prompt_tokens
        } else {
            usage.prompt_tokens
        };
        // `serve/api/responses.py:620`: the cache serves at most the prompt.
        let cached = usage.cached_tokens.min(prompt);
        let total = u64::from(prompt) + u64::from(usage.completion_tokens);
        self.response.insert(
            "usage".to_owned(),
            object(vec![
                ("input_tokens", number(u64::from(prompt))),
                (
                    "input_tokens_details",
                    object(vec![("cached_tokens", number(u64::from(cached)))]),
                ),
                ("output_tokens", number(u64::from(usage.completion_tokens))),
                (
                    "output_tokens_details",
                    object(vec![("reasoning_tokens", number(u64::from(reasoning_tokens)))]),
                ),
                ("total_tokens", number(total)),
            ]),
        );
        if length {
            self.response
                .insert("status".to_owned(), Value::String("incomplete".into()));
            self.response.insert(
                "incomplete_details".to_owned(),
                object(vec![("reason", Value::String("max_output_tokens".into()))]),
            );
            out.push(self.event("response.incomplete", vec![("response", self.response_value())]));
        } else {
            self.response
                .insert("status".to_owned(), Value::String("completed".into()));
            self.response.insert("completed_at".to_owned(), number(completed_at));
            out.push(self.event("response.completed", vec![("response", self.response_value())]));
        }
        out
    }

    /// `response.failed`: an error after the stream started, so the HTTP status
    /// is already sent.
    ///
    /// Python's `failed` returns one event because its `feed` had already closed
    /// a whole call at the `tool_call` event
    /// (`serve/api/responses.py:569-584,634-642`). Here the call is still open,
    /// so this closes it completed first when IR-5's proxy says it is whole -
    /// those events come back ahead of `response.failed`, in the order Python
    /// sent them. A custom call's input is free text, so the proxy says nothing
    /// and the call stays cut: the deviation `whole_custom_call_then_failed`
    /// records. An open message or reasoning item is marked incomplete and gets
    /// no closing event, as Python's does.
    ///
    /// Python: `serve/api/responses.py:634-642` `failed`.
    #[must_use]
    pub fn failed(&mut self, message: &str, code: &str) -> Vec<Event> {
        let mut out = Vec::new();
        if self.whole_open_call(false) {
            out.extend(self.close("completed", true));
        }
        if let Some(open) = self.open.as_mut() {
            open.status = "incomplete";
            let at = open.index;
            let item = open.value(false, true);
            self.output_items[at] = item;
        }
        self.open = None;
        self.response
            .insert("status".to_owned(), Value::String("failed".into()));
        self.response.insert(
            "error".to_owned(),
            object(vec![
                ("code", Value::String(code.to_owned())),
                ("message", Value::String(message.to_owned())),
            ]),
        );
        out.push(self.event("response.failed", vec![("response", self.response_value())]));
        out
    }

    /// The collected body: the response as it stands. For a non-streamed answer
    /// that is the last `response` snapshot - Python's `collect`
    /// (`serve/api/responses.py:645-650`) takes the same object out of the last
    /// event that carries one.
    #[must_use]
    pub fn snapshot(&self) -> String {
        py_dumps(&self.response_value())
    }

    /// One thinking delta: `response.reasoning_text.delta`, opening a
    /// `reasoning` item where the open item is not one.
    fn feed_reasoning(&mut self, text: &str) -> Vec<Event> {
        let mut out = Vec::new();
        if !self.open_is("reasoning") {
            out.extend(self.close_for_next_item());
            out.extend(self.open("rs", Body::Reasoning { text: String::new() }));
        }
        if let Some((id, at)) = self.append(text, "reasoning") {
            let logprobs = if self.want_lp {
                let entries = std::mem::take(&mut self.lps_reasoning);
                if let Some(open) = self.open.as_mut() {
                    open.push_item_logprobs(entries.clone());
                }
                Some(Value::Array(entries))
            } else {
                None
            };
            let mut fields = vec![
                ("item_id", Value::String(id)),
                ("output_index", json_index(at)),
                ("content_index", number(0)),
                ("delta", Value::String(text.to_owned())),
            ];
            if let Some(logprobs) = logprobs {
                fields.push(("logprobs", logprobs));
            }
            out.push(self.event("response.reasoning_text.delta", fields));
        }
        out
    }

    /// One answer delta: `response.output_text.delta`, opening a `message` item
    /// where the open item is not one.
    fn feed_content(&mut self, text: &str) -> Vec<Event> {
        let mut out = Vec::new();
        if !self.open_is("message") {
            out.extend(self.close_for_next_item());
            out.extend(self.open("msg", Body::Message { text: String::new() }));
        }
        if let Some((id, at)) = self.append(text, "message") {
            let entries = std::mem::take(&mut self.lps);
            if let Some(open) = self.open.as_mut() {
                open.part_logprobs.extend(entries.iter().cloned());
            }
            out.push(self.event(
                "response.output_text.delta",
                vec![
                    ("item_id", Value::String(id)),
                    ("output_index", json_index(at)),
                    ("content_index", number(0)),
                    ("delta", Value::String(text.to_owned())),
                    ("logprobs", Value::Array(entries)),
                ],
            ));
        }
        out
    }

    /// One tool-call fragment: an index not yet open announces the call, and
    /// argument text - the fragment's own, or a whole call's - rides the open
    /// one. A custom tool's input is not sent piece by piece: it goes out whole
    /// when the call closes.
    fn feed_call(&mut self, call: &ToolCallDelta) -> Vec<Event> {
        let announced = matches!(self.open_call(), Some((index, _)) if index == call.index);
        let mut out = Vec::new();
        if !announced {
            out.extend(self.close_for_next_item());
            let flat = call.name.as_deref().unwrap_or("");
            let (namespace, name, kind) = self.tool_of(flat);
            let prefix = match kind {
                CallKind::Function => "fc",
                CallKind::Custom => "ctc",
            };
            out.extend(self.open(
                prefix,
                Body::Call {
                    index: call.index,
                    kind,
                    call_id: call.id.clone().unwrap_or_default(),
                    name,
                    namespace,
                    arguments: String::new(),
                    input: String::new(),
                },
            ));
        }
        if call.arguments.is_empty() {
            return out;
        }
        let function = matches!(self.open_call(), Some((_, true)));
        let Some((id, at)) = self.append_call(&call.arguments) else {
            return out;
        };
        if function {
            let mut logprobs = None;
            if announced && self.want_lp {
                if let Some(entries) = self.take_call_logprobs(at) {
                    if let Some(open) = self.open.as_mut() {
                        open.push_item_logprobs(entries.clone());
                    }
                    logprobs = Some(Value::Array(entries));
                }
            }
            let mut fields = vec![
                ("item_id", Value::String(id)),
                ("output_index", json_index(at)),
                ("delta", Value::String(call.arguments.clone())),
            ];
            if let Some(logprobs) = logprobs {
                fields.push(("logprobs", logprobs));
            }
            out.push(self.event("response.function_call_arguments.delta", fields));
        }
        out
    }

    /// Close the open item because a different kind of item is opening after it.
    ///
    /// The status is `completed` whatever the item holds: Python's `close()` marks
    /// **any** open item completed when the next item opens
    /// (`serve/api/responses.py:474-479`, called with the default status at `:545`
    /// and `:554`), and only `finish` closes `incomplete` (`:604`). A function call
    /// cut mid-arguments and then followed by text is `cut_function_call_then_text`,
    /// an unmarked golden both sides agree on.
    ///
    /// A call closes **whole** here, as the module doc's rule says: Python's
    /// `tool_call` event has already set a custom tool's input and sent its
    /// `custom_tool_call_input.delta` by the time later text or reasoning
    /// arrives (`serve/api/responses.py:577-584`), so the close writes the input
    /// it holds. Whether the open item is a call is the only thing `whole` turns
    /// on, so the three sites share this.
    fn close_for_next_item(&mut self) -> Vec<Event> {
        let whole = matches!(self.open.as_ref().map(|open| &open.body), Some(Body::Call { .. }));
        self.close("completed", whole)
    }

    /// The client tool a flat name names: `(namespace, name, kind)`, or the name
    /// itself as a function where the request offered no such tool.
    ///
    /// Python: `serve/api/responses.py:588` `_call_item`'s `names.get`.
    fn tool_of(&self, flat: &str) -> (Option<String>, String, CallKind) {
        self.names.iter().find(|(name, _)| name == flat).map_or_else(
            || (None, flat.to_owned(), CallKind::Function),
            |(_, call)| (call.namespace.clone(), call.name.clone(), call.kind),
        )
    }

    /// Append `text` to the open item of `kind` and hand back its id and output
    /// index, or None where no item of that kind is open.
    fn append(&mut self, text: &str, kind: &str) -> Option<(String, usize)> {
        let open = self.open.as_mut()?;
        if open.body.type_name() != kind {
            return None;
        }
        let (id, index) = (open.id.clone(), open.index);
        match &mut open.body {
            Body::Reasoning { text: acc } | Body::Message { text: acc } => acc.push_str(text),
            Body::Call { .. } => return None,
        }
        Some((id, index))
    }

    /// Append argument text to the open call and hand back its id and output
    /// index.
    fn append_call(&mut self, arguments: &str) -> Option<(String, usize)> {
        let open = self.open.as_mut()?;
        let (id, index) = (open.id.clone(), open.index);
        match &mut open.body {
            Body::Call { arguments: acc, .. } => acc.push_str(arguments),
            Body::Reasoning { .. } | Body::Message { .. } => return None,
        }
        Some((id, index))
    }

    /// Whether an item of `kind` is open.
    fn open_is(&self, kind: &str) -> bool {
        self.open.as_ref().is_some_and(|open| open.body.type_name() == kind)
    }

    /// Whether a call item is open.
    fn open_is_call(&self) -> bool {
        matches!(self.open.as_ref().map(|open| &open.body), Some(Body::Call { .. }))
    }

    /// Whether the open call closed whole, by IR-5's proxy (the module doc): a
    /// function call by its arguments - whole when they parse as a JSON object at
    /// any finish, and when the text is empty or whitespace-only only where
    /// `ended_on_tool_calls` says the reply ended on a whole tool call - and a
    /// custom call only the latter, its input being free text the proxy cannot
    /// read.
    fn whole_open_call(&self, ended_on_tool_calls: bool) -> bool {
        match &self.open {
            Some(open) => match &open.body {
                Body::Call { kind, arguments, .. } => match kind {
                    // `ToolCalls` alone is not the engine having closed the call:
                    // the OpenAI-compatible child engine maps an upstream
                    // `finish_reason` straight through
                    // (`crates/flowtilla-engine/src/openai_child/stream.rs:267`),
                    // so a cut call can still end under it. Only the empty text -
                    // the call that gathered nothing - takes the engine's word.
                    CallKind::Function => {
                        arguments_parse(arguments) || (arguments.trim().is_empty() && ended_on_tool_calls)
                    }
                    CallKind::Custom => ended_on_tool_calls,
                },
                Body::Reasoning { .. } | Body::Message { .. } => false,
            },
            None => false,
        }
    }

    /// The open call's engine index, and whether it is a function call.
    fn open_call(&self) -> Option<(u32, bool)> {
        match &self.open {
            Some(open) => match &open.body {
                Body::Call { index, kind, .. } => Some((*index, *kind == CallKind::Function)),
                Body::Reasoning { .. } | Body::Message { .. } => None,
            },
            None => None,
        }
    }

    fn take_call_logprobs(&mut self, output_index: usize) -> Option<Vec<Value>> {
        let position = self.calls.iter().position(|&at| at == output_index)?;
        let key = u32::try_from(position).unwrap_or_default();
        Some(self.lps_tools.remove(&key).unwrap_or_default())
    }

    /// Open an item whose id comes from the id source as `prefix`:
    /// `response.output_item.added`, and `response.content_part.added` for a
    /// message.
    ///
    /// Python: `serve/api/responses.py:452-465` `_open`.
    fn open(&mut self, prefix: &str, body: Body) -> Vec<Event> {
        let id = (self.new_id)(prefix);
        let index = self.output_items.len();
        let item = OpenItem {
            index,
            id: id.clone(),
            status: "in_progress",
            logprobs: match &body {
                Body::Reasoning { .. } | Body::Call { .. } if self.want_lp => Some(Vec::new()),
                Body::Reasoning { .. } | Body::Call { .. } | Body::Message { .. } => None,
            },
            part_logprobs: Vec::new(),
            body,
        };
        if self.want_lp && matches!(&item.body, Body::Call { .. }) {
            self.calls.push(index);
        }
        self.output_items.push(item.value(false, true));
        let mut out = vec![self.event(
            "response.output_item.added",
            vec![("output_index", json_index(index)), ("item", item.value(false, false))],
        )];
        if let Body::Message { text } = &item.body {
            out.push(self.event(
                "response.content_part.added",
                vec![
                    ("item_id", Value::String(id)),
                    ("output_index", json_index(index)),
                    ("content_index", number(0)),
                    ("part", text_part(text, &item.part_logprobs)),
                ],
            ));
        }
        self.open = Some(item);
        out
    }

    /// Close the open item: its own `done` events, then
    /// `response.output_item.done`. Nothing where no item is open.
    ///
    /// `whole` says the call closed complete rather than cut off, which is the
    /// only thing a custom tool's input turns on: Python reads its input off the
    /// `tool_call` event (`serve/api/responses.py:577-581`), so a call that never
    /// got one keeps the empty input it opened with and sends no input delta
    /// (`serve/api/responses.py:508-510`).
    ///
    /// Python: `serve/api/responses.py:474-511` `close`.
    fn close(&mut self, status: &'static str, whole: bool) -> Vec<Event> {
        let Some(mut open) = self.open.take() else {
            return Vec::new();
        };
        open.status = status;
        if whole {
            if let Body::Call {
                kind: CallKind::Custom,
                arguments,
                input,
                ..
            } = &mut open.body
            {
                *input = custom_input(arguments);
            }
        }
        let at = open.index;
        let mut out = Vec::new();
        let id = Value::String(open.id.clone());
        out.extend(self.close_logprobs(&mut open, &id, at));
        let item = open.value(self.encrypted, true);
        self.output_items[at] = item.clone();
        match &open.body {
            Body::Reasoning { text } => out.push(self.event(
                "response.reasoning_text.done",
                vec![
                    ("item_id", id),
                    ("output_index", json_index(at)),
                    ("content_index", number(0)),
                    ("text", Value::String(text.clone())),
                ],
            )),
            Body::Message { text } => {
                out.push(self.event(
                    "response.output_text.done",
                    vec![
                        ("item_id", id.clone()),
                        ("output_index", json_index(at)),
                        ("content_index", number(0)),
                        ("text", Value::String(text.clone())),
                        ("logprobs", Value::Array(open.part_logprobs.clone())),
                    ],
                ));
                out.push(self.event(
                    "response.content_part.done",
                    vec![
                        ("item_id", id),
                        ("output_index", json_index(at)),
                        ("content_index", number(0)),
                        ("part", text_part(text, &open.part_logprobs)),
                    ],
                ));
            }
            Body::Call {
                kind: CallKind::Function,
                name,
                arguments,
                ..
            } => out.push(self.event(
                "response.function_call_arguments.done",
                vec![
                    ("item_id", id),
                    ("output_index", json_index(at)),
                    ("name", Value::String(name.clone())),
                    ("arguments", Value::String(arguments.clone())),
                ],
            )),
            Body::Call {
                kind: CallKind::Custom,
                input,
                ..
            } => {
                if whole {
                    out.push(self.event(
                        "response.custom_tool_call_input.delta",
                        vec![
                            ("item_id", id.clone()),
                            ("output_index", json_index(at)),
                            ("delta", Value::String(input.clone())),
                        ],
                    ));
                }
                out.push(self.event(
                    "response.custom_tool_call_input.done",
                    vec![
                        ("item_id", id),
                        ("output_index", json_index(at)),
                        ("input", Value::String(input.clone())),
                    ],
                ));
            }
        }
        out.push(self.event(
            "response.output_item.done",
            vec![("output_index", json_index(at)), ("item", item)],
        ));
        out
    }

    /// The logprobs `close` flushes before the item's done events: a reasoning item's or a message's held entries as a delta-less delta, a call's entries onto its item (`serve/api/responses.py::Assembler.close`).
    fn close_logprobs(&mut self, open: &mut OpenItem, id: &Value, at: usize) -> Vec<Event> {
        let mut out = Vec::new();
        match open.body.type_name() {
            "reasoning" if self.want_lp && !self.lps_reasoning.is_empty() => {
                let entries = std::mem::take(&mut self.lps_reasoning);
                open.push_item_logprobs(entries.clone());
                out.push(self.event(
                    "response.reasoning_text.delta",
                    vec![
                        ("item_id", id.clone()),
                        ("output_index", json_index(at)),
                        ("content_index", number(0)),
                        ("delta", Value::String(String::new())),
                        ("logprobs", Value::Array(entries)),
                    ],
                ));
            }
            "message" if !self.lps.is_empty() => {
                let entries = std::mem::take(&mut self.lps);
                open.part_logprobs.extend(entries.iter().cloned());
                out.push(self.event(
                    "response.output_text.delta",
                    vec![
                        ("item_id", id.clone()),
                        ("output_index", json_index(at)),
                        ("content_index", number(0)),
                        ("delta", Value::String(String::new())),
                        ("logprobs", Value::Array(entries)),
                    ],
                ));
            }
            _ => {}
        }
        if self.want_lp && matches!(&open.body, Body::Call { .. }) {
            if let Some(entries) = self.take_call_logprobs(at) {
                open.push_item_logprobs(entries);
            }
        }
        out
    }

    fn finish_logprobs(&mut self) {
        let content = std::mem::take(&mut self.lps);
        if !content.is_empty() {
            if let Some(at) = self
                .output_items
                .iter()
                .rposition(|item| item.get("type").and_then(Value::as_str) == Some("message"))
            {
                self.append_stored_part_logprobs(at, content);
            }
        }
        let reasoning = std::mem::take(&mut self.lps_reasoning);
        if self.want_lp && !reasoning.is_empty() {
            if let Some(at) = self
                .output_items
                .iter()
                .rposition(|item| item.get("type").and_then(Value::as_str) == Some("reasoning"))
            {
                self.append_stored_item_logprobs(at, reasoning);
            }
        }
        for (index, entries) in std::mem::take(&mut self.lps_tools) {
            let index = usize::try_from(index).unwrap_or_default();
            if let Some(&at) = self.calls.get(index) {
                self.append_stored_item_logprobs(at, entries);
            }
        }
    }

    fn append_stored_item_logprobs(&mut self, at: usize, entries: Vec<Value>) {
        if let Some(Value::Array(logprobs)) = self
            .output_items
            .get_mut(at)
            .and_then(Value::as_object_mut)
            .and_then(|item| item.get_mut("logprobs"))
        {
            logprobs.extend(entries);
        }
    }

    fn append_stored_part_logprobs(&mut self, at: usize, entries: Vec<Value>) {
        if let Some(Value::Array(logprobs)) = self
            .output_items
            .get_mut(at)
            .and_then(Value::as_object_mut)
            .and_then(|item| item.get_mut("content"))
            .and_then(Value::as_array_mut)
            .and_then(|content| content.first_mut())
            .and_then(Value::as_object_mut)
            .and_then(|part| part.get_mut("logprobs"))
        {
            logprobs.extend(entries);
        }
    }

    /// The response as an event carries it: the stored object with the output
    /// items, the open one written from its state.
    fn response_value(&self) -> Value {
        let mut response = self.response.clone();
        let mut items = self.output_items.clone();
        if let Some(open) = &self.open {
            if let Some(slot) = items.get_mut(open.index) {
                *slot = open.value(false, true);
            }
        }
        response.insert("output".to_owned(), Value::Array(items));
        Value::Object(response)
    }

    /// One event: its type, its sequence number, then `fields` in order.
    ///
    /// Python: `serve/api/responses.py:440-442` `event`.
    fn event(&mut self, kind: &'static str, fields: Vec<(&'static str, Value)>) -> Event {
        let mut map = Map::new();
        map.insert("type".to_owned(), Value::String(kind.to_owned()));
        map.insert("sequence_number".to_owned(), number(self.seq));
        for (key, value) in fields {
            map.insert(key.to_owned(), value);
        }
        self.seq += 1;
        Event {
            kind,
            data: py_dumps(&Value::Object(map)),
        }
    }
}

/// The response object as `Assembler.__init__` builds it: the request's own
/// fields echoed as they were sent, and the ones the API hardcodes.
///
/// Python: `serve/api/responses.py:419-437`.
fn response_object(req: &Map<String, Value>, model: &str, id: String, created_at: u64) -> Map<String, Value> {
    let reasoning = req.get("reasoning").filter(|value| value.is_object());
    let effort = reasoning
        .and_then(|value| value.get("effort"))
        .cloned()
        .unwrap_or(Value::Null);
    let summary = reasoning
        .and_then(|value| value.get("summary"))
        .cloned()
        .unwrap_or(Value::Null);
    let text = req
        .get("text")
        .filter(|value| value.is_object())
        .cloned()
        .unwrap_or_else(default_text);
    let mut out = Map::new();
    out.insert("id".to_owned(), Value::String(id));
    out.insert("object".to_owned(), Value::String("response".into()));
    out.insert("created_at".to_owned(), number(created_at));
    out.insert("status".to_owned(), Value::String("in_progress".into()));
    out.insert("background".to_owned(), Value::Bool(false));
    out.insert("error".to_owned(), Value::Null);
    out.insert("incomplete_details".to_owned(), Value::Null);
    out.insert("instructions".to_owned(), field(req, "instructions"));
    out.insert("max_output_tokens".to_owned(), field(req, "max_output_tokens"));
    out.insert("model".to_owned(), Value::String(model.to_owned()));
    out.insert("output".to_owned(), Value::Array(Vec::new()));
    out.insert(
        "parallel_tool_calls".to_owned(),
        present_or(req, "parallel_tool_calls", Value::Bool(true)),
    );
    out.insert("previous_response_id".to_owned(), Value::Null);
    out.insert(
        "reasoning".to_owned(),
        object(vec![("effort", effort), ("summary", summary)]),
    );
    out.insert("store".to_owned(), Value::Bool(false));
    out.insert("temperature".to_owned(), field(req, "temperature"));
    out.insert("text".to_owned(), text);
    out.insert(
        "tool_choice".to_owned(),
        present_or(req, "tool_choice", Value::String("auto".into())),
    );
    out.insert("tools".to_owned(), echoed(req, "tools", Value::Array(Vec::new())));
    out.insert("top_p".to_owned(), field(req, "top_p"));
    out.insert("top_logprobs".to_owned(), field(req, "top_logprobs"));
    out.insert("truncation".to_owned(), Value::String("disabled".into()));
    out.insert("usage".to_owned(), Value::Null);
    out.insert("user".to_owned(), Value::Null);
    out.insert(
        "metadata".to_owned(),
        echoed(req, "metadata", Value::Object(Map::new())),
    );
    out
}

/// The `text` field a request that sent no `text` object gets.
///
/// Python: `serve/api/responses.py:432`.
fn default_text() -> Value {
    object(vec![("format", object(vec![("type", Value::String("text".into()))]))])
}

/// A field the response echoes as the request sent it, or null.
fn field(req: &Map<String, Value>, key: &str) -> Value {
    req.get(key).cloned().unwrap_or(Value::Null)
}

/// A field with a default where the request left it out: Python's
/// `req.get(key, default)`, so a present null is echoed as a null.
fn present_or(req: &Map<String, Value>, key: &str, fallback: Value) -> Value {
    req.get(key).cloned().unwrap_or(fallback)
}

/// A field the response echoes as the request sent it, or the fallback: Python's
/// `req.get(key) or fallback`, which reads a missing field, a null, `false`, an
/// empty string, an empty array and an empty object as nothing.
fn echoed(req: &Map<String, Value>, key: &str, fallback: Value) -> Value {
    match req.get(key) {
        None | Some(Value::Null | Value::Bool(false)) => fallback,
        Some(Value::Array(items)) if items.is_empty() => fallback,
        Some(Value::Object(fields)) if fields.is_empty() => fallback,
        Some(Value::String(text)) if text.is_empty() => fallback,
        Some(Value::Number(count)) if count.as_u64().is_some_and(|n| n == 0) => fallback,
        Some(value) => value.clone(),
    }
}

fn logprob_value(entry: &LogprobEntry) -> Value {
    let top_logprobs = entry
        .top_logprobs
        .iter()
        .map(|alt| {
            object(vec![
                ("token", Value::String(alt.token.clone())),
                ("logprob", float_number(alt.logprob)),
                ("bytes", bytes_value(&alt.bytes)),
            ])
        })
        .collect();
    object(vec![
        ("token", Value::String(entry.token.clone())),
        ("logprob", float_number(entry.logprob)),
        ("bytes", bytes_value(&entry.bytes)),
        ("top_logprobs", Value::Array(top_logprobs)),
    ])
}

fn float_number(value: f64) -> Value {
    Value::Number(Number::from_f64(value).unwrap_or_else(|| Number::from(0)))
}

fn bytes_value(bytes: &[u8]) -> Value {
    Value::Array(bytes.iter().map(|byte| number(u64::from(*byte))).collect())
}

/// A `message` item's one content part, as `_open` appends it.
///
/// Python: `serve/api/responses.py:461-463`.
fn text_part(text: &str, logprobs: &[Value]) -> Value {
    object(vec![
        ("type", Value::String("output_text".into())),
        ("text", Value::String(text.to_owned())),
        ("annotations", Value::Array(Vec::new())),
        ("logprobs", Value::Array(logprobs.to_vec())),
    ])
}

/// A custom tool's input: the `input` string of its arguments when there is one,
/// else the arguments re-dumped the way Python writes them.
///
/// The engine's argument text need not carry Python's spacing (it streams
/// `{"x":1}`) and Python writes `json.dumps(arguments, ensure_ascii=False)`, so
/// the buffer is parsed and written again here. Where it is not JSON at all the
/// text stands as it is - Python's `arguments` is always a dict.
///
/// Python: `serve/api/responses.py:578-580`.
fn custom_input(arguments: &str) -> String {
    let Ok(parsed) = serde_json::from_str::<Value>(arguments) else {
        return arguments.to_owned();
    };
    match parsed.get("input").and_then(Value::as_str) {
        Some(text) => text.to_owned(),
        None => py_dumps(&parsed),
    }
}

/// A reasoning item's `encrypted_content`: the prefix plus the base64 of the
/// Python's `json.dumps({"text": text}, ensure_ascii=False)`.
///
/// Python: `serve/api/responses.py:503-504`.
fn encrypted_content(text: &str) -> String {
    let payload = py_dumps(&object(vec![("text", Value::String(text.to_owned()))]));
    format!("{ENCRYPTED_PREFIX}{}", STANDARD.encode(payload.as_bytes()))
}

/// A JSON object from its fields, in order.
fn object(fields: Vec<(&str, Value)>) -> Value {
    let mut map = Map::new();
    for (key, value) in fields {
        map.insert((*key).to_owned(), value);
    }
    Value::Object(map)
}

/// A JSON number.
fn number(value: u64) -> Value {
    Value::Number(Number::from(value))
}

/// A JSON number for an output index.
fn json_index(value: usize) -> Value {
    number(u64::try_from(value).unwrap_or_default())
}

/// A JSON value as Python's `json.dumps(value, ensure_ascii=False)` writes it:
/// an object's keys in insertion order, one space after every `:` and `,`.
///
/// Python: `json.dumps` (the writer of `serve/handler.py:1213`'s `data:` line).
fn py_dumps(value: &Value) -> String {
    match value {
        Value::Object(fields) => {
            let parts: Vec<String> = fields
                .iter()
                .map(|(key, item)| format!("{}: {}", py_string(key), py_dumps(item)))
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
        Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(py_dumps).collect();
            format!("[{}]", parts.join(", "))
        }
        Value::String(text) => py_string(text),
        // `null`, `true`, `false` and an integer: `json.dumps` writes them as
        // JSON does. Python's float repr is different from serde_json's exponent
        // spelling (`-1.5e-05`, not `-1.5e-5`), so floats use `py_float`.
        Value::Number(number) if number.is_f64() => number.as_f64().map_or_else(|| number.to_string(), py_float),
        scalars @ (Value::Null | Value::Bool(_) | Value::Number(_)) => scalars.to_string(),
    }
}
