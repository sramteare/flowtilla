//! HTTP request building and SSE stream decoding for engines that serve an
//! `OpenAI`-compatible HTTP API (llama-server, `vLLM`, `SGLang`).
//!
//! This module is the generic half of the child-process engine adapters: it
//! turns a [`crate::generate::GenRequest`] into an `OpenAI` chat/completions or
//! completions JSON body ([`child_chat_body`]), forwards it over one plain
//! HTTP/1.1 connection ([`forward`]), and translates the `text/event-stream`
//! response back into generation events via [`SseDecoder`] and [`parse_chunk`].
//! Errors returned before or during the stream become
//! [`crate::outcome::EngineError`] values.
//!
//! Engine-specific concerns (process lifecycle, health/metrics polling,
//! per-engine profiles, and the `grammar`, `reasoning` and `session` fields of
//! a request, which are llama.cpp/`SGLang` extensions rather than `OpenAI`
//! protocol) live in the profiles, not here: [`child_chat_body`] never sends
//! them.

use std::collections::BTreeMap;
use std::future::Future;
use std::net::SocketAddr;
use std::time::Duration;

use bytes::Bytes;
use http_body_util::{BodyExt, Full, Limited};
use hyper::client::conn::http1::handshake;
use hyper::header::{ACCEPT, CONTENT_TYPE, HOST};
use hyper::{Method, Request};
use hyper_util::rt::TokioIo;
use serde_json::{json, Map, Value};
use tokio::net::TcpStream;

use crate::generate::{
    document_frame, ChatMessage, ContentPart, Delta, FinishReason, GenRequest, Producer, Prompt, Role, Sampling,
    Timings, TokenLogprob, ToolCallDelta, ToolChoice, ToolSpec, Usage,
};
use crate::outcome::EngineError;

/// The kind [`EngineError::Failed`] carries for failures this module invents
/// (a malformed stream, a stream that ends early): not an `OpenAI` error type,
/// so the module's own name.
const KIND_STREAM: &str = "stream";

/// The kind [`EngineError::Failed`] carries for a transport failure that ended
/// before the engine answered anything: the connection could not be opened, or
/// it broke while the request was going out. Not a malformed stream
/// ([`KIND_STREAM`]) and not a non-200 answer (`"http_error"`), and not a
/// death - the supervisor reports a death, with the exit that caused it.
const KIND_TRANSPORT: &str = "transport";

// ---------------------------------------------------------------- decoding

/// An event produced by [`SseDecoder::push`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SseEvent {
    /// One complete SSE event's `data:` payload (multi-line `data:` fields
    /// joined with `"\n"` per the SSE spec).
    Data(String),
    /// The `data: [DONE]` sentinel that terminates an `OpenAI` stream.
    Done,
}

/// What the decoder may hold without the stream having dispatched anything:
/// 16 MiB. It bounds two buffers and past either the stream is an error - a
/// stream that never terminates a line, and a stream of `data:` lines that
/// never dispatches one (no blank line between them), are both broken streams
/// and not very long ones.
const MAX_SSE_BUFFER: usize = 16 * 1024 * 1024;

/// The error the decoder gives when it holds more than [`MAX_SSE_BUFFER`] bytes
/// without the stream having dispatched anything: `what` names the buffer that
/// passed the bound, `tail` says what the stream never did.
fn bound_error(what: &str, tail: &str) -> EngineError {
    EngineError::Failed {
        status: None,
        kind: KIND_STREAM.to_string(),
        message: format!(
            "SSE {what} exceeds the {} MiB bound {tail}",
            MAX_SSE_BUFFER / (1024 * 1024)
        ),
    }
}

/// Incremental Server-Sent-Events decoder for `OpenAI`-compatible streams.
///
/// Feed raw body frames with [`SseDecoder::push`]: it buffers across pushes,
/// splits lines on LF or CRLF, drops a UTF-8 BOM at the very start of the
/// stream, ignores comment lines (llama.cpp's keep-alive ping is `":\n\n"`),
/// ignores non-`data` fields (`event:`, `id:`, `retry:`), joins multi-line
/// `data:` fields with `"\n"` per the SSE spec, and yields [`SseEvent::Done`]
/// on `data: [DONE]`.
#[derive(Debug)]
pub struct SseDecoder {
    /// Bytes of not-yet-line-terminated input.
    buf: Vec<u8>,
    /// `data:` payload accumulated for the event currently being parsed.
    data: String,
    /// Whether the event being parsed has a `data` field at all: the spec
    /// dispatches an event with an empty data (a `data` line with no value) but
    /// nothing when no `data` field was seen, so "no data" and "empty data" are
    /// not the same state.
    has_data: bool,
    /// Whether the next line is the stream's first one (only it can carry a BOM).
    first_line: bool,
}

impl Default for SseDecoder {
    fn default() -> Self {
        Self {
            buf: Vec::new(),
            data: String::new(),
            has_data: false,
            first_line: true,
        }
    }
}

impl SseDecoder {
    /// A decoder with an empty buffer.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Consume a chunk of stream bytes and return the events completed by it.
    ///
    /// An event may span pushes and one push may complete several events.
    ///
    /// # Errors
    ///
    /// [`EngineError::Failed`] when the decoder holds more than
    /// [`MAX_SSE_BUFFER`] bytes without the stream having dispatched anything:
    /// an unterminated tail (a stream that never ends a line), or an event
    /// accumulated across `data:` lines with no blank line to dispatch it. Both
    /// are broken streams, not very long events.
    pub fn push(&mut self, bytes: &[u8]) -> Result<Vec<SseEvent>, EngineError> {
        self.buf.extend_from_slice(bytes);
        let mut events = Vec::new();
        loop {
            let Some(nl) = self.buf.iter().position(|&b| b == b'\n') else {
                if self.buf.len() > MAX_SSE_BUFFER {
                    self.buf.clear();
                    return Err(bound_error("line", "without a line ending"));
                }
                break;
            };
            let raw: Vec<u8> = self.buf.drain(..=nl).collect();
            let line = String::from_utf8_lossy(&raw[..raw.len() - 1]); // drop the '\n'
            let mut line = line.strip_suffix('\r').unwrap_or(&line); // CRLF -> LF
            if self.first_line {
                self.first_line = false;
                // A stream opened with a UTF-8 BOM: the mark is an encoding
                // detail, not the first field's text.
                line = line.strip_prefix('\u{feff}').unwrap_or(line);
            }
            if line.is_empty() {
                // The blank line dispatches the accumulated event, and the
                // SSE spec dispatches nothing when no data field was seen
                // (that is what makes the ping ":\n\n" yield no event).
                if self.has_data {
                    let payload = std::mem::take(&mut self.data);
                    self.has_data = false;
                    if payload == "[DONE]" {
                        events.push(SseEvent::Done);
                    } else {
                        events.push(SseEvent::Data(payload));
                    }
                }
            } else if line.starts_with(':') {
                // A comment line (llama.cpp's keep-alive ping is ":"): ignore.
            } else {
                let (field, value) = match line.split_once(':') {
                    Some((f, v)) => (f, v.strip_prefix(' ').unwrap_or(v)),
                    None => (line, ""),
                };
                if field == "data" {
                    // The accumulated event is bounded like the line is. Every
                    // one of these lines ends, so the line bound above never
                    // sees a stream of them: without this check, `data:` lines
                    // that never dispatch (no blank line between them) grow
                    // `data` for as long as the engine keeps talking. The
                    // `has_data` term is the `'\n'` the join below adds.
                    let joined = self.data.len() + value.len() + usize::from(self.has_data);
                    if joined > MAX_SSE_BUFFER {
                        self.buf.clear();
                        self.data.clear();
                        self.has_data = false;
                        return Err(bound_error("event", "without a blank line"));
                    }
                    // A `data` line with no colon is a field with an empty
                    // value, so it counts as a data field all the same.
                    if self.has_data {
                        self.data.push('\n');
                        self.data.push_str(value);
                    } else {
                        self.has_data = true;
                        self.data = value.to_string();
                    }
                }
                // Every other field (`event`, `id`, `retry`) is ignored.
            }
        }
        Ok(events)
    }
}

// ------------------------------------------------------------ chunk events

/// One parsed SSE chunk: the step it decoded plus whatever end-of-stream
/// facts it carried.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Chunk {
    /// The step this chunk decoded (empty for a usage-only or stop chunk).
    pub delta: Delta,
    /// The finish reason, when this chunk carried one.
    pub finish: Option<FinishReason>,
    /// The usage, when this chunk carried one (`"usage": null` is none).
    pub usage: Option<Usage>,
    /// The llama.cpp `timings` object, when this chunk carried one.
    pub timings: Option<Timings>,
}

/// One thing the decoder could not map.
fn stream_error(problem: String) -> EngineError {
    EngineError::Failed {
        status: None,
        kind: KIND_STREAM.to_string(),
        message: problem,
    }
}

/// The `{"error": {...}}`-shaped object in both shapes the fixtures show:
/// llama.cpp's `{"code","message","type"}` (compact) and `vLLM`/`SGLang`'s
/// `{"object","message","type","param","code"}`. The `code` is the status
/// when it is a number, the `type` the kind, the `message` the message;
/// without a `message` string the whole object text is the message.
///
/// `status` is what the transport already knows: the HTTP status of the answer
/// an error object came in, and it is kept when the object carries no numeric
/// `code` (mid-stream there is no HTTP status, so `None`).
fn error_object(err: &Value, status: Option<u16>) -> EngineError {
    EngineError::Failed {
        status: err
            .get("code")
            .and_then(Value::as_u64)
            .and_then(|c| u16::try_from(c).ok())
            .or(status),
        kind: err
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("server_error")
            .to_string(),
        message: err
            .get("message")
            .and_then(Value::as_str)
            .map_or_else(|| err.to_string(), str::to_string),
    }
}

/// The `OpenAI` `finish_reason` word to [`FinishReason`]. Known words: `stop`,
/// `length`, `tool_calls` and the legacy `function_call`. `content_filter`
/// ends the reply, so it maps to `Stop` (the reply is what it is). A word
/// this table does not know maps to [`FinishReason::Error`].
/// [`FinishReason::Cancel`] never comes from an HTTP stream: the cancel is
/// the client side of [`forward`].
fn finish_of(word: &str) -> FinishReason {
    match word {
        "stop" | "content_filter" => FinishReason::Stop,
        "length" => FinishReason::Length,
        "tool_calls" | "function_call" => FinishReason::ToolCalls,
        _ => FinishReason::Error,
    }
}

fn as_u32(v: Option<&Value>) -> u32 {
    v.and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .unwrap_or(0)
}

/// A chunk's logprob: the JSON carries an `f64`, [`TokenLogprob`] wants the
/// `f32` the engine's own word is, so the number is read back as one.
fn as_f32(v: Option<&Value>) -> f32 {
    v.and_then(|v| serde_json::from_value::<f32>(v.clone()).ok())
        .unwrap_or(0.0)
}

/// `choices[0].logprobs` in either shape to [`TokenLogprob`]s.
///
/// Chat shape: the sampled token's id is `id` on llama.cpp (its token output is
/// `{"id","token","bytes","logprob","top_logprobs"}`,
/// `tools/server/server-task.cpp` L256-281 - the `top_logprobs` entries use the
/// same words) and `token_id` on `vLLM`; both are read, `id` first. An entry
/// with no id is skipped, because [`TokenLogprob`] wants an id and the first
/// `top_logprobs` entry is no substitute: it is the top candidate of the
/// distribution, which is the sampled token only by luck. `SGLang`'s chat
/// logprobs carry no id at all (its `ChatCompletionTokenLogprob` is `token`,
/// `bytes`, `logprob`, `top_logprobs`,
/// `python/sglang/srt/entrypoints/openai/protocol.py` L192-202), so a profile
/// that needs ids has to ask an engine that sends them.
///
/// Completions shape: `tokens`, `token_logprobs`, `top_logprobs` and
/// `text_offset` (`protocol.py` L185-189), none of them an id, so a reply that
/// adds no parallel `token_ids` array cannot say which token a logprob belongs
/// to and gives no logprobs.
fn logprobs_of(lp: &Value, out: &mut Vec<TokenLogprob>) {
    if let Some(entries) = lp.get("content").and_then(Value::as_array) {
        for e in entries {
            let Some(token) = e
                .get("id")
                .or_else(|| e.get("token_id"))
                .and_then(Value::as_u64)
                .and_then(|n| u32::try_from(n).ok())
            else {
                continue; // no id in this entry: its logprob cannot be placed
            };
            out.push(TokenLogprob {
                token,
                logprob: as_f32(e.get("logprob")),
            });
        }
    } else if let Some(ids) = lp.get("token_ids").and_then(Value::as_array) {
        let lps = lp.get("token_logprobs").and_then(Value::as_array);
        for (i, id) in ids.iter().enumerate() {
            out.push(TokenLogprob {
                token: as_u32(Some(id)),
                logprob: as_f32(lps.and_then(|l| l.get(i))),
            });
        }
    }
}

/// `usage` in the `OpenAI` shape: `prompt_tokens`, `completion_tokens` and the
/// cache hit under `prompt_tokens_details.cached_tokens`. A `null` usage
/// (every non-final chunk of these engines) is no usage.
fn usage_of(u: &Value) -> Option<Usage> {
    let o = u.as_object()?;
    Some(Usage {
        prompt_tokens: as_u32(o.get("prompt_tokens")),
        completion_tokens: as_u32(o.get("completion_tokens")),
        cached_tokens: o
            .get("prompt_tokens_details")
            .and_then(|d| d.get("cached_tokens"))
            .and_then(|c| u32::try_from(c.as_u64()?).ok())
            .unwrap_or(0),
        // IR-2: this usage JSON's reasoning count is not read here (no lane
        // maps it yet): 0 stands.
        reasoning_tokens: 0,
    })
}

/// The llama.cpp `timings` object (`prompt_ms` and `predicted_ms` among
/// others) to [`Timings`]; `vLLM` and `SGLang` send no such object.
fn timings_of(t: &Value) -> Option<Timings> {
    let o = t.as_object()?;
    Some(Timings {
        prompt_ms: o.get("prompt_ms").and_then(Value::as_f64).unwrap_or(0.0),
        generate_ms: o.get("predicted_ms").and_then(Value::as_f64).unwrap_or(0.0),
    })
}

/// Parse one SSE `data:` payload of a stream: a chat chunk
/// (`choices[0].delta`), a completions chunk (`choices[0].text`), a
/// usage/timings chunk (`"choices": []` is valid), a stop chunk, or a
/// mid-stream `{"error": {...}}` event.
///
/// # Errors
///
/// [`EngineError::Failed`] for an `{"error": ...}` object (the error's code,
/// type and message), for malformed JSON, and for a payload that is not a
/// JSON object.
pub fn parse_chunk(data: &str) -> Result<Chunk, EngineError> {
    let value: Value = serde_json::from_str(data).map_err(|e| stream_error(format!("malformed chunk JSON: {e}")))?;
    let obj = value
        .as_object()
        .ok_or_else(|| stream_error("chunk is not a JSON object".to_string()))?;
    if let Some(err) = obj.get("error") {
        return Err(error_object(err, None));
    }
    let mut chunk = Chunk::default();
    if let Some(choice) = obj.get("choices").and_then(Value::as_array).and_then(|a| a.first()) {
        if let Some(text) = choice.get("text").and_then(Value::as_str) {
            chunk.delta.content = text.to_string();
        }
        if let Some(d) = choice.get("delta") {
            if let Some(text) = d.get("content").and_then(Value::as_str) {
                chunk.delta.content = text.to_string();
            }
            // llama.cpp, `vLLM` and `SGLang` name it `reasoning_content`; accept
            // the `reasoning` name too.
            for name in ["reasoning_content", "reasoning"] {
                if let Some(r) = d.get(name).and_then(Value::as_str) {
                    chunk.delta.reasoning = r.to_string();
                    break;
                }
            }
            if let Some(calls) = d.get("tool_calls").and_then(Value::as_array) {
                for c in calls {
                    let func = c.get("function");
                    chunk.delta.tool_calls.push(ToolCallDelta {
                        index: as_u32(c.get("index")),
                        id: c.get("id").and_then(Value::as_str).map(str::to_string),
                        name: func
                            .and_then(|f| f.get("name"))
                            .and_then(Value::as_str)
                            .map(str::to_string),
                        arguments: func
                            .and_then(|f| f.get("arguments"))
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string(),
                    });
                }
            }
        }
        if let Some(lp) = choice.get("logprobs") {
            logprobs_of(lp, &mut chunk.delta.logprobs);
        }
        if let Some(word) = choice.get("finish_reason").and_then(Value::as_str) {
            chunk.finish = Some(finish_of(word));
        }
    }
    if let Some(u) = obj.get("usage") {
        chunk.usage = usage_of(u);
    }
    if let Some(t) = obj.get("timings") {
        chunk.timings = timings_of(t);
    }
    Ok(chunk)
}

/// Pass a chunk's tool-call fragments on under the [`ToolCallDelta`] contract:
/// `id` and `name` are set on the call's **first** fragment only
/// ([`ToolCallDelta`], `generate.rs` L166-178; Python `serve/api/openai.py`
/// L132-145). Some upstreams repeat them on every fragment, and a consumer
/// following the contract would then see the same call named again per piece.
///
/// `last` holds, per tool-call index (one map per stream), the `id` and `name`
/// last passed on for that index. A fragment opens a NEW call at its index
/// when nothing was sent there yet, or its `id` is set and differs from the
/// id last sent there - unless the stored id is absent and its own name is
/// absent or equal, which makes that id the current call's late id - or its
/// `id` is absent, its `name` is set and differs from a name already sent
/// there (a name-only fragment over a call that has no name yet is that
/// call's late name, below - never a new call, so the stored id survives and
/// an upstream that repeats the id after the late name repeats the call);
/// such a fragment keeps its `id` and `name`
/// and becomes the stored pair exactly as the fragment carries it: a new call
/// stores the id it brought, or none - it never inherits the id of the call
/// it replaced. An `id` or a `name` that is the empty string
/// (`"id": ""`, `"function": {"name": ""}`) is read as absent, the empty name
/// exactly like the empty id: it neither opens a call nor counts as a different
/// id or name, and it is never stored nor passed on - so a fragment that
/// repeats the call with both empty repeats it, rather than splitting it off
/// under an empty name. A first fragment with both empty is the fragment that
/// carries neither: it names nothing, and its stored pair is empty too, which
/// leaves the index free for the name that follows. Every other
/// fragment - `id` absent or equal to the stored one,
/// `name` absent or equal - repeats the current call (or carries only
/// argument text) and loses both - except one that repeats the stored id while
/// the stored name is still absent and the fragment brings a name: that name is
/// the current call's own name arriving late, so it is passed and stored and
/// only the repeated `id` is cleared; and except its mirror - one that brings
/// an id while the stored id is still absent and its name is absent or equal to
/// the stored name: that id is the current call's own id arriving late, so it
/// is passed and stored and only the repeated `name` is cleared. One shape
/// stays ambiguous and is read as a repeat: a name-only fragment whose name
/// EQUALS the one already sent at its index - the open call's name repeated
/// (an upstream that repeats the name per piece), or, index-less, the
/// name-only opener of a second call of the same function whose id comes a
/// fragment later. Python's `_call` (basalt @ 0db0a4faa `serve/monitor.py`
/// L165-182) folds it into the open slot too; reading it as a new call would
/// send the name twice for every name-repeating upstream, so the index-less
/// second call loses its name (the known index-less LOW). The test is
/// per fragment, not per field:
/// an upstream that omits `index` puts every call at index 0 (`as_u32`'s
/// default), so two different calls of the same function share index 0 and
/// name - only the id change marks the second a new call, and it keeps its
/// name too. Argument text is never touched. Pure per stream, so
/// [`parse_chunk`] stays stateless.
pub fn keep_firsts_only(last: &mut BTreeMap<u32, (Option<String>, Option<String>)>, calls: &mut [ToolCallDelta]) {
    for call in calls {
        if call.id.as_deref() == Some("") {
            call.id = None;
        }
        if call.name.as_deref() == Some("") {
            call.name = None;
        }
        let (last_id, last_name) = last.get(&call.index).cloned().unwrap_or_default();
        let late_id = last.contains_key(&call.index)
            && last_id.is_none()
            && call.id.is_some()
            && (call.name.is_none() || call.name == last_name);
        let new_call = !last.contains_key(&call.index)
            || (call.id.is_some() && call.id != last_id && !late_id)
            || (call.id.is_none() && call.name.is_some() && last_name.is_some() && call.name != last_name);
        if new_call {
            last.insert(call.index, (call.id.clone(), call.name.clone()));
        } else if last_name.is_none() && call.name.is_some() {
            last.insert(call.index, (last_id, call.name.clone()));
            call.id = None;
        } else if late_id {
            last.insert(call.index, (call.id.clone(), last_name));
            call.name = None;
        } else {
            call.id = None;
            call.name = None;
        }
    }
}

/// The most of an error body text [`http_error`] keeps.
const MAX_ERROR_TEXT: usize = 4 * 1024;

/// The engine's non-200 answer before the stream opened (llama.cpp answers a
/// first-result error with a plain HTTP error, not SSE: fixture
/// `llama_server/chat_first_error.resp`). An `OpenAI` error object in the body
/// gives its `type` and `message`; anything else gives the status and the
/// body text, truncated to 4 KiB.
///
/// The error object is the `{"error": {...}}` wrapper llama.cpp and `vLLM`
/// answer with, or the body itself when it *is* the error object: `SGLang`
/// answers a refusal with the unwrapped `{"object":"error","message","type",
/// "param","code"}` (`create_error_response`,
/// `python/sglang/srt/entrypoints/openai/serving_base.py` L200-216). The HTTP
/// status is the fallback for an object that carries no numeric `code`.
#[must_use]
pub fn http_error(status: u16, body: &[u8]) -> EngineError {
    if let Ok(value) = serde_json::from_slice::<Value>(body) {
        let wrapped = value.get("error").filter(|e| e.is_object());
        let unwrapped = value
            .get("object")
            .filter(|o| o.as_str() == Some("error"))
            .map(|_| &value);
        if let Some(err) = wrapped.or(unwrapped) {
            return error_object(err, Some(status));
        }
    }
    let mut text = String::from_utf8_lossy(&body[..std::cmp::min(body.len(), MAX_ERROR_TEXT)]).into_owned();
    if body.len() > MAX_ERROR_TEXT {
        text.push_str("... (truncated)");
    }
    EngineError::Failed {
        status: Some(status),
        kind: "http_error".to_string(),
        message: format!("the engine answered HTTP {status}: {text}"),
    }
}

// ---------------------------------------------------------------- request

fn put(body: &mut Map<String, Value>, key: &str, value: Value) {
    body.insert(key.to_string(), value);
}

/// A sampling number the engines can use. A NaN or an infinity serialises to
/// JSON `null` (`serde_json`'s rule for a non-finite float), which the engines
/// reject or misread as "the default is `null`", so it is left out as though it
/// were not set at all.
fn put_finite(body: &mut Map<String, Value>, key: &str, value: Option<f64>) {
    if let Some(v) = value.filter(|v| v.is_finite()) {
        put(body, key, json!(v));
    }
}

/// Every `Some` sampling field under its `OpenAI`/llama.cpp name. `logit_bias`
/// is the `{"<token id>": bias}` object. A non-finite number is left out
/// ([`put_finite`]).
fn put_sampling(body: &mut Map<String, Value>, s: &Sampling) {
    put_finite(body, "temperature", s.temperature);
    put_finite(body, "top_p", s.top_p);
    if let Some(v) = s.top_k {
        put(body, "top_k", json!(v));
    }
    put_finite(body, "min_p", s.min_p);
    if let Some(v) = s.repeat_penalty.filter(|v| v.is_finite()) {
        // Two names for one thing, and every engine reads only its own:
        // llama.cpp has `repeat_penalty` (`tools/server/server-schema.cpp`
        // L131-133), `SGLang` (`.../openai/protocol.py` L427, L1100) and `vLLM`
        // have `repetition_penalty`, so both go with the same value.
        put(body, "repeat_penalty", json!(v));
        put(body, "repetition_penalty", json!(v));
    }
    put_finite(body, "presence_penalty", s.presence_penalty);
    put_finite(body, "frequency_penalty", s.frequency_penalty);
    if let Some(v) = s.seed {
        put(body, "seed", json!(v));
    }
    let mut bias = Map::new();
    for (token, v) in &s.logit_bias {
        if v.is_finite() {
            bias.insert(token.to_string(), json!(v));
        }
    }
    if !bias.is_empty() {
        put(body, "logit_bias", Value::Object(bias));
    }
}

/// One message in the `OpenAI` shape: the role word; `content` as a string
/// when it is one text part (or one document part, whose frame is its text),
/// else the `{"type":"text"}` / `{"type":"image_url"}` / `{"type":"video_url"}`
/// array; the tool words when present.
fn message_json(m: &ChatMessage) -> Value {
    let role = match m.role {
        Role::System => "system",
        Role::Developer => "developer",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    };
    let one_text = if m.content.len() == 1 {
        match &m.content[0] {
            ContentPart::Text(t) => Some(json!(t)),
            // A document goes to the child as its text: the `<document>` frame
            // the render expands it into (TR2, generate.rs `document_frame`).
            ContentPart::Document { name, text } => Some(json!(document_frame(name, text))),
            ContentPart::Image { .. } | ContentPart::Video { .. } => None,
        }
    } else {
        None
    };
    let content = one_text.unwrap_or_else(|| {
        Value::Array(
            m.content
                .iter()
                .map(|p| match p {
                    ContentPart::Text(t) => json!({"type": "text", "text": t}),
                    // as the one-text arm above: the document's frame, a text item
                    ContentPart::Document { name, text } => {
                        json!({"type": "text", "text": document_frame(name, text)})
                    }
                    ContentPart::Image { url } => {
                        json!({"type": "image_url", "image_url": {"url": url}})
                    }
                    // options forwarding to a child: lane B/C's decision (IR-13 follow-up)
                    ContentPart::Video { url, .. } => {
                        json!({"type": "video_url", "video_url": {"url": url}})
                    }
                })
                .collect(),
        )
    });
    let mut obj = Map::new();
    put(&mut obj, "role", json!(role));
    put(&mut obj, "content", content);
    if !m.tool_calls.is_empty() {
        put(
            &mut obj,
            "tool_calls",
            Value::Array(
                m.tool_calls
                    .iter()
                    .map(|c| {
                        json!({"id": c.id, "type": "function",
                               "function": {"name": c.name, "arguments": c.arguments}})
                    })
                    .collect(),
            ),
        );
    }
    if let Some(id) = &m.tool_call_id {
        put(&mut obj, "tool_call_id", json!(id));
    }
    if let Some(name) = &m.name {
        put(&mut obj, "name", json!(name));
    }
    Value::Object(obj)
}

/// One tool in the `OpenAI` function shape.
///
/// # Errors
///
/// [`EngineError::Failed`] naming the tool when its `parameters_json` is not
/// valid JSON: a caller that built a [`ToolSpec`] with schema text that is
/// not valid JSON has a bug, and refusing the whole request says so.
fn tool_json(t: &ToolSpec) -> Result<Value, EngineError> {
    let parameters: Value = serde_json::from_str(&t.parameters_json).map_err(|e| EngineError::Failed {
        // The request's own fault, not the engine's: Python's `request_err`
        // ValueError (`serve/engine/process.py` 200-209), which `do_POST`
        // answers 400 with its words (`serve/handler.py` 863-867).
        status: Some(400),
        kind: "invalid_request_error".to_string(),
        message: format!("tool {:?} has a parameters_json that is not valid JSON: {e}", t.name),
    })?;
    let mut func = Map::new();
    put(&mut func, "name", json!(t.name));
    if let Some(d) = &t.description {
        put(&mut func, "description", json!(d));
    }
    put(&mut func, "parameters", parameters);
    Ok(json!({"type": "function", "function": func}))
}

/// The path and JSON body for one request: `Prompt::Messages` goes to
/// `/v1/chat/completions`, `Prompt::Text` and `Prompt::Tokens` (a JSON array
/// of ints) to `/v1/completions`. Always `"stream": true` and
/// `"stream_options": {"include_usage": true}`; the cap is `max_tokens` and is
/// omitted when `max_new` is 0 (no cap); every `Some` sampling field, `stop`
/// (omitted when empty), the logprob ask
/// (`logprobs: true` + `top_logprobs: n` for chat, `logprobs: n` for
/// completions), the tools and the tool choice follow; `tool_choice` is one of
/// the three words the engines understand, so a [`ToolChoice::Named`] sends
/// `"required"` with only that tool in `tools` (and is refused when the request
/// does not offer it).
///
/// `response_format` is forwarded; the caps gate has already refused it on a
/// profile without structured output. `grammar`, `reasoning` and `session`
/// are engine extensions, not `OpenAI` protocol, and are NOT sent here: the
/// per-engine profiles add them (task LB1).
///
/// # Errors
///
/// [`EngineError::Failed`] when a tool's `parameters_json` is not valid JSON
/// ([`tool_json`]).
pub fn child_chat_body(model: &str, req: &GenRequest) -> Result<(&'static str, String), EngineError> {
    let mut body = Map::new();
    put(&mut body, "model", json!(model));
    let chat = matches!(req.input, Prompt::Messages(_));
    match &req.input {
        Prompt::Text(t) => put(&mut body, "prompt", json!(t)),
        Prompt::Messages(msgs) => put(
            &mut body,
            "messages",
            Value::Array(msgs.iter().map(message_json).collect()),
        ),
        Prompt::Tokens(ids) => put(
            &mut body,
            "prompt",
            Value::Array(ids.iter().map(|id| json!(id)).collect()),
        ),
    }
    // `max_new == 0` is "no cap" (the rest of the context, `GenRequest`), and
    // sending it would be a lie: llama.cpp reads `max_tokens: 0` as
    // `n_predict: 0`, "no tokens will be generated" (its request schema,
    // `tools/server/server-schema.cpp` L45-49, applied at
    // `tools/server/server-context.cpp` L2099-2100), and `SGLang`/`vLLM`
    // reject a 0 cap outright, so the word is simply omitted and every engine
    // answers up to its own limit.
    if req.max_new > 0 {
        put(&mut body, "max_tokens", json!(req.max_new));
    }
    put_sampling(&mut body, &req.sampling);
    if !req.stop.is_empty() {
        put(
            &mut body,
            "stop",
            Value::Array(req.stop.iter().map(|s| json!(s)).collect()),
        );
    }
    if let Some(n) = req.logprobs {
        if chat {
            put(&mut body, "logprobs", json!(true));
            put(&mut body, "top_logprobs", json!(n));
        } else {
            put(&mut body, "logprobs", json!(n));
        }
    }
    if let Some(format) = &req.response_format {
        put(&mut body, "response_format", forwarded_response_format(format));
    }
    // A named tool cannot be asked for by name: llama.cpp understands only the
    // words "auto", "none" and "required" and throws on any other string
    // (`common/chat.cpp` L322-334), whose callers then fall back to auto, so
    // the object form is answered with auto. The generic and valid-on-every-
    // engine way is "required" with the tool list reduced to that one tool.
    let wanted: Vec<&ToolSpec> = match &req.tool_choice {
        ToolChoice::Named(name) => req.tools.iter().filter(|t| &t.name == name).collect(),
        ToolChoice::Auto | ToolChoice::None | ToolChoice::Required => req.tools.iter().collect(),
    };
    if let ToolChoice::Named(name) = &req.tool_choice {
        if wanted.is_empty() {
            return Err(EngineError::Failed {
                // A tool the request never offered: the same `request_err`
                // ValueError, answered 400 (`serve/engine/process.py`
                // 200-209, `serve/handler.py` 863-867).
                status: Some(400),
                kind: "invalid_request_error".to_string(),
                message: format!("the request chooses the tool {name:?}, which it does not offer"),
            });
        }
    }
    if !wanted.is_empty() {
        let mut tools = Vec::with_capacity(wanted.len());
        for t in &wanted {
            tools.push(tool_json(t)?);
        }
        put(&mut body, "tools", Value::Array(tools));
        match &req.tool_choice {
            ToolChoice::Auto => put(&mut body, "tool_choice", json!("auto")),
            ToolChoice::None => put(&mut body, "tool_choice", json!("none")),
            ToolChoice::Required | ToolChoice::Named(_) => put(&mut body, "tool_choice", json!("required")),
        }
    }
    put(&mut body, "stream", json!(true));
    put(&mut body, "stream_options", json!({"include_usage": true}));
    let path = if chat {
        "/v1/chat/completions"
    } else {
        "/v1/completions"
    };
    Ok((path, Value::Object(body).to_string()))
}

fn forwarded_response_format(format: &Value) -> Value {
    let mut format = format.clone();
    if format.get("type").and_then(Value::as_str) == Some("json_schema") {
        if let Some(schema) = format.get_mut("json_schema").and_then(Value::as_object_mut) {
            schema.entry("name").or_insert_with(|| json!("response"));
        }
    }
    format
}

// ---------------------------------------------------------------- forward

/// How often [`forward`] looks for the consumer's cancel: one
/// [`tokio::time::interval`] per wait, so a stream that answers faster than
/// this period cannot keep the check from ever running.
const CANCEL_POLL: Duration = Duration::from_millis(50);

/// The most of an error body [`forward`] reads.
const MAX_ERROR_BODY: usize = 1024 * 1024;

/// Reports [`Producer::end`] once when the `forward` body returns, whatever
/// the way out was.
struct EndOnDrop(Producer);

impl EndOnDrop {
    /// The guarded writer, borrowed exclusively: a `Producer` is `!Sync`
    /// (IR-11b), so the borrow that lives across the stream's awaits must be
    /// `&mut Producer` - which is `Send` - and never `&Producer`.
    fn writer(&mut self) -> &mut Producer {
        &mut self.0
    }
}

impl Drop for EndOnDrop {
    fn drop(&mut self) {
        self.0.end();
    }
}

/// Aborts the connection driver task when the `forward` body returns: the
/// engine loses the connection exactly when this request is over.
struct AbortOnDrop(tokio::task::JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// The error a transport failure that ended before the engine answered anything
/// becomes: [`EngineError::Failed`], never [`EngineError::Died`].
///
/// The HTTP layer alone cannot tell a dead process from a broken connection,
/// and the process supervisor - which reaps the child on its own tick and
/// publishes its exit - is what reports a death, with the exit that caused it.
/// An engine may also be alive and simply not answering yet: `probe.rs` maps
/// these very refusals and breaks to a `Failed` for that reason, `vLLM` and
/// `SGLang` binding their port only once the model is loaded among them. A
/// `Died` here would read to the router as an engine to restart
/// (`router/actor/backend.rs` `map_engine_error`) when the engine may be fine.
fn transport(note: String) -> EngineError {
    EngineError::Failed {
        status: None,
        kind: KIND_TRANSPORT.to_string(),
        message: note,
    }
}

/// How the wait for the engine's answer head stopped before the head arrived.
#[derive(Debug, Clone, Copy)]
enum HeadStop {
    /// The `head` bound ran out.
    TimedOut,
    /// The consumer cancelled.
    Cancelled,
}

/// Await one step of opening the engine's answer - the TCP connect, the HTTP
/// handshake or `send_request` - under the shared `head` deadline and the
/// consumer's cancel, checked on every [`CANCEL_POLL`] tick.
///
/// This wait is not free: llama.cpp sends no response headers until it has
/// processed the whole prompt (its stream route awaits the first result before
/// it starts the stream, `tools/server/server-context.cpp` L5474-5489), so a
/// long prefill, a queue in front of this request, or an engine that stopped
/// answering is all spent here. Without a bound such a request hangs forever
/// and cannot even be cancelled, so every step runs the cancel check too.
async fn under_head<T>(
    step: impl std::future::Future<Output = T>,
    producer: &mut Producer,
    head_deadline: tokio::time::Instant,
) -> Result<T, HeadStop> {
    tokio::pin!(step);
    let mut tick = tokio::time::interval(CANCEL_POLL);
    loop {
        tokio::select! {
            biased;
            value = &mut step => return Ok(value),
            () = tokio::time::sleep_until(head_deadline) => return Err(HeadStop::TimedOut),
            _ = tick.tick() => {
                if producer.cancelled() {
                    return Err(HeadStop::Cancelled);
                }
            }
        }
    }
}

/// Report the way out of [`forward`] when the wait for the head stopped early:
/// the bound is the caller's `first_token` timeout, and a cancel is a `Cancel`
/// end (the consumer asked for it, and the drop of the connection is the
/// engine's own cancel).
fn head_stopped(producer: &Producer, stop: HeadStop, head: Duration) {
    match stop {
        HeadStop::TimedOut => producer.error(EngineError::TimedOut {
            op: "first_token",
            after_s: head.as_secs(),
        }),
        HeadStop::Cancelled => producer.done_simple(FinishReason::Cancel),
    }
}

/// POST one request to one engine address and stream the reply into
/// `producer`: one deltas, then one terminal event.
///
/// One hyper HTTP/1.1 client connection: the connection driver runs as a
/// spawned task that is aborted when this returns, so every return path
/// drops the connection - that drop is the cancel the engine sees. Every
/// path reports its end with exactly one [`Producer::end`] (a guard) and
/// calls [`Producer::done`] or [`Producer::error`] at most once before it.
///
/// `stall` bounds the **frames** of a reply once it has dispatched one: a read
/// that produces no frame for `stall` gives [`EngineError::TimedOut`] with
/// `op: "stream"`. A comment - llama.cpp's keep-alive ping is `":\n\n"` - counts
/// as liveness for it, so an engine that pings while it holds back a tool
/// argument is not cut for the pings, and a reply that keeps dispatching events
/// is never timed out however long it takes. What a ping run *is* bounded by is
/// `head`, below. The non-200 error body read stays a per-frame bound of `stall`,
/// as it was. Between frames the consumer's cancel is checked every
/// [`CANCEL_POLL`] and returns at once.
///
/// `head` bounds the whole wait until the response headers arrive - connect,
/// handshake and the request send together - because that is where a long
/// prefill or an engine that stopped answering is spent ([`under_head`]); a
/// long prefill legitimately takes minutes, so the caller passes the bound.
/// Running out gives [`EngineError::TimedOut`] with `op: "first_token"`, and a
/// cancel during the wait returns at once. Its deadline is also the bound of the
/// stream's **first** dispatched event: the two are one `FIRST_TOKEN_S` budget
/// for "the engine's first word", so a prefill that ate most of it leaves the
/// body little of it and an engine that never dispatches anything is ended by
/// this bound too. After that first event the same figure caps a run of frames
/// that dispatch nothing: `head` past the last dispatched event ends the stream
/// with `op: "stream"` and those seconds, so an engine that pings forever and
/// never dispatches is ended by the first-token budget rather than held for as
/// long as it keeps the connection warm.
///
/// Error choice: nothing before the engine answers is a death. A connection
/// that cannot be opened, or that breaks before a response head arrives, is
/// [`EngineError::Failed`] with [`KIND_TRANSPORT`], because the HTTP layer
/// alone cannot tell a dead process from a broken connection and the process
/// supervisor, not this client, decides whether the engine died - it reaps the
/// child on its own tick and publishes the exit. An engine may also be alive
/// and not answering yet (`probe.rs`: `vLLM` and `SGLang` bind their port only
/// once the model is loaded), so a `Died` here would have the router restart an
/// engine that is fine. The same reason makes a 200 stream that ends or breaks
/// before `data: [DONE]` an [`EngineError::Failed`] ("the stream ended before it
/// finished"). The fixtures' ok streams all end with `[DONE]`; only a
/// llama.cpp mid-stream error ends without it, and that path already errored,
/// so a stream that carried a `finish_reason` and then hit EOF or a broken
/// connection is ended as done anyway. The choice stays this client's until
/// the caller maps it: [`forward_with_death`] runs the terminal error through
/// a `death` function, so the caller that holds the supervisor's exit
/// (`openai_child::backend`) may turn a `transport` or `stream` failure into
/// `Died` once the process is seen to be gone — this file itself never
/// claims a death.
pub async fn forward(
    addr: SocketAddr,
    model: &str,
    req: &GenRequest,
    producer: Producer,
    stall: Duration,
    head: Duration,
) {
    forward_with_death(addr, model, req, producer, stall, head, |e| async move { e }).await;
}

/// Report the stream's one terminal error through the caller's death map:
/// the map guards its `FnOnce` through the `Option`, so the first report —
/// and only it, every report point early-returns — is the one it runs on.
async fn report_terminal<F, Fut>(death: &mut Option<F>, producer: &mut Producer, e: EngineError)
where
    F: FnOnce(EngineError) -> Fut,
    Fut: Future<Output = EngineError>,
{
    let mapped = match death.take() {
        Some(d) => d(e).await,
        None => e,
    };
    producer.error(mapped);
}

/// [`forward`], with the caller's death map: the one terminal error the
/// stream reports — the failures before the head (connect, handshake, send,
/// building the request), the non-200 answer and everything the body loop
/// ends with — first runs through `death` (the head deadline's own
/// `TimedOut` from [`head_stopped`] is reported as it is), so the caller that
/// holds the supervisor's exit ([`super::backend`] `error_or_death`) can
/// turn a `transport` or `stream` `Failed`, or a `TimedOut`, into the `Died`
/// the process actually left behind. `forward` is this with the identity
/// map, so its behaviour is byte for byte unchanged.
pub async fn forward_with_death<F, Fut>(
    addr: SocketAddr,
    model: &str,
    req: &GenRequest,
    producer: Producer,
    stall: Duration,
    head: Duration,
    death: F,
) where
    F: FnOnce(EngineError) -> Fut,
    Fut: Future<Output = EngineError>,
{
    let mut end = EndOnDrop(producer);
    let mut death = Some(death);
    let (path, body) = match child_chat_body(model, req) {
        Ok(v) => v,
        Err(e) => return report_terminal(&mut death, end.writer(), e).await,
    };
    let head_deadline = tokio::time::Instant::now() + head;
    let stream = match under_head(TcpStream::connect(addr), end.writer(), head_deadline).await {
        Err(stop) => return head_stopped(&end.0, stop, head),
        Ok(Ok(s)) => s,
        Ok(Err(e)) => {
            let e = transport(format!("could not reach the engine at {addr}: {e}"));
            return report_terminal(&mut death, end.writer(), e).await;
        }
    };
    let (mut sender, conn) = match under_head(handshake(TokioIo::new(stream)), end.writer(), head_deadline).await {
        Err(stop) => return head_stopped(&end.0, stop, head),
        Ok(Ok(v)) => v,
        Ok(Err(e)) => {
            let e = transport(format!("the engine broke the HTTP handshake: {e}"));
            return report_terminal(&mut death, end.writer(), e).await;
        }
    };
    let _driver = AbortOnDrop(tokio::spawn(async move {
        let _ = conn.await;
    }));
    let request = match Request::builder()
        .method(Method::POST)
        .uri(path)
        .header(HOST, addr.to_string())
        .header(CONTENT_TYPE, "application/json")
        .header(ACCEPT, "text/event-stream")
        .body(Full::new(Bytes::from(body)))
    {
        Ok(r) => r,
        Err(e) => {
            let e = stream_error(format!("cannot build the request: {e}"));
            return report_terminal(&mut death, end.writer(), e).await;
        }
    };
    let resp = match under_head(sender.send_request(request), end.writer(), head_deadline).await {
        Err(stop) => return head_stopped(&end.0, stop, head),
        Ok(Ok(r)) => r,
        Ok(Err(e)) => {
            let e = transport(format!("the engine broke the connection: {e}"));
            return report_terminal(&mut death, end.writer(), e).await;
        }
    };
    let status = resp.status().as_u16();
    let resp_body = resp.into_body();
    if status != 200 {
        // The error body is drained under the consumer's cancel exactly as a
        // 200 stream is: without the check a cancel waits out the whole stall
        // bound on a body that may never come, and holds the turn.
        let drain = tokio::time::timeout(stall, Limited::new(resp_body, MAX_ERROR_BODY).collect());
        tokio::pin!(drain);
        let mut cancel_tick = tokio::time::interval(CANCEL_POLL);
        let bytes = loop {
            tokio::select! {
                done = &mut drain => {
                    break match done {
                        Ok(Ok(collected)) => collected.to_bytes(),
                        Ok(Err(_)) | Err(_) => Bytes::new(),
                    };
                }
                _ = cancel_tick.tick() => {
                    if end.0.cancelled() {
                        // The consumer asked for the end: report it, then drop
                        // the connection, which is the engine's cancel.
                        end.0.done_simple(FinishReason::Cancel);
                        return;
                    }
                }
            }
        };
        return report_terminal(&mut death, end.writer(), http_error(status, &bytes)).await;
    }
    stream_body(
        resp_body,
        end.writer(),
        StreamBound {
            until_first: head_deadline,
            first: head,
            between: stall,
        },
        &mut death,
    )
    .await;
}

/// The bounds a stream body is read under: when the engine's first dispatched
/// event is owed, how far apart any two frames of it may be, and how long a run
/// of frames that dispatch nothing may last.
///
/// Both are [`crate::bounds`] figures the caller passes - `FIRST_TOKEN_S` as
/// `head` and `STREAM_STALL_S` as `stall` - and a test shortens them through
/// [`forward`]'s own parameters or [`crate::openai_child::backend::LifeBounds`].
#[derive(Clone, Copy)]
struct StreamBound {
    /// The deadline of the stream's first dispatched event: the request's head
    /// deadline, so the connect, the handshake, the send and the prefill spend
    /// one `FIRST_TOKEN_S` budget between them instead of each having its own.
    until_first: tokio::time::Instant,
    /// `FIRST_TOKEN_S`: the whole seconds the first bound reports when it runs
    /// out before any event was dispatched, and - after one has - the length of
    /// the cap on a run of frames that dispatch nothing.
    first: Duration,
    /// `STREAM_STALL_S`: the bound between two frames, once an event has been
    /// dispatched.
    between: Duration,
}

/// The `TimedOut` a body wait names when it runs out: which bound it was —
/// the first-token deadline (`first_token`), the gap between two frames, or
/// the ping-only cap (`stream`, from the last dispatched event) — as `op`,
/// and that bound's own seconds as `after_s`.
fn expired_bound(dispatched: bool, capped: bool, bound: &StreamBound) -> (&'static str, u64) {
    if !dispatched {
        ("first_token", bound.first.as_secs())
    } else if capped {
        ("stream", bound.first.as_secs())
    } else {
        ("stream", bound.between.as_secs())
    }
}

/// Decode one 200 `text/event-stream` body into `producer`: the deltas in
/// order, then `Done` on `data: [DONE]` (or at a clean EOF after a
/// `finish_reason`), then the error that ended it — through the caller's
/// death map of [`forward_with_death`] (`death`), so an early end or a stall
/// that the supervisor confirms with the process's exit reaches the consumer
/// as `Died`.
///
/// Two bounds run under the body, and which one ends it says what the engine did.
///
/// The **gap** (`STREAM_STALL_S`) bounds frames, not events: once an event has
/// been dispatched, any frame restarts it. A comment - llama.cpp's `":\n\n"`
/// keep-alive, which the server writes while it holds back a long tool argument
/// it is still parsing - and the bytes of a line still arriving both count,
/// because the connection answered. So a reply that keeps dispatching is never
/// timed out however long it runs, and neither is one whose engine pings while it
/// thinks.
///
/// The **ping-only cap** (`FIRST_TOKEN_S`) bounds a run of frames that dispatch
/// nothing: it is measured from the last dispatched event and only a dispatched
/// event moves it, so an engine that pings forever and sends nothing is still
/// ended - with `op: "stream"` and that bound's own seconds named - after one
/// first-token budget of pings instead of holding the turn for as long as it
/// keeps the connection warm.
///
/// Until the first event the gap does not run at all: the wait is
/// [`StreamBound::until_first`], the request's own head deadline, so a ping never
/// counts there and the first-token bound is the one that applies. The deadline is
/// not restarted by a cancel tick (that would make the bound unbounded on a busy
/// poll); between frames the consumer's cancel is still checked on every
/// [`CANCEL_POLL`] tick of one [`tokio::time::interval`] (a sleep restarted per
/// frame would never elapse on a stream that answers faster than the poll
/// period), and a cancel - like a delta the consumer's full channel refused -
/// ends the request with [`FinishReason::Cancel`].
async fn stream_body<F, Fut>(
    mut resp_body: hyper::body::Incoming,
    producer: &mut Producer,
    bound: StreamBound,
    death: &mut Option<F>,
) where
    F: FnOnce(EngineError) -> Fut,
    Fut: Future<Output = EngineError>,
{
    let mut decoder = SseDecoder::new();
    // The id and name last passed on for each tool-call index: this stream's
    // state for [`keep_firsts_only`].
    let mut seen_tool_calls: BTreeMap<u32, (Option<String>, Option<String>)> = BTreeMap::new();
    let mut finish: Option<FinishReason> = None;
    let mut usage: Option<Usage> = None;
    let mut timings: Option<Timings> = None;
    // The wait this body is under: the first dispatched event's deadline until
    // the engine dispatches one, the gap between two frames after it, and - from
    // that first event on - the cap on a run of frames that dispatch nothing.
    let mut deadline = bound.until_first;
    let mut dispatched = false;
    // The ping-only cap: `bound.first` past the last dispatched event, and only a
    // dispatched event moves it. `None` until the first one, so a ping run before
    // the first event is under [`StreamBound::until_first`] alone.
    let mut ping_only: Option<tokio::time::Instant> = None;
    let mut cancel_tick = tokio::time::interval(CANCEL_POLL);
    loop {
        // Whichever of the two is nearer is the one this wait runs under, and
        // which one it is says what the engine did when it runs out.
        let (wait, capped) = match ping_only {
            Some(cap) if cap <= deadline => (cap, true),
            _ => (deadline, false),
        };
        let frame = tokio::select! {
            r = tokio::time::timeout_at(wait, BodyExt::frame(&mut resp_body)) => {
                match r {
                    Err(_) => {
                        // Which bound ran out says what the engine did: nothing at
                        // all, nothing since its last event, or a run of pings with
                        // no event in it for the whole first-token budget.
                        let (op, after_s) = expired_bound(dispatched, capped, &bound);
                        report_terminal(death, producer, EngineError::TimedOut { op, after_s }).await;
                        return;
                    }
                    Ok(None) => break,
                    Ok(Some(Err(_))) => {
                        // The 200 stream broke: end it like an early EOF.
                        break;
                    }
                    Ok(Some(Ok(f))) => f,
                }
            }
            _ = cancel_tick.tick() => {
                if producer.cancelled() {
                    // The consumer asked for the end: report it, then drop the
                    // connection, which is the engine's cancel.
                    producer.done_simple(FinishReason::Cancel);
                    return;
                }
                continue;
            }
        };
        let data: Bytes = match frame.into_data() {
            Ok(d) => d,
            Err(_) => continue, // a trailers frame carries no event data
        };
        let events = match decoder.push(&data) {
            Ok(e) => e,
            Err(e) => return report_terminal(death, producer, e).await,
        };
        // A frame is liveness for the gap once an event has come: the connection
        // answered, so the gap between two frames restarts on it whether or not it
        // carried an event - a comment (llama.cpp's `":\n\n"` keep-alive) and the
        // bytes of a line still arriving both land here. It is **not** progress:
        // the ping-only cap does not move on it, and that is what ends an engine
        // that keeps the connection warm and dispatches nothing.
        if dispatched {
            deadline = tokio::time::Instant::now() + bound.between;
        }
        for event in events {
            match event {
                SseEvent::Data(data) => {
                    // The engine dispatched an event: from here the gap between two
                    // frames is the bound, the first one has come, and the run of
                    // pings since the last event starts again under the cap.
                    let now = tokio::time::Instant::now();
                    deadline = now + bound.between;
                    ping_only = Some(now + bound.first);
                    dispatched = true;
                    match parse_chunk(&data) {
                        Err(e) => return report_terminal(death, producer, e).await,
                        Ok(mut chunk) => {
                            // The `ToolCallDelta` contract: `id` and `name` ride each
                            // call's first fragment only, whatever the upstream sent.
                            keep_firsts_only(&mut seen_tool_calls, &mut chunk.delta.tool_calls);
                            let empty = chunk.delta.content.is_empty()
                                && chunk.delta.reasoning.is_empty()
                                && chunk.delta.tool_calls.is_empty()
                                && chunk.delta.logprobs.is_empty();
                            if !empty && producer.delta(&chunk.delta).is_err() {
                                // The consumer went away, or the channel filled and
                                // was cancelled as too slow: the request is over,
                                // and `Cancel` is how the engine side ends it.
                                producer.done_simple(FinishReason::Cancel);
                                return;
                            }
                            if let Some(f) = chunk.finish {
                                finish = Some(f);
                            }
                            if let Some(u) = chunk.usage {
                                usage = Some(u);
                            }
                            if let Some(t) = chunk.timings {
                                timings = Some(t);
                            }
                        }
                    }
                }
                SseEvent::Done => {
                    return producer.done(
                        finish.unwrap_or(FinishReason::Stop),
                        usage.unwrap_or_default(),
                        timings.unwrap_or_default(),
                    );
                }
            }
        }
    }
    if let Some(f) = finish {
        return producer.done(f, usage.unwrap_or_default(), timings.unwrap_or_default());
    }
    report_terminal(
        death,
        producer,
        stream_error("the stream ended before it finished".to_string()),
    )
    .await;
}
