//! `POST /v1/chat/completions`: the generation surface (task 6b-2).
//!
//! The route is the Python's `_openai` (`serve/handler.py` 1036-1083) with the
//! engine call replaced by the router's grant: the gates, the body, the model
//! name, then a `Join` on a turn drawn from [`RouterHandle::ids`], and on the
//! grant a generation on that replica's engine under the lease the core's
//! generation gives (`docs/design.md` §3.2: "The handler submits the request to
//! that replica's engine session with the lease").
//!
//! Two rules the Python gets from its one thread and one socket, and this has
//! to earn:
//!
//! * **the turn ends when the engine says so**, not when the handler drops
//!   ([`GenStream::wait_ended`] before
//!   [`RouterHandle::request_ended`]); a client that leaves cancels the request
//!   and then waits for the engine to release it, exactly as Python's
//!   `finally` does;
//! * **every await is bounded** (`docs/design.md` §3.1): the grant, the engine
//!   call and each step of the stream.
//!
//! The `OpenAI` translation is `flowtilla-api`'s - [`flowtilla_api::openai`] for
//! the request's fields, the prompt and the answer and SSE shapes,
//! [`flowtilla_api::errors`] for the outcome and error mapping (closing task
//! C3). What is left here is the HTTP around it: the gates, the request's own
//! reading of its body, the status line and the shapes of the answer. The turn
//! they drive - the join, the grant, the body read under the payload cap and
//! the socket deadline, the stream's channel and its write stall - is
//! [`super::turn`]'s, shared with the generation routes that come, and this
//! route hands it a [`ChatFormat`]. The bodies still built here are
//! hand-built, as [`super::body`]'s are, so the key order is the Python's.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::response::Response;
use flowtilla_api::affinity::{pin_session, pool_prefix, session_digest, session_key};
use flowtilla_api::openai::request::{
    chat_request, messages_of, stream_options_include_usage, truthy, unknown_model_body,
};
use flowtilla_api::openai::response::{completion_body, completion_id, openai_finish, usage_json, Collected};
use flowtilla_api::openai::sse::{chunk, finish_chunk, usage_chunk};
use flowtilla_engine::generate::{Delta, FinishReason, LogprobEntry, LpChannel, Usage};
use flowtilla_engine::logprob_json::part_json;
use flowtilla_router::api::TurnId;
use serde_json::Value;

use super::body::{err_body, json_response, q};
use super::error_map;
use super::gates::api_gates;
use super::turn::{
    collect_response, generate, header_pairs, json_chat_body, monitor_begin, monitor_error_response, py_str,
    sse_response, Ask, Cause, Format, Meta, TrackedAsk,
};
use super::{await_generation_name, shown_model, Shared};

mod written;

/// POST /v1/chat/completions. Python: `serve/handler.py` 1036-1083 `_openai`.
pub(crate) async fn chat_completions(State(shared): State<Shared>, req: Request) -> Response {
    let (ask, include_usage, streamed) = match admit(&shared, req).await {
        Ok(asked) => asked,
        Err(answer) => return answer,
    };
    // The shapes this route's turn is answered with, from what the body asked
    // for; the turn itself is `super::turn`'s. `_died`'s restart hint rides the
    // death only while the router runs, so the format reads `stopping` off the
    // handle each time it words an error (messages.rs 92).
    let handle = shared.handle.clone();
    let format: Arc<dyn Format> = Arc::new(ChatFormat {
        include_usage,
        want_lp: ask.gen_request.logprobs.is_some(),
        stopping: Arc::new(move || handle.stopping()),
    });
    if streamed {
        // A streamed answer commits its SSE headers after one queue beat at
        // the latest (`serve/handler.py` 353-363): a request the join or the
        // load refuses inside that beat gets its real status, and only one
        // still waiting when the beat runs out gets headers, the queue's
        // keep-alive beat, and refusals that come after riding the stream.
        sse_response(shared, ask, format).await
    } else {
        match generate(&shared, ask, &*format).await {
            Ok((answer, guard)) => collect_response(answer, guard, &*format).await,
            Err(answer) => answer,
        }
    }
}

/// Everything before the engine is asked: the gates, the body, the model name
/// and the session key. `Err` is the answer to send instead. The `Ok` is what
/// the turn machinery joins and generates with, and what this route's format
/// writes with: `stream_options.include_usage` and whether the reply is
/// streamed.
async fn admit(shared: &Shared, req: Request) -> Result<(Ask, bool, bool), Response> {
    let path = req.uri().path().to_string();
    let (parts, body) = req.into_parts();
    // MV1b slice 1: the connection's peer and headers, read before the body
    // moves; the per-request image access is stamped on the request below
    // (`serve/handler.py` 320-323 `_image_access` reads the handler's own
    // connection).
    let connection = super::turn::Connection::of(&parts);
    api_gates(shared, &path, &parts.headers)?;
    let headers = header_pairs(&parts.headers);
    let req = Request::from_parts(parts, body);
    let fields = json_chat_body(req, shared.cfg.max_payload).await?;
    // Python reads `stream` as truthiness, not as a strict bool:
    // `serve/handler.py` 1053 `bool(req.get("stream"))` and 1061
    // `if not req.get("stream")` make `1`, `"true"`, even `"false"` and a
    // non-empty list a request for SSE.
    let streamed = fields.get("stream").is_some_and(truthy);
    let model = match fields.get("model") {
        // The generation routes resolve through the single-model fallback
        // (`serve/handler.py` 806-810): a one-model server serves an unknown
        // name with its one model, and the reply names the served model.
        Some(Value::String(name)) => await_generation_name(shared, name)
            .await
            .map_err(|answer| unknown_model_404(name, answer))?,
        // A name that is neither a string nor null resolves to nothing
        // (`serve/router.py:737-746`), and the single-model fallback is
        // `isinstance(requested, str)` only (`serve/handler.py:806`), so even a
        // one-model server answers the 404 naming it the way Python's `str()`
        // puts it (`serve/handler.py:1059-1070`). It never reaches
        // `await_generation_name`, so a model named "5" does not serve `"model": 5`.
        Some(other @ (Value::Bool(_) | Value::Number(_) | Value::Array(_) | Value::Object(_))) => {
            return Err(json_response(
                StatusCode::NOT_FOUND,
                &unknown_model_body(Some(&py_str(other))),
            ))
        }
        // `service_for(None)` (`serve/router.py:737-741`: `None if self.multi
        // else self.front`), the same rule `routes/util.rs` `post_unmounted`
        // mirrors: a server with one model has nowhere else to route an unnamed
        // request, so its shown model serves it; only a multi-model server - or
        // a server with nothing shown at all - answers "model is required"
        // (`serve/handler.py` 1006-1019). An absent field and a JSON `null` are
        // the same `None` name.
        None | Some(Value::Null) if shared.cfg.models.len() <= 1 => {
            shown_model(shared).ok_or_else(|| json_response(StatusCode::NOT_FOUND, &unknown_model_body(None)))?
        }
        // Python: `_unknown_model` with `name is None` -> "model is required"
        // (`serve/handler.py` 1006-1019).
        None | Some(Value::Null) => return Err(json_response(StatusCode::NOT_FOUND, &unknown_model_body(None))),
    };
    // The monitor begins right after the model resolves, before body
    // validation (`serve/handler.py` `make_handler`'s `monitor.begin`
    // before the route handler), so a validation 400 is recorded.
    let monitor_req = Arc::new(Value::Object(fields.clone()));
    let mut monitor = monitor_begin(shared, model, "/v1/chat/completions", Some(&monitor_req));
    let messages = match messages_of(&fields) {
        Ok(messages) => messages,
        // Python raises in `openai_to_messages` (its call is `serve/handler.py`
        // 1037, the first thing `_openai` does) and the `except ValueError`
        // answers 400 `invalid_request_error` (`serve/handler.py` 863-867).
        Err(message) => {
            return Err(monitor_error_response(
                monitor.take(),
                json_response(StatusCode::BAD_REQUEST, &err_body("invalid_request_error", &message)),
            )
            .await)
        }
    };
    // The pool prefix the join is weighed with, read off the raw `messages` as
    // they arrived (`serve/handler.py` 343-346 reads the messages as received);
    // the turn machinery joins with the string it is handed.
    let prefix = pool_prefix(Some(&messages), "");
    // The session affinity key: the `Some` of `session_key` is the conversation
    // cache's handle, which the engine's `GenRequest` carries; the router's join
    // takes its digest (`docs/design.md` §5.4).
    let session_key = session_key(
        &headers,
        &shared.cfg.session_headers,
        Some(&Value::Object(fields.clone())),
    );
    let session = session_key.as_ref().map(|key| session_digest(key));
    // The raw session string, for the live registry's `answer_now` lookup
    // (Python `LiveRequest.session`): the translation takes the affinity
    // key below by value, so the string is kept beside its digest.
    let session_text = session_key.clone();
    // The whole translation, every Python check in its order
    // (`serve/handler.py` 1037-1055); a refusal is the 400
    // `invalid_request_error` the route answers with, before anything joins or
    // streams (`serve/handler.py` 845-848, 863-867).
    let defaults = shared.cfg.chat_defaults_of(model);
    let mut gen_request = match chat_request(&fields, session_key, &defaults, shared.cfg.gbnf_grammar) {
        Ok(request) => request,
        Err(message) => {
            return Err(monitor_error_response(
                monitor.take(),
                json_response(StatusCode::BAD_REQUEST, &err_body("invalid_request_error", &message)),
            )
            .await)
        }
    };
    // The per-request pin (`x-session-conversations: 1`, `serve/handler.py` 1116):
    // the engine's slot core keeps the session on one slot when it is set.
    gen_request.pin_session = pin_session(&headers);
    // MV1b slice 1: the per-connection image access and the model's video
    // budget ride the request to the engine (`serve/handler.py` 1110 passes
    // `image_access=self._image_access()` to `prepare`).
    super::turn::stamp_media(&shared.cfg, &mut gen_request, model, &connection);
    // `stream_options.include_usage`, for the streamed answer's final chunk. The
    // translation has already refused a bad one (`serve/api/openai.py` 33-44),
    // so this only reads it; an absent flag is no usage-only chunk.
    let include_usage = stream_options_include_usage(&fields).unwrap_or(false);
    Ok((
        TrackedAsk {
            model,
            prefix,
            gen_request,
            session,
            session_text,
            monitor_req,
            monitor,
        }
        .into_ask(&headers),
        include_usage,
        streamed,
    ))
}

/// What a name that resolves to nothing answers: the plain `model not found`
/// 404 - the shape the load routes and the reads carry, not the chat
/// route's - becomes the Python's `_unknown_model` body naming the requested
/// model. Every other answer [`await_name`] refuses with is not the caller's
/// 404 to reshape: the start-up 503 of rule R5.1 and a refused load's 503 go
/// out as they are. Only the chat route rewrites; the control routes keep
/// their bare 404 (`serve/handler.py` 675).
fn unknown_model_404(name: &str, answer: Response) -> Response {
    if answer.status() != StatusCode::NOT_FOUND {
        return answer;
    }
    json_response(StatusCode::NOT_FOUND, &unknown_model_body(Some(name)))
}

// The chat format.

/// The `OpenAI` chat shapes a turn is answered with: the `chat.completion.chunk`
/// frames of a streamed answer (`serve/api/openai.py` 70-158) and the
/// `chat.completion` body of a collected one (`serve/api/openai.py` 173-219).
/// The turn itself - the join, the grant, the write bound, the beat and the
/// turn's end - is [`super::turn`]'s; this is only what its bytes look like.
struct ChatFormat {
    /// `stream_options.include_usage`: whether a streamed answer ends with
    /// `OpenAI`'s usage-only chunk (`serve/api/openai.py` 33-44).
    include_usage: bool,
    /// Whether the request asked for logprobs (`serve/api/openai.py::openai_chunks`'s `want_lp`).
    want_lp: bool,
    /// Whether the router is stopping, for `_died`'s words.
    stopping: error_map::Stopping,
}

impl Format for ChatFormat {
    fn id(&self, turn: TurnId) -> String {
        completion_id(turn.0)
    }

    /// One writer per answer: the frames of a streamed answer and the body of a
    /// collected one belong to this answer alone, and the driver makes exactly
    /// one per answer.
    fn writer(&self, meta: Meta) -> Box<dyn super::turn::AnswerWriter> {
        Box::new(ChatAnswer {
            include_usage: self.include_usage,
            want_lp: self.want_lp,
            stopping: Arc::clone(&self.stopping),
            meta,
            content: String::new(),
            reasoning: String::new(),
            calls: BTreeMap::new(),
            lps: Vec::new(),
            lps_reasoning: Vec::new(),
            lps_tools: BTreeMap::new(),
            all_lps: Vec::new(),
            all_lps_reasoning: Vec::new(),
            all_lps_tools: BTreeMap::new(),
            finished: BTreeSet::new(),
            end: super::turn::End {
                finish_reason: FinishReason::Stop,
                usage: Usage::default(),
                timings: None,
                stop_sequence: None,
            },
        })
    }

    /// The `OpenAI` error body, byte for byte [`err_body`]'s: a refusal's status
    /// is the answer's own and the body carries no status field, so the status
    /// is not read here. This cause-less form writes the message whole; the
    /// restart-hint strip needs a cause, so it lives in [`Format::error_body_cause`].
    fn error_body(&self, _status: StatusCode, kind: &str, message: &str) -> String {
        err_body(kind, message)
    }

    /// The body with the cause: every before-stream, collected and refusal answer
    /// reaches here (`Error::render`, `collected_error`). A death's message
    /// arrives hinted from the shared table; a stopping router drops the hint
    /// (`_died`, handler 449-451) - and only for a death, so a non-death message
    /// that merely ends with the hint text keeps it
    /// ([`error_map::strip_died_hint`]).
    fn error_body_cause(&self, _status: StatusCode, kind: &str, message: &str, cause: &Cause) -> String {
        err_body(kind, error_map::strip_died_hint(message, cause, (self.stopping)()))
    }

    /// The route this format answers, as `routes::body`'s `confused_sentence`
    /// names it: `/v1/chat/completions`.
    fn route(&self) -> &'static str {
        "chat completions"
    }

    fn path(&self) -> &'static str {
        "/v1/chat/completions"
    }
}

/// One `OpenAI` chat answer's writer: the `chat.completion.chunk` frames of a
/// streamed answer (`serve/api/openai.py` 70-158) and the `chat.completion`
/// body of a collected one (`serve/api/openai.py` 173-219), with the state a
/// single answer keeps - the text and the thinking it decoded, the tool calls
/// it made, and the engine's word on how it ended.
///
/// Its frames are complete: each carries its `data: ` prefix and its blank
/// line, and both the finish and a failure end with `[DONE]`
/// (`serve/handler.py` 1074). The driver writes what it is handed and adds
/// nothing, so a format of another API ends its stream however it likes.
struct ChatAnswer {
    /// `stream_options.include_usage`: whether a streamed answer ends with
    /// `OpenAI`'s usage-only chunk (`serve/api/openai.py` 33-44).
    include_usage: bool,
    /// Whether the request asked for logprobs (`serve/api/openai.py::openai_chunks`'s `want_lp`).
    want_lp: bool,
    /// Entries not yet sent with a chunk, by channel (`serve/api/openai.py::openai_chunks`'s `lists`).
    lps: Vec<LogprobEntry>,
    lps_reasoning: Vec<LogprobEntry>,
    lps_tools: BTreeMap<u32, Vec<LogprobEntry>>,
    /// All entries, for the collected body (`serve/api/openai.py::openai_collect`).
    all_lps: Vec<LogprobEntry>,
    all_lps_reasoning: Vec<LogprobEntry>,
    all_lps_tools: BTreeMap<u32, Vec<LogprobEntry>>,
    /// Whether the router is stopping, for `_died`'s words on a mid-stream
    /// failure.
    stopping: error_map::Stopping,
    /// What the answer names itself with.
    meta: Meta,
    /// The answer text, the content deltas joined.
    content: String,
    /// The thinking text, the reasoning deltas joined.
    reasoning: String,
    /// The answer's tool calls, keyed by their index in the reply's
    /// `tool_calls` array: the fragments of each call merged by index, as
    /// Python's collect does (`serve/api/openai.py` 193-197). A `BTreeMap` so
    /// the collected array goes out in index order
    /// (`serve/api/openai.py` 201: `sorted(by_index)`).
    calls: BTreeMap<u32, OpenCall>,
    /// The indexes of the calls whose completion marker arrived - Python's
    /// `finished` set (`serve/api/openai.py` 103, 138-139): a streamed call
    /// is finished only when a later duplicate carrying its id reaches the
    /// swallow arm. No production producer emits that duplicate (the shaping
    /// sink reports whole calls as `FinishReason::ToolCalls` itself,
    /// `shaping/sink.rs` 425; a compliant `OpenAI` child answers
    /// `finish_reason: tool_calls`), so the set fills only defensively. The
    /// `finish` writer upgrades `Stop` to `ToolCalls` only when every
    /// streamed call is in here.
    finished: BTreeSet<u32>,
    /// The engine's word on how the reply ended and what it cost, set by
    /// [`super::turn::AnswerWriter::finish`] - which a collect calls before it
    /// asks for [`super::turn::AnswerWriter::collected`].
    end: super::turn::End,
}

/// One tool call as the answer keeps it: what the fragments so far said.
///
/// Python: the `by_index` entry of `openai_collect` (`serve/api/openai.py`
/// 193-197) - `id` is `None` until the call's first fragment says it (the
/// engine sets it there), and `name` and `arguments` are the fragments'
/// joined.
#[derive(Debug, Default)]
struct OpenCall {
    /// The call's id, set on the call's first fragment.
    id: Option<String>,
    /// The function's name, the fragments' joined.
    name: String,
    /// The argument text, the fragments' joined.
    arguments: String,
    /// Whether the call is not whole - Python's `streamed` table
    /// (`serve/api/openai.py` 102, 131-135): a call opened by a fragment that
    /// carries no id and no name (a `tool_start` header with empty arguments,
    /// or an arguments-only piece that names nothing) needs its completion
    /// marker. A call is whole when its opening fragment carries an id or a
    /// name AND non-empty arguments - Python's whole `tool_call` chunk names
    /// the call and carries its dumped arguments
    /// (`serve/api/openai.py` 140-144).
    streamed: bool,
}

/// Python's `_is_json` (`serve/api/openai.py` 162-167): whether the text parses
/// as JSON - the test a collected answer runs over each call when the reply did
/// not end on whole ones, the call the output ended inside failing it.
fn is_json(text: &str) -> bool {
    serde_json::from_str::<Value>(text).is_ok()
}

impl super::turn::AnswerWriter for ChatAnswer {
    /// The opening chunk: the assistant's role, no content yet
    /// (`serve/api/openai.py` 99).
    fn opening(&mut self) -> Vec<String> {
        vec![format!(
            "data: {}\n\n",
            chunk(
                &self.meta.id,
                &self.meta.model,
                self.meta.created,
                r#"{"role": "assistant", "content": ""}"#,
                "null",
                None,
            )
        )]
    }

    /// The thinking rides its own frame, then the answer's
    /// (`serve/api/openai.py` 120-127), and either is a chunk of its own. The
    /// two are kept as they come: a collect answers with the joined text and a
    /// stream never reads them back. The tool-call fragments ride after the
    /// delta's text frames, one frame per fragment in the delta's order
    /// (`serve/api/openai.py` 130-145): the call's first fragment carries its
    /// index, id, `type` and name, the continuations carry index and argument
    /// pieces. Every fragment is merged into the call's state either way.
    fn delta(&mut self, delta: &Delta) -> Vec<String> {
        self.record_lp(delta);
        let mut frames = Vec::new();
        if !delta.reasoning.is_empty() {
            self.reasoning.push_str(&delta.reasoning);
            let logprobs = self.take_part(false);
            frames.push(format!(
                "data: {}\n\n",
                chunk(
                    &self.meta.id,
                    &self.meta.model,
                    self.meta.created,
                    &format!("{{\"reasoning_content\": {}}}", q(&delta.reasoning)),
                    "null",
                    logprobs.as_deref(),
                )
            ));
        }
        if !delta.content.is_empty() {
            self.content.push_str(&delta.content);
            let logprobs = self.take_part(true);
            frames.push(format!(
                "data: {}\n\n",
                chunk(
                    &self.meta.id,
                    &self.meta.model,
                    self.meta.created,
                    &format!("{{\"content\": {}}}", q(&delta.content)),
                    "null",
                    logprobs.as_deref(),
                )
            ));
        }
        for frag in &delta.tool_calls {
            // Python's swallow arm (`serve/api/openai.py` 138-139): a fragment
            // carrying an already-open call's id is that call's duplicate -
            // swallowed, no frame, no merge, and the index joins
            // `self.finished`, Python's `finished` set. No production producer
            // emits it: the shaping sink drops a streamed `tool_call`
            // (`shaping/sink/deltas.rs` 80-88) and the child parser strips
            // repeated id/name (`openai_child/stream.rs` `keep_firsts_only`),
            // so this is the defensive chunk-level port of Python's duplicate
            // suppression - the only delta-level completion marker there is.
            if let Some(id) = &frag.id {
                if let Some(index) = self
                    .calls
                    .iter()
                    .find(|(_, call)| call.id.as_deref() == Some(id.as_str()))
                    .map(|(index, _)| *index)
                {
                    self.finished.insert(index);
                    continue;
                }
            }
            // The opening fragment says how the call arrived: a whole call is
            // Python's `tool_call` of an id never streamed
            // (`serve/api/openai.py` 140-144) - one fragment carrying an id or
            // a name AND the call's arguments; everything else (a `tool_start`
            // header with empty arguments, openai.py 131-135, or an
            // arguments-only piece that names nothing) is streamed and needs
            // its completion marker.
            let whole_opener = (frag.id.is_some() || frag.name.is_some()) && !frag.arguments.is_empty();
            let call = self.calls.entry(frag.index).or_insert_with(|| OpenCall {
                streamed: !whole_opener,
                ..OpenCall::default()
            });
            if let Some(id) = &frag.id {
                call.id = Some(id.clone());
            }
            if let Some(name) = &frag.name {
                call.name.push_str(name);
            }
            call.arguments.push_str(&frag.arguments);
            // The call's first fragment - the one carrying its id or name -
            // goes out whole; a continuation carries only its argument piece
            // (`serve/api/openai.py` 132-145: `tool_start` and `tool_args`).
            let fragment = if frag.id.is_some() || frag.name.is_some() {
                let id = match frag.id.as_deref() {
                    Some(id) => q(id),
                    None => "null".to_string(),
                };
                let name = match frag.name.as_deref() {
                    Some(name) => q(name),
                    None => "\"\"".to_string(),
                };
                format!(
                    "{{\"tool_calls\": [{{\"index\": {}, \"id\": {id}, \"type\": \"function\", \"function\": {{\"name\": {name}, \"arguments\": {}}}}}]}}",
                    frag.index,
                    q(&frag.arguments),
                )
            } else {
                format!(
                    "{{\"tool_calls\": [{{\"index\": {}, \"function\": {{\"arguments\": {}}}}}]}}",
                    frag.index,
                    q(&frag.arguments),
                )
            };
            let logprobs = self.take_part(false);
            frames.push(format!(
                "data: {}\n\n",
                chunk(
                    &self.meta.id,
                    &self.meta.model,
                    self.meta.created,
                    &fragment,
                    "null",
                    logprobs.as_deref(),
                )
            ));
        }
        frames
    }

    /// The counts ride the finish chunk, or a null usage does and `OpenAI`'s
    /// shape puts the totals in a chunk of their own
    /// (`serve/api/openai.py` 151-158), and `[DONE]` ends the stream
    /// (`serve/handler.py` 1074).
    fn finish(&mut self, end: &super::turn::End) -> Vec<String> {
        // Python's finish upgrade (`serve/api/openai.py` 149-150):
        // `whole = calls and streamed.keys() <= finished` - a reply the engine
        // ended on `stop` answers `tool_calls` when it holds at least one call
        // and every streamed call - one not opened whole - carries its
        // completion marker, the duplicate of the swallow arm that fills
        // `self.finished` (openai.py 138-139). A whole call - Python's
        // `tool_call` of an id never streamed, one fragment carrying an id or
        // a name AND the arguments (openai.py 140-144) - needs none. No
        // producer emits that duplicate normally: the shaped sink reports
        // whole calls as `FinishReason::ToolCalls` itself (`shaping/sink.rs`
        // 425) and a compliant OpenAI child answers
        // `finish_reason: tool_calls`, so a cut-off streamed call reaching
        // this writer stays `stop` even when its arguments parse. A reply
        // with no calls is never upgraded.
        let mut end = end.clone();
        if end.finish_reason == FinishReason::Stop
            && !self.calls.is_empty()
            && self
                .calls
                .iter()
                .all(|(index, call)| !call.streamed || self.finished.contains(index))
        {
            end.finish_reason = FinishReason::ToolCalls;
        }
        let finish_usage = if self.include_usage {
            "null".to_string()
        } else {
            usage_json(&end.usage)
        };
        let mut frames = Vec::new();
        if self.want_lp && self.has_pending() {
            let logprobs = self.take_part(false);
            frames.push(format!(
                "data: {}\n\n",
                chunk(
                    &self.meta.id,
                    &self.meta.model,
                    self.meta.created,
                    "{}",
                    "null",
                    logprobs.as_deref(),
                )
            ));
        }
        let logprobs = self.take_part(true);
        frames.push(format!(
            "data: {}\n\n",
            finish_chunk(
                &self.meta.id,
                &self.meta.model,
                self.meta.created,
                openai_finish(end.finish_reason),
                &finish_usage,
                logprobs.as_deref(),
            )
        ));
        if self.include_usage {
            frames.push(format!(
                "data: {}\n\n",
                usage_chunk(
                    &self.meta.id,
                    &self.meta.model,
                    self.meta.created,
                    &usage_json(&end.usage)
                )
            ));
        }
        frames.push(super::turn::openai_done());
        written::note_written(
            &self.meta.model,
            self.reasoning.chars().count(),
            self.content.chars().count(),
            self.calls.len(),
            &end,
        );
        self.end = end;
        frames
    }

    /// A failure after the headers went out: the chat answer's error body as
    /// one `data: ` frame, then `[DONE]` (`serve/handler.py` 1078-1083). The
    /// error arrives as data, and this API's body is `err_body` of its `type`
    /// and its message - the bytes `flowtilla-api`'s mapping has always written,
    /// with a stopping router's DEATH stripped of its restart hint (`_died`,
    /// handler 449-451) - the `Error`'s cause gates it, so a non-death message
    /// keeps its own words.
    fn failed(&mut self, error: &super::turn::Error) -> Vec<String> {
        let message = error_map::strip_died_hint(&error.message, &error.cause, (self.stopping)());
        super::turn::openai_failed(&err_body(&error.kind, message))
    }

    /// The chat answer's quiet beat: the queue's keep-alive comment, written
    /// verbatim - an SSE comment and its blank line (`serve/handler.py`
    /// 1068-1070).
    fn idle(&mut self) -> String {
        super::turn::openai_idle()
    }

    /// The chat answer's quiet bound: the Python's `KEEPALIVE_S`
    /// (`serve/service.py` 73), the one source [`super::turn`] keeps.
    fn idle_every(&self) -> std::time::Duration {
        super::turn::KEEPALIVE_S
    }

    /// The reply whole: the tokens joined, the finish word of the whole reply
    /// and the counts (`serve/api/openai.py` 173-219). An empty content is a
    /// null, an empty reasoning is left out and no tool calls are left out
    /// once made, each as Python does: the calls merged by index go out in
    /// index order, and a reply that did not end on whole calls drops every
    /// call the output ended inside (`serve/api/openai.py` 201-203).
    fn collected(&mut self) -> String {
        let tool_calls = self.tool_calls_json();
        let logprobs = self
            .want_lp
            .then(|| part_json(&self.all_lps, &self.all_lps_reasoning, &self.all_lps_tools));
        completion_body(
            &self.meta.id,
            &self.meta.model,
            self.meta.created,
            &Collected {
                content: &self.content,
                reasoning: &self.reasoning,
                tool_calls: &tool_calls,
                finish: openai_finish(self.end.finish_reason),
                logprobs: logprobs.as_deref(),
                usage: self.end.usage,
                timings: self.end.timings,
            },
        )
    }
}

impl ChatAnswer {
    fn record_lp(&mut self, delta: &Delta) {
        for item in &delta.lp {
            let entry = item.entry.clone();
            match &item.channel {
                LpChannel::Content => {
                    self.lps.push(entry.clone());
                    self.all_lps.push(entry);
                }
                LpChannel::Reasoning => {
                    self.lps_reasoning.push(entry.clone());
                    self.all_lps_reasoning.push(entry);
                }
                LpChannel::Tool(index) => {
                    self.lps_tools.entry(*index).or_default().push(entry.clone());
                    self.all_lps_tools.entry(*index).or_default().push(entry);
                }
            }
        }
    }

    fn has_pending(&self) -> bool {
        !self.lps.is_empty() || !self.lps_reasoning.is_empty() || !self.lps_tools.is_empty()
    }

    fn take_part(&mut self, content_frame: bool) -> Option<String> {
        if !self.want_lp || (!content_frame && !self.has_pending()) {
            return None;
        }
        let part = part_json(&self.lps, &self.lps_reasoning, &self.lps_tools);
        self.lps.clear();
        self.lps_reasoning.clear();
        self.lps_tools.clear();
        Some(part)
    }

    /// The `tool_calls` array of the collected body, or empty for none - the
    /// body then omits the key (`serve/api/openai.py` 198-199: `if calls:`).
    ///
    /// Python: the `by_index` merge of `openai_collect` (`serve/api/openai.py`
    /// 193-203): the calls in index order, each `{"id": …, "type": "function",
    /// "function": {"name": …, "arguments": …}}` with the state's id and name
    /// and the arguments joined verbatim; a finish other than `tool_calls`
    /// keeps only the calls whose merged arguments parse (`_is_json`, 162-167)
    /// - the call the output ended inside.
    fn tool_calls_json(&self) -> String {
        let whole = self.end.finish_reason == FinishReason::ToolCalls;
        let calls: Vec<String> = self
            .calls
            .iter()
            .filter(|(_, call)| whole || is_json(&call.arguments))
            .map(|(_, call)| {
                let id = match call.id.as_deref() {
                    Some(id) => q(id),
                    None => "null".to_string(),
                };
                format!(
                    "{{\"id\": {id}, \"type\": \"function\", \"function\": {{\"name\": {}, \"arguments\": {}}}}}",
                    q(&call.name),
                    q(&call.arguments),
                )
            })
            .collect();
        if calls.is_empty() {
            return String::new();
        }
        format!("[{}]", calls.join(", "))
    }
}

#[cfg(test)]
#[path = "chat_lp_tests.rs"]
mod lp_tests;

#[cfg(test)]
mod restart_hint_tests {
    use super::super::error_map::{
        assert_died_words, assert_non_death_keeps_its_hint, non_death_bad_request, running, Stopping, RESTART_HINT,
    };
    use super::super::turn::{AnswerWriter, Error, Format, Meta, StartError};
    use super::ChatFormat;
    use flowtilla_engine::outcome::EngineError;
    use std::sync::Arc;

    fn chat(stopping: Stopping) -> ChatFormat {
        ChatFormat {
            include_usage: false,
            want_lp: false,
            stopping,
        }
    }

    fn flipped(stopping: bool) -> Stopping {
        Arc::new(move || stopping)
    }

    fn meta() -> Meta {
        Meta {
            id: "chatcmpl-test".to_string(),
            model: "basalt".to_string(),
            created: 0,
        }
    }

    // The death through the route's own conversion: `Format::start_error` runs
    // `engine_error`, whose message `flowtilla-api`'s `died` already hinted.
    fn death(format: &ChatFormat) -> Error {
        match format.start_error(&EngineError::Died {
            note: "the engine died".to_string(),
        }) {
            StartError::Refuse(error) => error,
            StartError::Hold => panic!("the chat route refuses a start death"),
        }
    }

    fn before_and_after(format: &ChatFormat, error: &Error) -> (String, String) {
        let before = format.error_body_cause(error.status, &error.kind, &error.message, &error.cause);
        let mut writer: Box<dyn AnswerWriter> = format.writer(meta());
        let after = writer.failed(error).concat();
        (before, after)
    }

    #[test]
    fn the_id_is_stable_for_one_turn() {
        use flowtilla_router::api::TurnId;
        let format = chat(running());
        assert_eq!(Format::id(&format, TurnId(7)), Format::id(&format, TurnId(7)));
        assert_ne!(Format::id(&format, TurnId(7)), Format::id(&format, TurnId(8)));
    }

    #[test]
    fn a_death_carries_the_restart_hint_while_running() {
        let format = chat(running());
        let error = death(&format);
        let (before, after) = before_and_after(&format, &error);
        for (what, text) in [("before the stream", &before), ("mid-stream", &after)] {
            assert!(text.contains("the engine died"), "{what}: {text}");
            assert!(text.contains(RESTART_HINT), "{what} must keep the hint: {text}");
        }
    }

    #[test]
    fn a_death_drops_the_restart_hint_while_stopping() {
        let format = chat(flipped(true));
        let error = death(&format);
        let (before, after) = before_and_after(&format, &error);
        for (what, text) in [("before the stream", &before), ("mid-stream", &after)] {
            assert!(text.contains("the engine died"), "{what}: {text}");
            assert!(!text.contains(RESTART_HINT), "{what} must drop the hint: {text}");
        }
    }

    #[test]
    fn a_death_follows_the_shared_died_assertion() {
        assert_died_words(&|stopping| -> Box<dyn Format> { Box::new(chat(stopping)) });
    }

    #[test]
    fn a_non_death_message_is_the_same_whether_stopping_or_not() {
        let error = non_death_bad_request();
        let while_running = before_and_after(&chat(running()), &error);
        let while_stopping = before_and_after(&chat(flipped(true)), &error);
        assert_eq!(while_running.0, while_stopping.0, "before the stream");
        assert_eq!(while_running.1, while_stopping.1, "mid-stream");
    }

    #[test]
    fn a_non_death_hint_suffixed_message_keeps_the_hint_while_stopping() {
        assert_non_death_keeps_its_hint(&|stopping| -> Box<dyn Format> { Box::new(chat(stopping)) });
    }
}
