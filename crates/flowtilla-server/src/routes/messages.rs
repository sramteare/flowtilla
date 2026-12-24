//! `POST /v1/messages` and `POST /v1/messages/count_tokens`: the Anthropic
//! Messages surface (task LD5), with the `/v1/v1` aliases Python folds back
//! onto the same two handlers (`serve/handler.py` 99-113 `request_path` /
//! `V1_V1_ALIASES`) and the `?beta=true` query that rides the path and changes
//! nothing.
//!
//! The route is the Python's `_anthropic` (`serve/handler.py` 1591-1638) and
//! `_count_tokens` (1584-1589) with the engine call replaced by the router's
//! grant: the gates, the body, the model name, the whole translation, then
//! [`super::turn`]'s turn driven with a [`MessagesFormat`] - the frames of
//! [`flowtilla_api::anthropic::events`] for a streamed answer, the body of
//! [`flowtilla_api::anthropic::collect`] for a collected one.
//!
//! Three things the chat route does not do, because the Python does not do
//! them there:
//!
//! * the body's JSON failure answers **Python's own `json`-module text**
//!   (`{"error": {"message": "Expecting property name enclosed in double
//!   quotes: ..."}}`, the 400 of `serve/handler.py` 863-867 over `json.loads`)
//!   - so the parse goes through [`super::pyjson`]'s scan before `serde_json`;
//! * a request whose messages translate to nothing answers 400
//!   `"No messages provided."` (`chat_template.jinja` 43, reached by
//!   `serve/handler.py` 1607's render on both routes, and by 1588's on the
//!   count route);
//! * a streamed answer's `message_start` carries the prompt's token count the
//!   server knows before the reply (`serve/api/anthropic.py` 22-25), read from
//!   the model's [`crate::model_text::ModelText`] port where it is loaded and
//!   written as 0 where it is not (`docs/followups.md` IR-4); the count route
//!   counts the same way and answers 503 without the port.
//!
//! A reply that ends **on a stop sequence** answers `stop_reason
//! "stop_sequence"` with the string the engine hit (`serve/api/anthropic.py`
//! 96-98), collected and streamed alike: the string rides the engine's `DONE`
//! line (IR-1, `docs/followups.md`) through [`super::turn`]'s `End` to the
//! writer's `End`.
//!
//! An engine error is answered from the shared table ([`super::error_map`]),
//! the `(route, phase, cause)` -> answer of the Python's arms: `_anthropic`
//! has no try of its own (`serve/handler.py` 1591-1641), so every error before
//! the stream opens reaches the `do_POST` arms (851-877) - the PLAIN two-key
//! body on any path but `/v1/responses` - and the stream loop's own arms
//! (1633-1638) are the `api_error` frames. The table's statuses are Python's
//! own, never the shared engine table's (`LB3b` changes that one for chat).

use std::sync::Arc;
use std::time::Duration;

use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::response::Response;
use flowtilla_api::affinity::{pin_session, pool_prefix, session_digest, session_key};
use flowtilla_api::anthropic::collect::collect as collect_frames;
use flowtilla_api::anthropic::events::{self, End as MessageEnd, EventWriter, Frame};
use flowtilla_api::anthropic::request::{count_tokens_request, messages_request, unknown_model_body};
use flowtilla_api::errors::py_string;
use flowtilla_api::openai::request::truthy;
use flowtilla_engine::generate::{ContentPart, Delta, GenRequest, Prompt};
use flowtilla_engine::outcome::EngineError;
use flowtilla_router::api::{ModelId, TurnId};
use serde_json::{json, Map, Value};

use super::body::{err_body, json_response};
use super::error_map::{self, Frame as FrameKind, Phase, Route, Shape};
use super::gates::api_gates;
use super::media;
use super::pyjson::{decode_error, strip_utf8_bom, value_error};
use super::turn::{
    chat_body_bytes, collect_response, generate, header_pairs, monitor_begin, monitor_error_response, py_str,
    sse_response, Ask, Cause, Error, Format, Meta, StartError, TrackedAsk, HTTP_BODY_S, KEEPALIVE_S,
};
use super::{await_generation_name, shown_model, Shared};

/// `Service.anthropic_think_unasked` (`serve/service.py` 279): the template
/// default a Messages request that asks nothing about thinking gets - on.
const THINK_UNASKED: bool = true;

/// POST /v1/messages, and its `/v1/v1` alias. Python: `serve/handler.py`
/// 1591-1638 `_anthropic`.
pub(crate) async fn messages(State(shared): State<Shared>, req: Request) -> Response {
    let (ask, streamed) = match admit(&shared, req).await {
        Ok(asked) => asked,
        Err(answer) => return answer,
    };
    // The prompt's count for the streamed `message_start`, from the model's
    // text port where it is loaded (IR-4: `docs/followups.md` - None is
    // written as 0 at the start, and the real figure still rides
    // `message_delta`, as it does in Python, `serve/api/anthropic.py` 22-25).
    // Only a stream asks: a collected answer's counts are the engine's.
    let input_tokens = streamed.then(|| prompt_count(&shared, &ask)).flatten();
    let handle = shared.handle.clone();
    let format: Arc<dyn Format> = Arc::new(MessagesFormat {
        input_tokens,
        want_lp: ask.gen_request.logprobs.is_some(),
        stopping: Arc::new(move || handle.stopping()),
    });
    if streamed {
        // A streamed answer commits its SSE headers after one queue beat at
        // the latest, and refusals that come after ride the stream as an
        // `event: error` frame (`serve/handler.py` 418-429 `_stream_error`).
        sse_response(shared, ask, format).await
    } else {
        match generate(&shared, ask, &*format).await {
            Ok((answer, guard)) => collect_response(answer, guard, &*format).await,
            Err(answer) => answer,
        }
    }
}

/// POST `/v1/messages/count_tokens`, and its `/v1/v1` alias. Python:
/// `serve/handler_raw.py::RawRoutes._count_tokens`: the messages, the tools
/// and the thinking words render to the prompt, and the model's tokenizer
/// counts it - the model never runs.
pub(crate) async fn count_tokens(State(shared): State<Shared>, req: Request) -> Response {
    let path = req.uri().path().to_string();
    let (parts, body) = req.into_parts();
    if let Err(answer) = api_gates(&shared, &path, &parts.headers) {
        return answer;
    }
    let req = Request::from_parts(parts, body);
    let fields = match python_json_body(req, shared.cfg.max_payload).await {
        Ok(fields) => fields,
        Err(answer) => return answer,
    };
    // The model resolves before the route reads its body field, as it does on
    // every generation route (`serve/handler.py` 799-812), and the name's 404
    // is the Messages routes' `{"type": "error", ...}` shape.
    let model = match resolve_model(&shared, &fields).await {
        Ok(model) => model,
        Err(answer) => return answer,
    };
    // `_count_tokens` checks the messages, the tool choice, the stop
    // strings and the format, and nothing else: no cap, no grammar, no
    // sampling.
    let (messages, tools, reasoning, response_format) =
        match count_tokens_request(&fields, &shared.cfg.chat_defaults_of(model), THINK_UNASKED) {
            Ok(counted) => counted,
            Err(message) => return bad_request(&message),
        };
    // The template renders nothing for no messages, and raises (its 400,
    // `chat_template.jinja` 43 via the render of 1588) - the same refusal the
    // generation route answers, before the count is ever taken.
    if messages.is_empty() {
        return bad_request("No messages provided.");
    }
    let Some(port) = shared.cfg.model_text.get(&model).cloned() else {
        return json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &err_body("server_error", "the model's tokenizer is not loaded here"),
        );
    };
    // A request holding an image or a video: the same media checks a
    // generation request gets (`serve/service_prompt.py::ServicePrompt._prompt_ids`
    // over `serve/handler_raw.py::_count_tokens`), after the port lookup
    // above - the turn Python takes first (`serve/handler_raw.py::_count_tokens`,
    // `self._take_turn()`) - and before the count is ever taken. This route
    // picks no replica, so the encoder's video state comes through the model's
    // replica (`EngineFacts::model_video_state`); where no replica or watch
    // holds, `video_encoder` is `None` and that check skips.
    if messages.iter().any(|message| {
        message
            .content
            .iter()
            .any(|part| matches!(part, ContentPart::Image { .. } | ContentPart::Video { .. }))
    }) {
        let request = GenRequest::new(Prompt::Messages(messages.clone()), 0);
        if let Err(message) = media::check_media(
            &request,
            shared.cfg.engine_facts.vision(model),
            shared.cfg.engine_facts.reads_video(model),
            media::video_encoder_of(shared.cfg.engine_facts.model_video_state(model)),
        ) {
            return bad_request(&message);
        }
        // Python counts the encoded media here (`serve/handler_raw.py::_count_tokens`,
        // `serve/service_prompt.py::ServicePrompt.count_media_tokens`); this
        // server cannot encode media on this route, so this refusal replaces
        // a short count that would drop the media's tokens.
        return bad_request("counting tokens for a request with images or videos is not supported by this server yet");
    }
    // The count itself is the port's `count_tokens` (B2): Python's
    // `len(svc.encode_prompt(messages, tools, kw))` - the rendered
    // prompt encoded with its plain spans and cuts, not the prompt tokenized
    // whole - which the port answers and whose refusals are the 400s below.
    let input_tokens = match port.count_tokens(&messages, &tools, &reasoning, response_format.as_ref()) {
        Ok(counted) => counted,
        // The template's own refusal, the 400 its raise reaches as a
        // `ValueError` (`serve/handler.py` 863-867).
        Err(refusal) => return bad_request(&refusal),
    };
    json_response(StatusCode::OK, &format!("{{\"input_tokens\": {input_tokens}}}"))
}

/// Everything before the engine is asked: the gates, the body, the model name,
/// the session key and the whole translation. `Err` is the answer to send
/// instead; the `Ok` is what the turn machinery joins and generates with, and
/// whether the reply is streamed.
async fn admit(shared: &Shared, req: Request) -> Result<(Ask, bool), Response> {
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
    let fields = python_json_body(req, shared.cfg.max_payload).await?;
    // Python reads `stream` as truthiness (`serve/handler.py` 660, the same
    // `bool(req.get("stream"))` the chat route answers): `1`, `"true"`, even
    // `"false"` ask for SSE.
    let streamed = fields.get("stream").is_some_and(truthy);
    let model = resolve_model(shared, &fields).await?;
    // The monitor begins right after the model resolves, before the
    // translation validates the body, so a validation 400 is recorded.
    let monitor_req = Arc::new(Value::Object(fields.clone()));
    let mut monitor = monitor_begin(shared, model, "/v1/messages", Some(&monitor_req));
    // The pool prefix the join is weighed with, off the raw `messages` as
    // they arrived (`serve/handler.py` 343-346), and the session key - the
    // same two readings [`super::turn`]'s chat route takes.
    let prefix = pool_prefix(fields.get("messages").and_then(Value::as_array).map(Vec::as_slice), "");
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
    // (`serve/handler.py` 1592-1606); a refusal is the 400
    // `invalid_request_error` the route answers with before anything joins
    // or streams (`serve/handler.py` 845-848, 863-867).
    //
    // One thing the Python passes and the engine's `GenRequest` cannot carry
    // yet: `stream_tools = bool(stream)` (`serve/api/anthropic.py` 47). IR-9
    // (lane A) gives the request the field; until it does there is no
    // route-side workaround and none belongs here - the goldens' tool streams
    // carry the engine's own tool deltas.
    let mut gen_request = match messages_request(
        &fields,
        session_key,
        &shared.cfg.chat_defaults_of(model),
        shared.cfg.gbnf_grammar,
        THINK_UNASKED,
    ) {
        Ok(request) => request,
        Err(message) => {
            return Err(monitor_error_response(monitor.take(), bad_request(&message)).await);
        }
    };
    // The per-request pin (`x-session-conversations: 1`, `serve/handler.py` 1617):
    // the engine's slot core keeps the session on one slot when it is set.
    gen_request.pin_session = pin_session(&headers);
    // MV1b slice 1: the per-connection image access and the model's video
    // budget ride the request to the engine (`serve/handler.py` 1611 passes
    // `image_access=self._image_access()` to `prepare`).
    super::turn::stamp_media(&shared.cfg, &mut gen_request, model, &connection);
    // The translation may leave no message at all - none given, or given and
    // every one dropped for holding nothing the template words - and the
    // render then raises (`chat_template.jinja` 43, `serve/frontend.py`
    // 797-820, reached by `serve/handler.py` 1607): the 400 goes out whole,
    // after the request's own field checks and before the first join.
    if let Prompt::Messages(items) = &gen_request.input {
        if items.is_empty() {
            return Err(monitor_error_response(monitor.take(), bad_request("No messages provided.")).await);
        }
    }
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
        streamed,
    ))
}

/// The model name as every Messages-route request resolves it - the
/// single-model fallback for an unknown name (`serve/handler.py` 806-810),
/// the `str()`-worded 404 for a name that is not a string, and `service_for`'s
/// rule for no name at all - refused with the `_unknown_model` of the Messages
/// routes (`serve/handler.py` 1059-1070).
async fn resolve_model(shared: &Shared, fields: &Map<String, Value>) -> Result<ModelId, Response> {
    match fields.get("model") {
        Some(Value::String(name)) => await_generation_name(shared, name)
            .await
            .map_err(|answer| unknown_model_404(name, answer)),
        // A name that is neither a string nor null resolves to nothing, and
        // the fallback is `isinstance(requested, str)` only (`serve/handler.py`
        // 806), so the 404 names it the way Python's `str()` puts it.
        Some(other @ (Value::Bool(_) | Value::Number(_) | Value::Array(_) | Value::Object(_))) => Err(json_response(
            StatusCode::NOT_FOUND,
            &unknown_model_body(Some(&py_str(other))),
        )),
        // `service_for(None)`: a server with one model has nowhere else to
        // route an unnamed request; a blank or missing name on a bare one is
        // the `model: required` 404 (`serve/handler.py` 1059-1070).
        None | Some(Value::Null) if shared.cfg.models.len() <= 1 => {
            shown_model(shared).ok_or_else(|| json_response(StatusCode::NOT_FOUND, &unknown_model_body(None)))
        }
        None | Some(Value::Null) => Err(json_response(StatusCode::NOT_FOUND, &unknown_model_body(None))),
    }
}

/// What a name that resolves to nothing answers: the plain 404 the resolver
/// carries becomes the Python's `_unknown_model` body of these routes; every
/// other refusal - the start-up 503 of rule R5.1, a refused load's 503 - goes
/// out as it is, as it does for the chat route.
fn unknown_model_404(name: &str, answer: Response) -> Response {
    if answer.status() != StatusCode::NOT_FOUND {
        return answer;
    }
    json_response(StatusCode::NOT_FOUND, &unknown_model_body(Some(name)))
}

/// The prompt the model would run, counted: the text port's `count_tokens` of
/// the request's own messages, tools and thinking words (B2: the same count the
/// `/v1/messages/count_tokens` route answers - Python's `encode_prompt`, the
/// rendered prompt with its plain spans and cuts - the count
/// `serve/api/anthropic.py` 22-25 makes before the stream opens). None where
/// the model has no port (IR-4) or the template refuses; a stream with no count
/// writes 0. The port counts the ask's rendering with its own tool choice
/// (`ToolChoice::Auto`: the count routes discard the forced opening), so a
/// forced call's no-think tail - which Python's `prepare` counts with the
/// prompt - is not in this figure; IR-4 already reads the figure as
/// best-effort.
fn prompt_count(shared: &Shared, ask: &Ask) -> Option<u32> {
    let port = shared.cfg.model_text.get(&ask.model)?;
    let Prompt::Messages(messages) = &ask.gen_request.input else {
        return None;
    };
    port.count_tokens(
        messages,
        &ask.gen_request.tools,
        &ask.gen_request.reasoning,
        ask.gen_request.response_format.as_ref(),
    )
    .ok()
}

/// The body as `serve/handler.py` 631 reads it: `json.loads(self._body() or
/// b"{}")` under the payload cap and the socket deadline, a body that is not
/// an object the `send a JSON object` 400, and a decode failure answered with
/// the `JSONDecodeError`'s text - [`super::pyjson`]'s scan words it, because
/// `serde_json` words the same failures differently and the Python quotes the
/// interpreter verbatim (`conformance/golden/python/059-messages-errors.json`
/// step 0 pins the text).
///
/// The scan reads the bytes lossily, as [`super::turn`]'s chat body does:
/// Python's `json.loads` on invalid UTF-8 raises its own `ValueError` (the
/// codec's text), which no route here reproduces either way.
async fn python_json_body(req: Request, cap: usize) -> Result<Map<String, Value>, Response> {
    let bytes = chat_body_bytes(req, cap, HTTP_BODY_S).await?;
    // `json.loads(self._body() or b"{}")`: no bytes at all is the empty
    // object, and a BOM-only body is not empty - it is the BOM, which the
    // decode takes off (`json.detect_encoding`) down to the empty document.
    // The strip happens once, here, for the scan and the parse alike
    // ([`super::pyjson`]'s contract).
    if bytes.is_empty() {
        return Ok(Map::new());
    }
    let bytes = strip_utf8_bom(&bytes);
    if let Some(message) = decode_error(bytes) {
        return Err(bad_request(&message));
    }
    match serde_json::from_slice::<Value>(bytes) {
        Ok(Value::Object(fields)) => Ok(fields),
        Ok(_) => Err(bad_request("send a JSON object")),
        // The scanner accepted what `serde_json` did not: a `NaN` or an
        // `Infinity`, which the Python parses and `serde_json` has no value
        // for. The Python has no error to word here, and this route does not
        // invent a 500: the request is reported at the parser's position in
        // the Python's own "value" words ([`value_error`]).
        Err(e) => Err(bad_request(&value_error(bytes, e.line(), e.column()))),
    }
}

/// The 400 `invalid_request_error` of `serve/handler.py` 863-867: the
/// `except ValueError` every refusal of the Messages routes rides, the one
/// sentence the 400 holds.
fn bad_request(message: &str) -> Response {
    json_response(StatusCode::BAD_REQUEST, &err_body("invalid_request_error", message))
}

// The Messages format.

/// The Anthropic shapes a turn is answered with: the six streamed events of a
/// streamed answer (`serve/api/anthropic.py` 13-110) and the `message` body of
/// a collected one (112-173). The turn itself is [`super::turn`]'s; this is
/// only what its bytes look like.
struct MessagesFormat {
    /// The prompt's count for `message_start`, None where the server has no
    /// text port for the model (IR-4) or is not streaming.
    input_tokens: Option<u32>,
    /// Whether Basalt's logprobs ride on the answer (`serve/api/anthropic.py::anthropic_events`'s `want_lp`).
    want_lp: bool,
    /// Whether the router is stopping, for `_died`'s words.
    stopping: error_map::Stopping,
}

impl Format for MessagesFormat {
    /// The message's id: `"msg_"` and the turn, as the answer's `chatcmpl-`
    /// id is - Python's is a uuid hex (`serve/api/anthropic.py` 15), and the
    /// conformance patterns match either.
    fn id(&self, turn: TurnId) -> String {
        format!("msg_{:024x}", turn.0)
    }

    /// One writer per answer: the frames belong to the answer alone.
    fn writer(&self, meta: Meta) -> Box<dyn super::turn::AnswerWriter> {
        Box::new(MessagesAnswer {
            writer: EventWriter::new(meta.id, meta.model, self.input_tokens).with_logprobs(self.want_lp),
            started: false,
            opened: false,
            stopping: Arc::clone(&self.stopping),
            frames: Vec::new(),
        })
    }

    /// The body of a refusal that lands before the headers: the table's
    /// Messages cell - the plain two-key `{"error": {"type", "message"}}` the
    /// `do_POST` arms answer on any path but `/v1/responses`
    /// (`serve/handler.py` 851-877), the status and the type off the table,
    /// never the shared engine table's.
    fn error_body_cause(&self, _status: StatusCode, _kind: &str, message: &str, cause: &Cause) -> String {
        let cell = error_map::cell(Route::Messages, Phase::BeforeHeaders, cause);
        let text = error_map::words(&cell, message, cause, (self.stopping)());
        err_body(cell.kind.unwrap_or("server_error"), &text)
    }

    /// The `(status, body)` a collected answer's failure carries: the table's
    /// Collected cell - `_anthropic` collects before `_json`
    /// (`serve/handler.py` 1619-1620), so the `do_POST` arms answer it: the
    /// engine's 5xx 500 (851-856), its refusal of this request 400 (863-867
    /// over `request_err`, `serve/engine/process.py` 200-209), a death 503
    /// with the restart hint (876-877 over `_died` 449-451).
    fn collected_error(&self, error: &Error) -> (StatusCode, String) {
        let cell = error_map::cell(Route::Messages, Phase::Collected, &error.cause);
        // Python's `ContextOverflow` arm of handler.py 835-836: the
        // anthropic wording over its counts, not `str(e)`.
        let text = match &error.overflow {
            Some(counts) => super::turn::anthropic_text(**counts, &error.message),
            None => error_map::words(&cell, &error.message, &error.cause, (self.stopping)()),
        };
        (cell.status, err_body(cell.kind.unwrap_or("server_error"), &text))
    }

    /// The head of a refusal answered before any header: the table's status
    /// and retry ask, never the shared table's - a router refusal is its
    /// `BeforeHeaders` cell, an engine error at the start its `Start` cell.
    fn refusal_head(&self, error: &Error) -> (StatusCode, bool) {
        let cell = error_map::cell(Route::Messages, error_map::head_phase(&error.cause), &error.cause);
        (cell.status, cell.retry_after)
    }

    /// What the route does with an engine error raised at the generation's
    /// start, before any event: Python's `primed` (`serve/prompt.py` 136-162)
    /// holds a death to raise inside the replay - the stream opens 200 and the
    /// death rides it as the loop's own arm writes it (`serve/handler.py`
    /// 1633-1635), a collect answers it through the `EngineDied` arm (876-877)
    /// - and re-raises a refusal (400, 863-867) or a failure (500, 851-856)
    ///   before the headers. The driver's `primed` wait splits the same way
    ///   by the error's Python class before this table is ever asked
    ///   (`turn::raised_as_value_error`), so a death read as the engine's
    ///   first event rides the stream through the loop's arm above as well,
    ///   and what reaches here from the wait is only ever a `ValueError` -
    ///   the cell this table answers now.
    fn start_error(&self, error: &EngineError) -> StartError {
        error_map::start_error(Route::Messages, error)
    }

    /// The body of a refusal that lands before the headers and no cause is
    /// handed: the plain two-key body (`serve/handler.py` 861-866).
    fn error_body(&self, _status: StatusCode, kind: &str, message: &str) -> String {
        err_body(kind, message)
    }

    fn route(&self) -> &'static str {
        "messages"
    }

    fn path(&self) -> &'static str {
        "/v1/messages"
    }
}

/// One Messages answer's writer: the [`EventWriter`] writes the frames, and
/// the answer keeps them - the collected body is the frames folded
/// (`serve/api/anthropic.py` 112-173), so a collect must see every frame it
/// never sent.
struct MessagesAnswer {
    writer: EventWriter,
    /// Whether `message_start` has gone out: Python yields it only once the
    /// count is known and a real event follows (`serve/api/anthropic.py`
    /// 22-27, 44-47), so a held start-time death reaches the stream with no
    /// `message_start` at all (`serve/handler.py` 1633-1635).
    started: bool,
    /// Whether the driver opened this answer: a writer handed `failed`
    /// without `opening` is an answer that never started
    /// ([`error_map::frame_phase`]).
    opened: bool,
    /// Whether the router is stopping, for `_died`'s words.
    stopping: error_map::Stopping,
    /// Every frame after `message_start`, in the order they went out.
    frames: Vec<Frame>,
}

impl MessagesAnswer {
    /// The frames as SSE bytes: the `event:` line, the `data:` line and the
    /// blank line - the framing `serve/handler.py` 438 puts on every event.
    fn render(frames: &[Frame]) -> Vec<String> {
        frames
            .iter()
            .map(|frame| format!("event: {}\ndata: {}\n\n", frame.event, frame.data))
            .collect()
    }

    /// The frames the reply opens with: `message_start`, written once, before
    /// the first frame that follows content. A heartbeat that arrives before
    /// the first delta may precede it, as Python's pings do before the count
    /// (`serve/api/anthropic.py` 44-47).
    fn first_frames(&mut self) -> Vec<Frame> {
        if self.started {
            return Vec::new();
        }
        self.started = true;
        self.writer.opening()
    }
}

impl super::turn::AnswerWriter for MessagesAnswer {
    /// The opening is deferred to the first frame that follows content: a held
    /// start-time death must reach the stream with no `message_start`
    /// (`serve/handler.py` 1633-1635 over `serve/prompt.py` 136-162), and
    /// Python yields the start only once a real event follows the count
    /// (`serve/api/anthropic.py` 22-27, 44-47).
    fn opening(&mut self) -> Vec<String> {
        self.opened = true;
        Vec::new()
    }

    fn delta(&mut self, delta: &Delta) -> Vec<String> {
        let mut frames = self.first_frames();
        let more = self.writer.delta(delta);
        self.frames.extend(more.iter().cloned());
        frames.extend(more);
        Self::render(&frames)
    }

    /// The close of the open block, the `message_delta` with the finish and
    /// the counts, and the `message_stop` that ends the stream - the Messages
    /// API's terminator is a frame, not a `[DONE]`. A reply that ended on a
    /// stop string (the `DONE` line's `stop_sequence`, IR-1) answers
    /// `stop_reason: "stop_sequence"` with that string
    /// (`serve/api/anthropic.py` 96-98), collected and streamed alike.
    fn finish(&mut self, end: &super::turn::End) -> Vec<String> {
        let calls = self.writer.calls();
        let refs: Vec<&str> = calls.iter().map(String::as_str).collect();
        let more = self.writer.finish(&MessageEnd {
            reason: end.finish_reason,
            usage: end.usage,
            timings: end.timings,
            stop_sequence: end.stop_sequence.as_deref(),
            calls: &refs,
        });
        self.frames.extend(more.iter().cloned());
        let mut frames = self.first_frames();
        frames.extend(more);
        Self::render(&frames)
    }

    /// A failure after the headers, from the table's frame for the cause: a
    /// refusal the `do_POST` arms would have answered rides `_stream_error`'s
    /// bare `event: error` with the body's error object, the text raw as 424
    /// writes it (`serve/handler.py` 418-430); an engine failure of an opened
    /// answer rides the stream loop's own arm - `{"type":"error","error":
    /// {"type":"api_error","message":...}}` with `str(e)`, or a death's hinted
    /// words, under `json.dumps(err)`'s escaping (1633-1638): non-ASCII as
    /// `\uXXXX`. The Messages stream has no terminator left to write.
    fn failed(&mut self, error: &super::turn::Error) -> Vec<String> {
        let phase = error_map::frame_phase(self.opened, &error.cause);
        let cell = error_map::cell(Route::Messages, phase, &error.cause);
        // Python's streamed `ContextOverflow` arm (handler_chat.py 310): the
        // anthropic wording over its counts, not `str(e)`.
        let text = match &error.overflow {
            Some(counts) => super::turn::anthropic_text(**counts, &error.message),
            None => error_map::words(&cell, &error.message, &error.cause, (self.stopping)()),
        };
        let frame = match cell.shape {
            Shape::Frame(FrameKind::AnthropicApi) => Frame {
                event: "error",
                data: format!(
                    "{{\"type\": \"error\", \"error\": {{\"type\": {}, \"message\": {}}}}}",
                    py_string(cell.kind.unwrap_or("api_error")),
                    if cell.escape {
                        json_ascii(&text)
                    } else {
                        py_string(&text)
                    },
                ),
            },
            // `_stream_error`'s bare frame: the body's error object as the arm
            // would have answered it. Every Messages frame cell that is not
            // the api_error one is this, and the phase routing only ever picks
            // a frame cell.
            Shape::Body(_) | Shape::Frame(_) | Shape::Hold => events::error_frame(&json!({
                "error": { "type": cell.kind.unwrap_or("server_error"), "message": &text }
            })),
        };
        Self::render(std::slice::from_ref(&frame))
    }

    /// The queue's keep-alive comment, verbatim: the same beat and the same
    /// bytes the Python writes while any stream is quiet
    /// (`serve/handler.py` 434-436, `KEEPALIVE_S` of `serve/service.py` 73).
    fn idle(&mut self) -> String {
        super::turn::openai_idle()
    }

    fn idle_every(&self) -> Duration {
        KEEPALIVE_S
    }

    /// The reply whole: every frame the answer produced, `message_start`
    /// first, folded into the `message` body (`serve/api/anthropic.py`
    /// 112-173). A collect never wrote its frames, so the opening is taken
    /// here - [`EventWriter::opening`] writes the same frame whenever asked.
    fn collected(&mut self) -> String {
        let mut all = self.writer.opening();
        all.extend(self.frames.iter().cloned());
        collect_frames(&all)
    }
}

/// One string as Python's `json.dumps(..., ensure_ascii=True)` quotes it: the
/// Messages stream loop's error frames write `json.dumps(err)` with its
/// default escaping (`serve/handler.py` 1634, 1637), so non-ASCII rides as
/// `\uXXXX` - surrogate pairs past the BMP - while the content frames and
/// `_stream_error` write the text raw (`ensure_ascii=False`, 424, 426,
/// 1627-1628) and keep [`py_string`]'s words.
fn json_ascii(text: &str) -> String {
    // `py_string`'s words with the non-ASCII figures added: the escapes it
    // writes are ASCII already, so a pass over the result touches only the
    // characters Python would escape and never an escape itself.
    py_string(text)
        .chars()
        .map(|c| match c {
            c if (c as u32) < 0x7F => c.to_string(),
            c if (c as u32) <= 0xFFFF => format!("\\u{:04x}", c as u32),
            c => {
                let v = c as u32 - 0x10000;
                format!("\\u{:04x}\\u{:04x}", 0xD800 + (v >> 10), 0xDC00 + (v & 0x3FF))
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::MessagesFormat;

    /// A refusal answered before any header carries the table's status and
    /// retry ask, never the status the shared table put on the `Error`: each
    /// error here carries a deliberately wrong 418, and the head must still be
    /// Python's (`serve/handler.py` 868-877 for the router's refusals over
    /// `_starting` 431-433; 851-856 / 863-867 for a start-time engine error).
    #[test]
    fn the_refusal_head_is_the_table_s_not_the_error_s() {
        let format = MessagesFormat {
            input_tokens: None,
            want_lp: false,
            stopping: super::super::error_map::running(),
        };
        super::super::error_map::assert_refusal_heads(&format);
    }

    /// Python re-raises a `ValueError` out of `primed` unconditionally
    /// (`serve/prompt.py` 154-157, `serve/handler.py` 851-867), so no start
    /// answer of this table may `Hold` one: both `ValueError` families - the
    /// refused 4xx and the failed ERR - are refusals, and only the death (no
    /// `ValueError`) holds. The driver's seam refuses whatever a table said;
    /// this pins that the seam is not needed on this route's own words.
    #[test]
    fn the_start_table_holds_no_value_error() {
        let format = MessagesFormat {
            input_tokens: None,
            want_lp: false,
            stopping: super::super::error_map::running(),
        };
        super::super::error_map::assert_start_refuses_value_errors(|error| super::Format::start_error(&format, error));
    }
    #[test]
    fn the_id_is_stable_for_one_turn() {
        use flowtilla_router::api::TurnId;
        let format = MessagesFormat {
            input_tokens: None,
            want_lp: false,
            stopping: super::super::error_map::running(),
        };
        assert_eq!(
            super::super::turn::Format::id(&format, TurnId(7)),
            super::super::turn::Format::id(&format, TurnId(7))
        );
        assert_ne!(
            super::super::turn::Format::id(&format, TurnId(7)),
            super::super::turn::Format::id(&format, TurnId(8))
        );
    }

    /// `_died` on the Messages arms (`serve/handler.py` 877, 1634): the hint
    /// while the router runs, the bare `str(e)` once it is stopping.
    #[test]
    fn a_death_s_words_follow_the_router_stopping() {
        super::super::error_map::assert_died_words(&|stopping| {
            Box::new(MessagesFormat {
                input_tokens: None,
                want_lp: false,
                stopping,
            })
        });
    }

    /// The shutdown's own case: the router answers a request with its
    /// `EngineDied("the server is stopping")` before the headers, which the
    /// `do_POST` arm words with `_died` (`serve/handler.py` 876-877) - no
    /// hint once the router is stopping (Python's `test_router.py` 660-681).
    #[test]
    fn the_router_s_death_before_the_headers_drops_the_hint_while_stopping() {
        use super::super::turn::{Cause, Format, RefusalCause};
        let cause = Cause::Refused(RefusalCause::EngineDied {
            plain_message: "the server is stopping".to_owned(),
        });
        let hinted = "the server is stopping; the next request restarts it";
        for (stopping, want) in [(false, hinted), (true, "the server is stopping")] {
            let format = MessagesFormat {
                input_tokens: None,
                want_lp: false,
                stopping: std::sync::Arc::new(move || stopping),
            };
            let body = format.error_body_cause(
                axum::http::StatusCode::SERVICE_UNAVAILABLE,
                "server_error",
                hinted,
                &cause,
            );
            let quoted = format!("\"{want}\"");
            assert!(body.contains(&quoted), "stopping {stopping}: {body}");
        }
    }
}
