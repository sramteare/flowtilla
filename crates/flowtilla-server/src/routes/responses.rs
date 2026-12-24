//! `POST /v1/responses` and the `POST /v1/responses/...` stateless 404.
//!
//! The translation lives in `flowtilla_api::responses` (LD3's request, LD4's
//! assembler); this module is the route around them: the body read with the
//! Python's `json.loads` words from [`super::pyjson`], the model resolution
//! with the single-model fallback, the turn driven through [`super::turn`],
//! and the assembler's events written as `event: <type>` / `data: <json>`
//! frames - the way `serve/handler.py` 1202-1204 `_responses` `send` writes
//! them. Every POST below `/v1/responses/` answers the stateless 404 like the
//! Python's prefix branch (`serve/handler.py` 668-671); a trailing slash is
//! not that branch, because `request_path` strips it before the comparison
//! (`serve/handler.py` 109-113, 668) and the plain route answers.
//!
//! Python: basalt @ 0db0a4faa `serve/handler.py` 1138-1237 `_responses`,
//! 655-672 (the `do_POST` body read and the id prefix branch), and
//! `serve/api/responses.py`.

use std::cell::Cell;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::body::to_bytes;
use axum::extract::{Request, State};
use axum::http::{header, StatusCode};
use axum::response::Response;
use serde_json::{Map, Value};

use flowtilla_api::affinity::{pin_session, pool_prefix, session_digest, session_key};
use flowtilla_api::errors::py_string;
use flowtilla_api::openai::request::{truthy, unknown_model_body};
use flowtilla_api::responses::assembler::{random_ids, Assembler, CallKind, CallName, Event, Start};
use flowtilla_api::responses::request::{error_body, responses_request, stored_response_not_found, ToolKind};
use flowtilla_engine::generate::{Delta, FinishReason};
use flowtilla_engine::outcome::EngineError;
use flowtilla_router::api::TurnId;

use super::body::json_response;
use super::error_map::{self, Body, Code, Frame as FrameKind, Phase, Route, Shape};
use super::gates::api_gates;
use super::pyjson::{decode_error, strip_utf8_bom, value_error};
use super::turn::{
    chat_body_bytes, collect_response, generate, header_pairs, monitor_begin, monitor_error_response, py_str,
    sse_response, AnswerWriter, Ask, Cause, End, Error, Format, Meta, RefusalCause, StartError, HTTP_BODY_S,
    KEEPALIVE_S, KEEP_ALIVE,
};
use super::{await_generation_name, shown_model, Shared};

/// The quiet since the stream's last event after which the keep-alive tick
/// carries `response.in_progress` instead of the SSE comment: the Python's
/// 15 s (`serve/handler.py` 1206-1213). The tick itself is the engine's
/// heartbeat - every `KEEPALIVE_S` a quiet generation makes `items` yield
/// `None` (`serve/service.py` 1993-1995) and the handler writes the comment
/// (1215) or, past 15 s of quiet, the event (1206-1213).
const IN_PROGRESS_AFTER: Duration = Duration::from_secs(15);

/// POST /v1/responses. Python: `serve/handler.py` 1138-1237 `_responses`.
pub(crate) async fn responses(State(shared): State<Shared>, req: Request) -> Response {
    let path = req.uri().path().to_string();
    let (headers, connection, fields) = match gated_body(&shared, &path, req).await {
        Ok(asked) => asked,
        Err(answer) => return answer,
    };
    answer_turn(&shared, headers, &connection, fields).await
}

/// POST under `/v1/responses/` at any depth: the stateless 404 for every path
/// the Python's prefix branch answers (`serve/handler.py` 668-671), `/x/cancel`
/// included. A bare trailing slash is not that branch - `request_path` strips
/// it before the prefix is compared (`serve/handler.py` 109-113, 668) and the
/// plain `/v1/responses` route answers. Python parses the body first either
/// way - it is the `do_POST` sequence (`serve/handler.py` 657-659): a broken
/// body is the 400 before the 404 - and never looks at the id.
pub(crate) async fn responses_nested(State(shared): State<Shared>, req: Request) -> Response {
    let path = req.uri().path().to_string();
    // A rest made only of slashes is the plain route: the Python rstrips the
    // slashes before it compares the path (`serve/handler.py` 109-113), so
    // `/v1/responses//` is `/v1/responses`.
    let nested = path
        .strip_prefix("/v1/responses/")
        .is_some_and(|rest| !rest.trim_matches('/').is_empty());
    let (headers, connection, fields) = match gated_body(&shared, &path, req).await {
        Ok(asked) => asked,
        Err(answer) => return answer,
    };
    if nested {
        return json_response(StatusCode::NOT_FOUND, &stored_response_not_found());
    }
    answer_turn(&shared, headers, &connection, fields).await
}

/// The `do_POST` part every `/v1/responses` request shares: the gates and the
/// body, in that order (`serve/handler.py` 655-659), with the header pairs the
/// session key is drawn from and the connection the per-request image access is
/// drawn from (`MV1b` slice 1). `Err` is the answer to send instead.
async fn gated_body(
    shared: &Shared,
    path: &str,
    req: Request,
) -> Result<(Vec<(String, String)>, super::turn::Connection, Map<String, Value>), Response> {
    let (parts, body) = req.into_parts();
    // MV1b slice 1: the connection's peer and headers, read before the body
    // moves (`serve/handler.py` 320-323 `_image_access` reads the handler's own
    // connection).
    let connection = super::turn::Connection::of(&parts);
    api_gates(shared, path, &parts.headers)?;
    let headers = header_pairs(&parts.headers);
    let req = Request::from_parts(parts, body);
    // The body errors take the Responses shape only on the exact path: the
    // Python's `do_POST` arms answer `responses_error_body` when
    // `path == "/v1/responses"` and the two-key `invalid_request_error` for
    // every deeper path (`serve/handler.py` 857-866), the slashes stripped
    // first as `request_path` strips them (109-113).
    let exact = path.trim_end_matches('/') == "/v1/responses";
    let fields = responses_body(shared, req, exact).await?;
    Ok((headers, connection, fields))
}

/// What the parsed `/v1/responses` body does: model, session, the translation
/// and the turn - the `_responses` body itself (`serve/handler.py` 1144-1237).
async fn answer_turn(
    shared: &Shared,
    headers: Vec<(String, String)>,
    connection: &super::turn::Connection,
    fields: Map<String, Value>,
) -> Response {
    // `serve/handler.py` 1298 reads `stream` as truthiness, not as a strict
    // bool: `1`, `"true"`, even `"false"` ask for SSE.
    let streamed = fields.get("stream").is_some_and(truthy);
    // The session affinity key: `serve/handler.py` 1161 `self._session_id(req)`
    // reads the body and headers of the request; the engine's `GenRequest`
    // carries it and the router's join takes its digest.
    let session = session_key(
        &headers,
        &shared.cfg.session_headers,
        Some(&Value::Object(fields.clone())),
    );
    let model = match fields.get("model") {
        // The generation routes resolve through the single-model fallback
        // (`serve/handler.py` 806-810): a one-model server serves an unknown
        // name with its one model, and the reply names the served model.
        Some(Value::String(name)) => match await_generation_name(shared, name).await {
            Ok(resolved) => resolved,
            Err(answer) => return unknown_model_404(name, answer),
        },
        // A name that is neither a string nor null resolves to nothing
        // (`serve/router.py` 737-746), and the single-model fallback is
        // `isinstance(requested, str)` only (`serve/handler.py` 806), so even
        // a one-model server answers the 404 naming it as Python's `str()`
        // puts it.
        Some(other @ (Value::Bool(_) | Value::Number(_) | Value::Array(_) | Value::Object(_))) => {
            return json_response(StatusCode::NOT_FOUND, &unknown_model_body(Some(&py_str(other))))
        }
        // `service_for(None)` (`serve/router.py` 737-741): a server with one
        // model has nowhere else to route an unnamed request.
        None | Some(Value::Null) if shared.cfg.models.len() <= 1 => match shown_model(shared) {
            Some(model) => model,
            None => return json_response(StatusCode::NOT_FOUND, &unknown_model_body(None)),
        },
        None | Some(Value::Null) => return json_response(StatusCode::NOT_FOUND, &unknown_model_body(None)),
    };
    // The monitor begins right after the model resolves, before the
    // translation validates the body, so a validation 400 is recorded.
    let monitor_req = Arc::new(Value::Object(fields.clone()));
    let monitor = monitor_begin(shared, model, "/v1/responses", Some(&monitor_req));
    // The hosted tool types of `include` are left out of the generation
    // (`ask.hosted_skipped`): Python warns about each on stdout
    // (`serve/handler.py` 1246-1252 `_responses_prepare`), which has no
    // counterpart in this server's logging.
    let mut ask = match responses_request(
        &fields,
        session.clone(),
        &shared.cfg.chat_defaults_of(model),
        shared.cfg.gbnf_grammar,
    ) {
        Ok(ask) => ask,
        // Every refusal is the 400 the translation carries (`ResponsesError`
        // is raised at 400 by construction); its body is Python's 4-key body.
        Err(e) => {
            return monitor_error_response(monitor, json_response(StatusCode::BAD_REQUEST, &e.body())).await;
        }
    };
    // The per-request pin (`x-session-conversations: 1`, `serve/handler.py` 1157):
    // the engine's slot core keeps the session on one slot when it is set.
    ask.gen.pin_session = pin_session(&headers);
    // MV1b slice 1: the per-connection image access and the model's video
    // budget ride the request to the engine (`serve/handler.py` 1297 passes
    // `image_access=self._image_access()` to `prepare`).
    super::turn::stamp_media(&shared.cfg, &mut ask.gen, model, connection);
    // The prefix the join is weighed with, read off the request's own
    // conversation before the body moves into the format.
    let prefix = responses_prefix(&fields);
    let handle = shared.handle.clone();
    let format: Arc<dyn Format> = Arc::new(ResponsesFormat::new(
        fields,
        &ask.names,
        ask.encrypted,
        ask.gen.logprobs.is_some(),
        Arc::new(move || handle.stopping()),
    ));
    let ask = Ask {
        model,
        prefix,
        thinking: Some(ask.gen.reasoning.thinking),
        track_thinking: true,
        gen_request: ask.gen,
        session: session.as_deref().map(session_digest),
        client_id: super::live::client_request_id(&headers),
        session_text: session,
        monitor_req: Some(monitor_req),
        monitor,
    };
    if streamed {
        sse_response(shared.clone(), ask, format).await
    } else {
        match generate(shared, ask, &*format).await {
            Ok((answer, guard)) => collect_response(answer, guard, &*format).await,
            Err(answer) => answer,
        }
    }
}

/// What a name that resolves to nothing answers: every non-404 (the start-up
/// 503 of rule R5.1, a refused load) goes out as it is; the plain 404 becomes
/// the Python's `_unknown_model` body, which already carries the Responses
/// shape (`flowtilla_api::openai::request::unknown_model_body`: message,
/// `param: "model"`, `code: "model_not_found"`).
fn unknown_model_404(name: &str, answer: Response) -> Response {
    if answer.status() != StatusCode::NOT_FOUND {
        return answer;
    }
    json_response(StatusCode::NOT_FOUND, &unknown_model_body(Some(name)))
}

/// The prefix the join is weighed with. Python hands `_take_turn` the
/// `messages` the translation built (`serve/handler.py` 1290); this route
/// holds the typed conversation, so - as LC1's chat route reads the raw
/// `messages` of its body (`routes/chat.rs`) - the raw conversation stands in:
/// `instructions` as the leading system message and the `input` items (or the
/// string input as one user message), the shape `input_messages` starts from
/// (`serve/api/responses.py` 161-172). It steers pool affinity only; no answer
/// or golden reads it.
fn responses_prefix(fields: &Map<String, Value>) -> String {
    let mut items: Vec<Value> = Vec::new();
    if let Some(instructions) = fields.get("instructions") {
        if !instructions.is_null() && instructions.as_str().is_none_or(|s| !s.is_empty()) {
            items.push(Value::Object(Map::from_iter([
                ("role".to_owned(), Value::String("system".to_owned())),
                ("content".to_owned(), instructions.clone()),
            ])));
        }
    }
    match fields.get("input") {
        Some(Value::String(text)) => items.push(Value::Object(Map::from_iter([
            ("role".to_owned(), Value::String("user".to_owned())),
            ("content".to_owned(), Value::String(text.clone())),
        ]))),
        Some(Value::Array(input_items)) => items.extend(input_items.iter().cloned()),
        _ => {}
    }
    pool_prefix(Some(&items), "")
}

/// The body read of a Responses route: [`chat_body_bytes`]' cap, chunking and
/// stall bound under [`HTTP_BODY_S`], and then Python's `json.loads` - the
/// error words from [`super::pyjson`], which the `serve/handler.py` 864-870
/// `except ValueError` hands `responses_error_body` unchanged (the 4-key body,
/// no param, no code). The body errors [`chat_body_bytes`] answers itself are
/// re-rendered the same way ([`responses_body_error`]).
async fn responses_body(shared: &Shared, req: Request, exact: bool) -> Result<Map<String, Value>, Response> {
    let bytes = match chat_body_bytes(req, shared.cfg.max_payload, HTTP_BODY_S).await {
        Ok(bytes) => bytes,
        Err(answer) => return Err(responses_body_error(answer, exact).await),
    };
    // `serve/handler.py` 658: `json.loads(self._body(...) or b"{}")` - the
    // emptiness test reads the RAW body: empty is the empty object, and a
    // BOM-only body is not empty - it is the BOM, which the decode takes off
    // (`json.detect_encoding`) down to the empty document it words
    // `Expecting value` for. The BOM comes off once, here, for the scan and
    // the parse alike.
    if bytes.is_empty() {
        return Ok(Map::new());
    }
    let bytes = strip_utf8_bom(&bytes);
    if let Some(message) = decode_error(bytes) {
        return Err(json_response(StatusCode::BAD_REQUEST, &body_error(&message, exact)));
    }
    match serde_json::from_slice::<Value>(bytes) {
        Ok(Value::Object(fields)) => Ok(fields),
        Ok(_) => Err(json_response(
            StatusCode::BAD_REQUEST,
            &body_error("send a JSON object", exact),
        )),
        // The scanner accepted what `serde_json` did not: a `NaN` or an
        // `Infinity`, which the Python parses and `serde_json` has no value
        // for. The Python has no error to word here, and this route does not
        // invent a 500: the request is reported at the parser's position in
        // the Python's own "value" words ([`value_error`]).
        Err(e) => Err(json_response(
            StatusCode::BAD_REQUEST,
            &body_error(&value_error(bytes, e.line(), e.column()), exact),
        )),
    }
}

/// The body error of a `/v1/responses` request, in the shape of its path: the
/// Responses body on the exact path (`serve/handler.py` 858-860), the two-key
/// `invalid_request_error` on every deeper one (861-866).
fn body_error(message: &str, exact: bool) -> String {
    if exact {
        error_body(message, "invalid_request_error", None, None)
    } else {
        plain_error_body("invalid_request_error", message)
    }
}

/// The two-key error body: `{"error": {"type": ..., "message": ...}}` - the
/// shape the Python's `do_POST` refusal arms answer with (`serve/handler.py`
/// 861-866, 872-877; `_starting` 432-433 adds the `Retry-After` the route's
/// answer carries, rule R4.10).
fn plain_error_body(kind: &str, message: &str) -> String {
    format!(
        "{{\"error\": {{\"type\": {}, \"message\": {}}}}}",
        py_string(kind),
        py_string(message)
    )
}

/// One body error [`chat_body_bytes`] answered in the chat shape: the same
/// status, the same message, and the body of this route's path instead -
/// `serve/handler.py` 857-866 wraps the `BadBody` and the `ValueError` arm
/// into `responses_error_body(str(e))` on the exact path and the two-key
/// `invalid_request_error` on a deeper one, `Connection: close` of the
/// stalled body kept (`close_connection = True`, handler 229).
async fn responses_body_error(answer: Response, exact: bool) -> Response {
    let (parts, body) = answer.into_parts();
    let message = to_bytes(body, 1 << 16)
        .await
        .ok()
        .and_then(|bytes| {
            serde_json::from_slice::<Value>(&bytes).ok().and_then(|value| {
                value
                    .pointer("/error/message")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            })
        })
        .unwrap_or_default();
    let mut response = json_response(parts.status, &body_error(&message, exact));
    if let Some(close) = parts.headers.get(header::CONNECTION) {
        response.headers_mut().insert(header::CONNECTION, close.clone());
    }
    response
}

// The Responses format: the assembler's events as this route's frames.

/// The format of one `/v1/responses` answer: the request the response echoes,
/// the flat tool names the answer maps back through, and whether the reasoning
/// rides as `encrypted_content`.
struct ResponsesFormat {
    /// The request body, echoed by `response_object`.
    fields: Arc<Map<String, Value>>,
    /// The template tool name mapped to the client tool it names.
    names: Vec<(String, CallName)>,
    /// The request asked for `reasoning.encrypted_content`.
    encrypted: bool,
    /// The request asked for logprobs.
    want_lp: bool,
    /// Whether the router is stopping, for `_died`'s words.
    stopping: error_map::Stopping,
    /// The response's id, drawn once: the live entry and the answer must name
    /// the same response (Python draws it once in `handler_chat.py`), so every
    /// `id()` call returns this cached value.
    id: OnceLock<String>,
}

impl ResponsesFormat {
    fn new(
        fields: Map<String, Value>,
        names: &[(String, flowtilla_api::responses::request::ToolName)],
        encrypted: bool,
        want_lp: bool,
        stopping: error_map::Stopping,
    ) -> Self {
        // LD3's tool names to LD4's: the same `(namespace, name, kind)`
        // triple, the assembler's own `CallName` (`serve/api/responses.py`
        // 311-313: one table, two users).
        let names = names
            .iter()
            .map(|(flat, tool)| {
                (
                    flat.clone(),
                    CallName {
                        namespace: tool.namespace.clone(),
                        name: tool.name.clone(),
                        kind: match tool.kind {
                            ToolKind::Function => CallKind::Function,
                            ToolKind::Custom => CallKind::Custom,
                        },
                    },
                )
            })
            .collect();
        Self {
            fields: Arc::new(fields),
            names,
            encrypted,
            want_lp,
            stopping,
            id: OnceLock::new(),
        }
    }
}

impl Format for ResponsesFormat {
    fn id(&self, _turn: TurnId) -> String {
        // Python's `responses.new_id("resp")` (`serve/api/responses.py`
        // 51-53): `resp_` plus 32 hex characters - drawn once, cached, so the
        // live entry and the answer name the same response.
        self.id.get_or_init(|| random_ids()("resp")).clone()
    }

    fn writer(&self, meta: Meta) -> Box<dyn AnswerWriter> {
        let assembler = Assembler::new(
            Start {
                req: &self.fields,
                model: &meta.model,
                // IR-4: the engine reports no prompt count of its own until
                // `Usage` carries one (`docs/followups.md`); the assembler
                // falls back to the `Done`'s `prompt_tokens`, which is the
                // count the goldens record.
                prompt_tokens: 0,
                names: self.names.clone(),
                encrypted: self.encrypted,
                want_lp: self.want_lp,
                id: meta.id,
                created_at: meta.created,
            },
            random_ids(),
        );
        Box::new(ResponsesAnswer::new(assembler, Arc::clone(&self.stopping)))
    }

    fn error_body(&self, status: StatusCode, kind: &str, message: &str) -> String {
        // The cause-less fallback: the route's errors always carry one and
        // `Error::render` goes through [`Format::error_body_cause`], so a
        // caller without a cause gets the two-key shape of a refusal no
        // Python exception names.
        self.error_body_cause(status, kind, message, &Cause::Refused(RefusalCause::Other))
    }

    /// The body of an error answered before any header went out: the table's
    /// Responses cell for the cause - the four-key body where the route's
    /// Python answers one (`_responses`' prepare arms, `serve/handler.py`
    /// 1144-1149; the `ResponsesError` of 1186-1188), the plain two-key where
    /// the shared `do_POST` arms answer it (851-856, 861-867, 872-877), the
    /// status and the type off the table, never the shared engine table's.
    fn error_body_cause(&self, _status: StatusCode, _kind: &str, message: &str, cause: &Cause) -> String {
        let cell = error_map::cell(Route::Responses, Phase::BeforeHeaders, cause);
        let text = error_map::words(&cell, message, cause, (self.stopping)());
        let code = match cell.code {
            Code::None => None,
            Code::Fixed(c) => Some(c),
            // Python's own text check (handler 1176, 1187): the code when the
            // message names the context - the route's words, not ours.
            Code::ContextIfNamed => text.contains("context").then_some("context_length_exceeded"),
        };
        match cell.shape {
            Shape::Body(Body::Responses) => {
                error_body(&text, cell.kind.unwrap_or("invalid_request_error"), cell.param, code)
            }
            // A frame's cell never renders a body; the phase routing only
            // ever picks one, and the plain body is the fallback shape.
            Shape::Body(Body::Plain) | Shape::Frame(_) | Shape::Hold => {
                plain_error_body(cell.kind.unwrap_or("server_error"), &text)
            }
        }
    }

    /// The `(status, body)` a collected answer's failure carries: the table's
    /// Collected cell - the collect arm's own statuses (`serve/handler.py`
    /// 1181-1190): the engine's 5xx and its other failures 500, the engine's
    /// refusal of the request 400 whatever its own 4xx was
    /// (`ResponsesError`, `serve/api/responses.py` 39), a death 503.
    fn collected_error(&self, error: &Error) -> (StatusCode, String) {
        let cell = error_map::cell(Route::Responses, Phase::Collected, &error.cause);
        (
            cell.status,
            self.error_body_cause(cell.status, &error.kind, &error.message, &error.cause),
        )
    }

    /// The head of a refusal answered before any header: the table's status
    /// and retry ask, never the shared table's - a router refusal is its
    /// `BeforeHeaders` cell, an engine error at the start its `Start` cell.
    fn refusal_head(&self, error: &Error) -> (StatusCode, bool) {
        let cell = error_map::cell(Route::Responses, error_map::head_phase(&error.cause), &error.cause);
        (cell.status, cell.retry_after)
    }

    /// What the route does with an engine error the engine call itself
    /// returned, before any event - the generation's start. Python's `primed`
    /// (`serve/prompt.py` 136-162) holds a death to raise inside the replay
    /// (`serve/handler.py` 1226-1230) and re-raises a refusal (400 with the
    /// `input` param, 1175-1177) or a failure (500, 851-853) before the
    /// headers; the table's Start cell carries each. The turn driver has the
    /// same wait (`Format::primed`) and makes the same split by the Python class
    /// of the engine's first event before this table is asked
    /// (`turn::raised_as_value_error`): a count-time refusal - a `ValueError` -
    /// is answered as a real status, and a death is held to ride the stream
    /// exactly as this table's `Hold` cell holds the call's own death. Only what
    /// the wait cannot see - an error behind the beat's bound, or an error of a
    /// format that does not prime - answers after the headers.
    fn start_error(&self, error: &EngineError) -> StartError {
        error_map::start_error(Route::Responses, error)
    }

    fn route(&self) -> &'static str {
        "responses"
    }

    fn path(&self) -> &'static str {
        "/v1/responses"
    }
}

/// One event as its frame: `event: <type>` with the event's JSON as the
/// `data` line, byte for byte as `serve/handler.py` 1202-1204 `send` writes
/// them.
fn frame(event: &Event) -> String {
    format!("event: {}\ndata: {}\n\n", event.kind, event.data)
}

/// One answer's writer: the assembler and the clock of the Python's idle
/// beat - every quiet tick is the SSE comment, and once [`IN_PROGRESS_AFTER`]
/// of quiet has passed since the last event the tick is `response.in_progress`
/// and the quiet starts over (`serve/handler.py` 1205-1219). The writer's
/// `failed` answers by the error's [`Cause`] and whether the driver opened the
/// answer ([`error_map::frame_phase`]): a refusal, and an engine error at the
/// start of an answer that never opened, ride `_stream_error`'s bare frame
/// (`serve/handler.py` 418-430); an engine failure of an opened answer rides
/// `response.failed` (1226-1230).
struct ResponsesAnswer {
    assembler: Assembler,
    /// Whether the driver opened this answer: a writer handed `failed`
    /// without `opening` is an answer that never started
    /// ([`error_map::frame_phase`]).
    opened: bool,
    /// Whether the router is stopping, for `_died`'s words.
    stopping: error_map::Stopping,
    clock: IdleClock,
    /// The now of the last frame this writer gave the stream; the tick
    /// measures its quiet from here, as the handler's `last` does.
    last: Cell<Duration>,
}

/// The writer's measure of quiet: the real server's elapsed time, or the time
/// a test sets - the 15 s rule must be testable without waiting out 15 s.
struct IdleClock {
    /// The system clock's zero point: the instant the writer was made.
    started: Instant,
    /// The hand-set now; while it is set, the system clock is ignored.
    hand: Option<Cell<Duration>>,
}

impl IdleClock {
    fn system() -> Self {
        Self {
            started: Instant::now(),
            hand: None,
        }
    }

    fn now(&self) -> Duration {
        self.hand.as_ref().map_or_else(|| self.started.elapsed(), Cell::get)
    }

    #[cfg(test)]
    fn hand_set(now: Duration) -> Self {
        Self {
            started: Instant::now(),
            hand: Some(Cell::new(now)),
        }
    }

    #[cfg(test)]
    fn set(&self, now: Duration) {
        if let Some(hand) = &self.hand {
            hand.set(now);
        }
    }
}

impl ResponsesAnswer {
    fn new(assembler: Assembler, stopping: error_map::Stopping) -> Self {
        let clock = IdleClock::system();
        let last = Cell::new(clock.now());
        Self {
            assembler,
            opened: false,
            stopping,
            clock,
            last,
        }
    }

    /// A writer whose clock a test turns by hand, starting at `now`.
    #[cfg(test)]
    fn quiet(now: Duration) -> Self {
        let request = Map::new();
        let model = String::from("basalt");
        let clock = IdleClock::hand_set(now);
        let last = Cell::new(clock.now());
        Self {
            assembler: Assembler::new(
                Start {
                    req: &request,
                    model: &model,
                    prompt_tokens: 0,
                    names: Vec::new(),
                    encrypted: false,
                    want_lp: false,
                    id: String::from("resp_test"),
                    created_at: 0,
                },
                random_ids(),
            ),
            opened: false,
            stopping: error_map::running(),
            clock,
            last,
        }
    }

    /// The assembler's events as frames, one [`frame`] each.
    fn frames(events: Vec<Event>) -> Vec<String> {
        events.into_iter().map(|event| frame(&event)).collect()
    }

    /// The quiet of the idle beat starts over when the writer gave the
    /// stream an event (`serve/handler.py` 1215-1217): a call that made no
    /// frame is no event and resets nothing.
    fn note_frames(&mut self, frames: &[String]) {
        if !frames.is_empty() {
            self.last.set(self.clock.now());
        }
    }

    /// The second the Python stamps `completed_at` with.
    fn now() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |since| since.as_secs())
    }
}

impl AnswerWriter for ResponsesAnswer {
    fn opening(&mut self) -> Vec<String> {
        self.opened = true;
        let frames = Self::frames(self.assembler.start());
        self.note_frames(&frames);
        frames
    }

    fn delta(&mut self, delta: &Delta) -> Vec<String> {
        let frames = Self::frames(self.assembler.delta(delta));
        self.note_frames(&frames);
        frames
    }

    fn finish(&mut self, end: &End) -> Vec<String> {
        if end.finish_reason == FinishReason::Cancel {
            // Python skips the finish on a cancel (`serve/handler.py`
            // 1166-1167: the finish rides only when `done["finish"] !=
            // "cancel"`): the stream ends after the last event, with no
            // `response.completed`.
            return Vec::new();
        }
        // The reasoning count is the engine's own measure, and it travels as
        // data on the `Usage` (IR-2): the Python's service loop tallies the
        // tokens it produces while its parser sits in the reasoning state
        // (`serve/service.py` 2011), answers it as the `DONE`'s
        // `reasoning_tokens` (2381), and the finish reports it -
        // `usage.output_tokens_details.reasoning_tokens` from
        // `done.get("reasoning_tokens", 0)` (`serve/api/responses.py`
        // 622-625). The route never counts the reasoning text it forwarded:
        // that would fake the engine's measure.
        let frames =
            Self::frames(
                self.assembler
                    .finish(end.finish_reason, end.usage, end.usage.reasoning_tokens, Self::now()),
            );
        self.note_frames(&frames);
        frames
    }

    /// A failure after the headers: the table's frame for the cause and the
    /// phase the driver routes it to - a refusal that landed after the
    /// headers, or the engine's own failure of an opened answer.
    fn failed(&mut self, error: &Error) -> Vec<String> {
        let phase = error_map::frame_phase(self.opened, &error.cause);
        let cell = error_map::cell(Route::Responses, phase, &error.cause);
        let text = error_map::words(&cell, &error.message, &error.cause, (self.stopping)());
        match cell.shape {
            Shape::Frame(FrameKind::ResponsesBare) => {
                // The refusal that lands after the headers went out: Python's
                // `do_POST` arm answers its body through `_json` into
                // `_stream_error` (`serve/handler.py` 421-430) - the bare
                // `event: error` frame whose `code` is `err.get("code")` of
                // that body: the code of the Responses body this refusal
                // answers before headers, `null` for the two-key ones - and
                // no `response.failed`, which is an opened answer's engine
                // failure's frame. A start-time engine error of an answer that
                // never opened rides this frame too (do_POST's or
                // `_responses`' arm through `_json`).
                let code = match cell.code {
                    Code::Fixed(c) => format!("\"{c}\""),
                    Code::ContextIfNamed if text.contains("context") => "\"context_length_exceeded\"".to_string(),
                    Code::None | Code::ContextIfNamed => "null".to_string(),
                };
                let data = format!(
                    "{{\"type\": \"error\", \"code\": {code}, \"message\": {}}}",
                    py_string(&text)
                );
                vec![frame(&Event { kind: "error", data })]
            }
            // The engine's own failure: the items loop's arms
            // (`serve/handler.py` 1224-1227) answer
            // `response.failed` with the `server_error` code, before or after
            // the first event alike - a death's message carries the API's
            // restart hint as the table built it.
            Shape::Body(_) | Shape::Frame(_) | Shape::Hold => {
                let frames = Self::frames(self.assembler.failed(&text, "server_error"));
                self.note_frames(&frames);
                frames
            }
        }
    }

    fn idle(&mut self) -> String {
        // Python's loop (`serve/handler.py` 1206-1219): a tick whose quiet
        // has not filled 15 s writes only the SSE comment - which resets no
        // client timer and so resets nothing here either; past 15 s the tick
        // is the `response.in_progress` event, and the quiet starts over.
        let now = self.clock.now();
        if now.saturating_sub(self.last.get()) < IN_PROGRESS_AFTER {
            return KEEP_ALIVE.to_string();
        }
        self.last.set(now);
        frame(&self.assembler.in_progress())
    }

    fn idle_every(&self) -> Duration {
        // The tick is the engine's heartbeat: a generation quiet for
        // `KEEPALIVE_S` makes `items` yield `None` (`serve/service.py`
        // 1993-1995), and it is that tick the handler's beat above rides.
        KEEPALIVE_S
    }

    fn collected(&mut self) -> String {
        self.assembler.snapshot()
    }
}

#[cfg(test)]
mod tests {
    use super::super::turn::EngineCause;
    use super::{
        error_body, plain_error_body, AnswerWriter, Cause, Delta, Duration, Error, Format, IdleClock, RefusalCause,
        ResponsesAnswer, ResponsesFormat, StatusCode, IN_PROGRESS_AFTER,
    };
    use serde_json::Map;

    #[test]
    fn the_id_is_drawn_once_and_stable() {
        let format = ResponsesFormat::new(Map::new(), &[], false, false, super::super::error_map::running());
        let first = Format::id(&format, super::TurnId(7));
        assert!(first.starts_with("resp_"), "{first}");
        assert_eq!(Format::id(&format, super::TurnId(7)), first);
        assert_eq!(
            Format::id(&format, super::TurnId(9)),
            first,
            "the id is per request, not per turn"
        );
    }
    /// Python re-raises a `ValueError` out of `primed` unconditionally
    /// (`serve/prompt.py` 154-157, `serve/handler.py` 851-853), so no start
    /// answer of this table may `Hold` one: both `ValueError` families - the
    /// refused 4xx and the failed ERR - are refusals, and only the death (no
    /// `ValueError`) holds. The driver's seam refuses whatever a table said;
    /// this pins that the seam is not needed on this route's own words.
    #[test]
    fn the_start_table_holds_no_value_error() {
        let format = ResponsesFormat::new(Map::new(), &[], false, false, super::super::error_map::running());
        super::super::error_map::assert_start_refuses_value_errors(|error| Format::start_error(&format, error));
    }
    /// Python's idle beat (`serve/handler.py` 1206-1219) as the writer
    /// repeats it: a tick inside the 15 s is the bare SSE comment, a tick
    /// past it is the `response.in_progress` event that starts the quiet
    /// over, and a real event resets the clock like any event does.
    #[test]
    fn a_quiet_stream_beats_the_comment_until_the_fifteen_is_full() {
        let mut writer = ResponsesAnswer::quiet(Duration::ZERO);
        assert!(
            writer
                .opening()
                .iter()
                .any(|frame| frame.starts_with("event: response.created")),
            "the stream opens"
        );
        writer.clock.set(Duration::from_secs(10));
        assert!(
            writer.idle().starts_with(": keep-alive\n\n"),
            "a tick before the fifteen is the comment"
        );
        writer.clock.set(Duration::from_secs(11));
        assert!(
            writer.idle().starts_with(": keep-alive\n\n"),
            "two quiet ticks: still the comment"
        );
        writer.clock.set(Duration::from_secs(16));
        assert!(
            writer.idle().starts_with("event: response.in_progress\ndata: "),
            "the tick past the fifteen is the event"
        );
        writer.clock.set(Duration::from_secs(26));
        assert!(
            writer.idle().starts_with(": keep-alive\n\n"),
            "the in_progress reset the quiet like any event"
        );
        writer.clock.set(Duration::from_secs(29));
        writer.delta(&Delta {
            content: "a".to_owned(),
            ..Delta::default()
        });
        writer.clock.set(Duration::from_secs(31));
        assert!(
            writer.idle().starts_with(": keep-alive\n\n"),
            "a delta reset the quiet: sixteen seconds after the event is not fifteen after the delta"
        );
        writer.clock.set(IN_PROGRESS_AFTER + Duration::from_secs(30));
        assert!(
            writer.idle().starts_with("event: response.in_progress\ndata: "),
            "fifteen seconds after the delta the beat is the event again"
        );
    }

    /// A delta that makes no frame is no event: Python resets its quiet only
    /// when it sends one (`serve/handler.py` 1215-1217), so a frameless delta
    /// does not delay the `response.in_progress`.
    #[test]
    fn a_frameless_delta_does_not_delay_the_in_progress() {
        let mut writer = ResponsesAnswer::quiet(Duration::ZERO);
        assert!(
            writer
                .opening()
                .iter()
                .any(|frame| frame.starts_with("event: response.created")),
            "the stream opens"
        );
        writer.clock.set(Duration::from_secs(10));
        let frames = writer.delta(&Delta::default());
        assert!(frames.is_empty(), "an empty delta makes no frame");
        writer.clock.set(Duration::from_secs(16));
        assert!(
            writer.idle().starts_with("event: response.in_progress\ndata: "),
            "the frameless delta did not reset the quiet"
        );
    }

    /// A, before headers: the body each cause answers - the Python's arms
    /// (`serve/handler.py` 1138-1190) mapped to this route's body. The
    /// status is the shared table's, not this function's.
    #[test]
    fn the_cause_picks_the_body_by_the_python_arm() {
        let format = ResponsesFormat::new(Map::new(), &[], false, false, super::super::error_map::running());
        // The busy refusal: the Responses body with the `model_busy` code
        // (1144-1146).
        assert_eq!(
            format.error_body_cause(
                StatusCode::CONFLICT,
                "server_error",
                "the model is busy",
                &Cause::Refused(RefusalCause::ModelBusy),
            ),
            error_body("the model is busy", "server_error", None, Some("model_busy")),
        );
        // `GpuBusy` (the `_nowhere` and the wake-blocked with it) and
        // `EngineStuck`: the Responses body, type and code `server_error`, the
        // message as it came (1147-1149).
        for cause in [RefusalCause::GpuBusy, RefusalCause::EngineStuck] {
            assert_eq!(
                format.error_body_cause(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "server_error",
                    "the card is held",
                    &Cause::Refused(cause.clone()),
                ),
                error_body("the card is held", "server_error", None, Some("server_error")),
                "{cause:?} answers the Responses body",
            );
        }
        // The router's `EngineDied`: the plain `str(e)` the `Outcome` carries on
        // the cause, not the hinted message the table built for the chat arm
        // (1147-1149).
        assert_eq!(
            format.error_body_cause(
                StatusCode::SERVICE_UNAVAILABLE,
                "server_error",
                "basalt did not load: exit status 1; the next request restarts it",
                &Cause::Refused(RefusalCause::EngineDied {
                    plain_message: "basalt did not load: exit status 1".to_string(),
                }),
            ),
            error_body(
                "basalt did not load: exit status 1",
                "server_error",
                None,
                Some("server_error"),
            ),
            "the router's EngineDied answers the plain message, no hint",
        );
        // The RAM refusal and its two-key siblings (`_starting` 432-433, the
        // `do_POST` arms 871-873): the two-key body.
        for cause in [
            RefusalCause::RamShort,
            RefusalCause::ModelUnavailable,
            RefusalCause::Other,
        ] {
            assert_eq!(
                format.error_body_cause(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "server_error",
                    "A did not load",
                    &Cause::Refused(cause.clone()),
                ),
                plain_error_body("server_error", "A did not load"),
                "{cause:?} answers the two-key body",
            );
        }
        // The engine's failures: the Responses body with the `server_error`
        // code - the death's hint rides the message as the table built it
        // (1181-1186).
        for cause in [EngineCause::Died, EngineCause::Failed] {
            assert_eq!(
                format.error_body_cause(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "server_error",
                    "exit status 1; the next request restarts it",
                    &Cause::Engine(cause),
                ),
                error_body(
                    "exit status 1; the next request restarts it",
                    "server_error",
                    None,
                    Some("server_error"),
                ),
                "{cause:?} answers the Responses body",
            );
        }
        // The engine's 4xx refusal of this request: the `ResponsesError`
        // with the `input` param, the context code when the message names
        // the context (1186-1188).
        assert_eq!(
            format.error_body_cause(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "the context is too long",
                &Cause::Engine(EngineCause::Refused),
            ),
            error_body(
                "the context is too long",
                "invalid_request_error",
                Some("input"),
                Some("context_length_exceeded"),
            ),
        );
        assert_eq!(
            format.error_body_cause(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "the engine refused",
                &Cause::Engine(EngineCause::Refused),
            ),
            error_body("the engine refused", "invalid_request_error", Some("input"), None),
        );
    }

    /// The frames `failed` answers by the cause: a refusal is the bare
    /// `event: error` frame whose `code` is that body's `error.code` - the
    /// code of the body the refusal answers before headers, `null` for the
    /// two-key ones - and an engine failure is `response.failed` with the
    /// `server_error` code and the message as the table built it
    /// (`serve/handler.py` 421-430, 1226-1230).
    fn refusal_error(cause: RefusalCause) -> Error {
        Error {
            status: StatusCode::SERVICE_UNAVAILABLE,
            kind: "server_error".to_owned(),
            message: "the refusal's words".to_owned(),
            cause: Cause::Refused(cause),
            overflow: None,
        }
    }

    #[test]
    fn the_cause_picks_the_failed_frame() {
        let mut writer = ResponsesAnswer::quiet(Duration::ZERO);
        let refusal = refusal_error;
        // The busy refusal: its body's code.
        let frames = writer.failed(&refusal(RefusalCause::ModelBusy));
        assert_eq!(1, frames.len(), "{frames:?}");
        assert!(
            frames[0].starts_with("event: error\ndata: ") && frames[0].contains("\"code\": \"model_busy\""),
            "{frames:?}"
        );
        // `GpuBusy` and `EngineStuck`: the Responses body's code.
        for cause in [RefusalCause::GpuBusy, RefusalCause::EngineStuck] {
            let frames = writer.failed(&refusal(cause.clone()));
            assert_eq!(1, frames.len(), "{frames:?}");
            assert!(
                frames[0].starts_with("event: error\ndata: ")
                    && frames[0].contains("\"code\": \"server_error\"")
                    && frames[0].contains("the refusal's words"),
                "{cause:?}: {frames:?}"
            );
        }
        // The router's `EngineDied`: the bare frame carries the plain `str(e)`
        // the `Outcome` carries on the cause, not the hinted message the table
        // built (1147-1149).
        let frames = writer.failed(&Error {
            status: StatusCode::SERVICE_UNAVAILABLE,
            kind: "server_error".to_owned(),
            message: "basalt did not load: exit status 1; the next request restarts it".to_owned(),
            cause: Cause::Refused(RefusalCause::EngineDied {
                plain_message: "basalt did not load: exit status 1".to_owned(),
            }),
            overflow: None,
        });
        assert_eq!(1, frames.len(), "{frames:?}");
        assert!(
            frames[0].starts_with("event: error\ndata: ")
                && frames[0].contains("\"code\": \"server_error\"")
                && frames[0].contains("basalt did not load: exit status 1")
                && !frames[0].contains("the next request restarts it"),
            "the plain message, no hint: {frames:?}"
        );
        // The RAM refusal and its two-key siblings: no code in that body.
        for cause in [
            RefusalCause::RamShort,
            RefusalCause::ModelUnavailable,
            RefusalCause::Other,
        ] {
            let frames = writer.failed(&refusal(cause.clone()));
            assert_eq!(1, frames.len(), "{frames:?}");
            assert!(
                frames[0].starts_with("event: error\ndata: ") && frames[0].contains("\"code\": null"),
                "{cause:?}: {frames:?}"
            );
        }
        // A start-time engine error after a beat: `primed` re-raises it, so
        // it is the bare frame - never `response.failed`.
        for (cause, message, code) in [
            (EngineCause::Failed, "the engine failed", "\"server_error\""),
            (
                EngineCause::Refused,
                "prompt (9 tokens) exceeds the context",
                "\"context_length_exceeded\"",
            ),
            (EngineCause::Refused, "bad request: grammar", "null"),
        ] {
            let mut unopened = ResponsesAnswer::quiet(Duration::ZERO);
            let frames = unopened.failed(&Error {
                status: StatusCode::INTERNAL_SERVER_ERROR,
                kind: "internal_error".to_owned(),
                message: message.to_owned(),
                cause: Cause::Engine(cause),
                overflow: None,
            });
            assert_eq!(
                vec![format!(
                    "event: error\ndata: {{\"type\": \"error\", \"code\": {code}, \"message\": \"{message}\"}}\n\n"
                )],
                frames,
                "{cause:?} after a beat: handler.py 418-430"
            );
        }
        // The engine's failures once opened: `response.failed`, never bare.
        let _ = writer.opening();
        for cause in [EngineCause::Died, EngineCause::Failed, EngineCause::Refused] {
            let error = Error {
                status: StatusCode::SERVICE_UNAVAILABLE,
                kind: "internal_error".to_owned(),
                message: "exit status 1; the next request restarts it".to_owned(),
                cause: Cause::Engine(cause),
                overflow: None,
            };
            let frames = writer.failed(&error);
            assert!(
                frames
                    .iter()
                    .any(|frame| frame.starts_with("event: response.failed\ndata: ")
                        && frame.contains("\"code\": \"server_error\"")
                        && frame.contains("exit status 1; the next request restarts it")),
                "{cause:?}: {frames:?}"
            );
            assert!(
                !frames.iter().any(|frame| frame.starts_with("event: error\n")),
                "{cause:?}: {frames:?}"
            );
        }
    }

    /// A refusal answered before any header carries the table's status and
    /// retry ask, never the status the shared table put on the `Error`: each
    /// error here carries a deliberately wrong 418, and the head must still be
    /// Python's (`serve/handler.py` 1142-1149 for the router's refusals,
    /// `_starting` 431-433 for `RamShort`, 872-873 for `ModelUnavailable`; 851-853
    /// / 1175-1177 for a start-time engine error).
    #[test]
    fn the_refusal_head_is_the_table_s_not_the_error_s() {
        let format = ResponsesFormat::new(Map::new(), &[], false, false, super::super::error_map::running());
        super::super::error_map::assert_refusal_heads(&format);
    }

    /// `_died` on the Responses arms (`serve/handler.py` 1182, 1225): the
    /// hint while the router runs, the bare `str(e)` once it is stopping.
    #[test]
    fn a_death_s_words_follow_the_router_stopping() {
        super::super::error_map::assert_died_words(&|stopping| {
            Box::new(ResponsesFormat::new(Map::new(), &[], false, false, stopping))
        });
    }

    /// B, collected: the status the collect arm answers - the death keeps the
    /// table's 503, the engine's other failures are 500
    /// (`serve/handler.py` 1181-1186), and the 4xx refusal keeps its own
    /// status (1186-1188).
    #[test]
    fn the_collect_status_is_the_python_arm_s() {
        let format = ResponsesFormat::new(Map::new(), &[], false, false, super::super::error_map::running());
        let error = |status: StatusCode, cause: Cause| Error {
            status,
            kind: "server_error".to_owned(),
            message: "the engine's words".to_owned(),
            cause,
            overflow: None,
        };
        assert_eq!(
            StatusCode::SERVICE_UNAVAILABLE,
            format
                .collected_error(&error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    Cause::Engine(EngineCause::Died)
                ))
                .0,
            "handler 1181-1183"
        );
        assert_eq!(
            StatusCode::INTERNAL_SERVER_ERROR,
            format
                .collected_error(&error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    Cause::Engine(EngineCause::Failed)
                ))
                .0,
            "handler 1184-1186"
        );
        assert_eq!(
            StatusCode::BAD_REQUEST,
            format
                .collected_error(&error(StatusCode::BAD_REQUEST, Cause::Engine(EngineCause::Refused)))
                .0,
            "handler 1186-1188"
        );
    }

    #[test]
    fn the_hand_clock_holds_what_the_test_sets() {
        let clock = IdleClock::hand_set(Duration::from_secs(3));
        assert_eq!(Duration::from_secs(3), clock.now());
        clock.set(Duration::from_secs(9));
        assert_eq!(Duration::from_secs(9), clock.now());
    }
}
