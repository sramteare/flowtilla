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
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::body::to_bytes;
use axum::extract::{Request, State};
use axum::http::{header, StatusCode};
use axum::response::Response;
use serde_json::{Map, Value};

use flowtilla_api::affinity::{pool_prefix, session_digest, session_key};
use flowtilla_api::errors::py_string;
use flowtilla_api::openai::request::{truthy, unknown_model_body, ChatDefaults};
use flowtilla_api::responses::assembler::{random_ids, Assembler, CallKind, CallName, Event, Start};
use flowtilla_api::responses::request::{error_body, responses_request, stored_response_not_found, ToolKind};
use flowtilla_engine::generate::{Delta, FinishReason};
use flowtilla_engine::outcome::EngineError;
use flowtilla_router::api::TurnId;

use super::body::json_response;
use super::gates::api_gates;
use super::pyjson::{decode_error, strip_utf8_bom, value_error};
use super::turn::{
    chat_body_bytes, collect_response, engine_cause, generate, header_pairs, py_str, sse_response, AnswerWriter, Ask,
    Cause, End, EngineCause, Error, Format, Meta, RefusalCause, StartError, HTTP_BODY_S, KEEPALIVE_S, KEEP_ALIVE,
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
    let (headers, fields) = match gated_body(&shared, &path, req).await {
        Ok(asked) => asked,
        Err(answer) => return answer,
    };
    answer_turn(&shared, headers, fields).await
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
    let (headers, fields) = match gated_body(&shared, &path, req).await {
        Ok(asked) => asked,
        Err(answer) => return answer,
    };
    if nested {
        return json_response(StatusCode::NOT_FOUND, &stored_response_not_found());
    }
    answer_turn(&shared, headers, fields).await
}

/// The `do_POST` part every `/v1/responses` request shares: the gates and the
/// body, in that order (`serve/handler.py` 655-659), with the header pairs the
/// session key is drawn from. `Err` is the answer to send instead.
async fn gated_body(
    shared: &Shared,
    path: &str,
    req: Request,
) -> Result<(Vec<(String, String)>, Map<String, Value>), Response> {
    let (parts, body) = req.into_parts();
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
    Ok((headers, fields))
}

/// What the parsed `/v1/responses` body does: model, session, the translation
/// and the turn - the `_responses` body itself (`serve/handler.py` 1144-1237).
async fn answer_turn(shared: &Shared, headers: Vec<(String, String)>, fields: Map<String, Value>) -> Response {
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
    // The hosted tool types of `include` are left out of the generation
    // (`ask.hosted_skipped`): Python warns about each on stdout
    // (`serve/handler.py` 1246-1252 `_responses_prepare`), which has no
    // counterpart in this server's logging.
    let ask = match responses_request(
        &fields,
        session.clone(),
        &ChatDefaults::default(),
        shared.cfg.gbnf_grammar,
    ) {
        Ok(ask) => ask,
        // Every refusal is the 400 the translation carries (`ResponsesError`
        // is raised at 400 by construction); its body is Python's 4-key body.
        Err(e) => return json_response(StatusCode::BAD_REQUEST, &e.body()),
    };
    // The prefix the join is weighed with, read off the request's own
    // conversation before the body moves into the format.
    let prefix = responses_prefix(&fields);
    let format: Arc<dyn Format> = Arc::new(ResponsesFormat::new(fields, &ask.names, ask.encrypted));
    let ask = Ask {
        model,
        prefix,
        gen_request: ask.gen,
        session: session.as_deref().map(session_digest),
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
}

impl ResponsesFormat {
    fn new(
        fields: Map<String, Value>,
        names: &[(String, flowtilla_api::responses::request::ToolName)],
        encrypted: bool,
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
        }
    }
}

impl Format for ResponsesFormat {
    fn id(&self, _turn: TurnId) -> String {
        // Python's `responses.new_id("resp")` (`serve/api/responses.py`
        // 51-53): `resp_` plus 32 hex characters.
        random_ids()("resp")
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
                id: meta.id,
                created_at: meta.created,
            },
            random_ids(),
        );
        Box::new(ResponsesAnswer::new(assembler))
    }

    fn error_body(&self, status: StatusCode, kind: &str, message: &str) -> String {
        // The cause-less fallback: the route's errors always carry one and
        // `Error::render` goes through [`Format::error_body_cause`], so a
        // caller without a cause gets the two-key shape of a refusal no
        // Python exception names.
        self.error_body_cause(status, kind, message, &Cause::Refused(RefusalCause::Other))
    }

    fn error_body_cause(&self, _status: StatusCode, _kind: &str, message: &str, cause: &Cause) -> String {
        // The arms of this route, by the cause - not by a word in the
        // message:
        // - a `ModelBusy` refusal is the Responses body with the `model_busy`
        //   code at the table's 409 (`serve/handler.py` 1144-1146);
        // - the RAM refusal is `_starting`: the two-key body at the table's
        //   503, the `Retry-After` riding the route's answer (432-433,
        //   845-846, rule R4.10);
        // - `GpuBusy` (the `_nowhere` 503 and the wake-blocked with it),
        //   `EngineStuck` and the router's `EngineDied` are the Responses
        //   body, type and code `server_error`, the message as it came and
        //   no restart hint (1147-1149);
        // - `ModelUnavailable` is not caught by `_responses`: the `do_POST`
        //   arm's two-key 503 without the retry ask (872-873);
        // - an engine death on a collect is the Responses body with the
        //   `server_error` code at the table's 503, the message carrying the
        //   API's restart hint as it built it (1181-1183);
        // - any other engine error is the Responses body with the
        //   `server_error` code - the collect arm's 500, which
        //   [`Format::collected_error`] sets (1184-1186);
        // - the engine's 4xx refusal of this request is the `ResponsesError`:
        //   the `input` param, the context code when the message names the
        //   context (1186-1188).
        match cause {
            Cause::Refused(refusal) => match refusal {
                RefusalCause::ModelBusy => error_body(message, "server_error", None, Some("model_busy")),
                RefusalCause::RamShort | RefusalCause::ModelUnavailable | RefusalCause::Other => {
                    plain_error_body("server_error", message)
                }
                RefusalCause::GpuBusy | RefusalCause::EngineStuck => {
                    error_body(message, "server_error", None, Some("server_error"))
                }
                // The router's `EngineDied`: the prepare arm's `str(e)` - the
                // plain message the `Outcome` carries on the cause, before the
                // API's `died()` wraps it with the restart hint for the chat arm
                // (`serve/handler.py` 1147-1149).
                RefusalCause::EngineDied { plain_message } => {
                    error_body(plain_message, "server_error", None, Some("server_error"))
                }
            },
            Cause::Engine(engine) => match engine {
                EngineCause::Died | EngineCause::Failed => {
                    error_body(message, "server_error", None, Some("server_error"))
                }
                EngineCause::Refused => error_body(
                    message,
                    "invalid_request_error",
                    Some("input"),
                    if message.contains("context") {
                        Some("context_length_exceeded")
                    } else {
                        None
                    },
                ),
            },
        }
    }

    fn collected_error(&self, error: &Error) -> (StatusCode, String) {
        // The collect arm's statuses (`serve/handler.py` 1181-1188): the
        // engine's 5xx and its other failures are 500, not the shared table's
        // 503; the death keeps its 503; the engine's refusal of the request is
        // `ResponsesError(str(e), "input", ...)`, whose status is 400 whatever
        // the engine's own 4xx was (basalt @ 0db0a4faa
        // `serve/api/responses.py` 39).
        let status = match &error.cause {
            Cause::Engine(EngineCause::Failed) => StatusCode::INTERNAL_SERVER_ERROR,
            Cause::Engine(EngineCause::Refused) => StatusCode::BAD_REQUEST,
            Cause::Refused(_) | Cause::Engine(EngineCause::Died) => error.status,
        };
        (
            status,
            self.error_body_cause(status, &error.kind, &error.message, &error.cause),
        )
    }

    fn start_error(&self, error: &EngineError) -> StartError {
        // An error the engine call raised before its first event. Python's
        // `primed` (basalt @ 0db0a4faa `serve/prompt.py` 136-162) treats the
        // same three kinds this way when it waits for the prompt count:
        // - a death (the start error and the bound run out with it, all
        //   `EngineDied`) is held and raised inside the replay, so it rides
        //   the stream like any mid-stream death (`serve/handler.py`
        //   1226-1227);
        // - the engine's refusal of this request is a plain `ValueError`
        //   (`request_err`, `serve/engine/process.py` 200-209), re-raised at
        //   once; `_responses`' own arm answers it 400 with the `input` param
        //   (1175-1177);
        // - any other `EngineError` is re-raised at once; the `do_POST` arm
        //   answers it 500 with the Responses body (851-856).
        // The turn driver has no `primed` wait of its own: it commits a
        // stream's headers once the engine call returns (or on a queue beat),
        // without waiting for the first event, so an engine error that arrives
        // as the first stream event (not from the call) is answered after them.
        // That gap is the driver's, filed for lane D (LD0).
        match engine_cause(error) {
            EngineCause::Died => StartError::Hold,
            EngineCause::Refused => StartError::Refuse(Error {
                status: StatusCode::BAD_REQUEST,
                kind: "invalid_request_error".to_string(),
                message: error.to_string(),
                cause: Cause::Engine(EngineCause::Refused),
            }),
            EngineCause::Failed => StartError::Refuse(Error {
                status: StatusCode::INTERNAL_SERVER_ERROR,
                kind: "server_error".to_string(),
                message: error.to_string(),
                cause: Cause::Engine(EngineCause::Failed),
            }),
        }
    }

    fn route(&self) -> &'static str {
        "responses"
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
/// `failed` answers by the error's [`Cause`], not by whether the stream had
/// opened: a refusal rides `_stream_error`'s bare frame and an engine failure
/// rides `response.failed` alike, before or after the first event alike
/// (`serve/handler.py` 418-430, 1226-1230).
struct ResponsesAnswer {
    assembler: Assembler,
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
    fn new(assembler: Assembler) -> Self {
        let clock = IdleClock::system();
        let last = Cell::new(clock.now());
        Self { assembler, clock, last }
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
                    id: String::from("resp_test"),
                    created_at: 0,
                },
                random_ids(),
            ),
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

    fn failed(&mut self, error: &Error) -> Vec<String> {
        match &error.cause {
            Cause::Refused(refusal) => {
                // The refusal that lands after the headers went out: Python's
                // `do_POST` arm answers its body through `_json` into
                // `_stream_error` (`serve/handler.py` 421-430) - the bare
                // `event: error` frame whose `code` is `err.get("code")` of
                // that body: the code of the Responses body this refusal
                // answers before headers, `null` for the two-key ones - and
                // no `response.failed`, which is an engine failure's frame.
                let code = match refusal {
                    RefusalCause::ModelBusy => "\"model_busy\"",
                    RefusalCause::GpuBusy | RefusalCause::EngineStuck | RefusalCause::EngineDied { .. } => {
                        "\"server_error\""
                    }
                    RefusalCause::RamShort | RefusalCause::ModelUnavailable | RefusalCause::Other => "null",
                };
                // The router's `EngineDied` answers the plain `str(e)` the
                // `Outcome` carries on the cause, not the hinted message the
                // API's table built for the chat arm (`serve/handler.py`
                // 1147-1149); every other refusal's words are the error's own.
                let message = match refusal {
                    RefusalCause::EngineDied { plain_message } => plain_message.as_str(),
                    RefusalCause::ModelBusy
                    | RefusalCause::RamShort
                    | RefusalCause::GpuBusy
                    | RefusalCause::EngineStuck
                    | RefusalCause::ModelUnavailable
                    | RefusalCause::Other => error.message.as_str(),
                };
                let data = format!(
                    "{{\"type\": \"error\", \"code\": {code}, \"message\": {}}}",
                    py_string(message)
                );
                vec![frame(&Event { kind: "error", data })]
            }
            Cause::Engine(_) => {
                // The engine's own failure: the items loop's arms
                // (`serve/handler.py` 1131-1134, 1226-1230) answer
                // `response.failed` with the `server_error` code, before or
                // after the first event alike - a death's message carries the
                // API's restart hint as the table built it.
                let frames = Self::frames(self.assembler.failed(&error.message, "server_error"));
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
    use super::{
        error_body, plain_error_body, AnswerWriter, Cause, Delta, Duration, EngineCause, Error, Format, IdleClock,
        RefusalCause, ResponsesAnswer, ResponsesFormat, StatusCode, IN_PROGRESS_AFTER,
    };
    use serde_json::Map;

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
        let format = ResponsesFormat::new(Map::new(), &[], false);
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
    #[test]
    fn the_cause_picks_the_failed_frame() {
        let mut writer = ResponsesAnswer::quiet(Duration::ZERO);
        let refusal = |cause: RefusalCause| Error {
            status: StatusCode::SERVICE_UNAVAILABLE,
            kind: "server_error".to_owned(),
            message: "the refusal's words".to_owned(),
            cause: Cause::Refused(cause),
        };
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
        // The engine's failures: `response.failed` with the `server_error`
        // code - never the bare frame, and never the engine's own type.
        for cause in [EngineCause::Died, EngineCause::Failed, EngineCause::Refused] {
            let error = Error {
                status: StatusCode::SERVICE_UNAVAILABLE,
                kind: "internal_error".to_owned(),
                message: "exit status 1; the next request restarts it".to_owned(),
                cause: Cause::Engine(cause),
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

    /// B, collected: the status the collect arm answers - the death keeps the
    /// table's 503, the engine's other failures are 500
    /// (`serve/handler.py` 1181-1186), and the 4xx refusal keeps its own
    /// status (1186-1188).
    #[test]
    fn the_collect_status_is_the_python_arm_s() {
        let format = ResponsesFormat::new(Map::new(), &[], false);
        let error = |status: StatusCode, cause: Cause| Error {
            status,
            kind: "server_error".to_owned(),
            message: "the engine's words".to_owned(),
            cause,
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
