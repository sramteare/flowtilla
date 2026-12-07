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
//! The bodies are built by hand, as [`super::body`]'s are, so the key order is
//! the Python's.

use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::{Duration, UNIX_EPOCH};

use axum::body::{Body, Bytes};
use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::Response;
use flowtilla_api::affinity::{pool_prefix, session_digest, session_key};
use flowtilla_api::errors::{engine_status_and_body, retry_after_secs, status_and_body};
use flowtilla_engine::generate::{FinishReason, GenEvent, GenRequest, GenStream, Lease};
use flowtilla_engine::outcome::EngineError;
use flowtilla_router::actor::{ReplyWaiter, RouterError, RouterHandle};
use flowtilla_router::core::types::{Generation, ModelId, ReplicaId, Reply, TurnId};
use futures_util::{Stream, TryStreamExt};
use serde_json::Value;
use tokio::sync::{mpsc, oneshot};

use super::body::{await_reply, confused_reply, err_body, json_response, outcome_response, q, router_error_response};
use super::gates::api_gates;
use super::{await_name, Shared};

/// The body cap of a chat request: the Python's `shared.max_payload`
/// (`serve/server.py` 620-622, `--max-payload-mib`, whose default is 256). Not
/// the control cap - a chat body carries the whole conversation.
const CHAT_BODY_MAX: usize = 256 << 20;
/// The cap as the 413 names it (`serve/handler.py` 116-117 `_size_text`).
const CHAT_SIZE_TEXT: &str = "256 MiB";
/// How long a stream may go without progress before the request is taken as
/// gone: the Python's 60 s socket timeout (`serve/server.py`), which cuts a
/// client whose connection died without a close.
const WRITE_STALL: Duration = Duration::from_secs(60);
/// The Python's `HTTP_BODY_S` (`serve/handler.py` 96): `timeout = HTTP_BODY_S`
/// (`serve/handler.py` 158) is put on the connection by `setup`, so every
/// header and body read carries it, and `_read` (`serve/handler.py` 226-231)
/// turns a read that stops arriving into the 408 `BadBody`
/// "the request body stopped arriving" with `close_connection = True`. Like
/// the socket timeout it bounds one blocked read, not the whole upload: a
/// client that keeps sending may take as long as it likes.
const HTTP_BODY_S: Duration = Duration::from_secs(60);
/// How long to wait for the engine to release a request once the handler has
/// stopped reading it, before ending the turn anyway. The engine reports its
/// end from its own task; this bound only stops a wedged engine from holding
/// the turn forever.
const RELEASE_WAIT: Duration = Duration::from_secs(5);
/// The SSE frame channel's depth, the same 64 the token channel carries
/// ([`TOKEN_CHANNEL_CAPACITY`][flowtilla_engine::generate::TOKEN_CHANNEL_CAPACITY]).
const FRAME_CHANNEL: usize = 64;

/// What an answer needs to name itself: the generation the lease ran under,
/// and the answer's own id, model and time. The grant's turn and replica -
/// what ending the turn names - travel on the [`TurnGuard`], not here.
struct Answer {
    generation: Generation,
    id: String,
    model: String,
    created: u64,
}

/// Why a request never reached its engine, in the two shapes a route answers
/// it with: the status, the body and the `Retry-After` of the answer a request
/// that is refused before its SSE headers go out gets, and the body alone once
/// a streamed answer's headers are out - by then its refusal rides the stream
/// instead of a status code.
#[derive(Clone)]
struct Refusal {
    status: StatusCode,
    body: String,
    retry_after: Option<u64>,
}

/// The answer of a request refused while it still had no headers on the wire:
/// the shape a request that is not streamed gets, with [`retry_after_secs`]'s
/// header where a refusal asks for a retry (rule R4.10).
fn refusal_response(refusal: &Refusal) -> Response {
    let mut response = json_response(refusal.status, &refusal.body);
    if let Some(secs) = refusal.retry_after {
        if let Ok(value) = HeaderValue::from_str(&secs.to_string()) {
            response.headers_mut().insert(header::RETRY_AFTER, value);
        }
    }
    response
}

/// POST /v1/chat/completions. Python: `serve/handler.py` 1036-1083 `_openai`.
pub(crate) async fn chat_completions(State(shared): State<Shared>, req: Request) -> Response {
    let (ask, streamed) = match admit(&shared, req).await {
        Ok(asked) => asked,
        Err(answer) => return answer,
    };
    if streamed {
        // A streamed answer commits its SSE headers after one queue beat at
        // the latest (`serve/handler.py` 353-363): a request the join or the
        // load refuses inside that beat gets its real status, and only one
        // still waiting when the beat runs out gets headers, the queue's
        // keep-alive beat, and refusals that come after riding the stream.
        sse_response(shared, ask).await
    } else {
        match generate(&shared, ask).await {
            Ok((answer, guard)) => collect_response(answer, guard).await,
            Err(answer) => answer,
        }
    }
}

/// What the request asked for, read before the join.
struct Ask {
    model: ModelId,
    messages: Vec<Value>,
    max_new: u32,
    session: Option<[u8; 16]>,
}

/// Everything before the engine is asked: the gates, the body, the model name
/// and the session key. `Err` is the answer to send instead.
async fn admit(shared: &Shared, req: Request) -> Result<(Ask, bool), Response> {
    let path = req.uri().path().to_string();
    let (parts, body) = req.into_parts();
    api_gates(shared, &path, &parts.headers)?;
    let headers = header_pairs(&parts.headers);
    let req = Request::from_parts(parts, body);
    let fields = json_chat_body(req).await?;
    // Python reads `stream` as truthiness, not as a strict bool:
    // `serve/handler.py` 1053 `bool(req.get("stream"))` and 1061
    // `if not req.get("stream")` make `1`, `"true"`, even `"false"` and a
    // non-empty list a request for SSE.
    let streamed = fields.get("stream").is_some_and(truthy);
    let model = match fields.get("model").and_then(Value::as_str) {
        Some(name) => await_name(shared, name)
            .await
            .map_err(|answer| unknown_model_404(name, answer))?,
        // Python: `_unknown_model` with `name is None` -> "model is required"
        // (`serve/handler.py` 1006-1019).
        None => return Err(json_response(StatusCode::NOT_FOUND, &unknown_model_body(None))),
    };
    let messages = match messages_of(&fields) {
        Ok(messages) => messages,
        // Python raises in `openai_to_messages` (its call is `serve/handler.py`
        // 1037, the first thing `_openai` does) and the `except ValueError`
        // answers 400 `invalid_request_error` (`serve/handler.py` 863-867).
        Err(message) => {
            return Err(json_response(
                StatusCode::BAD_REQUEST,
                &err_body("invalid_request_error", &message),
            ))
        }
    };
    // The budget is checked before anything streams, as Python checks it in
    // `_openai` before `_take_turn` (`serve/handler.py` 1046); a bad one is
    // the `except ValueError` 400 (845-848).
    let max_new = match max_new_of(&fields) {
        Ok(max_new) => max_new,
        Err(message) => {
            return Err(json_response(
                StatusCode::BAD_REQUEST,
                &err_body("invalid_request_error", &message),
            ))
        }
    };
    let session = session_key(
        &headers,
        &shared.cfg.session_headers,
        Some(&Value::Object(fields.clone())),
    )
    .map(|session| session_digest(&session));
    Ok((
        Ask {
            model,
            messages,
            max_new,
            session,
        },
        streamed,
    ))
}

/// The command a request's grant is drawn from: a request holds its model once
/// granted (T1), and every chat request asks for a generation of its own so a
/// pool grant weighs the session (`serve/handler.py` 351:
/// `generation=live is not None`, and `_open_live` always runs before it).
fn join_command(
    shared: &Shared,
    model: ModelId,
    messages: &[Value],
    session: Option<[u8; 16]>,
) -> Result<ReplyWaiter, RouterError> {
    shared.handle.join(
        shared.handle.ids().next_turn(),
        model,
        true,
        true,
        session,
        pool_prefix(Some(messages), ""),
    )
}

/// The join, the grant and the generation call under the lease
/// (`docs/design.md` §3.2). `Err` is the answer to send instead of a
/// generation.
async fn generate(shared: &Shared, ask: Ask) -> Result<(Answer, TurnGuard), Response> {
    let Ask {
        model,
        messages,
        max_new,
        session,
    } = ask;
    let waiter = match join_command(shared, model, &messages, session) {
        Ok(waiter) => waiter,
        Err(err) => return Err(router_error_response(err)),
    };
    let reply = await_reply(shared, waiter).await?;
    let (turn, replica) = match &reply {
        Reply::Granted { turn, replica } => (*turn, *replica),
        Reply::Failed { error, .. } | Reply::Error { error } => return Err(outcome_response(error)),
        Reply::Turn { .. }
        | Reply::Preloaded { .. }
        | Reply::Unloaded { .. }
        | Reply::Reserved { .. }
        | Reply::Released { .. }
        | Reply::Slept { .. }
        | Reply::Cards(_)
        | Reply::Slots(_)
        | Reply::Metrics(_)
        | Reply::History(_)
        | Reply::Stopped => return Err(confused_reply("chat completions", &reply)),
    };
    start_generation(shared, turn, replica, model, &messages, max_new)
        .await
        .map_err(|refusal| json_response(refusal.status, &refusal.body))
}

/// The engine call under the lease and the answer's name
/// (`docs/design.md` §3.2: "The handler submits the request to that replica's
/// engine session with the lease"). Both ways a generation is answered go
/// through it, so a refusal is one shape over the two.
///
/// The guard: a grant's turn is owed its end from the moment it stands,
/// whatever happens after the join - Python's request `finally`
/// (`serve/handler.py` 880-887) calls `router.leave(self.turn)` on every exit,
/// and the one answer every refusal here shares - the turn was granted and
/// nothing was ever submitted to an engine - is `unsubmitted(turn)`. The
/// [`TurnGuard`] owes that end on its `Drop`, so no exit is plain code that a
/// dropped future can skip: a refused generation, a handler the client left,
/// and a caller that never picks the stream up all end the turn (review
/// item 1).
async fn start_generation(
    shared: &Shared,
    turn: TurnId,
    replica: ReplicaId,
    model: ModelId,
    messages: &[Value],
    max_new: u32,
) -> Result<(Answer, TurnGuard), Refusal> {
    let mut guard = TurnGuard::new(&shared.handle, turn, replica);
    match start_generation_inner(shared, turn, replica, model, messages, max_new).await {
        Ok((answer, stream)) => {
            guard.started(answer.generation, stream);
            Ok((answer, guard))
        }
        // The guard goes out of scope here: its `Drop` sends the
        // `unsubmitted` every refusal owes. Without it a refused generation
        // pins its replica: `/v1/unload` answers 409 `model_busy` forever.
        Err(refusal) => Err(refusal),
    }
}

/// The engine call itself; every exit that does not hand the stream to a
/// caller is met by [`start_generation`]'s turn guard.
async fn start_generation_inner(
    shared: &Shared,
    turn: TurnId,
    replica: ReplicaId,
    model: ModelId,
    messages: &[Value],
    max_new: u32,
) -> Result<(Answer, GenStream), Refusal> {
    let Some(engine) = shared.handle.engine(replica) else {
        // The actor granted a replica this server holds no engine for: the
        // router's own books and its engine table disagree, which is a server
        // fault, not the request's.
        return Err(Refusal {
            status: StatusCode::SERVICE_UNAVAILABLE,
            body: err_body("server_error", "the router granted a replica it has no engine for"),
            retry_after: None,
        });
    };
    let generation = engine.generation;
    let lease = Lease {
        replica: replica.0,
        generation: generation.0,
    };
    let request = GenRequest {
        prompt: prompt_of(messages),
        max_new,
    };
    let stream = match tokio::time::timeout(shared.cfg.control_wait, engine.backend.generate_op(lease, request)).await {
        Ok(Ok(stream)) => stream,
        // The engine refused the lease or is not up: `flowtilla-api`'s one
        // mapping, the same door every `EngineError` answers through.
        Ok(Err(err)) => {
            let (code, body) = engine_status_and_body(&err);
            return Err(Refusal {
                status: status_of(code),
                body,
                // An engine error is never the RAM refusal, so never a retry ask.
                retry_after: None,
            });
        }
        Err(_) => {
            return Err(Refusal {
                status: StatusCode::SERVICE_UNAVAILABLE,
                body: err_body("server_error", "the engine did not answer within its bound"),
                retry_after: None,
            });
        }
    };
    let answer = Answer {
        generation,
        id: completion_id(turn),
        model: shared
            .cfg
            .models
            .iter()
            .find(|(known, _)| *known == model)
            .map_or(String::new(), |(_, name)| name.clone()),
        created: UNIX_EPOCH.elapsed().map_or(0, |since| since.as_secs()),
    };
    Ok((answer, stream))
}

/// A status code number as a `StatusCode`, with the fallback every one of these
/// mappings uses for a code this HTTP library does not know.
fn status_of(code: u16) -> StatusCode {
    StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR)
}

// The body.

/// A chat body: the same read as a control body's, under the payload cap and
/// the same three answers (`serve/handler.py` 279-296, 963-991) - and under
/// the Python's socket deadline too ([`HTTP_BODY_S`]), the bound this route's
/// last unbounded await was missing (design §3.1: "every await is bounded").
async fn json_chat_body(req: Request) -> Result<serde_json::Map<String, Value>, Response> {
    let body = chat_body_bytes(req, CHAT_BODY_MAX, HTTP_BODY_S).await?;
    if body.is_empty() {
        return Ok(serde_json::Map::new());
    }
    match serde_json::from_str::<Value>(&String::from_utf8_lossy(&body)) {
        Err(e) => Err(json_response(
            StatusCode::BAD_REQUEST,
            &err_body("invalid_request_error", &e.to_string()),
        )),
        Ok(Value::Object(fields)) => Ok(fields),
        Ok(_) => Err(json_response(
            StatusCode::BAD_REQUEST,
            &err_body("invalid_request_error", "send a JSON object"),
        )),
    }
}

/// The body read under the Python's socket deadline: at most `idle` may pass
/// between two chunks of the body - the deadline bites one blocked read, as
/// `HTTP_BODY_S` bites one `rfile.read` (`serve/handler.py` 226-231); a client
/// that keeps sending may take as long as it likes - the cap is the Python's
/// 413, and a body that stops arriving answers the `BadBody` 408 with its own
/// words and closes the connection as `close_connection = True` does.
///
/// `pub` for the in-crate tests: `mod chat` is crate-private, so the
/// integration tests cannot reach this seam, and the everyday run cannot
/// stand for the real 60 s - the ignored
/// `a_stalled_chat_body_answers_408` runs that full-clock scenario.
pub async fn chat_body_bytes(req: Request, cap: usize, idle: Duration) -> Result<Bytes, Response> {
    let mut stream = req.into_body().into_data_stream();
    let mut parts: Vec<Bytes> = Vec::new();
    let mut total = 0_usize;
    loop {
        let chunk = match tokio::time::timeout(idle, stream.try_next()).await {
            Err(_elapsed) => return Err(stalled_body_response()),
            Ok(Ok(None)) => {
                let mut whole = Vec::with_capacity(total);
                for part in &parts {
                    whole.extend_from_slice(part);
                }
                return Ok(Bytes::from(whole));
            }
            Ok(Ok(Some(chunk))) => chunk,
            // A body hyper itself could not read (a chunked body cut short):
            // the answer this route's `to_bytes` error arm gave it before.
            Ok(Err(_)) => return Err(body_too_large()),
        };
        total += chunk.len();
        if total > cap {
            return Err(body_too_large());
        }
        parts.push(chunk);
    }
}

/// The body cap's 413 with the cap as the Python names it (`serve/handler.py`
/// 116-117 `_size_text`): the sentence always names the chat cap, because this
/// reader exists for the chat route alone.
fn body_too_large() -> Response {
    json_response(
        StatusCode::PAYLOAD_TOO_LARGE,
        &err_body(
            "invalid_request_error",
            &format!("the request body is larger than {CHAT_SIZE_TEXT}"),
        ),
    )
}

/// The answer of a body that stopped arriving: the `BadBody(408, ...)` raised
/// by `_read` (`serve/handler.py` 226-231), carried by the chat path's
/// `except BadBody` arm (`serve/handler.py` 858-863): 408 with the
/// `invalid_request_error` shape, then the connection closes -
/// `Connection: close` is that close on the wire, and hyper ends the
/// connection with the response.
fn stalled_body_response() -> Response {
    let mut response = json_response(
        StatusCode::REQUEST_TIMEOUT,
        &err_body("invalid_request_error", "the request body stopped arriving"),
    );
    response
        .headers_mut()
        .insert(header::CONNECTION, HeaderValue::from_static("close"));
    response
}

/// The request headers as the affinity key reads them: lower-cased names, in
/// the order they arrived.
fn header_pairs(headers: &HeaderMap) -> Vec<(String, String)> {
    headers
        .iter()
        .filter_map(|(name, value)| Some((name.as_str().to_lowercase(), value.to_str().ok()?.to_string())))
        .collect()
}

/// The token cap: `max_completion_tokens` then `max_tokens`, Python's
/// `_checked_max_tokens` (`serve/handler.py` 120-133) whole: a `None` is no
/// budget, `0` is no budget either - `if not picked and v` skips it and asks
/// the next key - `-1` is the rest of the context, which the engine reads as
/// "no cap", and a bool, a non-integer or a number below -1 raises: the 400
/// `serve/handler.py` 845-848 answers, with the checker's own words in
/// `Err`. The first key with a value that is not `0` names the cap, and the
/// keys after it are still checked.
fn max_new_of(fields: &serde_json::Map<String, Value>) -> Result<u32, String> {
    let mut picked: i64 = 0;
    for key in ["max_completion_tokens", "max_tokens"] {
        let Some(value) = fields.get(key) else { continue };
        if value.is_null() {
            continue;
        }
        // Python's `isinstance(v, int) and not isinstance(v, bool)`: a whole
        // JSON number, no float and no bool - whatever `json.loads` made of
        // `true`. A number over `i64` is a whole positive one for this check.
        let whole = match value {
            Value::Number(n) => n
                .as_i64()
                .or_else(|| n.as_u64().map(|big| i64::try_from(big).unwrap_or(i64::MAX))),
            Value::Null | Value::Bool(_) | Value::String(_) | Value::Array(_) | Value::Object(_) => None,
        };
        let Some(wanted) = whole else {
            return Err(format!("{key}: expected an integer, not {}", py_repr(value)));
        };
        if wanted < -1 {
            return Err(format!("{key}: expected an integer >= -1, not {wanted}"));
        }
        if picked == 0 && wanted != 0 {
            picked = wanted;
        }
    }
    // `-1` is the rest of the context, and the rest of the context is what 0
    // says to the engine; a cap over `u32` is the largest one it can carry.
    Ok(u32::try_from(picked.max(0)).unwrap_or(u32::MAX))
}

/// A JSON value as the Python's `f"{v!r}"` names it in the checker's message:
/// `True`/`False`, a quoted string, a number as it stands (the structured
/// values keep their JSON shape - Python's `repr` would put single quotes in
/// them, and no budget is ever one).
fn py_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::String(text) => format!("'{text}'"),
        Value::Number(n) => n.to_string(),
        Value::Array(_) | Value::Object(_) => value.to_string(),
    }
}

/// Python's `bool(value)` on a JSON value (`serve/handler.py` 1053, 1061
/// read `stream` this way): everything is true except `null`/`false`, a
/// number equal to zero, an empty string, an empty list and an empty object.
fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(on) => *on,
        // `bool(-0.0)` is false too, and `-0.0 == 0.0` compares true here.
        Value::Number(n) => n.as_f64().is_some_and(|number| number != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(fields) => !fields.is_empty(),
    }
}

/// The 404 of a model name that serves nothing, in the shape of the API
/// called: `_unknown_model` (`serve/handler.py` 1006-1017) answers the chat
/// path through `serve/api/responses.py` 46-47 `error_body` - `{"error":
/// {"message": ..., "type": "invalid_request_error", "param": "model",
/// "code": "model_not_found"}}`, in that key order - with `model is required`
/// where the request names no model and `The model '<name>' does not exist`
/// where it names one nothing serves.
fn unknown_model_body(name: Option<&str>) -> String {
    let message = match name {
        None => "model is required".to_string(),
        Some(name) => format!("The model '{name}' does not exist"),
    };
    format!(
        "{{\"error\": {{\"message\": {}, \"type\": {}, \"param\": {}, \"code\": {}}}}}",
        q(&message),
        q("invalid_request_error"),
        q("model"),
        q("model_not_found")
    )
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

/// The `messages` field as Python's `openai_to_messages` takes it
/// (`serve/frontend.py` 669-675): `_object_list` (`serve/frontend.py`
/// 554-562) first - a missing or `null` field is empty, a double-encoded JSON
/// string decodes, and anything else that is not a list of objects raises
/// `messages must be a list of objects` (a string that is not JSON says so) -
/// then, per message in order, the role must be a non-empty string
/// (`serve/frontend.py` 673-675, "each message must have a string role") and
/// the content one of the shapes [`message_text`] accepts. Every raise is the
/// 400 `invalid_request_error` of `serve/handler.py` 863-867, with the
/// raiser's own words.
fn messages_of(fields: &serde_json::Map<String, Value>) -> Result<Vec<Value>, String> {
    let items: Vec<Value> = match fields.get("messages") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(items)) => items.clone(),
        Some(Value::String(text)) => match serde_json::from_str::<Value>(text) {
            Ok(Value::Array(items)) => items,
            Ok(_) => return Err("messages must be a list of objects".to_string()),
            Err(_) => {
                return Err("messages must be a list of objects (a string was sent that is not JSON)".to_string())
            }
        },
        Some(Value::Bool(_) | Value::Number(_) | Value::Object(_)) => {
            return Err("messages must be a list of objects".to_string())
        }
    };
    // `_object_list`'s `all(isinstance(m, dict))` scans the whole list before
    // the caller reads the first role: one non-object item is the list's own
    // error, whatever the roles say.
    if !items.iter().all(Value::is_object) {
        return Err("messages must be a list of objects".to_string());
    }
    for message in &items {
        let has_role = message
            .get("role")
            .and_then(Value::as_str)
            .is_some_and(|role| !role.is_empty());
        if !has_role {
            return Err("each message must have a string role".to_string());
        }
        message_text(message)?;
    }
    Ok(items)
}

/// The prompt text.
///
/// Flowtilla choice: the chat template is the Basalt adapter's (phase 2,
/// `docs/plan.md` §5), and the fake engine answers from its scripted reply
/// whatever the prompt says. This is the messages' text in order, so a real
/// template can replace it without touching the route. A message with no
/// content contributes nothing; a message with content contributes its
/// string or its parts' text ([`message_text`]).
fn prompt_of(messages: &[Value]) -> String {
    messages
        .iter()
        .filter_map(|message| message_text(message).ok().flatten())
        .collect::<Vec<_>>()
        .join("\n")
}

/// One message's text, with the shape rules of Python's `_parts_of`/`_text_of`
/// (`serve/frontend.py` 206-216, 75-92): a string, or a list (or a single
/// object) whose text parts [`part_text`] joins, is its text; a missing or
/// `null` content is no text at all (the empty string to the template - the
/// prompt here is text only); anything else raises the 400 the caller answers.
fn message_text(message: &Value) -> Result<Option<String>, String> {
    match message.get("content") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.clone())),
        Some(Value::Object(part)) => Ok(Some(part_text(part)?)),
        Some(Value::Array(parts)) => {
            let mut text = String::new();
            for part in parts {
                // A non-object part contributes nothing (`_text_of`'s
                // `isinstance(part, dict)`).
                if let Value::Object(part) = part {
                    text.push_str(&part_text(part)?);
                }
            }
            Ok(Some(text))
        }
        Some(Value::Bool(_) | Value::Number(_)) => Err("content must be a string, list, or object".to_string()),
    }
}

/// The text of one content part - `_text_of`'s per-part rule
/// (`serve/frontend.py` 85-91): a `type` of `"text"`, `"input_text"` or
/// missing/`null` carries the part's `text`, a missing or `null` one empty; a
/// `text` that is neither is the raise; every other part type (an image, a
/// video, a part named by a non-string `type`) carries no text here, as the
/// text-only template path skips it (`serve/frontend.py` 218-230 is the
/// image path, and the prompt here has no images yet).
fn part_text(part: &serde_json::Map<String, Value>) -> Result<String, String> {
    let carries_text = match part.get("type") {
        None | Some(Value::Null) => true,
        Some(Value::String(kind)) => kind == "text" || kind == "input_text",
        Some(Value::Bool(_) | Value::Number(_) | Value::Array(_) | Value::Object(_)) => false,
    };
    if !carries_text {
        return Ok(String::new());
    }
    match part.get("text") {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(text)) => Ok(text.clone()),
        Some(_) => Err("content text must be a string".to_string()),
    }
}

/// The answer's `id`: `chatcmpl-` plus 24 hex characters
/// (`serve/handler.py` 1051). The turn id stands in for the uuid - it is
/// never reused (`docs/design.md` §3.2), so the answer is as unique and as
/// stable across a retry as Python's.
fn completion_id(turn: TurnId) -> String {
    format!("chatcmpl-{:024x}", turn.0)
}

// The answers.

/// An `EngineError` as the wire's answer: `flowtilla-api`'s one mapping
/// (`engine_status_and_body`), the door every engine failure answers through.
fn engine_response(err: &EngineError) -> Response {
    let (code, body) = engine_status_and_body(err);
    let status = StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    json_response(status, &body)
}

/// The `OpenAI` `finish_reason`: `"length"` for the cap and the room, `"stop"`
/// for everything else, the only word `OpenAI` has
/// (`serve/api/openai.py` 52-55).
fn openai_finish(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Length => "length",
        FinishReason::Stop | FinishReason::Cancel | FinishReason::Error => "stop",
    }
}

/// One `chat.completion.chunk`, in the Python's key order
/// (`serve/api/openai.py` 70-78). `delta` and `finish` are JSON fragments.
fn chunk(id: &str, model: &str, created: u64, delta: &str, finish: &str) -> String {
    format!(
        "{{\"id\": {}, \"object\": {}, \"created\": {}, \"model\": {}, \"choices\": [{{\"index\": 0, \"delta\": {}, \"finish_reason\": {}}}]}}",
        q(id),
        q("chat.completion.chunk"),
        created,
        q(model),
        delta,
        finish
    )
}

/// The whole answer of a request that is not streamed
/// (`serve/api/openai.py` 173-219 `openai_collect`): the tokens joined, the
/// last chunk's finish reason, and the counts.
fn completion_body(id: &str, model: &str, created: u64, content: &str, finish: &str, tokens: u64) -> String {
    // Python: `"".join(content) or None` - an empty reply is a null content,
    // not an empty string.
    let content = if content.is_empty() {
        "null".to_string()
    } else {
        q(content)
    };
    format!(
        "{{\"id\": {}, \"object\": {}, \"created\": {}, \"model\": {}, \"choices\": [{{\"index\": 0, \"message\": {{\"role\": {}, \"content\": {}}}, \"finish_reason\": {}}}], \"usage\": {{\"prompt_tokens\": 0, \"completion_tokens\": {tokens}, \"total_tokens\": {tokens}}}}}",
        q(id),
        q("chat.completion"),
        created,
        q(model),
        q("assistant"),
        content,
        q(finish),
    )
}

// The two ways a generation is answered.

/// The generation the guard holds after the engine took the request: the
/// lease's generation the end must name, and the stream to cancel and wait
/// for.
struct Submitted {
    generation: Generation,
    stream: GenStream,
}

/// The end-of-turn guard every path from a grant to the end of a request owns:
/// its `Drop`, unless disarmed, ends the turn just as the normal paths do -
/// `unsubmitted` when nothing was ever submitted to an engine, else cancel the
/// generation and a spawned task waiting its [`RELEASE_WAIT`] for the engine's
/// release before `request_ended`.
///
/// Why a `Drop` and not plain code after the awaits: the collected answer is
/// produced by the handler future itself, and a client that disconnects makes
/// hyper drop that future between the awaits - the Python's request `finally`
/// (`serve/handler.py` 880-887) has no await after which it can be skipped,
/// and neither may this. Without the guard the turn of a dropped collect never
/// ends: the replica stays busy, `/v1/unload` answers 409 `model_busy`
/// forever, and no swap carries the model away.
///
/// The normal paths - the collect loop and the stream driver - end the turn
/// themselves and disarm, so the end happens exactly once. The task `Drop`
/// spawns is bounded by `wait_ended`'s own `RELEASE_WAIT`, and a `Drop` that
/// runs with no runtime around (a server already torn down) ends nothing it
/// cannot wait for.
struct TurnGuard {
    /// The router the end travels to.
    handle: RouterHandle,
    turn: TurnId,
    replica: ReplicaId,
    /// `Some` once the engine took the request; `None` means the end the
    /// router expects is the turn's `unsubmitted`.
    submitted: Option<Submitted>,
    /// Whether the `Drop` still owes the turn its end: the paths that end it
    /// themselves clear this before they return.
    armed: bool,
    /// Whether a path has ended the turn: together with `armed` this is the
    /// end-once invariant the `Drop` asserts. The router answers a second
    /// report of one turn with a log line and nothing else (its tombstone
    /// and lease checks, `schedule::on_leave` and `on_request_ended`), so a
    /// double end can only be caught where it happens - in the style of the
    /// core's `invariants::check` (`docs/design.md` §4.7).
    ended: bool,
}

impl TurnGuard {
    /// A guard for a fresh grant, before the engine has seen anything.
    fn new(handle: &RouterHandle, turn: TurnId, replica: ReplicaId) -> Self {
        Self {
            handle: handle.clone(),
            turn,
            replica,
            submitted: None,
            armed: true,
            ended: false,
        }
    }

    /// The engine took the request: the guard owes it the full end.
    fn started(&mut self, generation: Generation, stream: GenStream) {
        self.submitted = Some(Submitted { generation, stream });
    }

    /// The generation's next event: `None` without a stream stands for the
    /// engine side being gone, which is what `None` means to the readers.
    async fn next_event(&mut self) -> Option<GenEvent> {
        match self.submitted.as_mut() {
            Some(sub) => sub.stream.next().await,
            None => None,
        }
    }

    /// Ask the engine to stop decoding this request.
    fn cancel_stream(&mut self) {
        if let Some(sub) = self.submitted.as_ref() {
            sub.stream.cancel();
        }
    }

    /// The end a path does itself: stop the decoding when asked to, wait the
    /// `RELEASE_WAIT` for the engine's release, end the turn, and disarm so
    /// the `Drop` owes nothing more. Nothing stands between the end and the
    /// disarming, so a path that ended leaves the `Drop` no second end.
    async fn end_now(&mut self, cancel: bool) {
        if let Some(sub) = self.submitted.as_ref() {
            if cancel {
                sub.stream.cancel();
            }
            sub.stream.wait_ended(RELEASE_WAIT).await;
            let _ = self.handle.request_ended(self.turn, self.replica, sub.generation);
            self.ended = true;
            self.armed = false;
        }
    }
}

impl Drop for TurnGuard {
    fn drop(&mut self) {
        // The end-once invariant: a path that ended the turn left this guard
        // disarmed, so a guard that ended never ends again. The router makes
        // a double report harmless to its books but silent, so this is where
        // the contract is kept.
        debug_assert!(
            !(self.ended && self.armed),
            "a chat turn was ended twice: the path that ended it left its guard armed"
        );
        if !self.armed {
            return;
        }
        self.armed = false;
        match self.submitted.take() {
            // Nothing was ever asked of an engine: the turn's end is the
            // `unsubmitted` the refusal paths always owed it.
            None => {
                let _ = self.handle.unsubmitted(self.turn);
            }
            Some(sub) => {
                sub.stream.cancel();
                // The release wait is async, so it goes to a task - bounded
                // by `wait_ended`'s own `RELEASE_WAIT`. A `Drop` off any
                // runtime (the server already gone) has nowhere to wait.
                if let Ok(runtime) = tokio::runtime::Handle::try_current() {
                    let handle = self.handle.clone();
                    let (turn, replica) = (self.turn, self.replica);
                    runtime.spawn(async move {
                        sub.stream.wait_ended(RELEASE_WAIT).await;
                        let _ = handle.request_ended(turn, replica, sub.generation);
                    });
                }
            }
        }
    }
}

/// Read the whole generation, then answer it as one JSON object.
///
/// The turn ends only after the engine has released the request: the loop runs
/// to the engine's own end (or the write stall), then waits for that release
/// and only then sends `RequestEnded` - and a handler future that is dropped
/// on the way (the client leaving) leaves the ending to the guard.
async fn collect_response(answer: Answer, mut guard: TurnGuard) -> Response {
    let Answer { id, model, created, .. } = answer;
    let mut content = String::new();
    let mut tokens = 0_u64;
    let mut finish = FinishReason::Stop;
    let mut stalled = false;
    let mut lost = false;
    let mut failure: Option<EngineError> = None;
    loop {
        match tokio::time::timeout(WRITE_STALL, guard.next_event()).await {
            Err(_) => {
                // The engine went silent for the whole bound: the request is
                // taken as gone, as a dead socket is in Python.
                guard.cancel_stream();
                stalled = true;
                break;
            }
            // The engine side went away without ever reporting an end: the
            // reply is cut and this must not be answered as a whole one
            // (review item 2 - a collect never trades a cut reply for a 200
            // "stop").
            Ok(None) => {
                lost = true;
                break;
            }
            Ok(Some(GenEvent::Token(text))) => {
                content.push_str(&text);
                tokens += 1;
            }
            Ok(Some(GenEvent::Done { finish_reason })) => {
                finish = finish_reason;
                break;
            }
            Ok(Some(GenEvent::Error(err))) => {
                failure = Some(err);
                break;
            }
        }
    }
    // The engine has reported (or the bound ran out): wait for its release,
    // then end the turn. Dropping the handler is not the end - this is, and
    // when the drop comes first it is the guard's.
    guard.end_now(false).await;
    if stalled {
        return json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &err_body("server_error", "the engine stopped answering mid-request"),
        );
    }
    if let Some(err) = failure {
        return engine_response(&err);
    }
    if lost {
        return json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &err_body("server_error", "the engine ended the reply without reporting its end"),
        );
    }
    // A cancelled reply is not a whole one: the Python's collect raises where
    // its stream says so (review item 2), so the cut answer is an error, not
    // a 200 "stop".
    if finish == FinishReason::Cancel {
        return json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &err_body(
                "server_error",
                "the engine cancelled the request before the reply ended",
            ),
        );
    }
    json_response(
        StatusCode::OK,
        &completion_body(&id, &model, created, &content, openai_finish(finish), tokens),
    )
}

/// Answer a streamed generation.
///
/// The SSE headers do not go out at once: the Python writes them only after
/// its `wait` has stood a full `QUEUE_BEAT_S` (`serve/handler.py` 353-363),
/// so a request the join or the load refuses inside one beat gets its real
/// status - a 409, a 503 with its `Retry-After` - and only a request still
/// waiting when the beat runs out gets headers and carries the rest of the
/// wait on the keep-alive comments (review item 3). The handler therefore
/// stands for the driver's first word, bounded by that beat plus the
/// scheduling slack of [`COMMIT_SLACK`], and turns it into the answer:
/// headers for a stream, a real refusal for a refusal.
async fn sse_response(shared: Shared, ask: Ask) -> Response {
    let beat = shared.cfg.queue_beat;
    let (tx, rx) = mpsc::channel::<Bytes>(FRAME_CHANNEL);
    let (first_tx, first_rx) = oneshot::channel();
    tokio::spawn(async move { stream_driver(shared, ask, tx, beat, first_tx).await });
    match tokio::time::timeout(beat + COMMIT_SLACK, first_rx).await {
        Ok(Ok(First::Commit)) => sse_open(FrameStream { rx }),
        Ok(Ok(First::Answer(refusal))) => refusal_response(&refusal),
        // The driver died before it had a word (a panic inside the task):
        // there is nothing to stream and no status code left to lie with.
        Ok(Err(_)) | Err(_) => json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &err_body("server_error", "the stream never started"),
        ),
    }
}

/// Scheduling slack on one queue beat: how much longer than the beat the
/// handler stands for the driver's first word. The driver commits the headers
/// on the beat itself whatever the grant did, so this only covers the two
/// timers meeting on a busy runtime; it never delays a real answer.
const COMMIT_SLACK: Duration = Duration::from_secs(1);

/// The driver's first word to the handler, before any byte of the body.
enum First {
    /// SSE headers: the stream is on - the grant came, or the beat ran out.
    Commit,
    /// The request was refused while it still had no headers on the wire:
    /// the answer a request that is not streamed gets (review item 3).
    Answer(Refusal),
}

/// The SSE headers of an open stream (`serve/handler.py` 1000-1002).
fn sse_open(body: FrameStream) -> Response {
    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    // Proxies pass each event at once (`serve/handler.py` 1002).
    headers.insert("x-accel-buffering", HeaderValue::from_static("no"));
    let mut response = Response::new(Body::from_stream(body));
    *response.headers_mut() = headers;
    response
}

/// The task behind a streamed answer: it waits for the grant under the
/// queue's keep-alive beat and commits the headers on that beat at the
/// latest, owns the generation and its [`TurnGuard`], writes each frame into
/// the channel the body reads, and on the engine's end - or on the client
/// going away, which closes the channel - cancels the request, waits for the
/// engine to release it and only then ends the turn. That wait is what keeps a
/// client that leaves from freeing the replica while the engine is still
/// decoding, and what makes the turn end on the engine's word and never on
/// this handler's drop (`docs/design.md` §3.2). The driver runs in a task of
/// its own, so unlike the collect it is never dropped mid-reply; its guard is
/// there for the exits that end it some other way.
async fn stream_driver(
    shared: Shared,
    ask: Ask,
    tx: mpsc::Sender<Bytes>,
    beat: Duration,
    first: oneshot::Sender<First>,
) {
    let mut first = Some(first);
    let (answer, mut guard) = match grant_stream(&shared, &ask, &tx, beat, &mut first).await {
        Grant::Running { answer, guard } => (answer, guard),
        Grant::Gone => {
            if let Some(sender) = first {
                // Nothing was ever asked of the engine and the body is gone:
                // the handler still stands for a word.
                let _ = sender.send(First::Commit);
            }
            return;
        }
        Grant::Refused(refusal) => {
            if let Some(sender) = first {
                // The headers never went out: the refusal is the real answer
                // the status code carries (review item 3).
                let _ = sender.send(First::Answer(refusal));
                return;
            }
            // Mid-stream there is no status code left to answer with: the
            // refusal rides the stream, then `[DONE]`.
            let _ = send_frame(&tx, &format!("data: {}\n\n", refusal.body)).await;
            let _ = send_frame(&tx, DONE_FRAME).await;
            return;
        }
    };
    if let Some(sender) = first {
        // The grant came inside the beat: the headers go out now. A handler
        // that gave up cannot be answered; the engine took the request and
        // must still be let go, turn and all.
        if sender.send(First::Commit).is_err() {
            guard.end_now(true).await;
            return;
        }
    }
    let drive = async move {
        let Answer { id, model, created, .. } = answer;
        // The opening chunk: the assistant's role, no content yet
        // (`serve/api/openai.py` 99).
        let opening = chunk(&id, &model, created, r#"{"role": "assistant", "content": ""}"#, "null");
        let mut writing = send_frame(&tx, &opening).await;
        while writing {
            // The engine's next event and the client's leaving are waited on
            // together: a driver parked on a held reply still notices a client
            // that went away, as Python's poll loop notices its `cancel`
            // (`serve/handler.py` 353-357).
            let next = tokio::select! {
                next = tokio::time::timeout(WRITE_STALL, guard.next_event()) => next,
                () = tx.closed() => break,
            };
            writing = match next {
                // The engine went silent for the whole bound: the request is
                // taken as gone, as a dead socket is in Python.
                Err(_) => false,
                // The engine side went away without ever reporting an end: the
                // Python's stream ends with `[DONE]` whatever ran before it
                // (`serve/handler.py` 1070-1083), so a cut reply says so on the
                // stream instead of just stopping at a token (review item 2).
                Ok(None) => {
                    let (_, body) = engine_status_and_body(&EngineError::Died {
                        note: "the engine ended the reply without reporting its end".to_string(),
                    });
                    let _ = send_frame(&tx, &format!("data: {body}\n\n")).await;
                    let _ = send_frame(&tx, DONE_FRAME).await;
                    false
                }
                Ok(Some(GenEvent::Token(text))) => {
                    let frame = chunk(&id, &model, created, &format!("{{\"content\": {}}}", q(&text)), "null");
                    send_frame(&tx, &frame).await
                }
                Ok(Some(GenEvent::Done { finish_reason })) => {
                    let last = chunk(&id, &model, created, "{}", &q(openai_finish(finish_reason)));
                    let _ = send_frame(&tx, &last).await;
                    let _ = send_frame(&tx, DONE_FRAME).await;
                    false
                }
                Ok(Some(GenEvent::Error(err))) => {
                    // Mid-stream there is no status code left to answer with:
                    // the error rides the stream, then `[DONE]`
                    // (`serve/handler.py` 1078-1083).
                    let (_, body) = engine_status_and_body(&err);
                    let _ = send_frame(&tx, &format!("data: {body}\n\n")).await;
                    let _ = send_frame(&tx, DONE_FRAME).await;
                    false
                }
            };
        }
        // The engine reports the end whatever stopped the reading - the reply
        // finished, the client went away, the bound ran out - and the turn ends
        // only once it has.
        guard.end_now(true).await;
    };
    drive.await;
}

/// `data: [DONE]` (`serve/handler.py` 1074).
const DONE_FRAME: &str = "data: [DONE]\n\n";

/// One frame into the body's channel: `true` when it was written, `false` when
/// the client is gone or the write stalled. A stalled write is a gone client as
/// far as this route is concerned - Python's `OSError` on `wfile.write`.
async fn send_frame(tx: &mpsc::Sender<Bytes>, text: &str) -> bool {
    let frame = if text.starts_with("data: ") {
        text.to_string()
    } else {
        format!("data: {text}\n\n")
    };
    matches!(
        tokio::time::timeout(WRITE_STALL, tx.send(Bytes::from(frame))).await,
        Ok(Ok(()))
    )
}

/// The queue's keep-alive beat, written verbatim: an SSE **comment** ended by
/// its blank line - the Python's `b": keep-alive\n\n"` (`serve/handler.py`
/// 360, 1068), one complete event, which every client ignores and every proxy
/// reads as "still alive" (`QUEUE_BEAT_S`).
const KEEP_ALIVE: &str = ": keep-alive\n\n";

/// One comment into the body's channel, raw - no `data: ` prefix, since a
/// comment is not an event.
async fn send_comment(tx: &mpsc::Sender<Bytes>, text: &str) -> bool {
    matches!(
        tokio::time::timeout(WRITE_STALL, tx.send(Bytes::from(text.to_string()))).await,
        Ok(Ok(()))
    )
}

/// What a streamed request got from the router and its engine, or why it got
/// neither.
enum Grant {
    /// The turn was granted and the engine took the request.
    Running {
        /// The answer's name and the generation to stream.
        answer: Answer,
        /// The generation in flight and its end-of-turn guard. Boxed: the
        /// guard carries the router handle, which is by far the biggest
        /// thing the grant can hold, and the grant rides a `Box` anyway.
        guard: Box<TurnGuard>,
    },
    /// The router refused the request or the engine would not take it: the
    /// answer a request that is not streamed gets, whose body a stream rides
    /// instead of a status code.
    Refused(Refusal),
    /// The client went away before the grant arrived.
    Gone,
}

/// The join, the grant and the engine call of a streamed request, under the
/// queue's keep-alive beat.
///
/// The headers are the beat's business (`serve/handler.py` 353-363): the
/// Python sends its first `: keep-alive` - and with it its headers, which it
/// had held - only once a full `QUEUE_BEAT_S` of waiting has run, so a
/// refusal that lands inside the beat is still answerable as a real status.
/// This is the same shape: whatever the grant and the engine call answer
/// inside the first beat is handed back through `first` for the handler to
/// answer as HTTP; the first beat that runs commits the headers (also through
/// `first`) and every beat after it writes a comment, and a refusal that
/// lands from there on rides the stream.
///
/// Every wait in here is bounded: the beat is the bound of one comment, the
/// grant's own wait is `ServerConfig::control_wait` (through [`await_reply`])
/// and the engine call the same.
async fn grant_stream(
    shared: &Shared,
    ask: &Ask,
    tx: &mpsc::Sender<Bytes>,
    beat: Duration,
    first: &mut Option<oneshot::Sender<First>>,
) -> Grant {
    let waiter = match join_command(shared, ask.model, &ask.messages, ask.session) {
        Ok(waiter) => waiter,
        Err(err) => {
            return Grant::Refused(Refusal {
                status: StatusCode::SERVICE_UNAVAILABLE,
                body: err_body("server_error", &err.to_string()),
                retry_after: None,
            })
        }
    };
    // The grant and the engine call as one future, held across the beats so a
    // beat never restarts either wait.
    let mut waiting = Box::pin(grant_and_start(shared, ask, waiter));
    loop {
        tokio::select! {
            biased;
            grant = &mut waiting => return *grant,
            () = tx.closed() => return Grant::Gone,
            () = tokio::time::sleep(beat) => {
                // A full beat of waiting: the Python's headers and first
                // comment go out together here.
                if let Some(sender) = first.take() {
                    if sender.send(First::Commit).is_err() {
                        return Grant::Gone;
                    }
                }
                if !send_comment(tx, KEEP_ALIVE).await {
                    return Grant::Gone;
                }
            }
        }
    }
}

/// The grant of a streamed request and the generation under it, in the one
/// future the beats run beside.
async fn grant_and_start(shared: &Shared, ask: &Ask, waiter: ReplyWaiter) -> Box<Grant> {
    let grant = match await_reply(shared, waiter).await {
        Err(answer) => {
            // Every answer [`await_reply`] refuses with is a 503; a
            // `Retry-After` it ever carries rides along (rule R4.10).
            let retry_after = answer
                .headers()
                .get(header::RETRY_AFTER)
                .and_then(|value| value.to_str().ok())
                .and_then(|value| value.parse::<u64>().ok());
            Grant::Refused(Refusal {
                status: StatusCode::SERVICE_UNAVAILABLE,
                body: response_body(answer).await,
                retry_after,
            })
        }
        Ok(reply) => match &reply {
            Reply::Granted { turn, replica } => {
                let (turn, replica) = (*turn, *replica);
                match start_generation(shared, turn, replica, ask.model, &ask.messages, ask.max_new).await {
                    Ok((answer, guard)) => Grant::Running {
                        answer,
                        guard: Box::new(guard),
                    },
                    Err(refusal) => Grant::Refused(refusal),
                }
            }
            Reply::Failed { error, .. } | Reply::Error { error } => {
                let (code, body) = status_and_body(error);
                Grant::Refused(Refusal {
                    status: status_of(code),
                    body,
                    // The RAM refusal's 503 asks for a retry (rule R4.10);
                    // every other answers bare.
                    retry_after: retry_after_secs(error),
                })
            }
            Reply::Turn { .. }
            | Reply::Preloaded { .. }
            | Reply::Unloaded { .. }
            | Reply::Reserved { .. }
            | Reply::Released { .. }
            | Reply::Slept { .. }
            | Reply::Cards(_)
            | Reply::Slots(_)
            | Reply::Metrics(_)
            | Reply::History(_)
            | Reply::Stopped => Grant::Refused(Refusal {
                status: StatusCode::INTERNAL_SERVER_ERROR,
                body: err_body(
                    "server_error",
                    &format!("the router answered {reply} to a chat completions"),
                ),
                retry_after: None,
            }),
        },
    };
    // The held future must stay `Unpin` for the beats' `select!`: a `Box` of
    // the grant is, the grant's own parts are not.
    Box::new(grant)
}

/// The body of an answer that never became one: mid-stream there is no status
/// code left to send, so the body rides the stream instead.
async fn response_body(answer: Response) -> String {
    let read = tokio::time::timeout(WRITE_STALL, axum::body::to_bytes(answer.into_body(), CHAT_BODY_MAX))
        .await
        .ok()
        .and_then(Result::ok);
    match read {
        Some(bytes) => String::from_utf8_lossy(&bytes).to_string(),
        // A body that cannot be read, or a read past the bound: the stream ends
        // with what it has, as a client that cannot read the whole answer gets.
        None => String::new(),
    }
}

/// The body of an SSE answer: the driver task's frames, and nothing else.
///
/// Hand-rolled because the workspace carries no `tokio-stream`
/// (`docs/plan.md` §7.12); this is the whole adapter.
struct FrameStream {
    rx: mpsc::Receiver<Bytes>,
}

impl Stream for FrameStream {
    type Item = Result<Bytes, std::io::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.rx.poll_recv(cx).map(|frame| frame.map(Ok))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::too_many_lines)]
mod tests {
    use super::*;
    use futures_util::{stream, StreamExt};

    /// A body that sends `first` and then stops arriving, as a stalled client
    /// does on the wire.
    fn stalled_body(first: &'static [u8]) -> Request {
        Request::new(Body::from_stream(
            stream::once(async move { Ok::<_, std::io::Error>(Bytes::from(first)) }).chain(stream::pending()),
        ))
    }

    /// Python: `serve/handler.py` 226-231 `_read` + 858-863 `except BadBody` -
    /// a read that stops arriving is the 408 "the request body stopped
    /// arriving" with the connection closed. The 50 ms idle stands in for the
    /// real 60 s `HTTP_BODY_S`; the outer bound only bounds a deadline that
    /// would be missing (a run planting the old unbounded read fails here in
    /// two seconds instead of parking forever).
    #[tokio::test]
    async fn a_stalled_body_read_answers_the_bad_bodys_408_and_closes() {
        let outcome = tokio::time::timeout(
            Duration::from_secs(2),
            chat_body_bytes(stalled_body(b"{"), 64, Duration::from_millis(50)),
        )
        .await;
        let Ok(Err(answer)) = outcome else {
            panic!("the stalled read must answer, not park: {:?}", outcome.is_err());
        };
        assert_eq!(
            answer.status(),
            StatusCode::REQUEST_TIMEOUT,
            "a stalled body is the 408"
        );
        assert_eq!(
            answer.headers().get(header::CONNECTION).and_then(|v| v.to_str().ok()),
            Some("close"),
            "Python closes on the stall (`close_connection = True`)"
        );
        let bytes = axum::body::to_bytes(answer.into_body(), 8 << 10)
            .await
            .expect("the body reads");
        assert_eq!(
            String::from_utf8_lossy(&bytes),
            "{\"error\": {\"type\": \"invalid_request_error\", \"message\": \"the request body stopped arriving\"}}"
        );
    }

    /// The 413 the cap answered before this seam existed, byte for byte,
    /// still answers a body that runs past it.
    #[tokio::test]
    async fn a_body_over_the_cap_keeps_the_413() {
        let req = Request::new(Body::from_stream(stream::iter(vec![
            Ok::<_, std::io::Error>(Bytes::from(vec![b'x'; 64])),
            Ok(Bytes::from(vec![b'x'; 8])),
        ])));
        let Err(answer) = chat_body_bytes(req, 64, Duration::from_secs(5)).await else {
            panic!("the cap must refuse");
        };
        assert_eq!(answer.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let bytes = axum::body::to_bytes(answer.into_body(), 8 << 10)
            .await
            .expect("the body reads");
        assert_eq!(
            String::from_utf8_lossy(&bytes),
            "{\"error\": {\"type\": \"invalid_request_error\", \"message\": \"the request body is larger than 256 MiB\"}}"
        );
    }

    /// A body whose chunks keep arriving is collected whole, however they are
    /// cut: the deadline counts the silence between them, not their number.
    #[tokio::test]
    async fn a_body_that_keeps_arriving_is_whole() {
        let req = Request::new(Body::from_stream(stream::iter(vec![
            Ok::<_, std::io::Error>(Bytes::from("{\"model\"")),
            Ok(Bytes::from(": \"A\"}")),
        ])));
        let body = chat_body_bytes(req, 64, Duration::from_secs(5))
            .await
            .expect("the body arrives");
        assert_eq!(body, Bytes::from("{\"model\": \"A\"}"));
    }
}
