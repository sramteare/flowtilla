//! The turn machinery behind a generation route: the join, the grant, the
//! engine call under the lease, and the two ways a generation is answered -
//! the collect and the SSE stream (task 6b-2, `/v1/chat/completions` being the
//! first route over it).
//!
//! What differs between the `OpenAI` families is a [`Format`]: the frames a
//! stream carries and the body a collected answer is built from. Everything
//! else is shared and lives here - the body read under the payload cap and the
//! socket deadline, the status and refusal mapping, the stream's channel and
//! its write stall, the keep-alive beat, and the guards that end the turn on
//! the engine's word (`docs/design.md` §3.2) whatever the client does.

use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, UNIX_EPOCH};

use axum::body::{Body, Bytes};
use axum::extract::Request;
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::Response;
use flowtilla_api::errors::{engine_status_and_body, retry_after_secs, status_and_body};
use flowtilla_api::openai::response::{openai_finish, Collected};
use flowtilla_api::openai::sse::DONE_FRAME;
use flowtilla_engine::generate::{Delta, FinishReason, GenEvent, GenRequest, GenStream, Lease, Timings, Usage};
use flowtilla_engine::outcome::EngineError;
use flowtilla_router::api::{Generation, ModelId, ReplicaId, Reply, ReplyWaiter, RouterError, RouterHandle, TurnId};
use futures_util::{Stream, TryStreamExt};
use serde_json::Value;
use tokio::sync::{mpsc, oneshot};

use super::body::{
    await_reply, confused_reply, err_body, json_response, outcome_response, refusal_answer, router_error_response,
};
use super::Shared;
use crate::security;

/// The per-format half of a generation answer: the frames a stream carries and
/// the body a collect answers with. The turn itself - the join, the grant, the
/// engine call, the write bound, the keep-alive beat and the turn's end - is
/// the same for every format, so only these shapes are asked of the route.
///
/// A format is handed the [`Meta`] of the turn it answers and never asks the
/// router for anything: what it produces is bytes, in the order they go out.
pub(super) trait Format: Send + Sync + 'static {
    /// The answer id of a granted turn.
    fn id(&self, turn: TurnId) -> String;

    /// The first frame of a stream, if the format opens one with anything.
    fn opening(&self, meta: &Meta) -> Option<String>;

    /// One delta as the frames it carries, in the order they go out.
    fn delta(&self, meta: &Meta, delta: &Delta) -> Vec<String>;

    /// The frames that follow the engine's `Done`, without the `[DONE]` the
    /// driver writes after them.
    fn finish(&self, meta: &Meta, finish: FinishReason, usage: &Usage) -> Vec<String>;

    /// The body of a collected (non-streamed) 200.
    fn collected(&self, meta: &Meta, collected: &Collected<'_>) -> String;
}

/// What an answer names itself with, and what a [`Format`] writes into its
/// frames: the answer's id, the model it names and the second it was created.
pub(super) struct Meta {
    pub(super) id: String,
    pub(super) model: String,
    pub(super) created: u64,
}

/// The default body cap of a chat request and the bound of an answer body
/// read: the Python's `shared.max_payload` (`serve/server.py` 620-622,
/// `--max-payload-mib`, whose default is 256). The request's own cap is
/// `ServerConfig::max_payload`, which starts at this figure; not the control
/// cap - a chat body carries the whole conversation.
const CHAT_BODY_MAX: usize = 256 << 20;
/// How long a write to the client may go without progress before the request
/// is taken as gone: the Python's 60 s socket timeout (`serve/server.py`),
/// which cuts a client whose connection died without a close. It bounds the
/// route's own writes - [`send_frame`], [`send_comment`] and the refusal body
/// read - and the client's **reading** of them ([`Reading`]): the channel's
/// enqueue is not the client taking what is in it, and a quiet engine's
/// 15-byte comments fill [`FRAME_CHANNEL`] of them only after minutes. It
/// bounds nothing of the engine's: the engine's silence is the engine's to
/// bound, and the stream's keep-alive comments ([`KEEPALIVE_S`]) ride while it
/// is quiet (review C2).
const WRITE_STALL: Duration = Duration::from_secs(60);
/// How long an engine may go quiet before the stream writes its keep-alive
/// comment: the Python's `KEEPALIVE_S` (`serve/service.py` 73, "a stream
/// quiet this long (a held-back tool argument) gets a keep-alive"), which its
/// engine stream answers with a `("ping", None)` heartbeat
/// (`serve/service.py` 1993-1995), `flowtilla-api` passes through as a null
/// chunk (`serve/api/openai.py` 112-118) and the handler writes as
/// `: keep-alive` (`serve/handler.py` 1068-1070). The driver's own timer
/// stands in for the engine's heartbeat - `GenEvent` has no heartbeat variant
/// (`flowtilla-engine`'s `generate.rs`) - it runs from the last frame the route
/// wrote to the client and not from the last event the engine sent (an event
/// that writes no frame must not hold the comment off), and a truly stalled
/// reply is the engine's own deadline that ends it: `STREAM_STALL_S`, the bound
/// of the child backend's stream forward (`flowtilla-engine`'s `bounds.rs` 72,
/// applied at `openai_child/backend.rs` 190 and 787). The collect path has
/// nothing to write and just waits (review C2).
const KEEPALIVE_S: Duration = Duration::from_secs(10);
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
pub(super) struct Answer {
    generation: Generation,
    /// What the answer names itself with, and what the format writes into its
    /// frames.
    meta: Meta,
}

/// Why a request never reached its engine, in the two shapes a route answers
/// it with: the status, the body and the `Retry-After` of the answer a request
/// that is refused before its SSE headers go out gets, and the body alone once
/// a streamed answer's headers are out - by then its refusal rides the stream
/// instead of a status code.
///
/// The answer of the first shape is [`refusal_answer`]'s: that is the one place
/// a `Retry-After` goes onto a response, and `retry_after` carries
/// [`retry_after_secs`]'s figure (rule R4.10).
#[derive(Clone)]
struct Refusal {
    status: StatusCode,
    body: String,
    retry_after: Option<u64>,
}

/// What the request asked for, read before the join.
pub(super) struct Ask {
    pub(super) model: ModelId,
    /// The pool prefix of the join, the route's own reading of the raw
    /// `messages` of its body (`serve/handler.py` 343-346 reads the messages as
    /// received).
    pub(super) prefix: String,
    /// The whole translation of the body
    /// ([`flowtilla_api::openai::request::chat_request`]): the prompt, the cap,
    /// the sampling, the tools, the grammar and the rest the engine takes.
    pub(super) gen_request: GenRequest,
    pub(super) session: Option<[u8; 16]>,
}

/// The command a request's grant is drawn from: a request holds its model once
/// granted (T1), and every chat request asks for a generation of its own so a
/// pool grant weighs the session (`serve/handler.py` 351:
/// `generation=live is not None`, and `_open_live` always runs before it).
fn join_command(
    shared: &Shared,
    model: ModelId,
    prefix: String,
    session: Option<[u8; 16]>,
) -> Result<ReplyWaiter, RouterError> {
    shared
        .handle
        .join(shared.handle.ids().next_turn(), model, true, true, session, prefix)
}

/// The join, the grant and the generation call under the lease
/// (`docs/design.md` §3.2). `Err` is the answer to send instead of a
/// generation.
pub(super) async fn generate(shared: &Shared, ask: Ask, format: &dyn Format) -> Result<(Answer, TurnGuard), Response> {
    let Ask {
        model,
        prefix,
        gen_request,
        session,
    } = ask;
    let waiter = match join_command(shared, model, prefix, session) {
        Ok(waiter) => waiter,
        Err(err) => return Err(router_error_response(err)),
    };
    // The turn of a request that never reaches its grant is left on every
    // exit without one - a client that left, a wait that ran out (review C1,
    // `serve/handler.py` 352-357, 878-884).
    let mut pending = PreGrantGuard::new(&shared.handle, &waiter);
    let reply = await_reply(shared, waiter).await?;
    let (turn, replica) = match &reply {
        Reply::Granted { turn, replica } => {
            // The grant is taken: from here the turn's end is the request's
            // own ([`TurnGuard`]), and the guard owes it no leave.
            pending.granted();
            (*turn, *replica)
        }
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
    start_generation(shared, turn, replica, model, gen_request, format)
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
    gen_request: GenRequest,
    format: &dyn Format,
) -> Result<(Answer, TurnGuard), Refusal> {
    let mut guard = TurnGuard::new(&shared.handle, turn, replica);
    match start_generation_inner(shared, turn, replica, model, gen_request, format).await {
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
    gen_request: GenRequest,
    format: &dyn Format,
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
    let stream =
        match tokio::time::timeout(shared.cfg.control_wait, engine.backend.generate_op(lease, gen_request)).await {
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
        meta: Meta {
            id: format.id(turn),
            model: shared
                .cfg
                .models
                .iter()
                .find(|(known, _)| *known == model)
                .map_or(String::new(), |(_, name)| name.clone()),
            created: UNIX_EPOCH.elapsed().map_or(0, |since| since.as_secs()),
        },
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
///
/// The cap is the configured one (`ServerConfig::max_payload`, the Python's
/// `shared.max_payload`, `serve/server.py` 643-645), so the 413 names the
/// cap the server actually runs under.
pub(super) async fn json_chat_body(req: Request, cap: usize) -> Result<serde_json::Map<String, Value>, Response> {
    let body = chat_body_bytes(req, cap, HTTP_BODY_S).await?;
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
/// Before a byte is read the Python's length rules run (`serve/handler.py`
/// 279-296 `_body`): a chunked request is decoded as its bytes arrive (the
/// cap counts them as they come, 269-271), and a plain request whose
/// announced `Content-Length` is above the cap is the 413 at once (289-292),
/// so a huge one is never read. A body hyper itself could not read is the 400
/// of 244-296, in the Python's own sentence.
///
/// `pub` for the in-crate tests: `mod chat` is crate-private, so the
/// integration tests cannot reach this seam, and the everyday run cannot
/// stand for the real 60 s - the ignored
/// `a_stalled_chat_body_answers_408` runs that full-clock scenario.
pub async fn chat_body_bytes(req: Request, cap: usize, idle: Duration) -> Result<Bytes, Response> {
    // `serve/handler.py` 215-218 `_chunked`: the last token of
    // `Transfer-Encoding` decides, and chunked wins over a `Content-Length`
    // (RFC 9112).
    let chunked = req
        .headers()
        .get(header::TRANSFER_ENCODING)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|te| {
            te.split(',')
                .next_back()
                .is_some_and(|last| last.trim().eq_ignore_ascii_case("chunked"))
        });
    if !chunked {
        // `serve/handler.py` 283-292: the announced length is checked before
        // a byte is read. A length hyper itself cannot parse never reaches
        // here - hyper refuses the request with its own 400 first.
        if let Some(announced) = req
            .headers()
            .get(header::CONTENT_LENGTH)
            .and_then(|value| value.to_str().ok())
            .and_then(|text| text.trim().parse::<usize>().ok())
        {
            if announced > cap {
                return Err(json_response(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    &err_body(
                        "invalid_request_error",
                        &format!("the request body is larger than {}", security::size_text(cap)),
                    ),
                ));
            }
        }
    }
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
            // A body hyper itself could not read (`serve/handler.py`
            // 244-296): a malformed chunked body, or a `Content-Length` body
            // that ended before its bytes arrived - the 400 with the Python's
            // own sentence, not the cap's 413.
            Ok(Err(_)) => {
                return Err(json_response(
                    StatusCode::BAD_REQUEST,
                    &err_body(
                        "invalid_request_error",
                        if chunked {
                            "malformed chunked request body"
                        } else {
                            "the request body ended before Content-Length bytes arrived"
                        },
                    ),
                ))
            }
        };
        total += chunk.len();
        if total > cap {
            return Err(body_too_large(cap));
        }
        parts.push(chunk);
    }
}

/// The body cap's 413 with the cap as the Python names it (`serve/handler.py`
/// 116-117 `_size_text`): the sentence names the cap the server actually runs
/// under, as the `Content-Length` pre-check above does.
fn body_too_large(cap: usize) -> Response {
    json_response(
        StatusCode::PAYLOAD_TOO_LARGE,
        &err_body(
            "invalid_request_error",
            &format!("the request body is larger than {}", security::size_text(cap)),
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
pub(super) fn header_pairs(headers: &HeaderMap) -> Vec<(String, String)> {
    headers
        .iter()
        .filter_map(|(name, value)| Some((name.as_str().to_lowercase(), value.to_str().ok()?.to_string())))
        .collect()
}

// The name helpers: `py_str` is the shared Python-`str()` of a `model` field
// that is neither a string nor null, the one the generation routes share to
// build `_unknown_model`'s 404 text. It lives with the other shared route
// helpers so the handlers reach it as a helper, not a sibling handler.

/// Python's `str()` of a `json.loads` value: the name `_unknown_model` puts in
/// its `The model '<name>' does not exist` (`serve/handler.py:1066`) when the
/// request's `model` is neither a string nor null. A top-level string is its
/// text as is; every other value takes Python's `repr` (`py_str_repr`), which is
/// what `str()` of a non-string is.
pub(crate) fn py_str(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::Array(_) | Value::Object(_) => py_str_repr(value),
    }
}

/// Python's `repr()` of a `json.loads` value: `True`/`False`/`None`, a whole
/// integer as it stands, a float by [`flowtilla_models::pyfmt::repr`], a string
/// single-quoted by [`flowtilla_models::pyfmt::py_repr_str`], and containers
/// joined with `, ` (`[a, b]`, `{'k': v}`).
fn py_str_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        // `json.loads` makes an int for a whole number and a float otherwise;
        // serde keeps that split, so an integer prints as it stands and a float
        // goes through Python's `repr(float)`.
        Value::Number(number) => {
            if number.is_i64() || number.is_u64() {
                number.to_string()
            } else {
                flowtilla_models::pyfmt::repr(number.as_f64().unwrap_or_default())
            }
        }
        Value::String(text) => flowtilla_models::pyfmt::py_repr_str(text),
        Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(py_str_repr).collect();
            format!("[{}]", parts.join(", "))
        }
        Value::Object(fields) => {
            let parts: Vec<String> = fields
                .iter()
                .map(|(key, value)| format!("{}: {}", flowtilla_models::pyfmt::py_repr_str(key), py_str_repr(value)))
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
    }
}

// The answers.

/// An `EngineError` as the wire's answer: `flowtilla-api`'s one mapping
/// (`engine_status_and_body`), the door every engine failure answers through.
fn engine_response(err: &EngineError) -> Response {
    let (code, body) = engine_status_and_body(err);
    let status = StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    json_response(status, &body)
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
pub(super) struct TurnGuard {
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

/// The guard of a turn that has not been granted yet: while a request waits
/// for its grant, every exit that never reaches one owes the turn its
/// `leave` - Python's `_take_turn` polls its `cancel` and raises `ClientGone`
/// (`serve/handler.py` 352-357), and the request `finally` leaves the turn
/// whatever ended it (878-884). Without it, the queued turn of a client that
/// left (or of a wait that ran out) stays queued: the router only notices
/// when it later grants the turn and the reply send fails, and `/v1/unload`
/// answers 409 `model_busy` until then. The grant taken disarms the guard -
/// from there the [`TurnGuard`] owes the turn's end, and the turn is never
/// left twice. The leave rides the unbounded channel, and the tombstone
/// absorbs a leave that overtakes its join (`handles.rs`).
struct PreGrantGuard {
    /// The router the leave travels to.
    handle: RouterHandle,
    /// The turn the join command took, where the command took one.
    turn: Option<TurnId>,
    /// Whether the `Drop` still owes the turn its leave.
    armed: bool,
}

impl PreGrantGuard {
    /// A guard over the turn a join command took, before its grant.
    fn new(handle: &RouterHandle, waiter: &ReplyWaiter) -> Self {
        Self {
            handle: handle.clone(),
            turn: waiter.turn(),
            armed: true,
        }
    }

    /// The grant came: the turn is the request's own from here - the
    /// [`TurnGuard`] owes its end, and this guard owes nothing more.
    fn granted(&mut self) {
        self.armed = false;
    }
}

impl Drop for PreGrantGuard {
    fn drop(&mut self) {
        if self.armed {
            if let Some(turn) = self.turn {
                let _ = self.handle.leave(turn);
            }
        }
    }
}

/// Read the whole generation, then answer it as one JSON object.
///
/// The loop runs to the engine's own end and waits for the engine's silence:
/// a prefill longer than any handler bound is legitimate (review C2 - the
/// Python's collect reads its whole stream, `serve/handler.py` 1064-1065),
/// and a truly stalled reply is the engine's own per-frame deadline that ends
/// it (`STREAM_STALL_S`, the `KEEPALIVE_S` doc above). The turn ends only
/// after the engine has released the request: the loop runs to that end, then
/// waits for the release and only then sends `RequestEnded` - and a handler
/// future that is dropped on the way (the client leaving) leaves the ending
/// to the guard.
pub(super) async fn collect_response(answer: Answer, mut guard: TurnGuard, format: &dyn Format) -> Response {
    let Answer { meta, .. } = answer;
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut usage = Usage::default();
    let mut timings = Timings::default();
    let mut finish = FinishReason::Stop;
    let mut lost = false;
    let mut failure: Option<EngineError> = None;
    loop {
        match guard.next_event().await {
            // The engine side went away without ever reporting an end: the
            // reply is cut and this must not be answered as a whole one
            // (review item 2 - a collect never trades a cut reply for a 200
            // "stop").
            None => {
                lost = true;
                break;
            }
            Some(GenEvent::Delta(delta)) => {
                content.push_str(&delta.content);
                reasoning.push_str(&delta.reasoning);
                // Tool calls are merged by index in the LA phase; no golden
                // answer carries one and the body omits an empty `tool_calls`
                // (`serve/api/openai.py` 195-197), so the collected fragment
                // stays empty here.
            }
            Some(GenEvent::Done {
                finish_reason,
                usage: done_usage,
                timings: done_timings,
            }) => {
                finish = finish_reason;
                usage = done_usage;
                timings = done_timings;
                break;
            }
            Some(GenEvent::Error(err)) => {
                failure = Some(err);
                break;
            }
        }
    }
    // The engine has reported (or gone away): wait for its release, then end
    // the turn. Dropping the handler is not the end - this is, and when the
    // drop comes first it is the guard's.
    guard.end_now(false).await;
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
    // `timings` rides the body only where the engine measured any: the zero
    // default stands for "unmeasured", and Python adds the field only when the
    // DONE line carried one (`serve/api/openai.py` 216-217).
    let reported = if timings == Timings::default() {
        None
    } else {
        Some(timings)
    };
    let collected = Collected {
        content: &content,
        reasoning: &reasoning,
        tool_calls: "",
        finish: openai_finish(finish),
        usage,
        timings: reported,
    };
    json_response(StatusCode::OK, &format.collected(&meta, &collected))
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
pub(super) async fn sse_response(shared: Shared, ask: Ask, format: Arc<dyn Format>) -> Response {
    let beat = shared.cfg.queue_beat;
    let (tx, rx) = mpsc::channel::<Bytes>(FRAME_CHANNEL);
    // The client's reading, shared by the driver that writes and the adapter
    // that hands over: what the two halves of the channel cannot see between
    // them is whether the client is taking what it is given ([`Reading`]).
    let read = Arc::new(Reading::new());
    let (first_tx, first_rx) = oneshot::channel();
    let driver = Frames {
        tx,
        read: Arc::clone(&read),
    };
    tokio::spawn(async move { stream_driver(shared, ask, format, driver, beat, first_tx).await });
    match tokio::time::timeout(beat + COMMIT_SLACK, first_rx).await {
        Ok(Ok(First::Commit)) => sse_open(FrameStream { rx, read }),
        // Refused while it still had no headers on the wire: the real status
        // code, with its `Retry-After` where the refusal asks for a retry.
        Ok(Ok(First::Answer(refusal))) => refusal_answer(refusal.status, &refusal.body, refusal.retry_after),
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
    format: Arc<dyn Format>,
    frames: Frames,
    beat: Duration,
    first: oneshot::Sender<First>,
) {
    let mut first = Some(first);
    let (answer, mut guard) = match grant_stream(&shared, &ask, &*format, &frames, beat, &mut first).await {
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
            let _ = send_frame(&frames, &format!("data: {}\n\n", refusal.body)).await;
            let _ = send_frame(&frames, DONE_FRAME).await;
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
        let Answer { meta, .. } = answer;
        // The write bound counts from the opening and not from the body's
        // birth: nothing could have been pulled before this frame, and a grant
        // that landed past `WRITE_STALL` of the birth - a `queue_beat` at or
        // above the bound, or an engine call that took that long - would
        // otherwise be cut here at once, at a client's own opening
        // ([`Reading::opened`]).
        frames.read.opened();
        let mut writing = match format.opening(&meta) {
            Some(frame) => send_frame(&frames, &frame).await,
            None => true,
        };
        // The instant the client last had something written to it. The quiet
        // bound runs from here and only a frame that reached the client restarts
        // it: an event that writes no frame - a tool-call fragment, a logprob,
        // neither of which the route writes yet (S1) - must not hold the comment
        // off, or a stream of them keeps the client silent for as long as they
        // keep coming and a proxy's idle timeout cuts a live stream.
        let mut written = tokio::time::Instant::now();
        while writing {
            // A frame that has been waiting for the client with no pull of it
            // for `WRITE_STALL` is a client that stopped reading. The channel's
            // own enqueue bound would not see it for minutes - 64 comments of a
            // quiet engine, one every `KEEPALIVE_S`, and the socket buffers
            // behind them - while Python's bound is 60 s on the socket write
            // (`serve/server.py`). Ending here ends the request as a stalled
            // write ends it: the engine is cancelled, released and the turn
            // ended below.
            if frames.read.stalled(WRITE_STALL) {
                break;
            }
            // The engine's next event, the client's leaving and the quiet
            // beat are waited on together: a driver parked on a held reply
            // still notices a client that went away, as Python's poll loop
            // notices its `cancel` (`serve/handler.py` 353-357). The engine's
            // silence is not bounded here (review C2): the engine's own stall
            // deadline ends a truly stalled reply (`STREAM_STALL_S`, the
            // `KEEPALIVE_S` doc above), and while the engine is quiet the
            // comment goes out every `KEEPALIVE_S`, as Python's handler writes
            // `: keep-alive` for the engine's pings (`serve/handler.py`
            // 1068-1070).
            let next = tokio::select! {
                next = guard.next_event() => next,
                () = tokio::time::sleep_until(written + KEEPALIVE_S) => {
                    if !send_comment(&frames, KEEP_ALIVE).await {
                        break;
                    }
                    written = tokio::time::Instant::now();
                    continue;
                }
                () = frames.tx.closed() => break,
            };
            writing = match next {
                // The engine side went away without ever reporting an end: the
                // Python's stream ends with `[DONE]` whatever ran before it
                // (`serve/handler.py` 1070-1083), so a cut reply says so on the
                // stream instead of just stopping at a token (review item 2).
                None => {
                    let (_, body) = engine_status_and_body(&EngineError::Died {
                        note: "the engine ended the reply without reporting its end".to_string(),
                    });
                    let _ = send_frame(&frames, &format!("data: {body}\n\n")).await;
                    let _ = send_frame(&frames, DONE_FRAME).await;
                    false
                }
                Some(GenEvent::Delta(delta)) => write_delta(&delta, &meta, &*format, &frames, &mut written).await,
                Some(GenEvent::Done {
                    finish_reason,
                    usage: done_usage,
                    ..
                }) => {
                    write_finish(&meta, finish_reason, &done_usage, &*format, &frames).await;
                    false
                }
                Some(GenEvent::Error(err)) => {
                    // Mid-stream there is no status code left to answer with:
                    // the error rides the stream, then `[DONE]`
                    // (`serve/handler.py` 1078-1083).
                    let (_, body) = engine_status_and_body(&err);
                    let _ = send_frame(&frames, &format!("data: {body}\n\n")).await;
                    let _ = send_frame(&frames, DONE_FRAME).await;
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

/// One delta as the frames its format makes of it, written in the order the
/// format asked for and stopped at the first that would not go through.
/// `written` is the instant the client last had something written to it and
/// only a frame that went out moves it, so a delta the format writes no frame
/// for - a tool-call fragment, a logprob, neither of which the chat format
/// writes yet (S1) - writes nothing and must not hold the keep-alive comment
/// off.
///
/// Returns whether the stream goes on: `false` when a frame would not go
/// through, which is a gone client as far as this route is concerned.
async fn write_delta(
    delta: &Delta,
    meta: &Meta,
    format: &dyn Format,
    frames: &Frames,
    written: &mut tokio::time::Instant,
) -> bool {
    let mut ok = true;
    let mut wrote = false;
    for frame in format.delta(meta, delta) {
        ok = send_frame(frames, &frame).await;
        wrote = ok;
        if !ok {
            break;
        }
    }
    if wrote {
        *written = tokio::time::Instant::now();
    }
    ok
}

/// The frames the format puts after the engine's `Done` - its finish chunk and
/// whatever its shape follows that with - written in the order it asked for,
/// then `[DONE]`.
async fn write_finish(meta: &Meta, finish_reason: FinishReason, usage: &Usage, format: &dyn Format, frames: &Frames) {
    for frame in format.finish(meta, finish_reason, usage) {
        let _ = send_frame(frames, &frame).await;
    }
    let _ = send_frame(frames, DONE_FRAME).await;
}

/// One streamed answer's frames on their way to the client: the channel the
/// driver writes into, the body adapter that reads out of it, and what the
/// client has done with what it was given ([`Reading`]).
struct Frames {
    /// The driver's half of the body's channel.
    tx: mpsc::Sender<Bytes>,
    /// The client's reading, shared with the body adapter.
    read: Arc<Reading>,
}

/// The client's reading of one streamed answer: how many frames the driver
/// handed the body and how many hyper took out of it, and when the last one
/// went.
///
/// [`WRITE_STALL`] bounds the channel's enqueue, which is not the client
/// reading: [`FRAME_CHANNEL`] frames of a quiet engine's 15-byte keep-alive
/// comments take minutes to fill, so a client that stopped reading was found out
/// only once the channel and the socket buffers behind it were full. The
/// Python's bound is 60 s on the socket write (`serve/server.py`), so these
/// counters are how the driver tells "the client is not taking what I write"
/// from "the client is taking it".
///
/// What a **pull** witnesses is narrower than "the client read it", and the
/// counters must not be read as a 60 s probe of the client's reading pace. hyper
/// pulls a frame off this channel and writes it to the socket for as long as the
/// socket accepts it, into hyper's own buffer and then the kernel's send buffer,
/// so a client that stopped reading keeps being pulled from until those buffers
/// are full. [`Reading::stalled`] therefore fires only once they are and the
/// socket has stopped accepting - which is exactly the property of Python's 60 s
/// `sendall` timeout on the socket write (`serve/server.py`): the write returns
/// while the kernel takes the bytes, and only a peer that never reads makes it
/// time out. A client that reads slowly is not cut by this bound however
/// slowly, and one that stopped reading is cut when its buffers fill, not at
/// 60 s of silence.
struct Reading {
    /// When the body was built: the clock the counters below read.
    born: tokio::time::Instant,
    /// Frames handed to the channel.
    sent: AtomicU64,
    /// Frames hyper pulled out of it.
    pulled: AtomicU64,
    /// The last pull, in nanoseconds since [`Reading::born`].
    last: AtomicU64,
}

/// A `Duration`'s nanoseconds as a number an atomic holds: the spans measured
/// here are a request's own, far inside `u64`'s, so the fallback is never taken.
fn nanos(span: Duration) -> u64 {
    u64::try_from(span.as_nanos()).unwrap_or(u64::MAX)
}

impl Reading {
    /// A fresh record: the clock starts where the body does.
    fn new() -> Self {
        Self {
            born: tokio::time::Instant::now(),
            sent: AtomicU64::new(0),
            pulled: AtomicU64::new(0),
            last: AtomicU64::new(0),
        }
    }

    /// How far [`Reading::born`] is from now.
    fn age(&self) -> u64 {
        nanos(self.born.elapsed())
    }

    /// One frame went into the channel.
    fn sent(&self) {
        self.sent.fetch_add(1, Ordering::SeqCst);
    }

    /// The adapter pulled one frame out for hyper: the client is reading, so
    /// the wait for it starts over.
    fn pulled(&self) {
        let now = self.age();
        self.last.store(now, Ordering::SeqCst);
        self.pulled.fetch_add(1, Ordering::SeqCst);
    }

    /// The stream opened: the wait for the client starts here, not at the body's
    /// birth.
    ///
    /// [`Reading::last`] is the birth until hyper takes the first frame, and
    /// hyper cannot take one before the headers are out - which is the commit
    /// itself. A grant that lands past [`WRITE_STALL`] of the birth (a
    /// `queue_beat` at or above the bound, or an engine call that took that
    /// long) therefore opens a stream whose first frame is already older than
    /// the bound, and a client that had been given nothing to read - and had
    /// not refused to read it - is cut at its own opening. The opening is the
    /// earliest a frame could have been waiting for the client, so the bound
    /// counts from here.
    fn opened(&self) {
        let now = self.age();
        self.last.store(now, Ordering::SeqCst);
    }

    /// Whether a frame has been waiting for the client with no pull of it for
    /// `bound`: frames are queued and the client has taken none for `bound`.
    ///
    /// Not "the client has read nothing for `bound`". A pull is hyper taking the
    /// frame off the channel to write it to the socket, and it goes on while the
    /// socket accepts the bytes into hyper's buffer and the kernel's send buffer;
    /// this is true only once those buffers are full and the socket has stopped
    /// accepting them. The same property as Python's 60 s `sendall` timeout on the
    /// socket write (`serve/server.py`), so a client that reads slowly is never
    /// cut by it - see [`Reading`].
    fn stalled(&self, bound: Duration) -> bool {
        let last = self.last.load(Ordering::SeqCst);
        self.sent.load(Ordering::SeqCst) > self.pulled.load(Ordering::SeqCst)
            && self.age().saturating_sub(last) >= nanos(bound)
    }
}

/// One frame into the body's channel: `true` when it was written, `false` when
/// the client is gone or the write stalled. A stalled write is a gone client as
/// far as this route is concerned - Python's `OSError` on `wfile.write`.
async fn send_frame(frames: &Frames, text: &str) -> bool {
    let frame = if text.starts_with("data: ") {
        text.to_string()
    } else {
        format!("data: {text}\n\n")
    };
    let written = matches!(
        tokio::time::timeout(WRITE_STALL, frames.tx.send(Bytes::from(frame))).await,
        Ok(Ok(()))
    );
    if written {
        frames.read.sent();
    }
    written
}

/// The queue's keep-alive beat, written verbatim: an SSE **comment** ended by
/// its blank line - the Python's `b": keep-alive\n\n"` (`serve/handler.py`
/// 360, 1068), one complete event, which every client ignores and every proxy
/// reads as "still alive" (`QUEUE_BEAT_S`).
const KEEP_ALIVE: &str = ": keep-alive\n\n";

/// One comment into the body's channel, raw - no `data: ` prefix, since a
/// comment is not an event.
async fn send_comment(frames: &Frames, text: &str) -> bool {
    let written = matches!(
        tokio::time::timeout(WRITE_STALL, frames.tx.send(Bytes::from(text.to_string()))).await,
        Ok(Ok(()))
    );
    if written {
        frames.read.sent();
    }
    written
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
    format: &dyn Format,
    frames: &Frames,
    beat: Duration,
    first: &mut Option<oneshot::Sender<First>>,
) -> Grant {
    let waiter = match join_command(shared, ask.model, ask.prefix.clone(), ask.session) {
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
    let mut waiting = Box::pin(grant_and_start(shared, ask, format, waiter));
    loop {
        tokio::select! {
            biased;
            grant = &mut waiting => return *grant,
            () = frames.tx.closed() => return Grant::Gone,
            () = tokio::time::sleep(beat) => {
                // A full beat of waiting: the Python's headers and first
                // comment go out together here.
                if let Some(sender) = first.take() {
                    if sender.send(First::Commit).is_err() {
                        return Grant::Gone;
                    }
                }
                if !send_comment(frames, KEEP_ALIVE).await {
                    return Grant::Gone;
                }
            }
        }
    }
}

/// The grant of a streamed request and the generation under it, in the one
/// future the beats run beside.
async fn grant_and_start(shared: &Shared, ask: &Ask, format: &dyn Format, waiter: ReplyWaiter) -> Box<Grant> {
    // The turn of a streamed request that never reaches its grant is left on
    // every exit without one: the client leaving mid-beat drops this future
    // (and the guard with it), and a wait that ran out answers the refusal
    // below (review C1, `serve/handler.py` 352-357, 878-884).
    let mut pending = PreGrantGuard::new(&shared.handle, &waiter);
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
                // The grant is taken: from here the turn's end is the
                // request's own ([`TurnGuard`]), and the guard owes it no
                // leave.
                pending.granted();
                let (turn, replica) = (*turn, *replica);
                match start_generation(shared, turn, replica, ask.model, ask.gen_request.clone(), format).await {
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
///
/// Every poll of it is a **pull**, and the pull is the only witness the driver
/// has of the client: hyper polls this body as it writes to the socket, so a
/// poll says the socket took the frame into hyper's buffer or the kernel's send
/// buffer, not that the client read it. [`Reading`] records it and [`WRITE_STALL`]
/// runs from the last one, which is why the bound fires when those buffers fill
/// and the socket stops accepting - Python's 60 s `sendall` timeout on the
/// socket write (`serve/server.py`) - and not at 60 s of a client reading slowly.
struct FrameStream {
    /// The driver's frames.
    rx: mpsc::Receiver<Bytes>,
    /// The client's reading: a pull is the one thing that tells the driver the
    /// socket is still taking what it writes, and [`Reading`] is where it is
    /// recorded.
    read: Arc<Reading>,
}

impl Stream for FrameStream {
    type Item = Result<Bytes, std::io::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        match self.rx.poll_recv(cx) {
            Poll::Ready(Some(frame)) => {
                // hyper took one: the client is reading, and the driver's wait
                // for it starts over from here.
                self.read.pulled();
                Poll::Ready(Some(Ok(frame)))
            }
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::too_many_lines)]
mod tests {
    use super::*;
    use futures_util::{stream, StreamExt};

    /// `py_str` is Python's `str()` of a `json.loads` value, the name
    /// `_unknown_model` puts in its 404 text (`serve/handler.py:1066`). The
    /// expected strings are real Python 3 (`str(json.loads(raw))`); the `json!`
    /// literals are the values `json.loads` of those raw texts yields. The last
    /// case pins Python's insertion order all the way down through nested objects
    /// and arrays (real Python keeps it: `z` before `y`, `b` before `a`, `d`
    /// before `c`), parsed with `from_str` so it reads like a request body.
    #[test]
    fn py_str_is_pythons_str_of_a_json_value() {
        let cases: [(Value, &str); 8] = [
            (serde_json::json!(5), "5"),
            (serde_json::json!(true), "True"),
            (serde_json::json!(1.5), "1.5"),
            (serde_json::json!(1e20), "1e+20"),
            (serde_json::json!([1, "a"]), "[1, 'a']"),
            (
                serde_json::json!({"a": 1, "b": [true, null]}),
                "{'a': 1, 'b': [True, None]}",
            ),
            (serde_json::json!({"b": 1, "a": 2}), "{'b': 1, 'a': 2}"),
            // Nested objects and arrays, parsed with `from_str` so the case reads
            // like a request body: Python's `str()` keeps insertion order all the
            // way down (`z` before `y`, `b` before `a`, `d` before `c`).
            (
                serde_json::from_str(r#"{"z":{"b":1,"a":[{"d":1,"c":2}]},"y":0}"#)
                    .expect("a nested request body parses"),
                "{'z': {'b': 1, 'a': [{'d': 1, 'c': 2}]}, 'y': 0}",
            ),
        ];
        for (value, want) in cases {
            assert_eq!(py_str(&value), want, "str() of {value}");
        }
    }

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
            Ok::<_, std::io::Error>(Bytes::from(vec![b'x'; 1 << 20])),
            Ok(Bytes::from(vec![b'x'; 8])),
        ])));
        let Err(answer) = chat_body_bytes(req, 1 << 20, Duration::from_secs(5)).await else {
            panic!("the cap must refuse");
        };
        assert_eq!(answer.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let bytes = axum::body::to_bytes(answer.into_body(), 8 << 10)
            .await
            .expect("the body reads");
        assert_eq!(
            String::from_utf8_lossy(&bytes),
            "{\"error\": {\"type\": \"invalid_request_error\", \"message\": \"the request body is larger than 1 MiB\"}}"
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
