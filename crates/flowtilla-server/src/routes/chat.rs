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
use flowtilla_api::errors::engine_status_and_body;
use flowtilla_engine::generate::{FinishReason, GenEvent, GenRequest, GenStream, Lease};
use flowtilla_engine::outcome::EngineError;
use flowtilla_router::core::types::{Generation, ModelId, ReplicaId, Reply, TurnId};
use futures_util::Stream;
use serde_json::Value;
use tokio::sync::mpsc;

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
/// How long to wait for the engine to release a request once the handler has
/// stopped reading it, before ending the turn anyway. The engine reports its
/// end from its own task; this bound only stops a wedged engine from holding
/// the turn forever.
const RELEASE_WAIT: Duration = Duration::from_secs(5);
/// The SSE frame channel's depth, the same 64 the token channel carries
/// ([`TOKEN_CHANNEL_CAPACITY`][flowtilla_engine::generate::TOKEN_CHANNEL_CAPACITY]).
const FRAME_CHANNEL: usize = 64;

/// What an answer needs to name itself and to end its turn on: the grant's
/// turn and replica, the generation the lease named, and the answer's own id,
/// model and time.
struct Answer {
    turn: TurnId,
    replica: ReplicaId,
    generation: Generation,
    id: String,
    model: String,
    created: u64,
}

/// A request that reached its engine, with the answer's name and the generation
/// to stream.
struct Chat {
    shared: Shared,
    answer: Answer,
    stream: GenStream,
    streamed: bool,
}

/// POST /v1/chat/completions. Python: `serve/handler.py` 1036-1083 `_openai`.
pub(crate) async fn chat_completions(State(shared): State<Shared>, req: Request) -> Response {
    let chat = match prepare(shared, req).await {
        Ok(chat) => chat,
        Err(answer) => return answer,
    };
    if chat.streamed {
        sse_response(chat.shared, chat.answer, chat.stream)
    } else {
        collect_response(chat.shared, chat.answer, chat.stream).await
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
    let streamed = fields.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let model = match fields.get("model").and_then(Value::as_str) {
        Some(name) => await_name(shared, name).await?,
        // Python: `_unknown_model` with `name is None` -> "model is required"
        // (`serve/handler.py` 1006-1019).
        None => {
            return Err(json_response(
                StatusCode::NOT_FOUND,
                &err_body("invalid_request_error", "model is required"),
            ))
        }
    };
    let messages: Vec<Value> = fields
        .get("messages")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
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
            max_new: max_new_of(&fields),
            session,
        },
        streamed,
    ))
}

/// The join, the grant and the generation call under the lease
/// (`docs/design.md` §3.2). `Err` is the answer to send instead of a
/// generation.
async fn generate(shared: &Shared, ask: Ask) -> Result<(Answer, GenStream), Response> {
    let Ask {
        model,
        messages,
        max_new,
        session,
    } = ask;
    let turn = shared.handle.ids().next_turn();
    let waiter = match shared.handle.join(
        turn,
        model,
        // A request holds its model once granted (T1), and every chat request
        // asks for a generation of its own so a pool grant weighs the session
        // (`serve/handler.py` 351: `generation=live is not None`, and
        // `_open_live` always runs before it).
        true,
        true,
        session,
        pool_prefix(Some(&messages), ""),
    ) {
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
        | Reply::Stopped => return Err(confused_reply("chat completions", &reply)),
    };
    let Some(engine) = shared.handle.engine(replica) else {
        // The actor granted a replica this server holds no engine for: the
        // router's own books and its engine table disagree, which is a server
        // fault, not the request's.
        return Err(json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &err_body("server_error", "the router granted a replica it has no engine for"),
        ));
    };
    let generation = engine.generation;
    let lease = Lease {
        replica: replica.0,
        generation: generation.0,
    };
    let request = GenRequest {
        prompt: prompt_of(&messages),
        max_new,
    };
    let stream = match tokio::time::timeout(shared.cfg.control_wait, engine.backend.generate_op(lease, request)).await {
        Ok(Ok(stream)) => stream,
        // The engine refused the lease or is not up: `flowtilla-api`'s one
        // mapping, the same door every `EngineError` answers through.
        Ok(Err(err)) => return Err(engine_response(&err)),
        Err(_) => {
            return Err(json_response(
                StatusCode::SERVICE_UNAVAILABLE,
                &err_body("server_error", "the engine did not answer within its bound"),
            ))
        }
    };
    let answer = Answer {
        turn,
        replica,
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

/// Everything before the engine is asked: the gates, the body, the model name,
/// the session key, the join and the grant, and the generation call under the
/// lease. `Err` is the answer to send instead of a generation.
async fn prepare(shared: Shared, req: Request) -> Result<Chat, Response> {
    let (ask, streamed) = admit(&shared, req).await?;
    let (answer, stream) = generate(&shared, ask).await?;
    Ok(Chat {
        shared,
        answer,
        stream,
        streamed,
    })
}

// The body.

/// A chat body: the same read as a control body's, under the payload cap and
/// the same three answers (`serve/handler.py` 279-296, 963-991).
async fn json_chat_body(req: Request) -> Result<serde_json::Map<String, Value>, Response> {
    let body = axum::body::to_bytes(req.into_body(), CHAT_BODY_MAX)
        .await
        .map_err(|_| {
            json_response(
                StatusCode::PAYLOAD_TOO_LARGE,
                &err_body(
                    "invalid_request_error",
                    &format!("the request body is larger than {CHAT_SIZE_TEXT}"),
                ),
            )
        })?;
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

/// The request headers as the affinity key reads them: lower-cased names, in
/// the order they arrived.
fn header_pairs(headers: &HeaderMap) -> Vec<(String, String)> {
    headers
        .iter()
        .filter_map(|(name, value)| Some((name.as_str().to_lowercase(), value.to_str().ok()?.to_string())))
        .collect()
}

/// The token cap: `max_completion_tokens` then `max_tokens`
/// (`serve/handler.py` 1046 `_checked_max_tokens`). 0, absent or negative is
/// the rest of the context, which the engine reads as "no cap".
fn max_new_of(fields: &serde_json::Map<String, Value>) -> u32 {
    for key in ["max_completion_tokens", "max_tokens"] {
        if let Some(Value::Number(n)) = fields.get(key) {
            if let Some(wanted) = n.as_u64() {
                return u32::try_from(wanted).unwrap_or(u32::MAX);
            }
        }
    }
    0
}

/// The prompt text.
///
/// Flowtilla choice: the chat template is the Basalt adapter's (phase 2,
/// `docs/plan.md` §5), and the fake engine answers from its scripted reply
/// whatever the prompt says. This is the messages' text in order, so a real
/// template can replace it without touching the route.
fn prompt_of(messages: &[Value]) -> String {
    messages
        .iter()
        .filter_map(|message| message.get("content").and_then(Value::as_str))
        .collect::<Vec<_>>()
        .join("\n")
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

/// Read the whole generation, then answer it as one JSON object.
///
/// The turn ends only after the engine has released the request: the loop runs
/// to the engine's own end (or the write stall), then waits for that release
/// and only then sends `RequestEnded`.
async fn collect_response(shared: Shared, answer: Answer, mut stream: GenStream) -> Response {
    let Answer {
        turn,
        replica,
        generation,
        id,
        model,
        created,
    } = answer;
    let mut content = String::new();
    let mut tokens = 0_u64;
    let mut finish = FinishReason::Stop;
    let mut stalled = false;
    let mut failure: Option<EngineError> = None;
    loop {
        match tokio::time::timeout(WRITE_STALL, stream.next()).await {
            Err(_) => {
                // The engine went silent for the whole bound: the request is
                // taken as gone, as a dead socket is in Python.
                stream.cancel();
                stalled = true;
                break;
            }
            Ok(None) => break,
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
    // then end the turn. Dropping the handler is not the end - this is.
    stream.wait_ended(RELEASE_WAIT).await;
    let _ = shared.handle.request_ended(turn, replica, generation);
    if stalled {
        return json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &err_body("server_error", "the engine stopped answering mid-request"),
        );
    }
    if let Some(err) = failure {
        return engine_response(&err);
    }
    json_response(
        StatusCode::OK,
        &completion_body(&id, &model, created, &content, openai_finish(finish), tokens),
    )
}

/// Answer a streamed generation: the SSE headers now, the frames as the engine
/// reports them, and `data: [DONE]` at the end.
///
/// A task drives the engine so the response can be returned before the first
/// token: it owns the [`GenStream`], writes each frame into the channel the
/// body reads, and on the engine's end - or on the client going away, which
/// closes the channel - cancels the request, waits for the engine to release
/// it and only then ends the turn. That wait is what keeps a client that
/// leaves from freeing the replica while the engine is still decoding
/// (`docs/design.md` §3.2).
fn sse_response(shared: Shared, answer: Answer, mut stream: GenStream) -> Response {
    let Answer {
        turn,
        replica,
        generation,
        id,
        model,
        created,
    } = answer;
    let (tx, rx) = mpsc::channel::<Bytes>(FRAME_CHANNEL);
    tokio::spawn(async move {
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
                next = tokio::time::timeout(WRITE_STALL, stream.next()) => next,
                () = tx.closed() => break,
            };
            writing = match next {
                // The engine went silent for the whole bound: the request is
                // taken as gone, as a dead socket is in Python.
                Err(_) | Ok(None) => false,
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
        stream.cancel();
        stream.wait_ended(RELEASE_WAIT).await;
        let _ = shared.handle.request_ended(turn, replica, generation);
    });
    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    // Proxies pass each event at once (`serve/handler.py` 1002).
    headers.insert("x-accel-buffering", HeaderValue::from_static("no"));
    let mut response = Response::new(Body::from_stream(FrameStream { rx }));
    *response.headers_mut() = headers;
    response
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
