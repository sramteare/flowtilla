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

use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant, UNIX_EPOCH};

use axum::body::{Body, Bytes};
use axum::extract::{ConnectInfo, Request};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::Response;
use flowtilla_api::errors::{engine_error_data, outcome_error_data, retry_after_secs, ErrorData};
use flowtilla_engine::generate::{
    channel, AnswerNow, Delta, FinishReason, GenEvent, GenRequest, GenStream, Lease, Prompt, Timings, Usage,
};
use flowtilla_engine::outcome::{EngineError, ENGINE_ERROR_KIND};
use flowtilla_engine::shaping::CTX_SLACK;
use flowtilla_router::api::{
    figures_of_done, figures_without_done, history_finish, prompt_tokens_seen, summary_of, Generation, ModelId,
    Outcome, ReplicaId, Reply, ReplyWaiter, RequestSummary, RouterError, RouterHandle, Times, TurnFigures, TurnId,
    TurnStart,
};
use futures_util::{Stream, TryStreamExt};
use serde_json::Value;
use tokio::sync::{mpsc, oneshot};

use super::body::{confused_sentence, err_body, json_response, refusal_answer, AWAIT_BOUND, AWAIT_CLOSED};
use super::live::LiveHandle;
use super::media;
use super::ServerConfig;
use super::Shared;
use crate::security;
use crate::telemetry::{TelemetryHandle, TelemetryMsg};

/// The per-format half of a generation answer: the writer one answer's frames
/// are made by, and the error body a refusal is answered with. The turn itself
/// (the join, the grant, the engine call, the write bound, the quiet beat and
/// the turn's end) is the same for every format, so only these shapes are asked
/// of the route.
///
/// A format is handed the [`Meta`] of the turn it answers and never asks the
/// router for anything: what it produces is bytes, in the order they go out.
///
/// The frames are the format's own, **terminator included**. A format that ends
/// its stream with a frame of its own (`OpenAI`'s `data: [DONE]`) puts it in
/// [`AnswerWriter::finish`] and [`AnswerWriter::failed`], and the driver writes
/// what it is handed and adds nothing: a writer of another API - block indexes,
/// sequence numbers, an idle event, no terminator at all - goes out byte for
/// byte as its writer made it.
pub(super) trait Format: Send + Sync + 'static {
    /// The answer id of a granted turn.
    fn id(&self, turn: TurnId) -> String;

    /// A fresh writer for one answer.
    fn writer(&self, meta: Meta) -> Box<dyn AnswerWriter>;

    /// The body of an error answered before any header went out, and the frames
    /// of one after: `(status, kind, message)` -> this API's error body.
    fn error_body(&self, status: StatusCode, kind: &str, message: &str) -> String;

    /// The body with the [`Cause`] the error carries: an API whose Python
    /// answers a refusal and an engine failure differently (the Responses
    /// route does - `serve/handler.py` 1138-1190, 1226-1230) overrides this;
    /// the default is [`Format::error_body`], so a format that answers every
    /// error the same way ignores the cause and its bytes do not move.
    fn error_body_cause(&self, status: StatusCode, kind: &str, message: &str, cause: &Cause) -> String {
        let _ = cause;
        self.error_body(status, kind, message)
    }

    /// The `(status, body)` a **collected** answer error carries. The default
    /// is the shared table's status with the format's body; a route whose
    /// Python answers the collect errors at statuses of its own (the
    /// Responses collect arm: `serve/handler.py` 1180-1190 - a death is 503,
    /// any other engine error is 500) overrides it.
    fn collected_error(&self, error: &Error) -> (StatusCode, String) {
        (
            error.status,
            self.error_body_cause(error.status, &error.kind, &error.message, &error.cause),
        )
    }

    /// Whether a streamed answer waits for the engine's prompt count before
    /// its headers go out.
    ///
    /// Python: `primed` (`basalt @ 0db0a4faa, serve/prompt.py` 136-162)
    /// advances a streamed answer's events until the engine has counted a text
    /// prompt, so an error the count finds - a prompt over the context - is
    /// answered before the headers and not as a 200 carrying an error inside
    /// the stream. Python calls it on chat (`basalt @ 0db0a4faa,
    /// serve/handler.py` 1113), on Responses (1172) and on Messages (1614);
    /// `_completions` has none - its stream opens first - so that format
    /// answers `false` and nothing waits for it.
    fn primed(&self) -> bool {
        true
    }

    /// What a format does with an engine error the engine call itself
    /// returned, before any event - the generation's start. Python's `primed`
    /// (`serve/prompt.py` 136-162) re-raises a `ValueError` (an engine
    /// refusal or failure) before the stream's headers go out and holds a dead
    /// engine's exception to raise inside the replay (`serve/handler.py`
    /// 1226-1230). The driver's own `primed` wait ([`Format::primed`]) asks this
    /// hook for the one error of that class it can meet: a
    /// [`raised_as_value_error`] read as the engine's **first event** - the
    /// count's refusal, with nothing held before it. The re-raise is Python's
    /// unconditional one, so a `Hold` answer is taken as a refusal and the
    /// driver answers the error as data whatever the table said; the tables of
    /// the routes that hold a death answer the two `ValueError` families as
    /// refusals anyway. The errors the wait holds - a death, a busy, the
    /// starting, and the error of an answer whose events were already running -
    /// never reach the hook: they ride the stream as the pump's own arm writes
    /// them. What the wait does not reach - a prompt that needs no count, a
    /// format that does not prime, or an error behind the beat's bound -
    /// answers after the headers the same way. The default is the refusal every
    /// route answers now - the error as data, no retry ask.
    fn start_error(&self, error: &EngineError) -> StartError {
        StartError::Refuse(engine_error(error))
    }

    /// The status and the retry ask of a refusal answered **before any header
    /// went out** - the head [`body::refusal_answer`] writes. The default is
    /// the shared table's: the error's own status, and the `Retry-After` the
    /// refusal carries. A route whose answers come from its own table
    /// (`routes::error_map`) overrides it, so the status on the wire is that
    /// table's figure and a change to the shared one cannot move it.
    fn refusal_head(&self, error: &Error) -> (StatusCode, bool) {
        (error.status, true)
    }

    /// The route this format answers, named the way `routes::body`'s
    /// `confused_sentence` names it - the name a refusal that lands on the wrong
    /// command's shape gives the client.
    ///
    /// One format per route today (`ChatFormat` is `/v1/chat/completions`,
    /// `CompletionsFormat` is `/v1/completions`, and a lane D format is one API's
    /// one route), which is what lets the turn machinery name the route without
    /// the request: a format is handed per answer and never sees one. A format
    /// that came to answer two routes would have to name them here as one, or
    /// the route would have to be handed down instead.
    fn route(&self) -> &'static str;

    /// The API path this format's requests are stored under: the history row's
    /// `path` key (`basalt @ 0db0a4faa serve/service.py` 2326). Python's
    /// `request_path` (`serve/handler.py` 110-113) only strips the query and
    /// the trailing slash and folds the two `/v1/v1` aliases (`serve/handler.py`
    /// 99), and each generating route has exactly one normalized path (the list
    /// at `serve/handler.py` 51), so a per-format constant is exact: it equals
    /// the value Python stores.
    fn path(&self) -> &'static str;
}

/// The monitor decorator over an answer's writer (`serve/handler_chat.py`'s
/// `monitor.capture`): every frame of `opening` / `delta` / `finish` /
/// `failed` is parsed back - `event: <name>` and `data: <json>` lines - and
/// sent as `MonitorEat`, while the frames go out unchanged. `data: [DONE]`,
/// comment / keep-alive frames and non-JSON data are skipped, and `idle`
/// frames are not items. Wrapped only when the request is being recorded.
struct MonitorWriter {
    inner: Box<dyn AnswerWriter>,
    feed: MonitorFeed,
}

impl MonitorWriter {
    /// Parse one frame into a `MonitorEat` item, skipping what is not an
    /// item. The API by route: chat `Openai`, responses `Responses`,
    /// messages `Anthropic` with the event name as the first `Value`.
    fn eat_frame(&self, frame: &str) -> Option<crate::telemetry::EatItem> {
        let mut event: Option<String> = None;
        let mut data: Option<String> = None;
        for line in frame.lines() {
            if let Some(name) = line.strip_prefix("event:") {
                event = Some(name.trim().to_string());
            } else if let Some(payload) = line.strip_prefix("data:") {
                data = Some(payload.trim().to_string());
            }
        }
        let data = data?;
        if data == "[DONE]" {
            return None;
        }
        let parsed = serde_json::from_str::<Value>(&data).ok()?;
        Some(match self.feed.api {
            crate::telemetry::monitor::Api::Anthropic => {
                crate::telemetry::EatItem::Anthropic(Value::String(event.unwrap_or_default()), parsed)
            }
            crate::telemetry::monitor::Api::Openai | crate::telemetry::monitor::Api::Responses => {
                crate::telemetry::EatItem::Json(parsed)
            }
        })
    }

    fn eat_all(&self, frames: &[String]) {
        let items: Vec<crate::telemetry::EatItem> = frames.iter().filter_map(|frame| self.eat_frame(frame)).collect();
        if !items.is_empty() {
            self.feed.eat(items);
        }
    }
}

impl AnswerWriter for MonitorWriter {
    fn opening(&mut self) -> Vec<String> {
        let frames = self.inner.opening();
        self.eat_all(&frames);
        frames
    }

    fn delta(&mut self, delta: &Delta) -> Vec<String> {
        let frames = self.inner.delta(delta);
        self.eat_all(&frames);
        frames
    }

    fn finish(&mut self, end: &End) -> Vec<String> {
        let frames = self.inner.finish(end);
        self.eat_all(&frames);
        frames
    }

    fn failed(&mut self, error: &Error) -> Vec<String> {
        let frames = self.inner.failed(error);
        self.eat_all(&frames);
        // A refusal after the headers: `serve/handler.py`'s `_json` runs
        // `monitor.json` for the error object before it looks at `sse_open`,
        // so the record takes the status and the error object the frame
        // carries, not a completed 200.
        if let Some(obj) = frames.iter().find_map(|frame| {
            frame
                .lines()
                .find_map(|line| line.strip_prefix("data:"))
                .map(str::trim)
                .filter(|data| *data != "[DONE]")
                .and_then(|data| serde_json::from_str::<Value>(data).ok())
        }) {
            self.feed.reply(i64::from(error.status.as_u16()), obj);
        }
        frames
    }

    fn idle(&mut self) -> String {
        self.inner.idle()
    }

    fn idle_every(&self) -> Duration {
        self.inner.idle_every()
    }

    fn collected(&mut self) -> String {
        self.inner.collected()
    }
}

/// Wrap `writer` in the monitor decorator when a record was begun. The
/// decorator holds a clone of the no-`Drop` feed handle; the single
/// `MonitorFinish` (the guard's, or the pre-guard value) finishes the
/// record exactly once on its drop.
fn monitor_wrap(writer: Box<dyn AnswerWriter>, monitor: Option<&MonitorFinish>) -> Box<dyn AnswerWriter> {
    let Some(monitor) = monitor else {
        return writer;
    };
    Box::new(MonitorWriter {
        inner: writer,
        feed: monitor.feed.clone(),
    })
}

/// One answer's writer: the state and the frames of a single generation, from
/// its first frame to its last.
///
/// A driver makes exactly one per answer and asks it in order - [`opening`],
/// then [`delta`] per engine step, then [`finish`], [`failed`] or [`idle`] as
/// the reply ends - and a collected answer is [`collected`] after [`finish`].
/// Whatever a method hands back is written as it stands: a complete SSE frame
/// ends with its blank line, and a writer that prefixes `data: ` or names an
/// `event: ` does so itself.
///
/// **[`failed`] can arrive without [`opening`] having run.** A refusal that
/// lands after the queue's beat committed the headers - the engine call running
/// out its bound, the engine side going away, the router refusing a turn this
/// stream was granted - rides the writer as [`failed`] and nothing else: the
/// grant never produced an answer, so there is no opening to write. That is what
/// the port has always done (`serve/handler.py` 1078-1083 is the error frame and
/// the terminator and nothing before them, and the Rust this replaces wrote
/// `data: {body}` then `data: [DONE]` with no opening between), so a writer must
/// not read state [`opening`] seeds. [`writer_tests`] pins it with a writer whose
/// `opening` seeds a flag and whose `failed` reports the flag.
///
/// The state is the writer's and no one else's: the block indexes, the sequence
/// numbers and the open items a lane D format keeps are per answer, and two
/// answers running at once never share one.
pub(super) trait AnswerWriter: Send {
    /// Complete SSE frames (each ends with `"\n\n"`; the writer writes
    /// `data: ` / `event: ` itself).
    ///
    /// Not every answer gets one: a refusal that lands after the headers went
    /// out reaches [`failed`] without ever reaching here.
    fn opening(&mut self) -> Vec<String>;

    /// One delta as the frames it carries, in the order they go out.
    fn delta(&mut self, delta: &Delta) -> Vec<String>;

    /// The frames after the engine's `Done`, INCLUDING the stream's terminator
    /// if this API has one.
    fn finish(&mut self, end: &End) -> Vec<String>;

    /// The frames of a failure after the headers went out (engine error, engine
    /// gone, a refusal that arrives after the headers): the error as data, so
    /// the writer builds its own frame out of the status, the `type` and the
    /// message instead of parsing a rendered body back apart. Includes the
    /// terminator.
    ///
    /// May be the only frame method a writer is ever asked: see the trait's note
    /// on [`opening`]. It must not depend on state [`opening`] seeds.
    fn failed(&mut self, error: &Error) -> Vec<String>;

    /// What a quiet stream sends after [`AnswerWriter::idle_every`] without a
    /// frame: a keep-alive comment or an event.
    fn idle(&mut self) -> String;

    /// How long a stream may go quiet before [`AnswerWriter::idle`] goes out.
    fn idle_every(&self) -> Duration;

    /// The collected (non-streamed) 200 body, after [`AnswerWriter::finish`].
    fn collected(&mut self) -> String;
}

/// The engine's word on how a reply ended, and what it cost: the `Done`'s three
/// figures as an answer carries them, the timings `None` where the engine
/// measured nothing.
#[derive(Clone)]
pub(super) struct End {
    /// Why the reply ended.
    pub(super) finish_reason: FinishReason,
    /// What the generation cost.
    pub(super) usage: Usage,
    /// How long it took, or `None` where the engine reported none.
    pub(super) timings: Option<Timings>,
    /// The stop string the engine hit and ended the reply on (IR-1), `None`
    /// when something else ended it: Python's `done["stop_sequence"] =
    /// stops.hit` (`serve/service.py` 2383), which the Anthropic route
    /// answers as its `stop_sequence` end reason (`serve/api/anthropic.py`
    /// 96-98).
    pub(super) stop_sequence: Option<String>,
}

/// The engine's timings as an answer carries them: the zero default stands for
/// "unmeasured", and Python adds the field only when the `DONE` line carried one
/// (`serve/api/openai.py` 216-217).
fn reported(timings: &Timings) -> Option<Timings> {
    if *timings == Timings::default() {
        None
    } else {
        Some(*timings)
    }
}

// The `OpenAI` writers' shared frames. One source for each, so the chat and the
// raw writers cannot drift apart: they are the same `OpenAI` stream.

/// The `OpenAI` writers' terminator: `data: [DONE]` (`serve/handler.py` 1074),
/// the one frame both of them end a stream with - a finish and a failure alike.
/// The driver never writes it: a terminator is the format's own.
pub(super) fn openai_done() -> String {
    flowtilla_api::openai::sse::DONE_FRAME.to_string()
}

/// The `OpenAI` writers' failure frames: the error body as one `data: ` frame,
/// then the terminator (`serve/handler.py` 1078-1083).
pub(super) fn openai_failed(body: &str) -> Vec<String> {
    vec![format!("data: {body}\n\n"), openai_done()]
}

/// The `OpenAI` writers' quiet beat: the queue's keep-alive comment, written
/// verbatim - an SSE comment and its blank line (`serve/handler.py` 1068-1070).
pub(super) fn openai_idle() -> String {
    KEEP_ALIVE.to_string()
}

/// What an answer names itself with, and what a [`Format`]'s writer writes into
/// its frames: the answer's id, the model it names and the second it was created.
pub(super) struct Meta {
    pub(super) id: String,
    pub(super) model: String,
    pub(super) created: u64,
}

/// How long a write to the client may go without progress before the request
/// is taken as gone: the Python's 60 s socket timeout (`serve/server.py`),
/// which cuts a client whose connection died without a close. It bounds the
/// route's own writes ([`send_frame`]) and the client's **reading** of them
/// ([`Reading`]): the channel's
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
///
/// `pub(super)` for the `OpenAI` writers: a stream's quiet beat is its
/// [`AnswerWriter::idle_every`], and the two `OpenAI` routes answer with this
/// figure and [`KEEP_ALIVE`]'s comment - one source for the beat the queue
/// writes before a grant and the beat a stream writes after one.
pub(super) const KEEPALIVE_S: Duration = Duration::from_secs(10);
/// The Python's `HTTP_BODY_S` (`serve/handler.py` 96): `timeout = HTTP_BODY_S`
/// (`serve/handler.py` 158) is put on the connection by `setup`, so every
/// header and body read carries it, and `_read` (`serve/handler.py` 226-231)
/// turns a read that stops arriving into the 408 `BadBody`
/// "the request body stopped arriving" with `close_connection = True`. Like
/// the socket timeout it bounds one blocked read, not the whole upload: a
/// client that keeps sending may take as long as it likes.
pub(crate) const HTTP_BODY_S: Duration = Duration::from_secs(60);
/// How long to wait for the engine to release a request once the handler has
/// stopped reading it, before ending the turn anyway. The engine reports its
/// end from its own task; this bound only stops a wedged engine from holding
/// the turn forever.
const RELEASE_WAIT: Duration = Duration::from_secs(5);
/// How long the record waits for the trailing `Done` once the engine has
/// released the request. The release means the remaining events are already
/// buffered, so this bounds only a pathological stream.
const TRAIL_READ: Duration = Duration::from_secs(2);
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

/// An error `routes::turn` answers with, kept as **data** and not as a body:
/// the status it answers with, the error `type`, and the message.
///
/// A format renders it with [`Format::error_body`], and an [`AnswerWriter`]
/// builds its own error frame out of the three fields. That is why a failure
/// reaches a writer as this and not as a rendered string: the Anthropic and the
/// Responses error frames are not `OpenAI`'s, and a writer handed `OpenAI`'s
/// JSON would have to parse it back apart to reach the type and the message.
#[derive(Clone, Debug)]
pub(super) struct Error {
    /// The status the answer carries, where a status code is still answered.
    pub(super) status: StatusCode,
    /// The error `type` - `OpenAI`'s word for the kind of failure, and the
    /// `type` of an error frame of another API.
    pub(super) kind: String,
    /// What went wrong, in the words the answer gives the client.
    pub(super) message: String,
    /// What kind of failure this is: the router's refusal of the request or
    /// the engine's own failure. The `kind` cannot tell them apart - both
    /// arrive as `server_error` - and an API answers them differently
    /// ([`Format::error_body_cause`], [`AnswerWriter::failed`]).
    pub(super) cause: Cause,
    /// The counts of a `ContextOverflow` (prompt.py 17-29), when this error
    /// is one: the Messages route answers with Python's `anthropic_text()`
    /// over them (handler.py 835-836); every other route answers `message`.
    // Boxed: `Error` sits in `Refusal`, whose size clippy bounds.
    pub(super) overflow: Option<Box<OverflowCounts>>,
}

/// The counts of Python's `ContextOverflow` (prompt.py 20-22).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct OverflowCounts {
    /// The prompt's token count.
    pub prompt: i64,
    /// The context window.
    pub context: i64,
    /// The answer cap; `None` for a `context_no_room` refusal.
    pub max_new: Option<i64>,
}

/// Python's `ContextOverflow.anthropic_text` (prompt.py 24-29) over this
/// file's counts and the exception's text.
pub(super) fn anthropic_text(counts: OverflowCounts, text: &str) -> String {
    flowtilla_engine::basalt::session::text_prompt::anthropic_text(counts.prompt, counts.context, counts.max_new, text)
}

impl OverflowCounts {
    /// The counts of an [`EngineError::ContextOverflow`], when it is one.
    pub(super) fn of(error: &EngineError) -> Option<Self> {
        match error {
            EngineError::ContextOverflow {
                prompt,
                context,
                max_new,
                ..
            } => Some(Self {
                prompt: *prompt,
                context: *context,
                max_new: *max_new,
            }),
            EngineError::Start(_)
            | EngineError::Died { .. }
            | EngineError::Stuck { .. }
            | EngineError::WakeBlocked { .. }
            | EngineError::Unsupported(_)
            | EngineError::Busy
            | EngineError::Asleep
            | EngineError::TimedOut { .. }
            | EngineError::Failed { .. } => None,
        }
    }
}

/// The family an [`Error`] belongs to, structured so a format can answer each
/// by the Python's arm for it and not by a word in the message.
#[derive(Clone, Debug)]
pub(super) enum Cause {
    /// The router refused the request: a Python exception of
    /// `serve/engine/errors.py` raised before the generation ran.
    Refused(RefusalCause),
    /// The engine failed the request: an `EngineError`, which the Python's
    /// `EngineError` is a `ValueError`.
    Engine(EngineCause),
}

/// The refusal the router answered with, as the Python exception it stands
/// for. `EngineStarting` and `ServerStarting` have no router `Outcome` to
/// stand behind: the start-up refusal is answered as a raw response outside
/// these errors (rule R5.1), so neither can arrive here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum RefusalCause {
    /// `ModelBusy` (`serve/engine/errors.py` 49): 409, and the Responses
    /// route's prepare arm answers it with the `model_busy` code
    /// (`serve/handler.py` 1144-1146).
    ModelBusy,
    /// `RamShort(GpuBusy)` (78): `_starting` - 503, the two-key body, and
    /// the `Retry-After` (432-433, caught at 872-873).
    RamShort,
    /// `GpuBusy` (74), including the `_nowhere` 503 and the wake-blocked:
    /// the Responses route's prepare arm answers it with the Responses body,
    /// the `server_error` code and no restart hint (1147-1149).
    GpuBusy,
    /// `EngineStuck` (66): the same prepare arm (1147-1149).
    EngineStuck,
    /// `EngineDied` (24) from the router's books - the load that failed, the
    /// engine the actor lost: the same prepare arm (1147-1149). The engine's
    /// own death on a stream is [`EngineCause::Died`].
    EngineDied {
        /// The message the router's `Outcome` carries - the plain `str(e)` the
        /// Responses prepare arm answers (`serve/handler.py` 1147-1149), before
        /// the API's `died()` wraps it with the restart hint for the chat arm
        /// (874-875). The [`Error`]'s own `message` is the hinted one; a format
        /// that answers the plain words reads them here.
        plain_message: String,
    },
    /// `ModelUnavailable` (45): not caught by `_responses` - the `do_POST`
    /// arm's two-key 503 without the retry ask (872-873).
    ModelUnavailable,
    /// A refusal with no Python exception of its own: the wait bound, the
    /// join that never reached the actor's door, the reply the router should
    /// not have sent.
    Other,
}

/// The engine's failure, as the Python exception it stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum EngineCause {
    /// `EngineDied` (24), and `EngineStartError` (28) its subclass: the
    /// process ended; the API's table appends the restart hint.
    Died,
    /// `EngineError` (57, a `ValueError`) that is neither a death nor the
    /// engine's refusal of this request: the 5xx, the stuck, the busy, the
    /// asleep - the collect arm answers it 500 (1184-1186) and the stream's
    /// loop answers it `response.failed` with the `server_error` code
    /// (1131-1134).
    Failed,
    /// The engine refused **this** request (an `EngineError::Failed` at a
    /// 4xx here). Python raises that as a plain `ValueError` (`request_err`,
    /// `serve/engine/process.py` 200-209), not an `EngineError`, so it skips
    /// the collect arm's `EngineError` catch and the `ValueError` arm answers
    /// it the `ResponsesError` way, 400 with the `input` param (1186-1188; at
    /// the start, 1175-1177).
    Refused,
}

/// The router's `Outcome` as the refusal it is.
fn refusal_cause(outcome: &Outcome) -> RefusalCause {
    match outcome {
        Outcome::ModelBusy { .. } => RefusalCause::ModelBusy,
        Outcome::RamShort { .. } => RefusalCause::RamShort,
        Outcome::GpuBusy { .. } => RefusalCause::GpuBusy,
        Outcome::EngineStuck { .. } => RefusalCause::EngineStuck,
        // The router's death carries its own message: the Responses prepare
        // arm answers the plain `str(e)` (1147-1149), the chat arm the hinted
        // one (874-875), so the plain words travel on the cause.
        Outcome::EngineDied { message } => RefusalCause::EngineDied {
            plain_message: message.clone(),
        },
        Outcome::ModelUnavailable { .. } => RefusalCause::ModelUnavailable,
    }
}

/// The `EngineError` as the engine failure it is: the deaths (and the start
/// error, their subclass, and the engine ended for running out its bound)
/// apart; the engine's 4xx refusal of this request apart; every other engine
/// error - the 5xx, the stuck, the busy, the asleep - is a failure.
///
/// `pub(super)` for the Responses route's [`Format::start_error`], which holds
/// the deaths and answers the rest by this same mapping
/// (`serve/handler.py` 851-856, 1181-1190).
pub(super) fn engine_cause(error: &EngineError) -> EngineCause {
    match error {
        // The process ended, the start error its subclass, and the engine the
        // server ended for running out its bound: Python's `EngineSilent` is
        // an `EngineDied` subclass (`serve/engine/errors.py` 53), so all three
        // are the death family - the collect arm's 503 with the restart hint
        // (1181-1183), not a live engine's 500 (1184-1186).
        EngineError::Start(_) | EngineError::Died { .. } | EngineError::TimedOut { .. } => EngineCause::Died,
        EngineError::Failed {
            status: Some(400..=499),
            ..
        }
        // A coded context refusal is the request's fault (v0.10.0
        // `request_err`, process_lines.py 162-166).
        | EngineError::ContextOverflow { .. } => EngineCause::Refused,
        // The 5xx and the malformed `Failed`, and every other engine error:
        // the failure family.
        EngineError::Stuck { .. }
        | EngineError::WakeBlocked { .. }
        | EngineError::Unsupported(_)
        | EngineError::Busy
        | EngineError::Asleep
        | EngineError::Failed { .. } => EngineCause::Failed,
    }
}

/// Whether Python raises this engine error as a **`ValueError`**, which is the
/// only class `primed` re-raises before a stream's headers go out (`basalt @
/// 0db0a4faa, serve/prompt.py` 154-157: `except ValueError: events.close();
/// raise`); every other exception is held (`later = e`, 158-160) to raise inside
/// the replay, so the client has its 200 and the stream's own error frame
/// (`serve/handler.py` 1131-1136 on chat, 1226-1230 on Responses, 1633-1638 on
/// Messages). It is the driver's `primed` wait that asks ([`stream_driver`]),
/// and only for an error read as the engine's **first event**: once an event was
/// held, Python's stream had begun (`_sse` precedes its consume loop) and its
/// `except ValueError` arms write the error into the open stream. The engine
/// call's own error never goes through the wait, because in Python that error is
/// raised before the generator `primed` wraps and reaches the `do_POST` arms
/// instead (`serve/handler.py` 851-877).
///
/// The Python class of every [`EngineError`] variant, as [`engine_cause`] and
/// `flowtilla_api::errors::engine_error_data` already read it for the status:
///
/// | `EngineError` | Python raises | `serve/engine/errors.py` | `ValueError` |
/// |---|---|---|---|
/// | `Start(_)` | `EngineStartError(EngineDied)` | 28 over 24 | no - a `RuntimeError` |
/// | `Died { .. }` | `EngineDied(RuntimeError)` | 24 | no |
/// | `TimedOut { .. }` | `EngineSilent(EngineDied)` - the engine ended for running out its bound | 53 over 24 | no |
/// | `Stuck { .. }` | `EngineStuck(RuntimeError)` | 66 | no |
/// | `WakeBlocked { .. }` | `WakeBlocked(RuntimeError)` | 70 | no |
/// | `Busy` | `GpuBusy(RuntimeError)`, and the busy `ModelBusy` | 74, 49 | no |
/// | `Asleep` | the `GpuBusy` of the service's FIFO that wakes first (`serve/service.py` 489-490) | 74 | no |
/// | `Unsupported(_)` | no exception at all: `Service.sleep`'s `"unsupported"` answer, which `Backend::generate` never raises | — | no |
/// | `Failed { status: Some(503), .. }` | the starting/busy signal: `EngineStarting` (36), `GpuBusy` (74), `ModelUnavailable` (45) | as named | no |
/// | `Failed { status: Some(400..=499), .. }` | the request's own fault: the plain `ValueError` of `room_error`/`overflow_error` (`serve/prompt.py` 16-29) and of `request_err` (`serve/engine/process.py` 200-209, whose `REQUEST_ERRS` line is a 400) | — | **yes** |
/// | `Failed { status: Some(5xx but 503), .. }` | `EngineError(ValueError)` - "the engine failed a request for a reason of its own (a CUDA error, a timed-out device wait): a 500… A `ValueError`, so every path that ends a request on the engine's ERR line still does" | 57 | **yes** |
///
/// A `Failed` that never got a status is the generic `OpenAI` child's, and the
/// `kind` field is what names it - a frozen type's own seam, no new variant.
/// Python has no generic child; the nearest Python case is its own engine's
/// connection breaking mid-request, which raises `EngineDied` (`serve/engine/
/// errors.py` 24, a `RuntimeError`), held. Only the Basalt engine's ERR line is
/// Python's `EngineError(ValueError)`:
///
/// | `Failed { status: None, kind }` | produced by | the nearest Python raises | `ValueError` |
/// |---|---|---|---|
/// | `"engine_error"` | the Basalt engine's ERR line: `basalt/backend/session_map.rs` 180 and 248 | `EngineError(ValueError)` (`serve/engine/errors.py` 57) | **yes** |
/// | `"transport"` | the generic child's HTTP layer: a refused connect, a broken connection - `openai_child/backend.rs` 671-683 `error_may_mean_death` reads it as a possible death | `EngineDied(RuntimeError)` - the engine's connection (`serve/engine/errors.py` 24) | no |
/// | `"stream"` | the generic child's SSE stream breaking: `openai_child/stream.rs` 41, 75, 226 | `EngineDied(RuntimeError)` - the reply's source died with it | no |
/// | the probe's op kinds, `"slots"`, `"metrics"` | the generic child's control calls: `openai_child/probe.rs` 209-232 | `EngineDied(RuntimeError)` as the data plane's, once `error_may_mean_death` reads the end | no |
/// | `"sleep"`, `"wake"`, `"unload"` | the generic child's lifecycle calls: `openai_child/backend.rs` 716, 1068 | the `RuntimeError`s of the service's sleep/wake path, not a request refusal | no |
///
/// Both `ValueError` rows are the count's own refusals too: the prompt over the
/// context is the first row's plain `ValueError` from `settle`
/// (`serve/prompt.py` 100-113), which is what the driver's wait reads as an
/// engine's first event.
#[must_use]
pub(super) fn raised_as_value_error(error: &EngineError) -> bool {
    match error {
        // The deaths and the family around them: `RuntimeError`s, held by
        // `primed` and raised inside the replay.
        EngineError::Start(_)
        | EngineError::Died { .. }
        | EngineError::TimedOut { .. }
        | EngineError::Stuck { .. }
        | EngineError::WakeBlocked { .. }
        | EngineError::Busy
        | EngineError::Asleep
        // Not an exception of Python's at all, and no generation produces it.
        | EngineError::Unsupported(_)
        // The child engine's 503 is its starting/busy signal, not a refusal of
        // the request: Python's `RuntimeError`s above (`flowtilla-api`'s table
        // reads it the same way for the status).
        | EngineError::Failed { status: Some(503), .. } => false,
        // A `Failed` with no status never reached an engine that could answer:
        // only the Basalt engine's own ERR line (`kind: "engine_error"`, the
        // ValueError of `serve/engine/errors.py` 57) is one; the generic child's
        // transport/stream/control kinds name a broken connection, Python's
        // `EngineDied` - a `RuntimeError`, held.
        EngineError::Failed { status: None, kind, .. } => kind == ENGINE_ERROR_KIND,
        // The engine's ERR line of *this* request, whichever of the two
        // `ValueError`s it is: re-raised before the headers. Python's
        // `ContextOverflow` is a `ValueError` too (prompt.py 17).
        EngineError::Failed { .. } | EngineError::ContextOverflow { .. } => true,
    }
}

/// The `RouterError` of a command that never reached the actor's door as the
/// refusal it is. None of the three is a Python exception of
/// `serve/engine/errors.py` - they are the server's own machinery - so they are
/// the [`RefusalCause::Other`] refusal, whose own note names "the join that
/// never reached the actor's door", and not the [`RefusalCause::GpuBusy`] the
/// model's `_nowhere` raises: that is a `Reply::Failed` the router answered
/// ([`refusal_cause`]), not a send that never landed.
///
/// - [`RouterError::Busy`]: the bounded work channel is full - the back-pressure
///   `docs/design.md` §3.3 puts at the HTTP layer, no exception behind it.
/// - [`RouterError::Closed`]: the actor is gone (stopped, panicked, or never had
///   the channel) - the server is ending, as [`bounded_reply`] answers its own
///   `Closed` (with [`AWAIT_CLOSED`], and `Other` too).
/// - [`RouterError::StopTimedOut`]: `stop()` waited its bound and the wedged
///   actor did not end.
fn router_error_cause(error: RouterError) -> RefusalCause {
    match error {
        RouterError::Busy | RouterError::Closed | RouterError::StopTimedOut => RefusalCause::Other,
    }
}

impl Error {
    /// One of the three, with the cause the format answers by.
    fn new(status: StatusCode, kind: &str, message: impl Into<String>, cause: Cause) -> Self {
        Self {
            status,
            kind: kind.to_string(),
            message: message.into(),
            cause,
            overflow: None,
        }
    }

    /// This error with the shared table's death hint taken off its message:
    /// `_died`'s bare side (`serve/handler.py` 449-451), read as the figure the
    /// table itself puts on a death whose engine said nothing. Removal only -
    /// a message without the hint is handed back as it stands.
    fn without_died_hint(mut self) -> Self {
        // The hint read from the table that owns the figure, exactly as
        // [`died`] does: the words of a death whose engine said nothing are
        // the hint alone.
        if let Some(data) = engine_error_data(&EngineError::Died { note: String::new() }) {
            let bare = self
                .message
                .strip_suffix(data.message.as_str())
                .map_or_else(|| self.message.clone(), str::to_string);
            self.message = bare;
        }
        self
    }

    /// `flowtilla-api`'s data for an error, as this file's: the status becomes
    /// this crate's `StatusCode`, the body is the format's to write, and the
    /// caller names the cause - the data carries no more than the three.
    fn from_data(data: ErrorData, cause: Cause) -> Self {
        Self {
            status: status_of(data.status),
            kind: data.kind,
            message: data.message,
            cause,
            overflow: None,
        }
    }

    /// The body this error is answered with: the format's
    /// [`Format::error_body_cause`], with this error's cause. A
    /// `ContextOverflow` on the Messages route is worded with Python's
    /// `anthropic_text()` over its counts (handler.py 835-836) before the
    /// format sees it; every other route keeps `message`.
    fn render(&self, format: &dyn Format) -> String {
        let message = match (&self.overflow, format.route()) {
            (Some(counts), "messages") => anthropic_text(**counts, &self.message),
            _ => self.message.clone(),
        };
        format.error_body_cause(self.status, &self.kind, &message, &self.cause)
    }
}

/// An [`EngineError`] as this file's [`Error`]: `flowtilla-api`'s one table of
/// engine errors with the rendering taken off, so a lane D format answers an
/// engine failure in its own words.
///
/// [`EngineError::Unsupported`] is the one variant with no error object - the
/// control routes answer it `501 {"status": "unsupported"}`, and
/// [`engine_error_data`] says so with its `None` - and no generation can produce
/// it: `Backend::generate` never raises it, and the backends raise it for sleep,
/// wake, slots, metrics and park only. A generation that somehow did has no
/// `OpenAI` `type` to answer with, so it gets the server's own and the engine's
/// own words.
fn engine_error(error: &EngineError) -> Error {
    match engine_error_data(error) {
        Some(data) => {
            let mut built = Error::from_data(data, Cause::Engine(engine_cause(error)));
            built.overflow = OverflowCounts::of(error).map(Box::new);
            built
        }
        // `Unsupported` has no error object and no generation produces it:
        // the control routes answer it `501 {"status": "unsupported"}` and
        // no streamed answer ever sees it, so the cause it would carry is
        // the failure family, named for completeness.
        None => Error::new(
            StatusCode::NOT_IMPLEMENTED,
            "server_error",
            error.to_string(),
            Cause::Engine(EngineCause::Failed),
        ),
    }
}

/// The router's answer to a request's command, within the bound, as data: the
/// three 503s `routes::body`'s `await_reply` answers with.
///
/// `routes::body` renders those three into a complete answer, which is right for
/// a control route and for a collected one - both have a status code to answer a
/// rendered body with. A **streamed** answer's refusal can reach the client
/// after its headers went out, where there is no status code left and the body
/// rides the writer instead, so this file waits for its own and keeps the error
/// as data. The figures and the words are `routes::body`'s.
async fn bounded_reply(shared: &Shared, waiter: ReplyWaiter) -> Result<Reply, Error> {
    match tokio::time::timeout(shared.cfg.control_wait, waiter).await {
        Err(_) => Err(Error::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            AWAIT_BOUND,
            Cause::Refused(RefusalCause::Other),
        )),
        Ok(Err(RouterError::Closed)) => Err(Error::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            AWAIT_CLOSED,
            Cause::Refused(RefusalCause::Other),
        )),
        Ok(Err(err)) => Err(Error::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            err.to_string(),
            Cause::Refused(RefusalCause::Other),
        )),
        Ok(Ok(reply)) => Ok(reply),
    }
}

/// Why a request never reached its engine, in the two shapes a route answers
/// it with: the status and the `Retry-After` of the answer a request that is
/// refused before its SSE headers go out gets, and the error alone once a
/// streamed answer's headers are out - by then its refusal rides the stream
/// instead of a status code.
///
/// The answer of the first shape is [`refusal_answer`]'s: that is the one place
/// a `Retry-After` goes onto a response, and `retry_after` carries
/// [`retry_after_secs`]'s figure (rule R4.10). The error is rendered by the
/// format at the point of answering, so the same refusal is a collected body or
/// a stream's frames according to the way the answer goes out.
#[derive(Clone)]
struct Refusal {
    /// The error as data: [`Error::render`] for a collected answer,
    /// [`AnswerWriter::failed`] for a streamed one.
    error: Error,
    retry_after: Option<u64>,
}

/// What a format does with an engine error raised at the generation's start,
/// before any event ([`Format::start_error`], Python's `primed` count
/// `serve/prompt.py` 136-162). The driver's `primed` wait does not ask the hook
/// at all: it re-raises a [`raised_as_value_error`] itself and holds the rest,
/// exactly as Python's `primed` does.
pub(super) enum StartError {
    /// The refusal the route answers now: the error as data, which
    /// [`start_generation_inner`] wraps in a `Refusal` with no retry ask (an
    /// engine error is never the RAM refusal).
    Refuse(Error),
    /// The error held to ride the stream: the engine call raised it before any
    /// event, and the route answers it by opening the answer and writing the
    /// failure through the writer, as Python's `primed` holds a dead engine to
    /// raise inside the replay (`serve/handler.py` 1226-1230). The grant's turn
    /// is owed its end as usual - the stream ends at once.
    Hold,
}

/// A refusal `routes::turn` answers itself: the error, as data for the format's
/// [`Format::error_body`] to render. Every refusal whose body this file builds
/// goes through here, so a lane D format answers its own refusals in its own
/// words and the `OpenAI` ones keep `err_body`'s bytes.
fn refusal(status: StatusCode, kind: &str, message: impl Into<String>, cause: RefusalCause) -> Refusal {
    Refusal {
        error: Error::new(status, kind, message, Cause::Refused(cause)),
        retry_after: None,
    }
}

/// The two sentences a reply that did not end whole is answered with: the
/// engine side went away without reporting its end, and the engine cancelled
/// the request before the reply ended. A collect answers them as a 503 and a
/// stream rides them through [`AnswerWriter::failed`]; both are the format's
/// body.
const LOST_REPLY: &str = "the engine ended the reply without reporting its end";
const CANCELLED_REPLY: &str = "the engine cancelled the request before the reply ended";

/// What an answer names itself with: the id the format draws from the turn it
/// was granted, the served model's alias and the second the answer was made.
///
/// `turn` is `None` for a refusal that reaches a stream whose headers already
/// went out: there is no answer to name, and the frames such a refusal rides
/// carry its body alone. The model and the second are the grant's own either
/// way, so a writer is never made without them.
fn answer_meta(format: &dyn Format, shared: &Shared, turn: Option<TurnId>, model: ModelId) -> Meta {
    Meta {
        id: turn.map_or_else(String::new, |turn| format.id(turn)),
        model: shared
            .cfg
            .models
            .iter()
            .find(|(known, _)| *known == model)
            .map_or(String::new(), |(_, name)| name.clone()),
        created: UNIX_EPOCH.elapsed().map_or(0, |since| since.as_secs()),
    }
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
    /// The client's own request id (`x-client-request-id`), an `answer_now`'s
    /// other name for the request (Python `LiveRequest.client_id`).
    pub(super) client_id: Option<String>,
    /// The conversation the request belongs to, the raw session string (Python
    /// `LiveRequest.session`): what `answer_now` looks a running request up
    /// by when the call names no request id. Kept beside the digest above.
    pub(super) session_text: Option<String>,
    /// The thinking value to record on the live entry once the turn is
    /// granted (`gen_request.reasoning.thinking` for the chat, messages and
    /// responses routes). The entry keeps `None` while queued.
    pub(super) thinking: Option<bool>,
    /// Whether to record `thinking` at the grant: the chat, messages and
    /// responses routes; completions stays `None` and is never refused as
    /// thinking-off (Python `service_raw.py`).
    pub(super) track_thinking: bool,
    /// The parsed request body as a JSON object, for the request monitor's
    /// `MonitorBegin` (`serve/handler.py` `make_handler`'s `monitor.begin`
    /// with the parsed body). Set by the chat, messages and responses routes;
    /// `None` on `/v1/completions`, which Python never records.
    pub(super) monitor_req: Option<Arc<Value>>,
    /// The monitor record begun by the route right after the model
    /// resolved, before body validation (`serve/handler.py`'s `do_POST`
    /// begin before the route handler validates). `Some` only where a
    /// route began it; `generate` / `sse_response` fall back to
    /// `monitor_begin` when it is `None`.
    pub(super) monitor: Option<MonitorFinish>,
}

/// The Ask of a route that tracks thinking and records in the monitor: chat and messages.
pub(super) struct TrackedAsk {
    pub(super) model: ModelId,
    pub(super) prefix: String,
    pub(super) gen_request: GenRequest,
    pub(super) session: Option<[u8; 16]>,
    pub(super) session_text: Option<String>,
    pub(super) monitor_req: Arc<Value>,
    pub(super) monitor: Option<MonitorFinish>,
}

impl TrackedAsk {
    /// The Ask of a route that tracks thinking and records in the monitor: chat and messages.
    pub(super) fn into_ask(self, headers: &[(String, String)]) -> Ask {
        let TrackedAsk {
            model,
            prefix,
            gen_request,
            session,
            session_text,
            monitor_req,
            monitor,
        } = self;
        Ask {
            model,
            prefix,
            thinking: Some(gen_request.reasoning.thinking),
            track_thinking: true,
            gen_request,
            session,
            client_id: super::live::client_request_id(headers),
            session_text,
            monitor_req: Some(monitor_req),
            monitor,
        }
    }
}

/// The connection's half of the per-request image access (`MV1b` slice 1): the
/// peer address axum's `ConnectInfo` carries and the request's headers, read
/// off the parts before the body moves. Python's counterpart is the handler's
/// own `self.client_address` and `self.headers`, which `_image_access` reads
/// (`serve/handler.py` 320-323).
///
/// `peer` is `None` where the server was not asked for a connection - the test
/// harness's in-process requests carry none - and the media policy then reads
/// the request as no-peer, remote, exactly as Python's `remote_reason` reads a
/// missing client address (`serve/security.py` 207-208).
#[derive(Clone)]
pub(super) struct Connection {
    peer: Option<SocketAddr>,
    headers: HeaderMap,
}

impl Connection {
    /// The connection of one request's parts: the peer when `ConnectInfo`
    /// stands (the served listener asks for it, `main.rs`), the headers as
    /// they came.
    #[must_use]
    pub(super) fn of(parts: &axum::http::request::Parts) -> Self {
        Self {
            peer: parts
                .extensions
                .get::<ConnectInfo<crate::conn::ConnInfo>>()
                .map(|info| info.0.peer)
                .or_else(|| parts.extensions.get::<ConnectInfo<SocketAddr>>().map(|info| info.0)),
            headers: parts.headers.clone(),
        }
    }
}

/// Stamp the per-request media facts on a generation request (`MV1b` slice 1):
/// the per-connection image access - the operator's policy with the connection's
/// own classification folded in ([`crate::media::request_access`], the port of
/// `handler.py` 320-323 `_image_access`) - and the model's `--video-max-tokens`
/// budget (`ServerConfig::video_max_tokens`, the option's value; the resolution
/// after it is the media path's). Every generating route calls it where it
/// stamps the request's pin, before the turn runs; the API translations leave
/// the defaults and the router carries the request unchanged.
pub(super) fn stamp_media(cfg: &ServerConfig, gen_request: &mut GenRequest, model: ModelId, connection: &Connection) {
    gen_request.image_access =
        crate::media::request_access(&cfg.image_sources, connection.peer, Some(&connection.headers));
    gen_request.video_max_tokens = cfg.video_max_tokens.get(&model).copied();
}

/// The command a request's grant is drawn from: a request holds its model once
/// granted (T1), and every chat request asks for a generation of its own so a
/// pool grant weighs the session (`serve/handler.py` 351:
/// `generation=live is not None`, and `_open_live` always runs before it).
fn join_command(
    shared: &Shared,
    turn: TurnId,
    model: ModelId,
    prefix: String,
    session: Option<[u8; 16]>,
) -> Result<ReplyWaiter, RouterError> {
    shared.handle.join(turn, model, true, true, session, prefix)
}

/// Open the live entry (`POST /v1/answer_now`) BEFORE the join, under the
/// answer's id - the `TurnId` is drawn first, so `format.id(turn)` is the id
/// the client will see. A fresh `AnswerNow` goes both into the entry and
/// into the request's `gen_request.answer_now`, so an `answer_now` that
/// lands while the request is queued sets the very flag the sink polls.
/// The entry opens with `thinking` unset: the grant records it
/// (`Ask::thinking`), as Python's `Service.run` does. The returned handle
/// closes the entry on drop; the caller moves it into the `TurnGuard` once
/// granted. The id is drawn once here and handed back for the
/// `X-Request-Id` header.
fn open_live(
    shared: &Shared,
    turn: TurnId,
    format: &dyn Format,
    session_text: Option<String>,
    client_id: Option<String>,
    track: bool,
    monitor_id: Option<String>,
) -> (LiveHandle, AnswerNow, String) {
    let flag = AnswerNow::new();
    let request_id = format.id(turn);
    let id = shared
        .cfg
        .live_requests
        .open(request_id.clone(), session_text, client_id, None, flag.clone());
    if let Some(monitor_id) = monitor_id {
        shared.cfg.live_requests.set_monitor_id(id, monitor_id);
    }
    (
        LiveHandle::new(Arc::clone(&shared.cfg.live_requests), id, track),
        flag,
        request_id,
    )
}

/// Stamp `X-Request-Id: <live id>` on a generation-route response (Python's
/// `end_headers`, once the live entry is open).
fn with_request_id(mut response: Response, request_id: &str) -> Response {
    if let Ok(value) = HeaderValue::from_str(request_id) {
        response.headers_mut().insert("x-request-id", value);
    }
    response
}

/// The request monitor's `Stamp` for one feed message: `unix` from the wall
/// clock, `counter` from one process-wide monotonic epoch (the Python reads
/// `time.perf_counter()` live; the ring only ever subtracts counters, so one
/// shared epoch is what its `first_token_s` / `wallclock_s` need).
fn monitor_stamp() -> crate::telemetry::monitor::Stamp {
    static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let epoch = *EPOCH.get_or_init(Instant::now);
    crate::telemetry::monitor::Stamp {
        unix: UNIX_EPOCH.elapsed().map_or(0.0, |since| since.as_secs_f64()),
        counter: epoch.elapsed().as_secs_f64(),
    }
}

/// The monitor API a route path speaks, `None` for a route Python never
/// records (`/v1/completions`).
fn monitor_api(path: &str) -> Option<crate::telemetry::monitor::Api> {
    match path {
        "/v1/chat/completions" => Some(crate::telemetry::monitor::Api::Openai),
        "/v1/messages" => Some(crate::telemetry::monitor::Api::Anthropic),
        "/v1/responses" => Some(crate::telemetry::monitor::Api::Responses),
        _ => None,
    }
}

/// The feed half of a begun monitor record: the sender and the record's
/// identity, with `eat` and `reply` and deliberately **no `Drop`**, so the
/// writer decorator can clone it without a second finish. Exactly one
/// [`MonitorFinish`] owns a record's finish.
#[derive(Clone)]
struct MonitorFeed {
    telemetry: TelemetryHandle,
    model: Arc<str>,
    id: String,
    api: crate::telemetry::monitor::Api,
}

impl MonitorFeed {
    /// Send one `MonitorEat` with the items of one writer call.
    fn eat(&self, items: Vec<crate::telemetry::EatItem>) {
        self.telemetry.send_monitor(TelemetryMsg::MonitorEat {
            model: Arc::clone(&self.model),
            id: self.id.clone(),
            api: self.api,
            items,
            stamp: monitor_stamp(),
        });
    }

    /// Send `MonitorReply` for one JSON reply body.
    fn reply(&self, code: i64, obj: Value) {
        self.telemetry.send(TelemetryMsg::MonitorReply {
            model: Arc::clone(&self.model),
            id: self.id.clone(),
            code,
            obj,
        });
    }
}

/// One begun monitor record, owned by the guard that ends it. `Drop` sends
/// `MonitorFinish` exactly once (the ring's `finish` is safe twice, but the
/// feed sends it once); moving it into the `TurnGuard` transfers that duty,
/// and `start_generation` hands it back on a refusal so the reply can go
/// out before the finish. `timings` is the turn's last `End` timings
/// (`serve/monitor.py` `Monitor.finish`'s `svc.last_timings` fallback),
/// filled by the guard where a generation ran and `None` where none did.
pub(super) struct MonitorFinish {
    feed: MonitorFeed,
    timings: Option<Value>,
}

impl MonitorFinish {
    /// The `/api/monitor` row id used for answer-now lookup.
    fn id(&self) -> String {
        self.feed.id.clone()
    }

    /// Send `MonitorReply` for one JSON reply body.
    fn reply(&self, code: i64, obj: Value) {
        self.feed.reply(code, obj);
    }

    /// Record the turn's last `End` timings as the finish fallback, once.
    fn note_timings(&mut self, timings: Option<Timings>) {
        if self.timings.is_none() {
            if let Some(timings) = timings {
                self.timings = Some(serde_json::json!({
                    "prompt_ms": timings.prompt_ms,
                    "generate_ms": timings.generate_ms,
                }));
            }
        }
    }
}

impl Drop for MonitorFinish {
    fn drop(&mut self) {
        self.feed.telemetry.send(TelemetryMsg::MonitorFinish {
            model: Arc::clone(&self.feed.model),
            id: self.feed.id.clone(),
            stamp: monitor_stamp(),
            timings: self.timings.clone(),
        });
    }
}

/// Send `MonitorReply` for a refusal answered before the headers, with the
/// status and rendered body the handler answers (`Format::refusal_head` and
/// `Error::render`, as `sse_response` sends them). The caller drops the
/// finisher after this, so the reply precedes the finish.
fn monitor_reply_refusal(monitor: Option<&MonitorFinish>, format: &dyn Format, refusal: &Refusal) {
    let Some(monitor) = monitor else {
        return;
    };
    let (status, _) = format.refusal_head(&refusal.error);
    if let Ok(obj) = serde_json::from_str::<Value>(&refusal.error.render(format)) {
        monitor.reply(i64::from(status.as_u16()), obj);
    }
}

/// Send `MonitorReply` for an error `Response` answered after a `begin`,
/// rebuilding the response unchanged: the body is read bounded (error
/// bodies are small JSON; a body past the bound answers a 500 instead, the
/// only way the read can fail), parsed as JSON, and the reply is sent only
/// when it parses. No record (`None`) passes the response through.
async fn monitor_reply_response(monitor: Option<&MonitorFinish>, response: Response) -> Response {
    let Some(monitor) = monitor else {
        return response;
    };
    let (parts, body) = response.into_parts();
    match axum::body::to_bytes(body, 16 << 20).await {
        Ok(bytes) => {
            if let Ok(obj) = serde_json::from_slice::<Value>(&bytes) {
                monitor.reply(i64::from(parts.status.as_u16()), obj);
            }
            Response::from_parts(parts, Body::from(bytes))
        }
        Err(_) => json_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &err_body("server_error", "the error answer could not be read"),
        ),
    }
}

/// Answer a validation error answered after an early `begin`, sending
/// `MonitorReply` from the response before the finisher drops (the
/// finish). Routes call this for every error answered after the model
/// resolved; a `None` finisher passes the response through.
pub(super) async fn monitor_error_response(monitor: Option<MonitorFinish>, response: Response) -> Response {
    let Some(monitor) = monitor else {
        return response;
    };
    let response = monitor_reply_response(Some(&monitor), response).await;
    drop(monitor);
    response
}

/// Monitor-only id counter: `monitor_begin` ids must not draw turn ids.
static MONITOR_IDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Begin a monitor record (`serve/handler.py` `make_handler`'s
/// `monitor.begin`): before the join / queue wait, once the served model is
/// known, when telemetry runs, the route is one Python records and the
/// served name is non-empty. The id is 12 hex digits from a monitor-only
/// counter (Python draws `uuid4().hex[:12]`); it deliberately does not
/// draw a turn id, so beginning early never shifts the request's own
/// turn numbering. `None` when the request is not recorded. With the
/// switch off (`ServerConfig::monitor` false) the routes still send and
/// the disabled rings ignore every feed message, so the rings stay empty.
/// Routes call this right after the model resolves and before body
/// validation, and carry the finisher in the `Ask` to `generate` /
/// `sse_response`; those fall back to beginning here when it is `None`.
pub(super) fn monitor_begin(
    shared: &Shared,
    model: ModelId,
    path: &'static str,
    monitor_req: Option<&Arc<Value>>,
) -> Option<MonitorFinish> {
    if !shared.cfg.monitor {
        // --no-monitor / server key `monitor: false`: no record begins, so no
        // frame is parsed and no monitor message is sent.
        return None;
    }
    let (Some(telemetry), Some(req), Some(api)) = (shared.cfg.live.telemetry.clone(), monitor_req, monitor_api(path))
    else {
        return None;
    };
    let served = shared
        .cfg
        .models
        .iter()
        .find(|(known, _)| *known == model)
        .map(|(_, name)| name.clone());
    let served = served.filter(|name| !name.is_empty())?;
    let id = format!("{:012x}", MONITOR_IDS.fetch_add(1, Ordering::Relaxed));
    telemetry.send_monitor(TelemetryMsg::MonitorBegin {
        model: Arc::from(served.as_str()),
        id: id.clone(),
        path,
        req: Arc::clone(req),
        stamp: monitor_stamp(),
    });
    Some(MonitorFinish {
        feed: MonitorFeed {
            telemetry,
            model: Arc::from(served.as_str()),
            id,
            api,
        },
        timings: None,
    })
}

/// The bounded grant wait for a collected answer: `Ok` is the granted
/// `(turn, replica)`, `Err` is the refusal response (monitor reply sent
/// before the finisher drops, as in `generate`). The turn of a request
/// that never reaches its grant is left on every exit without one - a
/// client that left, a wait that ran out (review C1, `serve/handler.py`
/// 352-357, 878-884).
async fn await_grant(
    shared: &Shared,
    waiter: ReplyWaiter,
    format: &dyn Format,
    monitor: Option<&MonitorFinish>,
    request_id: &str,
) -> Result<(TurnId, ReplicaId), Response> {
    let mut pending = PreGrantGuard::new(&shared.handle, &waiter);
    let reply = match bounded_reply(shared, waiter).await {
        Ok(reply) => reply,
        // The bounded wait's 503, rendered by the format: a collected answer is
        // a body and a status code, and the body is the format's to write.
        Err(error) => {
            return Err(monitor_reply_response(
                monitor,
                with_request_id(json_response(error.status, &error.render(format)), request_id),
            )
            .await)
        }
    };
    match &reply {
        Reply::Granted { turn, replica } => {
            // The grant is taken: from here the turn's end is the request's
            // own ([`TurnGuard`]), and the guard owes it no leave.
            pending.granted();
            Ok((*turn, *replica))
        }
        Reply::Failed { error, .. } | Reply::Error { error } => {
            // The router's refusal as data: `flowtilla-api`'s one table of
            // `Outcome`s, rendered by the format, with the `Retry-After` the
            // refusal carries kept (rule R4.10) through `refusal_answer`, the one
            // place the header goes onto a response. `routes::body`'s
            // `outcome_response` writes `OpenAI`'s for every route.
            let refused = Error::from_data(outcome_error_data(error), Cause::Refused(refusal_cause(error)));
            let (status, retry) = format.refusal_head(&refused);
            Err(monitor_reply_response(
                monitor,
                with_request_id(
                    refusal_answer(
                        status,
                        &refused.render(format),
                        retry_after_secs(error).filter(|_| retry),
                    ),
                    request_id,
                ),
            )
            .await)
        }
        Reply::Telemetry(_)
        | Reply::Turn { .. }
        | Reply::Preloaded { .. }
        | Reply::Unloaded { .. }
        | Reply::Reserved { .. }
        | Reply::Released { .. }
        | Reply::Slept { .. }
        | Reply::Vram { .. }
        | Reply::Cards(_)
        | Reply::Slots(_)
        | Reply::Metrics(_)
        | Reply::History(_)
        | Reply::Stopped => {
            let error = Error::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                confused_sentence(format.route(), &reply),
                Cause::Refused(RefusalCause::Other),
            );
            Err(monitor_reply_response(
                monitor,
                with_request_id(json_response(error.status, &error.render(format)), request_id),
            )
            .await)
        }
    }
}

/// The join, the grant and the generation call under the lease
/// (`docs/design.md` §3.2). `Err` is the answer to send instead of a
/// generation.
pub(super) async fn generate(shared: &Shared, ask: Ask, format: &dyn Format) -> Result<(Answer, TurnGuard), Response> {
    // The instant the route sees the request arrive: Python's `arrived` is the
    // service's reading of it (`basalt @ 0db0a4faa serve/service.py` 1798).
    let arrived = Instant::now();
    let Ask {
        model,
        prefix,
        mut gen_request,
        session,
        client_id,
        session_text,
        thinking,
        track_thinking,
        monitor_req,
        monitor,
    } = ask;
    // The live entry opens before the join (Python `_open_live`): the
    // TurnId is drawn first so the entry carries the answer's own id, and
    // the flag goes into the request before it can reach an engine.
    let turn = shared.handle.ids().next_turn();
    // A route that began the record after resolving the model (before
    // validation) hands it in; otherwise begin now, before the grant
    // wait, so a queued request shows state "queued". Its Drop finishes it.
    let monitor = monitor.or_else(|| monitor_begin(shared, model, format.path(), monitor_req.as_ref()));
    let (live, flag, request_id) = open_live(
        shared,
        turn,
        format,
        session_text,
        client_id,
        track_thinking,
        monitor.as_ref().map(MonitorFinish::id),
    );
    gen_request.answer_now = Some(flag);
    let waiter = match join_command(shared, turn, model, prefix, session) {
        Ok(waiter) => waiter,
        // A command that never reached the actor (a full channel, a gone actor):
        // the 503 `server_error`, built here as data so the format writes the
        // body. `routes::body`'s `router_error_response` writes `OpenAI`'s for
        // every route, which is right for the control routes and wrong for a
        // lane D one.
        Err(err) => {
            // The server's own machinery, not a Python exception: the `Other`
            // refusal ([`router_error_cause`]), as `bounded_reply`'s own
            // failures are - not the `GpuBusy` the model's `_nowhere` raises,
            // which is a `Reply::Failed` the router answered.
            let error = Error::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "server_error",
                err.to_string(),
                Cause::Refused(router_error_cause(err)),
            );
            return Err(monitor_reply_response(
                monitor.as_ref(),
                with_request_id(json_response(error.status, &error.render(format)), &request_id),
            )
            .await);
        }
    };
    let (turn, replica) = await_grant(shared, waiter, format, monitor.as_ref(), &request_id).await?;
    // The grant landed: the entry moves to `prompt` before the engine is
    // asked, and the handle moves into the guard with the generation. The
    // thinking figure is recorded only now, never while queued.
    if track_thinking {
        live.set_thinking(thinking);
    }
    live.prompt();
    match start_generation(
        shared,
        turn,
        replica,
        model,
        gen_request,
        format,
        arrived,
        live,
        monitor,
    )
    .await
    {
        Ok(ok) => Ok(ok),
        Err(boxed) => {
            let (refusal, finish) = *boxed;
            // The reply goes out before the finish: the finish guard is
            // dropped only after the reply is sent.
            let response = monitor_reply_response(
                finish.as_ref(),
                with_request_id(
                    json_response(refusal.error.status, &refusal.error.render(format)),
                    &request_id,
                ),
            )
            .await;
            Err(response)
        }
    }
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
#[allow(clippy::too_many_arguments)] // tools/lint-allows.toml: the turn's nine distinct inputs, the monitor finish among them
async fn start_generation(
    shared: &Shared,
    turn: TurnId,
    replica: ReplicaId,
    model: ModelId,
    gen_request: GenRequest,
    format: &dyn Format,
    arrived: Instant,
    live_handle: LiveHandle,
    monitor: Option<MonitorFinish>,
) -> Result<(Answer, TurnGuard), Box<(Refusal, Option<MonitorFinish>)>> {
    // TG1b-2's live entry: Python's `max_tokens=max_new` (basalt @ 0db0a4faa
    // `serve/service.py` 1855) is never null while a request runs, because
    // `prepare` resolves an unset cap BEFORE the run - `max_new = ctx -
    // CTX_SLACK` (`serve/service.py` 1499-1502; the raw paths do
    // `max(0, ctx - CTX_SLACK)`, `serve/handler.py` 1418-1420 and 1512-1514).
    // The Basalt render resolves `max_new == 0` the same way (`crates/
    // flowtilla-engine/src/basalt/render.rs` 219-223), so the route answers what
    // the engine's own context leaves, `n_ctx - CTX_SLACK` fitted in i64 as the
    // shaper does; a room of 0 or below, or one that does not fit, is `None`
    // rather than `Some(0)`, which would read as no room.
    //
    // The `Counted` arm of [`Events::next`] then settles the live figure exactly
    // as Python's `PromptText.settle` does (`serve/prompt.py` 100-111, called at
    // `serve/engine/process.py` 1432, shown by `serve/service.py` 1946-1965):
    // the clip case - `clip = unset or fit_max_tokens` (`serve/service.py`
    // 1502; `serve/handler.py` 1422, 1515) - fits the cap to the room the
    // counted prompt leaves, and a cap the client set stands where the clip does
    // not run, because Python refuses an over-long cap (its `overflow_error`)
    // rather than lowering it. `fit_max_tokens` is a per-model server flag
    // (`--fit-max-tokens`, `serve/server.py` 501 -> `serve/service.py` 210)
    // Flowtilla cannot configure it yet (a filed followup), so a model nobody
    // configured answers `false`, Python's default.
    //
    // ENGINE-FACTS P2c: every figure this turn owns comes off the replica's LIVE
    // engine facts - the engine Python's `prepare` reads its own context from
    // (`ctx = self.engine.max_context`, `basalt @ 0db0a4faa serve/service.py`
    // 1492) - and the read is taken ONCE, so the context, the cap and the slot
    // count are one engine's. `of_model` no longer feeds them: the static part
    // answers the booked models' start-up figures through
    // `EngineFacts::with_static` (ENGINE-FACTS P3), while this turn reads none
    // of it - the replica's live watch is its only source - and `/props`'s own
    // reads (the `vision` one below) stay its.
    let live = shared.cfg.engine_facts.live(replica);
    // TG1b-2: the context window the clip case's room is fitted against -
    // `engine.max_context`, and where that is 0 (a restart between its spawn and
    // its READY) the last READY's `known_ctx` (`basalt @ 0db0a4faa
    // serve/service.py` 1492-1498). Python refuses with `EngineStarting` where
    // BOTH are 0, and that refusal is the engine adapter's business and not this
    // route's: a turn with no usable context keeps the figures it has without
    // one, no cap and no `n_ctx`.
    let n_ctx = match live {
        Some(live) if live.max_context > 0 => Some(live.max_context),
        Some(live) if live.known_ctx > 0 => Some(live.known_ctx),
        _ => None,
    };
    // The model's `fit_max_tokens` - the clip case's other half (`clip = unset
    // or fit_max_tokens`, `basalt @ 0db0a4faa serve/service.py` 1502).
    let fit_max_tokens = shared.cfg.engine_facts.fit_max_tokens(model);
    // The unset cap is `ctx - CTX_SLACK` (`serve/service.py` 1499-1501) where a
    // context exists and leaves room above it; a cap the client set stands as
    // given (1502).
    let max_tokens = if gen_request.max_new > 0 {
        Some(gen_request.max_new)
    } else {
        let room = n_ctx.map(|ctx| i64::try_from(ctx).unwrap_or(i64::MAX) - CTX_SLACK);
        room.and_then(|room| u32::try_from(room).ok()).filter(|cap| *cap > 0)
    };
    // `total = max(1, engine.batch)` (`basalt @ 0db0a4faa serve/service.py`
    // 1080, 1086), off the same live read: 1 for a replica whose backend
    // publishes no facts.
    let total = live.map_or(1, |live| live.batch.max(1));
    // The served name, as the answer names itself ([`answer_meta`]): Python's
    // `request_ctx.model = self.svc.model` (`serve/handler.py` 817).
    let served: Arc<str> = Arc::from(
        shared
            .cfg
            .models
            .iter()
            .find(|(known, _)| *known == model)
            .map_or("", |(_, name)| name.as_str()),
    );
    // TG1b-2: the engine's slot rows name their owner by this tag; it never
    // reaches an engine line or a log.
    let mut gen_request = gen_request;
    gen_request.tag = Some(turn.0);
    let mut guard = TurnGuard::new(&shared.handle, turn, replica, arrived, format.path());
    // The live entry rides the guard from here: its `Drop` closes the
    // entry on every exit, including a refused generation below.
    guard.live = Some(live_handle);
    // TM10b-2: the hub's feed rides the guard - the sender (`None` with
    // telemetry OFF, TM12's switch) and the served name the hub's registry keys
    // the finished request by. Every generating route builds its guard here -
    // chat, completions, messages and responses all drive `generate` - so this
    // one threading covers them all. An empty served name keys no request: the
    // guard carries no alias and the feed is skipped, rather than the hub
    // keying a finished request by "".
    guard.telemetry = shared.cfg.live.telemetry.clone();
    guard.alias = (!served.is_empty()).then(|| Arc::clone(&served));
    // TG1b-2: the cap the `Counted` event settles the live figure from - the
    // request's own where it set one, `ctx - CTX_SLACK` where it left the cap
    // unset (`max_new == 0`, the clip case, `basalt @ 0db0a4faa serve/service.py`
    // 1499-1501) - whether the clip runs (`clip = unset or fit_max_tokens`,
    // 1502), and the context window that clip case's room is fitted against
    // (`engine.max_context`, then `known_ctx`, 1492-1498).
    guard.cap = max_tokens;
    guard.clip = gen_request.max_new == 0 || fit_max_tokens;
    guard.n_ctx = n_ctx;
    // A token-id prompt is counted by the client that sent it, so the engine
    // never reports a `Counted` for it ([`waits_for_count`]) - the route knows
    // the length itself. Python takes the same `ids` as given and stores their
    // length even when no `DONE` arrives (`basalt @ 0db0a4faa serve/service.py`
    // 2302); the other prompts are the engine's to count.
    guard.prompt_len = match &gen_request.input {
        Prompt::Tokens(ids) => u32::try_from(ids.len()).ok(),
        Prompt::Text(_) | Prompt::Messages(_) => None,
    };
    guard.monitor = monitor;
    match start_generation_inner(shared, turn, replica, model, gen_request, format).await {
        Ok((answer, stream)) => {
            guard.started(answer.generation, stream, served, max_tokens, total);
            Ok((answer, guard))
        }
        // The guard goes out of scope here: its `Drop` sends the
        // `unsubmitted` every refusal owes. Without it a refused generation
        // pins its replica: `/v1/unload` answers 409 `model_busy` forever.
        // The monitor finish is handed back, not dropped here, so the
        // caller's reply goes out before the finish.
        Err(refusal) => Err(Box::new((refusal, guard.monitor.take()))),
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
        return Err(refusal(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "the router granted a replica it has no engine for",
            RefusalCause::Other,
        ));
    };
    let generation = engine.generation;
    let lease = Lease {
        replica: replica.0,
        generation: generation.0,
    };
    // The request's image and video faults, answered where Python's
    // `_check_images` and `_check_videos` run: inside `prepare`, so after the
    // grant and before the engine call (see [`media`]). The refusal is the
    // format's own start error at 400, and it is handled exactly as the engine
    // call's own start-time error is handled below - the refusal answered now,
    // or held to ride the stream as the error the answer opens with - so the
    // route's answer is one shape either way.
    //
    // The vision flag is the server's own record of Python's `svc.vision is not
    // None`, which [`crate::facts::EngineFacts::vision`] carries per model: the
    // per-model vision fact the start-up wiring filled for every Basalt model
    // (`checked_books`), `Some(false)` for a model without image input - a
    // `--vision` off, or a sidecar dropped under lazy loading of a single model -
    // which is Python's `self.vision is None` (basalt @ 0db0a4faa
    // `serve/service.py` 1507-1508), and `Some(true)` for `dynamic` and a kept
    // sidecar. `None` is not wired - no fact for the model at all - so the check
    // skips it. The actor's object seam (`flowtilla_router::api::ReplicaBackend`)
    // hands the handler the engine's *operations* only, never
    // `Backend::capabilities`, so the request path reads the facts the start-up
    // wiring filled.
    //
    // The two further fact-gated video faults - `dialect.video_pad` ("this model
    // reads no video") and the encoder's video state (`_video_state_check`,
    // `serve/service.py` 1446-1464, 1466-1470) - read the facts the start-up
    // wiring filled (MV1b slice 1): the model's dialect `video_pad`
    // (`EngineFacts::reads_video`, the port of `self.dialect.video_pad`) and the
    // replica's engine `VIDEO ` line (`EngineFacts::video_state`, through
    // [`media::video_encoder_of`]). A model or replica with no record holds
    // `None` and its check skips, as the vision fact does for the generic
    // adapter.
    let vision = shared.cfg.engine_facts.vision(model);
    let reads_video = shared.cfg.engine_facts.reads_video(model);
    let video_encoder = media::video_encoder_of(shared.cfg.engine_facts.video_state(replica));
    if let Err(message) = media::check_media(&gen_request, vision, reads_video, video_encoder) {
        let error = EngineError::Failed {
            status: Some(400),
            kind: "invalid_request_error".to_string(),
            message,
        };
        return match format.start_error(&error) {
            StartError::Refuse(error) => Err(Refusal {
                error,
                retry_after: None,
            }),
            StartError::Hold => {
                let (stream, producer) = channel();
                producer.error(error);
                producer.end();
                Ok((
                    Answer {
                        generation,
                        meta: answer_meta(format, shared, Some(turn), model),
                    },
                    stream,
                ))
            }
        };
    }
    let stream =
        match tokio::time::timeout(shared.cfg.control_wait, engine.backend.generate_op(lease, gen_request)).await {
            Ok(Ok(stream)) => stream,
            // The engine refused the lease or is not up, before any event: the
            // format decides - the refusal answered now, or the error held to
            // ride the stream (Python's `primed`, `serve/prompt.py` 136-162).
            Ok(Err(err)) => match format.start_error(&err) {
                // The refusal answered now: the error as data, with no retry
                // ask (an engine error is never the RAM refusal).
                StartError::Refuse(error) => {
                    return Err(Refusal {
                        error,
                        retry_after: None,
                    });
                }
                // The error held to ride the stream: a fresh channel carrying it
                // as the engine's own end, so the driver opens the answer and
                // writes the failure through the writer like any mid-stream
                // death. The producer ends at once (the channel is bounded and
                // empty), so the grant's turn is owed its end as usual.
                StartError::Hold => {
                    let (stream, producer) = channel();
                    producer.error(err);
                    producer.end();
                    stream
                }
            },
            Err(_) => {
                return Err(refusal(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "server_error",
                    "the engine did not answer within its bound",
                    RefusalCause::Other,
                ));
            }
        };
    let answer = Answer {
        generation,
        meta: answer_meta(format, shared, Some(turn), model),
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
/// text as is; every other value takes Python's `repr`
/// ([`media::py_str_repr`](super::media::py_str_repr)), which is what `str()` of
/// a non-string is.
pub(crate) fn py_str(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::Array(_) | Value::Object(_) => {
            super::media::py_str_repr(value)
        }
    }
}

// The answers.

// The two ways a generation is answered.

/// The generation the guard holds after the engine took the request: the
/// lease's generation the end must name, and the stream to cancel and wait
/// for.
struct Submitted {
    generation: Generation,
    stream: GenStream,
}

/// Where one answer's events come from: the engine's stream under the lease, or
/// the engine side already gone - `None`, which is what the readers mean by
/// that. A [`TurnGuard`] hands one out for the answer it holds: the guard
/// stamps what the request's record reads - the first Delta and the `Done` -
/// as the events go by.
enum Events<'a> {
    /// The engine's stream, under its guard.
    Engine(&'a mut TurnGuard),
    /// The engine side is gone.
    Gone,
}

impl Events<'_> {
    /// The next event, or `None` for the engine side gone. The first Delta
    /// stamps the guard's `first_token` (Python's `st["first_token"]`,
    /// `basalt @ 0db0a4faa serve/service.py` 2313) and the `Done` stamps its
    /// `end` (the row's figures, 2325-2336), so the record - and the guard's
    /// `Drop` after it - reports them whatever ends the request.
    async fn next(&mut self) -> Option<GenEvent> {
        match self {
            Events::Engine(guard) => {
                let sub = guard.submitted.as_mut()?;
                let event = sub.stream.next().await;
                if let Some(GenEvent::Delta(delta)) = &event {
                    // TG1b-2: the figures a `/slots` read shows, in the order
                    // [`TurnFigures`] names - the first token's stamp and the
                    // engine's own prompt figures go in BEFORE `generated`
                    // rises, and that rise is the `Release`, so a reader that
                    // sees a token sees its stamp with it.
                    if guard.first_token.is_none() {
                        // Python's `st["first_token"]`, on the same first Delta
                        // the arm below stamps (`basalt @ 0db0a4faa
                        // serve/service.py` 2313). Never 0: 0 is what "no token
                        // yet" reads as.
                        let ns = UNIX_EPOCH
                            .elapsed()
                            .map_or(0, |since| u64::try_from(since.as_nanos()).unwrap_or(u64::MAX))
                            .max(1);
                        guard.figures.first_token_unix_ns.store(ns, Ordering::Relaxed);
                        // Python's `prompt_ms0` and `reused0`, `_note`
                        // (`basalt @ 0db0a4faa serve/service.py` 1637-1645):
                        // the engine's own prompt read time and the reused
                        // prefix, on the first Delta that carries a token.
                        if let Some(prompt_ms) = delta.prompt_ms {
                            // `(ms * 10).round()`, taken through its decimal
                            // text - the way past a float's cast and its lints
                            // (`telemetry/monitor.rs`'s `float_slot`) - and
                            // saturated below [`TurnFigures::UNKNOWN`]: a
                            // figure the engine told is a figure, never the
                            // "nobody told" one.
                            let tenths = (prompt_ms * 10.0).round().max(0.0);
                            let stored = tenths.to_string().parse::<u32>().unwrap_or(u32::MAX - 1);
                            guard.figures.prompt_ms_tenths.store(stored, Ordering::Relaxed);
                        }
                        if let Some(reused) = delta.reused {
                            guard.figures.reused.store(reused, Ordering::Relaxed);
                        }
                    }
                    guard.delivered = guard.delivered.saturating_add(1);
                    // The live entry's state moves with the tokens (Python's
                    // `Service.run` state, `serve/service.py` 1834-1847):
                    // reasoning text -> `thinking`, content text or a tool
                    // call -> `answering`, so an `answer_now` that lands
                    // mid-reply hears "already answering". Completions
                    // handles do not track (they stay `prompt`).
                    if let Some(live) = &guard.live {
                        if !delta.reasoning.is_empty() {
                            live.note_delta(true);
                        } else if !delta.content.is_empty() || !delta.tool_calls.is_empty() {
                            live.note_delta(false);
                        }
                    }
                    // Python's `_note` appends `(time.time(), n)` for EVERY token (`basalt @
                    // 0db0a4faa serve/service.py` 1647), the rate window `/slots` reads: the
                    // stamp, then `generated` with `Release` (after the first token's stamp
                    // above, as before).
                    let now_ns = UNIX_EPOCH
                        .elapsed()
                        .map_or(0, |since| u64::try_from(since.as_nanos()).unwrap_or(u64::MAX));
                    guard.figures.note_token(now_ns);
                }
                match &event {
                    Some(GenEvent::Delta(_)) if guard.first_token.is_none() => {
                        guard.first_token = Some(Instant::now());
                    }
                    Some(GenEvent::Done {
                        finish_reason,
                        usage,
                        timings,
                        stop_sequence,
                        ..
                    }) if guard.end.is_none() => {
                        guard.end = Some(End {
                            finish_reason: *finish_reason,
                            usage: *usage,
                            timings: reported(timings),
                            stop_sequence: stop_sequence.clone(),
                        });
                    }
                    Some(GenEvent::Counted { prompt_tokens }) if guard.counted.is_none() => {
                        guard.counted = Some(*prompt_tokens);
                        // TG1b-2: the engine counted the prompt, so the live
                        // figures take its count. The count carries the prompt's
                        // count and nothing else - the engine's cut of the answer
                        // is not part of it - and the cap the request runs with is
                        // settled from it here.
                        guard.figures.prompt_tokens.store(*prompt_tokens, Ordering::Relaxed);
                        // Python's `PromptText.settle` (basalt @ 0db0a4faa
                        // `serve/prompt.py` 100-111), which the batched glue calls
                        // at `serve/engine/process.py` 1432 (solo engines settle
                        // the same way) and `serve/service.py` 1946-1965 then
                        // shows: the cap settles once the engine counted the
                        // prompt exactly. `clip = unset or fit_max_tokens`
                        // (`serve/service.py` 1502; `serve/handler.py` 1422,
                        // 1515), so only the clip case - an unset cap, or one the
                        // model's `fit_max_tokens` flag clips (`serve/server.py`
                        // 501 -> `serve/service.py` 210) - is fitted to the room
                        // `room = ctx - CTX_SLACK - n`. A cap the client SET where
                        // the clip does not run keeps standing: a cap above the
                        // room is the engine's overflow refusal
                        // (`overflow_error`), not a lowering. A room below 1 is
                        // Python's `room_error`, which refuses that request: the
                        // settle never runs on it, and the cap stands.
                        //
                        // Later passes never re-settle: Python sets `pt_settled`
                        // once per request (`serve/service.py` 1900, 1946-1947),
                        // and its `st` rewrite at 1973-1975 reads only the first
                        // pass's `PromptText` - later passes run on a token list
                        // (2258, `serve/prompt.py` 60-61).
                        let mut cap = guard.cap;
                        if guard.clip {
                            if let Some(n_ctx) = guard.n_ctx {
                                let room =
                                    i64::try_from(n_ctx).unwrap_or(i64::MAX) - CTX_SLACK - i64::from(*prompt_tokens);
                                if room >= 1 {
                                    let room = u32::try_from(room).unwrap_or(u32::MAX);
                                    cap = Some(cap.map_or(room, |current| current.min(room)));
                                }
                            }
                        }
                        if let Some(settled) = cap {
                            guard.figures.max_tokens.store(settled, Ordering::Relaxed);
                        }
                    }
                    Some(
                        GenEvent::Delta(_) | GenEvent::Error(_) | GenEvent::Counted { .. } | GenEvent::Done { .. },
                    )
                    | None => {}
                }
                event
            }
            Events::Gone => None,
        }
    }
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
    /// The instant the route saw the request arrive: Python's `arrived` is
    /// the service's reading of it (`basalt @ 0db0a4faa serve/service.py`
    /// 1798). The record does not read it - the Prometheus ttft will (TM2).
    arrived: Instant,
    /// The route this turn's answer belongs to, as the format names it: the
    /// record's `path` (`serve/service.py` 2326).
    path: &'static str,
    /// When the prompt went to the engine, in unix seconds - Python's
    /// `st["started"]` (`serve/service.py` 1853, 2460): the record's `time`.
    started_unix_s: f64,
    /// When the prompt went to the engine, the route's monotonic reading: the
    /// record's `duration_s` and `ttft_s` are measured from here
    /// (`serve/service.py` 2314, 2327).
    started: Option<Instant>,
    /// The first Delta's instant, stamped by the events as they are read -
    /// Python's `st["first_token"]` (`serve/service.py` 2313).
    first_token: Option<Instant>,
    /// The engine's `Done` as it arrives, stamped by the events as they are
    /// read: the record's finish word and counts.
    end: Option<End>,
    /// The prompt count the engine reported before any token
    /// (`GenEvent::Counted`), where the engine told it: Python's `len(ids)`
    /// for a record the `Done` never reached (`serve/service.py` 2302).
    counted: Option<u32>,
    /// The prompt's token count when the route knows it before the engine
    /// reports one: a token-id prompt's own length (the client counted it).
    /// Python's `len(ids)` (`basalt @ 0db0a4faa serve/service.py` 2302).
    prompt_len: Option<u32>,
    /// Python's `n` (`basalt @ 0db0a4faa serve/service.py` 2285-2336): the
    /// Deltas the route read, counted as [`Events`] hands them out.
    delivered: u32,
    /// The cap on new tokens as the route resolved it before the engine saw the
    /// prompt: Python's `max_tokens=max_new` (`basalt @ 0db0a4faa
    /// serve/service.py` 1855), `None` where the context leaves no room. The
    /// `Counted` event settles the live figure from it (`serve/service.py`
    /// 1946-1965), so the guard keeps the figure the start carried.
    cap: Option<u32>,
    /// Whether the clip case runs: the request's cap was UNSET (`max_new == 0`)
    /// or the model's `fit_max_tokens` (`crate::facts::Facts::fit_max_tokens`,
    /// Python's per-model `--fit-max-tokens`, `basalt @ 0db0a4faa
    /// serve/server.py` 501 -> `serve/service.py` 210) asks it - `clip = unset
    /// or fit_max_tokens` (`basalt @ 0db0a4faa serve/service.py` 1502) that
    /// `prepare` resolves before the run (1499-1502). Once the engine counts the
    /// prompt the room left after it fits the cap, on the unset one and on the
    /// `fit_max_tokens` one alike: `true` clips a cap the client SET to the room
    /// too. `fit_max_tokens` is `false`, Python's default, until Flowtilla can
    /// configure it (a filed followup), so the route clips only an unset cap.
    clip: bool,
    /// The engine's context window when the facts know one (`> 0`), for that
    /// clip case's room - Python's `ctx - CTX_SLACK`
    /// (`basalt @ 0db0a4faa serve/service.py` 1499-1502); `None` where no facts
    /// say, which is the `rust_differs` of a cap the route cannot fit.
    n_ctx: Option<u64>,
    /// The request's live figures, shared with the router's live entry so a
    /// `/slots` read sees them (TG1b-2 run (ii)); updated as the events arrive.
    figures: Arc<TurnFigures>,
    /// The telemetry hub's sender (TM10b-2): `Some` while the server runs the
    /// hub - `shared.cfg.live.telemetry` - and `None` with telemetry OFF (TM12's
    /// `FLOWTILLA_TELEMETRY` switch) and in tests without a hub. A finished
    /// request's figures ride this to the hub's registry when the turn ends
    /// (`end_now` and the `Drop`), and nothing is sent while it stays `None`.
    telemetry: Option<TelemetryHandle>,
    /// The model's alias as the config names it (TM10b-2): the served name the
    /// route answers with - the name `/metrics` and llm-stats key by, never the
    /// model's file name. The hub's registry keys a finished request by it.
    alias: Option<Arc<str>>,
    /// The live-request entry (`POST /v1/answer_now`): set once the turn is
    /// granted, before the engine is asked. The events move its state as
    /// the deltas arrive, and its `Drop` (through this field's) closes the
    /// entry when the guard goes, so a finished request is heard as
    /// finished and not unknown.
    live: Option<LiveHandle>,
    /// The begun monitor record (`MonitorFinish`): `Drop` finishes it,
    /// exactly once, whatever exit the turn takes.
    monitor: Option<MonitorFinish>,
}

impl TurnGuard {
    /// A guard for a fresh grant, before the engine has seen anything.
    fn new(handle: &RouterHandle, turn: TurnId, replica: ReplicaId, arrived: Instant, path: &'static str) -> Self {
        Self {
            handle: handle.clone(),
            turn,
            replica,
            submitted: None,
            armed: true,
            ended: false,
            arrived,
            path,
            started_unix_s: 0.0,
            started: None,
            first_token: None,
            end: None,
            counted: None,
            prompt_len: None,
            delivered: 0,
            cap: None,
            clip: false,
            n_ctx: None,
            figures: Arc::default(),
            telemetry: None,
            alias: None,
            live: None,
            monitor: None,
        }
    }

    /// The engine took the request: the guard owes it the full end, and the
    /// record's start stands - Python sets `busy` and `started` when the
    /// prompt goes to the engine (`basalt @ 0db0a4faa serve/service.py`
    /// 1852-1853, 2459-2460).
    fn started(
        &mut self,
        generation: Generation,
        stream: GenStream,
        model: Arc<str>,
        max_tokens: Option<u32>,
        total: u32,
    ) {
        self.submitted = Some(Submitted { generation, stream });
        self.started_unix_s = UNIX_EPOCH.elapsed().map_or(0.0, |since| since.as_secs_f64());
        self.started = Some(Instant::now());
        // TG1b-2: the router's live slot table takes the same stamp,
        // unrounded, so a `/slots` row's `started` equals the record's `time`
        // exactly; the report channel never drops or waits.
        let _ = self.handle.turn_started(
            self.turn,
            TurnStart {
                started_unix_s: self.started_unix_s,
                path: self.path,
                model,
                max_tokens,
                total,
                figures: Arc::clone(&self.figures),
            },
        );
    }

    /// Where this turn's events come from: the engine's stream under the lease,
    /// or - without one - the engine side already gone, which is what `None`
    /// means to the readers.
    fn events(&mut self) -> Events<'_> {
        if self.submitted.is_some() {
            Events::Engine(self)
        } else {
            Events::Gone
        }
    }

    /// The end a path does itself: stop the decoding when asked to, wait the
    /// `RELEASE_WAIT` for the engine's release, end the turn with the record
    /// the route built from what it holds, and disarm so the `Drop` owes
    /// nothing more. Nothing stands between the end and the disarming, so a
    /// path that ended leaves the `Drop` no second end.
    ///
    /// This runs on the collect path after [`read_answer`] and on the stream
    /// path after the pump ended.
    ///
    /// The trailing `Done` read runs only when the route read no `Done`, the
    /// engine released the request **and** the ending is
    /// [`NoEnd::Disconnect`] - only a client that went away, or a write that
    /// stalled, can have left a `Done` still buffered behind what the route
    /// stopped reading at, the way Python's `finally` takes `last` from the
    /// `DONE` `gen.close()` drains (`basalt @ 0db0a4faa serve/service.py`
    /// 2108) while the record keeps its own finish word (2277, 2280). An
    /// engine `Error` ends the engine's answer: no trailing `Done` can come
    /// after it, so the route never reads for one there - an adapter that
    /// keeps its event sender open past the `Error` can never hold a live
    /// client for [`TRAIL_READ`].
    async fn end_now(&mut self, cancel: bool, no_end: NoEnd) {
        if self.submitted.is_some() {
            if cancel {
                if let Some(sub) = self.submitted.as_ref() {
                    sub.stream.cancel();
                }
            }
            let mut released = false;
            if let Some(sub) = self.submitted.as_ref() {
                released = sub.stream.wait_ended(RELEASE_WAIT).await;
            }
            // The request's end instant - Python's `now_done` (`basalt @
            // 0db0a4faa serve/service.py` 2315) - taken once, so the record's
            // `duration_s` and the hub's arrival-based figure read the same one.
            let ended = Instant::now();
            let mut summary = self.record_summary(no_end, ended);
            if self.end.is_none() && released && matches!(no_end, NoEnd::Disconnect) {
                if let Some(sub) = self.submitted.as_mut() {
                    if let Some(end) = read_trailing_done(&mut sub.stream, TRAIL_READ).await {
                        if let Some(monitor) = &mut self.monitor {
                            monitor.note_timings(end.timings);
                        }
                        summary = with_trailing_done(summary, &end);
                    }
                }
            }
            // TM10b-2: the finished request's figures to the hub, from the
            // summary as it stands complete (after the trailing `Done` where
            // one ran); nothing while the hub does not run.
            self.feed_telemetry(&summary, ended);
            if let Some(sub) = self.submitted.as_ref() {
                let _ = self
                    .handle
                    .request_ended(self.turn, self.replica, sub.generation, Some(summary));
            }
            self.ended = true;
            self.armed = false;
        }
    }

    /// The record's summary, from what the route already holds when the
    /// request ends: the engine's `Done` figures where the engine answered -
    /// the finish word through [`history_finish`], the history row's word and
    /// not the API's - and Python's own word for the endings that never
    /// reached one (`basalt @ 0db0a4faa serve/service.py` 2097-2131, 2275-2280,
    /// 2277, 2531). The route passes `None` for the slot: it is the router's own
    /// reading, and the router writes it from the turn's live entry when the
    /// request ends (TG1b-2; Python's `_slot_of`, `basalt @ 0db0a4faa
    /// serve/service.py` 1659-1667, 2326).
    fn record_summary(&self, no_end: NoEnd, ended: Instant) -> RequestSummary {
        let finish = match &self.end {
            Some(end) => history_finish(end.finish_reason).to_string(),
            None => match no_end {
                NoEnd::Error => "error".to_string(),
                NoEnd::Disconnect => "disconnect".to_string(),
            },
        };
        let figures = match &self.end {
            Some(end) => {
                // Python: `seen = prompt_tokens_seen(len(ids), last)`
                // (`basalt @ 0db0a4faa serve/service.py` 2302) - the `Done`'s
                // prompt count, less what a cancel mid-read got through.
                // `GenEvent::Done` carries no `prompt_read`, so the min cannot
                // fire; the port keeps it for when an engine surfaces it.
                figures_of_done(
                    prompt_tokens_seen(end.usage.prompt_tokens, &finish, Some(end.usage.cached_tokens), None),
                    // Python's `last.get("reused")`: the `Done`'s own count,
                    // `0` included - the row keeps what the engine answered
                    // (2329), it does not re-ask whether it was measured.
                    end.usage.cached_tokens,
                    end.usage.completion_tokens,
                    end.timings.as_ref().map(|timings| timings.prompt_ms),
                    end.timings.as_ref().map(|timings| timings.generate_ms),
                    // Python's `n`: the deltas this route emitted (2224, 2329) -
                    // `n += 1` counts every emitted token, reasoning included
                    // (2224-2226), so a stop string or a cut is what leaves the
                    // emitted count below the `Done`'s. The `Done`'s own count
                    // is `generated` above, the figure `decode_tok_s` divides.
                    self.delivered,
                )
            }
            None => figures_without_done(
                // Python's base is `len(ids)` (`basalt @ 0db0a4faa
                // serve/service.py` 2302, 2650-2655): the prompt's own token
                // length. The route learns it from the engine's `Counted`
                // event, or - for a token-id prompt, which the client counted
                // - from the prompt itself.
                // `rust_differs`: a text or messages prompt that ends before
                // the engine reports a count: the route stores 0, Python stores
                // `len(ids)` (S 2302, 2650-2655); closing it needs the adapter
                // to report its count with the error.
                prompt_tokens_seen(self.counted.or(self.prompt_len).unwrap_or(0), &finish, None, None),
                // Python's `n`: the tokens its loop already consumed
                // (`basalt @ 0db0a4faa serve/service.py` 2285-2336) - the
                // Deltas this route read, whatever the engine answered after.
                self.delivered,
            ),
        };
        summary_of(
            self.path,
            None,
            &Times {
                started_unix_s: self.started_unix_s,
                // The request ended only after the engine took it, so the
                // start stands; the arrival is the fallback for a report the
                // end outran.
                started: self.started.unwrap_or(self.arrived),
                arrived: self.arrived,
                first_token: self.first_token,
                ended,
            },
            &finish,
            &figures,
        )
    }

    /// The route's Prometheus `ttft_s` (TM10b-2): the first token's figure
    /// measured from the arrival, Python's `ft - arrived` (`basalt @ 0db0a4faa
    /// serve/service.py` 2318: `ttft_s=(ft - arrived) if ft else None`) - not
    /// the record's `ttft_s`, which `summary_of` measures from the prompt's
    /// start to the engine (2314, 2335) and the Prometheus histogram does not
    /// read. `None` where no token arrived.
    fn prom_ttft_s(&self) -> Option<f64> {
        self.first_token.map(|first| (first - self.arrived).as_secs_f64())
    }

    /// The route's Prometheus `e2e` duration (TM10b-2): the request's end to
    /// its arrival, unrounded - Python's `now_done - arrived` (`basalt @
    /// 0db0a4faa serve/service.py` 2319: `duration_s=now_done - arrived`) - not
    /// the record's `duration_s`, which `summary_of` rounds to `round(ended -
    /// started, 1)` from the prompt's start to the engine (2327) and the e2e
    /// histogram does not read. A request that queued before its start carries
    /// the wait here, which the record's figure leaves out.
    fn prom_duration_s(&self, ended: Instant) -> f64 {
        (ended - self.arrived).as_secs_f64()
    }

    /// The finished request's figures to the hub (TM10b-2): the
    /// `TelemetryMsg::RequestFinished` the summary's figures build, sent when
    /// the server runs the hub (`shared.cfg.live.telemetry` is `Some`) and
    /// nothing while it does not (TM12's OFF switch). The summary stands as it
    /// is when the request ended - after `with_trailing_done` where one ran -
    /// so the hub counts the same figures the record stores; its `duration_s`
    /// is the arrival-based, unrounded [`TurnGuard::prom_duration_s`], not the
    /// record's started-based figure.
    fn feed_telemetry(&self, summary: &RequestSummary, ended: Instant) {
        let (Some(handle), Some(alias)) = (self.telemetry.as_ref(), self.alias.as_deref()) else {
            return;
        };
        let duration_s = self.prom_duration_s(ended);
        handle.send(finished_msg(alias, summary, self.prom_ttft_s(), duration_s));
    }
}

/// Read the trailing `Done` a released request leaves behind: once the engine
/// has released the request the remaining events are buffered, so this reads
/// what the route stopped reading at - Python's `gen.close()` draining the
/// generator to this request's `DONE` (`basalt @ 0db0a4faa serve/service.py`
/// 2108). The `End` is built the way [`Events::next`] builds one. Deltas and
/// the prompt count are skipped and **not counted**: Python's `close()` does
/// not run the loop, so the row's `n` stays what the loop consumed. `None`
/// when the stream ends in an `Error`, ends with no end at all, or when
/// [`TRAIL_READ`] runs out on a stream that buffers nothing.
async fn read_trailing_done(stream: &mut GenStream, limit: Duration) -> Option<End> {
    tokio::time::timeout(limit, async {
        loop {
            match stream.next().await {
                Some(GenEvent::Done {
                    finish_reason,
                    usage,
                    timings,
                    stop_sequence,
                    ..
                }) => {
                    return Some(End {
                        finish_reason,
                        usage,
                        timings: reported(&timings),
                        stop_sequence,
                    });
                }
                Some(GenEvent::Delta(_) | GenEvent::Counted { .. }) => {}
                Some(GenEvent::Error(_)) | None => return None,
            }
        }
    })
    .await
    .unwrap_or_default()
}

/// The summary a trailing `Done` completes: the figures of
/// [`TurnGuard::record_summary`]'s `Some(end)` arm - the prompt count through
/// the same `prompt_tokens_seen`, the `Done`'s own reused count `0` included,
/// its milliseconds and its generated count - while `finish` and
/// `output_tokens` stand as the summary had them: Python keeps the loop's
/// word - `"disconnect"` (`basalt @ 0db0a4faa serve/service.py` 2280) or
/// `"error"` (2277) - and `n` (2285-2336) whatever the drained `DONE`
/// answers (2108).
fn with_trailing_done(mut summary: RequestSummary, end: &End) -> RequestSummary {
    let figures = figures_of_done(
        prompt_tokens_seen(
            end.usage.prompt_tokens,
            &summary.finish,
            Some(end.usage.cached_tokens),
            None,
        ),
        end.usage.cached_tokens,
        end.usage.completion_tokens,
        end.timings.as_ref().map(|timings| timings.prompt_ms),
        end.timings.as_ref().map(|timings| timings.generate_ms),
        summary.output_tokens,
    );
    summary.prompt_tokens = figures.prompt_tokens_seen;
    summary.reused = figures.reused;
    summary.prompt_ms = figures.prompt_ms;
    summary.decode_ms = figures.decode_ms;
    summary.generated = figures.generated;
    summary
}

/// The hub's message for one finished request (TM10b-2): the summary's figures
/// keyed by the model's alias, with the route's own first-token-to-arrival
/// figure as the Prometheus `ttft_s` (`basalt @ 0db0a4faa serve/service.py`
/// 2318 - Python's `ttft_s=(ft - arrived) if ft else None`; the record's
/// `ttft_s` is measured from the prompt's start to the engine, 2314 and 2335,
/// and the Prometheus histogram does not read it). `duration_s` is the
/// arrival-based, unrounded `ended - arrived` the caller computes
/// ([`TurnGuard::prom_duration_s`]; Python's `now_done - arrived`, 2319) - not
/// the record's `duration_s`, which is `round(ended - started, 1)` from the
/// prompt's start to the engine (2327) and the e2e histogram does not read.
/// The two draft counters ride the summary's own `None`s: the engine reports no
/// drafts today (`summary_of` hardcodes them), so the hub's counters stay 0
/// until IR-12/TM9 wires the `Done`'s drafts - a documented gap, not values
/// invented here.
fn finished_msg(alias: &str, summary: &RequestSummary, ttft_s: Option<f64>, duration_s: f64) -> TelemetryMsg {
    TelemetryMsg::RequestFinished {
        model: alias.to_string(),
        finish: summary.finish.clone(),
        ttft_s,
        duration_s: Some(duration_s),
        decode_ms: summary.decode_ms,
        output_tokens: summary.output_tokens,
        drafts_offered: summary.drafts_offered,
        drafts_accepted: summary.drafts_accepted,
    }
}

/// How a request that never reached the engine's `Done` ended, for the
/// record's `finish` word: Python's own words for the endings that carry no
/// `DONE` line - the engine's failure or its death (`"error"`,
/// `basalt @ 0db0a4faa serve/service.py` 2097-2131, 2277) and the client's
/// going away (`"disconnect"`, 2280, 2531). The `Done`'s own ending is the
/// row's word ([`history_finish`]), not this.
#[derive(Clone, Copy, PartialEq)]
enum NoEnd {
    /// The engine failed the request, or its side went away.
    Error,
    /// The client went away, or the write stalled.
    Disconnect,
}

impl Drop for TurnGuard {
    fn drop(&mut self) {
        // The begun monitor record finishes exactly once, here: whether the
        // turn ended through `end_now` or by dropping, the record closes.
        // The turn's last `End` timings ride the finish where one was seen.
        if let Some(mut monitor) = self.monitor.take() {
            if let Some(end) = &self.end {
                monitor.note_timings(end.timings);
            }
            drop(monitor);
        }
        // The live entry closes exactly once, here: whether the turn ended
        // normally or the client left, the request is finished and the
        // registry hears it, so a late `answer_now` is heard as "finished"
        // and not "unknown". It is taken, so a guard ended through another
        // path closes nothing twice.
        drop(self.live.take());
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
            Some(mut sub) => {
                sub.stream.cancel();
                // The release wait is async, so it goes to a task - bounded
                // by `wait_ended`'s own `RELEASE_WAIT`. A `Drop` off any
                // runtime (the server already gone) has nowhere to wait.
                if let Ok(runtime) = tokio::runtime::Handle::try_current() {
                    let handle = self.handle.clone();
                    let (turn, replica) = (self.turn, self.replica);
                    // The record rides the end: the client is gone, Python's
                    // `"disconnect"` (`basalt @ 0db0a4faa serve/service.py`
                    // 2280, 2531), unless the engine answered before it went.
                    let had_end = self.end.is_some();
                    // The request's end instant - the drop, Python's `now_done`
                    // (`basalt @ 0db0a4faa serve/service.py` 2315) - taken once,
                    // so the record's `duration_s` and the hub's arrival-based
                    // figure read the same one.
                    let ended = Instant::now();
                    let summary = self.record_summary(NoEnd::Disconnect, ended);
                    // TM10b-2: the hub's feed rides the end - the sender, the
                    // alias, the first-token figure and the arrival-based
                    // duration (the drop is the end, so it is read here, not in
                    // the task, whose `wait_ended` would stretch it), so the
                    // task can send the finished request's figures once the
                    // summary stands complete (the trailing `Done` below may
                    // still complete it).
                    let telemetry = self.telemetry.clone();
                    let alias = self.alias.clone();
                    let ttft_s = self.prom_ttft_s();
                    let duration_s = self.prom_duration_s(ended);
                    runtime.spawn(async move {
                        let released = sub.stream.wait_ended(RELEASE_WAIT).await;
                        // The same trailing `Done` the `end_now` paths read:
                        // the release leaves it buffered, and the word and
                        // `n` of the summary stand as they are (S 2108, 2280).
                        let mut summary = summary;
                        if !had_end && released {
                            if let Some(end) = read_trailing_done(&mut sub.stream, TRAIL_READ).await {
                                summary = with_trailing_done(summary, &end);
                            }
                        }
                        if let (Some(feed), Some(alias)) = (telemetry.as_ref(), alias.as_deref()) {
                            feed.send(finished_msg(alias, &summary, ttft_s, duration_s));
                        }
                        let _ = handle.request_ended(turn, replica, sub.generation, Some(summary));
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

/// The mid-request death line (Python's `serve/service_load.py::ServiceLoad._say_died`):
/// the client error, then the engine's death note and the next request's
/// restart - the note is dropped when the error already carries it, and
/// `, log {path}` only when the replica's backend knows its log path. A
/// backend with no death note yet still gets the restart suffix, with no
/// note part.
fn log_engine_death(handle: &RouterHandle, replica: ReplicaId, error: &str) {
    let Some(backend) = handle.backend(replica) else {
        return;
    };
    let Some(note) = backend.backend_death_note() else {
        if let Some(path) = backend.log_path() {
            tracing::warn!(
                "[server] warning: {error} (the next request restarts it, log {})",
                path.display()
            );
        } else {
            tracing::warn!("[server] warning: {error} (the next request restarts it)");
        }
        return;
    };
    if error.contains(&note) {
        // The suffix is always printed; only the `: {note}` part is dropped.
        if let Some(path) = backend.log_path() {
            tracing::warn!(
                "[server] warning: {error} (the next request restarts it, log {})",
                path.display()
            );
        } else {
            tracing::warn!("[server] warning: {error} (the next request restarts it)");
        }
        return;
    }
    if let Some(path) = backend.log_path() {
        tracing::warn!(
            "[server] warning: {error}: {note} (the next request restarts it, log {})",
            path.display()
        );
    } else {
        tracing::warn!("[server] warning: {error}: {note} (the next request restarts it)");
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
    let request_id = meta.id.clone();
    // One writer for this answer: the text it collects is the answer's, and a
    // second answer running at once collects into its own.
    let mut writer = monitor_wrap(format.writer(meta), guard.monitor.as_ref());
    let mut events = guard.events();
    let read = read_answer(writer.as_mut(), &mut events).await;
    // The engine has reported (or gone away): wait for its release, then end
    // the turn. Dropping the handler is not the end - this is, and when the
    // drop comes first it is the guard's. A collect that ends without the
    // engine's `Done` ended on the engine's error or its death - Python's
    // `"error"` (`basalt @ 0db0a4faa serve/service.py` 2097-2131, 2277).
    guard.end_now(false, NoEnd::Error).await;
    // Whether the router is stopping, read at the moment the answer is worded:
    // Python's `_died` (`basalt @ 0db0a4faa, serve/handler.py` 449-451) asks
    // `router.stopping` as it writes a death's message, so a collect that ends
    // while the server stops answers a death bare and one that ends while it
    // runs answers the hint ([`died`]). The actor's flag is the same one the
    // `OpenAI` formats read to take the shared table's hint off a death, and
    // this handle is the app's own.
    let stopping = guard.handle.stopping();
    // A death, worded as the client error below carries it: say why, with
    // the engine's own note, before the answer goes out (Python's
    // `serve/service_load.py::ServiceLoad._say_died`). A live engine's
    // failure and a cancel are not deaths and log nothing here.
    match &read {
        Read::Failed(error) if engine_cause(error) == EngineCause::Died => {
            log_engine_death(&guard.handle, guard.replica, &engine_error(error).message);
        }
        Read::Lost => log_engine_death(&guard.handle, guard.replica, &died(LOST_REPLY, stopping)),
        Read::Failed(_) | Read::Done(_) => {}
    }
    let (status, body) = collected_answer(format, writer.as_mut(), read, stopping);
    // The collected answer's final JSON body and status (`_json`'s
    // `monitor.json`): the reply goes out before the guard's Drop finishes
    // the record.
    if let (Some(monitor), Ok(obj)) = (guard.monitor.as_ref(), serde_json::from_str::<Value>(&body)) {
        monitor.reply(i64::from(status.as_u16()), obj);
    }
    with_request_id(json_response(status, &body), &request_id)
}

/// How a collected read ended.
enum Read {
    /// The engine's `Done`, with what it cost.
    Done(End),
    /// The engine failed the request.
    Failed(EngineError),
    /// The engine side went away without reporting an end.
    Lost,
}

/// The engine's events into the format's writer, until the engine's word, its
/// error or the engine side going away.
///
/// The frames a collect never writes are the writer's own to make and this to
/// drop; what the writer keeps - the content and the reasoning - is the answer.
async fn read_answer(writer: &mut dyn AnswerWriter, events: &mut Events<'_>) -> Read {
    loop {
        match events.next().await {
            // The engine side went away without ever reporting an end: the
            // reply is cut and this must not be answered as a whole one
            // (review item 2 - a collect never trades a cut reply for a 200
            // "stop").
            None => return Read::Lost,
            Some(GenEvent::Delta(delta)) => {
                // Tool calls are merged by index in the LA phase; no golden
                // answer carries one and the body omits an empty `tool_calls`
                // (`serve/api/openai.py` 195-197), so the collected fragment
                // stays empty.
                let _ = writer.delta(&delta);
            }
            Some(GenEvent::Done {
                finish_reason,
                usage,
                timings,
                stop_sequence,
                ..
            }) => {
                return Read::Done(End {
                    finish_reason,
                    usage,
                    timings: reported(&timings),
                    stop_sequence,
                })
            }
            Some(GenEvent::Error(err)) => return Read::Failed(err),
            // The count writes no frame and no collected answer carries it: the
            // use IR-11's event was added for is the driver's `primed` wait for
            // a *stream* ([`stream_driver`]), which a collect never runs.
            Some(GenEvent::Counted { .. }) => {}
        }
    }
}

/// The answer a collected read is: the 200 body the format's writer makes after
/// its [`AnswerWriter::finish`], or the refusal a read that ended badly is
/// answered with - an engine's own error through [`engine_error`], and the two
/// sentences of a reply that did not end whole as a 503 of the format's own.
fn collected_answer(
    format: &dyn Format,
    writer: &mut dyn AnswerWriter,
    read: Read,
    stopping: bool,
) -> (StatusCode, String) {
    match read {
        Read::Failed(err) => {
            // An `EngineError` as data: `flowtilla-api`'s one mapping of an
            // engine error with the rendering taken off, so the format writes
            // the body - and the status too, where its Python answers the
            // collect errors at statuses of its own.
            let error = died_hint_while_stopping(engine_error(&err), stopping);
            format.collected_error(&error)
        }
        // A cancelled reply is not a whole one: the Python's collect raises where
        // its stream says so (review item 2), so the cut answer is an error, not
        // a 200 "stop". The engine side going away is a death and the cancel is
        // not, which is what decides the restart hint ([`cut`]).
        Read::Lost => cut(format, LOST_REPLY, true, stopping),
        Read::Done(end) if end.finish_reason == FinishReason::Cancel => cut(format, CANCELLED_REPLY, false, stopping),
        Read::Done(end) => {
            let _ = writer.finish(&end);
            (StatusCode::OK, writer.collected())
        }
    }
}

/// The 503 of a reply that did not end whole, as the format renders it.
///
/// `death` is whether the reply ended because the engine died: the engine side
/// going away is ([`Read::Lost`]), a reply the engine cancelled is not - a
/// client's cancel is not a death, and Python answers the cancel sentence bare.
/// A death's message is [`died`]'s, so it carries the restart hint while the
/// router runs and not while it stops; `stopping` is the actor's flag read at
/// the moment this answer is worded.
fn cut(format: &dyn Format, message: &str, death: bool, stopping: bool) -> (StatusCode, String) {
    // The engine side went away (or the request was cancelled) under a
    // collected answer: the Python's collect raises where its stream says
    // so, and the collect arm answers the death 503 (1181-1183) with `_died`'s
    // words (449-451, 876-877).
    let message = if death {
        died(message, stopping)
    } else {
        message.to_string()
    };
    let error = Error::new(
        StatusCode::SERVICE_UNAVAILABLE,
        "server_error",
        message,
        Cause::Engine(EngineCause::Died),
    );
    (error.status, error.render(format))
}

/// A death's words as Python's `_died` writes them (`basalt @ 0db0a4faa,
/// serve/handler.py` 449-451): `f"{e}; the next request restarts it"` while the
/// router runs, the bare `str(e)` while it stops - and the hint written once
/// either way, so a message that already carries it has it taken off first.
///
/// The hint's figure is not written here: it is `flowtilla-api`'s death arm's
/// (`died`, `flowtilla_api::errors`), read back from that table by asking it
/// for the words of a death whose engine said nothing. `routes::error_map`'s
/// `hinted` is the same rule for the routes that may reach it - `turn` may not
/// (`tools/server-layers.toml`, and `error_map` reaches `turn` already, so the
/// edge would be a cycle), which is why the collect path words its own death
/// here instead of calling it.
fn died(message: &str, stopping: bool) -> String {
    // The hint read from the table that owns the figure: that arm's message is
    // the engine's note with the hint behind it, so the words of a death whose
    // engine said nothing are the hint alone. `Unsupported` is the one arm with
    // no words and a death is never it - and a death with no hint to write
    // would be the death's own sentence bare, not a panic.
    let hint = match engine_error_data(&EngineError::Died { note: String::new() }) {
        Some(data) => data.message,
        None => return message.to_string(),
    };
    let bare = message.strip_suffix(hint.as_str()).unwrap_or(message);
    if stopping {
        bare.to_string()
    } else {
        format!("{bare}{hint}")
    }
}

/// A death's words off a **collect's** engine error, told by `stopping`: the
/// shared table's death arms (`flowtilla_api::errors`' `Start`, `Died` and
/// `TimedOut`, read back as the `Died` [`EngineCause`] this file gives them)
/// arrive hinted, and Python's `_died` answers the bare `str(e)` while the
/// router stops (`basalt @ 0db0a4faa, serve/handler.py` 449-451) - the same
/// rule [`died`] and the `OpenAI` formats' `strip_died_hint` apply on the
/// stream. Nothing is ever added; only the table's own hint comes off, and
/// only for a death: the collect arm's own sentence ([`Read::Lost`]) is worded
/// by [`cut`], not here.
fn died_hint_while_stopping(error: Error, stopping: bool) -> Error {
    let died = matches!(error.cause, Cause::Engine(EngineCause::Died));
    if stopping && died {
        error.without_died_hint()
    } else {
        error
    }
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
    // The request's birth: the beat the driver's `primed` wait may still stand
    // is counted from here and not from its grant ([`wait_for_first_event`]),
    // and the handler below stands `beat + COMMIT_SLACK` from here too.
    let birth = tokio::time::Instant::now();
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
    // The driver owns the format for the answer it drives; the handler keeps a
    // handle of its own to answer a refusal the driver never got a word on.
    let driver_format = Arc::clone(&format);
    tokio::spawn(async move {
        stream_driver(shared, ask, driver_format, driver, birth, beat, first_tx).await;
    });
    match tokio::time::timeout(beat + COMMIT_SLACK, first_rx).await {
        Ok(Ok(First::Commit(request_id))) => sse_open(FrameStream { rx, read }, &request_id),
        // Refused while it still had no headers on the wire: the real status
        // code, with its `Retry-After` where the refusal asks for a retry.
        Ok(Ok(First::Answer(refusal, request_id))) => {
            let (status, retry) = format.refusal_head(&refusal.error);
            with_request_id(
                refusal_answer(
                    status,
                    &refusal.error.render(&*format),
                    refusal.retry_after.filter(|_| retry),
                ),
                &request_id,
            )
        }
        // The driver died before it had a word (a panic inside the task):
        // there is nothing to stream and no status code left to lie with.
        Ok(Err(_)) | Err(_) => {
            let error = Error::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "server_error",
                "the stream never started",
                Cause::Refused(RefusalCause::Other),
            );
            json_response(error.status, &error.render(&*format))
        }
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
    /// Carries the live entry's id for `X-Request-Id`.
    Commit(String),
    /// The request was refused while it still had no headers on the wire:
    /// the answer a request that is not streamed gets (review item 3), with
    /// the live entry's id for `X-Request-Id`.
    Answer(Refusal, String),
}

/// The SSE headers of an open stream (`serve/handler.py` 1000-1002).
fn sse_open(body: FrameStream, request_id: &str) -> Response {
    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    // Proxies pass each event at once (`serve/handler.py` 1002).
    headers.insert("x-accel-buffering", HeaderValue::from_static("no"));
    if let Ok(value) = HeaderValue::from_str(request_id) {
        headers.insert("x-request-id", value);
    }
    let mut response = Response::new(Body::from_stream(body));
    *response.headers_mut() = headers;
    response
}

/// Whether a request's prompt needs the driver's count wait before a stream's
/// headers go out.
///
/// Python: `primed` (`basalt @ 0db0a4faa, serve/prompt.py` 136-162) advances a
/// streamed answer's events until `tokens_known(prompt)` is true, and a prompt
/// that is not text is known from the start - an ids prompt is counted by the
/// client that sent it, so there is no count for the engine to report and
/// nothing to wait for. Text and messages are the engine's to render and count.
fn waits_for_count(prompt: &Prompt) -> bool {
    !matches!(prompt, Prompt::Tokens(_))
}

/// What the driver's primed wait found ([`wait_for_first_event`]).
enum Waited {
    /// A `ValueError` the wait read **as the engine's first event** - what the
    /// count found, which Python re-raises out of `primed` before the headers.
    /// An error behind the first event reaches the answer after the headers,
    /// through the pump's own arm, as every mid-stream error does.
    ValueError(EngineError),
    /// The count made the prompt known, or the events ended, or the bound ran
    /// out. The events the wait held are already in the caller's `held`; the
    /// headers go out and the pump reads them, then the events behind.
    Bound,
    /// The client left while the driver waited. Nothing is answered - there is
    /// no one to answer - and the turn ends as every other exit ends it.
    Gone,
}

/// The engine's first event, read **before** a streamed answer's headers go
/// out - the driver's `primed` wait ([`Format::primed`]) - handed to the caller
/// in `held` when it was read, so the pump replays it as the answer's own first
/// event.
///
/// Python: `primed` (`basalt @ 0db0a4faa, serve/prompt.py` 136-162) advances a
/// streamed answer's events until the engine has counted a text prompt, so an
/// error the count finds - a prompt over the context - is answered before the
/// headers and not as a 200 carrying an error inside the stream. A
/// `ValueError` - a [`raised_as_value_error`] - read as the **first event**
/// leaves the wait as `Waited::ValueError`: Python re-raises it out of `primed`
/// (154-157). Every other first event - the count, a token, the end, and the
/// exception Python holds (`later = e`, 158-160) - ends the wait as
/// `Waited::Bound` with the event in `held`, for the pump to write after the
/// headers.
///
/// **A declared deviation.** Python's `primed` loops until the count is known;
/// this reads **one** event. Python's loop runs after `_sse` wrote the headers
/// (`serve/handler.py` 1120/1618), so what it holds was never pre-header: a
/// stream that ends inside Python's hold-loop was already an open stream whose
/// end the client may watch. Flowtilla's wait runs before the headers: reading
/// past the first event here would let the engine's end - a `Done`, or a
/// transport `Failed` the generic child raises when its connection breaks -
/// close an answer the beat had not even committed yet, cutting short the
/// queue's own wait (`tests/boot_lc5_stop.rs`'s
/// `the_stop_does_not_wait_for_a_held_stream` pins the open stream). A first
/// token means the engine was decoding before it counted - an engine that
/// counts does it before its first token, which is the count the wait is
/// waiting for - so nothing observable waits past the first event. Python's
/// bound-less wait likewise stands at most until the first event here: it too
/// has nothing to hold behind a decoding engine's token.
///
/// The beat bound: Flowtilla waits at most the **rest of the queue beat** -
/// what is left of the beat when the request's birth is subtracted (`bound` is
/// the driver's `beat` minus the time already spent waiting for the grant) -
/// so the first bytes come no later than they do without the wait: a request
/// whose grant has not landed at all is committed on that beat at the latest,
/// and a wait that starts inside the beat ends on it, exactly when the beat
/// path would have committed the headers. Nothing moves later because a count
/// was asked for. What the bound gives up is a count that lands after the beat
/// is spent, which commits the headers and lets the event ride the stream as
/// the beat path does today; in practice the count lands well inside one beat,
/// the engine counting the prompt before it decodes its first token.
async fn wait_for_first_event(
    events: &mut Events<'_>,
    frames: &Frames,
    bound: Duration,
    held: &mut Vec<GenEvent>,
) -> Waited {
    tokio::select! {
        event = events.next() => match event {
            // The engine counted the prompt: no frame is made of a count and
            // there is nothing to hand the pump - the pump reads on from the
            // events behind it. The stream ended with no word at all: the
            // pump's own arm says the answer ended.
            Some(GenEvent::Counted { .. }) | None => Waited::Bound,
            // Python's `primed` re-raises a `ValueError` read before the count
            // (`serve/prompt.py` 154-157): the answer the count found goes out
            // before the headers.
            Some(GenEvent::Error(err)) if raised_as_value_error(&err) => Waited::ValueError(err),
            // `primed`'s `held.append(next(events))`: a token already
            // decoding, or the end of a reply that counted nothing, is held
            // for the pump, which replays it as the answer's first frame.
            // The engine's exception that is not a `ValueError` - the death,
            // the busy, the starting, the generic child's broken transport -
            // is Python's `later` (158-160): held too, and the pump's own
            // error arm writes it behind the headers.
            Some(event) => {
                held.push(event);
                Waited::Bound
            }
        },
        () = tokio::time::sleep(bound) => Waited::Bound,
        () = frames.tx.closed() => Waited::Gone,
    }
}

/// The answer to a `Waited::ValueError`: the format's own refusal words from
/// [`Format::start_error`], with one hard rule - a `Hold` is Python re-raising
/// over a table that wanted to hold, and Python re-raises unconditionally
/// (`serve/prompt.py` 154-157; `serve/handler.py` 851-867 answers both
/// `ValueError` families as data: the 500 arm 851-856, the 400 arm 863-867).
/// No format's table may turn the count's refusal back into a stream: the
/// driver answers the error as data whatever the table said.
fn wait_error_answer(format: &dyn Format, error: &EngineError) -> Error {
    match format.start_error(error) {
        StartError::Refuse(error) => error,
        StartError::Hold => engine_error(error),
    }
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
    mut ask: Ask,
    format: Arc<dyn Format>,
    frames: Frames,
    birth: tokio::time::Instant,
    beat: Duration,
    first: oneshot::Sender<First>,
) {
    // The instant the route sees the request arrive: Python's `arrived` is the
    // service's reading of it (`basalt @ 0db0a4faa serve/service.py` 1798).
    let arrived = Instant::now();
    let mut first = Some(first);
    let monitor = ask.monitor.take();
    let (grant, request_id) = grant_stream(&shared, &ask, &*format, &frames, beat, &mut first, arrived, monitor).await;
    let (answer, mut guard) = match grant {
        Grant::Running { answer, guard } => (answer, guard),
        Grant::Gone => {
            if let Some(sender) = first {
                // Nothing was ever asked of the engine and the body is gone:
                // the handler still stands for a word.
                let _ = sender.send(First::Commit(request_id));
            }
            return;
        }
        Grant::Refused(refusal, monitor) => {
            if let Some(sender) = first {
                // The headers never went out: the refusal is the real answer
                // the status code carries (review item 3), and the monitor
                // reply goes out before the finisher drops.
                monitor_reply_refusal(monitor.as_ref(), &*format, &refusal);
                let _ = sender.send(First::Answer(refusal, request_id));
                return;
            }
            // Mid-stream there is no status code left to answer with: the
            // refusal rides the stream, in the format's own frames and with the
            // format's own terminator. There is no answer to name it with - the
            // grant never came - so its [`Meta`] carries an empty id and the
            // served model and second all the same. The wrapped writer's
            // `failed` sends the monitor reply from the frame it writes.
            let meta = answer_meta(&*format, &shared, None, ask.model);
            let mut writer = monitor_wrap(format.writer(meta), monitor.as_ref());
            write_every(&frames, writer.failed(&refusal.error)).await;
            return;
        }
    };
    // The events the engine sent while the count was still unknown, read before
    // the headers went out and owed to the pump as this answer's own first
    // events, in order (`Format::primed`).
    let mut held: Vec<GenEvent> = Vec::new();
    if let Some(sender) = first {
        // The grant came inside the beat: the headers go out now. A format that
        // primes and a prompt that needs the count wait read the engine's first
        // event first, so an error the count finds is answered before the
        // headers and not as a 200 carrying an error inside the stream, and a
        // token the engine sent before it counted is held for the pump and
        // replayed as the answer's own first frame.
        if format.primed() && waits_for_count(&ask.gen_request.input) {
            // What is left of the beat the request was born under, so the
            // headers go out no later than they would have without the wait.
            let left = beat.saturating_sub(birth.elapsed());
            let waited = {
                let mut events = guard.events();
                wait_for_first_event(&mut events, &frames, left, &mut held).await
            };
            match waited {
                Waited::Gone => {
                    // The client left while the driver waited: nothing is
                    // answered, and the engine took the request and must still
                    // be let go, turn and all. The client is gone with it:
                    // Python's `"disconnect"` (`serve/service.py` 2280).
                    guard.end_now(true, NoEnd::Disconnect).await;
                    return;
                }
                Waited::ValueError(err) => {
                    // The count's own refusal, read as the engine's first
                    // event: Python re-raises it out of `primed`, before the
                    // headers (`serve/prompt.py` 154-157) - unconditionally,
                    // whatever a format's table would have made of it.
                    let error = wait_error_answer(&*format, &err);
                    // A handler that gave up cannot be answered; the engine
                    // took the request and must still be let go, turn and all.
                    // The engine failed the request: Python's `"error"`.
                    // The monitor reply goes out before the guard's drop
                    // finishes the record.
                    let refusal = Refusal {
                        error,
                        retry_after: None,
                    };
                    monitor_reply_refusal(guard.monitor.as_ref(), &*format, &refusal);
                    let _ = sender.send(First::Answer(refusal, request_id));
                    guard.end_now(true, NoEnd::Error).await;
                    return;
                }
                // The count came (or the events ran out, or the beat's left
                // time did): the headers go out and the pump reads on - the
                // events the wait held, if any, first.
                Waited::Bound => {}
            }
        }
        // A handler that gave up cannot be answered; the engine took the request
        // and must still be let go, turn and all. The client is gone with it:
        // Python's `"disconnect"` (`serve/service.py` 2280).
        if sender.send(First::Commit(request_id)).is_err() {
            guard.end_now(true, NoEnd::Disconnect).await;
            return;
        }
    }
    let drive = async move {
        let Answer { meta, .. } = answer;
        // One writer for this answer and no other: the block indexes, the
        // sequence numbers and the open items a format keeps are per answer,
        // and the driver never shares one between two.
        let mut writer = monitor_wrap(format.writer(meta), guard.monitor.as_ref());
        // The handle and replica a mid-stream death line names: taken before
        // `events` borrows the guard, so the pump can log without it.
        let death = (guard.handle.clone(), guard.replica);
        let mut events = guard.events();
        let no_end = pump(writer.as_mut(), &mut events, &frames, held, &death).await;
        // The engine reports the end whatever stopped the reading - the reply
        // finished, the client went away, the bound ran out - and the turn ends
        // only once it has. The `Done`'s own ending is the record's; the
        // pump says which of the two no-`Done` endings it was.
        guard.end_now(true, no_end.unwrap_or(NoEnd::Error)).await;
    };
    drive.await;
}

/// The half of a streamed answer that follows the grant: one answer's frames
/// from the engine's events, through the format's writer, into the client's
/// channel.
///
/// It ends on the engine's word, on the engine's error, on the engine side
/// going away or on the client's leaving, and **every frame it writes is the
/// writer's own** - the driver adds no `data: ` prefix, no terminator and no
/// `[DONE]`: a format that ends its stream with a frame of its own put it in
/// [`AnswerWriter::finish`] and [`AnswerWriter::failed`], and a format of
/// another API ends its stream however it likes.
///
/// The answer is the request's no-`Done` ending for the record's `finish`
/// word: `None` when the engine's `Done` ended it (the guard stamped the
/// figures), [`NoEnd::Error`] when the engine failed it or its side went
/// away, [`NoEnd::Disconnect`] when the client went away or the write
/// stalled.
async fn pump(
    writer: &mut dyn AnswerWriter,
    events: &mut Events<'_>,
    frames: &Frames,
    held: Vec<GenEvent>,
    death: &(RouterHandle, ReplicaId),
) -> Option<NoEnd> {
    // The write bound counts from the opening and not from the body's
    // birth: nothing could have been pulled before this frame, and a grant
    // that landed past `WRITE_STALL` of the birth - a `queue_beat` at or
    // above the bound, or an engine call that took that long - would
    // otherwise be cut here at once, at a client's own opening
    // ([`Reading::opened`]).
    frames.read.opened();
    let idle_every = writer.idle_every();
    // How far through the events the `primed` wait held this pump has gone.
    let mut next_held = 0;
    let mut writing = true;
    for frame in writer.opening() {
        writing = send_frame(frames, &frame).await;
        if !writing {
            return Some(NoEnd::Disconnect);
        }
    }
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
        // quiet engine, one every `idle_every`, and the socket buffers
        // behind them - while Python's bound is 60 s on the socket write
        // (`serve/server.py`). Ending here ends the request as a stalled
        // write ends it: the engine is cancelled, released and the turn
        // ended below.
        if frames.read.stalled(WRITE_STALL) {
            return Some(NoEnd::Disconnect);
        }
        // The engine's next event, the client's leaving and the quiet
        // beat are waited on together: a driver parked on a held reply
        // still notices a client that went away, as Python's poll loop
        // notices its `cancel` (`serve/handler.py` 353-357). The engine's
        // silence is not bounded here (review C2): the engine's own stall
        // deadline ends a truly stalled reply (`STREAM_STALL_S`, the
        // `KEEPALIVE_S` doc above), and while the engine is quiet the
        // format's idle frame goes out every `idle_every`, as Python's
        // handler writes `: keep-alive` for the engine's pings
        // (`serve/handler.py` 1068-1070).
        //
        // The driver's `primed` wait may have read this answer's first events
        // already (`Format::primed`): they are handed in as `held` and go
        // through the writer, in order, before the engine is asked for
        // another, so the events the wait found are the stream's first frames
        // and not tokens dropped behind the opening.
        let next = if next_held < held.len() {
            let event = held[next_held].clone();
            next_held += 1;
            Some(event)
        } else {
            tokio::select! {
                next = events.next() => next,
                () = tokio::time::sleep_until(written + idle_every) => {
                    if !send_frame(frames, &writer.idle()).await {
                        return Some(NoEnd::Disconnect);
                    }
                    written = tokio::time::Instant::now();
                    continue;
                }
                () = frames.tx.closed() => return Some(NoEnd::Disconnect),
            }
        };
        match next {
            // The engine side went away without ever reporting an end: the
            // Python's stream ends with `[DONE]` whatever ran before it
            // (`serve/handler.py` 1070-1083), so a cut reply says so on the
            // stream instead of just stopping at a token (review item 2).
            None => {
                // The engine side went away: a death, as the collected
                // `Read::Lost` is, so say why before the error frame goes out.
                log_engine_death(&death.0, death.1, &died(LOST_REPLY, death.0.stopping()));
                write_every(
                    frames,
                    writer.failed(&engine_error(&EngineError::Died {
                        note: LOST_REPLY.to_string(),
                    })),
                )
                .await;
                return Some(NoEnd::Error);
            }
            Some(GenEvent::Delta(delta)) => {
                writing = write_delta(writer, &delta, frames, &mut written).await;
            }
            Some(GenEvent::Done {
                finish_reason,
                usage,
                timings,
                stop_sequence,
                ..
            }) => {
                write_every(
                    frames,
                    writer.finish(&End {
                        finish_reason,
                        usage,
                        timings: reported(&timings),
                        stop_sequence,
                    }),
                )
                .await;
                return None;
            }
            Some(GenEvent::Error(err)) => {
                // A death says why before the error frame goes out, as the
                // collected path does; a live engine's failure logs nothing.
                if engine_cause(&err) == EngineCause::Died {
                    log_engine_death(&death.0, death.1, &engine_error(&err).message);
                }
                // Mid-stream there is no status code left to answer with:
                // the error rides the stream, in the format's own frames and
                // with its own terminator (`serve/handler.py` 1078-1083). It
                // reaches the writer as data, so the writer builds its own
                // frame out of the status, the `type` and the message.
                write_every(frames, writer.failed(&engine_error(&err))).await;
                return Some(NoEnd::Error);
            }
            // The count writes no frame: Python's stream writes nothing for the
            // count it reads inside `primed` (`serve/prompt.py` 136-162), and by
            // here the driver's own wait has either ended on it or run out - the
            // events behind it are the reply.
            Some(GenEvent::Counted { .. }) => {}
        }
    }
    // The stream stopped on a delta that would not go through: a gone client.
    Some(NoEnd::Disconnect)
}

/// One delta as the frames its writer makes of it, written in the order the
/// writer asked for and stopped at the first that would not go through.
/// `written` is the instant the client last had something written to it and
/// only a frame that went out moves it, so a delta the writer makes no frame
/// of - a tool-call fragment, a logprob, neither of which the chat format
/// writes yet (S1) - writes nothing and must not hold the idle frame off.
///
/// Returns whether the stream goes on: `false` when a frame would not go
/// through, which is a gone client as far as this route is concerned.
async fn write_delta(
    writer: &mut dyn AnswerWriter,
    delta: &Delta,
    frames: &Frames,
    written: &mut tokio::time::Instant,
) -> bool {
    let mut ok = true;
    let mut wrote = false;
    for frame in writer.delta(delta) {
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

/// Every frame one call of a writer made - a finish, a failure - written in the
/// order it asked for and each on its own: the end of a stream writes whatever
/// goes through, as the `[DONE]` after a finish did.
async fn write_every(frames: &Frames, written: Vec<String>) {
    for frame in written {
        let _ = send_frame(frames, &frame).await;
    }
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

/// One frame into the body's channel, **as its writer made it**: the driver
/// adds no `data: ` prefix and no terminator, so a frame of another API - an
/// `event: x` with its own `data:`, an SSE comment, anything - goes out byte for
/// byte. `true` when it was written, `false` when the client is gone or the
/// write stalled. A stalled write is a gone client as far as this route is
/// concerned - Python's `OSError` on `wfile.write`.
async fn send_frame(frames: &Frames, text: &str) -> bool {
    let written = matches!(
        tokio::time::timeout(WRITE_STALL, frames.tx.send(Bytes::from(text.to_string()))).await,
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
pub(super) const KEEP_ALIVE: &str = ": keep-alive\n\n";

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
    /// instead of a status code. Carries the begun monitor finisher so the
    /// driver can send `MonitorReply` before the finish, whichever shape
    /// the refusal takes.
    Refused(Refusal, Option<MonitorFinish>),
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
/// grant's own wait is `ServerConfig::control_wait` (through [`bounded_reply`])
/// and the engine call the same.
#[allow(clippy::too_many_arguments)] // tools/lint-allows.toml: the stream grant's eight inputs, the monitor finisher among them
async fn grant_stream(
    shared: &Shared,
    ask: &Ask,
    format: &dyn Format,
    frames: &Frames,
    beat: Duration,
    first: &mut Option<oneshot::Sender<First>>,
    arrived: Instant,
    monitor: Option<MonitorFinish>,
) -> (Grant, String) {
    // The live entry opens before the join, as in `generate`: the TurnId is
    // drawn first so the entry carries the answer's own id, and the flag
    // rides the cloned request into the engine call. Dropping the future
    // below (client gone) drops the handle and closes the entry.
    let turn = shared.handle.ids().next_turn();
    // A route that began the record after resolving the model (before
    // validation) hands it in; otherwise begin now, before the grant /
    // queue wait. Either way it moves into the waiting future, whose
    // Drop finishes it on every exit.
    let monitor = monitor.or_else(|| monitor_begin(shared, ask.model, format.path(), ask.monitor_req.as_ref()));
    let (live, flag, request_id) = open_live(
        shared,
        turn,
        format,
        ask.session_text.clone(),
        ask.client_id.clone(),
        ask.track_thinking,
        monitor.as_ref().map(MonitorFinish::id),
    );
    let waiter = match join_command(shared, turn, ask.model, ask.prefix.clone(), ask.session) {
        Ok(waiter) => waiter,
        // The command never reached the actor: the `Other` refusal
        // ([`router_error_cause`]), not the `GpuBusy` the model's `_nowhere`
        // raises - a refused grant is a `Reply::Failed`, not a failed send.
        Err(err) => {
            return (
                Grant::Refused(
                    refusal(
                        StatusCode::SERVICE_UNAVAILABLE,
                        "server_error",
                        err.to_string(),
                        router_error_cause(err),
                    ),
                    monitor,
                ),
                request_id,
            )
        }
    };
    // The grant and the engine call as one future, held across the beats so a
    // beat never restarts either wait.
    let mut waiting = Box::pin(grant_and_start(
        shared, ask, format, waiter, arrived, live, flag, monitor,
    ));
    loop {
        tokio::select! {
            biased;
            grant = &mut waiting => return (*grant, request_id),
            () = frames.tx.closed() => return (Grant::Gone, request_id),
            () = tokio::time::sleep(beat) => {
                // A full beat of waiting: the Python's headers and first
                // comment go out together here.
                if let Some(sender) = first.take() {
                    if sender.send(First::Commit(request_id.clone())).is_err() {
                        return (Grant::Gone, request_id);
                    }
                }
                if !send_frame(frames, KEEP_ALIVE).await {
                    return (Grant::Gone, request_id);
                }
            }
        }
    }
}

/// The grant of a streamed request and the generation under it, in the one
/// future the beats run beside.
#[allow(clippy::too_many_arguments)] // tools/lint-allows.toml: the grant's eight inputs, the monitor finish among them
async fn grant_and_start(
    shared: &Shared,
    ask: &Ask,
    format: &dyn Format,
    waiter: ReplyWaiter,
    arrived: Instant,
    live: LiveHandle,
    flag: AnswerNow,
    monitor: Option<MonitorFinish>,
) -> Box<Grant> {
    // The turn of a streamed request that never reaches its grant is left on
    // every exit without one: the client leaving mid-beat drops this future
    // (and the guard with it), and a wait that ran out answers the refusal
    // below (review C1, `serve/handler.py` 352-357, 878-884).
    let mut pending = PreGrantGuard::new(&shared.handle, &waiter);
    let grant = match bounded_reply(shared, waiter).await {
        // The bounded wait's 503, as data: a refusal that lands after the
        // headers went out rides the writer, and one that lands inside the beat
        // is answered as HTTP. None of the three is the RAM refusal, so none
        // ever asks for a retry.
        Err(error) => Grant::Refused(
            Refusal {
                error,
                retry_after: None,
            },
            monitor,
        ),
        Ok(reply) => match &reply {
            Reply::Granted { turn, replica } => {
                // The grant is taken: from here the turn's end is the
                // request's own ([`TurnGuard`]), and the guard owes it no
                // leave.
                pending.granted();
                let (turn, replica) = (*turn, *replica);
                if ask.track_thinking {
                    live.set_thinking(ask.thinking);
                }
                live.prompt();
                let mut gen_request = ask.gen_request.clone();
                gen_request.answer_now = Some(flag);
                match start_generation(
                    shared,
                    turn,
                    replica,
                    ask.model,
                    gen_request,
                    format,
                    arrived,
                    live,
                    monitor,
                )
                .await
                {
                    Ok((answer, guard)) => Grant::Running {
                        answer,
                        guard: Box::new(guard),
                    },
                    // The finish is handed back, not dropped here: the
                    // driver sends the monitor reply before it finishes.
                    Err(boxed) => {
                        let (refusal, finish) = *boxed;
                        Grant::Refused(refusal, finish)
                    }
                }
            }
            Reply::Failed { error, .. } | Reply::Error { error } => Grant::Refused(
                Refusal {
                    error: Error::from_data(outcome_error_data(error), Cause::Refused(refusal_cause(error))),
                    // The RAM refusal's 503 asks for a retry (rule R4.10);
                    // every other answers bare.
                    retry_after: retry_after_secs(error),
                },
                monitor,
            ),
            Reply::Turn { .. }
            | Reply::Preloaded { .. }
            | Reply::Unloaded { .. }
            | Reply::Reserved { .. }
            | Reply::Released { .. }
            | Reply::Slept { .. }
            | Reply::Vram { .. }
            | Reply::Cards(_)
            | Reply::Slots(_)
            | Reply::Metrics(_)
            | Reply::History(_)
            | Reply::Telemetry(_)
            | Reply::Stopped => Grant::Refused(
                refusal(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "server_error",
                    confused_sentence(format.route(), &reply),
                    RefusalCause::Other,
                ),
                monitor,
            ),
        },
    };
    // The held future must stay `Unpin` for the beats' `select!`: a `Box` of
    // the grant is, the grant's own parts are not.
    Box::new(grant)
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

// The per-answer writer.

/// LD0's contract, driven over the real door: a [`Format`] of another API
/// entirely - `event:` frames over their own `data:`, **no terminator**, a
/// counter per answer, an idle event every 50 ms and an error body of its own -
/// on a server whose engine is scripted here.
///
/// `tests/turn_ld0_writer.rs` drives the same contract over HTTP with the
/// `OpenAI` writers, which is all an integration test can name: [`Format`] and
/// [`AnswerWriter`] are `pub(super)`, so a format of a test's own cannot be
/// registered on a route from outside the crate, and the route table
/// (`routes/mod.rs`, the integrator's) mounts none. This module is the in-crate
/// half of the writer test, and it is the half that proves the driver makes one
/// writer per answer and writes what the writer hands it and nothing else.
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::too_many_lines)]
mod writer_tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::future::Future;

    use flowtilla_api::openai::request::{chat_request, ChatDefaults};
    use flowtilla_engine::backend::{
        Backend, Exit, Generation as EngineGeneration, LaunchSpec, ParkCheck, ParkOutcome, Ready, SpawnReport, Spawned,
    };
    use flowtilla_engine::capabilities::Capabilities;
    use flowtilla_engine::fake::FakeBackend;
    use flowtilla_engine::generate::{channel, Producer};
    use flowtilla_engine::outcome::{EngineError, EngineResult, ShortCard};
    use flowtilla_hw::hardware::{CardReading, Snapshot};
    use flowtilla_router::api::{Config, Hooks, Outcome, ReplicaBackend, Setup, RAM_FLOOR_DEFAULT_MIB};

    /// The model the rig serves: the one a single-model server serves.
    const MODEL: &str = "basalt";
    /// The pid the rig's resident replica carries: the fake engine's, never a
    /// real process (`crate::testing` books the same figure).
    const TEST_PID: u32 = 10_000;

    // The scripted engine.

    /// What the scripted engine answers, and how the request ends.
    #[derive(Clone)]
    enum Reply {
        /// These tokens a step at a time, then the engine's `Done`.
        Tokens(Vec<String>),
        /// These tokens a step at a time, then the engine's `Done` carrying
        /// `usage` - the TM8 record test's engine for a with-`Done` prompt
        /// count that is not zero (the fake's and the generic adapter's `Done`
        /// carry zeros for the counts they do not measure).
        DoneUsage {
            /// The tokens it answers with before the `Done`.
            tokens: Vec<String>,
            /// The `Done`'s usage counts.
            usage: Usage,
        },
        /// One step, then the engine fails the request.
        Error,
        /// One step, then a live engine refuses **this** request with its own
        /// 4xx, its own error `type` and its own message - the three a writer
        /// must be handed as data and not as a rendered body.
        Refused {
            /// The engine's status.
            status: u16,
            /// The engine's error `type`.
            kind: String,
            /// The engine's message.
            message: String,
        },
        /// One step, then the engine side goes away with no `Done`.
        Gone,
        /// The prompt's count, then the engine side goes away with no `Done`:
        /// the TM8 record test's engine for a request Python's `len(ids)`
        /// still covers.
        CountedGone {
            /// The prompt count the engine reported before it went away.
            prompt_tokens: u32,
        },
        /// These tokens, then the engine's `Done` with `Cancel`.
        Cancel(Vec<String>),
        /// The engine counts its prompt, decodes nothing for `hold`, then these
        /// tokens: the count is what lets the stream's headers go out
        /// ([`Format::primed`]) and the quiet beat is what it writes while the
        /// engine stays silent after that.
        Quiet {
            /// How long the engine stays quiet once it has counted.
            hold: Duration,
            /// The tokens it answers with after.
            tokens: Vec<String>,
        },
        /// These tokens, then the engine waits for the consumer's stop and
        /// answers the `Done` the stop drains with `usage` and `timings` -
        /// Python's `gen.close()` taking `last` from the `DONE` (`basalt @
        /// 0db0a4faa serve/service.py` 2108): the TM8 record test's engine
        /// for the figures a no-`Done` read still gets to keep.
        CancelDone {
            /// The tokens it answers with before the stop.
            tokens: Vec<String>,
            /// The `Done`'s usage counts.
            usage: Usage,
            /// The `Done`'s timings.
            timings: Timings,
        },
        /// These tokens, then the engine fails the request: a mid-stream error
        /// after a counted run of tokens.
        TokensError(Vec<String>),
        /// These tokens, then the engine fails the request, **releases** it and
        /// keeps the event sender open: the TM8 r7 error-path test's engine,
        /// an adapter that holds its sender after the `Error`. Nothing trails
        /// the `Error` - the route must not wait for a trailing `Done`.
        ErrorReleased(Vec<String>),
        /// These tokens, then nothing ever: no `Done`, no `Error`, and the
        /// stop is ignored - the TM8 record test's wedged engine.
        Silent(Vec<String>),
        /// The engine call itself runs out its bound.
        Late {
            /// How long the engine takes to answer, past any bound.
            after: Duration,
        },
    }

    /// The engine of these tests: the lifecycle rides a fake, `generate` is its
    /// own and replays the reply.
    struct Scripted {
        inner: Arc<FakeBackend>,
        reply: Reply,
    }

    impl Scripted {
        fn new(reply: Reply) -> Arc<Self> {
            Arc::new(Self {
                inner: Arc::new(FakeBackend::builder(MODEL).build()),
                reply,
            })
        }
    }

    impl Backend for Scripted {
        fn start(
            &self,
            spec: &LaunchSpec,
            generation: EngineGeneration,
            on_spawn: SpawnReport,
        ) -> impl Future<Output = EngineResult<Ready>> + Send {
            self.inner.start(spec, generation, on_spawn)
        }

        fn unload(&self) -> impl Future<Output = EngineResult<()>> + Send {
            self.inner.unload()
        }

        fn park(&self, fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
            self.inner.park(fits)
        }

        fn wake(&self, free_mib: &[(u32, u64)]) -> impl Future<Output = EngineResult<()>> + Send {
            self.inner.wake(free_mib)
        }

        fn evict(&self) -> impl Future<Output = EngineResult<()>> + Send {
            self.inner.evict()
        }

        fn sleep(&self, fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
            self.inner.sleep(fits)
        }

        fn wake_from_sleep(&self) -> impl Future<Output = EngineResult<()>> + Send {
            self.inner.wake_from_sleep()
        }

        fn vram(&self, reserve_mib: Option<u64>) -> impl Future<Output = EngineResult<()>> + Send {
            self.inner.vram(reserve_mib)
        }

        fn exited(&self) -> impl Future<Output = Exit> + Send {
            self.inner.exited()
        }

        fn generate(
            &self,
            _lease: Lease,
            _request: GenRequest,
        ) -> impl Future<Output = EngineResult<GenStream>> + Send {
            let reply = self.reply.clone();
            async move {
                match reply {
                    Reply::Late { after } => {
                        tokio::time::sleep(after).await;
                        Err(EngineError::Died {
                            note: "the engine never answered".to_string(),
                        })
                    }
                    other @ (Reply::Tokens(_)
                    | Reply::DoneUsage { .. }
                    | Reply::Error
                    | Reply::Refused { .. }
                    | Reply::Gone
                    | Reply::CountedGone { .. }
                    | Reply::Cancel(_)
                    | Reply::Quiet { .. }
                    | Reply::CancelDone { .. }
                    | Reply::TokensError(_)
                    | Reply::ErrorReleased(_)
                    | Reply::Silent(_)) => {
                        let (stream, mut producer) = channel();
                        tokio::spawn(async move {
                            decode(other, &mut producer).await;
                            producer.end();
                        });
                        Ok(stream)
                    }
                }
            }
        }

        fn capabilities(&self) -> Capabilities {
            self.inner.capabilities()
        }

        fn death_note(&self) -> Option<String> {
            self.inner.death_note()
        }

        fn weights_bytes(&self) -> Option<u64> {
            self.inner.weights_bytes()
        }

        fn launch_fingerprint(&self) -> String {
            self.inner.launch_fingerprint()
        }
    }

    /// One reply's events into the engine's half of the channel. The producer
    /// is borrowed exclusively: it is `!Sync` (IR-11b), and this borrow lives
    /// across the `Quiet` reply's sleep inside a spawned task.
    async fn decode(reply: Reply, producer: &mut Producer) {
        match reply {
            Reply::Tokens(tokens) => {
                for token in &tokens {
                    if !step(producer, token) {
                        return;
                    }
                }
                producer.done(FinishReason::Stop, Usage::default(), Timings::default());
            }
            Reply::DoneUsage { tokens, usage } => {
                for token in &tokens {
                    if !step(producer, token) {
                        return;
                    }
                }
                producer.done(FinishReason::Stop, usage, Timings::default());
            }
            Reply::Cancel(tokens) => {
                for token in &tokens {
                    if !step(producer, token) {
                        return;
                    }
                }
                producer.done(FinishReason::Cancel, Usage::default(), Timings::default());
            }
            Reply::CancelDone { tokens, usage, timings } => {
                for token in &tokens {
                    if !step(producer, token) {
                        return;
                    }
                }
                wait_for_stop(Arc::clone(producer.state())).await;
                producer.done(FinishReason::Stop, usage, timings);
            }
            Reply::TokensError(tokens) => {
                for token in &tokens {
                    if !step(producer, token) {
                        return;
                    }
                }
                producer.error(EngineError::Failed {
                    status: Some(500),
                    kind: "internal_error".to_string(),
                    message: "the engine failed the request".to_string(),
                });
            }
            Reply::ErrorReleased(tokens) => {
                for token in &tokens {
                    if !step(producer, token) {
                        return;
                    }
                }
                producer.error(EngineError::Failed {
                    status: Some(500),
                    kind: "internal_error".to_string(),
                    message: "the engine failed the request".to_string(),
                });
                producer.end();
                // The sender stays open past the `Error` and the release:
                // the adapter closes its channel only later, never before
                // the route has answered.
                std::future::pending::<()>().await;
            }
            Reply::Silent(tokens) => {
                for token in &tokens {
                    if !step(producer, token) {
                        return;
                    }
                }
                std::future::pending::<()>().await;
            }
            Reply::Error => {
                let _ = step(producer, "o");
                producer.error(EngineError::Failed {
                    status: Some(500),
                    kind: "internal_error".to_string(),
                    message: "the engine failed the request".to_string(),
                });
            }
            Reply::Refused { status, kind, message } => {
                let _ = step(producer, "o");
                producer.error(EngineError::Failed {
                    status: Some(status),
                    kind,
                    message,
                });
            }
            Reply::Gone => {
                let _ = step(producer, "o");
            }
            Reply::CountedGone { prompt_tokens } => {
                let _ = producer.counted(prompt_tokens);
                let _ = step(producer, "o");
            }
            Reply::Quiet { hold, tokens } => {
                // The count first: the driver waits for the prompt count before
                // a stream's headers go out and writes nothing while it waits
                // (`Format::primed`), so an engine that said nothing through that
                // wait would hold the headers and never reach the idle frame
                // this case reads. `FakeCount::Sent` is the fake's own version of
                // this step.
                let _ = producer.counted(1);
                tokio::time::sleep(hold).await;
                for token in &tokens {
                    if !step(producer, token) {
                        return;
                    }
                }
                producer.done(FinishReason::Stop, Usage::default(), Timings::default());
            }
            Reply::Late { .. } => {}
        }
    }

    /// One decoded step, `false` when the consumer is gone and the reply stops.
    fn step(producer: &Producer, token: &str) -> bool {
        producer.token(token).is_ok()
    }

    /// Wait for the consumer's stop - the cancel it asked for or the leaving
    /// of dropping the stream - the way `GenState` documents it: register the
    /// wait, then read the bits, then sleep. The state arrives as its own
    /// `Arc`: a `&Producer` is `!Send`-able across an await (the producer is
    /// `!Sync`).
    async fn wait_for_stop(state: Arc<flowtilla_engine::generate::GenState>) {
        loop {
            let mut stopped = std::pin::pin!(state.stopped_notify());
            stopped.as_mut().enable();
            if state.cancelled() || state.consumer_left() {
                return;
            }
            stopped.await;
        }
    }

    // The rig.

    /// One card of the machine the router's books read.
    fn snapshot() -> Snapshot {
        Snapshot {
            taken_at: std::time::Instant::now(),
            cards: vec![CardReading {
                nvml_index: 0,
                cuda_index: Some(0),
                total_mib: Some(24_576),
                free_mib: Some(20_000),
                processes: Some(Vec::new()),
            }],
            available_ram_mib: Some(65_536),
        }
    }

    /// A server of one: the router's actor over `backend`, started under the
    /// generation the books gave it, and the [`Shared`] the turn machinery
    /// takes.
    ///
    /// Built here because `crate::testing::TestServer` keeps its handle to
    /// itself, and a writer test needs a [`Format`] of its own on the real
    /// door: the route table is the integrator's and mounts no test route.
    async fn rig(backend: Arc<Scripted>, adjust: impl FnOnce(&mut ServerConfig)) -> (Shared, ModelId) {
        let mut setup = Setup::new(Config::default());
        let (model, replica, generation) = setup.resident(MODEL, 0, TEST_PID);
        let handle = setup.spawn(
            BTreeMap::from([(replica, Arc::clone(&backend) as Arc<dyn ReplicaBackend>)]),
            None,
            Hooks::logging(),
        );
        handle.hw(snapshot()).expect("the reading reaches the actor");
        let report: SpawnReport = Box::new(|_spawned: Spawned| {});
        backend
            .start_op(
                LaunchSpec::new(MODEL, format!("/packs/{MODEL}.basalt")),
                EngineGeneration(generation.0),
                report,
            )
            .await
            .expect("the engine stands up");
        let mut cfg = ServerConfig {
            control_wait: Duration::from_secs(5),
            ..ServerConfig::default()
        };
        adjust(&mut cfg);
        let startup = handle.startup();
        (
            Shared {
                handle,
                cfg: Arc::new(cfg),
                startup,
            },
            model,
        )
    }

    /// A rig whose engine answers `tokens` and then ends the reply with its own
    /// `Done(Cancel)` - the TM8 record test's engine: the history row's finish
    /// word for that ending is "cancel" (`basalt @ 0db0a4faa serve/service.py`
    /// 2275, 2557). `pub(super)`: the record test in `tests` drives it, and one
    /// source keeps the two rigs from cloning each other.
    pub(super) async fn cancel_rig(tokens: Vec<String>) -> (Shared, ModelId) {
        rig(Scripted::new(Reply::Cancel(tokens)), |_| {}).await
    }

    /// A rig whose engine reports the prompt's count and then its side goes
    /// away with no `Done` - the TM8 record test's engine for the no-`Done`
    /// prompt count. `pub(super)`: the record test in `tests` drives it.
    pub(super) async fn counted_gone_rig(prompt_tokens: u32) -> (Shared, ModelId) {
        rig(Scripted::new(Reply::CountedGone { prompt_tokens }), |_| {}).await
    }

    /// A rig whose engine answers one step and then fails the request with its
    /// own error - no `Done` and **no `Counted`**: the ending every production
    /// engine leaves a no-`Done` record at, the known difference from Python's
    /// `len(ids)` (`basalt @ 0db0a4faa serve/service.py` 2302). `pub(super)`:
    /// the record test in `tests` drives it.
    pub(super) async fn error_rig() -> (Shared, ModelId) {
        rig(Scripted::new(Reply::Error), |_| {}).await
    }

    /// A rig whose engine answers `tokens` and then ends with a `Done` carrying
    /// `usage` - the TM8 record test's engine for a with-`Done` prompt count
    /// that is not zero. `pub(super)`: the record test in `tests` drives it.
    pub(super) async fn done_usage_rig(tokens: Vec<String>, usage: Usage) -> (Shared, ModelId) {
        rig(Scripted::new(Reply::DoneUsage { tokens, usage }), |_| {}).await
    }

    /// A rig whose engine answers `tokens` and then waits for the consumer's
    /// stop to answer the `Done` the stop drains - the TM8 record test's
    /// engine for the trailing `Done` (`basalt @ 0db0a4faa serve/service.py`
    /// 2108). `pub(super)`: the record test in `tests` drives it.
    pub(super) async fn cancel_done_rig(tokens: Vec<String>, usage: Usage, timings: Timings) -> (Shared, ModelId) {
        rig(Scripted::new(Reply::CancelDone { tokens, usage, timings }), |_| {}).await
    }

    /// A rig whose engine answers `tokens` and then fails the request - the
    /// TM8 record test's engine for a mid-stream error. `pub(super)`: the
    /// record test in `tests` drives it.
    pub(super) async fn tokens_error_rig(tokens: Vec<String>) -> (Shared, ModelId) {
        rig(Scripted::new(Reply::TokensError(tokens)), |_| {}).await
    }

    /// A rig whose engine answers `tokens`, fails the request, releases it and
    /// keeps its event sender open - the TM8 r7 error-path test's engine: the
    /// route must answer the `Error` without waiting for a trailing `Done`
    /// this adapter never sends. `pub(super)`: the record test in `tests`
    /// drives it.
    pub(super) async fn error_released_rig(tokens: Vec<String>) -> (Shared, ModelId) {
        rig(Scripted::new(Reply::ErrorReleased(tokens)), |_| {}).await
    }

    /// A rig whose engine answers `tokens` and then never ends the reply, the
    /// stop ignored - the TM8 record test's wedged engine. `pub(super)`: the
    /// record test in `tests` drives it.
    pub(super) async fn silent_rig(tokens: Vec<String>) -> (Shared, ModelId) {
        rig(Scripted::new(Reply::Silent(tokens)), |_| {}).await
    }

    /// The RAM the room check refuses on: a need a previous start measured for
    /// the model, and a machine reading under the floor - `tests/refusals.rs`'s
    /// own figures, which are the Python's.
    const NEED_MIB: u64 = 60_000;
    const AVAILABLE_MIB: u64 = 1_000;

    /// One card of a machine with [`AVAILABLE_MIB`] available: under the floor
    /// the room check refuses on, so a load of a model whose need was measured
    /// is refused at once.
    fn starved() -> Snapshot {
        Snapshot {
            taken_at: std::time::Instant::now(),
            cards: vec![CardReading {
                nvml_index: 0,
                cuda_index: Some(0),
                total_mib: Some(16_384),
                free_mib: Some(12_000),
                processes: Some(Vec::new()),
            }],
            available_ram_mib: Some(AVAILABLE_MIB),
        }
    }

    /// A server of one **cold** model whose need a previous start measured, on a
    /// machine under the RAM floor: a generation for it is refused at the
    /// router's own load, which is the refusal `generate` answers - the one a
    /// collected request meets before any engine is asked.
    fn refusal_rig() -> (Shared, ModelId) {
        let mut setup = Setup::new(Config::default());
        let (model, replica) = setup.model(MODEL, 0, Vec::new());
        setup.measured_need(replica, NEED_MIB);
        let backend: Arc<dyn ReplicaBackend> = Arc::new(FakeBackend::builder(MODEL).build());
        let handle = setup.spawn(BTreeMap::from([(replica, backend)]), None, Hooks::logging());
        handle.hw(starved()).expect("the reading reaches the actor");
        let cfg = ServerConfig {
            models: vec![(model, MODEL.to_string())],
            card_count: 1,
            control_wait: Duration::from_secs(5),
            ..ServerConfig::default()
        };
        let startup = handle.startup();
        (
            Shared {
                handle,
                cfg: Arc::new(cfg),
                startup,
            },
            model,
        )
    }

    /// The request of one answer: the rig's model and the whole translation of
    /// a chat body. `pub(super)`: the TM8 record test below drives the same
    /// request through the rig of its own, and one source keeps the two from
    /// cloning each other.
    pub(super) fn ask(model: ModelId) -> Ask {
        let fields: serde_json::Map<String, Value> =
            serde_json::from_str(r#"{"model": "basalt", "messages": [{"role": "user", "content": "Hi"}]}"#)
                .expect("the body parses");
        Ask {
            model,
            prefix: String::new(),
            gen_request: chat_request(&fields, None, &ChatDefaults::default(), false)
                .expect("the translation takes it"),
            session: None,
            client_id: None,
            session_text: None,
            thinking: None,
            track_thinking: false,
            monitor_req: None,
            monitor: None,
        }
    }

    /// The body of an answer, whole.
    async fn body_of(response: Response) -> String {
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
            .await
            .expect("the body reads");
        String::from_utf8_lossy(&bytes).to_string()
    }

    // Round 4: the driver's primed wait and the collect arm.

    /// The hint as the shared table words it: the words of a death whose
    /// engine said nothing (the seam [`died`] reads).
    fn death_hint() -> String {
        engine_error_data(&EngineError::Died { note: String::new() }).map_or_else(String::new, |data| data.message)
    }

    /// The count's refusal is refused before the headers whatever the format's
    /// start table answers: Python re-raises a `ValueError` unconditionally out
    /// of `primed` (`serve/prompt.py` 154-157), so a format whose table would
    /// `Hold` one cannot turn the refusal back into a stream - the driver
    /// answers the error as data ([`wait_error_answer`],
    /// `serve/handler.py` 851-867).
    #[test]
    fn the_counts_refusal_is_refused_even_when_the_formats_table_holds_it() {
        for (what, error) in [
            (
                "the Basalt ERR line",
                EngineError::Failed {
                    status: None,
                    kind: "engine_error".to_string(),
                    message: "the engine failed this request".to_string(),
                },
            ),
            (
                "the count's overflow",
                EngineError::Failed {
                    status: Some(400),
                    kind: "context_length_exceeded".to_string(),
                    message: "the prompt is too large".to_string(),
                },
            ),
            (
                "a 5xx ERR",
                EngineError::Failed {
                    status: Some(500),
                    kind: "server_error".to_string(),
                    message: "cuda error".to_string(),
                },
            ),
        ] {
            assert!(raised_as_value_error(&error), "{what}: a ValueError by the table");
            let answer = wait_error_answer(&HoldingFormat, &error);
            let as_data = engine_error(&error);
            assert_eq!(
                answer.status, as_data.status,
                "{what}: refused at the error's own status"
            );
            assert_eq!(answer.kind, as_data.kind, "{what}: the error's own type");
            assert_eq!(answer.message, as_data.message, "{what}: the error's own words");
        }
    }

    /// A collected answer the engine left with a death is worded by `died`:
    /// the hint behind the engine's sentence while the router runs, and the
    /// sentence **bare** while it stops (`serve/handler.py` 449-451) - the
    /// same rule the stream's writers and `cut` already apply. The shared
    /// table's death arms (`Start`, `Died`, `TimedOut`) arrive hinted through
    /// `engine_error`, and the collect arm drops it (`Read::Failed`).
    #[test]
    fn a_collected_death_drops_the_hint_while_the_router_stops() {
        let hint = death_hint();
        assert!(!hint.is_empty(), "the table's death arms carry the hint");
        for (what, error) in [
            (
                "EngineDied",
                EngineError::Died {
                    note: "exit status 1".to_string(),
                },
            ),
            ("EngineStartError", EngineError::Start("no READY".to_string())),
            (
                "EngineSilent",
                EngineError::TimedOut {
                    op: "generate",
                    after_s: 30,
                },
            ),
        ] {
            for (stopping, wants_hint) in [(false, true), (true, false)] {
                let mut writer = EventFormat.writer(Meta {
                    id: "answer-1".to_string(),
                    model: MODEL.to_string(),
                    created: 1_700_000_000,
                });
                let (status, body) =
                    collected_answer(&EventFormat, writer.as_mut(), Read::Failed(error.clone()), stopping);
                assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{what}: a death is a 503");
                assert_eq!(
                    body.contains(hint.as_str()),
                    wants_hint,
                    "{what}: the hint {} while stopping: {body}",
                    if wants_hint { "stands" } else { "is off" }
                );
            }
        }
        // A non-death's words are nobody to strip: the `Failed` stays as the
        // table words it and the `Stuck` keeps its own sentence, hinted or not
        // it never was.
        for error in [
            EngineError::Failed {
                status: Some(500),
                kind: "server_error".to_string(),
                message: "cuda error".to_string(),
            },
            EngineError::Stuck { pid: 7 },
        ] {
            for stopping in [false, true] {
                let mut writer = EventFormat.writer(Meta {
                    id: "answer-1".to_string(),
                    model: MODEL.to_string(),
                    created: 1_700_000_000,
                });
                let (_, body) = collected_answer(&EventFormat, writer.as_mut(), Read::Failed(error.clone()), stopping);
                assert!(
                    !body.contains(hint.as_str()),
                    "{error}: never a death, never the hint: {body}"
                );
            }
        }
    }

    /// A table that wants to hold the generation's start: what the driver's
    /// seam for the count's refusal must answer with a refusal anyway.
    struct HoldingFormat;

    impl Format for HoldingFormat {
        fn id(&self, turn: TurnId) -> String {
            format!("holding-{}", turn.0)
        }

        fn writer(&self, meta: Meta) -> Box<dyn AnswerWriter> {
            EventFormat.writer(meta)
        }

        fn error_body(&self, status: StatusCode, kind: &str, message: &str) -> String {
            EventFormat.error_body(status, kind, message)
        }

        fn route(&self) -> &'static str {
            "holding"
        }

        /// Holds every start error - including the `ValueError`s Python
        /// re-raises, which is the point of the seam.
        fn start_error(&self, _error: &EngineError) -> StartError {
            StartError::Hold
        }

        fn path(&self) -> &'static str {
            "/holding"
        }
    }

    // The format of another API.

    /// The writer test's format: frames of an API that is not `OpenAI`'s, so
    /// every byte that reaches the client is a writer's and the driver's.
    struct EventFormat;

    impl Format for EventFormat {
        fn id(&self, turn: TurnId) -> String {
            format!("answer-{}", turn.0)
        }

        fn writer(&self, meta: Meta) -> Box<dyn AnswerWriter> {
            Box::new(EventAnswer {
                seq: 0,
                meta,
                text: String::new(),
                seeded: false,
            })
        }

        /// An error body of this API's own, and not `OpenAI`'s: what a refusal
        /// is answered with proves which format wrote it.
        fn error_body(&self, _status: StatusCode, kind: &str, message: &str) -> String {
            format!("{{\"type\":\"error\",\"error\":{{\"type\":\"{kind}\",\"message\":\"{message}\"}}}}")
        }

        /// The route this test format answers, named the way [`confused_sentence`]
        /// names it.
        fn route(&self) -> &'static str {
            "events"
        }

        fn path(&self) -> &'static str {
            "/events"
        }
    }

    /// One answer's writer: an `event:` line over its own `data:`, a counter
    /// that moves once per frame of this answer alone, **no terminator at
    /// all**, and an idle event every 50 ms.
    struct EventAnswer {
        /// This answer's counter: the proof that the state is its own.
        seq: usize,
        /// What the answer names itself with.
        meta: Meta,
        /// The text collected so far, for [`AnswerWriter::collected`].
        text: String,
        /// The state [`AnswerWriter::opening`] seeds, which
        /// [`AnswerWriter::failed`] reports: the proof of whether the driver ever
        /// asked this writer for an opening.
        seeded: bool,
    }

    impl EventAnswer {
        /// One frame of this API, with the answer's counter in it.
        fn frame(&mut self, event: &str, data: &str) -> String {
            self.seq += 1;
            format!("event: {event}\ndata: {{\"n\":{},\"d\":{data}}}\n\n", self.seq)
        }
    }

    impl AnswerWriter for EventAnswer {
        fn opening(&mut self) -> Vec<String> {
            self.seeded = true;
            vec![self.frame("open", &format!("{{\"id\":\"{}\"}}", self.meta.id))]
        }

        fn delta(&mut self, delta: &Delta) -> Vec<String> {
            self.text.push_str(&delta.content);
            vec![self.frame("delta", &format!("{{\"bytes\":{}}}", delta.content.len()))]
        }

        fn finish(&mut self, end: &End) -> Vec<String> {
            vec![self.frame(
                "done",
                &format!("{{\"stop\":{}}}", end.finish_reason == FinishReason::Stop),
            )]
        }

        fn failed(&mut self, error: &Error) -> Vec<String> {
            // The frame carries `seeded` beside the counter: what
            // [`AnswerWriter::opening`] left behind, reported by the one method
            // that may be asked without it ever having run.
            self.seq += 1;
            vec![format!(
                "event: error\ndata: {{\"n\":{},\"seeded\":{},\"d\":{{\"type\":\"error\",\"error\":{{\"type\":\"{}\",\"message\":\"{}\"}}}}}}\n\n",
                self.seq, self.seeded, error.kind, error.message
            )]
        }

        fn idle(&mut self) -> String {
            self.seq += 1;
            format!("event: ping\ndata: {{\"n\":{}}}\n\n", self.seq)
        }

        fn idle_every(&self) -> Duration {
            Duration::from_millis(50)
        }

        fn collected(&mut self) -> String {
            format!("{{\"text\":\"{}\"}}", self.text)
        }
    }

    // The tests.

    /// The frames go out byte for byte: an `event:` line over its own `data:`,
    /// nothing prefixed onto them, no `[DONE]` - this API has no terminator -
    /// and one counter moving once per frame of this answer.
    #[tokio::test]
    async fn the_frames_go_out_byte_for_byte() {
        let backend = Scripted::new(Reply::Tokens(vec!["a".to_string(), "b".to_string()]));
        let (shared, model) = rig(backend, |_| {}).await;
        let response = sse_response(shared, ask(model), Arc::new(EventFormat)).await;
        assert_eq!(
            response
                .headers()
                .get(axum::http::header::CONTENT_TYPE)
                .and_then(|value| value.to_str().ok()),
            Some("text/event-stream"),
            "a stream answers SSE"
        );
        let body = body_of(response).await;
        let frames: Vec<&str> = body.split("\n\n").filter(|frame| !frame.is_empty()).collect();
        assert_eq!(frames.len(), 4, "the opening, two steps and the finish: {body:?}");
        for (index, frame) in frames.iter().enumerate() {
            assert!(
                frame.starts_with("event: "),
                "frame {index} went out as its writer made it: {frame:?}"
            );
            assert!(
                frame.contains(&format!("\"n\":{}", index + 1)),
                "frame {index} carries this answer's counter: {frame:?}"
            );
        }
        assert!(!body.contains("[DONE]"), "this API has no terminator: {body:?}");
        assert!(
            !body.contains("data: event:"),
            "no `data: ` was prefixed onto a frame: {body:?}"
        );
    }

    /// Two answers at once over one format: each carries its own counter from
    /// one, so the driver made one writer per answer and shares none.
    #[tokio::test]
    async fn two_concurrent_answers_have_independent_counters() {
        let first = Scripted::new(Reply::Tokens(vec!["a".to_string(), "b".to_string()]));
        let second = Scripted::new(Reply::Tokens(vec!["c".to_string()]));
        let (shared_a, model_a) = rig(first, |_| {}).await;
        let (shared_b, model_b) = rig(second, |_| {}).await;
        let format: Arc<dyn Format> = Arc::new(EventFormat);
        let (a, b) = tokio::join!(
            sse_response(shared_a, ask(model_a), Arc::clone(&format)),
            sse_response(shared_b, ask(model_b), format),
        );
        let (one, two) = tokio::join!(body_of(a), body_of(b));
        for (name, body, frames) in [("first", &one, 4usize), ("second", &two, 3)] {
            let seen: Vec<&str> = body.split("\n\n").filter(|frame| !frame.is_empty()).collect();
            assert_eq!(seen.len(), frames, "the {name} answer's frames: {body:?}");
            for (index, frame) in seen.iter().enumerate() {
                assert!(
                    frame.contains(&format!("\"n\":{}", index + 1)),
                    "the {name} answer's counter starts at one and moves once per frame: {body:?}"
                );
            }
        }
    }

    /// A quiet engine gets the format's idle event: `event: ping` every
    /// `idle_every`, and the reply goes on after it.
    ///
    /// The engine counts its prompt before it goes quiet, which is where a real
    /// engine counts it: while a stream is inside the driver's `primed` wait for
    /// that count nothing is written at all (`Format::primed`), so the quiet this
    /// case measures runs from the headers out and not from the grant.
    #[tokio::test]
    async fn the_idle_frame_goes_out_on_a_quiet_engine() {
        let backend = Scripted::new(Reply::Quiet {
            hold: Duration::from_millis(130),
            tokens: vec!["a".to_string()],
        });
        let (shared, model) = rig(backend, |_| {}).await;
        let response = sse_response(shared, ask(model), Arc::new(EventFormat)).await;
        let body = body_of(response).await;
        let pings = body.matches("event: ping\n").count();
        assert!(pings >= 2, "the quiet engine got its idle events: {body:?}");
        assert!(body.contains("event: done\n"), "the reply went on: {body:?}");
    }

    /// An engine error mid-stream gives [`AnswerWriter::failed`]'s frames: the
    /// error in **this API's own shape**, which the writer builds out of the
    /// status, the `type` and the message the driver handed it as data - the
    /// engine's own `type` and message here, not a rendered body - and no
    /// terminator, because this API has none.
    #[tokio::test]
    async fn an_engine_error_mid_stream_gives_the_failed_frames() {
        let backend = Scripted::new(Reply::Refused {
            status: 400,
            kind: "invalid_request_error".to_string(),
            message: "the engine refused this request".to_string(),
        });
        let (shared, model) = rig(backend, |_| {}).await;
        let response = sse_response(shared, ask(model), Arc::new(EventFormat)).await;
        let body = body_of(response).await;
        assert!(
            body.contains("event: error\n"),
            "the failure rode the stream in the format's own frame: {body:?}"
        );
        assert!(
            body.contains(
                "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"the engine refused this request\"}}"
            ),
            "the writer built its own error frame out of the error as data - the engine's own type and message, and not a body rendered as OpenAI's: {body:?}"
        );
        assert!(!body.contains("[DONE]"), "this API has no terminator: {body:?}");
    }

    /// A collected engine error is answered with this format's
    /// [`Format::error_body`] and the status `flowtilla-api`'s mapping gives the
    /// error: the engine's own error kept as data and rendered by the format,
    /// and not `OpenAI`'s body. A live engine's own 4xx keeps its status and its
    /// `type`; every other `Failed` is a 500 `server_error` (basalt @ 0db0a4faa
    /// serve/handler.py 852-856).
    #[tokio::test]
    async fn a_collected_engine_error_answers_in_this_formats_error_body() {
        for (reply, status, kind) in [
            (
                Reply::Refused {
                    status: 400,
                    kind: "invalid_request_error".to_string(),
                    message: "the engine refused this request".to_string(),
                },
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
            ),
            // basalt @ 0db0a4faa serve/handler.py 852-856: 500 `server_error`.
            (Reply::Error, StatusCode::INTERNAL_SERVER_ERROR, "server_error"),
        ] {
            let backend = Scripted::new(reply);
            let (shared, model) = rig(backend, |_| {}).await;
            let (answer, guard) = generate(&shared, ask(model), &EventFormat)
                .await
                .expect("the generation was granted");
            let response = collect_response(answer, guard, &EventFormat).await;
            assert_eq!(
                response.status(),
                status,
                "the mapping's status is part of the error: {kind}"
            );
            assert_eq!(
                body_of(response).await,
                format!(
                    "{{\"type\":\"error\",\"error\":{{\"type\":\"{kind}\",\"message\":\"the engine {}\"}}}}",
                    if kind == "invalid_request_error" {
                        "refused this request"
                    } else {
                        "failed the request"
                    }
                ),
                "the collected error is this format's error body and not OpenAI's"
            );
        }
    }

    /// A collected refusal is this format's [`Format::error_body`] too: the
    /// request the engine never took is answered as a 503 carrying the format's
    /// own body, and the router's own refusal - an `Outcome` - is the same once
    /// [`outcome_error_data`] has kept it as data.
    #[tokio::test]
    async fn a_collected_refusal_answers_in_this_formats_error_body() {
        let backend = Scripted::new(Reply::Late {
            after: Duration::from_secs(30),
        });
        let (shared, model) = rig(backend, |cfg| {
            cfg.control_wait = Duration::from_millis(50);
        })
        .await;
        let Err(response) = generate(&shared, ask(model), &EventFormat).await else {
            panic!("the engine call ran out its bound, so there is no answer")
        };
        assert_eq!(
            response.status(),
            StatusCode::SERVICE_UNAVAILABLE,
            "the refusal keeps its status"
        );
        assert_eq!(
            body_of(response).await,
            "{\"type\":\"error\",\"error\":{\"type\":\"server_error\",\"message\":\"the engine did not answer within its bound\"}}",
            "the collected refusal is the format's own error body"
        );

        // The router's own refusal, as data: an `Outcome` a format renders.
        let busy = Error::from_data(
            outcome_error_data(&Outcome::ModelBusy {
                message: "the model is busy".to_string(),
            }),
            Cause::Refused(RefusalCause::ModelBusy),
        );
        assert_eq!(busy.status, StatusCode::CONFLICT, "a busy model is a 409");
        assert_eq!(
            busy.render(&EventFormat),
            "{\"type\":\"error\",\"error\":{\"type\":\"model_busy\",\"message\":\"the model is busy\"}}",
            "the router's refusal is this format's error body and not OpenAI's"
        );
    }

    /// A refusal the **router** answers - the room check refusing a cold model's
    /// load - reaches a collected request as this format's [`Format::error_body`]
    /// and the `Outcome`'s own status and `Retry-After`, and not as `OpenAI`'s:
    /// `generate` builds the error as data and lets the format render it.
    #[tokio::test]
    async fn a_refusal_of_the_router_answers_in_this_formats_error_body() {
        let (shared, model) = refusal_rig();
        let Err(response) = generate(&shared, ask(model), &EventFormat).await else {
            panic!("the router refuses a cold model on a machine under the floor");
        };
        assert_eq!(
            response.status(),
            StatusCode::SERVICE_UNAVAILABLE,
            "a RAM refusal is a 503"
        );
        assert_eq!(
            response
                .headers()
                .get(axum::http::header::RETRY_AFTER)
                .and_then(|value| value.to_str().ok()),
            Some("5"),
            "the RAM refusal asks for a retry (rule R4.10)"
        );
        assert_eq!(
            body_of(response).await,
            format!(
                "{{\"type\":\"error\",\"error\":{{\"type\":\"server_error\",\"message\":\"{MODEL} did not load: {MODEL} needs {NEED_MIB} MiB of RAM, {AVAILABLE_MIB} MiB available (floor {RAM_FLOOR_DEFAULT_MIB} MiB): not loaded\"}}}}"
            ),
            "the refusal is this format's error body and not OpenAI's"
        );
    }

    /// A refusal that lands **after** the headers went out reaches
    /// [`AnswerWriter::failed`] without [`AnswerWriter::opening`] ever having
    /// run: the queue's beat is short enough to commit the headers, and the
    /// engine call runs out its bound after it, so the grant is refused with the
    /// stream already open.
    ///
    /// The writer's `opening` seeds a flag and its `failed` reports the flag
    /// beside the counter, so the frame says whether the driver asked for an
    /// opening - and the stream carries no `event: open` frame to go with it.
    /// That is the port's own behaviour and not a choice of this trait: the Rust
    /// this replaced wrote `data: {body}` then `data: [DONE]` and nothing before
    /// them, and `serve/handler.py` 1078-1083 is the error frame and the
    /// terminator with no opening between.
    #[tokio::test]
    async fn a_refusal_after_the_headers_reaches_failed_without_opening() {
        let backend = Scripted::new(Reply::Late {
            after: Duration::from_secs(30),
        });
        let (shared, model) = rig(backend, |cfg| {
            // The beat commits the headers, and the engine call runs out its
            // bound well after it: the refusal lands mid-stream.
            cfg.queue_beat = Duration::from_millis(50);
            cfg.control_wait = Duration::from_millis(300);
        })
        .await;
        let response = sse_response(shared, ask(model), Arc::new(EventFormat)).await;
        assert_eq!(
            response.status(),
            StatusCode::OK,
            "the headers went out on the beat, so the answer is a stream"
        );
        let body = body_of(response).await;
        assert!(body.contains("event: error\n"), "the refusal rode the stream: {body:?}");
        assert!(
            body.contains("\"seeded\":false"),
            "the writer's opening never ran, so the state it seeds is not there: {body:?}"
        );
        assert!(
            !body.contains("event: open\n"),
            "no opening frame went out for a refusal: {body:?}"
        );
    }

    /// The `OpenAI` writers' quiet beat, pinned where it lives: the comment is
    /// `: keep-alive` and its blank line, written verbatim, and the interval is
    /// [`KEEPALIVE_S`] - 10 s, the Python's `KEEPALIVE_S` (`serve/service.py` 73)
    /// and a constant in the code this port replaced, which had no knob for it.
    ///
    /// So no snapshot case shortens the interval: the pump's timer is pinned here
    /// and by [`the_idle_frame_goes_out_on_a_quiet_engine`], which drives the
    /// pump's own `sleep_until(written + idle_every)` at the writer's 50 ms and
    /// compares the bytes. `tests/chat.rs`'s
    /// `a_stream_survives_engine_silence_and_gets_keep_alives` drives the real
    /// 10 s under a paused clock and pins the same comment on the chat route.
    #[test]
    fn the_openai_quiet_beat_is_the_python_s_comment_on_the_python_s_interval() {
        assert_eq!(KEEP_ALIVE, ": keep-alive\n\n", "the comment and its blank line");
        assert_eq!(openai_idle(), KEEP_ALIVE, "the writer sends it verbatim");
        assert_eq!(KEEPALIVE_S, Duration::from_secs(10), "the Python's figure");
    }

    /// Every format names its own route, and [`confused_sentence`] names it: the
    /// sentence a `Reply` no route asked for carries says which route was asked.
    ///
    /// `ChatFormat` and `CompletionsFormat` are private to their own modules and
    /// the sentence's path is unreachable from a test - the router answers a
    /// `Join` with `Granted`, `Failed` or `Error`, never with another command's
    /// shape - so this pins the seam and the composition, and the two `OpenAI`
    /// names are reported as untestable rather than asserted here.
    #[test]
    fn every_format_names_the_route_a_confused_reply_carries() {
        assert_eq!(EventFormat.route(), "events");
        assert_eq!(
            confused_sentence(EventFormat.route(), &flowtilla_router::api::Reply::Stopped,),
            "the router answered stopped to a events"
        );
    }

    /// A collected answer is [`AnswerWriter::collected`]'s string, and the two
    /// refusals of a read that did not end whole are this format's
    /// [`Format::error_body`] and not `OpenAI`'s.
    #[tokio::test]
    async fn a_collected_answer_is_the_writers_collected_and_its_refusals_are_its_error_body() {
        let backend = Scripted::new(Reply::Tokens(vec!["a".to_string(), "b".to_string()]));
        let (shared, model) = rig(backend, |_| {}).await;
        let (answer, guard) = generate(&shared, ask(model), &EventFormat)
            .await
            .expect("the generation was granted");
        let response = collect_response(answer, guard, &EventFormat).await;
        assert_eq!(response.status(), StatusCode::OK, "a whole reply is a 200");
        assert_eq!(
            body_of(response).await,
            "{\"text\":\"ab\"}",
            "the body is the writer's own"
        );

        for (reply, message) in [
            // The engine side going away is a death, so `_died` words it with the
            // restart hint while the router runs ([`cut`]'s `death`); the engine
            // cancelling the reply is not one, and its sentence stays bare.
            (
                Reply::Gone,
                "the engine ended the reply without reporting its end; the next request restarts it",
            ),
            (
                Reply::Cancel(vec!["a".to_string()]),
                "the engine cancelled the request before the reply ended",
            ),
        ] {
            let backend = Scripted::new(reply);
            let (shared, model) = rig(backend, |_| {}).await;
            let (answer, guard) = generate(&shared, ask(model), &EventFormat)
                .await
                .expect("the generation was granted");
            let response = collect_response(answer, guard, &EventFormat).await;
            assert_eq!(
                response.status(),
                StatusCode::SERVICE_UNAVAILABLE,
                "a cut reply is not a 200: {message}"
            );
            assert_eq!(
                body_of(response).await,
                format!("{{\"type\":\"error\",\"error\":{{\"type\":\"server_error\",\"message\":\"{message}\"}}}}"),
                "the refusal is this format's error body"
            );
        }
    }

    /// The collect's death, worded by `_died` (basalt @ 0db0a4faa,
    /// serve/handler.py 449-451): the restart hint while the router runs, the
    /// bare `str(e)` while it stops, the hint written once either way - and a
    /// cancelled reply is not a death, so it is never hinted.
    ///
    /// `tests/turn_ld0b_died_hint.rs` drives the running router's arms over
    /// HTTP; the stopping arm lives here, because `TestServer` keeps its router
    /// handle to itself and a router asked to stop publishes the flag as it
    /// drains, so a wire case would race the collect's answer against the stop
    /// it is meant to be inside. `stopping` is the one bool [`cut`] reads.
    #[test]
    fn a_collected_death_is_worded_by_the_router_stopping() {
        // The hint's own figure, as Python writes it (`_died`), and as
        // `flowtilla-api`'s death arm carries it.
        let hint = died("", false);
        assert_eq!(hint, "; the next request restarts it", "`_died`'s hint");
        let streamed = engine_error(&EngineError::Died {
            note: LOST_REPLY.to_string(),
        });
        assert_eq!(
            died(LOST_REPLY, false),
            streamed.message,
            "the collect words its death exactly as the stream words the same death"
        );
        assert_eq!(
            died(LOST_REPLY, true),
            LOST_REPLY,
            "a stopping router answers the bare `str(e)`"
        );
        let hinted = died(LOST_REPLY, false);
        assert_eq!(died(&hinted, false), hinted, "the hint is written once");
        assert_eq!(
            died(&hinted, true),
            LOST_REPLY,
            "and a stopping router takes it off again"
        );

        for (death, message, stopping, want) in [
            (true, LOST_REPLY, false, format!("{LOST_REPLY}{hint}").as_str()),
            (true, LOST_REPLY, true, LOST_REPLY),
            (false, CANCELLED_REPLY, false, CANCELLED_REPLY),
            (false, CANCELLED_REPLY, true, CANCELLED_REPLY),
        ] {
            let (status, body) = cut(&EventFormat, message, death, stopping);
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "a cut reply is a 503");
            assert_eq!(
                body,
                format!("{{\"type\":\"error\",\"error\":{{\"type\":\"server_error\",\"message\":\"{want}\"}}}}"),
                "death {death}, stopping {stopping}"
            );
        }
    }

    /// The primed wait's own rule: which engine error Python raises as a
    /// `ValueError`, which `primed` therefore re-raises before the headers, and
    /// which it holds to raise inside the replay (`basalt @ 0db0a4faa,
    /// serve/prompt.py` 154-160, `serve/engine/errors.py` 24-78). Every variant
    /// of [`EngineError`] stands in the table, so a new one has to be placed
    /// here before the driver can be asked what it does with it.
    #[test]
    fn only_a_value_error_is_re_raised_before_the_headers() {
        for (name, error, value_error) in [
            ("EngineStartError", EngineError::Start("no READY".to_string()), false),
            (
                "EngineDied",
                EngineError::Died {
                    note: "exit status 1".to_string(),
                },
                false,
            ),
            (
                "EngineSilent",
                EngineError::TimedOut {
                    op: "generate",
                    after_s: 30,
                },
                false,
            ),
            ("EngineStuck", EngineError::Stuck { pid: 7 }, false),
            (
                "WakeBlocked",
                EngineError::WakeBlocked {
                    short: vec![ShortCard {
                        card: 0,
                        need_mib: 1000,
                        free_mib: 1,
                        holders: vec![],
                    }],
                },
                false,
            ),
            ("GpuBusy", EngineError::Busy, false),
            ("GpuBusy (asleep)", EngineError::Asleep, false),
            (
                "no exception (`Service.sleep`'s answer)",
                EngineError::Unsupported("sleep"),
                false,
            ),
            (
                "EngineStarting/GpuBusy/ModelUnavailable (the child's 503)",
                EngineError::Failed {
                    status: Some(503),
                    kind: "server_error".to_string(),
                    message: "loading".to_string(),
                },
                false,
            ),
            (
                "request_err's ValueError (the engine's 4xx)",
                EngineError::Failed {
                    status: Some(400),
                    kind: "invalid_request_error".to_string(),
                    message: "the prompt is too large".to_string(),
                },
                true,
            ),
            (
                "ContextOverflow (a `ValueError`, prompt.py 17)",
                EngineError::ContextOverflow {
                    prompt: 5200,
                    context: 4096,
                    max_new: None,
                    message: "request exceeds the context window".to_string(),
                },
                true,
            ),
            (
                "EngineError (a DONE with no answer)",
                EngineError::Failed {
                    status: Some(500),
                    kind: "server_error".to_string(),
                    message: "the engine answered nothing".to_string(),
                },
                true,
            ),
            (
                "EngineError (the Basalt ERR line)",
                EngineError::Failed {
                    status: None,
                    kind: "engine_error".to_string(),
                    message: "the prompt is over the context".to_string(),
                },
                true,
            ),
            (
                "EngineDied (the generic child's broken transport)",
                EngineError::Failed {
                    status: None,
                    kind: "transport".to_string(),
                    message: "connection refused".to_string(),
                },
                false,
            ),
            (
                "EngineDied (the generic child's broken stream)",
                EngineError::Failed {
                    status: None,
                    kind: "stream".to_string(),
                    message: "the stream ended early".to_string(),
                },
                false,
            ),
            (
                "EngineDied (a generic child control call)",
                EngineError::Failed {
                    status: None,
                    kind: "sleep".to_string(),
                    message: "the connection broke".to_string(),
                },
                false,
            ),
        ] {
            assert_eq!(
                raised_as_value_error(&error),
                value_error,
                "{name}: `primed` {} it before the headers",
                if value_error { "re-raises" } else { "holds" }
            );
        }
    }

    /// The status-less kinds `flowtilla-engine` raises are the engine's
    /// exceptions that are not a `ValueError`, and every one of them holds:
    /// [`ENGINE_ERROR_KIND`] is the only kind the count's re-raise covers
    /// (`serve/prompt.py` 154-157). `some_new_kind` is the future: a kind
    /// nobody listed here is held, never re-raised. The 400 group lists the
    /// sites that carry the request fault's own status and so stand outside
    /// the status-less question; a re-raised `request_err` `ValueError`
    /// (`serve/engine/process.py` 200-209, `serve/handler.py` 863-867).
    #[test]
    fn the_engine_error_kind_is_the_only_status_none_value_error() {
        // Every site in the engine crate that raises a `Failed`, named by
        // its status and kind; a new site must join this table.
        let cases = [
            // Status-less kinds: the generic child's broken connections and
            // control calls - all held.
            (None, ENGINE_ERROR_KIND, true), // session_map.rs 180 and 248, sleep.rs 268
            (None, "transport", false),      // openai_child/stream.rs 846
            (None, "stream", false),         // openai_child/stream.rs 75 and 226
            (None, "slots", false),          // openai_child/probe.rs 248, metrics.rs 205
            (None, "metrics", false),        // openai_child/probe.rs 262
            (None, "sleep", false),          // openai_child/probe.rs 284, backend.rs 716
            (None, "wake", false),           // openai_child/probe.rs 293
            (None, "unload", false),         // openai_child/backend.rs 1068, basalt owner_send.rs 163
            (None, "some_new_kind", false),  // a kind added after this table: held
            // The request's own faults, 400 from the start: the schema that
            // does not parse and the tool named but not offered.
            (Some(400), "invalid_request_error", true), // openai_child/stream.rs 674 and 765
        ];
        for (status, kind, value_error) in cases {
            let error = EngineError::Failed {
                status,
                kind: kind.to_string(),
                message: "the engine failed this request".to_string(),
            };
            assert_eq!(
                raised_as_value_error(&error),
                value_error,
                "{status:?} {kind}: `primed` {} it before the headers",
                if value_error { "re-raises" } else { "holds" }
            );
        }
    }

    /// A refusal before any header went out is this format's
    /// [`Format::error_body`]: the engine call runs out its bound, and the
    /// answer is a 503 carrying the format's own body and not `OpenAI`'s.
    #[tokio::test]
    async fn a_pre_header_refusal_answers_with_this_formats_error_body() {
        let backend = Scripted::new(Reply::Late {
            after: Duration::from_secs(30),
        });
        let (shared, model) = rig(backend, |cfg| {
            cfg.control_wait = Duration::from_millis(50);
        })
        .await;
        let response = sse_response(shared, ask(model), Arc::new(EventFormat)).await;
        assert_eq!(
            response.status(),
            StatusCode::SERVICE_UNAVAILABLE,
            "the refusal keeps its status"
        );
        assert_ne!(
            response
                .headers()
                .get(axum::http::header::CONTENT_TYPE)
                .and_then(|value| value.to_str().ok()),
            Some("text/event-stream"),
            "no SSE headers went out for a refused stream"
        );
        let response_body = body_of(response).await;
        assert!(
            !response_body.starts_with("data: "),
            "a refusal before the headers is a body and not a frame of a stream: {response_body:?}"
        );
        assert_eq!(
            response_body,
            "{\"type\":\"error\",\"error\":{\"type\":\"server_error\",\"message\":\"the engine did not answer within its bound\"}}",
            "the refusal is the format's own error body"
        );
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::too_many_lines)]
mod tests {
    use super::*;
    use futures_util::{stream, StreamExt};

    /// Python's `tokens_known` (`basalt @ 0db0a4faa, serve/prompt.py` 136-162):
    /// `primed` waits for the count of a prompt the engine has to render, and a
    /// prompt that is not text is counted by the client that sent it - so an ids
    /// prompt needs no wait and the other two do.
    #[test]
    fn a_prompt_that_is_not_text_needs_no_count_wait() {
        assert!(
            waits_for_count(&Prompt::Text("Hi".to_string())),
            "a text prompt is the engine's to count"
        );
        assert!(
            waits_for_count(&Prompt::Messages(Vec::new())),
            "a conversation is the engine's to render and count"
        );
        assert!(
            !waits_for_count(&Prompt::Tokens(vec![1, 2, 3])),
            "an ids prompt is already counted"
        );
    }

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

    /// The `RouterError` of a command that never reached the actor's door is
    /// the [`RefusalCause::Other`] refusal - the server's own machinery, no
    /// Python exception behind it - and not the [`RefusalCause::GpuBusy`] the
    /// model's `_nowhere` raises (a `Reply::Failed` the router answered, handled
    /// by [`refusal_cause`]). Every variant is named and mapped here, so a new
    /// one fails this test until it is decided.
    #[test]
    fn a_router_error_that_never_reached_the_actor_is_the_other_refusal() {
        for error in [RouterError::Busy, RouterError::Closed, RouterError::StopTimedOut] {
            assert_eq!(
                router_error_cause(error),
                RefusalCause::Other,
                "{error:?} is the server's own machinery, not a Python exception"
            );
        }
    }

    // --- TM8: the route fills the summary from what it already holds --------

    use crate::routes::app;
    use flowtilla_router::api::Views;
    use tower::ServiceExt;

    /// The record test's rig: a one-model server over the fake engine (the
    /// `writer_tests` rig's pattern, with the fake's own `generate` - its
    /// `Done` carries the usage counts the record reports).
    async fn record_rig(tokens: Vec<String>) -> (Shared, ModelId) {
        use std::collections::BTreeMap;

        use flowtilla_engine::backend::{Generation as EngineGeneration, LaunchSpec, SpawnReport, Spawned};
        use flowtilla_engine::fake::FakeBackend;
        use flowtilla_hw::hardware::{CardReading, Snapshot};
        use flowtilla_router::api::{Config, Hooks, ReplicaBackend, Setup};

        let backend: Arc<FakeBackend> = Arc::new(FakeBackend::builder("basalt").reply(tokens).build());
        let mut setup = Setup::new(Config::default());
        let (model, replica, generation) = setup.resident("basalt", 0, 10_000);
        let handle = setup.spawn(
            BTreeMap::from([(replica, Arc::clone(&backend) as Arc<dyn ReplicaBackend>)]),
            None,
            Hooks::logging(),
        );
        let snapshot = Snapshot {
            taken_at: std::time::Instant::now(),
            cards: vec![CardReading {
                nvml_index: 0,
                cuda_index: Some(0),
                total_mib: Some(24_576),
                free_mib: Some(20_000),
                processes: Some(Vec::new()),
            }],
            available_ram_mib: Some(65_536),
        };
        handle.hw(snapshot).expect("the reading reaches the actor");
        let report: SpawnReport = Box::new(|_spawned: Spawned| {});
        backend
            .start_op(
                LaunchSpec::new("basalt", "/packs/basalt.basalt"),
                EngineGeneration(generation.0),
                report,
            )
            .await
            .expect("the engine stands up");
        let cfg = ServerConfig {
            control_wait: Duration::from_secs(5),
            ..ServerConfig::default()
        };
        let startup = handle.startup();
        let shared = Shared {
            handle,
            cfg: Arc::new(cfg),
            startup,
        };
        (shared, model)
    }

    /// The record test's format: `route()` is the API's word ("chat
    /// completions", what chat.rs's `ChatFormat::route` returns) and `path()`
    /// is the row's normalized path (`/v1/chat/completions`, the way the Python
    /// names it in the row's `path` key); it writes no frames - the test reads
    /// the stream through and asserts on the record the request leaves.
    struct RecordFormat {
        /// Whether the writer hands one frame per Delta back: the tests that
        /// leave the stream mid-reply read the Delta's frame to know the
        /// route read the Delta, and [`RecordFormat::telling`] is that
        /// writer; [`RecordFormat::quiet`] is the record tests' silent one.
        tell_deltas: bool,
    }

    impl RecordFormat {
        /// The silent record writer: no frames at all.
        fn quiet() -> Self {
            Self { tell_deltas: false }
        }

        /// The sync writer: the delta's content alone as its frame, nothing
        /// else - the handshake that lets a test leave the stream at an
        /// exact token count.
        fn telling() -> Self {
            Self { tell_deltas: true }
        }
    }

    impl Format for RecordFormat {
        fn id(&self, turn: TurnId) -> String {
            format!("chatcmpl-{}", turn.0)
        }

        fn writer(&self, _meta: Meta) -> Box<dyn AnswerWriter> {
            Box::new(RecordAnswer {
                tell_deltas: self.tell_deltas,
            })
        }

        fn error_body(&self, _status: StatusCode, kind: &str, message: &str) -> String {
            format!("{{\"error\": {{\"type\": \"{kind}\", \"message\": \"{message}\"}}}}")
        }

        fn route(&self) -> &'static str {
            "chat completions"
        }

        fn path(&self) -> &'static str {
            "/v1/chat/completions"
        }
    }

    /// The record test's writer: no frames - the stream carries the engine's
    /// events past it, and the test reads the reply through to its end - or,
    /// for [`RecordFormat::telling`], one frame per Delta as the sync that
    /// says the route read that Delta.
    struct RecordAnswer {
        /// Whether a Delta goes back as a frame.
        tell_deltas: bool,
    }

    impl AnswerWriter for RecordAnswer {
        fn opening(&mut self) -> Vec<String> {
            Vec::new()
        }

        fn delta(&mut self, delta: &Delta) -> Vec<String> {
            if self.tell_deltas {
                vec![delta.content.clone()]
            } else {
                Vec::new()
            }
        }

        fn finish(&mut self, _end: &End) -> Vec<String> {
            Vec::new()
        }

        fn failed(&mut self, _error: &Error) -> Vec<String> {
            Vec::new()
        }

        fn idle(&mut self) -> String {
            String::new()
        }

        fn idle_every(&self) -> Duration {
            Duration::from_millis(50)
        }

        fn collected(&mut self) -> String {
            String::new()
        }
    }

    /// Wait, bounded, for the request's record: the turn's end lands from the
    /// actor's own task after the answer is out, so the read polls rather than
    /// stands for one answer (the `parity_sweep` port's own bound).
    async fn recorded_summary(handle: &RouterHandle, model: ModelId) -> RequestSummary {
        for _ in 0..600 {
            let waiter = handle.views(Views::History(model)).expect("the view command");
            let reply = waiter.await.expect("the actor answers");
            if let Reply::History(records) = reply {
                if let Some(summary) = records.into_iter().find_map(|record| record.summary) {
                    return summary;
                }
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("the request's record arrives");
    }

    /// TM8's hook: the route fills the summary from what it already holds when
    /// a request ends, so the finished request's record carries the row's
    /// figures - the path the route names, the row's finish word, the engine's
    /// usage counts, and a `ttft_s` that is Some for a streamed reply
    /// (`basalt @ 0db0a4faa serve/service.py` 2325-2337: the row the request's
    /// `finally` writes).
    ///
    /// The property: a streamed chat request through the fake engine leaves one
    /// record, carrying those figures.
    #[tokio::test]
    async fn a_streamed_chat_request_leaves_a_record_with_the_finish_and_the_counts() {
        let (shared, model) = record_rig(vec!["a".to_string(), "b".to_string(), "c".to_string()]).await;
        let handle = shared.handle.clone();
        let response = sse_response(shared, super::writer_tests::ask(model), Arc::new(RecordFormat::quiet())).await;
        // The stream reads through: the driver ends the turn once the body is
        // out, and the record lands from the actor's task after that.
        let _bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
            .await
            .expect("the body reads");
        let summary = recorded_summary(&handle, model).await;
        assert_eq!(summary.path, "/v1/chat/completions", "the path the route names");
        assert_eq!(summary.finish, "stop", "the row's finish word for the fake's Done");
        assert_eq!(
            summary.prompt_tokens, 0,
            "the fake's Done carries Usage::default (prompt_tokens 0), and no cancel mid-read: \
             the literal 0, not the function under test"
        );
        assert_eq!(summary.output_tokens, 3, "the fake's usage counts the tokens it sent");
        assert!(summary.ttft_s.is_some(), "a streamed reply has a first token");
    }

    /// The record's finish word is the history row's word, not the API's: an
    /// engine that ends its reply with its own `Done(Cancel)` leaves a record
    /// whose finish is "cancel" (`basalt @ 0db0a4faa serve/service.py` 2275,
    /// 2557), where the API's word for the same ending is "stop"
    /// (`openai_finish`).
    ///
    /// The property: a streamed reply the engine cancels leaves one record
    /// whose finish word is "cancel".
    #[tokio::test]
    async fn a_reply_the_engine_cancels_leaves_a_record_saying_cancel() {
        let (shared, model) = super::writer_tests::cancel_rig(vec!["a".to_string(), "b".to_string()]).await;
        let handle = shared.handle.clone();
        let response = sse_response(shared, super::writer_tests::ask(model), Arc::new(RecordFormat::quiet())).await;
        let _bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
            .await
            .expect("the body reads");
        let summary = recorded_summary(&handle, model).await;
        assert_eq!(summary.finish, "cancel", "the row's word for the engine's Cancel");
    }

    /// Python: with no `DONE` line the row's `prompt_tokens` is still the
    /// prompt's token count - `len(ids)`, which `prompt_tokens_seen` gives back
    /// when the `DONE` shows no cancel mid-read (`basalt @ 0db0a4faa
    /// serve/service.py` 2302, 2650-2655) - because Python tokenized the
    /// prompt itself. The route learns the same count from the engine's
    /// `Counted` event; an engine that cannot tell it leaves the record 0 (the
    /// report names the difference).
    ///
    /// The property: a request that never reached a `Done` leaves a record
    /// whose `prompt_tokens` is the count the engine reported before going away.
    #[tokio::test]
    async fn a_request_without_a_done_leaves_the_counted_prompt_tokens() {
        let (shared, model) = super::writer_tests::counted_gone_rig(7).await;
        let handle = shared.handle.clone();
        let response = sse_response(shared, super::writer_tests::ask(model), Arc::new(RecordFormat::quiet())).await;
        let _bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
            .await
            .expect("the body reads");
        let summary = recorded_summary(&handle, model).await;
        assert_eq!(
            summary.prompt_tokens, 7,
            "the count the engine reported before it went away"
        );
    }

    /// Python stores `len(ids)` for a request with no `DONE` line (`basalt @
    /// 0db0a4faa serve/service.py` 2302) - the prompt's own token count, which
    /// Python tokenized in-process. The route learns that count only from the
    /// engine's `Counted` event, and **no production engine sends one**: the
    /// basalt adapter and `openai_child` never do (only the fake and the test's
    /// `Scripted` do), so every production engine's no-`Done` record reads 0.
    /// This is the known difference from Python, recorded in the goldens'
    /// `rust_differs`.
    ///
    /// The property: a request the engine fails with no `Done` and no `Counted`
    /// leaves a record whose `prompt_tokens` is 0.
    #[tokio::test]
    async fn a_request_the_engine_fails_without_a_count_leaves_the_prompt_count_zero() {
        let (shared, model) = super::writer_tests::error_rig().await;
        let handle = shared.handle.clone();
        let response = sse_response(shared, super::writer_tests::ask(model), Arc::new(RecordFormat::quiet())).await;
        let _bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
            .await
            .expect("the body reads");
        let summary = recorded_summary(&handle, model).await;
        assert_eq!(
            summary.prompt_tokens, 0,
            "the known difference from Python: no production engine sends Counted, so a \
             no-Done record reads 0 where Python's row carries len(ids)"
        );
    }

    /// Python: a token-id prompt is counted by the client that sent it - Python
    /// takes its `ids` as given - so even a request that ends with no `DONE`
    /// stores `len(ids)` (`basalt @ 0db0a4faa serve/service.py` 2302, 2650-2655).
    /// The route learns a `Counted` for the prompts the engine counts, but a
    /// `Prompt::Tokens` never gets one ([`waits_for_count`]: the client already
    /// counted it), and the route knows the length from the request itself.
    ///
    /// The property: a request whose prompt is `Prompt::Tokens([1, 2, 3, 4, 5])`
    /// and whose engine fails with no `Counted` and no `Done` leaves a record
    /// whose `prompt_tokens` is 5 - the prompt's own length.
    #[tokio::test]
    async fn a_token_prompt_that_ends_without_a_done_stores_its_length() {
        let (shared, model) = super::writer_tests::error_rig().await;
        let handle = shared.handle.clone();
        let mut ask = super::writer_tests::ask(model);
        ask.gen_request.input = Prompt::Tokens(vec![1, 2, 3, 4, 5]);
        let response = sse_response(shared, ask, Arc::new(RecordFormat::quiet())).await;
        let _bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
            .await
            .expect("the body reads");
        let summary = recorded_summary(&handle, model).await;
        assert_eq!(
            summary.prompt_tokens, 5,
            "Python's len(ids): a token-id prompt is counted by the client, so the route \
             knows the count without the engine's Counted - the no-DONE row stores len(ids)"
        );
    }

    /// The route must not hold a live client on the engine's `Error`: the
    /// `Error` ends the engine's answer, so no trailing `Done` is left to
    /// read - an engine that fails, releases and keeps its event sender open
    /// (a real adapter closing its channel only later) would otherwise make
    /// the route wait the whole [`TRAIL_READ`] before the collect answer is
    /// built. Python's same shape: after the exception the row's `last`
    /// stays `{}` - there is nothing to drain (`basalt @ 0db0a4faa
    /// serve/service.py` 2285-2291, 2329-2330).
    ///
    /// The property: a collect whose engine sends one Delta, then a terminal
    /// `Error`, then releases and keeps its sender open, answers well under
    /// [`TRAIL_READ`] and stores exactly one record.
    #[tokio::test]
    async fn an_engine_error_answers_without_waiting_for_a_trailing_done() {
        let (shared, model) = super::writer_tests::error_released_rig(vec!["a".to_string()]).await;
        let handle = shared.handle.clone();
        let (answer, guard) = generate(&shared, super::writer_tests::ask(model), &RecordFormat::quiet())
            .await
            .expect("the generation was granted");
        let began = std::time::Instant::now();
        let response = collect_response(answer, guard, &RecordFormat::quiet()).await;
        let took = began.elapsed();
        assert!(
            took < Duration::from_millis(1500),
            "the engine's Error ends the engine's answer: the collect must not wait a trailing Done \
             this engine never sends (TRAIL_READ is {:?}, the answer took {took:?})",
            super::TRAIL_READ
        );
        assert_eq!(
            response.status(),
            StatusCode::INTERNAL_SERVER_ERROR,
            "the engine's failure is answered as the failure it is"
        );
        let summary = recorded_summary(&handle, model).await;
        assert_eq!(summary.finish, "error", "the row's word for the engine's failure");
        assert_eq!(
            summary.output_tokens, 1,
            "Python's n: the Delta the route read before the Error"
        );
        let waiter = handle.views(Views::History(model)).expect("the view command");
        let reply = waiter.await.expect("the actor answers");
        let Reply::History(records) = reply else {
            panic!("the view answers with history");
        };
        assert_eq!(records.len(), 1, "the error stores exactly one record");
        assert!(records[0].summary.is_some(), "and that one record carries the summary");
    }

    /// Python: the row's `prompt_tokens` is the engine's `Done` prompt count
    /// less what a cancel mid-read got through - `prompt_tokens_seen(len(ids),
    /// last)` (`basalt @ 0db0a4faa serve/service.py` 2302). With no cancel
    /// mid-read and no `prompt_read`, that is the `Done`'s own count: 37 here,
    /// not the fake's zero (the ported `prompt_tokens_seen` answers 37 for
    /// these inputs), and the row's `reused` is the `Done`'s cached count, 5.
    ///
    /// The property: a streamed reply whose `Done` carries a non-zero usage
    /// leaves a record whose `prompt_tokens` is that count and whose `reused`
    /// is the cached count - both literals, not the function under test.
    #[tokio::test]
    async fn a_done_with_a_usage_reports_its_prompt_count_and_reused() {
        let usage = Usage {
            prompt_tokens: 37,
            completion_tokens: 2,
            cached_tokens: 5,
            ..Usage::default()
        };
        let (shared, model) = super::writer_tests::done_usage_rig(vec!["a".to_string(), "b".to_string()], usage).await;
        let handle = shared.handle.clone();
        let response = sse_response(shared, super::writer_tests::ask(model), Arc::new(RecordFormat::quiet())).await;
        let _bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
            .await
            .expect("the body reads");
        let summary = recorded_summary(&handle, model).await;
        assert_eq!(
            summary.prompt_tokens, 37,
            "the Done's prompt count: the literal Python's prompt_tokens_seen gives for \
             prompt_tokens=37, finish=stop, reused=5, prompt_read=None"
        );
        assert_eq!(
            summary.reused,
            Some(5),
            "the Done's cached count: the literal the route's rule gives (cached_tokens > 0 -> Some)"
        );
    }

    /// Python: the row's `output_tokens` is `n` - the tokens its loop emitted,
    /// `n += 1` per emitted token (`basalt @ 0db0a4faa serve/service.py` 2224,
    /// 2329), thinking tokens included (`thinking_n` counts them as well as
    /// `n`, 2224-2226) - while the engine's own count reaches the row as
    /// `generated` (2330), the figure `decode_tok_s` divides. A stop string or
    /// a cut leaves the emitted count below the engine's generated count.
    ///
    /// The property: a streamed reply whose engine emits 2 deltas and answers a
    /// `Done` with `completion_tokens` 5 stores `output_tokens` 2 - the deltas
    /// this route emitted - and `generated` `Some(5)` - the `Done`'s count.
    #[tokio::test]
    async fn a_done_after_fewer_deltas_than_generated_stores_the_emitted_count() {
        let usage = Usage {
            prompt_tokens: 37,
            completion_tokens: 5,
            cached_tokens: 0,
            ..Usage::default()
        };
        let (shared, model) = super::writer_tests::done_usage_rig(vec!["a".to_string(), "b".to_string()], usage).await;
        let handle = shared.handle.clone();
        let response = sse_response(shared, super::writer_tests::ask(model), Arc::new(RecordFormat::quiet())).await;
        let _bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
            .await
            .expect("the body reads");
        let summary = recorded_summary(&handle, model).await;
        assert_eq!(
            summary.output_tokens, 2,
            "Python's n: the deltas this route emitted, not the Done's count of 5"
        );
        assert_eq!(
            summary.generated,
            Some(5),
            "the Done's own completion count: the figure decode_tok_s divides"
        );
    }

    /// Read the body until `count` delta frames reached it - each one only
    /// after the route read its Delta through [`Events`] - and then leave the
    /// stream: drop the body, the Python's client that went away.
    async fn read_deltas_and_leave(response: Response, count: usize) {
        let mut stream = response.into_body().into_data_stream();
        let mut read = 0;
        while read < count {
            match stream.next().await.expect("the stream carries a frame") {
                Ok(bytes) if !bytes.is_empty() => read += 1,
                Ok(_) => {}
                Err(err) => panic!("the stream stays open until the client leaves: {err}"),
            }
        }
        drop(stream);
    }

    /// Python: when the client goes away the loop's `GeneratorExit` names the
    /// row `"disconnect"` (`basalt @ 0db0a4faa serve/service.py` 2280) and the
    /// `finally` takes `last` from the `DONE` that `gen.close()` drains
    /// (2108): the row keeps the `DONE`'s figures, while `output_tokens` stays
    /// `n`, the Deltas the loop consumed (2285-2336). The route's same shape:
    /// the record read no `Done`, but once the engine released the request its
    /// trailing `Done` is buffered and the record reads it before storing.
    ///
    /// The property: a disconnect after three tokens stores finish
    /// "disconnect", `output_tokens` 3 (not the `Done`'s 5) and the trailing
    /// `Done`'s milliseconds.
    #[tokio::test]
    async fn a_disconnect_after_three_tokens_keeps_n_and_the_trailing_done_figures() {
        let usage = Usage {
            prompt_tokens: 40,
            completion_tokens: 5,
            cached_tokens: 0,
            ..Usage::default()
        };
        let timings = Timings {
            prompt_ms: 12.5,
            generate_ms: 34.5,
        };
        let (shared, model) = super::writer_tests::cancel_done_rig(
            vec!["a".to_string(), "b".to_string(), "c".to_string()],
            usage,
            timings,
        )
        .await;
        let handle = shared.handle.clone();
        let response = sse_response(
            shared,
            super::writer_tests::ask(model),
            Arc::new(RecordFormat::telling()),
        )
        .await;
        read_deltas_and_leave(response, 3).await;
        let summary = recorded_summary(&handle, model).await;
        assert_eq!(summary.finish, "disconnect", "the row's word for the client leaving");
        assert_eq!(
            summary.output_tokens, 3,
            "Python's n: the Deltas the route read, not the Done's completion count of 5"
        );
        assert_eq!(summary.prompt_ms, Some(12.5), "the trailing Done's prompt_ms");
        assert_eq!(summary.decode_ms, Some(34.5), "the trailing Done's decode_ms");
        assert_eq!(summary.prompt_tokens, 40, "the trailing Done's prompt count");
        assert_eq!(summary.reused, Some(0), "the trailing Done's reused count, 0 included");
        assert_eq!(summary.generated, Some(5), "the trailing Done's generated count");
    }

    /// Python: a mid-stream engine error names the row "error" (2277) and the
    /// row's `output_tokens` is still `n`; with no `DONE` line at all the
    /// millisecond figures stay `None` (`last` is `{}`, 2290-2291).
    ///
    /// The property: an error after two tokens stores finish "error" and
    /// `output_tokens` 2 with no milliseconds.
    #[tokio::test]
    async fn a_mid_stream_error_after_two_tokens_keeps_n() {
        let (shared, model) = super::writer_tests::tokens_error_rig(vec!["a".to_string(), "b".to_string()]).await;
        let handle = shared.handle.clone();
        let response = sse_response(shared, super::writer_tests::ask(model), Arc::new(RecordFormat::quiet())).await;
        let _bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
            .await
            .expect("the body reads");
        let summary = recorded_summary(&handle, model).await;
        assert_eq!(summary.finish, "error", "the row's word for the engine's failure");
        assert_eq!(
            summary.output_tokens, 2,
            "Python's n: the Deltas the route read before the error"
        );
        assert_eq!(summary.prompt_ms, None, "no Done was read: no milliseconds to keep");
        assert_eq!(summary.decode_ms, None, "no Done was read: no milliseconds to keep");
    }

    /// Python always has its `DONE` to drain because its engine always answers
    /// the STOP; an engine that never releases holds only the route's bound.
    /// The wait ran out, so no trailing `Done` was read and the row keeps only
    /// `n` - and the request stores exactly one row.
    ///
    /// The property: an engine that never ends after two tokens stores
    /// `output_tokens` 2, no milliseconds, and one single row.
    #[tokio::test]
    async fn no_done_within_the_bound_keeps_n_and_stores_one_row() {
        let (shared, model) = super::writer_tests::silent_rig(vec!["a".to_string(), "b".to_string()]).await;
        let handle = shared.handle.clone();
        let response = sse_response(
            shared,
            super::writer_tests::ask(model),
            Arc::new(RecordFormat::telling()),
        )
        .await;
        read_deltas_and_leave(response, 2).await;
        let summary = recorded_summary(&handle, model).await;
        assert_eq!(
            summary.output_tokens, 2,
            "Python's n: the Deltas the route read, whatever the engine never sent"
        );
        assert_eq!(summary.prompt_ms, None, "the release never came: no Done to read");
        assert_eq!(summary.decode_ms, None, "the release never came: no Done to read");
        // One row and only one: the trailing read must not end the turn twice.
        // The watch covers `RELEASE_WAIT + TRAIL_READ + 1 s`, not half a
        // second: a second end can only ride a path that ends after the
        // first, and every such path (the `Drop`'s task above all) waits its
        // own `RELEASE_WAIT` and at most a `TRAIL_READ` before it reports -
        // a shorter watch could sleep past a double end and call it one row.
        for _ in 0..800 {
            let waiter = handle.views(Views::History(model)).expect("the view command");
            let reply = waiter.await.expect("the actor answers");
            if let Reply::History(records) = reply {
                assert_eq!(
                    records.iter().filter(|record| record.summary.is_some()).count(),
                    1,
                    "the wedged request stores one row"
                );
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    /// One POST through the app's in-process door: the headers a real client's
    /// carry - the edge gate reads `Host` (an IP passes) and the body's length.
    fn post(path: &str, body: &Value) -> Request {
        let text = body.to_string();
        Request::builder()
            .method(axum::http::Method::POST)
            .uri(path)
            .header(header::HOST, "127.0.0.1:9999")
            .header(header::CONTENT_TYPE, "application/json")
            .header(header::CONTENT_LENGTH, text.len().to_string())
            .body(Body::from(text))
            .expect("the request builds")
    }

    /// Wait, bounded, until the model's history holds `count` records carrying a
    /// summary, in the order the requests ended.
    async fn wait_for_summaries(handle: &RouterHandle, model: ModelId, count: usize) -> Vec<RequestSummary> {
        for _ in 0..600 {
            let waiter = handle.views(Views::History(model)).expect("the view command");
            let reply = waiter.await.expect("the actor answers");
            if let Reply::History(records) = reply {
                let summaries: Vec<RequestSummary> = records.into_iter().filter_map(|record| record.summary).collect();
                if summaries.len() >= count {
                    return summaries;
                }
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("the {count} records arrive");
    }

    /// Python: the row's `path` is the request's normalized API path
    /// (`basalt @ 0db0a4faa serve/service.py` 2326): `request_path` strips the
    /// query and the trailing slash and folds the two `/v1/v1` aliases
    /// (`serve/handler.py` 110-113, 97-99), and each generating route has
    /// exactly one normalized path (the list at 51) - the format's `path()`,
    /// which is why the route table can mount the alias and the trailing-slash
    /// form onto the one handler. The API's `route()` word ("chat completions")
    /// is not a path.
    ///
    /// The property: every generating route - driven through the real route
    /// table (`routes::app`) and the real formats it builds - leaves a record
    /// carrying Python's normalized path: the alias `/v1/v1/messages` stores
    /// `/v1/messages`, and `/v1/responses/` with a query string stores
    /// `/v1/responses`.
    #[tokio::test]
    async fn every_generating_route_leaves_a_record_with_its_normalized_path() {
        let (shared, model) = record_rig(vec!["a".to_string()]).await;
        let router = app(
            shared.handle.clone(),
            ServerConfig {
                models: vec![(model, "basalt".to_string())],
                control_wait: Duration::from_secs(5),
                ..ServerConfig::default()
            },
        );
        let messages = serde_json::json!({"model": "basalt", "messages": [{"role": "user", "content": "hi"}]});
        let responses = serde_json::json!({"model": "basalt", "input": "hi"});
        let requests = [
            ("/v1/chat/completions", messages.clone(), "/v1/chat/completions"),
            ("/v1/messages", messages.clone(), "/v1/messages"),
            ("/v1/v1/messages", messages, "/v1/messages"),
            (
                "/v1/completions",
                serde_json::json!({"model": "basalt", "prompt": "A"}),
                "/v1/completions",
            ),
            ("/v1/responses", responses.clone(), "/v1/responses"),
            ("/v1/responses/?probe=1", responses, "/v1/responses"),
        ];
        let wanted: Vec<&str> = requests.iter().map(|(_, _, path)| *path).collect();
        for (path, body, _) in requests {
            let response = router
                .clone()
                .oneshot(post(path, &body))
                .await
                .expect("the app answers");
            let status = response.status();
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
                .await
                .expect("the body reads");
            let text = String::from_utf8_lossy(&bytes);
            assert_eq!(status, StatusCode::OK, "the request at {path} is answered: {text}");
            assert!(!bytes.is_empty(), "the answer at {path} carries a body: {text}");
        }
        let summaries = wait_for_summaries(&shared.handle, model, wanted.len()).await;
        let stored: Vec<&str> = summaries.iter().map(|summary| summary.path.as_str()).collect();
        assert_eq!(stored, wanted, "each record carries its route's normalized path");
    }

    // --- TG1b-2 run (ii): the guard's live figures, as a `/slots` read sees them ----

    use flowtilla_engine::generate::Producer;

    /// The figures rig: the router's actor over no engine, a [`TurnGuard`] that
    /// already holds a stream, and the [`Producer`] that feeds it. [`Events::next`]
    /// then runs over hand-drawn events exactly as the collect loop runs it, and
    /// the guard's [`TurnFigures`] - the same `Arc` the start handed the router -
    /// is the test's to read.
    fn figures_rig() -> (TurnGuard, Producer) {
        use std::collections::BTreeMap;

        use flowtilla_router::api::{Config, Hooks, Setup};

        let mut setup = Setup::new(Config::default());
        let (_model, replica, generation) = setup.resident("basalt", 0, 10_000);
        let handle = setup.spawn(BTreeMap::new(), None, Hooks::logging());
        let (stream, producer) = channel();
        let mut guard = TurnGuard::new(&handle, TurnId(7), replica, Instant::now(), "/v1/chat/completions");
        guard.submitted = Some(Submitted { generation, stream });
        (guard, producer)
    }

    /// One event off the guard's stream, read the way the collect loop reads it.
    async fn one_event(guard: &mut TurnGuard) -> Option<GenEvent> {
        let mut events = guard.events();
        events.next().await
    }

    /// R1: the first Delta stamps the live figures - Python's `n` counts it, and
    /// the first token's unix stamp, the engine's prompt read time in tenths of a
    /// ms and its reused prefix all go in with it (`basalt @ 0db0a4faa
    /// serve/service.py` 1637-1645, 2313).
    ///
    /// The property: `generated` is 1, `first_token_unix_ns` is not 0, `prompt_ms`
    /// 12.34 is stored as 123 tenths and `reused` 5 as 5.
    #[tokio::test]
    async fn r1_the_first_delta_stamps_the_live_figures() {
        let (mut guard, producer) = figures_rig();
        producer
            .delta(&Delta {
                prompt_ms: Some(12.34),
                reused: Some(5),
                ..Delta::default()
            })
            .expect("the engine's step reaches the stream");
        assert!(
            matches!(one_event(&mut guard).await, Some(GenEvent::Delta(_))),
            "R1: the route reads the Delta it stamped"
        );
        assert_eq!(
            guard.figures.generated.load(Ordering::Relaxed),
            1,
            "R1: Python's `n` counts the first Delta"
        );
        assert_ne!(
            guard.figures.first_token_unix_ns.load(Ordering::Relaxed),
            0,
            "R1: the first token's stamp is never the `no token yet` 0"
        );
        assert_eq!(
            guard.figures.prompt_ms_tenths.load(Ordering::Relaxed),
            123,
            "R1: 12.34 ms is 123 tenths of a ms"
        );
        assert_eq!(
            guard.figures.reused.load(Ordering::Relaxed),
            5,
            "R1: the engine's reused prefix is kept as it told it"
        );
    }

    /// R2: a later Delta raises the count only - Python's `_note` stamps
    /// `first_token`, `prompt_ms0` and `reused0` on the FIRST token-carrying
    /// Delta alone (`basalt @ 0db0a4faa serve/service.py` 1637-1645), while `n`
    /// counts every one (2224-2226).
    ///
    /// The property: `generated` is 2 and the stamp, the tenths and the reused
    /// count are what the first Delta left.
    #[tokio::test]
    async fn r2_a_later_delta_raises_the_count_only() {
        let (mut guard, producer) = figures_rig();
        producer
            .delta(&Delta {
                prompt_ms: Some(12.34),
                reused: Some(5),
                ..Delta::default()
            })
            .expect("the engine's first step reaches the stream");
        one_event(&mut guard).await;
        let stamp = guard.figures.first_token_unix_ns.load(Ordering::Relaxed);
        producer
            .delta(&Delta {
                content: "b".to_string(),
                ..Delta::default()
            })
            .expect("the engine's second step reaches the stream");
        assert!(
            matches!(one_event(&mut guard).await, Some(GenEvent::Delta(_))),
            "R2: the route reads the second Delta"
        );
        assert_eq!(
            guard.figures.generated.load(Ordering::Relaxed),
            2,
            "R2: `n` counts the second Delta too"
        );
        assert_eq!(
            guard.figures.first_token_unix_ns.load(Ordering::Relaxed),
            stamp,
            "R2: the first token's stamp stands"
        );
        assert_eq!(
            guard.figures.prompt_ms_tenths.load(Ordering::Relaxed),
            123,
            "R2: a Delta with no prompt read leaves the figure"
        );
        assert_eq!(
            guard.figures.reused.load(Ordering::Relaxed),
            5,
            "R2: a Delta with no reused count leaves the figure"
        );
    }

    /// R3: the client set the cap and the model does not clip - `fit_max_tokens`
    /// false, Python's default (`clip = unset or fit_max_tokens`, `basalt @
    /// 0db0a4faa serve/service.py` 1502) - so the cap stands whatever the room
    /// is: Python's non-clip rule, where a cap above the room is the engine's
    /// overflow refusal (`overflow_error`), not a lowering.
    ///
    /// The property: `max_tokens` stays the 200 the request runs with, where the
    /// room `4096 - CTX_SLACK - 3990` is 98.
    #[tokio::test]
    async fn r3_a_set_cap_without_clip_is_not_lowered() {
        let (mut guard, producer) = figures_rig();
        guard.cap = Some(200);
        guard.clip = false;
        guard.n_ctx = Some(4096);
        assert!(producer.counted(3990), "R3: the engine's Counted goes out");
        one_event(&mut guard).await;
        assert_eq!(
            guard.figures.max_tokens.load(Ordering::Relaxed),
            200,
            "R3: a set cap without the clip stays 200 over the room of 98"
        );
    }

    /// R4: the request left its cap unset - the clip case, `clip = unset or
    /// fit_max_tokens` (`basalt @ 0db0a4faa serve/service.py` 1502) - so once the
    /// engine counts the prompt the cap is fitted to the room the context leaves
    /// after it: `n_ctx - CTX_SLACK - prompt_tokens` (1499-1502).
    ///
    /// The property: with `n_ctx` 4096 and 1000 prompt tokens, `max_tokens`
    /// settles at 4096 - 8 - 1000 = 3088.
    #[tokio::test]
    async fn r4_an_unset_cap_is_fitted_to_the_room_the_context_leaves() {
        let (mut guard, producer) = figures_rig();
        guard.cap = Some(4096 - 8);
        guard.clip = true;
        guard.n_ctx = Some(4096);
        assert!(producer.counted(1000), "R4: the engine's Counted goes out");
        one_event(&mut guard).await;
        assert_eq!(
            guard.figures.prompt_tokens.load(Ordering::Relaxed),
            1000,
            "R4: the engine's count of the prompt"
        );
        assert_eq!(
            guard.figures.max_tokens.load(Ordering::Relaxed),
            3088,
            "R4: 4096 - CTX_SLACK - 1000 is the room the answer has"
        );
    }

    /// R5: the client set the cap and the model does not clip, and the count
    /// carries the prompt's count and nothing else - so nothing lowers the cap,
    /// even though the counted prompt leaves a room BELOW it: Python's non-clip
    /// rule, `clip = unset or fit_max_tokens` (`basalt @ 0db0a4faa
    /// serve/service.py` 1502) with `fit_max_tokens` false (its default), where
    /// a cap above the room is the engine's overflow refusal, not a lowering.
    ///
    /// The property: `max_tokens` stays the 77 the request runs with, where the
    /// room `4096 - CTX_SLACK - 4050` is 38.
    #[tokio::test]
    async fn r5_a_set_cap_with_no_engine_cut_stays_what_it_was() {
        let (mut guard, producer) = figures_rig();
        guard.cap = Some(77);
        guard.clip = false;
        guard.n_ctx = Some(4096);
        assert!(producer.counted(4050), "R5: the engine's Counted goes out");
        one_event(&mut guard).await;
        assert_eq!(
            guard.figures.max_tokens.load(Ordering::Relaxed),
            77,
            "R5: a count and no unset cap leave the cap of 77 over the room of 38"
        );
    }

    /// R6: a request that never reached a `Counted` - a token-id prompt the client
    /// counted, or an engine that cannot tell - leaves the two figures nobody told
    /// ([`TurnFigures::UNKNOWN`]), not zeros that would read as a real count.
    ///
    /// The property: `prompt_tokens` and `max_tokens` are both [`TurnFigures::UNKNOWN`].
    #[tokio::test]
    async fn r6_no_counted_leaves_the_prompt_figures_unknown() {
        let (mut guard, producer) = figures_rig();
        guard.cap = Some(77);
        guard.clip = false;
        guard.n_ctx = Some(4096);
        producer
            .delta(&Delta {
                content: "a".to_string(),
                ..Delta::default()
            })
            .expect("the engine's step reaches the stream");
        one_event(&mut guard).await;
        assert_eq!(
            guard.figures.prompt_tokens.load(Ordering::Relaxed),
            TurnFigures::UNKNOWN,
            "R6: no Counted, so no prompt count"
        );
        assert_eq!(
            guard.figures.max_tokens.load(Ordering::Relaxed),
            TurnFigures::UNKNOWN,
            "R6: no Counted, so no settled cap"
        );
    }

    /// R7: the model's facts ask `fit_max_tokens` (`--fit-max-tokens`,
    /// `basalt @ 0db0a4faa serve/server.py` 501 -> `serve/service.py` 210), so
    /// the clip case runs on a cap the client SET too
    /// (`clip = unset or fit_max_tokens`, `serve/service.py` 1502): the cap
    /// clips to the room `PromptText.settle` leaves (`serve/prompt.py` 100-111).
    ///
    /// The property: `max_tokens` settles at the room `4096 - CTX_SLACK - 3990`
    /// = 98, under the 200 the request ran with.
    #[tokio::test]
    async fn r7_fit_max_tokens_clips_a_set_cap_to_the_room() {
        let (mut guard, producer) = figures_rig();
        guard.cap = Some(200);
        guard.clip = true;
        guard.n_ctx = Some(4096);
        assert!(producer.counted(3990), "R7: the engine's Counted goes out");
        one_event(&mut guard).await;
        assert_eq!(
            guard.figures.max_tokens.load(Ordering::Relaxed),
            98,
            "R7: 4096 - CTX_SLACK - 3990 is the room the clip fits the 200 to"
        );
    }

    /// R8: the clip case where the counted prompt leaves a room below 1 -
    /// Python's `room_error` (`serve/prompt.py` 100-111), which refuses that
    /// request: the settle never runs on it, so nothing is lowered and the
    /// start's cap stands.
    ///
    /// The property: with `n_ctx` 4096 and 4090 prompt tokens the room is -2,
    /// and `max_tokens` stays the 4088 the start resolved (`n_ctx - CTX_SLACK`,
    /// `serve/service.py` 1499-1502).
    #[tokio::test]
    async fn r8_a_room_below_one_leaves_the_cap() {
        let (mut guard, producer) = figures_rig();
        guard.cap = Some(4096 - 8);
        guard.clip = true;
        guard.n_ctx = Some(4096);
        assert!(producer.counted(4090), "R8: the engine's Counted goes out");
        one_event(&mut guard).await;
        assert_eq!(
            guard.figures.max_tokens.load(Ordering::Relaxed),
            4096 - 8,
            "R8: a room of -2 refuses the request in Python: the start's cap stands"
        );
    }

    // --- TG1b-2 run (ii-c): the integrator's checks, C-1..C-3 -------------------

    /// [`wait_for_first_event`] under a bound of its own: a wait that never
    /// ends fails the test instead of hanging it.
    async fn bounded_wait(
        events: &mut Events<'_>,
        frames: &Frames,
        bound: Duration,
        held: &mut Vec<GenEvent>,
    ) -> Waited {
        tokio::time::timeout(
            Duration::from_secs(10),
            wait_for_first_event(events, frames, bound, held),
        )
        .await
        .expect("the primed wait never ended")
    }

    /// C-1: the driver's primed wait ends at the engine's count - the headers
    /// can go out without waiting for a Delta or the bound - and it never
    /// hangs: a request whose engine never counts ends its wait at the bound,
    /// and a token that arrives before the count ends it at the first event
    /// (`basalt @ 0db0a4faa serve/prompt.py` 136-162; the count lands before
    /// the first token, so nothing observable waits past it).
    #[tokio::test]
    async fn c1_the_primed_wait_ends_at_the_count_and_never_hangs() {
        // The count: the wait ends at it, holding nothing, far inside the bound.
        let (mut guard, producer) = figures_rig();
        assert!(producer.counted(300), "C-1: the engine's Counted goes out");
        let (tx, _staying) = mpsc::channel::<Bytes>(1);
        let frames = Frames {
            tx,
            read: Arc::new(Reading::new()),
        };
        let mut events = guard.events();
        let mut held: Vec<GenEvent> = Vec::new();
        let began = Instant::now();
        let waited = bounded_wait(&mut events, &frames, Duration::from_secs(30), &mut held).await;
        assert!(matches!(waited, Waited::Bound), "C-1: the count ends the wait");
        assert!(
            held.is_empty(),
            "C-1: the count makes no frame and hands nothing to the pump: {held:?}"
        );
        assert!(
            began.elapsed() < Duration::from_secs(1),
            "C-1: the wait ended at the count, not at the 30 s bound: {:?}",
            began.elapsed()
        );
        // No event at all: the wait stands to its bound and ends there - no
        // hang, and the bound is the only thing that ends it.
        let (mut guard, _producer) = figures_rig();
        let (tx, _staying) = mpsc::channel::<Bytes>(1);
        let frames = Frames {
            tx,
            read: Arc::new(Reading::new()),
        };
        let mut events = guard.events();
        let mut held: Vec<GenEvent> = Vec::new();
        let bound = Duration::from_millis(300);
        let began = Instant::now();
        let waited = bounded_wait(&mut events, &frames, bound, &mut held).await;
        assert!(matches!(waited, Waited::Bound), "C-1: the bound ends the wait");
        assert!(held.is_empty(), "C-1: no event was held: {held:?}");
        assert!(
            began.elapsed() >= bound / 2,
            "C-1: the wait stood to its bound, it did not end early: {:?}",
            began.elapsed()
        );
        // A token before the count: the wait ends at the first event and holds
        // it for the pump.
        let (mut guard, producer) = figures_rig();
        producer
            .delta(&Delta {
                content: "a".to_string(),
                ..Delta::default()
            })
            .expect("C-1: the engine's step reaches the stream");
        let (tx, _staying) = mpsc::channel::<Bytes>(1);
        let frames = Frames {
            tx,
            read: Arc::new(Reading::new()),
        };
        let mut events = guard.events();
        let mut held: Vec<GenEvent> = Vec::new();
        let began = Instant::now();
        let waited = bounded_wait(&mut events, &frames, Duration::from_secs(30), &mut held).await;
        assert!(matches!(waited, Waited::Bound), "C-1: the first event ends the wait");
        assert_eq!(held.len(), 1, "C-1: the token is held for the pump: {held:?}");
        assert!(
            began.elapsed() < Duration::from_secs(1),
            "C-1: the wait ended at the token, not at the bound: {:?}",
            began.elapsed()
        );
    }

    /// The leak tests' writer: the frames of what it is asked to write, worded
    /// from the fields a chat answer carries - the Delta's content and
    /// reasoning, the finish's word and the counts. The Delta's prompt figures
    /// and the engine's count are internal (`Delta`'s own words, TG1b-2): they
    /// never reach an answer, and a frame they add - or a content they change -
    /// shows in these bytes.
    #[derive(Default)]
    struct LeakAnswer {
        /// The answer's content, joined.
        content: String,
        /// The finish frame, once the writer was asked for one.
        finished: Option<String>,
    }

    impl AnswerWriter for LeakAnswer {
        fn opening(&mut self) -> Vec<String> {
            vec!["opening".to_string()]
        }

        fn delta(&mut self, delta: &Delta) -> Vec<String> {
            self.content.push_str(&delta.content);
            vec![format!("delta:{}:{}", delta.content, delta.reasoning)]
        }

        fn finish(&mut self, end: &End) -> Vec<String> {
            let frame = format!("finish:{}:{}", end.finish_reason.as_str(), end.usage.prompt_tokens);
            self.finished = Some(frame.clone());
            vec![frame]
        }

        fn failed(&mut self, _error: &Error) -> Vec<String> {
            vec!["failed".to_string()]
        }

        fn idle(&mut self) -> String {
            String::new()
        }

        fn idle_every(&self) -> Duration {
            Duration::from_secs(3600)
        }

        fn collected(&mut self) -> String {
            match &self.finished {
                Some(finished) => format!("{}:{}", self.content, finished),
                None => self.content.clone(),
            }
        }
    }

    /// One answer's bytes, streamed and collected: the engine's events - the
    /// script's - through the pump's frames and through the collect reader's
    /// body, each on its own rig.
    async fn answer_bytes(script: fn(&Producer)) -> (Vec<String>, String) {
        // Streamed: the pump's frames, read back off the channel.
        let (mut guard, producer) = figures_rig();
        script(&producer);
        let (tx, mut rx) = mpsc::channel::<Bytes>(FRAME_CHANNEL);
        let frames = Frames {
            tx,
            read: Arc::new(Reading::new()),
        };
        let mut writer = LeakAnswer::default();
        let death = (guard.handle.clone(), guard.replica);
        let mut events = guard.events();
        let end = pump(&mut writer, &mut events, &frames, Vec::new(), &death).await;
        assert!(end.is_none(), "the reply ran to its Done");
        let mut streamed = Vec::new();
        while let Ok(frame) = rx.try_recv() {
            streamed.push(String::from_utf8_lossy(&frame).into_owned());
        }
        // Collected: a second rig, the same events through the collect reader.
        let (mut guard, producer) = figures_rig();
        script(&producer);
        let mut writer = LeakAnswer::default();
        let mut events = guard.events();
        let read = read_answer(&mut writer, &mut events).await;
        assert!(matches!(read, Read::Done(_)), "the collect read the Done");
        (streamed, writer.collected())
    }

    /// C-2's first Delta carrying the engine's prompt figures
    /// (`basalt @ 0db0a4faa serve/service.py` 1637-1645 keeps them on the
    /// request's `st`, never on the answer).
    fn with_figures(producer: &Producer) {
        producer
            .delta(&Delta {
                content: "hi".to_string(),
                prompt_ms: Some(12.34),
                reused: Some(5),
                ..Delta::default()
            })
            .expect("the engine's step reaches the stream");
        producer.done(FinishReason::Stop, Usage::default(), Timings::default());
    }

    /// C-2's first Delta carrying nothing.
    fn without_figures(producer: &Producer) {
        producer
            .delta(&Delta {
                content: "hi".to_string(),
                ..Delta::default()
            })
            .expect("the engine's step reaches the stream");
        producer.done(FinishReason::Stop, Usage::default(), Timings::default());
    }

    /// C-2: no leak - a chat answer, streamed and collected alike, is
    /// byte-identical whether the first Delta carries `prompt_ms`/`reused` or
    /// not: the figures are the engine's internal ones, and the answer's bytes
    /// are the writer's off the content, the reasoning and the `Done`.
    #[tokio::test]
    async fn c2_the_first_delta_s_prompt_figures_never_reach_the_answer() {
        let (with, collected_with) = answer_bytes(with_figures).await;
        let (without, collected_without) = answer_bytes(without_figures).await;
        assert_eq!(
            with, without,
            "C-2: the streamed answer is byte-identical: {with:?} vs {without:?}"
        );
        assert_eq!(
            collected_with, collected_without,
            "C-2: the collected answer is byte-identical: {collected_with:?} vs {collected_without:?}"
        );
    }

    /// C-3's answer body, which both of its variants share: one delta, then
    /// the `Done` carrying the same 300.
    fn c3_answer(producer: &Producer) {
        producer
            .delta(&Delta {
                content: "hi".to_string(),
                ..Delta::default()
            })
            .expect("the engine's step reaches the stream");
        producer.done(
            FinishReason::Stop,
            Usage {
                prompt_tokens: 300,
                ..Usage::default()
            },
            Timings::default(),
        );
    }

    /// C-3's answer with a leading `Counted { prompt_tokens: 300 }`.
    fn with_count(producer: &Producer) {
        assert!(producer.counted(300), "the engine's Counted goes out");
        c3_answer(producer);
    }

    /// C-3's answer without the leading count - the same `Done`, carrying the
    /// same 300.
    fn without_count(producer: &Producer) {
        c3_answer(producer);
    }

    /// C-3: the same answer is byte-identical with and without a leading
    /// `Counted { prompt_tokens: 300 }` when the `Done`'s usage carries the
    /// same 300: the count writes no frame and no collected word
    /// (`basalt @ 0db0a4faa serve/prompt.py` 136-162 reads it inside `primed`;
    /// the pump's and the collect reader's own Counted arms hold it).
    #[tokio::test]
    async fn c3_a_leading_count_never_reaches_the_answer() {
        let (with, collected_with) = answer_bytes(with_count).await;
        let (without, collected_without) = answer_bytes(without_count).await;
        assert_eq!(
            with, without,
            "C-3: the streamed answer is byte-identical: {with:?} vs {without:?}"
        );
        assert_eq!(
            collected_with, collected_without,
            "C-3: the collected answer is byte-identical: {collected_with:?} vs {collected_without:?}"
        );
    }
}
