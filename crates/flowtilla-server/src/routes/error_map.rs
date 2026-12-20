//! One table: `(Route, Phase, Cause)` -> the answer a route gives an error,
//! as data - the status, the body or frame shape, the type, the code, the
//! param, which words, the frame's escaping, and the Python line the cell is.
//!
//! The decision is the structured [`Cause`] and the phase of the answer, never
//! a word in the message. Every cell cites its Python (basalt @ 0db0a4faa):
//! the `do_POST` arms of `serve/handler.py` 851-877 (the shared table every
//! path but `/v1/responses` answers with - the PLAIN two-key body),
//! `_anthropic` 1591-1641 (no try of its own: its pre-stream errors reach
//! those arms, its stream loop's own arms are 1633-1638), `_stream_error`
//! 418-430, `_died` 449-451, `_starting` 431-433, `primed`
//! `serve/prompt.py` 136-162, `request_err` `serve/engine/process.py`
//! 200-209, and for the Responses route the arms of `_responses`
//! (1131-1149, 1175-1190, 1226-1230) the two routes share the shape of.
//!
//! The status each cell carries is Python's own, never
//! `flowtilla-api`'s mapping: `LB3b` changes that one for chat/completions and
//! the two must not fight (the message text may still come from the `Error`).
//! Where a cell is unreachable - the driver never routes that cause to that
//! phase - it carries the value the nearest reachable phase gives and says so.
//!
//! `Routes` render from this: `routes::messages` and `routes::responses` are
//! thin glue - they resolve the cell, take their words off the `Error` (or the
//! cause's plain ones), and write their route's bytes.

use axum::http::StatusCode;
use flowtilla_engine::outcome::EngineError;

use super::turn::{engine_cause, Cause, EngineCause, Error, RefusalCause, StartError};

/// The route whose answer a cell is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Route {
    /// `/v1/messages` and its count and aliases: Python's `_anthropic`.
    Messages,
    /// `/v1/responses`: Python's `_responses` over the shared arms.
    Responses,
}

/// The phase of the answer: where in the request's life the error lands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Phase {
    /// Before any header: the prepare refusals and the engine errors a start
    /// answers as a real status.
    BeforeHeaders,
    /// A refusal that lands after a queue beat committed the stream's headers
    /// and before the generation ran: the error rides the stream
    /// (`_stream_error`, handler 418-430).
    AfterBeat,
    /// The engine call itself raised, before any event: Python's `primed`
    /// re-raises a refusal or a failure and holds a death
    /// (`serve/prompt.py` 136-162).
    Start,
    /// A collected answer's failure: the body is the error (`_anthropic`
    /// 1619-1620 collects before `_json`, so the arms answer it).
    Collected,
    /// The answer opened: the failure rides the stream as a frame.
    Streamed,
}

/// The body a status-carrying cell answers with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Body {
    /// The plain two-key `{"error": {"type", "message"}}` (handler 861-866).
    Plain,
    /// The Responses four-key body (`serve/api/responses.py` 39-47).
    Responses,
}

/// The frame an after-headers cell writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Frame {
    /// `_stream_error`'s bare `event: error` with the body's error object
    /// (handler 421-424, the Messages arm): `{"type":"error","error":{...}}`.
    AnthropicBare,
    /// The Messages stream loop's own error frame (handler 1633-1638):
    /// `{"type":"error","error":{"type":"api_error","message":...}}`.
    AnthropicApi,
    /// `_stream_error`'s Responses arm (handler 425-427):
    /// `{"type":"error","code":...,"message":...}`.
    ResponsesBare,
    /// The Responses `response.failed` frame (handler 1224-1227).
    ResponseFailed,
}

/// What a cell answers: a body with a status, a frame, or the held error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Shape {
    /// A status-carried body.
    Body(Body),
    /// An `event: error`-family frame; the headers are already out.
    Frame(Frame),
    /// `primed` holds the death to raise inside the replay
    /// (`serve/prompt.py` 136-162): nothing is answered here - the error rides
    /// the stream (Streamed) or the collect (Collected) instead. The status is
    /// the one the collect side would have answered.
    Hold,
}

/// The error `code` of a Responses body or frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Code {
    /// No code (`null` in a frame, absent in a body).
    None,
    /// The code the cell names.
    Fixed(&'static str),
    /// Python's own text check (handler 1176, 1187): the code when the
    /// message names the context.
    ContextIfNamed,
}

/// Which words the cell answers with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Words {
    /// The `Error`'s message as it came.
    AsIs,
    /// `_died`'s words (handler 449-451): the restart hint appended while the
    /// router runs (once, whether or not the message already carries it), and
    /// the bare message while it is stopping.
    Hinted,
    /// The `Outcome`'s plain words on the cause
    /// ([`RefusalCause::EngineDied`]), not the hinted message the shared
    /// table built for the chat arm.
    PlainFromCause,
    /// The engine's own words (`error.to_string()`): the start's refusal.
    Engine,
}

/// One cell: the answer as data, and the Python line it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Cell {
    /// Python's status for this answer - the table's own. A frame carries no
    /// status on the wire; the figure is the one the answer would have carried
    /// had the headers not gone out (or the collect answered it).
    pub status: StatusCode,
    /// `_starting`'s `Retry-After` ask (handler 431-433): the RAM refusal's
    /// 503, and nothing else.
    pub retry_after: bool,
    pub shape: Shape,
    /// The error `type` the body or frame names, where one is named.
    pub kind: Option<&'static str>,
    pub code: Code,
    pub param: Option<&'static str>,
    pub words: Words,
    /// The frame writer's `json.dumps` escaping: `_stream_error` and the
    /// Messages content frames write `ensure_ascii=False` (the text raw,
    /// handler 424, 426, 1627-1628), while the Messages stream loop's error
    /// frames write `json.dumps(err)` with its default `ensure_ascii=True`
    /// (handler 1634, 1637): non-ASCII rides as `\uXXXX`.
    pub escape: bool,
    /// The Python line(s) this cell is.
    pub cite: &'static str,
}

/// The restart hint of `_died` (handler 449-451), the one figure
/// `flowtilla-api`'s `DIED_HINT` keeps (errors.rs 22): appended to a death's
/// words while the server runs.
pub(super) const RESTART_HINT: &str = "; the next request restarts it";

/// A death's words with the restart hint (handler 449-451): appended unless
/// the message already carries it - the shared table's messages arrive hinted,
/// the driver's own do not, and the hint is written once either way.
pub(super) fn hinted(message: &str, stopping: bool) -> String {
    // `_died` (`serve/handler.py` 449-451): `str(e) if router.stopping else
    // f"{e}; the next request restarts it"`. The shared table may already have
    // put the hint on the message, so a stopping router takes it off again.
    let bare = message.strip_suffix(RESTART_HINT).unwrap_or(message);
    if stopping {
        bare.to_string()
    } else {
        format!("{bare}{RESTART_HINT}")
    }
}

/// The words a cell answers with, off the `Error`'s message and the cause's
/// plain ones.
pub(super) fn words(cell: &Cell, message: &str, cause: &Cause, stopping: bool) -> String {
    match cell.words {
        Words::AsIs | Words::Engine => message.to_string(),
        Words::Hinted => hinted(message, stopping),
        Words::PlainFromCause => match cause {
            Cause::Refused(RefusalCause::EngineDied { plain_message }) => plain_message.clone(),
            Cause::Refused(
                RefusalCause::ModelBusy
                | RefusalCause::RamShort
                | RefusalCause::GpuBusy
                | RefusalCause::EngineStuck
                | RefusalCause::ModelUnavailable
                | RefusalCause::Other,
            )
            | Cause::Engine(EngineCause::Died | EngineCause::Failed | EngineCause::Refused) => message.to_string(),
        },
    }
}

/// The words the `OpenAI` routes (chat, completions) answer with. Those formats
/// write `err_body` of the `Error`'s own message, and `flowtilla-api`'s death
/// arms arrive hinted. A stopping router answers a death's bare `str(e)`
/// (`_died`, handler 449-451), so this takes [`RESTART_HINT`] off only while
/// stopping AND only for a death. It gates on the [`Cause`], not the message
/// suffix: the death arms are an engine death, `Cause::Engine(EngineCause::Died)`
/// (the `EngineError` `Start`, `Died` and `TimedOut`, turn.rs 433), and the
/// router's death, `Cause::Refused(RefusalCause::EngineDied)` (the `Outcome`
/// `EngineDied`, turn.rs 411) - exactly the shared table's hinted arms. A
/// non-death message that merely ends with the hint text keeps it, because
/// nothing worded it via `_died`. This only removes the shared table's hint -
/// never adds one - and, unlike [`hinted`] (which the Messages and Responses
/// tables word themselves), it writes nothing.
pub(super) fn strip_died_hint<'a>(message: &'a str, cause: &Cause, stopping: bool) -> &'a str {
    let died = matches!(
        cause,
        Cause::Engine(EngineCause::Died) | Cause::Refused(RefusalCause::EngineDied { .. })
    );
    if stopping && died {
        message.strip_suffix(RESTART_HINT).unwrap_or(message)
    } else {
        message
    }
}

// The constructors: one per answer shape, so a cell is one line and cites one
// line.
const fn plain(status: StatusCode, kind: &'static str, words: Words, cite: &'static str) -> Cell {
    Cell {
        status,
        retry_after: false,
        shape: Shape::Body(Body::Plain),
        kind: Some(kind),
        code: Code::None,
        param: None,
        words,
        escape: false,
        cite,
    }
}

const fn plain_retry(status: StatusCode, kind: &'static str, words: Words, cite: &'static str) -> Cell {
    Cell {
        retry_after: true,
        ..plain(status, kind, words, cite)
    }
}

const fn resp(
    status: StatusCode,
    kind: &'static str,
    code: Code,
    param: Option<&'static str>,
    words: Words,
    cite: &'static str,
) -> Cell {
    Cell {
        status,
        retry_after: false,
        shape: Shape::Body(Body::Responses),
        kind: Some(kind),
        code,
        param,
        words,
        escape: false,
        cite,
    }
}

const fn bare(status: StatusCode, kind: &'static str, words: Words, cite: &'static str) -> Cell {
    Cell {
        status,
        retry_after: false,
        shape: Shape::Frame(Frame::AnthropicBare),
        kind: Some(kind),
        code: Code::None,
        param: None,
        words,
        escape: false,
        cite,
    }
}

const fn api(status: StatusCode, words: Words, cite: &'static str) -> Cell {
    Cell {
        status,
        retry_after: false,
        shape: Shape::Frame(Frame::AnthropicApi),
        kind: Some("api_error"),
        code: Code::None,
        param: None,
        words,
        escape: true,
        cite,
    }
}

const fn rbare(status: StatusCode, code: Code, words: Words, cite: &'static str) -> Cell {
    Cell {
        status,
        retry_after: false,
        shape: Shape::Frame(Frame::ResponsesBare),
        kind: Some("error"),
        code,
        param: None,
        words,
        escape: false,
        cite,
    }
}

const fn rfailed(status: StatusCode, words: Words, cite: &'static str) -> Cell {
    Cell {
        status,
        retry_after: false,
        shape: Shape::Frame(Frame::ResponseFailed),
        kind: None,
        code: Code::Fixed("server_error"),
        param: None,
        words,
        escape: false,
        cite,
    }
}

const fn hold(status: StatusCode, cite: &'static str) -> Cell {
    Cell {
        status,
        retry_after: false,
        shape: Shape::Hold,
        kind: Some("server_error"),
        code: Code::None,
        param: None,
        words: Words::AsIs,
        escape: false,
        cite,
    }
}

/// What both routes do with a cell the generation's start hands them: a held
/// error rides the stream (`primed`'s death, `serve/prompt.py` 136-162), and
/// every other shape is the refusal the driver answers now - the error as
/// data at the cell's status and type, with the engine's own words.
pub(super) fn start_error(route: Route, error: &EngineError) -> StartError {
    let cause = Cause::Engine(engine_cause(error));
    let cell = cell(route, Phase::Start, &cause);
    match cell.shape {
        Shape::Hold => StartError::Hold,
        Shape::Body(_) | Shape::Frame(_) => StartError::Refuse(Error {
            status: cell.status,
            kind: cell.kind.unwrap_or("server_error").to_string(),
            message: error.to_string(),
            cause,
            overflow: super::turn::OverflowCounts::of(error).map(Box::new),
        }),
    }
}

/// Whether the router is stopping, read at the moment an error is worded:
/// `_died`'s `router.stopping` (`serve/handler.py` 449-451). The routes build
/// it from `RouterHandle::stopping`; a test that drives a writer alone
/// builds [`running`].
pub(super) type Stopping = std::sync::Arc<dyn Fn() -> bool + Send + Sync>;

/// A router that never stops, for writers built outside a server.
#[cfg(test)]
pub(super) fn running() -> Stopping {
    std::sync::Arc::new(|| false)
}

/// The `ValueError` families a count can raise: the refused 4xx and the
/// failed Basalt ERR line, every one of them re-raised by `primed` before
/// the headers (`serve/prompt.py` 154-157).
#[cfg(test)]
pub(super) fn value_errors() -> Vec<flowtilla_engine::outcome::EngineError> {
    use flowtilla_engine::outcome::EngineError;

    vec![
        EngineError::Failed {
            status: None,
            kind: "engine_error".to_string(),
            message: "the engine failed this request".to_string(),
        },
        EngineError::Failed {
            status: Some(400),
            kind: "context_length_exceeded".to_string(),
            message: "the prompt is too large".to_string(),
        },
        EngineError::Failed {
            status: Some(500),
            kind: "server_error".to_string(),
            message: "cuda error".to_string(),
        },
        // A `ContextOverflow` is a `ValueError` too (prompt.py 17).
        EngineError::ContextOverflow {
            prompt: 5200,
            context: 4096,
            max_new: None,
            message: "request exceeds the context window".to_string(),
        },
    ]
}

/// Every `ValueError` family a start answer must refuse: the route's table
/// is asked about each one and no answer may be `Hold`, the re-raise out of
/// `primed` does not consult a table.
#[cfg(test)]
pub(super) fn assert_start_refuses_value_errors(
    mut ask: impl FnMut(&flowtilla_engine::outcome::EngineError) -> StartError,
) {
    for error in value_errors() {
        assert!(
            matches!(ask(&error), StartError::Refuse(_)),
            "{error}: the count's refusal is refused, never held"
        );
    }
}

/// The cell of one `(route, phase, cause)`: the answer as data, with its
/// Python line.
#[must_use]
pub(super) fn cell(route: Route, phase: Phase, cause: &Cause) -> Cell {
    match (route, phase) {
        (Route::Messages, Phase::BeforeHeaders) => messages_before(cause),
        (Route::Messages, Phase::AfterBeat) => messages_after_beat(cause),
        (Route::Messages, Phase::Start) => messages_start(cause),
        (Route::Messages, Phase::Collected) => messages_collected(cause),
        (Route::Messages, Phase::Streamed) => messages_streamed(cause),
        (Route::Responses, Phase::BeforeHeaders) => responses_before(cause),
        (Route::Responses, Phase::AfterBeat) => responses_after_beat(cause),
        (Route::Responses, Phase::Start) => responses_start(cause),
        (Route::Responses, Phase::Collected) => responses_collected(cause),
        (Route::Responses, Phase::Streamed) => responses_streamed(cause),
    }
}

/// The refusal heads both formats must answer, for their tests: each cause,
/// the table's status and retry ask (`serve/handler.py` 868-877 and
/// `_starting` 431-433 for the router's refusals, 1142-1149 on Responses;
/// 851-856 / 863-867 / 1175-1177 for a start-time engine error).
#[cfg(test)]
fn refusal_head_cases() -> [(Cause, StatusCode, bool); 9] {
    [
        (
            Cause::Refused(RefusalCause::EngineDied {
                plain_message: String::from("exit status 1"),
            }),
            StatusCode::SERVICE_UNAVAILABLE,
            false,
        ),
        (
            Cause::Refused(RefusalCause::Other),
            StatusCode::SERVICE_UNAVAILABLE,
            false,
        ),
        (Cause::Refused(RefusalCause::ModelBusy), StatusCode::CONFLICT, false),
        (
            Cause::Refused(RefusalCause::RamShort),
            StatusCode::SERVICE_UNAVAILABLE,
            true,
        ),
        (
            Cause::Refused(RefusalCause::GpuBusy),
            StatusCode::SERVICE_UNAVAILABLE,
            false,
        ),
        (
            Cause::Refused(RefusalCause::EngineStuck),
            StatusCode::SERVICE_UNAVAILABLE,
            false,
        ),
        (
            Cause::Refused(RefusalCause::ModelUnavailable),
            StatusCode::SERVICE_UNAVAILABLE,
            false,
        ),
        (
            Cause::Engine(EngineCause::Failed),
            StatusCode::INTERNAL_SERVER_ERROR,
            false,
        ),
        (Cause::Engine(EngineCause::Refused), StatusCode::BAD_REQUEST, false),
    ]
}

/// Asserts that `format` answers every refusal head from the table: each error
/// carries a deliberately wrong 418, and the head must still be the cell's.
#[cfg(test)]
pub(super) fn assert_refusal_heads(format: &dyn super::turn::Format) {
    for (cause, status, retry) in refusal_head_cases() {
        let error = super::turn::Error {
            status: StatusCode::IM_A_TEAPOT,
            kind: "server_error".to_owned(),
            message: "refused".to_owned(),
            cause: cause.clone(),
            overflow: None,
        };
        assert_eq!((status, retry), format.refusal_head(&error), "{cause:?}");
    }
}

/// Asserts `_died`'s two forms (`serve/handler.py` 449-451) on a format built
/// by `make` around a stopping reader: an engine death answered collected and
/// one written into an opened stream both carry the restart hint while the
/// router runs, and the bare `str(e)` - the shared table's hint taken off -
/// once it is stopping.
#[cfg(test)]
pub(super) fn assert_died_words(make: &dyn Fn(Stopping) -> Box<dyn super::turn::Format>) {
    let death = super::turn::Error {
        status: StatusCode::SERVICE_UNAVAILABLE,
        kind: "server_error".to_owned(),
        message: format!("exit status 1{RESTART_HINT}"),
        cause: Cause::Engine(EngineCause::Died),
        overflow: None,
    };
    for (stopping, hinted) in [(false, true), (true, false)] {
        let format = make(std::sync::Arc::new(move || stopping));
        let (_status, body) = format.collected_error(&death);
        let before = format.error_body_cause(death.status, &death.kind, &death.message, &death.cause);
        let mut writer = format.writer(super::turn::Meta {
            id: String::from("msg_test"),
            model: String::from("basalt"),
            created: 0,
        });
        let _ = writer.opening();
        let frames = writer.failed(&death).concat();
        for (what, text) in [("collected", body), ("before headers", before), ("streamed", frames)] {
            assert!(text.contains("exit status 1"), "{what}, stopping {stopping}: {text}");
            assert_eq!(
                hinted,
                text.contains(RESTART_HINT),
                "{what}, stopping {stopping}: {text}"
            );
        }
    }
}

/// The non-death `BAD_REQUEST` both `OpenAI` formats answer the same
/// whether stopping or not: a bad prompt with a failed-engine cause.
#[cfg(test)]
pub(crate) fn non_death_bad_request() -> super::turn::Error {
    super::turn::Error {
        status: StatusCode::BAD_REQUEST,
        kind: "invalid_request_error".to_string(),
        message: "prompt: a string or a list of one string".to_string(),
        cause: Cause::Engine(EngineCause::Failed),
        overflow: None,
    }
}

/// The `OpenAI` counterpart of [`assert_died_words`] for a NON-death: a message
/// that merely ENDS with the restart hint but carries a non-death cause (here
/// [`EngineCause::Failed`]) must keep every word of it while stopping, both
/// before the stream ([`Format::error_body_cause`]) and mid-stream (a writer's
/// `failed`). The cause gate in [`strip_died_hint`] is what this pins: a suffix
/// strip would wrongly cut the hint off a failure the router was only refusing.
#[cfg(test)]
pub(super) fn assert_non_death_keeps_its_hint(make: &dyn Fn(Stopping) -> Box<dyn super::turn::Format>) {
    let error = super::turn::Error {
        status: StatusCode::SERVICE_UNAVAILABLE,
        kind: "server_error".to_owned(),
        message: format!("the engine was not ready{RESTART_HINT}"),
        cause: Cause::Engine(EngineCause::Failed),
        overflow: None,
    };
    let format = make(std::sync::Arc::new(|| true));
    let before = format.error_body_cause(error.status, &error.kind, &error.message, &error.cause);
    let mut writer = format.writer(super::turn::Meta {
        id: String::from("hint_test"),
        model: String::from("basalt"),
        created: 0,
    });
    let after = writer.failed(&error).concat();
    for (what, text) in [("before headers", before), ("streamed", after)] {
        assert!(text.contains("the engine was not ready"), "{what}: {text}");
        assert!(
            text.contains(RESTART_HINT),
            "{what} must keep a non-death's words: {text}"
        );
    }
}

/// The phase of a refusal answered before any header: a router refusal is a
/// prepare refusal, an engine error there the start's (the driver answers a
/// start-time engine error before the headers only when the format refused
/// it, [`Phase::Start`]).
#[must_use]
pub(super) const fn head_phase(cause: &Cause) -> Phase {
    match cause {
        Cause::Refused(_) => Phase::BeforeHeaders,
        Cause::Engine(_) => Phase::Start,
    }
}

/// The phase of a failure a writer writes after the headers. The driver hands
/// a writer `failed` without `opening` only for an answer that never started:
/// a refusal, or an engine error at the start, landing after a queue beat
/// committed the headers - Python's `primed` re-raises such an error before
/// `_anthropic`'s / `_responses`' loop, so it reaches `do_POST`'s arm and
/// `_stream_error` (`serve/handler.py` 418-430), [`Phase::AfterBeat`]. A held
/// start-time death and every mid-answer failure come after `opening`: the
/// loop's own arm, [`Phase::Streamed`].
#[must_use]
pub(super) const fn frame_phase(opened: bool, cause: &Cause) -> Phase {
    match (opened, cause) {
        (true, Cause::Engine(_)) => Phase::Streamed,
        (false, _) | (true, Cause::Refused(_)) => Phase::AfterBeat,
    }
}

// The Messages route: `_anthropic` has no try of its own (handler 1591-1641),
// so every error before the stream opens reaches the `do_POST` arms (851-877),
// which answer the PLAIN two-key body on any path but `/v1/responses`; the
// stream loop's own arms (1633-1638) are the api_error frames.

fn messages_before(cause: &Cause) -> Cell {
    match cause {
        Cause::Refused(RefusalCause::ModelBusy) => {
            plain(StatusCode::CONFLICT, "model_busy", Words::AsIs, "handler.py 868-869")
        }
        Cause::Refused(RefusalCause::RamShort) => plain_retry(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            Words::AsIs,
            "handler.py 872-873 with 431-433 (_starting)",
        ),
        Cause::Refused(RefusalCause::GpuBusy | RefusalCause::ModelUnavailable) => plain(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            Words::AsIs,
            "handler.py 872-873 (the one arm for GpuBusy, EngineStarting, ModelUnavailable)",
        ),
        Cause::Refused(RefusalCause::EngineStuck) => plain(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            Words::AsIs,
            "handler.py 878-879",
        ),
        Cause::Refused(RefusalCause::EngineDied { .. }) => plain(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            Words::Hinted,
            "handler.py 876-877 (_died 449-451; the router's death rides hinted words)",
        ),
        Cause::Refused(RefusalCause::Other) => plain(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            Words::AsIs,
            "no Python counterpart: the server's own machinery (turn.rs bounded_reply/router_error_cause)",
        ),
        Cause::Engine(EngineCause::Died) => plain(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            Words::Hinted,
            "handler.py 876-877 (unreachable here: the start holds a death)",
        ),
        Cause::Engine(EngineCause::Failed) => plain(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            Words::AsIs,
            "handler.py 851-856 (the start's refusal renders through this arm)",
        ),
        Cause::Engine(EngineCause::Refused) => plain(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            Words::AsIs,
            "handler.py 863-867 over request_err's ValueError (process.py 200-209)",
        ),
    }
}

fn messages_after_beat(cause: &Cause) -> Cell {
    match cause {
        Cause::Refused(RefusalCause::ModelBusy) => bare(
            StatusCode::CONFLICT,
            "model_busy",
            Words::AsIs,
            "handler.py 418-430 over 868-869",
        ),
        Cause::Refused(RefusalCause::RamShort) => bare(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            Words::AsIs,
            "handler.py 418-430 over 872-873 (the Retry-After has no headers to ride)",
        ),
        Cause::Refused(RefusalCause::GpuBusy | RefusalCause::ModelUnavailable) => bare(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            Words::AsIs,
            "handler.py 418-430 over 872-873",
        ),
        Cause::Refused(RefusalCause::EngineStuck) => bare(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            Words::AsIs,
            "handler.py 418-430 over 878-879",
        ),
        Cause::Refused(RefusalCause::EngineDied { .. }) => bare(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            Words::Hinted,
            "handler.py 418-430 over 876-877",
        ),
        Cause::Refused(RefusalCause::Other) => bare(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            Words::AsIs,
            "no Python counterpart; the driver's 503 rides the stream",
        ),
        // An engine error at the start, after a queue beat committed the
        // headers: `primed` re-raises a failure or a refusal before
        // `_anthropic`'s loop, so do_POST's arm builds the plain body and
        // `_json` sends it through `_stream_error` - the bare frame with that
        // body's error object, `ensure_ascii=False` (424). A death is held and
        // raised inside the loop (1633-1635), so it is the loop's frame.
        Cause::Engine(EngineCause::Failed) => bare(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            Words::AsIs,
            "prompt.py 136-162 re-raises; handler.py 418-430 over 851-856",
        ),
        Cause::Engine(EngineCause::Refused) => bare(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            Words::AsIs,
            "prompt.py 136-162 re-raises; handler.py 418-430 over 863-867",
        ),
        Cause::Engine(EngineCause::Died) => messages_streamed_death(),
    }
}

fn messages_start(cause: &Cause) -> Cell {
    match cause {
        Cause::Engine(EngineCause::Died) => hold(
            StatusCode::SERVICE_UNAVAILABLE,
            "prompt.py 136-162 holds the death: 1633-1635 rides the stream, 876-877 a collect",
        ),
        Cause::Engine(EngineCause::Failed) => plain(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            Words::Engine,
            "prompt.py 136-162 re-raises; handler.py 851-856",
        ),
        Cause::Engine(EngineCause::Refused) => plain(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            Words::Engine,
            "prompt.py 136-162; request_err process.py 200-209; handler.py 863-867",
        ),
        // Unreachable: `start_error` sees only an engine error. As the
        // prepare refusal.
        Cause::Refused(_) => {
            let before = messages_before(cause);
            Cell {
                cite: "unreachable (the router refuses before the engine call); as BeforeHeaders",
                ..before
            }
        }
    }
}

fn messages_collected(cause: &Cause) -> Cell {
    match cause {
        Cause::Engine(EngineCause::Failed) => plain(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            Words::AsIs,
            "handler.py 1619-1620 (collect before _json) over 851-856",
        ),
        Cause::Engine(EngineCause::Refused) => plain(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            Words::AsIs,
            "handler.py 1619-1620 over 863-867 (request_err's ValueError, process.py 200-209)",
        ),
        Cause::Engine(EngineCause::Died) => plain(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            Words::Hinted,
            "handler.py 1619-1620 over 876-877",
        ),
        // Unreachable: a collect's failure is the engine's. As the prepare
        // refusal.
        Cause::Refused(_) => {
            let before = messages_before(cause);
            Cell {
                cite: "unreachable (a collect fails on the engine); as BeforeHeaders",
                ..before
            }
        }
    }
}

fn messages_streamed(cause: &Cause) -> Cell {
    match cause {
        Cause::Engine(EngineCause::Died) => messages_streamed_death(),
        Cause::Engine(EngineCause::Failed) => messages_streamed_failure(),
        Cause::Engine(EngineCause::Refused) => messages_streamed_refused(),
        // Unreachable: a refusal does not land mid-reply. As AfterBeat.
        Cause::Refused(_) => {
            let after = messages_after_beat(cause);
            Cell {
                cite: "unreachable (a refusal does not land mid-reply); as AfterBeat",
                ..after
            }
        }
    }
}

fn messages_streamed_death() -> Cell {
    api(
        StatusCode::SERVICE_UNAVAILABLE,
        Words::Hinted,
        "handler.py 1633-1635 with _died 449-451 (the status is the collect's, 876-877)",
    )
}

fn messages_streamed_failure() -> Cell {
    api(
        StatusCode::INTERNAL_SERVER_ERROR,
        Words::AsIs,
        "handler.py 1636-1638 (the status is the collect's, 851-856)",
    )
}

fn messages_streamed_refused() -> Cell {
    api(
        StatusCode::BAD_REQUEST,
        Words::AsIs,
        "handler.py 1636-1638 over request_err's ValueError (process.py 200-209; the status is the collect's, 863-867)",
    )
}

// The Responses route: `_responses` catches the refusals of its own prepare
// (handler 1138-1149) and answers its collect arm at statuses of its own
// (1180-1190); the stream loop's arms (1224-1227) are the
// `response.failed` frames. The four-key body and the bare frame are the
// route's; the LD6 rows this table replaces are cited as they were.

fn responses_before(cause: &Cause) -> Cell {
    match cause {
        Cause::Refused(RefusalCause::ModelBusy) => resp(
            StatusCode::CONFLICT,
            "server_error",
            Code::Fixed("model_busy"),
            None,
            Words::AsIs,
            "handler.py 1144-1146 (the table's 868-869)",
        ),
        Cause::Refused(RefusalCause::RamShort) => plain_retry(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            Words::AsIs,
            "handler.py 1146-1147 with 431-433 (_starting)",
        ),
        Cause::Refused(RefusalCause::GpuBusy) => resp(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            Code::Fixed("server_error"),
            None,
            Words::AsIs,
            "handler.py 1147-1149 (the table's 872-873)",
        ),
        Cause::Refused(RefusalCause::EngineStuck) => resp(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            Code::Fixed("server_error"),
            None,
            Words::AsIs,
            "handler.py 1147-1149 (the table's 878-879)",
        ),
        Cause::Refused(RefusalCause::EngineDied { .. }) => resp(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            Code::Fixed("server_error"),
            None,
            Words::PlainFromCause,
            "handler.py 1147-1149 (the plain str(e); the table's 876-877 hints for the other routes)",
        ),
        Cause::Refused(RefusalCause::ModelUnavailable) => plain(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            Words::AsIs,
            "handler.py 872-873 (not caught by _responses: the table's arm)",
        ),
        Cause::Refused(RefusalCause::Other) => plain(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            Words::AsIs,
            "no Python counterpart: the server's own machinery",
        ),
        Cause::Engine(EngineCause::Died) => resp(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            Code::Fixed("server_error"),
            None,
            Words::Hinted,
            "handler.py 876-877 (_died, 449-451)",
        ),
        Cause::Engine(EngineCause::Failed) => resp(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            Code::Fixed("server_error"),
            None,
            Words::AsIs,
            "handler.py 851-853 (the Responses EngineError arm)",
        ),
        Cause::Engine(EngineCause::Refused) => resp(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            Code::ContextIfNamed,
            Some("input"),
            Words::AsIs,
            "handler.py 1186-1188 (ResponsesError, the context code on the message's own word)",
        ),
    }
}

fn responses_after_beat(cause: &Cause) -> Cell {
    match cause {
        Cause::Refused(RefusalCause::ModelBusy) => rbare(
            StatusCode::CONFLICT,
            Code::Fixed("model_busy"),
            Words::AsIs,
            "handler.py 425-427 over 1144-1146",
        ),
        Cause::Refused(RefusalCause::RamShort) => rbare(
            StatusCode::SERVICE_UNAVAILABLE,
            Code::None,
            Words::AsIs,
            "handler.py 425-427 over 1146-1147 (the Retry-After has no headers to ride)",
        ),
        Cause::Refused(RefusalCause::GpuBusy | RefusalCause::EngineStuck) => rbare(
            StatusCode::SERVICE_UNAVAILABLE,
            Code::Fixed("server_error"),
            Words::AsIs,
            "handler.py 425-427 over 1147-1149",
        ),
        Cause::Refused(RefusalCause::EngineDied { .. }) => rbare(
            StatusCode::SERVICE_UNAVAILABLE,
            Code::Fixed("server_error"),
            Words::PlainFromCause,
            "handler.py 425-427 over 1147-1149 (the plain str(e))",
        ),
        Cause::Refused(RefusalCause::ModelUnavailable) => rbare(
            StatusCode::SERVICE_UNAVAILABLE,
            Code::None,
            Words::AsIs,
            "handler.py 425-427 over 872-873",
        ),
        Cause::Refused(RefusalCause::Other) => rbare(
            StatusCode::SERVICE_UNAVAILABLE,
            Code::None,
            Words::AsIs,
            "no Python counterpart; the driver's 503 rides the stream",
        ),
        // An engine error at the start, after a queue beat committed the
        // headers: `primed` re-raises it before `_responses`' loop. A failure
        // (an `EngineError`) is re-raised past `_responses` (1172-1173) to
        // do_POST's arm, the Responses body with the `server_error` code
        // (851-853); a refusal (a plain `ValueError`) is `_responses`' own
        // arm, the `ResponsesError` with the context code when the message
        // names it (1175-1177). `_json` sends either through `_stream_error`'s
        // Responses frame (425-427). A death is held and rides the loop
        // (1226-1227).
        Cause::Engine(EngineCause::Failed) => rbare(
            StatusCode::INTERNAL_SERVER_ERROR,
            Code::Fixed("server_error"),
            Words::AsIs,
            "prompt.py 136-162 re-raises; handler.py 418-430 over 851-853",
        ),
        Cause::Engine(EngineCause::Refused) => rbare(
            StatusCode::BAD_REQUEST,
            Code::ContextIfNamed,
            Words::AsIs,
            "prompt.py 136-162 re-raises; handler.py 418-430 over 1175-1177",
        ),
        Cause::Engine(EngineCause::Died) => responses_streamed(cause),
    }
}

fn responses_start(cause: &Cause) -> Cell {
    match cause {
        Cause::Engine(EngineCause::Died) => hold(
            StatusCode::SERVICE_UNAVAILABLE,
            "prompt.py 136-162 holds the death; handler.py 1226-1230 rides the stream",
        ),
        Cause::Engine(EngineCause::Failed) => resp(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            Code::Fixed("server_error"),
            None,
            Words::Engine,
            "prompt.py 136-162 re-raises; handler.py 851-853",
        ),
        Cause::Engine(EngineCause::Refused) => resp(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            Code::ContextIfNamed,
            Some("input"),
            Words::Engine,
            "prompt.py 136-162; handler.py 1175-1177 (the start arm)",
        ),
        Cause::Refused(_) => {
            let before = responses_before(cause);
            Cell {
                cite: "unreachable (the router refuses before the engine call); as BeforeHeaders",
                ..before
            }
        }
    }
}

fn responses_collected(cause: &Cause) -> Cell {
    match cause {
        Cause::Engine(EngineCause::Failed) => resp(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            Code::Fixed("server_error"),
            None,
            Words::AsIs,
            "handler.py 1184-1186",
        ),
        Cause::Engine(EngineCause::Refused) => resp(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            Code::ContextIfNamed,
            Some("input"),
            Words::AsIs,
            "handler.py 1186-1188 (ResponsesError's status is 400 whatever the engine's 4xx)",
        ),
        Cause::Engine(EngineCause::Died) => resp(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            Code::Fixed("server_error"),
            None,
            Words::Hinted,
            "handler.py 1181-1183 (the death keeps its 503; _died, 449-451)",
        ),
        Cause::Refused(_) => {
            let before = responses_before(cause);
            Cell {
                cite: "unreachable (a collect fails on the engine); as BeforeHeaders",
                ..before
            }
        }
    }
}

fn responses_streamed(cause: &Cause) -> Cell {
    match cause {
        Cause::Engine(EngineCause::Died) => rfailed(
            StatusCode::SERVICE_UNAVAILABLE,
            Words::Hinted,
            "handler.py 1224-1225 (_died, 449-451)",
        ),
        Cause::Engine(EngineCause::Failed) => rfailed(
            StatusCode::INTERNAL_SERVER_ERROR,
            Words::AsIs,
            "handler.py 1226-1227 (the status is the collect's, 1184-1186)",
        ),
        Cause::Engine(EngineCause::Refused) => rfailed(
            StatusCode::BAD_REQUEST,
            Words::AsIs,
            "handler.py 1226-1227 (the status is the collect's, 1186-1188)",
        ),
        Cause::Refused(_) => {
            let after = responses_after_beat(cause);
            Cell {
                cite: "unreachable (a refusal does not land mid-reply); as AfterBeat",
                ..after
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::turn::{Cause, EngineCause, RefusalCause};
    use super::{cell, Body, Code, Frame, Phase, Route, Shape, Words, RESTART_HINT};

    /// The answer a cell is expected to be: the status number, the shape, the
    /// type, the code, the param, the words, the escaping and the retry ask -
    /// written from the Python arms, not read off the table.
    type Want = (
        u16,
        Shape,
        Option<&'static str>,
        Code,
        Option<&'static str>,
        Words,
        bool,
        bool,
    );

    // The Messages route's expected answers, one const per Python arm: the
    // plain two-key body the `do_POST` arms answer (handler 851-877), the
    // `_stream_error` bare frames (418-430) and the stream loop's api_error
    // frames (1633-1638).
    const M_BUSY: Want = (
        409,
        Shape::Body(Body::Plain),
        Some("model_busy"),
        Code::None,
        None,
        Words::AsIs,
        false,
        false,
    );
    const M_RETRY: Want = (
        503,
        Shape::Body(Body::Plain),
        Some("server_error"),
        Code::None,
        None,
        Words::AsIs,
        false,
        true,
    );
    const M_SERVER: Want = (
        503,
        Shape::Body(Body::Plain),
        Some("server_error"),
        Code::None,
        None,
        Words::AsIs,
        false,
        false,
    );
    const M_HINT: Want = (
        503,
        Shape::Body(Body::Plain),
        Some("server_error"),
        Code::None,
        None,
        Words::Hinted,
        false,
        false,
    );
    const M_500: Want = (
        500,
        Shape::Body(Body::Plain),
        Some("server_error"),
        Code::None,
        None,
        Words::AsIs,
        false,
        false,
    );
    const M_400: Want = (
        400,
        Shape::Body(Body::Plain),
        Some("invalid_request_error"),
        Code::None,
        None,
        Words::AsIs,
        false,
        false,
    );
    const M_HOLD: Want = (
        503,
        Shape::Hold,
        Some("server_error"),
        Code::None,
        None,
        Words::AsIs,
        false,
        false,
    );
    const M_START_500: Want = (
        500,
        Shape::Body(Body::Plain),
        Some("server_error"),
        Code::None,
        None,
        Words::Engine,
        false,
        false,
    );
    const M_START_400: Want = (
        400,
        Shape::Body(Body::Plain),
        Some("invalid_request_error"),
        Code::None,
        None,
        Words::Engine,
        false,
        false,
    );
    const M_BARE_BUSY: Want = (
        409,
        Shape::Frame(Frame::AnthropicBare),
        Some("model_busy"),
        Code::None,
        None,
        Words::AsIs,
        false,
        false,
    );
    const M_BARE: Want = (
        503,
        Shape::Frame(Frame::AnthropicBare),
        Some("server_error"),
        Code::None,
        None,
        Words::AsIs,
        false,
        false,
    );
    const M_BARE_HINT: Want = (
        503,
        Shape::Frame(Frame::AnthropicBare),
        Some("server_error"),
        Code::None,
        None,
        Words::Hinted,
        false,
        false,
    );
    const M_API_DIED: Want = (
        503,
        Shape::Frame(Frame::AnthropicApi),
        Some("api_error"),
        Code::None,
        None,
        Words::Hinted,
        true,
        false,
    );
    const M_API_500: Want = (
        500,
        Shape::Frame(Frame::AnthropicApi),
        Some("api_error"),
        Code::None,
        None,
        Words::AsIs,
        true,
        false,
    );
    const M_API_400: Want = (
        400,
        Shape::Frame(Frame::AnthropicApi),
        Some("api_error"),
        Code::None,
        None,
        Words::AsIs,
        true,
        false,
    );

    // The Responses route's expected answers: the four-key body of its
    // prepare arms (handler 1144-1149) and its collect arm (1180-1190), the
    // bare `_stream_error` frame (425-427) and the `response.failed` frame
    // (1224-1227).
    const R_BUSY: Want = (
        409,
        Shape::Body(Body::Responses),
        Some("server_error"),
        Code::Fixed("model_busy"),
        None,
        Words::AsIs,
        false,
        false,
    );
    const R_RETRY: Want = (
        503,
        Shape::Body(Body::Plain),
        Some("server_error"),
        Code::None,
        None,
        Words::AsIs,
        false,
        true,
    );
    const R_SERVER_4K: Want = (
        503,
        Shape::Body(Body::Responses),
        Some("server_error"),
        Code::Fixed("server_error"),
        None,
        Words::AsIs,
        false,
        false,
    );
    const R_DIED_PLAIN: Want = (
        503,
        Shape::Body(Body::Responses),
        Some("server_error"),
        Code::Fixed("server_error"),
        None,
        Words::PlainFromCause,
        false,
        false,
    );
    const R_SERVER: Want = (
        503,
        Shape::Body(Body::Plain),
        Some("server_error"),
        Code::None,
        None,
        Words::AsIs,
        false,
        false,
    );
    const R_500_4K: Want = (
        500,
        Shape::Body(Body::Responses),
        Some("server_error"),
        Code::Fixed("server_error"),
        None,
        Words::AsIs,
        false,
        false,
    );
    const R_REFUSED: Want = (
        400,
        Shape::Body(Body::Responses),
        Some("invalid_request_error"),
        Code::ContextIfNamed,
        Some("input"),
        Words::AsIs,
        false,
        false,
    );
    const R_HOLD: Want = (
        503,
        Shape::Hold,
        Some("server_error"),
        Code::None,
        None,
        Words::AsIs,
        false,
        false,
    );
    const R_START_500: Want = (
        500,
        Shape::Body(Body::Responses),
        Some("server_error"),
        Code::Fixed("server_error"),
        None,
        Words::Engine,
        false,
        false,
    );
    const R_START_400: Want = (
        400,
        Shape::Body(Body::Responses),
        Some("invalid_request_error"),
        Code::ContextIfNamed,
        Some("input"),
        Words::Engine,
        false,
        false,
    );
    const R_BARE_BUSY: Want = (
        409,
        Shape::Frame(Frame::ResponsesBare),
        Some("error"),
        Code::Fixed("model_busy"),
        None,
        Words::AsIs,
        false,
        false,
    );
    const R_BARE_4K: Want = (
        503,
        Shape::Frame(Frame::ResponsesBare),
        Some("error"),
        Code::Fixed("server_error"),
        None,
        Words::AsIs,
        false,
        false,
    );
    const R_BARE_DIED: Want = (
        503,
        Shape::Frame(Frame::ResponsesBare),
        Some("error"),
        Code::Fixed("server_error"),
        None,
        Words::PlainFromCause,
        false,
        false,
    );
    const R_BARE: Want = (
        503,
        Shape::Frame(Frame::ResponsesBare),
        Some("error"),
        Code::None,
        None,
        Words::AsIs,
        false,
        false,
    );
    const R_FAILED: Want = (
        503,
        Shape::Frame(Frame::ResponseFailed),
        None,
        Code::Fixed("server_error"),
        None,
        Words::Hinted,
        false,
        false,
    );
    const R_FAILED_500: Want = (
        500,
        Shape::Frame(Frame::ResponseFailed),
        None,
        Code::Fixed("server_error"),
        None,
        Words::AsIs,
        false,
        false,
    );
    const R_FAILED_400: Want = (
        400,
        Shape::Frame(Frame::ResponseFailed),
        None,
        Code::Fixed("server_error"),
        None,
        Words::AsIs,
        false,
        false,
    );

    /// EVERY `(route, phase, cause)` cell of BOTH routes is the Python arm for
    /// it - the assertion carries the cell's own citation.
    #[test]
    fn every_cell_is_the_python_arm_for_it() {
        let mut seen = 0;
        for route in [Route::Messages, Route::Responses] {
            for phase in [
                Phase::BeforeHeaders,
                Phase::AfterBeat,
                Phase::Start,
                Phase::Collected,
                Phase::Streamed,
            ] {
                for cause in all_causes() {
                    seen += 1;
                    let got = cell(route, phase, &cause);
                    let want = want(route, phase, &cause);
                    assert_eq!(
                        (
                            got.status.as_u16(),
                            got.shape,
                            got.kind,
                            got.code,
                            got.param,
                            got.words,
                            got.escape,
                            got.retry_after
                        ),
                        want,
                        "{route:?} {phase:?} {cause:?} - the Python line: {}",
                        got.cite
                    );
                    assert!(!got.cite.is_empty(), "every cell cites its Python");
                }
            }
        }
        assert_eq!(seen, 100, "two routes, five phases, ten causes");
    }

    /// `_died` (handler 449-451): the hint is written once while the router
    /// runs - a message that already carries it (the shared table's words
    /// arrive hinted) is not doubled - and a stopping router answers the bare
    /// `str(e)`, the shared table's hint taken off again.
    #[test]
    fn the_hint_follows_the_router_stopping() {
        let hinted = format!("the engine died{RESTART_HINT}");
        for message in ["the engine died", hinted.as_str()] {
            assert_eq!(
                super::hinted(message, false),
                "the engine died; the next request restarts it",
                "running: {message}"
            );
            assert_eq!(super::hinted(message, true), "the engine died", "stopping: {message}");
        }
    }

    /// The ten causes: the router's seven refusals and the engine's three
    /// failures, with a sample plain message on the death.
    fn all_causes() -> Vec<Cause> {
        vec![
            Cause::Refused(RefusalCause::ModelBusy),
            Cause::Refused(RefusalCause::RamShort),
            Cause::Refused(RefusalCause::GpuBusy),
            Cause::Refused(RefusalCause::EngineStuck),
            Cause::Refused(RefusalCause::EngineDied {
                plain_message: "the engine died".to_string(),
            }),
            Cause::Refused(RefusalCause::ModelUnavailable),
            Cause::Refused(RefusalCause::Other),
            Cause::Engine(EngineCause::Died),
            Cause::Engine(EngineCause::Failed),
            Cause::Engine(EngineCause::Refused),
        ]
    }

    fn want(route: Route, phase: Phase, cause: &Cause) -> Want {
        match route {
            Route::Messages => want_messages(phase, cause),
            Route::Responses => want_responses(phase, cause),
        }
    }

    fn want_messages(phase: Phase, cause: &Cause) -> Want {
        match (phase, cause) {
            (Phase::BeforeHeaders, Cause::Refused(RefusalCause::ModelBusy)) => M_BUSY,
            (Phase::BeforeHeaders, Cause::Refused(RefusalCause::RamShort)) => M_RETRY,
            (Phase::AfterBeat, Cause::Refused(RefusalCause::ModelBusy)) => M_BARE_BUSY,
            (Phase::AfterBeat, Cause::Refused(RefusalCause::EngineDied { .. })) => M_BARE_HINT,
            // A start-time engine error after a beat: primed re-raises it,
            // do_POST's plain arm builds the body, _stream_error writes it
            // bare (handler.py 418-430 over 851-856 / 863-867); a held death
            // is the loop's api_error frame (1633-1635).
            (Phase::AfterBeat, Cause::Engine(EngineCause::Failed)) => (
                500,
                Shape::Frame(Frame::AnthropicBare),
                Some("server_error"),
                Code::None,
                None,
                Words::AsIs,
                false,
                false,
            ),
            (Phase::AfterBeat, Cause::Engine(EngineCause::Refused)) => (
                400,
                Shape::Frame(Frame::AnthropicBare),
                Some("invalid_request_error"),
                Code::None,
                None,
                Words::AsIs,
                false,
                false,
            ),
            (Phase::Start, Cause::Engine(EngineCause::Died)) => M_HOLD,
            (Phase::Start, Cause::Engine(EngineCause::Failed)) => M_START_500,
            (Phase::Start, Cause::Engine(EngineCause::Refused)) => M_START_400,
            // The two deaths the hint rides, and the collect's engine arms -
            // the cells the table reaches by delegation carry these too.
            (
                Phase::BeforeHeaders | Phase::Collected,
                Cause::Refused(RefusalCause::EngineDied { .. }) | Cause::Engine(EngineCause::Died),
            ) => M_HINT,
            (Phase::BeforeHeaders | Phase::Collected, Cause::Engine(EngineCause::Failed)) => M_500,
            (Phase::BeforeHeaders | Phase::Collected, Cause::Engine(EngineCause::Refused)) => M_400,
            (Phase::AfterBeat | Phase::Streamed, Cause::Engine(EngineCause::Died)) => M_API_DIED,
            (Phase::Streamed, Cause::Engine(EngineCause::Failed)) => M_API_500,
            (Phase::Streamed, Cause::Engine(EngineCause::Refused)) => M_API_400,
            // The unreachable cells carry the nearest reachable phase's.
            (Phase::BeforeHeaders, Cause::Refused(_)) => M_SERVER,
            (Phase::AfterBeat, Cause::Refused(_)) => M_BARE,
            (Phase::Start | Phase::Collected, Cause::Refused(_)) => want_messages(Phase::BeforeHeaders, cause),
            (Phase::Streamed, Cause::Refused(_)) => want_messages(Phase::AfterBeat, cause),
        }
    }

    fn want_responses(phase: Phase, cause: &Cause) -> Want {
        match (phase, cause) {
            (Phase::BeforeHeaders, Cause::Refused(RefusalCause::ModelBusy)) => R_BUSY,
            (Phase::BeforeHeaders, Cause::Refused(RefusalCause::RamShort)) => R_RETRY,
            (Phase::BeforeHeaders, Cause::Refused(RefusalCause::GpuBusy | RefusalCause::EngineStuck)) => R_SERVER_4K,
            // `_died` (449-451) on the do_POST and collect arms (877, 1182).
            (Phase::BeforeHeaders | Phase::Collected, Cause::Engine(EngineCause::Died)) => (
                503,
                Shape::Body(Body::Responses),
                Some("server_error"),
                Code::Fixed("server_error"),
                None,
                Words::Hinted,
                false,
                false,
            ),
            (Phase::BeforeHeaders, Cause::Refused(RefusalCause::EngineDied { .. })) => R_DIED_PLAIN,
            (Phase::AfterBeat, Cause::Refused(RefusalCause::ModelBusy)) => R_BARE_BUSY,
            (Phase::AfterBeat, Cause::Refused(RefusalCause::GpuBusy | RefusalCause::EngineStuck)) => R_BARE_4K,
            (Phase::AfterBeat, Cause::Refused(RefusalCause::EngineDied { .. })) => R_BARE_DIED,
            // A start-time engine error after a beat: an EngineError reaches
            // do_POST's Responses body (code server_error, 851-853), a plain
            // ValueError _responses' own arm (the context code, 1175-1177);
            // _stream_error writes either as the bare Responses frame
            // (425-427). A held death is the loop's response.failed.
            (Phase::AfterBeat, Cause::Engine(EngineCause::Failed)) => (
                500,
                Shape::Frame(Frame::ResponsesBare),
                Some("error"),
                Code::Fixed("server_error"),
                None,
                Words::AsIs,
                false,
                false,
            ),
            (Phase::AfterBeat, Cause::Engine(EngineCause::Refused)) => (
                400,
                Shape::Frame(Frame::ResponsesBare),
                Some("error"),
                Code::ContextIfNamed,
                None,
                Words::AsIs,
                false,
                false,
            ),
            (Phase::AfterBeat, Cause::Engine(EngineCause::Died)) => want_responses(Phase::Streamed, cause),
            (Phase::Start, Cause::Engine(EngineCause::Died)) => R_HOLD,
            (Phase::Start, Cause::Engine(EngineCause::Failed)) => R_START_500,
            (Phase::Start, Cause::Engine(EngineCause::Refused)) => R_START_400,
            (Phase::BeforeHeaders | Phase::Collected, Cause::Engine(EngineCause::Failed)) => R_500_4K,
            (Phase::BeforeHeaders | Phase::Collected, Cause::Engine(EngineCause::Refused)) => R_REFUSED,
            // `_died` on the loop's arms (1132, 1225).
            (Phase::Streamed, Cause::Engine(EngineCause::Died)) => R_FAILED,
            (Phase::Streamed, Cause::Engine(EngineCause::Failed)) => R_FAILED_500,
            (Phase::Streamed, Cause::Engine(EngineCause::Refused)) => R_FAILED_400,
            (Phase::BeforeHeaders, Cause::Refused(_)) => R_SERVER,
            (Phase::AfterBeat, Cause::Refused(_)) => R_BARE,
            (Phase::Start | Phase::Collected, Cause::Refused(_)) => want_responses(Phase::BeforeHeaders, cause),
            (Phase::Streamed, Cause::Refused(_)) => want_responses(Phase::AfterBeat, cause),
        }
    }
}
