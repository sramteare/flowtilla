//! The outcome/error to HTTP status and body mapping (single source,
//! `docs/plan.md` §3, task 6).
//!
//! Python: the `except` arms of `serve/handler.py`'s request paths
//! (L868-L877 for a chat request, L638-L667 for the control routes) and the
//! `_json` writer (L434-L444), which is `json.dumps(obj, ensure_ascii=False)`.
//! The bodies here are that writer's text, byte for byte, so a client sees the
//! same bytes from either server.
//!
//! `docs/design.md:382-384` is the same table in prose.

use std::fmt::Write;

use flowtilla_engine::outcome::EngineError;
use flowtilla_router::api::{Outcome, RETRY_AFTER_S};
use serde_json::Value;

/// Python: `serve/handler.py:449-451` `_died` - while the server runs, an error
/// the engine died of promises the next request starts it again. A pure
/// function has no server to ask, so the running server's answer is the one
/// mapped here (`router.stopping` is true only while the process exits).
const DIED_HINT: &str = "; the next request restarts it";

/// Python: `serve/service.py:798-800` wraps a refused wake in `GpuBusy` with
/// this prefix in front of the engine's own reason.
const WAKE_PREFIX: &str = "the model cannot wake: ";

/// A JSON string as Python's `json.dumps` writes it with `ensure_ascii=False`:
/// `\"` `\\` and the control characters escaped, everything else as it stands.
///
/// `pub` for the same writer in the server's route bodies: one Python string
/// writer in the workspace, not two.
///
/// Python: `json.dumps` (the writer of `serve/handler.py:439`).
#[must_use]
pub fn py_string(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// A JSON value as `json.dumps(value, sort_keys=True, ensure_ascii=False)`
/// writes it: keys of an object in sorted order, one space after every `:` and
/// `,`, `null`/`true`/`false` for the JSON scalars.
///
/// Python: `serve/handler.py:344` (the pool prefix of a chat request).
pub(crate) fn py_dumps_sorted(value: &Value) -> String {
    match value {
        Value::Object(fields) => {
            // The Python sorts the keys of every object. `serde_json` keeps them
            // sorted on its own unless some crate in the build asked for
            // `preserve_order`, so the sort is what answers a repeated name in a
            // request's JSON.
            let mut keys: Vec<&String> = fields.keys().collect();
            keys.sort();
            let parts: Vec<String> = keys
                .iter()
                .map(|key| format!("{}: {}", py_string(key), py_dumps_sorted(&fields[*key])))
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
        Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(py_dumps_sorted).collect();
            format!("[{}]", parts.join(", "))
        }
        Value::String(text) => py_string(text),
        // `null`, `true`, `false` and a number: `json.dumps` writes them as JSON does.
        scalars @ (Value::Null | Value::Bool(_) | Value::Number(_)) => scalars.to_string(),
    }
}

/// The OpenAI-shaped error body every one of these refusals answers with:
/// `{"error": {"type": ..., "message": ...}}`, in the Python's key order.
///
/// `pub` for the same body in the server's route bodies (closing task C3, which
/// deleted the server's copy of it): one error-body writer in the workspace,
/// not two, as with [`py_string`].
///
/// Python: `serve/handler.py:869,873,877`.
#[must_use]
pub fn err_body(kind: &str, message: &str) -> String {
    format!(
        "{{\"error\": {{\"type\": {}, \"message\": {}}}}}",
        py_string(kind),
        py_string(message)
    )
}

/// The bare `{"error": {"message": ...}}` the Python answers without a type:
/// the other error body of its request paths, also with one writer in the
/// workspace (closing task C3 deleted the server's copy of it).
///
/// Python: `serve/handler.py:612, 678, 705` and the `model not found` 404s.
#[must_use]
pub fn msg_body(message: &str) -> String {
    format!("{{\"error\": {{\"message\": {}}}}}", py_string(message))
}

/// An error the engine died of, with the restart hint behind it.
fn died(message: &str) -> String {
    format!("{message}{DIED_HINT}")
}

/// An error as **data**: the status it answers with, the `OpenAI` error `type`
/// and the message - the three [`err_body`] renders, and the only three a
/// refusal needs.
///
/// `pub` because the routes that answer a refusal are another crate
/// (`flowtilla-server`), and there is no narrower path: `pub(crate)` stops at
/// this crate, and a route of an API that is not `OpenAI`'s builds its own error
/// frame out of these three fields instead of parsing `OpenAI`'s JSON back apart
/// to reach the type and the message.
///
/// `#[non_exhaustive]`: the table below is the only thing that builds one, and a
/// caller reads the three fields and renders them. Keeping construction inside
/// this crate is what lets a fourth figure join the table without every route
/// breaking.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ErrorData {
    /// The status the answer carries.
    pub status: u16,
    /// The error `type` - `OpenAI`'s word for the kind of failure.
    pub kind: String,
    /// What went wrong, in the words the answer gives the client.
    pub message: String,
}

impl ErrorData {
    /// The `OpenAI` body this error is: [`err_body`] of the two.
    #[must_use]
    pub fn body(&self) -> String {
        err_body(&self.kind, &self.message)
    }
}

/// The status and the body text the Python answers a refused request with.
///
/// [`status_and_body`] renders [`outcome_error_data`]; the table itself lives
/// there, so a route of another API answers the same refusal in its own words
/// and the `OpenAI` bytes do not move.
///
/// The header a 503 carries is [`retry_after_secs`]'s, not this function's: it
/// answers a body, and the route adds the header.
#[must_use]
pub fn status_and_body(outcome: &Outcome) -> (u16, String) {
    let data = outcome_error_data(outcome);
    (data.status, data.body())
}

/// The router's refusal as data: the status, the error `type` and the message.
///
/// Every `Outcome` variant is named here: a new one does not compile until it
/// is mapped (`docs/design.md:382-384`).
///
/// The arms are separate although several answer the same way, because the
/// variants are (`serve/handler.py` catches them in one tuple too).
#[must_use]
#[allow(clippy::match_same_arms)]
pub fn outcome_error_data(outcome: &Outcome) -> ErrorData {
    match outcome {
        // Python: `handler.py:874-875` (`except (GpuBusy, EngineStarting,
        // ModelUnavailable)`) -> 503 `server_error`. `engine_refused` is the
        // router's own reading of *which* refusal this is - a live engine's
        // `EngineError::Failed`, or the cards blocking a wake - and Python's
        // `GpuBusy` carries neither: both answer the same status with the same
        // body, so the field is named here and not mapped.
        Outcome::GpuBusy {
            message,
            engine_refused: _,
        } => ErrorData {
            status: 503,
            kind: "server_error".to_string(),
            message: message.clone(),
        },
        // Python: `handler.py:845-846` catches `RamShort` BEFORE `GpuBusy` and
        // answers `_starting` - 503 `server_error` with `Retry-After` (rule
        // R4.10). The body is the text F2's `load_failure` built and the variant
        // carries, which names the model twice: `"<m> did not load: <m> needs
        // ..."`. `design.md:209` (#7) is the same decision.
        Outcome::RamShort { .. } => ErrorData {
            status: 503,
            kind: "server_error".to_string(),
            message: outcome.to_string(),
        },
        // Python: the same arm as `GpuBusy` (`handler.py:874-875`), raised at
        // `serve/router.py:574` with the start-up check's reason.
        Outcome::ModelUnavailable { message } => ErrorData {
            status: 503,
            kind: "server_error".to_string(),
            message: message.clone(),
        },
        // Python: `handler.py:876-877` -> 503 with `_died`'s restart hint.
        Outcome::EngineDied { message } => ErrorData {
            status: 503,
            kind: "server_error".to_string(),
            message: died(message),
        },
        // Python: `handler.py:878-879` -> 503; an engine that cannot be ended is
        // not one the next request restarts, so the hint stays off.
        Outcome::EngineStuck { message } => ErrorData {
            status: 503,
            kind: "server_error".to_string(),
            message: message.clone(),
        },
        // Python: `handler.py:868-869` -> 409 with its own error type.
        Outcome::ModelBusy { message } => ErrorData {
            status: 409,
            kind: "model_busy".to_string(),
            message: message.clone(),
        },
    }
}

/// The `Retry-After` a refusal's 503 carries, in seconds, or `None` where the
/// Python answers that 503 without the header.
///
/// Python: `handler.py:430-431` `_starting` answers a `RamShort` with
/// `{"Retry-After": str(RETRY_AFTER_S)}` (`serve/startup.py:16`), and every
/// request path catches `RamShort` before `GpuBusy` for it (L645-646, L845-846,
/// L878-879, L1070-1071). The plain `GpuBusy` - including the quick 503 of
/// `_nowhere` (rule R1.10) - and every other 503 are answered bare
/// (`handler.py:847-853`). `docs/design.md:209` (#7) is the same decision.
///
/// A route turns this into the header beside [`status_and_body`]'s body; the
/// start-up 503 of rule R5.1 carries the same figure from
/// [`RETRY_AFTER_S`][flowtilla_router::api::RETRY_AFTER_S] directly.
#[must_use]
pub fn retry_after_secs(outcome: &Outcome) -> Option<u64> {
    match outcome {
        Outcome::RamShort { .. } => Some(RETRY_AFTER_S),
        Outcome::GpuBusy { .. }
        | Outcome::ModelUnavailable { .. }
        | Outcome::EngineDied { .. }
        | Outcome::EngineStuck { .. }
        | Outcome::ModelBusy { .. } => None,
    }
}

/// The status and the body text the Python answers a failed backend operation
/// with, for the engine's own errors as they reach the API.
///
/// [`engine_status_and_body`] renders [`engine_error_data`]; the table itself
/// lives there, so a route of another API answers the same failure in its own
/// words and the `OpenAI` bytes do not move.
///
/// Again every `EngineError` variant is named, and the arms stay separate
/// although three of them answer the same way.
#[must_use]
pub fn engine_status_and_body(error: &EngineError) -> (u16, String) {
    match engine_error_data(error) {
        Some(data) => (data.status, data.body()),
        // Python: `handler.py:663-667` - a control the engine cannot do answers
        // 501 with `{"status": "unsupported"}`, the sleep/wake body, not an error
        // object; the operation's name is not on the wire. That is the one
        // variant [`engine_error_data`] has no data for, which is why it returns
        // an `Option` rather than inventing an error object for it.
        None => (501, format!("{{\"status\": {}}}", py_string("unsupported"))),
    }
}

/// The engine's error as data: the status, the error `type` and the message.
///
/// `None` is [`EngineError::Unsupported`], the one variant whose answer is not an
/// error object - the control routes' 501 `{"status": "unsupported"}`, which
/// [`engine_status_and_body`] keeps. No generation can produce it: `Backend`'s
/// generate never raises it, and the backends raise it for sleep, wake, slots,
/// metrics and park only.
#[must_use]
#[allow(clippy::match_same_arms)]
pub fn engine_error_data(error: &EngineError) -> Option<ErrorData> {
    let data = match error {
        // The one variant whose answer is not an error object:
        // `engine_status_and_body` answers it `501 {"status": "unsupported"}`.
        EngineError::Unsupported(_) => return None,
        // Python: `EngineStartError` is an `EngineDied` subclass, so
        // `handler.py:876-877` answers it: 503 with the restart hint.
        EngineError::Start(message) => ErrorData {
            status: 503,
            kind: "server_error".to_string(),
            message: died(message),
        },
        // Python: `handler.py:876-877` -> 503 with `_died`'s restart hint.
        EngineError::Died { note } => ErrorData {
            status: 503,
            kind: "server_error".to_string(),
            message: died(note),
        },
        // Python: `handler.py:878-879` -> 503 `server_error`, no hint.
        EngineError::Stuck { .. } => ErrorData {
            status: 503,
            kind: "server_error".to_string(),
            message: error.to_string(),
        },
        // Python: `serve/service.py:798-800` raises the refusal as a `GpuBusy`
        // carrying the reason `Service._wake_vram_check` built
        // (`serve/service.py:814-832`): every short card named as
        // `GPU {g} needs {n} MiB and has {f} MiB free`, then the holders when it
        // read any. That reason is the engine's `Display` text, so it is handed
        // on here and rebuilt nowhere - the API only adds the wrapper's prefix.
        // -> `handler.py:874-875` 503.
        EngineError::WakeBlocked { .. } => ErrorData {
            status: 503,
            kind: "server_error".to_string(),
            message: format!("{WAKE_PREFIX}{error}"),
        },
        // Python: the busy answer is a `GpuBusy` on the wire
        // (`serve/engine/errors.py:74`, retried by `serve/router.py::_park`) -> 503.
        EngineError::Busy => ErrorData {
            status: 503,
            kind: "server_error".to_string(),
            message: error.to_string(),
        },
        // Python: the asleep refusal is the same `GpuBusy` on the wire: the
        // service holds the request in its FIFO and wakes the engine first
        // (`basalt @ 0db0a4faa, serve/service.py` 489-490), so the client sees
        // a bare 503 `server_error` like `Busy` - the `Display` text only, no
        // engine internals, no retry hint and no restart hint: the engine is
        // alive and wakes.
        EngineError::Asleep => ErrorData {
            status: 503,
            kind: "server_error".to_string(),
            message: error.to_string(),
        },
        // Python: an operation that ran out its bound ends the engine
        // (`serve/engine/process.py:2158-2162` `EngineSilent`, an `EngineDied`
        // subclass) -> `handler.py:876-877` 503 with the restart hint.
        EngineError::TimedOut { .. } => ErrorData {
            status: 503,
            kind: "server_error".to_string(),
            message: died(&error.to_string()),
        },
        // v0.10.0 `request_err`'s ContextOverflow: a coded context refusal
        // is the request's fault - 400 `invalid_request_error` with its
        // text (handler.py 863-867; the Messages route rewords it from the
        // counts, prompt.py 24-29).
        EngineError::ContextOverflow { message, .. } => ErrorData {
            status: 400,
            kind: "invalid_request_error".to_string(),
            message: message.clone(),
        },
        // new (LB3): the live engine refused *this* request with a client error.
        // Its 4xx and its own error `type` and `message` go straight to the
        // client (the OpenAI error shape the child sent), not a 503: a bad
        // request stays a 400, and the engine is alive so there is no restart
        // hint to add.
        EngineError::Failed {
            status: Some(s @ 400..=499),
            kind,
            message,
        } => ErrorData {
            status: *s,
            kind: kind.clone(),
            message: message.clone(),
        },
        // new (LB3b r4): the child engine's own HTTP 503 (llama.cpp/SGLang
        // "loading", overloaded) is its starting/busy signal: Python answers
        // the equivalents `EngineStarting`, `GpuBusy`, `ModelUnavailable` at
        // `handler.py:874-875` with a bare 503 `server_error` - no
        // `Retry-After` (that header is `_starting`'s, `handler.py:870-873`,
        // for `ServerStarting`/`RamShort`) and no restart hint - so a `Failed`
        // carrying 503 answers 503 `server_error` with its message unchanged.
        // LB4 note: an SGLang 503 can also mean the engine is wedged, not
        // loading.
        EngineError::Failed {
            status: Some(503),
            message,
            ..
        } => ErrorData {
            status: 503,
            kind: "server_error".to_string(),
            message: message.clone(),
        },
        // new (LB3b): every other `Failed` - no status (the IR-1/2/9 Basalt
        // DONE `"error"`/`"room"`, a malformed or cut-short stream) or a 5xx
        // other than the starting 503 above (500, 502, 504, ...) - is the
        // live engine failing *this* request, which is Python's
        // `EngineError` (`serve/engine/errors.py:57`, a sibling of the
        // death/busy `RuntimeError`s the arms above answer 503) ->
        // `handler.py:852-856`: 500 `server_error` with the message unchanged
        // ("the engine failed: not the request's fault"; the child's own 5xx
        // and error type do not pass through), on `/v1/responses`
        // `responses_error_body(str(e), "server_error", code="server_error")`
        // too - `handler.py:853-854` and the collected path `1184-1185` - and
        // on `/v1/messages` the same 500 branch (`833-834` dispatch into `852`,
        // `856`). Unlike a death there is no restart hint: the next request
        // goes to the same live engine.
        EngineError::Failed { message, .. } => ErrorData {
            status: 500,
            kind: "server_error".to_string(),
            message: message.clone(),
        },
    };
    Some(data)
}
