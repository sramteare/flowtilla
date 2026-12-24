//! Bodies and replies: the Python's JSON writers, the control body caps, the
//! R2.2 card-number checks and the bounded awaits of a router answer.

use std::collections::BTreeSet;
use std::time::Duration;

use axum::body::Bytes;
use axum::extract::Request;
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use flowtilla_api::errors::py_string;
use flowtilla_api::errors::{retry_after_secs, status_and_body};
use flowtilla_router::api::{Card, Reply, ReplyWaiter, RouterError};
use futures_util::TryStreamExt;

use super::Shared;

/// The Python's `CONTROL_BODY_MAX` (`serve/handler.py` 46): the body limit of
/// every control route.
pub const CONTROL_BODY_MAX: usize = 64 << 10;

/// The Python's `_size_text(64 << 10)` (`serve/handler.py` 116-117): the
/// control cap as the 413 names it.
const CONTROL_SIZE_TEXT: &str = "64 KiB";

/// The Python's `HTTP_BODY_S` (`serve/handler.py` 96): `timeout =
/// HTTP_BODY_S` (158) is put on the connection by `setup`, so every body read
/// carries the deadline, and `_read` (225-231) turns a read that stops
/// arriving into the 408 `BadBody` the `except BadBody` arm (857-862) answers.
/// The JSON control bodies read under [`bounded_body_bytes`] with this bound.
const HTTP_BODY_S: Duration = Duration::from_secs(60);

/// The 2 s `_control_body` drops the connection timeout to while it reads the
/// body it throws away (`serve/handler.py` 944, the `BadBody` arm at
/// 950-952): the drained `/load` and `/unload` bodies stand under the shorter
/// bound, the same 408 and all.
const CONTROL_BODY_IDLE: Duration = Duration::from_secs(2);

/// A control body, read whole within `idle` of silence per chunk and at most
/// `cap` bytes: the chat body's reader in the Python's shape - the connection
/// carries the deadline (`serve/handler.py` 158), `_read` (225-231) turns a
/// read that stops arriving into the 408 `BadBody`, and the `except BadBody`
/// arm (857-862) answers it `invalid_request_error` with the connection
/// closed. The deadline is per chunk, not total: a slow client that keeps
/// sending is never cut off (`serve/handler.py` 91-96).
///
/// The two refusals are the Python's two answers and they are not the same
/// one. Running past `cap` is `over_cap`: the cap's own sentence, `_body`
/// 290-292 for the JSON routes and `_control_body` 940 for the drained ones.
/// A body the server cannot read at all - an announced `Content-Length` that
/// ends early, a malformed chunk - is `unreadable`: the 400 `_body` 294-295
/// ("the request body ended before Content-Length bytes arrived") and
/// `_control_body` 958-960 ("incomplete control request body") give for it.
/// Answering the cap's 413 for a body that merely did not arrive was the old
/// shape: one closure served both arms.
///
/// A malformed *chunk* is the one case the Python words differently again
/// (`_read_chunked` 244-277: "malformed chunked request body" and its
/// siblings, all 400); hyper surfaces it through the same stream error as a
/// short `Content-Length`, so it takes the caller's `unreadable` 400 - the
/// status and the shape are Python's, the sentence is the short-read one.
async fn bounded_body_bytes(
    req: Request,
    cap: usize,
    idle: Duration,
    over_cap: impl FnOnce() -> Response,
    unreadable: impl FnOnce() -> Response,
) -> Result<Bytes, Response> {
    let mut stream = req.into_body().into_data_stream();
    let mut whole: Vec<u8> = Vec::new();
    loop {
        let arrived = tokio::time::timeout(idle, stream.try_next()).await;
        let Ok(next) = arrived else {
            return Err(stalled_body());
        };
        match next {
            Ok(Some(part)) => whole.extend_from_slice(&part),
            Ok(None) => return Ok(Bytes::from(whole)),
            Err(_) => return Err(unreadable()),
        }
        if whole.len() > cap {
            return Err(over_cap());
        }
    }
}

/// The answer of a body that stopped arriving: the `BadBody(408, ...)` the
/// chat body's reader answers for the same Python read (`serve/handler.py`
/// 225-231, 857-862) - 408 with the `invalid_request_error` shape, then the
/// connection closes, `Connection: close` being that close on the wire.
fn stalled_body() -> Response {
    let mut response = json_response(
        StatusCode::REQUEST_TIMEOUT,
        &err_body("invalid_request_error", "the request body stopped arriving"),
    );
    response
        .headers_mut()
        .insert(header::CONNECTION, HeaderValue::from_static("close"));
    response
}
// The JSON writer: `serve/handler.py` 434-444 answers `json.dumps(obj,
// ensure_ascii=False)` with `Content-Type: application/json`, and the bodies
// are built by hand so the key order is the Python's (`serde_json`'s map
// sorts). `flowtilla-api` owns the writers of the strings and of the error
// bodies (closing task C3): this file re-exports them instead of carrying a
// second copy, and reuses its mapping through `status_and_body`.

/// The Python's `json.dumps(..., ensure_ascii=False)` string writer: the
/// `flowtilla-api` one, reused, not a second writer beside it.
pub(crate) use flowtilla_api::errors::py_string as q;

/// Python's `json.dumps(..., ensure_ascii=True)` string writer, used by the
/// Messages error frames and `KoboldCpp`'s stream frames.
/// The Messages stream loop's error frames write `json.dumps(err)` with its
/// default escaping (`serve/handler.py` 1634, 1637), so non-ASCII rides as
/// `\uXXXX` - surrogate pairs past the BMP - while the content frames and
/// `_stream_error` write the text raw (`ensure_ascii=False`, 424, 426,
/// 1627-1628) and keep [`py_string`]'s words.
pub(crate) fn json_ascii(text: &str) -> String {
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

/// The OpenAI-shaped error body with a type, in the Python's key order: the
/// `flowtilla-api` one, reused (closing task C3 deleted this file's and the
/// chat route's copies of it), so the error body has one writer in the
/// workspace.
///
/// Python: `serve/handler.py` 845-848 (`except ValueError`) and its siblings.
pub(crate) use flowtilla_api::errors::err_body;

/// The bare `{"error": {"message": ...}}` the Python answers without a type
/// (`serve/handler.py` 612, 678, 705 and the `model not found` 404s): the
/// `flowtilla-api` one, reused, as with [`err_body`].
pub(crate) use flowtilla_api::errors::msg_body;

/// The `_json` writer of `serve/handler.py` 434-444.
pub(crate) fn json_response(status: StatusCode, body: &str) -> Response {
    (status, [(header::CONTENT_TYPE, "application/json")], body.to_string()).into_response()
}

/// A value as `CPython`'s `json.dumps(value, ensure_ascii=False)` writes it
/// (`serve/handler.py` 439 `_json` and `serve/api/logs.py` 30 both dump with
/// the default separators): the value's own key order - `serde_json` preserves
/// it in this build - one space after every `:` and `,`, [`py_string`]'s
/// escaping for strings, and `serde_json`'s own rendering for numbers, bools
/// and null, which is the Python's for the figures the server's rings carry.
pub(crate) fn py_dumps(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::Object(map) => {
            let parts: Vec<String> = map
                .iter()
                .map(|(key, val)| format!("{}: {}", py_string(key), py_dumps(val)))
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
        serde_json::Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(py_dumps).collect();
            format!("[{}]", parts.join(", "))
        }
        serde_json::Value::String(text) => py_string(text),
        serde_json::Value::Number(number) => number.to_string(),
        serde_json::Value::Bool(flag) => flag.to_string(),
        serde_json::Value::Null => "null".to_string(),
    }
}

/// Python: `serve/handler.py` 400-412 - a `{"status": ...}` answer.
pub(crate) fn status_json(status: StatusCode, name: &str) -> Response {
    json_response(status, &format!("{{\"status\": {}}}", q(name)))
}
// The bodies: the Python reads a control body with `_control_body` (its own
// 64 KiB sentence) and every other control route through `_body` with the
// control cap.

/// `serve/handler.py` 929-961 `_control_body` for `/load` and `/unload`: the
/// body is read and thrown away, but its `Content-Length` is checked first
/// with the control route's own messages.
///
/// The figure is read as an `i128`, not an `i64`: Python's `int()` (935) is
/// unbounded and its test is `0 <= length <= CONTROL_BODY_MAX` (939), so a
/// `Content-Length` past `i64::MAX` is still a number - and one over the cap,
/// which is the 413 at 940, not the 400 at 937. `i64` stopped being a number
/// at `i64::MAX + 1` and answered the 400 for it. A `u64` parse would fix
/// that and break the other half of 939: `-1` is a number Python refuses with
/// the 413, and an unsigned parse cannot read it at all.
pub(crate) fn control_body(content_length: Option<&str>) -> Result<(), Response> {
    let raw = content_length.unwrap_or("0");
    let Ok(length) = raw.trim().parse::<i128>() else {
        return Err(json_response(
            StatusCode::BAD_REQUEST,
            &msg_body("invalid Content-Length"),
        ));
    };
    let cap = i128::try_from(CONTROL_BODY_MAX).unwrap_or(i128::MAX);
    if !(0..=cap).contains(&length) {
        return Err(control_too_large());
    }
    Ok(())
}

/// The 413 of `serve/handler.py` 939-941: the control route's own sentence,
/// by the announced `Content-Length` and by the drained read running past the
/// cap; the JSON routes' read answers their own 413.
fn control_too_large() -> Response {
    json_response(
        StatusCode::PAYLOAD_TOO_LARGE,
        &msg_body(&format!("control request body is limited to {CONTROL_SIZE_TEXT}")),
    )
}

/// The 400 of `serve/handler.py` 958-960: `_control_body`'s read came up short
/// (`complete = len(self.rfile.read(length)) == length` false, 949), so the
/// body was announced and did not arrive. It is the bare `{"error":
/// {"message": ...}}` with no type, and not the cap's 413 - the 413 at 940 is
/// for a body that is *too big*, announced by its own `Content-Length` before
/// a byte is read.
fn incomplete_control_body() -> Response {
    json_response(StatusCode::BAD_REQUEST, &msg_body("incomplete control request body"))
}

/// `_control_body` reads the body it throws away under its own 64 KiB cap
/// (`serve/handler.py` 945-947) - so the cap must guard the bytes too, not
/// only the header - and under the 2 s it drops the connection timeout to
/// (`serve/handler.py` 944-952). The read is [`bounded_body_bytes`], the chat
/// body's reader in shape: a body that stops arriving is the `BadBody` 408
/// (`serve/handler.py` 225-231), not a handler parked for the life of the
/// connection, and one that cannot be read at all is the 400 of 958-960, not
/// the cap's 413. The `Content-Length` pre-check with the control route's own
/// messages stays in the route (`control_body`).
pub(crate) async fn drain_control_body(req: Request) -> Result<(), Response> {
    bounded_body_bytes(
        req,
        CONTROL_BODY_MAX,
        CONTROL_BODY_IDLE,
        control_too_large,
        incomplete_control_body,
    )
    .await
    .map(|_| ())
}

/// The 413 of `serve/handler.py` 290-292 through the `except BadBody` arm
/// (857-862): the JSON control routes' cap, typed `invalid_request_error`.
fn json_too_large() -> Response {
    json_response(
        StatusCode::PAYLOAD_TOO_LARGE,
        &err_body(
            "invalid_request_error",
            &format!("the request body is larger than {CONTROL_SIZE_TEXT}"),
        ),
    )
}

/// The 400 of `serve/handler.py` 294-295: `_body` read the announced
/// `Content-Length` and the connection ended first. Through the `except
/// BadBody` arm (857-862), so typed.
fn truncated_body() -> Response {
    json_response(
        StatusCode::BAD_REQUEST,
        &err_body(
            "invalid_request_error",
            "the request body ended before Content-Length bytes arrived",
        ),
    )
}

/// The 400 of `serve/handler.py` 286-289: a `Content-Length` that is not a
/// number, or a negative one. Also through the `except BadBody` arm.
fn invalid_announced_length() -> Response {
    json_response(
        StatusCode::BAD_REQUEST,
        &err_body("invalid_request_error", "invalid Content-Length"),
    )
}

/// `serve/handler.py` 284-292, the header half of `_body`: the announced
/// `Content-Length` is read and refused **before a byte of the body is read**.
/// The cap's 413 goes out at once - the Python sets `close_connection` and
/// raises without allocating or reading, which is the whole point of checking
/// the header first - and a figure that is not a number, or a negative one, is
/// the 400 of 286-289. An absent header is Python's `0` (285) and passes.
///
/// This is the check `/load` and `/unload` already had through
/// [`control_body`]; the JSON control routes went straight to the read and so
/// parked for `HTTP_BODY_S` on a client that announced a gigabyte and sent
/// nothing, instead of answering 413.
fn announced_within_cap(headers: &HeaderMap) -> Result<(), Response> {
    let Some(value) = headers.get(header::CONTENT_LENGTH) else {
        return Ok(());
    };
    let Ok(raw) = value.to_str() else {
        return Err(invalid_announced_length());
    };
    let Ok(length) = raw.trim().parse::<i128>() else {
        return Err(invalid_announced_length());
    };
    if length < 0 {
        return Err(invalid_announced_length());
    }
    if length > i128::try_from(CONTROL_BODY_MAX).unwrap_or(i128::MAX) {
        return Err(json_too_large());
    }
    Ok(())
}

/// A control route's JSON body: `serve/handler.py` 654-658 - the control cap
/// (the `_body` 413), read under the `HTTP_BODY_S` deadline (96, 158) by
/// [`bounded_body_bytes`], then `json.loads`, then "send a JSON object". A
/// parse failure is the 400 `invalid_request_error` of the `except ValueError`
/// arm (845-848); the message text is `serde_json`'s, Python's is `json`'s.
///
/// The announced `Content-Length` is pre-checked first ([`announced_within_cap`],
/// `_body` 284-292), so an oversize is a 413 with no read at all, and a body
/// that cannot be read is the 400 of 294-295 rather than the cap's 413.
pub(crate) async fn json_control_body(req: Request) -> Result<serde_json::Map<String, serde_json::Value>, Response> {
    let (parts, body) = req.into_parts();
    announced_within_cap(&parts.headers)?;
    let body = bounded_body_bytes(
        Request::from_parts(parts, body),
        CONTROL_BODY_MAX,
        HTTP_BODY_S,
        json_too_large,
        truncated_body,
    )
    .await?;
    if body.is_empty() {
        return Ok(serde_json::Map::new());
    }
    match serde_json::from_str::<serde_json::Value>(&String::from_utf8_lossy(&body)) {
        Err(e) => Err(json_response(
            StatusCode::BAD_REQUEST,
            &err_body("invalid_request_error", &e.to_string()),
        )),
        Ok(serde_json::Value::Object(fields)) => Ok(fields),
        Ok(_) => Err(json_response(
            StatusCode::BAD_REQUEST,
            &err_body("invalid_request_error", "send a JSON object"),
        )),
    }
}

// The bounded router awaits.

/// The 503 a command that ran out its bound is answered with: the bound
/// `ServerConfig::control_wait` puts on every await of the router's answer.
///
/// One source for both readers - [`await_reply`] renders it into the complete
/// answer the control routes and a collected generation get, and
/// `routes::turn`'s streamed wait keeps it as data so the route's own format
/// writes the body.
pub(crate) const AWAIT_BOUND: &str = "the router did not answer within its bound";

/// The 503 a command the actor ended without answering is answered with, and
/// one source for the same two readers [`AWAIT_BOUND`] is.
pub(crate) const AWAIT_CLOSED: &str = "the router ended the command without an answer";

/// Await a command's answer within `control_wait`; the Python's control routes
/// block their handler thread, ours answer the bounded-wait 503 the rules of
/// `docs/design.md` §3.1 demand (a full work channel answers at once -
/// back-pressure at the HTTP layer, §3.3).
pub(crate) async fn await_reply(shared: &Shared, waiter: ReplyWaiter) -> Result<Reply, Response> {
    match tokio::time::timeout(shared.cfg.control_wait, waiter).await {
        Err(_elapsed) => Err(json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &err_body("server_error", AWAIT_BOUND),
        )),
        Ok(Err(RouterError::Closed)) => Err(json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &err_body("server_error", AWAIT_CLOSED),
        )),
        Ok(Err(err)) => Err(router_error_response(err)),
        Ok(Ok(reply)) => Ok(reply),
    }
}

/// A command that never reached the actor (a full channel, a gone actor): the
/// 503 `server_error`, the shape every Python 503 carries.
pub(crate) fn router_error_response(err: RouterError) -> Response {
    json_response(
        StatusCode::SERVICE_UNAVAILABLE,
        &err_body("server_error", &err.to_string()),
    )
}

/// The sentence of a `Reply` no route asked for: the router answered another
/// command's shape.
///
/// One source. [`confused_reply`] renders it into the 500 the control routes
/// answer, and `routes::turn` keeps it as data so a generation answers the same
/// refusal through the route's own format.
pub(crate) fn confused_sentence(route: &str, reply: &Reply) -> String {
    format!("the router answered {reply} to a {route}")
}

/// A `Reply` no route asked for: the router answered another command's shape.
/// The Python has no such case (one thread, one command); it is the 500 its
/// `except EngineError`-shaped arm would give, with the variant named.
pub(crate) fn confused_reply(route: &str, reply: &Reply) -> Response {
    json_response(
        StatusCode::INTERNAL_SERVER_ERROR,
        &err_body("server_error", &confused_sentence(route, reply)),
    )
}

/// A refusal as an answer: the status, the body text, and the `Retry-After` of
/// `retry_after` seconds. This is the ONE place in the server a `Retry-After`
/// goes onto a response (rule R4.10): the figure has its one source in
/// `flowtilla-api`'s [`retry_after_secs`] (a refused request) or in
/// `flowtilla_router::bounds::RETRY_AFTER_S` (the start-up 503 of rule R5.1),
/// and every door that answers a refusal builds its answer here -
/// [`outcome_response`], the chat route's streamed-refusal answer, and
/// `super::starting_response`. `None` answers bare, as every refusal that is
/// not the RAM one does (`serve/handler.py` 845-853).
pub(crate) fn refusal_answer(status: StatusCode, body: &str, retry_after: Option<u64>) -> Response {
    let mut response = json_response(status, body);
    let Some(secs) = retry_after else { return response };
    if let Ok(value) = HeaderValue::from_str(&secs.to_string()) {
        response.headers_mut().insert(header::RETRY_AFTER, value);
    }
    response
}

/// `flowtilla-api`'s one mapping, as a `Response`: the status and the body of
/// [`status_and_body`], and the `Retry-After` of [`retry_after_secs`] where a
/// refusal carries one - the RAM refusal's 503 asks for a retry (rule R4.10),
/// every other answers bare (`serve/handler.py` 845-853).
pub(crate) fn outcome_response(outcome: &flowtilla_router::api::Outcome) -> Response {
    let (code, body) = status_and_body(outcome);
    let status = StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    refusal_answer(status, &body, retry_after_secs(outcome))
}
/// The Python's `card_numbers` (`serve/router.py` 88-99), rule R2.2 step 4:
/// the list checks of a reserve/release body, in the Python's message order
/// (every item's type before any range), sorted and deduplicated.
pub(crate) fn card_numbers(key: &str, value: &serde_json::Value, card_count: u32) -> Result<Vec<Card>, Response> {
    let list_message = || {
        json_response(
            StatusCode::BAD_REQUEST,
            &err_body(
                "invalid_request_error",
                &format!("\"{key}\": a list of card numbers, like [1]"),
            ),
        )
    };
    let items = match value {
        serde_json::Value::Array(items) if !items.is_empty() => items,
        serde_json::Value::Null
        | serde_json::Value::Bool(_)
        | serde_json::Value::Number(_)
        | serde_json::Value::String(_)
        | serde_json::Value::Array(_)
        | serde_json::Value::Object(_) => return Err(list_message()),
    };
    // Every item's type first, as Python's `any()` scans the whole list
    // before its range check.
    let mut cards: Vec<i64> = Vec::with_capacity(items.len());
    for item in items {
        match item {
            serde_json::Value::Number(n) => {
                let Some(v) = n.as_i64() else {
                    return Err(whole_numbers(key));
                };
                cards.push(v);
            }
            serde_json::Value::Null
            | serde_json::Value::Bool(_)
            | serde_json::Value::String(_)
            | serde_json::Value::Array(_)
            | serde_json::Value::Object(_) => return Err(whole_numbers(key)),
        }
    }
    for card in &cards {
        if *card < 0 || *card >= i64::from(card_count) {
            return Err(json_response(
                StatusCode::BAD_REQUEST,
                &err_body(
                    "invalid_request_error",
                    &format!("\"{key}\": this server has no card {card}"),
                ),
            ));
        }
    }
    let unique: BTreeSet<Card> = cards
        .into_iter()
        .map(|c| u32::try_from(c).unwrap_or_default())
        .collect();
    Ok(unique.into_iter().collect())
}

/// `serve/router.py` 94: the `card_numbers` message for a non-whole item.
fn whole_numbers(key: &str) -> Response {
    json_response(
        StatusCode::BAD_REQUEST,
        &err_body(
            "invalid_request_error",
            &format!("\"{key}\": card numbers are whole numbers, as nvidia-smi numbers them"),
        ),
    )
}

/// The bare `model not found` 404 of the load routes (`serve/handler.py` 675).
pub(crate) fn err_body_plain_not_found() -> String {
    msg_body("model not found")
}
