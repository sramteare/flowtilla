//! Bodies and replies: the Python's JSON writers, the control body caps, the
//! R2.2 card-number checks and the bounded awaits of a router answer.

use std::collections::BTreeSet;

use axum::extract::Request;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use flowtilla_api::errors::{retry_after_secs, status_and_body};
use flowtilla_router::actor::{ReplyWaiter, RouterError};
use flowtilla_router::core::types::{Card, Reply};

use super::Shared;

/// The Python's `CONTROL_BODY_MAX` (`serve/handler.py` 46): the body limit of
/// every control route.
pub const CONTROL_BODY_MAX: usize = 64 << 10;

/// The Python's `_size_text(64 << 10)` (`serve/handler.py` 116-117): the
/// control cap as the 413 names it.
const CONTROL_SIZE_TEXT: &str = "64 KiB";
// The JSON writer: `serve/handler.py` 434-444 answers `json.dumps(obj,
// ensure_ascii=False)` with `Content-Type: application/json`, and the bodies
// are built by hand so the key order is the Python's (`serde_json`'s map
// sorts). `flowtilla-api` owns the writers of the strings and of the error
// bodies (closing task C3): this file re-exports them instead of carrying a
// second copy, and reuses its mapping through `status_and_body`.

/// The Python's `json.dumps(..., ensure_ascii=False)` string writer: the
/// `flowtilla-api` one, reused, not a second writer beside it.
pub(crate) use flowtilla_api::errors::py_string as q;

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

/// Python: `serve/handler.py` 400-412 - a `{"status": ...}` answer.
pub(crate) fn status_json(status: StatusCode, name: &str) -> Response {
    json_response(status, &format!("{{\"status\": {}}}", q(name)))
}
// The bodies: the Python reads a control body with `_control_body` (its own
// 64 KiB sentence) and every other control route through `_body` with the
// control cap.

/// `serve/handler.py` 963-991 `_control_body` for `/load` and `/unload`: the
/// body is read and thrown away, but its `Content-Length` is checked first
/// with the control route's own messages.
pub(crate) fn control_body(content_length: Option<&str>) -> Result<(), Response> {
    let raw = content_length.unwrap_or("0");
    let Ok(length) = raw.trim().parse::<i64>() else {
        return Err(json_response(
            StatusCode::BAD_REQUEST,
            &msg_body("invalid Content-Length"),
        ));
    };
    if !(0..=i64::try_from(CONTROL_BODY_MAX).unwrap_or(i64::MAX)).contains(&length) {
        return Err(control_too_large());
    }
    Ok(())
}

/// The 413 of `serve/handler.py` 974-977: the control route's own sentence,
/// by header `Content-Length` or by the read bytes when there is none.
fn control_too_large() -> Response {
    json_response(
        StatusCode::PAYLOAD_TOO_LARGE,
        &msg_body(&format!("control request body is limited to {CONTROL_SIZE_TEXT}")),
    )
}

/// `_control_body` reads the body it throws away under its own 64 KiB cap
/// (`serve/handler.py` 977-981) - so the cap must guard the bytes too, not
/// only the header.
pub(crate) async fn drain_control_body(req: Request) -> Result<(), Response> {
    axum::body::to_bytes(req.into_body(), CONTROL_BODY_MAX)
        .await
        .map(|_| ())
        .map_err(|_| control_too_large())
}

/// A control route's JSON body: `serve/handler.py` 654-658 - the control cap
/// (the `_body` 413), then `json.loads`, then "send a JSON object". A parse
/// failure is the 400 `invalid_request_error` of the `except ValueError` arm
/// (845-848); the message text is `serde_json`'s, Python's is `json`'s.
pub(crate) async fn json_control_body(req: Request) -> Result<serde_json::Map<String, serde_json::Value>, Response> {
    let body = axum::body::to_bytes(req.into_body(), CONTROL_BODY_MAX)
        .await
        .map_err(|_| {
            json_response(
                StatusCode::PAYLOAD_TOO_LARGE,
                &err_body(
                    "invalid_request_error",
                    &format!("the request body is larger than {CONTROL_SIZE_TEXT}"),
                ),
            )
        })?;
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

/// Await a command's answer within `control_wait`; the Python's control routes
/// block their handler thread, ours answer the bounded-wait 503 the rules of
/// `docs/design.md` §3.1 demand (a full work channel answers at once -
/// back-pressure at the HTTP layer, §3.3).
pub(crate) async fn await_reply(shared: &Shared, waiter: ReplyWaiter) -> Result<Reply, Response> {
    match tokio::time::timeout(shared.cfg.control_wait, waiter).await {
        Err(_elapsed) => Err(json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &err_body("server_error", "the router did not answer within its bound"),
        )),
        Ok(Err(RouterError::Closed)) => Err(json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &err_body("server_error", "the router ended the command without an answer"),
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

/// A `Reply` no route asked for: the router answered another command's shape.
/// The Python has no such case (one thread, one command); it is the 500 its
/// `except EngineError`-shaped arm would give, with the variant named.
pub(crate) fn confused_reply(route: &str, reply: &Reply) -> Response {
    json_response(
        StatusCode::INTERNAL_SERVER_ERROR,
        &err_body("server_error", &format!("the router answered {reply} to a {route}")),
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
pub(crate) fn outcome_response(outcome: &flowtilla_router::core::types::Outcome) -> Response {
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
