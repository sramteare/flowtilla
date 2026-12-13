//! `POST /api/pricing` and `POST /api/totals-reset`, not mounted yet.
//!
//! The routes work on the LIVE totals: `PricingState` is the
//! [`TotalsHandle`] of the one owner task that holds the `TotalsState`
//! (`crate::telemetry::totals`) - the file is read once at start-up
//! (`TotalsState::load`, basalt @ 0db0a4faa serve/service.py 295-325) and
//! written by the owner's `save` (326-345), never per request. The validation,
//! the sentences and the answers are the handler's own
//! (`serve/handler.py` 705-730, 731-744): the four price fields and the three
//! refusals of a bad price (710-719), the `float(v)` the prices are stored as
//! (719), the `_save_totals` write with the RAW cache rates (724-725 over
//! `serve/service.py` 326-341), the reply's `{"since", "requests", **totals}`
//! (726), and the reset that moves the file, zeroes the counters and answers
//! the `.prev.json` path (731-743). The body rules are the shared control-route
//! ones (handler 657-660, the 413/400 of `serve/handler.py` 46, 290-295,
//! served here by [`super::body::json_control_body`]).
//!
//! TM10's hub merges this router into the app, starts the owner with
//! `TotalsOwner::spawn` at start-up and feeds the finished requests' counters
//! in with `TotalsHandle::add_request`.

use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::response::Response;
use axum::routing::post;
use axum::Router;
use serde_json::Value;

use super::body::{err_body, json_control_body, json_response};
use crate::telemetry::totals::{py_json_compact, TotalsHandle};

/// The state the routes carry: the handle of the one owner task that holds the
/// live totals - one message per operation, no lock, no per-price atomics.
pub type PricingState = TotalsHandle;

/// The routes of this module, for the app to merge (not mounted yet).
#[must_use = "these routes do nothing unless they are merged into the app"]
pub fn router(state: PricingState) -> Router {
    Router::new()
        .route("/api/pricing", post(pricing))
        .route("/api/totals-reset", post(totals_reset))
        .with_state(state)
}

/// The `except ValueError` arm's answer of `serve/handler.py` 863-867 for
/// this route's own sentence.
fn value_refusal(message: &str) -> Response {
    json_response(StatusCode::BAD_REQUEST, &err_body("invalid_request_error", message))
}

/// The 503 of a totals operation the owner did not answer within its bound -
/// the bounded-wait rule of `docs/design.md` §3.1, as the router awaits in
/// [`super::body::await_reply`].
fn owner_gone() -> Response {
    json_response(
        StatusCode::SERVICE_UNAVAILABLE,
        &err_body("server_error", "the totals state did not answer within its bound"),
    )
}

/// `serve/handler.py` 705-730: the body, then the owner's `set_prices` - the
/// prices stored, `_save_totals`, and the answer.
async fn pricing(State(state): State<PricingState>, req: Request) -> Response {
    let fields = match json_control_body(req).await {
        Ok(fields) => fields,
        Err(answer) => return answer,
    };
    match state.set_prices(Value::Object(fields)).await {
        Ok(Ok(reply)) => json_response(StatusCode::OK, &py_json_compact(&reply)),
        Ok(Err(message)) => value_refusal(&message),
        Err(_) => owner_gone(),
    }
}

/// `serve/handler.py` 731-744: the body, then the owner's `reset` - the move
/// to `.prev.json`, the zeroed state, the save and the answer.
async fn totals_reset(State(state): State<PricingState>, req: Request) -> Response {
    if let Err(answer) = json_control_body(req).await {
        return answer;
    }
    match state.reset().await {
        Ok(Ok(reply)) => json_response(StatusCode::OK, &py_json_compact(&reply)),
        Ok(Err((status, body))) => json_response(
            StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
            &py_json_compact(&body),
        ),
        Err(_) => owner_gone(),
    }
}
