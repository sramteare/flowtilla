//! `KoboldCpp`'s routes: `/api/extra/tokencount` now; `/api/v1/generate` and
//! `/api/extra/generate/stream` come later.
//!
//! Translated from `serve/handler.py:828-832`.

use axum::{
    extract::{Request, State},
    http::StatusCode,
    response::Response,
};
use serde_json::{json, Value};

use super::{
    body::{json_response, py_dumps},
    util::{text_error, text_front},
    Shared,
};

/// `KoboldCpp`'s token count, translated from `serve/handler.py:828-832`.
pub(crate) async fn tokencount(State(shared): State<Shared>, req: Request) -> Response {
    let (_model, port, fields) = match text_front(&shared, req).await {
        Ok(front) => front,
        Err(answer) => return answer,
    };
    let Some(prompt) = fields.get("prompt").and_then(Value::as_str) else {
        return text_error("prompt: a string");
    };
    json_response(
        StatusCode::OK,
        &py_dumps(&json!({"results": [{"value": port.tokenize(prompt, true).len()}]})),
    )
}
