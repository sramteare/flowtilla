//! `GET /api/monitor` and `POST /api/monitor/clear`, not mounted yet.
//!
//! Python: `basalt @ 0db0a4faa, serve/handler.py` 505-513 - the `GET` answers
//! `monitor.gather(router.services, rid)` with 200, and a `?id=` that no
//! model holds is the 404 `{"error": {"message": "request not found"}}`;
//! 629-633 - `POST /api/monitor/clear` answers `monitor.clear(router.services)`
//! = `{"remaining": n}` with 200. `parse_qs` drops blank values
//! (`keep_blank_values=False`), so `?id=` is no id at all, and a repeated
//! `id=` takes the first value. The body is `json.dumps(obj,
//! ensure_ascii=False)` under `Content-Type: application/json` (434-449).
//!
//! Auth is the app's existing gate when this router gets mounted
//! (`serve/handler.py` 506-507 and the `_control_body` check of 629); these
//! routes do not re-implement it. The routes only SEND: what they read is the
//! small `MonitorHub` trait, so a test mounts them on its own rings and the
//! telemetry hub later owns the storage behind it.

use std::sync::Arc;

use axum::extract::{OriginalUri, State};
use axum::http::StatusCode;
use axum::response::Response;
use axum::routing::{get, post};
use axum::Router;
use serde_json::{json, Value};

use super::body::json_response;
use crate::telemetry::monitor::py_dumps;

/// What the routes read: every configured model's monitor answer and the
/// clear over all of them - `serve/monitor.py` 325-341 behind the handler's
/// two doors. The hub that stores the rings implements this (with its own
/// lock); a test implements it over plain rings.
pub trait MonitorHub: Send + Sync {
    /// `serve/monitor.py` 330-341 `gather` over every model: `Some` with the
    /// list or the found detail, `None` when `request_id` is set and no model
    /// holds the record.
    fn gather(&self, request_id: Option<&str>) -> Option<Value>;

    /// `serve/monitor.py` 325-327 `clear` over every model: `{"remaining": n}`.
    fn clear(&self) -> Value;
}

/// The routes of this module, for the app to merge (not mounted yet; the
/// app's gate fronts them once it does).
#[must_use = "these routes do nothing unless they are merged into the app"]
pub fn router(hub: Arc<dyn MonitorHub>) -> Router {
    Router::new()
        .route("/api/monitor", get(list_monitor))
        .route("/api/monitor/clear", post(clear_monitor))
        .with_state(hub)
}

/// Python: `serve/handler.py` 505-513.
async fn list_monitor(State(hub): State<Arc<dyn MonitorHub>>, OriginalUri(uri): OriginalUri) -> Response {
    let request_id = query_id(uri.query().unwrap_or(""));
    match hub.gather(request_id.as_deref()) {
        Some(data) => json_response(StatusCode::OK, &py_dumps(&data, None)),
        None => json_response(
            StatusCode::NOT_FOUND,
            &py_dumps(&json!({"error": {"message": "request not found"}}), None),
        ),
    }
}

/// `serve/handler.py` 508-509 with `parse_qs(query)` (`keep_blank_values
/// =False`): the first non-blank value of `id` is the request id, a blank or
/// missing one is no id. Read by hand because the dependency set has no
/// query parser that keeps blank-or-repeated values.
fn query_id(query: &str) -> Option<String> {
    for pair in query.split('&') {
        let Some((key, value)) = pair.split_once('=') else {
            continue;
        };
        if percent_decode(key) == "id" {
            let value = percent_decode(value);
            if !value.is_empty() {
                return Some(value);
            }
        }
    }
    None
}

/// Percent-decode one query part the way `parse_qsl` does: `%XX` (UTF-8
/// bytes taken as far as they form a valid prefix, a broken escape stays
/// literal) and `+` as a space.
fn percent_decode(part: &str) -> String {
    let bytes = part.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'%' if i + 2 < bytes.len() => {
                let hi = char::from(bytes[i + 1]).to_digit(16);
                let lo = char::from(bytes[i + 2]).to_digit(16);
                if let (Some(h), Some(l)) = (hi, lo) {
                    out.push(u8::try_from(h * 16 + l).unwrap_or(b'%'));
                    i += 3;
                } else {
                    out.push(b'%');
                    i += 1;
                }
            }
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Python: `serve/handler.py` 629-633.
async fn clear_monitor(State(hub): State<Arc<dyn MonitorHub>>) -> Response {
    json_response(StatusCode::OK, &py_dumps(&hub.clear(), None))
}
