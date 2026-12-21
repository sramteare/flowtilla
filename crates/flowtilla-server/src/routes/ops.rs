//! The phase-4 API operations: `POST /v1/vram` (resize the VRAM reserve)
//! and `POST /v1/trace`, the shown model's flight-recorder dump
//! (`docs/design.md` §5a's `[4]` rows).
//!
//! A control route in the Python's own shape: the gates in `do_POST`'s
//! order, the control body, the shown model, then the engine seam. The
//! Basalt engine's own `TRACE` command is out of scope (wire/session pump,
//! another lane), so the Basalt backend keeps the trait default and the
//! route answers it as Python's engine-without-trace 409.

use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::response::Response;
use flowtilla_engine::outcome::EngineError;
use flowtilla_router::api::{Reply, TelemetryView, Views, VramAnswer, VramStatus};

use flowtilla_api::affinity::session_key;

use super::body::{await_reply, confused_reply, err_body, json_control_body, json_response, q, router_error_response};
use super::gates::{api_gates, post_gates};
use super::live::{AnswerNowRefused, LiveState};
use super::turn::{header_pairs, json_chat_body};
use super::{shown_or_answer, Shared};

/// The `OWN_PAGE_ROUTES` sentence of `serve/handler.py` for the VRAM reserve:
/// the 403's "{what} only from the server's own page".
const VRAM_WHAT: &str = "the VRAM reserve can be changed";
/// The 400 of `serve/handler.py` for a `reserve_mib` that is neither a whole
/// number of MiB nor null.
const BAD_RESERVE: &str = "reserve_mib: a whole number of MiB (0 or more), or null for the start's";
/// The 400 of `serve/service.py` for an engine with no VRAM resize.
const NO_VRAM: &str = "this engine cannot resize its VRAM use";

/// The `OWN_PAGE_ROUTES` sentence of `serve/handler.py` for the trace dump:
/// the 403's "{what} only from the server's own page".
const TRACE_WHAT: &str = "a trace dump can be written";

/// The 409 of `serve/service.py` for an engine with no trace recorder.
const NO_TRACE: &str = "this engine cannot dump a trace";
/// The 504 of `serve/engine/process_control.py` for an engine that does not
/// answer the `TRACE` command.
const TRACE_TIMEOUT: &str = "the engine did not answer the TRACE command";
/// The 409 of `serve/engine/process_control.py` for a `TRACE ERR` with no
/// reason: `ValueError(<why>.strip() or "the engine refused the trace dump")`.
const TRACE_REFUSED: &str = "the engine refused the trace dump";
/// The 503 when the shown model has no running engine to dump.
const NOT_RUNNING: &str = "the engine is not running";

/// POST /v1/vram: resize the machine's VRAM reserve.
///
/// Python: `serve/handler.py` (the `/v1/vram` branch after the control gates
/// and the control body), `serve/router.py` `vram()` (the shown model's
/// answer, plus a row per other loaded model) and `serve/service.py` `vram()`
/// (the `hasattr(engine, "vram")` question, the status words). The reserve
/// rides [`RouterHandle::vram_reserve`](flowtilla_router::api::RouterHandle::vram_reserve);
/// `None` is the start's value. Known gap: an `"ok"` answer carries only
/// `status` and `reserve_mib` - the engine figures Python spreads into it
/// (`**engine figures`) are not carried by `Reply::Vram` yet.
pub(crate) async fn vram_route(State(shared): State<Shared>, req: Request) -> Response {
    let (parts, body) = req.into_parts();
    if let Err(deny) = post_gates(&shared, "/v1/vram", VRAM_WHAT, &parts.headers) {
        return deny;
    }
    let req = Request::from_parts(parts, body);
    let fields = match json_control_body(req).await {
        Ok(fields) => fields,
        Err(deny) => return deny,
    };
    // Absent or null is the start's value; a non-negative integer that fits
    // a `u64` is the reserve. A bool (a JSON bool, not a number), a float, a
    // string, a negative or a too-large integer is the 400.
    let reserve_mib = match fields.get("reserve_mib") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::Number(number)) => match number.as_u64() {
            Some(value) => Some(value),
            None => return bad_reserve(),
        },
        Some(_) => return bad_reserve(),
    };
    if let Err(answer) = shown_or_answer(&shared) {
        return answer;
    }
    // Python's `hasattr(engine, "vram")` on each model's first replica:
    // an incapable shown engine is the 400 before anything is commanded,
    // and other incapable models are passed as `skip` so the router answers
    // them error without storing, queueing, gating or applying. No backend
    // on view skips the question, as the trace route's does.
    let view = match telemetry_view(&shared, "/v1/vram").await {
        Ok(view) => view,
        Err(answer) => return answer,
    };
    if let Some(shown) = view.shown.as_deref() {
        if let Some(backend) = first_backend_in_view(&shared, &view, shown) {
            if !backend.can_vram() {
                return json_response(StatusCode::BAD_REQUEST, &err_body("invalid_request_error", NO_VRAM));
            }
        }
    }
    let mut skip = Vec::new();
    for model_view in &view.models {
        let Some((model_id, _)) = shared.cfg.models.iter().find(|(_, name)| *name == model_view.model) else {
            continue;
        };
        if let Some(backend) = first_backend_in_view(&shared, &view, &model_view.model) {
            if !backend.can_vram() {
                skip.push(*model_id);
            }
        }
    }
    let waiter = match shared.handle.vram_reserve(reserve_mib, skip) {
        Ok(waiter) => waiter,
        Err(err) => return router_error_response(err),
    };
    let reply = match await_reply(&shared, waiter).await {
        Ok(reply) => reply,
        Err(answer) => return answer,
    };
    let Reply::Vram { shown, models } = reply else {
        return confused_reply("/v1/vram", &reply);
    };
    let status = if matches!(shown.status, VramStatus::Pending { .. }) {
        StatusCode::ACCEPTED
    } else {
        StatusCode::OK
    };
    let mut rows = Vec::with_capacity(models.len());
    for (name, answer) in &models {
        rows.push(vram_row(name, answer));
    }
    json_response(status, &vram_body(&shown, &rows))
}

/// The 400 of a bad `reserve_mib` (`serve/handler.py`).
fn bad_reserve() -> Response {
    json_response(StatusCode::BAD_REQUEST, &err_body("invalid_request_error", BAD_RESERVE))
}

/// One `models` row: the router's answer under its name. An incapable
/// model arrives already as `VramStatus::Error`, rendered as the error row.
fn vram_row(name: &str, answer: &VramAnswer) -> String {
    vram_answer(Some(name), answer)
}

/// The reserve's answer body: status word, `reserve_mib`, then `note` for
/// not loaded / asleep or `replaced` for pending, then `models` when the
/// router answered rows. Python's `json.dumps` spacing and key order.
fn vram_body(shown: &VramAnswer, rows: &[String]) -> String {
    let mut body = vram_answer(None, shown);
    if !rows.is_empty() {
        let trimmed = body.trim_end_matches('}');
        body = format!("{trimmed}, \"models\": [{}]}}", rows.join(", "));
    }
    body
}

/// One model's answer as JSON, with `model` first when `name` is given:
/// `{"status": <word>, "reserve_mib": <number|null>}` plus the note or the
/// `replaced` flag its status carries.
fn vram_answer(name: Option<&str>, answer: &VramAnswer) -> String {
    if let VramStatus::Error(message) = &answer.status {
        return match name {
            Some(name) => format!(
                "{{\"model\": {}, \"status\": {}, \"error\": {}}}",
                q(name),
                q("error"),
                q(message)
            ),
            None => format!("{{\"status\": {}, \"error\": {}}}", q("error"), q(message)),
        };
    }
    let (word, extra) = match answer.status {
        VramStatus::Ok => ("ok", String::new()),
        VramStatus::Asleep => ("asleep", format!(", \"note\": {}", q("applied when the model wakes"))),
        VramStatus::NotLoaded => (
            "not loaded",
            format!(", \"note\": {}", q("applied when the model loads")),
        ),
        VramStatus::Pending { replaced } => ("pending", format!(", \"replaced\": {replaced}")),
        // Handled above.
        VramStatus::Error(_) => unreachable!("error answers return early"),
    };
    let reserve = match answer.reserve_mib {
        Some(value) => value.to_string(),
        None => "null".to_string(),
    };
    match name {
        Some(name) => format!(
            "{{\"model\": {}, \"status\": {}, \"reserve_mib\": {reserve}{extra}}}",
            q(name),
            q(word)
        ),
        None => format!("{{\"status\": {}, \"reserve_mib\": {reserve}{extra}}}", q(word)),
    }
}

/// POST /v1/trace: the shown model's flight-recorder dump.
///
/// Python: `serve/handler.py` (the `POST /v1/trace` branch after the
/// control gates and body), `serve/router.py` `trace()` (the shown model's
/// service), `serve/service.py` `trace()` and
/// `serve/engine/process_control.py` `trace(timeout=15.0)`. The dump goes
/// to the shown model's first replica (a pool's primary) through
/// [`ReplicaBackend::trace_op`](flowtilla_router::api::ReplicaBackend::trace_op),
/// under [`ServerConfig::trace_timeout`](super::ServerConfig::trace_timeout).
pub(crate) async fn trace_route(State(shared): State<Shared>, req: Request) -> Response {
    let (parts, body) = req.into_parts();
    if let Err(deny) = post_gates(&shared, "/v1/trace", TRACE_WHAT, &parts.headers) {
        return deny;
    }
    let req = Request::from_parts(parts, body);
    if let Err(deny) = json_control_body(req).await {
        return deny;
    }
    // The shown model, as every control route resolves it. Python's
    // `router.trace()` reads `self.shown()`; with no model there is nothing
    // to dump, and the control route's start-up 503 / plain 404 stands.
    if let Err(answer) = shown_or_answer(&shared) {
        return answer;
    }
    let backend = match shown_first_backend(&shared, "/v1/trace").await {
        Ok(Some(backend)) => backend,
        Ok(None) => {
            return json_response(StatusCode::SERVICE_UNAVAILABLE, &err_body("server_error", NOT_RUNNING));
        }
        Err(answer) => return answer,
    };
    match tokio::time::timeout(shared.cfg.trace_timeout, backend.trace_op()).await {
        Err(_) => json_response(StatusCode::GATEWAY_TIMEOUT, &err_body("server_error", TRACE_TIMEOUT)),
        Ok(Ok(dump)) => json_response(StatusCode::OK, &format!("{{\"path\": {}}}", q(&dump.path))),
        Ok(Err(EngineError::Unsupported(_))) => {
            json_response(StatusCode::CONFLICT, &err_body("server_error", NO_TRACE))
        }
        Ok(Err(EngineError::Failed { message, .. })) => {
            let message = message.trim();
            json_response(
                StatusCode::CONFLICT,
                &err_body("server_error", if message.is_empty() { TRACE_REFUSED } else { message }),
            )
        }
        Ok(Err(EngineError::Died { note })) => {
            json_response(StatusCode::SERVICE_UNAVAILABLE, &err_body("server_error", &note))
        }
        Ok(Err(EngineError::TimedOut { .. })) => {
            json_response(StatusCode::GATEWAY_TIMEOUT, &err_body("server_error", TRACE_TIMEOUT))
        }
        Ok(Err(err)) => json_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &err_body("server_error", &err.to_string()),
        ),
    }
}

/// POST `/v1/answer_now`: end a running request's thinking now.
///
/// Python: `serve/handler.py` 742-750, `serve/live.py` 83-96. Not an
/// own-page route: the key and the `/v1/` page check gate it (`api_gates`,
/// not `post_gates`), and its body rides the payload cap, not the control
/// cap. The lookup, the refusals and the flag are the live registry's
/// (`super::live`); setting the flag is the whole soft stop (P4.10 step
/// A), so the 200 is the registry's answer and nothing else is commanded.
pub(crate) async fn answer_now_route(State(shared): State<Shared>, req: Request) -> Response {
    let path = req.uri().path().to_string();
    let (parts, body) = req.into_parts();
    let headers = header_pairs(&parts.headers);
    if let Err(deny) = api_gates(&shared, &path, &parts.headers) {
        return deny;
    }
    let req = Request::from_parts(parts, body);
    let fields = match json_chat_body(req, shared.cfg.max_payload).await {
        Ok(fields) => fields,
        Err(deny) => return deny,
    };
    // `request_id`: a string, or absent/null (`serve/handler.py` 743-745: a
    // non-string is the 400).
    let request_id = match fields.get("request_id") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::String(text)) => Some(text.clone()),
        Some(_) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                &err_body("invalid_request_error", "request_id: a string"),
            )
        }
    };
    // The session the call names: the answer_now request's own conversation,
    // read the way every generation route reads it - the session headers
    // first, then the body's `session_id` (`serve/handler.py` 750: `None if
    // rid else self._session_id(req)`; an empty id is falsy, so it falls
    // through to the session too). A named request id needs no session.
    let session = if request_id.as_deref().is_some_and(|id| !id.is_empty()) {
        None
    } else {
        session_key(
            &headers,
            &shared.cfg.session_headers,
            Some(&serde_json::Value::Object(fields)),
        )
    };
    match shared
        .cfg
        .live_requests
        .answer_now(request_id.as_deref(), session.as_deref())
    {
        Ok(answer) => json_response(StatusCode::OK, &answer_now_body(&answer.request_id, answer.state)),
        Err(refused) => json_response(
            StatusCode::from_u16(refused.status).unwrap_or(StatusCode::BAD_REQUEST),
            &answer_now_refusal_body(&refused),
        ),
    }
}

/// The 200 body: `{"object": "answer_now", "request_id": <id>, "state": <state>}`
/// (`serve/live.py` 96), with Python's `json.dumps` spacing and key order.
fn answer_now_body(request_id: &str, state: LiveState) -> String {
    format!(
        "{{\"object\": \"answer_now\", \"request_id\": {}, \"state\": {}}}",
        q(request_id),
        q(state.as_str())
    )
}

/// The refusal body: `{"error": {"type": ..., "code": ..., "message": ...}}`,
/// with the request's `state` when the refusal names one
/// (`serve/live.py` 27-30), with Python's `json.dumps` spacing and key order.
fn answer_now_refusal_body(refused: &AnswerNowRefused) -> String {
    use std::fmt::Write as _;
    let mut body = format!(
        "{{\"error\": {{\"type\": {}, \"code\": {}, \"message\": {}",
        q(refused.error_type()),
        q(refused.code),
        q(&refused.message)
    );
    if let Some(state) = refused.state {
        let _ = write!(body, ", \"state\": {}", q(state.as_str()));
    }
    body.push_str("}}");
    body
}

/// The shown model's first replica's backend, read off the router's
/// telemetry view - the one source of the shown model and its replicas
/// (the pricing route reads it the same way). `Ok(None)` when the view
/// names no shown model or replica, or the router holds no backend for
/// that replica: the shown model has no running engine to dump. A router
/// failure (`views()` refused, `await_reply`'s own error answer, or a
/// reply of another shape) is `Err` with the router's own answer, as the
/// other control routes propagate it - never folded into "not running".
async fn shown_first_backend(
    shared: &Shared,
    route: &str,
) -> Result<Option<std::sync::Arc<dyn flowtilla_router::api::ReplicaBackend>>, Response> {
    let view = telemetry_view(shared, route).await?;
    let Some(shown) = view.shown.as_deref() else {
        return Ok(None);
    };
    Ok(first_backend_in_view(shared, &view, shown))
}

/// The first replica's backend of `name` in an already-read view, or `None`.
fn first_backend_in_view(
    shared: &Shared,
    view: &TelemetryView,
    name: &str,
) -> Option<std::sync::Arc<dyn flowtilla_router::api::ReplicaBackend>> {
    let replica = view
        .models
        .iter()
        .find(|model| model.model == name)
        .and_then(|model| model.replicas.first())
        .map(|replica| replica.replica)?;
    shared.handle.backend(replica)
}

/// The router's telemetry view, or the router's own answer when it cannot
/// be read - never folded into "no backend".
pub(crate) async fn telemetry_view(shared: &Shared, route: &str) -> Result<TelemetryView, Response> {
    let waiter = match shared.handle.views(Views::Telemetry) {
        Ok(waiter) => waiter,
        Err(err) => return Err(router_error_response(err)),
    };
    let reply = match await_reply(shared, waiter).await {
        Ok(reply) => reply,
        Err(answer) => return Err(answer),
    };
    let Reply::Telemetry(view) = reply else {
        return Err(confused_reply(route, &reply));
    };
    Ok(*view)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use flowtilla_router::api::{Config, Hooks, Setup};

    use futures_util::StreamExt;

    use super::super::{ServerConfig, Shared};
    use super::*;

    /// A stopped router's `views()` refusal is the router's own 503, not
    /// "the engine is not running": `shown_first_backend` propagates it.
    #[tokio::test]
    async fn shown_first_backend_propagates_a_router_refusal() {
        let handle = Setup::new(Config::default()).spawn(BTreeMap::new(), None, Hooks::logging());
        handle.stop().await.expect("the router stops");
        let shared = Shared {
            handle,
            cfg: Arc::new(ServerConfig::default()),
            startup: None,
        };
        let Err(answer) = shown_first_backend(&shared, "/v1/trace").await else {
            panic!("a stopped router's refusal must propagate, not read as no backend");
        };
        assert_eq!(answer.status().as_u16(), 503);
        let mut body = Vec::new();
        let mut stream = answer.into_body().into_data_stream();
        while let Some(chunk) = stream.next().await {
            body.extend_from_slice(&chunk.expect("the body chunk reads"));
        }
        let body = String::from_utf8(body).unwrap();
        assert!(body.contains("the router actor is gone"), "{body}");
        assert!(!body.contains(NOT_RUNNING), "{body}");
    }
}
