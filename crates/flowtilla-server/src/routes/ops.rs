//! The phase-4 API operations: `POST /v1/trace`, the shown model's
//! flight-recorder dump (`docs/design.md` §5a's `[4]` rows).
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
use flowtilla_router::api::{Reply, Views};

use super::body::{await_reply, confused_reply, err_body, json_control_body, json_response, q, router_error_response};
use super::gates::post_gates;
use super::{shown_or_answer, Shared};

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
    let backend = match shown_first_backend(&shared).await {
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
) -> Result<Option<std::sync::Arc<dyn flowtilla_router::api::ReplicaBackend>>, Response> {
    let waiter = match shared.handle.views(Views::Telemetry) {
        Ok(waiter) => waiter,
        Err(err) => return Err(router_error_response(err)),
    };
    let reply = match await_reply(shared, waiter).await {
        Ok(reply) => reply,
        Err(answer) => return Err(answer),
    };
    let Reply::Telemetry(view) = reply else {
        return Err(confused_reply("/v1/trace", &reply));
    };
    let Some(shown) = view.shown.as_deref() else {
        return Ok(None);
    };
    let Some(replica) = view
        .models
        .iter()
        .find(|model| model.model == shown)
        .and_then(|model| model.replicas.first())
        .map(|replica| replica.replica)
    else {
        return Ok(None);
    };
    Ok(shared.handle.backend(replica))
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
        let Err(answer) = shown_first_backend(&shared).await else {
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
