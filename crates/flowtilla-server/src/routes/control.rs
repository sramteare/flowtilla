use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::response::Response;
use flowtilla_router::api::{ModelId, Reply, SleepResult};

use super::body::{
    await_reply, confused_reply, control_body, drain_control_body, err_body, err_body_plain_not_found,
    json_control_body, json_response, outcome_response, router_error_response, status_json,
};
use super::gates::post_gates;
use super::{await_name, shown_or_answer, Shared};

/// The `OWN_PAGE_ROUTES` sentence of the sleep control (`serve/handler.py` 73-74).
const SLEEP_WHAT: &str = "the model can be put to sleep or woken";
/// ... of the load/unload routes (`serve/handler.py` 75-80).
const LOAD_WHAT: &str = "the model can be loaded or unloaded";

/// POST /sleep. Python: `serve/handler.py` 660-668.
pub(crate) async fn sleep_route(State(shared): State<Shared>, req: Request) -> Response {
    sleep_control_route(shared, req, false).await
}

/// POST /wake. Python: `serve/handler.py` 660-668.
pub(crate) async fn wake_route(State(shared): State<Shared>, req: Request) -> Response {
    sleep_control_route(shared, req, true).await
}

/// `/sleep` and `/wake`: the gates, an empty JSON object, then the E1 answer.
///
/// Python: `serve/handler.py` 660-668 - `if req: raise ValueError("send an
/// empty JSON object")`; the result codes 200 asleep/awake, 409 busy,
/// 501 unsupported, else 503, always the `{"status": result}` body.
async fn sleep_control_route(shared: Shared, req: Request, wake: bool) -> Response {
    let path = if wake { "/wake" } else { "/sleep" };
    let (parts, body) = req.into_parts();
    if let Err(deny) = post_gates(&shared, path, SLEEP_WHAT, &parts.headers) {
        return deny;
    }
    let req = Request::from_parts(parts, body);
    let fields = match json_control_body(req).await {
        Ok(fields) => fields,
        Err(deny) => return deny,
    };
    if !fields.is_empty() {
        return json_response(
            StatusCode::BAD_REQUEST,
            &err_body("invalid_request_error", "send an empty JSON object"),
        );
    }
    let waiter = match shared.handle.sleep_control(wake) {
        Ok(waiter) => waiter,
        Err(err) => return router_error_response(err),
    };
    let reply = match await_reply(&shared, waiter).await {
        Ok(reply) => reply,
        Err(answer) => return answer,
    };
    match reply {
        Reply::Slept { result } => match result {
            SleepResult::Asleep => status_json(StatusCode::OK, "asleep"),
            SleepResult::Awake => status_json(StatusCode::OK, "awake"),
            SleepResult::Busy => status_json(StatusCode::CONFLICT, "busy"),
            SleepResult::Unsupported => status_json(StatusCode::NOT_IMPLEMENTED, "unsupported"),
            SleepResult::NotLoaded => status_json(StatusCode::SERVICE_UNAVAILABLE, "not loaded"),
            // The RAM check's refusal: Python's result string was "no ram"
            // (test_sleep_control.py 98-100); the reason itself stays in the
            // core's books, not on the wire.
            SleepResult::Failed(_) => status_json(StatusCode::SERVICE_UNAVAILABLE, "no ram"),
        },
        Reply::Error { error } | Reply::Failed { error, .. } => outcome_response(&error),
        Reply::Granted { .. }
        | Reply::Turn { .. }
        | Reply::Preloaded { .. }
        | Reply::Unloaded { .. }
        | Reply::Reserved { .. }
        | Reply::Released { .. }
        | Reply::Vram { .. }
        | Reply::Cards(_)
        | Reply::Slots(_)
        | Reply::Metrics(_)
        | Reply::History(_)
        | Reply::Telemetry(_)
        | Reply::Stopped => confused_reply("sleep control", &reply),
    }
}

/// POST /load: the shown model, loaded ahead of a request.
///
/// Python: `serve/handler.py` 644-656 - `_control_body` first, then
/// `_take_turn()` + `router.load(shown())`: 200 `{"status": "loaded"}`, the
/// `GpuBusy`/`EngineDied` 503s.
pub(crate) async fn load_route(State(shared): State<Shared>, req: Request) -> Response {
    let (parts, body) = req.into_parts();
    if let Err(deny) = post_gates(&shared, "/load", LOAD_WHAT, &parts.headers) {
        return deny;
    }
    if let Err(deny) = control_body(
        parts
            .headers
            .get(axum::http::header::CONTENT_LENGTH)
            .and_then(|v| v.to_str().ok()),
    ) {
        return deny;
    }
    // The Python reads and throws the body away so the client sees no reset
    // (`_control_body`), under the control cap; hyper drains it the same way.
    let req = Request::from_parts(parts, body);
    if let Err(deny) = drain_control_body(req).await {
        return deny;
    }
    let model = match shown_or_answer(&shared) {
        Ok(model) => model,
        Err(answer) => return answer,
    };
    load_command(&shared, model, "load").await
}

/// POST /unload: the shown model, ended between requests.
///
/// Python: `serve/handler.py` 635-643 - `_control_body`, `router.unload`:
/// `{"status": r}` at 200, or 409 when `r == "busy"` (the bare status body,
/// not the `/v1/unload` `model_busy` error).
pub(crate) async fn unload_route(State(shared): State<Shared>, req: Request) -> Response {
    let (parts, body) = req.into_parts();
    if let Err(deny) = post_gates(&shared, "/unload", LOAD_WHAT, &parts.headers) {
        return deny;
    }
    if let Err(deny) = control_body(
        parts
            .headers
            .get(axum::http::header::CONTENT_LENGTH)
            .and_then(|v| v.to_str().ok()),
    ) {
        return deny;
    }
    let req = Request::from_parts(parts, body);
    if let Err(deny) = drain_control_body(req).await {
        return deny;
    }
    let model = match shown_or_answer(&shared) {
        Ok(model) => model,
        Err(answer) => return answer,
    };
    unload_command(&shared, model, true).await
}

/// POST /v1/load, /models/load: a named model, loaded ahead of a request.
///
/// Python: `serve/handler.py` 668-695 - `{"model": N}` optional; unknown ->
/// 404 `{"error": {"message": "model not found"}}`; the answer 200
/// `{"status": "loaded", **v1_status()}` (the v1 status figures wait for the
/// metrics view, task 6b-2).
pub(crate) async fn v1_load(State(shared): State<Shared>, req: Request) -> Response {
    let fields = match control_json(&shared, req).await {
        Ok(fields) => fields,
        Err(answer) => return answer,
    };
    let model = match target_model(&shared, &fields).await {
        Target::Model(model) => model,
        Target::Missing(answer) => return answer,
    };
    load_command(&shared, model, "load").await
}

/// POST /v1/unload, /models/unload. Python: `serve/handler.py` 668-695 -
/// busy raises `ModelBusy("a request is running or queued")` -> the 409
/// `model_busy` (`serve/handler.py` 849-850).
pub(crate) async fn v1_unload(State(shared): State<Shared>, req: Request) -> Response {
    let fields = match control_json(&shared, req).await {
        Ok(fields) => fields,
        Err(answer) => return answer,
    };
    let model = match target_model(&shared, &fields).await {
        Target::Model(model) => model,
        Target::Missing(answer) => return answer,
    };
    unload_command(&shared, model, false).await
}

/// The gates and body of the four `/v1/`+`/models/` load paths (they share
/// Python's one branch; `serve/handler.py` 625-658, 668-678). `/models/load`
/// and `/models/unload` are in `OWN_PAGE_ROUTES` beside their `/v1/` names
/// but not under `/v1/`, so `post_gates` skips the page check for them.
async fn control_json(shared: &Shared, req: Request) -> Result<serde_json::Map<String, serde_json::Value>, Response> {
    let path = req.uri().path().to_string();
    let (parts, body) = req.into_parts();
    post_gates(shared, &path, LOAD_WHAT, &parts.headers)?;
    let req = Request::from_parts(parts, body);
    json_control_body(req).await
}

enum Target {
    Model(ModelId),
    Missing(Response),
}

/// The `{"model": ...}` name of a load/unload body: `router.service_for`
/// answers a name nothing has - a non-string included - and the handler 404s
/// (`serve/handler.py` 672-676). No name is the shown model (671); with the
/// start-up registry the name first waits out its slot, as Python's
/// `await_model` before `service_for` (rule 12c), and no name with nothing
/// shown is the start-up 503, not a 404 (rule R5.1).
async fn target_model(shared: &Shared, fields: &serde_json::Map<String, serde_json::Value>) -> Target {
    match fields.get("model") {
        None | Some(serde_json::Value::Null) => match shown_or_answer(shared) {
            Ok(model) => Target::Model(model),
            Err(answer) => Target::Missing(answer),
        },
        Some(serde_json::Value::String(name)) => match await_name(shared, name).await {
            Ok(model) => Target::Model(model),
            Err(answer) => Target::Missing(answer),
        },
        Some(_) => Target::Missing(json_response(StatusCode::NOT_FOUND, &err_body_plain_not_found())),
    }
}

/// The F9 load command and its answer. A load that finishes answers with the
/// turn it queued on; a refused one carries the outcome (`docs/design.md`
/// §3.2, F9); anything else is the router answering another command.
async fn load_command(shared: &Shared, model: ModelId, route: &str) -> Response {
    let turn = shared.handle.ids().next_turn();
    let waiter = match shared.handle.load(turn, model) {
        Ok(waiter) => waiter,
        Err(err) => return router_error_response(err),
    };
    let reply = match await_reply(shared, waiter).await {
        Ok(reply) => reply,
        Err(answer) => return answer,
    };
    match reply {
        Reply::Turn { .. } | Reply::Preloaded { .. } | Reply::Granted { .. } => status_json(StatusCode::OK, "loaded"),
        Reply::Error { error } | Reply::Failed { error, .. } => outcome_response(&error),
        Reply::Unloaded { .. }
        | Reply::Reserved { .. }
        | Reply::Released { .. }
        | Reply::Slept { .. }
        | Reply::Vram { .. }
        | Reply::Cards(_)
        | Reply::Slots(_)
        | Reply::Metrics(_)
        | Reply::History(_)
        | Reply::Telemetry(_)
        | Reply::Stopped => confused_reply(route, &reply),
    }
}

/// The F10 unload command: `plain` is the `/unload` route (the bare
/// `{"status": "busy"}` 409), the `/v1/unload` one answers the `model_busy`
/// error like the Python raising `ModelBusy` (668-683).
async fn unload_command(shared: &Shared, model: ModelId, plain: bool) -> Response {
    let waiter = match shared.handle.unload(model, None, None, None) {
        Ok(waiter) => waiter,
        Err(err) => return router_error_response(err),
    };
    let reply = match await_reply(shared, waiter).await {
        Ok(reply) => reply,
        Err(answer) => return answer,
    };
    match reply {
        Reply::Unloaded { ref result, .. } => match result {
            flowtilla_router::api::OpResult::Done => status_json(StatusCode::OK, "unloaded"),
            flowtilla_router::api::OpResult::Busy => {
                if plain {
                    status_json(StatusCode::CONFLICT, "busy")
                } else {
                    json_response(
                        StatusCode::CONFLICT,
                        &err_body("model_busy", "a request is running or queued"),
                    )
                }
            }
            flowtilla_router::api::OpResult::NotLoaded => status_json(StatusCode::OK, "not loaded"),
            flowtilla_router::api::OpResult::Unsupported => status_json(StatusCode::OK, "unsupported"),
            flowtilla_router::api::OpResult::Parked { .. }
            | flowtilla_router::api::OpResult::Loaded { .. }
            | flowtilla_router::api::OpResult::EndedAsleep { .. }
            | flowtilla_router::api::OpResult::Refused(_)
            | flowtilla_router::api::OpResult::Already => confused_reply("unload", &reply),
        },
        Reply::Error { error } | Reply::Failed { error, .. } => outcome_response(&error),
        Reply::Turn { .. }
        | Reply::Preloaded { .. }
        | Reply::Granted { .. }
        | Reply::Reserved { .. }
        | Reply::Released { .. }
        | Reply::Slept { .. }
        | Reply::Vram { .. }
        | Reply::Cards(_)
        | Reply::Slots(_)
        | Reply::Metrics(_)
        | Reply::History(_)
        | Reply::Telemetry(_)
        | Reply::Stopped => confused_reply("unload", &reply),
    }
}
