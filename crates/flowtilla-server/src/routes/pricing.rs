//! `POST /api/pricing` and `POST /api/totals-reset`, not mounted yet.
//!
//! Two mounts live here. The gated one - [`gated_router`], TM10b-2b-2 B1 - is
//! the route the app will merge: the Python's `do_POST` gates in order
//! (`basalt @ 0db0a4faa serve/handler.py` 618-628 - the `starting_guard`
//! 142-148, `_authorized` 453-462, the `OWN_PAGE_ROUTES` own-page check 71-86
//! over `_own_page` 1016-1031), the control body (656-660, the 413/400 of 46 and
//! 291-295), and then the route itself on the SHOWN model (`Router.shown`,
//! `serve/router.py` 748-754, read here through the router's telemetry view -
//! the one source TM10b-2a added, never re-derived): the validation, the
//! sentences and the answers are the handler's own (`serve/handler.py`
//! 705-730, 731-744) - the four price fields and the three refusals of a bad
//! price (710-719), the `float(v)` the prices are stored as (719), the
//! `_save_totals` write with the RAW cache rates (724-725 over `serve/service.py`
//! 326-345), the reply's `{"since", "requests", **totals}` (726), and the reset
//! that moves the file, zeroes the counters and answers the `.prev.json` path
//! (731-743). The reset runs THROUGH THE CORE: the route takes the shown
//! model's ticket from the [`TotalsRegistry`] (`expect_reset`), rides
//! `RouterHandle::totals_reset`, and the registry's forwarder - reached from the
//! core's `Effect::TotalsReset` through the accounting hook, in the order of the
//! accounted requests - is the model's books' one writer; the route answers the
//! ticket's receiver. The pricing route acts on the shown model's owner
//! directly. The registry keys one [`TotalsHandle`] per model - the single owner
//! of that model's books and file, never a second one.
//!
//! The direct one - [`router`] - is TM4's: the ungated routes over one fixed
//! [`TotalsHandle`], kept because `tests/totals_tm4_route.rs` mounts it and is
//! not this round's file to change. It works on the LIVE totals: the handle is
//! the one owner task that holds the `TotalsState`
//! (`crate::telemetry::totals`) - the file is read once at start-up
//! (`TotalsState::load`, basalt @ 0db0a4faa serve/service.py 295-325) and
//! written by the owner's `save` (326-345), never per request. The body rules
//! are the shared control-route ones (handler 657-660, the 413/400 of
//! `serve/handler.py` 46, 290-295, served here by
//! [`super::body::json_control_body`]).
//!
//! TM10's hub merges the gated router into the app (round B3), starts the
//! owners with `TotalsRegistry::spawn` at start-up and feeds the finished
//! requests' counters in with `TotalsHandle::add_request`.

use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::response::Response;
use axum::routing::post;
use axum::Router;
use flowtilla_router::api::{Reply, RouterHandle, Views};
use serde_json::Value;
use tokio::sync::oneshot::error::TryRecvError;

use super::body::{await_reply, confused_reply, err_body, json_control_body, json_response, router_error_response};
use super::gates::post_gates;
use super::{starting_gate, ServerConfig, Shared};
use crate::telemetry::live_input::TotalsRegistry;
use crate::telemetry::totals::{py_json_compact, TotalsHandle};

/// The `OWN_PAGE_ROUTES` sentence of `serve/handler.py` 72-82 for this route:
/// the 403's "{what} only from the server's own page".
const PRICING_WHAT: &str = "pricing can be changed";

/// The `OWN_PAGE_ROUTES` sentence of `serve/handler.py` 82 for the reset
/// route: the 403's "{what} only from the server's own page".
const RESET_WHAT: &str = "totals can be reset";

/// The state TM4's mount carries: the handle of the one owner task that holds
/// the live totals - one message per operation, no lock, no per-price atomics.
pub type PricingState = TotalsHandle;

/// The state the gated mount carries: the app's `Shared` - what the start-up
/// gate, the key gate and the own-page gate read, built the way
/// [`super::logs::LogsRoutes::new`] builds its own - and the totals registry
/// the shown model's owner is taken from (`cfg.live.totals` on the B3 mount;
/// a parameter here because the field is the integrator's to add).
#[derive(Clone)]
pub struct PricingRoutes {
    shared: Shared,
    registry: TotalsRegistry,
}

impl PricingRoutes {
    /// The gated routes over a router handle, a config and the registry:
    /// `Shared` is what the app builds from the handle and the config
    /// (`routes/mod.rs`), start-up receiver and all.
    #[must_use = "the routes answer nothing until `gated_router` mounts them"]
    pub fn new(handle: RouterHandle, cfg: ServerConfig, registry: TotalsRegistry) -> Self {
        let startup = handle.startup();
        Self {
            shared: Shared {
                handle,
                cfg: Arc::new(cfg),
                startup,
            },
            registry,
        }
    }
}

/// TM4's routes, for the test that mounts them directly (not merged into the
/// app; the app merges [`gated_router`]).
#[must_use = "these routes do nothing unless they are merged into the app"]
pub fn router(state: PricingState) -> Router {
    Router::new()
        .route("/api/pricing", post(pricing_direct))
        .route("/api/totals-reset", post(totals_reset_direct))
        .with_state(state)
}

/// The gated routes of this module, for the app to merge (round B3).
#[must_use = "these routes do nothing unless they are merged into the app"]
pub fn gated_router(routes: PricingRoutes) -> Router {
    Router::new()
        .route("/api/pricing", post(pricing))
        .route("/api/totals-reset", post(totals_reset))
        .with_state(routes)
}

/// The `except ValueError` arm's answer of `serve/handler.py` 863-867 for
/// this route's own sentence.
fn value_refusal(message: &str) -> Response {
    json_response(StatusCode::BAD_REQUEST, &err_body("invalid_request_error", message))
}

/// The 503 of a totals operation the owner did not answer within its bound -
/// the bounded-wait rule of `docs/design.md` §3.1, as the router awaits in
/// [`super::body::await_reply`] - and the answer of a route that finds no
/// totals owner for the model it would act on.
fn owner_gone() -> Response {
    json_response(
        StatusCode::SERVICE_UNAVAILABLE,
        &err_body("server_error", "the totals state did not answer within its bound"),
    )
}

/// The shown model's NAME (`serve/handler.py` 706 `shown = router.shown()`,
/// `serve/router.py` 748-754): the router's telemetry view is the one source
/// (TM10b-2a's `TelemetryView.shown`), never re-derived here. `None` is no
/// shown model; `Err` is the answer to send - the router's own error, or the
/// "reply no route asked for" 500 of any other shape.
async fn shown_model(shared: &Shared, route: &str) -> Result<Option<String>, Response> {
    let waiter = match shared.handle.views(Views::Telemetry) {
        Ok(waiter) => waiter,
        Err(err) => return Err(router_error_response(err)),
    };
    let reply = match await_reply(shared, waiter).await {
        Ok(reply) => reply,
        Err(answer) => return Err(answer),
    };
    match reply {
        Reply::Telemetry(view) => Ok(view.shown),
        Reply::Granted { .. }
        | Reply::Failed { .. }
        | Reply::Turn { .. }
        | Reply::Preloaded { .. }
        | Reply::Unloaded { .. }
        | Reply::Reserved { .. }
        | Reply::Released { .. }
        | Reply::Slept { .. }
        | Reply::Metrics(_)
        | Reply::History(_)
        | Reply::Cards(_)
        | Reply::Slots(_)
        | Reply::Stopped
        | Reply::Error { .. } => Err(confused_reply(route, &reply)),
    }
}

/// The shown model's totals owner, or the 503. `None` from the registry cannot
/// happen on a shown model: the registry refuses a model whose totals path is
/// bad, and a refused model is a failed slot the start-up never shows
/// (`serve/server.py` 788-789's `refuse(i, str(e))` - TM10b-2b-2's brief), so
/// the shown name is always a model the registry holds. The arm answers the
/// 503 `owner_gone` body rather than panicking: a route never dies on a book
/// it cannot find.
fn owner_for(routes: &PricingRoutes, name: &str) -> Option<TotalsHandle> {
    routes.registry.handle(name)
}

/// `serve/handler.py` 705-730 on the SHOWN model, in the `do_POST` order: the
/// start-up 503, the gates, the control body, the shown model's owner, then
/// the owner's `set_prices` - the prices stored, `_save_totals`, and the answer.
async fn pricing(State(routes): State<PricingRoutes>, req: Request) -> Response {
    // 1. The start-up gate: while the registry is wired and has shown no model
    // yet, the request is the start-up 503 with `Retry-After` (rule R5.1,
    // `serve/handler.py` 142-148's `starting_guard`).
    if let Some(answer) = starting_gate(&routes.shared) {
        return answer;
    }
    // 2. The gates of a control POST, in the Python's order (handler 621-628):
    // the key, then this route's own-page check (`/api/pricing` is not under
    // `/v1/`, so the page check does not run).
    let (parts, body) = req.into_parts();
    if let Err(deny) = post_gates(&routes.shared, "/api/pricing", PRICING_WHAT, &parts.headers) {
        return deny;
    }
    let req = Request::from_parts(parts, body);
    // 3. The control body: the cap's 413 before a byte is read, then the JSON
    // object or the 400.
    let fields = match json_control_body(req).await {
        Ok(fields) => fields,
        Err(answer) => return answer,
    };
    // 4. The shown model, from the router's telemetry view.
    let name = match shown_model(&routes.shared, "pricing change").await {
        Ok(name) => name,
        Err(answer) => return answer,
    };
    let Some(name) = name else {
        // No shown model after the start-up gate: the books have no front to
        // act on - the 503 of a route with no model.
        return owner_gone();
    };
    // 5. The shown model's totals owner, then the op.
    let Some(state) = owner_for(&routes, &name) else {
        return owner_gone();
    };
    match state.set_prices(Value::Object(fields)).await {
        Ok(Ok(reply)) => json_response(StatusCode::OK, &py_json_compact(&reply)),
        Ok(Err(message)) => value_refusal(&message),
        Err(_) => owner_gone(),
    }
}

/// `serve/handler.py` 731-744 on the SHOWN model, in the `do_POST` order: the
/// start-up 503, the gates, the control body, the shown model - and then the
/// reset the CORE runs: the registry's ticket (`TotalsRegistry::expect_reset`)
/// rides `RouterHandle::totals_reset`, the core's `Effect::TotalsReset` reaches
/// the registry's accounting hook in the order of the accounted requests, and
/// the answer - Python's `{"status": "reset", "previous": ...}` (743), or the
/// `(400, no totals file configured)` of a model without a path (733-735), or
/// the `(503, the totals reset was not answered)` of one that never came -
/// arrives on the ticket's receiver. The gates are [`pricing`]'s, in the same
/// order; the shown model's owner is never touched directly here - the
/// registry's forwarder is the model's books' one writer.
async fn totals_reset(State(routes): State<PricingRoutes>, req: Request) -> Response {
    // 1. The start-up gate: while the registry is wired and has shown no model
    // yet, the request is the start-up 503 with `Retry-After` (rule R5.1,
    // `serve/handler.py` 142-148's `starting_guard`).
    if let Some(answer) = starting_gate(&routes.shared) {
        return answer;
    }
    // 2. The gates of a control POST, in the Python's order (handler 621-628):
    // the key, then this route's own-page check (`/api/totals-reset` is not
    // under `/v1/`, so the page check does not run).
    let (parts, body) = req.into_parts();
    if let Err(deny) = post_gates(&routes.shared, "/api/totals-reset", RESET_WHAT, &parts.headers) {
        return deny;
    }
    let req = Request::from_parts(parts, body);
    // 3. The control body: the cap's 413 before a byte is read, then the JSON
    // object or the 400.
    if let Err(answer) = json_control_body(req).await {
        return answer;
    }
    // 4. The shown model, from the router's telemetry view.
    let name = match shown_model(&routes.shared, "totals reset").await {
        Ok(name) => name,
        Err(answer) => return answer,
    };
    let Some(name) = name else {
        // No shown model after the start-up gate: the books have no front to
        // act on - the 503 of a route with no model.
        return owner_gone();
    };
    // 5. The registry's ticket and the answer's receiver. `None` is a model
    // the registry does not hold - the 503 of a route with no model.
    let Some((ticket, mut answer)) = routes.registry.expect_reset(&name) else {
        return owner_gone();
    };
    // 6. The shown model's `ModelId`: the configured models carry the ids the
    // `Core` gave them (`ServerConfig::models`). The shown name is always a
    // configured model - the registry refuses a model whose totals path is
    // bad, and a refused model is a failed slot the start-up never shows
    // (`serve/server.py` 788-789) - so this arm is the route never dying on a
    // name it cannot send, not a case the start-up leaves open.
    let Some((model_id, _)) = routes.shared.cfg.models.iter().find(|(_, model)| model == &name) else {
        return owner_gone();
    };
    // 7. The send - unless the registry already answered the ticket: a model
    // with NO totals path is answered `(400, no totals file configured)` at
    // once inside `expect_reset`, and its doc says the route sends NOTHING to
    // the core then (there is no book to reset, so no effect can come and none
    // is asked for). `try_recv` is the receiver's own readiness - the
    // receiver the registry hands over, read the way the registry's own tests
    // read it - and it is owed exactly when the send is: for a held model with
    // a path the answer can only be resolved after this route's send reaches
    // the core, never before.
    match answer.try_recv() {
        Ok(inner) => reset_answer(inner),
        Err(TryRecvError::Empty) => {
            if let Err(err) = routes.shared.handle.totals_reset(*model_id, ticket) {
                // The actor ended without taking the reset: the 503 of a
                // closed actor, as every route answers it.
                return router_error_response(err);
            }
            match answer.await {
                Ok(inner) => reset_answer(inner),
                // The sender dropped without an answer: the 503 of a route
                // whose model is gone.
                Err(_) => owner_gone(),
            }
        }
        // The sender dropped without an answer (the ticket keeper is gone):
        // the 503 of a route whose model is gone.
        Err(TryRecvError::Closed) => owner_gone(),
    }
}

/// The reset's answer as the route sends it: the owner's `Ok` - Python's
/// `{"status": "reset", "previous": ...}` (`serve/handler.py` 743) - as the
/// 200, the registry's `Err` (`(400, no totals file configured)` of 733-735,
/// `(503, the totals reset was not answered)` of a reset never answered) as
/// its own status and body.
fn reset_answer(inner: Result<Value, (u16, Value)>) -> Response {
    match inner {
        Ok(reply) => json_response(StatusCode::OK, &py_json_compact(&reply)),
        Err((status, body)) => json_response(
            StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
            &py_json_compact(&body),
        ),
    }
}

/// TM4's `serve/handler.py` 705-730 over one fixed handle: the body, then the
/// owner's `set_prices` - the prices stored, `_save_totals`, and the answer.
async fn pricing_direct(State(state): State<PricingState>, req: Request) -> Response {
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

/// TM4's `serve/handler.py` 731-744 over one fixed handle: the body, then the
/// owner's `reset` - the move to `.prev.json`, the zeroed state, the save and
/// the answer.
async fn totals_reset_direct(State(state): State<PricingState>, req: Request) -> Response {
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
