//! `GET /api/monitor` and `POST /api/monitor/clear`, not mounted yet.
//!
//! Python: `basalt @ 0db0a4faa, serve/handler.py` 505-513 - the `GET` answers
//! `monitor.gather(router.services, rid)` with 200, and a `?id=` that no
//! model holds is the 404 `{"error": {"message": "request not found"}}`;
//! 620-632 - `POST /api/monitor/clear` runs the `do_POST` gates and answers
//! `monitor.clear(router.services)` = `{"remaining": n}` with 200. `parse_qs`
//! drops blank values (`keep_blank_values=False`), so `?id=` is no id at all,
//! and a repeated `id=` takes the first value. The body is `json.dumps(obj,
//! ensure_ascii=False)` under `Content-Type: application/json` (434-449).
//!
//! The gates are per-handler calls, as `routes/control.rs` makes them: the
//! `GET` runs `_authorized` first (`serve/handler.py` 506 with 453-461 - the
//! Python's second 401 write at 506-507 is its double-response bug, `_authorized`
//! has already answered, and is not reproduced), and the clear runs
//! `post_gates` - the key, then the `OWN_PAGE_ROUTES` own-page check (71-72,
//! 620-628, 1016-1031) - and then the control body check `_control_body`
//! (629-630, 982-1014) through the same helpers `routes::control` uses. The
//! state the routes carry is the app's `Shared` (what the gates read) beside
//! the hub (what the answers read). The routes only SEND: what they read is
//! the small `MonitorHub` trait, so a test mounts them on its own rings and
//! the telemetry hub later owns the storage behind it.

use std::sync::Arc;

use axum::extract::{OriginalUri, Request, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::Response;
use axum::routing::{get, post};
use axum::Router;
use flowtilla_router::api::RouterHandle;
use serde_json::{json, Value};

use super::body::{control_body, drain_control_body, json_response};
use super::gates;
use super::{ServerConfig, Shared};
use crate::telemetry::monitor::{self, py_dumps, Model, MonitorRing};

/// The `OWN_PAGE_ROUTES` sentence of the clear
/// (`serve/handler.py` 72): a foreign Origin is told the request monitor can
/// be cleared only from the server's own page.
const CLEAR_WHAT: &str = "the request monitor can be cleared";

/// What the routes read: every configured model's monitor answer and the
/// clear over all of them - `serve/monitor.py` 325-341 behind the handler's
/// two doors. The hub that stores the rings implements this (with its own
/// lock); a test implements it over plain rings.
pub trait MonitorHub: Send + Sync {
    /// `serve/monitor.py` 330-341 `gather` over every model: `Some` with the
    /// list or the found detail, `None` when `request_id` is set and no model
    /// holds the record. Answered asynchronously: a hub that stores its rings
    /// behind an actor answers over a channel, and the handler awaits it
    /// without holding a worker. The id is owned so the future borrows
    /// nothing from the request.
    fn gather(&self, request_id: Option<String>) -> futures_util::future::BoxFuture<'_, Option<Value>>;

    /// `serve/monitor.py` 325-327 `clear` over every model: `{"remaining": n}`.
    /// Answered asynchronously like [`MonitorHub::gather`].
    fn clear(&self) -> futures_util::future::BoxFuture<'_, Value>;
}

/// The state the routes carry: the app's `Shared` - what the gates read
/// ([`gates::check_auth`], [`gates::post_gates`]) - beside the hub - what the
/// answers read. The app builds one over its own handle and config when it
/// mounts the routes; a test builds one the same way ([`MonitorState::new`]).
#[derive(Clone)]
pub struct MonitorState {
    shared: Shared,
    hub: Arc<dyn MonitorHub>,
}

impl MonitorState {
    /// The state over a router handle and a config: `Shared` is what the app
    /// builds from them (`routes/mod.rs`), start-up receiver and all, and the
    /// hub is what the routes answer from.
    #[must_use = "the state answers nothing until `router` mounts it"]
    pub fn new(handle: RouterHandle, cfg: ServerConfig, hub: Arc<dyn MonitorHub>) -> Self {
        let startup = handle.startup();
        Self {
            shared: Shared {
                handle,
                cfg: Arc::new(cfg),
                startup,
            },
            hub,
        }
    }
}

/// The routes of this module, for the app to merge (not mounted yet). The
/// gates are the routes' own calls, so the router needs no edge in front of
/// it for them - the app's edge layer still travels with the merged routes.
#[must_use = "these routes do nothing unless they are merged into the app"]
pub fn router(state: MonitorState) -> Router {
    Router::new()
        .route("/api/monitor", get(list_monitor))
        .route("/api/monitor/clear", post(clear_monitor))
        .with_state(state)
}

/// Python: `serve/handler.py` 505-513. The key gate runs first, as `do_GET`
/// runs it (506): on a keyed server a missing or wrong key is the 401 of
/// `_authorized` (453-461), and the right key - `Authorization: Bearer` or
/// `x-api-key` - answers the gather.
async fn list_monitor(
    State(state): State<MonitorState>,
    OriginalUri(uri): OriginalUri,
    headers: HeaderMap,
) -> Response {
    if let Some(deny) = gates::check_auth(&state.shared, &headers) {
        return deny;
    }
    let request_id = query_id(uri.query().unwrap_or(""));
    match state.hub.gather(request_id).await {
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

/// Python: `serve/handler.py` 620-632. The gates run in the `do_POST` order,
/// as `routes::control` runs them: the key (620-621), then the own-page check
/// of the `OWN_PAGE_ROUTES` entry (71-72, 626-628, 1016-1031 - the JSON type
/// and the Origin, before any body is read), then the control body check
/// (629-630, 982-1014): a bad or over-64-KiB `Content-Length` is the 400/413
/// and a body that stops arriving is the 400. Only then the answer, 200
/// `{"remaining": n}` (631-632).
async fn clear_monitor(State(state): State<MonitorState>, req: Request) -> Response {
    let (parts, body) = req.into_parts();
    if let Err(deny) = gates::post_gates(&state.shared, "/api/monitor/clear", CLEAR_WHAT, &parts.headers) {
        return deny;
    }
    if let Err(deny) = control_body(parts.headers.get(header::CONTENT_LENGTH).and_then(|v| v.to_str().ok())) {
        return deny;
    }
    // The Python reads and throws the body away so the client sees no reset
    // (`_control_body`), under the control cap; hyper drains it the same way.
    let req = Request::from_parts(parts, body);
    if let Err(deny) = drain_control_body(req).await {
        return deny;
    }
    json_response(StatusCode::OK, &py_dumps(&state.hub.clear().await, None))
}

/// One model's monitor as the shared-rings hub holds it: the ring - an `Arc`
/// because a replica of the model shares the primary's ring
/// (`serve/service.py` 283-288 `self.monitor = primary.monitor`) - and the
/// model's `live_reqs` count (`serve/monitor.py` 316).
pub struct SharedModel {
    /// The ring.
    pub ring: Arc<MonitorRing>,
    /// `len(svc.live_reqs)`.
    pub in_flight: usize,
}

/// A GATHER-only hub over a list of shared rings: the gather answer visits
/// each DISTINCT ring once - a ring already visited (the same `Arc`, as a
/// replica's entry is) is skipped - so the records, the `in_flight` and the
/// `capacity` (`RECORDS` x distinct rings) count each ring once
/// (`serve/monitor.py` 312-322, 330-341). The first entry naming a ring
/// supplies its `in_flight`, as the Python's `services` holds the primary
/// (`serve/router.py` 332, 706: one service per model, the replicas beside
/// it).
///
/// This is deliberately NOT a [`MonitorHub`]: the Python's `Monitor.clear`
/// (`serve/monitor.py` 117-125) forgets the finished records and marks the
/// running ones cleared, and clearing needs `&mut` access to every ring -
/// which an `Arc` cannot give without a lock, and std locks are banned here.
/// The hub that owns the rings - the telemetry hub (TM10) - clears them with
/// [`monitor::clear`] and mounts its own [`MonitorHub`]; this one only
/// gathers.
pub struct SharedRingsHub {
    models: Vec<SharedModel>,
}

impl SharedRingsHub {
    /// The hub over the list of shared rings, in visit order.
    #[must_use = "the hub answers nothing until the routes mount it"]
    pub fn new(models: Vec<SharedModel>) -> Self {
        Self { models }
    }

    /// Every distinct ring's records (`serve/monitor.py` 312-322, 330-341), a
    /// replica's shared ring visited once.
    ///
    /// CPU work bounded by `RECORDS` x the distinct rings: it runs on the
    /// hub's own thread (or a blocking task), never directly on a runtime
    /// worker - the async `MonitorHub` that TM10 mounts calls it from there.
    #[must_use]
    pub fn gather(&self, request_id: Option<&str>) -> Option<Value> {
        let views: Vec<Model<'_>> = distinct_models(&self.models)
            .iter()
            .map(|&index| Model {
                ring: &self.models[index].ring,
                in_flight: self.models[index].in_flight,
            })
            .collect();
        monitor::gather(&views, request_id)
    }
}

/// The indices of the models whose ring was not visited yet (`Arc::ptr_eq`):
/// a replica shares its primary's ring, and visiting it twice would count its
/// records, its `in_flight` and its share of the `capacity` twice
/// (`serve/monitor.py` 330-341).
fn distinct_models(models: &[SharedModel]) -> Vec<usize> {
    let mut seen: Vec<&Arc<MonitorRing>> = Vec::new();
    let mut out = Vec::new();
    for (index, model) in models.iter().enumerate() {
        if !seen.iter().any(|ring| Arc::ptr_eq(ring, &model.ring)) {
            seen.push(&model.ring);
            out.push(index);
        }
    }
    out
}
