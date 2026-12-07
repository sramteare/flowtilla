//! The read routes: `/health`, `/v1/models` and `/slots`
//! (`docs/plan.md` §6, task 6b-1).
//!
//! Python: `serve/handler.py` 560-568 (`/health`), 585-589 (`/v1/models`)
//! and 879-928 (`_slots` / `_slot_rows`, rule R5).

use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::response::Response;
use flowtilla_config::placements::GpuMode;
use flowtilla_router::core::types::{Reply, Views};
use serde_json::{Map, Value};

use super::body::{await_reply, confused_reply, json_response, router_error_response};
use super::gates::check_auth;
use super::{await_name, starting_gate, Shared};

/// GET /health, /api/health. Python: `serve/handler.py` 560-568; the figures
/// that need a live engine and the start-up registry (`max_context`,
/// `loading`, `percent`, `swap`, `startup`) arrive with the registry and the
/// engine session (tasks 12c/12d) - until then the route answers the same
/// shape without them, and unlike the rest of the surface it needs no key.
pub(crate) async fn health(State(_shared): State<Shared>, _req: Request) -> Response {
    json_response(StatusCode::OK, "{\"status\": \"ok\", \"service\": \"flowtilla\"}")
}

/// GET /v1/models, /models. Python: `serve/handler.py` 585-589 -
/// `{"object": "list", "data": models, "models": models}`, the same list
/// under both keys ("models" is what newer Codex builds decode).
pub(crate) async fn models(State(shared): State<Shared>, req: Request) -> Response {
    if let Some(deny) = check_auth(&shared, req.headers()) {
        return deny;
    }
    let rows: Vec<String> = shared
        .cfg
        .models
        .iter()
        .map(|(_id, name)| {
            format!(
                "{{\"id\": {}, \"object\": \"model\", \"created\": {}, \"owned_by\": \"flowtilla\"}}",
                super::body::q(name),
                shared.cfg.created
            )
        })
        .collect();
    let data = format!("[{}]", rows.join(", "));
    json_response(
        StatusCode::OK,
        &format!("{{\"object\": \"list\", \"data\": {data}, \"models\": {data}}}"),
    )
}

/// GET /slots with the R5 rules: `?model=` narrows to one resident - a name
/// nothing answers to, a `hold:x` included, is the 404 - and without a name
/// the co-resident server lists every loaded resident, the plain one the
/// shown model's rows untagged (R5.1-R5.4). The `(resident, replica, cards,
/// mode)` snapshot is the core's (`views::slot_targets`); the per-slot engine
/// rows are read outside it, per replica (R5.4, task 12d's engine seam).
///
/// Python: `serve/handler.py` 879-928.
pub(crate) async fn slots(State(shared): State<Shared>, req: Request) -> Response {
    if let Some(deny) = check_auth(&shared, req.headers()) {
        return deny;
    }
    // Rule R5.1 with the start-up registry: `shown()` runs first - while no
    // model is registered the read is the start-up 503 with `Retry-After`,
    // the page's own waiting frame's sibling. Without the registry the route
    // answers exactly as before the wiring.
    if let Some(answer) = starting_gate(&shared) {
        return answer;
    }
    // `parse_qs(...).get("model")`: the first `model=` of the query.
    let name = req
        .uri()
        .query()
        .and_then(|q| q.split('&').find_map(|pair| pair.strip_prefix("model=")));
    let wanted = match name {
        None => None,
        Some(given) => match await_name(&shared, given).await {
            Ok(id) => Some(id),
            // R5.1: unknown -> 404, a hold name (`hold:x`) unknown too; a
            // refused or still-starting model is its own 503 (rule 12c).
            Err(answer) => return answer,
        },
    };
    let waiter = match shared.handle.views(Views::Slots) {
        Ok(waiter) => waiter,
        Err(err) => return router_error_response(err),
    };
    let reply = match await_reply(&shared, waiter).await {
        Ok(reply) => reply,
        Err(answer) => return answer,
    };
    let targets = match reply {
        Reply::Slots(targets) => targets,
        Reply::Granted { .. }
        | Reply::Failed { .. }
        | Reply::Turn { .. }
        | Reply::Preloaded { .. }
        | Reply::Unloaded { .. }
        | Reply::Reserved { .. }
        | Reply::Released { .. }
        | Reply::Slept { .. }
        | Reply::Cards(_)
        | Reply::Metrics(_)
        | Reply::Stopped
        | Reply::Error { .. } => return confused_reply("slots read", &reply),
    };
    // R5.2: the shown model's rows as they were - untagged. Every other
    // branch tags (R5.4).
    let tagged = name.is_some() || shared.cfg.co_resident;
    let mut rows: Vec<Value> = Vec::new();
    for target in &targets {
        if let Some(wanted) = wanted {
            if target.resident != wanted {
                continue;
            }
        }
        let resident = shared
            .cfg
            .models
            .iter()
            .find(|(id, _)| *id == target.resident)
            .map_or_else(|| format!("model-{}", target.resident.0), |(_, name)| name.clone());
        for row in (shared.cfg.slot_rows)(target.replica) {
            let mut row = row;
            if tagged {
                if let Value::Object(fields) = &mut row {
                    tag_row(fields, &resident, &target.cards, target.gpu_mode);
                }
            }
            rows.push(row);
        }
    }
    json_response(
        StatusCode::OK,
        &serde_json::to_string(&Value::Array(rows)).unwrap_or_else(|_| "[]".to_string()),
    )
}

/// GET /metrics: one row per configured model - `loaded`, `unloaded`,
/// `failed`, `loading`, `parked` or `asleep` (rule R5.6, the Python's
/// `metrics` page figures), the refused model's reason, the load's progress
/// and the parked model's held MiB where they exist. The rows are the core's
/// (`crate::views::model_statuses`); the route only answers before the core
/// is reached when the start-up has shown no model yet (rule R5.1: the start-up
/// 503 with `Retry-After`).
///
/// Python: `serve/handler.py` (`/metrics`), the figures of `views.py`.
pub(crate) async fn metrics(State(shared): State<Shared>, req: Request) -> Response {
    if let Some(deny) = check_auth(&shared, req.headers()) {
        return deny;
    }
    if let Some(answer) = starting_gate(&shared) {
        return answer;
    }
    let waiter = match shared.handle.views(Views::Metrics) {
        Ok(waiter) => waiter,
        Err(err) => return router_error_response(err),
    };
    let reply = match await_reply(&shared, waiter).await {
        Ok(reply) => reply,
        Err(answer) => return answer,
    };
    let statuses = match reply {
        Reply::Metrics(statuses) => statuses,
        Reply::Granted { .. }
        | Reply::Failed { .. }
        | Reply::Turn { .. }
        | Reply::Preloaded { .. }
        | Reply::Unloaded { .. }
        | Reply::Reserved { .. }
        | Reply::Released { .. }
        | Reply::Slept { .. }
        | Reply::Cards(_)
        | Reply::Slots(_)
        | Reply::Stopped
        | Reply::Error { .. } => return confused_reply("metrics read", &reply),
    };
    let rows: Vec<Value> = statuses
        .iter()
        .map(|status| {
            let mut row = Map::new();
            row.insert("name".to_string(), Value::String(status.name.clone()));
            row.insert("value".to_string(), Value::String(status.value.as_str().to_string()));
            row.insert(
                "error".to_string(),
                status.error.clone().map_or(Value::Null, Value::String),
            );
            row.insert(
                "progress_percent".to_string(),
                status.progress_percent.map_or(Value::Null, Value::from),
            );
            row.insert(
                "parked_mib".to_string(),
                status.parked_mib.map_or(Value::Null, Value::from),
            );
            Value::Object(row)
        })
        .collect();
    let body = serde_json::to_string(&Value::Object(
        [("models".to_string(), Value::Array(rows))]
            .into_iter()
            .collect::<Map<_, _>>(),
    ))
    .unwrap_or_else(|_| "{\"models\": []}".to_string());
    json_response(StatusCode::OK, &body)
}

/// R5.4: every row gets `resident` (the alias), `cards` (sorted; `null`
/// where unknown) and `gpu_mode` (`"pool"` for a several-replica model - the
/// core marks it - else the replica's gpu-mode, else `"single"`).
fn tag_row(
    fields: &mut Map<String, Value>,
    resident: &str,
    cards: &flowtilla_router::core::types::Cards,
    gpu_mode: Option<GpuMode>,
) {
    fields.insert("resident".to_string(), Value::String(resident.to_string()));
    let cards = match cards {
        None => Value::Null,
        Some(cards) => Value::Array(cards.iter().map(|c| Value::from(*c)).collect()),
    };
    fields.insert("cards".to_string(), cards);
    let mode = match gpu_mode {
        None => "single",
        Some(GpuMode::Peer) => "peer",
        Some(GpuMode::Split) => "split",
        Some(GpuMode::Tensor) => "tensor",
        Some(GpuMode::Pool) => "pool",
    };
    fields.insert("gpu_mode".to_string(), Value::String(mode.to_string()));
}
