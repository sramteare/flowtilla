//! The read routes: `/health`, `/v1/models` and `/slots`
//! (`docs/plan.md` §6, task 6b-1).
//!
//! Python: `serve/handler.py` 561-568 (`/health`), 586-590 (`/v1/models`)
//! and 879-928 (`_slots` / `_slot_rows`, rule R5).

use std::time::Duration;

use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::response::Response;
use flowtilla_config::placements::GpuMode;
use flowtilla_engine::backend::{SlotRow, SlotTable};
use flowtilla_engine::outcome::EngineError;
use flowtilla_router::api::{
    Await, ModelId, ModelStatus, ModelValue, ReplicaId, Reply, RequestRecord, Views, RETRY_AFTER_S,
};
use futures_util::future::join_all;
use serde_json::{json, Map, Value};

use super::body::{await_reply, confused_reply, err_body, json_response, q, refusal_answer, router_error_response};
use super::gates::check_auth;
use super::{alias_of, await_name, query_model, shown_alias, shown_model, shown_or_answer, starting_gate, Shared};

/// GET /health, /api/health. Python: `serve/handler.py` 565-568 - the whole
/// dict it answers, in the Python's key order and types, and unlike the rest
/// of the surface it needs no key. `status` (L565), `max_context` (L565,
/// `shown.engine.max_context`: the wired engine facts' `n_ctx`, the Python's
/// 0 while no engine has answered, `serve/engine/process.py` 317/351),
/// `model` (L565, the shown model's alias `shown.model`), `images` (L566,
/// `shown.vision is not None`: the facts' `vision`), `api_key` (L566,
/// `bool(shared.api_key)`), `loaded` (L567, `shown.loaded()`,
/// `serve/service.py` 290) and `loading` (L567, `shown.loading`) from the
/// core's state word of the shown model, `service` (L567: Basalt's - the
/// identity the operator tool `llm-stats` picks its parser by, plan §10.2
/// TG1), `percent` (L568, the load's `shown.load_progress()` percent, which
/// answers only while a load runs, `serve/service.py` 444-448 - and the core
/// keeps its percent with the engine session, task 12d) and `swap` (L568,
/// `router.swap_status()`, `serve/router.py` 784-787: `None` with no swap
/// under way - this router has none yet, so it stands `null`). A core read
/// that does not answer leaves `loaded`/`loading` false and `percent` null -
/// the Python's figures with no engine running; the health check itself never
/// fails over it. While the registration runs and no service is shown the
/// route is the start-up 503 of 561-562 instead.
pub(crate) async fn health(State(shared): State<Shared>, _req: Request) -> Response {
    // Python: `serve/handler.py` 561-562 - while the registration runs and no
    // service is shown, the health check is the start-up 503: Python's own
    // body and the `Retry-After` of rule R4.10, not the error-body 503 the
    // model routes answer with.
    if let Some(answer) = starting_health(&shared) {
        return answer;
    }
    let alias = shown_alias(&shared);
    let facts = shown_model(&shared).and_then(|model| (shared.cfg.engine_facts)(model));
    // The shown model's row of the core's books: the words `loaded` and
    // `loading` answer L567 and the load's percent L568. The read is bounded
    // by `control_wait` like every other router answer, and one that does not
    // answer leaves the unloaded figures (the Python's reads are in-process
    // and never fail).
    let standing = match &alias {
        Some(alias) => metrics_rows(&shared, "health read")
            .await
            .unwrap_or_default()
            .into_iter()
            .find(|status| &status.name == alias),
        None => None,
    };
    let loaded = standing
        .as_ref()
        .is_some_and(|status| status.value == ModelValue::Loaded);
    let loading = standing
        .as_ref()
        .is_some_and(|status| status.value == ModelValue::Loading);
    // L568: `load.get("percent") if load else None` - the progress travels
    // with a load under way only (`serve/service.py` 444-448).
    let percent = standing
        .filter(|status| status.value == ModelValue::Loading)
        .and_then(|status| status.progress_percent);
    let model = alias.map_or_else(|| "null".to_string(), |name| q(&name));
    json_response(
        StatusCode::OK,
        &format!(
            "{{\"status\": \"ok\", \"max_context\": {}, \"model\": {model}, \"images\": {}, \"api_key\": {}, \
             \"loaded\": {loaded}, \"loading\": {loading}, \"service\": \"basalt\", \"percent\": {}, \"swap\": \
             null}}",
            facts.as_ref().map_or(0, |facts| facts.n_ctx),
            facts.as_ref().is_some_and(|facts| facts.vision),
            !shared.cfg.api_key.is_empty(),
            percent.map_or_else(|| "null".to_string(), |percent| percent.to_string()),
        ),
    )
}

/// The start-up 503 of `/health`: Python's
/// `{"status": "starting", "service": ..., "api_key": ..., "startup": ...}`
/// body (`serve/handler.py` 561-562), the `startup` figure being the
/// registration's status (`serve/startup.py` L106-111, the router's
/// `StartupStatus`), and the `Retry-After` of rule R4.10. `None` where the
/// server shows a model or has no start-up wiring - the route stands and
/// answers 200.
fn starting_health(shared: &Shared) -> Option<Response> {
    let view = shared.startup.as_ref()?.borrow();
    if !(view.registering() && view.shown().is_none()) {
        return None;
    }
    let status = view.status();
    let failed: Vec<String> = status
        .failed
        .iter()
        .map(|model| {
            format!(
                "{{\"model\": {}, \"error\": {}}}",
                q(&model.model),
                model
                    .error
                    .as_ref()
                    .map_or_else(|| "null".to_string(), |error| q(error))
            )
        })
        .collect();
    let startup = format!(
        "{{\"state\": \"{}\", \"total\": {}, \"checked\": {}, \"failed\": [{}]}}",
        status.state(),
        status.total,
        status.checked,
        failed.join(", ")
    );
    Some(refusal_answer(
        StatusCode::SERVICE_UNAVAILABLE,
        &format!(
            "{{\"status\": \"starting\", \"service\": \"basalt\", \"api_key\": {}, \"startup\": {}}}",
            !shared.cfg.api_key.is_empty(),
            startup
        ),
        Some(RETRY_AFTER_S),
    ))
}

/// GET /v1/models, /models. Python: `serve/handler.py` 586-590 -
/// `{"object": "list", "data": models, "models": models}`, the same list
/// under both keys ("models" is what newer Codex builds decode). The rows are
/// the Python's `Service.model_entry()` (`serve/service.py` 114-123) as far as
/// this server knows them: `owned_by` is `"basalt"` (L117), `status` is the
/// `{"value": ...}` word `model_entry` picks from the model's state (L116,
/// L118) - read from the core's books, `unloaded` for every state but
/// `loaded`/`loading` and for a row the core does not hold, as the Python's
/// ternary counts a service that neither loads nor is loaded - and
/// `meta.n_ctx` is the engine's context (L120-121): the wired facts' `n_ctx`,
/// the Python chain's fall-through `0` while no engine figure exists
/// (`serve/engine/process.py` 317). The entry's `asleep`, `architecture` and
/// `_row`'s `parked_mib` stay out of the row until their figures have a seam
/// (`TG1a`'s scope, plan §10.2). A core read that does not answer leaves every
/// row `unloaded` - the Python's not-loaded value; the discovery route never
/// fails over it.
///
/// With the start-up registry wired the rows are the registry's slots, in the
/// config's order (`Router.models`, `serve/router.py` 596-602): a `READY` slot
/// takes today's row for its model, keyed by the slot's name - the Service's own
/// once the registration renamed it - and every other slot takes
/// `Registry.placeholder` (`serve/startup.py` 112-117): a `starting` one
/// `{"value": "starting"}`, a refused one `{"value": "failed", "error": <why>}`,
/// so a model the pass refuses is listed as a failed row instead of vanishing,
/// and `meta.n_ctx` is the slot's configured context where the engine's has not
/// answered. Which slot stands where is the published state's own word
/// (`StartupView::outcome_of`), the same decision the request gate makes.
pub(crate) async fn models(State(shared): State<Shared>, req: Request) -> Response {
    if let Some(deny) = check_auth(&shared, req.headers()) {
        return deny;
    }
    let statuses = metrics_rows(&shared, "models read").await.unwrap_or_default();
    // Python: `serve/service.py` 116 - "loading" if the service loads, "loaded"
    // if it is up, "unloaded" else.
    let value_of = |name: &str| match statuses.iter().find(|status| status.name == name) {
        Some(status) if status.value == ModelValue::Loaded => "loaded",
        Some(status) if status.value == ModelValue::Loading => "loading",
        Some(_) | None => "unloaded",
    };
    // A model the core holds, as `Service.model_entry()` (`serve/service.py`
    // 114-123) writes it: Python's key order, `meta.n_ctx` the engine's context
    // and the Python chain's fall-through `0` while no engine figure exists.
    let held = |name: &str, model: ModelId| {
        format!(
            "{{\"id\": {}, \"object\": \"model\", \"created\": {}, \"owned_by\": \"basalt\", \"status\": \
             {{\"value\": {}}}, \"meta\": {{\"n_ctx\": {}}}}}",
            q(name),
            shared.cfg.created,
            q(value_of(name)),
            (shared.cfg.engine_facts)(model).map_or(0, |facts| facts.n_ctx),
        )
    };
    // A slot with no Service yet, as `Registry.placeholder`
    // (`serve/startup.py` 112-117) writes it: the same keys in the same order,
    // the status the slot stands at and - a refused one alone - its reason, and
    // `meta.n_ctx` the slot's configured context.
    let placeholder = |name: &str, value: &str, error: Option<&String>, n_ctx: u64| {
        format!(
            "{{\"id\": {}, \"object\": \"model\", \"created\": {}, \"owned_by\": \"basalt\", \"status\": \
             {{{}}}, \"meta\": {{\"n_ctx\": {}}}}}",
            q(name),
            shared.cfg.created,
            match error {
                Some(error) => format!("\"value\": \"{value}\", \"error\": {}", q(error)),
                None => format!("\"value\": \"{value}\""),
            },
            n_ctx,
        )
    };
    let rows: Vec<String> = match shared.startup.as_ref() {
        Some(startup) => {
            let view = startup.borrow();
            let mut rows: Vec<String> = Vec::with_capacity(view.slots.len());
            for slot in &view.slots {
                // The slot's own word off the published state
                // (`StartupView::outcome_of`, the same decision the routes' gate
                // makes): `Proceed` is Python's `slot.state == READY`, `Failed`
                // its refused slot, and a slot still `starting` - held or
                // announced - is the placeholder's `starting`.
                match view.outcome_of(&slot.name) {
                    Await::Proceed { .. } => rows.push(held(&slot.name, slot.model)),
                    Await::Failed { .. } => {
                        rows.push(placeholder(&slot.name, "failed", slot.error.as_ref(), slot.max_context));
                    }
                    Await::Held | Await::Starting { .. } | Await::Unknown => {
                        rows.push(placeholder(&slot.name, "starting", None, slot.max_context));
                    }
                }
            }
            rows
        }
        None => shared.cfg.models.iter().map(|(id, name)| held(name, *id)).collect(),
    };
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
/// rows are read outside it, per replica, from that replica's engine
/// (`RouterHandle::engine` -> `ReplicaBackend::slots_op`, R5.4) and are built
/// by [`python_row`] - Python's 23 idle keys in Python's order (TG1b-1).
///
/// Python: `serve/handler.py` 879-928, the rows of `serve/service.py`
/// 1095-1182.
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
    let name = query_model(&req);
    let wanted = match &name {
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
        | Reply::History(_)
        | Reply::Telemetry(_)
        | Reply::Stopped
        | Reply::Error { .. } => return confused_reply("slots read", &reply),
    };
    // R5.2: the shown model's rows as they were - untagged. Every other
    // branch tags (R5.4).
    let tagged = name.is_some() || shared.cfg.co_resident;
    // R5.4 + review M1: the wanted targets' engine rows are read
    // CONCURRENTLY, each bounded by [`SLOTS_READ_WAIT`], so one hung engine
    // cannot stall `GET /slots` (or llm-stats' poll) for `control_wait`; the
    // rows are built in the targets' order.
    let wanted_targets: Vec<_> = match wanted {
        Some(wanted) => targets.iter().filter(|target| target.resident == wanted).collect(),
        None => targets.iter().collect(),
    };
    let reads = wanted_targets.iter().map(|target| {
        let shared = shared.clone();
        let replica = target.replica;
        async move { engine_slots(&shared, replica).await }
    });
    let answers = join_all(reads).await;
    let mut rows: Vec<Value> = Vec::new();
    for (target, answer) in wanted_targets.iter().zip(answers) {
        let resident = shared
            .cfg
            .models
            .iter()
            .find(|(id, _)| *id == target.resident)
            .map_or_else(|| format!("model-{}", target.resident.0), |(_, name)| name.clone());
        // Python: `total = max(1, engine.batch)` (`serve/service.py` 1080,
        // 1086) - the row count a LOADED service answers whatever its engine
        // says of its slots; 1 while the model has no engine facts.
        let count = (shared.cfg.engine_facts)(target.resident).map_or(1, |facts| facts.batch.max(1)) as usize;
        // R5.4: the replica's engine rows, read outside the core's snapshot.
        // A replica with no engine at all is Python's not-alive `[]`
        // (`serve/handler.py` 921-922) and stands out of the answer.
        let slots = match answer {
            SlotsRead::NoEngine => continue,
            // Python: `_engine_slots` (basalt @ 0db0a4faa `serve/service.py`
            // 1089-1093) takes the engine's own slot table ONLY when its
            // length equals `total = max(1, engine.batch)`; any other length -
            // empty, short or long - is `None`, and `slot_table` (1095-1125)
            // then builds every row from the router's own live requests
            // (`slot_stats`, 1078-1087): the same fallback a failed read gets,
            // without the warn, the engine having answered (ds-tg1b1-r2
            // MEDIUM). An exact table stands in its order, renumbered so row N
            // is the engine's slot N ([`engine_table`]); the requests the
            // engine still queues take no row ([`active`]).
            SlotsRead::Rows(table) => engine_table(table.rows, count, active(target.in_flight, table.queue_depth)),
            SlotsRead::Failed => {
                tracing::warn!(replica = ?target.replica, "the engine's slots read failed");
                fallback_rows(count, target.in_flight)
            }
            SlotsRead::TimedOut => {
                tracing::warn!(replica = ?target.replica, "the engine's slots read timed out");
                fallback_rows(count, target.in_flight)
            }
            // Unsupported is the normal answer of an engine with no slot
            // table: no warn, the same fallback.
            SlotsRead::Unsupported => fallback_rows(count, target.in_flight),
        };
        for row in slots {
            // `serve/service.py` 1148: the row's `n_ctx` is the ENGINE's
            // `max_context`, which the wired engine facts carry - the source
            // `/props` and `/v1/models` already read (L23, L173). While LC5 has
            // wired no facts the row falls back to the SLOT's own context: a
            // known gap until the facts land, not Python's figure.
            let n_ctx = (shared.cfg.engine_facts)(target.resident).map_or(u64::from(row.n_ctx), |facts| facts.n_ctx);
            let mut row = python_row(&row, n_ctx);
            if tagged {
                tag_row(&mut row, &resident, &target.cards, target.gpu_mode);
            }
            rows.push(Value::Object(row));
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
    // `?model=` narrows the read to one model - `router.metrics(shown)` of
    // that one Service (`serve/handler.py` 539-541) - and a name nothing
    // answers to is the caller's 404. The engine figures of the row
    // (`engine.model`, and a record's engine figures - the path, the tokens,
    // the timings) are the adapter's and stay phase 2; the `requests` log
    // itself is the core's per-model history (F3).
    let named = match query_model(&req) {
        None => None,
        Some(given) => match await_name(&shared, &given).await {
            Ok(id) => Some(id),
            Err(answer) => return answer,
        },
    };
    let wanted = named.map(|id| alias_of(&shared, id));
    let statuses = match metrics_rows(&shared, "metrics read").await {
        Ok(statuses) => statuses,
        Err(answer) => return answer,
    };
    let rows: Vec<Value> = statuses
        .iter()
        .filter(|status| wanted.as_ref().is_none_or(|name| &status.name == name))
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
    // F3's `requests` row: the named model's finished requests - or the shown
    // model's with no `?model=`, as `router.metrics(shown)` reads them - the
    // core's per-model history (`Service.history`, `serve/service.py` L226),
    // newest last. A record's engine figures are the adapter's (phase 2), so
    // the row is the two ids the core keeps of the request.
    let requests: Vec<Value> = match named.or_else(|| shown_model(&shared)) {
        Some(model) => match history_rows(&shared, model, "metrics read").await {
            Ok(records) => records
                .iter()
                .map(|record| {
                    let mut row = Map::new();
                    row.insert("turn".to_string(), Value::from(record.turn.0));
                    row.insert("replica".to_string(), Value::from(record.replica.0));
                    Value::Object(row)
                })
                .collect(),
            Err(answer) => return answer,
        },
        None => Vec::new(),
    };
    let body = serde_json::to_string(&Value::Object(
        [
            ("models".to_string(), Value::Array(rows)),
            ("requests".to_string(), Value::Array(requests)),
        ]
        .into_iter()
        .collect::<Map<_, _>>(),
    ))
    .unwrap_or_else(|_| "{\"models\": [], \"requests\": []}".to_string());
    json_response(StatusCode::OK, &body)
}

/// GET /v1/status. Python: `serve/handler.py` 601-605 - the shown model's
/// `v1_status()` merged with the model list, the swap and the start-up
/// registry's status, and `{"service": "basalt"}` alone while no service is up.
/// The router half is the two words the Python's dict opens with
/// (`serve/service.py` 1271: `"service"`, `"model"`), and when the shown model
/// has engine facts the engine half joins them in the Python's key order
/// (`serve/service.py` 1297-1330): the core's state words, `auto_load`,
/// `engine`, `cache_max_tokens`, `context` and `concurrency`. Without facts
/// the route answers the two words exactly as before the facts.
///
/// Deferred with the reason: `load`, `external_sleep` and `structured_output`
/// (which needs a constrained-decoding fact) stay phase 2; so do the
/// `started`/`uptime_s` pair, the scheduler keys, the GPU/RAM telemetry and
/// the timings (the engine session's and the core scheduler's figures), while
/// `models` is what `/v1/models` already answers and `swap` and `startup`
/// stand with their own halves.
pub(crate) async fn v1_status(State(shared): State<Shared>, req: Request) -> Response {
    if let Some(deny) = check_auth(&shared, req.headers()) {
        return deny;
    }
    let Some(model) = shown_model(&shared) else {
        return json_response(StatusCode::OK, "{\"service\": \"basalt\"}");
    };
    let alias = alias_of(&shared, model);
    let Some(facts) = (shared.cfg.engine_facts)(model) else {
        return json_response(
            StatusCode::OK,
            &format!("{{\"service\": \"basalt\", \"model\": {}}}", q(&alias)),
        );
    };
    // The state words are the core's, from the standing this file already
    // reads (one metrics read, no new router command); a read that holds no
    // row leaves all three false.
    let standing = match model_standing(&shared, &alias).await {
        Ok(standing) => standing,
        Err(answer) => return answer,
    };
    let (loaded, loading, asleep) = match standing {
        Some((ModelValue::Loaded, _)) => (true, false, false),
        Some((ModelValue::Loading, _)) => (false, true, false),
        Some((ModelValue::Asleep | ModelValue::Parked, _)) => (false, false, true),
        Some((ModelValue::Unloaded | ModelValue::Failed, _)) | None => (false, false, false),
    };
    let serving = facts.batch.max(1);
    let body = json!({
        "service": "basalt",
        "model": alias,
        "loaded": loaded,
        "loading": loading,
        "asleep": asleep,
        "auto_load": facts.autoload,
        "engine": facts.version,
        "cache_max_tokens": facts.n_ctx,
        "context": {
            "native": facts.n_ctx,
            "max_positions": facts.n_ctx,
            "elastic_kv_ceiling": facts.elastic_kv_ceiling,
        },
        "concurrency": {
            "serving": serving,
            "requested": serving,
        },
    });
    json_response(
        StatusCode::OK,
        &serde_json::to_string(&body).unwrap_or_else(|_| "{}".to_string()),
    )
}

/// GET /props. Python: `serve/handler.py` 869-905 `_props`: `?model=` names the
/// model (none: the shown one), a name nothing answers to is the 404, and a load
/// under way is waited for rather than refused (`svc.wait_load()`, L875) - so a
/// load that fails answers this route its error instead of a body.
///
/// The props themselves, where the model has engine facts, are the Python's
/// dict in the Python's key order (`serve/handler.py` 945-980) - see
/// [`props_body`]. Without facts the props are what the router already holds:
/// the model's name and whether its engine is up, both of which are the
/// core's books.
pub(crate) async fn props(State(shared): State<Shared>, req: Request) -> Response {
    if let Some(deny) = check_auth(&shared, req.headers()) {
        return deny;
    }
    let name = match query_model(&req) {
        None => match shown_or_answer(&shared) {
            Ok(model) => model,
            Err(answer) => return answer,
        },
        Some(given) => match await_name(&shared, &given).await {
            Ok(model) => model,
            Err(answer) => return answer,
        },
    };
    let alias = alias_of(&shared, name);
    let sleeping = match wait_for_load(&shared, &alias).await {
        Ok(sleeping) => sleeping,
        Err(answer) => return answer,
    };
    let Some(facts) = (shared.cfg.engine_facts)(name) else {
        return json_response(
            StatusCode::OK,
            &format!("{{\"model_alias\": {}, \"is_sleeping\": {sleeping}}}", q(&alias)),
        );
    };
    json_response(StatusCode::OK, &props_body(&facts, &alias, sleeping))
}

/// The `/props` body of a model whose engine has answered: the Python's dict
/// in the Python's key order (`serve/handler.py` 945-980), `model_path` and
/// `build_info` appended only where the engine gives them. The `basalt` block
/// is Basalt's own (engine-agnostic: other engines get none yet - followup).
fn props_body(facts: &crate::facts::Facts, alias: &str, sleeping: bool) -> String {
    let mut body = Map::from_iter([
        (
            "default_generation_settings".to_string(),
            json!({"n_ctx": facts.n_ctx, "params": generation_params(facts)}),
        ),
        ("total_slots".to_string(), json!(facts.total_slots)),
        ("model_alias".to_string(), json!(alias)),
        ("chat_template".to_string(), json!(facts.chat_template)),
        (
            "modalities".to_string(),
            json!({"vision": facts.vision, "video": facts.video}),
        ),
        ("models_autoload".to_string(), json!(facts.autoload)),
        ("is_sleeping".to_string(), json!(sleeping)),
        ("chat_template_caps".to_string(), json!(facts.dialect_caps)),
    ]);
    if let Some(path) = &facts.model_path {
        body.insert("model_path".to_string(), json!(path));
    }
    if let Some(version) = &facts.version {
        body.insert("build_info".to_string(), json!(format!("{} {}", facts.engine, version)));
    }
    if facts.engine == "basalt" {
        body.insert("basalt".to_string(), basalt_block(facts));
    }
    serde_json::to_string(&Value::Object(body)).unwrap_or_else(|_| "{}".to_string())
}

/// The `params` of `default_generation_settings` (Python `serve/handler.py`
/// 962-966): the engine's sampling defaults in their own order, kept only
/// under the names the Python keeps - renamed the way it renames - and
/// `n_predict` last.
fn generation_params(facts: &crate::facts::Facts) -> Value {
    /// The kept names as `(the engine's, the props')`.
    const KEPT: [(&str, &str); 9] = [
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("top_k", "top_k"),
        ("min_p", "min_p"),
        ("seed", "seed"),
        ("repetition_penalty", "repeat_penalty"),
        ("presence_penalty", "presence_penalty"),
        ("frequency_penalty", "frequency_penalty"),
        ("penalty_last_n", "repeat_last_n"),
    ];
    let mut params = Map::new();
    for (name, value) in &facts.sampling_defaults {
        if let Some(&(_from, into)) = KEPT.iter().find(|(from, _)| *from == name.as_str()) {
            params.insert(into.to_string(), value.clone());
        }
    }
    params.insert("n_predict".to_string(), json!(-1));
    Value::Object(params)
}

/// The `basalt` block: Basalt's version and the Python's fixed capability
/// list (`serve/handler.py` 971-980) with `video` on top when video is on.
fn basalt_block(facts: &crate::facts::Facts) -> Value {
    let mut capabilities = vec![json!("answer_now"), json!("logprobs"), json!("documents")];
    if facts.video {
        capabilities.push(json!("video"));
    }
    json!({
        "version": facts.version.clone(),
        "capabilities": capabilities,
    })
}

/// How often the load wait looks at the core again. The Python blocks on
/// `Service.loading`'s condition variable (`serve/handler.py` 875); the router
/// publishes no such notification, so the read is polled - the same 10 ms step
/// `GenState::wait_ended` and the fake's gates poll with.
const LOAD_POLL: Duration = Duration::from_millis(10);

/// The reason a failed load answers with when the core kept no text for it.
const FAILED_LOAD: &str = "the load failed";

/// The Python's `svc.wait_load()` (`serve/handler.py` 875): a load under way is
/// waited for, not refused, and a load that failed answers the route the
/// `GpuBusy`/`EngineDied` 503 of L877-880 instead of a body. `Ok(true)` is the
/// engine up, `Ok(false)` the model down and asleep - `is_sleeping`'s value.
///
/// The wait is bounded by `ServerConfig::control_wait`, the bound every other
/// router answer here carries (design.md §3.1): the core has no condition
/// variable to block on, so its status word is polled, and a wait that runs out
/// answers the bounded-wait 503 rather than standing.
async fn wait_for_load(shared: &Shared, alias: &str) -> Result<bool, Response> {
    let deadline = tokio::time::Instant::now() + shared.cfg.control_wait;
    loop {
        let standing = match model_standing(shared, alias).await {
            Ok(standing) => standing,
            Err(answer) => return Err(answer),
        };
        match standing {
            // A load or a wake under way: look again, until the bound.
            Some((ModelValue::Loading, _)) => {}
            // The load failed: the 503 the route owes, with the reason the core
            // kept for it (F3: the error travels with the row while it says
            // `failed`).
            Some((ModelValue::Failed, error)) => {
                return Err(json_response(
                    StatusCode::SERVICE_UNAVAILABLE,
                    &err_body("server_error", &error.unwrap_or_else(|| FAILED_LOAD.to_string())),
                ))
            }
            Some((ModelValue::Loaded, _)) => return Ok(false),
            // Down and asleep, or the config lists no such model at all:
            // nothing stands on it.
            Some((ModelValue::Unloaded | ModelValue::Parked | ModelValue::Asleep, _)) | None => return Ok(true),
        }
        if tokio::time::Instant::now() >= deadline {
            return Err(json_response(
                StatusCode::SERVICE_UNAVAILABLE,
                &err_body("server_error", "the router did not answer within its bound"),
            ));
        }
        tokio::time::sleep(LOAD_POLL).await;
    }
}

/// One model's state word and the reason its last load failed, from the core's
/// status read; `None` where the read holds no row for it.
async fn model_standing(shared: &Shared, alias: &str) -> Result<Option<(ModelValue, Option<String>)>, Response> {
    let statuses = metrics_rows(shared, "props read").await?;
    Ok(statuses
        .iter()
        .find(|status| status.name == alias)
        .map(|status| (status.value, status.error.clone())))
}

/// One read of the core's `Views`: the command and its bounded await, with the
/// answer a command that never reached the core, or an await that ran out,
/// owes. Both row reads of this file are this plus their own short look at the
/// reply, so the command half is one function and not two.
async fn view_reply(shared: &Shared, views: Views) -> Result<Reply, Response> {
    let waiter = match shared.handle.views(views) {
        Ok(waiter) => waiter,
        Err(err) => return Err(router_error_response(err)),
    };
    await_reply(shared, waiter).await
}

/// The rows of the reads that ask for rows, or [`ViewRows::Other`] for a reply
/// no read asked for: the reads match on this instead of each spelling out the
/// core's whole `Reply` variant list (which is [`view_rows`]' job, once).
enum ViewRows {
    /// The status rows `/metrics` answers and `/props`' load wait polls.
    Metrics(Vec<ModelStatus>),
    /// One model's finished requests (F3's `requests` row).
    History(Vec<RequestRecord>),
    /// A reply no row read asked for: the confused answer names it.
    Other,
}

/// The [`ViewRows`] of one reply. The rows come out by copy: the reply owns
/// them, and a read answers a handful of models or requests.
fn view_rows(reply: &Reply) -> ViewRows {
    match reply {
        Reply::Metrics(statuses) => ViewRows::Metrics(statuses.clone()),
        Reply::History(records) => ViewRows::History(records.clone()),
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
        | Reply::Telemetry(_)
        | Reply::Stopped
        | Reply::Error { .. } => ViewRows::Other,
    }
}

/// One read of the core's status rows: [`view_reply`]'s command and await, and
/// the answer a reply no read asked for owes. `/metrics` answers them and
/// `/props`' load wait polls them, so the read is one function and not two.
async fn metrics_rows(shared: &Shared, route: &str) -> Result<Vec<ModelStatus>, Response> {
    let reply = view_reply(shared, Views::Metrics).await?;
    match view_rows(&reply) {
        ViewRows::Metrics(statuses) => Ok(statuses),
        ViewRows::History(_) | ViewRows::Other => Err(confused_reply(route, &reply)),
    }
}

/// One read of the core's per-model request history: as [`metrics_rows`] is
/// for the status rows. The records are the core's own (F3's `requests` row);
/// the engine figures a record's full Python form carries are the adapter's
/// and stay phase 2.
async fn history_rows(shared: &Shared, model: ModelId, route: &str) -> Result<Vec<RequestRecord>, Response> {
    let reply = view_reply(shared, Views::History(model)).await?;
    match view_rows(&reply) {
        ViewRows::History(records) => Ok(records),
        ViewRows::Metrics(_) | ViewRows::Other => Err(confused_reply(route, &reply)),
    }
}

/// One engine's slots read: the bound of a `/slots` read's per-replica engine
/// row read (review M1). Well under llm-stats' poll interval, so one hung
/// engine cannot stall `GET /slots` (nor the tool's poll) for an hour; it
/// replaces `control_wait` for this read.
const SLOTS_READ_WAIT: Duration = Duration::from_secs(2);

/// What one replica's engine slots read answered (review M2).
enum SlotsRead {
    /// The replica has no engine at all - the router holds no engine for it or
    /// its generation was never published - which is Python's not-alive `[]`
    /// (`serve/handler.py` 921-922), out of the answer.
    NoEngine,
    /// The engine answered its rows, with its queue depth when it reports one.
    Rows(SlotTable),
    /// The engine refused the read (`EngineError::Unsupported`): no slot
    /// table - the normal answer of an engine with none, never warned.
    Unsupported,
    /// The engine answered the read with an error.
    Failed,
    /// The read ran out its [`SLOTS_READ_WAIT`] bound.
    TimedOut,
}

/// One replica's engine rows for the `/slots` read (rule R5.4: the engine rows
/// are read per replica, outside the core's `(resident, replica, cards, mode)`
/// snapshot), bounded by [`SLOTS_READ_WAIT`] (review M1: the reads run
/// concurrently, so one hung engine cannot stall the read) and answered as
/// review M2 says:
///
/// - [`SlotsRead::Rows`]: the engine's own table stands ONLY when its length
///   equals `max(1, facts.batch)` - Python's `_engine_slots` (basalt @
///   0db0a4faa `serve/service.py` 1089-1093) - and then its rows stand in
///   their order, renumbered 0..count (row N is the engine's slot N). Any
///   other length - empty, short or long - is `None`, and the read answers
///   [`fallback_rows`]' rows from the router's own live requests (1095-1125),
///   as a failed read does and without the warn: the engine answered
///   (ds-tg1b1-r2 MEDIUM).
/// - [`SlotsRead::Failed`], [`SlotsRead::Unsupported`] or
///   [`SlotsRead::TimedOut`]: the replica is loaded - it is in the core's
///   snapshot - so it answers `max(1, facts.batch)` rows (1 when there are no
///   facts), ids 0..n, and the first `min(in_flight, n)` of them are busy, the
///   rest idle: Python's `slot_table` gives the oldest running requests the
///   first rows when the engine has no slot view (basalt @ 0db0a4faa
///   `serve/service.py` 1078-1087 `slot_stats`, 1095-1125 `slot_table`). A
///   busy row's state is `"prefill"` - an APPROXIMATION until TG1b-2 brings
///   the per-slot live figures (decoding/preempted). A failed or timed-out
///   read is logged (`tracing::warn!`, naming the replica and whether it
///   timed out or failed); Unsupported is not (the normal answer of an engine
///   with no slot table). No JSON key is added: the row stays Python's 23.
/// - [`SlotsRead::NoEngine`]: the replica stands out of the answer, as today.
///
/// Python's `alive()/loaded()` rule (`serve/handler.py` 921-922) maps: loaded =
/// the replica stands Resident in the core's snapshot (only those are targets
/// of the read), alive = the router still holds an engine for it.
async fn engine_slots(shared: &Shared, replica: ReplicaId) -> SlotsRead {
    let Some(engine) = shared.handle.engine(replica) else {
        return SlotsRead::NoEngine;
    };
    match tokio::time::timeout(SLOTS_READ_WAIT, engine.backend.slot_table_op()).await {
        Ok(Ok(table)) => SlotsRead::Rows(table),
        Ok(Err(err)) => match err {
            EngineError::Unsupported(_) => SlotsRead::Unsupported,
            EngineError::Start(_)
            | EngineError::Died { .. }
            | EngineError::Stuck { .. }
            | EngineError::WakeBlocked { .. }
            | EngineError::Busy
            | EngineError::Asleep
            | EngineError::TimedOut { .. }
            | EngineError::Failed { .. } => SlotsRead::Failed,
        },
        Err(_) => SlotsRead::TimedOut,
    }
}

/// The requests that run in the engine's slots: Python's `active =
/// max(0, min(total, running - waiting))` with `waiting` the engine's
/// `queue_depth()` (basalt @ 0db0a4faa `serve/service.py` 1078-1087;
/// ds-tg1b1-r3 MEDIUM). `in_flight` is the router's count of the replica's
/// requests (Python's `running`); a request the engine still queues sits in
/// no slot. An engine that reports no queue depth leaves `in_flight` as it is
/// (a known gap: only Basalt's board reports one). The `total` cap is the
/// row builders'.
fn active(in_flight: u64, queue_depth: Option<u32>) -> u64 {
    in_flight.saturating_sub(queue_depth.map_or(0, u64::from))
}

/// The rows of an engine that answered its slot table: a table of exactly
/// `count` rows stands in its order, renumbered so row N is the engine's slot
/// N; any other length answers [`fallback_rows`] (basalt @ 0db0a4faa
/// `serve/service.py` 1089-1093 `_engine_slots`). Python takes the engine's
/// busy rows only when some row of its view has an owner (`if owners:`,
/// 1108); otherwise the oldest live requests take rows 0..active
/// (`running = live[:active]`, 1115-1116). A busy row stands for an owner
/// here, so an exact table with no busy row gets the fallback's busy pattern:
/// the first `min(active, count)` rows (review MEDIUM, TG1b-1 r3).
fn engine_table(rows: Vec<SlotRow>, count: usize, active: u64) -> Vec<SlotRow> {
    if rows.len() != count {
        return fallback_rows(count, active);
    }
    let mut rows: Vec<SlotRow> = rows
        .into_iter()
        .enumerate()
        .map(|(position, mut row)| {
            row.id = u32::try_from(position).unwrap_or(u32::MAX);
            row
        })
        .collect();
    if !rows.iter().any(|row| row.busy) {
        let busy = usize::try_from(active).unwrap_or(usize::MAX).min(count);
        for row in rows.iter_mut().take(busy) {
            row.busy = true;
        }
    }
    rows
}

/// The rows of a loaded replica whose engine did not answer the read (a
/// failed, refused or timed-out read) - or answered a table of any length but
/// `count` (ds-tg1b1-r2 MEDIUM): `count = max(1, facts.batch)` rows, ids
/// 0..count, and the first `min(in_flight, count)` of them busy, the rest
/// idle - Python's `slot_table` gives the oldest running requests the first
/// rows when the engine has no slot view (basalt @ 0db0a4faa
/// `serve/service.py` 1078-1087 `slot_stats`, 1095-1125 `slot_table`).
///
/// The busy count is capped at `count`: a replica with more requests in
/// flight than its batch answers every row busy, and never more rows - the
/// row count is Python's `total = max(1, engine.batch)`, fixed by the
/// engine's facts and not by the load.
///
/// A busy row's state is `"prefill"`: an APPROXIMATION until TG1b-2 brings the
/// per-slot live figures (decoding/preempted) - the engine's [`SlotRow`]
/// carries no such figure yet.
fn fallback_rows(count: usize, in_flight: u64) -> Vec<SlotRow> {
    let busy = usize::try_from(in_flight).unwrap_or(usize::MAX).min(count);
    (0..count)
        .map(|id| SlotRow {
            id: u32::try_from(id).unwrap_or(u32::MAX),
            busy: id < busy,
            n_ctx: 0,
            n_past: 0,
        })
        .collect()
}

/// One engine slot row as Python's `/slots` answers it: the 23 keys of
/// `serve/service.py` 1148-1155 in their order - then `**cons`, the console's
/// own figures, `serve/console.py` 191-205, which for a slot with no run of its
/// own are the three `null`s `accept_pos`, `accept_hist` and `hit` stand for.
///
/// Every figure is the IDLE one, which is all TG1b-1 closes: `is_processing` is
/// the slot's `busy` and `ctx_used` the context it has already read
/// (`n_past`, Python's `slot_view` `held`, `serve/service.py` 1150, 1157-1158).
/// `state` is `"idle"` for a slot nothing runs in and `"prefill"` for one that
/// does; the Python's `"decoding"` and `"preempted"` split
/// (`serve/service.py` 1164-1177: decoding once the first token is out,
/// `preempted` when the engine lists the slot) is TG1b-2's, which needs the
/// per-slot live figures the engine's [`SlotRow`] does not carry yet.
///
/// `n_ctx` is the caller's - Python's row carries `self.engine.max_context`
/// (`serve/service.py` 1148), not the slot's own context.
///
/// A `card` key is never emitted: `llm-stats` 1543 reads one and Python never
/// sends it (the tool falls back to `/metrics`' `engine.slot_cards`).
fn python_row(row: &SlotRow, n_ctx: u64) -> Map<String, Value> {
    let state = if row.busy { "prefill" } else { "idle" };
    let mut fields = Map::new();
    fields.insert("id".to_string(), Value::from(row.id));
    fields.insert("n_ctx".to_string(), Value::from(n_ctx));
    fields.insert("is_processing".to_string(), Value::from(row.busy));
    fields.insert("state".to_string(), Value::from(state));
    fields.insert("api".to_string(), Value::Null);
    fields.insert("model".to_string(), Value::Null);
    fields.insert("tok_s".to_string(), Value::from(0.0_f64));
    fields.insert("generated".to_string(), Value::from(0));
    fields.insert("max_tokens".to_string(), Value::Null);
    fields.insert("prompt_tokens".to_string(), Value::from(0));
    fields.insert("prefill_done".to_string(), Value::from(0));
    fields.insert("reused".to_string(), Value::Null);
    fields.insert("ttft_s".to_string(), Value::Null);
    fields.insert("draft_len".to_string(), Value::Null);
    fields.insert("ctx_used".to_string(), Value::from(row.n_past));
    fields.insert("drafts_offered".to_string(), Value::Null);
    fields.insert("drafts_accepted".to_string(), Value::Null);
    fields.insert("started".to_string(), Value::Null);
    fields.insert("path".to_string(), Value::Null);
    fields.insert("prompt_ms".to_string(), Value::Null);
    fields.insert("accept_pos".to_string(), Value::Null);
    fields.insert("accept_hist".to_string(), Value::Null);
    fields.insert("hit".to_string(), Value::Null);
    fields
}

/// R5.4: every row gets `resident` (the alias), `cards` (sorted; `null`
/// where unknown) and `gpu_mode` (`"pool"` for a several-replica model - the
/// core marks it - else the replica's gpu-mode, else `"single"`).
fn tag_row(
    fields: &mut Map<String, Value>,
    resident: &str,
    cards: &flowtilla_router::api::Cards,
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

#[cfg(test)]
mod tests {
    use super::python_row;
    use flowtilla_engine::backend::SlotRow;
    use serde_json::Value;

    /// TG1b-1 (a): an idle row is Python's own text - the 23 keys of
    /// `serve/service.py` 1148-1155 in their order, the idle figures of
    /// `serve/console.py` 191-205 for the console ones - and never a `card`
    /// key (`llm-stats` 1543 reads one Python never sends). The `n_ctx` is the
    /// argument's (8192), not the slot's own 4096: Python's row carries
    /// `engine.max_context` (`serve/service.py` 1148).
    #[test]
    fn an_idle_row_is_python_s_own_text() {
        let row = SlotRow {
            id: 2,
            busy: false,
            n_ctx: 4096,
            n_past: 17,
        };
        let answer = match serde_json::to_string(&Value::Object(python_row(&row, 8192))) {
            Ok(answer) => answer,
            Err(err) => panic!("the row serialises: {err}"),
        };
        assert_eq!(
            answer,
            concat!(
                r#"{"id":2,"n_ctx":8192,"is_processing":false,"state":"idle","api":null,"model":null,"#,
                r#""tok_s":0.0,"generated":0,"max_tokens":null,"prompt_tokens":0,"prefill_done":0,"#,
                r#""reused":null,"ttft_s":null,"draft_len":null,"ctx_used":17,"drafts_offered":null,"#,
                r#""drafts_accepted":null,"started":null,"path":null,"prompt_ms":null,"accept_pos":null,"#,
                r#""accept_hist":null,"hit":null}"#
            ),
            "the row's text, key order included"
        );
        let fields = match serde_json::from_str::<Value>(&answer) {
            Ok(fields) => fields,
            Err(err) => panic!("the row's text is JSON: {err}"),
        };
        assert!(
            !fields.as_object().is_some_and(|fields| fields.contains_key("card")),
            "the row carries a `card` key Python never sends: {answer}"
        );
    }
}
