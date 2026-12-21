//! The read routes: `/health`, `/v1/models` and `/slots`
//! (`docs/plan.md` §6, task 6b-1).
//!
//! Python: `serve/handler.py` 561-568 (`/health`), 586-590 (`/v1/models`)
//! and 879-928 (`_slots` / `_slot_rows`, rule R5).

use std::sync::atomic::Ordering;
use std::time::{Duration, UNIX_EPOCH};

use axum::extract::{Request, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use flowtilla_config::placements::GpuMode;
use flowtilla_engine::backend::{SlotRow, SlotTable};
use flowtilla_engine::outcome::EngineError;
use flowtilla_router::api::{
    LiveTurn, ModelId, ModelStatus, ModelValue, ReplicaId, Reply, RouterHandle, SlotState, TurnFigures, Views,
    RETRY_AFTER_S,
};
use futures_util::future::join_all;
use serde_json::{json, Map, Value};

use crate::telemetry::assemble::{
    assemble_metrics, render_metrics_prometheus, rollback_signals, MetricsError, MetricsInput, MetricsQuery,
};
use crate::telemetry::live_input::{live_snapshot_with_max_loaded, metrics_input_json, LiveHandles, TotalsRegistry};
use crate::telemetry::prom::{wants_prometheus, CONTENT_TYPE};

use super::body::{
    await_reply, confused_reply, err_body, json_response, msg_body, py_dumps, q, refusal_answer, router_error_response,
};
use super::gates::check_auth;
use super::{alias_of, await_name, query_model, shown_alias, shown_model, shown_or_answer, starting_gate, Shared};

/// GET /health, /api/health. Python: `serve/handler.py` 565-568 - the whole
/// dict it answers, in the Python's key order and types, and unlike the rest
/// of the surface it needs no key. `status` (L565), `max_context` (L565,
/// `shown.engine.max_context`: the wired engine facts' `n_ctx`, the Python's
/// 0 while no engine has answered, `serve/engine/process.py` 317/351),
/// `model` (L565, the shown model's alias `shown.model`), `images` (L566,
/// `shown.vision is not None`: the facts' `vision`, `false` where the facts hold
/// no vision record - a generic model, which Flowtilla wires no vision of its own
/// for, and Python's word is a bool), `api_key` (L566,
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
    let facts = shown_model(&shared).and_then(|model| shared.cfg.engine_facts.of_model(model));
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
    // Drain gate: while draining, append the two keys at the end; absent
    // otherwise so the existing goldens keep passing. Status stays 200.
    let drain_keys = if shared.cfg.drain.is_draining() {
        format!(
            ", \"draining\": true, \"draining_active\": {}",
            shared.cfg.drain.active()
        )
    } else {
        String::new()
    };
    json_response(
        StatusCode::OK,
        &format!(
            "{{\"status\": \"ok\", \"max_context\": {}, \"model\": {model}, \"images\": {}, \"api_key\": {}, \
             \"loaded\": {loaded}, \"loading\": {loading}, \"service\": \"basalt\", \"percent\": {}, \"swap\": \
             null{drain_keys}}}",
            facts.as_ref().map_or(0, |facts| facts.n_ctx),
            facts.as_ref().is_some_and(|facts| facts.vision.unwrap_or(false)),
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
/// the Python's `Service.model_entry()` (`serve/service.py` 114-124) as far as
/// this server knows them: `owned_by` is `"basalt"` (L117), `status` is the
/// `{"value": ...}` word `model_entry` picks from the model's state (L116,
/// L118) - read from the core's books, `unloaded` for every state but
/// `loaded`/`loading` and for a row the core does not hold, as the Python's
/// ternary counts a service that neither loads nor is loaded - `asleep` is
/// `getattr(self.engine, "asleep", False) is True` (L119), the core's state
/// word read the way `/v1/status` reads it (`Asleep`/`Parked` stand asleep,
/// every other state does not) - and `meta.n_ctx` is the engine's context
/// (L120-121): the wired facts' `n_ctx`, the Python chain's fall-through `0`
/// while no engine figure exists (`serve/engine/process.py` 317).
/// `architecture` (L122-124) is the model's input and output modalities:
/// `["text"]` where the facts hold no vision record or the vision is off -
/// Python's `self.vision is None` - and `["text", "image"]` plus `"video"`
/// where the vision is on and [`EngineFacts::video_on`] (the port of Python's
/// `Service.video_on`, `serve/service.py` 1439-1445) says the engine reads
/// video; `output_modalities` is `["text"]` (L124). A core read that does not
/// answer leaves every row `unloaded` - the Python's not-loaded value; the
/// discovery route never fails over it.
///
/// With the start-up registry wired the rows are the registry's slots, in the
/// config's order (`Router.models`, `serve/router.py` 596-602): a `READY` slot
/// takes today's row for its model, keyed by the slot's name - the Service's own
/// once the registration renamed it - and every other slot takes
/// `Registry.placeholder` (`serve/startup.py` 112-117): a `starting` one
/// `{"value": "starting"}`, a refused one `{"value": "failed", "error": <why>}`,
/// so a model the pass refuses is listed as a failed row instead of vanishing,
/// and `meta.n_ctx` is the slot's configured context where the engine's has not
/// answered. The placeholder carries NO `asleep` and NO `architecture` - the
/// Python's `Registry.placeholder` (startup.py 112-117) writes neither for a
/// slot with no Service. Which slot stands where is the slot's OWN state
/// (`SlotState`), as Python's `Router.models` reads it (`serve/router.py`
/// 756-762): two slots may share a name, and a name lookup would answer every
/// row with the first slot answering to it. `_row`'s `parked_mib` (the model
/// cache's figure, `serve/router.py` 775-778) stays out of the row until Flowtilla
/// has a cache to measure.
pub(crate) async fn models(State(shared): State<Shared>, req: Request) -> Response {
    if let Some(deny) = check_auth(&shared, req.headers()) {
        return deny;
    }
    let data = models_data_text(&shared).await;
    json_response(
        StatusCode::OK,
        &format!("{{\"object\": \"list\", \"data\": {data}, \"models\": {data}}}"),
    )
}

/// The `data` array of `GET /v1/models` as the Python's JSON list of rows:
/// the shared read the route and the UI state stream's frame both answer.
pub(crate) async fn models_data_text(shared: &Shared) -> String {
    let statuses = metrics_rows(shared, "models read").await.unwrap_or_default();
    // Python: `serve/service.py` 116 - "loading" if the service loads, "loaded"
    // if it is up, "unloaded" else.
    let value_of = |name: &str| match statuses.iter().find(|status| status.name == name) {
        Some(status) if status.value == ModelValue::Loaded => "loaded",
        Some(status) if status.value == ModelValue::Loading => "loading",
        Some(_) | None => "unloaded",
    };
    // Python: `serve/service.py` 119 - `getattr(self.engine, "asleep", False)
    // is True`: the core's state word, read the way `/v1/status` reads it.
    let asleep_of = |name: &str| {
        matches!(
            statuses.iter().find(|status| status.name == name),
            Some(status) if matches!(status.value, ModelValue::Asleep | ModelValue::Parked)
        )
    };
    // Python: `serve/service.py` 122-123 - the input modalities: `["text"]`
    // where the facts hold no vision record or the vision is off (Python's
    // `self.vision is None`), `["text", "image"]` where the vision is on, and
    // `"video"` on top where `video_on` says the engine reads video.
    let modalities_of = |model: ModelId| -> Vec<String> {
        if shared.cfg.engine_facts.vision(model) == Some(true) {
            let mut words = vec!["text".to_string(), "image".to_string()];
            if shared.cfg.engine_facts.video_on(model) == Some(true) {
                words.push("video".to_string());
            }
            words
        } else {
            vec!["text".to_string()]
        }
    };
    // A model the core holds, as `Service.model_entry()` (`serve/service.py`
    // 114-124) writes it: Python's key order, `meta.n_ctx` the engine's context
    // and the Python chain's fall-through `0` while no engine figure exists.
    let held = |name: &str, model: ModelId| {
        let modalities: Vec<String> = modalities_of(model);
        let modalities = modalities.iter().map(|word| q(word)).collect::<Vec<_>>().join(", ");
        format!(
            "{{\"id\": {}, \"object\": \"model\", \"created\": {}, \"owned_by\": \"basalt\", \"status\": \
             {{\"value\": {}}}, \"asleep\": {}, \"meta\": {{\"n_ctx\": {}}}, \"architecture\": \
             {{\"input_modalities\": [{}], \"output_modalities\": [\"text\"]}}}}",
            q(name),
            shared.cfg.created,
            q(value_of(name)),
            asleep_of(name),
            shared.cfg.engine_facts.of_model(model).map_or(0, |facts| facts.n_ctx),
            modalities,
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
                // Python's own read (`Router.models`, `serve/router.py`
                // 756-762): every row is the slot's OWN state - `slot.state ==
                // READY` takes the held row, the refused slot takes the failed
                // placeholder with its reason, and a slot still `starting` takes
                // the starting placeholder. NOT `outcome_of(&slot.name)`: two
                // slots may share a name (the same model file name in two dirs,
                // no alias), and the name lookup answers every row with the
                // FIRST slot answering to it, listing a refused model as ready -
                // or a ready one as failed.
                match slot.state {
                    SlotState::Ready => rows.push(held(&slot.name, slot.model)),
                    SlotState::Failed => {
                        rows.push(placeholder(&slot.name, "failed", slot.error.as_ref(), slot.max_context));
                    }
                    SlotState::Starting => rows.push(placeholder(&slot.name, "starting", None, slot.max_context)),
                }
            }
            rows
        }
        None => shared.cfg.models.iter().map(|(id, name)| held(name, *id)).collect(),
    };
    format!("[{}]", rows.join(", "))
}

/// GET /slots with the R5 rules: `?model=` narrows to one resident - a name
/// nothing answers to, a `hold:x` included, is the 404 - and without a name
/// the co-resident server lists every loaded resident, the plain one the
/// shown model's rows untagged (R5.1-R5.4). The `(resident, replica, cards,
/// mode, live)` snapshot is the core's (`views::slot_targets`); the per-slot
/// engine rows are read outside it, per replica, from that replica's engine
/// (`RouterHandle::engine` -> `ReplicaBackend::slots_op`, R5.4), the replica's
/// own started requests are placed over them by [`place_live`] (TG1b-2: the
/// engine's owner join where the table names its owners, the router's own
/// placement otherwise) and every row is built by [`python_row`] - Python's 23
/// keys in Python's order (TG1b-1), the figures a running turn carries from
/// the router's live entry and the engine's own slot view (TG1b-2 run (ii-c)).
///
/// Python: `serve/handler.py` 879-928, the rows of `serve/service.py`
/// 1095-1182.
pub(crate) async fn slots(State(shared): State<Shared>, req: Request) -> Response {
    if let Some(deny) = check_auth(&shared, req.headers()) {
        return deny;
    }
    // `parse_qs(...).get("model")`: the first `model=` of the query.
    let name = query_model(&req);
    match slots_value(&shared, name).await {
        Ok(value) => json_response(
            StatusCode::OK,
            &serde_json::to_string(&value).unwrap_or_else(|_| "[]".to_string()),
        ),
        Err(answer) => answer,
    }
}

/// The `/slots` rows both `GET /slots` and the UI state stream's frame answer
/// (Python's `router.metrics(shown, include_slots=True)` puts the same rows in
/// its `slots` field). `name` is the route's `?model=` name; `None` is the
/// shown model's rows, the plain server's untagged form.
pub(crate) async fn slots_value(shared: &Shared, name: Option<String>) -> Result<Value, Response> {
    // Rule R5.1 with the start-up registry: `shown()` runs first - while no
    // model is registered the read is the start-up 503 with `Retry-After`,
    // the page's own waiting frame's sibling. Without the registry the route
    // answers exactly as before the wiring.
    if let Some(answer) = starting_gate(shared) {
        return Err(answer);
    }
    let wanted = match &name {
        None => None,
        Some(given) => match await_name(shared, given).await {
            Ok(id) => Some(id),
            // R5.1: unknown -> 404, a hold name (`hold:x`) unknown too; a
            // refused or still-starting model is its own 503 (rule 12c).
            Err(answer) => return Err(answer),
        },
    };
    let waiter = match shared.handle.views(Views::Slots) {
        Ok(waiter) => waiter,
        Err(err) => return Err(router_error_response(err)),
    };
    let reply = match await_reply(shared, waiter).await {
        Ok(reply) => reply,
        Err(answer) => return Err(answer),
    };
    let Reply::Slots(targets) = reply else {
        return Err(confused_reply("slots read", &reply));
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
        let shared = (*shared).clone();
        let replica = target.replica;
        async move { engine_slots(&shared, replica).await }
    });
    let answers = join_all(reads).await;
    let mut rows: Vec<Value> = Vec::new();
    // TG1b-2: the ONE clock read of the response - `tok_s`'s rate window is
    // taken at one instant for every row of every replica, as the Python's
    // `slot_table` reads `time.time()` once (`basalt @ 0db0a4faa
    // serve/service.py` 1101) and its `_rate_of` is taken against it (1660).
    let now_unix_ns = UNIX_EPOCH
        .elapsed()
        .map_or(0, |since| u64::try_from(since.as_nanos()).unwrap_or(u64::MAX));
    for (target, answer) in wanted_targets.iter().zip(answers) {
        let resident = shared
            .cfg
            .models
            .iter()
            .find(|(id, _)| *id == target.resident)
            .map_or_else(|| format!("model-{}", target.resident.0), |(_, name)| name.clone());
        // Python: `total = int(getattr(self.engine, "batch", 0) or 0)` and
        // `return {"total": max(1, total), ...}` (`basalt @ 0db0a4faa
        // serve/service.py` 1080, 1086), and `slot_table` takes that `total` as
        // its row count (1101): the rows are `max(1, batch)`, off this
        // replica's LIVE engine facts. The read is ONE per replica, before the
        // row loop, so the count and every row's `n_ctx` (1148, below) are the
        // same engine's; 1 for a replica whose backend publishes no facts.
        let facts = shared.cfg.engine_facts.live(target.replica);
        let count = facts.map_or(1, |live| live.batch.max(1)) as usize;
        // R5.4 + TG1b-2: the replica's engine rows, read outside the core's
        // snapshot, with the live turns seated over them ([`placed_slots`]); a
        // replica with no engine at all stands out of the answer.
        let Some(slots) = placed_slots(
            answer,
            target.replica,
            target.in_flight,
            &target.live,
            count,
            &shared.handle,
        ) else {
            continue;
        };
        // TG1b-2: this replica's turn-carrying rows in prefill - Python's
        // `reading` (`basalt @ 0db0a4faa serve/service.py` 1161) - the count
        // the `prefill_done` figure's single-reader rule reads (1163).
        let prefill_readers = slots
            .iter()
            .filter(|(_, live)| live.as_ref().is_some_and(|live| !decoding(live)))
            .count();
        for (row, live) in slots {
            // `serve/service.py` 1148: EVERY row's `n_ctx` is the engine's
            // `max_context` - the same live facts the row count read above
            // (1080, 1086, 1101), which is 0 between a restart's spawn and its
            // READY. Only a replica whose backend publishes no facts at all
            // leaves its rows on the SLOT's own context.
            let n_ctx = facts.map_or(u64::from(row.n_ctx), |live| live.max_context);
            // TG1b-2: `live` is the turn [`place_live`] seated on this row, if
            // any - a row carrying one answers the request's own figures
            // (`serve/service.py` 1158-1175): the state, the counts, the rate,
            // the timings and the draft windows, over the five the engine's
            // [`SlotRow`] cannot carry (`started`, `path`, `max_tokens`, `api`,
            // `model`; 1148-1155).
            let mut row = python_row(&row, n_ctx, live.as_ref(), now_unix_ns, prefill_readers);
            if tagged {
                tag_row(&mut row, &resident, &target.cards, target.gpu_mode);
            }
            rows.push(Value::Object(row));
        }
    }
    Ok(Value::Array(rows))
}

/// One UI state frame as the SSE `data:` line carries it (Python
/// `serve/util/ui_state.py` 29-52): with a shown model, `Router.metrics(shown,
/// include_slots=True)`; before any model is registered, `Router.starting_frame`
/// (`serve/router.py` 779-782). The metrics branch reuses the route's own live
/// snapshot and pure assembly, and replaces the assembly's empty `slots` rows
/// with the same rows `GET /slots` answers; the start-up branch's `models` is
/// the same list `GET /v1/models` answers.
pub(crate) async fn ui_state_frame(shared: &Shared) -> Result<String, String> {
    if let Some(model) = shown_model(shared) {
        let target = alias_of(shared, model);
        let input = live_metrics_input(shared).await?;
        let mut doc = assemble_metrics(
            &input,
            &target,
            MetricsQuery {
                include_slots: true,
                model_queue: false,
                combined: true,
            },
        )
        .map_err(|e| format!("{e:?}"))?;
        let slots = match slots_value(shared, None).await {
            Ok(value) => value,
            Err(_) => Value::Array(Vec::new()),
        };
        if let Value::Object(map) = &mut doc.value {
            map.insert("slots".to_string(), slots);
            let total = crate::telemetry::frame_total::frame_total(map);
            map.insert("total".to_string(), total);
        }
        return Ok(doc.to_text());
    }
    let models: Value =
        serde_json::from_str(&models_data_text(shared).await).unwrap_or_else(|_| Value::Array(Vec::new()));
    let startup = if let Some(startup) = &shared.startup {
        startup_status_json(&startup.borrow())
    } else {
        let total = shared.cfg.models.len();
        let mut row = Map::new();
        row.insert("state".to_string(), Value::String("ready".to_string()));
        row.insert("total".to_string(), Value::from(total));
        row.insert("checked".to_string(), Value::from(total));
        row.insert("failed".to_string(), Value::Array(Vec::new()));
        Value::Object(row)
    };
    let mut live = Map::new();
    live.insert("state".to_string(), Value::String("starting".to_string()));
    let mut root = Map::new();
    root.insert("live".to_string(), Value::Object(live));
    root.insert("engine".to_string(), Value::Object(Map::new()));
    root.insert("history".to_string(), Value::Object(Map::new()));
    root.insert("requests".to_string(), Value::Array(Vec::new()));
    root.insert("slots".to_string(), Value::Array(Vec::new()));
    root.insert("models".to_string(), models);
    root.insert("swap".to_string(), Value::Null);
    root.insert("startup".to_string(), startup);
    let total = crate::telemetry::frame_total::frame_total(&root);
    root.insert("total".to_string(), total);
    Ok(py_dumps(&Value::Object(root)))
}

/// `Registry.status()` (`serve/startup.py` 106-111) as the page's start-up
/// frame and `/metrics` write it: `state`, `total`, `checked`, `failed`.
fn startup_status_json(view: &flowtilla_router::api::StartupView) -> Value {
    let status = view.status();
    let failed = status
        .failed
        .iter()
        .map(|failed| {
            let mut row = Map::new();
            row.insert("model".to_string(), Value::String(failed.model.clone()));
            row.insert(
                "error".to_string(),
                failed
                    .error
                    .as_ref()
                    .map_or(Value::Null, |error| Value::String(error.clone())),
            );
            Value::Object(row)
        })
        .collect();
    let mut row = Map::new();
    row.insert("state".to_string(), Value::String(status.state().to_string()));
    row.insert("total".to_string(), Value::from(status.total));
    row.insert("checked".to_string(), Value::from(status.checked));
    row.insert("failed".to_string(), Value::Array(failed));
    Value::Object(row)
}

/// GET `/v1/rollback_signals`: the global `rollback_signals` list alone,
/// `{"rollback_signals": [...]}` - the same function and the same live
/// input `/metrics` uses, but with no shown-model gate: it answers 200
/// at any time after the listener is up, during start-up registration
/// too, when every model is refused and `/metrics` still answers its
/// start-up 503 (EU5 step A fix, H2).
pub(crate) async fn rollback_signals_route(State(shared): State<Shared>, req: Request) -> Response {
    if let Some(deny) = check_auth(&shared, req.headers()) {
        return deny;
    }
    let input = match live_metrics_input(&shared).await {
        Ok(input) => input,
        Err(e) => {
            return json_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &err_body("server_error", &format!("the live /metrics input does not parse: {e}")),
            );
        }
    };
    let mut doc = Map::new();
    doc.insert("rollback_signals".to_string(), rollback_signals(&input));
    json_response(StatusCode::OK, &py_dumps(&Value::Object(doc)))
}

/// GET /metrics: the Python's `/metrics` in both of its branches
/// (`serve/handler.py` 514-543). The live state is read once per request into
/// the corpus `input` ([`live_snapshot`](crate::telemetry::live_input::live_snapshot)
/// over the [`LiveHandles`](crate::telemetry::live_input::LiveHandles) the
/// shared state carries), and the pure assembly answers it: the JSON branch -
/// `?model=` names the service, else the shown model, as `router.metrics(shown)`
/// does - answers `assemble_metrics`' `to_text()`, Python's `json.dumps(...,
/// ensure_ascii=False)`; the Prometheus branch - when the Accept headers or
/// `?format=` ask for the exposition (`wants_prometheus`, prometheus.py
/// 79-104) - answers `render_metrics_prometheus` over the services the server
/// serves (the named one, or - no `?model=` - the registered ones, Python's
/// `router.services`) at the 0.0.4 content type. `?model=` resolves against
/// the configured models at once - `router.service_for(name)` (handler.py
/// 539-541) - and a name nothing answers to is the caller's 404: the read
/// never waits on the start-up for a name. Only the no-`?model=` form stands
/// on the shown model, and it is the start-up 503 (rule R5.1: `Retry-After`)
/// while the registration runs and nothing is shown yet.
///
/// Python: `serve/handler.py` 514-543 (`/metrics`), `serve/router.py` 793-817
/// (`Router.metrics`), `serve/prometheus.py` 79-104 (`wants_prometheus`).
pub(crate) async fn metrics(State(shared): State<Shared>, req: Request) -> Response {
    if let Some(deny) = check_auth(&shared, req.headers()) {
        return deny;
    }
    // `?model=` names one service, as `router.service_for(name)` resolves it
    // at once (`serve/handler.py` 539-541): the configured models answer by
    // their alias, a name nothing answers to is the caller's 404, and the
    // read never waits on the start-up for a name.
    let named = match query_model(&req) {
        None => None,
        Some(given) => match shared.cfg.models.iter().find(|(_id, name)| name == given.as_str()) {
            Some((id, _)) => Some(*id),
            None => return model_not_found(),
        },
    };
    // Only the no-`?model=` form stands on the shown model: the start-up 503
    // while the registration runs and nothing is registered (rule R5.1,
    // `shown()` first).
    if named.is_none() {
        if let Some(answer) = starting_gate(&shared) {
            return answer;
        }
    }
    let wanted = named.map(|id| alias_of(&shared, id));
    // The live input, built once per request: the router's views, each model's
    // engine, the totals registry and the start-up registry, shaped as the
    // corpus `input` the assembly parses (the module docs list what reads what,
    // and which figures the live state does not have yet). The totals registry
    // is the start-up's when it wired one and the inert registry otherwise -
    // the corpus's "no totals attribute" value.
    let input = match live_metrics_input(&shared).await {
        Ok(input) => input,
        Err(e) => {
            return json_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &err_body("server_error", &format!("the live /metrics input does not parse: {e}")),
            );
        }
    };
    // The Accept matrix: the exposition when the request asks for it, the JSON
    // dict otherwise (`serve/handler.py` 514-543).
    if wants_prometheus(
        req.headers().get(header::ACCEPT).and_then(|v| v.to_str().ok()),
        format_of_query(&req).as_deref(),
    ) {
        // The services the exposition covers: the named one with `?model=`,
        // and - none given - the services the server actually serves,
        // Python's `router.services` (`serve/handler.py` 528-530): the
        // registered models, never a configured model that is not registered
        // yet.
        let served: Vec<String> = match wanted.as_deref() {
            Some(name) => vec![name.to_string()],
            None => served_aliases(&shared),
        };
        let served: Vec<&str> = served.iter().map(String::as_str).collect();
        return match render_metrics_prometheus(&input, Some(&served)) {
            Ok(text) => (StatusCode::OK, [(header::CONTENT_TYPE, CONTENT_TYPE)], text).into_response(),
            Err(MetricsError::UnknownModel(_)) => model_not_found(),
            Err(MetricsError::Prom(e)) => json_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &err_body("server_error", e.message()),
            ),
        };
    }
    // Combined only when no `?model=` was given (basalt v0.10.0
    // `serve/handler.py` /metrics: `combined=name is None`).
    let combined = wanted.is_none();
    let target = match wanted {
        Some(name) => name,
        None => match shown_or_answer(&shared) {
            Ok(id) => alias_of(&shared, id),
            Err(answer) => return answer,
        },
    };
    match assemble_metrics(
        &input,
        &target,
        MetricsQuery {
            include_slots: false,
            model_queue: false,
            combined,
        },
    ) {
        Ok(json) => json_response(StatusCode::OK, &json.to_text()),
        Err(MetricsError::UnknownModel(_)) => model_not_found(),
        Err(MetricsError::Prom(e)) => json_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &err_body("server_error", e.message()),
        ),
    }
}

/// The services the Prometheus all-services read covers: Python's
/// `router.services` (`serve/router.py` 332, grown by `add_service` as the
/// start-up registers each slot; `serve/handler.py` 528-530 reads them for
/// the exposition) - the models the start-up has registered, in the config's
/// order, by their configured alias (the name the input's services carry).
/// With no start-up registry the router was built with every configured
/// model, so every one of them is served.
fn served_aliases(shared: &Shared) -> Vec<String> {
    match &shared.startup {
        Some(startup) => {
            let view = startup.borrow();
            view.slots
                .iter()
                .filter(|slot| slot.state == SlotState::Ready)
                .map(|slot| alias_of(shared, slot.model))
                .collect()
        }
        None => shared.cfg.models.iter().map(|(_id, name)| name.clone()).collect(),
    }
}

/// The live state read once per request into the corpus `input` the metrics
/// assembly parses (`serve/handler.py` 514-543): the totals registry is the
/// start-up's when it wired one and the inert registry otherwise - the corpus's
/// "no totals attribute" value.
async fn live_metrics_input(shared: &Shared) -> Result<MetricsInput, String> {
    let totals = match shared.cfg.live.totals.as_ref() {
        Some(registry) => registry,
        None => inert_totals(),
    };
    let handles = LiveHandles {
        router: &shared.handle,
        models: &shared.cfg.models,
        facts: &shared.cfg.engine_facts,
        created: shared.cfg.created,
        startup: shared.startup.as_ref(),
        totals,
        telemetry: shared.cfg.live.telemetry.as_ref(),
    };
    // Flowtilla has no `--max-loaded-models`; `--co-resident` / `--card-share`
    // are what let two models stay loaded, so either switch on is `max_loaded`
    // 2 and both off is 1.
    let max_loaded = if shared.cfg.co_resident || shared.cfg.card_share {
        2
    } else {
        1
    };
    let (value, floats) = metrics_input_json(&live_snapshot_with_max_loaded(&handles, max_loaded).await);
    let floats: Vec<(&str, f64)> = floats.iter().map(|(pointer, f)| (pointer.as_str(), *f)).collect();
    MetricsInput::from_json(&value, &floats)
}

/// The inert totals registry a `/metrics` read falls back to when the start-up
/// wired none (`cfg.live.totals` is `None` in tests and in a boot that wired no
/// books): an inert registry holds no model, so the read's accounting stands
/// zero and its best answers none - the value the corpus uses for "no totals
/// attribute". Built once, on first use: the registry's default is an inert
/// one (no model, no keeper), the shape the read needs.
fn inert_totals() -> &'static TotalsRegistry {
    static INERT: std::sync::OnceLock<TotalsRegistry> = std::sync::OnceLock::new();
    INERT.get_or_init(TotalsRegistry::default)
}

/// The 404 a `/metrics` name nothing answers to owes: the lookup's own body.
fn model_not_found() -> Response {
    json_response(StatusCode::NOT_FOUND, &msg_body("model not found"))
}

/// `parse_qs(urlsplit(self.path).query).get("format", [None])[0]`: the first
/// `format=` pair of the query, decoded as [`query_model`] reads `model=` - a
/// pair with an empty value is dropped, so `?format=` names no format.
fn format_of_query(req: &Request) -> Option<String> {
    let query = req.uri().query()?;
    for pair in query.split('&') {
        let Some((name, value)) = pair.split_once('=') else {
            continue;
        };
        if value.is_empty() {
            continue;
        }
        if super::unquote_plus(name) == "format" {
            return Some(super::unquote_plus(value));
        }
    }
    None
}

/// GET /v1/status. Python: `serve/handler.py` 601-605 - the shown model's
/// `v1_status()` merged with the model list, the swap and the start-up
/// registry's status, and `{"service": "basalt"}` alone while no service is up.
/// The router half is the two words the Python's dict opens with
/// (`serve/service.py` 1271: `"service"`, `"model"`), and when the shown model
/// has engine facts the engine half joins them in the Python's key order
/// (`serve/service.py` 1297-1330): the core's state words, `auto_load`,
/// `engine`, `cache_max_tokens`, `context`, `concurrency` and the `vision`
/// block (`serve/service.py` 1327: `{"enabled": images, "available": images,
/// "error": None}` with `images = self.vision is not None` - the facts' vision
/// record read the way `/health` reads it, `false` where the facts hold no
/// vision record, a generic model). Without facts the route answers the two
/// words exactly as before the facts.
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
    let Some(facts) = shared.cfg.engine_facts.of_model(model) else {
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
    // Python: `serve/service.py` 1311, 1327 - `images = self.vision is not
    // None`, and the `vision` block answers it twice with `error` null. The
    // facts' vision record read the way `/health` reads it: `false` where the
    // facts hold no vision record (a generic model - Python has no such model,
    // and the block's word is a bool).
    let images = facts.vision.unwrap_or(false);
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
        "vision": {
            "enabled": images,
            "available": images,
            "error": Value::Null,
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
/// [`props_body`]. Their `params` are [`generation_params`] - the Python's
/// mapping (`serve/handler.py` 962-966) - over the per-model sampling defaults
/// the start-up wiring booked (`ServerConfig::sampling_defaults_of`, the merge
/// of `serve/server.py:440`) where the model has them, and over the engine's
/// facts where it does not - a hand-built config, or an engine other than the
/// booked ones - through the same mapping. Without facts the props are what the
/// router already holds: the model's name, whether its engine is up, and - where
/// the production table carries the served render's caps (lane E's hook) - the
/// `chat_template_caps` the dialect answers: the core's books and the render's,
/// not the engine's.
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
    let configured = shared.cfg.sampling_defaults_of(name);
    let alias = alias_of(&shared, name);
    let sleeping = match wait_for_load(&shared, &alias).await {
        Ok(sleeping) => sleeping,
        Err(answer) => return answer,
    };
    let Some(facts) = shared.cfg.engine_facts.of_model(name) else {
        // No static engine facts (ENGINE-FACTS P3): the minimal body, plus the
        // served render's caps where the table carries them - Python answers
        // `chat_template_caps` from the dialect, which exists before any engine
        // fact does (lane E's hook, the review's scoped read).
        let caps = match shared.cfg.engine_facts.chat_template_caps(name) {
            Some(caps) => format!(
                ", \"chat_template_caps\": {}",
                serde_json::to_string(&Value::Object(caps)).unwrap_or_else(|_| "{}".to_string())
            ),
            None => String::new(),
        };
        return json_response(
            StatusCode::OK,
            &format!("{{\"model_alias\": {}, \"is_sleeping\": {sleeping}{caps}}}", q(&alias)),
        );
    };
    // MV1b slice 7: Python's `_props` reads `svc.video_on()` LIVE
    // (`serve/handler.py` 969: `{"vision": svc.vision is not None, "video":
    // svc.video_on()}`), and the model's engine `VIDEO ` line has a watch now
    // (`MV1b` slice 1), so the video word answers the live rule
    // ([`EngineFacts::video_on`]); the static fact's own record stands only
    // where the live rule holds no record - the generic adapter, whose video
    // stays "not wired" (`None`) exactly as before.
    let video = shared.cfg.engine_facts.video_on(name).or(facts.video);
    json_response(StatusCode::OK, &props_body(&facts, &alias, sleeping, configured, video))
}

/// The `/props` body of a model whose engine has answered: the Python's dict
/// in the Python's key order (`serve/handler.py` 945-980), `model_path` and
/// `build_info` appended only where the engine gives them (`build_info`'s
/// version is the BUILD.json start-up seed - Python's INFO `engine=` overwrite
/// at READY has no start-up source here, a filed LOW followup in `build_version`
///'s docs), and - a Flowtilla addition Python has no key for - `engine_bin`,
/// the engine binary the model was launched with, appended only where the
/// facts hold one (a non-Basalt model's body is unchanged). The `modalities`
/// row answers the facts' own records: `vision` stands
/// `null` where the facts hold no vision record (the generic adapter - Flowtilla
/// wires none of its own, and the engine answers on its own), and `video` stands
/// the LIVE [`EngineFacts::video_on`] (Python's `svc.video_on()`,
/// `serve/handler.py` 969) where the facts table holds a vision record for the
/// model - `false` where Python's `video_on` is false by rule (vision none, the
/// model reads no video, the engine's `VIDEO` line not `on...`) and `true` only
/// where the line says `on...` - and `null` where no video record exists (the
/// generic adapter), never an invented figure. The `basalt` block
/// is Basalt's own (engine-agnostic: other engines get none yet - followup).
/// The `params` row is [`generation_params`] over `configured` - the
/// per-model sampling defaults the start-up wiring booked - where the model has
/// them, and over the engine's facts where it does not.
fn props_body(
    facts: &crate::facts::Facts,
    alias: &str,
    sleeping: bool,
    configured: Option<&Map<String, Value>>,
    video: Option<bool>,
) -> String {
    let mut body = Map::from_iter([
        (
            "default_generation_settings".to_string(),
            json!({
                "n_ctx": facts.n_ctx,
                "params": generation_params(configured.unwrap_or(&facts.sampling_defaults))
            }),
        ),
        ("total_slots".to_string(), json!(facts.total_slots)),
        ("model_alias".to_string(), json!(alias)),
        ("chat_template".to_string(), json!(facts.chat_template)),
        (
            "modalities".to_string(),
            json!({"vision": facts.vision, "video": video}),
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
    // Flowtilla's own key (Python has no such key): the engine binary this
    // model was launched with; omitted where the model has none.
    if let Some(engine_bin) = &facts.engine_bin {
        body.insert("engine_bin".to_string(), json!(engine_bin));
    }
    if facts.engine == "basalt" {
        body.insert("basalt".to_string(), basalt_block(facts, video));
    }
    serde_json::to_string(&Value::Object(body)).unwrap_or_else(|_| "{}".to_string())
}

/// Maps a sampling-defaults map - the booked one, or the engine's facts for a
/// model nothing booked - into the `params` of `default_generation_settings`
/// (Python `serve/handler.py` 962-966): the entries in their own order, kept
/// only under the names the Python keeps - renamed the way it renames - and
/// `n_predict` last. [`props_body`] runs the booked map through it where the
/// model has one, and the engine's facts where it does not.
fn generation_params(defaults: &Map<String, Value>) -> Value {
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
    for (name, value) in defaults {
        if let Some(&(_from, into)) = KEPT.iter().find(|(from, _)| *from == name.as_str()) {
            params.insert(into.to_string(), value.clone());
        }
    }
    params.insert("n_predict".to_string(), json!(-1));
    Value::Object(params)
}

/// The `basalt` block: Basalt's version and the Python's fixed capability
/// list (`serve/handler.py` 971-980) with `video` on top when video is on -
/// the LIVE `video` word [`props_body`] answers (Python's
/// `["video"] if svc.video_on() else []`, `serve/handler.py` 978-980).
fn basalt_block(facts: &crate::facts::Facts, video: Option<bool>) -> Value {
    let mut capabilities = vec![json!("answer_now"), json!("logprobs"), json!("documents")];
    if video == Some(true) {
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

/// One read of the core's status rows: [`view_reply`]'s command and await, and
/// the answer a reply no read asked for owes. `/health`, `/models` and
/// `/props`' load wait read them - the `/metrics` input's own read asks the
/// core itself - so the read is one function and not two. The rows come out of
/// the reply by move (a read answers a handful of models), and a reply no row
/// read asked for owes the confused answer, which names it: the read takes its
/// one variant and never spells out the core's whole `Reply` variant list.
async fn metrics_rows(shared: &Shared, route: &str) -> Result<Vec<ModelStatus>, Response> {
    let reply = view_reply(shared, Views::Metrics).await?;
    if let Reply::Metrics(statuses) = reply {
        Ok(statuses)
    } else {
        Err(confused_reply(route, &reply))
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
            | EngineError::ContextOverflow { .. }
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
/// `serve/service.py` 1089-1093 `_engine_slots`).
///
/// TG1b-2: nothing here marks a busy row or seats a turn - [`place_live`] does
/// both. What comes back beside them is the engine's own view of the rows:
/// their owners (1104), their prompt-read progress and draft windows
/// (1162-1167), and their busy claims - which stand nowhere in the answer:
/// Python's `is_processing` is `i in by_slot` (1150), a row is busy exactly
/// when a running request sits in it.
fn engine_table(rows: Vec<SlotRow>, count: usize) -> Vec<SlotRow> {
    if rows.len() != count {
        return fallback_rows(count);
    }
    rows.into_iter()
        .enumerate()
        .map(|(position, mut row)| {
            row.id = u32::try_from(position).unwrap_or(u32::MAX);
            row
        })
        .collect()
}

/// The rows of a loaded replica whose engine did not answer the read (a failed,
/// refused or timed-out read) - or answered a table of any length but `count`
/// (ds-tg1b1-r2 MEDIUM): `count = max(1, facts.batch)` rows, ids 0..count, and
/// every one of them idle.
///
/// TG1b-2: the busy rows are no longer built here. [`place_live`]'s no-owner
/// branch marks them from the replica's live turns (basalt @ 0db0a4faa
/// `serve/service.py` 1114-1123), against the busy count the caller brings -
/// `in_flight` for a read that failed, `active(in_flight, queue_depth)` for an
/// engine table of another length - and caps it at `count`: a replica with more
/// requests in flight than its batch answers every row busy, and never more
/// rows, the row count being Python's `total = max(1, engine.batch)`, fixed by
/// the engine's facts and not by the load.
///
/// Python's `slot_table` builds every row from the router's own live requests
/// when the engine has no slot view (`slot_stats`, 1078-1087).
fn fallback_rows(count: usize) -> Vec<SlotRow> {
    (0..count)
        .map(|id| SlotRow {
            id: u32::try_from(id).unwrap_or(u32::MAX),
            busy: false,
            n_ctx: 0,
            n_past: 0,
            owner: None,
            live: flowtilla_engine::backend::SlotLive::default(),
        })
        .collect()
}

/// The replica's rows with the live turns seated over them, or `None` for a
/// replica with no engine at all - Python's not-alive `[]`
/// (`serve/handler.py` 921-922), which stands out of the answer. `replica`,
/// `in_flight` and `live` are the target's own; `count` the row count the
/// caller built its rows for. The busy count each branch brings is the one
/// TG1b-1 answered with: `active(in_flight, queue_depth)` for an engine table,
/// `in_flight` for a read that failed, timed out or is unsupported.
fn placed_slots(
    answer: SlotsRead,
    replica: ReplicaId,
    in_flight: u64,
    live: &[LiveTurn],
    count: usize,
    handle: &RouterHandle,
) -> Option<Vec<(SlotRow, Option<LiveTurn>)>> {
    match answer {
        SlotsRead::NoEngine => None,
        // Python: `_engine_slots` (basalt @ 0db0a4faa `serve/service.py`
        // 1089-1093) takes the engine's own slot table ONLY when its length
        // equals `total = max(1, engine.batch)`; any other length - empty, short
        // or long - is `None`, and `slot_table` (1095-1180) then builds every row
        // from the router's own live requests (`slot_stats`, 1078-1087): the same
        // fallback a failed read gets, without the warn, the engine having
        // answered (ds-tg1b1-r2 MEDIUM). An exact table stands in its order,
        // renumbered so row N is the engine's slot N ([`engine_table`]); the
        // requests the engine still queues take no row ([`active`]).
        // [`place_live`] seats the replica's live turns over the rows either way
        // - by the engine's own owners where the table names them (1104-1113), by
        // the router's own placement otherwise (1114-1123).
        SlotsRead::Rows(table) => {
            let running = active(in_flight, table.queue_depth);
            let rows = engine_table(table.rows, count);
            Some(place_live(rows, count, running, live, handle))
        }
        SlotsRead::Failed => {
            tracing::warn!(replica = ?replica, "the engine's slots read failed");
            Some(place_live(fallback_rows(count), count, in_flight, live, handle))
        }
        SlotsRead::TimedOut => {
            tracing::warn!(replica = ?replica, "the engine's slots read timed out");
            Some(place_live(fallback_rows(count), count, in_flight, live, handle))
        }
        // Unsupported is the normal answer of an engine with no slot table: no
        // warn, the same fallback.
        SlotsRead::Unsupported => Some(place_live(fallback_rows(count), count, in_flight, live, handle)),
    }
}

/// Where the replica's started requests sit on its rows (TG1b-2): every answer
/// of `GET /slots` goes through it, so every row that carries a turn answers
/// the turn's own figures. The rows come back in their order, each with the
/// turn it carries - the turns cloned, never borrowed out of the snapshot.
///
/// The engine's owner join (Python's `if owners:`, basalt @ 0db0a4faa
/// `serve/service.py` 1104-1113) stands for an exact engine table with at least
/// one row that names its owner: a row whose owner is a live turn's `turn.0`
/// carries THAT turn and is busy; a row whose owner names no live turn is idle;
/// a row with no owner is idle; and a live turn that owns no row takes none -
/// it waits. The engine's own busy claims stand nowhere here: Python's
/// `is_processing` is `i in by_slot` (1150). Every row that carries a turn
/// reports the engine's row to the router with [`RouterHandle::slot_seen`],
/// once per read and one send error ignored: the router writes it to the turn's
/// live entry - Python's `st["slot"] = owners[thread]` (1113) - and so to the
/// record the turn leaves (2326).
///
/// With no owner on any row - every fallback read (a failed, timed-out or
/// unsupported read, an engine table of any length but `count`, and an exact
/// table no row of which names an owner) - it is Python's no-owner branch
/// (1114-1123). `cap = min(active, count)` rows may run: the first
/// `min(cap, live.len())` live turns are RUNNING (they arrive oldest first) and
/// the rest are WAITING, taking no row. Each running turn sits on its OWN slot
/// where it has one below `count` (Python's `st["slot"]`), else on the lowest
/// index below `count` no other running turn sits on, taken in running order;
/// those rows are busy and carry their turn. Then `cap - running.len()` more
/// rows - the granted requests that have not started yet - are busy WITHOUT a
/// turn, the lowest indices still free. Every other row stands as the engine's
/// own table left it and carries none.
///
/// `rust_differs`: Python's no-owner branch (basalt @ 0db0a4faa
/// `serve/service.py` 1118-1123) builds `taken` from the RUNNING requests only,
/// so when every slot is held by live requests and `active` is less than the
/// live count, it can give a running request whose slot is `None` an index a
/// WAITING request holds - and it STORES that (`st["slot"]` is mutated), which
/// later becomes that request's record slot (2326). Rust gives that request the
/// same row for the answer only and does not store it; the record keeps the
/// router's sticky slot. In the owner branch the engine's row IS stored, through
/// `slot_seen` (run (ii-c)).
///
/// A client that disconnects does not free its row: the turn stays live, and
/// the row with it, until the engine releases the request - up to 5 s, the
/// route's `RELEASE_WAIT` - and an engine error ends it at once. The row
/// follows the turn's own end, not the client's.
///
/// `count` is the row count the caller built its rows for; every caller's rows
/// are exactly that many, and the figures below read against the shorter of the
/// two so a shorter table can never be indexed past its end.
fn place_live(
    rows: Vec<SlotRow>,
    count: usize,
    active: u64,
    live: &[LiveTurn],
    handle: &RouterHandle,
) -> Vec<(SlotRow, Option<LiveTurn>)> {
    let mut placed: Vec<Option<LiveTurn>> = vec![None; rows.len()];
    let busy: Vec<bool> = if rows.iter().any(|row| row.owner.is_some()) {
        // The owner join: the engine's table names its owners. Its busy claims
        // stand nowhere - a row is busy exactly when it carries a turn - so the
        // flags start clear and only the carrying rows are raised.
        let mut busy = vec![false; rows.len()];
        for (index, row) in rows.iter().enumerate() {
            let Some(turn) = row
                .owner
                .and_then(|owner| live.iter().find(|turn| turn.turn.0 == owner))
            else {
                continue;
            };
            busy[index] = true;
            placed[index] = Some(turn.clone());
            // The engine's row is the turn's slot from here on: the report
            // rides the router's own channel, and an error is the actor's own
            // end - never a reason to stop the read.
            let _ = handle.slot_seen(turn.turn, row.id);
        }
        busy
    } else {
        // Python's no-owner branch, against the busy count the caller brings.
        let total = count.min(rows.len());
        let mut busy: Vec<bool> = rows.iter().map(|row| row.busy).collect();
        let cap = usize::try_from(active).unwrap_or(usize::MAX).min(total);
        let running = live.len().min(cap);
        // Each running turn's row, in running order: its own slot where it has
        // one below `total` and no older running turn holds it, else the lowest
        // index no running turn holds.
        let mut taken = vec![false; total];
        let mut seated: Vec<Option<usize>> = vec![None; running];
        for (place, turn) in live.iter().take(running).enumerate() {
            if let Some(slot) = turn.live.slot {
                let index = usize::try_from(slot).unwrap_or(usize::MAX);
                if index < total && !taken[index] {
                    taken[index] = true;
                    seated[place] = Some(index);
                }
            }
        }
        for seat in &mut seated {
            if seat.is_some() {
                continue;
            }
            if let Some(index) = (0..total).find(|index| !taken[*index]) {
                taken[index] = true;
                *seat = Some(index);
            }
        }
        for (place, row) in seated.into_iter().enumerate() {
            if let Some(index) = row {
                busy[index] = true;
                placed[index] = Some(live[place].clone());
            }
        }
        // The granted requests that have not started yet: the lowest indices
        // still free, busy and carrying no turn.
        let mut waiting = cap.saturating_sub(running);
        for index in 0..total {
            if waiting == 0 {
                break;
            }
            if placed[index].is_none() {
                busy[index] = true;
                waiting -= 1;
            }
        }
        busy
    };
    rows.into_iter()
        .zip(busy)
        .zip(placed)
        .map(|((mut row, busy), turn)| {
            row.busy = busy;
            (row, turn)
        })
        .collect()
}

/// Whether a turn-carrying row is decoding: Python's
/// `decoding = st.get("first_token") is not None` (`basalt @ 0db0a4faa
/// serve/service.py` 1161) - the first token's stamp is set, and NOTHING else
/// decides it. A request whose stamp is set with `generated` still 0 IS
/// decoding (its rate is then the floored mean of 0 tokens, 1063, and its
/// `prefill_done` the whole prompt, 1162), and one with tokens and no stamp is
/// not: the count never decides the state, only the stamp does.
///
/// The figures' own order: `generated` is loaded with `Acquire` BEFORE
/// `first_token_unix_ns` - the route stores the stamp before the count's
/// `Release`, so a reader that sees a token sees its stamp with it
/// ([`TurnFigures`]'s note) - and every other figure is `Relaxed`.
fn decoding(live: &LiveTurn) -> bool {
    let figures = &live.live.start.figures;
    let _ = figures.generated.load(Ordering::Acquire);
    figures.first_token_unix_ns.load(Ordering::Relaxed) != 0
}

/// Python's `round(x, digits)` for the figures `/slots` rounds: `CPython` rounds
/// the exact decimal value with ties to even, and Rust's `{x:.n$}` formats the
/// same way, so the answer is formatted and parsed back - the double Python's
/// `round` returns (`records_tm8_rows.rs`'s `py_round` states the rule; the
/// records module keeps its own copy for the goldens).
fn py_round(value: f64, digits: usize) -> f64 {
    let text = format!("{value:.digits$}");
    match text.parse::<f64>() {
        Ok(rounded) => rounded,
        // A figure whose text does not parse back answers UNCHANGED: the row
        // owes a number either way, and one figure's text is no reason to take
        // the whole `/slots` read down with a panic.
        Err(_) => value,
    }
}

/// The row's figures in Python's key order, the tuple [`python_row`]
/// destructures: the state, the five the engine's [`SlotRow`] cannot carry, and
/// the request's counts, rate and timings.
type RowFigures = (
    &'static str,
    Value,
    Value,
    Value,
    Value,
    Value,
    Value,
    Value,
    Value,
    Value,
    Value,
    Value,
    Value,
    Value,
    Value,
);

/// The running request's own figures for a turn-carrying row, in [`RowFigures`]
/// order - exactly as Python's `slot_table` answers a slot in `by_slot`
/// (`basalt @ 0db0a4faa serve/service.py` 1158-1175), over the five the
/// engine's [`SlotRow`] cannot carry. `now_unix_ns` is the response's ONE clock
/// read; `prefill_readers` the count of this replica's turn-carrying rows in
/// prefill (Python's `reading`, 1161).
fn live_figures(row: &SlotRow, live: &LiveTurn, now_unix_ns: u64, prefill_readers: usize) -> RowFigures {
    let figures = &live.live.start.figures;
    live_row(row, live, &Loaded::of(figures), now_unix_ns, prefill_readers)
}

/// One read of a running request's figures (integrator review M2): every figure
/// a row shows is loaded ONCE, as Python reads one copy of `st` (`basalt @
/// 0db0a4faa serve/service.py` 1158-1175), so a first token that lands mid-read
/// cannot make a row `decoding` with the stamp it did not read (a `ttft_s` of
/// `round(0 - started, 2)`).
#[derive(Debug, Clone, Copy)]
struct Loaded {
    /// `generated`, loaded with `Acquire` first ([`TurnFigures`]' order).
    generated: u32,
    /// The first token's stamp; 0 before it.
    first_token_ns: u64,
    /// The engine's count of the prompt, or [`TurnFigures::UNKNOWN`].
    prompt: u32,
    /// The settled cap, or [`TurnFigures::UNKNOWN`].
    settled_cap: u32,
    /// The prompt read time in tenths of a ms, or [`TurnFigures::UNKNOWN`].
    tenths: u32,
    /// The reused prompt tokens, or [`TurnFigures::UNKNOWN`].
    reused: u32,
}

impl Loaded {
    /// The figures' one read: `generated` with `Acquire` first, the stamp after
    /// it, the rest `Relaxed`.
    fn of(figures: &TurnFigures) -> Self {
        Self {
            generated: figures.generated.load(Ordering::Acquire),
            first_token_ns: figures.first_token_unix_ns.load(Ordering::Relaxed),
            prompt: figures.prompt_tokens.load(Ordering::Relaxed),
            settled_cap: figures.max_tokens.load(Ordering::Relaxed),
            tenths: figures.prompt_ms_tenths.load(Ordering::Relaxed),
            reused: figures.reused.load(Ordering::Relaxed),
        }
    }
}

/// [`live_figures`] over one [`Loaded`] read: nothing here loads a figure
/// again, so `state`, `prefill_done`, `ttft_s` and `tok_s` come from the same
/// read.
fn live_row(row: &SlotRow, live: &LiveTurn, loaded: &Loaded, now_unix_ns: u64, prefill_readers: usize) -> RowFigures {
    let start = &live.live.start;
    let figures = &start.figures;
    let Loaded {
        generated: generated_figure,
        first_token_ns,
        prompt: prompt_figure,
        settled_cap,
        tenths,
        reused: reused_figure,
    } = *loaded;
    // Python's `decoding` (1161): the first token's stamp alone decides it - the
    // stamp of THIS read, never a second load.
    let is_decoding = first_token_ns != 0;
    let prompt = if prompt_figure == TurnFigures::UNKNOWN {
        0
    } else {
        prompt_figure
    };
    let api = if start.path == "/v1/messages" {
        "anthropic"
    } else {
        "openai"
    };
    (
        if is_decoding { "decoding" } else { "prefill" },
        Value::from(api),
        Value::from(start.model.to_string()),
        Value::from(py_round(
            figures.tok_s_of(generated_figure, first_token_ns, now_unix_ns),
            1,
        )),
        Value::from(generated_figure),
        if settled_cap == TurnFigures::UNKNOWN {
            start.max_tokens.map_or(Value::Null, Value::from)
        } else {
            Value::from(settled_cap)
        },
        Value::from(prompt),
        if is_decoding {
            Value::from(prompt)
        } else if prefill_readers == 1 {
            row.live
                .prefill_done
                .map_or(Value::Null, |done| Value::from(done.min(prompt)))
        } else {
            Value::Null
        },
        if reused_figure == TurnFigures::UNKNOWN {
            Value::Null
        } else {
            Value::from(reused_figure)
        },
        if is_decoding {
            Value::from(py_round(
                Duration::from_nanos(first_token_ns).as_secs_f64() - start.started_unix_s,
                2,
            ))
        } else {
            Value::Null
        },
        if row.live.windows == 0 {
            Value::Null
        } else {
            Value::from(py_round(
                f64::from(row.live.window_tokens) / f64::from(row.live.windows),
                2,
            ))
        },
        Value::from(u64::from(prompt) + u64::from(generated_figure)),
        Value::from(start.started_unix_s),
        Value::from(start.path),
        if tenths == TurnFigures::UNKNOWN {
            Value::Null
        } else {
            Value::from(f64::from(tenths) / 10.0)
        },
    )
}

/// One engine slot row as Python's `/slots` answers it: the 23 keys of
/// `serve/service.py` 1148-1155 in their order - then `**cons`, the console's
/// own figures, `serve/console.py` 191-205, which for a slot with no run of its
/// own are the three `null`s `accept_pos`, `accept_hist` and `hit` stand for.
///
/// `live` is the turn [`place_live`] seated on the row, if any. With one, the
/// row answers the running request's figures exactly as Python's `slot_table`
/// does for a slot in `by_slot` (`basalt @ 0db0a4faa serve/service.py`
/// 1158-1175), over the five the engine's [`SlotRow`] cannot carry
/// (`started` the route's ONE clock read of the start, bit for bit - never
/// rounded, never formatted (`st["started"]`, 1853, 2327); `path` the route the
/// request came in on (2326); `max_tokens` the settled cap, or the start's
/// where the engine never settled one (1855); `api` `"anthropic"` on
/// `/v1/messages` and `"openai"` else (1857); and `model` the served name,
/// never the one the request asked for (1858)):
///
/// - `state`: `"decoding"` once the first token's stamp is set ([`decoding`],
///   `decoding = st.get("first_token") is not None`, 1161 - the count never
///   decides it), else `"prefill"` (1166).
/// - `generated`, `prompt_tokens`: the figures, `prompt_tokens` `0` where the
///   engine never told (`int(st.get("prompt_tokens") or 0)`, 1160).
/// - `ctx_used`: `prompt_tokens + generated` (1171).
/// - `prefill_done`: `prompt_tokens` while decoding; while in prefill,
///   `min(engine row prefill_done, prompt_tokens)` ONLY when this is the one
///   turn-carrying row of the replica in prefill - Python's `reading == [i]`
///   (1130, 1162) - and its engine row reports a progress (`progress`); else
///   `null`. Python's `min(progress[0], prompt)` reads 0 with a prompt of 0.
/// - `reused`: the figure, `null` where the engine never told (1172).
/// - `ttft_s`: `round(first_token - started, 2)` while decoding, else `null`
///   (1173).
/// - `tok_s`: `round(_rate_of(st, rate), 1)` - [`TurnFigures::tok_s`]'s window,
///   taken at the response's ONE clock read `now_unix_ns` (1170).
/// - `draft_len`: `round(window_tokens / windows, 2)` from the ENGINE row's
///   live figures, `null` where the engine ran no window - never a division by
///   zero (1164-1167, 1174).
/// - `max_tokens`: the settled figure where the engine told one, else the
///   start's cap (`null` where it has none).
/// - `prompt_ms`: the engine's prompt read time, tenths over ten (`123` ->
///   `12.3`), `null` where the engine never told (1175).
///
/// Without one - an idle row, or a busy row carrying no turn - every key is
/// exactly the row TG1b-1 answered: `is_processing` the slot's `busy` and
/// `ctx_used` the context it has already read (`n_past`, Python's `slot_view`
/// `held`, `serve/service.py` 1150, 1157-1158), and the figures the five
/// `null` and the counts `0`. `state` is `"idle"` for a slot nothing runs in
/// and `"prefill"` for one that does. `preempted` (1176-1177), the accept_*/hit
/// console figures, the idle rows' last-request figures and the `openai_child`
/// rows stay out, as they stand.
///
/// `n_ctx` is the caller's - Python's row carries `self.engine.max_context`
/// (`serve/service.py` 1148), not the slot's own context. `prefill_readers` is
/// the count of this replica's turn-carrying rows in prefill (Python's
/// `reading`, 1161), counted by the caller.
///
/// A `card` key is never emitted: `llm-stats` 1543 reads one and Python never
/// sends it (the tool falls back to `/metrics`' `engine.slot_cards`).
fn python_row(
    row: &SlotRow,
    n_ctx: u64,
    live: Option<&LiveTurn>,
    now_unix_ns: u64,
    prefill_readers: usize,
) -> Map<String, Value> {
    // The row's figures in Python's key order: the no-turn values for a row
    // that carries no turn, the request's own for one that does.
    let (
        state,
        api,
        model,
        tok_s,
        generated,
        max_tokens,
        prompt_tokens,
        prefill_done,
        reused,
        ttft_s,
        draft_len,
        ctx_used,
        started,
        path,
        prompt_ms,
    ) = match live {
        None => (
            if row.busy { "prefill" } else { "idle" },
            Value::Null,
            Value::Null,
            Value::from(0.0_f64),
            Value::from(0),
            Value::Null,
            Value::from(0),
            Value::from(0),
            Value::Null,
            Value::Null,
            Value::Null,
            Value::from(row.n_past),
            Value::Null,
            Value::Null,
            Value::Null,
        ),
        Some(live) => live_figures(row, live, now_unix_ns, prefill_readers),
    };
    let mut fields = Map::new();
    fields.insert("id".to_string(), Value::from(row.id));
    fields.insert("n_ctx".to_string(), Value::from(n_ctx));
    fields.insert("is_processing".to_string(), Value::from(row.busy));
    fields.insert("state".to_string(), Value::from(state));
    fields.insert("api".to_string(), api);
    fields.insert("model".to_string(), model);
    fields.insert("tok_s".to_string(), tok_s);
    fields.insert("generated".to_string(), generated);
    fields.insert("max_tokens".to_string(), max_tokens);
    fields.insert("prompt_tokens".to_string(), prompt_tokens);
    fields.insert("prefill_done".to_string(), prefill_done);
    fields.insert("reused".to_string(), reused);
    fields.insert("ttft_s".to_string(), ttft_s);
    fields.insert("draft_len".to_string(), draft_len);
    fields.insert("ctx_used".to_string(), ctx_used);
    fields.insert("drafts_offered".to_string(), Value::Null);
    fields.insert("drafts_accepted".to_string(), Value::Null);
    fields.insert("started".to_string(), started);
    fields.insert("path".to_string(), path);
    fields.insert("prompt_ms".to_string(), prompt_ms);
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
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    use flowtilla_engine::backend::{SlotLive, SlotRow};
    use flowtilla_router::api::{
        Config, Hooks, LiveTurn, Reply, ReplyWaiter, RouterHandle, Setup, TurnFigures, TurnId, TurnStart, Views,
    };
    use serde_json::{Map, Value};

    use super::{decoding, fallback_rows, live_row, place_live, python_row, Loaded};

    /// How long a rig's command waits for the actor: the actor is in-process and
    /// answers at once, so this bounds a hang and never a wait.
    const BOUND: Duration = Duration::from_secs(5);

    /// The response's one clock read as the figure tests pass it: 5 s after the
    /// epoch - a `tok_s` window that holds no real sample of its own.
    const NOW: u64 = 5_000_000_000;

    /// A table of `busy` rows, ids 0..n and no context of their own - the figures
    /// [`place_live`] seats turns over, and nothing else.
    fn rows(busy: &[bool]) -> Vec<SlotRow> {
        busy.iter()
            .enumerate()
            .map(|(id, busy)| SlotRow {
                id: u32::try_from(id).unwrap_or(u32::MAX),
                busy: *busy,
                n_ctx: 0,
                n_past: 0,
                owner: None,
                live: flowtilla_engine::backend::SlotLive::default(),
            })
            .collect()
    }

    /// One command's answer, bounded by [`BOUND`].
    async fn answered(what: &str, waiter: ReplyWaiter) -> Reply {
        match tokio::time::timeout(BOUND, waiter).await {
            Ok(Ok(reply)) => reply,
            Ok(Err(err)) => panic!("{what} was answered with an error: {err}"),
            Err(elapsed) => panic!("{what} never answered within {BOUND:?}: {elapsed:?}"),
        }
    }

    /// One replica's started requests, oldest first, as a `/slots` read sees
    /// them, with the handle the reads ride: [`rig`]'s harvest, the handle kept
    /// so [`place_live`]'s owner join has an actor to report to.
    async fn rig(count: u64) -> (Vec<LiveTurn>, RouterHandle) {
        let mut setup = Setup::new(Config::default());
        let (model, _, _) = setup.resident("A", 0, 10_000);
        let handle = setup.spawn(BTreeMap::new(), None, Hooks::logging());
        let total = u32::try_from(count).unwrap_or(u32::MAX);
        for index in 0..total {
            let turn = TurnId(u64::from(index) + 1);
            let waiter = match handle.join(turn, model, true, true, None, String::new()) {
                Ok(waiter) => waiter,
                Err(err) => panic!("the join reaches the actor: {err}"),
            };
            // The grant is awaited before the start is reported: the two ride the
            // actor's two channels, and a start that outran its grant is a start
            // for a turn that is not running yet - one the core ignores.
            let reply = answered("the join", waiter).await;
            assert!(matches!(reply, Reply::Granted { .. }), "the turn is granted: {reply:?}");
            let start = TurnStart {
                started_unix_s: 1_700_000_000.0 + f64::from(index),
                path: "/v1/chat/completions",
                model: Arc::from("A"),
                max_tokens: None,
                total,
                figures: std::sync::Arc::default(),
            };
            if let Err(err) = handle.turn_started(turn, start) {
                panic!("the start reaches the actor: {err}");
            }
        }
        let views = match handle.views(Views::Slots) {
            Ok(waiter) => waiter,
            Err(err) => panic!("the read reaches the actor: {err}"),
        };
        let Reply::Slots(targets) = answered("the read", views).await else {
            panic!("a slots read answers slots");
        };
        let live = targets.first().map_or_else(Vec::new, |target| target.live.clone());
        (live, handle)
    }

    /// [`rig`]'s harvest alone - the turns of a replica with `count` started
    /// requests, oldest first.
    ///
    /// `TurnLive` is not on the router's public surface - `flowtilla_router::api`
    /// carries [`LiveTurn`] and [`TurnStart`] alone, and the cross-crate gate
    /// refuses any other `flowtilla_router::` path in this crate - so a test
    /// cannot build a live turn by hand. It harvests them from a real
    /// [`Reply::Slots`] instead: one resident replica, `count` joined turns, each
    /// reported started, the core giving each the lowest slot of its own. The
    /// test then sets the figures it is about.
    async fn started(count: u64) -> Vec<LiveTurn> {
        rig(count).await.0
    }

    /// One row of the owner join's table: its id, the engine's owner tag (a
    /// live turn's id, an id no live turn names, or none) and the engine's own
    /// busy claim - which the owner join never reads.
    fn owner_row(id: u32, owner: Option<u64>, busy: bool) -> SlotRow {
        SlotRow {
            id,
            owner,
            busy,
            n_ctx: 0,
            n_past: 0,
            live: SlotLive::default(),
        }
    }

    /// A busy row carrying a turn's engine figures: the prompt read so far and
    /// the draft windows ([`SlotLive`]), nothing else.
    fn engine_live(prefill_done: Option<u32>, windows: u32, window_tokens: u32) -> SlotLive {
        SlotLive {
            prefill_done,
            windows,
            window_tokens,
        }
    }

    /// TG1b-2 U7's expected row, built by hand from the code TG1b-1 answered
    /// with - the 23 keys of `serve/service.py` 1148-1155 in their order, the
    /// idle figures, and the five a live turn fills all `null`. It comes back as
    /// both the Map and its text, so a test can compare the figures and the key
    /// order.
    fn tg1b1_row(id: u32, n_ctx: u64, n_past: u32, busy: bool) -> (Map<String, Value>, String) {
        let state = if busy { "prefill" } else { "idle" };
        let processing = if busy { "true" } else { "false" };
        let text = format!(
            r#"{{"id":{id},"n_ctx":{n_ctx},"is_processing":{processing},"state":"{state}","api":null,"model":null,"tok_s":0.0,"generated":0,"max_tokens":null,"prompt_tokens":0,"prefill_done":0,"reused":null,"ttft_s":null,"draft_len":null,"ctx_used":{n_past},"drafts_offered":null,"drafts_accepted":null,"started":null,"path":null,"prompt_ms":null,"accept_pos":null,"accept_hist":null,"hit":null}}"#
        );
        let expected = match serde_json::from_str::<Value>(&text) {
            Ok(expected) => expected,
            Err(err) => panic!("the expected row is JSON: {err}"),
        };
        let Some(fields) = expected.as_object().cloned() else {
            panic!("the expected row is an object: {text}");
        };
        (fields, text)
    }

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
            owner: None,
            live: flowtilla_engine::backend::SlotLive::default(),
        };
        let answer = match serde_json::to_string(&Value::Object(python_row(&row, 8192, None, NOW, 0))) {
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

    /// TG1b-2 U1 (rule b, sticky): a running turn sits on its OWN slot. Batch 2,
    /// one started turn holding slot 1, one request in flight: row 1 is busy and
    /// carries it, row 0 is idle and carries nothing (basalt @ 0db0a4faa
    /// `serve/service.py` 1114-1123, Python's `st["slot"]`).
    #[tokio::test]
    async fn a_running_turn_sits_on_its_own_slot() {
        let (mut live, handle) = rig(1).await;
        live[0].live.slot = Some(1);
        let placed = place_live(rows(&[false, false]), 2, 1, &live, &handle);
        assert_eq!(placed.len(), 2, "one row per slot: {placed:?}");
        assert!(!placed[0].0.busy, "row 0 is idle: {placed:?}");
        assert_eq!(placed[0].1, None, "row 0 carries no turn: {placed:?}");
        assert!(placed[1].0.busy, "row 1 is busy: {placed:?}");
        assert_eq!(placed[1].0.id, 1, "row N is slot N: {placed:?}");
        assert_eq!(placed[1].1, Some(live[0].clone()), "row 1 carries the turn: {placed:?}");
    }

    /// TG1b-2 U2 (rule b): more started requests than the replica may run. Batch
    /// 4, three started turns holding slots 0, 1 and 2, two requests in flight:
    /// only the two OLDEST take a row (`cap = min(active, count)`), the third is
    /// WAITING and takes none, and rows 2 and 3 stay idle.
    #[tokio::test]
    async fn the_oldest_live_turns_take_the_rows_and_the_rest_wait() {
        let (mut live, handle) = rig(3).await;
        for (index, turn) in live.iter_mut().enumerate() {
            turn.live.slot = Some(u32::try_from(index).unwrap_or(u32::MAX));
        }
        let placed = place_live(rows(&[false; 4]), 4, 2, &live, &handle);
        assert!(placed[0].0.busy, "the oldest takes row 0: {placed:?}");
        assert_eq!(
            placed[0].1,
            Some(live[0].clone()),
            "row 0 carries the oldest: {placed:?}"
        );
        assert!(placed[1].0.busy, "the next oldest takes row 1: {placed:?}");
        assert_eq!(placed[1].1, Some(live[1].clone()), "row 1 carries the next: {placed:?}");
        assert!(!placed[2].0.busy, "the third waits: {placed:?}");
        assert_eq!(placed[2].1, None, "a waiting turn takes no row: {placed:?}");
        assert!(!placed[3].0.busy, "row 3 is idle: {placed:?}");
        assert_eq!(placed[3].1, None, "row 3 carries no turn: {placed:?}");
    }

    /// TG1b-2 U3 (rule b): a granted request that has not started yet still takes
    /// a row. Batch 4, one started turn holding slot 2, three requests in flight:
    /// row 2 carries the turn, rows 0 and 1 are busy WITHOUT one (the
    /// `cap - running` granted requests) and row 3 is idle.
    #[tokio::test]
    async fn granted_requests_that_have_not_started_take_rows_without_a_turn() {
        let (mut live, handle) = rig(1).await;
        live[0].live.slot = Some(2);
        let placed = place_live(rows(&[false; 4]), 4, 3, &live, &handle);
        assert!(placed[0].0.busy, "row 0 is busy: {placed:?}");
        assert_eq!(placed[0].1, None, "row 0 carries no turn: {placed:?}");
        assert!(placed[1].0.busy, "row 1 is busy: {placed:?}");
        assert_eq!(placed[1].1, None, "row 1 carries no turn: {placed:?}");
        assert!(placed[2].0.busy, "row 2 is busy: {placed:?}");
        assert_eq!(placed[2].1, Some(live[0].clone()), "row 2 carries the turn: {placed:?}");
        assert!(!placed[3].0.busy, "row 3 is idle: {placed:?}");
        assert_eq!(placed[3].1, None, "row 3 carries no turn: {placed:?}");
    }

    /// TG1b-2 U4 (rule b): a started turn with no slot of its own takes the
    /// lowest index no other running turn sits on, in running order. Batch 3,
    /// three started turns all in flight: the oldest holds slot 1, the other two
    /// hold none - so the second takes 0 and the third takes 2, the free indices
    /// below `count` in running order.
    #[tokio::test]
    async fn a_turn_with_no_slot_takes_the_lowest_free_index() {
        let (mut live, handle) = rig(3).await;
        live[0].live.slot = Some(1);
        live[1].live.slot = None;
        live[2].live.slot = None;
        let placed = place_live(rows(&[false; 3]), 3, 3, &live, &handle);
        assert!(
            placed[0].0.busy && placed[1].0.busy && placed[2].0.busy,
            "all three run: {placed:?}"
        );
        assert_eq!(
            placed[0].1,
            Some(live[1].clone()),
            "the second turn takes the lowest free row: {placed:?}"
        );
        assert_eq!(
            placed[1].1,
            Some(live[0].clone()),
            "the oldest keeps its own slot: {placed:?}"
        );
        assert_eq!(
            placed[2].1,
            Some(live[2].clone()),
            "the third takes what is left: {placed:?}"
        );
    }

    /// TG1b-2 run (ii-c) U-a: the owner join (`basalt @ 0db0a4faa serve/service.py`
    /// 1104-1113). Batch 3, the engine's rows: row 0 owned by
    /// the newer live turn B, row 1 owned by an id no live turn names (and the
    /// engine claiming it busy), row 2 ownerless; two started turns A and B, one
    /// request in flight. Row 0 carries B and is busy; row 1 - an owner that
    /// names no live turn - is idle whatever the engine claims; row 2 - no owner
    /// - is idle; and A, which owns no row, takes none: it waits.
    #[tokio::test]
    async fn the_owner_join_seats_turns_on_their_own_rows() {
        let (live, handle) = rig(2).await;
        let rows = vec![
            owner_row(0, Some(live[1].turn.0), false),
            owner_row(1, Some(999), true),
            owner_row(2, None, false),
        ];
        let placed = place_live(rows, 3, 2, &live, &handle);
        assert!(placed[0].0.busy, "row 0 carries B and is busy: {placed:?}");
        assert_eq!(placed[0].1, Some(live[1].clone()), "row 0 carries B: {placed:?}");
        assert!(
            !placed[1].0.busy,
            "row 1 - an owner no live turn names - is idle: {placed:?}"
        );
        assert_eq!(placed[1].1, None, "row 1 carries no turn: {placed:?}");
        assert!(!placed[2].0.busy, "row 2 - no owner - is idle: {placed:?}");
        assert_eq!(placed[2].1, None, "row 2 carries no turn: {placed:?}");
        let carriers: Vec<u64> = placed
            .iter()
            .filter_map(|(_, turn)| turn.as_ref())
            .map(|turn| turn.turn.0)
            .collect();
        assert_eq!(
            carriers,
            vec![live[1].turn.0],
            "only B carries a row: A owns none and waits"
        );
    }

    /// TG1b-2 run (ii-c) U-b: with no owner on any row the placement is today's
    /// no-owner branch, unchanged: the turn sits on its OWN sticky slot
    /// (`basalt @ 0db0a4faa serve/service.py` 1114-1123, Python's `st["slot"]`),
    /// and the engine's own busy claims no longer draw a turn in order - the old
    /// `engine_busy` branch is gone. Batch 2, one started turn holding slot 1,
    /// one request in flight, both rows idle and ownerless: row 1 carries it.
    #[tokio::test]
    async fn no_owner_anywhere_places_as_before() {
        let (mut live, handle) = rig(1).await;
        live[0].live.slot = Some(1);
        let placed = place_live(rows(&[false, false]), 2, 1, &live, &handle);
        assert!(!placed[0].0.busy, "row 0 is idle: {placed:?}");
        assert_eq!(placed[0].1, None, "row 0 carries no turn: {placed:?}");
        assert!(placed[1].0.busy, "row 1 is busy: {placed:?}");
        assert_eq!(
            placed[1].1,
            Some(live[0].clone()),
            "the turn keeps its own slot: {placed:?}"
        );
    }

    /// TG1b-2 U6: a live turn fills the five figures the engine's [`SlotRow`]
    /// cannot carry; the other 18 keys keep their order and answer the request's
    /// own figures - which the rig left nobody told, so they read as their own
    /// zeros and nulls.
    /// `started` is the route's f64 bit for bit - never rounded, never formatted
    /// (basalt @ 0db0a4faa `serve/service.py` 1148-1155, 1853, 1855, 1857, 1858,
    /// 2326-2327). The figures the rig left nobody told - `generated` 0, the
    /// rest [`TurnFigures::UNKNOWN`] - read as their own zeros and nulls, and
    /// `state` stays `"prefill"`: no token is out, so the row is not decoding.
    #[tokio::test]
    async fn a_live_turn_fills_the_five_figures_the_engine_cannot_carry() {
        let mut live = started(1).await;
        let stamp = 1_765_000_123.456_789_f64;
        live[0].live.start.started_unix_s = stamp;
        live[0].live.start.path = "/v1/chat/completions";
        live[0].live.start.model = Arc::from("A");
        live[0].live.start.max_tokens = Some(512);
        live[0].live.start.total = 2;
        let row = SlotRow {
            id: 1,
            busy: true,
            n_ctx: 4096,
            n_past: 17,
            owner: None,
            live: flowtilla_engine::backend::SlotLive::default(),
        };
        let fields = python_row(&row, 8192, Some(&live[0]), NOW, 1);
        let Some(started) = fields.get("started").and_then(Value::as_f64) else {
            panic!("the row's `started` is a number: {fields:?}");
        };
        assert_eq!(
            started.to_bits(),
            stamp.to_bits(),
            "the stamp is the route's f64, bit for bit"
        );
        assert_eq!(
            fields.get("path"),
            Some(&Value::from("/v1/chat/completions")),
            "{fields:?}"
        );
        assert_eq!(fields.get("max_tokens"), Some(&Value::from(512_u32)), "{fields:?}");
        assert_eq!(fields.get("api"), Some(&Value::from("openai")), "{fields:?}");
        assert_eq!(fields.get("model"), Some(&Value::from("A")), "{fields:?}");
        assert_eq!(fields.get("state"), Some(&Value::from("prefill")), "{fields:?}");
        assert_eq!(
            fields.keys().collect::<Vec<_>>(),
            python_row(&row, 8192, None, NOW, 0).keys().collect::<Vec<_>>(),
            "the live row keeps the 23 keys in their order"
        );
        // The Messages path is the Anthropic api; a turn the route could resolve
        // no cap for - no engine facts, so no context to leave - answers
        // `null`.
        live[0].live.start.path = "/v1/messages";
        live[0].live.start.max_tokens = None;
        let fields = python_row(&row, 8192, Some(&live[0]), NOW, 1);
        assert_eq!(fields.get("api"), Some(&Value::from("anthropic")), "{fields:?}");
        assert_eq!(fields.get("path"), Some(&Value::from("/v1/messages")), "{fields:?}");
        assert_eq!(fields.get("max_tokens"), Some(&Value::Null), "{fields:?}");
    }

    /// TG1b-2 U7: a row with no live turn is the row TG1b-1 answered, byte for
    /// byte - an idle row and a busy one carrying no turn alike. The expected row
    /// is built by hand from the code as it stood before TG1b-2 ([`tg1b1_row`]),
    /// so this test cannot pass on a figure TG1b-2 changed.
    #[test]
    fn a_row_with_no_live_turn_is_the_row_tg1b_1_answered() {
        for busy in [false, true] {
            let row = SlotRow {
                id: 2,
                busy,
                n_ctx: 4096,
                n_past: 17,
                owner: None,
                live: flowtilla_engine::backend::SlotLive::default(),
            };
            let (expected, text) = tg1b1_row(2, 8192, 17, busy);
            let answer = python_row(&row, 8192, None, NOW, 0);
            assert_eq!(
                Value::Object(answer.clone()),
                Value::Object(expected),
                "every key of the {} row",
                if busy { "busy" } else { "idle" }
            );
            let written = match serde_json::to_string(&Value::Object(answer)) {
                Ok(written) => written,
                Err(err) => panic!("the row serialises: {err}"),
            };
            assert_eq!(written, text, "the row's text, key order included");
        }
    }

    /// TG1b-2 run (ii-c) U-c: a decoding row answers the running request's live
    /// figures exactly as Python's `slot_table` does (`basalt @ 0db0a4faa
    /// serve/service.py` 1158-1175). The rig's turn: generated 10, the first
    /// token 1.5 s after the start, prompt 100, reused 40, the cap settled at
    /// 200 (the start said 500), the prompt read at 123 tenths of a ms; the
    /// engine's row: 4 draft windows that delivered 10 tokens. The row answers:
    /// state `decoding`, `ctx_used` 110, `prefill_done` 100 (decoding reads the
    /// prompt), `ttft_s` 1.5, `max_tokens` 200 (the settled figure, over the
    /// start's 500), `prompt_ms` 12.3, reused 40 and `draft_len` 2.5.
    #[tokio::test]
    async fn a_decoding_row_answers_the_live_figures() {
        let mut live = started(1).await;
        let start_s = 1_000.0_f64;
        live[0].live.start.started_unix_s = start_s;
        live[0].live.start.max_tokens = Some(500);
        let figures = Arc::clone(&live[0].live.start.figures);
        figures.generated.store(10, Ordering::Relaxed);
        // The first token 1.5 s after the start, in ns: 1001.5 s exactly.
        let first_ns = u64::try_from(Duration::from_secs_f64(start_s + 1.5).as_nanos()).unwrap_or(u64::MAX);
        figures.first_token_unix_ns.store(first_ns, Ordering::Relaxed);
        figures.prompt_tokens.store(100, Ordering::Relaxed);
        figures.reused.store(40, Ordering::Relaxed);
        figures.max_tokens.store(200, Ordering::Relaxed);
        figures.prompt_ms_tenths.store(123, Ordering::Relaxed);
        let row = SlotRow {
            id: 0,
            busy: true,
            n_ctx: 0,
            n_past: 0,
            owner: None,
            live: engine_live(None, 4, 10),
        };
        let fields = python_row(&row, 8192, Some(&live[0]), NOW, 1);
        assert_eq!(fields.get("state"), Some(&Value::from("decoding")), "{fields:?}");
        assert_eq!(fields.get("ctx_used"), Some(&Value::from(110_u64)), "{fields:?}");
        assert_eq!(fields.get("prefill_done"), Some(&Value::from(100_u32)), "{fields:?}");
        assert_eq!(fields.get("ttft_s"), Some(&Value::from(1.5)), "{fields:?}");
        assert_eq!(fields.get("max_tokens"), Some(&Value::from(200_u32)), "{fields:?}");
        assert_eq!(fields.get("prompt_ms"), Some(&Value::from(12.3)), "{fields:?}");
        assert_eq!(fields.get("reused"), Some(&Value::from(40_u32)), "{fields:?}");
        assert_eq!(fields.get("draft_len"), Some(&Value::from(2.5)), "{fields:?}");
    }

    /// Integrator review M2: the row is the figures of ONE read. A read taken
    /// before the first token's stamp, with the stamp landing right after it,
    /// answers a consistent prefill row - `state` `prefill`, `ttft_s` null -
    /// never `decoding` with a `ttft_s` of `round(0 - started, 2)`.
    #[tokio::test]
    async fn one_read_decides_the_row_when_the_stamp_lands_after_it() {
        let mut live = started(1).await;
        live[0].live.start.started_unix_s = 1_000.0;
        let figures = Arc::clone(&live[0].live.start.figures);
        figures.prompt_tokens.store(100, Ordering::Relaxed);
        let loaded = Loaded::of(&figures);
        // The first token lands after the read: its stamp and its count.
        figures.first_token_unix_ns.store(NOW, Ordering::Relaxed);
        figures.note_token(NOW);
        let row = SlotRow {
            id: 0,
            busy: true,
            n_ctx: 0,
            n_past: 0,
            owner: None,
            live: engine_live(None, 0, 0),
        };
        let answered = live_row(&row, &live[0], &loaded, NOW, 1);
        assert_eq!(answered.0, "prefill", "the read saw no stamp");
        assert_eq!(
            answered.3,
            Value::from(0.0),
            "a prefill row rates from its own read, not from the token that landed after it: {}",
            answered.3
        );
        assert_eq!(
            answered.9,
            Value::Null,
            "no ttft_s without the read's stamp: {}",
            answered.9
        );
    }

    /// TG1b-2 run (ii-c) U-d: a prefill row's `prefill_done` and the figures
    /// nobody told. The only reader - one turn-carrying row of the replica in
    /// prefill, its engine row reading 300 of the prompt's 250 - answers
    /// `min(300, 250)` = 250 (`basalt @ 0db0a4faa serve/service.py`
    /// 1161-1163, Python's `reading == [i]` and `progress`). With two readers
    /// neither answers a progress figure. The figures nobody told read as their
    /// own: an UNKNOWN `prompt_tokens` is 0 and `ctx_used` is the generated
    /// count alone (`int(st.get("prompt_tokens") or 0)`, 1160), an UNKNOWN
    /// `reused` and `prompt_ms` stand `null` (1172, 1175), and an UNKNOWN
    /// settled cap is the start's (1855).
    #[tokio::test]
    async fn a_prefill_row_answers_progress_and_the_unknowns() {
        // The only reader: the engine's 300 over a prompt of 250.
        let live = started(1).await;
        live[0].live.start.figures.prompt_tokens.store(250, Ordering::Relaxed);
        let row = SlotRow {
            id: 0,
            busy: true,
            n_ctx: 0,
            n_past: 0,
            owner: None,
            live: engine_live(Some(300), 0, 0),
        };
        let fields = python_row(&row, 8192, Some(&live[0]), NOW, 1);
        assert_eq!(fields.get("state"), Some(&Value::from("prefill")), "{fields:?}");
        assert_eq!(
            fields.get("prefill_done"),
            Some(&Value::from(250_u32)),
            "min(300, 250): {fields:?}"
        );
        // Two readers: neither row answers a progress figure.
        let (live, _handle) = rig(2).await;
        live[0].live.start.figures.prompt_tokens.store(250, Ordering::Relaxed);
        live[1].live.start.figures.prompt_tokens.store(100, Ordering::Relaxed);
        let first = SlotRow {
            id: 0,
            busy: true,
            n_ctx: 0,
            n_past: 0,
            owner: None,
            live: engine_live(Some(300), 0, 0),
        };
        let second = SlotRow {
            id: 1,
            busy: true,
            n_ctx: 0,
            n_past: 0,
            owner: None,
            live: engine_live(Some(50), 0, 0),
        };
        let first = python_row(&first, 8192, Some(&live[0]), NOW, 2);
        let second = python_row(&second, 8192, Some(&live[1]), NOW, 2);
        assert_eq!(first.get("prefill_done"), Some(&Value::Null), "two readers: {first:?}");
        assert_eq!(
            second.get("prefill_done"),
            Some(&Value::Null),
            "two readers: {second:?}"
        );
        // The figures nobody told: the rig's own defaults.
        let mut live = started(1).await;
        live[0].live.start.max_tokens = Some(500);
        live[0].live.start.figures.generated.store(7, Ordering::Relaxed);
        let row = SlotRow {
            id: 0,
            busy: true,
            n_ctx: 0,
            n_past: 0,
            owner: None,
            live: engine_live(None, 0, 0),
        };
        let fields = python_row(&row, 8192, Some(&live[0]), NOW, 1);
        assert_eq!(fields.get("prompt_tokens"), Some(&Value::from(0_u32)), "{fields:?}");
        assert_eq!(
            fields.get("ctx_used"),
            Some(&Value::from(7_u64)),
            "prompt 0 + generated 7: {fields:?}"
        );
        assert_eq!(fields.get("reused"), Some(&Value::Null), "{fields:?}");
        assert_eq!(fields.get("prompt_ms"), Some(&Value::Null), "{fields:?}");
        assert_eq!(
            fields.get("max_tokens"),
            Some(&Value::from(500_u32)),
            "the start's cap: {fields:?}"
        );
    }

    /// TG1b-2 run (ii-c) U-e: the draft windows' divide guard and the rate's
    /// shape. Windows 0 - the engine ran no window - answers `draft_len`
    /// `null` and never divides (`basalt @ 0db0a4faa serve/service.py`
    /// 1164-1167, 1174). With no token out, `tok_s` is 0.0 (1170,
    /// [`TurnFigures::tok_s`]). And the rounding is Python's: 10 tokens over a
    /// 3 s span reads 3.3 at one digit, not 3.33 at two (`round(..., 1)`,
    /// 1170).
    #[tokio::test]
    async fn windows_zero_nulls_draft_len_and_the_rate_rounds() {
        let live = started(1).await;
        let row = SlotRow {
            id: 0,
            busy: true,
            n_ctx: 0,
            n_past: 0,
            owner: None,
            live: engine_live(None, 0, 0),
        };
        let fields = python_row(&row, 8192, Some(&live[0]), NOW, 1);
        assert_eq!(fields.get("draft_len"), Some(&Value::Null), "windows 0: {fields:?}");
        assert_eq!(fields.get("tok_s"), Some(&Value::from(0.0)), "no token: {fields:?}");
        // The rate's windowed branch needs a sample inside 2 s; the ring holds
        // none (the figures were set by hand), so the rate falls back to
        // `generated / (now - first_token)` = 10 / 3.0.
        let live = started(1).await;
        let figures = Arc::clone(&live[0].live.start.figures);
        figures.generated.store(10, Ordering::Relaxed);
        figures.first_token_unix_ns.store(2_000_000_000, Ordering::Relaxed);
        let fields = python_row(&row, 8192, Some(&live[0]), NOW, 1);
        assert_eq!(
            fields.get("tok_s"),
            Some(&Value::from(3.3)),
            "round(10 / 3, 1): {fields:?}"
        );
    }

    /// The golden corpus's folder: `tests/data/slots_tg1b2`, made ONLY by
    /// `tools/slots_fixtures.py` running basalt @ 0db0a4faa's own
    /// `Service.slot_table` on a stub built from each case's `input` (its
    /// README). Every `expected` in it is Python's answer re-derived by nothing,
    /// so a row this module answers differently is a bug here and never a
    /// reason to touch a golden.
    fn golden_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/slots_tg1b2")
    }

    /// The corpus's case files by name - `NN-<name>.json`, the order the
    /// generator numbers them in - or a panic naming the folder.
    fn golden_files() -> Vec<PathBuf> {
        let dir = golden_dir();
        let entries = match std::fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(err) => panic!("the golden corpus reads at {}: {err}", dir.display()),
        };
        let mut files: Vec<PathBuf> = entries
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "json"))
            .collect();
        files.sort();
        assert!(
            !files.is_empty(),
            "the golden corpus holds case files at {}",
            dir.display()
        );
        files
    }

    /// A wall-clock second as the figures carry it: nanoseconds, rounded to the
    /// nearest one. Python's stamps are seconds (`time.time()`), the ring and
    /// the first token's stamp are ns.
    fn nanos(seconds: f64) -> u64 {
        u64::try_from(Duration::from_secs_f64(seconds).as_nanos()).unwrap_or(u64::MAX)
    }

    /// A figure every case writes: `started`, `thread`, `now`, `batch`,
    /// `max_context`.
    fn given(case: &Value, key: &str) -> f64 {
        match case.get(key).and_then(Value::as_f64) {
            Some(number) => number,
            None => panic!("the case's `{key}` is a number: {case}"),
        }
    }

    /// A count every case writes.
    fn counted(case: &Value, key: &str) -> u64 {
        match case.get(key).and_then(Value::as_u64) {
            Some(count) => count,
            None => panic!("the case's `{key}` is a count: {case}"),
        }
    }

    /// A text every case writes: `api`, `model`, `path`, `name`.
    fn word<'a>(case: &'a Value, key: &str) -> &'a str {
        match case.get(key).and_then(Value::as_str) {
            Some(word) => word,
            None => panic!("the case's `{key}` is a text: {case}"),
        }
    }

    /// A figure a case may leave `null` - a figure nobody told, which the row
    /// answers as its own zero or `null` (`serve/service.py` 1160, 1172, 1175).
    fn told(case: &Value, key: &str) -> Option<f64> {
        case.get(key).and_then(Value::as_f64)
    }

    /// A count a case may leave `null` - a figure nobody told, which the row
    /// answers as its own zero (`serve/service.py` 1160).
    fn told_count(case: &Value, key: &str) -> Option<u64> {
        case.get(key).and_then(Value::as_u64)
    }

    /// A window count a case may leave out.
    fn optional_count(case: &Value, key: &str) -> u32 {
        told_count(case, key)
            .and_then(|count| u32::try_from(count).ok())
            .unwrap_or(0)
    }

    /// Store a figure the case may leave `null`: `None` is
    /// [`TurnFigures::UNKNOWN`], the value of a figure nobody told.
    fn store_told(slot: &AtomicU32, given: Option<u64>) {
        let value = given.map_or(TurnFigures::UNKNOWN, |value| u32::try_from(value).unwrap_or(u32::MAX));
        slot.store(value, Ordering::Relaxed);
    }

    /// The case's `path` as the start carries it: a `&'static str`, and every
    /// case's request came in on a route of this server's own.
    fn start_path(given: &str) -> &'static str {
        match given {
            "/v1/chat/completions" => "/v1/chat/completions",
            "/v1/completions" => "/v1/completions",
            "/v1/messages" => "/v1/messages",
            other => panic!("the case's path {other} is not a route the start can carry"),
        }
    }

    /// One case request's rate ring: its samples, `[time, n]`, oldest first -
    /// one sample per token, the way the service feeds it
    /// (`basalt @ 0db0a4faa serve/service.py` 1647).
    fn rate_samples(entry: &Value) -> Vec<(f64, u64)> {
        let mut samples = Vec::new();
        let Some(list) = entry.get("rate").and_then(Value::as_array) else {
            return samples;
        };
        for sample in list {
            let Some(pair) = sample.as_array() else {
                panic!("a rate sample is a [time, n] pair: {sample}");
            };
            let Some(stamp) = pair.first().and_then(Value::as_f64) else {
                panic!("a rate sample's time is a number: {sample}");
            };
            let Some(count) = pair.get(1).and_then(Value::as_u64) else {
                panic!("a rate sample's count is a number: {sample}");
            };
            samples.push((stamp, count));
        }
        samples
    }

    /// One case's live requests as `SlotTarget.live`: [`rig`]'s turns with each
    /// case's own figures on them, oldest first - Python's
    /// `live.sort(key=lambda st: st.get("started") or 0)`
    /// (`basalt @ 0db0a4faa serve/service.py` 1112).
    ///
    /// [`TurnLive`] is not on the router's public surface, so a live turn cannot
    /// be built by hand and [`rig`] harvests them from a real `Reply::Slots`;
    /// every figure the case carries is then set on the turn it stands for. The
    /// turn id becomes the case's `thread`, the tag the engine's `slot_view`
    /// names its owners with (`serve/engine/process.py` 2003), and the start's
    /// cap stays `None`: the settled `max_tokens` FIGURE is what the row answers
    /// (`serve/service.py` 1855), and the case's `max_tokens` is that figure.
    async fn case_live(engine: &Value, entries: &[Value]) -> (Vec<LiveTurn>, RouterHandle) {
        let total = u64::try_from(entries.len()).unwrap_or(u64::MAX);
        let (mut live, handle) = rig(total).await;
        assert!(
            live.len() == entries.len(),
            "the rig answers one turn per live request: {} against {}",
            live.len(),
            entries.len()
        );
        let batch = counted(engine, "batch");
        for (turn, entry) in live.iter_mut().zip(entries) {
            turn.turn = TurnId(counted(entry, "thread"));
            let start = &mut turn.live.start;
            start.started_unix_s = given(entry, "started");
            start.path = start_path(word(entry, "path"));
            start.model = Arc::from(word(entry, "model"));
            start.max_tokens = None;
            start.total = u32::try_from(batch).unwrap_or(u32::MAX);
            let figures = Arc::clone(&start.figures);
            store_told(&figures.prompt_tokens, told_count(entry, "prompt_tokens"));
            store_told(&figures.max_tokens, told_count(entry, "max_tokens"));
            store_told(&figures.reused, told_count(entry, "reused"));
            match told(entry, "prompt_ms") {
                // The figure carries tenths of a ms (12.3 -> 123), and the
                // multiply is ROUNDED: `12.3 * 10` is 122.99999999999999. The
                // rounded figure is read back as its own text, so no float is
                // cast to a count on the way.
                Some(ms) => {
                    let tenths = format!("{:.0}", ms * 10.0);
                    let value: u32 = tenths.parse().unwrap_or(u32::MAX);
                    figures.prompt_ms_tenths.store(value, Ordering::Relaxed);
                }
                None => figures.prompt_ms_tenths.store(TurnFigures::UNKNOWN, Ordering::Relaxed),
            }
            // The first token's stamp is stored before the counts it stamps
            // ([`TurnFigures::note_token`]'s order, and [`decoding`]'s note):
            // one sample per token, so `generated` ends at the sample count and
            // the ring holds the newest [`TurnFigures::RATE_SAMPLES`] of them.
            figures
                .first_token_unix_ns
                .store(told(entry, "first_token").map_or(0, nanos), Ordering::Relaxed);
            turn.live.slot = told_count(entry, "slot").and_then(|slot| u32::try_from(slot).ok());
            for (stamp, _count) in rate_samples(entry) {
                figures.note_token(nanos(stamp));
            }
        }
        live.sort_by(|left, right| {
            left.live
                .start
                .started_unix_s
                .total_cmp(&right.live.start.started_unix_s)
        });
        (live, handle)
    }

    /// One case's rows before the live turns are seated on them: the engine's
    /// own table when its `slot_view` answers one row per slot - Python's
    /// `_engine_slots` takes it ONLY then (`basalt @ 0db0a4faa
    /// serve/service.py` 1089-1093), an exact table standing in its order,
    /// renumbered so row N is the engine's slot N - and [`fallback_rows`]
    /// otherwise, the rows the no-owner branch seats the live turns over
    /// (1114-1123).
    ///
    /// A row's `n_past` is the view's `held`: an idle row's `ctx_used` is it
    /// (1157-1158). The engine's own busy claim stands nowhere - Python's
    /// `is_processing` is `i in by_slot` (1150) - so `busy` is the owner's
    /// presence alone and [`place_live`] raises it for the rows that carry a
    /// turn. An owner row's engine figures are the request the engine names in
    /// it: the prompt read so far (`progress`, 1162) and the draft windows, the
    /// finished passes' and the run in progress as one figure (1164-1165).
    fn case_rows(engine: &Value, progress: Option<u32>, live_entries: &[Value]) -> Vec<SlotRow> {
        let count = usize::try_from(counted(engine, "batch")).unwrap_or(usize::MAX).max(1);
        let Some(view) = engine.get("slot_view").and_then(Value::as_array) else {
            return fallback_rows(count);
        };
        if view.len() != count {
            return fallback_rows(count);
        }
        view.iter()
            .enumerate()
            .map(|(id, entry)| {
                let owner = entry.get("owner").and_then(Value::as_u64);
                let held = entry.get("held").and_then(Value::as_u64).unwrap_or(0);
                let named = owner.and_then(|owner| live_entries.iter().find(|entry| counted(entry, "thread") == owner));
                SlotRow {
                    id: u32::try_from(id).unwrap_or(u32::MAX),
                    owner,
                    busy: owner.is_some(),
                    n_ctx: 0,
                    n_past: u32::try_from(held).unwrap_or(u32::MAX),
                    live: named.map_or_else(SlotLive::default, |entry| SlotLive {
                        prefill_done: progress,
                        windows: optional_count(entry, "windows") + optional_count(entry, "run_windows"),
                        window_tokens: optional_count(entry, "window_tokens") + optional_count(entry, "run_tokens"),
                    }),
                }
            })
            .collect()
    }

    /// Python's `slot_stats` (`basalt @ 0db0a4faa serve/service.py`
    /// 1078-1087): `active = max(0, min(max(1, total), running - waiting))`,
    /// `running` the live request count and `waiting` the engine's queue depth.
    /// The corpus's `status` is never busy, so `queued` is 0 (1109-1111) and the
    /// single-request fallback never runs.
    fn py_active(engine: &Value, running: u64) -> u64 {
        let total = counted(engine, "batch").max(1);
        let depth = engine.get("queue_depth").and_then(Value::as_u64).unwrap_or(0);
        running.saturating_sub(depth).min(total)
    }

    /// The engine's prompt read for the case, `progress[0]`, or `None` where the
    /// engine reports no progress (1133, 1162).
    fn case_progress(engine: &Value) -> Option<u32> {
        engine
            .get("progress")
            .and_then(Value::as_array)
            .and_then(|pair| pair.first())
            .and_then(Value::as_u64)
            .and_then(|read| u32::try_from(read).ok())
    }

    /// The first key of `want` the `got` row does not answer the same, naming
    /// both; `None` when every key of `want` agrees and `got` carries no key
    /// Python never writes. Mappings are walked in `want`'s own key order, so
    /// the first key named is the first the corpus writes that differs.
    fn first_diff(want: &Value, got: &Value) -> Option<String> {
        let Some(want) = want.as_object() else {
            return Some(format!("the expected row is an object, not {want}"));
        };
        let Some(got) = got.as_object() else {
            return Some(format!("the row answered is not an object: {got}"));
        };
        for (key, want) in want {
            match got.get(key) {
                None => return Some(format!("`{key}`: the row answers no such key")),
                Some(got) => {
                    if want != got {
                        return Some(format!("`{key}`: Python wrote {want}, the row answers {got}"));
                    }
                }
            }
        }
        for key in got.keys() {
            if !want.contains_key(key) {
                return Some(format!("`{key}`: the row carries a key Python never writes"));
            }
        }
        None
    }

    /// One case file: its `input` rebuilt as Flowtilla's, [`place_live`] and
    /// [`python_row`] over it, and the rows compared with the corpus's
    /// `expected.rows` key by key in Python's order. `PASS`, or `FAIL` naming
    /// the first key of the first differing row.
    async fn golden_case(path: &Path) -> String {
        let text = match std::fs::read_to_string(path) {
            Ok(text) => text,
            Err(err) => return format!("FAIL reading {}: {err}", path.display()),
        };
        let case: Value = match serde_json::from_str(&text) {
            Ok(case) => case,
            Err(err) => return format!("FAIL {}: the file is not JSON: {err}", path.display()),
        };
        let name = word(&case, "name").to_string();
        let Some(input) = case.get("input") else {
            return format!("FAIL {name}: the case carries an input");
        };
        let Some(engine) = input.get("engine") else {
            return format!("FAIL {name}: the input carries the engine");
        };
        let Some(entries) = input.get("live").and_then(Value::as_array) else {
            return format!("FAIL {name}: the input carries the live requests");
        };
        let Some(expected) = case
            .get("expected")
            .and_then(|expected| expected.get("rows"))
            .and_then(Value::as_array)
        else {
            return format!("FAIL {name}: the case carries the expected rows");
        };
        let (live, handle) = case_live(engine, entries).await;
        let count = usize::try_from(counted(engine, "batch")).unwrap_or(usize::MAX).max(1);
        let rows = case_rows(engine, case_progress(engine), entries);
        let running = u64::try_from(live.len()).unwrap_or(u64::MAX);
        let placed = place_live(rows, count, py_active(engine, running), &live, &handle);
        // Python's `reading` (1161): this replica's turn-carrying rows in
        // prefill, counted as the route counts them.
        let prefill_readers = placed
            .iter()
            .filter(|(_, turn)| turn.as_ref().is_some_and(|turn| !decoding(turn)))
            .count();
        let now_unix_ns = nanos(given(input, "now"));
        let n_ctx = counted(engine, "max_context");
        let mut failures = Vec::new();
        if placed.len() != expected.len() {
            failures.push(format!(
                "the answer holds {} rows, Python wrote {}",
                placed.len(),
                expected.len()
            ));
        }
        for (index, (row, turn)) in placed.iter().enumerate() {
            let Some(want) = expected.get(index) else { break };
            let got = Value::Object(python_row(row, n_ctx, turn.as_ref(), now_unix_ns, prefill_readers));
            if let Some(diff) = first_diff(want, &got) {
                failures.push(format!("row {index}: {diff}"));
            }
            let want_keys: Vec<&String> = want.as_object().map_or_else(Vec::new, |want| want.keys().collect());
            let got_keys: Vec<&String> = got.as_object().map_or_else(Vec::new, |got| got.keys().collect());
            if want_keys != got_keys {
                failures.push(format!("row {index}: the keys are not in Python's order: {got_keys:?}"));
            }
        }
        if failures.is_empty() {
            format!("{name}: PASS")
        } else {
            format!("{name}: FAIL {}", failures.join("; "))
        }
    }

    /// TG1b-2 goldens: the running rows `GET /slots` answers are Python's own
    /// for every case of the corpus. Each case's `input` is rebuilt as
    /// Flowtilla's - the live turns and their figures, the engine's rows, the
    /// active cut, the one clock read - and [`place_live`] + [`python_row`]
    /// answer the rows, compared with `expected.rows` key by key in Python's
    /// order (`basalt @ 0db0a4faa serve/service.py` 1095-1180).
    #[tokio::test]
    async fn the_running_rows_are_python_s_own_for_every_golden_case() {
        let mut report = Vec::new();
        for path in golden_files() {
            report.push(golden_case(&path).await);
        }
        let failed = report.iter().filter(|line| line.contains("FAIL")).count();
        println!("{}", report.join("\n"));
        assert_eq!(
            failed,
            0,
            "the golden corpus answers differently:\n{}",
            report.join("\n")
        );
    }
}
