//! `POST /v1/cache/clear` empties conversation caches through the running engine or engines.
//!
//! This route follows the own-page entry in `serve/handler.py`,
//! `serve/router.py::Router.clear_cache`, and `serve/service_load.py::ServiceLoad.clear_cache`.

use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::response::Response;
use flowtilla_engine::backend::CacheFigures;
use flowtilla_engine::basalt::wire::CacheValue;
use flowtilla_engine::outcome::EngineError;
use flowtilla_router::api::{ModelView, TelemetryView};
use serde_json::Value;

use super::body::{err_body, json_control_body, json_response};
use super::gates::post_gates;
use super::ops::telemetry_view;
use super::{shown_or_answer, Shared};

/// Permission description for the own-page cache-clear control gate.
const CACHE_WHAT: &str = "the conversation cache can be emptied";
/// Error used when an engine has no conversation cache.
const NO_CACHE: &str = "this engine has no conversation cache";
/// Error used when the requested model is not loaded.
const NOT_LOADED: &str = "the model is not loaded: the cache is emptied in the running engine";
/// Error used when an engine does not answer the cache-clear command in time.
const CACHE_TIMEOUT: &str = "the engine did not answer the CACHE CLEAR command";
/// Error used when no engine is running.
const NOT_RUNNING: &str = "the engine is not running";
/// Cache figure keys included in the aggregate response.
const TOTAL_KEYS: [&str; 4] = ["conversations", "ram_mib", "disk_conversations", "disk_mib"];

enum ClearError {
    Value(String),
    Timeout,
    Died(String),
    Other(String),
}

impl ClearError {
    /// Return the user-facing error text.
    fn text(&self) -> &str {
        match self {
            Self::Value(text) | Self::Died(text) | Self::Other(text) => text,
            Self::Timeout => CACHE_TIMEOUT,
        }
    }
}

struct Selection<'a> {
    models: Vec<&'a ModelView>,
    alone: bool,
}

fn select<'a>(view: &'a TelemetryView, shown: &str) -> Selection<'a> {
    let shown_model = view.models.iter().find(|model| model.model == shown);
    let loaded: Vec<_> = view
        .models
        .iter()
        .filter(|model| model.replicas.iter().any(|replica| replica.generation.is_some()))
        .collect();
    let others: Vec<_> = if loaded.len() > 1 {
        loaded.into_iter().filter(|model| model.model != shown).collect()
    } else {
        Vec::new()
    };
    let alone = others.is_empty();
    let mut models = Vec::new();
    if let Some(model) = shown_model {
        models.push(model);
    }
    models.extend(others);
    Selection { models, alone }
}

/// Handle a cache-clear request and return its JSON response.
pub(crate) async fn cache_clear_route(State(shared): State<Shared>, req: Request) -> Response {
    let (parts, body) = req.into_parts();
    if let Err(deny) = post_gates(&shared, "/v1/cache/clear", CACHE_WHAT, &parts.headers) {
        return deny;
    }
    let req = Request::from_parts(parts, body);
    if let Err(deny) = json_control_body(req).await {
        return deny;
    }
    if let Err(answer) = shown_or_answer(&shared) {
        return answer;
    }
    let view = match telemetry_view(&shared, "/v1/cache/clear").await {
        Ok(view) => view,
        Err(answer) => return answer,
    };
    let Some(shown) = view.shown.as_deref() else {
        return json_response(StatusCode::SERVICE_UNAVAILABLE, &err_body("server_error", NOT_RUNNING));
    };
    let selection = select(&view, shown);
    if selection.models.is_empty() && selection.alone {
        return error_response(&ClearError::Value(NOT_LOADED.to_string()));
    }
    let mut totals = [0_u64; 4];
    let mut rows = Vec::new();
    for model in selection.models.iter().copied() {
        if model.replicas.is_empty() {
            if model.model == shown && selection.alone {
                return error_response(&ClearError::Value(NOT_LOADED.to_string()));
            }
            continue;
        }
        for (index, replica) in model.replicas.iter().enumerate() {
            let answer = if replica.generation.is_none() {
                Err(ClearError::Value(NOT_LOADED.to_string()))
            } else if let Some(backend) = shared.handle.backend(replica.replica) {
                match tokio::time::timeout(shared.cfg.cache_timeout, backend.clear_cache_op()).await {
                    Err(_) => Err(ClearError::Timeout),
                    Ok(Ok(figures)) => Ok(figures),
                    Ok(Err(error)) => Err(map_error(error)),
                }
            } else {
                Err(ClearError::Value(NOT_LOADED.to_string()))
            };
            match answer {
                Ok(figures) => {
                    add_totals(&mut totals, &figures);
                    rows.push(ok_row(&model.model, &figures));
                }
                Err(error) => {
                    if matches!(error, ClearError::Other(_)) {
                        return error_response(&error);
                    }
                    // Python raises only for the shown model's own service (`r is active`), its primary replica
                    if model.model == shown && selection.alone && index == 0 {
                        return error_response(&error);
                    }
                    rows.push(error_row(&model.model, error.text()));
                }
            }
        }
    }
    let body = format!(
        "{{\"status\": \"ok\", \"conversations\": {}, \"ram_mib\": {}, \"disk_conversations\": {}, \"disk_mib\": {}, \"models\": [{}]}}",
        totals[0],
        totals[1],
        totals[2],
        totals[3],
        rows.join(", ")
    );
    json_response(StatusCode::OK, &body)
}

/// Map an engine error to the route's error kind.
fn map_error(error: EngineError) -> ClearError {
    match error {
        EngineError::Unsupported(_) => ClearError::Value(NO_CACHE.to_string()),
        EngineError::Failed { message, .. } => ClearError::Value(message),
        EngineError::TimedOut { .. } => ClearError::Timeout,
        EngineError::Died { note } => ClearError::Died(note),
        other @ (EngineError::Start(_)
        | EngineError::Stuck { .. }
        | EngineError::WakeBlocked { .. }
        | EngineError::Busy
        | EngineError::Asleep
        | EngineError::ContextOverflow { .. }) => ClearError::Other(other.to_string()),
    }
}

/// Convert a clear error to its HTTP response.
fn error_response(error: &ClearError) -> Response {
    let status = match error {
        ClearError::Value(_) => StatusCode::CONFLICT,
        ClearError::Timeout => StatusCode::GATEWAY_TIMEOUT,
        ClearError::Died(_) => StatusCode::SERVICE_UNAVAILABLE,
        ClearError::Other(_) => StatusCode::INTERNAL_SERVER_ERROR,
    };
    json_response(status, &err_body("server_error", error.text()))
}

/// Add cache figures to the aggregate totals.
fn add_totals(totals: &mut [u64; 4], figures: &CacheFigures) {
    for (key, value) in &figures.fields {
        if let Some(index) = TOTAL_KEYS.iter().position(|candidate| candidate == key) {
            if let CacheValue::Int(value) = value {
                totals[index] += *value;
            }
        }
    }
}

/// Format a successful per-model result row.
fn ok_row(model: &str, figures: &CacheFigures) -> String {
    let mut row = format!("{{\"model\": {}, \"status\": \"ok\"", quoted(model));
    for (key, value) in &figures.fields {
        row.push_str(", ");
        row.push_str(&quoted(key));
        row.push_str(": ");
        row.push_str(&cache_value_json(value));
    }
    row.push('}');
    row
}

/// Format a failed per-model result row.
fn error_row(model: &str, error: &str) -> String {
    format!(
        "{{\"model\": {}, \"status\": \"error\", \"error\": {}}}",
        quoted(model),
        quoted(error)
    )
}

/// Encode a cache figure as JSON.
fn cache_value_json(value: &CacheValue) -> String {
    match value {
        CacheValue::Int(value) => Value::from(*value).to_string(),
        CacheValue::Text(text) => quoted(text),
    }
}

/// Quote a string as a JSON string.
fn quoted(text: &str) -> String {
    Value::String(text.to_string()).to_string()
}

#[cfg(test)]
mod tests {
    use flowtilla_router::api::{Generation, ModelView, ReplicaId, ReplicaView, TelemetryView};

    use super::{select, Selection};

    fn model(name: &str, replicas: &[Option<u64>]) -> ModelView {
        ModelView {
            model: name.to_string(),
            pool: false,
            replicas: replicas
                .iter()
                .enumerate()
                .map(|(index, generation)| ReplicaView {
                    replica: ReplicaId(index as u64),
                    generation: generation.map(Generation),
                    cards: None,
                    loading: None,
                })
                .collect(),
        }
    }

    fn view(shown: &str, models: Vec<ModelView>) -> TelemetryView {
        TelemetryView {
            models,
            queue: Vec::new(),
            swap: None,
            shown: Some(shown.to_string()),
            place_errors: Vec::new(),
            places: Vec::new(),
        }
    }

    fn model_names<'a>(selection: &Selection<'a>) -> Vec<&'a str> {
        selection.models.iter().map(|model| model.model.as_str()).collect()
    }

    #[test]
    fn shown_not_loaded_with_one_other_loaded_is_alone() {
        let view = view("shown", vec![model("shown", &[None]), model("other", &[Some(1)])]);
        let selection = select(&view, "shown");

        assert_eq!(model_names(&selection), vec!["shown"]);
        assert!(selection.alone);
    }

    #[test]
    fn shown_loaded_with_one_other_loaded_selects_both() {
        let view = view("shown", vec![model("shown", &[Some(1)]), model("other", &[Some(2)])]);
        let selection = select(&view, "shown");

        assert_eq!(model_names(&selection), vec!["shown", "other"]);
        assert!(!selection.alone);
    }

    #[test]
    fn shown_not_loaded_with_two_other_loaded_selects_view_order() {
        let view = view(
            "shown",
            vec![
                model("shown", &[None]),
                model("o1", &[Some(1)]),
                model("o2", &[Some(2)]),
            ],
        );
        let selection = select(&view, "shown");

        assert_eq!(model_names(&selection), vec!["shown", "o1", "o2"]);
        assert!(!selection.alone);
    }

    #[test]
    fn only_shown_loaded_is_alone() {
        let view = view("shown", vec![model("shown", &[Some(1)]), model("other", &[None])]);
        let selection = select(&view, "shown");

        assert_eq!(model_names(&selection), vec!["shown"]);
        assert!(selection.alone);
    }

    #[test]
    fn one_loaded_replica_makes_model_loaded() {
        let view = view(
            "shown",
            vec![model("shown", &[Some(1), None]), model("other", &[Some(2)])],
        );
        let selection = select(&view, "shown");

        assert_eq!(model_names(&selection), vec!["shown", "other"]);
        assert!(!selection.alone);
    }

    #[test]
    fn absent_shown_with_one_other_loaded_is_empty_and_alone() {
        let view = view("shown", vec![model("other", &[Some(1)])]);
        let selection = select(&view, "shown");

        assert_eq!(model_names(&selection), Vec::<&str>::new());
        assert!(selection.alone);
    }
}
