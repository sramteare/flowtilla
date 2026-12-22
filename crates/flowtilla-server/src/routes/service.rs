use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use flowtilla_engine::generate::Lease;
use flowtilla_router::api::{Generation, ModelId, ReplicaId, RouterHandle, TurnId};
use serde_json::Value;

use super::body::{await_reply, confused_reply, err_body, json_response, outcome_response, router_error_response};
use super::{await_name, ServerConfig, Shared};

/// The turn cleanup owed by one service request (P6.10 slice 2b, beyond
/// parity). Before a grant it leaves the queued turn; afterwards it ends the
/// granted request exactly once.
pub(super) struct ServiceTurnGuard {
    handle: RouterHandle,
    turn: TurnId,
    replica: Option<ReplicaId>,
    generation: Option<Generation>,
    finished: bool,
}

impl ServiceTurnGuard {
    fn new(handle: &RouterHandle, turn: TurnId) -> Self {
        Self {
            handle: handle.clone(),
            turn,
            replica: None,
            generation: None,
            finished: false,
        }
    }

    fn granted(&mut self, replica: ReplicaId, generation: Generation) {
        self.replica = Some(replica);
        self.generation = Some(generation);
    }

    fn finish(&mut self) {
        if self.finished {
            return;
        }
        self.finished = true;
        if let (Some(replica), Some(generation)) = (self.replica, self.generation) {
            let _ = self.handle.request_ended(self.turn, replica, generation, None);
        } else {
            let _ = self.handle.leave(self.turn);
        }
    }

    fn unsubmitted(&mut self) {
        self.finished = true;
    }
}

impl Drop for ServiceTurnGuard {
    fn drop(&mut self) {
        self.finish();
    }
}

pub(super) fn server_error(status: StatusCode, message: &str) -> Response {
    json_response(status, &err_body("server_error", message))
}

pub(super) fn unknown_model(name: Option<&str>) -> Response {
    json_response(
        StatusCode::NOT_FOUND,
        &flowtilla_api::openai::request::unknown_model_body(name),
    )
}

#[derive(Clone, Copy)]
pub(super) enum ServiceKind {
    Embeddings,
    Asr,
}

impl ServiceKind {
    fn names(self, cfg: &ServerConfig) -> &[String] {
        match self {
            Self::Embeddings => &cfg.service_names,
            Self::Asr => &cfg.asr_names,
        }
    }

    fn route(self) -> &'static str {
        match self {
            Self::Embeddings => "/v1/embeddings",
            Self::Asr => "/v1/audio/transcriptions",
        }
    }

    fn serves(self) -> &'static str {
        match self {
            Self::Embeddings => "embeddings",
            Self::Asr => "speech-to-text",
        }
    }

    fn config_word(self) -> &'static str {
        match self {
            Self::Embeddings => "embeddings",
            Self::Asr => "asr",
        }
    }

    fn default_path(self) -> &'static str {
        match self {
            Self::Embeddings => "/v1/embeddings",
            Self::Asr => "/inference",
        }
    }

    fn other(self) -> Self {
        match self {
            Self::Embeddings => Self::Asr,
            Self::Asr => Self::Embeddings,
        }
    }
}

fn chat_model_error(name: &str, kind: ServiceKind) -> Response {
    let route = kind.route();
    let config_word = kind.config_word();
    let body = serde_json::json!({
        "error": {
            "message": format!("{name} is a chat model; POST {route} needs a model with \"kind\": \"{config_word}\""),
            "type": "invalid_request_error",
            "param": "model",
            "code": format!("model_not_{config_word}"),
        }
    })
    .to_string();
    json_response(StatusCode::BAD_REQUEST, &body)
}

pub(super) async fn resolve_service(
    shared: &Shared,
    value: Value,
    kind: ServiceKind,
) -> Result<(ModelId, String), Response> {
    match value {
        Value::String(name) => match await_name(shared, &name).await {
            Ok(model) => {
                let resolved_name = shared
                    .cfg
                    .models
                    .iter()
                    .find(|(id, _)| *id == model)
                    .map_or(&name, |(_, name)| name);
                if kind.names(&shared.cfg).contains(resolved_name) {
                    return Ok((model, resolved_name.clone()));
                }
                let other = kind.other();
                if other.names(&shared.cfg).contains(resolved_name) {
                    let serves = other.serves();
                    let route = other.route();
                    let body = serde_json::json!({
                        "error": {
                            "message": format!("{resolved_name} serves {serves}: POST {route}"),
                            "type": "invalid_request_error",
                            "param": "model",
                            "code": "model_is_a_service",
                        }
                    })
                    .to_string();
                    return Err(json_response(StatusCode::BAD_REQUEST, &body));
                }
                Err(chat_model_error(resolved_name, kind))
            }
            Err(answer) if answer.status() == StatusCode::NOT_FOUND => Err(unknown_model(Some(&name))),
            Err(answer) => Err(answer),
        },
        Value::Null => {
            let names = kind.names(&shared.cfg);
            if names.len() != 1 {
                return Err(unknown_model(None));
            }
            let service = &names[0];
            match shared.cfg.models.iter().find(|(_, name)| name == service) {
                Some((model, _)) => Ok((*model, service.clone())),
                None => Err(unknown_model(None)),
            }
        }
        value @ (Value::Bool(_) | Value::Number(_) | Value::Array(_) | Value::Object(_)) => {
            let rendered = value.to_string();
            Err(unknown_model(Some(&rendered)))
        }
    }
}

pub(super) async fn forward_to_service(
    shared: &Shared,
    model: ModelId,
    path: String,
    content_type: String,
    body: Vec<u8>,
    what: &str,
) -> Response {
    let turn = shared.handle.ids().next_turn();
    let waiter = match shared.handle.join(turn, model, true, true, None, String::new()) {
        Ok(waiter) => waiter,
        Err(err) => return router_error_response(err),
    };
    let mut guard = ServiceTurnGuard::new(&shared.handle, turn);
    let reply = match await_reply(shared, waiter).await {
        Ok(reply) => reply,
        Err(answer) => return answer,
    };

    match &reply {
        flowtilla_router::api::Reply::Granted { turn, replica } => {
            let turn = *turn;
            let replica = *replica;
            let Some(engine) = shared.handle.engine(replica) else {
                let _ = shared.handle.unsubmitted(turn);
                guard.unsubmitted();
                return server_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "the router granted a replica it has no engine for",
                );
            };
            guard.granted(replica, engine.generation);
            let lease = Lease {
                replica: replica.0,
                generation: engine.generation.0,
            };
            let forwarded = engine.backend.forward_op(lease, path, content_type, body).await;
            guard.finish();
            match forwarded {
                Ok(forwarded) => {
                    let status = StatusCode::from_u16(forwarded.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
                    let content_type = forwarded.content_type.unwrap_or_else(|| "application/json".to_string());
                    (status, [(header::CONTENT_TYPE, content_type)], forwarded.body).into_response()
                }
                Err(flowtilla_engine::outcome::EngineError::Died { note }) => {
                    server_error(StatusCode::BAD_GATEWAY, &format!("the {what} engine died: {note}"))
                }
                Err(err) => server_error(StatusCode::BAD_GATEWAY, &err.to_string()),
            }
        }
        flowtilla_router::api::Reply::Failed { error, .. } | flowtilla_router::api::Reply::Error { error } => {
            outcome_response(error)
        }
        flowtilla_router::api::Reply::Turn { .. }
        | flowtilla_router::api::Reply::Preloaded { .. }
        | flowtilla_router::api::Reply::Unloaded { .. }
        | flowtilla_router::api::Reply::Reserved { .. }
        | flowtilla_router::api::Reply::Released { .. }
        | flowtilla_router::api::Reply::Slept { .. }
        | flowtilla_router::api::Reply::Vram { .. }
        | flowtilla_router::api::Reply::Cards(_)
        | flowtilla_router::api::Reply::Slots(_)
        | flowtilla_router::api::Reply::Metrics(_)
        | flowtilla_router::api::Reply::History(_)
        | flowtilla_router::api::Reply::Telemetry(_)
        | flowtilla_router::api::Reply::Stopped => confused_reply(what, &reply),
    }
}

pub(super) fn service_path(shared: &Shared, name: &str, kind: ServiceKind) -> String {
    shared
        .cfg
        .service_paths
        .get(name)
        .cloned()
        .unwrap_or_else(|| kind.default_path().to_string())
}
