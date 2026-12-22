use axum::extract::{Request, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use flowtilla_engine::generate::Lease;
use flowtilla_router::api::{Generation, ModelId, ReplicaId, RouterHandle, TurnId};
use serde_json::Value;

use super::body::{await_reply, confused_reply, err_body, json_response, outcome_response, router_error_response};
use super::turn;
use super::{await_name, Shared};

/// The turn cleanup owed by one embeddings request (P6.10 slice 2a, beyond
/// parity). Before a grant it leaves the queued turn; afterwards it ends the
/// granted request exactly once.
struct EmbeddingTurnGuard {
    handle: RouterHandle,
    turn: TurnId,
    replica: Option<ReplicaId>,
    generation: Option<Generation>,
    finished: bool,
}

impl EmbeddingTurnGuard {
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

impl Drop for EmbeddingTurnGuard {
    fn drop(&mut self) {
        self.finish();
    }
}

fn server_error(status: StatusCode, message: &str) -> Response {
    json_response(status, &err_body("server_error", message))
}

fn unknown_model(name: Option<&str>) -> Response {
    json_response(
        StatusCode::NOT_FOUND,
        &flowtilla_api::openai::request::unknown_model_body(name),
    )
}

fn chat_model_error(name: &str) -> Response {
    let body = serde_json::json!({
        "error": {
            "message": format!("{name} is a chat model; POST /v1/embeddings needs a model with \"kind\": \"embeddings\""),
            "type": "invalid_request_error",
            "param": "model",
            "code": "model_not_embeddings",
        }
    })
    .to_string();
    json_response(StatusCode::BAD_REQUEST, &body)
}

async fn resolve_model(shared: &Shared, value: Value) -> Result<ModelId, Response> {
    match value {
        Value::String(name) => match await_name(shared, &name).await {
            Ok(model) => {
                let resolved_name = shared
                    .cfg
                    .models
                    .iter()
                    .find(|(id, _)| *id == model)
                    .map_or(&name, |(_, name)| name);
                if !shared.cfg.service_names.contains(resolved_name) {
                    return Err(chat_model_error(resolved_name));
                }
                Ok(model)
            }
            Err(answer) if answer.status() == StatusCode::NOT_FOUND => Err(unknown_model(Some(&name))),
            Err(answer) => Err(answer),
        },
        Value::Null => {
            if shared.cfg.service_names.len() != 1 {
                return Err(unknown_model(None));
            }
            let service = &shared.cfg.service_names[0];
            match shared.cfg.models.iter().find(|(_, name)| name == service) {
                Some((model, _)) => Ok(*model),
                None => Err(unknown_model(None)),
            }
        }
        value @ (Value::Bool(_) | Value::Number(_) | Value::Array(_) | Value::Object(_)) => {
            let rendered = value.to_string();
            Err(unknown_model(Some(&rendered)))
        }
    }
}

/// Answer `POST /v1/embeddings` by forwarding to a booked embeddings service
/// (P6.10 slice 2a, beyond parity). Python answers 501 for this path; without
/// a booked service this server keeps that answer.
pub(crate) async fn embeddings(State(shared): State<Shared>, req: Request) -> Response {
    let fields = match turn::json_chat_body(req, shared.cfg.max_payload).await {
        Ok(fields) => fields,
        Err(answer) => return answer,
    };
    let model = match resolve_model(&shared, fields.get("model").cloned().unwrap_or(Value::Null)).await {
        Ok(model) => model,
        Err(answer) => return answer,
    };

    let turn = shared.handle.ids().next_turn();
    let waiter = match shared.handle.join(turn, model, true, true, None, String::new()) {
        Ok(waiter) => waiter,
        Err(err) => return router_error_response(err),
    };
    let mut guard = EmbeddingTurnGuard::new(&shared.handle, turn);
    let reply = match await_reply(&shared, waiter).await {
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
            let forwarded = engine
                .backend
                .forward_op(
                    lease,
                    "/v1/embeddings".to_string(),
                    "application/json".to_string(),
                    serde_json::to_vec(&Value::Object(fields)).unwrap_or_default(),
                )
                .await;
            guard.finish();
            match forwarded {
                Ok(forwarded) => {
                    let status = StatusCode::from_u16(forwarded.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
                    let content_type = forwarded.content_type.unwrap_or_else(|| "application/json".to_string());
                    (status, [(header::CONTENT_TYPE, content_type)], forwarded.body).into_response()
                }
                Err(flowtilla_engine::outcome::EngineError::Died { note }) => {
                    server_error(StatusCode::BAD_GATEWAY, &format!("the embeddings engine died: {note}"))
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
        | flowtilla_router::api::Reply::Stopped => confused_reply("embeddings", &reply),
    }
}
