use axum::extract::{Request, State};
use axum::response::Response;
use serde_json::Value;

use super::service::{forward_to_service, resolve_service, service_path, ServiceKind};
use super::turn;
use super::Shared;

/// Answer `POST /v1/embeddings` by forwarding to a booked embeddings service
/// (P6.10 slice 2a, beyond parity). Python answers 501 for this path; without
/// a booked service this server keeps that answer.
pub(crate) async fn embeddings(State(shared): State<Shared>, req: Request) -> Response {
    let fields = match turn::json_chat_body(req, shared.cfg.max_payload).await {
        Ok(fields) => fields,
        Err(answer) => return answer,
    };
    let (model, name) = match resolve_service(
        &shared,
        fields.get("model").cloned().unwrap_or(Value::Null),
        ServiceKind::Embeddings,
    )
    .await
    {
        Ok(resolved) => resolved,
        Err(answer) => return answer,
    };

    forward_to_service(
        &shared,
        model,
        service_path(&shared, &name, ServiceKind::Embeddings),
        "application/json".into(),
        serde_json::to_vec(&Value::Object(fields)).unwrap_or_default(),
        "embeddings",
    )
    .await
}
