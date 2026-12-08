//! The unimplemented `OpenAI` families and the fallback answers that hang off
//! them: the 501 a family path gets on a GET or a POST, and the POST tail that
//! runs behind it (the body read, the model resolution, the `unknown_url` 404).
//!
//! Python: `basalt-live-main @ 0db0a4faa, serve/handler.py:58-69` (the family
//! table and `unimplemented_family`), 1082-1087 (`_unsupported`), 605-617 (the
//! `do_GET` tail) and 619-665, 795-812, 843-850 (the `do_POST` tail: body,
//! model, and only then the family / `unknown_url` answers).

use axum::body::to_bytes;
use axum::extract::Request;
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use flowtilla_api::openai::request::unknown_model_body;
use serde_json::{json, Map, Value};

use super::body::{self, err_body, json_response};
use super::{await_generation_name, gates, shown_model, Shared};
use crate::security;

/// Python: `basalt-live-main @ 0db0a4faa, serve/handler.py:58-69`
/// `NOT_IMPLEMENTED_FAMILIES`, same order - the `OpenAI` families this server has
/// no route of at all, so any path in one is refused as not implemented (501)
/// rather than as an unknown URL. A family it partly serves is not here
/// (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`,
/// `/v1/models`); their unserved subpaths stay unknown URLs.
pub(crate) const NOT_IMPLEMENTED_FAMILIES: [&str; 21] = [
    "/v1/assistants",
    "/v1/audio",
    "/v1/batches",
    "/v1/chatkit",
    "/v1/containers",
    "/v1/conversations",
    "/v1/embeddings",
    "/v1/evals",
    "/v1/files",
    "/v1/fine-tunes",
    "/v1/fine_tuning",
    "/v1/images",
    "/v1/moderations",
    "/v1/organization",
    "/v1/realtime",
    "/v1/skills",
    "/v1/threads",
    "/v1/uploads",
    "/v1/vector_stores",
    "/v1/videos",
    "/v1/webhooks",
];

/// Python: `serve/handler.py:66-69` `unimplemented_family` - the family `path`
/// belongs to, or `None`. Segment-wise: `/v1/files` answers for
/// `/v1/files/file-1/content` and not for `/v1/filestore`.
pub(crate) fn unimplemented_family(path: &str) -> Option<&'static str> {
    NOT_IMPLEMENTED_FAMILIES
        .into_iter()
        .find(|family| path == *family || path.starts_with(&format!("{family}/")))
}

/// Python: `serve/handler.py:1082-1087` `_unsupported(family)` - the 501 body,
/// verbatim. `err_body` carries no `param`/`code`, so the body is built here.
fn unsupported_body(family: &str) -> Value {
    json!({
        "error": {
            "type": "unsupported",
            "param": Value::Null,
            "code": "unsupported_endpoint",
            "message": format!(
                "{family} is not implemented: this server serves /v1/chat/completions, /v1/completions, /v1/responses and /v1/messages"
            ),
        }
    })
}

/// The 501 for a family path.
fn unsupported(family: &str) -> Response {
    json_response(StatusCode::NOT_IMPLEMENTED, &unsupported_body(family).to_string())
}

/// Python: `serve/handler.py:605-617` - a GET on a family path asks for the key
/// first (`_authorized`, 613) and is then answered with the 501; every other
/// GET is not the fallback's business. `None` means "not a family path", and
/// the caller carries on.
pub(crate) fn get_family(shared: &Shared, path: &str, headers: &HeaderMap) -> Option<Response> {
    let family = unimplemented_family(path)?;
    match gates::check_auth(shared, headers) {
        Some(deny) => Some(deny),
        None => Some(unsupported(family)),
    }
}

/// Python: `serve/handler.py:279-296` `_body` and 843-850 - the POST body of an
/// unmounted path: at most `cap` bytes (`shared.max_payload`), then `json.loads`,
/// and anything that is not a JSON object - a parse failure included - is the
/// 400 `invalid_request_error` "send a JSON object". An empty body is Python's
/// `b"{}"`: no fields, so the model check decides - the one model on a
/// one-model server (`serve/router.py:737-741`), "model is required" on a
/// multi-model one.
///
/// The read is `axum`'s bounded `to_bytes`, not the chat route's reader: this
/// handler may not reach a handler (`tools/server-layers.toml`). It has no
/// per-chunk idle deadline, so a body that stops arriving is held open until the
/// client gives up - the known gap of this answer, whose own tests never stall.
async fn json_v1_body(req: Request, cap: usize) -> Result<Map<String, Value>, Response> {
    let Ok(bytes) = to_bytes(req.into_body(), cap).await else {
        return Err(json_response(
            StatusCode::PAYLOAD_TOO_LARGE,
            &err_body(
                "invalid_request_error",
                &format!("the request body is larger than {}", security::size_text(cap)),
            ),
        ));
    };
    if bytes.is_empty() {
        return Ok(Map::new());
    }
    match serde_json::from_slice::<Value>(&bytes) {
        Ok(Value::Object(fields)) => Ok(fields),
        _ => Err(json_response(
            StatusCode::BAD_REQUEST,
            &err_body("invalid_request_error", "send a JSON object"),
        )),
    }
}

/// What a name that resolves to nothing answers, as the generation surface
/// words it (`serve/handler.py:1006-1019` `_unknown_model`): the `None`-name
/// body says "model is required" and a named one "The model '<n>' does not
/// exist". An answer that is not the resolution's own 404 - the start-up 503, a
/// refused load's 503 - is not this 404 to reshape and goes out as it is.
fn unknown_model(name: Option<&str>, answer: Response) -> Response {
    if answer.status() != StatusCode::NOT_FOUND {
        return answer;
    }
    json_response(StatusCode::NOT_FOUND, &unknown_model_body(name))
}

/// Python: `serve/handler.py:619-665, 795-812, 843-850` - a POST the mounted
/// routes did not take, already gated by the caller (`api_gates`): the body
/// (400 if it is not a JSON object), then the model resolution - `await_model`
/// and `service_for`, whose `None` name resolves to the one configured model on
/// a server that is not multi-model (`serve/router.py:737-741`:
/// `None if self.multi else self.front`), with the single-model fallback for a
/// non-blank unknown name (`serve/handler.py:806-810`) - and ONLY THEN (843-850)
/// the family 501, the `/v1/` `unknown_url` 404, or the bare "not found".
///
/// The resolution runs before the family answer because Python reads the body
/// and resolves the model (`795-812`) before it reaches the family test: on a
/// two-model server `POST /v1/embeddings {"input": ...}` with no `model` is the
/// model 404, not the 501 - while a one-model server resolves that very request
/// to its one model and answers the 501, because `service_for(None)` is its
/// front (`serve/router.py:737-741`). "model is required" is the multi-model
/// answer alone.
pub(crate) async fn post_unmounted(shared: &Shared, req: Request) -> Response {
    let path = req.uri().path().to_string();
    let fields = match json_v1_body(req, shared.cfg.max_payload).await {
        Ok(fields) => fields,
        Err(answer) => return answer,
    };
    match fields.get("model").and_then(Value::as_str) {
        Some(name) => {
            if let Err(answer) = await_generation_name(shared, name).await {
                return unknown_model(Some(name), answer);
            }
        }
        // `service_for(None)` (`serve/router.py:737-741`): a server with one
        // model has nowhere else to route an unnamed request, so its shown
        // model serves it; only a multi-model server - or a server with nothing
        // shown at all - answers "model is required".
        None if shared.cfg.models.len() <= 1 => {
            if shown_model(shared).is_none() {
                return json_response(StatusCode::NOT_FOUND, &unknown_model_body(None));
            }
        }
        None => return json_response(StatusCode::NOT_FOUND, &unknown_model_body(None)),
    }
    if let Some(family) = unimplemented_family(&path) {
        return unsupported(family);
    }
    if path.starts_with("/v1/") {
        // Python: 843-847 `unknown_url` - the `OpenAI` 404 for an unknown `/v1/`
        // URL, with `param: null` and the `unknown_url` code, which `err_body`
        // does not carry.
        let body = json!({
            "error": {
                "type": "invalid_request_error",
                "param": Value::Null,
                "code": "unknown_url",
                "message": format!("Invalid URL (POST {path})"),
            }
        });
        return json_response(StatusCode::NOT_FOUND, &body.to_string());
    }
    json_response(StatusCode::NOT_FOUND, &body::msg_body("not found"))
}
