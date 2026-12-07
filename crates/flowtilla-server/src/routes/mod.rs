//! The HTTP routes: mounting the API onto the router's outcomes with axum
//! (`docs/plan.md` §6, task 6b).
//!
//! Every route answers through one of two doors, never a third:
//!
//! * what the router's `Core` decides is mapped by
//!   [`flowtilla_api::errors::status_and_body`] (every `Outcome`) or
//!   [`flowtilla_api::errors::engine_status_and_body`] (every `EngineError`);
//! * what the `Core` deferred to HTTP (rule R2.2 steps 1-4, the request body
//!   checks) is checked here with the Python's own messages.
//!
//! The gates are the Python's `_authorized`, `_foreign_page`, `_own_page` and
//! `_control_body` (`serve/handler.py` 453-462, 301-320, 996-1015, 963-991) in
//! the Python's order: key, then the `/v1/` page check, then the same-origin
//! JSON check, then the body. Every await of a router answer is bounded
//! (`docs/design.md` §3.1): the wait is `ServerConfig::control_wait` and an
//! answer that never comes, a full work channel or a gone actor is a 503.

use std::sync::Arc;
use std::time::Duration;

use axum::extract::Request;
use axum::http::StatusCode;
use axum::response::Response;
use axum::routing::{get, post};
use axum::Router;
use flowtilla_router::actor::RouterHandle;
use flowtilla_router::core::types::ModelId;

mod body;
mod cards;
mod control;
mod gates;
mod status;

/// How the `/slots` read gets one replica's per-slot engine rows (rule R5.4:
/// the (resident, replica, cards, mode) snapshot comes from the owner, the
/// engine rows from each replica outside it). `crates/flowtilla-engine`'s
/// `Backend` trait has no row query yet (task 12d's engine HTTP session), so
/// the seam is this closure: production answers empty rows until it lands, a
/// test hands a fixed fake row.
pub type SlotRows = Arc<dyn Fn(flowtilla_router::core::types::ReplicaId) -> Vec<serde_json::Value> + Send + Sync>;

/// What the routes need beyond the router handle: the configured models and
/// their never-reused ids (assigned with the `Core` by the start-up wiring),
/// the key, the origin policy and the body bound of every router answer.
#[derive(Clone)]
pub struct ServerConfig {
    /// The configured models: each alias with the `ModelId` the `Core` gave it.
    /// `GET /v1/models` lists these, and `/v1/load`, `/v1/unload` and
    /// `GET /slots?model=` resolve names through them.
    pub models: Vec<(ModelId, String)>,
    /// The API key; empty means no auth (Python `shared.api_key`).
    pub api_key: String,
    /// The `--co-resident` option (rule R5.2, R2.2 step 5).
    pub co_resident: bool,
    /// How many cards the server has, as nvidia-smi numbers them (rule R2.2
    /// step 4: `card_numbers` refuses a card this server has not).
    pub card_count: u32,
    /// Origins a page of may control the server from (Python
    /// `shared.trusted_origins`).
    pub trusted_origins: Vec<String>,
    /// The bound of every await of a router answer. The start-up wiring arms a
    /// wait long enough for an engine start (task 12b tunes it against the
    /// op deadlines); a test arms a short one so an unanswered command on a
    /// not-yet-landed core fails fast instead of hanging.
    pub control_wait: Duration,
    /// The `/v1/models` row's `created`: the server's start, in unix seconds
    /// (Python `int(svc.started_at)`).
    pub created: u64,
    /// The per-replica engine rows of `/slots` (see [`SlotRows`]).
    pub slot_rows: SlotRows,
}

impl Default for ServerConfig {
    fn default() -> Self {
        let empty_rows: SlotRows = Arc::new(|_replica| Vec::new());
        Self {
            models: Vec::new(),
            api_key: String::new(),
            co_resident: false,
            card_count: 1,
            trusted_origins: Vec::new(),
            control_wait: Duration::from_secs(3600),
            created: 0,
            slot_rows: empty_rows,
        }
    }
}

#[derive(Clone)]
pub(crate) struct Shared {
    handle: RouterHandle,
    cfg: Arc<ServerConfig>,
}

/// The app: every route task 6b-1 owns (`docs/plan.md` §6). A GET on a POST
/// route answers axum's 405 until task 6b-2's chat routes add the Python's
/// `POST_ONLY_PATHS` body; unknown paths answer 404 `{"error": {"message":
/// "not found"}}` like the Python's default.
pub fn app(handle: RouterHandle, cfg: ServerConfig) -> Router {
    let shared = Shared {
        handle,
        cfg: Arc::new(cfg),
    };
    Router::new()
        .route("/health", get(status::health))
        .route("/api/health", get(status::health))
        .route("/v1/models", get(status::models))
        .route("/models", get(status::models))
        .route("/slots", get(status::slots))
        .route("/v1/cards", get(cards::cards_get).post(cards::cards_post))
        .route("/sleep", post(control::sleep_route))
        .route("/wake", post(control::wake_route))
        .route("/load", post(control::load_route))
        .route("/unload", post(control::unload_route))
        .route("/v1/load", post(control::v1_load))
        .route("/v1/unload", post(control::v1_unload))
        .route("/models/load", post(control::v1_load))
        .route("/models/unload", post(control::v1_unload))
        .fallback(fallback)
        .with_state(shared)
}

/// Python: `serve/handler.py` 610-612 (`else` of `do_GET`) and 838-843 (the
/// 404s of `do_POST`): an unknown URL is `{"error": {"message": "not found"}}`
/// (the OpenAI-family 501s and unknown-url shapes land with the chat routes,
/// task 6b-2).
async fn fallback(req: Request) -> Response {
    if req.method() == axum::http::Method::POST && req.uri().path().starts_with("/v1/") {
        return body::json_response(
            StatusCode::NOT_FOUND,
            &body::err_body(
                "invalid_request_error",
                &format!("Invalid URL (POST {})", req.uri().path()),
            ),
        );
    }
    body::json_response(StatusCode::NOT_FOUND, &body::msg_body("not found"))
}

/// The model a route with no `model` names: `Router.shown()` runs current -
/// a page state the `/metrics` view carries (task 6b-2); until it lands the
/// first configured model stands, as `Router.shown` falls back to it with
/// nothing current (`serve/router.py` 534-540, `views::shown`).
pub(crate) fn shown_model(cfg: &ServerConfig) -> Option<ModelId> {
    cfg.models.first().map(|(id, _name)| *id)
}
