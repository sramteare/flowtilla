//! The rig the two pricing-route test files share: the registry over one
//! totals file, the real `RouterHandle` whose shown model is the rig's model,
//! and the served gated pricing router - the app with `gated_router` merged
//! the way B3 mounts it inside `app` (the `tests/totals_reset_tm10b2a.rs`
//! rig's wiring: the registry as the core's accounting hook at the spawn,
//! `attach_router` after - without the seam the reset ticket is never taken
//! and the keeper answers the 503 of a reset that was never asked for).
//!
//! `tests/pricing_tm10b2b2.rs` replays the goldens over it;
//! `tests/totals_tm4_route.rs` builds each golden case's server through it -
//! the case's totals file is the registry's, the case's CLI prices ride
//! `TotalsSetup.prices` (read in `telemetry/live_input.rs`), and the key is
//! empty (no auth), so the gates pass.
//!
//! Included with `#[path = "support/pricing_rig.rs"] mod rig;` from both test
//! files: it is not a crate of its own and carries no lint allow of its own -
//! every error path is an `unwrap_or_else` panic, as the originals in
//! `tests/pricing_tm10b2b2.rs` are.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use flowtilla_hw::hardware::{CardReading, Snapshot};
use flowtilla_router::api::{Config, Hooks, ModelId, RouterHandle, Setup};
use flowtilla_server::routes::pricing::{gated_router as pricing_router, PricingRoutes};
use flowtilla_server::routes::{app, ServerConfig};
use flowtilla_server::telemetry::live_input::{TotalsRegistry, TotalsSetup};
use flowtilla_server::telemetry::totals::CliPrices;
use serde_json::json;

/// The model both test files serve: the goldens' servers run one model, and
/// the registry keys the totals books by the shown name.
pub const MODEL: &str = "basalt";

/// The pid the rig's resident replica carries: the fake engine's, never a
/// real process (the `totals_reset_tm10b2a.rs` rig's value).
pub const TEST_PID: u32 = 10_000;

/// The bound of a router answer (`ServerConfig::control_wait`): a generous
/// figure, so a bound running out is a failure, never a slow pass.
pub const CONTROL_WAIT: Duration = Duration::from_secs(5);

/// The registry over the rig's model: `given` the totals file - `None` for
/// the session without one (`serve/server.py` 781-801's start-up, per
/// model) - `prices` the pricing flags the command line gave and `now` the
/// start time. The [`TotalsSetup`] of `telemetry/live_input.rs` is the one
/// place the totals start-up is configured, so a case's CLI prices and
/// start time ride the registry's own start-up read. A refusal is a rig
/// error: the test files' cases run on paths the start-up accepts.
pub fn session_registry(given: Option<&str>, prices: CliPrices, now: i64) -> TotalsRegistry {
    let models = vec![MODEL.to_string()];
    let start = TotalsRegistry::spawn(&TotalsSetup {
        given,
        config: None,
        models: &models,
        multi: false,
        reset: false,
        prices,
        now,
    });
    assert!(
        start.refusals.is_empty(),
        "the session's model is refused: {:?}",
        start.refusals
    );
    start.registry
}

/// The real `RouterHandle` over one registry: the registry as the core's
/// accounting hook and attached to it after the spawn (the
/// `tests/totals_reset_tm10b2a.rs` rig's wiring), the rig's resident replica
/// under [`TEST_PID`], and the one-machine reading at start-up. The shown
/// model is [`MODEL`] - the name the registry keys the books by.
pub fn router_over(registry: &TotalsRegistry) -> (RouterHandle, ModelId) {
    let mut setup = Setup::new(Config::default());
    let (model, _replica, _generation) = setup.resident(MODEL, 0, TEST_PID);
    let handle = setup.spawn(
        BTreeMap::new(),
        None,
        Hooks {
            accounting: Arc::new(registry.clone()),
            ..Hooks::logging()
        },
    );
    registry.attach_router(handle.clone());
    handle
        .hw(snapshot())
        .unwrap_or_else(|err| panic!("the reading reaches the actor: {err}"));
    (handle, model)
}

/// The rig's one-machine reading (the `totals_reset_tm10b2a.rs` rig's): the
/// actor takes it at start-up like every router does.
pub fn snapshot() -> Snapshot {
    Snapshot {
        taken_at: std::time::Instant::now(),
        cards: vec![CardReading {
            nvml_index: 0,
            cuda_index: Some(0),
            total_mib: Some(24_576),
            free_mib: Some(20_000),
            processes: Some(Vec::new()),
        }],
        available_ram_mib: Some(65_536),
    }
}

/// The app's own answer for a GET on a path outside `POST_ONLY_PATHS`: the bare
/// 404 `{"error": {"message": "not found"}}` (`routes/mod.rs`'s `fallback`, the
/// reference's 404 arm at `serve/handler.py` 612-616 the golden's note records).
/// The app's `fallback` is private to `routes`, and `app` points
/// `method_not_allowed_fallback` at it only for the routes it mounts itself, so
/// the rig mounts the same answer for the pricing router's method router - the
/// B3 mount inside `app` makes this stub unnecessary.
pub async fn method_not_found() -> Response {
    (StatusCode::NOT_FOUND, Json(json!({"error": {"message": "not found"}}))).into_response()
}

/// The app on a fresh loopback port: `127.0.0.1:0`, so no fixed port and
/// neither of the two reserved ones is touched.
pub async fn serve(router: axum::Router) -> u16 {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap_or_else(|err| panic!("a free loopback port: {err}"));
    let port = listener
        .local_addr()
        .unwrap_or_else(|err| panic!("the port it bound: {err}"))
        .port();
    tokio::spawn(async move {
        axum::serve(listener, router)
            .await
            .unwrap_or_else(|err| panic!("the server serves: {err}"));
    });
    port
}

/// The app over one session's registry and the key: the pricing routes
/// mounted the way B3 will mount them inside `app` (the method router carries
/// the app's 404 for a GET, [`method_not_found`]). An empty key is no auth:
/// the gates pass.
pub async fn serve_session(handle: &RouterHandle, model: ModelId, key: &str, registry: TotalsRegistry) -> u16 {
    let cfg = ServerConfig {
        models: vec![(model, MODEL.to_string())],
        api_key: key.to_string(),
        control_wait: CONTROL_WAIT,
        ..ServerConfig::default()
    };
    let state = PricingRoutes::new(handle.clone(), cfg.clone(), registry);
    let router = app(handle.clone(), cfg).merge(pricing_router(state).method_not_allowed_fallback(method_not_found));
    serve(router).await
}
