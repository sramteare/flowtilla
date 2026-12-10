//! `GET /api/monitor` and `POST /api/monitor/clear`, not mounted yet.

/// The routes of this module, for the app to merge (not mounted yet).
#[must_use = "these routes do nothing unless they are merged into the app"]
pub fn router() -> axum::Router {
    axum::Router::new()
}
