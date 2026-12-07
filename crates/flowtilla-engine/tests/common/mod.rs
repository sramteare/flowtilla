//! Helpers shared by the `flowtilla-engine` fake tests.

use flowtilla_engine::backend::{LaunchSpec, Spawned};

/// A launch of `model` across `cards` (Python: the spawn config a fake engine
/// is built with, `serve/tests/test_router.py`).
pub fn spec(model: &str, cards: &[u32]) -> LaunchSpec {
    LaunchSpec {
        model: model.to_string(),
        model_path: format!("/packs/{model}.basalt"),
        cards: cards.to_vec(),
        flags: Vec::new(),
    }
}

/// A spawn report that swallows its report (tests that watch it pass their
/// own).
pub fn swallow() -> Box<dyn FnOnce(Spawned) + Send> {
    Box::new(|_| {})
}
