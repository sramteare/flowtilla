//! Helpers shared by the `flowtilla-engine` fake tests.

// Each test binary gets its own copy of this module and uses a part of it.
#![allow(dead_code)]
#![allow(clippy::unnecessary_box_returns, clippy::must_use_candidate)]

use flowtilla_engine::backend::{Generation, LaunchSpec, ParkCheck, Parked, Spawned};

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

/// A park check that always fits (the pure core would refuse with its own
/// RAM books before the effect; the backend still asks).
pub fn park_yes() -> ParkCheck {
    Box::new(|_: Parked| true)
}

/// A park check that always refuses (Python's `ram_check()` answering why).
pub fn park_no() -> ParkCheck {
    Box::new(|_: Parked| false)
}

/// The generation a test hands the backend to echo (Python has none: Rust
/// only, `docs/design.md` §4.1).
pub fn gen(n: u64) -> Generation {
    Generation(n)
}
