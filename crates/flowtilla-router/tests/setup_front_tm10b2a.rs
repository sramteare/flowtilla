//! TM10b-2a round 4, review MEDIUM 2(b): the doors that book a model at
//! construction set the front.
//!
//! Python: `serve/router.py` 346 (basalt @ 0db0a4faa): `self._front =
//! self.services[0] if self.services else None` - the first service the router
//! was BUILT with is the front; `Setup::model`, `Setup::resident` and
//! `Setup::pool` are the Rust doors that book a model at construction (the
//! server's own path, `stage_model` then `registry::on_registered`, is
//! `shown_front_tm10b2a.rs`'s). `Setup::spawn` is the only public exit of the
//! core and `RouterHandle::stop` hands it back, so each test spawns an actor
//! over no engines, stops it and reads `Core::front`.
//!
//! Branches of the three guards `if self.core.front.is_none()` and their tests:
//! - `model` sets the front: `model_sets_the_front_to_the_first_booked`;
//! - `resident` sets it: `resident_sets_the_front_to_the_first_booked`;
//! - `pool` sets it: `pool_sets_the_front_to_the_first_booked`;
//! - a SECOND booking leaves it: asserted in each test (the second model is not the front).

use std::collections::BTreeMap;

use flowtilla_router::api::{Config, Hooks, Setup};
use flowtilla_router::core::types::ModelId;

/// Spawn over no engines, stop, and read the front the core ended with.
async fn front_after(setup: Setup) -> Option<ModelId> {
    let handle = setup.spawn(BTreeMap::new(), None, Hooks::logging());
    match handle.stop().await {
        Ok(core) => core.front,
        Err(err) => panic!("the actor stops and hands the core back: {err}"),
    }
}

#[tokio::test]
async fn model_sets_the_front_to_the_first_booked() {
    let mut setup = Setup::new(Config::default());
    let (first, _) = setup.model("First", 0, Vec::new());
    let (_second, _) = setup.model("Second", 1, Vec::new());
    assert_eq!(
        front_after(setup).await,
        Some(first),
        "the first model booked is the front"
    );
}

#[tokio::test]
async fn resident_sets_the_front_to_the_first_booked() {
    let mut setup = Setup::new(Config::default());
    let (first, _, _) = setup.resident("First", 0, 4001);
    let (_second, _, _) = setup.resident("Second", 1, 4002);
    assert_eq!(
        front_after(setup).await,
        Some(first),
        "the first resident booked is the front"
    );
}

#[tokio::test]
async fn pool_sets_the_front_to_the_first_booked() {
    let mut setup = Setup::new(Config::default());
    let (first, _) = setup.pool("First", 2, 5000);
    let (_second, _) = setup.pool("Second", 2, 5100);
    assert_eq!(
        front_after(setup).await,
        Some(first),
        "the first pool booked is the front"
    );
}
