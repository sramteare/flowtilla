//! Helpers shared by the `flowtilla-router` Core-level tests.

// Each test binary gets its own copy of this module and uses a part of it.
#![allow(dead_code)]

use flowtilla_router::core::state::{Core, Model, Replica};
use flowtilla_router::core::types::{Cards, ModelId, Need, PlacementId, ReplicaId, ReplicaState};

/// A replica of `model` with nothing running on it (T12, P1): the state a
/// registered model that has not loaded starts in, with the cards it may load
/// on when the test names them and `None` where it says nothing.
pub fn cold_replica(core: &mut Core, model: ModelId, cards: Cards) -> ReplicaId {
    let replica = core.next_replica();
    core.replicas.insert(
        replica,
        Replica {
            model,
            state: ReplicaState::Cold,
            ram_need: Need::Unmeasured,
            size_bytes: None,
            cards,
        },
    );
    replica
}

/// Register `model` over `replicas` on `placements`, with nothing loaded on it
/// and no pick of its own (T12, P1): what the start-up registry leaves a model
/// that has not loaded.
pub fn registered_model(
    core: &mut Core,
    name: &str,
    model: ModelId,
    replicas: Vec<ReplicaId>,
    placements: Vec<PlacementId>,
) -> ModelId {
    core.models.insert(
        model,
        Model {
            name: name.to_string(),
            replicas,
            pool: false,
            placements,
            active: None,
            external_sleep: false,
            last_request_at: None,
            sleep_refused_at: None,
        },
    );
    model
}
