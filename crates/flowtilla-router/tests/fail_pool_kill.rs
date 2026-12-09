//! A2-2 (PR #2 review, MEDIUM): F7's failed-load cleanup ([`crate::placements`]
//! ' face of `schedule::fail::end_placement`) must not let a pool's parked copy
//! keep a replica whose load failed alive. The cleanup returned early whenever ANY
//! replica of the model was `Parked` or `Asleep`, which also skipped the kill: a
//! replica `release_load_claims` had left `Stuck{pid}` - its op gone, so the
//! deadline sweep never sees it, and `Stuck` is not a state the stop ends - kept a
//! process nobody ever killed.
//!
//! The fix is not the early return's removal (the kill list takes
//! `Core::pids` for every replica that is not `Resident`, which would kill the
//! parked copy): the parked and asleep replicas are skipped INSIDE the loop, they
//! keep their pids and the placement stays active for them (F7: "a parked or
//! asleep engine is not woken to be ended"), and every other non-`Resident`
//! replica is ended and killed as before.
//!
//! Python: `Router.load`'s exception path through `Service.unload`, which ends the
//! engine and the encoder a stopped start brought up (R1.2) whatever the other
//! copies of the service do.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::unwrap_used
)]

use flowtilla_router::core::transitions::replica_generation;
use flowtilla_router::core::types::{Event, ModelId, OpId, OpKind, Outcome, ReplicaId, ReplicaState};
use flowtilla_router::driver::Driver;

mod common;

use common::{cards, cold_replica, driver_cache, engine_state, killed, registered_model};

/// The MiB the parked copy holds, as `Parking`'s fixture figures it.
const HELD: u64 = 3000;
/// The parked copy's process tree (R1.2): the engine's own pid, then its encoder.
const PARKED_PID: u32 = 7100;
const PARKED_ENCODER: u32 = 7101;
/// The failed start's process tree, as `Event::Spawned` reports it.
const LOADING_PID: u32 = 7200;
const LOADING_ENCODER: u32 = 7201;

/// A pool `name` of two engines in pool order: `loading` cold on card 1 and
/// `parked` on card 2 - its book in the cache (R3.1) and its process tree in the
/// registry (R1.2). The parked copy is the one a swap claims a wake for at S1
/// step 2 and hands back when the swap fails before the wake (R3.3).
fn pool(driver: &mut Driver, name: &str) -> (ModelId, ReplicaId, ReplicaId) {
    let model = driver.core_mut().next_model();
    let loading = cold_replica(driver.core_mut(), model, cards(&[1]));
    let parked = cold_replica(driver.core_mut(), model, cards(&[2]));
    registered_model(driver.core_mut(), name, model, vec![loading, parked], Vec::new());
    if let Some(entry) = driver.core_mut().models.get_mut(&model) {
        entry.pool = true;
    }
    let generation = driver.core_mut().next_generation();
    engine_state(
        driver,
        parked,
        ReplicaState::Parked {
            placement: None,
            generation,
            held_mib: HELD,
        },
    );
    driver.core_mut().cache.entries.push((parked, HELD));
    driver.core_mut().pids.insert(parked, vec![PARKED_PID, PARKED_ENCODER]);
    (model, loading, parked)
}

/// The state of `replica`'s engine.
fn state_of(driver: &Driver, replica: ReplicaId) -> ReplicaState {
    driver.core().replicas.get(&replica).expect("the engine").state.clone()
}

/// The `Load` op the core has open on `replica`.
fn load_op(driver: &Driver, replica: ReplicaId) -> Option<OpId> {
    driver
        .core()
        .ops
        .iter()
        .find(|(_, record)| record.target == replica && record.kind == OpKind::Load)
        .map(|(id, _)| *id)
}

/// A2-2 (PR #2 review, MEDIUM): a pool whose parked copy keeps a replica whose
/// weights load failed with `EngineStuck` inside its bound. The failed replica is
/// left `Stuck{pid}` by the release that runs ahead of the cleanup, so the
/// cleanup's kill is the only one that ever reaches it: its op is gone, so the
/// deadline sweep never sees it, and the stop's order - the residents' replicas and
/// the cached copies - does not carry a model that never became resident.
///
/// Before the fix `end_placement` returned early on the parked copy and no `Kill`
/// went out at all - the process lived for the life of the server.
#[test]
fn a_failed_load_kills_the_replica_that_failed_beside_a_parked_one() {
    let mut driver = driver_cache();
    let (m, loading, parked) = pool(&mut driver, "M");

    // The swap to the pool (T13 step 5d): S1 step 2 claims the parked copy out of
    // the books as a wake - `Swap::waking` keeps its MiB - and S1 step 7 starts the
    // primary's weights load, one replica at a time (P1).
    driver.join(m);
    let start = load_op(&driver, loading).expect("the swap starts the primary's weights load");
    assert!(
        !driver.core().cache.contains(&parked),
        "S1 step 2's claim took the parked copy out of the books"
    );

    // The actor reports the start: the tree is the replica's (R1.2) and
    // `Loading.pid` names the engine (T13 step 8).
    let generation = replica_generation(&driver.core().replicas.get(&loading).expect("the engine").state)
        .expect("the load carries a generation");
    driver.step(Event::Spawned {
        replica: loading,
        generation,
        pids: vec![LOADING_PID, LOADING_ENCODER],
    });

    // The weights load fails inside its bound: the actor reports `EngineStuck`,
    // which is S1's exception path (the sweep's report of an overrun is the same
    // delivery, and this one is in bound).
    let effects = driver.complete_op(
        start,
        Err(Outcome::EngineStuck {
            message: "the engine did not answer a QUIT".to_string(),
        }),
    );

    // A2-2: the failed replica's process is killed - the engine and the tree the
    // start brought up with it (R1.2).
    let kills = killed(&effects);
    assert!(
        kills.contains(&LOADING_PID),
        "the failed start's engine is killed: {kills:?}"
    );
    assert!(
        kills.contains(&LOADING_ENCODER),
        "and the encoder the start brought up (R1.2): {kills:?}"
    );
    // The parked copy is not woken to be ended (F7, R1.7 step 3): its tree is not
    // killed and it stays parked, holding what it held.
    assert!(
        !kills.contains(&PARKED_PID) && !kills.contains(&PARKED_ENCODER),
        "the parked copy is not ended: {kills:?}"
    );
    assert!(
        matches!(state_of(&driver, parked), ReplicaState::Parked { held_mib, .. } if held_mib == HELD),
        "and it stays parked with its book: {:?}",
        state_of(&driver, parked)
    );
    assert!(driver.core().cache.contains(&parked), "its book is back (R3.3)");
    driver.assert_invariants();
}
