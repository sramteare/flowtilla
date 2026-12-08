//! A hold's drain over a POOL old whose copies are parked one at a time (task
//! 9b's R2.4, read against P1 and S1 step 5): a pool's old is every one of its
//! replicas and the drain's endings run on them one at a time (`pool::next_up`),
//! so the old is out only when the LAST of them is parked or down - Python parks
//! every replica of the old before it removes the old from `residents`. A drain
//! that read the first parked copy alone retired the old with another replica of
//! it still `Resident` on a card the hold had just taken, and `land` then made the
//! hold `Resident` over an engine it owed nothing.
//!
//! The rule this pins is the one `crate::schedule::pool`'s `all_parked_or_down`
//! states and the swap's own `out_old` reads: a replica that is still up is a
//! replica whose ending the drain still owes.
//!
//! Python: `serve/router.py`'s `_swap` park path - `for replica in
//! self.replicas_for(old): ... self._park(replica)` and only then
//! `self.residents.remove(old)`; at Core level the shape is `CardHoldReview`'s
//! pool probes with the model cache on.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::unwrap_used
)]

use flowtilla_router::core::types::{
    Card, HoldId, HoldState, ModelId, OpId, OpKind, OpResult, ReplicaId, ReplicaState,
};
use flowtilla_router::driver::Driver;

mod common;

use common::{cards, cold_replica, driver_cache, engine_state, hold_on_card, registered_model, reserve, reserved};

/// The MiB a parked copy of the fixture holds, as `Parking`'s fixture figures it.
const HELD: u64 = 3000;

/// A pool `name` with one engine per card named here, every engine `Resident` on
/// its OWN card (R3.6 judges a pool replica on its own cards) and the model a
/// resident (T12, P1). The engines are in pool order, which is the order the
/// drain's endings run on them (S1 step 5, P1).
fn pool(driver: &mut Driver, name: &str, held: &[Card]) -> (ModelId, Vec<ReplicaId>) {
    let model = driver.core_mut().next_model();
    let mut replicas = Vec::new();
    for (index, card) in held.iter().enumerate() {
        let replica = cold_replica(driver.core_mut(), model, cards(&[*card]));
        let generation = driver.core_mut().next_generation();
        // two engines may not claim one pid (invariant `DuplicatePid`): one each.
        let pid = 4000 + u32::try_from(index).expect("a small index");
        engine_state(
            driver,
            replica,
            ReplicaState::Resident {
                placement: None,
                generation,
                pid: Some(pid),
                draining: None,
                drain_deadline: None,
            },
        );
        replicas.push(replica);
    }
    registered_model(driver.core_mut(), name, model, replicas.clone(), Vec::new());
    if let Some(entry) = driver.core_mut().models.get_mut(&model) {
        entry.pool = held.len() > 1;
    }
    driver.core_mut().residents.push(model);
    driver.core_mut().current = Some(model);
    (model, replicas)
}

/// The state of `replica`'s engine.
fn state_of(driver: &Driver, replica: ReplicaId) -> ReplicaState {
    driver.core().replicas.get(&replica).expect("the engine").state.clone()
}

/// The op of one of `kinds` the core has open on `replica`, or `None` where the
/// drain opened nothing there.
fn op_of(driver: &Driver, replica: ReplicaId, kinds: &[OpKind]) -> Option<OpId> {
    driver
        .core()
        .ops
        .iter()
        .find(|(_, record)| record.target == replica && kinds.contains(&record.kind))
        .map(|(id, _)| *id)
}

/// The state of the hold `hold` stands for.
fn hold_state(driver: &Driver, hold: HoldId) -> HoldState {
    driver.core().holds.get(&hold).expect("the hold").state.clone()
}

/// A3-1 (PR #2 review, HIGH): with the model cache on a pool old is parked ONE
/// REPLICA AT A TIME, so the first park answer is not the old out. The hold waits
/// for the replica that is still up - the drain opens its ending - and lands only
/// once every one of them is parked or down.
///
/// Before the fix `holds::drain::parked_out` read `any(..Parked..)`: after the
/// first park the old left `residents`, the `standing` gate went false and `land`
/// made the hold `Resident` while the pool's second replica was still `Resident`
/// on a card the hold had just taken. That is where the core's own checker
/// panics - `OrphanResident`, the replica up and its model counted nowhere - and
/// `ResidentOnHeldCard` the moment the old is counted again; the assertions below
/// are the property, and they are what the fixed core is held to.
#[test]
fn a_hold_waits_for_the_last_replica_of_a_parked_pool_old() {
    let mut driver = driver_cache();
    let (m, replicas) = pool(&mut driver, "M", &[0, 1]);
    let (first, second) = (replicas[0], replicas[1]);

    // R2.2: card 1 is reserved, so the hold's drain ends the old that stands on
    // it (R2.3: `olds` reads every replica's cards for a model with no placement).
    let effects = reserve(&mut driver, &[1], "holder", None);
    let hold = hold_on_card(&driver, 1);
    assert!(
        reserved(&effects).is_empty(),
        "the answer waits for the drain (R2.5): {effects:?}"
    );
    assert_eq!(
        hold_state(&driver, hold),
        HoldState::Draining,
        "the worker committed to the drain (R2.3)"
    );
    // S1 step 5 / P1: the old's first engine is the one the drain parks, and the
    // second is up beside it until the drain gets to it.
    let park = op_of(&driver, first, &[OpKind::Park]).expect("the drain parks the old's first replica");
    assert!(
        matches!(state_of(&driver, second), ReplicaState::Resident { .. }),
        "the old's second replica is up while its first is parked: {:?}",
        state_of(&driver, second)
    );
    driver.complete_op(park, Ok(OpResult::Parked { held_mib: HELD }));

    // A3-1: one copy parked is not the old out - the other is still up.
    assert_ne!(
        hold_state(&driver, hold),
        HoldState::Resident,
        "the hold must not land while a replica of the old is still resident"
    );
    assert!(
        driver.core().residents.contains(&m),
        "the old is out only when every replica of it is parked or down (P1)"
    );
    assert!(
        !matches!(
            state_of(&driver, second),
            ReplicaState::Cold | ReplicaState::Parked { .. } | ReplicaState::Asleep { .. }
        ),
        "the old's second replica is still up: {:?}",
        state_of(&driver, second)
    );
    // So the drain owes it an ending, and opens one (S1 step 5's per-replica loop:
    // `pool::next_up` is the first replica that is up and not already parked).
    let next = op_of(&driver, second, &[OpKind::Park, OpKind::Unload])
        .expect("the drain ends the replica of the old that is still up");
    driver.complete_op(next, Ok(OpResult::Parked { held_mib: HELD }));

    // Every replica of the old is parked now, so the hold holds its cards (R2.4
    // step 3), and the old is out of `residents` with them all.
    assert_eq!(
        hold_state(&driver, hold),
        HoldState::Resident,
        "the hold lands once every replica of the old is parked"
    );
    assert!(
        !driver.core().residents.contains(&m),
        "and the old left `residents` with its last copy parked"
    );
    driver.assert_invariants();
}
