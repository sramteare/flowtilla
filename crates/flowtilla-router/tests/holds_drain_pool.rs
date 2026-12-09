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

use std::time::Duration;

use flowtilla_engine::bounds::QUIT_S;
use flowtilla_router::bounds::PARK_BUSY_WAIT_S;
use flowtilla_router::core::transitions::{replica_generation, replica_pid};
use flowtilla_router::core::types::{
    Card, Event, HoldId, HoldState, ModelId, OpId, OpKind, OpResult, ReplicaId, ReplicaState,
};
use flowtilla_router::driver::Driver;

mod common;

use common::{
    cards, cold_replica, driver_cache, engine_state, hold_on_card, killed, registered_model, reserve, reserved,
};

/// The MiB a parked copy of the fixture holds, as `Parking`'s fixture figures it.
const HELD: u64 = 3000;

/// The process id the fixture's engine at `index` stands on: two engines may not
/// claim one pid (invariant `DuplicatePid`), so every engine gets its own.
fn pid_of(index: usize) -> u32 {
    4000 + u32::try_from(index).expect("a small index")
}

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
        engine_state(
            driver,
            replica,
            ReplicaState::Resident {
                placement: None,
                generation,
                pid: Some(pid_of(index)),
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

/// The actor's spawn report for an engine that is up (R1.2): the tree is the
/// registry's book of the process. It matters to a drain whose ending runs out its
/// bound - `core::dispatch`'s sweep reads the tree for the states that carry no pid
/// slot of their own (`Parking` included), and a `Stuck` replica with no process
/// named would go `Cold` with nothing to kill.
fn spawn(driver: &mut Driver, replica: ReplicaId) {
    let state = state_of(driver, replica);
    let generation = replica_generation(&state).unwrap_or_default();
    let pid = replica_pid(&state).expect("the fixture's engine");
    driver.step(Event::Spawned {
        replica,
        generation,
        pids: vec![pid],
    });
}

/// The pool N1's two tests stand up: three engines in pool order on cards 0, 1 and
/// 2 - the first two `Resident` on their OWN cards (R3.6 judges a pool replica on
/// its own cards) and the model a resident (T12, P1), the third `Cold`, its process
/// gone (the state `Event::ProcessExited` leaves, and the one
/// `holds_drain::a_reserve_ends_a_resident_whose_engine_is_gone` stands up). The
/// hold is reserved over the THIRD card, and that is the shape's whole reason:
///
/// * the hold's card must be one of the old's cards, or the old is no old
///   (`holds::drain::olds`) and the drain lands at once;
/// * a copy parked on a card the hold takes is ended by R3.6 step 1
///   (`park::evict::end_parked_on`), so the Parked copy cannot stand on it;
/// * a `Stuck` replica on a card the hold takes fails the hold at R2.4 step 2's
///   guard (`holds::drain::cannot_end`), so the sibling that dies cannot stand on
///   it either.
///
/// The card the hold takes therefore belongs to the copy that is already down, and
/// the two copies N1 is about - one `Parked`, one dying - stand on the others. With
/// them the old is neither `parked_out` nor `gone`, and once the dying one is
/// observed gone `parked_out` holds and the hold lands.
fn n1_pool(driver: &mut Driver, name: &str) -> (ModelId, Vec<ReplicaId>) {
    let (model, replicas) = pool(driver, name, &[0, 1, 2]);
    engine_state(driver, replicas[2], ReplicaState::Cold);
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

// --------------------------------------------- a sibling that names a process ----

/// N1 (the PR #2 review's round-2 re-check): a pool old with one `Parked` copy and
/// one `Stuck` sibling is neither `parked_out` nor `gone`, so the drain waits - and
/// the wait is BOUNDED. A `Stuck` replica always comes with a Kill (the sweep that
/// left it there asked for one), the process is observed gone
/// (`Event::ProcessExited` -> `placements::end_corpse` -> `Cold`), and then
/// `parked_out` holds and the hold lands.
///
/// The `Stuck` is the real one and not a state stood up by hand: the drain's ending
/// on the old's second replica runs out its bound - `PARK_BUSY_WAIT_S`, the park's
/// own - and `core::dispatch`'s sweep reports it, takes the op out of the table and
/// leaves the replica `Stuck{pid}` with the Kill (`dispatch.rs` L238-247). The
/// sweep names the process off `Core::pids` because `Parking` carries no pid slot
/// of its own, which is why the fixture reports the spawn.
#[test]
fn a_stuck_sibling_of_the_pool_old_holds_the_drain_until_its_process_is_gone() {
    let mut driver = driver_cache();
    let (m, replicas) = n1_pool(&mut driver, "M");
    let (a, b, down) = (replicas[0], replicas[1], replicas[2]);
    spawn(&mut driver, b);

    // R2.2: the hold takes the card the dead copy stood on, so the old stands on a
    // card the holder has taken and the drain ends it (R2.3).
    let effects = reserve(&mut driver, &[2], "holder", None);
    let hold = hold_on_card(&driver, 2);
    assert!(
        reserved(&effects).is_empty(),
        "the answer waits for the drain (R2.5): {effects:?}"
    );
    assert_eq!(
        hold_state(&driver, hold),
        HoldState::Draining,
        "the worker committed to the drain (R2.3)"
    );
    driver.assert_invariants();

    // S1 step 5 / P1: the old's first engine is the one the drain parks, and it
    // STAYS parked - it stands on a card the hold does not take, so R3.6's step 1
    // leaves it alone.
    let park = op_of(&driver, a, &[OpKind::Park]).expect("the drain parks the old's first replica");
    driver.complete_op(park, Ok(OpResult::Parked { held_mib: HELD }));
    assert!(
        matches!(state_of(&driver, a), ReplicaState::Parked { held_mib, .. } if held_mib == HELD),
        "the old's first copy is parked: {:?}",
        state_of(&driver, a)
    );
    assert!(driver.core().cache.contains(&a), "and it is in the books (R3.1)");
    driver.assert_invariants();

    // The drain's next ending is the one that runs out its bound.
    let ending = op_of(&driver, b, &[OpKind::Park, OpKind::Unload]).expect("the drain ends the old's second replica");
    assert!(
        driver
            .core()
            .ops
            .get(&ending)
            .is_some_and(|record| record.deadline > driver.now()),
        "the ending carries the bound the sweep reports at"
    );
    let swept = driver.advance(PARK_BUSY_WAIT_S);
    let kills = killed(&swept);
    assert!(
        matches!(state_of(&driver, b), ReplicaState::Stuck { pid, .. } if pid == pid_of(1)),
        "the sweep left the replica Stuck naming the process: {:?}",
        state_of(&driver, b)
    );
    assert!(
        kills.contains(&pid_of(1)),
        "the sweep kills the process the bound ran out under: {kills:?}"
    );

    // N1: one copy parked and one Stuck is neither `parked_out` nor `gone`, so the
    // old is still counted and the hold has not landed.
    assert_ne!(
        hold_state(&driver, hold),
        HoldState::Resident,
        "the hold must not land while a sibling of the old is Stuck"
    );
    assert!(
        driver.core().residents.contains(&m),
        "the old is out only when every replica of it is parked or down (P1)"
    );
    assert!(
        matches!(state_of(&driver, down), ReplicaState::Cold),
        "the copy on the held card is down all along: {:?}",
        state_of(&driver, down)
    );
    driver.assert_invariants();

    // The bound's end: the process is observed gone, and the pass that follows
    // lands the hold - every replica of the old is parked or down now.
    let ReplicaState::Stuck { pid, generation } = state_of(&driver, b) else {
        panic!("the replica is not Stuck: {:?}", state_of(&driver, b));
    };
    driver.step(Event::ProcessExited { pid, generation });
    assert!(
        matches!(state_of(&driver, b), ReplicaState::Cold),
        "end_corpse took the corpse to Cold: {:?}",
        state_of(&driver, b)
    );
    assert_eq!(
        hold_state(&driver, hold),
        HoldState::Resident,
        "the hold lands once the Stuck sibling is gone"
    );
    assert!(
        !driver.core().residents.contains(&m),
        "and the old left `residents` with every replica of it parked or down"
    );
    driver.assert_invariants();
}

/// N1's second shape: the sibling is `Exiting` - "`QUIT` was sent and the process
/// has not been seen gone yet" (`core::types`) - rather than `Stuck`, and the wait
/// is the drain's own and not a refusal. The two differ exactly there:
/// `holds::drain::cannot_end` refuses a hold over a `Stuck` replica standing on one
/// of its cards and lets an `Exiting` one alone, and no state an ending opens on is
/// `Exiting`, so `swap::open_op`'s gate opens nothing on it and the pass waits for
/// the report instead.
///
/// No Core path moves a replica into `Exiting` or `Killing` yet - the actor's kill
/// ladder is task 12b, and `rv_exit.rs` names the same three states that name a
/// process - so the fixture stands the state up on the engine the drain's ending
/// would run on, which is what the actor leaves it in when the ending's `QUIT` is
/// answered by a process that exits slowly.
#[test]
fn an_exiting_sibling_of_the_pool_old_holds_the_drain_until_its_process_is_gone() {
    let mut driver = driver_cache();
    let (m, replicas) = n1_pool(&mut driver, "M");
    let (a, b, down) = (replicas[0], replicas[1], replicas[2]);
    spawn(&mut driver, b);
    let state = state_of(&driver, b);
    let pid = replica_pid(&state).expect("the fixture's engine");
    let generation = replica_generation(&state).unwrap_or_default();
    let quit_at = driver.now() + Duration::from_secs(QUIT_S);
    engine_state(
        &mut driver,
        b,
        ReplicaState::Exiting {
            pid,
            generation,
            deadline: quit_at,
        },
    );

    let effects = reserve(&mut driver, &[2], "holder", None);
    let hold = hold_on_card(&driver, 2);
    assert!(
        reserved(&effects).is_empty(),
        "the answer waits for the drain (R2.5): {effects:?}"
    );
    assert_eq!(
        hold_state(&driver, hold),
        HoldState::Draining,
        "the worker committed to the drain (R2.3) - an exiting sibling is not a refusal"
    );

    // The drain parks the old's first copy - it stays parked, its card is not the
    // hold's - and then has nothing to open on the exiting sibling.
    let park = op_of(&driver, a, &[OpKind::Park]).expect("the drain parks the old's first replica");
    driver.complete_op(park, Ok(OpResult::Parked { held_mib: HELD }));
    assert!(
        matches!(state_of(&driver, a), ReplicaState::Parked { .. }),
        "the old's first copy is parked: {:?}",
        state_of(&driver, a)
    );
    assert!(
        op_of(&driver, b, &[OpKind::Park, OpKind::Unload]).is_none(),
        "no ending opens on an engine that is exiting: {:?}",
        state_of(&driver, b)
    );
    assert_ne!(
        hold_state(&driver, hold),
        HoldState::Resident,
        "the hold must not land while a sibling of the old is exiting"
    );
    assert!(
        driver.core().residents.contains(&m),
        "the old is out only when every replica of it is parked or down (P1)"
    );
    assert!(
        matches!(state_of(&driver, down), ReplicaState::Cold),
        "the copy on the held card is down all along: {:?}",
        state_of(&driver, down)
    );
    driver.assert_invariants();

    // The report's end: the process is observed gone and the pass that follows
    // lands the hold - `parked_out` holds now, every replica of the old being
    // parked or down.
    driver.step(Event::ProcessExited { pid, generation });
    assert!(
        matches!(state_of(&driver, b), ReplicaState::Cold),
        "end_corpse took the corpse to Cold: {:?}",
        state_of(&driver, b)
    );
    assert_eq!(
        hold_state(&driver, hold),
        HoldState::Resident,
        "the hold lands once the exiting sibling is gone"
    );
    assert!(
        !driver.core().residents.contains(&m),
        "and the old left `residents` with every replica of it parked or down"
    );
    driver.assert_invariants();
}
