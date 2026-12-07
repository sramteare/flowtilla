//! The router invariants: the seven `check_invariants` items of
//! `docs/design-rules-cards-ram.md` §6 and the Rust-only ones, each shown to
//! fail on a hand-built bad `Core`.
//!
//! Every test plants exactly one violation on an otherwise sound `Core` and
//! names the [`Violation`] the checker must return.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use flowtilla_router::core::invariants::{check, Violation};
use flowtilla_router::core::state::{Config, Core, Model, Placement, Replica};
use flowtilla_router::core::types::{
    Cards, DrainReason, Generation, HoldId, HoldState, LoadKind, ModelId, Need, OpId, OpKind, PlacementId, ReplicaId,
    ReplicaState, Turn, TurnId, TurnKind, TurnState,
};

/// A `Core` with nothing in it: every invariant holds on it.
fn empty() -> Core {
    Core::new(Config::default())
}

/// A model resident on `cards`, registered the way a load leaves it (T12, F7):
/// a placement, one replica, `Resident` with a pid, and the model in
/// `residents` and `current`.
fn resident(core: &mut Core, cards: Cards) -> (ModelId, ReplicaId) {
    let model = core.next_model();
    let replica = core.next_replica();
    let generation = core.next_generation();
    let placement = core.next_placement();
    core.placements.insert(
        placement,
        Placement {
            group: 0,
            cards,
            gpu_mode: None,
        },
    );
    core.replicas.insert(
        replica,
        Replica {
            model,
            state: ReplicaState::Resident {
                placement: Some(placement),
                generation,
                pid: Some(4242),
                draining: None,
            },
            ram_need: Need::Unmeasured,
            size_bytes: None,
        },
    );
    core.models.insert(
        model,
        Model {
            name: "m".to_string(),
            pool: false,
            replicas: vec![replica],
            placements: vec![placement],
            active: Some(placement),
            external_sleep: false,
            last_request_at: None,
        },
    );
    core.residents.push(model);
    core.current = Some(model);
    (model, replica)
}

/// A hold standing for `cards` in `state`, with its preload turn queued (H1,
/// R2.1, R2.3).
fn hold(core: &mut Core, cards: &[u32], holder: &str, state: HoldState) -> HoldId {
    let id = core.next_hold();
    let model = core.next_model();
    let turn = core.next_turn();
    core.turns.insert(
        turn,
        Turn {
            model,
            kind: TurnKind::HoldTurn,
            holds: false,
            own_generation: false,
            state: TurnState::Queued { at: Instant::now() },
            error: None,
            session: None,
            prefix: String::new(),
        },
    );
    core.queue.push_back(turn);
    core.holds.insert(
        id,
        flowtilla_router::core::types::Hold {
            model,
            holder: holder.to_string(),
            pid: None,
            cards: cards.iter().copied().collect(),
            state,
            reason: None,
            turn,
        },
    );
    id
}

/// A queued request turn of `model`.
fn queued(core: &mut Core, model: ModelId, kind: TurnKind) -> TurnId {
    let turn = core.next_turn();
    core.turns.insert(
        turn,
        Turn {
            model,
            kind,
            holds: true,
            own_generation: false,
            state: TurnState::Queued { at: Instant::now() },
            error: None,
            session: None,
            prefix: String::new(),
        },
    );
    core.queue.push_back(turn);
    turn
}

/// I1: a hold that reached a terminal state is still in `holds`.
///
/// Python: `check_invariants` item 1, `serve/router.py` L1634-1671
/// (`docs/design-rules-cards-ram.md` §6 I1).
#[test]
fn i1_a_terminal_hold_in_holds_is_a_violation() {
    let mut core = empty();
    let id = hold(&mut core, &[0], "alice", HoldState::Booked);
    // A queued turn needs something to decide it (I7), so the sound state arms
    // the core's next deadline.
    core.next_deadline = Some(Instant::now());
    assert_eq!(check(&core), Ok(()));
    core.holds.get_mut(&id).expect("the hold").state = HoldState::Released;
    assert_eq!(
        check(&core),
        Err(Violation::TerminalHold {
            hold: id,
            state: HoldState::Released
        })
    );
}

/// I1: a terminal hold left in `residents`.
///
/// Python: `check_invariants` item 1 (`docs/design-rules-cards-ram.md` §6 I1).
#[test]
fn i1_a_terminal_hold_in_residents_is_a_violation() {
    let mut core = empty();
    let id = hold(&mut core, &[0], "alice", HoldState::Resident);
    let model = core.holds.get(&id).expect("the hold").model;
    core.holds.remove(&id);
    core.residents.push(model);
    assert_eq!(check(&core), Err(Violation::StrayResident { resident: model }));
}

/// I1: a terminal hold whose turn is still in the queue.
///
/// Python: `check_invariants` item 1 (`docs/design-rules-cards-ram.md` §6 I1).
#[test]
fn i1_a_terminal_hold_in_the_queue_is_a_violation() {
    let mut core = empty();
    let id = hold(&mut core, &[0], "alice", HoldState::Booked);
    let turn = core.holds.get(&id).expect("the hold").turn;
    core.holds.remove(&id);
    assert_eq!(check(&core), Err(Violation::StrayTurn { turn }));
}

/// I2: a resident hold that is not in `residents`.
///
/// Python: `check_invariants` item 2 (`docs/design-rules-cards-ram.md` §6 I2).
#[test]
fn i2_a_resident_hold_out_of_residents_is_a_violation() {
    let mut core = empty();
    let id = hold(&mut core, &[0], "alice", HoldState::Resident);
    assert_eq!(
        check(&core),
        Err(Violation::HoldResidency {
            hold: id,
            state: HoldState::Resident,
            in_residents: false
        })
    );
}

/// I2: a booked hold whose preload turn left the queue.
///
/// Python: `check_invariants` item 2 (`docs/design-rules-cards-ram.md` §6 I2).
#[test]
fn i2_a_booked_hold_whose_turn_is_not_queued_is_a_violation() {
    let mut core = empty();
    let id = hold(&mut core, &[0], "alice", HoldState::Booked);
    let turn = core.holds.get(&id).expect("the hold").turn;
    core.queue.clear();
    core.turns.get_mut(&turn).expect("the turn").state = TurnState::Left;
    assert_eq!(check(&core), Err(Violation::HoldTurnNotQueued { hold: id }));
}

/// I3: two live holds standing for the same card.
///
/// Python: `check_invariants` item 3 (`docs/design-rules-cards-ram.md` §6 I3).
#[test]
fn i3_two_holds_on_one_card_are_a_violation() {
    let mut core = empty();
    let first = hold(&mut core, &[0, 1], "alice", HoldState::Booked);
    let second = hold(&mut core, &[1], "bob", HoldState::Draining);
    assert_eq!(
        check(&core),
        Err(Violation::CardStoodForTwice { card: 1, first, second })
    );
}

/// I4: a non-hold resident sharing a card with a resident hold.
///
/// Python: `check_invariants` item 4 (`docs/design-rules-cards-ram.md` §6 I4).
#[test]
fn i4_a_resident_on_a_held_card_is_a_violation() {
    let mut core = empty();
    let (model, _replica) = resident(&mut core, Some(BTreeSet::from([0u32])));
    let id = hold(&mut core, &[0], "alice", HoldState::Resident);
    let held = core.holds.get(&id).expect("the hold").model;
    core.residents.push(held);
    assert_eq!(
        check(&core),
        Err(Violation::ResidentOnHeldCard {
            resident: model,
            hold: id,
            card: 0
        })
    );
}

/// I5: a model with a choice but no queued or running turn and not loading.
///
/// Python: `check_invariants` item 5 (`docs/design-rules-cards-ram.md` §6 I5).
#[test]
fn i5_a_choice_without_work_is_a_violation() {
    let mut core = empty();
    let model = core.next_model();
    let placement = core.next_placement();
    core.choice.insert(model, placement);
    assert_eq!(check(&core), Err(Violation::ChoiceWithoutWork { model }));
}

/// I6: `current` naming a model that is not a resident.
///
/// Python: `check_invariants` item 6, `serve/router.py` L1669
/// (`docs/design-rules-cards-ram.md` §6 I6).
#[test]
fn i6_a_current_that_is_not_a_resident_is_a_violation() {
    let mut core = empty();
    let (model, _replica) = resident(&mut core, None);
    core.residents.clear();
    core.current = Some(model);
    assert_eq!(check(&core), Err(Violation::CurrentNotResident { current: model }));
}

/// I7: a non-empty queue with nothing that will decide it.
///
/// Python: `check_invariants` item 7 (`docs/design-rules-cards-ram.md` §6 I7);
/// in Rust "the worker is alive" is "a decision is under way or a deadline is
/// armed" (design.md §4.1).
#[test]
fn i7_a_queue_with_no_worker_is_a_violation() {
    let mut core = empty();
    let (model, _replica) = resident(&mut core, None);
    queued(&mut core, model, TurnKind::Request);
    assert_eq!(check(&core), Err(Violation::QueueWithoutWorker));
}

/// Rust-only: one replica with two live ops.
///
/// Python: adapted: `docs/plan.md` §6 task I-A ("one live op per replica"); the
/// Python has one thread per engine, so it cannot show this.
#[test]
fn rust_one_live_op_per_replica() {
    let mut core = empty();
    let (_model, replica) = resident(&mut core, None);
    let first = core.next_op();
    let second = core.next_op();
    let state = ReplicaState::Loading {
        op: first,
        placement: None,
        generation: core.next_generation(),
        pid: None,
        kind: LoadKind::Weights,
    };
    core.replicas.get_mut(&replica).expect("the replica").state = state;
    core.ops.insert(
        first,
        flowtilla_router::core::types::Op {
            target: replica,
            kind: OpKind::Load,
            deadline: Instant::now(),
        },
    );
    core.ops.insert(
        second,
        flowtilla_router::core::types::Op {
            target: replica,
            kind: OpKind::Unload,
            deadline: Instant::now(),
        },
    );
    assert_eq!(check(&core), Err(Violation::TwoLiveOps { replica, first, second }));
}

/// Rust-only: a live op whose replica is not in the state its kind is for.
///
/// Python: adapted: `docs/plan.md` §6 task I-A ("one live op per replica and it
/// matches the state").
#[test]
fn rust_an_op_that_does_not_match_its_replica_state() {
    let mut core = empty();
    let (_model, replica) = resident(&mut core, None);
    let op = core.next_op();
    core.ops.insert(
        op,
        flowtilla_router::core::types::Op {
            target: replica,
            kind: OpKind::Park,
            deadline: Instant::now(),
        },
    );
    assert_eq!(check(&core), Err(Violation::OpStateMismatch { op, replica }));
}

/// Rust-only: a replica in a state that carries an op that is not registered.
///
/// Python: adapted: `docs/plan.md` §6 task I-A ("every non-idle state has a
/// registered deadline").
#[test]
fn rust_a_state_without_its_deadline() {
    let mut core = empty();
    let (_model, replica) = resident(&mut core, None);
    let orphan = OpId(99);
    let state = ReplicaState::Waking {
        op: orphan,
        placement: None,
        generation: core.next_generation(),
    };
    core.replicas.get_mut(&replica).expect("the replica").state = state;
    assert_eq!(check(&core), Err(Violation::OpDeadlineMissing { op: orphan, replica }));
}

/// Rust-only: a running turn granted on a generation the replica has left.
///
/// Python: adapted: `docs/plan.md` §6 task I-A ("no turn on a stale
/// generation"); the Python's `generation` is a bool, so it cannot go stale.
#[test]
fn rust_a_running_turn_on_a_stale_generation() {
    let mut core = empty();
    let (model, replica) = resident(&mut core, None);
    let replica_generation = core.next_generation();
    let turn = core.next_turn();
    core.turns.insert(
        turn,
        Turn {
            model,
            kind: TurnKind::Request,
            holds: true,
            own_generation: true,
            state: TurnState::Running {
                replica,
                generation: replica_generation,
            },
            error: None,
            session: None,
            prefix: String::new(),
        },
    );
    assert_eq!(
        check(&core),
        Err(Violation::StaleGeneration {
            turn,
            replica,
            turn_generation: replica_generation,
            replica_generation: Generation(1),
        })
    );
}

/// Rust-only: two replicas claiming the same pid.
///
/// Python: adapted: `docs/plan.md` §6 task I-A ("pids observed"); a pid belongs
/// to one process, so two replicas cannot carry it.
#[test]
fn rust_two_replicas_with_one_pid() {
    let mut core = empty();
    let (_model, first) = resident(&mut core, None);
    let model = core.next_model();
    let second = core.next_replica();
    let generation = core.next_generation();
    core.replicas.insert(
        second,
        Replica {
            model,
            state: ReplicaState::Resident {
                placement: None,
                generation,
                pid: Some(4242),
                draining: Some(DrainReason::Swap),
            },
            ram_need: Need::Unmeasured,
            size_bytes: None,
        },
    );
    assert_eq!(
        check(&core),
        Err(Violation::DuplicatePid {
            pid: 4242,
            first,
            second
        })
    );
}

/// A sound `Core` passes: the checker is not vacuous in the other direction.
///
/// Python: adapted: `check_invariants` runs in the tearDown of every CC test
/// class and passes there (`docs/design-rules-cards-ram.md` §6).
#[test]
fn a_sound_core_passes() {
    let mut core = empty();
    resident(&mut core, Some(BTreeSet::from([0u32, 1u32])));
    let id = hold(&mut core, &[2], "alice", HoldState::Resident);
    let held = core.holds.get(&id).expect("the hold").model;
    core.residents.push(held);
    core.next_deadline = Some(Instant::now());
    assert_eq!(check(&core), Ok(()));
}

/// A new `Core` starts with every field the rules name empty, and the
/// configuration defaults the rules give (R1.1, R3.1, R4.7).
///
/// Python: adapted: `Router.__init__` (`serve/router.py` L216-243) lists the
/// same fields; the test keeps the interface from drifting.
#[test]
fn a_new_core_starts_empty() {
    let core = empty();
    assert_eq!(core.models.len(), 0);
    assert_eq!(core.replicas.len(), 0);
    assert_eq!(core.placements.len(), 0);
    assert_eq!(core.queue.len(), 0);
    assert_eq!(core.turns.len(), 0);
    assert_eq!(core.ops.len(), 0);
    assert_eq!(core.holds.len(), 0);
    assert_eq!(core.residents.len(), 0);
    assert_eq!(core.tombstones.len(), 0);
    assert_eq!(core.choice.len(), 0);
    assert_eq!(core.round.len(), 0);
    assert_eq!(core.card_errors.len(), 0);
    assert_eq!(core.errors.len(), 0);
    assert_eq!(core.cache.entries.len(), 0);
    assert_eq!(core.free.len(), 0);
    assert_eq!(core.outside.len(), 0);
    assert_eq!(core.pool_sessions.len(), 0);
    assert_eq!(core.pool_prefixes.len(), 0);
    assert_eq!(core.ram_needs.in_memory.len(), 0);
    assert_eq!(core.ram_needs.ledger.len(), 0);
    assert_eq!(core.pending.len(), 0);
    assert_eq!(core.running_by.len(), 0);
    assert_eq!(core.in_flight.len(), 0);
    assert_eq!(core.current, None);
    assert_eq!(core.swap, None);
    assert_eq!(core.unloading, None);
    assert!(!core.stopping);
    assert_eq!(core.swaps, 0);
    assert_eq!(core.next_deadline, None);
    assert_eq!(core.running, 0);
    assert_eq!(core.snapshot, None);
    assert!(!core.config.co_resident);
    assert_eq!(core.config.outside_mib, 4096);
    assert_eq!(core.config.ram_floor_mib, 3072);
    assert_eq!(core.config.cache_mib, 0);
    assert_eq!(core.sleep.external_sleep, None);
    assert_eq!(core.sleep.op, None);
    assert_eq!(core.worker_error.last, None);
    let _: BTreeMap<ModelId, Model> = BTreeMap::new();
    let _: BTreeMap<PlacementId, Placement> = BTreeMap::new();
}
