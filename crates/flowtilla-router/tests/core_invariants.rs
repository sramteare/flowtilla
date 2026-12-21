//! The router invariants: the seven `check_invariants` items of
//! `docs/design-rules-cards-ram.md` §6 and the Rust-only ones, each shown to
//! fail on a hand-built bad `Core`.
//!
//! Every test plants exactly one violation on an otherwise sound `Core` and
//! names the [`Violation`] the checker must return.

#![allow(
    clippy::doc_markdown,
    clippy::duration_suboptimal_units,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unchecked_time_subtraction,
    clippy::unwrap_used
)]

use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

use flowtilla_hw::hardware::PidIdentity;
use flowtilla_router::bounds::QUEUE_DEADLINE;
use flowtilla_router::core::invariants::{check, check_at, Violation};
use flowtilla_router::core::state::{Config, Core, Model, PendingReply, Placement, Replica};
use flowtilla_router::core::types::{
    Cards, DrainReason, Effect, Event, Generation, HoldId, HoldState, LoadKind, ModelId, Need, Op, OpId, OpKind,
    PlacementId, ReplicaId, ReplicaState, Swap, SwapPhase, Turn, TurnId, TurnKind, TurnState,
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
                drain_deadline: None,
            },
            ram_need: Need::Unmeasured,
            size_bytes: None,
            cards: None,
        },
    );
    core.models.insert(
        model,
        Model {
            active: Some(placement),
            ..Model::new("m".to_string(), vec![replica], vec![placement])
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
            state: TurnState::Queued {
                at: Instant::now(),
                deadline: Instant::now() + QUEUE_DEADLINE,
            },
            error: None,
            session: None,
            prefix: String::new(),
            live: None,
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
            drain: None,
            until: None,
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
            state: TurnState::Queued {
                at: Instant::now(),
                deadline: Instant::now() + QUEUE_DEADLINE,
            },
            error: None,
            session: None,
            prefix: String::new(),
            live: None,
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

/// The review's M2: I4 reads the cards of an unplaced resident's replicas too.
/// Python's `_cards` (`serve/router.py` L388-399) unions an unplaced model's
/// replica cards, so a pool replica standing on a resident hold's card is the
/// violation `ResidentOnHeldCard`, and the checker must see it - reading only
/// `Model::active` left an unplaced model contributing the empty set.
#[test]
fn i4_sees_a_pool_replica_on_a_held_card() {
    let mut core = empty();
    // A pool: two replicas, one on each card, no placement and no active (P1).
    let model = core.next_model();
    let mut replicas = Vec::new();
    for card in [0u32, 1] {
        let replica = core.next_replica();
        let generation = core.next_generation();
        core.replicas.insert(
            replica,
            Replica {
                model,
                state: ReplicaState::Resident {
                    placement: None,
                    generation,
                    pid: Some(4242 + card),
                    draining: None,
                    drain_deadline: None,
                },
                ram_need: Need::Unmeasured,
                size_bytes: None,
                cards: Some(BTreeSet::from([card])),
            },
        );
        replicas.push(replica);
    }
    let mut entry = Model::new("pool".to_string(), replicas, Vec::new());
    entry.pool = true;
    core.models.insert(model, entry);
    core.residents.push(model);
    core.current = Some(model);
    // A resident hold on card 0: the pool's first replica stands on it.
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
            live: None,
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
                drain_deadline: Some(Instant::now()),
            },
            ram_need: Need::Unmeasured,
            size_bytes: None,
            cards: None,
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

/// M6: a replica being drained with no bound on the drain (`DRAIN_FIFO_S`).
///
/// Python: adapted: `Service._take_turn` waits `DRAIN_FIFO_S` and then raises
/// `EngineStuck` (`serve/service.py` L710-716); design.md §4.1 asks that every
/// non-idle state has a deadline.
#[test]
fn m6_a_drain_without_a_deadline_is_a_violation() {
    let mut core = empty();
    let (_model, replica) = resident(&mut core, None);
    let generation = core.next_generation();
    core.replicas.get_mut(&replica).expect("the replica").state = ReplicaState::Resident {
        placement: None,
        generation,
        pid: Some(4242),
        draining: Some(DrainReason::Swap),
        drain_deadline: None,
    };
    assert_eq!(check(&core), Err(Violation::DrainWithoutDeadline { replica }));
}

/// M6: a drain that is not running carries no deadline either.
///
/// Python: adapted: `serve/service.py` L710-716.
#[test]
fn m6_a_resident_not_draining_carries_no_deadline() {
    let mut core = empty();
    let (_model, replica) = resident(&mut core, None);
    let generation = core.next_generation();
    core.replicas.get_mut(&replica).expect("the replica").state = ReplicaState::Resident {
        placement: None,
        generation,
        pid: Some(4242),
        draining: None,
        drain_deadline: Some(Instant::now()),
    };
    assert_eq!(check(&core), Ok(()));
}

/// M6: an engine on its way out is bounded by QUIT/TERM/KILL, so both states
/// carry the instant its process must be gone by.
///
/// Python: adapted: `QUIT_S`, `TERM_S` and `KILL_S` of
/// `serve/engine/process.py` (`flowtilla-engine`'s `bounds.rs`).
#[test]
fn m6_exiting_and_killing_carry_their_deadline() {
    let deadline = Instant::now() + Duration::from_secs(20);
    let exiting = ReplicaState::Exiting {
        pid: 7,
        generation: Generation(1),
        deadline,
    };
    let killing = ReplicaState::Killing {
        pid: 7,
        generation: Generation(1),
        deadline,
    };
    assert!(matches!(exiting, ReplicaState::Exiting { deadline: d, .. } if d == deadline));
    assert!(matches!(killing, ReplicaState::Killing { deadline: d, .. } if d == deadline));
}

/// M6: a queued turn is bounded (design.md §8: a 30 min queue deadline), so it
/// carries the instant it fails by.
///
/// Python: adapted: `docs/design.md` §8 ("A queue deadline (30 min default)
/// where the Python waits until the client leaves").
#[test]
fn m6_a_queued_turn_carries_its_deadline() {
    let deadline = Instant::now() + QUEUE_DEADLINE;
    let state = TurnState::Queued {
        at: Instant::now(),
        deadline,
    };
    assert!(matches!(state, TurnState::Queued { deadline: d, .. } if d == deadline));
}

/// M8: a replica keeps the cards of its own, so a pool replica or an unplaced
/// one can be judged without a placement (S6, R3.6, R4.4).
///
/// Python: `_cards` (`serve/router.py` L388-399): "otherwise the union over
/// every pool replica of its own + encoder card".
#[test]
fn m8_a_replica_carries_its_own_cards() {
    let mut core = empty();
    let model = core.next_model();
    let replica = core.next_replica();
    let cards = Some(BTreeSet::from([0u32, 2u32]));
    core.replicas.insert(
        replica,
        Replica {
            model,
            state: ReplicaState::Cold,
            ram_need: Need::Unmeasured,
            size_bytes: None,
            cards: cards.clone(),
        },
    );
    assert_eq!(core.replicas.get(&replica).expect("the replica").cards, cards);
}

/// M2: a hold names its holder's process by its identity, so a pid that was
/// reused is not read as the same holder (R2.2 step 3, R2.7, 9d pid reuse).
#[test]
fn m2_a_hold_names_its_holder_by_identity() {
    let mut core = empty();
    let id = hold(&mut core, &[0], "alice", HoldState::Booked);
    let identity = PidIdentity {
        pid: 4242,
        start_time_ticks: 99,
    };
    core.holds.get_mut(&id).expect("the hold").pid = Some(identity);
    assert_eq!(
        core.holds.get(&id).expect("the hold").pid,
        Some(PidIdentity {
            pid: 4242,
            start_time_ticks: 99
        })
    );
}

/// M2: the events and effects the rules name but the interface did not have:
/// a holder's exit and liveness (R2.7, R2.2 step 6), a failed ledger write
/// (R4.4), the RAM re-read after an evict (R4.6 step 4) and the wake credit a
/// weights start carries (`docs/design.md` §4.2 #6).
#[test]
fn m2_the_missing_events_and_effects_exist() {
    let identity = PidIdentity {
        pid: 1,
        start_time_ticks: 2,
    };
    let exited = Event::HolderExited { identity };
    let liveness = Event::PidLiveness { identity, alive: true };
    let persist = Event::PersistFailed {
        reason: "no space left".to_string(),
    };
    let start = Effect::StartOp {
        op: OpId(1),
        replica: ReplicaId(1),
        kind: OpKind::Load,
        credit_mib: 8192,
    };
    let read = Effect::ReadRam;
    assert!(matches!(exited, Event::HolderExited { .. }));
    assert!(matches!(liveness, Event::PidLiveness { alive: true, .. }));
    assert!(matches!(persist, Event::PersistFailed { .. }));
    assert!(matches!(start, Effect::StartOp { credit_mib: 8192, .. }));
    assert!(matches!(read, Effect::ReadRam));
}

/// The generation a replica's state is at.
fn at(core: &Core, replica: ReplicaId) -> Generation {
    flowtilla_router::core::transitions::replica_generation(&core.replicas.get(&replica).expect("the replica").state)
        .expect("the replica is at a generation")
}

/// A turn granted to `replica` on `generation`, counted or not.
fn running(core: &mut Core, model: ModelId, replica: ReplicaId, generation: Generation, holds: bool) -> TurnId {
    let turn = core.next_turn();
    core.turns.insert(
        turn,
        Turn {
            model,
            kind: TurnKind::Request,
            holds,
            own_generation: holds,
            state: TurnState::Running { replica, generation },
            error: None,
            session: None,
            prefix: String::new(),
            live: None,
        },
    );
    turn
}

/// M9: a `queue` entry that is not a live queued turn — dangling, a duplicate,
/// or a turn that already left.
///
/// Python: adapted: `docs/design.md` §4.1 ("a stale completion is logged and
/// ignored"); the Python's queue holds `Turn` objects, so it cannot dangle.
#[test]
fn m9_a_dangling_queue_entry_is_a_violation() {
    let mut core = empty();
    core.queue.push_back(TurnId(9));
    assert_eq!(check(&core), Err(Violation::QueueEntry { turn: TurnId(9) }));
}

/// M9: the same turn queued twice.
///
/// Python: adapted: `docs/design.md` §4.1.
#[test]
fn m9_a_duplicate_queue_entry_is_a_violation() {
    let mut core = empty();
    let (model, _replica) = resident(&mut core, None);
    let turn = queued(&mut core, model, TurnKind::Request);
    core.queue.push_back(turn);
    assert_eq!(check(&core), Err(Violation::QueueEntry { turn }));
}

/// M9: a turn that already left is still in the queue.
///
/// Python: adapted: `docs/design.md` §4.1.
#[test]
fn m9_a_running_turn_in_the_queue_is_a_violation() {
    let mut core = empty();
    let (model, replica) = resident(&mut core, None);
    let generation = core.next_generation();
    let turn = running(&mut core, model, replica, generation, true);
    core.queue.push_back(turn);
    assert_eq!(check(&core), Err(Violation::QueueEntry { turn }));
}

/// M9: a turn whose state says it is queued but which is not in the queue: it
/// was never answered (`docs/design.md` §4.1, "every turn answered once").
#[test]
fn m9_a_queued_turn_that_is_not_in_the_queue_is_a_violation() {
    let mut core = empty();
    let (model, _replica) = resident(&mut core, None);
    queued(&mut core, model, TurnKind::Request);
    core.queue.clear();
    assert_eq!(check(&core), Err(Violation::QueuedTurnNotInQueue { turn: TurnId(1) }));
}

/// M9: `running` out of step with the turns that are granted and hold (T11).
#[test]
fn m9_a_running_count_out_of_step_is_a_violation() {
    let mut core = empty();
    let (model, replica) = resident(&mut core, None);
    let generation = at(&core, replica);
    running(&mut core, model, replica, generation, true);
    assert_eq!(
        check(&core),
        Err(Violation::RunningTotalMismatch { counted: 0, actual: 1 })
    );
}

/// M9: `running_by` out of step with the granted turns of one model (T11).
#[test]
fn m9_a_running_by_out_of_step_is_a_violation() {
    let mut core = empty();
    let (model, replica) = resident(&mut core, None);
    let generation = at(&core, replica);
    running(&mut core, model, replica, generation, true);
    core.running = 1;
    core.running_by.insert(model, 0);
    assert_eq!(
        check(&core),
        Err(Violation::RunningByMismatch {
            model,
            counted: 0,
            actual: 1
        })
    );
}

/// M9: `in_flight` out of step with the generation turns granted to one replica
/// (P2 step 5).
#[test]
fn m9_an_in_flight_out_of_step_is_a_violation() {
    let mut core = empty();
    let (model, replica) = resident(&mut core, None);
    let generation = at(&core, replica);
    running(&mut core, model, replica, generation, true);
    core.running = 1;
    core.running_by.insert(model, 1);
    core.in_flight.insert(replica, 0);
    assert_eq!(
        check(&core),
        Err(Violation::InFlightMismatch {
            replica,
            counted: 0,
            actual: 1
        })
    );
}

/// M9: the same model resident twice (T12).
#[test]
fn m9_a_duplicate_resident_is_a_violation() {
    let mut core = empty();
    let (model, _replica) = resident(&mut core, None);
    core.residents.push(model);
    assert_eq!(check(&core), Err(Violation::DuplicateResident { model }));
}

/// M9: a running turn on a replica that is not Resident, of any generation.
#[test]
fn m9_a_running_turn_on_a_parked_replica_is_a_violation() {
    let mut core = empty();
    let (model, replica) = resident(&mut core, None);
    let generation = core.next_generation();
    let turn = running(&mut core, model, replica, generation, true);
    core.replicas.get_mut(&replica).expect("the replica").state = ReplicaState::Parked {
        placement: None,
        generation,
        held_mib: 100,
    };
    assert_eq!(check(&core), Err(Violation::RunningTurnNotResident { turn, replica }));
}

/// M9: a running turn on a replica of another model.
#[test]
fn m9_a_running_turn_on_another_models_replica_is_a_violation() {
    let mut core = empty();
    let (model, _replica) = resident(&mut core, None);
    let other = core.next_model();
    let foreign = core.next_replica();
    let generation = core.next_generation();
    core.replicas.insert(
        foreign,
        Replica {
            model: other,
            state: ReplicaState::Resident {
                placement: None,
                generation,
                pid: Some(7),
                draining: None,
                drain_deadline: None,
            },
            ram_need: Need::Unmeasured,
            size_bytes: None,
            cards: None,
        },
    );
    let turn = running(&mut core, model, foreign, generation, true);
    assert_eq!(
        check(&core),
        Err(Violation::RunningTurnOnAnotherModel {
            turn,
            replica: foreign,
            model
        })
    );
}

/// M9: an op whose kind is not the one its replica's state is for.
#[test]
fn m9_an_op_kind_that_does_not_match_its_state_is_a_violation() {
    let mut core = empty();
    let (_model, replica) = resident(&mut core, None);
    let op = core.next_op();
    let generation = core.next_generation();
    core.replicas.get_mut(&replica).expect("the replica").state = ReplicaState::Loading {
        op,
        placement: None,
        generation,
        pid: None,
        kind: LoadKind::Weights,
    };
    core.ops.insert(
        op,
        Op {
            target: replica,
            kind: OpKind::Park,
            deadline: Instant::now(),
        },
    );
    assert_eq!(check(&core), Err(Violation::OpStateMismatch { op, replica }));
}

/// M9: an op that is not the one its replica's state carries.
#[test]
fn m9_an_op_that_is_not_the_one_its_state_carries_is_a_violation() {
    let mut core = empty();
    let (_model, replica) = resident(&mut core, None);
    let carried = core.next_op();
    let other = core.next_op();
    let generation = core.next_generation();
    core.replicas.get_mut(&replica).expect("the replica").state = ReplicaState::Loading {
        op: carried,
        placement: None,
        generation,
        pid: None,
        kind: LoadKind::Weights,
    };
    core.ops.insert(
        other,
        Op {
            target: replica,
            kind: OpKind::Load,
            deadline: Instant::now(),
        },
    );
    assert_eq!(check(&core), Err(Violation::OpStateMismatch { op: other, replica }));
}

/// M9: a model cache book for a replica that is not parked (R3.1, R3.4).
#[test]
fn m9_a_cache_entry_for_a_replica_that_is_not_parked_is_a_violation() {
    let mut core = empty();
    let (_model, replica) = resident(&mut core, None);
    core.cache.budget_mib = 1024;
    core.cache.entries.push((replica, 100));
    assert_eq!(check(&core), Err(Violation::CacheEntryNotParked { replica }));
}

/// M9: a parked replica with no book in the cache (R3.1).
#[test]
fn m9_a_parked_replica_with_no_cache_entry_is_a_violation() {
    let mut core = empty();
    let (_model, replica) = resident(&mut core, None);
    let generation = core.next_generation();
    core.cache.budget_mib = 1024;
    core.replicas.get_mut(&replica).expect("the replica").state = ReplicaState::Parked {
        placement: None,
        generation,
        held_mib: 100,
    };
    assert_eq!(check(&core), Err(Violation::ParkedWithoutCacheEntry { replica }));
}

/// M9: a swap whose target is neither a resident nor loading (S2).
#[test]
fn m9_a_swap_with_no_target_is_a_violation() {
    let mut core = empty();
    let model = core.next_model();
    core.swap = Some(Swap {
        op: None,
        target: model,
        from: None,
        olds: vec![],
        phase: SwapPhase::Loading,
        since: Instant::now(),
        waiting: 0,
        waking: Vec::new(),
    });
    assert_eq!(check(&core), Err(Violation::SwapTargetUnknown { target: model }));
}

/// M9: a pending reserve whose holds are all gone (R2.5).
#[test]
fn m9_a_pending_reserve_whose_holds_are_gone_is_a_violation() {
    let mut core = empty();
    let id = hold(&mut core, &[0], "alice", HoldState::Booked);
    let turn = core.holds.get(&id).expect("the hold").turn;
    core.pending.insert(
        turn,
        PendingReply {
            holds: vec![id],
            booked: Some(id),
            cards: vec![0],
            holder: "alice".to_string(),
            deadline: Instant::now(),
            stamped: vec![],
        },
    );
    core.holds.remove(&id);
    core.queue.clear();
    core.turns.get_mut(&turn).expect("the turn").state = TurnState::Left;
    assert_eq!(check(&core), Err(Violation::PendingHoldGone { turn }));
}

/// M9: I7 met by a deadline an hour in the past.
///
/// Python: adapted: `docs/design.md` §4.1 ("`Event::Tick` is the core's next
/// deadline"); a deadline in the past will never come.
#[test]
fn m9_a_stale_deadline_does_not_keep_the_queue_alive() {
    let mut core = empty();
    let (model, _replica) = resident(&mut core, None);
    queued(&mut core, model, TurnKind::Request);
    let stale = Instant::now() - Duration::from_secs(3600);
    core.next_deadline = Some(stale);
    assert_eq!(check(&core), Ok(()));
    assert_eq!(
        check_at(&core, Instant::now()),
        Err(Violation::StaleDeadline { deadline: stale })
    );
}

/// M10: I2 catches a booked hold that is in `residents`.
///
/// Python: `check_invariants` item 2 (`docs/design-rules-cards-ram.md` §6).
#[test]
fn m10_a_booked_hold_in_residents_is_a_violation() {
    let mut core = empty();
    let id = hold(&mut core, &[0], "alice", HoldState::Booked);
    let model = core.holds.get(&id).expect("the hold").model;
    core.residents.push(model);
    assert_eq!(
        check(&core),
        Err(Violation::HoldResidency {
            hold: id,
            state: HoldState::Booked,
            in_residents: true
        })
    );
}

/// M10: I4 is not applied to a booked hold: a pending reserve on a card a
/// resident stands on is the normal case, and the drain has not run yet.
///
/// Python: `check_invariants` item 4 names a RESIDENT hold only
/// (`docs/design-rules-cards-ram.md` §6).
#[test]
fn m10_a_booked_hold_on_a_residents_card_is_not_a_violation() {
    let mut core = empty();
    resident(&mut core, Some(BTreeSet::from([0u32])));
    hold(&mut core, &[0], "alice", HoldState::Booked);
    core.next_deadline = Some(Instant::now());
    assert_eq!(check(&core), Ok(()));
}

/// M10: I7 exempts a stopping server (F11).
///
/// Python: `check_invariants` item 7 (`docs/design-rules-cards-ram.md` §6).
#[test]
fn m10_a_stopping_server_with_a_queue_is_not_a_violation() {
    let mut core = empty();
    let (model, _replica) = resident(&mut core, None);
    queued(&mut core, model, TurnKind::Request);
    core.stopping = true;
    assert_eq!(check(&core), Ok(()));
}

/// M10: I7 is met by a swap under way, an unload under way or a live op.
///
/// Python: `check_invariants` item 7 (`docs/design-rules-cards-ram.md` §6).
#[test]
fn m10_a_queue_with_a_decision_under_way_is_not_a_violation() {
    let mut core = empty();
    let (model, replica) = resident(&mut core, None);
    queued(&mut core, model, TurnKind::Request);
    core.swap = Some(Swap {
        op: None,
        target: model,
        from: None,
        olds: vec![],
        phase: SwapPhase::Unloading,
        since: Instant::now(),
        waiting: 1,
        waking: Vec::new(),
    });
    assert_eq!(check(&core), Ok(()));
    core.swap = None;
    core.unloading = Some(model);
    assert_eq!(check(&core), Ok(()));
    core.unloading = None;
    let op = core.next_op();
    let generation = core.next_generation();
    core.replicas.get_mut(&replica).expect("the replica").state = ReplicaState::Loading {
        op,
        placement: None,
        generation,
        pid: None,
        kind: LoadKind::Weights,
    };
    core.ops.insert(
        op,
        Op {
            target: replica,
            kind: OpKind::Load,
            deadline: Instant::now(),
        },
    );
    assert_eq!(check(&core), Ok(()));
}

/// An old of a swap the model cache has parked (S7, R3.1, R3.2): its replica is
/// `Parked` with its book in the cache, and `handed` says whether the swap's
/// hand-back has already taken it out of `residents` - the state a swap with two
/// olds reaches between the first old's answered park and the second's.
fn parked_old(core: &mut Core, cards: Cards, handed: bool) -> (ModelId, ReplicaId) {
    let (model, replica) = resident(core, cards);
    core.cache.budget_mib = 40 * 1024;
    core.cache.entries.push((replica, 1000));
    core.replicas.get_mut(&replica).expect("the replica").state = ReplicaState::Parked {
        placement: None,
        generation: core.next_generation(),
        held_mib: 1000,
    };
    if handed {
        core.residents.retain(|kept| *kept != model);
    }
    (model, replica)
}

/// The swap's target while the olds end (S1 step 3): `claim_load` has marked its
/// replica loading with a `Load` op of its own and the model is in no `residents`
/// yet, which is what reads the swap's target as loading rather than
/// [`Violation::SwapTargetUnknown`].
fn claimed_target(core: &mut Core, cards: Cards) -> (ModelId, ReplicaId) {
    let (model, replica) = resident(core, cards);
    core.residents.retain(|kept| *kept != model);
    let op = core.next_op();
    core.replicas.get_mut(&replica).expect("the replica").state = ReplicaState::Loading {
        op,
        placement: None,
        generation: core.next_generation(),
        pid: None,
        kind: LoadKind::Weights,
    };
    core.ops.insert(
        op,
        Op {
            target: replica,
            kind: OpKind::Load,
            deadline: Instant::now(),
        },
    );
    (model, replica)
}

/// A swap `Unloading` on `olds` for `target`, the shape S2 opens one with.
fn unloading_swap(target: ModelId, olds: Vec<ModelId>) -> Swap {
    Swap {
        op: None,
        target,
        from: olds.first().copied(),
        olds,
        phase: SwapPhase::Unloading,
        since: Instant::now(),
        waiting: 1,
        waking: Vec::new(),
    }
}

/// Rust-only: a swap `Unloading` with no old left to end and no ending of one in
/// flight (S1 steps 5-7) - the two-olds wedge the review found with the model
/// cache on: the first old is parked and handed back, the second is parked and
/// still counted, and the worker pass has nothing left to open on either, so the
/// load of step 7 never starts and the turns behind the swap wait for ever.
///
/// The target's own claimed `Load` ops (S1 step 3) are no ending of an old, so
/// they do not keep the swap alive here.
#[test]
fn rust_a_swap_unloading_with_no_old_left_to_end_is_a_violation() {
    let mut core = empty();
    let (a, _a_replica) = parked_old(&mut core, Some(BTreeSet::from([0u32])), true);
    let (b, _b_replica) = parked_old(&mut core, Some(BTreeSet::from([1u32])), false);
    let (c, _c_replica) = claimed_target(&mut core, Some(BTreeSet::from([0u32, 1u32])));
    core.current = Some(b);
    core.swap = Some(unloading_swap(c, vec![a, b]));
    assert_eq!(check(&core), Err(Violation::SwapUnloadingIdle { target: c, old: a }));
}

/// Rust-only: the same swap while its second old still has an engine up (S1 step
/// 5): there is an ending to open on it, so the pass is not idle. An ending
/// already running on that old is the same answer - the pass is busy with it.
#[test]
fn rust_a_swap_unloading_while_an_old_is_still_up_is_not_a_violation() {
    let mut core = empty();
    let (a, _a_replica) = parked_old(&mut core, Some(BTreeSet::from([0u32])), true);
    let (b, b_replica) = resident(&mut core, Some(BTreeSet::from([1u32])));
    let (c, _c_replica) = claimed_target(&mut core, Some(BTreeSet::from([0u32, 1u32])));
    core.current = Some(b);
    core.swap = Some(unloading_swap(c, vec![a, b]));
    assert_eq!(check(&core), Ok(()));

    let op = core.next_op();
    core.replicas.get_mut(&b_replica).expect("the replica").state = ReplicaState::Unloading {
        op,
        placement: None,
        generation: core.next_generation(),
        pid: None,
    };
    core.ops.insert(
        op,
        Op {
            target: b_replica,
            kind: OpKind::Unload,
            deadline: Instant::now(),
        },
    );
    assert_eq!(check(&core), Ok(()));
}
