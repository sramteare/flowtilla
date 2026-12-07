//! The router invariants and their checker (single source, `docs/plan.md` §3,
//! task I-A).
//!
//! The seven `check_invariants` items of `docs/design-rules-cards-ram.md` §6
//! and the Rust-only ones of `docs/design.md` §4.1. The checker runs after
//! every event in a debug or test build (`crate::core::dispatch`) and in
//! [`crate::driver::Driver::assert_invariants`].

use std::collections::BTreeMap;

use crate::core::state::Core;
use crate::core::transitions::{hold_is_terminal, replica_carries_op, replica_generation, replica_op, replica_pid};
use crate::core::types::{Card, Cards, Generation, HoldId, HoldState, ModelId, OpId, ReplicaId, TurnId, TurnState};

/// What broke (design.md §4.1: each invariant names itself).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Violation {
    /// I1: a hold in `Core::holds` reached a terminal state and was not removed.
    ///
    /// Python: `check_invariants` item 1 (`docs/design-rules-cards-ram.md` §6).
    TerminalHold {
        /// The hold.
        hold: HoldId,
        /// The state it should have left.
        state: HoldState,
    },
    /// I1's second half as Rust can read it: a resident no model and no live
    /// hold accounts for.
    ///
    /// Python: `check_invariants` item 1; a terminal hold leaves `holds`,
    /// `residents` and the queue in one step (R2.1), so what is left behind is
    /// a resident nothing accounts for.
    StrayResident {
        /// The resident.
        resident: ModelId,
    },
    /// I1's second half as Rust can read it: a queued turn no model and no live
    /// hold accounts for.
    ///
    /// Python: `check_invariants` item 1.
    StrayTurn {
        /// The turn.
        turn: TurnId,
    },
    /// I2: a hold's state and its place in `residents` disagree.
    ///
    /// Python: `check_invariants` item 2.
    HoldResidency {
        /// The hold.
        hold: HoldId,
        /// The state it is in.
        state: HoldState,
        /// Whether it is in `residents`.
        in_residents: bool,
    },
    /// I2: a booked hold's preload turn is not in the queue.
    ///
    /// Python: `check_invariants` item 2.
    HoldTurnNotQueued {
        /// The hold.
        hold: HoldId,
    },
    /// I3: two live holds stand for one card.
    ///
    /// Python: `check_invariants` item 3.
    CardStoodForTwice {
        /// The card both stand for.
        card: Card,
        /// The hold that stood for it first.
        first: HoldId,
        /// The hold that stood for it again.
        second: HoldId,
    },
    /// I4: a non-hold resident shares a card with a resident hold.
    ///
    /// Python: `check_invariants` item 4.
    ResidentOnHeldCard {
        /// The resident.
        resident: ModelId,
        /// The hold standing for the card.
        hold: HoldId,
        /// The card they share.
        card: Card,
    },
    /// I5: a model has a choice but no queued or running turn and is not loading.
    ///
    /// Python: `check_invariants` item 5.
    ChoiceWithoutWork {
        /// The model.
        model: ModelId,
    },
    /// I6: `current` names a model that is not a resident.
    ///
    /// Python: `check_invariants` item 6, `serve/router.py` L1669.
    CurrentNotResident {
        /// The model.
        current: ModelId,
    },
    /// I7: the queue is not empty and nothing is under way to decide it.
    ///
    /// Python: `check_invariants` item 7; in Rust "the worker is alive" is "a
    /// decision is under way or an op with a deadline is running"
    /// (design.md §4.1).
    QueueWithoutWorker,
    /// One replica has two live ops (design.md §4.1).
    TwoLiveOps {
        /// The replica.
        replica: ReplicaId,
        /// The first op.
        first: OpId,
        /// The second.
        second: OpId,
    },
    /// A live op is not the one its replica's state carries (design.md §4.1).
    OpStateMismatch {
        /// The op.
        op: OpId,
        /// The replica it names.
        replica: ReplicaId,
    },
    /// A state that carries an op has no registered deadline (design.md §4.1).
    OpDeadlineMissing {
        /// The op its state names.
        op: OpId,
        /// The replica.
        replica: ReplicaId,
    },
    /// A running turn is on a generation its replica has left (design.md §4.1).
    StaleGeneration {
        /// The turn.
        turn: TurnId,
        /// The replica it runs on.
        replica: ReplicaId,
        /// The generation it was granted on.
        turn_generation: Generation,
        /// The generation the replica is at.
        replica_generation: Generation,
    },
    /// Two replicas claim one pid (design.md §4.1).
    DuplicatePid {
        /// The pid.
        pid: u32,
        /// The replica that claims it first.
        first: ReplicaId,
        /// The replica that claims it again.
        second: ReplicaId,
    },
}

/// The cards a resident stands on, as the invariant reads them: the active
/// placement's, `None` where there is none.
///
/// Python: `_cards` (`serve/router.py` L388-399); the full reading, with the
/// union over a pool's replicas, is task 7a's.
fn resident_cards(core: &Core, model: ModelId) -> Cards {
    match core.models.get(&model).and_then(|entry| entry.active) {
        None => None,
        Some(placement) => core.placements.get(&placement).and_then(|p| p.cards.clone()),
    }
}

/// True where a model has work in hand: a queued or a running turn, or a
/// replica with an op under way (I5).
fn has_work(core: &Core, model: ModelId) -> bool {
    core.turns
        .values()
        .any(|turn| turn.model == model && matches!(turn.state, TurnState::Queued { .. } | TurnState::Running { .. }))
        || core
            .replicas
            .values()
            .any(|replica| replica.model == model && replica_carries_op(&replica.state))
}

/// True where a model id is one the core knows: a model, or the stand-in of a
/// live hold (H1, R2.1).
fn accounted_for(core: &Core, model: ModelId) -> bool {
    core.models.contains_key(&model) || core.holds.values().any(|hold| hold.model == model)
}

/// I1 to I4: everything about the holds.
fn check_holds(core: &Core) -> Result<(), Violation> {
    for (id, hold) in &core.holds {
        if hold_is_terminal(&hold.state) {
            return Err(Violation::TerminalHold {
                hold: *id,
                state: hold.state.clone(),
            });
        }
    }
    for resident in &core.residents {
        if !accounted_for(core, *resident) {
            return Err(Violation::StrayResident { resident: *resident });
        }
    }
    for (turn_id, turn) in &core.turns {
        if core.queue.contains(turn_id) && !accounted_for(core, turn.model) {
            return Err(Violation::StrayTurn { turn: *turn_id });
        }
    }
    for (id, hold) in &core.holds {
        let in_residents = core.residents.contains(&hold.model);
        match &hold.state {
            HoldState::Resident if !in_residents => {
                return Err(Violation::HoldResidency {
                    hold: *id,
                    state: HoldState::Resident,
                    in_residents: false,
                });
            }
            HoldState::Booked | HoldState::Draining if in_residents => {
                return Err(Violation::HoldResidency {
                    hold: *id,
                    state: hold.state.clone(),
                    in_residents: true,
                });
            }
            HoldState::Booked if !core.queue.contains(&hold.turn) => {
                return Err(Violation::HoldTurnNotQueued { hold: *id });
            }
            HoldState::Resident
            | HoldState::Booked
            | HoldState::Draining
            | HoldState::Released
            | HoldState::Reaped
            | HoldState::Failed { .. } => {}
        }
    }
    let mut stood_for: BTreeMap<Card, HoldId> = BTreeMap::new();
    for (id, hold) in &core.holds {
        for card in &hold.cards {
            if let Some(first) = stood_for.get(card) {
                return Err(Violation::CardStoodForTwice {
                    card: *card,
                    first: *first,
                    second: *id,
                });
            }
            stood_for.insert(*card, *id);
        }
    }
    for (id, hold) in &core.holds {
        if hold.state != HoldState::Resident {
            continue;
        }
        for resident in &core.residents {
            if core.holds.values().any(|other| other.model == *resident) {
                continue;
            }
            let cards = resident_cards(core, *resident).unwrap_or_default();
            if let Some(card) = cards.intersection(&hold.cards).next() {
                return Err(Violation::ResidentOnHeldCard {
                    resident: *resident,
                    hold: *id,
                    card: *card,
                });
            }
        }
    }
    Ok(())
}

/// I5 to I7: the choice, `current` and the queue.
fn check_scheduling(core: &Core) -> Result<(), Violation> {
    for model in core.choice.keys() {
        if !has_work(core, *model) {
            return Err(Violation::ChoiceWithoutWork { model: *model });
        }
    }
    if let Some(current) = core.current {
        if !core.residents.contains(&current) {
            return Err(Violation::CurrentNotResident { current });
        }
    }
    let deciding = core.swap.is_some()
        || core.unloading.is_some()
        || core.sleep.op.is_some()
        || !core.ops.is_empty()
        || core.next_deadline.is_some();
    if !core.queue.is_empty() && !core.stopping && !deciding {
        return Err(Violation::QueueWithoutWorker);
    }
    Ok(())
}

/// The Rust-only op rules.
fn check_ops(core: &Core) -> Result<(), Violation> {
    let mut by_replica: BTreeMap<ReplicaId, Vec<OpId>> = BTreeMap::new();
    for (op, record) in &core.ops {
        by_replica.entry(record.target).or_default().push(*op);
    }
    for (replica, ops) in &by_replica {
        if let [first, second, ..] = ops.as_slice() {
            return Err(Violation::TwoLiveOps {
                replica: *replica,
                first: *first,
                second: *second,
            });
        }
    }
    for (op, record) in &core.ops {
        let carries = core
            .replicas
            .get(&record.target)
            .and_then(|replica| replica_op(&replica.state));
        if carries.is_none_or(|carried| carried != *op) {
            return Err(Violation::OpStateMismatch {
                op: *op,
                replica: record.target,
            });
        }
    }
    for (replica_id, replica) in &core.replicas {
        if let Some(op) = replica_op(&replica.state) {
            if !core.ops.contains_key(&op) {
                return Err(Violation::OpDeadlineMissing {
                    op,
                    replica: *replica_id,
                });
            }
        }
    }
    Ok(())
}

/// The Rust-only turn and pid rules.
fn check_turns_and_pids(core: &Core) -> Result<(), Violation> {
    for (turn_id, turn) in &core.turns {
        if let TurnState::Running { replica, generation } = &turn.state {
            let at = core.replicas.get(replica).and_then(|r| replica_generation(&r.state));
            if at.is_none_or(|at| at != *generation) {
                return Err(Violation::StaleGeneration {
                    turn: *turn_id,
                    replica: *replica,
                    turn_generation: *generation,
                    replica_generation: at.unwrap_or_default(),
                });
            }
        }
    }
    let mut pids: BTreeMap<u32, ReplicaId> = BTreeMap::new();
    for (replica_id, replica) in &core.replicas {
        if let Some(pid) = replica_pid(&replica.state) {
            if let Some(first) = pids.get(&pid) {
                return Err(Violation::DuplicatePid {
                    pid,
                    first: *first,
                    second: *replica_id,
                });
            }
            pids.insert(pid, *replica_id);
        }
    }
    Ok(())
}

/// Every invariant, in the order the rules list them.
///
/// # Errors
///
/// The first [`Violation`] found, naming the invariant it breaks.
pub fn check(core: &Core) -> Result<(), Violation> {
    check_holds(core)?;
    check_scheduling(core)?;
    check_ops(core)?;
    check_turns_and_pids(core)?;
    Ok(())
}
