//! The router invariants and their checker (single source, `docs/plan.md` §3,
//! task I-A).
//!
//! The seven `check_invariants` items of `docs/design-rules-cards-ram.md` §6
//! and the Rust-only ones of `docs/design.md` §4.1. The checker runs after
//! every event in a debug or test build (`crate::core::dispatch`) and in
//! [`crate::driver::Driver::assert_invariants`].

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use crate::bounds::ROOM_READ_RETRIES;
use crate::core::state::Core;
use crate::core::transitions::{
    hold_is_terminal, op_matches, replica_carries_op, replica_generation, replica_op, replica_pid,
};
use crate::core::types::{
    Card, Cards, Generation, HoldId, HoldState, ModelId, OpId, ReplicaId, ReplicaState, Swap, SwapPhase, TurnId,
    TurnState,
};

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
    /// A turn that is not `Running` still carries a live entry (TG1b-2): the
    /// turn's own end (`on_leave`) takes it in the same step it frees the slot,
    /// so a stale entry would hold a slot no request runs in.
    LiveOnTurnNotRunning {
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
    /// A `queue` entry that is not a live queued turn: dangling, a duplicate,
    /// or a turn that already left (M9).
    QueueEntry {
        /// The turn.
        turn: TurnId,
    },
    /// A turn whose state says it is queued but which is not in the queue: it
    /// was never answered (`docs/design.md` §4.1, M9).
    QueuedTurnNotInQueue {
        /// The turn.
        turn: TurnId,
    },
    /// `running` is out of step with the granted turns that hold (T11, M9).
    RunningTotalMismatch {
        /// What the counter says.
        counted: u64,
        /// What the turns say.
        actual: u64,
    },
    /// `running_by` is out of step with the granted turns of one model (T11,
    /// M9).
    RunningByMismatch {
        /// The model.
        model: ModelId,
        /// What the counter says.
        counted: u64,
        /// What the turns say.
        actual: u64,
    },
    /// `in_flight` is out of step with the generation turns granted to one
    /// replica (P2 step 5, M9).
    InFlightMismatch {
        /// The replica.
        replica: ReplicaId,
        /// What the counter says.
        counted: u64,
        /// What the turns say.
        actual: u64,
    },
    /// The same model resident twice (T12, M9).
    DuplicateResident {
        /// The model.
        model: ModelId,
    },
    /// A running turn on a replica that is not Resident (M9).
    RunningTurnNotResident {
        /// The turn.
        turn: TurnId,
        /// The replica.
        replica: ReplicaId,
    },
    /// A running turn on a replica of another model (M9).
    RunningTurnOnAnotherModel {
        /// The turn.
        turn: TurnId,
        /// The replica it runs on.
        replica: ReplicaId,
        /// The model the turn waits for.
        model: ModelId,
    },
    /// A model cache book for a replica that is not parked (R3.1, M9).
    CacheEntryNotParked {
        /// The replica.
        replica: ReplicaId,
    },
    /// A parked replica with no book in the cache (R3.1, M9).
    ParkedWithoutCacheEntry {
        /// The replica.
        replica: ReplicaId,
    },
    /// A swap whose target is neither a resident nor loading (S2, M9).
    SwapTargetUnknown {
        /// The model the swap is for.
        target: ModelId,
    },
    /// A pending reserve whose holds are all gone (R2.5, M9).
    PendingHoldGone {
        /// The reserve's turn.
        turn: TurnId,
    },
    /// A deadline that has already passed: it will never come (`docs/design.md`
    /// §4.1, M9).
    StaleDeadline {
        /// The deadline.
        deadline: Instant,
    },
    /// A replica is being drained with no bound on the drain (M6).
    DrainWithoutDeadline {
        /// The replica.
        replica: ReplicaId,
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
    /// A `Resident` replica whose model is not in `residents` and no swap or op
    /// accounts for it: the round-1 orphan. The three failure paths that reached
    /// the failure owner without opening S1's exception path's graceful ends
    /// (`serve/router.py` L1515-1519: every replica that loaded gets
    /// `swap_out()`) left a loaded replica `Resident{pid}` while the model stood
    /// on no placement, was in no `residents`, and had no swap, no `current` and
    /// no op: the engine lived for ever and the model's next request stayed
    /// Queued behind a swap that could not open on a `Resident` replica the books
    /// did not count.
    OrphanResident {
        /// The replica whose engine is up.
        replica: ReplicaId,
        /// Its model, counted nowhere.
        model: ModelId,
    },
    /// A swap `Failing` with no op of its target in flight: its cleanup has
    /// nothing left to answer, so nothing will ever fold it and the worker makes
    /// no decision while it stands - a wedge (S1's exception path; the step-in
    /// review's HIGH, a pool whose first load failed before any replica loaded).
    FailingSwapIdle {
        /// The model the swap is for.
        target: ModelId,
    },
    /// A room hold waiting for its reading - its evict answered, the reading it
    /// asked for not arrived - with no bound on the wait (`RoomHold::read_deadline`
    /// gone) and its asks not spent: the read it waits for is one the actor bounds
    /// (`MACHINE_READ_WAIT`) and one it can lose without reporting, so a hold in
    /// this state holds its load for ever (M6, `docs/design.md` §3.1: every wait is
    /// bounded; rule R4.6 step 4's re-read, made bounded).
    RoomHoldWithoutDeadline {
        /// The replica whose weights load is held.
        replica: ReplicaId,
    },
    /// A room hold waiting for its reading with no `Tick` promised at the bound it
    /// carries: the wait is bounded, but nothing is woken to end it, so the load it
    /// holds stands for ever (M6, `docs/design.md` §3.1 - a bound nobody is woken
    /// for is not one). `crate::ram::room`'s `hold_reads` runs on every `Tick`
    /// whatever the swap under way, and both places that arm a bound (`room_ready`
    /// and `hold_reads`' re-ask) fold it into `Core::next_deadline` with a `min`,
    /// which is what keeps the actor's timer coming to it; what must not stand is a
    /// hold whose bound is later than the core's next deadline, or none at all.
    ///
    /// Task A11's second half: a room hold left behind by a swap that ended is not
    /// a wait the sweep ignores, because the wait it carries is armed whatever the
    /// swap. The hold itself is the failure owner's to end (`schedule::fail`'s
    /// `release`, which takes back the room hold of the target it releases), and a
    /// hold no load stands under any more is spent on the next room check -
    /// `check_load` takes back a hold of another replica and `room_ready` one whose
    /// replica is no longer coming up with weights.
    RoomHoldWaitUnarmed {
        /// The replica whose weights load is held.
        replica: ReplicaId,
        /// The bound the hold carries, which no `Tick` is promised at.
        deadline: Instant,
    },
    /// A swap `Unloading` with no old left to end and no ending of one in flight:
    /// the worker pass has nothing to hand back and nothing to open, so the load
    /// of step 7 never starts, the swap never leaves the books and the turns
    /// behind it wait for ever - a wedge (S1 steps 5-7; the two-olds review's
    /// HIGH, a swap with two olds and the model cache on).
    ///
    /// The pass moves a swap on only through an old it can end
    /// ([`engine_up`]) or an old that is already out, so an `Unloading` swap
    /// whose every old is parked or down with no op in flight is one the pass has
    /// nothing left to do with.
    SwapUnloadingIdle {
        /// The model the swap is for.
        target: ModelId,
        /// The first old it is stuck on.
        old: ModelId,
    },
}

/// The cards a resident stands on, as the invariant reads them: the active
/// placement's where the model has placements, and - a model without them (a
/// pool, an unplaced model) - the union of every replica's own cards, `None`
/// where any of them is unknown (S6: unknown cards conflict with everything).
///
/// Python: `_cards` (`serve/router.py` L388-399): the placement it is on or
/// would load on; a model without placements, every replica's own and its image
/// encoders'. The union is what lets I4 see a pool's or an unplaced model's
/// cards at all (the review's M2): reading only `Model::active` left one
/// contributing the empty set, so a pool replica on a resident hold's card went
/// unflagged.
fn resident_cards(core: &Core, model: ModelId) -> Cards {
    let entry = core.models.get(&model)?;
    if !entry.placements.is_empty() {
        return entry
            .active
            .and_then(|placement| core.placements.get(&placement).and_then(|p| p.cards.clone()));
    }
    let mut union = BTreeSet::new();
    for replica in &entry.replicas {
        let own = core.replicas.get(replica).and_then(|r| r.cards.clone())?;
        union.extend(own);
    }
    Some(union)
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
    let mut seen_resident: BTreeSet<ModelId> = BTreeSet::new();
    for resident in &core.residents {
        if !seen_resident.insert(*resident) {
            return Err(Violation::DuplicateResident { model: *resident });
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
        let ok = match core.replicas.get(&record.target) {
            None => false,
            Some(replica) => match replica_op(&replica.state) {
                Some(carried) => carried == *op && op_matches(&replica.state, record.kind),
                None => op_matches(&replica.state, record.kind),
            },
        };
        if !ok {
            return Err(Violation::OpStateMismatch {
                op: *op,
                replica: record.target,
            });
        }
    }
    for (replica_id, replica) in &core.replicas {
        if let ReplicaState::Resident {
            draining: Some(_),
            drain_deadline: None,
            ..
        } = &replica.state
        {
            return Err(Violation::DrainWithoutDeadline { replica: *replica_id });
        }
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
        if turn.live.is_some() && !matches!(turn.state, TurnState::Running { .. }) {
            return Err(Violation::LiveOnTurnNotRunning { turn: *turn_id });
        }
        if let TurnState::Running { replica, generation } = &turn.state {
            let state = core.replicas.get(replica).map(|r| &r.state);
            if !matches!(state, Some(ReplicaState::Resident { .. })) {
                return Err(Violation::RunningTurnNotResident {
                    turn: *turn_id,
                    replica: *replica,
                });
            }
            let owner = core.replicas.get(replica).map(|r| r.model);
            if owner.is_none_or(|owner| owner != turn.model) {
                return Err(Violation::RunningTurnOnAnotherModel {
                    turn: *turn_id,
                    replica: *replica,
                    model: turn.model,
                });
            }
            let at = state.and_then(replica_generation);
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

/// The queue: every entry a live queued turn, and every queued turn in it.
fn check_queue(core: &Core) -> Result<(), Violation> {
    let mut seen: BTreeSet<TurnId> = BTreeSet::new();
    for turn in &core.queue {
        let live = match core.turns.get(turn) {
            None => false,
            Some(entry) => matches!(entry.state, TurnState::Queued { .. }),
        };
        if !live || !seen.insert(*turn) {
            return Err(Violation::QueueEntry { turn: *turn });
        }
    }
    for (turn, entry) in &core.turns {
        if matches!(entry.state, TurnState::Queued { .. }) && !core.queue.contains(turn) {
            return Err(Violation::QueuedTurnNotInQueue { turn: *turn });
        }
    }
    Ok(())
}

/// The counters against the turns that are granted (T7, T11, P2).
fn check_counters(core: &Core) -> Result<(), Violation> {
    let mut total: u64 = 0;
    let mut by: BTreeMap<ModelId, u64> = BTreeMap::new();
    let mut flight: BTreeMap<ReplicaId, u64> = BTreeMap::new();
    for turn in core.turns.values() {
        if let TurnState::Running { replica, .. } = &turn.state {
            if turn.holds {
                total += 1;
                *by.entry(turn.model).or_insert(0) += 1;
            }
            if turn.own_generation {
                *flight.entry(*replica).or_insert(0) += 1;
            }
        }
    }
    if core.running != total {
        return Err(Violation::RunningTotalMismatch {
            counted: core.running,
            actual: total,
        });
    }
    let mut models: BTreeSet<ModelId> = by.keys().copied().collect();
    models.extend(core.running_by.keys());
    for model in models {
        let counted = core.running_by.get(&model).copied().unwrap_or(0);
        let actual = by.get(&model).copied().unwrap_or(0);
        if counted != actual {
            return Err(Violation::RunningByMismatch { model, counted, actual });
        }
    }
    let mut replicas: BTreeSet<ReplicaId> = flight.keys().copied().collect();
    replicas.extend(core.in_flight.keys());
    for replica in replicas {
        let counted = core.in_flight.get(&replica).copied().unwrap_or(0);
        let actual = flight.get(&replica).copied().unwrap_or(0);
        if counted != actual {
            return Err(Violation::InFlightMismatch {
                replica,
                counted,
                actual,
            });
        }
    }
    Ok(())
}

/// The model cache's books against the replicas they name (R3.1, R3.4).
fn check_cache(core: &Core) -> Result<(), Violation> {
    if core.cache.budget_mib == 0 {
        return Ok(());
    }
    for (replica, _mib) in &core.cache.entries {
        let parked = matches!(
            core.replicas.get(replica).map(|r| &r.state),
            Some(ReplicaState::Parked { .. })
        );
        if !parked {
            return Err(Violation::CacheEntryNotParked { replica: *replica });
        }
    }
    for (replica, entry) in &core.replicas {
        let parked = matches!(entry.state, ReplicaState::Parked { .. });
        let booked = core.cache.entries.iter().any(|(r, _)| r == replica);
        if parked && !booked {
            return Err(Violation::ParkedWithoutCacheEntry { replica: *replica });
        }
    }
    Ok(())
}

/// The room hold's wait for its reading, bounded and armed (rule R4.6 step 4's
/// re-read, M6: every wait is bounded, `docs/design.md` §3.1).
///
/// A hold whose evict has answered waits for the reading its `ReadRam` asked for;
/// the read is one the actor bounds and can lose without reporting, so the hold
/// carries the bound of that wait (`RoomHold::read_deadline`) or its asks are
/// spent and the check decides on the figure it has (`crate::ram::room`'s
/// `hold_reads`). A hold waiting with neither is the unbounded wait the rule
/// forbids. A hold whose evict has not answered waits on the op table, whose
/// deadlines the sweep bounds, and carries no reading wait of its own.
///
/// The bound is also *armed* (`RoomHoldWaitUnarmed`, task A11's second half): the
/// `Tick` that `hold_reads` runs on is what ends the wait, so a hold whose bound is
/// later than `Core::next_deadline` - or with none promised - is a wait nothing is
/// woken for, whatever the swap under way.
fn check_room(core: &Core) -> Result<(), Violation> {
    let Some(hold) = core.room.as_ref() else {
        return Ok(());
    };
    // The wait is armed: the bound the hold carries is one the actor's timer comes
    // to, so `hold_reads` - which runs on every `Tick` whatever the swap under way -
    // is what ends it. A bound later than the core's next deadline, or no deadline
    // at all, is a wait nothing is woken for (task A11's second half).
    if let Some(deadline) = hold.read_deadline {
        if core.next_deadline.is_none_or(|next| next > deadline) {
            return Err(Violation::RoomHoldWaitUnarmed {
                replica: hold.replica,
                deadline,
            });
        }
    }
    if hold.evict.is_some() {
        return Ok(());
    }
    // Waiting: the reading the hold asked for has not arrived - the figure the
    // core holds is the one the hold took as the figure it has.
    let waiting = core.snapshot.as_ref().is_some_and(|(_, at)| Some(*at) == hold.at);
    if waiting && hold.read_deadline.is_none() && hold.reads < ROOM_READ_RETRIES {
        return Err(Violation::RoomHoldWithoutDeadline { replica: hold.replica });
    }
    Ok(())
}

/// The swap and the pending reserves against what is still standing (S2, R2.5),
/// and the swap against the work still to be done on it (S1 steps 5-7).
fn check_swap_and_pending(core: &Core) -> Result<(), Violation> {
    if let Some(swap) = &core.swap {
        // A swap that is failing is in its cleanup, and its target need not be
        // standing any more: that is why it failed. The error it carries is what
        // F1 fails the batch with once the cleanup is done (S1's exception path,
        // `serve/router.py` L1497-1523; M7), so the swap stays on the books
        // until then. What must still stand is a swap that is running.
        if !matches!(swap.phase, SwapPhase::Failing { .. }) {
            let resident = core.residents.contains(&swap.target);
            let loading = core
                .replicas
                .values()
                .any(|replica| replica.model == swap.target && replica_carries_op(&replica.state));
            if !resident && !loading {
                return Err(Violation::SwapTargetUnknown { target: swap.target });
            }
        } else if !core.ops.values().any(|op| {
            core.replicas
                .get(&op.target)
                .is_some_and(|replica| replica.model == swap.target)
        }) {
            // A failing swap is held only by its cleanup's ops: with none in
            // flight nothing will fold it.
            return Err(Violation::FailingSwapIdle { target: swap.target });
        }
        if swap.phase == SwapPhase::Unloading && unending_idle(core, swap) {
            return Err(Violation::SwapUnloadingIdle {
                target: swap.target,
                old: swap.olds.first().copied().unwrap_or(swap.target),
            });
        }
    }
    for (turn, pending) in &core.pending {
        // A waiting placed reserve has booked nothing yet (P6.10 slice 1).
        let waiting_place = core.pending_places.iter().any(|place| place.place.turn == *turn);
        let missing_hold = if pending.holds.is_empty() {
            !waiting_place
        } else {
            !pending.holds.iter().any(|id| core.holds.contains_key(id))
        };
        if missing_hold {
            return Err(Violation::PendingHoldGone { turn: *turn });
        }
    }
    Ok(())
}

/// Whether a swap `Unloading` has nothing left to be moved on by: an old of it
/// still in [`engine_up`] is one the pass can still end, and an op of one of its
/// olds is an ending already running, whose answer is what moves the swap on.
///
/// With neither, S1 steps 5-7 have no next step: the pass hands back no old, opens
/// no ending and flips no phase, and the swap's own turns wait behind it for ever.
/// The reading is deliberately conservative - a replica in a state that is neither
/// down nor parked (`Stuck`, `Exiting`, `Killing`, asleep, an op in flight) still
/// counts as an old with an ending to come, so only a swap whose every old is
/// parked in the cache or down is refused.
fn unending_idle(core: &Core, swap: &Swap) -> bool {
    !swap.olds.is_empty()
        && !core.ops.values().any(|op| {
            core.replicas
                .get(&op.target)
                .is_some_and(|replica| swap.olds.contains(&replica.model))
        })
        && swap.olds.iter().all(|old| !engine_up(core, *old))
}

/// Whether `model` has an engine the swap can still end: one of its replicas is in
/// a state that is neither down (`Cold`) nor already parked in the cache.
///
/// This is `crate::schedule::pool::next_up`'s reading, which this file cannot
/// reach (`tools/router-layers.toml`: `core::invariants` depends on `core` and
/// `bounds` only), so the match is written out here. An unknown model reads as
/// nothing up, exactly as `next_up` reads an empty replica list.
fn engine_up(core: &Core, model: ModelId) -> bool {
    core.models.get(&model).is_some_and(|entry| {
        entry.replicas.iter().any(|replica| {
            !matches!(
                core.replicas.get(replica).map(|running| &running.state),
                None | Some(ReplicaState::Cold | ReplicaState::Parked { .. })
            )
        })
    })
}

/// A `Resident` replica's model belongs to `residents`, unless a swap or an op
/// accounts for it (the round-1 orphan, [`Violation::OrphanResident`]). The check
/// reads every model, whether it stands on one engine or several: a single
/// engine reaches `Resident` only through a load that counts its model (T13 step
/// 9) or a state that keeps it counted, exactly like a pool's replica, so it has
/// no reading of its own.
///
/// The two allowances, and why:
///
/// - a swap under way for the model: a pool's replicas load one at a time (S1
///   step 7) and the model joins `residents` only with the last one's answer
///   (T13 step 9), so a replica that loaded mid-load is `Resident` while its
///   model is not yet counted - the swap's record is what counts it meanwhile;
/// - an op any of the model's replicas carries: a load or an ending in flight
///   moves the model's books with its answer, so the model's place is being made
///   or taken while the op runs.
///
/// Every other way a replica reaches `Resident` keeps its model counted: a
/// finished load settles the model (`swap::settle_resident`), a cleanup that could
/// not end an engine keeps it counted once at the end of `residents`
/// (`schedule::cleanup_answered`), and an ending that failed puts an old back to
/// the resident it is while the old is still in `residents` (`fail::unended`).
fn check_resident_accounting(core: &Core) -> Result<(), Violation> {
    for (replica, entry) in &core.replicas {
        if !matches!(entry.state, ReplicaState::Resident { .. }) {
            continue;
        }
        let model = entry.model;
        if core.residents.contains(&model) {
            continue;
        }
        if core.swap.as_ref().is_some_and(|swap| swap.target == model) {
            continue;
        }
        if core
            .replicas
            .values()
            .any(|other| other.model == model && replica_carries_op(&other.state))
        {
            continue;
        }
        return Err(Violation::OrphanResident {
            replica: *replica,
            model,
        });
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
    check_queue(core)?;
    check_scheduling(core)?;
    check_cache(core)?;
    check_room(core)?;
    check_ops(core)?;
    check_turns_and_pids(core)?;
    check_counters(core)?;
    check_swap_and_pending(core)?;
    check_resident_accounting(core)?;
    Ok(())
}

/// The invariants that need the clock: a deadline that has already passed will
/// never come, so it does not keep the queue alive (`docs/design.md` §4.1, M9).
///
/// # Errors
///
/// The first [`Violation`] found.
pub fn check_deadlines(core: &Core, now: Instant) -> Result<(), Violation> {
    let deciding = core.swap.is_some()
        || core.unloading.is_some()
        || core.sleep.op.is_some()
        || !core.ops.is_empty()
        || core.stopping;
    if core.queue.is_empty() || deciding {
        return Ok(());
    }
    if let Some(deadline) = core.next_deadline {
        if deadline < now {
            return Err(Violation::StaleDeadline { deadline });
        }
    }
    Ok(())
}

/// [`check`] plus the invariants that need the clock. This is what
/// [`crate::core::dispatch`] and [`crate::driver::Driver`] run.
///
/// # Errors
///
/// The first [`Violation`] found.
pub fn check_at(core: &Core, now: Instant) -> Result<(), Violation> {
    check_deadlines(core, now)?;
    check(core)
}
