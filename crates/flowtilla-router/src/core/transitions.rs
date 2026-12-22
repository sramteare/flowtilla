//! The state transition tables (replica, turn, hold) (single source,
//! `docs/plan.md` §3).
//!
//! A hold's states and the moves between them are the Python's (`serve/router.py`
//! L49-56); the replica table says which states carry a live op and what each
//! carries, so the invariants and the feature modules read one source.

use std::collections::BTreeSet;

use crate::core::state::Core;
use crate::core::types::{
    Effect, Generation, HoldState, ModelId, OpId, OpKind, PlacementId, ReplicaId, ReplicaState, TurnState,
};

/// True where a hold is in one of the three terminal states (R2.1).
///
/// Python: `_hold_to` (`serve/router.py` L1097-1123): a move out of a terminal
/// state is a no-op, the first terminal wins.
#[must_use]
pub fn hold_is_terminal(state: &HoldState) -> bool {
    matches!(
        state,
        HoldState::Released | HoldState::Reaped | HoldState::Failed { .. }
    )
}

/// True where `from -> to` is one of the moves the Python allows (R2.1).
///
/// Python: `_HOLD_ALLOWED`, `serve/router.py` L52-56; any other move raises an
/// `AssertionError` (pinned by
/// `CC:tr::CardHoldReview::test_an_illegal_hold_move_asserts`).
#[must_use]
pub fn hold_move_allowed(from: &HoldState, to: &HoldState) -> bool {
    if hold_is_terminal(from) {
        return false;
    }
    match from {
        HoldState::Booked => matches!(
            to,
            HoldState::Draining | HoldState::Released | HoldState::Reaped | HoldState::Failed { .. }
        ),
        HoldState::Draining => matches!(
            to,
            HoldState::Resident | HoldState::Released | HoldState::Reaped | HoldState::Failed { .. }
        ),
        HoldState::Resident => matches!(to, HoldState::Released | HoldState::Reaped),
        HoldState::Released | HoldState::Reaped | HoldState::Failed { .. } => false,
    }
}

/// True where a turn has ended for good (T1: `waiting, granted, failed, left` -
/// `failed` and `left` are the terminal pair).
///
/// It lives beside [`hold_is_terminal`] because the two are the one question
/// each book's terminal states ask. The queue and the running totals never read
/// a terminal turn, and the worker pass reads it to reclaim the books: an ended
/// turn leaves [`Core::turns`](crate::core::state::Core::turns) together with
/// its tombstone once the tombstone's bound has run out (review A1-1: the
/// Python keeps a Turn only in the queue and the handler's local variable, so
/// an ended turn is garbage), and a `Queued` or a `Running` turn is never
/// removed.
#[must_use]
pub fn turn_is_terminal(state: &TurnState) -> bool {
    matches!(state, TurnState::Failed | TurnState::Left)
}

/// The op a replica's state carries, or `None` where it carries none.
///
/// Python: adapted: `Service.loading` and the engine flags (`serve/service.py`);
/// design.md §4.1 asks for one live op per replica.
#[must_use]
pub fn replica_op(state: &ReplicaState) -> Option<OpId> {
    match state {
        ReplicaState::Cold
        | ReplicaState::Resident { .. }
        | ReplicaState::Parked { .. }
        | ReplicaState::Asleep { .. }
        | ReplicaState::Exiting { .. }
        | ReplicaState::Killing { .. }
        | ReplicaState::Stuck { .. } => None,
        ReplicaState::Loading { op, .. }
        | ReplicaState::Waking { op, .. }
        | ReplicaState::Parking { op, .. }
        | ReplicaState::Sleeping { op, .. }
        | ReplicaState::Unloading { op, .. } => Some(*op),
    }
}

/// True where a replica's state carries a live op.
#[must_use]
pub fn replica_carries_op(state: &ReplicaState) -> bool {
    replica_op(state).is_some()
}

/// Whether a turn still runs on `replica` (A4's running-turn read): every kind
/// of turn counts.
///
/// The running total is not the whole of it: a preload or a `/v1/load` turn
/// holds nothing (T1, F8/F9), so `Core::running` and `Core::running_by` count it
/// nowhere, yet it runs on its engine - the deviation design.md §8 records from
/// the Python, where a granted preload does no engine work at all
/// (`docs/design-rules-scheduling.md`:23, `serve/router.py` L728, L1005). At
/// Core level the running turn *is* the model's fifo, which every ending waits
/// on: `swap_out` and `evict` take it and wait (`Service._take_turn`,
/// `serve/service.py` L710-716, taken at L738 and L784) and `park` answers busy
/// while it is held (`Service.sleep` L846-847). Ending the engine under a
/// running turn takes the replica out of `Resident` and leaves the turn
/// unresident - the invariant `RunningTurnNotResident`.
///
/// It is the read behind [`may_end`]; the four copies of it (the swap gate's and
/// the co-resident gate's and `/v1/unload`'s `schedule::runs_a_turn`, the idle
/// sleep's `sleep::check::idle_blocked` and the drain's `holds::drain::running_on`)
/// were the four fixes of 2026-12-07 (5facd14, 73201b4, 9480cd4, a8b67e3) and
/// plan §6 closing task A4 folds them into this one gate.
fn turn_runs_on(core: &Core, replica: ReplicaId) -> bool {
    core.turns
        .values()
        .any(|entry| matches!(&entry.state, TurnState::Running { replica: at, .. } if *at == replica))
}

/// Whether `replica` may be ended now (A4's one gate, design.md §8): no turn
/// runs on it - a granted preload or `/v1/load` turn included, which the running
/// totals count nowhere - and no op stands on it.
///
/// Every path that ends, parks, sleeps, unloads or evicts an engine asks this:
/// the swap gate and the co-resident gate (S5, T13 steps 5d and 7), `/v1/unload`
/// (F10), the idle sleep and idle unload (F10), and the hold drain (R2.4 step 2,
/// whose `ending` is this read over the old's replicas). The op half is M9's one
/// live op per replica: an ending opened over an op already standing on the
/// replica would be a second one.
///
/// A replica the core does not know carries no engine and no turn, so it may be
/// ended - there is nothing to wait for.
///
/// Tests: `may_end::a_running_load_turn_blocks_the_end`,
/// `may_end::a_running_request_blocks_the_end`,
/// `may_end::nothing_running_leaves_the_end_open`,
/// `may_end::an_op_standing_blocks_the_end`.
#[must_use]
pub fn may_end(core: &Core, replica: ReplicaId) -> bool {
    let Some(entry) = core.replicas.get(&replica) else {
        return true;
    };
    !turn_runs_on(core, replica) && !replica_carries_op(&entry.state)
}

/// The model-level read of [`may_end`] (A4): whether every replica of `model`
/// may be ended now. The worker pass and the commands read a model, not one of
/// its engines, so this is the gate they ask - true only when no engine of the
/// model holds a running turn (a preload included) and no op stands on any of
/// them.
///
/// A model the core does not know - a hold's stand-in (R2.1), which is in
/// `residents` and `current` but carries no engine - has nothing to wait for and
/// may be ended, exactly as the running-turn scan it replaces reads it (a turn
/// of an unknown model is never `Running`: a grant needs an engine the core
/// knows, T7).
///
/// Tests: `may_end::the_model_gate_reads_every_engine_of_the_model`.
#[must_use]
pub fn may_end_model(core: &Core, model: ModelId) -> bool {
    core.models
        .get(&model)
        .is_none_or(|entry| entry.replicas.iter().all(|replica| may_end(core, *replica)))
}

use crate::core::state::Replica;

/// True where the engine cannot be ended on a card the hold needs (R2.2 step
/// 9, `_cannot_end` `serve/router.py` L1182-1190): the state that says the
/// engine survived every means of ending it.
///
/// One source for both readers of the question: the reserve's `stuck` scan and
/// the drain's guard (R2.4 step 2), so a model that cannot be ended is refused
/// the same way wherever it is met.
pub(crate) fn replica_cannot_end(replica: &Replica) -> bool {
    matches!(replica.state, ReplicaState::Stuck { .. })
}

/// The process a replica's state names, or `None` where it names none.
#[must_use]
pub fn replica_pid(state: &ReplicaState) -> Option<u32> {
    match state {
        ReplicaState::Loading { pid, .. }
        | ReplicaState::Resident { pid, .. }
        | ReplicaState::Unloading { pid, .. } => *pid,
        ReplicaState::Exiting { pid, .. } | ReplicaState::Killing { pid, .. } | ReplicaState::Stuck { pid, .. } => {
            Some(*pid)
        }
        ReplicaState::Cold
        | ReplicaState::Parked { .. }
        | ReplicaState::Asleep { .. }
        | ReplicaState::Waking { .. }
        | ReplicaState::Parking { .. }
        | ReplicaState::Sleeping { .. } => None,
    }
}

/// The pids of one model's engines, as `choice::own_pids` reads them but for one
/// model: the process trees in `Core::pids` for its replicas, plus the pid
/// each replica's state carries now.
pub(crate) fn model_pids(core: &Core, model: ModelId) -> BTreeSet<u32> {
    let mut pids = BTreeSet::new();
    let Some(entry) = core.models.get(&model) else {
        return pids;
    };
    for replica in &entry.replicas {
        if let Some(tree) = core.pids.get(replica) {
            pids.extend(tree.iter().copied());
        }
        if let Some(replica) = core.replicas.get(replica) {
            pids.extend(replica_pid(&replica.state));
        }
    }
    pids
}

/// The generation a replica's state is at.
#[must_use]
pub fn replica_generation(state: &ReplicaState) -> Option<Generation> {
    state.generation()
}

/// The placement a replica's state carries, or `None` where it carries none
/// (F7: the placement stays with the replica through the engine's states).
#[must_use]
pub fn carried_placement(state: &ReplicaState) -> Option<PlacementId> {
    match state {
        ReplicaState::Loading { placement, .. }
        | ReplicaState::Resident { placement, .. }
        | ReplicaState::Parked { placement, .. }
        | ReplicaState::Asleep { placement, .. }
        | ReplicaState::Waking { placement, .. }
        | ReplicaState::Parking { placement, .. }
        | ReplicaState::Sleeping { placement, .. }
        | ReplicaState::Unloading { placement, .. } => *placement,
        ReplicaState::Cold
        | ReplicaState::Exiting { .. }
        | ReplicaState::Killing { .. }
        | ReplicaState::Stuck { .. } => None,
    }
}

/// True where an op's kind is the one its replica's state is for (M9).
///
/// Python: adapted: `Service.load_kind` and the engine flags
/// (`serve/service.py`); design.md §4.1 ("one live op per replica and it
/// matches the state"). A `Parked` replica may carry an `Evict`: `_evict` books
/// the cache first and then ends the engine (R3.4).
#[must_use]
pub fn op_matches(state: &ReplicaState, kind: OpKind) -> bool {
    match state {
        ReplicaState::Loading { .. } => kind == OpKind::Load,
        ReplicaState::Waking { .. } => kind == OpKind::WakeFromSleep,
        ReplicaState::Parking { .. } => kind == OpKind::Park,
        ReplicaState::Sleeping { .. } => kind == OpKind::Sleep,
        ReplicaState::Unloading { .. } => matches!(kind, OpKind::Unload | OpKind::Evict),
        ReplicaState::Parked { .. } => kind == OpKind::Evict,
        ReplicaState::Cold
        | ReplicaState::Resident { .. }
        | ReplicaState::Asleep { .. }
        | ReplicaState::Exiting { .. }
        | ReplicaState::Killing { .. }
        | ReplicaState::Stuck { .. } => false,
    }
}

/// The effects a replica's VRAM reserve goes with: the line every start says
/// and [`Effect::ApplyVramReserve`], which puts the figure on the engine
/// (task A10); empty where the replica keeps no reserve. The reserve the
/// replica keeps free is applied with every start (`serve/service.py`
/// L523-527 and L806-810 re-apply it after a restart and
/// after a wake a reserve arrived during); the engine's own `vram()` call is
/// the actor's (`docs/design.md` §4.1: only the actor touches an engine), and
/// Python applies it once the engine is up - after `engine.restart` returned
/// (L523-527) and after `engine.wake` succeeded (L806-810) - so the reserve
/// effect comes after the start or wake effect it goes with, and the actor
/// holds it until the engine answers ready. `again` words the restart and the
/// wake, where the engine had the reserve before.
///
/// It lives here, beside the other state reads, so every start site - the
/// swap's `start_load_on`, the load command's `place`, the VRAM gate's release
/// and `schedule::on_vram_reserve` - says the same line from the one figure in
/// `Core::vram_reserve` without reaching into a sibling feature module.
///
/// Python: `Service.vram_reserve` and the re-apply on restart
/// (`serve/tests/test_router.py` `Swap::test_a_reserve_applies_to_the_models_loaded_later`).
#[must_use]
pub fn reserve_effects(core: &Core, replica: ReplicaId, again: bool) -> Vec<Effect> {
    let Some(reserve) = core.vram_reserve.get(&replica).copied() else {
        return Vec::new();
    };
    let name = core
        .replicas
        .get(&replica)
        .and_then(|entry| core.models.get(&entry.model))
        .map_or_else(String::new, |model| model.name.clone());
    let word = if again { "re-applying" } else { "applying" };
    vec![
        Effect::Log {
            line: format!("{word} the {reserve} MiB VRAM reserve of {name}"),
        },
        Effect::ApplyVramReserve {
            replica,
            reserve_mib: Some(reserve),
        },
    ]
}
