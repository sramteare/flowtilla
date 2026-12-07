//! The state transition tables (replica, turn, hold) (single source,
//! `docs/plan.md` §3).
//!
//! A hold's states and the moves between them are the Python's (`serve/router.py`
//! L49-56); the replica table says which states carry a live op and what each
//! carries, so the invariants and the feature modules read one source.

use crate::core::state::Core;
use crate::core::types::{Effect, Generation, HoldState, OpId, OpKind, ReplicaId, ReplicaState};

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

/// The generation a replica's state is at.
#[must_use]
pub fn replica_generation(state: &ReplicaState) -> Option<Generation> {
    match state {
        ReplicaState::Cold => None,
        ReplicaState::Loading { generation, .. }
        | ReplicaState::Resident { generation, .. }
        | ReplicaState::Parked { generation, .. }
        | ReplicaState::Asleep { generation, .. }
        | ReplicaState::Waking { generation, .. }
        | ReplicaState::Parking { generation, .. }
        | ReplicaState::Sleeping { generation, .. }
        | ReplicaState::Unloading { generation, .. }
        | ReplicaState::Exiting { generation, .. }
        | ReplicaState::Killing { generation, .. }
        | ReplicaState::Stuck { generation, .. } => Some(*generation),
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
        ReplicaState::Waking { .. } => matches!(kind, OpKind::Wake | OpKind::WakeFromSleep),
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

/// The line saying a replica's VRAM reserve goes with an engine start: the
/// reserve the replica keeps free is applied with every start
/// (`serve/service.py` L523-527 and L793-795 re-apply it after a restart and
/// after a sleep a reserve arrived during); the engine's own `vram()` call is
/// the actor's (`docs/design.md` §4.1: only the actor touches an engine, and the
/// `vram` session is the adapter's - task 6b-3), so the core keeps the figure
/// and says it goes out with the start. `again` words the restart and the wake,
/// where the engine had the reserve before.
///
/// It lives here, beside the other state reads, so every start site - the
/// swap's `start_load_on`, the load command's `place`, the VRAM gate's release
/// and `schedule::on_vram_reserve` - says the same line from the one figure in
/// `Core::vram_reserve` without reaching into a sibling feature module.
///
/// Python: `Service.vram_reserve` and the re-apply on restart
/// (`serve/tests/test_router.py` `Swap::test_a_reserve_applies_to_the_models_loaded_later`).
#[must_use]
pub fn reserve_note(core: &Core, replica: ReplicaId, again: bool) -> Option<Effect> {
    let reserve = *core.vram_reserve.get(&replica)?;
    let name = core
        .replicas
        .get(&replica)
        .and_then(|entry| core.models.get(&entry.model))
        .map_or_else(String::new, |model| model.name.clone());
    let word = if again { "re-applying" } else { "applying" };
    Some(Effect::Log {
        line: format!("{word} the {reserve} MiB VRAM reserve of {name}"),
    })
}
