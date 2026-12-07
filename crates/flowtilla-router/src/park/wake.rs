//! The wake of a parked replica for its next turn (rule R3.3) and the cache the
//! swap failure before it hands back.
//!
//! Python: `_swap` L1456-1463 (the parked replicas are taken out of the books and
//! woken, `load_kind = "wake"`) and L1512-1518 (a swap that failed before the
//! wake puts them back, asleep, holding what they held).
//!
//! The swap claims a parked target at its opening (S1 step 2,
//! [`crate::schedule::swap::open_op`]): the book leaves the cache there, because a
//! `Parked` replica may not carry a load and a book for a replica that is not
//! parked is the invariant `CacheEntryNotParked` (R3.1, M9). What is left here is
//! the wake's own answer and the hand-back a failure owes.

use std::time::Instant;

use crate::core::state::Core;
use crate::core::types::{Effect, ModelId, OpId, OpResult, Outcome, ReplicaId, ReplicaState};
use crate::park::{budget, name};

/// The RAM a wake of this replica frees, credited against the need a load is
/// checked for (rule R4.6 step 3, `docs/design.md` §4.2 #6): what its parked state
/// holds, and 0 for every state that is not parked.
///
/// The swap's claim takes the replica out of the books before the load's start
/// effect goes out, so the figure the credit reads is gone by then; a swap that
/// opens on the load itself (no olds) reads it here, before the claim.
#[must_use]
pub fn credit(core: &Core, replica: ReplicaId) -> u64 {
    match core.replicas.get(&replica).map(|entry| &entry.state) {
        Some(ReplicaState::Parked { held_mib, .. }) => *held_mib,
        Some(
            ReplicaState::Cold
            | ReplicaState::Loading { .. }
            | ReplicaState::Resident { .. }
            | ReplicaState::Asleep { .. }
            | ReplicaState::Waking { .. }
            | ReplicaState::Parking { .. }
            | ReplicaState::Sleeping { .. }
            | ReplicaState::Unloading { .. }
            | ReplicaState::Exiting { .. }
            | ReplicaState::Killing { .. }
            | ReplicaState::Stuck { .. },
        )
        | None => 0,
    }
}

/// A `Wake` op's answer (rule R3.3): the parked state came back, or it did not.
///
/// A blocked wake (`WakeBlocked`, which the actor maps to `GpuBusy`) leaves the
/// replica parked in place - "nothing was touched: it stays asleep until the
/// memory is free" (`Service._wake`, `serve/service.py` L798-800) - and a wake
/// that ended the engine leaves it cold for the next start to load again.
pub(crate) fn answered(
    core: &mut Core,
    op: OpId,
    result: &Result<OpResult, Outcome>,
    _now: Instant,
    effects: &mut Vec<Effect>,
) {
    budget(core);
    let Some(record) = core.ops.get(&op).cloned() else {
        return;
    };
    let replica = record.target;
    let Some(state) = core.replicas.get(&replica).map(|entry| entry.state.clone()) else {
        return;
    };
    let (placement, generation, held_mib) = match &state {
        ReplicaState::Waking {
            placement, generation, ..
        } => (*placement, *generation, 0),
        ReplicaState::Parked {
            placement,
            generation,
            held_mib,
        } => (*placement, *generation, *held_mib),
        ReplicaState::Cold
        | ReplicaState::Loading { .. }
        | ReplicaState::Resident { .. }
        | ReplicaState::Asleep { .. }
        | ReplicaState::Parking { .. }
        | ReplicaState::Sleeping { .. }
        | ReplicaState::Unloading { .. }
        | ReplicaState::Exiting { .. }
        | ReplicaState::Killing { .. }
        | ReplicaState::Stuck { .. } => return,
    };
    core.ops.remove(&op);
    let woke = matches!(result, Ok(OpResult::Done | OpResult::Already));
    let pid = core.pids.get(&replica).and_then(|tree| tree.first().copied());
    if let Some(entry) = core.replicas.get_mut(&replica) {
        entry.state = if woke {
            ReplicaState::Resident {
                placement,
                generation,
                pid,
                draining: None,
                drain_deadline: None,
            }
        } else {
            // Blocked or failed: the state is still asleep, and a book for it
            // stays in the cache so the next turn wakes it again (R3.3).
            ReplicaState::Parked {
                placement,
                generation,
                held_mib,
            }
        };
    }
    if !woke && core.cache.budget_mib != 0 && !core.cache.contains(&replica) {
        core.cache.add(replica, held_mib);
    }
    let model_name = name(core, replica);
    effects.push(Effect::Log {
        line: format!(
            "replica {replica:?} ({model_name}) wake ended: {}",
            if woke { "awake" } else { "still parked" }
        ),
    });
}

/// S1's exception path, the parked half (rule R3.3, `serve/router.py`
/// L1512-1518): a swap that failed before the wake returns the target's parked
/// replicas to the books, asleep, so the next turn wakes them again.
///
/// The Python puts back `replica.held_mib() or mib`, the figure the engine still
/// holds or the one the swap took at its opening. The claim took the book and its
/// figure out of the cache at S1 step 2, and the figure the swap took at its
/// opening is the swap's own record (`Swap::waking`, task M-C3), so the book comes
/// back holding what the replica held when the claim took it. The Python's
/// `parked_mib` row that reads the figure back is the views' (task 13).
pub fn return_claimed(core: &mut Core, target: ModelId, now: Instant, effects: &mut Vec<Effect>) {
    budget(core);
    if core.config.cache_mib == 0 || core.cache.budget_mib == 0 {
        return;
    }
    let Some(model) = core.models.get(&target) else {
        return;
    };
    let replicas = model.replicas.clone();
    let model_name = model.name.clone();
    for replica in replicas {
        let claimed = matches!(
            core.replicas.get(&replica).map(|entry| &entry.state),
            Some(ReplicaState::Loading { kind, .. }) if *kind == crate::core::types::LoadKind::Wake
        );
        if !claimed || core.cache.contains(&replica) {
            continue;
        }
        // The figure the claim took out of the books at S1 step 2 is the swap's own
        // record now (`Swap::waking`, task M-C3): the books no longer carry it and
        // the claimed state does not either, so the book comes back with what the
        // replica held when the swap claimed it.
        let held = core
            .swap
            .as_ref()
            .and_then(|swap| {
                swap.waking
                    .iter()
                    .find_map(|(waking, mib)| (*waking == replica).then_some(*mib))
            })
            .unwrap_or(0);
        let Some(state) = core.replicas.get(&replica).map(|entry| entry.state.clone()) else {
            continue;
        };
        let (placement, generation) = match &state {
            ReplicaState::Loading {
                placement, generation, ..
            }
            | ReplicaState::Parked {
                placement, generation, ..
            } => (*placement, *generation),
            ReplicaState::Cold
            | ReplicaState::Resident { .. }
            | ReplicaState::Asleep { .. }
            | ReplicaState::Waking { .. }
            | ReplicaState::Parking { .. }
            | ReplicaState::Sleeping { .. }
            | ReplicaState::Unloading { .. }
            | ReplicaState::Exiting { .. }
            | ReplicaState::Killing { .. }
            | ReplicaState::Stuck { .. } => continue,
        };
        // The claim's op never ran: the swap failed before the wake's start went
        // out, so it leaves the table with the replica it was booked on (M9: one
        // live op per replica, and the state that carries it).
        if let Some(carried) = crate::core::transitions::replica_op(&state) {
            core.ops.remove(&carried);
        }
        if let Some(entry) = core.replicas.get_mut(&replica) {
            entry.state = ReplicaState::Parked {
                placement,
                generation,
                held_mib: held,
            };
        }
        core.cache.add(replica, held);
        effects.push(Effect::Log {
            line: format!(
                "the swap of {model_name} failed before the wake: replica {replica:?} is parked again at {held} MiB"
            ),
        });
    }
    let _ = now;
}
