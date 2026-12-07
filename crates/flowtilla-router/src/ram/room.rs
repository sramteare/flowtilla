//! Room making (rule R4.6), the RAM floor (R4.7) and the periodic floor guard
//! (rules R4.8, R4.9) - task 10b's half of [`crate::ram`].
//!
//! Both halves of the loop are one-step: the core is pure and an engine ends only
//! when the actor says so, so [`make_room`] decides once per call and the caller
//! (the swap of rule S1 step 7, and after it task 12a's dispatch) re-calls it with
//! the reading its [`Effect::ReadRam`] brought back. The Python holds `park_lock`
//! across that loop and reads the RAM itself; the reading comes in as an argument
//! here, because NVML never runs inside the core (`docs/design.md` §3.4).

use std::time::Instant;

use crate::bounds::{GUARD_BEAT_S, OP_DEADLINE, RAM_FLOOR_BEAT_MIB, RAM_RESERVE_DEFAULT_MIB};
use crate::core::state::Core;
use crate::core::types::{
    Effect, LoadKind, ModelId, Op, OpId, OpKind, Outcome, RamNeedKey, ReplicaId, ReplicaState, RoomCheck, RoomHold,
};
use crate::ram::needs::{measured_need, need_keys, saved_need};

/// The room check a weights load passes before its engine starts (rule R4.6, at S1
/// step 7 and on the F9 load path of rule F9, where `Service._ensure_loaded` calls
/// `before_weights` right before the engine start - R4.2): [`make_room`] with the
/// figures the core cannot read for itself, and the hold that keeps the load from
/// starting while the room is being made.
///
/// The caller emits no engine start until this answers [`RoomCheck::Go`], and fails
/// its batch with a [`RoomCheck::Refuse`] outcome the way a failed load's answer
/// does (F1 for a swap, F9 for a `/v1/load`).
///
/// * `replica` - the one whose load is being checked, which is what the hold names.
/// * `credit_mib` - the RAM this swap's wakes of the model's own replicas free
///   during the load (R4.6 step 3's `_waking`); 0 where no swap claimed one, as on
///   the F9 path.
/// * `now` - the actor's clock, for the evict op's deadline.
pub fn check_load(
    core: &mut Core,
    model: ModelId,
    replica: ReplicaId,
    credit_mib: u64,
    now: Instant,
    effects: &mut Vec<Effect>,
) -> RoomCheck {
    // A hold of another load is spent: this one decides for itself.
    if core.room.as_ref().is_some_and(|hold| hold.replica != replica) {
        core.room = None;
    }
    if !room_ready(core, effects) {
        return RoomCheck::Hold;
    }
    let available = core
        .snapshot
        .as_ref()
        .and_then(|(snapshot, _)| snapshot.available_ram_mib);
    let keys = need_keys(core, model);
    let (decision, made) = make_room(core, model, &keys, credit_mib, available, now);
    effects.extend(made);
    match decision {
        Room::Go => {
            core.room = None;
            RoomCheck::Go
        }
        Room::Evict { op, .. } => {
            core.room = Some(RoomHold {
                replica,
                evict: Some(op),
                at: core.snapshot.as_ref().map(|(_, at)| *at),
            });
            RoomCheck::Hold
        }
        Room::Refuse { error } => {
            core.room = None;
            RoomCheck::Refuse(error)
        }
    }
}

/// True where a held weights load decides again (rule R4.6 step 4's "re-read and
/// repeat"): the evict the check booked has answered or been swept, or a reading of
/// its own has come in since it decided.
///
/// An ending that answered leaves the RAM it freed out of the core until the reading
/// its [`Effect::ReadRam`] brings back, so a check that ran then would decide on a
/// figure the evict has moved and could end a second parked copy: it asks for the
/// reading instead, which is the Python's loop re-reading under `park_lock`. A hold
/// whose replica is no longer one a weights load runs on is spent - the load ended, a
/// swap that failed or an engine that died - and goes, so it never gates the next
/// one.
fn room_ready(core: &mut Core, effects: &mut Vec<Effect>) -> bool {
    let Some(hold) = core.room else {
        return true;
    };
    // A hold whose replica is no longer one a weights load runs on is spent: `Cold`,
    // which is what the F9 path's hold leaves while its claim stands down, or the
    // weights load itself (`loads_weights`, R4.6 step 1).
    let standing = matches!(
        core.replicas.get(&hold.replica).map(|entry| &entry.state),
        Some(ReplicaState::Cold)
    ) || loads_weights(core, hold.replica);
    if !standing {
        core.room = None;
        return true;
    }
    // A reading of its own came in: the check decides on it, which is the Python's
    // loop re-reading under `park_lock` after every evict.
    if core.snapshot.as_ref().is_none_or(|(_, at)| Some(*at) != hold.at) {
        return true;
    }
    // No reading of its own, so the evict's answer is the other trigger. An ending
    // that answered leaves the RAM it freed out of the core until the reading its
    // `ReadRam` brings back, so a check that ran then would decide on a figure the
    // evict has moved and could end a second parked copy: it asks for the reading
    // instead. A hold that already asked decides on whatever came back - a machine
    // that cannot be read decides on the last figure it has (R4.9).
    let Some(evict) = hold.evict else {
        return true;
    };
    if core.ops.contains_key(&evict) {
        return false;
    }
    effects.push(Effect::ReadRam);
    core.room = Some(RoomHold {
        replica: hold.replica,
        evict: None,
        at: hold.at,
    });
    false
}

/// What one step of the room-making loop (rule R4.6) decided about a model's
/// weights load.
///
/// The Python of `_make_room` loops under `park_lock` and raises; this is one turn
/// of that loop, so the refusal is a value the caller hands to its batch (rule
/// R4.10) instead of an exception.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Room {
    /// Start the load: nothing to check (no weights replica, nothing measured),
    /// the need fits above the floor, or the RAM cannot be read (R4.9).
    Go,
    /// The parked copy of `replica` is ended to make room, and `op` is its booked
    /// evict op. The effects of the decision are the log line naming the victim,
    /// the need and the reading, the evict itself and [`Effect::ReadRam`] (R4.6
    /// step 4: "re-read and repeat"); the caller emits them and decides again on
    /// the fresh figure.
    Evict {
        /// The parked model being ended, least recently used first (R4.6 step 4).
        replica: ReplicaId,
        /// Its evict op, booked with its deadline in the core's op table.
        op: OpId,
    },
    /// Ending every evictable parked copy could not fit the need: nothing was
    /// evicted (R4.6 step 4's "refuse first"), and `error` is the `RamShort` the
    /// load is answered with (R4.10). It carries the model's name and the figures
    /// the Python's text is made of; F2's `load_failure` wraps that text and the
    /// variant keeps its type (R4.10).
    Refuse {
        /// The refusal, which keeps its type through `load_failure` (R4.10).
        error: Outcome,
    },
}

/// `_make_room(svc)` (rule R4.6) for one step: refuse first, then end parked models
/// least recently used, only as many as needed, re-reading the RAM after every one.
///
/// The caller is the swap at S1 step 7, before it emits the load's engine start,
/// with the figures the core cannot read for itself:
///
/// * `keys` - the load's ledger keys per replica, as the actor builds them with
///   [`crate::ram_store::ledger_key`] (R4.4: the pack's realpath, its size, its
///   cards and the launch flags are the actor's to read). A replica with no key has
///   no saved need.
/// * `credit_mib` - the RAM a wake of this model's own replicas frees during the
///   load (R4.6 step 3's `_waking`). The swap's claim takes those replicas out of
///   the cache books, which is where their held figure was, so the caller brings it.
/// * `available_mib` - `MemAvailable` in MiB, or `None` where it cannot be read.
/// * `now` - the actor's clock, for the evict op's deadline.
///
/// Python: `_make_room` (`basalt-ram-room` `serve/router.py` L1078-1127), rules
/// R4.6 and R4.9.
#[must_use]
pub fn make_room(
    core: &mut Core,
    model: ModelId,
    keys: &[(ReplicaId, RamNeedKey)],
    credit_mib: u64,
    available_mib: Option<u64>,
    now: Instant,
) -> (Room, Vec<Effect>) {
    let Some(target) = core.models.get(&model) else {
        return (Room::Go, Vec::new());
    };
    // The model's own name and replicas, taken out once: the loop below writes the
    // op table, so nothing may keep borrowing the model while it does.
    let target_name = target.name.clone();
    let replicas = target.replicas.clone();
    // Step 1: the replicas of the model this load brings up with weights. A wake
    // is not a weights load (R4.2), and a replica already loaded adds nothing.
    let loading: Vec<ReplicaId> = replicas
        .iter()
        .copied()
        .filter(|replica| loads_weights(core, *replica))
        .collect();
    if loading.is_empty() {
        return (Room::Go, Vec::new());
    }
    // Step 2: the need each adds - the one this run measured, else the one a
    // previous start saved, else nothing at all. An unmeasured replica adds nothing
    // and is never refused for it; its estimate is logged by the machine reading
    // (`needs::on_snapshot`, R4.5), never here.
    let mut known: Vec<u64> = Vec::new();
    for replica in &loading {
        let saved = keys
            .iter()
            .find(|(key_of, _key)| key_of == replica)
            .and_then(|(_replica, key)| saved_need(core, key));
        if let Some(need) = measured_need(core, *replica).or(saved) {
            known.push(need);
        }
    }
    if known.is_empty() {
        return (Room::Go, Vec::new());
    }
    // Step 3: the sum the load adds, and the RAM this swap's own wakes free.
    let need = known
        .into_iter()
        .fold(0_i128, |sum, need| sum.saturating_add(i128::from(need)));
    let credit = i128::from(credit_mib);
    let floor = i128::from(core.config.ram_floor_mib);
    // Step 4: `avail is None` -> proceed (R4.9); enough -> proceed.
    let Some(available) = available_mib else {
        return (Room::Go, Vec::new());
    };
    let available = i128::from(available);
    if available - need + credit >= floor {
        return (Room::Go, Vec::new());
    }
    // The victims: the parked copies that are not the loading model's own (a parked
    // model is woken, never ended to make room for itself), least recently used
    // first, and not one whose ending is already under way.
    let victims: Vec<(ReplicaId, u64)> = core
        .cache
        .entries
        .iter()
        .filter(|(replica, _held)| !replicas.contains(replica))
        .filter(|(replica, _held)| !ending_under_way(core, *replica))
        .copied()
        .collect();
    // An ending already under way is not counted as room: the figure the caller
    // re-read after the evict's `OpDone` is what carries the RAM it frees (the
    // Python's loop holds `park_lock` and reads the RAM after the engine ended).
    let mut held: i128 = 0;
    for (_victim, mib) in &victims {
        held = held.saturating_add(i128::from(*mib));
    }
    // Refuse first: with nothing left to end, or with every victim ended and the
    // need still under the floor, stop here having evicted nothing more (R4.6).
    if victims.is_empty() || available + held + credit - need < floor {
        return (
            Room::Refuse {
                error: Outcome::RamShort {
                    model: target_name,
                    need_mib: clamped(need),
                    available_mib: clamped(available),
                    floor_mib: core.config.ram_floor_mib,
                    wrapped: None,
                },
            },
            Vec::new(),
        );
    }
    // End the least recently used of them and ask for the reading to decide on.
    let (victim, _held) = victims[0];
    let op = core.next_op();
    book_evict(core, victim, op, now);
    let effects = vec![
        Effect::Log {
            line: format!(
                "parked {} ended to make room for {} (needs {} MiB, {} MiB available)",
                name(core, victim),
                target_name,
                clamped(need),
                clamped(available)
            ),
        },
        Effect::StartOp {
            op,
            replica: victim,
            kind: OpKind::Evict,
            credit_mib: 0,
        },
        Effect::ReadRam,
    ];
    (Room::Evict { replica: victim, op }, effects)
}

/// The RAM floor of rule R4.7 (`ram_floor_of`, `basalt-ram-room` `serve/server.py`
/// L506-511): the highest `--ram-reserve-mib` of the models - the default reserve
/// where a model names none - and the margin above it, so a load is refused before
/// the engines' own RAM guard acts. It is computed with the cache off too, and
/// `Config::ram_floor_mib` is where the start-up puts it (R4.7).
#[must_use]
pub fn floor_of(reserves: &[Option<u64>]) -> u64 {
    let mut highest = RAM_RESERVE_DEFAULT_MIB;
    for reserve in reserves.iter().flatten() {
        highest = highest.max(*reserve);
    }
    highest.saturating_add(RAM_FLOOR_BEAT_MIB)
}

/// `guard_once` (rule R4.8, `basalt-ram-room` `serve/router.py` L1137-1144): one
/// look at the RAM, ending the least recently used parked model while what is
/// available is under the floor. With the cache off the guard never ran in the
/// Python (the thread is started only for a cache, `serve/server.py` L760-761) and
/// nothing is parked, so nothing ends; an unreadable figure guesses nothing (R4.9).
///
/// The Python prunes parked models whose engine ended by itself before it looks;
/// that is the `ProcessExited` half of task 11a's parking, so it is not repeated
/// here.
pub fn guard_once(core: &mut Core, available_mib: Option<u64>, now: Instant) -> Vec<Effect> {
    if core.config.cache_mib == 0 {
        return Vec::new();
    }
    let floor = core.config.ram_floor_mib;
    let Some(victim) = core.cache.short_of_ram(available_mib, floor) else {
        return Vec::new();
    };
    if ending_under_way(core, victim) {
        return Vec::new();
    }
    let op = core.next_op();
    book_evict(core, victim, op, now);
    vec![
        Effect::Log {
            line: format!(
                "parked {} ended: RAM: {} MiB available, under the {floor} MiB floor",
                name(core, victim),
                available_mib.unwrap_or_default()
            ),
        },
        Effect::StartOp {
            op,
            replica: victim,
            kind: OpKind::Evict,
            credit_mib: 0,
        },
    ]
}

/// The floor guard's beat (rule R4.8, `start_guard` L1146-1152): while the cache is
/// on, look at the RAM every `GUARD_BEAT_S` until the router is stopping, evicting
/// at most one parked model per look. The beat is armed here because the core owns
/// no thread: `next_deadline` is the actor's promise of the next `Tick`, and
/// `Core::guard_next` is when the guard itself looks again - the Python's thread
/// sleeps the beat before every look, so a `Tick` that comes sooner, because
/// another owner armed it, does not look at the RAM a second time.
pub fn on_tick(core: &mut Core, now: Instant) -> Vec<Effect> {
    if core.config.cache_mib == 0 || core.stopping {
        return Vec::new();
    }
    let next = now + GUARD_BEAT_S;
    if let Some(due) = core.guard_next.filter(|due| *due > now) {
        core.next_deadline = Some(core.next_deadline.map_or(due, |at| at.min(due)));
        return Vec::new();
    }
    core.guard_next = Some(next);
    core.next_deadline = Some(match core.next_deadline {
        // A deadline that has already passed will never come (design.md §4.1, M9):
        // the beat re-arms instead of keeping it.
        Some(at) if at > now => at.min(next),
        _ => next,
    });
    let available = core
        .snapshot
        .as_ref()
        .and_then(|(snapshot, _)| snapshot.available_ram_mib);
    guard_once(core, available, now)
}

/// True where this replica is the one a weights load is bringing up: not loaded, and
/// not a parked copy on its way back (a wake is not a weights load, so the RAM guard
/// neither checks nor refuses it - rules R4.2 and R4.6 step 1).
fn loads_weights(core: &Core, replica: ReplicaId) -> bool {
    matches!(
        core.replicas.get(&replica).map(|entry| &entry.state),
        Some(ReplicaState::Loading {
            kind: LoadKind::Weights,
            ..
        })
    )
}

/// True where an ending of this parked copy is already running: its `Evict` op is in
/// the table, which is also what the invariant checker reads as the one live op a
/// replica may have (design.md §4.1).
fn ending_under_way(core: &Core, replica: ReplicaId) -> bool {
    core.ops
        .values()
        .any(|record| record.target == replica && record.kind == OpKind::Evict)
}

/// Book a parked copy's ending: the op joins the table with its deadline and the
/// guard's beat keeps the actor's promise of the `Tick` that sweeps it. A `Parked`
/// replica carries no op and may still be an `Evict`'s target (rule R3.4,
/// `crate::core::transitions::op_matches`); the books of the ending are task 11a's.
fn book_evict(core: &mut Core, replica: ReplicaId, op: OpId, now: Instant) {
    let deadline = now + OP_DEADLINE;
    core.ops.insert(
        op,
        Op {
            target: replica,
            kind: OpKind::Evict,
            deadline,
        },
    );
    core.next_deadline = Some(core.next_deadline.map_or(deadline, |at| at.min(deadline)));
}

/// A model's name, as the log lines and the Python's `_evict` print it.
fn name(core: &Core, replica: ReplicaId) -> String {
    core.replicas
        .get(&replica)
        .and_then(|entry| core.models.get(&entry.model))
        .map_or_else(String::new, |model| model.name.clone())
}

/// A MiB figure the Python prints as an unbounded int: clamped back to the `u64`
/// `Outcome::RamShort` carries (the arithmetic above is `i128`, so a figure that
/// left it is a machine with more RAM than exists).
fn clamped(value: i128) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}
