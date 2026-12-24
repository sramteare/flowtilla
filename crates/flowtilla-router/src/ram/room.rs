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

use crate::bounds::{GUARD_BEAT_S, OP_DEADLINE, ROOM_READ_RETRIES, ROOM_READ_WAIT};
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
    if !room_ready(core, now, effects) {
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
                // The evict carries its own deadline in the op table; the reading
                // wait is not armed until the ending has answered.
                read_deadline: None,
                reads: 0,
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
/// repeat"): on the first reading taken after the evict the check booked answered or
/// was swept.
///
/// The order is the Python's loop's, not the events': `_make_room` reads
/// `available_ram_mib()` at the top of its turn and ends the victim at the bottom
/// (`serve/router.py` L1112-1125), so every read it makes is after the `_evict`
/// before it returned. A reading that lands while the engine is ending is therefore
/// the pre-evict figure - the RAM the ending frees is not in it yet - and a check that
/// ran on one could refuse the load (`RamShort`, R4.10) or end a second parked copy
/// the first would have freed. So the hold waits for the ending, and the read it asks
/// for then is the one it decides on.
///
/// A hold whose replica is no longer one a weights load runs on is spent - the load
/// ended, a swap that failed or an engine that died - and goes, so it never gates the
/// next one.
///
/// The wait for that reading is bounded (M6, `docs/design.md` §3.1): the hold carries
/// its own deadline, armed at the core's next `Tick`, and [`on_tick`] asks for the
/// reading again or decides on the figure it has when the reading never comes - a
/// read the actor loses never reports, so the wait cannot stand on one for ever.
fn room_ready(core: &mut Core, now: Instant, effects: &mut Vec<Effect>) -> bool {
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
    // The evict the check booked has not answered: nothing decides until it has,
    // whatever readings land in the meantime (above).
    let Some(evict) = hold.evict else {
        // This hold has asked for its reading, so the one that comes back is the first
        // taken after the ending answered and the check decides on it. A machine that
        // cannot be read at all has no reading to wait for, and R4.9 lets the check
        // decide on the figure it has.
        if core.snapshot.as_ref().is_none_or(|(_, at)| Some(*at) != hold.at) {
            return true;
        }
        // No reading of its own yet: the wait is bounded. While the bound stands the
        // hold waits; once the bound ran out and the asks are spent - [`on_tick`]
        // takes `read_deadline` off - the check decides on the figure it has, the
        // pre-retry behaviour R4.9 allows, instead of holding the load for ever.
        return hold.read_deadline.is_none();
    };
    if core.ops.contains_key(&evict) {
        return false;
    }
    // The ending answered - or its deadline swept it. The figure the core holds may be
    // the pre-evict one, so the hold takes it as the figure it has and asks for the
    // reading to decide on: an ending leaves the RAM it freed out of the machine until
    // a reading is taken after it, which is the Python's loop re-reading under
    // `park_lock` after every evict. The ask is bounded: the hold carries the bound
    // of its wait, armed at the core's next `Tick`, and [`on_tick`] asks again or
    // decides on the last figure when the reading never comes (M6).
    effects.push(Effect::ReadRam);
    let read_deadline = now + ROOM_READ_WAIT;
    core.room = Some(RoomHold {
        replica: hold.replica,
        evict: None,
        at: core.snapshot.as_ref().map(|(_, at)| *at),
        read_deadline: Some(read_deadline),
        reads: 0,
    });
    core.next_deadline = Some(match core.next_deadline {
        // A deadline that has already passed will never come (design.md §4.1, M9):
        // the bound re-arms instead of keeping it.
        Some(at) if at > now => at.min(read_deadline),
        _ => read_deadline,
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
    /// step 4: "re-read and repeat"). The actor runs the evict and the read at once,
    /// so the reading may come back before the ending answers: it is then the pre-evict
    /// figure and decides nothing, and [`room_ready`] asks for the reading again once
    /// the ending has - the figure the loop decides on is the first taken after it,
    /// and the wait for it is bounded ([`hold_reads`], M6): a reading the actor loses
    /// never arrives, and the hold asks again a bounded number of times before it
    /// decides on the last figure it has.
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
    let sizes_itself = target.ram_sizing == crate::core::state::RamSizing::ToFree;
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
        // P6.13 (no Python counterpart): an engine that sizes its RAM to what is free starts on what
        // is there, so only RAM under the floor refuses it. Parked models are still ended above when
        // ending them can fit the whole need.
        if sizes_itself && available + credit >= floor {
            return (
                Room::Go,
                vec![Effect::Log {
                    line: format!(
                        "{target_name} loads with {} MiB available (floor {} MiB) although it measured up to {} MiB: its engine sizes its RAM to what is free",
                        clamped(available),
                        core.config.ram_floor_mib,
                        clamped(need)
                    ),
                }],
            );
        }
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

/// The RAM floor of rule R4.7: the highest `--ram-reserve-mib` of the models -
/// the default reserve where a model names none - and the margin above it, so a
/// load is refused before the engines' own RAM guard acts. It is computed with
/// the cache off too, and `Config::ram_floor_mib` is where the start-up puts it
/// (R4.7). Task A6: the rule and its constants are defined once, in
/// `flowtilla_config::cli::ram_floor_of` (the lower crate both may use), and
/// this is the router's `u64`-keyed view of that one rule; it used to carry its
/// own copy, which seeded the default and so refused to go under it whenever
/// every reserve was under the default.
///
/// Python: `ram_floor_of` (`basalt-ram-room` `serve/server.py` L506-511)
#[must_use]
pub fn floor_of(reserves: &[Option<u64>]) -> u64 {
    let reserves: Vec<Option<i64>> = reserves.iter().map(|reserve| reserve.map(u64::cast_signed)).collect();
    flowtilla_config::cli::ram_floor_of(&reserves)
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
    // The room hold's wait for its reading is checked here, on every `Tick`, before
    // the guard's beat: the hold must not have to wait on the guard's beat to end a
    // wait whose bound has run out (M6), and the beat is what keeps the actor
    // ticking while the cache is on.
    let mut effects = hold_reads(core, now);
    if core.config.cache_mib == 0 || core.stopping {
        return effects;
    }
    let next = now + GUARD_BEAT_S;
    if let Some(due) = core.guard_next.filter(|due| *due > now) {
        core.next_deadline = Some(core.next_deadline.map_or(due, |at| at.min(due)));
        return effects;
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
    effects.extend(guard_once(core, available, now));
    effects
}

/// The room hold's wait for the reading it asked for, bounded (rule R4.6 step 4's
/// "re-read and repeat", `docs/design.md` §3.1 and M6: every wait is bounded).
///
/// A reading the hold waits for is one [`Effect::ReadRam`] asked for after the
/// evict answered; the actor reads the machine on a bounded task
/// (`MACHINE_READ_WAIT`), and a read that overruns its bound or whose task dies
/// never reports - so the hold cannot wait for it for ever. When
/// [`ROOM_READ_WAIT`] runs out without a reading, the hold asks again, up to
/// [`ROOM_READ_RETRIES`] times; when the asks are spent the wait ends -
/// [`room_ready`] sees `read_deadline` gone and the check decides on the figure it
/// has, which R4.9 lets it - and the give-up is logged. The pass that follows this
/// `Tick` runs the check, so the decision lands on the same step.
fn hold_reads(core: &mut Core, now: Instant) -> Vec<Effect> {
    let Some(hold) = core.room else {
        return Vec::new();
    };
    let Some(deadline) = hold.read_deadline else {
        return Vec::new();
    };
    if now < deadline {
        return Vec::new();
    }
    // A reading that landed after the bound but before this `Tick` ends the wait
    // without a re-ask: the pass that follows decides on it.
    if core.snapshot.as_ref().is_none_or(|(_, at)| Some(*at) != hold.at) {
        if let Some(room) = core.room.as_mut() {
            room.read_deadline = None;
        }
        return Vec::new();
    }
    if hold.reads < ROOM_READ_RETRIES {
        let armed = now + ROOM_READ_WAIT;
        if let Some(room) = core.room.as_mut() {
            room.reads += 1;
            room.read_deadline = Some(armed);
        }
        core.next_deadline = Some(match core.next_deadline {
            // A deadline that has already passed will never come (design.md §4.1,
            // M9): the bound re-arms instead of keeping it.
            Some(at) if at > now => at.min(armed),
            _ => armed,
        });
        return vec![Effect::ReadRam];
    }
    // The asks are spent: the wait ends and the check decides on the last figure it
    // has (R4.9) - the pass that follows this `Tick` runs it - and says that it did.
    if let Some(room) = core.room.as_mut() {
        room.read_deadline = None;
    }
    vec![Effect::Log {
        line: format!(
            "the reading the room check asked for never arrived ({} bounds ran out); the load decides on the last figure it has",
            hold.reads + 1
        ),
    }]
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

/// Book a parked copy's ending: the books first, then the engine, which is R3.4's
/// `_evict` (`serve/router.py` L1572-1580: `held = self.cache.take(svc)` then
/// `svc.evict()`) and the order `crate::park::evict::evict` runs for the same
/// Python. The book leaves in this step, because every loop that names a victim
/// reads the books - `eviction_for`, `over_budget`, `short_of_ram`, and this file's
/// own `victims` - and a copy whose ending is under way is not room any more; and
/// the replica leaves `Parked` for the state that carries an `Evict`
/// (`crate::core::transitions::op_matches`), because a `Parked` replica with no book
/// is the invariant `ParkedWithoutCacheEntry` (R3.1, M9) and the book is gone by
/// now. Booking here rather than calling the park's is the layer table's doing:
/// `tools/router-layers.toml` lets `ram::room` reach the core, the bounds and `ram`,
/// and not `park`, which `tests/layers.rs` enforces on a text scan of the paths.
fn book_evict(core: &mut Core, replica: ReplicaId, op: OpId, now: Instant) {
    core.cache.take(&replica);
    let Some(state) = core.replicas.get(&replica).map(|entry| entry.state.clone()) else {
        return;
    };
    let generation = crate::core::transitions::replica_generation(&state).unwrap_or_else(|| core.next_generation());
    let pid = core.pids.get(&replica).and_then(|tree| tree.first().copied());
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
    if let Some(entry) = core.replicas.get_mut(&replica) {
        // The copy's placement goes with it, as it does in the park's own ending:
        // `Service.evict` ends with "its placement is gone with it: the next load
        // picks again" (`serve/router.py` L789).
        entry.state = ReplicaState::Unloading {
            op,
            placement: None,
            generation,
            pid,
        };
    }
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
