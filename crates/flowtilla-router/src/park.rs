//! Parking: the model cache, the park of an old the swap switches away from, the
//! wake of a parked replica and the ending of a parked copy
//! (`docs/plan.md` §6, task 11a).
//!
//! The books are state ([`crate::core::state::ModelCache`], task 11a-1) and
//! [`books`] carries the bookkeeping with the rest of parking, re-exported here so
//! `crate::park::ModelCache` is the core's cache keyed by `ReplicaId`. The file
//! grew past the ~400-line mark once the rules landed, so it is split by concern
//! (`docs/plan.md` §7.4, as `schedule` and `holds` were): [`books`] the LRU and
//! its budget (R3.1), [`old`] parking an old and the answers it gives (S7, R3.2),
//! [`wake`] the parked replica's next turn (R3.3) and [`evict`] ending a parked
//! copy, the books of an engine that ended by itself, the held cards (R3.4,
//! R3.6, R3.7) and the unload and stop halves that touch the parked copies.
//!
//! A submodule reaches the core, the bounds and its siblings; [`old`] also reaches
//! [`crate::schedule::swap`] for the one hand-back a park owes the swap under way
//! (S1 step 5's end, `serve/router.py` L1485-1488), which is why the swap opens
//! the park itself and never calls back here - the module graph stays acyclic
//! (`tools/router-layers.toml`).

pub mod books;
pub mod evict;
pub mod old;
pub mod wake;

use std::time::Instant;

use crate::core::state::Core;
// The books are state (`core::state`, as its own comment has always said); task
// 11a-1 owns the bookkeeping methods, which live with the rest of parking in
// [`books`], and this re-export makes `crate::park::ModelCache` the core's cache
// keyed by `ReplicaId`. One definition, and no `core::state -> park` edge for the
// cycles gate to refuse.
pub use crate::core::state::ModelCache;
use crate::core::types::{Effect, Generation, Op, OpId, OpKind, OpResult, Outcome, ReplicaId};

/// A MiB figure the Python prints with `gib` (`serve/router.py` L80-81): one
/// decimal of GiB. The log lines of R3.2 and R3.4 carry it, and the tests read
/// them (`test_a_model_swapped_away_from_sleeps_and_wakes_for_its_next_turn`
/// asserts `"parked A: 2.9 GiB in RAM, 2.9 GiB of 9.8 GiB parked"`).
// The Python divides an unbounded int (`serve/router.py` L80-81); the figure is
// a MiB count, far below the 53 bits an `f64`'s mantissa carries.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn gib(mib: u64) -> String {
    format!("{:.1} GiB", mib as f64 / 1024.0)
}

/// The books' budget, which the `Config` names (`Config::cache_mib`, R3.1).
///
/// `Core::new` puts the figure on the books when it builds them
/// (`core::state`'s `cache`), so there is nothing to sync here any more (M-C2
/// item 4): `0` is off (R3.1), and every rule here asks the `Config` first
/// (`cache_mib == 0` returns early).
pub(crate) fn budget(core: &Core) -> u64 {
    core.config.cache_mib
}

/// Book one op on one replica: the op joins the core's table with its deadline
/// (M6: every non-idle state has a deadline), the core's next deadline arms at it,
/// and the start goes out with it. The caller moves the replica to the state that
/// carries the id it gets back (M9: one live op per replica, and it matches the
/// state).
///
/// Every ending and every park books this way, so the booking is one source
/// (`docs/plan.md` §7.4) and not one per rule.
pub(crate) fn book(
    core: &mut Core,
    replica: ReplicaId,
    kind: OpKind,
    deadline: Instant,
    effects: &mut Vec<Effect>,
) -> OpId {
    let op = core.next_op();
    core.ops.insert(
        op,
        Op {
            target: replica,
            kind,
            deadline,
        },
    );
    arm(core, deadline);
    effects.push(Effect::StartOp {
        op,
        replica,
        kind,
        credit_mib: 0,
    });
    op
}

/// A replica's model name, as the log lines and the Python's `_park` print it.
pub(crate) fn name(core: &Core, replica: ReplicaId) -> String {
    core.replicas
        .get(&replica)
        .and_then(|entry| core.models.get(&entry.model))
        .map_or_else(String::new, |model| model.name.clone())
}

/// The op an answer names and the replica it ran on, or `None` where the op is
/// gone - a stale completion, which `crate::core::dispatch` logged and which
/// folds nothing (design.md §4.1).
///
/// Both of this module's answer handlers open with it: [`old::answered`] (S7,
/// R3.2) and [`evict::answered`] (R3.4). It is one function and not two copies of
/// the same lines because `tools/check.sh --only dup` runs `jscpd` over
/// `crates/` at `minLines: 12` and a threshold of 0 (`.jscpd.json`), and the two
/// heads were the same twelve.
pub(crate) fn answered_record(core: &Core, op: OpId) -> Option<(Op, ReplicaId)> {
    let record = core.ops.get(&op)?;
    Some((record.clone(), record.target))
}

/// Arm the core's next deadline at `at`, keeping the earlier of the two
/// (design.md §4.1: `next_deadline` is the actor's promise of the next `Tick`).
/// A deadline that has already passed is left to the `Tick` that owes it
/// (`docs/design.md` §4.1, M9).
pub(crate) fn arm(core: &mut Core, at: Instant) {
    core.next_deadline = Some(core.next_deadline.map_or(at, |now_at| now_at.min(at)));
}

/// A park or an evict finished (rules S7, R3.2, R3.4): the op's kind picks the
/// answer, as [`crate::core::dispatch`] routes it here.
///
/// The cache books take the answer, a busy park is retried until
/// `PARK_BUSY_WAIT_S` and then the replica is ended instead, and a park that
/// fitted hands the swap under way back so the new model starts (S1 step 5's end).
pub fn on_op_done(core: &mut Core, op: OpId, result: Result<OpResult, Outcome>, now: Instant) -> Vec<Effect> {
    let mut effects = Vec::new();
    // `crate::core::dispatch` only calls this for an op the table still holds.
    let Some(kind) = core.ops.get(&op).map(|record| record.kind) else {
        return effects;
    };
    // The answer is moved into the one owner its kind names, so the handler that
    // folds it consumes it (`crate::core::dispatch` owns this signature).
    match kind {
        OpKind::Park => old::answered(core, op, result, now, &mut effects),
        OpKind::Evict => evict::answered(core, op, result, now, &mut effects),
        // The other kinds answer nothing here. `Load`/`Unload` belong to
        // `schedule` and `Sleep`/`WakeFromSleep` to `sleep`, and `dispatch` routes
        // them there. A parked replica is woken by a `Load` under `LoadKind::Wake`
        // (S1 step 3, rule R3.3) - there is no `OpKind::Wake` (task A9).
        OpKind::Load | OpKind::Unload | OpKind::Sleep | OpKind::WakeFromSleep => {}
    }
    effects
}

/// The core's deadline (rules S7, R3.2): a park whose busy bound has run out is
/// ended instead of parked, and the retry's look is what arms it.
pub fn on_tick(core: &mut Core, now: Instant) -> Vec<Effect> {
    old::on_tick(core, now)
}

/// A process was observed gone (design.md §4.1, rule R3.4): a parked copy whose
/// engine ended by itself leaves the books, with no evict call - the engine is
/// already gone (`prune`, `serve/router.py` L1609-1615).
pub fn on_process_exited(core: &mut Core, pid: u32, generation: Generation, now: Instant) -> Vec<Effect> {
    evict::on_process_exited(core, pid, generation, now)
}
