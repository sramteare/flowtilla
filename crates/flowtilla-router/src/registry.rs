//! The start-up registry: registering after listen and per-model refusal
//! (`docs/plan.md` §6, task 12c).

use std::time::Instant;

use crate::core::state::Core;
use crate::core::types::{Effect, Generation, ReplicaId};

/// An engine was spawned: the replica's pid tree joins the books and the model's
/// start-up registration moves on (rules T13, 12c).
///
/// The pid tree is the part the card choice reads (rule R1.2 `_own_pids`): the
/// engine's own pid first, then its sidecars, kept while the replica's process is
/// alive - a Parked or Asleep engine included - and cleared when it exits, so a
/// sidecar and a sleeping engine are never read as outside processes. The
/// start-up registration around it (register after listen, the per-model refusal)
/// is owned by task 12c (`docs/plan.md` §6).
pub fn on_spawned(
    core: &mut Core,
    replica: ReplicaId,
    _generation: Generation,
    pids: Vec<u32>,
    _now: Instant,
) -> Vec<Effect> {
    // A restart replaces the tree: the new start's pids are the ones the router
    // owns from now on, and the previous start's are gone with its process.
    core.pids.insert(replica, pids);
    // owned by task 12c (plan §6): the start-up registration
    Vec::new()
}

/// A process was observed gone (rule R3.4, `docs/design.md` §4.1): the replica
/// whose state names it goes Cold and the op it carries fails, so the model's
/// row says `failed` and the next request restarts it (F7).
///
/// The pid tree is the part owned here (rule R1.2): a process the router observed
/// gone is no longer the router's, so its tree leaves the books and its memory is
/// no longer counted as the router's own. The replica going Cold and its op
/// failing are owned by task 12c (`docs/plan.md` §6).
pub fn on_process_exited(core: &mut Core, pid: u32, _generation: Generation, _now: Instant) -> Vec<Effect> {
    // The tree is per replica and pids are never shared (the invariant checks it),
    // so at most one tree names the pid that went; the rest stand.
    core.pids.retain(|_replica, tree| !tree.contains(&pid));
    // owned by task 12c (plan §6): the replica goes Cold and its op fails
    Vec::new()
}
