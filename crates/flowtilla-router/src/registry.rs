//! The start-up registry: registering after listen and per-model refusal
//! (`docs/plan.md` §6, task 12c).
//!
//! The server listens with one slot per configured model already `starting`,
//! so the page and `/v1/models` answer at once; each model's checks then run
//! and its slot turns `ready` or `failed` - a model that cannot be served is
//! refused alone, a start whose every model failed is fatal. A request whose
//! model is not registered yet waits at most [`crate::bounds::REGISTER_WAIT_S`]
//! and is then answered with the Python's start-up 503, and the routes that
//! need a model answer the same 503 with `Retry-After` while the server is
//! starting. Name resolution - the requested name to a `ModelId` - is the
//! slot's own rule ([`Slot::answers_to`]).
//!
//! The registry is pure state beside the `Core`, like everything else the
//! actor owns: no threads and no clock of its own - waits stand parked and are
//! answered by a registration or by [`Registry::tick`] with the actor's `now`,
//! and the core only ever sees the `Join` of a model that is registered
//! (`crate::schedule::on_join` holds the same boundary).
//!
//! The file split (past the 400-line mark, like `crate::schedule`): this root
//! keeps the `Core` handlers the dispatch calls and the re-exports;
//! [`slots`] holds the slots, the registry's state and everything that moves
//! it - the wait, the wake and the registration pass; [`wait`] holds the
//! answer a waiting request gets, and [`checks`] what a pass leaves behind
//! and the start-up load failure's decision. A submodule reaches the core,
//! the bounds and the siblings below it in that order, and never back up into
//! this root, so the module graph stays acyclic -
//! `tools/router-layers.toml` carries the entries.

use std::time::Instant;

use crate::core::state::Core;
use crate::core::types::{Effect, Generation, ReplicaId};

mod checks;
mod slots;
mod wait;

pub use checks::{start_load_failure, Pass, StartLoad};
pub use slots::{Checked, FailedModel, ModelRow, Registry, Slot, SlotEntry, SlotState, StartupFrame, StartupStatus};
pub use wait::Await;

/// An engine was spawned: the replica's pid tree joins the books and the model's
/// start-up registration moves on (rules T13, 12c).
///
/// The pid tree is the part the card choice reads (rule R1.2 `_own_pids`): the
/// engine's own pid first, then its sidecars, kept while the replica's process is
/// alive - a Parked or Asleep engine included - and cleared when it exits, so a
/// sidecar and a sleeping engine are never read as outside processes. The
/// start-up registration around it (register after listen, the per-model
/// refusal) is this module's [`Registry`]: the spawned engine of a start-up
/// slot is the Service whose names [`Registry::ready`] records; the
/// registration pass that gets here is [`Registry::run_checks`].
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
    // The start-up registration itself is the `Registry`'s, beside the core:
    // a spawned engine belongs to a model the core already knows, so there is
    // nothing of a start-up slot to move here.
    Vec::new()
}

/// A process was observed gone (rule R3.4, `docs/design.md` §4.1): the replica
/// whose state names it goes Cold and the op it carries fails, so the model's
/// row says `failed` and the next request restarts it (F7).
///
/// The pid tree is the part owned here (rule R1.2): a process the router observed
/// gone is no longer the router's, so its tree leaves the books and its memory is
/// no longer counted as the router's own. The replica going Cold and its op
/// failing belong to the worker's supervision of the op the state carries
/// (`crate::core::dispatch`'s deadline sweep is the core's own bound until
/// task 12b's supervision lands); a start-up slot never reaches this: its
/// engine is started only after its model is registered, which is the
/// [`Registry`]'s decision, not the core's.
pub fn on_process_exited(core: &mut Core, pid: u32, _generation: Generation, _now: Instant) -> Vec<Effect> {
    // The tree is per replica and pids are never shared (the invariant checks it),
    // so at most one tree names the pid that went; the rest stand.
    core.pids.retain(|_replica, tree| !tree.contains(&pid));
    Vec::new()
}
