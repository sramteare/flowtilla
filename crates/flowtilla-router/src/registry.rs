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
//! The registry is pure state the actor owns - not a `Core` field: the parked
//! requests are reply channels, which the pure core must never see, and the wait
//! is a pre-core admission the core has no event for. The one thing a
//! registration owes the core - the model joining its books - is an event: the
//! actor reaches [`Core::handle`] with an `Event::Registered` that
//! [`crate::core::dispatch`] gives to [`on_registered`] (`crate::schedule::on_join`
//! holds the same boundary: the core only ever sees the `Join` of a registered
//! model), so the actor stays the `Core`'s only writer and the invariant checker
//! runs over the new model. The actor task is the one
//! owner (`docs/design.md` §3.1): it drives the registration, gates a `Join`
//! or `Load` for a slot that has not registered through
//! [`Registry::await_model_id`] - held at most `REGISTER_WAIT_S`, answered by
//! a registration or by [`Registry::tick`] with the actor's `now` - and
//! publishes a [`StartupView`] of the state for the HTTP layer to read,
//! name-resolution and the start-up 503 included, the way the core keeps the
//! sampler's last `Hw` snapshot. No threads and no clock of its own.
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

use crate::core::state::{Core, Model};
use crate::core::types::{Effect, Generation, ModelId, ReplicaId, ReplicaState, TurnState};

mod checks;
mod slots;
mod wait;

pub use checks::{start_load_failure, Pass, StartLoad};
pub use slots::{
    Checked, FailedModel, ModelRow, Registry, Slot, SlotEntry, SlotState, StartupFrame, StartupStatus, StartupView,
};
pub use wait::Await;

/// A start-up slot's model joins the core's books (rule 12c, `add_service`): the
/// registration pass's `Registry.ready` reaches the core as an
/// [`Event::Registered`](crate::core::types::Event::Registered), dispatched here
/// through [`crate::core::dispatch`] so the actor stays the `Core`'s only writer
/// and the invariant checker (`core::invariants`) runs over the model it just
/// took. A model the start-up wiring staged ([`Core::staged`],
/// [`Setup::stage_model`](crate::api::Setup::stage_model)) is installed here
/// with the entry and replicas it reserved, under the slot's name - the Python
/// joins the model to services, engines, pools, front and current only when
/// `add_service` runs at READY (`serve/router.py` 699-713 @ basalt 0db0a4faa).
/// A slot that ends FAILED never reaches here: its staged entry stays in
/// `core.staged`, unread by anything but this install, and the model is in no
/// book (the refused model of `serve/router.py` 726-735, answered to the 503
/// of `serve/handler.py` 874-875). Without a staged entry the first model
/// registered stands with the Service's own name and no replicas (the start-up
/// wiring that gives it an engine is phase 2); re-taking a known id renames it
/// in place - the alias the slot carried until the Service was read.
pub fn on_registered(core: &mut Core, model: ModelId, name: String, _now: Instant) -> Vec<Effect> {
    if let Some(staged) = core.staged.remove(&model) {
        for (replica, entry) in staged.replicas {
            core.replicas.insert(replica, entry);
        }
        let mut entry = staged.entry;
        entry.name.clone_from(&name);
        core.models.insert(model, entry);
    } else {
        core.models
            .entry(model)
            .and_modify(|entry| entry.name.clone_from(&name))
            .or_insert_with(|| Model::new(name, Vec::new(), Vec::new()));
    }
    // The first model the books take is the front, and never again
    // (`serve/router.py` 706-708 @ basalt 0db0a4faa: `add_service` sets
    // `_front` only while it is `None` - not the config's first, not the
    // lowest id).
    if core.front.is_none() {
        core.front = Some(model);
    }
    Vec::new()
}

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
    generation: Generation,
    pids: Vec<u32>,
    _now: Instant,
) -> Vec<Effect> {
    // The load's own pid is the tree's first: it goes into the state that
    // carries the load (below).
    // The load's own pid goes into the state that carries the load, so the
    // replica that owns the process can be read off it (rule T13 step 8,
    // `Loading.pid`: "The process, once it was spawned"). Without it a load
    // that hangs *after* its spawn reads as a replica with no process, and the
    // op's deadline sweep (§4.5, `crate::core::dispatch`'s sweep) sends it to
    // `Cold` with no `Effect::Kill`: the engine the router started would keep
    // its memory forever. A report of another generation belongs to a start the
    // replica has already left (M5: an older generation is refused) and books
    // nothing on the load that is running now.
    let main = pids.first().copied();
    // A restart replaces the tree: the new start's pids are the ones the router
    // owns from now on, and the previous start's are gone with its process.
    core.pids.insert(replica, pids);
    let Some(entry) = core.replicas.get_mut(&replica) else {
        return vec![Effect::Log {
            line: format!("a spawn of {generation:?} named replica {replica:?}, which the core does not have"),
        }];
    };
    match &mut entry.state {
        ReplicaState::Loading {
            pid,
            generation: running,
            ..
        } if *running == generation => {
            *pid = main;
            Vec::new()
        }
        ReplicaState::Loading { .. } => vec![Effect::Log {
            line: format!("a spawn of {generation:?} arrived while replica {replica:?} loads at another generation"),
        }],
        // No load is running on it: the tree is booked (above) and the state
        // carries no pid slot - a `Parked` or `Asleep` engine's process is read
        // from the tree (rule R1.2), and a state that owns no load op owns no
        // spawn.
        ReplicaState::Cold
        | ReplicaState::Resident { .. }
        | ReplicaState::Parked { .. }
        | ReplicaState::Asleep { .. }
        | ReplicaState::Waking { .. }
        | ReplicaState::Parking { .. }
        | ReplicaState::Sleeping { .. }
        | ReplicaState::Unloading { .. }
        | ReplicaState::Exiting { .. }
        | ReplicaState::Killing { .. }
        | ReplicaState::Stuck { .. } => Vec::new(),
    }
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
    let named = core
        .pids
        .iter()
        .find(|(_, tree)| tree.contains(&pid))
        .map(|(replica, _)| *replica);
    // "Exited, not yet ended" (the review's A-H2): a resident with a turn still
    // running on it cannot leave `Resident` - `RunningTurnNotResident` refuses any
    // other state under one - so the tree is left EMPTY rather than dropped. The
    // empty tree is what `Core::pids` documents and what
    // `schedule::grant::engine_lives` reads; `schedule::fail::end_corpse` takes the
    // entry back out when it ends the replica on its last turn's leave.
    let exited_not_ended = named.is_some_and(|replica| {
        core.replicas
            .get(&replica)
            .is_some_and(|entry| matches!(entry.state, ReplicaState::Resident { .. }))
            && turn_running_on(core, replica)
    });
    if exited_not_ended {
        // `named` is `Some` exactly where `exited_not_ended` is, and the tree that
        // named the pid is the one that goes empty.
        if let Some(replica) = named {
            core.pids.insert(replica, Vec::new());
        }
        return Vec::new();
    }
    core.pids.retain(|_replica, tree| !tree.contains(&pid));
    Vec::new()
}

/// Whether any turn still runs on `replica` (T11's lease names it).
///
/// The registry reaches the core and its own submodules and nothing else
/// (`tools/router-layers.toml`: `registry = ["core", "registry"]`), so this is
/// `schedule::fail::running_on`'s reading made here rather than imported: the
/// turns carry the replica their lease names, and neither is a counter that could
/// drift from the state it describes.
fn turn_running_on(core: &Core, replica: ReplicaId) -> bool {
    core.turns
        .values()
        .any(|entry| matches!(&entry.state, TurnState::Running { replica: at, .. } if *at == replica))
}
