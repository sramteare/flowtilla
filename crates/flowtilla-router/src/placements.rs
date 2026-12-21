//! Placements on the router: lifecycle, lone placement and model card sets
//! (`docs/plan.md` §6, tasks 8a-8b).
//!
//! `choice` is the reading - what the router picks, where it stands, what
//! clashes (rules R1.4-R1.7, S6, single source). This module is the lifecycle
//! around that reading: the place a `/v1/load` command makes (rule F9), the
//! engine's `use` of a placement, which ends the placement it leaves (rule
//! R1.8's `Service.use`), and what a death or a failed load does to the
//! placement it stood on (rule F7). It adds no `Effect` variant: ending a
//! non-`Resident` placement's processes is [`Effect::Kill`] for each pid of
//! its engine's process tree (rule R1.2: the tree is what the router
//! started), which is the effect `run_effect` already knows how to run,
//! and the books move with the observed [`Event::ProcessExited`] like any
//! other ending (M5, design.md §4.1). A `Resident` replica's ending is
//! instead an `Unload` op through [`crate::schedule::fail::open_unload`]
//! (the `QUIT` ladder), whose `OpDone` moves it `Cold`.

use std::time::Instant;

use crate::bounds::{OP_DEADLINE, QUEUE_DEADLINE};
use crate::choice;
use crate::core::state::Core;
use crate::core::transitions::{replica_generation, replica_op, replica_pid};
use crate::core::types::{
    Effect, Generation, Load, LoadKind, ModelId, Op, OpId, OpKind, Outcome, PlacementId, ReplicaId, ReplicaState,
    Reply, RoomCheck, Turn, TurnKind, TurnState,
};
use crate::ram;

/// The message the Python answers a model control with while requests of the
/// model are active or queued (F9: the handler raises `ModelBusy` when the
/// model's fifo is held or its status says busy/queued, `serve/handler.py`
/// L691-697).
const LOAD_BUSY: &str = "a request is running or queued";

/// The message the Python refuses a turn with while the GPU control is held
/// (T2 step 2, E1); a `/v1/load` whose turn has already passed answers the same
/// refusal, since the load runs under that control (rule F9, E2).
const GPU_CONTROL_HELD: &str = "GPU control is held; POST /wake before using the model";

/// `/v1/load` of a model (rule F9): the handler's load takes a normal turn -
/// booked here, in the queue's order behind the work ahead of it, as a
/// request's is (T1) - after the refusals that come before any turn: the sleep
/// gate, the nowhere (R1.10), and the busy check the Python raises `ModelBusy`
/// with (`serve/handler.py` L691-697). The turn is the command's: the actor
/// keys its answer channel by it (`docs/design.md` §3.2), and the answer is the
/// load's end's - `schedule`'s load-turn hooks answer it when the load ends,
/// and the grant answers it at once where the model needed no load - and the
/// turn leaves with the answer, as the handler's finally leaves it
/// (`serve/handler.py` L880-881).
///
/// The place ([`place`]) runs with the command: R3.7's held-parked eviction
/// happens here, at the one call site the reserve test drives, and an engine
/// must not run unplaced. The weights load itself is the worker pass's from
/// here (`schedule::schedule`'s load hook, or the swap to a head that is not
/// current), on the placement this placed.
///
/// Python: the handler's `/v1/load` body (`serve/handler.py` L674-700) after
/// `_take_turn`: the refusals and the place before the load waits, and
/// `ensure_loaded`'s 200 is the answer the load's end carries. A model the core
/// does not know is not registered yet: the handler holds the request for it
/// and sends this `Load` only once it is (task 12c, as in `schedule::on_join`),
/// so nothing is booked or answered here.
pub fn on_load(core: &mut Core, load: &Load, now: Instant) -> Vec<Effect> {
    if !core.models.contains_key(&load.model) {
        return Vec::new();
    }
    // E2 / F9: while the GPU control is held no engine may start, the same
    // refusal the load's own turn would have got at join (T2 step 2).
    if core.sleep.external_sleep.is_some() || core.sleep.op.is_some() {
        return vec![Effect::Reply(Reply::Error {
            error: Outcome::GpuBusy {
                message: GPU_CONTROL_HELD.to_string(),
                engine_refused: false,
            },
        })];
    }
    // F9 / R1.10: `place()` first - a model with nowhere to load is refused at
    // once, before the busy check and before any engine starts.
    if let Some(message) = choice::nowhere(core, load.model) {
        return vec![Effect::Reply(Reply::Error {
            error: Outcome::GpuBusy {
                message,
                engine_refused: false,
            },
        })];
    }
    let mut effects = place(core, load.model, now);
    // F9: busy - a request of the model running or queued - refuses the load
    // with `ModelBusy` once the placement stands (`serve/handler.py`
    // L691-697). Another `/v1/load` turn of the model is no request: it queues
    // behind this one, as the Python's second load does.
    if core.running_by.get(&load.model).copied().unwrap_or(0) > 0
        || core.queue.iter().any(|turn| {
            core.turns
                .get(turn)
                .is_some_and(|entry| entry.model == load.model && entry.kind != TurnKind::Load)
        })
    {
        effects.push(Effect::Reply(Reply::Error {
            error: Outcome::ModelBusy {
                message: LOAD_BUSY.to_string(),
            },
        }));
        return effects;
    }
    // F9: the handler's load takes a normal turn (T1), booked here so the
    // actor's reply channel is keyed by it, and queued behind the work ahead
    // of it, as a request's is. The load holds nothing: it is no request, as a
    // preload's is not (F8), and the running totals never count it.
    core.turns.insert(
        load.turn,
        Turn {
            model: load.model,
            kind: TurnKind::Load,
            holds: false,
            own_generation: false,
            state: TurnState::Queued {
                at: now,
                // The queue deadline the Python does not have (design.md §8,
                // M6), as every queued turn's.
                deadline: now + QUEUE_DEADLINE,
            },
            error: None,
            session: None,
            prefix: String::new(),
            live: None,
        },
    );
    core.queue.push_back(load.turn);
    // The handler stamps `last_request_at` on the load that ran (F10 reads it
    // for the idle bound, `serve/handler.py` L699).
    if let Some(entry) = core.models.get_mut(&load.model) {
        entry.last_request_at = Some(now);
    }
    effects
}

/// `Router.place(svc)` (R1.8, `serve/router.py` L502-513): a model with nowhere
/// to load is refused (R1.10), a parked copy standing on a card the router may
/// not use ends first (R3.7), and the model is then placed (`choice::place`).
///
/// The reap of holds whose holder exited (`_reap_holds`) is the reports'
/// (R2.7: `HolderExited` and `PidLiveness`), not a place's: the books are
/// already reaped by the time this reads them.
///
/// T6's `waiting_before` list is the worker pass's read; the load command ran
/// after its own turn was waited for, and the models queued before that turn
/// are the ones a load beside must not take cards from - read here the same way
/// `schedule::coresident::waiting_before` reads it (that list is private to the
/// worker; this is the one read outside it, and `tests/card_choice.rs` pins the
/// worker's).
///
/// `PL1a` (R1.8): Python's `_place` calls `svc.use(placement)` right after it
/// records its choice (`serve/router.py` L622-640 @ basalt 0db0a4faa), so the
/// placement's cards - and the engine of the placement it leaves - move with
/// the choice and a fresh load takes the placement's cards. `choice::place`
/// stays the pure reading (`tools/router-layers.toml`: the choice never reaches
/// back into `placements`), so the `use` half of `_place` is composed here,
/// where the lifecycle lives: [`choice::place`] records the choice and moves
/// `active` when and only when it places, so a model whose placement moved is
/// handed to [`use_placement`] - the one that ends the placement it leaves and
/// joins the replica's cards to the placement's - and a model that stands where
/// it stands is moved by nothing (no Kill, no encoder change;
/// `tests/placements.rs` pins both halves).
pub fn place(core: &mut Core, model: ModelId, now: Instant) -> Vec<Effect> {
    if let Some(message) = choice::nowhere(core, model) {
        return vec![Effect::Reply(Reply::Error {
            error: Outcome::GpuBusy {
                message,
                engine_refused: false,
            },
        })];
    }
    let mut effects = Vec::new();
    crate::park::evict::end_held_parked(core, model, now, &mut effects);
    let standing = core.models.get(&model).and_then(|entry| entry.active);
    effects.extend(choice::place(core, model, &waiting_before(core, model)));
    // `choice::place` moves `active` only when it places: the same reading is
    // the signal that `_place` reached `svc.use` (PL1a, R1.8).
    let moved = core.models.get(&model).and_then(|entry| entry.active);
    if moved != standing {
        if let Some(placement) = moved {
            effects.extend(use_placement(core, model, placement, now));
        }
    }
    effects
}

/// `Service.use(placement)` (R1.8, `serve/service.py` L693-708): the model
/// moves to this placement's engine, and the placement it leaves is ended -
/// engine and encoder together, which at the Core are the pids of the engine's
/// process tree (R1.2).
///
/// A `Resident` replica's ending is not a kill: the Python's comment says
/// this never happens while the engine is loaded, but nothing enforced
/// that, and a `QUIT` write (minutes with a disk conversation tier) must
/// not be cut by a signal. So a `Resident` replica's ending opens through
/// the one door for an unload ([`crate::schedule::fail::open_unload`]):
/// the replica moves to `Unloading` and the actor runs the backend's
/// `unload` (`QUIT` and wait, then terminate, then kill), and its
/// `OpDone` moves it `Cold` as every other ending does. No kill is
/// emitted for it. Non-`Resident` replicas keep today's behaviour: the
/// pids of their state and process tree are killed, and the books move
/// with the exit reported back as (rule F7's dead-engine step).
///
/// A `Resident` replica's books do not move yet: the replica is recorded
/// in [`Core::moving`] with the placement it moves to, and `active` and
/// that replica's `cards` still stand on the placement the engine is
/// ending from, so the old card still reads as taken while the engine
/// writes its conversations (up to the `QUIT` ladder's bound). The
/// ending's `OpDone` moves them, and only then, in
/// `crate::schedule::on_op_done`. A model with no `Resident` replica
/// moves at once, as before.
pub fn use_placement(core: &mut Core, model: ModelId, placement: PlacementId, now: Instant) -> Vec<Effect> {
    let Some(entry) = core.models.get(&model) else {
        return Vec::new();
    };
    if !entry.placements.contains(&placement) {
        return Vec::new();
    }
    let standing = core.placements.get(&placement).and_then(|one| one.cards.clone());
    let replicas: Vec<ReplicaId> = entry.replicas.clone();
    let mut effects = Vec::new();
    let mut seen: Vec<u32> = Vec::new();
    let mut deferred: Vec<ReplicaId> = Vec::new();
    for replica in &replicas {
        if core.moving.contains_key(replica) {
            // A move is already in flight for this replica: its end is
            // running, so it is neither killed nor unloaded again; only the
            // destination it will land on changes.
            core.moving.insert(*replica, placement);
            deferred.push(*replica);
            continue;
        }
        if core
            .replicas
            .get(replica)
            .is_some_and(|one| matches!(one.state, ReplicaState::Resident { .. }))
        {
            // The QUIT ladder, not a kill: the ending is an op in flight
            // (`Unloading`), and its answer moves the replica `Cold` and
            // only then moves the books to the placement recorded here.
            if crate::schedule::fail::open_unload(core, *replica, now, &mut effects).is_some() {
                core.moving.insert(*replica, placement);
                deferred.push(*replica);
            }
            continue;
        }
        if let Some(one) = core.replicas.get(replica) {
            if let Some(pid) = replica_pid(&one.state) {
                if !seen.contains(&pid) {
                    seen.push(pid);
                    crate::schedule::fail::kill(&mut effects, pid);
                }
            }
        }
        if let Some(tree) = core.pids.get(replica) {
            for &pid in tree {
                if !seen.contains(&pid) {
                    seen.push(pid);
                    crate::schedule::fail::kill(&mut effects, pid);
                }
            }
        }
    }
    if deferred.is_empty() {
        if let Some(entry) = core.models.get_mut(&model) {
            entry.active = Some(placement);
        }
    }
    // `gpu_indices` joins the placement's engine's cards (R1.8's `use`); a
    // placed model is judged on the placement anyway (S6), and an encoder card
    // of the old placement leaves with it. A deferred `Resident` replica's
    // cards wait for its ending's answer, with `active` above.
    for replica in &replicas {
        if deferred.contains(replica) {
            continue;
        }
        if let Some(one) = core.replicas.get_mut(replica) {
            one.cards.clone_from(&standing);
        }
    }
    effects
}

/// A process was observed gone (rule F7): the replica whose state names it is
/// the engine that died - a sidecar is never in a state, only in the tree the
/// registry retires first (R1.2, the dispatch order). A non-resident's engine
/// died: the replica goes Cold and its next `place` picks again, because
/// `_placement_of` steps 5-6 read `loaded()` off this state (R1.7) - so it may
/// move to a free card, and nothing is drained for it.
///
/// A resident's engine died: the decision is per REPLICA and not per model (the
/// review's A-H2) - the engine that died is this replica's, and what the rest of
/// the model does is no business of it. With no turn of its own running here the
/// one owner of ends ([`crate::schedule::fail::end_corpse`]) ends it at once:
/// `Cold`, its placement and its pick ended, and the registry's "exited, not yet
/// ended" entry taken back out - whatever other engines of the model are serving,
/// so a pool's R1 dying beside a serving R2 goes Cold on this report and not on
/// some later leave of a turn it never had.
///
/// A resident whose engine died mid-request is the one case the invariant
/// `RunningTurnNotResident` holds: it stays `Resident` on the registry's empty
/// tree (`Core::pids` carries the meaning and `schedule::grant::engine_lives` is
/// the reading, so neither the grant nor the restart serves on it) and
/// `schedule::on_leave` ends it once that turn leaves.
///
/// A replica whose state carries a live op is left where it is: the actor
/// reports the failure of the op the state carries (design.md §3.3), and that
/// answer is the cleanup's (`on_failed_load`, through the failed load's
/// `OpDone` - the call `schedule` owes it, reported with this task); a swap's
/// target left unaccounted is exactly the invariant `SwapTargetUnknown`
/// refuses, so this handler moves no op state.
///
/// The states that name a process and no longer serve - `Stuck`, the corpse an
/// ending that ran out its signals left, and `Killing`/`Exiting`, the signals
/// still running - are ended by the failure owner
/// ([`crate::schedule::fail::end_corpse`]): the report is the only time the death
/// is said, so a state that names the pid has to answer it here or the model is a
/// corpse the worker can never load again - `start_swap` finds no state an op
/// opens on, and the head wedges to the queue deadline instead of restarting
/// (`Routing::test_a_stuck_replica_whose_process_exited_goes_cold_...`).
pub fn on_process_exited(core: &mut Core, pid: u32, generation: Generation, _now: Instant) -> Vec<Effect> {
    // A report naming an older generation is stale (M5): the replica has
    // started since, and that start owns the process this report names no
    // more than its state does.
    let Some((replica, corpse)) = core.replicas.iter().find_map(|(id, entry)| {
        (replica_pid(&entry.state) == Some(pid) && replica_generation(&entry.state) == Some(generation)).then_some({
            (
                *id,
                matches!(
                    entry.state,
                    ReplicaState::Stuck { .. } | ReplicaState::Killing { .. } | ReplicaState::Exiting { .. }
                ),
            )
        })
    }) else {
        return Vec::new();
    };
    // The states that name a process and no longer serve are ended by the failure
    // owner: this report is the only time the death is said, so a state that
    // names the pid has to answer it here or the model is a corpse the worker
    // can never load again (`start_swap` finds no state an op opens on, and the
    // head wedges to the queue deadline).
    if corpse {
        crate::schedule::fail::end_corpse(core, replica);
        return Vec::new();
    }
    let resident = core
        .replicas
        .get(&replica)
        .is_some_and(|entry| matches!(entry.state, ReplicaState::Resident { .. }));
    if !resident {
        // Not a resident: a state that carries a live op is its owner's, and the
        // states that name a corpse were ended above.
        return Vec::new();
    }
    // The review's A-H2, decided per REPLICA and not per model: the engine that
    // died is this replica's and what the rest of the model does is no business of
    // it. With no turn of its own running here the replica is ended at once -
    // `Cold`, its placement and its pick ended, the registry's "exited, not yet
    // ended" entry taken back out - whatever other engines of the model are
    // serving, so a pool's R1 dying beside a serving R2 goes Cold on this report
    // and not on some later leave of a turn it never had.
    //
    // A replica that DOES have its own turn running is the one case
    // `RunningTurnNotResident` holds: it stays `Resident` on the registry's empty
    // tree, and `schedule::on_leave` ends it when that turn leaves.
    if crate::schedule::fail::running_on(core, replica) {
        return Vec::new();
    }
    crate::schedule::fail::end_corpse(core, replica);
    Vec::new()
}

/// A load that failed ends the placement it tried (rule F7's failed-load
/// cleanup, `Router.load`'s exception path through `Service.unload`): the
/// placement goes, the pick goes with it ("it did not load: the next try picks
/// again", R1.9), and the processes the failed start brought up - the engine
/// and the encoder that started before it (R1.2) - are ended.
///
/// The body lives with the failure owner (`schedule::fail::end_placement`): the
/// owner is the one function every failure path calls and this module is the one
/// every caller may reach, so the F9 path below and the owner's own release step
/// run the same books. The failed *batch* is F1's (task 5e): the refused turns
/// and the swap record move there, and `schedule` is to call this in the same
/// step it fails the batch (the exact call is reported with this task). An
/// engine that cannot be ended keeps its placement counted: that is the
/// supervision report the Kill has no answer yet (task 12b), not something this
/// cleanup can see.
///
/// A parked or asleep engine is not woken to be ended (R1.7 step 3, F7: a
/// blocked wake touches nothing); the placement of a model with none of its
/// copies standing is simply dropped.
///
/// Every failure of an F9 start owes it, the one the deadline sweep reports
/// included: `schedule::on_op_done`'s F9 arm runs it whatever the bound, so a
/// start that overran leaves no `active` placement behind either (F9's RAM
/// refusal below runs the same call).
pub fn on_failed_load(core: &mut Core, model: ModelId, now: Instant) -> Vec<Effect> {
    crate::schedule::fail::end_placement(core, model, now)
}

/// Start the weights load of the model's engine, if it is not up and nothing
/// else runs on it (F9's `ensure_loaded`): the load op joins the core's table
/// with its deadline and the replica moves to the state that carries it
/// (design.md §4.1), on the placement the model now stands on (R1.8's `use`
/// already moved it).
///
/// The worker pass runs it where the head of the queue is a [`TurnKind::Load`]
/// turn of the current model (`schedule::schedule`'s load hook): the load
/// command's own engine, which no other pass starts - the swap would only open
/// for a head that is not current, and the grant needs an engine the load has
/// not started yet. The load's end answers the turn (`schedule::on_op_done`).
///
/// The room the load needs is made before its engine starts, as it is on the swap's
/// step 7 (rule R4.6; R4.2: `Service._ensure_loaded` calls `before_weights` right
/// before the engine start, and a wake is not one). A load held for RAM keeps its
/// claim and decides again on the next event, which is what the pass runs it on.
///
/// - `Cold`: nothing runs - load.
/// - `Resident { pid: None, .. }` with no drain: the engine died unobserved
///   (`types.rs`: "None where it died without being observed"), and
///   `ensure_loaded` restarts it - this is the path of `test_v1_load_does_not_
///   move_a_resident_off_its_placement` and its `test_a_dead_engine_...` sister.
/// - `Resident { pid: Some(..), .. }`: the engine is up; nothing is asked.
/// - Anything else (loading, waking, parking, sleeping, ending) belongs to its
///   owner; a parked or asleep copy wakes through the sleep module's ops
///   (R3.3, E1), never through this one, and a blocked wake touches no
///   placement (F7).
///
/// ## What comes back, and why the start is not here
///
/// The room check is this module's (rule R4.6, the same check S1 step 7 runs), but
/// the **VRAM gate is the worker pass's**: R1.3's sibling (`--min-free-vram-mib`,
/// `serve/service.py` L485-496) applies to *every* weights start and its one owner
/// is [`crate::schedule::vram`], which `placements` may not reach
/// (`tools/router-layers.toml`: `placements` reaches the core, the bounds,
/// `choice`, `park`, `ram` and `schedule::fail`, and nothing of `schedule`'s). So
/// this claims the load, makes its room and hands the start back for the caller to
/// gate; the review's MEDIUM 4 is what that missing gate cost - an F9 start of the
/// current model went out at once with no wait and no `GpuBusy` refusal.
///
/// Returns the effects the claim and the room check made, and the engine start they
/// earned - the op and the replica it runs on - or `None` where nothing was claimed,
/// the room is being made, or the load is refused.
pub(crate) fn load_engine(core: &mut Core, model: ModelId, now: Instant) -> (Vec<Effect>, Option<(OpId, ReplicaId)>) {
    let Some(replica) = core
        .models
        .get(&model)
        .and_then(|entry| entry.replicas.first().copied())
    else {
        return (Vec::new(), None);
    };
    // A load held for room (rule R4.6 step 4) decides again here: its claim stands -
    // the replica is loading and its op is booked - so this is the same step the
    // first pass ran, with the room it was making and the reading that came back.
    let held = core.room.as_ref().is_some_and(|hold| hold.replica == replica);
    let open = matches!(
        core.replicas.get(&replica).map(|one| &one.state),
        Some(
            ReplicaState::Cold
                | ReplicaState::Resident {
                    pid: None,
                    draining: None,
                    ..
                }
        )
    );
    if !open && !held {
        return (Vec::new(), None);
    }
    let op = if held {
        core.replicas.get(&replica).and_then(|one| replica_op(&one.state))
    } else {
        claim_load_engine(core, model, replica, now)
    };
    let Some(op) = op else {
        return (Vec::new(), None);
    };
    let mut effects = Vec::new();
    match ram::check_load(core, model, replica, 0, now, &mut effects) {
        RoomCheck::Go => {}
        // The room is being made: the evict went out with the reading to decide on,
        // and no engine start goes out until it answers.
        RoomCheck::Hold => return (effects, None),
        RoomCheck::Refuse(error) => {
            refuse_load_engine(core, model, replica, op, &error, now, &mut effects);
            return (effects, None);
        }
    }
    (effects, Some((op, replica)))
}

/// F9's claim of one weights load: the op joins the core's table with its deadline
/// and the replica moves to the state that carries it (design.md §4.1), on the
/// placement the model now stands on (R1.8's `use` already moved it). `None` where
/// the replica is not in the books.
fn claim_load_engine(core: &mut Core, model: ModelId, replica: ReplicaId, now: Instant) -> Option<OpId> {
    let placement = core.models.get(&model).and_then(|entry| entry.active);
    let generation = core
        .replicas
        .get(&replica)
        .and_then(|one| replica_generation(&one.state))
        .unwrap_or_else(|| core.next_generation());
    let op = core.next_op();
    let one = core.replicas.get_mut(&replica)?;
    one.state = ReplicaState::Loading {
        op,
        placement,
        generation,
        pid: None,
        kind: LoadKind::Weights,
    };
    let deadline = now + OP_DEADLINE;
    core.ops.insert(
        op,
        Op {
            target: replica,
            kind: OpKind::Load,
            deadline,
        },
    );
    core.next_deadline = Some(core.next_deadline.map_or(deadline, |at| at.min(deadline)));
    Some(op)
}

/// R4.6 step 5's refusal on the F9 path (rules R4.10, F9 and F3): nothing was
/// started, so the load ends the way a failed one does - F7's cleanup of the
/// placement it tried, the raw failure on the model so its row says failed, and the
/// boot error kept for the requests that waited for that start - and the `/v1/load`
/// turns still waiting on it are answered with F2's text. The queue keeps its other
/// turns and the worker retries them.
fn refuse_load_engine(
    core: &mut Core,
    model: ModelId,
    replica: ReplicaId,
    op: OpId,
    error: &Outcome,
    now: Instant,
    effects: &mut Vec<Effect>,
) {
    core.room = None;
    core.ops.remove(&op);
    if let Some(entry) = core.replicas.get_mut(&replica) {
        entry.state = ReplicaState::Cold;
    }
    effects.extend(on_failed_load(core, model, now));
    let name = core
        .models
        .get(&model)
        .map_or_else(|| model.0.to_string(), |entry| entry.name.clone());
    let failure = crate::schedule::fail::load_failure(&name, error);
    core.errors.insert(model, error.to_string());
    core.boot_error.insert(model, failure.clone());
    crate::schedule::fail::fail_load_turns(core, model, &failure, effects);
}

/// The non-resident models queued before `model`'s first turn (rule T6), each
/// once, in the order it came; every one of them when the model has no turn
/// queued. This is the list `choice::place` reads so a load beside never takes
/// a card an earlier waiter needs (T14, M1); the worker reads its own copy in
/// `schedule::coresident`, which is private to the worker pass.
fn waiting_before(core: &Core, model: ModelId) -> Vec<ModelId> {
    let mut before: Vec<ModelId> = Vec::new();
    for turn in core.queue.iter().filter_map(|id| core.turns.get(id)) {
        if turn.model == model {
            break;
        }
        if !core.residents.contains(&turn.model) && !before.contains(&turn.model) {
            before.push(turn.model);
        }
    }
    before
}
