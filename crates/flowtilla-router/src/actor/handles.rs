//! The command surface: `Router::spawn` and the `RouterHandle` every handler
//! talks to (`docs/plan.md` §6, task 12a; `docs/design.md` §3.1, §3.2).
//!
//! A handler never holds router state: it draws ids from the core's own never-
//! reused counters (`docs/design.md` §3.2, through [`RouterHandle::ids`]),
//! sends its command on the right one of the two channels, and awaits its
//! answer. A full bounded channel answers [`RouterError::Busy`] at once —
//! back-pressure, never an unbounded wait.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use flowtilla_engine::backend::LaunchSpec;
use flowtilla_hw::hardware::{Hardware, PidIdentity, Snapshot};
use tokio::sync::mpsc::error::TrySendError;
use tokio::sync::{mpsc, oneshot, watch};

use crate::actor::backend::{Hooks, ReplicaBackend};
use crate::actor::channel::{Msg, RegCmd, ReplyOwner, ReplyWaiter, RouterError};
use crate::actor::core_task::{Actor, Clock, ReplyRouter};
use crate::bounds::{stop_wait_for, WORK_QUEUE_CAPACITY};
use crate::core::state::Core;
use crate::core::types::{
    Card, Event, Generation, IdSource, Join, Load, ModelId, Place, PlacementId, Preload, Release, ReplicaId, Reserve,
    SleepControl, TurnId, TurnStart, Unload, Views,
};
use crate::records::RequestSummary;
use crate::registry::{Checked, Registry, StartupView};

/// The router's one actor: [`Router::spawn`] takes the `Core` and its backends
/// and returns the [`RouterHandle`]; the `Core` comes back out through
/// [`RouterHandle::stop`] so a shutting-down server can inspect what the
/// actor owned (design.md §3.1: one owner, messages in, effects out).
pub struct Router;

impl Router {
    /// Start the actor task. Must be called from inside a tokio runtime.
    ///
    /// `hardware` is the machine seam for `Effect::ReadRam` (and, once the
    /// sampler task lands, the periodic `Event::Hw`); `None` runs the router
    /// without machine readings. `hooks` are the kill and persist seams
    /// ([`Hooks`]).
    #[must_use]
    pub fn spawn(
        core: Core,
        backends: BTreeMap<ReplicaId, Arc<dyn ReplicaBackend>>,
        hardware: Option<Arc<dyn Hardware>>,
        hooks: Hooks,
    ) -> RouterHandle {
        Self::spawn_inner(core, None, BTreeMap::new(), backends, hardware, hooks)
    }

    /// Start the actor with the start-up registry (rule 12c, task 12c's
    /// wiring): the actor owns the registry like every other router state,
    /// gates a `Join` or `Load` naming a model that has not registered yet
    /// through it (bounded by `REGISTER_WAIT_S`), and publishes its state for
    /// the HTTP layer to read - name resolution, the shown model, and the
    /// start-up 503 all ride that published [`StartupView`].
    ///
    /// `None` is [`Router::spawn`]: a server without the start-up wiring
    /// resolves names through its own config and never waits, exactly as
    /// before the wiring.
    #[must_use]
    pub fn spawn_with_registry(
        core: Core,
        registry: Option<Registry>,
        backends: BTreeMap<ReplicaId, Arc<dyn ReplicaBackend>>,
        hardware: Option<Arc<dyn Hardware>>,
        hooks: Hooks,
    ) -> RouterHandle {
        Self::spawn_inner(core, registry, BTreeMap::new(), backends, hardware, hooks)
    }

    /// The spawn behind the two public ones: `launch_specs` is the launch-spec
    /// store keyed by `(model, placement)` - the model-wide specs the start-up
    /// wiring fills through [`crate::api::Setup::launch_spec`] (task 12c) and
    /// the per-placement ones through
    /// [`crate::api::Setup::placement_launch_spec`] (`PL1a`) - and that
    /// [`Actor::launch_spec`] reads when it builds a replica's launch spec
    /// (the placement's first, then the model-wide one); [`Router::spawn`] and
    /// [`Router::spawn_with_registry`] keep their signatures and pass the empty
    /// store.
    pub(crate) fn spawn_inner(
        core: Core,
        registry: Option<Registry>,
        launch_specs: BTreeMap<(ModelId, Option<PlacementId>), LaunchSpec>,
        backends: BTreeMap<ReplicaId, Arc<dyn ReplicaBackend>>,
        hardware: Option<Arc<dyn Hardware>>,
        hooks: Hooks,
    ) -> RouterHandle {
        let ids = core.ids().clone();
        let (cmd_tx, cmd_rx) = mpsc::channel(WORK_QUEUE_CAPACITY);
        let (report_tx, report_rx) = mpsc::unbounded_channel();
        let (reg_tx, reg_rx) = mpsc::unbounded_channel();
        let (stopped_tx, stopped) = watch::channel(None);
        let startup = registry.as_ref().map(|registry| watch::channel(registry.view()));
        let alive = Arc::new(AliveGuard {
            report_tx: report_tx.clone(),
        });
        // The engines are shared with the handle, immutable after this point, so
        // a handler of a granted turn reaches its replica's engine without a
        // lock (`docs/design.md` §3.1: the handler never holds router state, and
        // the engine is not router state). The generations ride a `watch` the
        // actor publishes: a last value, never a lock (§3.4).
        let backends = Arc::new(backends);
        let published = Actor::seed_generations(&core);
        let (generations_tx, generations) = watch::channel(published.clone());
        // F11's `stopping`: one atomic shared by the actor and this handle,
        // false until a `Stop` is filed with the actor.
        let stopping = Arc::new(AtomicBool::new(false));
        let actor = Actor {
            core,
            clock: Clock::new(),
            backends: Arc::clone(&backends),
            generations_tx: generations_tx.clone(),
            published,
            hardware,
            hooks,
            cmd_rx,
            report_rx,
            report_tx: report_tx.clone(),
            router: ReplyRouter::default(),
            op_tasks: tokio::task::JoinSet::new(),
            side_tasks: tokio::task::JoinSet::new(),
            cmd_open: true,
            draining: false,
            stopping: Arc::clone(&stopping),
            drain_at: None,
            stopped_tx,
            registry,
            reg_rx,
            startup_tx: startup.as_ref().map(|(tx, _rx)| tx.clone()),
            reg_waiting: BTreeMap::new(),
            launch_specs,
            // No hold carries a pid yet, so the holder-pid beat is not armed
            // (rules R2.3, R2.7): the first reserve that names one arms it.
            holder_beat_at: None,
            // No reserve waits for an engine yet (task A10): the first
            // `Effect::ApplyVramReserve` whose engine is not up arms it.
            pending_reserve: BTreeMap::new(),
            // No op has started yet (SWAPLOG r1): the first `Effect::StartOp`
            // the actor runs writes the swap log's first record.
            swap_log: BTreeMap::new(),
            // No op task has been spawned yet (SWAPLOG r4): the first op with a
            // backend stores its task's id here, dropped with the op's `OpDone`.
            swap_task: BTreeMap::new(),
            // No engine has ended on its own yet: the first unasked
            // `Event::ProcessExited` records its replica here.
            died: BTreeMap::new(),
            // No end has been asked for yet: the first `Unload` or `Evict`
            // op records its `(replica, generation)` here.
            asked_end: std::collections::BTreeSet::new(),
            // No kill has been asked for yet: the first `Effect::Kill`
            // records its pid here.
            asked_pids: std::collections::BTreeSet::new(),
        };
        tokio::spawn(actor.run());
        RouterHandle {
            cmd_tx,
            report_tx,
            ids,
            alive,
            stopped,
            stopping,
            registry_ctl: RegistryCtl { tx: reg_tx },
            startup: startup.map(|(_tx, rx)| rx),
            backends,
            generations,
        }
    }
}

/// What a granted replica offers the handler: its engine, and the generation
/// the request's lease must name (`docs/design.md` §3.2: "The `Grant` carries an
/// `EngineLease`: a non-cloneable handle naming the replica *and its
/// generation*").
///
/// Python: adapted: the Python's grant names only the `Service`
/// (`serve/router.py` L1239-1255); the generation is the Rust port's own guard
/// against a request running on an engine the replica has left.
#[derive(Clone)]
pub struct GrantedEngine {
    /// The replica's engine.
    pub backend: Arc<dyn ReplicaBackend>,
    /// The generation the replica's engine was started under.
    pub generation: Generation,
}

/// The registration pass's report seam to the actor (`RouterHandle::registry`):
/// which slot's checks passed and its Service's names, which failed and why,
/// and when the whole start ends or gives up (rule 12c - the Python calls
/// `Registry.ready`/`failed`/`finish`/`abort` from its registration pass;
/// here the pass is outside the loop, the way an op's engine call is, and
/// reports in on the actor's own unbounded channel, which never blocks and
/// never answers busy (§3.3).
#[derive(Clone)]
pub struct RegistryCtl {
    tx: mpsc::UnboundedSender<RegCmd>,
}

impl RegistryCtl {
    /// The slot's checks passed: the model registers under the Service's
    /// names and the requests waiting for it go on (rule 12c, `add_service`
    /// -> `Registry.ready`).
    ///
    /// # Errors
    ///
    /// [`RouterError::Closed`] once the actor has ended.
    pub fn ready(&self, index: usize, checked: Checked) -> Result<(), RouterError> {
        self.send(RegCmd::Ready { index, checked })
    }

    /// The slot's checks failed: the model is refused alone (rule 12c).
    ///
    /// # Errors
    ///
    /// [`RouterError::Closed`] once the actor has ended.
    pub fn failed(&self, index: usize, why: impl Into<String>) -> Result<(), RouterError> {
        self.send(RegCmd::Failed { index, why: why.into() })
    }

    /// Every slot has left `starting` (rule 12c, `Registry.finish`).
    ///
    /// # Errors
    ///
    /// [`RouterError::Closed`] once the actor has ended.
    pub fn finish(&self) -> Result<(), RouterError> {
        self.send(RegCmd::Finish)
    }

    /// A failure of the whole start (rule 12c, `Registry.abort`).
    ///
    /// # Errors
    ///
    /// [`RouterError::Closed`] once the actor has ended.
    pub fn abort(&self, why: impl Into<String>) -> Result<(), RouterError> {
        self.send(RegCmd::Abort { why: why.into() })
    }

    fn send(&self, cmd: RegCmd) -> Result<(), RouterError> {
        self.tx.send(cmd).map_err(|_| RouterError::Closed)
    }
}

/// The last live handle: dropping every handle ends the actor too, so the
/// guard's drop sends `Stop` on the unbounded channel (design.md §3.3:
/// unbounded sends never block; a dropper must not wait on the router).
struct AliveGuard {
    report_tx: mpsc::UnboundedSender<Event>,
}

impl Drop for AliveGuard {
    fn drop(&mut self) {
        let _ = self.report_tx.send(Event::Stop);
    }
}

/// Every handler's handle to the actor (design.md §3.2): cheap to clone, and
/// the last live clone to go ends the actor.
#[derive(Clone)]
pub struct RouterHandle {
    cmd_tx: mpsc::Sender<Msg>,
    report_tx: mpsc::UnboundedSender<Event>,
    ids: IdSource,
    /// Never read: its only job is its `Drop`, which asks the actor to stop
    /// when the last live handle goes.
    #[allow(dead_code)]
    alive: Arc<AliveGuard>,
    stopped: watch::Receiver<Option<Arc<Core>>>,
    /// F11's `stopping`, shared with the actor: true once a `Stop` has been
    /// filed with it (see [`RouterHandle::stopping`]).
    stopping: Arc<AtomicBool>,
    /// The registration pass's seam to the actor (rule 12c); inert on a
    /// router started without the registry, whose actor says so in the log.
    registry_ctl: RegistryCtl,
    /// The registry's last published state; `None` on a router started
    /// without the registry, whose server resolves names through its own
    /// config as before the wiring.
    startup: Option<watch::Receiver<StartupView>>,
    /// One engine per replica, shared with the actor and immutable after the
    /// spawn: a handler of a granted turn reaches its replica's engine through
    /// here (`docs/design.md` §3.2), with no lock because nothing writes it.
    backends: Arc<BTreeMap<ReplicaId, Arc<dyn ReplicaBackend>>>,
    /// The generation each replica's engine runs under, published by the actor
    /// as a last value (`docs/design.md` §3.4): the second half of the lease a
    /// request is submitted with.
    generations: watch::Receiver<BTreeMap<ReplicaId, Generation>>,
}

impl RouterHandle {
    /// The engine of one replica, with the generation its lease must name, for
    /// the handler whose turn the router granted on it
    /// (`docs/design.md` §3.2: "The handler submits the request to that
    /// replica's engine session with the lease"). `None` for a replica the
    /// router has no engine for, or one whose generation the core has never
    /// published (a cold replica).
    #[must_use]
    pub fn engine(&self, replica: ReplicaId) -> Option<GrantedEngine> {
        let backend = self.backends.get(&replica)?.clone();
        let generation = *self.generations.borrow().get(&replica)?;
        Some(GrantedEngine { backend, generation })
    }

    /// One replica's backend for a READ-ONLY figure read, whether or not an
    /// engine stands on it (TM10b-2a, pulled forward from TM10b-3): the
    /// `/metrics` input reads a cold or loading replica's engine view (the INFO
    /// map's BUILD.json `version` seed, basalt @ 0db0a4faa
    /// serve/engine/process.py 330-333) and load progress through it. Never a
    /// grant: a request still goes through [`Self::engine`] and its generation.
    /// `None` for a replica the router has no backend for.
    #[must_use]
    pub fn backend(&self, replica: ReplicaId) -> Option<Arc<dyn ReplicaBackend>> {
        self.backends.get(&replica).cloned()
    }
    /// The core's never-reused id source (design.md §3.2: "a handler
    /// allocates a `TurnId` (a never-reused u64 from an atomic counter)"): a
    /// handler draws its turn ids here, so they can never collide with the
    /// ids the core draws for its own preloads or holds.
    #[must_use]
    pub fn ids(&self) -> IdSource {
        self.ids.clone()
    }

    /// The registration pass's report seam (rule 12c): see [`RegistryCtl`].
    /// Cheap to clone; a router started without the registry still answers
    /// sends with `Ok` (the report channel is open) but logs them as stray.
    #[must_use]
    pub fn registry(&self) -> RegistryCtl {
        self.registry_ctl.clone()
    }

    /// The start-up registry's last published state (rule 12c): the routes
    /// read this value to resolve a name, to decide what they show, and to
    /// answer the start-up 503; a request for a model not registered yet
    /// waits on its wake-up, bounded by `REGISTER_WAIT_S`. `None` for a router
    /// started without the registry ([`Router::spawn`]).
    #[must_use]
    pub fn startup(&self) -> Option<watch::Receiver<StartupView>> {
        self.startup.clone()
    }

    /// A request takes its turn (T2, design.md §3.2): the handler drew `turn`
    /// from [`RouterHandle::ids`] before the send, and the answer — the grant
    /// naming its replica, or the refusal — comes back on the returned
    /// waiter.
    ///
    /// # Errors
    ///
    /// [`RouterError::Busy`] when the bounded work channel is full
    /// (design.md §3.3), or [`RouterError::Closed`] once the actor has ended.
    pub fn join(
        &self,
        turn: TurnId,
        model: ModelId,
        holds: bool,
        own_generation: bool,
        session: Option<[u8; 16]>,
        prefix: String,
    ) -> Result<ReplyWaiter, RouterError> {
        self.command(
            Event::Join(Join {
                turn,
                model,
                holds,
                own_generation,
                session,
                prefix,
            }),
            ReplyOwner::TurnBased(turn),
        )
    }

    /// A preload is queued (F8), on a turn drawn from [`RouterHandle::ids`]
    /// so the reply can name it (design.md §3.2).
    ///
    /// # Errors
    ///
    /// [`RouterError::Busy`] when the bounded work channel is full
    /// (design.md §3.3), or [`RouterError::Closed`] once the actor has ended.
    pub fn preload(&self, turn: TurnId, model: ModelId) -> Result<ReplyWaiter, RouterError> {
        self.command(Event::Preload(Preload { turn, model }), ReplyOwner::TurnBased(turn))
    }

    /// The `/v1/load` of a model (F9), naming the turn the load waits behind.
    ///
    /// # Errors
    ///
    /// [`RouterError::Busy`] when the bounded work channel is full
    /// (design.md §3.3), or [`RouterError::Closed`] once the actor has ended.
    pub fn load(&self, turn: TurnId, model: ModelId) -> Result<ReplyWaiter, RouterError> {
        self.command(Event::Load(Load { turn, model }), ReplyOwner::TurnBased(turn))
    }

    /// An unload, idle or not (F10, P3).
    ///
    /// # Errors
    ///
    /// [`RouterError::Busy`] when the bounded work channel is full
    /// (design.md §3.3), or [`RouterError::Closed`] once the actor has ended.
    pub fn unload(
        &self,
        model: ModelId,
        replica: Option<ReplicaId>,
        idle_for: Option<Duration>,
        started_at: Option<Instant>,
    ) -> Result<ReplyWaiter, RouterError> {
        self.command(
            Event::Unload(Unload {
                model,
                replica,
                idle_for,
                started_at,
            }),
            ReplyOwner::None,
        )
    }

    /// A card reservation (R2.2) on a turn drawn from [`RouterHandle::ids`];
    /// the awaited answer is keyed to that turn: the reply router maps the
    /// holds of the reserve's pending reply (R2.5) to it when the command
    /// ends, and the answers that come later name the booked hold.
    ///
    /// # Errors
    ///
    /// [`RouterError::Busy`] when the bounded work channel is full
    /// (design.md §3.3), or [`RouterError::Closed`] once the actor has ended.
    pub fn reserve(
        &self,
        turn: TurnId,
        cards: Vec<Card>,
        holder: String,
        pid: Option<u32>,
    ) -> Result<ReplyWaiter, RouterError> {
        self.command(
            Event::Reserve(Reserve {
                cards,
                holder,
                pid,
                turn,
            }),
            ReplyOwner::Reserve(turn),
        )
    }

    /// A placed reserve (P6.10 slice 1): the router chooses `count` cards,
    /// waiting for free or idle ones; `wait` bounds the wait and `max`
    /// bounds the booked hold, both `None` for the defaults. Mirrors
    /// [`Self::reserve`]: the awaited answer is keyed to `turn`.
    ///
    /// # Errors
    ///
    /// [`RouterError::Busy`] when the bounded work channel is full
    /// (design.md §3.3), or [`RouterError::Closed`] once the actor has ended.
    pub fn place(
        &self,
        turn: TurnId,
        count: u32,
        holder: String,
        pid: Option<u32>,
        wait: Option<Duration>,
        max: Option<Duration>,
    ) -> Result<ReplyWaiter, RouterError> {
        self.command(
            Event::Place(Place {
                count,
                holder,
                pid,
                wait,
                max,
                turn,
            }),
            ReplyOwner::Reserve(turn),
        )
    }

    /// Cards given back (R2.6).
    ///
    /// # Errors
    ///
    /// [`RouterError::Busy`] when the bounded work channel is full
    /// (design.md §3.3), or [`RouterError::Closed`] once the actor has ended.
    pub fn release(&self, cards: Vec<Card>, holder: Option<String>) -> Result<ReplyWaiter, RouterError> {
        self.command(Event::Release(Release { cards, holder }), ReplyOwner::None)
    }

    /// The external sleep control (E1).
    ///
    /// # Errors
    ///
    /// [`RouterError::Busy`] when the bounded work channel is full
    /// (design.md §3.3), or [`RouterError::Closed`] once the actor has ended.
    pub fn sleep_control(&self, wake: bool) -> Result<ReplyWaiter, RouterError> {
        self.command(Event::SleepControl(SleepControl { wake }), ReplyOwner::None)
    }

    /// The machine's VRAM reserve (`POST /v1/vram`): `None` is the bare `VRAM`.
    ///
    /// # Errors
    ///
    /// [`RouterError::Busy`] when the bounded work channel is full
    /// (design.md §3.3), or [`RouterError::Closed`] once the actor has ended.
    pub fn vram_reserve(&self, reserve_mib: Option<u64>, skip: Vec<ModelId>) -> Result<ReplyWaiter, RouterError> {
        self.command(Event::VramReserve { reserve_mib, skip }, ReplyOwner::None)
    }

    /// A read-only view (R2.9, R5).
    ///
    /// # Errors
    ///
    /// [`RouterError::Busy`] when the bounded work channel is full
    /// (design.md §3.3), or [`RouterError::Closed`] once the actor has ended.
    pub fn views(&self, views: Views) -> Result<ReplyWaiter, RouterError> {
        self.command(Event::Views(views), ReplyOwner::None)
    }

    /// A turn leaves, before or after its grant (T11): the unbounded channel,
    /// so a leave can overtake its join and the tombstone absorbs it
    /// (design.md §3.2).
    ///
    /// # Errors
    ///
    /// [`RouterError::Closed`] once the actor has ended; the unbounded
    /// channel it rides never answers busy.
    pub fn leave(&self, turn: TurnId) -> Result<(), RouterError> {
        self.report(Event::Leave(turn))
    }

    /// A turn the handler never submitted (task 5a).
    ///
    /// # Errors
    ///
    /// [`RouterError::Closed`] once the actor has ended; the unbounded
    /// channel it rides never answers busy.
    pub fn unsubmitted(&self, turn: TurnId) -> Result<(), RouterError> {
        self.report(Event::Unsubmitted(turn))
    }

    /// The engine session's word that a request ended and the engine released
    /// it (design.md §3.2: the session names the turn, the replica and the
    /// generation the request ran on). The summary the route reports, if it
    /// reports one, rides along: the router stores it on the record and never
    /// reads it.
    ///
    /// # Errors
    ///
    /// [`RouterError::Closed`] once the actor has ended; the unbounded
    /// channel it rides never answers busy.
    pub fn request_ended(
        &self,
        turn: TurnId,
        replica: ReplicaId,
        generation: Generation,
        summary: Option<RequestSummary>,
    ) -> Result<(), RouterError> {
        self.report(Event::RequestEnded {
            turn,
            replica,
            generation,
            summary: summary.map(Box::new),
        })
    }

    /// Reset `model`'s totals (TM10b-2a, `/api/totals-reset`): the core zeroes
    /// its `requests_done` and hands `ticket` to the accounting hook in the
    /// order of the accounted requests. Rides the report channel: never
    /// dropped, never waits.
    ///
    /// # Errors
    ///
    /// [`RouterError::Closed`] once the actor has ended.
    pub fn totals_reset(&self, model: ModelId, ticket: u64) -> Result<(), RouterError> {
        self.report(Event::TotalsReset { model, ticket })
    }

    /// The accounting hook's outcome of the totals reset `ticket`
    /// (TM10b-2a M2, [`Event::TotalsResetDone`]): `ok` when the books and the
    /// file were reset. Rides the report channel: never dropped, never waits.
    ///
    /// # Errors
    ///
    /// [`RouterError::Closed`] once the actor has ended.
    pub fn totals_reset_done(&self, ticket: u64, ok: bool) -> Result<(), RouterError> {
        self.report(Event::TotalsResetDone { ticket, ok })
    }

    /// The route stamped a granted request's start (TG1b-2): the report
    /// channel, as `request_ended` rides it, so the start is never dropped,
    /// never waits, and always reaches the core before the turn's own end.
    ///
    /// # Errors
    ///
    /// [`RouterError::Closed`] once the actor has ended; the unbounded
    /// channel it rides never answers busy.
    pub fn turn_started(&self, turn: TurnId, start: TurnStart) -> Result<(), RouterError> {
        self.report(Event::TurnStarted { turn, start })
    }

    /// A `/slots` read saw an engine row owned by `turn` (TG1b-2): the report
    /// channel, as `turn_started` rides it - never dropped, never waits.
    ///
    /// # Errors
    ///
    /// [`RouterError::Closed`] once the actor has ended; the unbounded
    /// channel it rides never answers busy.
    pub fn slot_seen(&self, turn: TurnId, slot: u32) -> Result<(), RouterError> {
        self.report(Event::SlotSeen { turn, slot })
    }

    /// A holder's process was observed gone (R2.7).
    ///
    /// # Errors
    ///
    /// [`RouterError::Closed`] once the actor has ended; the unbounded
    /// channel it rides never answers busy.
    pub fn holder_exited(&self, identity: PidIdentity) -> Result<(), RouterError> {
        self.report(Event::HolderExited { identity })
    }

    /// A holder's pid liveness was read (R2.2 step 6).
    ///
    /// # Errors
    ///
    /// [`RouterError::Closed`] once the actor has ended; the unbounded
    /// channel it rides never answers busy.
    pub fn pid_liveness(&self, identity: PidIdentity, alive: bool) -> Result<(), RouterError> {
        self.report(Event::PidLiveness { identity, alive })
    }

    /// A machine reading, from the sampler (design.md §3.4).
    ///
    /// # Errors
    ///
    /// [`RouterError::Closed`] once the actor has ended; the unbounded
    /// channel it rides never answers busy.
    pub fn hw(&self, snapshot: Snapshot) -> Result<(), RouterError> {
        self.report(Event::Hw(snapshot))
    }

    /// Stop the actor (F11, design.md §3.3): send `Stop` and take the `Core`
    /// back when the actor ends. `Stop` closes the bounded work channel at
    /// once - no new work is taken - and the actor then ends its op tasks
    /// bounded, answers every waiter, and ends its engines in the Python's
    /// order, the loaded model before the parked ones, each bounded by the
    /// engine's own shutdown ladder ([`Actor::finish`]).
    ///
    /// The wait for that is bounded by [`crate::bounds::stop_wait_for`] over
    /// this handle's engine count: the drain, then each engine's ladder run
    /// one after another at the worst-case disk-tier ladder, plus slack -
    /// Python closes them in sequence (`serve/server.py::main`'s stop
    /// path), so a bound sized for one engine would cut a later
    /// disk-tier engine's write short. An overrun costs the caller the
    /// `Core`, which only the actor ever held; the actor still ends.
    ///
    /// # Errors
    ///
    /// [`RouterError::StopTimedOut`] if the actor has not published its final
    /// `Core` within the stop drain bound, or [`RouterError::Closed`] if the
    /// actor ended without one.
    pub async fn stop(&self) -> Result<Arc<Core>, RouterError> {
        let mut stopped = self.stopped.clone();
        self.report(Event::Stop)?;
        let answered = tokio::time::timeout(stop_wait_for(self.backends.len()), stopped.changed()).await;
        match answered {
            Err(_elapsed) => Err(RouterError::StopTimedOut),
            Ok(Err(_gone)) => Err(RouterError::Closed),
            Ok(Ok(())) => stopped.borrow_and_update().clone().ok_or(RouterError::Closed),
        }
    }

    /// Whether the router is stopping (F11): turns true once a `Stop` has been
    /// filed with the actor, and never back - the Python's `router.stopping`,
    /// the restart hint the HTTP layer reads (serve/handler.py 449-451).
    #[must_use]
    pub fn stopping(&self) -> bool {
        self.stopping.load(Ordering::Acquire)
    }

    /// One command on the bounded channel: a full queue answers
    /// [`RouterError::Busy`] at once (`docs/design.md` §3.3), never a wait.
    fn command(&self, event: Event, owner: ReplyOwner) -> Result<ReplyWaiter, RouterError> {
        let (tx, rx) = oneshot::channel();
        let turn = match owner {
            ReplyOwner::TurnBased(turn) | ReplyOwner::Reserve(turn) => Some(turn),
            ReplyOwner::None => None,
        };
        self.send_work(Msg {
            event,
            waiter: Some(tx),
            owner,
        })?;
        Ok(ReplyWaiter::new(turn, rx))
    }

    /// One report or ending on the unbounded channel: never blocks, and
    /// answers [`RouterError::Closed`] only when the actor is gone.
    fn report(&self, event: Event) -> Result<(), RouterError> {
        self.report_tx.send(event).map_err(|_| RouterError::Closed)
    }

    fn send_work(&self, msg: Msg) -> Result<(), RouterError> {
        self.cmd_tx.try_send(msg).map_err(|err| match err {
            TrySendError::Full(_) => RouterError::Busy,
            TrySendError::Closed(_) => RouterError::Closed,
        })
    }
}
