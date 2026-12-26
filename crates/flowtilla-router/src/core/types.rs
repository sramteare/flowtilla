//! Core ids, the state enums and the `Event`/`Effect`/`Outcome` types
//! (`docs/plan.md` §6, task I-A).
//!
//! Nothing here decides anything: the types are the vocabulary the feature
//! modules of `docs/plan.md` §6 speak. Every field cites the rule that reads or
//! writes it.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use flowtilla_config::placements::GpuMode;
use flowtilla_hw::hardware::{PidIdentity, Snapshot};

use crate::records::RequestSummary;

/// A model's id: what the queue, the residents and the round-robin are keyed by.
///
/// Python: a `Service` (`serve/router.py` L557); the port numbers them because
/// the Python keys `errors` and `_free` by `id(service)` (L229, L239). Never
/// reused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct ModelId(pub u64);

/// A replica's id: one engine of a model, the primary first (P1).
///
/// Python: an entry of `Router.engines` / `Router.primary` (`serve/router.py`
/// L205-206). Never reused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct ReplicaId(pub u64);

/// A placement's id: one written placement, or one a shape stood for (R1.7).
///
/// Python: a `Placement` object of `Service.placements`. Never reused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct PlacementId(pub u64);

/// A turn's id: one place in the queue (T1).
///
/// Python: a `Turn` object (`serve/router.py` L129-136). Never reused, so a
/// late report naming a spent turn is stale (design.md §4.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct TurnId(pub u64);

/// An op's id: one engine operation the actor runs (design.md §4.1).
///
/// Python: the work an effect thread does. Never reused, so a stale completion
/// is logged and ignored (design.md §4.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct OpId(pub u64);

/// A hold's id: one card reservation (H1, R2.1).
///
/// Python: a `CardHold` object (`serve/router.py` L156-191). Never reused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct HoldId(pub u64);

/// A replica's generation: taken fresh every time its engine is started, so a
/// turn or an op granted on an older one is stale.
///
/// Python: adapted: the Python's `Turn.generation` is a bool
/// (`serve/router.py` L133), so it cannot go stale; design.md §4.1 asks for
/// "no turn on a stale generation". Never reused, and never 0 (0 is "none").
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Generation(pub u64);

/// The one source of the never-reused ids (design.md §4.1, `docs/design.md`
/// §3.2).
///
/// Python: adapted: the Python keys `errors` and `_free` by `id(service)`, so
/// it has no ids of its own; design.md §3.2 has a handler allocate a `TurnId`
/// from an atomic counter. The actor and the [`crate::core::state::Core`] hold
/// a clone of one of these, so a handler's id and a core-made preload or hold
/// id can never collide. Every counter starts at 0 and hands out 1 first, so
/// 0 stays "none".
#[derive(Debug, Clone, Default)]
pub struct IdSource {
    model: Arc<AtomicU64>,
    replica: Arc<AtomicU64>,
    placement: Arc<AtomicU64>,
    turn: Arc<AtomicU64>,
    op: Arc<AtomicU64>,
    hold: Arc<AtomicU64>,
    generation: Arc<AtomicU64>,
}

impl IdSource {
    /// A source whose every counter starts at 0.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The next model id, never reused.
    #[must_use]
    pub fn next_model(&self) -> ModelId {
        ModelId(self.model.fetch_add(1, Ordering::Relaxed) + 1)
    }

    /// The next replica id, never reused.
    #[must_use]
    pub fn next_replica(&self) -> ReplicaId {
        ReplicaId(self.replica.fetch_add(1, Ordering::Relaxed) + 1)
    }

    /// The next placement id, never reused.
    #[must_use]
    pub fn next_placement(&self) -> PlacementId {
        PlacementId(self.placement.fetch_add(1, Ordering::Relaxed) + 1)
    }

    /// The next turn id, never reused.
    #[must_use]
    pub fn next_turn(&self) -> TurnId {
        TurnId(self.turn.fetch_add(1, Ordering::Relaxed) + 1)
    }

    /// The next op id, never reused, so a stale completion is recognised.
    #[must_use]
    pub fn next_op(&self) -> OpId {
        OpId(self.op.fetch_add(1, Ordering::Relaxed) + 1)
    }

    /// The next hold id, never reused.
    #[must_use]
    pub fn next_hold(&self) -> HoldId {
        HoldId(self.hold.fetch_add(1, Ordering::Relaxed) + 1)
    }

    /// The next generation, never reused and never 0.
    #[must_use]
    pub fn next_generation(&self) -> Generation {
        Generation(self.generation.fetch_add(1, Ordering::Relaxed) + 1)
    }
}

/// A card, as nvidia-smi numbers it (S6).
///
/// Python: an entry of `Service.gpu_indices` (`serve/service.py` L705).
pub type Card = u32;

/// The cards a placement or a model stands on: `None` where they are unknown,
/// and unknown conflicts with everything (S6, R0).
///
/// Python: `_placement_cards` returning `None` (`serve/router.py` L84-94).
pub type Cards = Option<BTreeSet<Card>>;

/// A session key: the first 16 bytes of its blake2b digest (T1).
///
/// Python: `Turn.session`, a 16-byte digest (`serve/router.py` L705-706).
pub type SessionKey = [u8; 16];

/// Why a resident replica is being drained: its turn is taken for at most
/// `DRAIN_FIFO_S` and then it is `EngineStuck`.
///
/// Python: `_take_turn` (`serve/service.py` L710-716), reached from
/// `swap_out` (L735) and from the unload and park paths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrainReason {
    /// Another model's turn is ending it (`Service.swap_out`, rule S1 step 5).
    Swap,
    /// An unload or an idle unload is ending it (rule F10, P3).
    Unload,
    /// A park that cannot sleep ends it instead (rule S7, R3.2).
    Park,
}

/// What a load under way is for (R4.6 step 1, R4.2).
///
/// Python: `Service.load_kind`, `"weights"` or `"wake"` (`serve/service.py`
/// L446, `serve/router.py` L1460-1463).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadKind {
    /// Loading weights: the RAM guard checks it (rule R4.6).
    Weights,
    /// Waking a parked engine: the RAM guard never refuses it (rule R4.2).
    Wake,
}

/// Where a replica is in its engine's life (design.md §4.1).
///
/// Python: the flags and pids of a `Service` and its `ProcessEngine`
/// (`loaded()`, `loading`, `asleep`, `external_sleep`, `proc.pid`). Each
/// variant carries exactly what is valid in that state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReplicaState {
    /// Nothing is running and nothing is in flight (design.md §4.1).
    Cold,
    /// An engine is starting or a parked state is coming back.
    Loading {
        /// The op running it (design.md §4.1: one live op per replica).
        op: OpId,
        /// The placement it loads on, if any (F7).
        placement: Option<PlacementId>,
        /// The generation this load was started under.
        generation: Generation,
        /// The process, once it was spawned (`Event::Spawned`).
        pid: Option<u32>,
        /// What the load is for (R4.6 step 1).
        kind: LoadKind,
    },
    /// Weights are loaded and the engine serves (T12).
    Resident {
        /// The placement it stands on (F7).
        placement: Option<PlacementId>,
        /// The generation it was started under.
        generation: Generation,
        /// Its process, or `None` where it died without being observed.
        pid: Option<u32>,
        /// Why its turn is being taken for a drain (rule S1 step 5, F10).
        draining: Option<DrainReason>,
        /// When the drain gives up: `DRAIN_FIFO_S` after `draining` was set,
        /// then the replica is `EngineStuck` (rule S1 step 5, R2.4 step 2;
        /// M6: every non-idle state has a deadline).
        drain_deadline: Option<Instant>,
    },
    /// Asleep in the model cache, holding `held_mib` of RAM (R3.1, R3.3).
    Parked {
        /// The placement it will wake on (F7 keeps it while asleep).
        placement: Option<PlacementId>,
        /// The generation it was parked under.
        generation: Generation,
        /// The RAM its state holds (`held_mib()`, rule R3.2).
        held_mib: u64,
    },
    /// Asleep outside the cache: idle (F10) or externally (E2).
    Asleep {
        /// True where an external sleep control put it here (E2).
        external: bool,
        /// The placement it will wake on (F7).
        placement: Option<PlacementId>,
        /// The generation it fell asleep under.
        generation: Generation,
        /// The RAM its state holds (`held_mib()`, rule R3.2).
        held_mib: u64,
    },
    /// A wake is running (E1, R3.3).
    Waking {
        /// The op running it.
        op: OpId,
        /// The placement it wakes on (F7).
        placement: Option<PlacementId>,
        /// The generation it wakes into.
        generation: Generation,
    },
    /// A park is running (S7, R3.2).
    Parking {
        /// The op running it.
        op: OpId,
        /// The placement it parks from (F7).
        placement: Option<PlacementId>,
        /// The generation it parks under.
        generation: Generation,
    },
    /// An external or idle sleep is running (E1, F10).
    Sleeping {
        /// The op running it.
        op: OpId,
        /// The placement it sleeps from (F7).
        placement: Option<PlacementId>,
        /// The generation it sleeps under.
        generation: Generation,
    },
    /// An unload is running (F10, P3).
    Unloading {
        /// The op running it.
        op: OpId,
        /// The placement it unloads from (F7).
        placement: Option<PlacementId>,
        /// The generation it unloads under.
        generation: Generation,
        /// Its process, or `None` where it already died.
        pid: Option<u32>,
    },
    /// `QUIT` was sent and the process has not been seen gone yet.
    Exiting {
        /// The process that is ending.
        pid: u32,
        /// The generation it was started under.
        generation: Generation,
        /// When `QUIT` runs out and the actor sends `TERM` (`QUIT_S`, M6).
        deadline: Instant,
    },
    /// `TERM` or `KILL` was sent and the process has not been seen gone yet.
    Killing {
        /// The process that is ending.
        pid: u32,
        /// The generation it was started under.
        generation: Generation,
        /// When this signal runs out and the next one is sent (`TERM_S`,
        /// `KILL_S`; M6).
        deadline: Instant,
    },
    /// It survived QUIT, TERM and KILL: the actor keeps the corpse and says so.
    Stuck {
        /// The process that will not end.
        pid: u32,
        /// The generation it was started under.
        generation: Generation,
    },
}

impl ReplicaState {
    /// The generation this state is at, or `None` where it carries none
    /// (`Cold`). The match is exhaustive, so a new state forces this to
    /// move.
    #[must_use]
    pub fn generation(&self) -> Option<Generation> {
        match self {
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
}

/// What a turn is for (T1, F8, F9, H1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnKind {
    /// A request waiting for its model (T1, T2).
    Request,
    /// A preload: queued, holds nothing once granted (F8).
    Preload,
    /// The `/v1/load` of a model (F9).
    Load,
    /// The preload turn a booked hold sits in (H1, R2.3).
    HoldTurn,
}

/// Where a turn is (T1: `waiting, granted, failed, left`).
#[derive(Debug, Clone, PartialEq)]
pub enum TurnState {
    /// Waiting in the queue; `at` is when it took its place (T1, T2).
    Queued {
        /// When it took its place, which `waited_s` is measured from (T1).
        at: Instant,
        /// When the turn gives up: a queue deadline the Python does not have
        /// (`docs/design.md` §8, M6).
        deadline: Instant,
    },
    /// Granted to a replica (T7): the replica and the generation it was
    /// granted on, which the invariants check against the replica's own.
    Running {
        /// The replica it was granted to (T7, P2).
        replica: ReplicaId,
        /// The generation it was granted on.
        generation: Generation,
    },
    /// Refused: `Turn::error` says why (F4, T10).
    Failed,
    /// Left, before or after its grant (T11).
    Left,
}

/// A request's, a preload's or a hold's place (T1).
#[derive(Debug, Clone, PartialEq)]
pub struct Turn {
    /// The model it waits for; a hold's turn names the hold's stand-in model
    /// (H1, R2.3).
    pub model: ModelId,
    /// What it is for.
    pub kind: TurnKind,
    /// Whether it counts in the running totals once granted (T1, T11).
    pub holds: bool,
    /// Whether it asks for a generation of its own, so a pool grant picks a
    /// replica by load (P2 step 1).
    ///
    /// Python: `Turn.generation`, `serve/router.py` L133, set from
    /// `handler.py` L351.
    pub own_generation: bool,
    /// Where it is.
    pub state: TurnState,
    /// Why it failed, once it has (T10, F4).
    pub error: Option<Outcome>,
    /// Its session key, for a pool's affinity (T1, P2).
    pub session: Option<SessionKey>,
    /// Its prompt prefix, cut to `POOL_PREFIX_CHARS` (T1, P2).
    pub prefix: String,
    /// Its live entry once the route reported the start (TG1b-2): `None`
    /// before, and after the turn's own end.
    pub live: Option<TurnLive>,
}

impl Turn {
    /// A queued turn of `model` that holds nothing once granted and asks for no
    /// generation of its own (a preload's or a hold's, T1/F8/R2.3), with the queue
    /// deadline every queued turn carries.
    #[must_use]
    pub fn queued_bare(model: ModelId, kind: TurnKind, now: Instant) -> Self {
        Self {
            model,
            kind,
            holds: false,
            own_generation: false,
            state: TurnState::Queued {
                at: now,
                deadline: now + crate::bounds::QUEUE_DEADLINE,
            },
            error: None,
            session: None,
            prefix: String::new(),
            live: None,
        }
    }
}

/// Where a hold is (R2.1): `booked -> draining -> resident`, and the three
/// terminal states.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HoldState {
    /// Booked, waiting for its drain.
    Booked,
    /// Its drain is running (R2.4).
    Draining,
    /// It holds its cards (R2.1).
    Resident,
    /// Given back, by a release, a stop or a failed answer.
    Released,
    /// Its holder's process exited (R2.7).
    Reaped,
    /// Its drain or load failed; `reason` says why.
    Failed {
        /// Why it failed (R2.4 step 3).
        reason: String,
    },
}

/// A card reservation: a stand-in model with no engine (H1, R2.1).
///
/// Python: `CardHold` (`serve/router.py` L156-191). Its state is set only
/// through `core::transitions`, and it is never RAM-checked or measured
/// (`docs/design-rules-cards-ram.md` §7.4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hold {
    /// The id it occupies in `residents` and in its turn; it is not in
    /// `Core::models`, because a hold is its own type and not a model (R2.1).
    pub model: ModelId,
    /// Who reserved the cards (R2.2 step 2).
    pub holder: String,
    /// The holder's process, when the reserve named one: its identity, so a
    /// pid that was reused is not read as the same holder (R2.2 step 3, R2.7,
    /// M2).
    pub pid: Option<PidIdentity>,
    /// The cards it stands for (R2.1 `gpu_indices`).
    pub cards: BTreeSet<Card>,
    /// Where it is.
    pub state: HoldState,
    /// Why it failed, once it has (R2.1 `reason`).
    pub reason: Option<String>,
    /// Its preload turn, queued like any model's (R2.3).
    pub turn: TurnId,
    /// Its drain, once it went `draining` (TM10b-2a): when, and the first old it
    /// ends - what Python's swap block shows for a hold head (basalt @
    /// 0db0a4faa serve/router.py 1548-1553: the hold's `_swap` sets
    /// `{"svc": hold, "from": olds[0].model if olds else None, "since": ..}`).
    /// `None` before the drain began. Read it only while `state` is
    /// [`HoldState::Draining`]: it is never cleared, so it goes stale once the
    /// hold moves on.
    pub drain: Option<HoldDrain>,
    /// The max bound of a placed hold (P6.10 slice 1): when it passed, the
    /// hold is released on the tick with the reason
    /// `"the hold ran past its max-s"`. `None` for named reserves.
    pub until: Option<Instant>,
}

/// A hold's drain as it began (TM10b-2a): read by the `/metrics` swap block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HoldDrain {
    /// When the hold went `draining` (Python's `swap["since"]`).
    pub since: Instant,
    /// The first old the drain ends, in `residents` order (Python's
    /// `olds[0].model`), captured at the commit: the olds leave `residents` as
    /// they end. `None` when the hold ended no old.
    pub from: Option<ModelId>,
}

/// Which half of a swap is running (S2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SwapPhase {
    /// The olds are being ended (S1 step 5).
    Unloading,
    /// The new model's replicas are being loaded (S1 step 7).
    Loading,
    /// The swap failed and its cleanup is running: the error is kept so F1 can
    /// fail the batch with it once the cleanup is done (S1's exception path,
    /// `serve/router.py` L1497-1523; M7).
    Failing {
        /// Why the swap failed.
        error: Outcome,
        /// Whether the batch was already failed when the swap went `Failing`:
        /// F5's guard (`schedule::fail::worker_error`) fails the head's batch at
        /// once, as the Python's guard does (`serve/router.py` L1416-1440), so
        /// the fold that runs when the last graceful end answers must not fail
        /// the model's turns a second time - by then they are turns that joined
        /// after the error.
        answered: bool,
        /// The half the swap was in when it failed: the word `/metrics` shows
        /// for it, as Python's `swap["phase"]` never moves once the swap fails
        /// (basalt @ 0db0a4faa serve/router.py 1553, 1665, read at 790). A
        /// second failure keeps it ([`SwapPhase::half`]).
        during: SwapHalf,
    },
}

/// The two halves of a swap, as Python's `swap["phase"]` names them
/// (basalt @ 0db0a4faa serve/router.py 1553, 1665).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SwapHalf {
    /// `"unloading"`: the olds are being ended.
    Unloading,
    /// `"loading"`: the new model's replicas are being loaded.
    Loading,
}

impl SwapHalf {
    /// The word Python's `swap_status` carries.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Unloading => "unloading",
            Self::Loading => "loading",
        }
    }
}

impl SwapPhase {
    /// The half this phase stands for: the phase itself while it runs, and the
    /// half a failed swap failed in (carried over when it fails again).
    #[must_use]
    pub fn half(&self) -> SwapHalf {
        match self {
            Self::Unloading => SwapHalf::Unloading,
            Self::Loading => SwapHalf::Loading,
            Self::Failing { during, .. } => *during,
        }
    }
}

/// What one weights load's room check decided (rule R4.6, at S1 step 7 and on the
/// F9 load path of rule F9, where `Service._ensure_loaded` calls `before_weights`
/// right before the engine start - R4.2).
///
/// Python: adapted: `_make_room` raises `RamShort` and returns; the core is pure, so
/// the refusal is a value the caller fails its batch with (rule R4.10) and the
/// evictions are effects it emits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RoomCheck {
    /// The load may start: nothing to check, the need fits above the floor, or the
    /// RAM cannot be read (R4.9).
    Go,
    /// The room is being made (R4.6 step 4's "re-read and repeat"): the evict went
    /// out with the [`Effect::ReadRam`] to decide on, and the load waits for the
    /// ending's answer or for that reading. No engine start goes out.
    Hold,
    /// The load is refused with this `RamShort` (R4.6 step 5, R4.10): nothing was
    /// started and nothing more was ended. The caller fails its batch with it, the
    /// way a failed load's answer does (F1).
    Refuse(Outcome),
}

/// A weights load held for RAM (rule R4.6 step 4's "re-read and repeat"): what the
/// room check booked and the reading it decided on.
///
/// The load's `StartOp` is not emitted while the hold stands, and the next check
/// needs a reason to run - the evict's answer or a reading of its own - because a
/// check that ran on the reading it had already decided on would end a second parked
/// copy on a figure the first evict has moved. The Python holds `park_lock` across
/// its loop and re-reads inside it; the core decides one step per call, so the loop
/// is this record and the worker pass that runs it once per event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoomHold {
    /// The replica whose weights load is held, so the pass finds it again on the
    /// next event and a hold whose load ended is spent instead of gating the next.
    pub replica: ReplicaId,
    /// The evict the check booked to end, or `None` where it booked none and asked
    /// for the reading instead.
    pub evict: Option<OpId>,
    /// The reading's stamp (`Snapshot::taken_at`, which is what `Core::snapshot`
    /// pairs it with) the check decided on.
    pub at: Option<Instant>,
    /// When the reading the hold asked for has to arrive: the bound of that wait
    /// (M6, `docs/design.md` §3.1: every wait is bounded), armed at the core's next
    /// `Tick` and checked there. A reading the actor loses never arrives - the read
    /// overruns its bound or its task dies, and neither reports - so the hold asks
    /// for it again up to `ROOM_READ_RETRIES` times and then decides on the figure
    /// it has, instead of holding the load for ever. `None` where the hold waits on
    /// its evict (which carries its own deadline in the op table) or where the wait
    /// has ended and the check decides.
    pub read_deadline: Option<Instant>,
    /// How many times the hold has asked for the reading again after
    /// [`RoomHold::read_deadline`] ran out without one arriving: the count that
    /// bounds the asks (`ROOM_READ_RETRIES`).
    pub reads: u32,
}

/// The one swap under way (S2).
///
/// Python: `Router.swap`, `{svc, from, olds, phase, since}` plus `waiting`
/// (`serve/router.py` L1376-1381).
#[derive(Debug, Clone, PartialEq)]
pub struct Swap {
    /// The op running it, or `None` between its steps: the op goes stale from
    /// one step to the next, so the swap must not lean on it (S2; M7).
    pub op: Option<OpId>,
    /// The model being loaded (S2 `svc`).
    pub target: ModelId,
    /// The model it replaces, or `None` for a load beside (S2 `from`).
    pub from: Option<ModelId>,
    /// The models being ended, in residents order (S5).
    pub olds: Vec<ModelId>,
    /// Which half is running.
    pub phase: SwapPhase,
    /// When it started, which `swap_status` measures (S2 `since`).
    pub since: Instant,
    /// How many turns were queued when it started (S2 `waiting`).
    pub waiting: usize,
    /// The wakes this swap claimed, per replica and the MiB each parked copy held
    /// (S1 step 2, rule R4.6 step 3's `_waking`; `docs/design.md` §4.2 #6: the
    /// credit is per replica and counted once). The claim takes a parked replica out
    /// of the cache books, which is where its `held_mib` lived, so the figure the
    /// room check credits is the one recorded here and nowhere else.
    pub waking: Vec<(ReplicaId, u64)>,
}

/// What an op does (design.md §4.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpKind {
    /// Start or reload weights (S1 step 7, F9).
    Load,
    /// End an engine (F10, P3).
    Unload,
    /// Put a resident in the model cache (S7, R3.2).
    Park,
    /// End a parked copy (R3.4, R3.6).
    Evict,
    /// Put an engine to sleep (E1, F10).
    Sleep,
    /// Bring an asleep engine back (E1).
    WakeFromSleep,
}

/// One engine operation the actor runs (design.md §4.1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Op {
    /// The replica it runs on.
    pub target: ReplicaId,
    /// What it does.
    pub kind: OpKind,
    /// When it runs out; the actor kills and reports (design.md §4.1).
    pub deadline: Instant,
}

/// Why an engine operation ended (design.md §4.1, F10, S7, E1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OpResult {
    /// It ended well.
    Done,
    /// A park put the replica in the model cache holding this much RAM (R3.2's
    /// `cache.add`, M3).
    Parked {
        /// The MiB its state holds (`held_mib()`).
        held_mib: u64,
    },
    /// A weights load ended and measured its RAM; `None` where the engine
    /// cannot measure it (R4.3's `_measure`, M3).
    Loaded {
        /// The MiB it measured, or `None` where it could not.
        measured_mib: Option<u64>,
    },
    /// The engine answered "busy" and nothing changed (F10, S7).
    Busy,
    /// The engine answered "not loaded" (F10).
    NotLoaded,
    /// The backend has no such operation (F10 "unsupported", R4.9).
    Unsupported,
    /// A park that could not sleep ended the engine; it held this much RAM.
    EndedAsleep {
        /// The RAM its state held (`held_mib()`, rule R3.2).
        held_mib: u64,
    },
    /// A park refused by `park_refusal`; the reason is what it said (R3.2).
    Refused(String),
    /// A sleep or a wake found the engine already in the state asked for (E1).
    Already,
}

/// The errors the rules name, which the API maps to a status and a body later
/// (R4.10, F2, T2, E1, R2.2).
///
/// Python: the classes of `serve/engine/errors.py` the router catches;
/// `flowtilla-engine`'s `EngineError` is the *backend's* error and is mapped
/// into this one by the actor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// The model is unloaded and its cards cannot take it, or the GPU control
    /// is held (T2, F6, E2).
    ///
    /// Python: `GpuBusy` (`serve/engine/errors.py` L74).
    GpuBusy {
        /// The message the Python raises with it.
        message: String,
        /// Whether a **live engine** refused the op (`EngineError::Failed`), as
        /// against the cards refusing a wake (`EngineError::WakeBlocked`) or a
        /// refusal that never reached an engine at all. The API maps both to the
        /// same status and the same text, so this changes nothing a client sees;
        /// it is for the router's own folds, which read it where Python's
        /// `_wake` does: `sleep::fold`'s wake fold ends an engine that refused
        /// and reloads it from weights on the pass that follows, while a wake the
        /// cards blocked leaves the engine asleep and fails its turns.
        engine_refused: bool,
    },
    /// The RAM the weights need does not fit, even with every parked model
    /// ended (R4.6 step 5).
    ///
    /// Python: `RamShort(GpuBusy)` (`basalt-ram-room` `serve/engine/errors.py`
    /// L78). The type survives F2's `load_failure` (rule R4.10: `RamShort` is a
    /// `GpuBusy`, so `isinstance(e, (GpuBusy, EngineStuck))` holds and the Python
    /// rebuilds it with `type(e)(text)`), so the variant carries both the figures
    /// the room check decided on and - once F2 has run - the text it wrapped them
    /// in. That is what lets the API answer the 503 with `Retry-After` instead of
    /// the `EngineDied` the other refusals get.
    RamShort {
        /// The model whose weights load was refused, in front of the figures
        /// (the Python's `svc.model`).
        model: String,
        /// The MiB the load needs (R4.6 step 3).
        need_mib: u64,
        /// The MiB available when it was refused (R4.6 step 5).
        available_mib: u64,
        /// The floor it was measured against (R4.7).
        floor_mib: u64,
        /// F2's text (rule F2, `load_failure`): `"{name} did not load: {the
        /// figures below}"`, which is what the Python's `RamShort` carries once
        /// `load_failure` has rebuilt it. `None` on the refusal the room check
        /// raises, whose text is the figures alone.
        wrapped: Option<String>,
    },
    /// The model's start-up checks failed, so it was never registered.
    ///
    /// Python: `ModelUnavailable` (`serve/engine/errors.py` L45), raised at
    /// `serve/router.py` L574.
    ModelUnavailable {
        /// The message the Python raises with it.
        message: String,
    },
    /// The engine process ended (F2, T2, F11).
    ///
    /// Python: `EngineDied` (`serve/engine/errors.py` L24).
    EngineDied {
        /// The death note or the stopping message.
        message: String,
    },
    /// The engine survived QUIT, TERM and KILL, or could not be ended (S1
    /// step 1, R2.4).
    ///
    /// Python: `EngineStuck` (`serve/engine/errors.py` L65).
    EngineStuck {
        /// The message the Python raises with it.
        message: String,
    },
    /// A model control was refused because requests are active or queued (F9,
    /// E2).
    ///
    /// Python: `ModelBusy` (`serve/engine/errors.py` L49).
    ModelBusy {
        /// The message the Python raises with it.
        message: String,
    },
}

impl fmt::Display for Outcome {
    // The four variants that carry a message print it as it is: the arms are
    // separate because the variants are, and the API maps each to its own
    // status (`docs/design-rules-cards-ram.md` §7.7).
    #[allow(clippy::match_same_arms)]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::GpuBusy { message, .. } => f.write_str(message),
            // Python: `RamShort("{m} needs {need} MiB of RAM, {avail} MiB
            // available (floor {floor} MiB): not loaded")`
            // (`basalt-ram-room` `serve/router.py`), and F2's
            // `"{m} did not load: {that}"` once it has wrapped it.
            Self::RamShort {
                model,
                need_mib,
                available_mib,
                floor_mib,
                wrapped,
            } => match wrapped {
                Some(text) => f.write_str(text),
                None => write!(
                    f,
                    "{model} needs {need_mib} MiB of RAM, {available_mib} MiB available (floor {floor_mib} MiB): not loaded"
                ),
            },
            Self::ModelUnavailable { message } => f.write_str(message),
            Self::EngineDied { message } => f.write_str(message),
            Self::EngineStuck { message } => f.write_str(message),
            Self::ModelBusy { message } => f.write_str(message),
        }
    }
}

impl std::error::Error for Outcome {}

/// One resident's VRAM on one card (work item W2, docs/web-ui-design.md §2.2):
/// carried by [`CardRow::usage`] while card-share is on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CardUsage {
    /// The resident's name.
    pub model: String,
    /// Its VRAM budget on this card in MiB (`vram-budget-mib`); `None` when it has none there.
    pub budget_mib: Option<u64>,
    /// What its engine processes hold on this card in MiB, from the last
    /// machine reading; `None` where the card's process list is unknown or a
    /// matching row is unpriced (never read as zero).
    pub used_mib: Option<u64>,
}

/// One card row of `GET /v1/cards` (R2.9).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CardRow {
    /// The card.
    pub card: Card,
    /// Its free VRAM, or `None` where it could not be read (R1.3).
    pub free_mib: Option<u64>,
    /// The holder of the non-terminal hold standing for it (R2.9).
    pub reserved_by: Option<String>,
    /// The non-hold residents whose cards include it (R2.9).
    pub residents: Vec<String>,
    /// Why the hold on it last failed (R2.1 `card_errors`).
    pub last_error: Option<String>,
    /// The names of the models over their VRAM budget on it, sorted
    /// (docs/card-share-design.md); empty while card-share is off.
    pub over_budget: Vec<String>,
    /// Each resident on the card with its budget and measured VRAM, in the
    /// order of `residents` (W2); empty while card-share is off.
    pub usage: Vec<CardUsage>,
}

/// A granted request's start as the route stamped it (TG1b-2): carried by
/// [`Event::TurnStarted`] and kept on the turn's [`TurnLive`].
#[derive(Debug, Clone)]
pub struct TurnStart {
    /// The route's ONE clock read of the start, unix seconds, unrounded: the
    /// record's `time` (TM8's `TurnGuard::started`), so a `/slots` row's
    /// `started` equals it exactly (Python `st["started"]`, basalt @
    /// 0db0a4faa `serve/service.py` 1853, 2327).
    pub started_unix_s: f64,
    /// The route the request came in on: the record's `path` (2326).
    pub path: &'static str,
    /// The served model's name, never the one the request asked for: Python's
    /// `model=request_ctx.model or self.model` (1858), set from
    /// `self.svc.model` (`serve/handler.py` 817).
    pub model: std::sync::Arc<str>,
    /// The request's cap on new tokens; `None` where it has none ("the rest
    /// of the context"). Python's `max_tokens=max_new` (1855).
    pub max_tokens: Option<u32>,
    /// The replica's slot count: Python's `total = max(1, engine.batch)`
    /// (1080, 1661).
    pub total: u32,
    /// The request's live figures, kept by its route as it runs (TG1b-2 run
    /// (ii)); shared, so a `/slots` read sees them without a message per token.
    pub figures: std::sync::Arc<TurnFigures>,
}

/// Equal by value, and `figures` by identity (`Arc::ptr_eq`): two starts are
/// the same start when they share the route's figures. The stamp compares by
/// its bits, as the tests that pin it do.
impl PartialEq for TurnStart {
    fn eq(&self, other: &Self) -> bool {
        self.started_unix_s.to_bits() == other.started_unix_s.to_bits()
            && self.path == other.path
            && self.model == other.model
            && self.max_tokens == other.max_tokens
            && self.total == other.total
            && std::sync::Arc::ptr_eq(&self.figures, &other.figures)
    }
}

/// A started request's live figures, kept by its route as the request runs
/// (TG1b-2 run (ii)) and read by `/slots`: Python's per-request `st` (basalt @
/// 0db0a4faa `serve/service.py` 1630-1645, 1887, 1975). Plain atomics, so the
/// route updates them without a lock and without a message per token.
///
/// Ordering: every store is `Relaxed` except one pair - the route stores
/// `first_token_unix_ns` BEFORE its `generated` increment, which is `Release`,
/// and a reader loads `generated` with `Acquire` BEFORE it reads
/// `first_token_unix_ns`, so a reader that sees a token sees the first token's
/// stamp. The other figures are independent display values: a reader may see
/// one a moment before another, as a poll between two updates would.
#[derive(Debug)]
pub struct TurnFigures {
    /// Tokens delivered so far (Python's `n`).
    pub generated: std::sync::atomic::AtomicU32,
    /// The first delivered token's unix time in ns; 0 before it.
    pub first_token_unix_ns: std::sync::atomic::AtomicU64,
    /// The engine's count of the prompt; [`TurnFigures::UNKNOWN`] until told.
    pub prompt_tokens: std::sync::atomic::AtomicU32,
    /// The cap settled once the engine counted the prompt;
    /// [`TurnFigures::UNKNOWN`] until then (the start's cap stands).
    pub max_tokens: std::sync::atomic::AtomicU32,
    /// The engine's prompt read time at the first token, in tenths of a ms;
    /// [`TurnFigures::UNKNOWN`] without one.
    pub prompt_ms_tenths: std::sync::atomic::AtomicU32,
    /// Prompt tokens reused from the cache; [`TurnFigures::UNKNOWN`] without one.
    pub reused: std::sync::atomic::AtomicU32,
    /// Each delivered token's unix time in ns, token `n` at `(n - 1) % RING_SLOTS`: Python's
    /// per-request `rate` deque of `(time.time(), n)` samples, one per token, the newest
    /// [`TurnFigures::RATE_SAMPLES`] kept (`basalt @ 0db0a4faa serve/service.py` 76, 1647). Written
    /// only by [`TurnFigures::note_token`], read only by [`TurnFigures::tok_s`].
    pub token_times: RateRing,
}

impl TurnFigures {
    /// The value of a figure nobody told yet.
    pub const UNKNOWN: u32 = u32::MAX;
    /// Python's `RATE_SAMPLES` (`basalt @ 0db0a4faa serve/service.py` 76): the samples a request
    /// keeps for its rate.
    pub const RATE_SAMPLES: u32 = 1024;
    /// Python's `RATE_WINDOW_S` (75), in ns: the rate is taken over the samples this recent.
    const RATE_WINDOW_NS: u64 = 2_000_000_000;
    /// Python's `RATE_MIN_SPAN_S` (84), in ns: below this span there is no windowed rate yet.
    const RATE_MIN_SPAN_NS: u64 = 250_000_000;

    /// The ring's slots: [`TurnFigures::RATE_SAMPLES`] plus one spare, the slot the writer fills
    /// for token `n + 1` while a reader still counts `n`. With exactly `RATE_SAMPLES` slots that
    /// token's stamp would land on token `n - 1023`'s slot - the oldest sample the reader keeps -
    /// before `generated` says so (integrator review M1); the spare keeps all 1024 of Python's
    /// samples readable.
    const RING_SLOTS: u32 = Self::RATE_SAMPLES + 1;

    /// The ring slot of token `n` (counted from 1).
    fn rate_slot(n: u32) -> usize {
        usize::try_from(n.saturating_sub(1) % Self::RING_SLOTS).unwrap_or(0)
    }

    /// One delivered token at `unix_ns` (Python's `_note` appends `(time.time(), n)` for every
    /// token, `basalt @ 0db0a4faa serve/service.py` 1647): its stamp takes token `n`'s ring slot,
    /// THEN `generated` rises to `n` with `Release`, so a reader that loads `generated` with
    /// `Acquire` sees every stamp up to it. The route is the one writer. A slot the writer laps
    /// (a token `RING_SLOTS` later) only ever holds a newer whole stamp - each slot is one
    /// `AtomicU64`, never torn - and [`TurnFigures::tok_s`] drops it. The `Release` fence before the
    /// stamp orders it after the previous token's count: a reader that copies this stamp and then
    /// fences with `Acquire` sees `generated` at least `n - 1`, so it knows the slot was reused.
    pub fn note_token(&self, unix_ns: u64) {
        use std::sync::atomic::{fence, Ordering};
        let n = self.generated.load(Ordering::Relaxed).saturating_add(1);
        fence(Ordering::Release);
        self.token_times.0[Self::rate_slot(n)].store(unix_ns, Ordering::Relaxed);
        self.generated.store(n, Ordering::Release);
    }

    /// Python's `_rate_of` at `now_unix_ns` (`basalt @ 0db0a4faa serve/service.py` 1660-1668),
    /// unrounded: 0.0 before the first token; else, over the newest
    /// [`TurnFigures::RATE_SAMPLES`] samples, `newest` the last one and `oldest` the first not
    /// older than the 2 s window - when both exist and span at least 0.25 s, `max(0, (newest.n -
    /// oldest.n) / (newest.t - oldest.t))`; otherwise `generated / max(0.25 s, now -
    /// first_token)`. The samples are copied out first and the ones the writer reused while they
    /// were read are dropped (no lock: the route never waits for a reader).
    #[must_use]
    pub fn tok_s(&self, now_unix_ns: u64) -> f64 {
        use std::sync::atomic::Ordering;
        let n = self.generated.load(Ordering::Acquire);
        let first = self.first_token_unix_ns.load(Ordering::Relaxed);
        self.tok_s_of(n, first, now_unix_ns)
    }

    /// [`TurnFigures::tok_s`] over a `generated` count `n` and a first-token stamp `first` the
    /// caller already loaded: a reader that decides a row from one read of the figures (Python's
    /// one `dict(st)`, `basalt @ 0db0a4faa serve/service.py` 1173) rates from that same read, so a
    /// first token landing after it cannot give a prefill row a rate. The ring's stamps are still
    /// copied here, and only the samples up to `n` are taken.
    #[must_use]
    pub fn tok_s_of(&self, n: u32, first: u64, now_unix_ns: u64) -> f64 {
        use std::sync::atomic::{fence, Ordering};
        use std::time::Duration;
        if n == 0 || first == 0 {
            return 0.0;
        }
        let low = n.saturating_sub(Self::RATE_SAMPLES - 1).max(1);
        let copied: Vec<(u32, u64)> = (low..=n)
            .map(|k| (k, self.token_times.0[Self::rate_slot(k)].load(Ordering::Relaxed)))
            .collect();
        // The copied stamps before the count read back ([`TurnFigures::note_token`]'s fence pair):
        // a stamp the writer stored for a later token shows in `after`, and its sample is dropped.
        fence(Ordering::Acquire);
        let after = self.generated.load(Ordering::Acquire);
        let kept = after.saturating_sub(Self::RATE_SAMPLES - 1).max(1);
        let samples: Vec<(u32, u64)> = copied.into_iter().filter(|(k, _)| *k >= kept).collect();
        let newest = samples.last().copied();
        let oldest = samples
            .iter()
            .copied()
            .find(|(_, t)| now_unix_ns.saturating_sub(*t) <= Self::RATE_WINDOW_NS);
        if let (Some((n_new, t_new)), Some((n_old, t_old))) = (newest, oldest) {
            let span = t_new.saturating_sub(t_old);
            if span >= Self::RATE_MIN_SPAN_NS {
                let rate = f64::from(n_new.saturating_sub(n_old)) / Duration::from_nanos(span).as_secs_f64();
                return rate.max(0.0);
            }
        }
        let since = now_unix_ns.saturating_sub(first).max(Self::RATE_MIN_SPAN_NS);
        f64::from(n) / Duration::from_nanos(since).as_secs_f64()
    }
}

/// [`TurnFigures::token_times`]' storage: [`TurnFigures::RATE_SAMPLES`] atomics plus the writer's
/// spare (`RING_SLOTS`), so the route writes a token's stamp without a lock. Its `Debug` names its
/// size only.
pub struct RateRing(Box<[std::sync::atomic::AtomicU64]>);

impl Default for RateRing {
    fn default() -> Self {
        Self(
            (0..TurnFigures::RING_SLOTS)
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
        )
    }
}

impl std::fmt::Debug for RateRing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RateRing({} samples)", self.0.len())
    }
}

impl Default for TurnFigures {
    fn default() -> Self {
        Self {
            generated: std::sync::atomic::AtomicU32::new(0),
            first_token_unix_ns: std::sync::atomic::AtomicU64::new(0),
            prompt_tokens: std::sync::atomic::AtomicU32::new(Self::UNKNOWN),
            max_tokens: std::sync::atomic::AtomicU32::new(Self::UNKNOWN),
            prompt_ms_tenths: std::sync::atomic::AtomicU32::new(Self::UNKNOWN),
            reused: std::sync::atomic::AtomicU32::new(Self::UNKNOWN),
            token_times: RateRing::default(),
        }
    }
}

/// A started request's live entry on its turn (TG1b-2): its start and the
/// sticky slot the core gave it (Python's `_slot_of`, basalt @ 0db0a4faa
/// `serve/service.py` 1659-1667); the turn's own end drops it.
#[derive(Debug, Clone, PartialEq)]
pub struct TurnLive {
    /// The start the route reported.
    pub start: TurnStart,
    /// The slot it holds to its end; `None` while every slot is taken.
    pub slot: Option<u32>,
}

/// One running request of a replica as a `/slots` read sees it (TG1b-2).
#[derive(Debug, Clone, PartialEq)]
pub struct LiveTurn {
    /// The turn.
    pub turn: TurnId,
    /// Its live entry.
    pub live: TurnLive,
}

/// One replica a `/slots` read has to ask for its rows (R5, R5.4).
#[derive(Debug, Clone, PartialEq)]
pub struct SlotTarget {
    /// The resident it belongs to.
    pub resident: ModelId,
    /// The replica.
    pub replica: ReplicaId,
    /// The replica's own cards plus its encoder's (R5.4).
    pub cards: Cards,
    /// How its cards work together (R5.4).
    pub gpu_mode: Option<GpuMode>,
    /// The replica's in-flight count, `Core::in_flight` (the count the pool
    /// choice reads), 0 when absent.
    pub in_flight: u64,
    /// The replica's started requests, oldest first (started, then turn id),
    /// from the same snapshot as `in_flight` (TG1b-2).
    pub live: Vec<LiveTurn>,
}

/// One finished request's record in its model's history (rule F3's `requests`
/// row: `Service.history`, `serve/service.py` L226 - "finished requests, newest
/// last"). The record stays with its model across a swap's ends
/// (`Routing::test_history_stays_with_its_model`): it names the turn the
/// request ran on and the replica that served it, and the record's engine
/// figures - the path, the tokens, the timings - arrive in `summary`, the
/// route's report of the finished request (`records::RequestSummary`).
#[derive(Debug, Clone, PartialEq)]
pub struct RequestRecord {
    /// The turn the request ran on (T1): never reused, so the record names it
    /// for life.
    pub turn: TurnId,
    /// The replica that served it (T7).
    pub replica: ReplicaId,
    /// What the route reported when the request ended; `None` when it reported
    /// nothing. The router never reads it.
    pub summary: Option<RequestSummary>,
    /// Its number once accounted (TM10b-2a): the model's
    /// [`Model::requests_done`](crate::core::state::Model::requests_done)
    /// after the `+= 1` taken when its summary was stored - the history row's
    /// `r_{number:04}`. `None` until then. The store keeps accounted records
    /// in number order (Python counts and appends in one block, service.py
    /// 2303-2325).
    pub number: Option<u64>,
}

/// The history row `records::rows` reads: implemented here, where the record
/// stands, so `records` stays the leaf it is (naming `core::types` from there
/// would close a module cycle with this module's own reach into `records`,
/// which `tests/cycles.rs` refuses).
impl crate::records::HistoryRow for RequestRecord {
    fn turn_no(&self) -> u64 {
        self.turn.0
    }

    fn number(&self) -> Option<u64> {
        self.number
    }

    fn summary(&self) -> Option<&RequestSummary> {
        self.summary.as_ref()
    }
}

/// What a read-only view asks for (design.md §4.1, R2.9, R5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Views {
    /// `GET /v1/cards` (R2.9).
    Cards,
    /// `GET /v1/slots` (R5).
    Slots,
    /// The metrics and the page's values (R2.9, F3).
    Metrics,
    /// One model's finished-request history (F3's `requests` row,
    /// `Service.history`): what `GET /metrics?model=` reads beside the status
    /// rows.
    History(ModelId),
    /// The router's own `/metrics` figures (TM10b-1, G2): the pools with every
    /// replica, the queue's waiting turns and the swap under way.
    Telemetry,
}

/// A placed hold waiting for cards (P6.10 slice 1, beyond parity).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PlaceView {
    /// The holder named by the placed reserve.
    pub holder: String,
    /// The number of cards the placed reserve needs.
    pub cards: u32,
    /// Seconds the place has waited, measured against the view's `now`.
    pub waited_s: f64,
    /// Seconds left before the place's wait bound, saturated at zero.
    pub wait_left_s: f64,
}

/// The router's own `/metrics` figures (TM10b-1, G2): what `Router.metrics`
/// reads off the router beside each service (basalt @ 0db0a4faa
/// serve/router.py 784-817). Built by the `views` module from the core's books.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TelemetryView {
    /// Every registered model with every replica it has, in the books'
    /// order; a pool's replicas are Python's `self.pools[svc]`.
    pub models: Vec<ModelView>,
    /// The turns waiting in the queue (`TurnState::Queued`), in queue order;
    /// the `holds` filter (router.py 812) is the reader's.
    pub queue: Vec<QueuedTurn>,
    /// The swap under way, or `None` (router.py 784-791). A card hold's drain
    /// shows here too, as Python shows it: the hold head runs through `_swap`
    /// (router.py 1548-1553), so its swap block is `to` = the hold's model
    /// `"hold:<holder>"` (router.py 293), `from` = the first old it ends (or
    /// `None`), phase `unloading` (`loading` when it ends none), `elapsed`
    /// from [`HoldDrain::since`], `waiting` the queue's length now. The P2 run
    /// of TM10b-2a builds it from the `draining` hold's [`Hold::drain`] when no
    /// model swap stands.
    pub swap: Option<SwapView>,
    /// The model the status routes show (basalt @ 0db0a4faa serve/router.py
    /// 748-754 `Router.shown`): the swap's target, else the externally held
    /// model, else the current one - a card hold serves no request - else the
    /// front ([`crate::core::state::Core::front`]). Its name, as the HTTP layer
    /// keys the totals books and the routes by name; `None` with no model.
    pub shown: Option<String>,
    /// Placed reserves waiting for cards, in FIFO queue order.
    pub places: Vec<PlaceView>,
    /// Refused or expired placed reserves, sorted by holder.
    pub place_errors: Vec<(String, String)>,
}

/// One model and every replica it has, the primary first (`Model::replicas`;
/// for a pool, Python's `self.pools[svc]`, router.py 797-802).
#[derive(Debug, Clone, PartialEq)]
pub struct ModelView {
    /// The model's name.
    pub model: String,
    /// Whether it is a pool (`Model::pool`).
    pub pool: bool,
    /// Its replicas, the primary first, loaded or not.
    pub replicas: Vec<ReplicaView>,
}

/// One replica: its id, the generation it runs (`None` while no engine
/// stands on it), its cards (Python's `gpu_index`) and the load under way on
/// it, if any (Python's `Service.load_kind` while `loading`, service.py 444-448).
#[derive(Debug, Clone, PartialEq)]
pub struct ReplicaView {
    /// The replica.
    pub replica: ReplicaId,
    /// The generation of the engine standing on it, `None` with none.
    pub generation: Option<Generation>,
    /// Its cards.
    pub cards: Cards,
    /// The load running on it: a weights load or a wake, `None` with none.
    pub loading: Option<LoadKind>,
}

impl LoadKind {
    /// The word Python's `load` block carries.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Weights => "weights",
            Self::Wake => "wake",
        }
    }
}

/// One waiting turn (Python's `Turn` in `self.queue`, router.py 812).
#[derive(Debug, Clone, PartialEq)]
pub struct QueuedTurn {
    /// The model it waits for.
    pub model: String,
    /// Whether it holds (`Turn.holds`).
    pub holds: bool,
    /// How long it has waited: the read's `now` minus `TurnState::Queued::at`
    /// (Python's `now - t.at`, `Turn.at` set at router.py 262).
    pub waited: Duration,
}

/// The swap under way (Python's `swap_status`, router.py 784-791).
#[derive(Debug, Clone, PartialEq)]
pub struct SwapView {
    /// The model it replaces, `None` for a load beside.
    pub from: Option<String>,
    /// The model being loaded.
    pub to: String,
    /// Which half runs.
    pub phase: SwapPhase,
    /// The read's `now` minus `Swap::since`.
    pub elapsed: Duration,
    /// The queue's length NOW (router.py 791: `len(self.queue)`), not
    /// `Swap::waiting`, the count when it started.
    pub waiting: usize,
}

/// Where one model's engine stands, as the `/metrics` page reads it (F3 and
/// the replica lifecycle of `docs/design.md` §4.1): `loaded` while a replica
/// serves, `loading` while one starts or wakes, `parked` asleep in the model
/// cache, `asleep` outside it, `failed` with the last load error where the
/// row would otherwise say `unloaded` (F3), and `unloaded` with nothing.
///
/// Python: the model row's `status["value"]` and the page's model state
/// (`serve/service.py`, `serve/tests/test_router.py` `Page`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelValue {
    /// A replica's engine is resident and serving (T12).
    Loaded,
    /// Nothing runs on it (F3: the row's plain state).
    Unloaded,
    /// The last load failed and nothing loaded since (F3: the row says
    /// `failed` only where it would otherwise say `unloaded`).
    Failed,
    /// A load or a wake is under way (T13, R3.3).
    Loading,
    /// Every replica stands asleep in the model cache (R3.1).
    Parked,
    /// A replica stands asleep outside the cache: idle or externally (F10, E2).
    Asleep,
}

impl ModelValue {
    /// The word the Python's row and the page read.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Loaded => "loaded",
            Self::Unloaded => "unloaded",
            Self::Failed => "failed",
            Self::Loading => "loading",
            Self::Parked => "parked",
            Self::Asleep => "asleep",
        }
    }
}

impl fmt::Display for ModelValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One model's status as `GET /metrics` answers it and the page reads it
/// (`docs/plan.md` §6 task 6b, rule F3): the name, the state word, the last
/// load error where the state is `failed`, the load's progress percent and the
/// RAM a parked state holds. Built by [`crate::views`] from the core's books.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelStatus {
    /// The model's name, as the books and the page name it.
    pub name: String,
    /// Where its engine stands.
    pub value: ModelValue,
    /// The last load failure, kept while the row says `failed` (F3).
    pub error: Option<String>,
    /// The last load failure of any replica, kept until a load succeeds
    /// after it (EU5 step A fix: `core.errors`, sticky across loading and
    /// loaded states, unlike `error` above). The `/metrics` live writer
    /// builds `router.errors` from this, so `rollback_signals` stays
    /// visible while a model retries or another replica is up.
    pub last_load_error: Option<String>,
    /// The load's progress percent. The load percent is the engine session's
    /// own measure (task 12d), so a core read answers `None` until it lands.
    pub progress_percent: Option<u8>,
    /// The MiB the parked state holds (R3.2's `held_mib`), summed over the
    /// replicas; `None` where nothing stands asleep.
    pub parked_mib: Option<u64>,
    /// The loads of this model that ended well since the router started (the
    /// model's own count, [`crate::core::state::Model::loads_done`]): the eager
    /// start-up load's row poll reads it beside the state word, because a
    /// re-place can unload the model between two polls and a finished load is
    /// then the standing row the poll missed.
    pub loads_done: u64,
}

/// What a command's answer carries (T10, R2.5, R2.6, F10, E1, R2.9, R5).
#[derive(Debug, Clone, PartialEq)]
pub enum Reply {
    /// A turn was granted: the request runs on `replica` (T7, T10).
    Granted {
        /// The turn.
        turn: TurnId,
        /// The replica it was granted to.
        replica: ReplicaId,
    },
    /// A turn failed: the waiting request gets `error` (T10, F4).
    Failed {
        /// The turn.
        turn: TurnId,
        /// Why.
        error: Outcome,
    },
    /// A `join` answered with the turn it took (T2, T10).
    Turn {
        /// The turn.
        turn: TurnId,
    },
    /// A preload was queued (F8).
    Preloaded {
        /// The model.
        model: ModelId,
    },
    /// An unload answered (F10, P3).
    Unloaded {
        /// The model.
        model: ModelId,
        /// How it ended.
        result: OpResult,
    },
    /// A reserve answered (R2.5 step 3).
    Reserved {
        /// The reserve command's own turn, which the reply router routes this
        /// reply by, exactly as `Granted` and `Failed` are routed (R2.5): the
        /// awaited answers come on later events (a liveness reading, the
        /// window's `Tick`, a drain), and the hold they name may be one other
        /// reserves wait on - a repeat books none - so only the turn reaches
        /// the right waiter.
        turn: TurnId,
        /// The hold it booked, or the covering one.
        hold: HoldId,
        /// The answer the POST gives.
        answer: ReserveAnswer,
    },
    /// A release answered (R2.6).
    Released {
        /// The cards it named.
        cards: Vec<Card>,
        /// Who was refused, when a holder was named and another held one.
        held_by: Option<String>,
    },
    /// A sleep control answered (E1).
    Slept {
        /// How it ended.
        result: SleepResult,
    },
    /// A `POST /v1/vram` answered: the shown model's answer, plus one row per
    /// other loaded model when more than one model is loaded.
    Vram {
        /// The shown model's answer.
        shown: VramAnswer,
        /// One `(name, answer)` per other loaded model, shown first when the
        /// shown model is loaded; empty when one model is loaded.
        models: Vec<(String, VramAnswer)>,
    },
    /// A `GET /v1/cards` answered (R2.9).
    Cards(Vec<CardRow>),
    /// A `/slots` read: the replicas to ask, in resident order (R5.3).
    Slots(Vec<SlotTarget>),
    /// A metrics or page read answered (F3): one [`ModelStatus`] per
    /// registered model, in the books' order.
    Metrics(Vec<ModelStatus>),
    /// A model's finished-request history (F3's `requests` row): the records
    /// the core kept for it, newest last, bounded by `HISTORY_LIMIT`.
    History(Vec<RequestRecord>),
    /// The router's own `/metrics` figures (TM10b-1, G2), boxed: the view is
    /// the largest reply, and an unboxed one would make every `Effect` carry
    /// its size (clippy `large_enum_variant`).
    Telemetry(Box<TelemetryView>),
    /// A stop answered (F11).
    Stopped,
    /// A command with no turn of its own was refused: a preload's `GpuBusy`
    /// (F8) or a `/v1/load`'s `ModelBusy` (F9) (M4).
    Error {
        /// Why.
        error: Outcome,
    },
}

impl fmt::Display for Reply {
    // `Error` and `Failed` print the outcome they carry, and the rest name what
    // they answered; the arms stay separate because the variants are.
    #[allow(clippy::match_same_arms)]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Error { error } => write!(f, "{error}"),
            Self::Granted { replica, .. } => write!(f, "granted to replica {replica:?}"),
            Self::Failed { error, .. } => write!(f, "{error}"),
            Self::Turn { turn } => write!(f, "turn {turn:?}"),
            Self::Preloaded { model } => write!(f, "{model:?} preloaded"),
            Self::Unloaded { model, result } => write!(f, "{model:?} unloaded: {result:?}"),
            Self::Reserved { hold, .. } => write!(f, "hold {hold:?}"),
            Self::Released { cards, .. } => write!(f, "cards {cards:?} released"),
            Self::Slept { .. } => f.write_str("slept"),
            Self::Vram { shown, .. } => write!(f, "vram reserve {:?}", shown.status),
            Self::Cards(rows) => write!(f, "{} cards", rows.len()),
            Self::Slots(rows) => write!(f, "{} slots", rows.len()),
            Self::Metrics(rows) => write!(f, "{} model statuses", rows.len()),
            Self::History(rows) => write!(f, "{} request records", rows.len()),
            Self::Telemetry(view) => write!(f, "telemetry of {} models", view.models.len()),
            Self::Stopped => f.write_str("stopped"),
        }
    }
}

/// What a reserve's POST answers (R2.5 step 3, R2.2 step 11).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReserveAnswer {
    /// The hold is resident and stands for every card asked for.
    Ok,
    /// The hold is not resident yet; the POST answers 202 (R2.5).
    Pending,
    /// The hold failed; the reason is what it said (R2.5).
    Failed(String),
    /// The hold left before the cards were ready.
    Released(String),
    /// Another holder stands for a card asked for (R2.2 step 11).
    Held(String),
    /// Another holder's hold carries a different pid (R2.2 step 9).
    HeldPid(u32),
    /// A model standing on a card asked for cannot be ended (R2.2 step 9).
    Stuck(Vec<String>),
    /// The server is not co-resident, or the body was refused before anything
    /// was booked (R2.2 step 5, M4): a 400.
    Invalid {
        /// Why.
        message: String,
    },
    /// The GPU control is held (R2.2 step 7, M4): a 409 `ModelBusy`.
    ModelBusy {
        /// Why.
        message: String,
    },
}

/// How a sleep control ended (E1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SleepResult {
    /// Every replica is asleep.
    Asleep,
    /// Every replica is awake.
    Awake,
    /// The control was refused: something is running (E1).
    Busy,
    /// The engine cannot sleep (E1, R4.9).
    Unsupported,
    /// Nothing was loaded to sleep (E1, M4).
    NotLoaded,
    /// It ended another way; the message is the first failure (E1).
    Failed(String),
}

/// How a `POST /v1/vram` reserve ended for one model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VramStatus {
    /// Applied to the model's resident engines at once.
    Ok,
    /// The model is asleep or parked; the figure is kept for the wake.
    Asleep,
    /// The model is not loaded; the figure is kept for its load.
    NotLoaded,
    /// A turn of the model is running; the reserve is queued for the gap.
    Pending {
        /// An earlier queued reserve was replaced by this one.
        replaced: bool,
    },
    /// The model's engine cannot resize its VRAM use; nothing was stored,
    /// queued, gated or applied for it.
    Error(String),
}

/// One model's answer to a `POST /v1/vram` reserve.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VramAnswer {
    /// How the reserve ended for the model.
    pub status: VramStatus,
    /// The reserve asked for; `None` is the bare `VRAM`.
    pub reserve_mib: Option<u64>,
}

/// One settle held behind a pending totals reset ([`crate::core::state::TotalsResetState::held`]).
#[derive(Debug, Clone, PartialEq)]
pub struct HeldSettle {
    /// The request's turn: its history record, when the cap kept it, takes the
    /// number.
    pub turn: TurnId,
    /// The replica that served it: the accounted generation is this replica's
    /// generation when the number is taken.
    pub replica: ReplicaId,
    /// The stored summary, which the accounting carries.
    pub summary: RequestSummary,
}

/// A structured swap note (W3, docs/web-ui-design.md §2.3): a re-place or
/// card-share decision the Timeline draws as one row. The actor prints it as an
/// `event = "note"` line on the `flowtilla::swap` target, beside the `[server]`
/// text line the same decision still logs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwapNote {
    /// What happened: `shrink`, `grow`, `grow_evict`, `drain_cancelled` or
    /// `cannot_join`.
    pub kind: &'static str,
    /// The model the note is about.
    pub model: String,
    /// The cards it names, `", "`-joined; empty when none.
    pub cards: String,
    /// The model it was done for; empty when none.
    pub for_model: String,
    /// The text line without its `[server] ` prefix.
    pub message: String,
}

/// One thing the actor must do for the core (design.md §4.1).
#[derive(Debug, Clone, PartialEq)]
pub enum Effect {
    /// Answer a command's oneshot (T10, R2.5, R2.6, F10, E1, R2.9, R5).
    Reply(Reply),
    /// A request was accounted (TM10b-2a): its summary stored as the model's
    /// history row number `number`. The actor hands it to the accounting hook
    /// ([`crate::actor::backend::AccountingHook`]) in emission order, so the
    /// totals books see requests in number order. Python: the accounting block
    /// (basalt @ 0db0a4faa serve/service.py 2303-2309).
    RequestAccounted {
        /// The model's name.
        model: String,
        /// Its number (`requests_done` after the `+= 1`).
        number: u64,
        /// The engine generation it ran on.
        generation: Option<Generation>,
        /// What the route reported.
        summary: Box<RequestSummary>,
    },
    /// A model's totals reset begins (TM10b-2a, `/api/totals-reset`): the
    /// accounting hook resets the books and the file, answers the route's
    /// `ticket`, and reports the outcome back through
    /// `RouterHandle::totals_reset_done` ([`Event::TotalsResetDone`]). It rides
    /// the same order as `RequestAccounted`, so no request numbered before the
    /// reset lands after it, and none numbered after it lands before it.
    TotalsReset {
        /// The model's name.
        model: String,
        /// The route's ticket, handed back to the hook.
        ticket: u64,
    },
    /// Start an engine operation on a replica (design.md §4.1).
    StartOp {
        /// The op's never-reused id.
        op: OpId,
        /// The replica it runs on.
        replica: ReplicaId,
        /// What it does.
        kind: OpKind,
        /// The RAM a wake of this model's replicas will free, credited against
        /// the need being checked (`docs/design.md` §4.2 #6, R4.6 step 3); 0
        /// for every kind but `Load`.
        credit_mib: u64,
    },
    /// Ask the actor to end a process; only the actor kills (design.md §4.1).
    Kill {
        /// The process.
        pid: u32,
    },
    /// Write the RAM needs ledger out (R4.4).
    PersistRamNeeds,
    /// Read the machine's RAM again and decide once more: the room-making loop
    /// re-reads after every evict (R4.6 step 4, M2).
    ReadRam,
    /// Read a holder's pid liveness and start time (R2.2 step 6, R2.3, R2.7).
    ///
    /// A reserve that named a pid books and parks: the Core is pure and has no
    /// reader of its own, so the reading is an effect the actor runs through the
    /// machine seam ([`flowtilla_hw::hardware::Hardware::pid_identity`], whose
    /// identity is the pid plus `/proc/<pid>/stat` field 22) and answers as
    /// [`Event::PidLiveness`]. An answer that never comes is read as the Python
    /// reads an unreadable pid - alive, leaving the reservation alone
    /// (`_holder_alive`'s `OSError` arm, `serve/router.py` L147-152).
    ///
    /// Python: `_holder_alive` (`serve/router.py` L147-152), called by the
    /// reserve under its lock at step 6 (L980-981) and by `_reap_holds`
    /// (L1158-1169) for every hold with a pid.
    PidProbe {
        /// The process to read, as the core holds it: `start_time_ticks` 0 is
        /// the "none" of an identity, which the reading fills in.
        identity: PidIdentity,
        /// When the reading is due; past it the actor answers as above and the
        /// probe is over (`PID_PROBE_WAIT`, M6).
        deadline: Instant,
    },
    /// Put the machine's VRAM reserve on a replica's engine (task A10): the
    /// actor calls `Backend::vram` (`flowtilla-engine`'s `backend.rs`) on that
    /// replica's backend once the engine is up - Python applies the reserve
    /// once the engine is up (`serve/service.py` L523-527 after a restart,
    /// L806-810 after a wake) and keeps the figure while the engine is not up
    /// (L581-586: "applied when the model loads"), so the effect rides the
    /// start, restart or wake it goes with and the actor holds it until the
    /// engine answers ready. An `Unsupported` or failed answer is logged and
    /// gone over, never an event (Python logs the failed re-apply and carries
    /// on, L526-527, L809-810).
    ApplyVramReserve {
        /// The replica whose engine takes the reserve.
        replica: ReplicaId,
        /// The MiB of VRAM the engine keeps free; `None` is the bare `VRAM`.
        reserve_mib: Option<u64>,
    },
    /// A line for the server log (F2, F5, R2.4, R3.2).
    Log {
        /// The line.
        line: String,
    },
    /// A structured swap note for the events file (W3).
    SwapNote(SwapNote),
}

/// A handler command, with the turn id its reply names (T2, T10).
///
/// The id is taken from the core's counter before the event is sent, so a
/// reply can name the turn without a round trip; `on_join` builds the `Turn`
/// with it.
#[derive(Debug, Clone)]
pub struct Join {
    /// The turn's id.
    pub turn: TurnId,
    /// The model it waits for.
    pub model: ModelId,
    /// Whether it counts in the running totals once granted (T1).
    pub holds: bool,
    /// Whether it asks for a generation of its own (P2 step 1).
    pub own_generation: bool,
    /// Its session key (T1).
    pub session: Option<SessionKey>,
    /// Its prompt prefix (T1).
    pub prefix: String,
}

/// A preload command (F8): it queues a turn of its own, which holds nothing
/// once granted.
#[derive(Debug, Clone, Copy)]
pub struct Preload {
    /// The turn's id, taken from the shared [`IdSource`] before the event, so
    /// the reply can name it (`docs/design.md` §3.2).
    pub turn: TurnId,
    /// The model to preload.
    pub model: ModelId,
}

/// A `/v1/load` command (F9): the handler took a normal turn first, so this
/// names the turn that load waits behind.
#[derive(Debug, Clone, Copy)]
pub struct Load {
    /// The turn's id, taken from the shared [`IdSource`] before the event.
    pub turn: TurnId,
    /// The model to load.
    pub model: ModelId,
}

/// An unload command (F10, P3).
#[derive(Debug, Clone, Copy)]
pub struct Unload {
    /// The model.
    pub model: ModelId,
    /// The one replica an idle unload of a pool targets, or `None` for every
    /// replica of the model (P3 step 1, M4).
    pub replica: Option<ReplicaId>,
    /// How long the model must have been idle for an idle unload (F10, M4).
    pub idle_for: Option<Duration>,
    /// When the model last served, which the idle bound is measured from
    /// (F10's `last_request_at or started_at`, M4).
    pub started_at: Option<Instant>,
}

/// A reserve command (R2.2).
#[derive(Debug, Clone)]
pub struct Reserve {
    /// The cards asked for.
    pub cards: Vec<Card>,
    /// Who reserves them.
    pub holder: String,
    /// The holder's process, when the body named one (R2.2 step 3).
    pub pid: Option<u32>,
    /// The id the handler took from the core's counter for this reserve, which
    /// `Core::pending` is keyed by and the reply names, as `Command::Join` takes
    /// one (`docs/design.md` §3.2, R2.5).
    pub turn: TurnId,
}

/// A placed reserve (P6.10 slice 1, beyond parity: Python has no counterpart):
/// it names only how many cards it needs and the router chooses them among
/// free or idle-resident cards, waiting when none qualify.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Place {
    /// How many cards the placed reserve needs.
    pub count: u32,
    /// Who reserves the cards.
    pub holder: String,
    /// The holder's process, when the body named one.
    pub pid: Option<u32>,
    /// How long the placed reserve may wait for eligible cards, when given;
    /// `None` waits up to [`crate::bounds::PLACE_WAIT_DEFAULT`].
    pub wait: Option<Duration>,
    /// How long the booked hold may stand, when given: `now + max` becomes
    /// the hold's `until` and the tick releases it there.
    pub max: Option<Duration>,
    /// The id the handler took from the core's counter for this place, which
    /// `Core::pending` is keyed by and the reply names.
    pub turn: TurnId,
}

/// A release command (R2.6).
#[derive(Debug, Clone)]
pub struct Release {
    /// The cards given back.
    pub cards: Vec<Card>,
    /// The holder named, when the body named one (R2.6).
    pub holder: Option<String>,
}

/// A sleep-control command (E1).
#[derive(Debug, Clone, Copy)]
pub struct SleepControl {
    /// True to wake, false to sleep (E1).
    pub wake: bool,
}

/// Everything the core takes as input (design.md §4.1).
///
/// Python: adapted: the handler's calls into `Router`, the engine's reports and
/// the router's own timer (`serve/router.py`, `serve/handler.py`).
#[derive(Debug)]
pub enum Event {
    /// A request takes a turn (T2).
    Join(Join),
    /// A turn leaves, before or after its grant (T11).
    Leave(TurnId),
    /// A turn the handler never submitted: its place goes (task 5a).
    Unsubmitted(TurnId),
    /// A preload is queued (F8).
    Preload(Preload),
    /// `/v1/load` of a model (F9).
    Load(Load),
    /// An unload, idle or not (F10, P3).
    Unload(Unload),
    /// A card reservation (R2.2).
    Reserve(Reserve),
    /// A placed card reservation (P6.10 slice 1): the router chooses the cards.
    Place(Place),
    /// Cards given back (R2.6).
    Release(Release),
    /// An external sleep or wake (E1).
    SleepControl(SleepControl),
    /// The VRAM every model keeps free from now on (`POST /v1/vram`): the
    /// reserve belongs to the machine, so the engines already running apply
    /// it and every model loaded later applies it too. The core keeps the
    /// figure on every replica it carries and says it goes with each later
    /// engine start as [`Effect::ApplyVramReserve`], which the actor runs by
    /// calling `Backend::vram` on that replica's backend once the engine is
    /// up (task A10); the route's 200 answer is the server's (task 6b-3).
    ///
    /// Python: `Router.vram` (`serve/router.py` L916-927: `active.vram(reserve_mib)`
    /// for the shown model, the figure kept for every other service),
    /// `serve/tests/test_router.py` `Swap::test_a_reserve_applies_to_the_models_loaded_later`
    VramReserve {
        /// The MiB of VRAM every engine keeps free; `None` is the bare `VRAM`.
        reserve_mib: Option<u64>,
        /// Loaded models whose first replica cannot resize its VRAM use
        /// (the route's `can_vram` check): answered `Error`, and nothing is
        /// stored, queued, gated or applied for them.
        skip: Vec<ModelId>,
    },
    /// A `push_vram_reserve` side task finished, with any outcome: the
    /// replica's apply is done and the model's gate may open once its
    /// last applying replica reports.
    VramApplied {
        /// The replica whose apply finished.
        replica: ReplicaId,
    },
    /// The server is stopping (F11).
    Stop,
    /// Reset a model's totals (TM10b-2a, `/api/totals-reset`, basalt @
    /// 0db0a4faa serve/handler.py 731-744). Python resets the FILE first and
    /// zeroes `requests_done` only when that did not raise, all under
    /// `status_lock` (737-742), and a request that settles meanwhile waits on
    /// that lock (serve/service.py 2284). So the core does not zero here: the
    /// model's reset becomes pending (or queues behind the pending one, as the
    /// lock serializes them), `Effect::TotalsReset` carries `ticket` to the
    /// accounting hook, and summaries stored while it is pending are held,
    /// unnumbered, until [`Event::TotalsResetDone`] says how the file reset
    /// went.
    TotalsReset {
        /// The model.
        model: ModelId,
        /// The route's ticket.
        ticket: u64,
    },
    /// The accounting hook's outcome of the file reset of `ticket`
    /// (TM10b-2a M2): on `ok` the model's `requests_done` goes to zero, on a
    /// failure it stays; then the held summaries are numbered and accounted in
    /// the order they settled, and the next queued reset of the model starts.
    /// A ticket that is not a model's running reset - a late answer after the
    /// sweep ended it as failed ([`crate::bounds::TOTALS_RESET_DEADLINE`]) - is
    /// ignored.
    TotalsResetDone {
        /// The route's ticket.
        ticket: u64,
        /// The file reset succeeded.
        ok: bool,
    },
    /// A read-only view (R2.9, R5).
    Views(Views),
    /// A start-up slot registered its model (rule 12c, `add_service`): the
    /// registry's `ready` reaches the core as this event through the actor, so
    /// the model joins `Core::models` through `Core::handle` and the invariant
    /// checker runs over it - the actor never writes the field itself.
    Registered {
        /// The model id the slot reserved at the registry's making.
        model: ModelId,
        /// The name the registered Service serves it under (`svc.model`).
        name: String,
    },
    /// An engine was spawned (design.md §4.1).
    Spawned {
        /// The replica.
        replica: ReplicaId,
        /// The generation it was spawned under.
        generation: Generation,
        /// Its process tree: the engine's own pid first, then its sidecars (the
        /// vision encoder), as `Router._own_pids` collects them (rule R1.2). The
        /// card choice reads the whole tree, so a sidecar's memory is the
        /// router's own too.
        pids: Vec<u32>,
    },
    /// An effect task finished (design.md §4.1).
    OpDone {
        /// The op.
        op: OpId,
        /// How it ended.
        result: Result<OpResult, Outcome>,
    },
    /// A request ended and the engine released it (T11, `docs/design.md` §3.2:
    /// the session names the turn, the replica and the generation the request
    /// ran on, so a lease of an older generation is refused).
    RequestEnded {
        /// The turn.
        turn: TurnId,
        /// The replica it ran on.
        replica: ReplicaId,
        /// The generation it ran on.
        generation: Generation,
        /// Boxed so the event does not grow; stored, never read.
        summary: Option<Box<RequestSummary>>,
    },
    /// The route stamped a granted request's start (TG1b-2): the core keeps
    /// it on the turn's live entry. A turn it no longer runs is ignored.
    TurnStarted {
        /// The turn.
        turn: TurnId,
        /// The start.
        start: TurnStart,
    },
    /// A `/slots` read saw an engine row owned by this turn (TG1b-2): the
    /// turn's live slot becomes that row, as Python's `slot_table` writes
    /// `st["slot"] = owners[thread]` (basalt @ 0db0a4faa `serve/service.py`
    /// 1110-1113). Ignored for a turn that no longer runs.
    SlotSeen {
        /// The turn.
        turn: TurnId,
        /// The engine row's slot.
        slot: u32,
    },
    /// A process was observed gone (design.md §4.1).
    ProcessExited {
        /// The process.
        pid: u32,
        /// The generation it was started under.
        generation: Generation,
    },
    /// Something asked for a process to be ended; only the actor kills.
    KillRequested {
        /// The process.
        pid: u32,
    },
    /// A holder's process was observed gone: its holds are reaped (R2.7, M2).
    /// Split from [`Event::ProcessExited`], whose generation means nothing for
    /// a holder.
    HolderExited {
        /// The process, by its identity.
        identity: PidIdentity,
    },
    /// A holder's pid liveness was read, with the start time it was born with
    /// (R2.2 step 6, 9d pid reuse, M2).
    PidLiveness {
        /// The process, by its identity.
        identity: PidIdentity,
        /// Whether it is running.
        alive: bool,
    },
    /// The RAM needs ledger could not be written; the failure is only logged
    /// (R4.4's `_save_need`, M2).
    PersistFailed {
        /// Why the write failed.
        reason: String,
    },
    /// A reading of the machine: cards, free VRAM, processes and RAM at one
    /// instant (R1.3, `docs/design.md` §4.2 row 9).
    Hw(Snapshot),
    /// The core's next deadline (design.md §4.1).
    Tick,
    /// The worker's error guard (rule F5, `docs/design-rules-scheduling.md` §4):
    /// an effect task the actor could not reap - it died without reporting its
    /// op - is a worker error, and the core is driven through this event like
    /// every other (task A5: the core is driven only through `Core::handle`, and
    /// the guard used to be a side door the actor called with a mutable core).
    /// The head is the queue's head model - the turn the next pass would take -
    /// or `None` where the queue is empty; the error is what the guard logs,
    /// releases the swap under way with, and fails the head's batch with.
    WorkerError {
        /// The queue's head model, if any.
        head: Option<ModelId>,
        /// The error the worker hit.
        error: Outcome,
    },
}

/// The state the round-robin pointers are keyed by (R1.6).
///
/// Python: `Router._round`, keyed by `(model, group)` (`serve/router.py` L241).
pub type RoundKey = (ModelId, usize);

/// A model's RAM needs and the ledger they are read from (R4.1, R4.4).
#[derive(Debug, Clone, Default)]
pub struct RamNeeds {
    /// The needs measured in this run, per replica (R4.1).
    pub in_memory: BTreeMap<ReplicaId, Need>,
    /// The ledger read from `ram-needs.json` (R4.4).
    pub ledger: BTreeMap<RamNeedKey, u64>,
    /// The weights loads whose need line was logged, by replica and the load's generation
    /// (P6.14): a load logs its estimate or its saved need once, not on every machine reading.
    pub logged_loads: BTreeSet<(ReplicaId, Generation)>,
}

/// One RAM need's ledger key (R4.4).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct RamNeedKey {
    /// The model's real path.
    pub pack: String,
    /// The pack's size in bytes.
    pub size_bytes: u64,
    /// The cards it loads on.
    pub cards: BTreeSet<Card>,
    /// The first `FLAGS_HASH_CHARS` hex of the launch flags' hash.
    pub flags: String,
}

/// How much RAM a replica needs (R4.1).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum Need {
    /// Nothing measured: the estimate is used and nothing is refused (R4.5).
    #[default]
    Unmeasured,
    /// A model without placements: one number (R4.1).
    Scalar(u64),
    /// A placed model: one number per placement (`docs/design-rules-cards-ram.md`
    /// §7.2).
    PerPlacement(BTreeMap<PlacementId, u64>),
}

#[cfg(test)]
mod rate_ring_tests {
    use std::sync::atomic::Ordering;

    use super::TurnFigures;

    /// One ms in ns.
    const MS: u64 = 1_000_000;
    /// The first sample's base stamp: 1000 s after the epoch.
    const BASE: u64 = 1_000_000_000_000;

    /// Integrator review M1: a writer caught between token `n + 1`'s stamp and
    /// its count's rise leaves the windowed rate standing. 1100 tokens 1 ms
    /// apart, the first token's stamp 100 s earlier; token 1101's stamp is
    /// stored in its slot and `generated` still says 1100. The newest 1024
    /// samples span 1023 ms, so Python's `_rate_of` answers 1023 / 1.023 s =
    /// 1000.0; a ring whose writer slot is the oldest kept sample's would hand
    /// that sample token 1101's stamp, the span would saturate to 0, and the
    /// rate would fall back to the lifetime mean, about 10.9.
    #[test]
    fn a_writer_between_its_stamp_and_its_count_leaves_the_windowed_rate() {
        let figures = TurnFigures::default();
        figures
            .first_token_unix_ns
            .store(BASE - 100_000 * MS, Ordering::Relaxed);
        let n: u32 = 1100;
        for k in 1..=n {
            figures.note_token(BASE + u64::from(k) * MS);
        }
        let next = n + 1;
        figures.token_times.0[TurnFigures::rate_slot(next)].store(BASE + u64::from(next) * MS, Ordering::Relaxed);
        let rate = figures.tok_s(BASE + u64::from(n) * MS);
        assert!(
            (rate - 1000.0).abs() < 1e-6,
            "the windowed rate over the newest 1024 samples is 1000.0, got {rate}"
        );
    }
}
