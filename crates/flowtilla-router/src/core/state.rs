//! The `Core` fields: the scheduling state the router's single owner holds
//! (`docs/plan.md` §6, task I-A).
//!
//! Every field cites the rules that read or write it, so a later task can find
//! its state without adding a field. Nothing here decides anything: the
//! feature modules of `docs/plan.md` §6 read and write these fields.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::time::{Duration, Instant};

use flowtilla_config::placements::GpuMode;
use flowtilla_hw::hardware::Snapshot;

use crate::bounds::{GROW_EVICT_COOLDOWN, GROW_EVICT_IDLE, OUTSIDE_MIB, RAM_FLOOR_DEFAULT_MIB, REPLACE_DRAIN_WAIT};
use crate::core::types::{
    Card, Cards, Effect, Generation, HeldSettle, Hold, HoldId, IdSource, LoadKind, ModelId, Need, Op, OpId, Outcome,
    Place, PlacementId, RamNeeds, ReplicaId, ReplicaState, RequestRecord, RoomHold, RoundKey, SessionKey, Swap, Turn,
    TurnId, TurnKind,
};

/// The configuration values the rules read (R1.1, R3.1, R4.7).
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    /// Whether a model whose cards are all free loads beside the others (T3,
    /// T4).
    pub co_resident: bool,
    /// The MiB an outside process may hold before it takes a card; 0 is off
    /// (R1.1).
    pub outside_mib: u64,
    /// The available RAM under which the least recently used parked model is
    /// ended (R4.7).
    pub ram_floor_mib: u64,
    /// The model cache's budget in MiB; 0 is off (R3.1).
    pub cache_mib: u64,
    /// Sleep a model idle this long (`--idle-sleep`; Python's
    /// `Service.idle_sleep_s`, `serve/service.py` L246). `None` is the Python's
    /// 0: no idle sleep (rule F10, M4).
    pub idle_sleep: Option<Duration>,
    /// Unload a model idle this long (`--idle-unload`; Python's
    /// `Service.idle_unload_s`, `serve/service.py` L245). `None` is the
    /// Python's 0: no idle unload (rule F10).
    pub idle_unload: Option<Duration>,
    /// The free VRAM a card must have before a model loads on it (`--min-free-vram-
    /// mib`; Python's `Service.min_free_vram_mib`, `serve/service.py` L247, wired
    /// at `serve/server.py` L506). 0 is the Python's default: no wait and no
    /// refusal. A load that is waiting for it is bounded by `MIN_FREE_VRAM_WAIT_S`
    /// and re-read every `MIN_FREE_VRAM_POLL_S`.
    pub min_free_vram_mib: u64,
    /// Re-place a resident model onto a more preferred placement once it has
    /// been idle this long (grow); `None` is off. Phase 6 step 7, the
    /// reload-based first piece.
    pub replace_grace: Option<Duration>,
    /// Drain a busy resident model (running or queued turns) to re-place it on
    /// a more preferred placement instead of waiting for it to stand idle for
    /// `replace_grace` (P6.7 extension; no Python counterpart). Needs
    /// `replace_grace` set and `co_resident` on. `false` is the grow-only
    /// behaviour.
    pub replace_drain: bool,
    /// How long a drain may hold a busy model's new turns before it gives up
    /// (`--replace-drain-wait-s`; P6.7 extension, no Python counterpart).
    /// Defaults to [`REPLACE_DRAIN_WAIT`](crate::bounds::REPLACE_DRAIN_WAIT).
    pub replace_drain_wait: Duration,
    /// Whether a drain may unload idle residents to free its preferred placement
    /// (P6.7 extension, no Python counterpart). Off by default; needs
    /// `replace_drain`, `replace_grace` and `co_resident`.
    pub grow_evict_idle: bool,
    /// How long a resident must have stood idle before a grow-evict may unload it.
    pub grow_evict_idle_for: Duration,
    /// How long after a shrink no grow-evict may unload anything.
    pub grow_evict_cooldown: Duration,
    /// Two models with vram budgets may share a card (docs/card-share-design.md); needs `co_resident`.
    pub card_share: bool,
    /// The MiB held back from a card's total when two budgeted models share it
    /// (docs/card-share-design.md: the engine's `vram-reserve-mib`); 0 by default.
    pub card_share_reserve_mib: u64,
    /// P6.5: whether a swap ends the resident with fewest cached conversation
    /// tokens (`--swap-policy fewest-tokens`) instead of today's ported rule.
    /// Off by default (`--swap-policy ported`).
    pub swap_fewest_tokens: bool,
    /// P6.5: how many swaps in a row one model may be the victim under
    /// `fewest-tokens` before it is protected for the next choice. Accepted
    /// with either policy (ignored under `ported`); 3 by default.
    pub swap_fairness: u32,
    /// Whether placed reserves are accepted (P6.10 slice 1, beyond parity):
    /// a placed reserve names only how many cards it needs and the router
    /// chooses them. `false` by default.
    pub placed_holds: bool,
    /// Whether model entries with `"kind": "embeddings"` are allowed (P6.10 slice 2a).
    /// Off by default; a model's `kind` is read only when this is on.
    pub services: bool,
}

/// Why a model's engine is being ended for a re-place (Phase 6 step 7).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplaceKind {
    /// The model moves to an EARLIER (more preferred) group.
    Grow,
    /// The model moves to a placement with FEWER cards because a newcomer (another
    /// model's load or a reserve) takes one of its cards (see `replace::shrink_mark`).
    Shrink,
    /// P6.7 extension: the model is busy, so no new turn is granted to it
    /// while its running turns finish; once `running_by` reaches zero the
    /// entry becomes [`Grow`](Self::Grow) and the grow ending opens. The
    /// model's queued turns stay queued throughout.
    Drain,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            co_resident: false,
            outside_mib: OUTSIDE_MIB,
            ram_floor_mib: RAM_FLOOR_DEFAULT_MIB,
            cache_mib: 0,
            idle_sleep: None,
            idle_unload: None,
            min_free_vram_mib: 0,
            replace_grace: None,
            replace_drain: false,
            replace_drain_wait: REPLACE_DRAIN_WAIT,
            grow_evict_idle: false,
            grow_evict_idle_for: GROW_EVICT_IDLE,
            grow_evict_cooldown: GROW_EVICT_COOLDOWN,
            card_share: false,
            card_share_reserve_mib: 0,
            swap_fewest_tokens: false,
            swap_fairness: 3,
            placed_holds: false,
            services: false,
        }
    }
}

/// One replica's restart tries (`docs/plan.md` §6, task 12d's half task 5e lands).
///
/// Python: `ProcessEngine.restart(tries=..)`'s counter and its `RESTART_RETRY_S`
/// spacing, `serve/engine/process.py` L713-740, reached from
/// `Service.ensure_loaded` (`serve/service.py` L515). The Core owns no clock, so
/// the tries are counted per replica and per [`RESTART_WINDOW_S`][crate::bounds]
/// rather than per call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Restart {
    /// How many starts of this replica have failed since the last one that ended
    /// well, or since the window opened.
    pub tries: u32,
    /// When the first of those failures came, which the window is measured from.
    pub at: Instant,
}

/// A load waiting for the free VRAM it needs (`--min-free-vram-mib`; rule R1.3's
/// sibling in `serve/service.py` L485-496).
///
/// Python: adapted: `Service._ensure_loaded` polls `free_vram_mib()` every
/// `0.5 s` inside a 15 s deadline and then raises `GpuBusy`; the Core has no
/// thread to poll on, so the wait is a deadline the actor's `Tick` re-reads at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VramWait {
    /// When the wait began, which the bound is measured from.
    pub since: Instant,
    /// When it gives up: `MIN_FREE_VRAM_WAIT_S` after `since`.
    pub deadline: Instant,
    /// When it looks at the reading again: `MIN_FREE_VRAM_POLL_S` after the last
    /// look, and never past `deadline`.
    pub next: Instant,
    /// The op the swap claimed for the load, which the held `StartOp` names.
    pub op: OpId,
    /// The RAM a wake of this replica will free, credited against the need the load
    /// checks (`docs/design.md` §4.2 #6, R4.6 step 3).
    pub credit_mib: u64,
}

/// One written placement, or one a shape stood for (R1.7, S6).
///
/// Python: a `Placement` of `Service.placements`. The lifecycle that ends and
/// re-picks them is task 8a's (`docs/plan.md` §6).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Placement {
    /// The written placement it came from; every card a shape stands for keeps
    /// it (R1.7).
    pub group: usize,
    /// The cards it stands on, `None` where they are unknown and so conflicting
    /// with everything (S6).
    pub cards: Cards,
    /// How its cards work together (R5.4).
    pub gpu_mode: Option<GpuMode>,
}

/// How a model's engine sizes its RAM when it starts (P6.13, no Python counterpart).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RamSizing {
    /// It takes a fixed amount: a load is refused unless its measured need fits (rule R4.6).
    #[default]
    Fixed,
    /// It sizes its RAM to what is free (Basalt's expert tier): only RAM under the floor refuses it.
    ToFree,
}

/// A model: what the queue, the residents and the round-robin are keyed by
/// (T1, T12, P1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Model {
    /// Its name, which the logs, `load_failure` and the views show (F2, R2.9).
    pub name: String,
    /// Its replicas, the primary first (P1).
    pub replicas: Vec<ReplicaId>,
    /// Whether it is a pool (P1).
    pub pool: bool,
    /// Its placements, in the order it was written (R1.7).
    pub placements: Vec<PlacementId>,
    /// The placement its engine stands on (F7 `_placement_of`).
    pub active: Option<PlacementId>,
    /// Whether an external sleep control put it to sleep (E1, E2).
    pub external_sleep: bool,
    /// When its last request came, which an idle unload waits for (F10).
    pub last_request_at: Option<Instant>,
    /// When an idle sleep of this model was last refused, which the refusal
    /// stands until the next request re-bases it (F10: Python's
    /// `Service.sleep_refused_at`, `serve/service.py` L835, L867-874). The
    /// idle check does not retry a refused sleep while this is set; the grant
    /// clears it (a new request re-bases the idle bound).
    pub sleep_refused_at: Option<Instant>,
    /// The pack's real path (R4.4's `_pack_of`: `realpath(model_path)`), which only
    /// the actor can read - the core does no file I/O and never sees an engine's
    /// argv (`docs/design.md` §3.4). With the size and the cards the replica
    /// carries it is the RAM needs ledger's key, which [`crate::ram::need_keys`]
    /// builds for the room check: a saved need under it refuses the load before its
    /// engine starts (rule R4.6 step 2). `None` until the start-up wiring names it,
    /// and a model that cannot be keyed has no saved need and is never refused for
    /// one (R4.4: unkeyable is not saved and not read).
    pub pack: Option<String>,
    /// The engine's launch words behind the ledger key's `flags` hash (R4.4's
    /// `_flags_of`: the flags decide how much RAM the load adds, so a changed flag
    /// is a new key). The model's config's, named at registration as `pack` is: a
    /// replica carries no engine argv of its own, so a pool's replicas share one
    /// key until an event of its own carries each engine's words.
    pub flags: Option<Vec<String>>,
    /// The requests this model has accounted (TM10b-2a): Python's
    /// `account.requests_done` (basalt @ 0db0a4faa serve/service.py 251), the
    /// ONE counter - the history row's number (`r_{requests_done:04d}`, 2326)
    /// and the totals books' `requests` both come from it. Seeded at start
    /// from the model's totals file (`load_totals`, 310-311,
    /// [`crate::api::Setup::seed_requests`]); a totals reset zeroes it
    /// (`Event::TotalsReset`).
    pub requests_done: u64,
    /// The loads of this model that ended well since the router started, each
    /// counted where the load's answer lands ([`crate::schedule`]'s
    /// `load_answered`, the one place a load is recorded as succeeded). The
    /// eager start-up load's row poll reads it beside the state word: a re-place
    /// can unload the model between two polls, so a finished load stands even
    /// where the row no longer says `loaded` (2026-12-19, the shrink that ended
    /// the model 0.1 ms after the load).
    pub loads_done: u64,
    /// The most VRAM this model may hold on its cards, in MiB (docs/card-share-design.md): one figure for every card or
    /// one per card; a card it names no budget for is never shared. `None` never shares a card.
    pub vram_budget: Option<flowtilla_config::sampling::VramBudget>,
    /// What this model serves (P6.10 slice 2a): read only when `Config::services` is on.
    pub kind: flowtilla_config::schema::ModelKind,
    /// Whether this model takes part in a grow-evict (P6.7 extension, no
    /// Python counterpart): `false` keeps it from growing by evicting idle
    /// residents and from being evicted by another's grow. `true` by default;
    /// read only when `Config::grow_evict_idle` is on.
    pub grow_evict: bool,
    /// Whether this model's engine sizes its RAM to what is free when it starts (Basalt's expert tier
    /// does), so a load may start with less RAM than its measured need (P6.13, no Python counterpart:
    /// the Python refuses such a load). `RamSizing::Fixed` by default; the start-up sets it for Basalt models.
    pub ram_sizing: RamSizing,
}

/// One model's totals reset in flight (TM10b-2a M2, [`Core::totals_resets`]).
#[derive(Debug, Clone, PartialEq)]
pub struct TotalsResetState {
    /// The reset running now: its ticket, and the instant the sweep ends it as
    /// failed when no outcome came ([`crate::bounds::TOTALS_RESET_DEADLINE`]
    /// after it began).
    pub running: (u64, Instant),
    /// The resets that arrived while one runs, in arrival order: each begins
    /// when the one before it ends, as Python's lock serializes them.
    pub queued: VecDeque<u64>,
    /// The settles that came while a reset runs, in the order they came: each
    /// summary is recorded in the history at once but numbered and accounted
    /// only once the reset's outcome is known - Python's request waiting on
    /// `status_lock` (basalt @ 0db0a4faa serve/service.py 2284). Each carries
    /// what the numbering and the accounting read, so a settle whose record the
    /// history cap (`HISTORY_LIMIT`) evicted meanwhile is still numbered and
    /// counted; only its history placement is skipped, as Python's capped deque
    /// drops the row too. Bounded by the settles of one reset: the reset ends
    /// within [`crate::bounds::TOTALS_RESET_DEADLINE`].
    pub held: VecDeque<HeldSettle>,
}

impl Model {
    /// What the start-up registry leaves a model that has not loaded (T12,
    /// P1): `name` over `replicas` and `placements`, not a pool, nothing
    /// loaded, no pick of its own, never requested, never refused. These
    /// three are the fields a caller must choose; every other field is at its
    /// empty default, and a caller that needs one names it over this with
    /// functional update syntax.
    #[must_use]
    pub fn new(name: String, replicas: Vec<ReplicaId>, placements: Vec<PlacementId>) -> Self {
        Self {
            name,
            replicas,
            pool: false,
            placements,
            active: None,
            external_sleep: false,
            last_request_at: None,
            sleep_refused_at: None,
            pack: None,
            flags: None,
            requests_done: 0,
            loads_done: 0,
            vram_budget: None,
            kind: flowtilla_config::schema::ModelKind::Chat,
            grow_evict: true,
            ram_sizing: RamSizing::Fixed,
        }
    }
}

/// One engine of a model (P1).
#[derive(Debug, Clone, PartialEq)]
pub struct Replica {
    /// The model it belongs to; the primary of a pool (P1).
    pub model: ModelId,
    /// Where its engine is (design.md §4.1).
    pub state: ReplicaState,
    /// How much RAM it needs, measured or not (R4.1).
    pub ram_need: Need,
    /// Its pack's size in bytes, for the estimate that is never a refusal
    /// (R4.5).
    pub size_bytes: Option<u64>,
    /// The cards of this replica alone: its own `gpu_indices` plus its encoder
    /// card, `None` where they are unknown (S6, R0). A pool replica and an
    /// unplaced model are judged on these, with no placement to read (R3.6,
    /// R4.4, M8).
    pub cards: Cards,
}

/// The model cache: the parked replicas, least recently used first, against one
/// budget (R3.1).
///
/// The books are state (this module); task 11a-1 owns the bookkeeping methods,
/// which live with the rest of parking in [`crate::park`] and re-export this type,
/// so `crate::park::ModelCache` is this. Python: `ModelCache`
/// (`serve/parking.py` L11-74). Generic over the key: the core keys by
/// `ReplicaId`. The books hold no memory; they decide what the budget allows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelCache<K> {
    /// Its budget in MiB; 0 means off (R3.1).
    pub budget_mib: u64,
    /// The parked keys and the RAM each holds, least recently used first
    /// (R3.1, R3.3).
    pub entries: Vec<(K, u64)>,
}

/// The sleep-control state (E1, E2).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SleepControl {
    /// The model externally asleep; no automatic turns until it wakes (E2).
    pub external_sleep: Option<ModelId>,
    /// The transition under way, or `None` (E1).
    pub op: Option<OpId>,
    /// Whether the transition under way is a wake (E1).
    pub waking: bool,
    /// The model the transition owns, which blocks joins, preloads, reserves
    /// and unloads (E1).
    pub target: Option<ModelId>,
}

/// What the worker's error guard remembers (F5).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WorkerError {
    /// The last error it printed.
    pub last: Option<String>,
    /// When it printed it.
    pub at: Option<Instant>,
    /// How many times the same error repeated since.
    pub repeats: u64,
}

/// A turn that has ended: its id is never reused, so a late report naming it is
/// stale and is logged and ignored (design.md §4.1, task 5a).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tombstone {
    /// The model it waited for.
    pub model: ModelId,
    /// What it was for.
    pub kind: TurnKind,
    /// When it ended.
    pub at: Instant,
}

/// A reserve's POST still waiting for its hold (R2.5).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingReply {
    /// The holds it waits for, the booked one first (R2.5). A repeat has no
    /// booked hold and so lists its covering holds alone (R2.2 step 11's
    /// `not fresh` branch).
    pub holds: Vec<HoldId>,
    /// The hold this reserve booked (R2.2 step 10), `None` for a reserve that
    /// booked nothing: a repeat parks on its pid's reading (R2.2 step 6) having
    /// taken no card for itself. It is the half of the record a refusal takes
    /// with it (`holds/booking.rs`'s `unbook`, `holds/reply.rs`'s
    /// `failed`/`released` answer) and the hold a refusal names: a repeat is
    /// refused with nothing booked and nothing released, so its answer names no
    /// hold, as the Python's refusal is raised before anything is booked
    /// (`serve/router.py` L980-981).
    pub booked: Option<HoldId>,
    /// The cards it asked for (R2.5).
    pub cards: Vec<Card>,
    /// Who asked (R2.5).
    pub holder: String,
    /// When it answers `pending` (R2.5, `HOLD_ANSWER_S`).
    pub deadline: Instant,
    /// The covering holds the booking stamped: the ones its stamp changed from
    /// carrying no pid of its own (R2.2 step 10, the fuzz's FIX-14). A refusal
    /// takes exactly these back - and only these: a covering hold that already
    /// carried the same unverified pid before the booking, or another holder's,
    /// keeps the pid it carried (followups "14fix").
    pub stamped: Vec<HoldId>,
}

/// A placed reserve waiting for eligible cards (P6.10 slice 1), in FIFO
/// order: the front is tried first and no later place overtakes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingPlace {
    /// The placed reserve as asked.
    pub place: Place,
    /// When it was queued, which its answer window is measured from.
    pub since: Instant,
    /// When the wait ends: `since + wait`, or `since +
    /// PLACE_WAIT_DEFAULT` when no `wait` was given.
    pub wait_until: Instant,
}

/// A card's free VRAM, kept for `FREE_CACHE_S` (R1.3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FreeReading {
    /// When it was read.
    pub at: Instant,
    /// Its free MiB, or `None` where it could not be read.
    pub free_mib: Option<u64>,
    /// Its total MiB, or `None` where it could not be read.
    pub total_mib: Option<u64>,
}

/// A card's outside processes, kept for `FREE_CACHE_S` (R1.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutsideReading {
    /// When it was read.
    pub at: Instant,
    /// The processes holding memory on it, most memory first, without the
    /// router's own engines (R1.2).
    pub procs: Vec<(u32, u64)>,
}

/// A pool's session keys, most recently used last (P2 step 4).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PoolSessions {
    /// The keys and the replica each was last granted to.
    pub entries: Vec<(SessionKey, ReplicaId)>,
}

/// A model booked but not yet registered (rule 12c, `add_service`): the model
/// entry and its replicas as [`Setup::stage_model`](crate::api::Setup::stage_model)
/// reserved them, held OUTSIDE `models` and `replicas` until the start-up
/// slot turns READY and [`registry::on_registered`](crate::registry::on_registered)
/// installs them into the books under the slot's name.
///
/// In the Python a starting or a refused model is in none of the router's
/// books - services, engines, pools, front, current included - until
/// `add_service` runs at READY (`serve/router.py` 699-713 @ basalt
/// 0db0a4faa); this is the Rust's half of that: the books hold nothing about a
/// model the registration has not taken yet, so the gate's `core.models`
/// membership stays the Python's `services` and a refused model never bypasses
/// it. Nothing in the core reads a staged entry - the invariant checker walks
/// the books, and a staged model is in none of them until it is installed.
#[derive(Debug)]
pub struct Staged {
    /// The model entry to install, under the slot's name at READY.
    pub entry: Model,
    /// The replicas to install with it, in the order they were staged.
    pub replicas: Vec<(ReplicaId, Replica)>,
}

/// One replica's cached-conversation figures (P6.5, step B): the tokens the
/// last conversation that ran on each of its slots left in the engine's KV
/// cache, for the engine generation they belong to. [`Core::cached_tokens`]
/// reads it for the `fewest-tokens` swap policy (P6.5, step C).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConvBook {
    /// The engine generation the figures in `slots` belong to.
    pub generation: Generation,
    /// Per slot, the tokens of the last request that ended on that slot:
    /// `prompt_tokens + output_tokens`, as `u64`.
    pub slots: BTreeMap<u32, u64>,
}

/// Everything the router knows (design.md §4.1).
///
/// One owner, events in, effects out: no locks, no I/O and no clock of its own
/// (`handle` is given `now`).
#[derive(Debug)]
pub struct Core {
    /// The configuration values the rules read.
    pub config: Config,
    /// Every model, keyed by its id (T1, T12, P1).
    pub models: BTreeMap<ModelId, Model>,
    /// Every replica, keyed by its id (P1).
    pub replicas: BTreeMap<ReplicaId, Replica>,
    /// Models booked but not yet registered (rule 12c, `add_service`,
    /// `serve/router.py` 699-713 @ basalt 0db0a4faa): the entries and
    /// replicas [`Setup::stage_model`](crate::api::Setup::stage_model)
    /// reserved for the start-up slots, OUTSIDE `models` and `replicas`.
    /// Nothing in the core reads them - the gate's `core.models` membership
    /// is the Python's `services` - and the one touch is the install in
    /// [`registry::on_registered`](crate::registry::on_registered) when a
    /// slot turns READY; a slot that ends FAILED never installs, and its
    /// staged entry stays here, unread.
    pub staged: BTreeMap<ModelId, Staged>,
    /// The process tree per replica, the engine's own pid first then its sidecars
    /// (rule R1.2 `_own_pids`): the memory they hold on a card is the router's,
    /// not an outside job's. Kept while the replica's process is alive - a Parked
    /// or Asleep engine included - and cleared when it exits, so the card choice
    /// reads a sidecar and a sleeping engine as the router's own.
    ///
    /// One meaning is carried by an EMPTY tree rather than by a missing entry: a
    /// replica that is `Resident` with a turn still running on it, whose process
    /// has been observed gone, is "exited, not yet ended" - `RunningTurnNotResident`
    /// keeps it `Resident` until its last turn leaves, so the registry cannot drop
    /// the entry and leave the books saying the engine is up. An empty tree says
    /// "this replica has no process"; a missing one says nothing at all, which is
    /// also what a replica this core never started looks like.
    /// `schedule::grant::engine_lives` is the one reading of it, and
    /// `schedule::fail::end_corpse` takes the entry back out when it ends the
    /// replica.
    pub pids: BTreeMap<ReplicaId, Vec<u32>>,
    /// Every placement, keyed by its id (R1.7, S6).
    pub placements: BTreeMap<PlacementId, Placement>,
    /// The queue, in FIFO order (T1, T2, R2.3).
    pub queue: VecDeque<TurnId>,
    /// Every turn the books still account for, keyed by its id (T1, T11): the
    /// queued and the running, and - until their tombstone's bound runs out -
    /// the ended (T1's `failed` or `left`, read through
    /// [`turn_is_terminal`](crate::core::transitions::turn_is_terminal)). An
    /// ended turn leaves with its tombstone in the pass's sweep (review A1-1:
    /// the Python keeps a Turn only in the queue and the handler's local
    /// variable, so an ended turn is garbage, and a book that walked every turn
    /// ever taken grew with the lifetime request count); a `Queued` or a
    /// `Running` turn is never removed.
    pub turns: BTreeMap<TurnId, Turn>,
    /// Granted requests that have not left (T7, T11).
    pub running: u64,
    /// Granted requests per model (T7, T11, S5).
    pub running_by: BTreeMap<ModelId, u64>,
    /// Granted generation requests per replica (P2 step 5).
    pub in_flight: BTreeMap<ReplicaId, u64>,
    /// The model whose turns run now: the last loaded (T12).
    pub current: Option<ModelId>,
    /// The front: the model the status routes show while none is loaded
    /// (basalt @ 0db0a4faa serve/router.py 346, 683-685, 707: `_front` is the
    /// FIRST service the router took - `services[0]` for the models it was
    /// built with, else the first `add_service` at READY - not the config's
    /// first model). `None` until a model joins the books.
    ///
    /// HOOK in the TM10b-2a shown commit: nothing sets it yet; the run that
    /// fills it sets it where a model first joins the books (`Setup`'s booking
    /// and `registry::on_registered`) and `views::shown` falls back to it.
    pub front: Option<ModelId>,
    /// The loaded models, in load order (T12).
    pub residents: Vec<ModelId>,
    /// The replicas whose engine a placement move is ending gracefully, and
    /// the placement the model moves to once the end answers (stability (a)):
    /// until then `active` and the replica's `cards` still stand on the
    /// placement the engine is writing its conversations from.
    pub moving: BTreeMap<ReplicaId, PlacementId>,
    /// The swap under way; at most one, and no other decision is made while it
    /// is in flight (S2, T13).
    pub swap: Option<Swap>,
    /// The model being unloaded, which holds new turns and swaps (F10, P3, E1).
    pub unloading: Option<ModelId>,
    /// The models whose engine is being ended for a re-place (Phase 6 step 7)
    /// and that get a preload once Cold; empty unless `Config::replace_grace`
    /// is set.
    pub replacing: BTreeMap<ModelId, ReplaceKind>,
    /// When each model's drain began (P6.7 extension), read by the drain's
    /// wait bound; an entry stands only while [`replacing`](Self::replacing)
    /// holds the model as [`ReplaceKind::Drain`].
    pub drain_since: BTreeMap<ModelId, Instant>,
    /// Models whose drain gave up at its wait bound (P6.7 extension): a
    /// drain does not restart for them while they stay busy and resident.
    /// A model leaves when it goes idle (no running and no queued turns)
    /// or stops being resident.
    pub drain_gave_up: BTreeSet<ModelId>,
    /// The grower and the idle resident a grow-evict is unloading for it; stands
    /// only while [`unloading`](Self::unloading) is that resident (P6.7 extension).
    pub grow_evicting: Option<(ModelId, ModelId)>,
    /// The last event a Shrink re-place or a swap that ends residents stood, or a grow-evict's idle unload failed,
    /// read by the grow-evict cooldown; written only with `grow_evict_idle` on.
    pub last_shrink_at: Option<Instant>,
    /// When a counted turn of the model last left, read by the re-place's idle
    /// clock (Phase 6 step 7).
    pub last_turn_end: BTreeMap<ModelId, Instant>,
    /// The placement the router chose per model, till it loads (F7, R1.9).
    pub choice: BTreeMap<ModelId, PlacementId>,
    /// The round-robin pointer per (model, group) (R1.6, F7 `_round_up`).
    pub round: BTreeMap<RoundKey, usize>,
    /// The holds standing for the reservations, queued or resident (H1, R2.1).
    pub holds: BTreeMap<HoldId, Hold>,
    /// Why the hold on a card last failed, until the next reserve of it books
    /// (R2.1, R2.9).
    pub card_errors: BTreeMap<Card, String>,
    /// The model cache: the parked replicas, least recently used first (R3.1).
    pub cache: ModelCache<ReplicaId>,
    /// The RAM needs measured in this run and the ledger they are read from
    /// (R4.1, R4.4).
    pub ram_needs: RamNeeds,
    /// The last reading of the machine, and when it was taken (R1.3, S6).
    pub snapshot: Option<(Snapshot, Instant)>,
    /// The sleep-control state (E1, E2).
    pub sleep: SleepControl,
    /// The last load failure per model, until one succeeds (F3).
    pub errors: BTreeMap<ModelId, String>,
    /// The finished requests per model, newest last, bounded by
    /// `HISTORY_LIMIT` (F3's `requests` row; Python's `Service.history`,
    /// `serve/service.py` L226). Written when a request's turn leaves
    /// (`schedule::on_leave`, T11) and read by the history view (`views`):
    /// the record stays with its model across a swap's ends.
    pub history: BTreeMap<ModelId, VecDeque<RequestRecord>>,
    /// The totals resets in flight, per model (TM10b-2a M2): the core's stand-in
    /// for Python's `status_lock` held across the file reset (basalt @ 0db0a4faa
    /// serve/handler.py 737-742). A model with no entry has no reset pending.
    pub totals_resets: BTreeMap<ModelId, TotalsResetState>,
    /// The turns that have ended, so a late report is stale (design.md §4.1).
    /// Every ended turn carries one - written at the point where it ends where
    /// the ending is reachable from the books that end it, and stamped by the
    /// pass for the rest (review A1-1) - and the pass sweeps each one out, with
    /// the turn it stands for, once its bound has run out: `TOMBSTONE_TTL`, the
    /// spent window of the id, for a tombstone the report of an unknown id
    /// leaves, and the turn's own longer bound for a turn's, so the reclaim
    /// never runs inside the window a late report or a reader of the ended turn
    /// can still stand in. The tombstone is both the answer to a late report
    /// and the clock that reclaims the turn.
    pub tombstones: BTreeMap<TurnId, Tombstone>,
    /// The ops running, keyed by their never-reused ids (design.md §4.1).
    pub ops: BTreeMap<OpId, Op>,
    /// The replies still waiting on a hold (R2.5).
    pub pending: BTreeMap<TurnId, PendingReply>,
    /// Placed reserves waiting for eligible cards, FIFO (P6.10 slice 1).
    pub pending_places: VecDeque<PendingPlace>,
    /// Provisional placed bookings awaiting a pid answer: turn -> holder.
    pub placed_turns: BTreeMap<TurnId, String>,
    /// The last reason a place of each holder ended without a hold, read
    /// later by `GET /v1/cards` (P6.10 slice 1).
    pub place_errors: BTreeMap<String, String>,
    /// The models currently over their VRAM budget on each card, by card
    /// (docs/card-share-design.md); empty while card-share is off.
    pub over_budget: BTreeMap<Card, BTreeSet<ModelId>>,
    /// The free MiB read per card, kept for `FREE_CACHE_S` (R1.3).
    pub free: BTreeMap<Card, FreeReading>,
    /// The outside processes read per card, kept for `FREE_CACHE_S` (R1.2).
    pub outside: BTreeMap<Card, OutsideReading>,
    /// The session keys a pool remembers, per primary (P2 step 4).
    pub pool_sessions: BTreeMap<ModelId, PoolSessions>,
    /// The recent prefixes per replica (P2 step 4).
    pub pool_prefixes: BTreeMap<ReplicaId, VecDeque<String>>,
    /// Whether the server is stopping (F11).
    pub stopping: bool,
    /// How many swaps finished since the start (S2 step 9).
    pub swaps: u64,
    /// What the worker's error guard remembers (F5).
    pub worker_error: WorkerError,
    /// The failed starts of a replica, counted per window (rule S1's exception
    /// path's neighbour: a start that exited before its READY line is retried,
    /// `RESTART_TRIES` times inside `RESTART_WINDOW_S`; task 12d's, landed by 5e).
    /// Cleared when a start of that replica ends well.
    pub restarts: BTreeMap<ReplicaId, Restart>,
    /// The VRAM reserve each replica keeps free (`POST /v1/vram`; Python's
    /// `Service.vram_reserve`, `serve/service.py` L249), re-applied after a restart
    /// (`serve/service.py` L523-527). Keyed by replica because a pool's replicas
    /// reserve one at a time.
    pub vram_reserve: BTreeMap<ReplicaId, u64>,
    /// VRAM reserves queued while a turn of the model runs (`POST /v1/vram`):
    /// applied when the model's last running turn leaves, replacing any
    /// earlier queued reserve. `None` is the bare `VRAM`.
    pub vram_queued: BTreeMap<ModelId, Option<u64>>,
    /// Replicas whose `ApplyVramReserve` the actor has run but not yet
    /// reported finished (`Event::VramApplied`): the model's turns stay
    /// gated until every one reports, whatever its outcome.
    pub vram_applying: BTreeMap<ModelId, BTreeSet<ReplicaId>>,
    /// The loads waiting for free VRAM they may not have yet
    /// (`Config::min_free_vram_mib`), keyed by replica: the bounded wait of
    /// `serve/service.py` L485-496.
    pub vram_wait: BTreeMap<ReplicaId, VramWait>,
    /// The failure of the start of a model that had never been resident, kept for
    /// the requests that waited for that start (Python's `Service.boot_error`,
    /// `serve/service.py` L108, L445-446, L456-457). Popped when a start of that
    /// model ends well, as `errors` is (F3).
    pub boot_error: BTreeMap<ModelId, Outcome>,
    /// The core's next deadline: when the actor sends the next [`Event::Tick`]
    /// (design.md §4.1). A hold with a pid bounds the wait at `HOLD_BEAT_S`
    /// (R2.3), a busy park retries every `PARK_BUSY_RETRY_S` until
    /// `PARK_BUSY_WAIT_S` (S7), the floor guard beats every `GUARD_BEAT_S`
    /// (R4.8) and the idle checks run every idle period (F10). `None` when
    /// nothing is armed.
    pub next_deadline: Option<Instant>,
    /// When the floor guard next looks at the RAM (rule R4.8): the Python's guard
    /// thread sleeps `GUARD_BEAT_S` before every look (`start_guard`,
    /// `serve/router.py` L1146-1152), so a `Tick` that comes sooner - another owner
    /// armed it - does not look again, and the beat is armed here because the core
    /// owns no thread. `None` before the first beat.
    pub guard_next: Option<Instant>,
    /// The weights load held for RAM (rule R4.6 step 4's "re-read and repeat"), and
    /// what its room check booked to end: the swap of S1 step 7 and the F9 load path
    /// both hold here, because both are the worker pass re-running them on the
    /// ending's answer or on the reading their `ReadRam` brought back. `None` when
    /// no load is held.
    pub room: Option<RoomHold>,
    /// The cached-conversation figures per replica (P6.5, step B): the
    /// [`ConvBook`] of each replica that has ended a request with a slot.
    /// Written by [`crate::schedule::conv_book::record`] on a finished
    /// request; [`Core::cached_tokens`] reads it for the `fewest-tokens`
    /// swap policy (P6.5, step C).
    pub conv_tokens: BTreeMap<ReplicaId, ConvBook>,
    /// P6.5 `fewest-tokens` (rule R1.5 step 2): swaps in a row each model
    /// was a victim of. Written only under `fewest-tokens` (in
    /// `schedule::swap::start_swap`); empty under the ported rule.
    pub victim_streak: BTreeMap<ModelId, u32>,
    /// The never-reused ids, shared with the actor (`docs/design.md` §3.2).
    ids: IdSource,
}

impl Core {
    /// A router with nothing in it and ids of its own (T12, S2).
    #[must_use]
    pub fn new(config: Config) -> Self {
        Self::with_ids(config, IdSource::new())
    }

    /// A router with nothing in it, drawing its ids from `ids` so that the
    /// actor and a handler draw from the same counters
    /// (`docs/design.md` §3.2, M1).
    #[must_use]
    pub fn with_ids(config: Config, ids: IdSource) -> Self {
        // R3.1: the books carry the `Config`'s budget from the start, so a reader
        // of `cache.budget_mib` - the invariant's cache check, the over-budget
        // walk, the wake's - never has to be told to sync it first (M-C2 item 4;
        // `park::budget` used to).
        let budget_mib = config.cache_mib;
        Self {
            config,
            models: BTreeMap::new(),
            replicas: BTreeMap::new(),
            staged: BTreeMap::new(),
            pids: BTreeMap::new(),
            placements: BTreeMap::new(),
            queue: VecDeque::new(),
            turns: BTreeMap::new(),
            running: 0,
            running_by: BTreeMap::new(),
            in_flight: BTreeMap::new(),
            current: None,
            front: None,
            residents: Vec::new(),
            moving: BTreeMap::new(),
            swap: None,
            unloading: None,
            replacing: BTreeMap::new(),
            drain_since: BTreeMap::new(),
            drain_gave_up: BTreeSet::new(),
            grow_evicting: None,
            last_shrink_at: None,
            last_turn_end: BTreeMap::new(),
            choice: BTreeMap::new(),
            round: BTreeMap::new(),
            holds: BTreeMap::new(),
            card_errors: BTreeMap::new(),
            // R3.1: the books carry the `Config`'s budget from the start (bound
            // above, before `config` moves into the core).
            cache: ModelCache {
                budget_mib,
                entries: Vec::new(),
            },
            ram_needs: RamNeeds::default(),
            snapshot: None,
            sleep: SleepControl::default(),
            errors: BTreeMap::new(),
            history: BTreeMap::new(),
            totals_resets: BTreeMap::new(),
            tombstones: BTreeMap::new(),
            ops: BTreeMap::new(),
            pending: BTreeMap::new(),
            pending_places: VecDeque::new(),
            placed_turns: BTreeMap::new(),
            place_errors: BTreeMap::new(),
            over_budget: BTreeMap::new(),
            free: BTreeMap::new(),
            outside: BTreeMap::new(),
            pool_sessions: BTreeMap::new(),
            pool_prefixes: BTreeMap::new(),
            stopping: false,
            swaps: 0,
            next_deadline: None,
            guard_next: None,
            room: None,
            worker_error: WorkerError::default(),
            restarts: BTreeMap::new(),
            vram_reserve: BTreeMap::new(),
            vram_queued: BTreeMap::new(),
            vram_applying: BTreeMap::new(),
            vram_wait: BTreeMap::new(),
            boot_error: BTreeMap::new(),
            conv_tokens: BTreeMap::new(),
            victim_streak: BTreeMap::new(),
            ids,
        }
    }

    /// The shared id source, so the actor draws from the core's counters
    /// (`docs/design.md` §3.2).
    #[must_use]
    pub fn ids(&self) -> &IdSource {
        &self.ids
    }

    /// The next model id, never reused (design.md §4.1).
    #[must_use]
    pub fn next_model(&self) -> ModelId {
        self.ids.next_model()
    }

    /// The next replica id, never reused (design.md §4.1).
    #[must_use]
    pub fn next_replica(&self) -> ReplicaId {
        self.ids.next_replica()
    }

    /// The next placement id, never reused (design.md §4.1).
    #[must_use]
    pub fn next_placement(&self) -> PlacementId {
        self.ids.next_placement()
    }

    /// The next turn id, never reused (design.md §4.1).
    #[must_use]
    pub fn next_turn(&self) -> TurnId {
        self.ids.next_turn()
    }

    /// The next op id, never reused, so a stale completion is recognised
    /// (design.md §4.1).
    #[must_use]
    pub fn next_op(&self) -> OpId {
        self.ids.next_op()
    }

    /// The next hold id, never reused (design.md §4.1).
    #[must_use]
    pub fn next_hold(&self) -> HoldId {
        self.ids.next_hold()
    }

    /// The next generation, never reused and never 0 (design.md §4.1).
    #[must_use]
    pub fn next_generation(&self) -> Generation {
        self.ids.next_generation()
    }

    /// The model's cached conversation tokens (P6.5, step B): the sum, over
    /// the model's replicas, of the slot values of each replica whose book's
    /// generation equals the replica's current generation.
    ///
    /// A replica with no current generation (cold, down) or a book of an older
    /// generation counts 0. Unknown model counts 0. Adds saturate.
    ///
    /// A sleeping, parked or waking replica keeps its book on purpose:
    /// Basalt's sleep and the model cache keep the engine's memory (the
    /// driver restores it at the same addresses), so the conversations
    /// survive and ending the model would lose them.
    #[must_use]
    pub fn cached_tokens(&self, model: ModelId) -> u64 {
        let Some(entry) = self.models.get(&model) else {
            return 0;
        };
        let mut total = 0_u64;
        for replica in &entry.replicas {
            let Some(current) = self.replicas.get(replica).and_then(|entry| entry.state.generation()) else {
                continue;
            };
            let Some(book) = self.conv_tokens.get(replica) else {
                continue;
            };
            if book.generation != current {
                continue;
            }
            for value in book.slots.values() {
                total = total.saturating_add(*value);
            }
        }
        total
    }

    /// The parked half of S1's exception path (rule R3.3, `serve/router.py`
    /// L1512-1518): a swap or load that failed before the wake returns the target's
    /// claimed wake replicas to the books, asleep, so the next turn wakes them
    /// again. The claim took the book and its figure out of the cache at S1 step 2,
    /// and the figure the claim took is the swap's own record (`Swap::waking`), so
    /// the book comes back holding what the replica held when the claim took it.
    ///
    /// It lives on the core because both the wake module and the owner of a
    /// failure's cleanup (`schedule::fail`) hand a claimed wake back this way, and
    /// the failure owner's layer has no edge to `park`; the hand-back is core books
    /// either way, so one body serves both (the review's one-owner rule).
    pub fn return_claimed_wakes(&mut self, target: ModelId, effects: &mut Vec<Effect>) {
        if self.config.cache_mib == 0 || self.cache.budget_mib == 0 {
            return;
        }
        let Some(model) = self.models.get(&target) else {
            return;
        };
        let replicas = model.replicas.clone();
        let model_name = model.name.clone();
        for replica in replicas {
            let claimed = matches!(
                self.replicas.get(&replica).map(|entry| &entry.state),
                Some(ReplicaState::Loading { kind, .. }) if *kind == LoadKind::Wake
            );
            if !claimed || self.cache.entries.iter().any(|(kept, _)| *kept == replica) {
                continue;
            }
            let held = self
                .swap
                .as_ref()
                .and_then(|swap| {
                    swap.waking
                        .iter()
                        .find_map(|(waking, mib)| (*waking == replica).then_some(*mib))
                })
                .unwrap_or(0);
            let Some(state) = self.replicas.get(&replica).map(|entry| entry.state.clone()) else {
                continue;
            };
            let (placement, generation, carried) = match &state {
                ReplicaState::Loading {
                    placement,
                    generation,
                    op,
                    ..
                } => (*placement, *generation, Some(*op)),
                ReplicaState::Parked {
                    placement, generation, ..
                } => (*placement, *generation, None),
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
            if let Some(carried) = carried {
                self.ops.remove(&carried);
            }
            if let Some(entry) = self.replicas.get_mut(&replica) {
                entry.state = ReplicaState::Parked {
                    placement,
                    generation,
                    held_mib: held,
                };
            }
            // The book comes back the way the cache's `add` books it: the entry is
            // removed where it stands and pushed as the most recently used (R3.1).
            self.cache.entries.retain(|(kept, _)| *kept != replica);
            self.cache.entries.push((replica, held));
            effects.push(Effect::Log {
                line: format!(
                    "the swap of {model_name} failed before the wake: replica {replica:?} is parked again at {held} MiB"
                ),
            });
        }
    }
}
