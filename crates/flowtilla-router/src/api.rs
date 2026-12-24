//! The router's one public surface (closing task C1, `docs/plan.md` §6 C1,
//! §7.13): the only path another crate may take into the router.
//!
//! Everything else in this crate is an implementation detail: the modules
//! behind it are `pub(crate)` unless the `internals` cargo feature is on (a
//! feature for the router's OWN integration tests and nothing else - see
//! `lib.rs`). This module re-exports, it does not move: every item below
//! stands where it always stood, in the module that owns its rule, and is
//! named here so the server and the API layer can reach it without a path
//! into the internals.
//!
//! What the surface carries, and why each piece is here:
//!
//! - the actor's command surface ([`Router`], [`RouterHandle`], [`Hooks`],
//!   [`ReplicaBackend`], [`RegistryCtl`], [`ReplyWaiter`], [`RouterError`]):
//!   the handler side of the single-owner actor (`docs/design.md` §3.1-§3.2);
//! - the reply and view types ([`Reply`], [`ReserveAnswer`], [`Views`],
//!   [`Cards`], [`ModelStatus`], [`ModelValue`], [`RequestRecord`],
//!   [`RequestSummary`], [`SleepResult`], [`OpResult`], [`Outcome`], and the
//!   router's own `/metrics` figures [`TelemetryView`], [`ModelView`], [`LoadKind`],
//!   [`ReplicaView`], [`QueuedTurn`], [`SwapView`], [`SwapPhase`], [`SwapHalf`]) and the
//!   ids that name what they answer about ([`ModelId`], [`ReplicaId`],
//!   [`Generation`], [`TurnId`], [`Card`], [`PlacementId`]): what a command's
//!   answer and a read-only view are made of;
//! - the per-request records (lane F, TM8): [`RequestSummary`], the route's
//!   report of a finished request the router stores and never reads, and the
//!   pure functions that build and render it - [`summary_of`], [`row`],
//!   [`rows`], [`Times`], [`Figures`], [`HistoryRow`] and the [`REQUESTS_SHOWN`]
//!   bound - which the `/metrics?model=` page renders;
//! - the bounds the HTTP layer reads ([`RETRY_AFTER_S`], [`QUEUE_BEAT_S`],
//!   [`REGISTER_WAIT_S`], [`RAM_FLOOR_DEFAULT_MIB`]): the one source of every
//!   timeout value (`docs/plan.md` §7.5), of which the start-up 503's
//!   `Retry-After`, the queue keep-alive beat, the register wait and the RAM
//!   floor are the ones the server answers with;
//! - the start-up registry types the server drives ([`Await`],
//!   [`StartupView`], [`Checked`], [`Registry`], [`SlotEntry`]): rule 12c's
//!   register-after-listen, from the slot's entry to the answer a waiting
//!   request gets;
//! - [`Config`], the plain settings struct the rules read (R1.1, R3.1, R4.7),
//!   and [`Setup`], the builder that assembles a `Core` from outside instead
//!   of hand-built state values (closing task C1, item 2).

use std::collections::BTreeMap;
use std::sync::Arc;

use flowtilla_config::placements::GpuMode;
use flowtilla_engine::backend::LaunchSpec;
use flowtilla_hw::hardware::Hardware;

pub use crate::actor::{
    AccountingHook, Hooks, KillHook, PersistHook, RegistryCtl, ReplicaBackend, ReplyWaiter, Router, RouterError,
    RouterHandle,
};
pub use crate::bounds::PLACE_WAIT_DEFAULT;
/// The server's outer cap on a reset's route wait derives from this bound.
pub use crate::bounds::TOTALS_RESET_DEADLINE;
pub use crate::bounds::{QUEUE_BEAT_S, RAM_FLOOR_DEFAULT_MIB, REGISTER_WAIT_S, RETRY_AFTER_S};
pub use crate::core::state::Config;
pub use crate::core::types::{
    Card, Cards, Generation, LoadKind, ModelId, ModelStatus, ModelValue, ModelView, OpResult, Outcome, Place,
    PlaceView, PlacementId, QueuedTurn, RamNeeds, ReplicaId, ReplicaView, Reply, RequestRecord, ReserveAnswer,
    SleepResult, SwapHalf, SwapPhase, SwapView, TelemetryView, TurnId, Views, VramAnswer, VramStatus,
};
pub use crate::core::types::{LiveTurn, RateRing, TurnFigures, TurnStart};
pub use crate::ram_store::serialize_ledger;
pub use crate::records::{
    figures_of_done, figures_without_done, history_finish, prompt_tokens_seen, row, rows, summary_of, Figures,
    HistoryRow, RequestSummary, Times, REQUESTS_SHOWN,
};
pub use crate::registry::{Await, Checked, FailedModel, Registry, SlotEntry, SlotState, StartupStatus, StartupView};

/// Assemble a router's state from outside (closing task C1, item 2): the
/// builder the server's `TestServer` and its tests go through instead of
/// hand-built `core::state` values.
///
/// One `Setup` is one `Core` under one [`Config`]; the methods book models,
/// replicas and placements into it the way a finished load or a written
/// placement leaves them, and [`Setup::spawn`] hands the state to the actor
/// and answers with the [`RouterHandle`] every handler talks to. The ids are
/// the core's own never-reused counters (`docs/design.md` §3.2), drawn in the
/// order the state that stands for them was always drawn in.
pub struct Setup {
    core: crate::core::state::Core,
    /// The launch specs the start-up wiring built, keyed by `(model,
    /// placement)`: `None` is the model-wide spec ([`Setup::launch_spec`]),
    /// `Some` one placement's own ([`Setup::placement_launch_spec`], `PL1a`).
    /// [`crate::actor::handles::Router::spawn_inner`] hands the store to the
    /// actor, and [`crate::actor::core_task`] reads it per replica: the
    /// placement's spec first, then the model-wide one.
    launch_specs: BTreeMap<(ModelId, Option<PlacementId>), LaunchSpec>,
}

impl Setup {
    /// A router with nothing in it under `config` (the plain settings struct,
    /// re-exported here; R1.1, R3.1, R4.7).
    #[must_use]
    pub fn new(config: Config) -> Setup {
        Setup {
            core: crate::core::state::Core::new(config),
            launch_specs: BTreeMap::new(),
        }
    }

    /// A cold model on `card`: one replica, nothing measured (R4.5's
    /// estimate-only state), the placements as given (R1.7, S6) - the state a
    /// load starts from. Returns the model and its replica.
    pub fn model(&mut self, name: &str, card: u32, placements: Vec<PlacementId>) -> (ModelId, ReplicaId) {
        let model = self.core.next_model();
        let replica = self.core.next_replica();
        self.core.replicas.insert(
            replica,
            crate::core::state::Replica {
                model,
                state: crate::core::types::ReplicaState::Cold,
                ram_need: crate::core::types::Need::Unmeasured,
                size_bytes: None,
                cards: Some(std::collections::BTreeSet::from([card])),
            },
        );
        self.core.models.insert(
            model,
            crate::core::state::Model::new(name.to_string(), vec![replica], placements),
        );
        // A model booked at construction is a service the router was built
        // with, and the first of them is the front (`serve/router.py` 346 @
        // basalt 0db0a4faa: `_front = self.services[0] if self.services else
        // None`).
        if self.core.front.is_none() {
            self.core.front = Some(model);
        }
        (model, replica)
    }

    /// A model booked but NOT YET registered (rule 12c, `add_service`,
    /// `serve/router.py` 699-713 @ basalt 0db0a4faa): the same ids and the
    /// same replica and model values as [`Setup::model`], held in
    /// [`Core::staged`](crate::core::state::Core::staged) OUTSIDE the books -
    /// nothing in the core reads them, and the gate's `core.models` membership
    /// stays the Python's `services`, until the start-up slot is READY and
    /// `registry::on_registered` installs the entry and its replicas. Pair it
    /// with [`Setup::startup_for`], whose slots carry these ids, and with the
    /// backends map keyed by the returned `ReplicaId`.
    pub fn stage_model(&mut self, name: &str, card: u32, placements: Vec<PlacementId>) -> (ModelId, ReplicaId) {
        let model = self.core.next_model();
        let replica = self.core.next_replica();
        let staged_replica = crate::core::state::Replica {
            model,
            state: crate::core::types::ReplicaState::Cold,
            ram_need: crate::core::types::Need::Unmeasured,
            size_bytes: None,
            cards: Some(std::collections::BTreeSet::from([card])),
        };
        self.core.staged.insert(
            model,
            crate::core::state::Staged {
                entry: crate::core::state::Model::new(name.to_string(), vec![replica], placements),
                replicas: vec![(replica, staged_replica)],
            },
        );
        (model, replica)
    }

    /// A model whose one replica stands **resident** on `card` under a pid of
    /// its own, the state a finished load leaves behind (T13 step 9): the
    /// model joins the residents and becomes the current one, and the
    /// generation its engine must be started under comes back with the ids
    /// (`docs/design.md` §3.2: a session runs on the replica it was granted).
    pub fn resident(&mut self, name: &str, card: u32, pid: u32) -> (ModelId, ReplicaId, Generation) {
        let model = self.core.next_model();
        let generation = self.core.next_generation();
        let replica = self.resident_replica(model, card, generation, pid);
        self.book_resident(model, name, replica);
        // The first model booked at construction is the front
        // (`serve/router.py` 346 @ basalt 0db0a4faa).
        if self.core.front.is_none() {
            self.core.front = Some(model);
        }
        (model, replica, generation)
    }

    /// A **pool** of `count` resident replicas (P1): one per card
    /// 0..`count`, each under its own generation and a pid of its own
    /// (`pid_base + 0..count`); the model is a pool, joins the residents and
    /// becomes the current one. Returns the model and, per replica in card
    /// order, its id and the generation its engine must be started under.
    pub fn pool(&mut self, name: &str, count: usize, pid_base: u32) -> (ModelId, Vec<(ReplicaId, Generation)>) {
        let model = self.core.next_model();
        let mut replicas = Vec::new();
        let mut generations = Vec::new();
        for index in 0..count {
            let generation = self.core.next_generation();
            let replica = self.resident_replica(
                model,
                u32::try_from(index).unwrap_or_default(),
                generation,
                pid_base.saturating_add(u32::try_from(index).unwrap_or_default()),
            );
            replicas.push(replica);
            generations.push(generation);
        }
        let mut entry = crate::core::state::Model::new(name.to_string(), replicas.clone(), Vec::new());
        // P1: a model with more than one replica is a pool, and `pool::is_pool`
        // reads this flag - without it the session books are never consulted.
        entry.pool = true;
        self.core.models.insert(model, entry);
        self.core.residents.push(model);
        self.core.current = Some(model);
        // The first model booked at construction is the front
        // (`serve/router.py` 346 @ basalt 0db0a4faa).
        if self.core.front.is_none() {
            self.core.front = Some(model);
        }
        (model, replicas.into_iter().zip(generations).collect())
    }

    /// One written placement on `cards` in group `group` (R1.7, S6): `None`
    /// cards are unknown and so conflicting with everything, `gpu_mode` says
    /// how its cards work together (R5.4). Returns the placement's id.
    pub fn placement(&mut self, group: usize, cards: Cards, gpu_mode: Option<GpuMode>) -> PlacementId {
        let placement = self.core.next_placement();
        self.core
            .placements
            .insert(placement, crate::core::state::Placement { group, cards, gpu_mode });
        placement
    }

    /// The RAM `replica` measured on a previous start (R4.3's remembering,
    /// through the core's own door - what `ram::on_load_measured` does for a
    /// load that ended with its measurement).
    pub fn measured_need(&mut self, replica: ReplicaId, mib: u64) {
        crate::ram::on_load_measured(&mut self.core, replica, Some(mib));
    }

    /// The start-up read of `ram-needs.json` (rule R4.4; Python's
    /// `_read_ram_needs`, `serve/router.py:207-223` and `:342` @ basalt
    /// 0db0a4faa): the text the server read at start-up fills the ledger
    /// through the core's own door (`crate::ram::load_ledger`). A corrupt
    /// text - an empty one included, as the Python's `json.load` on an
    /// empty file raises - gives one warning line and leaves every model
    /// unmeasured; a missing file is the caller's to skip (the Python's
    /// `FileNotFoundError` branch says nothing). Must be called before
    /// [`Setup::spawn`]. Returns the `line` of every `Effect::Log { line }`
    /// among the effects (no other effect is expected; they are ignored).
    pub fn load_ledger(&mut self, path: &str, text: &str) -> Vec<String> {
        crate::ram::load_ledger(&mut self.core, path, text)
            .into_iter()
            .filter_map(|effect| {
                if let crate::core::types::Effect::Log { line } = effect {
                    Some(line)
                } else {
                    None
                }
            })
            .collect()
    }

    /// The start-up registry for the configured slots (rule 12c): one slot
    /// per entry, in the config's order, the slots' model ids reserved from
    /// the router's own counters. Hand it to [`Setup::spawn_with_registry`].
    pub fn startup(&mut self, entries: impl IntoIterator<Item = SlotEntry>) -> Registry {
        Registry::new(self.core.ids(), entries)
    }

    /// The start-up registry for the STAGED models (rule 12c): one slot per
    /// `(model, entry)`, in the given order, the slots carrying THOSE ids - no
    /// fresh reservation, which would book a second model per name. A `Join`
    /// for a staged model parks at its own slot, and the READY registration
    /// installs the staged entry under it (`registry::on_registered`); the
    /// Python joins the books only at `add_service`
    /// (`serve/router.py` 699-713 @ basalt 0db0a4faa). Hand it to
    /// [`Setup::spawn_with_registry`].
    pub fn startup_for(&mut self, entries: impl IntoIterator<Item = (ModelId, SlotEntry)>) -> Registry {
        Registry::with_ids(entries)
    }

    /// The full launch spec of `model`'s engine as the start-up wiring built
    /// it from the config (`LaunchSpec::from_model_spec`, task 12c's start-up
    /// wiring): the pack path, the engine words and the rest, which the actor
    /// cannot know from the core's books. The actor applies the replica's own
    /// cards where the stored spec names none (`PL1b`: a placement's spec
    /// carries the engine's cards alone, the replica's books carrying the
    /// encoder card folded in); without a stored spec the actor falls back to
    /// the name-only spec it builds today. Call before [`Setup::spawn`].
    ///
    /// This is the model-WIDE spec: a model whose placements each carry their
    /// own words gets one per placement through
    /// [`Setup::placement_launch_spec`] (`PL1a`), and the actor reads the
    /// placement's spec first where the replica stands on one.
    pub fn launch_spec(&mut self, model: ModelId, spec: LaunchSpec) {
        self.launch_specs.insert((model, None), spec);
    }

    /// The launch spec of ONE PLACEMENT of `model` (`PL1a`, R1.8): the words and
    /// the cards a launch on `placement` takes - the variant's engine words,
    /// gpu-mode, vision and the rest the start-up wiring built per variant
    /// (Python books one Service per placement, `serve/server.py` 765-776 @
    /// basalt 0db0a4faa; `PL1b` hands these over as it books them). The store
    /// keys by `(model, placement)`; [`crate::actor::core_task`] reads the
    /// placement's spec first for a replica that stands on `placement`, then
    /// the model-wide [`Setup::launch_spec`], then the name-only fallback.
    /// A split placement is one engine (the config's shape, `serve/config.py`
    /// 183-200 @ basalt 0db0a4faa), so one spec per placement is one spec per
    /// engine - never a pool's. Call before [`Setup::spawn`].
    pub fn placement_launch_spec(&mut self, model: ModelId, placement: PlacementId, spec: LaunchSpec) {
        self.launch_specs.insert((model, Some(placement)), spec);
    }

    /// The VRAM budget of `model` (docs/card-share-design.md): the most VRAM the model may hold on each of its cards, one figure for all or one per card.
    pub fn vram_budget(&mut self, model: ModelId, budget: flowtilla_config::sampling::VramBudget) {
        if let Some(staged) = self.core.staged.get_mut(&model) {
            staged.entry.vram_budget = Some(budget);
        } else if let Some(entry) = self.core.models.get_mut(&model) {
            entry.vram_budget = Some(budget);
        }
    }

    /// What `model` serves (P6.10 slice 2a). Call before [`Setup::spawn`].
    pub fn model_kind(&mut self, model: ModelId, kind: flowtilla_config::schema::ModelKind) {
        if let Some(staged) = self.core.staged.get_mut(&model) {
            staged.entry.kind = kind;
        } else if let Some(entry) = self.core.models.get_mut(&model) {
            entry.kind = kind;
        }
    }

    /// Keep `model` out of grow-evict (P6.7 extension, no Python counterpart):
    /// it never grows by evicting idle residents and is never evicted for
    /// another's grow. Call before [`Setup::spawn`].
    pub fn grow_evict_off(&mut self, model: ModelId) {
        if let Some(staged) = self.core.staged.get_mut(&model) {
            staged.entry.grow_evict = false;
        } else if let Some(entry) = self.core.models.get_mut(&model) {
            entry.grow_evict = false;
        }
    }

    /// Mark `model`'s engine as one that sizes its RAM to what is free (P6.13): its load is not refused
    /// for a measured need larger than what is available, only for RAM under the floor. Call before
    /// [`Setup::spawn`].
    pub fn sizes_ram_to_free(&mut self, model: ModelId) {
        if let Some(staged) = self.core.staged.get_mut(&model) {
            staged.entry.ram_sizing = crate::core::state::RamSizing::ToFree;
        } else if let Some(entry) = self.core.models.get_mut(&model) {
            entry.ram_sizing = crate::core::state::RamSizing::ToFree;
        }
    }

    /// The RAM needs ledger key's inputs for `model` (R4.4's `_pack_of`, P6.14): the pack's real path,
    /// its size in bytes (set on every replica of the model) and the engine's launch words. Without them
    /// a model is unkeyable: nothing is saved for it and no saved need refuses it. Call before [`Setup::spawn`].
    pub fn ram_key(&mut self, model: ModelId, pack: String, size_bytes: u64, flags: Vec<String>) {
        if let Some(staged) = self.core.staged.get_mut(&model) {
            staged.entry.pack = Some(pack);
            staged.entry.flags = Some(flags);
            for (_, replica) in &mut staged.replicas {
                replica.size_bytes = Some(size_bytes);
            }
        } else if let Some(entry) = self.core.models.get_mut(&model) {
            entry.pack = Some(pack);
            entry.flags = Some(flags);
            let replica_ids = entry.replicas.clone();
            for id in replica_ids {
                if let Some(replica) = self.core.replicas.get_mut(&id) {
                    replica.size_bytes = Some(size_bytes);
                }
            }
        }
    }

    /// What [`Setup::ram_key`] set for `model`: (pack, flags, each replica's size), or `None` when no
    /// pack is set. For the start-up wiring's tests.
    #[must_use]
    pub fn ram_key_of(&self, model: ModelId) -> Option<(String, Vec<String>, Vec<Option<u64>>)> {
        if let Some(staged) = self.core.staged.get(&model) {
            let pack = staged.entry.pack.clone()?;
            let flags = staged.entry.flags.clone()?;
            let sizes = staged.replicas.iter().map(|(_, replica)| replica.size_bytes).collect();
            return Some((pack, flags, sizes));
        }
        let entry = self.core.models.get(&model)?;
        let pack = entry.pack.clone()?;
        let flags = entry.flags.clone()?;
        let sizes = entry
            .replicas
            .iter()
            .map(|id| self.core.replicas.get(id).and_then(|replica| replica.size_bytes))
            .collect();
        Some((pack, flags, sizes))
    }

    /// The model's accounted requests so far (TM10b-2a): the `requests` its
    /// totals file restored (basalt @ 0db0a4faa serve/service.py 310-311), the
    /// seed of [`Model::requests_done`](crate::core::state::Model::requests_done),
    /// so the first history row after a restart is `r_{seed + 1:04}`. Call
    /// before [`Setup::spawn`]; a model never seeded starts at zero.
    ///
    /// A model still staged ([`Setup::stage_model`]) is seeded FIRST, on its
    /// [`Core::staged`](crate::core::state::Core::staged) entry:
    /// [`registry::on_registered`](crate::registry::on_registered) installs
    /// that entry into the books at READY, so the seed rides the registration
    /// instead of being dropped. A model the books already hold
    /// ([`Core::models`](crate::core::state::Core::models)) is seeded there.
    pub fn seed_requests(&mut self, model: ModelId, done: u64) {
        if let Some(staged) = self.core.staged.get_mut(&model) {
            staged.entry.requests_done = done;
        } else if let Some(entry) = self.core.models.get_mut(&model) {
            entry.requests_done = done;
        }
    }

    /// The cards the hardware sampler watches, over every engine of the state as
    /// built: [`crate::views::watched_union`], the one list the sampler narrows
    /// to. What the server hands `telemetry::TelemetryBoot::start` at start-up.
    ///
    /// Python: `Router.start_telemetry`'s
    /// `cards = list(dict.fromkeys(i for svc in self.engines for i in _watched_cards(svc)))`
    /// (`serve/router.py` 1382 @ basalt 0db0a4faa).
    #[must_use]
    pub fn watched_cards(&self) -> Vec<Card> {
        crate::views::watched_union(&self.core)
    }

    /// Start the actor (docs/plan.md §6, task 12a): the state as built, one
    /// engine per replica, the machine seam and the hooks. Must be called
    /// from inside a tokio runtime.
    #[must_use]
    pub fn spawn(
        self,
        backends: BTreeMap<ReplicaId, Arc<dyn ReplicaBackend>>,
        hardware: Option<Arc<dyn Hardware>>,
        hooks: Hooks,
    ) -> RouterHandle {
        Router::spawn_inner(self.core, None, self.launch_specs, backends, hardware, hooks)
    }

    /// [`Setup::spawn`] with the start-up registry (rule 12c, task 12c's
    /// wiring): the actor owns the registry like every other router state and
    /// gates a `Join` or `Load` naming a model that has not registered yet.
    #[must_use]
    pub fn spawn_with_registry(
        self,
        registry: Registry,
        backends: BTreeMap<ReplicaId, Arc<dyn ReplicaBackend>>,
        hardware: Option<Arc<dyn Hardware>>,
        hooks: Hooks,
    ) -> RouterHandle {
        Router::spawn_inner(self.core, Some(registry), self.launch_specs, backends, hardware, hooks)
    }

    /// One resident replica of `model` on `card`, under `generation` and a
    /// pid of its own: the state a finished load leaves behind (T13 step 9).
    fn resident_replica(&mut self, model: ModelId, card: u32, generation: Generation, pid: u32) -> ReplicaId {
        let replica = self.core.next_replica();
        self.core.replicas.insert(
            replica,
            crate::core::state::Replica {
                model,
                state: crate::core::types::ReplicaState::Resident {
                    placement: None,
                    generation,
                    pid: Some(pid),
                    draining: None,
                    drain_deadline: None,
                },
                ram_need: crate::core::types::Need::Unmeasured,
                size_bytes: None,
                cards: Some(std::collections::BTreeSet::from([card])),
            },
        );
        replica
    }

    /// Book a resident model: the books' entry over its one replica, then the
    /// residents list and the current model (T12: the loaded models, in load
    /// order, and the one whose turns run now).
    fn book_resident(&mut self, model: ModelId, name: &str, replica: ReplicaId) {
        self.core.models.insert(
            model,
            crate::core::state::Model::new(name.to_string(), vec![replica], Vec::new()),
        );
        self.core.residents.push(model);
        self.core.current = Some(model);
    }
}
