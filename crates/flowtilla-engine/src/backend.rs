//! The `Backend` trait: launching, health, readiness, load/unload, park/sleep and
//! the request/response types the router talks engines through (`docs/plan.md` §3).
//!
//! One `Backend` instance is one replica (`docs/design.md` §4.1): the router's
//! actor runs each effect against its replica's backend and reports the result
//! as an event; it never sees the engine's internals.
//!
//! Python: the `ProcessEngine` of `serve/engine/process.py` behind
//! `serve/service.py` — the only object-level view the router ever had of an
//! engine (`alive()`, `restart()`, `unload()`, `sleep()`, `wake()`, `discard()`,
//! `death_note()`, `held_mib()`).

use std::collections::BTreeMap;
use std::future::Future;
use std::time::Duration;

use flowtilla_config::profile::CardIndexSpace;
use flowtilla_config::schema::ModelSpec;

use crate::capabilities::Capabilities;
use crate::generate::{GenRequest, GenStream, Lease};
use crate::outcome::{EngineError, EngineResult};

/// One forwarded reply (P6.10 slice 2a, beyond parity): the child's status
/// and body, unchanged.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Forwarded {
    /// The child's HTTP status.
    pub status: u16,
    /// The child's `Content-Type` header, if it sent one.
    pub content_type: Option<String>,
    /// The child's body, as it sent it.
    pub body: Vec<u8>,
}

/// What a launch needs: which model, where its weights are, which cards and
/// the extra engine flags, plus the words a profile-driven launch fills its
/// `argv` and `env` templates with (`docs/design.md` §5.6 "What P0a must add
/// to `LaunchSpec`").
///
/// `#[non_exhaustive]` since the P0a freeze: every crate builds one with
/// [`LaunchSpec::new`] and the chained `with_*` setters, or with
/// [`LaunchSpec::from_model_spec`] for a model the config resolved, never with
/// a struct literal, so a field can be added without breaking them.
///
/// Python: the spawn config `ProcessEngine` is built with — the model path
/// (`engine.model_path` of `serve/tests/test_router.py`), the device choice of
/// the placement (`serve/router.py`) and `serve/engine/flags.py` values. The
/// profile fields have no Python counterpart as a group: `serve/` drives
/// Basalt alone and in code, so it reads no `"profiles"` section
/// (`docs/design.md` §5.6).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct LaunchSpec {
    /// The model this backend was configured to run (the `name` of the Python
    /// test engines). The identity [`ModelSpec::name`] carries: its `--alias`,
    /// else its model file's name, else `"basalt"` (`docs/design.md` §5.6),
    /// which is what `/v1/models` lists.
    pub model: String,
    /// The pack file to load (Python `engine.model_path`, e.g. `/packs/A.basalt`).
    /// The `{model_path}` placeholder of a profile's `argv` and `env`
    /// (`docs/design.md` §5.6).
    pub model_path: String,
    /// The cards to launch across, empty = let the engine choose one. The
    /// `{cards}` placeholder, numbered as [`LaunchSpec::card_index`] says.
    pub cards: Vec<u32>,
    /// The ROUTER's entry words (`spec.launch.flags`: `--alias`, `--gpu`,
    /// `--gpu-share`, `--max-running`, the sampling defaults). They never go on
    /// a child engine's command line: vLLM and llama-server exit on words they
    /// do not know (LB1 review, HIGH). The engine's own words are
    /// [`LaunchSpec::engine_words`].
    pub flags: Vec<String>,
    /// The model's own engine words (`spec.launch.engine_words`:
    /// `shared_words` then `own_words` — ctx-size, mmproj, ...), which a
    /// profile-driven launch appends to the child's argv.
    ///
    /// Python: the order is `serve/config.py`'s (`kept + entry.own_words`,
    /// `model_settings`): the kept shared engine words, then the entry's own.
    pub engine_words: Vec<String>,
    /// Which numbering [`LaunchSpec::cards`] uses, the profile's `"nvml"` or
    /// `"cuda"`; the adapter maps to CUDA order when it launches
    /// (`docs/design.md` §5.6). A model with no profile carries the default,
    /// which is what the router's hardware layer reports.
    ///
    /// Python: no counterpart — `serve/` knows one numbering, the NVML order
    /// its card readings come in (`serve/vram.py:76-87`, `free_mib`;
    /// `serve/handler.py:604`, `/v1/cards`). The profile's `"card_index"`
    /// defaults to `"nvml"` (`docs/design.md` §5.6).
    pub card_index: CardIndexSpace,
    /// The entry's `--gpu-mode`, `None` when it gave none or when its
    /// `placements` give the cards themselves; the `{cards}` expansion and the
    /// engine's own multi-card words both need it (`docs/design.md` §5.6).
    ///
    /// Python: `serve/config.py:25` (`MODEL_OPTIONS`: `gpu`, `gpu-mode`,
    /// `gpu-share`, `vision`), the word a placement carries
    /// (`docs/design-rules-cards-ram.md`: `"all"` needs `"gpu-mode": "split"`
    /// over 2+ cards).
    pub gpu_mode: Option<String>,
    /// The per-card shares of `--gpu-share`, one per card, empty when the
    /// entry gave none or when its `placements` give the cards themselves
    /// (`docs/design.md` §5.6).
    ///
    /// Python: `serve/config.py:771` (`--gpu-share 3,1`: relative card shares
    /// by mode), written as one comma-joined value the config splits.
    pub shares: Vec<f64>,
    /// The entry's `--vision`: a MODE, not a path (`docs/design.md` §5.6).
    ///
    /// Python: the entry key `vision` is a mode (`serve/config.py:27`,
    /// `serve/engine/vision.py:819`); the brief's mmproj path has no key in
    /// the Python — Basalt keeps the projector inside the pack as the
    /// `vision/mmproj` section (`serve/engine/modelfile.py:73-81`).
    pub vision: Option<String>,
    /// The port the engine listens on, `None` until the router assigns one:
    /// the router owns it (`docs/design.md` §5.6). The `{port}` placeholder of
    /// a profile's `argv` and `env`.
    ///
    /// Python: `serve/config.py:766` (`--port`, the TCP port, 8080 by
    /// default). The generic adapter's child port choice is P1's
    /// (`docs/plan.md` §6 P1: "child port choice (never 8000/8013, retry on
    /// EADDRINUSE)").
    pub port: Option<u16>,
    /// The name the API reports this model under, `None` until the router
    /// assigns one: the router owns it (`docs/design.md` §5.6). The
    /// `{alias}` placeholder of a profile's `argv` and `env`.
    ///
    /// Python: `serve/config.py:730` (`--alias NAME`: the model name the API
    /// reports, the name in the file).
    pub alias: Option<String>,
    /// The replica's save folder (P6.11), what `{save_dir}` renders; the adapter fills it at launch, `None` before.
    pub save_dir: Option<String>,
    /// The free VRAM per card in MiB, one entry per card in
    /// [`LaunchSpec::cards`] in the same order, handed in by the router since
    /// the engine crate may not read the hardware (`docs/design.md` §5.6,
    /// `docs/plan.md` §3). The `{free_vram_mib}` placeholder.
    ///
    /// Python: the router's own card readings — `serve/vram.py:76-87`
    /// (`free_mib`, an unreadable card ranking as the most free) and
    /// `GET /v1/cards` (`serve/handler.py:604`, per-card `free_mib`).
    pub free_vram_mib: Vec<u64>,
}

impl LaunchSpec {
    /// The spec every launch starts from: the model and where its weights are,
    /// no cards and no words yet. Build the rest with the `with_*` setters, or
    /// take [`LaunchSpec::from_model_spec`] for a model the config resolved.
    ///
    /// Python: the spawn config `ProcessEngine` is built with
    /// (`engine.model_path` of `serve/tests/test_router.py`).
    #[must_use]
    pub fn new(model: impl Into<String>, model_path: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            model_path: model_path.into(),
            cards: Vec::new(),
            flags: Vec::new(),
            engine_words: Vec::new(),
            card_index: CardIndexSpace::default(),
            gpu_mode: None,
            shares: Vec::new(),
            vision: None,
            port: None,
            alias: None,
            save_dir: None,
            free_vram_mib: Vec::new(),
        }
    }

    /// [`LaunchSpec::cards`].
    #[must_use]
    pub fn with_cards(mut self, cards: Vec<u32>) -> Self {
        self.cards = cards;
        self
    }

    /// [`LaunchSpec::flags`].
    #[must_use]
    pub fn with_flags(mut self, flags: Vec<String>) -> Self {
        self.flags = flags;
        self
    }

    /// [`LaunchSpec::engine_words`].
    #[must_use]
    pub fn with_engine_words(mut self, engine_words: Vec<String>) -> Self {
        self.engine_words = engine_words;
        self
    }

    /// [`LaunchSpec::card_index`].
    #[must_use]
    pub fn with_card_index(mut self, card_index: CardIndexSpace) -> Self {
        self.card_index = card_index;
        self
    }

    /// [`LaunchSpec::gpu_mode`].
    #[must_use]
    pub fn with_gpu_mode(mut self, gpu_mode: Option<String>) -> Self {
        self.gpu_mode = gpu_mode;
        self
    }

    /// [`LaunchSpec::shares`].
    #[must_use]
    pub fn with_shares(mut self, shares: Vec<f64>) -> Self {
        self.shares = shares;
        self
    }

    /// [`LaunchSpec::vision`].
    #[must_use]
    pub fn with_vision(mut self, vision: Option<String>) -> Self {
        self.vision = vision;
        self
    }

    /// [`LaunchSpec::port`].
    #[must_use]
    pub fn with_port(mut self, port: Option<u16>) -> Self {
        self.port = port;
        self
    }

    /// [`LaunchSpec::alias`].
    #[must_use]
    pub fn with_alias(mut self, alias: Option<String>) -> Self {
        self.alias = alias;
        self
    }

    /// [`LaunchSpec::save_dir`].
    #[must_use]
    pub fn with_save_dir(mut self, save_dir: Option<String>) -> Self {
        self.save_dir = save_dir;
        self
    }

    /// [`LaunchSpec::free_vram_mib`].
    #[must_use]
    pub fn with_free_vram_mib(mut self, free_vram_mib: Vec<u64>) -> Self {
        self.free_vram_mib = free_vram_mib;
        self
    }

    /// The spec a config-resolved model launches with: its name, its pack, its
    /// engine words and the card settings its entry gave, and the numbering its
    /// profile chose (`docs/design.md` §5.6).
    ///
    /// [`LaunchSpec::cards`] and [`LaunchSpec::free_vram_mib`] stay empty: the
    /// router owns them — the placement picks the cards, and the free MiB per
    /// card comes from its hardware snapshot (`docs/design.md` §5.6,
    /// `docs/plan.md` §3). [`LaunchSpec::port`] and [`LaunchSpec::alias`] stay
    /// `None` here too, but they are the BACKEND's and not the router's: the
    /// `openai_child` adapter fills both at launch (`plan_launch` picks the
    /// port and renders `{port}` from it, and `{alias}` from the spec's own
    /// alias, else the model's name), which is why a profile may write either
    /// word.
    ///
    /// Python: no counterpart — `serve/` drives Basalt alone and in code, so a
    /// model is just its entry and the words are built at the call
    /// (`docs/design.md` §5.6).
    #[must_use]
    pub fn from_model_spec(spec: &ModelSpec) -> Self {
        Self {
            model: spec.name.clone(),
            model_path: spec.entry.path.clone(),
            cards: Vec::new(),
            flags: spec.launch.flags.clone(),
            engine_words: spec.launch.engine_words.clone(),
            card_index: spec.card_index,
            gpu_mode: spec.launch.gpu_mode.clone(),
            shares: spec.launch.shares.clone(),
            vision: spec.launch.vision.clone(),
            port: None,
            alias: None,
            save_dir: None,
            free_vram_mib: Vec::new(),
        }
    }
}

/// The router's never-reused launch counter for one replica: the core owns it
/// and hands it to [`Backend::start`]; the backend only echoes it in
/// [`Spawned`] and [`Exit`], so a report of a replaced process is recognised
/// as stale (`docs/design.md` §4.1: ops carry never-reused ids).
///
/// Python: Rust-only; the Python worker compares engine objects.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Generation(pub u64);

/// What exists as soon as the engine process exists, before it says READY.
///
/// Python: `ProcessEngine.restart` reporting the child pid right after spawn,
/// and `Router._own_pids` (`serve/router.py` L277-287): the vision sidecar's
/// pid belongs to the router's engine tree too.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Spawned {
    /// The process tree: the engine's own pid first, then its sidecars (the
    /// vision encoder), as `Router._own_pids` collects them.
    pub pids: Vec<u32>,
    /// The launch generation the router gave to this start, echoed back.
    pub generation: Generation,
}

/// The callback a backend calls as soon as the process exists, before
/// readiness; the actor turns its argument into the spawned event.
///
/// May be called again for the SAME generation when a backend relaunches its
/// child within one start (BP2: the `openai_child` EADDRINUSE retry); the LAST
/// call wins: the router's registry replaces a same-generation tree
/// (`flowtilla-router` registry `on_spawned`).
///
/// Python: the pid reporting inside `ProcessEngine.restart` before the READY
/// read (`serve/engine/process.py`).
pub type SpawnReport = Box<dyn FnMut(Spawned) + Send>;

/// The engine is up: READY answered and the engine can take requests.
///
/// Python: what `ProcessEngine.restart` returns to by having read READY — the
/// context size (`READY <ctx>`, `docs/design.md` §"engine protocol") and the
/// `INFO` map (`engine.info`, `serve/tests/test_router.py::SwapEngine`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ready {
    /// The slots the engine opened (rows of `serve/engine/slots.py`, `/slots`).
    pub slots: u32,
    /// The context size the engine reported (Python `engine.max_context`).
    pub max_context: u32,
    /// The engine's `INFO` key/values (Python `engine.info`, e.g. `eos_ids`).
    pub info: BTreeMap<String, String>,
    /// What the engine learned of its own capabilities at start, when it
    /// reports them there: Basalt's `--list-flags` and `INFO` keys
    /// (`docs/design.md` §5.1, §5.2). `None` leaves the static
    /// [`Capabilities`](crate::capabilities::Capabilities) standing.
    pub capabilities: Option<Capabilities>,
}

/// The engine's running health.
///
/// Python: no one class: `ProcessEngine.alive` and the `READY` read of
/// `restart` (`serve/engine/process.py`) are the Basalt half, and the generic
/// adapter's health URL is the engine's own (`docs/plan.md` §4: "spawn on
/// given cards, wait for a health endpoint"; the engine profile's readiness,
/// LB1/LB2). `Failed`'s text is the engine's own: the death note of an engine
/// that asks to be ended (a Basalt `FATAL_PREFIXES` line,
/// `serve/engine/process.py` L196, L545-553, becomes the `silent_note` the
/// `death_note()` answers).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Health {
    /// Starting or not answering yet.
    Loading,
    /// Up and taking requests.
    Ready,
    /// Ended and asking to be ended: the text says why.
    Failed(String),
}

/// One row of an engine's slot table.
///
/// Python: no Basalt row: the `/slots` view of `serve/handler.py` (SL 876-930)
/// counts the engine's batch state, and the engine's own slot state is the
/// generic adapter's slots URL (`docs/plan.md` §4: "the slots and metrics URLs
/// and their formats"); `n_past` is the slot's context already read (the
/// conversation-cache resume of `docs/design.md` §5.3's `RESUME`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotRow {
    /// The engine's owner tag of the request in this slot (`GenRequest::tag`),
    /// `None` when the slot is idle or its owner is unknown (TG1b-2; Python's
    /// `owners`, basalt @ 0db0a4faa `serve/service.py` 1104).
    pub owner: Option<u64>,
    /// What the engine knows live of the slot's request (TG1b-2).
    pub live: SlotLive,
    /// The slot's number.
    pub id: u32,
    /// Whether a request runs in it.
    pub busy: bool,
    /// The slot's context size.
    pub n_ctx: u32,
    /// The tokens of its context already read.
    pub n_past: u32,
}

/// What an engine knows live of a busy slot's request (TG1b-2): only what
/// Python takes from the engine's own view - the prompt read so far while the
/// request reads (`progress`, basalt @ 0db0a4faa `serve/service.py` 1162-1163)
/// and the draft windows (`window_stats`, 1164-1167). The request's own figures
/// are the route's. All `None`/0 for an idle slot and for an engine that keeps
/// none.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SlotLive {
    /// Prompt tokens read so far, while the request still reads its prompt.
    pub prefill_done: Option<u32>,
    /// Draft windows run for the request so far (finished passes plus the run
    /// in progress).
    pub windows: u32,
    /// The tokens those windows delivered.
    pub window_tokens: u32,
}

/// The engine's slot table and its queue depth, read together (TG1b-1): one
/// snapshot, so the rows and the depth cannot disagree.
///
/// Python: `slot_stats` reads the engine's `queue_depth()` beside its slot
/// view (basalt @ 0db0a4faa `serve/service.py` 1078-1087). `queue_depth` is
/// `None` for an engine that reports none.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SlotTable {
    /// One row per slot the engine opened.
    pub rows: Vec<SlotRow>,
    /// The requests waiting in the engine for a slot, when it reports them.
    pub queue_depth: Option<u32>,
}

/// One engine's live facts (ENGINE-FACTS): the figures Python reads off the
/// engine object at READY and resets at a (re)start (basalt @ 0db0a4faa
/// serve/engine/process.py 317, 351, 399, 436, 447), published by the adapter on
/// a watch so a reader borrows the latest set without a message or a lock.
/// Only READY-time engine attributes live here: an INFO word Python reads live
/// on every call (such as `elastic_kv_ceiling`, serve/service.py 1324) is read
/// from [`EngineView::info`], the one source of the INFO words.
/// Frozen-interface change approved by the integrator (ENGINE-FACTS H1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LiveFacts {
    /// The engine's context (`engine.max_context`): the `--max-context` flag
    /// before any start (P317), 0 from each (re)start until READY (P351), READY's
    /// own figure after it (P399).
    pub max_context: u64,
    /// The last READY's context (`engine.known_ctx`, P436), kept across a
    /// failed restart; 0 before the first READY.
    pub known_ctx: u64,
    /// The engine's batch (`engine.batch`, P447): READY's `INFO batch_slots`,
    /// taken once per READY from the same INFO words [`EngineView::info`] shows;
    /// 0 before the first READY and for a solo engine. Readers use `max(1, batch)`.
    pub batch: u32,
}

/// The engine-reply figures one backend counts (EU2 step B): a reply the wire
/// reader recognised by its word but could not read (`malformed`), and a line
/// whose first word looks like a protocol word the router does not know
/// (`unknown_word`).  Flowtilla's own - Python's engine block has no such key -
/// and alive across the engine's restarts: a promoted engine that keeps failing
/// shows a rising number.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NotUnderstood {
    /// Replies the reader recognised but could not read, one per failed request.
    pub malformed: u64,
    /// Unparsed lines whose first word looks like a protocol word, one per line.
    pub unknown_word: u64,
}

/// What the router saved through an engine's own API before ending it (P6.11),
/// summed since the backend was built and alive across restarts.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SaveTotals {
    pub saved: u64,
    pub failed: u64,
    pub tokens: u64,
    pub seconds: f64,
}

pub(crate) struct SaveOutcome {
    pub(crate) saved: Vec<(u32, u64)>,
    pub(crate) failed: Vec<(u32, String)>,
    pub(crate) small: u32,
    pub(crate) elapsed: std::time::Duration,
    pub(crate) unread: Option<String>,
}

/// What an engine shows of itself beyond its counters: the figures Python's
/// `/metrics` engine and live blocks and `prom_snapshot` read off the engine
/// object (basalt @ 0db0a4faa serve/service.py 1222-1235, 1240, 1257-1262).
/// Frozen-interface change approved by the integrator (TM10b-1, G1 + G8).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EngineView {
    /// The last `INFO` words, verbatim: [`Backend::engine_info`] (TM9).
    pub info: serde_json::Map<String, serde_json::Value>,
    /// The conversation-cache figures (Python's `engine.conversation`), in the
    /// order the keys first appeared; empty where the engine reports none.
    pub conversation: serde_json::Map<String, serde_json::Value>,
    /// The restore totals (Python's `engine.conversation_totals`, read by
    /// `prom_snapshot`); `None` until the engine reports them.
    pub conversation_totals: Option<serde_json::Map<String, serde_json::Value>>,
    /// The console's Prometheus totals (Python's `console.prom_totals()`);
    /// `None` for an engine with no console port (a plan non-goal family).
    pub console_prom_totals: Option<serde_json::Map<String, serde_json::Value>>,
    /// The last prompt-read rate the engine reported (Python's
    /// `engine.prefill_tok_s_mean`, the read line's fifth field); `None` until
    /// one came, and again at every spawn.
    pub prefill_tok_s_mean: Option<f64>,
    /// EU2 step B: the engine-reply figures this backend counted.  Every backend
    /// but Basalt reports [`NotUnderstood::default`] (zeros).
    pub not_understood: NotUnderstood,
    /// EU2 PR2: the wire profile of the live Basalt engine, picked at READY;
    /// `None` for every other backend and before the first READY.
    pub wire_profile: Option<crate::basalt::wire_profile::WireProfile>,
    /// EU2 PR2: the model's `allow-unverified-engine` switch; `false` unless
    /// the model set it.
    pub allow_unverified_engine: bool,
}

/// What one engine's counters say.
///
/// Python: no engine endpoint: the server's `/metrics` aggregates the per-`DONE`
/// figures (`serve/handler.py` L514, `serve/totals.py`), and the generic
/// adapter's metrics URL is the engine's own (`docs/plan.md` §4: "expose slots
/// and metrics"; JSON `/metrics` and `?model=`, plan §6 phase 2). Zeros and
/// `None` where the engine reports none.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Metrics {
    /// The prompt tokens READ since the engine came up, cache hits excluded: each
    /// request's ending adds `prompt_tokens_seen(len(ids), last) - last.reused`, the
    /// server's own `read = prompt - reused` quantity (`basalt @ 0db0a4faa
    /// serve/service.py` 1280 - the prefill-rate record's figure, not the exposed
    /// total). Python's exposed `basalt_prompt_tokens_total` includes the cache hits: it
    /// is this plus [`Self::prefix_cache_hit_tokens_total`].
    pub prompt_tokens_total: u64,
    /// The prompt tokens served from the engine's prefix cache since it came up, when
    /// the engine reports them. Python's `basalt_prompt_tokens_total` =
    /// `prompt_tokens_total` + this (`basalt @ 0db0a4faa serve/service.py` 2304-2305,
    /// 2650-2655; `serve/prometheus.py` 189-195 exports this as
    /// `basalt_prefix_cache_hit_tokens_total`). `None` for an engine that reports no
    /// cache hits.
    pub prefix_cache_hit_tokens_total: Option<u64>,
    /// The reply tokens generated since the engine came up.
    pub generated_tokens_total: u64,
    /// The requests running inside it.
    pub requests_processing: u32,
    /// The share of the KV cache in use, when the engine reports one.
    pub kv_used_frac: Option<f32>,
}

/// What parking measured: the RAM the now-asleep process holds and the VRAM
/// per card it gave back.
///
/// Python: `ProcessEngine.parked` (`vram.process_by_gpu`, per-card MiB) and
/// `Service.held_mib`/`park_need_mib` (`serve/service.py`). `ram_mib` is
/// `None` for an engine whose held RAM is unreadable — the unmeasured engine
/// of `serve/tests/test_parking.py` (a park of it keeps no RAM number, so no
/// RAM-room figure is guessed for it).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Parked {
    /// The RAM the sleeping process holds, MiB; `None` when unmeasurable
    /// (Python `held_mib()` answering `None`).
    pub ram_mib: Option<u64>,
    /// The VRAM each card gave back, `(card, mib)` — the state a wake needs
    /// returned (Python `engine.parked`, `vram.process_by_gpu`).
    pub footprint_mib: Vec<(u32, u64)>,
}

/// Why the process that backed a replica ended.
///
/// Python: what the worker learns from `proc.poll()` and
/// `ProcessEngine.death_note()`: the pid is gone and the note says why
/// (`serve/engine/process.py`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Exit {
    /// The pid of the process that ended.
    pub pid: u32,
    /// The generation that process was started under (echoed from the start).
    pub generation: Generation,
    /// The death note: the exit status and the error lines of its log
    /// (Python `death_note`).
    pub note: String,
}

/// What a park may answer.
///
/// Python: `ProcessEngine.sleep` (`serve/engine/process.py` L786-803): it
/// measures the state, asks the RAM check, and on refusal sends WAKE and
/// leaves the engine as it was; the router retries a busy park for
/// [`bounds::PARK_BUSY_WAIT_S`](crate::bounds::PARK_BUSY_WAIT_S)
/// (`serve/router.py`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParkOutcome {
    /// Parked: the state is in RAM; these are its measurements.
    Parked(Parked),
    /// Slept (idle or external sleep, no cache measurement taken).
    Slept,
    /// The RAM check refused after the cache was down: the VRAM went back and
    /// nothing changed.
    Refused,
    /// The engine is busy with something that must finish first.
    Busy,
}

/// The RAM room answer the pure core gives the backend mid-park: asked with
/// what the park measured, says whether the state may be held.
///
/// Python: the `ram_check()`/`fits` closure handed to `ProcessEngine.sleep`
/// and `Service.park` (`serve/engine/process.py`, `serve/service.py`): it is
/// consulted after the cache is down, and refusal sends the engine WAKE
/// again. The reason a refusal has lives in the core's own RAM books.
pub type ParkCheck = Box<dyn FnOnce(Parked) -> bool + Send>;

use crate::basalt::wire::CacheValue;

/// The flight-recorder dump of one engine: where the engine wrote it.
///
/// Python: the `{"path": <file>}` `ProcessEngine.trace` returns for a
/// `TRACE path=<file>` line (`serve/engine/process_control.py`), surfaced by
/// `Service.trace` / `Router.trace` and answered by `POST /v1/trace`
/// (`serve/handler.py`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceDump {
    /// The file the dump was written to.
    pub path: String,
}

/// The conversation-cache figures returned by one engine.
///
/// Python: `serve/service_load.py::ServiceLoad.clear_cache` raises
/// `ValueError("this engine has no conversation cache")` when the engine has no
/// such method. `serve/engine/process_control.py::ProcessEngine.clear_cache`
/// returns the dictionary sent by `CACHE CLEAR`; its engine keys are
/// `conversations`, `ram_mib`, `disk_conversations`, and `disk_mib`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheFigures {
    /// The engine's keys and values, in the order sent.
    pub fields: Vec<(String, CacheValue)>,
}

/// One replica's engine: the only surface the router's actor sees of it
/// (`docs/design.md` §4.1). Every method maps one Python `ProcessEngine`
/// operation; each future must be `Send` (the actor runs them on workers).
///
/// Dispatch: methods return `impl Future` (no async-trait), so the trait is
/// not object-safe. The server holds its backends as an enum over the
/// concrete backends (the Basalt process engine, the generic OpenAI-HTTP
/// child of plan §"engine profiles", and `FakeBackend`) implementing
/// `Backend` by matching on the variant; the enum itself lands with the
/// real backends, not before.
pub trait Backend: Send + Sync + 'static {
    /// Start the engine: spawn it, report the pid tree through `on_spawn` as
    /// soon as it exists (echoing `generation`), then wait for readiness up
    /// to [`bounds::ENGINE_READY_S`](crate::bounds::ENGINE_READY_S). A backend
    /// that relaunches its child within one start calls `on_spawn` again for
    /// the same generation; the LAST call wins (see [`SpawnReport`]).
    ///
    /// Python: `ProcessEngine.restart` (`serve/engine/process.py`); a start
    /// that fails after the spawn is `UpThenFail`/`StuckEngine` of
    /// `serve/tests/test_router.py`.
    fn start(
        &self,
        spec: &LaunchSpec,
        generation: Generation,
        on_spawn: SpawnReport,
    ) -> impl Future<Output = EngineResult<Ready>> + Send;

    /// End the engine and release its GPU/RAM, keeping the launch config.
    /// Only when [`Capabilities::can_unload`]; an engine without it makes a
    /// hold over it fail "stuck" (Python `NoUnload`,
    /// `serve/tests/test_router.py`).
    ///
    /// Python: `ProcessEngine.unload` -> `close`: QUIT, TERM, KILL
    /// ([`bounds::QUIT_S`]/[`bounds::TERM_S`]/[`bounds::KILL_S`]),
    /// `EngineStuck` when it still runs.
    fn unload(&self) -> impl Future<Output = EngineResult<()>> + Send;

    /// Park: give the VRAM back with the engine's state kept in RAM, asking
    /// `fits` with the measurement before the state is held; a refusal
    /// restores the VRAM and changes nothing. Only when
    /// [`Capabilities::can_park`].
    ///
    /// Python: `Service.park` -> `ProcessEngine.sleep` and its `ram_check`
    /// (`serve/engine/process.py` L786-803, `serve/service.py`); the parkable
    /// engines are `ParkEngine`/`ParkedEngine` of the Python tests.
    fn park(&self, fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send;

    /// Wake a parked engine, given the free MiB per card the wake may use.
    /// `free_mib` entries are `(card, mib)`.
    /// [`EngineError::WakeBlocked`](crate::outcome::EngineError::WakeBlocked)
    /// means nothing changed and the replica stays parked.
    ///
    /// Python: `ProcessEngine.wake` (`vram_check` first, `WakeBlocked` then
    /// the engine untouched).
    fn wake(&self, free_mib: &[(u32, u64)]) -> impl Future<Output = EngineResult<()>> + Send;

    /// End a parked or asleep process without giving its GPU state back: the
    /// VRAM it left is in use by another model.
    ///
    /// Python: `ProcessEngine.discard` (`serve/engine/process.py`), the
    /// `("evict", name)` event of `ParkEngine.discard` in the tests.
    fn evict(&self) -> impl Future<Output = EngineResult<()>> + Send;

    /// Sleep: idle or external sleep, same mechanism as [`Backend::park`]
    /// including the RAM check (which can answer no room: `Refused`), but
    /// without the cache measurement. Only when [`Capabilities::can_sleep`].
    ///
    /// Python: `Service.sleep` -> `ProcessEngine.sleep` with its `fits`;
    /// "unsupported" when `engine.can_sleep()` is false (`SwapEngine.can_sleep`
    /// in `serve/tests/test_router.py`).
    fn sleep(&self, fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send;

    /// Wake an engine that was put to sleep by [`Backend::sleep`].
    ///
    /// Python: `Service.wake` -> `ProcessEngine.wake`.
    fn wake_from_sleep(&self) -> impl Future<Output = EngineResult<()>> + Send;

    /// Apply the machine's VRAM reserve: the engine keeps `reserve_mib` of
    /// VRAM free (its expert cache resizes to it). Only when
    /// [`Capabilities::can_vram`]; a backend without the capability answers
    /// [`EngineError::Unsupported`] (the default below), which the actor logs
    /// and goes over.
    ///
    /// Python: `ProcessEngine.vram` (`serve/engine/process.py` L778-781: the
    /// `VRAM [mib]` command, `timeout = 120.0`), called by `Service.vram` /
    /// `Service._apply_vram` (`serve/service.py` L529-615: applied at once
    /// when the engine is loaded, L587-594; kept when it is not loaded or
    /// asleep, L581-586 - "applied when the model loads/wakes"), reached from
    /// `Router.vram` (`serve/router.py` L916-927: `active.vram(reserve_mib)`
    /// for the shown model's engine, the figure kept for every other service)
    /// and re-applied after a restart (`serve/service.py` L523-527) and after
    /// a wake (L806-810), both logging a failure and going on.
    fn vram(&self, reserve_mib: Option<u64>) -> impl Future<Output = EngineResult<()>> + Send {
        let _ = reserve_mib;
        std::future::ready(Err(EngineError::Unsupported("vram")))
    }

    /// The engine's running health, asked while it runs: loading, ready, or
    /// ended and asking to be ended ([`Health::Failed`]'s text is the death
    /// note).
    ///
    /// Python: `ProcessEngine.alive` and the `READY` read (`serve/engine/process.py`);
    /// the generic adapter's health URL (`docs/plan.md` §4). The default
    /// answers [`EngineError::Unsupported`]: a backend that has no health to
    /// report keeps it, as the Python's engines without the question are
    /// skipped.
    fn health(&self) -> impl Future<Output = EngineResult<Health>> + Send {
        std::future::ready(Err(EngineError::Unsupported("health")))
    }

    /// The engine's slot table: one row per slot it opened.
    ///
    /// Python: the engine's batch state behind the `/slots` view
    /// (`serve/handler.py` SL 876-930); the generic adapter's slots URL
    /// (`docs/plan.md` §4). The default answers [`EngineError::Unsupported`].
    fn slots(&self) -> impl Future<Output = EngineResult<Vec<SlotRow>>> + Send {
        std::future::ready(Err(EngineError::Unsupported("slots")))
    }

    /// The engine's slot table with its queue depth, from one read (TG1b-1).
    ///
    /// The default is [`Backend::slots`] with no queue depth, so a backend
    /// that does not override it answers exactly as before.
    fn slot_table(&self) -> impl Future<Output = EngineResult<SlotTable>> + Send {
        let rows = self.slots();
        async move {
            rows.await.map(|rows| SlotTable {
                rows,
                queue_depth: None,
            })
        }
    }

    /// The engine's counters: what it has served and what runs in it.
    ///
    /// Python: the figures the server's `/metrics` aggregates from the
    /// `DONE` lines (`serve/handler.py` L514, `serve/totals.py`); the generic
    /// adapter's metrics URL (`docs/plan.md` §4). The default answers
    /// [`EngineError::Unsupported`].
    fn metrics(&self) -> impl Future<Output = EngineResult<Metrics>> + Send {
        std::future::ready(Err(EngineError::Unsupported("metrics")))
    }

    /// The engine's last `INFO` words as Python's `ProcessEngine.info` dict
    /// (basalt @ 0db0a4faa serve/engine/process.py 110-121, 381, 523-526): keys in
    /// arrival order, integers as integers, everything else as the engine sent it.
    /// Frozen-interface change approved by the integrator (lane F, TM9). The generic
    /// adapter keeps this default.
    fn engine_info(&self) -> impl Future<Output = EngineResult<serde_json::Map<String, serde_json::Value>>> + Send {
        std::future::ready(Err(EngineError::Unsupported("engine_info")))
    }

    /// The engine's [`EngineView`]. The default is [`Self::engine_info`] with
    /// every other figure empty, and an `Unsupported` INFO read answers
    /// `Unsupported`; an adapter that keeps more figures overrides it, and an
    /// adapter that wraps another forwards it.
    fn engine_view(&self) -> impl Future<Output = EngineResult<EngineView>> + Send {
        let info = self.engine_info();
        async move {
            Ok(EngineView {
                info: info.await?,
                ..EngineView::default()
            })
        }
    }

    /// The engine's [`LiveFacts`] as a watch the adapter publishes on: `None`
    /// for an adapter that keeps none (the default; the generic adapter keeps
    /// it). Taken once, from the same backend the router holds for the replica
    /// (where the server builds it), so a respawned engine publishes on the
    /// watch the server reads.
    /// Frozen-interface change approved by the integrator (ENGINE-FACTS H1).
    fn live_facts(&self) -> Option<tokio::sync::watch::Receiver<LiveFacts>> {
        None
    }

    /// The text as token ids, for an engine that tokenizes on its own.
    ///
    /// Python: the server-side tokenizer answers `/tokenize` today
    /// (`serve/handler.py` L837-838, L1500); the engine-side home is the
    /// generic adapter's tokenizer endpoint (`docs/plan.md` §4, the profile's
    /// "tokenizer"). The default answers [`EngineError::Unsupported`].
    fn tokenize(&self, text: &str) -> impl Future<Output = EngineResult<Vec<u32>>> + Send {
        let _ = text;
        std::future::ready(Err(EngineError::Unsupported("tokenize")))
    }

    /// The token ids as text, for an engine that detokenizes on its own.
    ///
    /// Python: the server-side tokenizer answers `/detokenize` today
    /// (`serve/handler.py` L839-840); the engine-side home is the generic
    /// adapter's (`docs/plan.md` §4). The default answers
    /// [`EngineError::Unsupported`].
    fn detokenize(&self, tokens: &[u32]) -> impl Future<Output = EngineResult<String>> + Send {
        let _ = tokens;
        std::future::ready(Err(EngineError::Unsupported("detokenize")))
    }

    /// Soft stop of one request: end the thinking, answer now.
    ///
    /// Python: `/v1/answer_now` (`serve/handler.py` L745-750,
    /// `serve/live.py` L83-96) and the `stop_soon` the engine's `generate`
    /// takes (`serve/service.py` L1897-1909 at 0db0a4faa: the engine stops at its own pace
    /// and keeps the tokens it still writes; `docs/design.md` §5.4's
    /// `SoftStop`). The default answers [`EngineError::Unsupported`].
    fn answer_now(&self, lease: Lease) -> impl Future<Output = EngineResult<()>> + Send {
        let _ = lease;
        std::future::ready(Err(EngineError::Unsupported("answer_now")))
    }

    /// The thinking-budget wrap-up of one request: the budget is reached, the
    /// engine closes the thinking and writes the wrap-up it owes.
    ///
    /// Python: the budget wrap (`serve/service.py` L390-423 at 0db0a4faa,
    /// `wrap_up_cost`/`wrap_up_fits`/`answer_budget` and the wrap in the run
    /// loop, the budget check L2057-2078; `docs/design.md` §5.4's `SoftStop` "the
    /// reasoning-budget wrap"). The default answers
    /// [`EngineError::Unsupported`].
    fn wrap_up(&self, lease: Lease) -> impl Future<Output = EngineResult<()>> + Send {
        let _ = lease;
        std::future::ready(Err(EngineError::Unsupported("wrap_up")))
    }

    /// POST `body` (of `content_type`) to the engine's own `path` and hand
    /// back its reply unchanged: the router-started services' routes (P6.10
    /// slice 2a, beyond parity). The default answers [`EngineError::Unsupported`].
    fn forward(
        &self,
        lease: Lease,
        path: &str,
        content_type: &str,
        body: Vec<u8>,
    ) -> impl Future<Output = EngineResult<Forwarded>> + Send {
        let _ = (lease, path, content_type, body);
        std::future::ready(Err(EngineError::Unsupported("forward")))
    }

    /// The engine's flight-recorder dump: write the ring and answer where
    /// the dump went.
    ///
    /// Python: `ProcessEngine.trace(timeout=15.0)` (`serve/engine/process_control.py`,
    /// the `TRACE` command, bounded by [`bounds::TRACE_S`](crate::bounds::TRACE_S)),
    /// behind `Service.trace` (`serve/service.py`: an engine without a `trace`
    /// method raises `ValueError("this engine cannot dump a trace")`, a dead
    /// engine `EngineDied`, a timeout `TimeoutError`) and `Router.trace`
    /// (`serve/router.py`: the shown model's service), answered by
    /// `POST /v1/trace` (`serve/handler.py`). The default answers
    /// [`EngineError::Unsupported`]: a backend without the dump keeps it,
    /// which the route answers as Python's engine-without-trace 409.
    fn trace(&self) -> impl Future<Output = EngineResult<TraceDump>> + Send {
        std::future::ready(Err(EngineError::Unsupported("trace")))
    }

    /// The engine's conversation-cache figures after a `CACHE CLEAR` command.
    ///
    /// Python: `serve/service_load.py::ServiceLoad.clear_cache` raises
    /// `ValueError("this engine has no conversation cache")` for an engine without
    /// the method. `serve/engine/process_control.py::ProcessEngine.clear_cache`
    /// (`timeout: float = 300.0`, bounded by
    /// [`bounds::CACHE_CLEAR_S`](crate::bounds::CACHE_CLEAR_S)) returns the dictionary
    /// with `conversations`, `ram_mib`, `disk_conversations`, and `disk_mib`. The
    /// default answers [`EngineError::Unsupported`], which the route answers as
    /// Python's engine-without-cache 409.
    fn clear_cache(&self) -> impl Future<Output = EngineResult<CacheFigures>> + Send {
        std::future::ready(Err(EngineError::Unsupported("clear_cache")))
    }

    /// Resolves once, when the engine's process is gone: the pid, the
    /// generation it was started under, and the death note. A restart makes a
    /// later call wait for the next process.
    ///
    /// It resolves with the next process exit not yet reported: an `Exit` this
    /// backend already returned is never returned again. The router arms this
    /// watcher when it opens a `Load`, before `start` runs, so a watcher armed
    /// before a start waits for that start's process. Returning the previous
    /// process's `Exit` at once would hide the new process's crash.
    ///
    /// Python: the worker's wait on the child and `death_note()`
    /// (`serve/engine/process.py`): a process that ended on its own is
    /// reported to the router as its exit.
    fn exited(&self) -> impl Future<Output = Exit> + Send;

    /// One request's generation: the handler submits the request to this
    /// replica's engine with the [`Lease`] the grant named, and reads the
    /// [`GenEvent`](crate::generate::GenEvent)s until the engine says the
    /// request ended (`docs/design.md` §3.2, §5.4).
    ///
    /// The lease is checked here, not by the caller: a lease whose generation
    /// is older than the one this engine is running under is refused
    /// (`docs/design.md` §3.2: "a session refuses a lease of an older
    /// generation"), as is one naming another replica. Dropping the returned
    /// [`GenStream`] cancels the request; the engine side still reports its end
    /// through the stream, so the router learns the request ended when the
    /// engine released it and not when the handler let go.
    ///
    /// The default answers [`EngineError::Unsupported`]: a backend that takes no
    /// requests keeps it. Every engine that serves requests overrides this —
    /// [`FakeBackend`](crate::fake::FakeBackend) does, and phase 2's Basalt
    /// adapter must.
    ///
    /// Python: `Service.run`'s `generate` call and the per-request queue it
    /// answers into (`serve/service.py`), reached from `Handler._openai`
    /// (`serve/handler.py` 1036-1083).
    fn generate(&self, lease: Lease, request: GenRequest) -> impl Future<Output = EngineResult<GenStream>> + Send {
        let _ = (lease, request);
        std::future::ready(Err(EngineError::Unsupported("generate")))
    }

    /// What this backend can do; asked once per replica.
    ///
    /// Python: the capability questions `serve/service.py` asks the engine.
    fn capabilities(&self) -> Capabilities;

    /// The conversations this backend saved through the engine's own API before ending it (P6.11), `None` for an
    /// engine that has no such API (every backend but an `openai_child` one whose profile has a save block).
    fn conversation_saves(&self) -> Option<SaveTotals> {
        None
    }

    /// The time this backend's stop may spend before its own stop ladder (P6.11's save).
    fn stop_extra(&self) -> Duration {
        Duration::ZERO
    }

    /// Why the engine's process last ended, if it ever died on its own.
    ///
    /// Python: `ProcessEngine.death_note` (`serve/engine/process.py`).
    fn death_note(&self) -> Option<String>;

    /// The size of the weights file in bytes, when known: what a load will
    /// read and the RAM-needs table is keyed by.
    ///
    /// Python: `os.path.getsize` of the pack the load progress reports
    /// (`Service.load_status` "gib", `serve/service.py`).
    fn weights_bytes(&self) -> Option<u64>;

    /// A stable fingerprint of the launch configuration (flags, cards, build):
    /// a resident may only be reused for a request whose launch matches.
    ///
    /// Python: the launch config identity the router keeps per replica
    /// (`replica.spawn` compared before reusing a resident, `serve/router.py`).
    fn launch_fingerprint(&self) -> String;

    /// The engine's own log file, for the death lines that name it.
    ///
    /// Python: `ProcessEngine.log_path` (`serve/engine/process.py`), read by
    /// `serve/service_load.py::ServiceLoad._say_died` and the restart branch
    /// of `ServiceLoad.load` when they say `, log {path}`. The default
    /// answers `None`: a backend with no log file of its own, and the death
    /// lines omit `, log {path}` while it is unknown.
    fn log_path(&self) -> Option<std::path::PathBuf> {
        None
    }
}
