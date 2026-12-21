//! Backend capabilities discovered at probe time (single source,
//! `docs/plan.md` §3, task 4a).
//!
//! Python: the capability questions the router and `Service` ask an engine
//! (`can_sleep()`, `hasattr(engine, "unload")`, `vision`, the `gpu_mode`
//! words of `serve/service.py` and `serve/router.py`).

pub use flowtilla_config::placements::GpuMode;

/// What an engine's weights live in, for the RAM books of a parked replica.
///
/// Python: the difference between an engine whose held RAM is only its
/// process's anonymous pages and one whose weights stay file-backed
/// (`ProcessEngine.held_mib`, `serve/engine/process.py`, which counts
/// `RssAnon` + `RssShmem`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MemoryModel {
    /// The weights are private pages: a parked engine holds them in RAM.
    Anonymous,
    /// The weights are mmap'd from the file: they can be dropped and re-read.
    MappedWeights,
}

/// What one backend can do; asked once per replica through
/// [`Backend::capabilities`](crate::backend::Backend::capabilities).
///
/// `#[non_exhaustive]` since the P0a freeze: other crates build it with
/// [`Capabilities::new`] and the chained `with_*` setters, never with a struct
/// literal, so a field can be added without breaking them.
///
/// Python: the duck-typed questions of `serve/service.py` — `can_sleep()`
/// (`serve/engine/process.py`), `hasattr(engine, "unload")` (the `NoUnload`
/// wrapper of `serve/tests/test_router.py`), the launch's gpu mode, and the
/// `INFO` keys of `docs/design.md` §5.1: `text_prompt`, the conversation
/// cache's `slot_cache`/`RESUME`.
// The bools are the Python's separate capability questions
// (`unload`, `park`, `sleep`, `vram`, prompt cache, text prompts); they do
// not form states.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Capabilities {
    /// The engine can be ended and its GPU/RAM released (`unload`/`close`).
    /// A backend without it is the Python's engine with no `unload`: a hold
    /// over it fails "stuck" (`serve/tests/test_router.py::NoUnload`).
    pub can_unload: bool,
    /// The engine can be parked: its VRAM given back with its state kept in
    /// RAM (`park`, Python `Service.park` -> `ProcessEngine.sleep`).
    pub can_park: bool,
    /// The engine can sleep (idle or external sleep, Python `can_sleep()`).
    pub can_sleep: bool,
    /// The engine can take the machine's VRAM reserve live: its expert cache
    /// resizes so `reserve_mib` stays free ([`Backend::vram`](crate::backend::Backend::vram),
    /// the engine's `VRAM` command). A backend without it answers
    /// `EngineError::Unsupported`, as the Python's engines without the method
    /// are skipped.
    ///
    /// Python: the `hasattr(engine, "vram")` questions of `serve/service.py`
    /// L523, L534 and L806.
    pub can_vram: bool,
    /// The engine keeps a prompt cache the conversation can resume from
    /// (Basalt's conversation cache: `INFO slot_cache`, the `RESUME` line and
    /// the `reused` count of `DONE`, `docs/design.md` §5.1, §5.3).
    pub prompt_cache: bool,
    /// The engine takes text or token prompts (`INFO text_prompt=1`: `GENT`
    /// text allowed, `docs/design.md` §5.1); without it the prompt goes as
    /// token ids only.
    pub token_prompts: bool,
    /// How the parked engine's weights show up in the RAM books.
    pub memory_model: MemoryModel,
    /// The multi-card modes the backend can launch one model across; empty
    /// means single-card only. `Pool` is Python's pool: not one process
    /// spanning the cards, but a full replica of the model per GPU behind one
    /// front (`serve/router.py`, `gpu_mode` "pool" of
    /// `docs/design-rules-cards-ram.md`).
    pub multi_card: Vec<GpuMode>,
}

impl Capabilities {
    /// A backend that can do none of it: every bool `false`, `multi_card`
    /// empty, [`MemoryModel::Anonymous`]. Build from it with the `with_*`
    /// setters.
    #[must_use]
    pub fn new() -> Self {
        Self {
            can_unload: false,
            can_park: false,
            can_sleep: false,
            can_vram: false,
            prompt_cache: false,
            token_prompts: false,
            memory_model: MemoryModel::Anonymous,
            multi_card: Vec::new(),
        }
    }

    /// [`Capabilities::can_unload`].
    #[must_use]
    pub fn with_can_unload(mut self, yes: bool) -> Self {
        self.can_unload = yes;
        self
    }

    /// [`Capabilities::can_park`].
    #[must_use]
    pub fn with_can_park(mut self, yes: bool) -> Self {
        self.can_park = yes;
        self
    }

    /// [`Capabilities::can_sleep`].
    #[must_use]
    pub fn with_can_sleep(mut self, yes: bool) -> Self {
        self.can_sleep = yes;
        self
    }

    /// [`Capabilities::can_vram`].
    #[must_use]
    pub fn with_can_vram(mut self, yes: bool) -> Self {
        self.can_vram = yes;
        self
    }

    /// [`Capabilities::prompt_cache`].
    #[must_use]
    pub fn with_prompt_cache(mut self, yes: bool) -> Self {
        self.prompt_cache = yes;
        self
    }

    /// [`Capabilities::token_prompts`].
    #[must_use]
    pub fn with_token_prompts(mut self, yes: bool) -> Self {
        self.token_prompts = yes;
        self
    }

    /// [`Capabilities::memory_model`].
    #[must_use]
    pub fn with_memory_model(mut self, model: MemoryModel) -> Self {
        self.memory_model = model;
        self
    }

    /// [`Capabilities::multi_card`].
    #[must_use]
    pub fn with_multi_card(mut self, modes: Vec<GpuMode>) -> Self {
        self.multi_card = modes;
        self
    }
}

impl Default for Capabilities {
    fn default() -> Self {
        Self::new()
    }
}
