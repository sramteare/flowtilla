//! Backend capabilities discovered at probe time (single source,
//! `docs/plan.md` §3, task 4a).
//!
//! Python: the capability questions the router and `Service` ask an engine
//! (`can_sleep()`, `hasattr(engine, "unload")`, `vision`, the `gpu_mode`
//! words of `serve/service.py` and `serve/router.py`).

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

/// A multi-card arrangement the backend can run one model across.
///
/// Python: the multi-card words the config translates to engine options
/// ("split, peer, tensor, pool", `docs/plan.md` §"engine profiles"); the tag
/// `serve/router.py` reports for a resident in `/slots`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GpuModeSupport {
    /// Layers split across the cards (llama.cpp's over-tensor split flags).
    Split,
    /// One card computes, the others hold state the first reads.
    Peer,
    /// Tensors cut across the cards.
    Tensor,
    /// One process pool spanning the cards.
    Pool,
}

/// What one backend can do; asked once per replica through
/// [`Backend::capabilities`](crate::backend::Backend::capabilities).
///
/// Python: the duck-typed questions of `serve/service.py` — `can_sleep()`
/// (`serve/engine/process.py`), `hasattr(engine, "unload")` (the `NoUnload`
/// wrapper of `serve/tests/test_router.py`), the vision sidecar
/// (`serve/engine/vision.py`) and the launch's gpu mode.
// The four bools are the Python's four separate capability questions
// (`unload`, `park`, `sleep`, `vision`); they do not form states.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq, Eq)]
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
    /// The model has a vision sidecar the backend starts and ends with it
    /// (Python `serve/engine/vision.py`, the `FakeEncoder` of
    /// `serve/tests/test_router.py`).
    pub vision: bool,
    /// How the parked engine's weights show up in the RAM books.
    pub memory_model: MemoryModel,
    /// The multi-card modes the backend can launch one model across; empty
    /// means single-card only.
    pub multi_card: Vec<GpuModeSupport>,
}

impl std::fmt::Display for GpuModeSupport {
    /// The word `/slots` and the config name of this mode (`gpu_mode` of
    /// `serve/router.py::_slots`).
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let word = match self {
            GpuModeSupport::Split => "split",
            GpuModeSupport::Peer => "peer",
            GpuModeSupport::Tensor => "tensor",
            GpuModeSupport::Pool => "pool",
        };
        f.write_str(word)
    }
}
