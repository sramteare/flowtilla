//! The `Hardware` trait: cards, VRAM, GPU processes, available RAM, per-pid
//! memory and pid liveness with start time (`docs/plan.md` §3).
//!
//! The trait is the one seam the router and engine talk to the machine through.
//! [`CachedReader`] wraps any [`Hardware`] and reuses a card reading for
//! [`FREE_CACHE_S`] (Python's `FREE_CACHE_S`, router.py:38) so that asking about
//! the cards stays cheap; time is always an argument, never read inside.

use std::fmt;
use std::time::{Duration, Instant};

/// How long a card reading is kept before it is read again: Python's
/// `FREE_CACHE_S` (router.py:38), which keeps `_cards` cheap by reusing a card's
/// free MiB for two seconds.
pub const FREE_CACHE_S: Duration = Duration::from_secs(2);

/// Why a hardware reading could not be produced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HwError {
    /// This platform or reader has no such reading (e.g. procfs has no cards).
    Unsupported,
    /// The reading exists but could not be produced; carries what failed.
    Failed(String),
}

impl fmt::Display for HwError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HwError::Unsupported => write!(f, "hardware reading is not supported here"),
            HwError::Failed(what) => write!(f, "hardware reading failed: {what}"),
        }
    }
}

impl std::error::Error for HwError {}

/// One process holding memory on a card, as NVML reports it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuProcess {
    /// The process id.
    pub pid: u32,
    /// Device memory it holds, in MiB (Basalt shifts NVML bytes by 20).
    pub used_mib: u64,
}

/// One card as the machine reports it: its NVML index, the CUDA index it maps
/// to (by PCI bus id, as `CUDA_DEVICE_ORDER=PCI_BUS_ID` does), its VRAM and the
/// processes holding it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CardReading {
    /// The index NVML knows the card by.
    pub nvml_index: u32,
    /// The index CUDA knows the card by, or `None` where the map is unknown.
    pub cuda_index: Option<u32>,
    /// Total VRAM, in MiB.
    pub total_mib: u64,
    /// Free VRAM, in MiB.
    pub free_mib: u64,
    /// The processes holding memory on the card, in the order the reader lists
    /// them (Basalt's `processes` does not sort; the router sorts for its own
    /// outside-process view).
    pub processes: Vec<GpuProcess>,
}

/// A process's identity against pid reuse: the pid plus the start time it was
/// born with, in clock ticks. A pid whose start time differs from a recorded
/// identity is a different process; `None` from a reader means the pid is gone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PidIdentity {
    /// The process id.
    pub pid: u32,
    /// The start time in clock ticks (`/proc/<pid>/stat` field 22).
    pub start_time_ticks: u64,
}

/// A reading of every card and the available RAM, taken at one instant, so the
/// router can reason about a consistent machine rather than a moving one.
#[derive(Debug, Clone, PartialEq)]
pub struct Snapshot {
    /// When the reading was taken.
    pub taken_at: Instant,
    /// Every card, as read.
    pub cards: Vec<CardReading>,
    /// The available RAM in MiB, or `None` where it could not be read.
    pub available_ram_mib: Option<u64>,
}

/// Reading the machine: cards, their VRAM and processes, available RAM, and
/// per-pid memory and liveness. Implementations are `Send + Sync` so the router
/// can hold one behind a lock and read it from any thread.
pub trait Hardware: Send + Sync {
    /// How many cards there are.
    ///
    /// # Errors
    ///
    /// [`HwError`] when the count cannot be read.
    fn card_count(&self) -> Result<u32, HwError>;

    /// Every card with its VRAM and the processes holding it.
    ///
    /// # Errors
    ///
    /// [`HwError`] when the cards cannot be read.
    fn cards(&self) -> Result<Vec<CardReading>, HwError>;

    /// The available RAM in MiB (`MemAvailable`, as Basalt measures it).
    ///
    /// # Errors
    ///
    /// [`HwError`] when it cannot be read.
    fn available_ram_mib(&self) -> Result<u64, HwError>;

    /// The RAM process `pid` holds besides file-backed pages (`RssAnon` +
    /// `RssShmem`, as Basalt measures it), in MiB; `Ok(None)` where that is
    /// unreadable, so a caller must not take it for zero.
    ///
    /// # Errors
    ///
    /// [`HwError`] when the reading itself fails rather than coming back empty.
    fn pid_memory_mib(&self, pid: u32) -> Result<Option<u64>, HwError>;

    /// The identity of process `pid` against pid reuse; `Ok(None)` when the pid
    /// is gone. A pid whose start time differs from a recorded identity is a
    /// different process.
    ///
    /// # Errors
    ///
    /// [`HwError`] when the identity cannot be read.
    fn pid_identity(&self, pid: u32) -> Result<Option<PidIdentity>, HwError>;
}

/// A [`Hardware`] whose card reading is reused for [`FREE_CACHE_S`], so that
/// asking about the cards stays cheap (Python's `free_vram`/`outside` cache,
/// router.py:249). Time is an argument (`now`), never read inside, so a test
/// drives the clock.
pub struct CachedReader<H> {
    inner: H,
    cache: Option<(Instant, Vec<CardReading>)>,
}

impl<H: Hardware> CachedReader<H> {
    /// Wraps `inner`, with nothing cached yet.
    pub fn new(inner: H) -> Self {
        Self { inner, cache: None }
    }

    /// The wrapped reader.
    #[must_use]
    pub fn inner(&self) -> &H {
        &self.inner
    }

    /// The card readings, reused for [`FREE_CACHE_S`] from `now`: a reading is
    /// returned while `now` is less than [`FREE_CACHE_S`] after it was taken, and
    /// read again once that window has passed. A failed read is not cached, so the
    /// next call tries again.
    ///
    /// # Errors
    ///
    /// [`HwError`] from the inner reader when the cards cannot be read.
    pub fn cards(&mut self, now: Instant) -> Result<Vec<CardReading>, HwError> {
        if let Some((taken_at, cached)) = &self.cache {
            if now.saturating_duration_since(*taken_at) < FREE_CACHE_S {
                return Ok(cached.clone());
            }
        }
        let fresh = self.inner.cards()?;
        self.cache = Some((now, fresh.clone()));
        Ok(fresh)
    }
}
