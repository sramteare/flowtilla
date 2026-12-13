//! The `Hardware` trait: cards, VRAM, GPU processes, available RAM, per-pid
//! memory and pid liveness with start time (`docs/plan.md` §3).
//!
//! The trait is the one seam the router and engine talk to the machine through.
//! [`CachedReader`] wraps any [`Hardware`] and reuses card readings for
//! [`FREE_CACHE_S`] (Python's `FREE_CACHE_S`, router.py:38) so that asking about
//! the cards stays cheap; [`MachineReader`] pairs a card reader with a RAM and
//! pid reader. Time is always an argument, never read inside.

use std::collections::BTreeMap;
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
    /// Device memory it holds, in MiB (Basalt shifts NVML bytes by 20), or
    /// `None` where NVML cannot read the amount (Windows, containers): unknown,
    /// never zero - Basalt's `process_by_gpu` and `holders` keep the pid and say
    /// "an unreadable amount" (vram.py:55-67, vram.py:90-99).
    pub used_mib: Option<u64>,
}

/// One card as the machine reports it: its NVML index, the CUDA index it maps
/// to (by PCI bus id, as `CUDA_DEVICE_ORDER=PCI_BUS_ID` does), its VRAM and the
/// processes holding it.
///
/// A card NVML cannot read keeps its place in the list with the readings that
/// failed as `None`: Basalt reads each card alone and an unreadable card ranks
/// as the most free, so a card a process outside the router is using comes last
/// (router.py:335-340, `_step_of`; vram.py:76-87, `free_mib`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CardReading {
    /// The index NVML knows the card by.
    pub nvml_index: u32,
    /// The index CUDA knows the card by, or `None` where the map is unknown.
    pub cuda_index: Option<u32>,
    /// Total VRAM, in MiB, or `None` where it could not be read.
    pub total_mib: Option<u64>,
    /// Free VRAM, in MiB, or `None` where it could not be read.
    pub free_mib: Option<u64>,
    /// The processes holding memory on the card, in the order the reader lists
    /// them (Basalt's `processes` does not sort; the router sorts for its own
    /// outside-process view), or `None` where the reader cannot list them.
    pub processes: Option<Vec<GpuProcess>>,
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
/// per-pid memory and liveness. Implementations are `Send + Sync` so one reader
/// can be shared across threads: the router never locks over a read - its actor
/// reads through them on a blocking task with a deadline (`docs/plan.md` §12a,
/// §12b).
pub trait Hardware: Send + Sync {
    /// How many cards there are.
    ///
    /// # Errors
    ///
    /// [`HwError`] when the count cannot be read.
    fn card_count(&self) -> Result<u32, HwError>;

    /// Every card with its VRAM and the processes holding it. A card that
    /// cannot be read is still listed, with the readings that failed as `None`;
    /// only the card list itself failing is an error.
    ///
    /// # Errors
    ///
    /// [`HwError`] when the card list itself cannot be read.
    fn cards(&self) -> Result<Vec<CardReading>, HwError>;

    /// The available RAM in MiB (`MemAvailable`, as Basalt measures it).
    ///
    /// # Errors
    ///
    /// [`HwError`] when it cannot be read.
    fn available_ram_mib(&self) -> Result<u64, HwError>;

    /// The RAM process `pid` holds besides file-backed pages (`RssAnon` +
    /// `RssShmem`, as Basalt measures it), in MiB; `Ok(None)` where that is
    /// unreadable - a pid that does not exist or has gone - so a caller must not
    /// take it for zero.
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

    /// Every listed card's statistics for telemetry (NVML indices). A card that
    /// cannot be read keeps its place with its failed fields `None`.
    ///
    /// # Errors
    ///
    /// [`HwError::Unsupported`] where the reader has no cards (the default).
    fn card_stats(&self, indices: &[u32]) -> Result<Vec<crate::card_stats::CardStats>, HwError> {
        let _ = indices;
        Err(HwError::Unsupported)
    }

    /// The static machine block, read once (basalt @ 0db0a4faa serve/util/telemetry.py 287-296).
    ///
    /// # Errors
    ///
    /// [`HwError::Unsupported`] where the reader has no cards (the default).
    fn card_static(&self, indices: &[u32]) -> Result<crate::card_stats::StaticInfo, HwError> {
        let _ = indices;
        Err(HwError::Unsupported)
    }
}

/// A [`Hardware`] whose card readings are reused for [`FREE_CACHE_S`], per
/// card, so that asking about the cards stays cheap (Python's `free_vram`
/// cache, router.py:249-257: `self._free[card] = (now, value)`). A reading
/// whose card could not be read - `None` figures - is a reading like any other
/// and is cached for the window, as Python caches the `None` a failed
/// `free_mib` returns. Time is an argument (`now`), never read inside, so a
/// test drives the clock.
pub struct CachedReader<H> {
    inner: H,
    /// Per card: NVML index -> (when it was read, its reading), mirroring
    /// Python's `_free` dict.
    cache: BTreeMap<u32, (Instant, CardReading)>,
}

impl<H: Hardware> CachedReader<H> {
    /// Wraps `inner`, with nothing cached yet.
    pub fn new(inner: H) -> Self {
        Self {
            inner,
            cache: BTreeMap::new(),
        }
    }

    /// The wrapped reader.
    #[must_use]
    pub fn inner(&self) -> &H {
        &self.inner
    }

    /// The card readings in NVML index order, reused for [`FREE_CACHE_S`] from
    /// `now`: while every cached card is less than [`FREE_CACHE_S`] old, the
    /// cache answers; once any card is stale, the cards are read again and
    /// every card is cached at `now`. A card list that cannot be read at all is
    /// an error and is not cached - there is no reading to keep - so the next
    /// call tries again.
    ///
    /// # Errors
    ///
    /// [`HwError`] from the inner reader when the card list cannot be read.
    pub fn cards(&mut self, now: Instant) -> Result<Vec<CardReading>, HwError> {
        let fresh = !self.cache.is_empty()
            && self
                .cache
                .values()
                .all(|(taken_at, _)| now.saturating_duration_since(*taken_at) < FREE_CACHE_S);
        if !fresh {
            let readings = self.inner.cards()?;
            self.cache = readings
                .into_iter()
                .map(|reading| (reading.nvml_index, (now, reading)))
                .collect();
        }
        Ok(self.cache.values().map(|(_, reading)| reading.clone()).collect())
    }
}

/// Cards from one [`Hardware`] and the RAM and pid readings from another - in
/// production `Nvml` (behind the `nvml` feature) for the cards and `ProcFs`
/// for the rest. It is itself a `Hardware`, so it composes with [`CachedReader`],
/// and [`MachineReader::snapshot`] takes one reading of both at one instant.
pub struct MachineReader<C, R> {
    card_reader: C,
    ram_reader: R,
}

impl<C: Hardware, R: Hardware> MachineReader<C, R> {
    /// Pairs the card reader with the RAM and pid reader.
    pub fn new(card_reader: C, ram_reader: R) -> Self {
        Self {
            card_reader,
            ram_reader,
        }
    }

    /// The card reader.
    #[must_use]
    pub fn card_reader(&self) -> &C {
        &self.card_reader
    }

    /// The RAM and pid reader.
    #[must_use]
    pub fn ram_reader(&self) -> &R {
        &self.ram_reader
    }

    /// One reading of both at the instant `now`: the cards from the card
    /// reader, the available RAM from the RAM reader. A reader that cannot
    /// produce a reading contributes as if it were not there - no cards, no
    /// RAM figure - never an error; the actor decides what an empty snapshot
    /// means on its deadline (`docs/plan.md` §12a, §12b).
    #[must_use]
    pub fn snapshot(&self, now: Instant) -> Snapshot {
        Snapshot {
            taken_at: now,
            cards: self.card_reader.cards().unwrap_or_default(),
            available_ram_mib: self.ram_reader.available_ram_mib().ok(),
        }
    }
}

impl<C: Hardware, R: Hardware> Hardware for MachineReader<C, R> {
    fn card_count(&self) -> Result<u32, HwError> {
        self.card_reader.card_count()
    }

    fn cards(&self) -> Result<Vec<CardReading>, HwError> {
        self.card_reader.cards()
    }

    fn available_ram_mib(&self) -> Result<u64, HwError> {
        self.ram_reader.available_ram_mib()
    }

    fn pid_memory_mib(&self, pid: u32) -> Result<Option<u64>, HwError> {
        self.ram_reader.pid_memory_mib(pid)
    }

    fn pid_identity(&self, pid: u32) -> Result<Option<PidIdentity>, HwError> {
        self.ram_reader.pid_identity(pid)
    }

    fn card_stats(&self, indices: &[u32]) -> Result<Vec<crate::card_stats::CardStats>, HwError> {
        self.card_reader.card_stats(indices)
    }

    fn card_static(&self, indices: &[u32]) -> Result<crate::card_stats::StaticInfo, HwError> {
        self.card_reader.card_static(indices)
    }
}
