//! The sleep family's book (R4, `logs/briefs/la4-r4-sleep.md`): what one backend
//! keeps between calls - the injected driver and footprint reader, the bound of
//! one control command, and the state of the sleep (`asleep`/`parked`/`info` in
//! Python's `ProcessEngine`). It lives apart from [`sleep`](super::sleep) because
//! [`life`](super::life) declares it as a field and [`sleep`](super::sleep) fills
//! it in: a module may keep both edges only one way (the cycles test).

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::watch;

use crate::backend::Parked;
use crate::basalt::suspend::CheckpointDriver;

/// The injected per-card footprint reader: Python's `vram.process_by_gpu` (hw), as
/// `fn(pid) -> Vec<(card, mib)>` - the engine crate may not read the hardware
/// (integrator decision 3 of `logs/briefs/DESIGN-la4.md`).
pub type ParkedReader = Arc<dyn Fn(u32) -> Vec<(u32, u64)> + Send + Sync>;

/// The absent checkpoint driver (integrator decision 2: the real CUDA driver is
/// parked): it answers as `suspend.py` does when `_driver()` is `None` - nothing
/// sleeps here, so `sleep`/`park` answer `Unsupported` exactly as `Service.sleep`
/// does when `engine.can_sleep()` is false.
#[derive(Clone, Copy, Debug)]
pub(super) struct NoCheckpointDriver;

impl CheckpointDriver for NoCheckpointDriver {
    fn available(&self) -> bool {
        false
    }

    fn suspend(&self, _pid: u32) -> Option<String> {
        Some("the driver cannot suspend a process here".to_string())
    }

    fn resume(&self, _pid: u32) -> Option<String> {
        Some("the driver cannot resume a process here".to_string())
    }
}

/// What one backend keeps for the sleep family: the injected driver and footprint
/// reader, the control commands' bound, whether the engine sleeps (and what the
/// park measured, Python's `self.parked`), and the engine's `VRAM` figures as
/// Python's `self.info` keeps them.
pub(super) struct SuspendBook {
    /// The checkpoint driver: the real one is parked, so it answers `available()`
    /// as configured (the default: no, nothing sleeps here).
    pub(super) driver: Arc<dyn CheckpointDriver>,
    /// The per-card footprint reader the park measures with.
    pub(super) parked_reader: ParkedReader,
    /// The bound of one `VRAM`/`SLEEP`/`WAKE` answer (Python's `timeout = 120.0`).
    pub(super) ctl_s: Duration,
    /// Whether the engine sleeps, and what the park measured (P788-805).
    pub(super) asleep: watch::Sender<Option<Parked>>,
    /// The engine's `VRAM` figures, last line wins (P852-853).
    pub(super) figures: watch::Sender<BTreeMap<String, String>>,
    // Receivers held so the sends never fail. Held, never read.
    _seen_asleep: watch::Receiver<Option<Parked>>,
    _seen_figures: watch::Receiver<BTreeMap<String, String>>,
}

impl Default for SuspendBook {
    fn default() -> Self {
        let (asleep, seen_asleep) = watch::channel(None);
        let (figures, seen_figures) = watch::channel(BTreeMap::new());
        Self {
            driver: Arc::new(NoCheckpointDriver),
            parked_reader: Arc::new(|_pid| Vec::new()),
            ctl_s: Duration::from_secs(crate::bounds::ENGINE_OP_S),
            asleep,
            figures,
            _seen_asleep: seen_asleep,
            _seen_figures: seen_figures,
        }
    }
}
