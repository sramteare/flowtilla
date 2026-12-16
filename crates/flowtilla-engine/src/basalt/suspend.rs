//! Engine sleep: checkpoint/restore of a Basalt engine's GPU memory (Python
//! `serve/engine/suspend.py`).
//!
//! The seam is [`CheckpointDriver`]: the real CUDA driver lives in
//! [`suspend_cuda`](super::suspend_cuda) - the audited libloading module the
//! server installs - the fake lives here for the tests, and the parked
//! per-card footprint comes from an injected reader fn (empty by default; the
//! wiring passes the hw reader).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use tokio::sync::watch;

/// Checkpoint/restore driver for a sleeping engine, mirroring Python's
/// `available`/`suspend`/`resume` over `cuCheckpointProcess*`.
///
/// `None` = ok, `Some(why)` = refused, exactly as in Python.
pub trait CheckpointDriver: Send + Sync {
    /// Whether checkpointing can be used at all.
    fn available(&self) -> bool;
    /// Checkpoint the process away; `Some(why)` when refused.
    fn suspend(&self, pid: u32) -> Option<String>;
    /// Restore a checkpointed process; `Some(why)` when refused.
    fn resume(&self, pid: u32) -> Option<String>;
}

/// The fake checkpoint driver of the tests (the real one is
/// [`suspend_cuda`](super::suspend_cuda)'s `Driver`, installed by the server):
/// every call answers what it is
/// configured to and lands in the log the test reads. Cloning shares the one log,
/// so the test and the backend watch the same driver.
#[derive(Clone)]
pub struct FakeDriver {
    works: Arc<AtomicBool>,
    suspend_refused: Arc<watch::Sender<Option<String>>>,
    resume_refused: Arc<watch::Sender<Option<String>>>,
    calls: Arc<watch::Sender<Vec<&'static str>>>,
    // Receivers held so the sends above never fail (a `watch` answers `Err` once
    // its last receiver is gone). Held, never read.
    _seen_suspend: watch::Receiver<Option<String>>,
    _seen_resume: watch::Receiver<Option<String>>,
    _seen_calls: watch::Receiver<Vec<&'static str>>,
}

impl FakeDriver {
    /// A driver that works and has answered nothing yet.
    #[must_use]
    pub fn new() -> Self {
        let (suspend_refused, seen_suspend) = watch::channel(None);
        let (resume_refused, seen_resume) = watch::channel(None);
        let (calls, seen_calls) = watch::channel(Vec::new());
        Self {
            works: Arc::new(AtomicBool::new(true)),
            suspend_refused: Arc::new(suspend_refused),
            resume_refused: Arc::new(resume_refused),
            calls: Arc::new(calls),
            _seen_suspend: seen_suspend,
            _seen_resume: seen_resume,
            _seen_calls: seen_calls,
        }
    }

    /// The later refusals answer `None` again: the park that may succeed.
    #[must_use]
    pub fn with_available(self, yes: bool) -> Self {
        self.works.store(yes, Ordering::SeqCst);
        self
    }

    /// Every later `suspend` answers `Some(why)` (and is still recorded).
    pub fn refuse_suspend(&self, why: &str) {
        self.suspend_refused.send(Some(why.to_string())).ok();
    }

    /// Every later `resume` answers `Some(why)` (and is still recorded).
    pub fn refuse_resume(&self, why: &str) {
        self.resume_refused.send(Some(why.to_string())).ok();
    }

    /// The `suspend`/`resume` calls so far, in the order they came.
    #[must_use]
    pub fn calls(&self) -> Vec<&'static str> {
        self.calls.borrow().clone()
    }

    fn note(&self, call: &'static str) {
        self.calls.send_modify(|calls| calls.push(call));
    }
}

impl Default for FakeDriver {
    fn default() -> Self {
        Self::new()
    }
}

impl CheckpointDriver for FakeDriver {
    fn available(&self) -> bool {
        self.works.load(Ordering::SeqCst)
    }

    fn suspend(&self, _pid: u32) -> Option<String> {
        self.note("suspend");
        self.suspend_refused.borrow().clone()
    }

    fn resume(&self, _pid: u32) -> Option<String> {
        self.note("resume");
        self.resume_refused.borrow().clone()
    }
}
