//! `FakeBackend` test API: holding and releasing replies, the `start`/`end`/`gen`
//! event log and one-shot faults (`docs/plan.md` §3, task 4c).
//!
//! Python: the machinery the fakes of `serve/tests/test_router.py` give the
//! router tests — the shared `events` list (`Base.setUp`), the
//! `threading.Event` gates (`SwapEngine.gate`/`release`, `GatedEngine.go` of
//! `serve/tests/test_loading.py`) and the
//! `mock.Mock(side_effect=EngineStuck(..))` faults.

// plan §7.4 puts the shared-lock ban on the router ("a clippy
// `disallowed-types` rule in flowtilla-router"): it guards router and model
// state, not test fixtures. This module reproduces the Python fakes' shared,
// mutable machinery (the `events` list, the `threading.Event` gates and the
// `mock` side effects), which is shared by its nature. Real adapters in this
// crate keep the workspace ban.
#![allow(clippy::disallowed_types)]

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use tokio::sync::Notify;

use crate::outcome::EngineError;

/// How long a held gate may hold before the fake panics: a test must never
/// hang on an operation the fixture forgot to release.
///
/// Python: the `gate.wait(10)` / `go.wait(10)` bounds of `SwapEngine.restart`
/// and `GatedEngine.restart`.
pub const GATE_WAIT_S: u64 = 10;

/// One recorded engine event, in the order it happened.
///
/// Python: the `events`/`log` tuples of the fake engines
/// (`("start", name)`, `("end", name)`, `("sleep", name)`, `("wake", name)`,
/// `("evict", name)`, `("close", name)`, `("gen", name)`, `("done", name)` of
/// `serve/tests/test_router.py` and `serve/tests/test_parking.py`). A Rust
/// `park` records `Park` where Python recorded `sleep`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LogEvent {
    /// A start was attempted (Python `("start", name)`).
    Start {
        /// The model.
        model: String,
        /// The cards of the launch.
        cards: Vec<u32>,
    },
    /// The engine was ended (Python `("end", name)`).
    End {
        /// The model.
        model: String,
    },
    /// The engine was parked (Python `("sleep", name)` of a park).
    Park {
        /// The model.
        model: String,
    },
    /// A parked or sleeping engine was woken (Python `("wake", name)`).
    Wake {
        /// The model.
        model: String,
    },
    /// A sleeping engine was evicted (Python `("evict", name)`).
    Evict {
        /// The model.
        model: String,
    },
    /// The engine was put to sleep (Python `("sleep", name)` of an idle sleep).
    Sleep {
        /// The model.
        model: String,
    },
    /// A park the RAM check refused (Python: `sleep` raising `ValueError`
    /// after sending WAKE back, `serve/engine/process.py` L793-800).
    ParkRefused {
        /// The model.
        model: String,
    },
    /// The process ended on its own (the death an `exited` report carries).
    Died {
        /// The model.
        model: String,
    },
    /// A request reached the engine (Python `("gen", name)`).
    Gen {
        /// The model.
        model: String,
    },
    /// A request left the engine (Python `("done", name)`).
    Done {
        /// The model.
        model: String,
    },
}

impl LogEvent {
    /// The Python tuple's first element (`"start"`, `"end"`, ...).
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            LogEvent::Start { .. } => "start",
            LogEvent::End { .. } => "end",
            LogEvent::Park { .. } => "park",
            LogEvent::Wake { .. } => "wake",
            LogEvent::Evict { .. } => "evict",
            LogEvent::Sleep { .. } => "sleep",
            LogEvent::ParkRefused { .. } => "park-refused",
            LogEvent::Died { .. } => "died",
            LogEvent::Gen { .. } => "gen",
            LogEvent::Done { .. } => "done",
        }
    }

    /// The Python tuple's second element: the model.
    #[must_use]
    pub fn model(&self) -> &str {
        match self {
            LogEvent::Start { model, .. }
            | LogEvent::End { model }
            | LogEvent::Park { model }
            | LogEvent::Wake { model }
            | LogEvent::Evict { model }
            | LogEvent::Sleep { model }
            | LogEvent::ParkRefused { model }
            | LogEvent::Died { model }
            | LogEvent::Gen { model }
            | LogEvent::Done { model } => model,
        }
    }
}

/// The event log one test's fake engines share.
///
/// Python: the `events` list `Base.setUp` passes to every fake engine
/// (`serve/tests/test_router.py`).
#[derive(Debug)]
pub struct FakeLog {
    events: Mutex<Vec<LogEvent>>,
    next_pid: AtomicU64,
}

impl FakeLog {
    /// A fresh, empty log.
    #[must_use]
    pub fn new() -> Arc<FakeLog> {
        Arc::new(FakeLog {
            events: Mutex::new(Vec::new()),
            next_pid: AtomicU64::new(1000),
        })
    }

    /// The events in order (a copy, like reading the Python list).
    #[must_use]
    pub fn events(&self) -> Vec<LogEvent> {
        self.lock().clone()
    }

    /// The Python-style `(kind, model)` tuples, in order.
    #[must_use]
    pub fn tuples(&self) -> Vec<(String, String)> {
        self.lock()
            .iter()
            .map(|e| (e.kind().to_string(), e.model().to_string()))
            .collect()
    }

    /// The Python-style `(model, cards)` tuples of the starts, in order.
    #[must_use]
    pub fn start_tuples(&self) -> Vec<(String, Vec<u32>)> {
        self.lock()
            .iter()
            .filter_map(|e| match e {
                LogEvent::Start { model, cards } => Some((model.clone(), cards.clone())),
                LogEvent::End { .. }
                | LogEvent::Park { .. }
                | LogEvent::Wake { .. }
                | LogEvent::Evict { .. }
                | LogEvent::Sleep { .. }
                | LogEvent::ParkRefused { .. }
                | LogEvent::Died { .. }
                | LogEvent::Gen { .. }
                | LogEvent::Done { .. } => None,
            })
            .collect()
    }

    /// Record one event (used by every fake of the test).
    pub fn push(&self, event: LogEvent) {
        self.lock().push(event);
    }

    /// The next process id, unique across every fake sharing this log.
    pub fn next_pid(&self) -> u32 {
        u32::try_from(self.next_pid.fetch_add(1, Ordering::SeqCst))
            .ok()
            .unwrap_or(u32::MAX)
    }

    fn lock(&self) -> MutexGuard<'_, Vec<LogEvent>> {
        match self.events.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        }
    }
}

/// A one-shot hold: an operation gated on it waits until a test releases it,
/// and times out after [`GATE_WAIT_S`] — on the real clock — if nobody does.
///
/// Python: the `threading.Event` gates — `SwapEngine.gate` + `hold_start` and
/// `SwapEngine.release`, `GatedEngine.go` (`serve/tests/test_loading.py`).
#[derive(Debug)]
pub struct Gate {
    released: std::sync::atomic::AtomicBool,
    notify: Notify,
}

impl Gate {
    /// A fresh, held gate.
    #[must_use]
    pub fn new() -> Arc<Gate> {
        Arc::new(Gate {
            released: std::sync::atomic::AtomicBool::new(false),
            notify: Notify::new(),
        })
    }

    /// Release: the gate now lets every operation through, forever.
    pub fn release(&self) {
        self.released.store(true, Ordering::SeqCst);
        self.notify.notify_waiters();
    }

    /// Whether a test has released it.
    #[must_use]
    pub fn is_released(&self) -> bool {
        self.released.load(Ordering::SeqCst)
    }

    /// Wait for the release, bounded by [`GATE_WAIT_S`] whole real seconds.
    ///
    /// # Errors
    ///
    /// [`GateTimeout`] when nobody released the gate within the bound.
    pub async fn wait(&self) -> Result<(), GateTimeout> {
        self.wait_within(Duration::from_secs(GATE_WAIT_S)).await
    }

    /// Wait for the release, bounded by `limit` of real time: past it the
    /// operation answers [`GateTimeout`] (a test may not hang, and an op may
    /// not panic the runner).
    ///
    /// Python: `while not self.release.wait(0.02)` loops that a test could
    /// otherwise sit in forever.
    ///
    /// The bound is measured with `std::time::Instant`, not tokio's clock:
    /// under a paused test clock a tokio timeout would resolve "instantly"
    /// with the fake clock's jumps and say nothing about real waiting.
    ///
    /// # Errors
    ///
    /// [`GateTimeout`] when nobody released the gate within `limit`.
    pub async fn wait_within(&self, limit: Duration) -> Result<(), GateTimeout> {
        let deadline = std::time::Instant::now() + limit;
        loop {
            if self.is_released() {
                return Ok(());
            }
            if std::time::Instant::now() >= deadline {
                return Err(GateTimeout { after: limit });
            }
            let _ = tokio::time::timeout(Duration::from_millis(10), self.notify.notified()).await;
        }
    }
}

/// A gate nobody released within its bound.
///
/// Python: a `go.wait(10)` that returned `False`; the fake reports it as the
/// operation's own timeout instead of hanging the test.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GateTimeout {
    /// How long it waited.
    pub after: Duration,
}

impl std::fmt::Display for GateTimeout {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "a fake's gate was not released within {} s: a test forgot to call Gate::release",
            self.after.as_secs_f64()
        )
    }
}

impl std::error::Error for GateTimeout {}

/// Which operation a one-shot fault strikes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaultOp {
    /// The next `start` (Python `EngineStartError` / `mock` of `restart`).
    Start,
    /// The next `unload` (Python `mock.Mock(side_effect=EngineStuck(..))`).
    Unload,
    /// The next `park` (Python a `sleep` raising `ValueError`).
    Park,
    /// The next `wake` or `wake_from_sleep` (Python `WakeBlocked`).
    Wake,
    /// The next `sleep` (Python `sleep` raising `ValueError`).
    Sleep,
    /// The next `evict` (Python `discard`).
    Evict,
}

/// One-shot faults: each injected error fails exactly the next operation of
/// its kind, in injection order.
///
/// Python: replacing a fake engine's method with
/// `mock.Mock(side_effect=EngineStuck("still releasing"))` for one call
/// (`serve/tests/test_router.py`, `serve/tests/test_parking.py`).
#[derive(Debug, Default)]
pub struct FaultInjector {
    faults: Mutex<VecDeque<(FaultOp, EngineError)>>,
}

impl FaultInjector {
    /// A fresh, empty injector.
    #[must_use]
    pub fn new() -> FaultInjector {
        FaultInjector {
            faults: Mutex::new(VecDeque::new()),
        }
    }

    /// Fail the next operation of `op` with `err`.
    pub fn fail_next(&self, op: FaultOp, err: EngineError) {
        self.lock().push_back((op, err));
    }

    /// The injected error for this operation, if one is queued; consumes it.
    pub fn take(&self, op: FaultOp) -> Option<EngineError> {
        let mut faults = self.lock();
        let at = faults.iter().position(|(kind, _)| *kind == op)?;
        faults.remove(at).map(|(_, err)| err)
    }

    fn lock(&self) -> MutexGuard<'_, VecDeque<(FaultOp, EngineError)>> {
        match self.faults.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        }
    }
}
