//! The outcome and error types engines return and the router maps to HTTP
//! (`docs/plan.md` §3, task 4a).
//!
//! The variants mirror the Python error classes of
//! `serve/engine/errors.py`; the `Display` texts carry the messages the Python
//! router tests assert on (grep `still releasing` in `serve/tests/test_router.py`).

use std::fmt;

/// The result of one backend operation: `Ok(T)` or an [`EngineError`].
///
/// Python: the plain return / raised-exception pair of every `ProcessEngine`
/// method (`serve/engine/process.py`).
pub type EngineResult<T> = Result<T, EngineError>;

/// Why a backend operation failed.
///
/// Python: the error classes of `serve/engine/errors.py` the router catches.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineError {
    /// The engine ended before READY; the text is its error lines, else its
    /// last log line.
    ///
    /// Python: `serve/engine/errors.py::EngineStartError`.
    Start(String),
    /// The engine process ended mid-request; the note is the death note.
    ///
    /// Python: `serve/engine/errors.py::EngineDied`.
    Died {
        /// The death note: why the process ended (its exit status and log tail).
        note: String,
    },
    /// The engine survived QUIT, TERM and KILL; the replica keeps its process.
    ///
    /// Python: `serve/engine/errors.py::EngineStuck` raised by
    /// `ProcessEngine.close` (message asserted by
    /// `serve/tests/test_router.py::Swaps::test_a_reply_that_ignores_a_stop...`
    /// family with `assertIn("still releasing", ...)`).
    Stuck {
        /// The pid of the process that will not end.
        pid: u32,
    },
    /// A parked engine cannot wake yet: the VRAM its state needs is not free.
    /// Nothing changed and the replica stays parked.
    ///
    /// Python: `serve/engine/errors.py::WakeBlocked` raised by
    /// `ProcessEngine.wake` (message "the cards are held by another program"
    /// in `serve/tests/test_router.py::ParkedEngine`).
    WakeBlocked {
        /// The card whose free VRAM fell short.
        card: u32,
        /// The MiB the parked state needs back on that card.
        need_mib: u64,
        /// The MiB actually free on that card.
        free_mib: u64,
    },
    /// The backend cannot do this at all: no capability for it.
    ///
    /// Python: the "unsupported" answers of `Service.sleep` when
    /// `engine.can_sleep()` is false (`serve/service.py`).
    Unsupported(&'static str),
    /// The engine is busy with something that must finish first.
    ///
    /// Python: `serve/errors.py::GpuBusy` and the busy `park` the router
    /// retries for `PARK_BUSY_WAIT_S` (`serve/router.py::_park`).
    Busy,
    /// The operation ran out its bound and the actor will deal with the corpse.
    ///
    /// Python: the `TimeoutExpired` paths of `ProcessEngine` (`serve/engine/process.py`):
    /// e.g. READY not read within `ENGINE_READY_S`.
    TimedOut {
        /// The operation that timed out ("start", "close", "park", "wake").
        op: &'static str,
        /// The bound it ran out, whole seconds.
        after_s: u64,
    },
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            // Python: EngineStartError's message is the text itself.
            Self::Start(msg) => f.write_str(msg),
            // Python: EngineDied's message is the death note.
            Self::Died { note } => f.write_str(note),
            // Python: ProcessEngine.close -> EngineStuck("the engine is still
            // releasing GPU/RAM; retry unloading after it exits").
            Self::Stuck { pid } => write!(
                f,
                "the engine (pid {pid}) is still releasing GPU/RAM; retry unloading after it exits"
            ),
            // Python: WakeBlocked("the cards are held by another program").
            Self::WakeBlocked {
                card,
                need_mib,
                free_mib,
            } => write!(
                f,
                "the cards are held by another program: card {card} needs {need_mib} MiB free, {free_mib} MiB free"
            ),
            // Python: Service.sleep answers "unsupported".
            Self::Unsupported(op) => write!(f, "{op} is unsupported by this engine"),
            // Python: ModelBusy/GpuBusy: the engine cannot take the control now.
            Self::Busy => f.write_str("the engine is busy"),
            Self::TimedOut { op, after_s } => {
                write!(f, "the engine did not finish {op} within {after_s} s")
            }
        }
    }
}

impl std::error::Error for EngineError {}
