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

/// The kind of Python's `EngineError(ValueError)` - an engine ERR line or a
/// refused control command (`basalt` @ `0db0a4faa` `serve/engine/errors.py` 57).
pub const ENGINE_ERROR_KIND: &str = "engine_error";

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
    /// `ProcessEngine.close` - the message the `EngineStuck("still releasing")`
    /// tests of `serve/tests/test_router.py` assert with
    /// `assertIn("still releasing", ...)`: `FailedLoad`'s
    /// `test_a_start_that_cannot_end_the_old_engine_keeps_it_current` and the
    /// `CoResident`/`CoResidentPool` rows whose old cannot end (plain source
    /// notes, not table references).
    Stuck {
        /// The pid of the process that will not end.
        pid: u32,
    },
    /// A parked engine cannot wake yet: the VRAM its state needs is not free
    /// on one or more cards. Nothing changed and the replica stays parked.
    ///
    /// Python: `serve/engine/errors.py::WakeBlocked` raised by
    /// `ProcessEngine.wake` on the text of `Service._wake_vram_check`
    /// (`serve/service.py` L814-832), which names every short card.
    WakeBlocked {
        /// Every card whose free VRAM fell short of the parked state.
        short: Vec<ShortCard>,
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
    /// The engine is asleep or going to sleep: the backend refused the request
    /// without writing it to the engine. The caller wakes the engine and
    /// retries; never a client failure. Python: the service holds the request
    /// in its FIFO and wakes the engine first (basalt @ 0db0a4faa,
    /// serve/service.py 489-490). TODO(LC5): wire wake-then-retry.
    Asleep,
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
    /// The engine - still alive - answered *this* request with an error: an
    /// HTTP 4xx/5xx before the stream opened, an SSE `{"error": ...}` event
    /// mid-stream, or a malformed or cut-short stream. `message` is what the
    /// client sees ([`Display`] shows it), `kind` the `OpenAI` error `type`
    /// (e.g. `invalid_request_error`), and `status` the HTTP status when the
    /// engine sent one.
    ///
    /// It is not a death: [`EngineError::Died`] is the *process* ending, so the
    /// next request has to start a fresh one, whereas a `Failed` engine is
    /// alive and serves the next request as it is. It is not
    /// [`EngineError::Busy`] either: `Busy` is the transient "something else is
    /// running, retry later", while a `Failed` is a definite answer to *this*
    /// request, so repeating the same one would only fail the same way.
    ///
    /// new: the generic OpenAI-HTTP child's stream client (LB3,
    /// `engine/openai_child/stream.rs`).
    Failed {
        /// The HTTP status the engine answered with, when it answered one.
        status: Option<u16>,
        /// The `OpenAI` error `type` (e.g. `invalid_request_error`).
        kind: String,
        /// The message the client sees (`Display` shows this).
        message: String,
    },
    /// Python's `ContextOverflow` (serve/prompt.py 17-29): a coded context
    /// refusal with the counts the Messages route needs for
    /// `anthropic_text()`. A 400 `invalid_request_error` on every route;
    /// `message` is the text the non-Anthropic routes answer with.
    ContextOverflow {
        /// The prompt's token count, from the ERR's `prompt=` field.
        prompt: i64,
        /// The context window, from the ERR's `context=` field.
        context: i64,
        /// The answer cap, from the ERR's `max_new=` field; `None` for a
        /// `context_no_room` ERR.
        max_new: Option<i64>,
        /// The message the client sees on the non-Anthropic routes.
        message: String,
    },
}

/// One card whose free VRAM fell short of what a parked engine's state needs
/// back, with who holds the memory.
///
/// Python: one entry of the `short` map of `Service._wake_vram_check`
/// (`serve/service.py` L814-832): `GPU {g} needs {n} MiB and has {f} MiB
/// free`, and `vram.holders` says who holds it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShortCard {
    /// The card, as nvidia-smi numbers it.
    pub card: u32,
    /// The MiB the parked state needs back on that card.
    pub need_mib: u64,
    /// The MiB actually free on that card.
    pub free_mib: u64,
    /// The programs holding the memory (Python `vram.holders`).
    pub holders: Vec<String>,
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
            // Python: Service._wake_vram_check: "GPU {g} needs {n} MiB and
            // has {f} MiB free; ... held by {holders} - the model stays
            // asleep until that is free" (serve/service.py L814-832).
            EngineError::WakeBlocked { short } => {
                let what = short
                    .iter()
                    .map(|s| {
                        format!(
                            "GPU {} needs {} MiB and has {} MiB free",
                            s.card, s.need_mib, s.free_mib
                        )
                    })
                    .collect::<Vec<_>>()
                    .join("; ");
                let holders = short
                    .iter()
                    .flat_map(|s| s.holders.iter())
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ");
                let held = if holders.is_empty() {
                    String::new()
                } else {
                    format!("; held by {holders}")
                };
                write!(f, "{what}{held} - the model stays asleep until that is free")
            }
            // Python: Service.sleep answers "unsupported".
            Self::Unsupported(op) => write!(f, "{op} is unsupported by this engine"),
            // Python: ModelBusy/GpuBusy: the engine cannot take the control now.
            Self::Busy => f.write_str("the engine is busy"),
            // The refusal is alive and bound-free: the text only says what the
            // caller does next, nothing from the engine (no pid, no path).
            Self::Asleep => f.write_str("the engine is asleep: wake it, then retry"),
            Self::TimedOut { op, after_s } => {
                write!(f, "the engine did not finish {op} within {after_s} s")
            }
            // LB3: the message the live engine answered this request with;
            // a ContextOverflow's own text on the non-Anthropic routes.
            Self::Failed { message, .. } | Self::ContextOverflow { message, .. } => f.write_str(message),
        }
    }
}

impl std::error::Error for EngineError {}
