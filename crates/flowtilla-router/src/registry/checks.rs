//! What a registration pass leaves behind, and the decision of a start-up
//! load failure (rule 12c). The pass itself - checking each configured model
//! with the engine, refusing the one that fails alone, giving up the whole
//! start when none passes - is [`super::slots::Registry::run_checks`]; its
//! Python is `register()`/`refuse()`/`give_up()` in `serve/server.py`
//! L704-821. The engine's own probes - `model_settings`, `engine_flags_of`,
//! `model_plan`, `check_placements` - are the Basalt adapter's (`docs/plan.md`
//! §6: "Engine flag probes ... move to the Basalt adapter in phase 2"); the
//! pass takes their answer as a closure and the registry owns its half.

use crate::core::types::{Effect, Outcome, TurnId};

use super::wait::Await;

/// What one registration pass leaves: the lines for the server log and the
/// answers to the requests that were waiting while it ran.
///
/// Python: the `print(file=sys.stderr)` lines of `refuse()`/`give_up()` plus
/// what the woken `Registry.wait` calls return.
#[derive(Debug, Clone, PartialEq)]
pub struct Pass {
    /// The lines for the server log: every refused model's own reason and, for
    /// a start that stopped, the reason of the whole start.
    pub effects: Vec<Effect>,
    /// The requests the pass answered, in the order they came.
    pub answers: Vec<(TurnId, Await)>,
}

/// Who ends the server when the first model's start-up load fails (the Python
/// `main()` loop watches the first Service's `boot_error` and returns 1,
/// `serve/server.py` L843-847).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StartLoad {
    /// The server ends, as the Python's exit code 1: requests waiting on the
    /// dying model get the error and the process is over.
    ServerEnds,
    /// The server stands: the model is registered and its next request loads
    /// it again, answered 503 with the figures while it cannot (rule F2/R4.10,
    /// and `docs/morning-questions.md` item 5).
    AnswerAndLoadLater,
}

/// The start-up load failure's decision (rule 12c): a `RamShort` during the
/// start-up load answers 503 and lets a later request load, every other
/// failure ends the server the Python does.
///
/// Python: adapted: ram-room's `main()` ends the server on any `boot_error`
/// (exit 1); `docs/morning-questions.md` item 5 records the Flowtilla default
/// for a start-up `RamShort` - answer 503, a later request loads - against the
/// Python's own docs ("a later request loads").
#[must_use]
pub fn start_load_failure(outcome: &Outcome) -> StartLoad {
    match outcome {
        // The RAM short is not the engine dying: the pack is there, the room
        // may free, and the next request asks again.
        Outcome::RamShort { .. } => StartLoad::AnswerAndLoadLater,
        Outcome::GpuBusy { .. }
        | Outcome::ModelUnavailable { .. }
        | Outcome::EngineDied { .. }
        | Outcome::EngineStuck { .. }
        | Outcome::ModelBusy { .. } => StartLoad::ServerEnds,
    }
}
