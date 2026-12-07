//! How a process ended: the exit-status summary the stop ladder answers
//! with ([`StopOutcome`](crate::process::stop::StopOutcome)) and the death
//! note's status line reads
//! ([`status_line`](crate::process::logs::status_line)).
//!
//! Its own module so the ladder and the log do not reach through each
//! other: the module graph stays acyclic (the crate's module-cycle gate).
//!
//! Python: `ProcessEngine`'s exit-status pair - the `rc` of `_format_exit_status`
//! (`serve/engine/process.py` L606-620): positive an exit code, negative a
//! signal.

/// How a process ended, as the death note's status line reads it: the exit
/// code, the signal that killed it, or neither.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExitSummary {
    /// The exit code, when the process exited on its own.
    pub code: Option<i32>,
    /// The signal number that killed it, when a signal did.
    pub signal: Option<i32>,
}

impl ExitSummary {
    /// From a waited-for child's status: on Unix a signal death has no exit
    /// code and vice versa (Python's `rc` is the same pair, negative for a
    /// signal - `process.py` L607-620).
    #[must_use]
    pub fn of(status: &std::process::ExitStatus) -> Self {
        use std::os::unix::process::ExitStatusExt;
        Self {
            code: status.code(),
            signal: status.signal(),
        }
    }
}
