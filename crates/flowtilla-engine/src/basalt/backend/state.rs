//! The life-cycle vocabulary: the time [`Bounds`] of one launch and the
//! [`RunState`] that describes the child.
//!
//! Python: the constants block of `serve/engine/process.py` (L85-87:
//! `ENGINE_READY_S`, `QUIT_S`, `QUIT_DISK_S`) and the `quit_s` line P302
//! that picks the QUIT rung from the launch's words; the state is the Rust
//! shape of `proc`/`ended` (no Python object: the `RunState` mirrors
//! `openai_child/backend.rs` without the HTTP fields).

use std::time::Duration;

use crate::backend::{Exit, Generation};
use crate::process::stop::StopBounds;

use crate::basalt::argv;

/// The life-cycle time bounds, injectable for tests.
///
/// Python: the three constants `close` runs its ladder with and
/// `ENGINE_READY_S` the READY loop waits on (`serve/engine/process.py`
/// L85-87 and the `quit_s` of P302); production values are
/// [`crate::bounds`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bounds {
    /// How long `start` waits for the `READY` line:
    /// [`crate::bounds::ENGINE_READY_S`] in production.
    pub ready_s: Duration,
    /// The QUIT rung's bound: [`crate::bounds::QUIT_S`], or
    /// [`crate::bounds::QUIT_DISK_S`] when the launch has a disk
    /// conversation tier (the `quit_s` of process.py:302).
    pub quit_s: Duration,
    /// The TERM rung's bound: [`crate::bounds::TERM_S`].
    pub term_s: Duration,
    /// The KILL rung's bound: [`crate::bounds::KILL_S`].
    pub kill_s: Duration,
}

impl Default for Bounds {
    /// The production constants with the plain [`crate::bounds::QUIT_S`]
    /// rung; [`Bounds::production`] is this with the disk tier of one
    /// launch argv applied.
    fn default() -> Self {
        Self {
            ready_s: Duration::from_secs(crate::bounds::ENGINE_READY_S),
            quit_s: Duration::from_secs(crate::bounds::QUIT_S),
            term_s: Duration::from_secs(crate::bounds::TERM_S),
            kill_s: Duration::from_secs(crate::bounds::KILL_S),
        }
    }
}

impl Bounds {
    /// The production bounds for one launch argv: Python's `self.quit_s`
    /// line (process.py:302) - `QUIT_DISK_S` when
    /// `--conversation-cache-disk-mib` has a value that is not `"0"` (the
    /// `(flag_value(args, ...) or "0") != "0"` of P302, empty treated as
    /// absent), `QUIT_S` otherwise.
    #[must_use]
    pub fn production(argv: &[String]) -> Self {
        let quit_s = if disk_tier(argv) {
            crate::bounds::QUIT_DISK_S
        } else {
            crate::bounds::QUIT_S
        };
        Self {
            quit_s: Duration::from_secs(quit_s),
            ..Self::default()
        }
    }

    /// The stop ladder these bounds run.
    #[must_use]
    pub fn stop(&self) -> StopBounds {
        StopBounds {
            quit: Some(self.quit_s),
            term: self.term_s,
            kill: self.kill_s,
        }
    }
}

/// `(flag_value(args, "--conversation-cache-disk-mib") or "0") != "0"`
/// (process.py:302): present, non-empty, and not the single word `"0"`
/// (Python compares the STRING: `"000" != "0"` is its disk tier too).
fn disk_tier(argv: &[String]) -> bool {
    argv::flag_value(argv, "--conversation-cache-disk-mib")
        .filter(|value| !value.is_empty())
        .unwrap_or("0")
        != "0"
}

/// The lifecycle state of the child; readers `borrow()` and clone, never
/// across an `.await`. Writers: `start` (claims `Starting`), the owner
/// thread (`Running`, `Exited`) - as in `openai_child/backend.rs`, minus
/// the HTTP address and the ready stamps this protocol does not need.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RunState {
    /// No process: never started, a launch that failed before the fork, or
    /// a spawn whose owner thread never got a pid.
    Down,
    /// A start claimed this backend and has not reported a pid yet.
    Starting {
        /// The generation the router gave this start.
        generation: Generation,
    },
    /// The process is forked and has not answered `READY` yet (LA4-FA2b): the
    /// fork-to-READY window is a load - health `Loading`, no request taken -
    /// while the pid is already known (kill, `held_mib`) and a death in the window
    /// still lands as `Exited`. Python: `ended` stays True until READY, so
    /// `alive()` is false and `loading` true through the window (basalt @
    /// 0db0a4faa serve/engine/process.py 311, 336, 440, 674-676, 726-727).
    Forked {
        /// The engine's own pid.
        pid: u32,
        /// The engine's pid first, then its children.
        pids: Vec<u32>,
        /// The never-reused generation this process was started under.
        generation: Generation,
    },
    /// A process exists and has answered `READY`.
    Running {
        /// The engine's own pid.
        pid: u32,
        /// The engine's pid first, then its children, as `Router._own_pids`
        /// collects them.
        pids: Vec<u32>,
        /// The never-reused generation this process was started under.
        generation: Generation,
    },
    /// The last process ended: whether this adapter asked for the end is
    /// what [`crate::backend::Backend::death_note`] answers with.
    Exited {
        /// The ended process: pid, generation and death note.
        exit: Exit,
        /// True when this adapter ended it on request.
        by_request: bool,
    },
}

/// What a launch left behind, kept across the child's end for
/// [`crate::backend::Backend::launch_fingerprint`] and
/// [`crate::backend::Backend::weights_bytes`].
#[derive(Debug, Clone)]
pub struct Launch {
    /// The rendered argv + env of the launch.
    pub fingerprint: String,
    /// The model file the spec named.
    pub model_path: std::path::PathBuf,
}

/// A [`Duration`] as [`crate::outcome::EngineError::TimedOut::after_s`]:
/// whole seconds rounded up, so a sub-second test bound is never the lie
/// of `0 s`.
pub(crate) fn whole_secs(bound: Duration) -> u64 {
    u64::try_from(bound.as_millis().div_ceil(1_000)).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn argv_with(value: Option<&str>) -> Vec<String> {
        let mut argv = vec!["engine".to_string(), "--serve".to_string()];
        if let Some(value) = value {
            argv.push("--conversation-cache-disk-mib".to_string());
            argv.push(value.to_string());
        }
        argv
    }

    /// The production defaults are the `crate::bounds` constants.
    #[test]
    fn defaults_are_the_bounds_constants() {
        let b = Bounds::default();
        assert_eq!(b.ready_s, Duration::from_secs(crate::bounds::ENGINE_READY_S));
        assert_eq!(b.quit_s, Duration::from_secs(crate::bounds::QUIT_S));
        assert_eq!(b.term_s, Duration::from_secs(crate::bounds::TERM_S));
        assert_eq!(b.kill_s, Duration::from_secs(crate::bounds::KILL_S));
        assert_eq!(Bounds::production(&argv_with(None)), Bounds::default());
    }

    /// The `quit_s` rule of process.py:302: the disk tier when the flag's
    /// value is not `"0"` - a STRING comparison (`"000"` counts as a disk
    /// tier, the empty word counts as absent).
    #[test]
    fn the_disk_tier_raises_the_quit_rung() {
        assert_eq!(
            Bounds::production(&argv_with(Some("1024"))).quit_s,
            Duration::from_secs(crate::bounds::QUIT_DISK_S)
        );
        assert_eq!(
            Bounds::production(&argv_with(Some("000"))).quit_s,
            Duration::from_secs(crate::bounds::QUIT_DISK_S)
        );
        assert_eq!(
            Bounds::production(&argv_with(Some("0"))).quit_s,
            Duration::from_secs(crate::bounds::QUIT_S)
        );
        assert_eq!(
            Bounds::production(&argv_with(Some(""))).quit_s,
            Duration::from_secs(crate::bounds::QUIT_S)
        );
    }

    /// The whole ladder's bound is what `unload`'s `after_s` names.
    #[test]
    fn the_stop_rung_builds_the_ladder() {
        let b = Bounds {
            ready_s: Duration::from_millis(300),
            quit_s: Duration::from_millis(100),
            term_s: Duration::from_millis(200),
            kill_s: Duration::from_millis(300),
        };
        let ladder = b.stop();
        assert_eq!(ladder.quit, Some(b.quit_s));
        assert_eq!(
            whole_secs(ladder.quit.unwrap_or(Duration::ZERO) + ladder.term + ladder.kill),
            1
        );
    }
}
