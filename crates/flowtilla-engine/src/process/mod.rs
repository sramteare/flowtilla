//! The shared process supervisor (plan §6 P1): one module both engine
//! adapters use - Basalt LA4 and the generic HTTP child LB4.
//!
//! It runs what the adapters build: a `Command` from an argv and env the
//! caller gives, in a new process group with the parent-death signal,
//! `CUDA_VISIBLE_DEVICES` from the cards in CUDA order, stdout+stderr to a
//! per-replica log file that rotates at start and is capped while running
//! ([`logs`], [`spawn`]); the stop ladder - QUIT (optional), TERM to the
//! group, KILL to the group, each bounded - answers how the engine ended
//! ([`stop`]); the pid tree reads the engine and every descendant from
//! `/proc`, so the forked VRAM-holding workers of `vLLM` and `SGLang` are the
//! router's own and never outside processes ([`tree`]); the child's port is
//! chosen from the kernel, never 8000 or 8013, and the child's
//! address-in-use is answered by picking another ([`port`]).
//!
//! Python: the spawn, stop, log and death-note half of the `ProcessEngine`
//! of `serve/engine/process.py` and its `lifeline.popen` guard
//! (`serve/engine/lifeline.py`), cited per module below. The pid tree and
//! the port choice have no Python counterpart as such: Basalt forks no
//! workers and takes no port (plan §6 P1, §4).
//!
//! No `unsafe` and no `libc` calls: the crate forbids unsafe code
//! (`#![forbid(unsafe_code)]`), and the group signals go through rustix's
//! safe wrappers ([`signal`], which `stop` and the spawn's own cleanup both
//! use). Linux is where this module lives - /proc and process groups (plan
//! §1: Windows is a non-goal; nothing Linux-only leaks out of the
//! engine-process modules, and this is one of them).

pub mod exit;
pub mod logs;
pub mod port;
pub mod reaper;
pub mod registry;
pub mod signal;
pub mod spawn;
pub mod stop;
pub mod tree;

use std::time::{Duration, Instant};

/// A bound that stands in for one that overflowed: a year, past every bound
/// the engine has ([`bounds`](crate::bounds)).
const FAR: Duration = Duration::from_hours(24 * 365);

/// `now + bound`, never panicking (review R12).
///
/// `Instant + Duration` panics when the sum overflows, and a caller passing
/// [`Duration::MAX`] as "no bound" - or a config-derived huge value - would
/// take the stop ladder or the handle's cleanup down with it. A bound that
/// overflows becomes [`FAR`], which is past every bound the engine has; a
/// `now` that cannot take even [`FAR`] is already past its deadline, which
/// ends the wait at once rather than panicking.
pub(crate) fn deadline(now: Instant, bound: Duration) -> Instant {
    now.checked_add(bound).or_else(|| now.checked_add(FAR)).unwrap_or(now)
}
