//! The engine-tree orphan reaper: what no group signal and no tree snapshot
//! reaches (the engine-tree stop fix, 2026-12-11).
//!
//! SPEC, NOT PORT. Python has no counterpart: basalt @ 0db0a4faa gives the
//! engine its own process group (`serve/engine/lifeline.py` 10-11) and stops
//! only its direct child (`serve/engine/process.py` 2192-2216). This rule is
//! plan §6 P1's "the engine's forked workers die with the engine", for the two
//! windows the stop ladder ([`crate::process::stop`]) and the registry kill
//! leave open: a tree member that left the group after the last tree read, and
//! a kill that lands after the leader was reaped (snapshot only).
//!
//! The server marks itself the CHILD SUBREAPER at start ([`adopt_orphans`]),
//! so an engine-tree process whose parent dies reparents to the server, never
//! to init. Every engine is spawned with [`ENGINE_MARKER_VAR`] set to its own
//! instance marker ([`next_engine_marker`], kept by its `Supervised`), and its
//! descendants inherit it. The
//! sweep kills and reaps only processes whose parent is this server, whose
//! environment carries the marker the sweep is for (one engine's, a gone
//! engine's, or at exit any of this server's), and that are not a registered
//! engine leader. A probe or any other direct child of the server
//! never carries the marker, so its exit code is never taken. An engine that
//! scrubs its environment for its children is a documented limit.
//!
//! Linux only (`PR_SET_CHILD_SUBREAPER`, `/proc/<pid>/environ`); elsewhere
//! [`adopt_orphans`] and the sweep do nothing, and say so here.

use std::io;

/// The environment variable that marks an engine tree's processes.
pub const ENGINE_MARKER_VAR: &str = "FLOWTILLA_ENGINE";

/// The spawns this server has made, numbering each engine instance.
static NEXT_ENGINE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// This server's marker prefix, `<server pid>:`: every engine instance's
/// marker starts with it, so two servers on one host never reap each other's
/// engine trees, and the exit sweep reaps everything carrying it.
#[must_use]
pub fn server_marker_prefix() -> String {
    format!("{}:", std::process::id())
}

/// A new engine instance's marker, `<server pid>:<spawn number>`, unique for
/// this server's life. The marker names the INSTANCE, not just the server: a
/// live engine may orphan its own workers on purpose (a launcher that
/// double-forks and exits), and they reparent to the server while that engine
/// still serves. The sweep at one engine's end reaps only orphans carrying
/// THAT engine's marker; the periodic sweep only those whose engine is gone;
/// the exit sweep everything carrying [`server_marker_prefix`].
#[must_use]
pub fn next_engine_marker() -> String {
    let n = NEXT_ENGINE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    format!("{}{n}", server_marker_prefix())
}

/// Make this process the child subreaper: an orphaned descendant reparents to
/// it rather than to init (`prctl(PR_SET_CHILD_SUBREAPER)`). Call once at
/// start, before any engine is spawned. Elsewhere than Linux: a no-op.
///
/// # Errors
/// The `prctl` failed.
pub fn adopt_orphans() -> io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        rustix::process::set_child_subreaper(Some(rustix::process::getpid()))?;
    }
    Ok(())
}
