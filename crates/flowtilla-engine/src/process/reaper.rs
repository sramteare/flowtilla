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

use std::collections::HashSet;
use std::io;
use std::time::{Duration, Instant};

#[cfg(target_os = "linux")]
use std::fs;
#[cfg(target_os = "linux")]
use std::path::Path;
#[cfg(target_os = "linux")]
use std::sync::atomic::{AtomicU32, Ordering};

#[cfg(target_os = "linux")]
use rustix::io::Errno;
#[cfg(target_os = "linux")]
use rustix::process::{waitid, Pid, Signal, WaitId, WaitIdOptions};

#[cfg(target_os = "linux")]
use crate::process::{registry, signal, tree};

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

/// Whose orphans a sweep ends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Scope {
    /// One engine's orphans: exactly this instance marker, never a prefix -
    /// `<pid>:1` is `<pid>:1` and not `<pid>:12`, the two spawn numbers the
    /// integrator's review names (a `starts_with` here reaps a live engine's
    /// worker for another engine's end).
    Engine(String),
    /// The gone engines' orphans: any marker under [`server_marker_prefix`]
    /// whose engine is no longer a registered leader.
    Gone,
    /// At exit: every orphan carrying [`server_marker_prefix`].
    All,
}

/// What one sweep did.
#[derive(Debug, Default)]
pub struct SweepReport {
    /// The pids the sweep signalled `KILL`, each through a pidfd it pinned and
    /// a start time it confirmed.
    pub killed: Vec<u32>,
    /// The pids the sweep reaped: its own `waitid` answered their exit.
    pub reaped: Vec<u32>,
    /// The pids the sweep signalled but could not reap within the bound: a
    /// process wedged in an uninterruptible sleep. They are remembered
    /// ([`remember_for_reap`]) and the next sweep retries them.
    pub pending: Vec<u32>,
}

impl SweepReport {
    /// True when the sweep signalled nothing: no orphan of the scope was left
    /// for it to end.
    #[must_use]
    pub fn is_clear(&self) -> bool {
        self.killed.is_empty()
    }

    /// Fold one sweep's answer into another's, as [`sweep_until_clear`]
    /// accumulates its passes.
    fn absorb(&mut self, other: SweepReport) {
        self.killed.extend(other.killed);
        self.reaped.extend(other.reaped);
        self.pending.extend(other.pending);
    }
}

/// True when `marker` is an orphan `scope` is for. [`Scope::Engine`] matches
/// the instance marker EXACTLY - the whole value up to the NUL, never a
/// prefix: `<pid>:1` is `<pid>:1` and not `<pid>:12` or `<pid>:10`, the spawn
/// numbers the integrator's review names, and the prefix check a `starts_with`
/// would pass is the one this must never make. [`Scope::All`] matches any
/// marker under `prefix`. [`Scope::Gone`] matches any marker under `prefix`
/// that is not in `live` - the markers of the engines still registered.
fn scope_matches(marker: &str, scope: &Scope, prefix: &str, live: &HashSet<String>) -> bool {
    match scope {
        Scope::Engine(wanted) => marker == wanted,
        Scope::All => marker.starts_with(prefix),
        Scope::Gone => marker.starts_with(prefix) && !live.contains(marker),
    }
}

/// End the orphaned engine-tree processes `scope` is for: every direct child
/// of this server whose environment carries a marker in scope and that is not
/// a registered engine leader. Each is pinned (a pidfd), confirmed (its start
/// time), signalled `KILL` through the descriptor, and reaped on its pid
/// alone, never `waitpid(-1)` and never `P_ALL`, so a `Supervised` leader's
/// own wait is never taken. A `KILL` that does not land within the bound is
/// remembered for the next sweep. Elsewhere than Linux: a no-op that ends
/// nothing, as [`adopt_orphans`] is.
#[must_use]
pub fn sweep(scope: &Scope) -> SweepReport {
    #[cfg(target_os = "linux")]
    let report = sweep_linux(scope);
    #[cfg(not(target_os = "linux"))]
    let report = {
        let _ = scope;
        SweepReport::default()
    };
    report
}

/// Sweep until an entire pass ends nothing new, or `bound` passes. The exit
/// sweep runs this: reaping a birther reparents its grandchildren to this
/// server for the next pass, and the passes run until a whole scan finds the
/// tree clear.
#[must_use]
pub fn sweep_until_clear(scope: &Scope, bound: Duration) -> SweepReport {
    let until = Instant::now() + bound;
    let mut report = SweepReport::default();
    loop {
        let pass = sweep(scope);
        let progress = !pass.is_clear();
        report.absorb(pass);
        if !progress || Instant::now() >= until {
            break;
        }
        std::thread::sleep(REAPARENT_PAUSE);
    }
    report
}

/// The pause between two passes of [`sweep_until_clear`]: a birther reaped in
/// one pass reparents its grandchildren to this server for the next.
const REAPARENT_PAUSE: Duration = Duration::from_millis(20);

/// The bound one orphan's reap waits: a `KILL`ed sleeper is a zombie within a
/// millisecond, and a process wedged in an uninterruptible sleep past this is
/// remembered, not waited for.
#[cfg(target_os = "linux")]
const REAP_BOUND: Duration = Duration::from_millis(100);
/// The step between two `waitid` polls of one orphan's reap.
#[cfg(target_os = "linux")]
const REAP_POLL: Duration = Duration::from_millis(2);
/// The bound [`retry_pending`] gives one remembered pid.
#[cfg(target_os = "linux")]
const PENDING_BOUND: Duration = Duration::from_millis(10);
/// How many un-reaped pids are remembered between sweeps. A full set is
/// reported, not silently dropped: a sweep that wedges more than this many
/// processes at once has larger problems.
#[cfg(target_os = "linux")]
const PENDING_CAP: usize = 64;

/// Pids a sweep signalled but could not reap: a process wedged in an
/// uninterruptible sleep outlives the `KILL` for now, and its `/proc` entry
/// goes unreadable (a zombie's cannot be read) before the wait lands, so the
/// next scan cannot find it by marker again. These are remembered until reaped.
#[cfg(target_os = "linux")]
static PENDING_REAP: [AtomicU32; PENDING_CAP] = [const { AtomicU32::new(0) }; PENDING_CAP];

/// Remember `pid` for the next sweep's [`retry_pending`].
#[cfg(target_os = "linux")]
fn remember_for_reap(pid: u32) {
    for slot in &PENDING_REAP {
        if slot.load(Ordering::Acquire) == 0
            && slot
                .compare_exchange(0, pid, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            return;
        }
    }
}

/// Retry the reaps a previous sweep could not land: a remembered pid whose
/// process has since died is reaped here and forgotten.
#[cfg(target_os = "linux")]
fn retry_pending() {
    for slot in &PENDING_REAP {
        let pid = slot.load(Ordering::Acquire);
        if pid == 0 {
            continue;
        }
        if reap_killed(pid, PENDING_BOUND) {
            slot.compare_exchange(pid, 0, Ordering::AcqRel, Ordering::Acquire).ok();
        }
    }
}

/// The Linux body of [`sweep`].
#[cfg(target_os = "linux")]
fn sweep_linux(scope: &Scope) -> SweepReport {
    let self_pid = std::process::id();
    let prefix = server_marker_prefix();
    // The registered engine leaders: never orphans. They belong to their
    // `Supervised`, which waits for them, and a sweep that reaped one would
    // steal that wait.
    let leaders: HashSet<u32> = registry::live_leaders().into_iter().collect();
    // The live engine markers, for `Gone` only: the markers of the registered
    // leaders, read from their environment. A leader whose environment cannot
    // be read leaves liveness unknown, and `Gone` waits rather than risk the
    // one thing it must never do - reap a live engine's worker.
    let live = if matches!(scope, Scope::Gone) {
        match live_engine_markers(&leaders) {
            Some(markers) => markers,
            None => return SweepReport::default(),
        }
    } else {
        HashSet::new()
    };
    // The pids a previous sweep signalled but could not reap.
    retry_pending();
    let mut report = SweepReport::default();
    let Ok(entries) = fs::read_dir("/proc") else {
        return report;
    };
    for entry in entries.flatten() {
        let Ok(pid) = entry.file_name().to_string_lossy().parse::<u32>() else {
            continue;
        };
        if pid == self_pid || leaders.contains(&pid) {
            continue;
        }
        // The stat line gives the parent and the start time in one read: the
        // parent decides whether this is this server's orphan, and the start
        // time confirms the pid is still this process when the pidfd is opened.
        let Some(stat) = read_stat_line(pid) else {
            continue;
        };
        let Some((_, parent)) = tree::parse_stat(&stat) else {
            continue;
        };
        if parent != self_pid {
            continue;
        }
        let Some((starttime, _)) = tree::parse_identity(&stat) else {
            continue;
        };
        // The marker: a process that carries none is no engine-tree process -
        // a probe or any other direct child - and its exit code is never taken.
        // A zombie's environment cannot be read, so an orphan that died before
        // this sweep saw it alive is left, the documented limit.
        let Some(marker) = read_engine_marker(pid) else {
            continue;
        };
        if !scope_matches(&marker, scope, &prefix, &live) {
            continue;
        }
        end_orphan(pid, starttime, &mut report);
    }
    report
}

/// The markers of the registered leaders, read from their environment: the
/// engines that are still live, so `Gone` spares their orphans. `None` when any
/// leader's environment cannot be read - liveness is unknown, and `Gone` must
/// not guess.
#[cfg(target_os = "linux")]
fn live_engine_markers(leaders: &HashSet<u32>) -> Option<HashSet<String>> {
    let mut markers = HashSet::new();
    for leader in leaders {
        markers.insert(read_engine_marker(*leader)?);
    }
    Some(markers)
}

/// The `FLOWTILLA_ENGINE` marker in `pid`'s environment, `None` when it carries
/// none or the environment cannot be read. A zombie's cannot be read - the
/// kernel refuses - and an orphan that died before the sweep saw it alive is
/// left, the documented limit.
#[cfg(target_os = "linux")]
fn read_engine_marker(pid: u32) -> Option<String> {
    let raw = fs::read(Path::new("/proc").join(pid.to_string()).join("environ")).ok()?;
    let want = ENGINE_MARKER_VAR.as_bytes();
    for entry in raw.split(|byte| *byte == 0) {
        let Some(eq) = entry.iter().position(|byte| *byte == b'=') else {
            continue;
        };
        if &entry[..eq] == want {
            if let Ok(text) = std::str::from_utf8(&entry[eq + 1..]) {
                return Some(text.to_owned());
            }
        }
    }
    None
}

/// One process's `/proc/<pid>/stat` line, `None` when it is gone or the read
/// fails.
#[cfg(target_os = "linux")]
fn read_stat_line(pid: u32) -> Option<String> {
    fs::read_to_string(Path::new("/proc").join(pid.to_string()).join("stat")).ok()
}

/// End one marked orphan: pin it, confirm the start time the scan read, `KILL`
/// it through the descriptor, and reap it on its pid alone. A pid the kernel
/// recycled between the scan and the pin - a stranger wearing the number - is
/// left, and a `KILL` that does not land within [`REAP_BOUND`] is remembered
/// for the next sweep.
#[cfg(target_os = "linux")]
fn end_orphan(pid: u32, starttime: u64, report: &mut SweepReport) {
    // The descriptor first: it pins the process, so the number cannot be
    // recycled between the check below and the signal - the same rule the
    // stop ladder's startup kill follows (review M1).
    let Ok(Some(pidfd)) = signal::open_target(pid) else {
        return;
    };
    // The confirmation: the pid is still the process the scan read, so the
    // signal goes to it and not to a stranger.
    let confirmed = read_stat_line(pid)
        .and_then(|stat| tree::parse_identity(&stat))
        .is_some_and(|(now, _)| now == starttime);
    if !confirmed {
        return;
    }
    if signal::to_pidfd(&pidfd, Signal::KILL).is_err() {
        return;
    }
    report.killed.push(pid);
    if reap_killed(pid, REAP_BOUND) {
        report.reaped.push(pid);
    } else {
        remember_for_reap(pid);
        report.pending.push(pid);
    }
}

/// Reap one signalled pid: `waitid` on the pid alone (`P_PID`, `EXITED |
/// NOHANG`), retried within `bound`. Never `waitpid(-1)`, never `P_ALL` - the
/// sweep reaps only the pids it signalled, and a `Supervised` leader's own wait
/// is never taken. `false` when the bound passes or the pid is no longer this
/// server's child to reap: the caller remembers it.
#[cfg(target_os = "linux")]
fn reap_killed(pid: u32, bound: Duration) -> bool {
    let Some(target) = i32::try_from(pid).ok().and_then(Pid::from_raw) else {
        return false;
    };
    let until = Instant::now() + bound;
    loop {
        match waitid(WaitId::Pid(target), WaitIdOptions::EXITED | WaitIdOptions::NOHANG) {
            Ok(Some(_)) => return true,
            // No longer this server's child to reap - reaped elsewhere or never
            // ours: stop, and let the caller remember it.
            Err(errno) if errno == Errno::CHILD => return false,
            // Not a zombie yet (the `KILL` is still landing) or a read that
            // merely failed: retry within the bound.
            _ => {
                if Instant::now() >= until {
                    return false;
                }
                std::thread::sleep(REAP_POLL);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_os = "linux")]
    use std::os::unix::process::ExitStatusExt;
    use std::process::Command;

    /// The integrator's review, pinned: [`Scope::Engine`] matches the instance
    /// marker EXACTLY, never a prefix. Spawn numbers 1 and 12 (and 10) are the
    /// case a `starts_with` gets wrong - `<pid>:1` is not `<pid>:12`.
    #[test]
    fn engine_scope_matches_the_instance_marker_exactly() {
        let prefix = server_marker_prefix();
        let one = format!("{prefix}1");
        let twelve = format!("{prefix}12");
        let ten = format!("{prefix}10");
        let none = HashSet::new();
        assert!(scope_matches(&one, &Scope::Engine(one.clone()), &prefix, &none));
        assert!(
            !scope_matches(&twelve, &Scope::Engine(one.clone()), &prefix, &none),
            "<pid>:1 must not match <pid>:12: the engine scope is exact, not a prefix"
        );
        assert!(
            !scope_matches(&ten, &Scope::Engine(one.clone()), &prefix, &none),
            "<pid>:1 must not match <pid>:10"
        );
        assert!(
            scope_matches(&twelve, &Scope::All, &prefix, &none),
            "All matches any marker under the prefix"
        );
        assert!(
            !scope_matches("9999:1", &Scope::All, &prefix, &none),
            "All matches only this server's prefix, never another server's"
        );
        assert!(
            scope_matches(&twelve, &Scope::Gone, &prefix, &none),
            "Gone matches a marker under the prefix that is not live"
        );
        let mut live = HashSet::new();
        live.insert(twelve.clone());
        assert!(
            !scope_matches(&twelve, &Scope::Gone, &prefix, &live),
            "a live engine's marker is not gone"
        );
    }

    /// The probe is untouched: the sweep ends the marked orphan and leaves the
    /// unmarked probe - its pid, its exit code, all of it - alone. This test
    /// process is the subreaper, so the orphan reparents to it and the sweep
    /// (whose parent is this server) finds it; the plain `sleep` carries no
    /// marker, so no scope ends it and its own `wait` still answers. A sweep
    /// that ignored the marker - killing every direct child that is not a
    /// leader - would reap the probe, and this test would see its `wait` answer
    /// `ECHILD`.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_sweep_reaps_the_marked_orphan_and_leaves_the_unmarked_probe() {
        if let Err(e) = adopt_orphans() {
            panic!("this test process becomes the child subreaper: {e}");
        }
        let self_pid = std::process::id();
        // The probe: a plain child, no marker.
        let mut probe = match Command::new("sleep").arg("30").spawn() {
            Ok(child) => child,
            Err(e) => panic!("the probe spawns: {e}"),
        };
        // The orphan: a marked `sleep` backgrounded by an `sh` that exits at
        // once, so the `sleep` reparents to this process. Its argv carries a
        // tag unique to this run.
        let marker = next_engine_marker();
        let tag = format!("600.9{:06}", self_pid % 1_000_000);
        let mut sh = match Command::new("sh")
            .arg("-c")
            .arg(format!("sleep {tag} & exit 0"))
            .env(ENGINE_MARKER_VAR, &marker)
            .spawn()
        {
            Ok(child) => child,
            Err(e) => panic!("the orphan's sh spawns: {e}"),
        };
        if let Err(e) = sh.wait() {
            panic!("the sh exits, orphaning the marked sleep: {e}");
        }
        // The premise: the orphan reparented to this process and is findable.
        let Some(orphan) = wait_for_reparented(self_pid, &tag) else {
            panic!("the marked orphan reparents to this process");
        };
        // The sweep ends it and leaves the probe.
        let report = sweep(&Scope::All);
        assert!(
            report.killed.contains(&orphan),
            "the sweep ends the marked orphan: {report:?}"
        );
        // The orphan is reaped: no live process carries the tag any more.
        let until = Instant::now() + Duration::from_secs(5);
        while find_with_tag(&tag).is_some() {
            assert!(Instant::now() < until, "the reaped orphan is gone within 5 s");
            std::thread::sleep(Duration::from_millis(20));
        }
        // The probe is untouched: alive, and its own wait still answers a
        // status - not `ECHILD`, which is what a sweep that reaped it would
        // leave.
        if let Err(e) = probe.kill() {
            panic!("the probe is killed by its own parent: {e}");
        }
        match probe.wait() {
            Ok(status) => assert_eq!(status.signal(), Some(9), "the probe's wait answers its own status"),
            Err(e) => panic!("the probe's wait answers, not ECHILD: {e}"),
        }
    }

    /// The pid of the live process whose argv carries `tag` and whose parent is
    /// `parent`, polled until it appears: the reparenting of an orphan takes a
    /// moment after its `sh` exits.
    #[cfg(target_os = "linux")]
    fn wait_for_reparented(parent: u32, tag: &str) -> Option<u32> {
        let until = Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(pid) = find_with_tag(tag) {
                if let Some(stat) = read_stat_line(pid) {
                    if let Some((_, ppid)) = crate::process::tree::parse_stat(&stat) {
                        if ppid == parent {
                            return Some(pid);
                        }
                    }
                }
            }
            if Instant::now() >= until {
                return None;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// The pid of a live process whose argv carries `tag`, `None` when none is.
    #[cfg(target_os = "linux")]
    fn find_with_tag(tag: &str) -> Option<u32> {
        let entries = fs::read_dir("/proc").ok()?;
        for entry in entries.flatten() {
            let Ok(pid) = entry.file_name().to_string_lossy().parse::<u32>() else {
                continue;
            };
            let Ok(cmdline) = fs::read(format!("/proc/{pid}/cmdline")) else {
                continue;
            };
            if String::from_utf8_lossy(&cmdline).contains(tag) {
                return Some(pid);
            }
        }
        None
    }
}
