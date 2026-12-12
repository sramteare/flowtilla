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
//! environment carries the marker the sweep is for (one engine's, an ended
//! engine's - a marker [`note_engine_ended`] recorded at its leader's reap -
//! or at exit any of this server's), and that are not a registered engine
//! leader. A probe or any other direct child of the server never carries the
//! marker, so its exit code is never taken. An engine that scrubs its
//! environment for its children is a documented limit.
//!
//! Linux only (`PR_SET_CHILD_SUBREAPER`, `/proc/<pid>/environ`); elsewhere
//! [`adopt_orphans`] and the sweep do nothing, and say so here.

use std::collections::HashSet;
use std::io;
#[cfg(target_os = "linux")]
use std::sync::atomic::AtomicU32;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

#[cfg(target_os = "linux")]
use std::fs;
#[cfg(target_os = "linux")]
use std::path::Path;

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

/// The bound of the ended set: 1024 entries, the OLDEST out (review H1).
/// The set is a ring of [`ENDED_CAP`] slots, one per residue of the spawn
/// number: a slot holds the number+1 of the engine that last ENDED at its
/// residue, and the next engine at that residue (1024 spawns later)
/// OVERWRITES it - the oldest entry out. The eviction is conservative: an
/// evicted engine's marker reads "not ended" (its orphans are spared by
/// `Gone`, never killed by a stale end), and a server that has spawned more
/// engines than the cap has long since swept the oldest ones' orphans - an
/// orphan left behind by an evicted engine belongs to the exit sweep
/// ([`Scope::All`]), never to a leader's wait to steal.
const ENDED_CAP: usize = 1024;

/// The ended set, lock-free (the workspace bans locks, plan §7.4): one
/// atomic slot per residue of the spawn number, each holding `number + 1` of
/// the engine that last ended at that residue. `0` is "never ended": no
/// engine number is 0, so no live engine's residue ever reads ended.
static ENDED_SLOTS: [AtomicU64; ENDED_CAP] = [const { AtomicU64::new(0) }; ENDED_CAP];

/// The spawn number of `marker`: the value after this server's prefix. `None`
/// when the marker is not this server's instance marker - a marker the ended
/// set cannot name is never ended, and never Gone.
fn ended_marker_number(marker: &str) -> Option<u64> {
    marker.strip_prefix(&server_marker_prefix())?.parse().ok()
}

/// The ended slot of engine number `n`: one per residue of `n`, so the set
/// is bounded at [`ENDED_CAP`] entries without a lock.
fn ended_slot(n: u64) -> &'static AtomicU64 {
    let cap = u64::try_from(ENDED_CAP).unwrap_or(1);
    let index = usize::try_from(n % cap).unwrap_or(0);
    &ENDED_SLOTS[index]
}

/// True when engine number `n` has ENDED: its residue's slot still holds its
/// own number+1. A later engine at the same residue overwrites the slot, and
/// the older engine then reads "not ended" - the conservative direction: an
/// orphan of an evicted engine is spared by `Gone`, never killed by a stale
/// end (the exit sweep still ends it).
fn engine_ended(n: u64) -> bool {
    ended_slot(n).load(Ordering::Acquire) == n.wrapping_add(1)
}

/// Record that the engine carrying `marker` has ENDED: its leader's reap
/// answered a status ([`Supervised::reap`](crate::process::spawn::Supervised::reap)),
/// or its handle's bounded reap did
/// (`Supervised::drop`). [`Scope::Gone`] ends ONLY the orphans of such
/// engines (review H1): a marker never noted ended is never Gone, so the
/// spawn-to-register window of a new engine is never swept, and a leader
/// whose environment cannot be read is spared rather than guessed at. A
/// marker that is not this server's instance marker is ignored: the ended
/// set names spawn numbers, and nothing else.
pub fn note_engine_ended(marker: &str) {
    let Some(n) = ended_marker_number(marker) else {
        return;
    };
    ended_slot(n).store(n.wrapping_add(1), Ordering::Release);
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
    /// whose engine has ENDED - its marker is in the ended set
    /// ([`note_engine_ended`], recorded when its leader's reap completes). A
    /// marker never noted ended is never Gone: an engine still being spawned
    /// (the fork precedes the registration), or a registered leader, is not a
    /// gone engine.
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
/// whose engine has ENDED ([`note_engine_ended`]): the marker's slot in the
/// ended set still holds its number. A marker never noted ended is never
/// Gone, not even one that is in no leader list (review H1: absence from
/// `live_leaders` is not gone-ness - the spawn-to-register window of a new
/// engine would be swept otherwise).
fn scope_matches(marker: &str, scope: &Scope, prefix: &str) -> bool {
    match scope {
        Scope::Engine(wanted) => marker == wanted,
        Scope::All => marker.starts_with(prefix),
        Scope::Gone => ended_marker_number(marker).is_some_and(engine_ended),
    }
}

/// End the orphaned engine-tree processes `scope` is for: every direct child
/// of this server whose environment carries a marker in scope and that is not
/// a registered engine leader. Each is pinned (a pidfd), confirmed (its start
/// time), signalled `KILL` through the descriptor, and reaped on its pid
/// alone, never `waitpid(-1)` and never `P_ALL`, so a `Supervised` leader's
/// own wait is never taken. A `KILL` that does not land within the bound is
/// remembered for the next sweep. A sweep whose leaders cannot be read -
/// [`registry::live_leaders`] failed - ends NOTHING, for every scope (review
/// H1): a sweep that cannot tell leaders apart must not run. Elsewhere than
/// Linux: a no-op that ends nothing, as [`adopt_orphans`] is.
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

/// What one [`reap_killed`] answered (review M1): a three-way answer, so a
/// pid that is NOT OURS is never confused with a reap that merely ran out of
/// bound.
#[cfg(target_os = "linux")]
#[derive(Debug, PartialEq, Eq)]
enum ReapOutcome {
    /// The `waitid` answered the exit: reaped here.
    Reaped,
    /// The pid is no longer this server's child to reap (`ECHILD`): reaped
    /// elsewhere, or never ours. NEVER remembered - the kernel may hand the
    /// number to a new child of the server (a new engine leader that has
    /// just exited), and a blind retry would reap it and steal its exit
    /// status.
    NotOurs,
    /// The bound passed with the `KILL` still landing: a process wedged in
    /// an uninterruptible sleep. The only answer that is remembered, and it
    /// is remembered WITH ITS START TIME (review M1).
    Timeout,
}

/// Pids a sweep signalled but could not reap within the bound: a process
/// wedged in an uninterruptible sleep outlives the `KILL` for now, and its
/// `/proc` entry goes unreadable (a zombie's cannot be read) before the wait
/// lands, so the next scan cannot find it by marker again. Each is remembered
/// WITH THE START TIME the scan read (review M1): the pid alone is a number
/// the kernel may hand to a new child of the server, and [`retry_pending`]
/// retries only while the start time proves the number is still this process.
/// A full set is not remembered: a sweep that wedges more than
/// [`PENDING_CAP`] processes at once has larger problems. The pairs are
/// lock-free (the workspace bans locks, plan §7.4): the pid slot and its
/// start slot are paired by index, `0` is "empty".
#[cfg(target_os = "linux")]
static PENDING_PID: [AtomicU32; PENDING_CAP] = [const { AtomicU32::new(0) }; PENDING_CAP];
/// The start times of [`PENDING_PID`]'s slots, paired by index. The start is
/// stored BEFORE the pid CASes in, so a retry that sees the pid (an Acquire
/// load) always sees the start stored before it.
#[cfg(target_os = "linux")]
static PENDING_START: [AtomicU64; PENDING_CAP] = [const { AtomicU64::new(0) }; PENDING_CAP];

/// Remember `pid` WITH ITS START TIME for the next sweep's
/// [`retry_pending`] (review M1): the number alone is never remembered, so a
/// retry can prove the process behind it is still the one the scan read. A
/// full set remembers nothing.
#[cfg(target_os = "linux")]
fn remember_for_reap(pid: u32, starttime: u64) {
    for (pid_slot, start_slot) in PENDING_PID.iter().zip(&PENDING_START) {
        if pid_slot.load(Ordering::Acquire) == 0 {
            // The start first: a retry that sees the pid always sees the
            // start stored before it.
            start_slot.store(starttime, Ordering::Release);
            if pid_slot
                .compare_exchange(0, pid, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return;
            }
        }
    }
}

/// Forget one remembered pid: reaped here, gone from the process table, or a
/// stranger wearing the number.
#[cfg(target_os = "linux")]
fn forget_reap(pid: u32) {
    for pid_slot in &PENDING_PID {
        if pid_slot.load(Ordering::Acquire) == pid {
            pid_slot
                .compare_exchange(pid, 0, Ordering::AcqRel, Ordering::Acquire)
                .ok();
        }
    }
}

/// Retry the reaps a previous sweep could not land: a remembered pid whose
/// start time still matches is retried (a zombie's `/proc` stat stays
/// readable), and a pid whose number the kernel has since handed to a
/// stranger - or whose `/proc` entry is gone - is forgotten, never retried
/// blind (review M1). No lock exists here: every read and `waitid` runs
/// without one.
#[cfg(target_os = "linux")]
fn retry_pending() {
    for index in 0..PENDING_CAP {
        let pid = PENDING_PID[index].load(Ordering::Acquire);
        if pid == 0 {
            continue;
        }
        let starttime = PENDING_START[index].load(Ordering::Acquire);
        let same = read_stat_line(pid)
            .and_then(|stat| tree::parse_identity(&stat))
            .is_some_and(|(now, _)| now == starttime);
        if !same {
            forget_reap(pid);
            continue;
        }
        match reap_killed(pid, PENDING_BOUND) {
            // Only a bound that expired keeps the memory; a reap that
            // landed - or a pid that turned out not to be ours - ends it.
            ReapOutcome::Timeout => {}
            ReapOutcome::Reaped | ReapOutcome::NotOurs => forget_reap(pid),
        }
    }
}

/// The Linux body of [`sweep`]: the leaders come from the registry, and the
/// body is [`sweep_with_leaders`] - a test injects `None` there (review H1's
/// second half).
#[cfg(target_os = "linux")]
fn sweep_linux(scope: &Scope) -> SweepReport {
    sweep_with_leaders(scope, registry::live_leaders())
}

/// The body of [`sweep_linux`] with the leaders injected: `None` - the
/// registry ask failed - ends NOTHING, for EVERY scope (review H1). "No
/// leaders" is not an answer to "who are the leaders?": a sweep that cannot
/// tell a registered leader from a stranger would reap a leader's wait out
/// from under its `Supervised`, so it does not run at all.
#[cfg(target_os = "linux")]
fn sweep_with_leaders(scope: &Scope, leaders: Option<Vec<u32>>) -> SweepReport {
    let self_pid = std::process::id();
    let prefix = server_marker_prefix();
    let Some(live) = leaders else {
        return SweepReport::default();
    };
    // The registered engine leaders: never orphans. They belong to their
    // `Supervised`, which waits for them, and a sweep that reaped one would
    // steal that wait.
    let leaders: HashSet<u32> = live.into_iter().collect();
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
        if !scope_matches(&marker, scope, &prefix) {
            continue;
        }
        end_orphan(pid, starttime, &mut report);
    }
    report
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
/// for the next sweep - with its start time (review M1); a pid that is not
/// this server's child to reap is never remembered.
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
    remember_unless_reaped(pid, starttime, report);
}

/// The tail of [`end_orphan`]'s kill: the reap of the signalled pid and the
/// memory of it (review M1). Only a bound that expired is remembered, WITH
/// THE START TIME that proves the pid; [`ReapOutcome::NotOurs`] - the pid was
/// never this server's child to reap - is never remembered: a stranger
/// wearing its number would be retried blind, and a new child of the server
/// (a new engine leader that has just exited) is exactly what the number can
/// have become.
#[cfg(target_os = "linux")]
fn remember_unless_reaped(pid: u32, starttime: u64, report: &mut SweepReport) {
    match reap_killed(pid, REAP_BOUND) {
        ReapOutcome::Reaped => report.reaped.push(pid),
        ReapOutcome::NotOurs => {}
        ReapOutcome::Timeout => {
            remember_for_reap(pid, starttime);
            report.pending.push(pid);
        }
    }
}

/// Reap one signalled pid: `waitid` on the pid alone (`P_PID`, `EXITED |
/// NOHANG`), retried within `bound`. Never `waitpid(-1)`, never `P_ALL` - the
/// sweep reaps only the pids it signalled, and a `Supervised` leader's own wait
/// is never taken. The answer is three-way ([`ReapOutcome`], review M1): only
/// [`ReapOutcome::Timeout`] is remembered by the caller; `ECHILD` - the pid is
/// no longer this server's child to reap - answers [`ReapOutcome::NotOurs`] and
/// is left unremembered.
#[cfg(target_os = "linux")]
fn reap_killed(pid: u32, bound: Duration) -> ReapOutcome {
    let Some(target) = i32::try_from(pid).ok().and_then(Pid::from_raw) else {
        return ReapOutcome::NotOurs;
    };
    let until = Instant::now() + bound;
    loop {
        match waitid(WaitId::Pid(target), WaitIdOptions::EXITED | WaitIdOptions::NOHANG) {
            Ok(Some(_)) => return ReapOutcome::Reaped,
            // No longer this server's child to reap - reaped elsewhere or
            // never ours: stop, and leave it unremembered (review M1).
            Err(errno) if errno == Errno::CHILD => return ReapOutcome::NotOurs,
            // Not a zombie yet (the `KILL` is still landing) or a read that
            // merely failed: retry within the bound.
            _ => {
                if Instant::now() >= until {
                    return ReapOutcome::Timeout;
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
        assert!(scope_matches(&one, &Scope::Engine(one.clone()), &prefix));
        assert!(
            !scope_matches(&twelve, &Scope::Engine(one.clone()), &prefix),
            "<pid>:1 must not match <pid>:12: the engine scope is exact, not a prefix"
        );
        assert!(
            !scope_matches(&ten, &Scope::Engine(one.clone()), &prefix),
            "<pid>:1 must not match <pid>:10"
        );
        assert!(
            scope_matches(&twelve, &Scope::All, &prefix),
            "All matches any marker under the prefix"
        );
        assert!(
            !scope_matches("9999:1", &Scope::All, &prefix),
            "All matches only this server's prefix, never another server's"
        );
        assert!(
            !scope_matches(&twelve, &Scope::Gone, &prefix),
            "a marker never noted ended is never Gone: absence from the leader list is not gone-ness (review H1)"
        );
    }

    /// Review H1: `Gone` matches ONLY the markers noted ended. A marker under
    /// the prefix that has never been noted ended is NOT Gone - an engine
    /// between its fork and its registration is not a gone engine - and after
    /// [`note_engine_ended`] it is. The plant "Gone matches 'not in live
    /// leaders' again instead of the ended set" fails this.
    #[test]
    fn gone_never_matches_a_marker_not_noted_ended() {
        let prefix = server_marker_prefix();
        let marker = format!("{prefix}999999");
        assert!(
            !scope_matches(&marker, &Scope::Gone, &prefix),
            "a marker never noted ended is never Gone: the fork-to-registration window is not a gone engine"
        );
        note_engine_ended(&marker);
        assert!(
            scope_matches(&marker, &Scope::Gone, &prefix),
            "an ended engine's marker is Gone"
        );
    }

    /// Review M1: a pid that is NOT OURS is never remembered. The reap path
    /// runs on pid 1 - a process this test has no claim on, and `waitid`
    /// never signals: `ECHILD` answers [`ReapOutcome::NotOurs`], nothing is
    /// remembered, and the report stays clear. The plant "`reap_killed` maps
    /// `ECHILD` to `Timeout`" fails this: pid 1 is remembered, and a later
    /// retry reaps a stranger wearing its number.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_pid_that_is_not_ours_is_not_remembered() {
        let mut report = SweepReport::default();
        remember_unless_reaped(1, 0, &mut report);
        assert!(
            report.killed.is_empty() && report.reaped.is_empty() && report.pending.is_empty(),
            "the reap path on a pid that is not ours ends nothing: {report:?}"
        );
        let remembered: Vec<u32> = PENDING_PID
            .iter()
            .map(|slot| slot.load(Ordering::Acquire))
            .filter(|pid| *pid != 0)
            .collect();
        assert!(
            remembered.is_empty(),
            "a pid that is not ours to reap is never remembered (review M1): {remembered:?}"
        );
    }

    /// Review H1's second half: a sweep whose `live_leaders` ask failed -
    /// `None` - cannot tell a registered leader from a stranger, and ends
    /// NOTHING, for every scope. The test hands the internal sweep a marked
    /// direct child and `None`: the report stays empty and the child stands.
    /// The plant "a sweep runs when `live_leaders` is `None`" fails this: the
    /// sweep runs, ends the marked child, and the report answers it.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_sweep_that_cannot_tell_leaders_apart_ends_nothing() {
        let marker = next_engine_marker();
        // The marked direct child: a plain `sleep` carrying this engine's
        // marker - the sweep's own find (parent is this process, the marker
        // in its environment). A sweep that runs would end it.
        let mut child = match Command::new("sleep").arg("300").env(ENGINE_MARKER_VAR, &marker).spawn() {
            Ok(child) => child,
            Err(e) => panic!("the marked child spawns: {e}"),
        };
        let report = sweep_with_leaders(&Scope::Engine(marker), None);
        assert!(
            report.is_clear() && report.reaped.is_empty() && report.pending.is_empty(),
            "a sweep whose live_leaders ask failed ends nothing, yet it answered {report:?}"
        );
        assert!(
            matches!(child.try_wait(), Ok(None)),
            "the marked child stands while the sweep ends nothing: a sweep that cannot tell leaders apart must not run"
        );
        // The child stands and is this test's to end.
        let _ = child.kill();
        let _ = child.wait();
    }

    /// Reap `pid` - a child of this test process - with a blocking `waitid`
    /// on that pid alone, so the engine's own reap then finds it no longer
    /// its child (`ECHILD`) and answers `Err`.
    #[cfg(target_os = "linux")]
    fn steal_exit(pid: u32) {
        let Some(target) = i32::try_from(pid).ok().and_then(Pid::from_raw) else {
            panic!("the leader's pid {pid} fits a Pid");
        };
        match waitid(WaitId::Pid(target), WaitIdOptions::EXITED) {
            Ok(Some(_)) => {}
            other => panic!("the test reaps the leader itself: {other:?}"),
        }
    }

    /// An engine whose leader runs `exit 0`, spawned through the real spawn
    /// path, and the log folder to remove after it.
    #[cfg(target_os = "linux")]
    fn exiting_engine(name: &str) -> (crate::process::spawn::Supervised, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(format!("reaper-{name}-{}", std::process::id()));
        let req = crate::process::spawn::SpawnRequest::new(
            vec!["sh".into(), "-c".into(), "exit 0".into()],
            dir.clone(),
            format!("{name}.log"),
        );
        match crate::process::spawn::spawn(&req) {
            Ok(engine) => (engine, dir),
            Err(e) => panic!("the engine spawns: {e}"),
        }
    }

    /// Review on f95c11f: a `reap()` that answers `Err` - the leader is no
    /// longer the handle's child - still notes the engine ENDED, so `Gone`
    /// may end its tree's orphans. The plant "no note in `reap()`'s `Err`
    /// branch" fails this.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_reap_that_errs_still_notes_the_engine_ended() {
        let (mut engine, dir) = exiting_engine("reap-err");
        let marker = engine.marker().to_owned();
        let prefix = server_marker_prefix();
        assert!(
            !scope_matches(&marker, &Scope::Gone, &prefix),
            "a fresh engine's marker is not Gone before its end"
        );
        steal_exit(engine.pid());
        let answer = engine.reap();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            answer.is_err(),
            "a reap whose leader is no longer its child answers Err: {answer:?}"
        );
        assert!(
            scope_matches(&marker, &Scope::Gone, &prefix),
            "a reap that answered Err notes the engine ended: its marker is Gone"
        );
    }

    /// Review on f95c11f: a `Drop` whose bounded reap answers `Err` - the
    /// leader is no longer the handle's child - still notes the engine
    /// ENDED. The plant "no note on `Drop`'s `Err` exit" fails this. (The
    /// timeout exit has no test: it needs a leader that outlives `KILL` for
    /// more than the 1 s bound, a process in uninterruptible sleep.)
    #[cfg(target_os = "linux")]
    #[test]
    fn a_drop_whose_reap_errs_still_notes_the_engine_ended() {
        let (engine, dir) = exiting_engine("drop-err");
        let marker = engine.marker().to_owned();
        let prefix = server_marker_prefix();
        steal_exit(engine.pid());
        drop(engine);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            scope_matches(&marker, &Scope::Gone, &prefix),
            "a drop whose reap answered Err notes the engine ended: its marker is Gone"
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
        // The sweep ends it and leaves the probe. Relies on nextest's process-per-test: the sweep is this test process's, and `Scope::Engine` with the marker it spawned can only end its own orphan.
        let report = sweep(&Scope::Engine(marker));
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
