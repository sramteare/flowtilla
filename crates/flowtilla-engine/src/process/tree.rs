//! The pid tree: the engine's pid plus every descendant, read from /proc.
//!
//! Python: `Router._own_pids` (`serve/router.py` L277-287) collects the
//! pids of the engines the router started - but only the top ones: Basalt
//! spawns no forked workers, so the Python never needed a tree. `vLLM` and
//! `SGLang` fork VRAM-holding workers, and missing them, the router sees its
//! own children as outside processes and refuses its own cards (plan §6 P1).
//! The /proc reading follows the style of `ProcessEngine.held_mib`
//! (`serve/engine/process.py` L702-711: `/proc/<pid>/status` per engine).
//!
//! A process's children come from `/proc/<pid>/task/<tid>/children` when
//! the kernel has it (`CONFIG_PROC_CHILDREN`). Every task of the process is
//! read and unioned, because children are per-thread and an engine's workers
//! can be forked from any of its threads. When the file is absent, the
//! whole machine is scanned instead: `/proc/*/stat`'s ppid field - field 4
//! after the pid and the comm, which may itself contain spaces and
//! parentheses, so the last `)` anchors the split (`man 5 proc`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::io;
use std::path::Path;
use std::sync::Arc;

use rustix::fd::OwnedFd;
use rustix::io::Errno;
use rustix::process::{pidfd_open, Pid, PidfdFlags};

/// The children of one process from its `children` file: whitespace-
/// separated pids. A token that is not a pid is skipped - the process can
/// disappear between the read and the parse, and a dead pid in the tree is
/// worse than a missing one.
#[must_use]
pub fn parse_children(text: &str) -> Vec<u32> {
    text.split_whitespace().filter_map(|token| token.parse().ok()).collect()
}

/// `(pid, ppid)` from a `/proc/<pid>/stat` line. The comm (field 2) may
/// contain spaces and parentheses, so the parse anchors on the last `)`;
/// after it come the state and the ppid (`man 5 proc`: the stat format,
/// fields 1, 2, 3, 4). A line without the shape answers `None`.
#[must_use]
pub fn parse_stat(text: &str) -> Option<(u32, u32)> {
    let open = text.find('(')?;
    let close = text.rfind(')')?;
    if close < open {
        return None;
    }
    let pid: u32 = text[..open].trim().parse().ok()?;
    let mut fields = text[close + 1..].split_whitespace();
    let _state = fields.next()?;
    let parent: u32 = fields.next()?.parse().ok()?;
    Some((pid, parent))
}

/// `(starttime, pgid)` from a `/proc/<pid>/stat` line: field 5 is the process
/// group id and field 22 the process's start time in clock ticks since boot
/// (`man 5 proc`). Counted after the comm, which may hold spaces and
/// parentheses, so the last `)` anchors: field 3 (the state) is the first
/// field after it, so the pgid is the third and the start time the twentieth.
/// A line without the shape answers `None`.
#[must_use]
pub fn parse_identity(text: &str) -> Option<(u64, u32)> {
    let open = text.find('(')?;
    let close = text.rfind(')')?;
    if close < open {
        return None;
    }
    let mut fields = text[close + 1..].split_whitespace().skip(2);
    let pgid: u32 = fields.next()?.parse().ok()?;
    // Fields 6 to 21 are skipped; field 22 is the start time.
    let starttime: u64 = fields.nth(16)?.parse().ok()?;
    Some((starttime, pgid))
}

/// The state letter of a `/proc/<pid>/stat` line: the field right after the
/// comm, which the last `)` anchors (`man 5 proc`). Lives here, next to the
/// other readers of the same line, so the tree's liveness reading - and the
/// spawn's group scan through it - read the state the one way (review E1).
#[must_use]
fn stat_state(stat: &str) -> Option<char> {
    let close = stat.rfind(')')?;
    stat[close + 1..].split_whitespace().next()?.chars().next()
}

/// True when the process the leader task's `/proc/<pid>/stat` line describes
/// is still alive: the line has the shape and its state is not `Z` - or its
/// state is `Z` and one of the process's tasks is not `Z`. A zombie has
/// already exited - it holds no VRAM and answers no signal - so it is no
/// member the supervisor is still waiting for, and where no init reaps them
/// (a container without one), the group `KILL` at the leader's exit
/// ([`Supervised::reap`](crate::process::spawn::Supervised::reap)) leaves the
/// engine's workers exactly as such zombies (review E1).
///
/// The task states are consulted for a `Z` leader only: every other leader
/// answers for its own process, and a live engine's members pay no extra
/// read.
#[must_use]
fn alive_from(leader_stat: &str, task_states: impl IntoIterator<Item = char>) -> bool {
    let Some(state) = stat_state(leader_stat) else {
        return false;
    };
    state != 'Z' || task_states.into_iter().any(|task_state| task_state != 'Z')
}

/// True when the process the `leader_stat` line (`/proc/<pid>/stat` of
/// `pid`) describes is still alive, read from /proc: [`alive_from`] is the
/// rule, and this is its reader - the task walk a `Z` leader pays for
/// (review E3), and the confirmation that walk's answer pays for (review
/// Q1): the walk goes by the bare pid number, so between the leader's read
/// and the walk the zombie can be reaped and its number handed to a
/// stranger, and the walk then reads the stranger's live tasks. A walk that
/// answers alive is confirmed against a second read of the leader's stat -
/// the same start time, or not alive. The fast path is unchanged: a
/// non-`Z` leader answers from its own state, with no walk and no re-read.
#[must_use]
pub(crate) fn alive_in(pid: u32, leader_stat: &str) -> bool {
    if stat_state(leader_stat) != Some('Z') {
        return alive_from(leader_stat, []);
    }
    alive_from(leader_stat, task_states_of(pid)) && confirm_after_walk(leader_stat, read_stat(pid).as_deref())
}

/// The confirmation a task walk's "alive" answer pays for (review Q1): the
/// walk goes by the bare pid number, and between the leader's stat read and
/// the walk the zombie can be reaped and its number handed to a stranger -
/// the walk then reads the stranger's live tasks and would signal it. The
/// re-read of the leader's stat must still parse to the SAME start time the
/// decision began with: the pid still names the process, and the walk's
/// answer stands. A re-read that is gone or a stranger's - a different start
/// time - answers not alive: not our process.
fn confirm_after_walk(first_stat: &str, reread: Option<&str>) -> bool {
    let Some((starttime, _)) = parse_identity(first_stat) else {
        return false;
    };
    reread.is_some_and(|line| parse_identity(line).is_some_and(|(now, _)| now == starttime))
}

/// The state letters of every task of `pid`, read from
/// `/proc/<pid>/task/*/stat`: `/proc/<pid>/stat` shows the thread-group
/// leader task's state alone, and a leader that `pthread_exit`ed while its
/// threads run shows `Z` there while the process lives (`ps` prints `Zl`) -
/// such a process holds VRAM and is no zombie (review E3). A task that
/// vanished between the listing and the read is skipped, as [`children_of`]
/// skips it; a task directory that cannot be read answers no tasks - a
/// process that died between the leader's read and this one, and a process
/// gone from the table, both answer no live task.
fn task_states_of(pid: u32) -> Vec<char> {
    let task_dir = Path::new("/proc").join(pid.to_string()).join("task");
    let Ok(tasks) = fs::read_dir(&task_dir) else {
        return Vec::new();
    };
    let mut states = Vec::new();
    for task in tasks.flatten() {
        let Ok(text) = fs::read_to_string(task.path().join("stat")) else {
            continue;
        };
        if let Some(state) = stat_state(&text) {
            states.push(state);
        }
    }
    states
}

/// One process of the pid tree as the supervisor saw it: the pid, the start
/// time that proves the pid is still this process, the process group it was
/// in, and the descriptor pinned to it at recording.
///
/// Review R3: once the leader has been reaped its pid and its group id may be
/// recycled, and a ladder that signals the numbers it remembers signals a
/// stranger. The start time (`/proc/<pid>/stat` field 22) is what tells the
/// old process from the new one wearing its number, so no signal goes to a
/// member unless [`Member::still_there`] says the pid is still the one
/// recorded.
///
/// Review F3: the start time is a reading of the number, and a reading goes
/// stale - between it and the signal the member can die, be reaped and have
/// its number handed to a stranger. A member recorded with a pidfd carries
/// [`Member::pidfd`]: [`signal::rung`](crate::process::signal::rung) signals
/// such a member through the descriptor and not the number, so no stranger
/// takes the signal whatever the gap.
#[derive(Debug, Clone)]
pub struct Member {
    /// The pid.
    pub pid: u32,
    /// The start time in clock ticks since boot.
    pub starttime: u64,
    /// The process group id.
    pub pgid: u32,
    /// The descriptor pinned to the process at recording (review F3): the
    /// rung signals the member through it and not through the number. `None`
    /// when the kernel gave no descriptor (`pidfd_open` unsupported or
    /// refused) - the member keeps the by-number path and its liveness
    /// reading alone.
    pub pidfd: Option<Arc<OwnedFd>>,
}

/// Two records of one process: the pid, its start time and its group. The
/// pidfd is an artifact of the record and not part of the process's
/// identity - a member re-read is the same member whatever descriptor the
/// second read pinned (review F3).
impl PartialEq for Member {
    fn eq(&self, other: &Self) -> bool {
        self.pid == other.pid && self.starttime == other.starttime && self.pgid == other.pgid
    }
}

impl Eq for Member {}

impl Member {
    /// True while `pid` still names the process this member recorded: the
    /// start time matches AND the process is not a zombie. A pid the kernel
    /// handed to a stranger answers `false`, and no signal goes to it
    /// (review R3). A zombie answers `false` too (review E1): it has already
    /// exited and holds nothing - and where no init reaps them, the group
    /// `KILL` at the leader's exit leaves the engine's workers as zombies
    /// whose start time still matches, so a reading on the start time alone
    /// would hold the stop ladder for its whole TERM and KILL bounds and
    /// answer `Stuck` for an engine that is gone. A `Z` line means dead
    /// only when no task of the process is alive (review E3):
    /// `/proc/<pid>/stat` shows the thread-group leader's state alone, and
    /// a leader that `pthread_exit`ed while its threads run shows `Z` there
    /// yet holds VRAM - such a member is still there. The walk's "alive"
    /// answer is confirmed against a second read of the leader's stat: the
    /// walk goes by the bare number, and a zombie reaped and recycled
    /// mid-walk is a stranger, not this member (review Q1).
    #[must_use]
    pub fn still_there(&self) -> bool {
        let Some(stat) = read_stat(self.pid) else {
            return false;
        };
        parse_identity(&stat).is_some_and(|(starttime, _)| starttime == self.starttime) && alive_in(self.pid, &stat)
    }

    /// True while `pid` still names the process this member recorded *and*
    /// still carries `pgid`: the group number is the engine's and not a
    /// stranger's, so `-pgid` may be signalled (review R3).
    #[must_use]
    pub fn still_in(&self, pgid: u32) -> bool {
        self.pgid == pgid
            && identity(self.pid).is_some_and(|(starttime, now)| starttime == self.starttime && now == pgid)
    }
}

/// One process's `(starttime, pgid)` read from `/proc`, `None` when the
/// process is gone or its line does not have the shape.
#[must_use]
pub fn identity(pid: u32) -> Option<(u64, u32)> {
    parse_identity(&read_stat(pid)?)
}

/// One process's `/proc/<pid>/stat` line, `None` when the process is gone or
/// the file cannot be read.
fn read_stat(pid: u32) -> Option<String> {
    read_stat_result(pid).ok()
}

/// One process's `/proc/<pid>/stat` line as an io result: [`read_stat`] is
/// this with the error thrown away, and the snapshot's prune (review F3-1)
/// needs the difference between "no such process" and "the read failed".
fn read_stat_result(pid: u32) -> io::Result<String> {
    fs::read_to_string(Path::new("/proc").join(pid.to_string()).join("stat"))
}

/// A descriptor pinned to one process: `pidfd_open` (review R3, F3). The
/// pin the leader carries lives in [`signal::open`](crate::process::signal::open),
/// which answers with this; the tree records its members with it too, so
/// one implementation serves both readers of the same safe syscall.
pub(crate) fn open_pidfd(pid: u32) -> io::Result<OwnedFd> {
    let Some(target) = i32::try_from(pid).ok().and_then(Pid::from_raw) else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "the pid cannot name a process",
        ));
    };
    pidfd_open(target, PidfdFlags::empty()).map_err(Into::into)
}

/// True when `error` is `pidfd_open`'s ESRCH: the process is already gone
/// (review F3-2). `std` maps ESRCH to `ErrorKind::Uncategorized` - the same
/// flattening [`signal`](crate::process::signal) documents for `kill(2)` -
/// so the errno is read off the raw value and compared with rustix's own
/// name for it, not with a kind.
fn is_no_such_process(error: &io::Error) -> bool {
    error.raw_os_error() == Some(Errno::SRCH.raw_os_error())
}

/// What the confirmation re-read of [`record_member`] decides (review
/// F3-2-R): the pin is only as good as the reading that confirms it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Confirm {
    /// The re-read carries the recorded start time: the pid still names the
    /// process the descriptor was opened against - keep the member WITH the
    /// pidfd.
    Keep,
    /// The re-read proved nothing - a transient read error, or a line
    /// without the shape: keep the member, but the pin's identity is
    /// unconfirmed, so it is recorded WITHOUT the pidfd (the by-number path
    /// guarded by [`Member::still_there`]) and the just-opened descriptor is
    /// dropped.
    KeepWithoutPidfd,
    /// The process is gone - its entry is missing ([`io::ErrorKind::NotFound`]
    /// or ESRCH, the two answers [`gone_for_good`] and [`is_no_such_process`]
    /// read) - or a stranger wears its number (a different start time): drop
    /// the member.
    Drop,
}

/// The decision [`record_member`] makes on the confirmation re-read, pure so
/// a test can force the errors a `/proc` read answers under load (review
/// F3-2-R). Only "the process is gone" - [`io::ErrorKind::NotFound`], or
/// ESRCH - or "a different start time" drops the member; any other read
/// error - EIO, ENOMEM, EAGAIN - is transient and keeps it. The old reading
/// dropped on ANY read error (`read_stat(pid)?`), and a live worker whose
/// confirmation read failed transiently was then in no snapshot at all: the
/// E2-SNAP harvest records the group's members this way, and nothing ends
/// one the group `KILL` is refused for. A member kept without its pin takes
/// the by-number path, which [`Member::still_there`] verifies - start time
/// and liveness - before any signal goes to it.
fn confirm_open(first_starttime: u64, reread: io::Result<String>) -> Confirm {
    match reread {
        Ok(line) => match parse_identity(&line) {
            Some((now, _)) if now == first_starttime => Confirm::Keep,
            // A stranger wearing the number: not this member.
            Some((_, _)) => Confirm::Drop,
            // A line without the shape proves nothing: keep, unconfirmed.
            None => Confirm::KeepWithoutPidfd,
        },
        // The entry is gone: reaped, and its number will not come back with
        // this start time.
        Err(e) if e.kind() == io::ErrorKind::NotFound => Confirm::Drop,
        // ESRCH: no such process - the answer the pin's own refusal reads
        // (review F3-2).
        Err(e) if is_no_such_process(&e) => Confirm::Drop,
        // A read that failed for any other reason proves nothing (review
        // F3-1's rule, applied to the confirmation): keep the member, but
        // the pin is unconfirmed - the by-number path alone.
        Err(_) => Confirm::KeepWithoutPidfd,
    }
}

/// Record `pid` - seen with `(starttime, pgid)` - as a [`Member`] pinned to
/// a pidfd (review F3): the descriptor names the process and not the number,
/// so the rung's signal cannot reach a stranger wearing the number. The stat
/// line is re-read after the pin and decides with [`confirm_open`] (review
/// F3-2-R): a process that is gone or had its number recycled between the
/// two reads is dropped, not recorded; a re-read that merely FAILED - a
/// transient error, or a line without the shape - keeps the member WITHOUT
/// the pin, whose identity the failed reading left unconfirmed: the
/// just-opened descriptor is dropped and the member takes the by-number
/// path. A kernel that gives no descriptor (`pidfd_open` unsupported or
/// refused) records the member with `None` - the old by-number path.
///
/// Review F3-2: a pin refused with ESRCH is not "the kernel gave no
/// descriptor" but "the process is already gone", and it is not recorded at
/// all. Recording it would put a dead pid in the snapshot and hold a
/// descriptor for nothing; the other refusals keep the `None` pin, because
/// there the process may be very much alive and only the descriptor is
/// missing.
pub(crate) fn record_member(pid: u32, starttime: u64, group: u32) -> Option<Member> {
    let pidfd = match open_pidfd(pid) {
        Ok(fd) => match confirm_open(starttime, read_stat_result(pid)) {
            Confirm::Keep => Some(Arc::new(fd)),
            // The pin's identity is unconfirmed: the descriptor is dropped
            // and the member keeps the by-number path (review F3-2-R).
            Confirm::KeepWithoutPidfd => {
                drop(fd);
                None
            }
            // Gone or a stranger between the two reads: dropped.
            Confirm::Drop => return None,
        },
        // Review F3-2: already gone - nothing to record.
        Err(e) if is_no_such_process(&e) => return None,
        // Any other refusal: the old by-number path.
        Err(_) => None,
    };
    Some(Member {
        pid,
        starttime,
        pgid: group,
        pidfd,
    })
}

/// True when the member is gone for good and may leave the snapshot (review
/// F3-1): its `/proc` entry is missing - the process was reaped, and a reaped
/// pid never comes back with the same start time - or the number now names a
/// stranger, a start time the snapshot did not record.
///
/// A zombie is **not** gone for good, and keeping it is the point: a zombie
/// still pins its process group, and where no init reaps them the group `KILL`
/// at the leader's exit leaves the engine's workers exactly as such zombies
/// (review E1). A `Z` leader whose threads still run is still alive and may
/// hold VRAM (review E3). Both keep their `/proc` entry and their start time,
/// so both answer `false` here - unlike [`Member::still_there`], which answers
/// `false` for them because a rung must not wait for a process that holds
/// nothing.
///
/// A `/proc` read that fails for a reason other than "no such process" is a
/// transient error and keeps the member: dropping on a read that merely
/// failed would end the record of a process that is very much there, and with
/// it the descriptor pinned to it.
#[must_use]
pub(crate) fn gone_for_good(member: &Member) -> bool {
    match read_stat_result(member.pid) {
        // The entry is gone: reaped, and its number will not come back with
        // the start time recorded here.
        Err(e) if e.kind() == io::ErrorKind::NotFound => true,
        // A read that failed for any other reason proves nothing: keep.
        Err(_) => false,
        Ok(stat) => match parse_identity(&stat) {
            // The number now names a stranger: not this member.
            Some((now, _)) => now != member.starttime,
            // A line without the shape proves nothing: keep.
            None => false,
        },
    }
}

/// The pid tree of `root` with each member's identity: `root` first, then
/// every descendant, each pid once (breadth-first, as [`read_tree`]). A
/// member whose identity cannot be read - it went away between the walk and
/// the read - is left out. Each member is recorded with the descriptor
/// pinned to it ([`record_member`], review F3): one that died or had its
/// number recycled between the read and the pin is left out with it.
///
/// # Errors
/// As [`read_tree`].
pub fn read_members(root: u32) -> io::Result<Vec<Member>> {
    Ok(read_tree(root)?
        .into_iter()
        .filter_map(|pid| {
            let (starttime, pgid) = identity(pid)?;
            record_member(pid, starttime, pgid)
        })
        .collect())
}

/// The descendants of `root` in a ppid -> children map, `root` first and
/// every pid once (breadth-first). The reader feeds it sorted children
/// lists, so the walk is deterministic; a map built by hand keeps its own
/// order.
#[must_use]
pub fn descendants_in(root: u32, children: &BTreeMap<u32, Vec<u32>>) -> Vec<u32> {
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    let mut queue = VecDeque::from([root]);
    while let Some(pid) = queue.pop_front() {
        if !seen.insert(pid) {
            continue;
        }
        out.push(pid);
        if let Some(kids) = children.get(&pid) {
            queue.extend(kids.iter().copied());
        }
    }
    out
}

/// The pid tree of `root`: `root` first, then every descendant, each pid
/// once (breadth-first). /proc is read live; a process that disappears
/// mid-read simply contributes no children. This is the list the router
/// owns - the forked VRAM-holding workers included, so its own children are
/// never outside processes (plan §6 P1).
///
/// # Errors
/// `/proc` cannot be read at all, or a process's task directory refuses the
/// read (a process vanishing mid-read is not an error: it contributes no
/// children).
pub fn read_tree(root: u32) -> io::Result<Vec<u32>> {
    let mut scan: Option<BTreeMap<u32, Vec<u32>>> = None;
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    let mut queue = VecDeque::from([root]);
    while let Some(pid) = queue.pop_front() {
        if !seen.insert(pid) {
            continue;
        }
        out.push(pid);
        let kids = match children_of(pid) {
            Some(Ok(kids)) => kids,
            Some(Err(e)) => return Err(e),
            // The children file is not there: the /proc scan answers instead.
            None => {
                if scan.is_none() {
                    scan = Some(ppid_map()?);
                }
                scan.as_ref().and_then(|map| map.get(&pid)).cloned().unwrap_or_default()
            }
        };
        queue.extend(kids);
    }
    Ok(out)
}

/// One process's direct children from its `children` files, every task
/// unioned, or `None` when the kernel does not have them (the caller falls
/// back to the /proc scan). A task directory that is already gone (the
/// process died mid-read) answers `None` like an absent interface: the scan
/// finds no children of a dead root either.
fn children_of(pid: u32) -> Option<io::Result<Vec<u32>>> {
    let task_dir = Path::new("/proc").join(pid.to_string()).join("task");
    let tasks = match fs::read_dir(&task_dir) {
        Ok(tasks) => tasks,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return None,
        Err(e) => return Some(Err(e)),
    };
    let mut kids = Vec::new();
    let mut found = false;
    for task in tasks.flatten() {
        let path = task.path().join("children");
        match fs::read_to_string(&path) {
            Ok(text) => {
                found = true;
                kids.extend(parse_children(&text));
            }
            // The task died between the listing and the read: another
            // task's file may still answer.
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Some(Err(e)),
        }
    }
    if !found {
        return None;
    }
    kids.sort_unstable();
    Some(Ok(kids))
}

/// The machine's ppid -> children map from `/proc/*/stat`, the fallback
/// when the children file is absent. The children lists are sorted so the
/// walk stays deterministic; a directory that vanished mid-scan (a process
/// exiting) is skipped, as an unreadable one is.
fn ppid_map() -> io::Result<BTreeMap<u32, Vec<u32>>> {
    let mut map: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let entries = fs::read_dir("/proc")?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Ok(pid) = name.to_string_lossy().parse::<u32>() else {
            continue;
        };
        let stat = Path::new("/proc").join(pid.to_string()).join("stat");
        let Ok(text) = fs::read_to_string(&stat) else {
            continue;
        };
        if let Some((_, ppid)) = parse_stat(&text) {
            map.entry(ppid).or_default().push(pid);
        }
    }
    for kids in map.values_mut() {
        kids.sort_unstable();
    }
    Ok(map)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;
    use std::time::{Duration, Instant};

    /// A recorded `/proc/<pid>/stat` line in state `Z`: the zombie the group
    /// `KILL` at the leader's exit leaves behind where no init reaps it. The
    /// start time is the one the snapshot recorded, and it is still there -
    /// only the state tells the zombie from a live member.
    const ZOMBIE_STAT: &str = "4242 (com with ) parens) Z 1 4242 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 987654";

    /// The same process one state earlier, alive: the same line with `S`.
    const LIVE_STAT: &str = "4242 (com with ) parens) S 1 4242 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 987654";

    /// A recorded stat line with the same shape but a different start time:
    /// the stranger that may wear the zombie's number once the kernel hands
    /// it out again (review Q1).
    const STRANGER_STAT: &str = "4242 (com with ) parens) Z 1 4242 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 111111";

    /// Review E1, the pure rule: a zombie stat line is not alive. The start
    /// time the old reading compared still matches on it - which is what made
    /// the zombie count as a member still there - and the state is the only
    /// thing that separates the two lines. A `Z` line means dead only when
    /// no task of the process is alive (review E3, the next test): with no
    /// tasks to consult, the zombie's line answers dead.
    #[test]
    fn a_zombie_stat_line_is_not_alive() {
        assert_eq!(stat_state(ZOMBIE_STAT), Some('Z'));
        assert_eq!(stat_state(LIVE_STAT), Some('S'));
        assert!(alive_from(LIVE_STAT, []), "a running process is there");
        assert!(
            !alive_from(ZOMBIE_STAT, []),
            "a zombie holds nothing, so it is not there"
        );
        // The start-time half of the reading still matches on the zombie's
        // line: the state is the only thing that separates the two.
        let Some(recorded) = parse_identity(ZOMBIE_STAT) else {
            panic!("the recorded line has the stat shape");
        };
        assert_eq!(recorded, (987_654, 4242));
        // A line without the shape describes nothing verifiable: not alive.
        assert!(!alive_from("no parens here 1 2", []));
    }

    /// Review E3, the pure rule's matrix: `/proc/<pid>/stat` shows the state
    /// of the thread-group LEADER task alone, so a `Z` line means dead only
    /// when no task of the process is alive. A leader that `pthread_exit`ed
    /// while one of its threads runs shows `Z` there yet lives - and may
    /// hold VRAM - so the task states are what tell it from the zombie.
    #[test]
    fn a_zombie_leader_is_alive_only_while_a_task_runs() {
        // Z leader + one task in `S`: the process lives - its threads run.
        assert!(alive_from(ZOMBIE_STAT, ['S']), "a live thread keeps the process alive");
        // Z leader + only `Z` tasks: dead - the single-threaded zombie.
        assert!(!alive_from(ZOMBIE_STAT, ['Z', 'Z']), "a dead task holds nothing");
        // Z leader + no tasks: dead - no task keeps the process alive.
        assert!(!alive_from(ZOMBIE_STAT, []), "no task, no process");
        // S leader: alive - the leader's own state answers, and the tasks
        // are not consulted.
        assert!(alive_from(LIVE_STAT, []), "a running leader is there");
        assert!(
            alive_from(LIVE_STAT, ['Z']),
            "a live leader answers even over a dead task"
        );
    }

    /// Review Q1, the confirmation's decision: the task walk goes by the
    /// bare pid number, so between the leader's stat read and the walk the
    /// zombie can be reaped and its number handed to a stranger - the walk
    /// then reads the stranger's live tasks. The walk's "alive" answer is
    /// confirmed against a second read of the leader's stat: the same start
    /// time, or not alive. Real pid reuse cannot be forced from a test, so
    /// the decision is tested on recorded lines.
    #[test]
    fn a_walk_answer_is_confirmed_against_the_same_start_time() {
        // The same start time: the pid still names the process the decision
        // began with - alive, still `Z` (the review E3 helper) or in any
        // state.
        assert!(
            confirm_after_walk(ZOMBIE_STAT, Some(ZOMBIE_STAT)),
            "the same process, still Z"
        );
        assert!(
            confirm_after_walk(ZOMBIE_STAT, Some(LIVE_STAT)),
            "the same start time answers alive whatever the re-read's state"
        );
        // A different start time: a stranger wearing the number - not our
        // process, and no signal goes to it.
        assert!(
            !confirm_after_walk(ZOMBIE_STAT, Some(STRANGER_STAT)),
            "the pid is a stranger's now"
        );
        // The re-read is gone: not alive.
        assert!(!confirm_after_walk(ZOMBIE_STAT, None), "the process is gone");
        // A first line without the shape has no start time to confirm: not
        // alive.
        assert!(
            !confirm_after_walk("no parens here 1 2", Some(ZOMBIE_STAT)),
            "nothing to confirm"
        );
    }

    /// Review F3-2-R: the confirmation re-read's decision, forced - a `/proc`
    /// read answers EIO or ENOMEM under load, and the old reading dropped the
    /// member on ANY read error (`read_stat(pid)?`), losing a live worker
    /// from the snapshot: the E2-SNAP harvest records the group's members
    /// this way, and nothing ends one the group `KILL` is refused for. Only
    /// "gone" (`NotFound`, ESRCH) or "a stranger" (a different start time)
    /// drops; every other read error keeps the member WITHOUT the pidfd -
    /// the by-number path `still_there` guards - and the just-opened
    /// descriptor is dropped, its identity unconfirmed.
    #[test]
    fn the_confirmation_read_drops_only_gone_and_stranger() {
        // The start time the recorded lines carry (field 22 of the stat lines).
        let first = 987_654;
        // The same start time: the pid still names the process - keep, WITH
        // the pidfd. The re-read's state is irrelevant, as in the Q1
        // confirmation above.
        assert_eq!(confirm_open(first, Ok(ZOMBIE_STAT.to_string())), Confirm::Keep);
        assert_eq!(confirm_open(first, Ok(LIVE_STAT.to_string())), Confirm::Keep);
        // A different start time: a stranger wearing the number - drop.
        assert_eq!(confirm_open(first, Ok(STRANGER_STAT.to_string())), Confirm::Drop);
        // The entry is gone: reaped - drop.
        assert_eq!(
            confirm_open(first, Err(io::Error::from(io::ErrorKind::NotFound))),
            Confirm::Drop
        );
        // ESRCH: no such process - the answer the pin's own refusal reads
        // (review F3-2).
        assert_eq!(
            confirm_open(first, Err(io::Error::from_raw_os_error(Errno::SRCH.raw_os_error()))),
            Confirm::Drop
        );
        // EIO - the transient read error the old reading dropped on: the
        // member is kept, WITHOUT the pidfd (the by-number path `still_there`
        // guards), and the just-opened descriptor is dropped.
        assert_eq!(
            confirm_open(first, Err(io::Error::from_raw_os_error(Errno::IO.raw_os_error()))),
            Confirm::KeepWithoutPidfd
        );
        // A line without the shape proves nothing either: keep, unconfirmed.
        assert_eq!(
            confirm_open(first, Ok("no parens here 1 2".to_string())),
            Confirm::KeepWithoutPidfd
        );
    }

    /// Review E1 end to end: [`Member::still_there`] answers `false` for a
    /// real zombie - the group `KILL` at the leader's exit leaves its workers
    /// as zombies where no init reaps them, and the stop ladder must not wait
    /// its TERM and KILL bounds for them. The zombie's start time still
    /// matches - the reading's premise - and [`Member::still_in`] keeps
    /// answering `true`: the zombie still pins its pgid, so group signalling
    /// may keep counting it.
    #[test]
    fn still_there_is_false_for_a_real_zombie_and_still_in_pins_the_group() {
        let mut child = match Command::new("sh").arg("-c").arg("exit 0").spawn() {
            Ok(child) => child,
            Err(e) => panic!("the child spawns: {e}"),
        };
        let pid = child.id();
        // The child exits at once and only this process can reap it, so it
        // waits as a zombie: poll /proc until its stat line says `Z`.
        let until = Instant::now() + Duration::from_secs(10);
        let stat = loop {
            let line = match fs::read_to_string(format!("/proc/{pid}/stat")) {
                Ok(line) => line,
                Err(e) => panic!("the zombie has a stat line: {e}"),
            };
            if stat_state(&line) == Some('Z') {
                break line;
            }
            assert!(Instant::now() < until, "the child became a zombie within 10 s");
            std::thread::sleep(Duration::from_millis(20));
        };
        let Some((starttime, group)) = parse_identity(&stat) else {
            panic!("the zombie's stat line has the shape");
        };
        // The reading's premise: the start time the snapshot recorded still
        // matches the zombie's, so a start-time-only reading counted it.
        let Some((now_start, now_group)) = identity(pid) else {
            panic!("the zombie still has an identity");
        };
        assert_eq!(now_start, starttime, "the zombie's start time still matches");
        assert_eq!(now_group, group);
        let member = Member {
            pid,
            starttime,
            pgid: group,
            pidfd: None,
        };
        assert!(
            !member.still_there(),
            "a zombie is no member still there: the ladder would wait its bounds \
             and answer Stuck for an engine that is gone (review E1)"
        );
        assert!(
            member.still_in(group),
            "the zombie still pins its pgid, so group signalling may keep counting it"
        );
        match child.wait() {
            Ok(_) => {}
            Err(e) => panic!("the zombie reaps: {e}"),
        }
    }

    /// Review E3, the real process: a helper whose main thread
    /// `pthread_exit`s while one of its threads sleeps shows `Z` in
    /// `/proc/<pid>/stat` (`ps` prints `Zl`) yet lives, and
    /// [`Member::still_there`] must answer `true` for it: the member holds
    /// VRAM, and a ladder counting it gone leaks it - `rung` would skip it,
    /// `gone` would count it gone and `Drop` would skip it. Skipped when
    /// `python3` is not on the box.
    #[test]
    fn a_zombie_leader_with_a_live_thread_is_still_there() {
        // The helper: a thread sleeps while the main thread `pthread_exit`s,
        // so the process outlives its leader task.
        let Ok(mut helper) = Command::new("python3")
            .arg("-c")
            .arg(
                "import ctypes, threading, time; \
                 threading.Thread(target=lambda: time.sleep(60), daemon=True).start(); \
                 ctypes.CDLL(None).pthread_exit(None)",
            )
            .spawn()
        else {
            eprintln!("python3 is not on the box: the review E3 helper cannot run");
            return;
        };
        let pid = helper.id();
        // The main thread exits at once: poll /proc until the leader's stat
        // line says `Z` while the helper's thread keeps the process alive.
        let until = Instant::now() + Duration::from_secs(10);
        loop {
            let Ok(stat) = fs::read_to_string(format!("/proc/{pid}/stat")) else {
                panic!("the helper has a stat line until it is reaped");
            };
            if stat_state(&stat) == Some('Z') {
                break;
            }
            assert!(Instant::now() < until, "the helper's leader task died within 10 s");
            std::thread::sleep(Duration::from_millis(20));
        }
        // The premise, read the way the fix reads it: a task of the process
        // is still alive.
        let task_dir = Path::new("/proc").join(pid.to_string()).join("task");
        let mut live = 0;
        if let Ok(tasks) = fs::read_dir(&task_dir) {
            for task in tasks.flatten() {
                if let Ok(stat) = fs::read_to_string(task.path().join("stat")) {
                    if stat_state(&stat) != Some('Z') {
                        live += 1;
                    }
                }
            }
        }
        assert!(live > 0, "the helper's thread is alive, or the premise is gone");
        let Some((starttime, group)) = identity(pid) else {
            panic!("the helper has an identity");
        };
        let member = Member {
            pid,
            starttime,
            pgid: group,
            pidfd: None,
        };
        assert!(
            member.still_there(),
            "a Z leader with a live thread still holds VRAM: the ladder must \
             not count it gone (review E3)"
        );
        // The helper is ended by the test: the KILL reaches its threads, and
        // the wait reaps the process once they are gone.
        assert!(helper.kill().is_ok(), "the helper is killed");
        assert!(helper.wait().is_ok(), "the helper is reaped");
    }
}
