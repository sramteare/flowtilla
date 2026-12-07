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

/// One process of the pid tree as the supervisor saw it: the pid, the start
/// time that proves the pid is still this process, and the process group it
/// was in.
///
/// Review R3: once the leader has been reaped its pid and its group id may be
/// recycled, and a ladder that signals the numbers it remembers signals a
/// stranger. The start time (`/proc/<pid>/stat` field 22) is what tells the
/// old process from the new one wearing its number, so no signal goes to a
/// member unless [`Member::still_there`] says the pid is still the one
/// recorded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Member {
    /// The pid.
    pub pid: u32,
    /// The start time in clock ticks since boot.
    pub starttime: u64,
    /// The process group id.
    pub pgid: u32,
}

impl Member {
    /// True while `pid` still names the process this member recorded: the
    /// start time matches. A pid the kernel handed to a stranger answers
    /// `false`, and no signal goes to it (review R3).
    #[must_use]
    pub fn still_there(&self) -> bool {
        identity(self.pid).is_some_and(|(starttime, _)| starttime == self.starttime)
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
    let stat = Path::new("/proc").join(pid.to_string()).join("stat");
    parse_identity(&fs::read_to_string(stat).ok()?)
}

/// The pid tree of `root` with each member's identity: `root` first, then
/// every descendant, each pid once (breadth-first, as [`read_tree`]). A
/// member whose identity cannot be read - it went away between the walk and
/// the read - is left out.
///
/// # Errors
/// As [`read_tree`].
pub fn read_members(root: u32) -> io::Result<Vec<Member>> {
    Ok(read_tree(root)?
        .into_iter()
        .filter_map(|pid| {
            let (starttime, pgid) = identity(pid)?;
            Some(Member { pid, starttime, pgid })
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
