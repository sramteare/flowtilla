//! The pid tree of the process supervisor (plan §6 P1): the engine's pid
//! plus every descendant, read from /proc - the forked VRAM-holding workers
//! of `vLLM` and `SGLang` included, or the router sees its own children as
//! outside processes and refuses its own cards. The parsers are pure
//! functions over text; the fork test runs a real forking child and reads
//! its tree back.
//!
//! Python: `Router._own_pids` (`serve/router.py` L277-287) - the top pids
//! only: Basalt forks no workers, so the Python never needed the tree.

// A test may expect: the children it starts are its own scripted shells,
// and a child that will not start is a bug in the test, not a case to
// answer for.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use flowtilla_engine::process::spawn::{spawn, SpawnRequest};
use flowtilla_engine::process::stop::{stop, StopBounds, StopOutcome};
use flowtilla_engine::process::tree::{
    descendants_in, identity, parse_children, parse_identity, parse_stat, read_tree, Member,
};

/// The scratch root: `logs/tmp/process_p1` (the task rule: no /tmp, no
/// /dev/null; `logs/` is git-ignored).
fn scratch_dir(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/process_p1")
        .join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// The absolute path of a test child script under `tests/process_p1/`.
/// Tests start ONLY these scripts, never a real engine (plan §6 P1).
fn script(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/process_p1")
        .join(name)
}

/// Polls `cond` every 20 ms up to `bound`: every wait has a bound (plan
/// §7.5), and a test's waits are no exception.
fn wait_until(cond: impl Fn() -> bool, bound: Duration) -> bool {
    let deadline = std::time::Instant::now() + bound;
    loop {
        if cond() {
            return true;
        }
        if std::time::Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// True when the process `pid` is gone: /proc has no entry for it.
fn gone(pid: u32) -> bool {
    !Path::new(&format!("/proc/{pid}")).exists()
}

/// The `children` file's text: whitespace-separated pids, a token that is
/// not a pid skipped (a process can vanish between the read and the parse).
#[test]
fn parse_children_reads_pids() {
    assert_eq!(parse_children("100 200\n300\t400\n"), vec![100, 200, 300, 400]);
    assert_eq!(parse_children(""), Vec::<u32>::new());
    assert_eq!(parse_children("100 junk 200"), vec![100, 200]);
}

/// A `/proc/<pid>/stat` line: `(pid, ppid)`. The comm may hold spaces and
/// parentheses, so the last `)` anchors the split (man 5 proc).
#[test]
fn parse_stat_reads_pid_and_parent() {
    assert_eq!(parse_stat("1234 (bash) S 999 1234 1234 0 -1"), Some((1234, 999)));
    assert_eq!(
        parse_stat("42 (my (weird) comm) R 7 42 0 -1"),
        Some((42, 7)),
        "the comm's own parentheses do not fool the anchor"
    );
    assert_eq!(parse_stat("no parens here 1 2"), None);
    assert_eq!(parse_stat("1234 () S 999"), Some((1234, 999)));
}

/// The walk: root first, every descendant once, a cycle walked once.
#[test]
fn descendants_in_walks_the_tree() {
    let mut map: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    map.insert(1, vec![2, 3]);
    map.insert(2, vec![4]);
    map.insert(3, vec![5]);
    assert_eq!(descendants_in(1, &map), vec![1, 2, 3, 4, 5]);
    assert_eq!(descendants_in(2, &map), vec![2, 4]);
    assert_eq!(descendants_in(9, &map), vec![9], "an unknown root is its own tree");

    let mut cyclic: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    cyclic.insert(1, vec![2]);
    cyclic.insert(2, vec![1]);
    assert_eq!(descendants_in(1, &cyclic), vec![1, 2], "a cycle is walked once");
}

/// The fork test (plan §6 P1's test list): the forking child's grandchild
/// is in the pid tree - the stand-in for `vLLM`'s and `SGLang`'s forked
/// VRAM-holding workers - and dies with the group when the stop ladder
/// signals it.
///
/// `fork_sleep.sh` writes the grandchild's pid to a temp file and renames it
/// into place, so the `exists()` wait below vouches for a whole file: a plain
/// `> FILE` creates the file before the pid is in it, and the read under load
/// could be empty.
#[test]
fn the_forked_grandchild_is_in_the_tree_and_dies_with_the_group() {
    let dir = scratch_dir("tree_fork");
    let pid_file = dir.join("grandchild.pid");
    let req = SpawnRequest::new(
        vec![
            script("fork_sleep.sh").to_string_lossy().into_owned(),
            pid_file.to_string_lossy().into_owned(),
        ],
        dir.join("logs"),
        "replica-0",
    );
    let mut child = spawn(&req).expect("the forking child spawns");
    let pid = child.pid();

    assert!(
        wait_until(|| pid_file.exists(), Duration::from_secs(10)),
        "the child writes the grandchild's pid"
    );
    let grandchild: u32 = fs::read_to_string(&pid_file)
        .expect("the pid file reads")
        .trim()
        .parse()
        .expect("the grandchild's pid is a pid");

    // The tree holds both: the engine and its forked worker.
    let tree = read_tree(pid).expect("the tree reads");
    assert!(tree.contains(&pid), "the root is in its own tree: {tree:?}");
    assert!(
        tree.contains(&grandchild),
        "the forked grandchild is in the tree, or the router would see it as an outside process: {tree:?}"
    );

    // The group ends both: TERM reaches the whole group, so the child ends
    // on TERM (not on KILL) and the grandchild with it.
    let bounds = StopBounds {
        quit: None,
        term: Duration::from_secs(5),
        kill: Duration::from_secs(5),
    };
    let outcome = stop(&mut child, &bounds).expect("the stop ladder runs");
    assert!(
        matches!(outcome, StopOutcome::Exited { .. }),
        "TERM ends the forking child without KILL: {outcome:?}"
    );
    assert!(
        wait_until(|| gone(grandchild), Duration::from_secs(10)),
        "the grandchild died with the group (pid {grandchild})"
    );
    assert!(wait_until(|| gone(pid), Duration::from_secs(10)), "the child is gone");

    // Every child a test starts is ended by the test: the final pid-tree
    // read holds the root and nothing else.
    let tree = read_tree(pid).expect("the tree reads");
    assert_eq!(tree, vec![pid], "no descendant survived: {tree:?}");
}

/// `(starttime, pgid)` from a `/proc/<pid>/stat` line: field 5 is the process
/// group id and field 22 the start time in clock ticks since boot
/// (`man 5 proc`). The comm may hold spaces and parentheses, so the last `)`
/// anchors; after it the state is the first field, so the pgid is the third
/// and the start time the twentieth. Every number between is distinct, so a
/// field read from the wrong offset cannot pass.
#[test]
fn parse_identity_reads_the_group_and_the_start_time() {
    let line = "4242 (com with ) parens) S 1 4242 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 987654";
    assert_eq!(parse_identity(line), Some((987_654, 4242)));
    // The same line the kernel writes for a live process, read the same way.
    let pid = std::process::id();
    let real = fs::read_to_string(format!("/proc/{pid}/stat")).expect("this process has a stat");
    assert_eq!(parse_identity(&real), identity(pid), "one reader, one answer");
    assert_eq!(parse_identity("no parens here 1 2"), None);
}

/// Review R3, the wrong kill: a pid and a process group id are numbers the
/// kernel hands out again. A member the snapshot recorded with a start time
/// that no longer matches names a stranger wearing the engine's number, and
/// the supervisor must neither signal it nor count it as the engine's - and
/// must not treat its group as the engine's either.
///
/// Real pid reuse cannot be forced from a test, so the mismatch is recorded
/// instead: this process's own live pid, with a start time one tick off.
#[test]
fn a_member_whose_start_time_no_longer_matches_is_never_signalled() {
    let pid = std::process::id();
    let (starttime, group) = identity(pid).expect("this process has a stat line");

    let mine = Member {
        pid,
        starttime,
        pgid: group,
        pidfd: None,
    };
    assert!(mine.still_there(), "the pid is the process the snapshot recorded");
    assert!(mine.still_in(group), "and it still carries its group");

    // One tick off is a different process wearing the same number.
    let stranger = Member {
        pid,
        starttime: starttime + 1,
        pgid: group,
        pidfd: None,
    };
    assert!(
        !stranger.still_there(),
        "a recycled pid is not the engine's, so no signal goes to it (review R3)"
    );
    assert!(
        !stranger.still_in(group),
        "and a stranger is no reason to signal -pgid either"
    );

    // A member whose recorded group is not the engine's is not a reason
    // either.
    let elsewhere = Member {
        pid,
        starttime,
        pgid: group + 1,
        pidfd: None,
    };
    assert!(
        !elsewhere.still_in(group),
        "a member that was never in the group does not make it ours"
    );
}

/// A process that is gone has no children: the tree of a reaped pid is the
/// pid alone (the final pid-tree read every test ends with).
#[test]
fn a_gone_root_has_no_children() {
    let dir = scratch_dir("tree_gone");
    let req = SpawnRequest::new(
        vec![script("early_exit.sh").to_string_lossy().into_owned()],
        dir.join("logs"),
        "replica-0",
    );
    let mut child = spawn(&req).expect("the child spawns");
    let pid = child.pid();
    child
        .wait_bounded(Duration::from_secs(10))
        .expect("the wait is bounded")
        .expect("the child exits early");
    let tree = read_tree(pid).expect("the tree reads");
    assert_eq!(tree, vec![pid], "a gone root keeps no children: {tree:?}");
}
