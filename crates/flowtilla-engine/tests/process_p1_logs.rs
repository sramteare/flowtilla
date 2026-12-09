//! The log half of the process supervisor (plan §6 P1): the start rotation
//! keeping N=3 old copies, the running cap, and the death note - the last
//! K lines of the log, as Python's `death_note` builds it. Rotation and the
//! death note are pure functions over files and tail bytes; the death-note
//! test below runs one early-exit child and reads its note back.
//!
//! Python: `ProcessEngine._rotate_log` (`serve/engine/process.py` L599-604,
//! called at start L336-337), `ProcessEngine.death_note` (L625-670) and
//! `_format_exit_status` (L606-620).

// A test may expect: the children it starts are its own scripted shells,
// and a child that will not start is a bug in the test, not a case to
// answer for.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use flowtilla_engine::process::exit::ExitSummary;
use flowtilla_engine::process::logs::{
    death_note, death_note_of, passes_cap, read_tail, rotate_at_start, rotate_if_over, rotate_running, status_line,
    DEATH_NOTE_LINES, KEEP_COPIES, ROTATE_MAX_BYTES, TAIL_READ_BYTES,
};
use flowtilla_engine::process::spawn::{spawn, SpawnRequest};
use flowtilla_engine::process::stop::{stop, StopBounds, StopOutcome};
use flowtilla_engine::process::tree::read_tree;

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

/// Rotation keeps 3 old copies: four runs in the real order - the start of
/// run N rotates run N-1's log, then run N writes - leave the newest old
/// copy at run 3, the oldest fell off, and the current log holds run 4
/// (plan §6 P1: "keep N=3 old copies, `name.log.1..3`"; the Python keeps
/// one, `process.py` L599-604).
#[test]
fn rotation_keeps_three_copies() {
    let dir = scratch_dir("logs_rotate");
    let log = dir.join("replica.log");
    for run in 1..=4 {
        rotate_at_start(&log).expect("the start rotation runs");
        fs::write(&log, format!("run {run}\n")).expect("the log writes");
    }
    assert_eq!(
        fs::read_to_string(dir.join("replica.log.1")).expect(".1 reads"),
        "run 3\n"
    );
    assert_eq!(
        fs::read_to_string(dir.join("replica.log.2")).expect(".2 reads"),
        "run 2\n"
    );
    assert_eq!(
        fs::read_to_string(dir.join("replica.log.3")).expect(".3 reads"),
        "run 1\n"
    );
    assert!(!dir.join("replica.log.4").exists(), "only three copies are kept");
    assert_eq!(
        fs::read_to_string(&log).expect("the current log reads"),
        "run 4\n",
        "the running log holds the newest run"
    );
    assert_eq!(KEEP_COPIES, 3, "the plan's N=3");
}

/// A missing or empty log rotates nothing: the Python's size test
/// (`process.py` L601) - an empty run leaves the old copies standing.
#[test]
fn an_empty_or_missing_log_rotates_nothing() {
    let dir = scratch_dir("logs_empty");
    let log = dir.join("replica.log");

    rotate_at_start(&log).expect("a missing log rotates without error");
    assert!(!dir.join("replica.log.1").exists(), "a missing log leaves no copy");

    fs::write(&log, "").expect("the empty log writes");
    rotate_at_start(&log).expect("an empty log rotates without error");
    assert!(!dir.join("replica.log.1").exists(), "an empty log leaves no copy");
    assert!(log.exists(), "the empty log itself stays");
}

/// The running cap rotates when the log passes the byte limit (plan §6 P1:
/// "rotate when it passes a byte limit"); the Python's `>=` test
/// (`process.py` L601).
#[test]
fn the_cap_rotates_when_the_log_passes_it() {
    let dir = scratch_dir("logs_cap");
    let log = dir.join("replica.log");
    assert!(passes_cap(ROTATE_MAX_BYTES, ROTATE_MAX_BYTES), "passing means >=");
    assert!(!passes_cap(ROTATE_MAX_BYTES - 1, ROTATE_MAX_BYTES));

    fs::write(&log, "x".repeat(150)).expect("the over-cap log writes");
    assert!(
        rotate_if_over(&log, 100).expect("the cap check runs"),
        "a log over the cap rotates"
    );
    assert_eq!(
        fs::read_to_string(dir.join("replica.log.1")).expect(".1 reads"),
        "x".repeat(150)
    );
    assert!(!log.exists(), "the rotated log leaves the new file's place free");

    fs::write(&log, "short").expect("the under-cap log writes");
    assert!(!rotate_if_over(&log, 100).expect("the cap check runs"));
    assert!(!dir.join("replica.log.2").exists(), "an under-cap log does not rotate");
}

/// The death note is the status line plus the last 20 log lines - the
/// Python's `death_note` shape (`process.py` L625-670), over a tail with
/// more lines than the note keeps.
#[test]
fn the_death_note_keeps_the_last_k_lines() {
    let mut tail = Vec::new();
    for i in 0..30 {
        tail.extend(format!("line {i}\n").into_bytes());
    }
    let exit = ExitSummary {
        code: Some(3),
        signal: None,
    };
    let note = death_note(&exit, &tail);
    let kept: Vec<String> = (10..30).map(|i| format!("line {i}")).collect();
    let expected = format!(
        "the engine exited (code 3), last {} log lines:\n{}",
        DEATH_NOTE_LINES,
        kept.join("\n")
    );
    assert_eq!(
        note, expected,
        "the note is the status plus the last {DEATH_NOTE_LINES} lines, the older ones dropped"
    );
    assert_eq!(DEATH_NOTE_LINES, 20, "the plan's default K");
}

/// An empty tail answers "nothing in its log" - the Python's last resort
/// (`process.py` L670).
#[test]
fn the_death_note_with_an_empty_tail_says_nothing_in_its_log() {
    let exit = ExitSummary {
        code: Some(1),
        signal: None,
    };
    assert_eq!(death_note(&exit, b""), "the engine exited (code 1), nothing in its log");
    let few = ExitSummary {
        code: Some(0),
        signal: None,
    };
    assert_eq!(
        death_note(&few, b"only line\n"),
        "the engine exited (code 0), last 1 log line:\nonly line"
    );
}

/// Invalid UTF-8 in the tail becomes replacement characters, as the
/// Python's `decode("utf-8", "replace")` does (`process.py` L639).
#[test]
fn the_death_note_replaces_invalid_utf8() {
    let exit = ExitSummary {
        code: Some(2),
        signal: None,
    };
    let note = death_note(&exit, b"before \xff\xfe after\n");
    assert!(note.contains("the engine exited (code 2)"), "{note}");
    assert!(
        note.contains('\u{fffd}'),
        "the invalid bytes become replacement chars: {note}"
    );
}

/// The status line is Python `_format_exit_status` (`process.py`
/// L606-620): the exit code, the signal's name, or no status.
#[test]
fn the_status_line_matches_the_python() {
    let exited = ExitSummary {
        code: Some(7),
        signal: None,
    };
    assert_eq!(status_line(&exited), "the engine exited (code 7)");
    let term = ExitSummary {
        code: None,
        signal: Some(15),
    };
    assert_eq!(status_line(&term), "the engine was killed by SIGTERM");
    let kill = ExitSummary {
        code: None,
        signal: Some(9),
    };
    assert_eq!(status_line(&kill), "the engine was killed by SIGKILL");
    let unknown = ExitSummary {
        code: None,
        signal: Some(999),
    };
    assert_eq!(
        status_line(&unknown),
        "the engine was killed by signal 999",
        "the number is the fallback, as the Python's is (L615)"
    );
    let none = ExitSummary {
        code: None,
        signal: None,
    };
    assert_eq!(status_line(&none), "the engine ended (no exit status)");
}

/// `read_tail` reads the end of the file: everything when it is smaller
/// than the read window, the window's worth when it is larger, and nothing
/// for a missing file (the Python reads 4096 bytes from the end,
/// `process.py` L631-639).
#[test]
fn read_tail_reads_the_end_of_the_file() {
    let dir = scratch_dir("logs_tail");
    let log = dir.join("replica.log");

    assert!(read_tail(&log).is_empty(), "a missing file has no tail");

    fs::write(&log, "whole file\n").expect("the small log writes");
    assert_eq!(read_tail(&log), b"whole file\n", "a small file reads whole");

    let window = usize::try_from(TAIL_READ_BYTES).expect("the tail window fits a usize");
    let big = vec![b'y'; window + 500];
    fs::write(&log, &big).expect("the big log writes");
    let tail = read_tail(&log);
    assert_eq!(tail.len(), window, "a big file reads its last window");
    assert_eq!(tail, &big[big.len() - window..]);
}

/// The early exit's death note is its last lines (plan §6 P1's test list):
/// a real child writes four lines and exits 3; the note is the status and
/// those lines, read back from the log file.
#[test]
fn an_early_exit_death_note_is_its_last_lines() {
    let dir = scratch_dir("logs_death");
    let req = SpawnRequest::new(
        vec![script("early_exit.sh").to_string_lossy().into_owned(), "3".to_string()],
        dir.join("logs"),
        "replica-0",
    );
    let mut child = spawn(&req).expect("the early-exit child spawns");
    let pid = child.pid();
    let status = child
        .wait_bounded(Duration::from_secs(10))
        .expect("the wait is bounded")
        .expect("the child exits early");
    assert_eq!(ExitSummary::of(&status).code, Some(3), "the child exits 3");

    let note = death_note_of(child.log_path(), &ExitSummary::of(&status));
    assert!(
        note.starts_with("the engine exited (code 3), last 4 log lines:"),
        "the note leads with the status and the count: {note}"
    );
    for line in ["first line", "second line", "ERR the pack is missing", "last line"] {
        assert!(note.contains(line), "the log's lines are the note: {note}");
    }
    assert!(
        note.ends_with("last line"),
        "the note ends with the log's last line: {note}"
    );

    let tree = read_tree(pid).expect("the tree reads");
    assert_eq!(tree, vec![pid], "the child left no descendants: {tree:?}");
}

/// True when the process `pid` is gone: /proc has no entry for it.
fn gone(pid: u32) -> bool {
    !Path::new(&format!("/proc/{pid}")).exists()
}

/// Polls `cond` every 20 ms up to `bound`: every wait has a bound (plan
/// §7.5), and a test's waits are no exception.
fn wait_until(cond: impl Fn() -> bool, bound: Duration) -> bool {
    let deadline = Instant::now() + bound;
    loop {
        if cond() {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// The running cap of a log a running child holds (review B3): the spawn
/// hands the child the log's descriptor opened append (`process.py` L338,
/// L352-354), so a *rename* moves the directory entry and not the inode. The
/// child then goes on writing to `name.log.1` without bound - the cap caps
/// nothing - `name.log` no longer exists, so every later cap check reads
/// size 0 and never rotates again, and the death note reads the missing
/// `name.log` and answers "nothing in its log", losing the crash reason the
/// router reports.
///
/// And the cap has to actually cap (review R1): after the rotation
/// `name.log` is smaller than the cap, `.1` holds the bytes that were there,
/// and the child's later writes land in `name.log`. A truncate to the length
/// copied keeps exactly the bytes the copy just took, so `name.log` never
/// shrinks and every rotation duplicates the whole file.
///
/// The child here writes blocks of lines with a pause between them and holds
/// the descriptor the whole time; the blocks are smaller than the cap so the
/// assertions below land inside a pause and not while the child is still
/// filling the log.
#[test]
fn the_running_cap_caps_a_log_the_child_holds_open() {
    let dir = scratch_dir("logs_running_cap");
    let req = SpawnRequest::new(
        vec![script("chatty.sh").to_string_lossy().into_owned(), "100".to_string()],
        dir.join("logs"),
        "replica-0",
    );
    let mut child = spawn(&req).expect("the chatty child spawns");
    let pid = child.pid();
    let log = child.log_path().to_path_buf();
    let copy = dir.join("logs").join("replica-0.log.1");
    let cap = 4096u64;

    assert!(
        wait_until(
            || fs::metadata(&log).is_ok_and(|meta| meta.len() >= cap),
            Duration::from_secs(30)
        ),
        "the child writes past the cap while it holds the descriptor"
    );
    assert!(
        rotate_running(&log, cap).expect("the running cap runs"),
        "a log over the cap rotates"
    );

    // `.1` holds the bytes that were there, and `name.log` is back under the
    // cap: the rotation freed the log instead of keeping the bytes it copied
    // (review R1).
    let rotated = fs::metadata(&copy).expect("the rotated copy exists").len();
    assert!(
        rotated >= cap,
        "the rotated copy holds the log's bytes: {rotated} < {cap}"
    );
    let after = fs::metadata(&log).expect("name.log still exists").len();
    assert!(
        after < cap,
        "name.log is back under the cap after the rotation: {after} >= {cap}. A \
         truncate to the length copied keeps exactly the bytes just copied, so \
         the log never shrinks and every rotation duplicates the whole file \
         (review R1)"
    );
    assert!(
        log.exists(),
        "name.log is still there under the child's descriptor: a rename left it \
         missing and the death note would read nothing (review B3)"
    );

    assert!(
        wait_until(
            || fs::read_to_string(&log).is_ok_and(|text| text.contains("marker")),
            Duration::from_secs(30)
        ),
        "the child writes on to name.log after the rotation, not on to the copy"
    );
    assert_eq!(
        fs::metadata(&copy).expect("the copy still exists").len(),
        rotated,
        "the copy stopped growing: the cap caps"
    );

    // Every child a test starts is ended by the test.
    let bounds = StopBounds {
        quit: None,
        term: Duration::from_secs(5),
        kill: Duration::from_secs(5),
    };
    let outcome = stop(&mut child, &bounds).expect("the stop ladder runs");
    assert!(
        matches!(outcome, StopOutcome::Exited { .. }),
        "TERM ends the child: {outcome:?}"
    );
    assert!(wait_until(|| gone(pid), Duration::from_secs(10)), "the child is gone");
    let tree = read_tree(pid).expect("the tree reads");
    assert_eq!(tree, vec![pid], "the child left no descendants: {tree:?}");
}
