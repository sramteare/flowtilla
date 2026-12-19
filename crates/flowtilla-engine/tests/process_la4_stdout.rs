//! The opt-in piped stdout of the spawn (LA4 run 0,
//! `briefs/la4-r0-stdout-pipe.md`): the default keeps today's shape - stdout
//! and stderr are both the per-replica log - while `Stdout::Piped` hands the
//! caller the child's stdout as a pipe and still writes stderr to the log.
//!
//! Python: `ProcessEngine.__init__` gives the engine `stdout=PIPE` always and
//! sends stderr to the pipe only for a sink or a stamped log, to the log
//! otherwise (`serve/engine/process.py` L352-355). The stamping of each
//! stderr line is the Python's `stamped_writer` (L179-190) and stays a
//! follow-up here: it needs a thread per child.
//!
//! The children are the scripted shells of `tests/process_p1/` and one
//! `printf` shell, never a real engine.

// A test may expect: the children it starts are its own scripted shells, and
// a child that will not start is a bug in the test, not a case to answer for.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use flowtilla_engine::process::spawn::{spawn, SpawnRequest, Stdout};
use flowtilla_engine::process::tree::{identity, read_tree};

/// How long a bounded read or wait may take: the scripted children write
/// their lines and exit at once, so anything slower is the spawn's fault and
/// must fail the test instead of hanging it.
const BOUND: Duration = Duration::from_secs(10);

/// The scratch root: `logs/tmp/process_la4_stdout` (the task rule: no `/tmp`,
/// no `/dev/null`; `logs/` is git-ignored).
fn scratch_root(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/process_la4_stdout")
        .join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// The absolute path of a scripted child under `tests/process_p1/`.
fn script(name: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/process_p1")
        .join(name)
        .to_string_lossy()
        .into_owned()
}

/// The whole pipe, read to the child's EOF on a thread of its own: the read
/// is bounded, so a stdout that never closes fails the test instead of
/// parking it (the pattern of the engine's own bounded pipe reads).
///
/// # Panics
/// The bound ran out, or the pipe could not be read.
fn read_pipe_bounded<R>(mut pipe: R) -> Vec<u8>
where
    R: Read + Send + 'static,
{
    let (answered, reply) = mpsc::channel();
    thread::spawn(move || {
        let mut bytes = Vec::new();
        let read = pipe.read_to_end(&mut bytes).map(|_read| bytes);
        let _ = answered.send(read);
    });
    reply
        .recv_timeout(BOUND)
        .expect("the pipe answered within its bound: a stdout that never closes wedges the caller")
        .expect("the pipe reads")
}

/// The drop guard of a test's child (the pattern of
/// `tests/process_p1_spawn.rs`'s guard): a failing assertion above still ends
/// the child on unwind. The kill goes out only while the pid still carries
/// the start-time identity it had here - a recycled pid is a stranger's
/// number.
struct KillGuard {
    pid: u32,
    identity: Option<(u64, u32)>,
}

impl KillGuard {
    fn new(pid: u32) -> Self {
        Self {
            pid,
            identity: identity(pid),
        }
    }
}

impl Drop for KillGuard {
    fn drop(&mut self) {
        if self.identity.is_some_and(|id| identity(self.pid) == Some(id)) {
            let _ = std::process::Command::new("kill")
                .args(["-9", &self.pid.to_string()])
                .status();
        }
    }
}

/// The default is today's spawn: both streams in the log and no pipe in the
/// caller's hand (`docs/design.md` §5.1 "stdout+stderr to a per-replica log
/// file"; `process.py` L352-354 with the log as stdout and stderr).
#[test]
fn the_default_keeps_both_streams_in_the_log_and_hands_back_no_pipe() {
    let dir = scratch_root("default_to_log");
    let req = SpawnRequest::new(vec![script("both_streams.sh")], dir.join("logs"), "replica-0");
    assert_eq!(req.stdout, Stdout::Log, "the request's default is the log");

    let mut child = spawn(&req).expect("the scripted child spawns");
    let pid = child.pid();
    let _guard = KillGuard::new(pid);

    assert!(
        child.take_stdout().is_none(),
        "a stdout that went to the log has no pipe to hand back"
    );

    let status = child
        .wait_bounded(BOUND)
        .expect("the wait is bounded")
        .expect("the scripted child exits on its own");
    assert!(status.success(), "the scripted child exits 0");

    let log = fs::read_to_string(child.log_path()).expect("the log is readable");
    assert!(log.contains("to stdout"), "stdout is in the log: {log}");
    assert!(log.contains("to stderr"), "stderr is in the log: {log}");

    let tree = read_tree(pid).expect("the tree reads");
    assert_eq!(tree, vec![pid], "the child left no descendants: {tree:?}");
}

/// `Stdout::Piped`: the stdout line reaches the caller's pipe and is not in
/// the log, while stderr still is (the Python's `stdout=PIPE` with
/// `stderr=self.log`, `process.py` L353-354).
#[test]
fn the_piped_stdout_reaches_the_caller_and_not_the_log() {
    let dir = scratch_root("piped_stdout");
    let mut req = SpawnRequest::new(vec![script("both_streams.sh")], dir.join("logs"), "replica-0");
    req.stdout = Stdout::Piped;

    let mut child = spawn(&req).expect("the scripted child spawns");
    let pid = child.pid();
    let _guard = KillGuard::new(pid);

    let pipe = child
        .take_stdout()
        .expect("a piped spawn hands its stdout pipe to the caller");
    let stdout = String::from_utf8(read_pipe_bounded(pipe)).expect("the child writes text");
    assert!(stdout.contains("to stdout"), "the stdout line is in the pipe: {stdout}");
    assert!(!stdout.contains("to stderr"), "stderr is not in the pipe: {stdout}");

    let status = child
        .wait_bounded(BOUND)
        .expect("the wait is bounded")
        .expect("the scripted child exits on its own");
    assert!(status.success(), "the scripted child exits 0");

    let log = fs::read_to_string(child.log_path()).expect("the log is readable");
    assert!(log.contains("to stderr"), "stderr still goes to the log: {log}");
    assert!(
        !log.contains("to stdout"),
        "the piped stdout must not also reach the log: {log}"
    );

    let tree = read_tree(pid).expect("the tree reads");
    assert_eq!(tree, vec![pid], "the child left no descendants: {tree:?}");
}

/// The pipe carries bytes, not lines: `\r\n` arrives as written, so the
/// framing stays the reader's business (Basalt's protocol is read off the
/// pipe by the caller, `process.py` L353-355 and the frame pipes of L367).
#[test]
fn the_piped_stdout_carries_the_crlf_bytes_unchanged() {
    let dir = scratch_root("piped_crlf");
    let mut req = SpawnRequest::new(
        vec![
            "sh".to_string(),
            "-c".to_string(),
            "printf 'frame\\r\\nsecond\\r\\n'".to_string(),
        ],
        dir.join("logs"),
        "replica-0",
    );
    req.stdout = Stdout::Piped;

    let mut child = spawn(&req).expect("the scripted child spawns");
    let pid = child.pid();
    let _guard = KillGuard::new(pid);

    let pipe = child
        .take_stdout()
        .expect("a piped spawn hands its stdout pipe to the caller");
    assert_eq!(
        read_pipe_bounded(pipe),
        b"frame\r\nsecond\r\n",
        "the bytes reach the caller exactly as the child wrote them"
    );

    let status = child
        .wait_bounded(BOUND)
        .expect("the wait is bounded")
        .expect("the scripted child exits on its own");
    assert!(status.success(), "the scripted child exits 0");

    let tree = read_tree(pid).expect("the tree reads");
    assert_eq!(tree, vec![pid], "the child left no descendants: {tree:?}");
}
