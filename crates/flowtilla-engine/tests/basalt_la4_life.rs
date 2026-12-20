//! LA4 run R1a: the life cycle of the Basalt engine-process backend
//! (`basalt::backend`) — start with the READY handshake, an engine that
//! dies before READY, the ready deadline, the fatal line after READY, the
//! once-per-generation `exited`, unload, and the post-READY `STATS` write.
//!
//! Every test runs a REAL child: the happy path is the conformance fake
//! (`conformance/fake-engine/fake_batch.py`) behind the `engine.sh` wrapper,
//! the failure shapes are the stubs of `tests/basalt_la4/`. The deadlines
//! come from [`BasaltBackend::with_bounds`] so no test waits for a
//! production bound, every await sits under [`bounded`], and every started
//! child carries a [`KillGuard`] so a failing assertion still ends it.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::lines::LinesInbox;
use flowtilla_engine::basalt::backend::state::Bounds;
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::process::tree;

/// The bound of every await in this file: the longest thing a test waits
/// for is a stop ladder of 750 ms or a stub's 10 s death poll.
const WAIT: Duration = Duration::from_secs(25);

/// One await under [`WAIT`]: a test that outlives it fails instead of hanging.
macro_rules! bounded {
    ($wait:expr) => {
        tokio::time::timeout(WAIT, $wait)
            .await
            .expect("the test stayed inside its bound")
    };
}

/// A scratch dir of one test under `logs/tmp/` (the task rule: no `/tmp`;
/// `logs/` is git-ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_la4_life")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// One of the engine stubs of `tests/basalt_la4/`, as the absolute
/// `engine_bin` a [`BasaltBackend`] is built with.
fn stub(name: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/basalt_la4")
        .join(name)
        .display()
        .to_string()
}

/// The server's own switches: nothing on, no vision, the conversation
/// folder in the test's scratch dir.
fn options(dir: &Path) -> BasaltOptions {
    BasaltOptions {
        grammar: false,
        more_samplers: false,
        gbnf_grammar: false,
        debug: false,
        vision: Vision::Off,
        cache_dir: dir.join("cache"),
    }
}

/// The spec of one engine: a pack path (readable or not - the stubs never
/// look at it) and the words the stub reads.
fn spec(words: &[&str]) -> LaunchSpec {
    LaunchSpec::new("A", "/packs/A.basalt").with_engine_words(words.iter().map(|word| (*word).to_string()).collect())
}

/// Test deadlines: a ready bound no stub outlives on purpose, and a stop
/// ladder short enough for the stubs that ignore QUIT.
fn short() -> Bounds {
    Bounds {
        ready_s: Duration::from_millis(250),
        quit_s: Duration::from_millis(150),
        term_s: Duration::from_millis(300),
        kill_s: Duration::from_millis(300),
    }
}

/// One backend over one stub, with its [`LinesInbox`].
fn backend(stub_name: &str, dir: &Path, bounds: Option<Bounds>) -> (BasaltBackend, LinesInbox) {
    let (backend, inbox) = BasaltBackend::new(stub(stub_name), dir.to_path_buf(), "engine", None, options(dir));
    let backend = match bounds {
        Some(bounds) => backend.with_bounds(bounds),
        None => backend,
    };
    (backend, inbox)
}

/// The spawn report: the [`Spawned`] it was handed, as a channel the test
/// reads once `start` returns.
fn spawn_report() -> (SpawnReportIn, std::sync::mpsc::Receiver<Spawned>) {
    let (tx, rx) = std::sync::mpsc::channel();
    (SpawnReportIn(tx), rx)
}

struct SpawnReportIn(std::sync::mpsc::Sender<Spawned>);

impl SpawnReportIn {
    fn into_report(self) -> SpawnReport {
        Box::new(move |spawned| {
            let _ = self.0.send(spawned);
        })
    }
}

/// The drop guard every started child gets: an assertion failing below
/// still ends the child on unwind. The kill only goes out while the pid
/// still carries its start-time identity (a recycled pid is a stranger's).
struct KillGuard {
    pid: u32,
    identity: Option<(u64, u32)>,
}

impl KillGuard {
    fn new(pid: u32) -> Self {
        Self {
            pid,
            identity: tree::identity(pid),
        }
    }
}

impl Drop for KillGuard {
    fn drop(&mut self) {
        if self.identity.is_some_and(|id| tree::identity(self.pid) == Some(id)) {
            let _ = Command::new("kill").args(["-9", &self.pid.to_string()]).status();
        }
    }
}

/// Waits until `/proc/<pid>` is gone, bounded 10 s: false when it never went.
async fn wait_gone(pid: u32) -> bool {
    let proc = PathBuf::from(format!("/proc/{pid}"));
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while proc.exists() {
        if tokio::time::Instant::now() >= deadline {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    true
}

/// Waits until the stub's log file holds `needle`, bounded 10 s.
async fn wait_contains(path: &Path, needle: &str) -> bool {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        if std::fs::read_to_string(path).unwrap_or_default().contains(needle) {
            return true;
        }
        if tokio::time::Instant::now() >= deadline {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// The happy path end to end: READY facts as `fake_batch` speaks them, the
/// `on_spawn` report, the [`Lines`](flowtilla_engine::basalt::backend::lines::Lines)
/// hand-off with one queue per `INFO batch_slots`, and an unload that ends
/// the child (twice asked is still Ok - nothing is left to release).
#[tokio::test]
async fn ready_then_unload_ends_the_engine() {
    let dir = scratch("ready");
    let (backend, inbox) = backend("engine.sh", &dir, None);
    let (report, seen) = spawn_report();
    let ready = bounded!(backend.start(&spec(&["--max-running", "2"]), Generation(1), report.into_report()))
        .expect("the fake reaches READY");
    assert_eq!(ready.slots, 2, "INFO batch_slots=2 opens two slots");
    assert_eq!(ready.max_context, 4096, "READY 4096 stop");
    assert_eq!(ready.info.get("engine").map(String::as_str), Some("0.0.1"));
    assert_eq!(ready.info.get("batch_slots").map(String::as_str), Some("2"));
    assert!(ready.capabilities.is_some(), "the backend reports its capabilities");
    let spawned = seen.try_recv().expect("on_spawn ran before start returned");
    assert_eq!(spawned.generation, Generation(1));
    assert!(!spawned.pids.is_empty(), "the pid tree is reported");
    let _guard = KillGuard::new(spawned.pids[0]);
    let lines = inbox.try_recv().expect("the Lines were handed out");
    assert_eq!(lines.slots.len(), 2, "one queue per batch slot");
    assert!(lines.can_stop, "the READY line said stop");
    bounded!(backend.unload()).expect("QUIT ends the fake");
    assert!(wait_gone(spawned.pids[0]).await, "the child is gone after unload");
    bounded!(backend.unload()).expect("an engine that is already gone is unloaded");
}

/// An engine that dies before READY: the start's `Start` carries the
/// trailing `ERR` line's text (process.py:425-431), and the child is gone.
#[tokio::test]
async fn an_engine_that_dies_before_ready_names_its_failure() {
    let dir = scratch("err");
    let (backend, _inbox) = backend("err_before_ready.sh", &dir, None);
    let (report, seen) = spawn_report();
    let err = bounded!(backend.start(&spec(&[]), Generation(1), report.into_report()))
        .expect_err("an engine that ERRs before READY never starts");
    match err {
        EngineError::Start(note) => assert!(note.contains("boom"), "the engine's own reason: {note}"),
        other @ (EngineError::Died { .. }
        | EngineError::Stuck { .. }
        | EngineError::WakeBlocked { .. }
        | EngineError::Unsupported(_)
        | EngineError::Busy
        | EngineError::Asleep
        | EngineError::TimedOut { .. }
        | EngineError::ContextOverflow { .. }
        | EngineError::Failed { .. }) => panic!("the failure is a Start, not {other:?}"),
    }
    let spawned = seen.try_recv().expect("the pid existed before the ERR came");
    assert_ne!(spawned.pids, Vec::<u32>::new(), "a pid was reported");
    let _guard = KillGuard::new(spawned.pids[0]);
    assert!(wait_gone(spawned.pids[0]).await, "the dead child is reaped");
}

/// The `ready_s` deadline: an engine that loads forever gets a
/// `TimedOut{op:"start"}` and the child the start made is ended.
#[tokio::test]
async fn a_ready_that_never_comes_times_out_and_ends_the_child() {
    let dir = scratch("never");
    let (backend, _inbox) = backend("never_ready.sh", &dir, Some(short()));
    let (report, seen) = spawn_report();
    let err = bounded!(backend.start(&spec(&[]), Generation(1), report.into_report()))
        .expect_err("the ready deadline must fire");
    match err {
        EngineError::TimedOut { op, after_s } => {
            assert_eq!(op, "start");
            assert_eq!(after_s, 1, "the rounded-up ready bound");
        }
        other @ (EngineError::Start(_)
        | EngineError::Died { .. }
        | EngineError::Stuck { .. }
        | EngineError::WakeBlocked { .. }
        | EngineError::Unsupported(_)
        | EngineError::Busy
        | EngineError::Asleep
        | EngineError::ContextOverflow { .. }
        | EngineError::Failed { .. }) => panic!("a ready deadline is a TimedOut, not {other:?}"),
    }
    let spawned = seen.try_recv().expect("the pid existed while the deadline waited");
    let _guard = KillGuard::new(spawned.pids[0]);
    assert!(wait_gone(spawned.pids[0]).await, "the timed-out child was ended");
}

/// `exited` reports every exit exactly ONCE: a second watcher waits for a
/// newer death, and after a restart it reports the new generation.
#[tokio::test]
async fn an_exit_is_reported_once_per_generation() {
    let dir = scratch("exited");
    let (backend, _inbox) = backend("engine.sh", &dir, None);
    let (report, seen) = spawn_report();
    let _ready = bounded!(backend.start(&spec(&["--max-running", "2"]), Generation(1), report.into_report()))
        .expect("the fake reaches READY");
    let first = seen.try_recv().expect("the pid was reported");
    let _guard = KillGuard::new(first.pids[0]);
    bounded!(backend.unload()).expect("QUIT ends the fake");
    let exit = bounded!(backend.exited());
    assert_eq!(exit.pid, first.pids[0], "the ended process");
    assert_eq!(exit.generation, Generation(1));
    assert!(
        tokio::time::timeout(Duration::from_secs(1), backend.exited())
            .await
            .is_err(),
        "the same exit is never reported twice"
    );
    // The same backend serves the next generation: the floor lets its exit
    // through without re-reporting the old one.
    let (report, seen) = spawn_report();
    let _ready = bounded!(backend.start(&spec(&["--max-running", "2"]), Generation(2), report.into_report()))
        .expect("the fake reaches READY again");
    let second = seen.try_recv().expect("the new pid was reported");
    let _guard2 = KillGuard::new(second.pids[0]);
    bounded!(backend.unload()).expect("QUIT ends the second fake");
    let exit = bounded!(backend.exited());
    assert_eq!(exit.generation, Generation(2), "the watcher waited for the NEW exit");
    assert_eq!(exit.pid, second.pids[0]);
}

/// A `FATAL_PREFIXES` line after READY ends the engine on its own (the
/// reader's terminate branch, process.py:546-554): the line goes to the
/// fatal queue, the state reports the exit, the child is gone, and every
/// queue sees EOF.
#[tokio::test]
async fn a_fatal_line_after_ready_ends_the_engine_unasked() {
    let dir = scratch("fatal");
    let (backend, inbox) = backend("fatal_after_ready.sh", &dir, Some(short()));
    let (report, seen) = spawn_report();
    let ready = bounded!(backend.start(&spec(&[]), Generation(1), report.into_report()))
        .expect("the stub reaches READY before its fatal line");
    assert_eq!(ready.slots, 1);
    let spawned = seen.try_recv().expect("the pid was reported");
    let _guard = KillGuard::new(spawned.pids[0]);
    let mut lines = inbox.try_recv().expect("the Lines were handed out");
    let fatal = bounded!(lines.fatal.recv()).expect("the fatal line reached its queue");
    assert_eq!(fatal.text, "ERR verify: timed out at layer 34");
    let exit = bounded!(backend.exited());
    assert_eq!(exit.pid, spawned.pids[0], "the fatal line ended it");
    assert!(
        wait_gone(spawned.pids[0]).await,
        "the engine is gone without being asked"
    );
    assert!(bounded!(lines.control.recv()).is_none(), "EOF closes the queues");
}

/// The `STATS` write after READY (process.py:485-491) reaches the engine:
/// `fake_batch` swallows STATS silently, so the logging stub proves it -
/// the file holds the line while the engine still runs, and `QUIT` after
/// the unload asked for it.
#[tokio::test]
async fn the_engine_is_asked_for_stats_after_ready() {
    let dir = scratch("stats");
    let log = dir.join("stdin.log");
    let (backend, _inbox) = backend("stats_logger.sh", &dir, Some(short()));
    let (report, seen) = spawn_report();
    let _ready = bounded!(backend.start(
        &spec(&["--stub-log", &log.display().to_string()]),
        Generation(1),
        report.into_report()
    ))
    .expect("the stub reaches READY");
    let spawned = seen.try_recv().expect("the pid was reported");
    let _guard = KillGuard::new(spawned.pids[0]);
    assert!(wait_contains(&log, "STATS").await, "STATS reached the engine's stdin");
    assert!(
        Path::new(&format!("/proc/{}", spawned.pids[0])).exists(),
        "the STATS write ended nothing"
    );
    bounded!(backend.unload()).expect("QUIT ends the stub");
    assert!(wait_gone(spawned.pids[0]).await);
    assert!(wait_contains(&log, "QUIT").await, "the unload wrote QUIT");
}

/// Review fix 1: the Python reads stdout with `encoding="utf-8",
/// errors="replace"` (process.py:355), so a byte that is not valid UTF-8
/// becomes U+FFFD and never ends the pipe. Before READY: a READY behind the
/// bad byte still starts the engine, and the broken INFO line is parsed
/// with its replacement character.
#[tokio::test]
async fn a_bad_utf8_byte_before_ready_still_starts_the_engine() {
    let dir = scratch("garbage_before");
    let (backend, inbox) = backend("garbage_before_ready.sh", &dir, Some(short()));
    let (report, seen) = spawn_report();
    let ready = bounded!(backend.start(&spec(&[]), Generation(1), report.into_report()))
        .expect("an invalid byte is U+FFFD, not the end of the engine");
    assert_eq!(ready.max_context, 4096, "the READY behind the bad byte arrived");
    let spawned = seen.try_recv().expect("the pid was reported");
    let _guard = KillGuard::new(spawned.pids[0]);
    let _lines = inbox.try_recv().expect("the Lines were handed out");
    // The broken INFO line was read whole (the handshake consumed it up to
    // READY, as it consumes every pre-READY line): its fact key carries the
    // replacement character, the rest of the line parsed normally.
    assert!(
        ready.info.get("garbage\u{FFFD}").map(String::as_str) == Some("1"),
        "errors=replace, info still parsed: {:?}",
        ready.info
    );
    bounded!(backend.unload()).expect("QUIT ends the stub");
    assert!(wait_gone(spawned.pids[0]).await);
}

/// The same bad byte AFTER READY: the pump replaces it, keeps reading (the
/// clean line behind it still arrives), and the engine is not reported
/// exited by a reader that saw one broken byte.
#[tokio::test]
async fn a_bad_utf8_byte_after_ready_does_not_end_the_reader() {
    let dir = scratch("garbage_after");
    let (backend, inbox) = backend("garbage_after_ready.sh", &dir, Some(short()));
    let (report, seen) = spawn_report();
    let _ready =
        bounded!(backend.start(&spec(&[]), Generation(1), report.into_report())).expect("the stub reaches READY");
    let spawned = seen.try_recv().expect("the pid was reported");
    let _guard = KillGuard::new(spawned.pids[0]);
    let mut lines = inbox.try_recv().expect("the Lines were handed out");
    let broken = bounded!(lines.control.recv()).expect("the broken line reached the control queue");
    assert!(broken.text.contains('\u{FFFD}'), "errors=replace: {:?}", broken.text);
    let after = bounded!(lines.control.recv()).expect("the reader kept reading past the broken byte");
    assert_eq!(after.text, "AFTER the broken byte");
    assert!(
        tokio::time::timeout(Duration::from_secs(1), backend.exited())
            .await
            .is_err(),
        "one broken byte does not end the engine"
    );
    bounded!(backend.unload()).expect("QUIT ends the stub");
    assert!(wait_gone(spawned.pids[0]).await);
}
