//! LA4 fix run fa3 item 1 (M9 / la4d-1, `logs/briefs/la4-fix-a3-stdout-log.md`): with
//! `Stdout::Piped` the engine's non-protocol stdout lines must reach the engine log, as
//! Python's `log_unparsed` does for EVERY line - before READY in `_ready_pump` (P503) and after
//! READY in `_pump` (P521): "Write an engine stdout line the server does not parse to the engine
//! log, as it came" (`basalt @ 0db0a4faa, serve/engine/process.py` P141-151). The port had the
//! predicate (`reader::logged_unparsed`) and never called it, so those lines vanished.
//!
//! Every await sits under [`tokio::time::timeout`] and the child carries a [`KillGuard`].

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::process::tree;

#[path = "basalt_la4/write_stub.rs"]
mod write_stub;

/// The bound of every await in this file.
const WAIT: Duration = Duration::from_secs(25);

macro_rules! bounded {
    ($wait:expr) => {
        tokio::time::timeout(WAIT, $wait)
            .await
            .expect("the test stayed inside its bound")
    };
}

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_la4_fix_la4_fa3_stdout_log")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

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

/// An inline engine stub, executable, as the absolute `engine_bin` a [`BasaltBackend`] starts.
fn stub_script(dir: &Path, name: &str, body: &str) -> String {
    write_stub::write_stub(dir, name, body)
}

fn backend(bin: String, dir: &Path) -> BasaltBackend {
    BasaltBackend::new(bin, dir.to_path_buf(), "engine", None, options(dir)).0
}

/// The spawn report: the pid tree, as a channel the test reads once `start` comes back.
fn spawn_report() -> (SpawnReport, std::sync::mpsc::Receiver<Spawned>) {
    let (tx, rx) = std::sync::mpsc::channel();
    (
        Box::new(move |spawned| {
            let _ = tx.send(spawned);
        }),
        rx,
    )
}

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

/// Waits until the engine log holds `needle`, bounded 10 s.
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

/// M9: a non-protocol line BEFORE READY is in the engine log when the start comes back failed.
/// The line is the engine talking to its log (a device-side trap message, `log_unparsed`'s own
/// example); nothing else writes it there.
#[tokio::test]
async fn a_non_protocol_line_before_ready_reaches_the_log() {
    let dir = scratch("before-ready");
    let bin = stub_script(
        &dir,
        "trap_before_ready.py",
        "import sys
print('INFO engine=stub', flush=True)
print('trap: signal 11 in slot 3', flush=True)
sys.exit(1)
",
    );
    let backend = backend(bin, &dir);
    let (report, seen) = spawn_report();
    let _err = bounded!(backend.start(&LaunchSpec::new("A", "/packs/A.basalt"), Generation(1), report))
        .expect_err("an engine that dies before READY never starts");
    let log = dir.join("engine.log");
    let text = std::fs::read_to_string(&log).unwrap_or_default();
    assert!(
        text.contains("trap: signal 11 in slot 3\n"),
        "the unparsed line is in the engine log as it came, the log holds: {text:?}"
    );
    if let Ok(spawned) = seen.try_recv() {
        let _guard = KillGuard::new(spawned.pids[0]);
    }
}

/// M9: a non-protocol line AFTER READY is in the engine log too - `_pump`'s `log_unparsed`
/// (P521) runs on every pumped line, and the unparsed line keeps its own queue behaviour.
#[tokio::test]
async fn a_non_protocol_line_after_ready_reaches_the_log() {
    let dir = scratch("after-ready");
    let bin = stub_script(
        &dir,
        "garbage_after_ready.py",
        "import sys
print('INFO engine=stub batch_slots=1', flush=True)
print('READY 4096 stop', flush=True)
print('trap: signal 11 in slot 3', flush=True)
for line in sys.stdin:
    if line.strip() == 'QUIT':
        break
",
    );
    let backend = backend(bin, &dir);
    let (report, seen) = spawn_report();
    let _ready = match bounded!(backend.start(&LaunchSpec::new("A", "/packs/A.basalt"), Generation(1), report)) {
        Ok(ready) => ready,
        Err(e) => panic!(
            "{}",
            write_stub::start_failure(&e, &backend.state(), &dir.join("engine.log"))
        ),
    };
    let spawned = seen.try_recv().expect("the pid was reported");
    let _guard = KillGuard::new(spawned.pids[0]);
    let log = dir.join("engine.log");
    assert!(
        wait_contains(&log, "trap: signal 11 in slot 3\n").await,
        "the post-READY unparsed line reaches the engine log as it came"
    );
    bounded!(backend.unload()).expect("QUIT ends the stub");
}

/// R2-2: `_ready_pump` calls `log_unparsed` on EVERY pre-READY line (P503) - the good start
/// included, not only the failed one. The lines the handshake collected therefore stand in
/// the engine log already when `start` returns `Ok`.
#[tokio::test]
async fn a_pre_ready_junk_line_is_logged_by_a_good_start() {
    let dir = scratch("good-start");
    let bin = stub_script(
        &dir,
        "junk_then_ready.py",
        "import sys
print('trap: signal 11 in slot 3', flush=True)
print('INFO engine=stub batch_slots=1', flush=True)
print('READY 4096 stop', flush=True)
for line in sys.stdin:
    if line.strip() == 'QUIT':
        break
",
    );
    let backend = backend(bin, &dir);
    let (report, seen) = spawn_report();
    let _ready = match bounded!(backend.start(&LaunchSpec::new("A", "/packs/A.basalt"), Generation(1), report)) {
        Ok(ready) => ready,
        Err(e) => panic!(
            "{}",
            write_stub::start_failure(&e, &backend.state(), &dir.join("engine.log"))
        ),
    };
    let spawned = seen.try_recv().expect("the pid was reported");
    let _guard = KillGuard::new(spawned.pids[0]);
    let text = std::fs::read_to_string(dir.join("engine.log")).unwrap_or_default();
    assert!(
        text.contains("trap: signal 11 in slot 3\n"),
        "the pre-READY unparsed line is in the engine log when a good start returns, the log holds: {text:?}"
    );
    bounded!(backend.unload()).expect("QUIT ends the stub");
}

/// R2-2: the `READY 0` branch is the same Python failed start - one `max_context <= 0`
/// branch (P409-435) - so its collected lines reach the log too, and its words come from
/// the log the same way: `start_errors` empty, `start_last_line` the flushed line
/// (P431-434). The port refused with fixed words and lost the lines.
#[tokio::test]
async fn a_pre_ready_junk_line_is_logged_by_a_zero_ready_start() {
    let dir = scratch("zero-start");
    let bin = stub_script(
        &dir,
        "junk_then_zero.py",
        "import sys
print('trap: signal 11 in slot 3', flush=True)
print('READY 0 stop', flush=True)
for line in sys.stdin:
    if line.strip() == 'QUIT':
        break
",
    );
    let backend = backend(bin, &dir);
    let (report, seen) = spawn_report();
    let err = bounded!(backend.start(&LaunchSpec::new("A", "/packs/A.basalt"), Generation(1), report))
        .expect_err("READY 0 never starts");
    let note = match err {
        EngineError::Start(note) => note,
        other @ (EngineError::Died { .. }
        | EngineError::Stuck { .. }
        | EngineError::WakeBlocked { .. }
        | EngineError::Unsupported(_)
        | EngineError::Busy
        | EngineError::Asleep
        | EngineError::TimedOut { .. }
        | EngineError::ContextOverflow { .. }
        | EngineError::Failed { .. }) => panic!("the failure is a Start, not {other:?}"),
    };
    assert!(
        note.contains("trap: signal 11 in slot 3"),
        "the READY-0 refusal names the log's last line like the failed start (P431-434), the note is: {note:?}"
    );
    let text = std::fs::read_to_string(dir.join("engine.log")).unwrap_or_default();
    assert!(
        text.contains("trap: signal 11 in slot 3\n"),
        "the pre-READY unparsed line is in the engine log after the zero-ready start, the log holds: {text:?}"
    );
    if let Ok(spawned) = seen.try_recv() {
        let _guard = KillGuard::new(spawned.pids[0]);
    }
}
