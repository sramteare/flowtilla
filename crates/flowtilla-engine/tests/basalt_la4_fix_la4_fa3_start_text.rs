//! LA4 fix run fa3 item 3 (la4a-3, `logs/briefs/la4-fix-a3-stdout-log.md`): the start-failure
//! text comes from the engine's log, not from the last stdout `ERR`: Python takes
//! `"; ".join` of the distinct `start_errors` (P431-432), else `start_last_line(log, log_start)`
//! or "the engine exited before it was ready" (P434), plus `start_failure_hint` (P435;
//! progress.py P19-34) (`basalt @ 0db0a4faa, serve/engine/process.py` P429-435). The port used
//! only the trailing stdout `ERR`. The log now holds the unparsed stdout lines too (item 1), so
//! the line the engine printed to be logged is also the line the start names.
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
        .join("../../logs/tmp/basalt_la4_fix_la4_fa3_start_text")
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

/// The engine's last log line names the failed start, and it outranks the trailing stdout `ERR`:
/// `start_errors` found none (the line is no engine error line), so `start_last_line` answers
/// it (P433-434). The unparsed line is in the log as it came (item 1).
#[tokio::test]
async fn the_start_failure_is_read_from_the_log() {
    let dir = scratch("start-from-log");
    let bin = stub_script(
        &dir,
        "trap_then_err.py",
        "import sys
print('INFO engine=stub', flush=True)
print('trap: signal 11 in slot 3', flush=True)
print('ERR boom', flush=True)
sys.exit(1)
",
    );
    let backend = backend(bin, &dir);
    let (report, seen) = spawn_report();
    let Err(err) = bounded!(backend.start(&LaunchSpec::new("A", "/packs/A.basalt"), Generation(1), report)) else {
        panic!(
            "{}",
            write_stub::start_failure(&"reached READY", &backend.state(), &dir.join("engine.log"))
        )
    };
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
        "the start names the engine's last log line, the note is: {note:?}"
    );
    assert!(
        !note.contains("boom"),
        "the log outranks the trailing stdout ERR (P431-434), the note is: {note:?}"
    );
    let text = std::fs::read_to_string(dir.join("engine.log")).unwrap_or_default();
    assert!(
        text.contains("trap: signal 11 in slot 3\n"),
        "the line is in the engine log as it came, the log holds: {text:?}"
    );
    if let Ok(spawned) = seen.try_recv() {
        let _guard = KillGuard::new(spawned.pids[0]);
    }
}

/// R2-1: a log line must never panic the start. The `ENGINE` regex needs `": "` after the
/// tag - `basalt` + `:` + the optional level + a space before the text - and `engine_line`
/// fullmatches it (`basalt @ 0db0a4faa, serve/util/loglevel.py` P22), so neither `basalt:`
/// (nothing after the colon) nor `basalt:é` (a multi-byte char where the space should be)
/// is an engine line: `start_errors` reads no error from them, and `start_last_line` answers
/// the last meaningful line - the `é` one (process.py P433-434). The port sliced one byte
/// past the colon and panicked on both shapes.
#[tokio::test]
async fn a_broken_engine_tag_is_no_error_and_no_panic() {
    let dir = scratch("broken-tag");
    let bin = stub_script(
        &dir,
        "broken_tag.py",
        "print('basalt:', flush=True)
print('basalt:é', flush=True)
raise SystemExit(1)
",
    );
    let backend = backend(bin, &dir);
    let (report, seen) = spawn_report();
    let Err(err) = bounded!(backend.start(&LaunchSpec::new("A", "/packs/A.basalt"), Generation(1), report)) else {
        panic!(
            "{}",
            write_stub::start_failure(&"reached READY", &backend.state(), &dir.join("engine.log"))
        )
    };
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
        note.contains("basalt:é"),
        "neither line is an engine line, so the start names the log's last line (P433-434), the note is: {note:?}"
    );
    assert!(
        !note.contains("the engine exited before it was ready"),
        "the log holds a line, so the default is not reached, the note is: {note:?}"
    );
    if let Ok(spawned) = seen.try_recv() {
        let _guard = KillGuard::new(spawned.pids[0]);
    }
}
