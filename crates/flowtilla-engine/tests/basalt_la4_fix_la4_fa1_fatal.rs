//! LA4 fix run fa1 item 2 (M5, `logs/briefs/la4-fix-a1-owner.md`): the pump's FATAL branch
//! must end the engine the way Python does - a bare SIGTERM, never a QUIT. Python's `_pump`
//! stores the note (`basalt @ 0db0a4faa, serve/engine/process.py` P549), marks the engine
//! ended at once (P550) and calls `proc.terminate()` (P552): no QUIT is ever written for a
//! FATAL line. `stop_fatal` sent `Stop{bare:false}` - the FULL ladder, QUIT first - and its
//! comment claimed the Python's `terminate()` "means the full ladder", which the Python does
//! not say.
//!
//! The test runs a stub that logs every stdin line BEFORE it emits its FATAL line: the log
//! must hold the post-READY `STATS` (the door works) and must never hold `QUIT`. Every await
//! sits under [`tokio::time::timeout`] and the child carries a [`KillGuard`].

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::state::Bounds;
use flowtilla_engine::process::tree;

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
        .join("../../logs/tmp/basalt_la4_fix_la4_fa1_fatal")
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

/// The stub: READY, then it READS and LOGS one stdin line (the post-READY `STATS`), and only
/// then emits the FATAL line, and keeps logging every further stdin line until it dies. The
/// log therefore proves what the engine was sent before it was ended: with the full ladder
/// it holds the `QUIT` the FATAL path must never write.
fn logging_stub(dir: &Path) -> (String, PathBuf) {
    let path = dir.join("fatal_stdin_logger.py");
    std::fs::write(
        &path,
        r"#!/usr/bin/env python3
import os, sys, time
args = sys.argv[1:]
log = open(args[args.index('--log') + 1], 'a')
print('INFO engine=stub', flush=True)
print('READY 4096 stop', flush=True)
first = sys.stdin.readline()
log.write(first.strip() + '\n')
log.flush()
print('ERR verify: timed out at layer 34', flush=True)
for line in sys.stdin:
    log.write(line.strip() + '\n')
    log.flush()
    if line.strip() == 'QUIT':
        os._exit(0)
time.sleep(600)
",
    )
    .expect("the stub script writes");
    std::fs::set_permissions(
        &path,
        <std::fs::Permissions as std::os::unix::fs::PermissionsExt>::from_mode(0o755),
    )
    .expect("the stub script is executable");
    let log = dir.join("stdin.log");
    (path.display().to_string(), log)
}

/// Test deadlines: a stop ladder short enough for the stub that dies on TERM.
fn short() -> Bounds {
    Bounds {
        ready_s: Duration::from_millis(250),
        quit_s: Duration::from_millis(150),
        term_s: Duration::from_millis(300),
        kill_s: Duration::from_millis(300),
    }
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

/// M5: the FATAL line after READY ends the engine with TERM (the stub dies on the SIGTERM
/// the Python sends, P552) and writes NO QUIT to its stdin: the stub logs every line it is
/// sent, and the log holds the `STATS` while a `QUIT` in it fails the test (that is the
/// full-ladder stop the Python's `terminate()` never is).
#[tokio::test]
async fn the_fatal_line_sends_no_quit() {
    let dir = scratch("fatal-no-quit");
    let (bin, log) = logging_stub(&dir);
    let (backend, _inbox) = BasaltBackend::new(bin, dir.clone(), "engine", None, options(&dir));
    let backend = backend.with_bounds(short());
    let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
    let report: SpawnReport = Box::new(move |spawned| {
        let _ = tx.send(spawned);
    });
    let spec =
        LaunchSpec::new("A", "/packs/A.basalt").with_engine_words(vec!["--log".to_string(), log.display().to_string()]);
    let _ready =
        bounded!(backend.start(&spec, Generation(1), report)).expect("the stub reaches READY before its fatal line");
    let spawned = seen.try_recv().expect("the pid was reported");
    let _guard = KillGuard::new(spawned.pids[0]);
    let exit = bounded!(backend.exited());
    assert_eq!(exit.pid, spawned.pids[0], "the fatal line ended it");
    assert!(
        wait_gone(spawned.pids[0]).await,
        "the TERM the FATAL path sends ended it"
    );
    assert!(
        wait_contains(&log, "STATS").await,
        "the post-READY STATS reached the engine's stdin: the door works, so a missing QUIT below is the fix, not a deaf stub"
    );
    let stdin = std::fs::read_to_string(&log).unwrap_or_default();
    assert!(
        !stdin.contains("QUIT"),
        "the FATAL path must be TERM then KILL with no QUIT (P552), the engine logged: {stdin:?}"
    );
}
