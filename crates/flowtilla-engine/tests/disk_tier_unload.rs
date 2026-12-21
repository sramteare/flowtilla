//! A disk-tier engine's `Backend::unload` waits past the plain `QUIT_S`
//! (20 s) for its conversation write, as
//! `serve/engine/process.py::ProcessEngine.close` does with `QUIT_DISK_S`
//! (300 s) when `--conversation-cache-disk-mib` is set. The stub
//! `tests/basalt_la4/slow_quit_engine.sh` sleeps `--quit-s` seconds
//! between `QUIT` and its `SAVED`, and only logs a `TERM` - so an unload
//! that reached the `TERM` rung before the save would show `TERM` in
//! the log and fail here.
//!
//! The test takes the stub's own 25 s timing (real time, under 40 s
//! wall): no paused clock can speed a child process, and the rung
//! under test is `Bounds::production`'s pick for the disk-tier launch,
//! not an injected bound.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::state::{Bounds, RunState};
use flowtilla_engine::process::tree;

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/disk_tier_unload")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap_or_else(|why| panic!("the scratch dir creates under logs/tmp: {why}"));
    dir
}

fn stub(name: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/basalt_la4")
        .join(name)
        .display()
        .to_string()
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

struct SpawnReportIn(std::sync::mpsc::Sender<Spawned>);

impl SpawnReportIn {
    fn into_report(self) -> SpawnReport {
        Box::new(move |spawned| {
            let _ = self.0.send(spawned);
        })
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

#[tokio::test]
async fn disk_tier_unload_waits_past_twenty_seconds_for_the_save() {
    let dir = scratch("disk");
    let log = dir.join("stub.log");
    let words = vec![
        "--conversation-cache-disk-mib".to_string(),
        "1024".to_string(),
        "--quit-s".to_string(),
        "25".to_string(),
        "--log".to_string(),
        log.display().to_string(),
    ];
    // The production rung pick for this launch: `QUIT_DISK_S` (300 s),
    // not `QUIT_S` (20 s). Only the readiness bound is shortened, so a
    // hung start still fails fast.
    let mut bounds = Bounds::production(&words);
    bounds.ready_s = Duration::from_secs(5);
    assert_eq!(
        bounds.quit_s,
        Duration::from_secs(flowtilla_engine::bounds::QUIT_DISK_S),
        "a `--conversation-cache-disk-mib 1024` launch picks the disk rung"
    );
    let (backend, _inbox) = BasaltBackend::new(stub("slow_quit_engine.sh"), dir.clone(), "engine", None, options(&dir));
    let backend = backend.with_bounds(bounds);
    let (tx, rx) = std::sync::mpsc::channel::<Spawned>();
    let spec = LaunchSpec::new("A", "/packs/A.basalt").with_engine_words(words);
    let _ready = tokio::time::timeout(
        Duration::from_secs(10),
        backend.start(&spec, Generation(1), SpawnReportIn(tx).into_report()),
    )
    .await
    .expect("the start is bounded")
    .expect("the stub reaches READY");
    let spawned = rx.try_recv().expect("on_spawn ran before start returned");
    let _guard = KillGuard::new(spawned.pids[0]);

    let started = Instant::now();
    let outcome = tokio::time::timeout(Duration::from_secs(40), backend.unload())
        .await
        .expect("the unload is bounded at 40 s wall");
    let waited = started.elapsed();
    outcome.unwrap_or_else(|why| panic!("the disk-tier rung waits out the 25 s save: {why:?}"));
    assert!(
        waited >= Duration::from_secs(25),
        "the unload waited for the save (past the plain 20 s rung): {waited:?}"
    );
    assert!(
        waited < Duration::from_secs(40),
        "the unload finished inside 40 s wall: {waited:?}"
    );
    assert!(
        matches!(backend.state(), RunState::Exited { by_request: true, .. }),
        "the child ended on the unload's word: {:?}",
        backend.state()
    );
    let text = std::fs::read_to_string(&log).unwrap_or_default();
    assert!(text.contains("QUIT"), "the stub received QUIT: {text}");
    assert!(text.contains("SAVED"), "the save completed: {text}");
    assert!(!text.contains("TERM"), "the save was never cut by TERM: {text}");
}
