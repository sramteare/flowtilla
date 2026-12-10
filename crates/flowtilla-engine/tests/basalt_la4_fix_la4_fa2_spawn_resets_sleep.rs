//! LA4 fix run fa2, item 4 (S3): every spawn resets the sleep book. Python's
//! `ProcessEngine.__init__` sets `asleep = False` and `parked = None` on every
//! start (basalt @ 0db0a4faa, serve/engine/process.py P314-315; `restart()
//! re-runs this`, P468), so a fresh engine process never inherits the previous
//! process's sleep state. `start_engine` must call `reset_for_spawn()` at each
//! spawn.
//!
//! The stale book a normal close clears (close/evict/wake all reset it) can only
//! survive into a new start when the previous process dies on its OWN - a death
//! the owner reaps without touching the book. So: park the first engine (Asleep),
//! kill it, restart, and ask the fresh engine to park. With the spawn reset the
//! new engine sleeps for real (the driver is asked again); without it the backend
//! still believes the process sleeps and sends nothing to the new one.
//!
//! Every await sits under [`tokio::time::timeout`] and each child carries a
//! [`KillGuard`].

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, ParkCheck, ParkOutcome, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::lines::Lines;
use flowtilla_engine::basalt::backend::session_task::{ByteSink, SinkMaker};
use flowtilla_engine::basalt::backend::state::{Bounds, RunState};
use flowtilla_engine::basalt::suspend::FakeDriver;
use flowtilla_engine::process::tree;

const WAIT: Duration = Duration::from_secs(30);
const REPLICA: u64 = 7;
const FOOTPRINT: &[(u32, u64)] = &[(0, 900)];

macro_rules! bounded {
    ($wait:expr) => {
        tokio::time::timeout(WAIT, $wait)
            .await
            .expect("the test stayed inside its bound")
    };
}

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_la4_fix_la4_fa2_spawn_sleep")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

fn stub_path() -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/basalt_la4/sleep_engine.sh")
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

fn bounds() -> Bounds {
    Bounds {
        ready_s: Duration::from_secs(10),
        quit_s: Duration::from_secs(1),
        term_s: Duration::from_secs(1),
        kill_s: Duration::from_secs(2),
    }
}

fn park_yes() -> ParkCheck {
    Box::new(|_| true)
}

fn sinks() -> SinkMaker {
    Arc::new(|_, _| Box::new(ByteSink::new()))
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

/// Start one sleep-stub process and attach its session task; hands back the
/// child's pid and keeps the [`KillGuard`].
async fn start_generation(
    backend: &BasaltBackend,
    inbox: &flowtilla_engine::basalt::backend::lines::LinesInbox,
    log: &Path,
    generation: u64,
) -> (Spawned, KillGuard) {
    let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
    let report: SpawnReport = Box::new(move |spawned| {
        let _ = tx.send(spawned);
    });
    let words = vec!["--log".to_string(), log.display().to_string()];
    let spec = LaunchSpec::new("A", "/packs/A.basalt").with_engine_words(words);
    let ready = bounded!(backend.start(&spec, Generation(generation), report)).expect("the stub reaches READY");
    assert_eq!(ready.slots, 0, "the sleep stub is a solo engine");
    let spawned = seen.try_recv().expect("on_spawn ran before start returned");
    let guard = KillGuard::new(spawned.pids[0]);
    let lines: Lines = inbox.try_recv().expect("the Lines were handed out");
    backend
        .spawn_session(lines, &ready, REPLICA, sinks())
        .expect("the task attaches to the running process");
    (spawned, guard)
}

/// A process that died on its own while asleep leaves a stale sleep book; a new
/// start must clear it, so the fresh engine really sleeps on the next park.
#[tokio::test]
async fn a_spawn_after_a_stale_sleep_starts_with_an_awake_book() {
    let dir = scratch("stale-sleep");
    let log = dir.join("stdin.log");
    let fake = FakeDriver::new();
    let footprint: Vec<(u32, u64)> = FOOTPRINT.to_vec();
    let (backend, inbox) = BasaltBackend::new(stub_path(), dir.clone(), "engine", None, options(&dir));
    let backend = backend
        .with_bounds(bounds())
        .with_driver(Arc::new(fake.clone()))
        .with_parked_reader(Arc::new(move |_| footprint.clone()));

    let (spawned1, _guard1) = start_generation(&backend, &inbox, &log, 1).await;

    // Park the first engine: the book goes Asleep and the driver suspends once.
    let outcome = bounded!(backend.park(park_yes())).expect("the first park runs");
    assert!(
        matches!(outcome, ParkOutcome::Parked(_)),
        "the first engine parks: {outcome:?}"
    );
    assert_eq!(fake.calls(), vec!["suspend"], "the first engine was suspended");

    // End the first process ON ITS OWN (a death the owner reaps without touching
    // the sleep book) and wait for the backend to notice it.
    let _ = Command::new("kill")
        .args(["-9", &spawned1.pids[0].to_string()])
        .status();
    let started = std::time::Instant::now();
    while !matches!(backend.state(), RunState::Exited { .. }) {
        assert!(
            started.elapsed() < WAIT,
            "the death was never reported: {:?}",
            backend.state()
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    // Restart. A spawn resets the sleep book (Python's `__init__`), so the fresh
    // process is awake and really sleeps on the next park.
    let (_spawned2, _guard2) = start_generation(&backend, &inbox, &log, 2).await;
    let outcome = bounded!(backend.park(park_yes())).expect("the second park runs");
    assert!(
        matches!(outcome, ParkOutcome::Parked(_)),
        "the fresh engine parks for real, not a stale already-asleep answer: {outcome:?}"
    );
    assert_eq!(
        fake.calls(),
        vec!["suspend", "suspend"],
        "the new process really slept: the spawn reset the stale sleep book"
    );

    assert!(bounded!(backend.unload()).is_ok(), "QUIT ends the second engine");
    let _ = dir;
}
