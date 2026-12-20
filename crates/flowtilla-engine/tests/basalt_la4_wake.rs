//! LA4 run R4 (logs/briefs/la4-r4-sleep.md), the wake half: a refusal that wakes the
//! engine back (the RAM check's `Refused`, P794-800), `wake` with its VRAM room check,
//! `resume` and `WAKE` (P807-827), a failed resume ending the engine where it sleeps
//! (P816-827, P2196-2205), `evict` of a sleeping engine (Python's `discard`, P691-702)
//! and the resume-before-QUIT of `unload` (P2192-2205) - over the `FakeDriver` and
//! (`tests/basalt_la4/sleep_engine.sh`: `SLEEP` answers `VRAM expert_slots=0 vram_free_mib=900`
//! - or `ERR no` with `--refuse-sleep` - and `WAKE`/`VRAM k` answer theirs).
//!
//! Every await sits under [`bounded`] and every started child carries a [`KillGuard`], as in
//! `tests/basalt_la4_cancel.rs`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, ParkOutcome, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::lines::Lines;
use flowtilla_engine::basalt::backend::session_task::ByteSink;
use flowtilla_engine::basalt::backend::state::Bounds;
use flowtilla_engine::basalt::suspend::FakeDriver;
use flowtilla_engine::outcome::{EngineError, ShortCard};
use flowtilla_engine::process::tree;

/// The bound of every await: the slowest case is the plant-mutated unload's full stop ladder
/// plus the stub's stream.
const WAIT: Duration = Duration::from_secs(30);

/// The replica every lease of this file names.
const REPLICA: u64 = 7;

/// The per-card footprint the injected reader measures after a SLEEP - what the wake's
/// VRAM room check reads.
const FOOTPRINT: &[(u32, u64)] = &[(0, 900)];

/// One await under [`WAIT`]: a test that outlives it fails instead of hanging.
macro_rules! bounded {
    ($wait:expr) => {
        tokio::time::timeout(WAIT, $wait)
            .await
            .expect("the test stayed inside its bound")
    };
}

/// A scratch dir of one test under `logs/tmp/` (no `/tmp`; `logs/` is git-ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_la4_wake")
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

/// The park's time bounds shrunk (the plants make one unload run its full ladder, and no
/// test of this file may wait on a production 20 s rung).
fn bounds() -> Bounds {
    Bounds {
        ready_s: Duration::from_secs(10),
        quit_s: Duration::from_secs(1),
        term_s: Duration::from_secs(1),
        kill_s: Duration::from_secs(2),
    }
}

/// The park check that always fits (and says so with the measurement it was asked with).
fn park_yes() -> flowtilla_engine::backend::ParkCheck {
    Box::new(|_| true)
}

/// The park check that always refuses.
fn park_no() -> flowtilla_engine::backend::ParkCheck {
    Box::new(|_| false)
}

/// The drop guard that ends the child when an assertion below fails.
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

/// One running SOLO sleep-stub engine with its session task and its fake driver.
struct Engine {
    backend: BasaltBackend,
    dir: PathBuf,
    log: PathBuf,
    fake: FakeDriver,
    _guard: KillGuard,
}

impl Engine {
    /// Start the stub (extra `words` reach it after `--serve`), attach a session task, and
    /// hand in the fake driver and the `[0 -> 900 MiB]` footprint reader.
    async fn start(name: &str, fake: FakeDriver, words: &[&str]) -> Self {
        let dir = scratch(name);
        let log = dir.join("stdin.log");
        let mut all: Vec<String> = words.iter().map(|word| (*word).to_string()).collect();
        all.extend(["--log".to_string(), log.display().to_string()]);
        let footprint: Vec<(u32, u64)> = FOOTPRINT.to_vec();
        let (backend, inbox) = BasaltBackend::new(stub_path(), dir.clone(), "engine", None, options(&dir));
        let backend = backend
            .with_bounds(bounds())
            .with_driver(Arc::new(fake.clone()))
            .with_parked_reader(Arc::new(move |_| footprint.clone()));
        let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
        let report: SpawnReport = Box::new(move |spawned| {
            let _ = tx.send(spawned);
        });
        let spec = LaunchSpec::new("A", "/packs/A.basalt").with_engine_words(all);
        let ready = bounded!(backend.start(&spec, Generation(1), report)).expect("the stub reaches READY");
        let spawned = seen.try_recv().expect("on_spawn ran before start returned");
        let guard = KillGuard::new(spawned.pids[0]);
        assert_eq!(ready.slots, 0, "the sleep stub is a solo engine");
        let lines: Lines = inbox.try_recv().expect("the Lines were handed out");
        let sinks: flowtilla_engine::basalt::backend::session_task::SinkMaker =
            Arc::new(|_, _| Box::new(ByteSink::new()));
        backend
            .spawn_session(lines, &ready, REPLICA, sinks)
            .expect("the task attaches to the running process");
        Self {
            backend,
            dir,
            log,
            fake,
            _guard: guard,
        }
    }

    /// A working fake driver (nothing refused, nothing called yet).
    async fn stub(name: &str, words: &[&str]) -> Self {
        Self::start(name, FakeDriver::new(), words).await
    }

    /// What the engine read on stdin, in order.
    async fn wait_log(&self, wanted: &str) {
        let started = std::time::Instant::now();
        loop {
            let log = std::fs::read_to_string(&self.log).unwrap_or_default();
            if log.lines().any(|line| line == wanted) {
                return;
            }
            assert!(started.elapsed() < WAIT, "{wanted:?} never reached the engine: {log}");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    fn stdin_log(&self) -> String {
        std::fs::read_to_string(&self.log).unwrap_or_default()
    }

    /// The engine ends and the exit is reported: the child is gone.
    async fn expect_exited(self) {
        let exit = bounded!(self.backend.exited());
        assert_eq!(exit.generation, Generation(1), "the exit of the started generation");
    }
}

/// The RAM check refuses after the cache is down: WAKE goes back out, the park answers
/// `Refused`, and the driver was never asked (the engine is as it was - awake).
#[tokio::test]
async fn a_refused_ram_check_wakes_the_engine() {
    let engine = Engine::stub("ram-refused", &[]).await;
    let outcome = bounded!(engine.backend.park(park_no())).expect("the park answers its outcome");
    assert_eq!(outcome, ParkOutcome::Refused, "the core's RAM books refused the park");
    engine.wait_log("SLEEP").await;
    engine.wait_log("WAKE").await;
    assert!(
        engine.fake.calls().is_empty(),
        "the driver never ran: {:?}",
        engine.fake.calls()
    );
    bounded!(engine.backend.vram(Some(7))).expect("the engine is awake again");
    assert!(
        bounded!(engine.backend.unload()).is_ok(),
        "an awake engine unloads on QUIT"
    );
    engine.expect_exited().await;
}
/// A wake whose VRAM room check refuses never reaches the driver: `WakeBlocked`, nothing
/// changed, the engine is still parked - and a wake with room then runs (plant (b): no
/// resume before the VRAM check).
#[tokio::test]
async fn a_blocked_wake_never_resumes() {
    let engine = Engine::stub("wake-blocked", &[]).await;
    let outcome = bounded!(engine.backend.park(park_yes())).expect("the park runs");
    assert!(matches!(outcome, ParkOutcome::Parked(_)), "a free run parks");
    let error = bounded!(engine.backend.wake(&[(0, 10)])).expect_err("10 MiB free cannot take back 900");
    assert_eq!(
        error,
        EngineError::WakeBlocked {
            short: vec![ShortCard {
                card: 0,
                need_mib: 900,
                free_mib: 10,
                holders: vec![],
            }],
        },
        "the short card is named with who lacks how much"
    );
    assert_eq!(
        engine.fake.calls(),
        vec!["suspend"],
        "the refusal never touched the driver"
    );
    assert_eq!(
        engine.stdin_log().lines().filter(|line| *line == "WAKE").count(),
        0,
        "a blocked wake sends nothing"
    );
    bounded!(engine.backend.wake(&[(0, 900)])).expect("900 free takes back 900");
    assert_eq!(
        engine.fake.calls(),
        vec!["suspend", "resume"],
        "the engine was still parked and woke now"
    );
    engine.wait_log("WAKE").await;
    assert!(
        bounded!(engine.backend.unload()).is_ok(),
        "an awake engine unloads on QUIT"
    );
    engine.expect_exited().await;
}
/// A resume that fails ends the engine where it sleeps and answers `Died`: its GPU state
/// cannot come back, so the next request starts a fresh one.
#[tokio::test]
async fn a_failed_resume_ends_the_engine() {
    let fake = FakeDriver::new();
    let engine = Engine::start("resume-failed", fake, &[]).await;
    bounded!(engine.backend.park(park_yes())).expect("the park runs");
    engine
        .fake
        .refuse_resume("the driver could not restore the engine's GPU state");
    let error = bounded!(engine.backend.wake(&[(0, 1000)])).expect_err("the state cannot come back");
    assert_eq!(
        error,
        EngineError::Died {
            note: "the driver could not restore the engine's GPU state".to_string(),
        },
        "EngineDied carries the driver's why"
    );
    assert_eq!(
        engine.fake.calls(),
        vec!["suspend", "resume"],
        "the resume ran before the end"
    );
    engine.expect_exited().await;
    let _ = engine.dir;
}
/// `evict` of a parked engine: killed where it sleeps - no resume, no QUIT - and then
/// unloaded (Python's `discard`, P691-702).
#[tokio::test]
async fn evict_kills_a_parked_engine_where_it_sleeps() {
    let engine = Engine::stub("evict-parked", &[]).await;
    bounded!(engine.backend.park(park_yes())).expect("the park runs");
    bounded!(engine.backend.evict()).expect("the eviction ends it");
    assert_eq!(
        engine.fake.calls(),
        vec!["suspend"],
        "the sleeping state is never restored"
    );
    let log = engine.stdin_log();
    assert!(log.lines().any(|line| line == "SLEEP"), "it slept first: {log}");
    assert!(
        !log.lines().any(|line| line == "QUIT"),
        "killed where it sleeps, not QUIT: {log}"
    );
    engine.expect_exited().await;
    let _ = engine.dir;
}
/// `unload` of a sleeping engine resumes it first - QUIT runs CUDA calls - before its
/// close ladder (plant (c): no unload of a sleeping engine without the resume).
#[tokio::test]
async fn unload_resumes_a_sleeping_engine_first() {
    let engine = Engine::stub("unload-parked", &[]).await;
    bounded!(engine.backend.park(park_yes())).expect("the park runs");
    bounded!(engine.backend.unload()).expect("the engine comes back for its QUIT");
    assert_eq!(
        engine.fake.calls(),
        vec!["suspend", "resume"],
        "close resumes before its ladder"
    );
    engine.wait_log("QUIT").await;
    engine.expect_exited().await;
}
