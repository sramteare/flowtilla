//! LA4 fix run fe2 item 1 (c NEW-1, `logs/briefs/la4-fix-e2-sleep-book-ends.md`): an
//! engine being ended where it sleeps must never be published `Awake` while the kill is
//! in flight. Python's `discard` (`basalt @ 0db0a4faa, serve/engine/process.py` P691-702)
//! clears `asleep` and runs `proc.kill()`/`proc.wait(20)` INSIDE `with self.sleep_lock:`,
//! and `close` (P2196-2205) holds the same lock across its kill - so while the frozen
//! process dies, no request path is ever in the engine: the lock that keeps the sleep
//! family apart is what keeps requests out, and here that lock is the sleep book
//! (`SuspendBook::accepts_requests`, `session_wiring.rs`). Publishing `Awake` before the
//! kill ends removes exactly that hold: `generate` passes its gate and a `GEN` goes to an
//! engine that can never answer it. And a bare kill that fails must NOT leave the book
//! `Awake`, or the retried unload runs its QUIT ladder on a frozen engine - the thing the
//! bare kill exists to avoid (`_kill_silent` P2177-2179).
//!
//! The order is fixed by `#[tokio::test(flavor = "current_thread")]`: the evict task runs
//! to its first await (the bare kill handed to the owner thread), the test's `generate`
//! is `std::future::ready` (no yield), so the request provably lands inside the kill.
//!
//! The stub is `tests/basalt_la4/sleep_engine.sh` with `--frozen`: after a SLEEP it plays
//! the driver-frozen engine (QUIT and TERM change nothing, only a KILL ends it). Every
//! await sits under [`tokio::time::timeout`] and every child carries a [`KillGuard`], as
//! in `tests/basalt_la4_fix_fc_sleep.rs`.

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
use flowtilla_engine::basalt::backend::state::Bounds;
use flowtilla_engine::basalt::suspend::FakeDriver;
use flowtilla_engine::generate::{GenRequest, Lease, Prompt};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::process::tree;

/// The bound of every await in this file.
const WAIT: Duration = Duration::from_secs(30);

/// The bound of the request that must be answered at once (never a hang).
const REQUEST_S: Duration = Duration::from_secs(5);

/// The replica every lease of this file names.
const REPLICA: u64 = 7;

/// The per-card footprint the injected reader measures after a SLEEP.
const FOOTPRINT: &[(u32, u64)] = &[(0, 900)];

/// How many yields hand the evict its turn: one gets it to the await behind the kill,
/// the rest only let the owner thread's answer arrive (the state may not move before the
/// request below is asked).
const YIELDS: usize = 4;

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
        .join("../../logs/tmp/basalt_la4_fix_la4_fe2_end_not_awake")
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
    backend: Arc<BasaltBackend>,
    log: PathBuf,
    _guard: KillGuard,
    _dir: PathBuf,
}

impl Engine {
    /// Start the stub (extra `words` reach it after the engine words), attach a session
    /// task, hand in the fake driver and the `[0 -> 900 MiB]` footprint reader.
    async fn stub(name: &str, words: &[&str]) -> Self {
        let dir = scratch(name);
        let log = dir.join("stdin.log");
        let mut all: Vec<String> = words.iter().map(|word| (*word).to_string()).collect();
        all.extend(["--log".to_string(), log.display().to_string()]);
        let footprint: Vec<(u32, u64)> = FOOTPRINT.to_vec();
        let (backend, inbox) = BasaltBackend::new(stub_path(), dir.clone(), "engine", None, options(&dir));
        let backend = Arc::new(
            backend
                .with_bounds(bounds())
                .with_driver(Arc::new(FakeDriver::new()))
                .with_parked_reader(Arc::new(move |_| footprint.clone())),
        );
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
        backend
            .spawn_session(lines, &ready, REPLICA, sinks())
            .expect("the task attaches to the running process");
        Self {
            backend,
            log,
            _guard: guard,
            _dir: dir,
        }
    }

    fn stdin_log(&self) -> String {
        std::fs::read_to_string(&self.log).unwrap_or_default()
    }

    /// The gate's answer to one valid-lease request: after the fix `Asleep` (the engine
    /// is being ended where it sleeps, so the request is refused, "wake, then retry"),
    /// and its `GEN` never reaches the stub's stdin.
    async fn gate_answer(&self) -> EngineError {
        let answer = tokio::time::timeout(
            REQUEST_S,
            self.backend.generate(
                Lease {
                    replica: REPLICA,
                    generation: 1,
                },
                GenRequest {
                    input: Prompt::Tokens(vec![65, 66, 67]),
                    ..GenRequest::text(String::new(), 5)
                },
            ),
        )
        .await
        .expect("the request was answered at once, not held");
        match answer {
            Ok(_stream) => panic!("a request reached the engine while it was being killed"),
            Err(e) => e,
        }
    }
}

/// A request that arrives while the engine is being killed where it sleeps is `Asleep`,
/// never handed to the frozen process: today `evict_engine` publishes `Awake`
/// (`reset_for_spawn`) BEFORE `end_asleep().await`, so `accepts_requests()` is true over
/// the frozen engine and the gate lets the `GEN` through (the answer is `Ok(stream)`, or
/// `Died` once the owner has published `Exited`). Python's `discard` P691-702 kills inside
/// `sleep_lock`, so its request path is never in the engine while the frozen process dies.
#[tokio::test(flavor = "current_thread")]
async fn a_request_over_a_kill_in_flight_is_answered_asleep() {
    let engine = Engine::stub("kill-window", &["--frozen"]).await;
    let outcome = bounded!(engine.backend.park(park_yes())).expect("the park runs");
    assert!(
        matches!(outcome, ParkOutcome::Parked(_)),
        "the engine sleeps: {outcome:?}"
    );
    let evictor = Arc::clone(&engine.backend);
    let evict = tokio::spawn(async move { evictor.evict().await });
    // The evict task gets the turn: it claims the end and hands its bare KILL to the
    // owner thread, then parks on the kill's answer. Nothing else runs the book.
    for _ in 0..YIELDS {
        tokio::task::yield_now().await;
    }
    let answer = engine.gate_answer().await;
    assert!(
        matches!(answer, EngineError::Asleep),
        "the engine is being ended where it sleeps, so the request is `Asleep` (wake, then retry): {answer}"
    );
    let stdin = engine.stdin_log();
    assert!(
        !stdin
            .lines()
            .any(|line| line.starts_with("GEN") || line.starts_with("PROMPT")),
        "the refused request never reached the frozen engine's stdin: {stdin}"
    );
    assert!(
        stdin.lines().any(|line| line == "SLEEP"),
        "the engine slept before the end: {stdin}"
    );
    assert!(
        !stdin.lines().any(|line| line == "QUIT"),
        "killed where it sleeps, not QUIT: {stdin}"
    );
    assert!(
        bounded!(evict).expect("the evict task ran").is_ok(),
        "the bare kill ends the frozen engine"
    );
    bounded!(engine.backend.exited());
}
