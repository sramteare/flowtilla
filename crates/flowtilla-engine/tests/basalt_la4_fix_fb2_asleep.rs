//! LA4 fix run fb2 item 3 (S2, `logs/briefs/la4-fix-b2-session-wiring.md`): `generate_engine`
//! must not hand a request to an engine that is asleep or going to sleep. Python's service wakes
//! the engine before any request (`basalt @ 0db0a4faa, serve/service.py` 489-490:
//! `if getattr(self.engine, "asleep", False) is True: self._wake()`) and holds its FIFO across
//! the whole sleep (P788-805), so a request is never WRITTEN to a suspended process. The Rust
//! engine ends such a request at once with `EngineError::Asleep` ("wake, then retry", never a
//! client failure) - an intentional divergence from the FIFO hold, named in the code comment.
//!
//! Over the sleep stub (`tests/basalt_la4/sleep_engine.sh`) and `FakeDriver`, as
//! `tests/basalt_la4_sleep.rs` does: the stub logs every stdin line it read, so the record proves
//! the refused request never arrived. The going-to-sleep window is held open by a parked reader
//! that blocks (sync) inside the claimed sleep, which keeps the book `GoingToSleep`.
//!
//! Every await sits under [`tokio::time::timeout`] and every child carries a [`KillGuard`].

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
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

/// The bound of the request that must be refused at once (S2: an answer, never a hang).
const REQUEST_S: Duration = Duration::from_secs(5);

/// How long the park stays `GoingToSleep`: the injected footprint reader blocks this long
/// inside the claimed sleep, so the request under test provably lands in that window.
const HOLD: Duration = Duration::from_secs(1);

/// The replica every lease of this file names.
const REPLICA: u64 = 7;

/// The per-card footprint the injected reader measures after a SLEEP.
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
        .join("../../logs/tmp/basalt_la4_fix_fb2_asleep")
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

/// One running SOLO sleep-stub engine with its session task, its fake driver and its stdin log.
struct Engine {
    backend: Arc<BasaltBackend>,
    log: PathBuf,
    _guard: KillGuard,
    _dir: PathBuf,
}

impl Engine {
    /// Start the stub with the fake driver and the footprint reader: the reader blocks `HOLD`
    /// inside the claimed sleep and raises `entered` on entry (the going-to-sleep window); a
    /// plain reader is passed when `hold` is `None`.
    async fn start(name: &str, hold: Option<Arc<AtomicBool>>) -> Self {
        let dir = scratch(name);
        let log = dir.join("stdin.log");
        let words = vec!["--log".to_string(), log.display().to_string()];
        let footprint: Vec<(u32, u64)> = FOOTPRINT.to_vec();
        let (backend, inbox) = BasaltBackend::new(stub_path(), dir.clone(), "engine", None, options(&dir));
        let backend = backend
            .with_bounds(bounds())
            .with_driver(Arc::new(FakeDriver::new()))
            .with_parked_reader(Arc::new(move |_pid| {
                if let Some(flag) = &hold {
                    flag.store(true, Ordering::SeqCst);
                    std::thread::sleep(HOLD);
                }
                footprint.clone()
            }));
        let backend = Arc::new(backend);
        let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
        let report: SpawnReport = Box::new(move |spawned| {
            let _ = tx.send(spawned);
        });
        let spec = LaunchSpec::new("A", "/packs/A.basalt").with_engine_words(words);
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

    /// The refused-request shape of S2: the answer is `Asleep` within [`REQUEST_S`] (never a
    /// hang), and the engine's stdin record shows no `GEN`/`PROMPT` for it.
    async fn expect_asleep(&self) {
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
        .expect("the request was answered at once, not held")
        .expect_err("a sleeping engine takes no request");
        assert!(
            matches!(answer, EngineError::Asleep),
            "the request while the engine sleeps or goes to sleep is `Asleep` (wake, then retry): {answer}"
        );
        let stdin = self.stdin_log();
        assert!(
            !stdin
                .lines()
                .any(|line| line.starts_with("GEN") || line.starts_with("PROMPT")),
            "the refused request never reached the engine's stdin: {stdin}"
        );
    }

    /// The stub is woken (parked engines are closed through a resume) and ended.
    async fn finish(self) {
        bounded!(self.backend.unload()).expect("the close resumes and quits the stub");
        bounded!(self.backend.exited());
    }
}

/// Waits (bounded) until the park reached the footprint read: the book is `GoingToSleep` from
/// the claim on, so from here until the park lands the engine is "going to sleep".
async fn wait_entered(flag: &AtomicBool) {
    bounded!({
        async {
            while !flag.load(Ordering::SeqCst) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        }
    });
}

/// S2, the going-to-sleep half: a request that arrives while the backend is mid-sleep gets
/// `Asleep` within a timeout (no hang) and its `GEN` never reaches the stub's stdin. Python
/// would hold the FIFO and wake first (`serve/service.py` 489-490); the divergence (refuse,
/// retry after a wake) is in the fix's comment.
#[tokio::test(flavor = "multi_thread")]
async fn a_request_while_going_to_sleep_is_answered_asleep() {
    let entered = Arc::new(AtomicBool::new(false));
    let engine = Engine::start("going-to-sleep", Some(Arc::clone(&entered))).await;
    let sleeper = Arc::clone(&engine.backend);
    let park = tokio::spawn(async move { sleeper.park(park_yes()).await });
    wait_entered(&entered).await;
    engine.expect_asleep().await;
    let outcome = bounded!(park).expect("the park task ran").expect("the park landed");
    assert!(
        matches!(outcome, ParkOutcome::Parked(_)),
        "the sleep landed: {outcome:?}"
    );
    let stdin = engine.stdin_log();
    assert!(
        stdin.lines().any(|line| line == "SLEEP"),
        "the sleep itself reached the engine: {stdin}"
    );
    engine.finish().await;
}

/// S2, the asleep half: a request while the engine sleeps is `Asleep` at once, and its `GEN`
/// never reaches the frozen engine's stdin.
#[tokio::test]
async fn a_request_while_asleep_is_answered_asleep() {
    let engine = Engine::start("asleep", None).await;
    let outcome = bounded!(engine.backend.park(park_yes())).expect("the park runs");
    assert!(
        matches!(outcome, ParkOutcome::Parked(_)),
        "the park landed: {outcome:?}"
    );
    engine.expect_asleep().await;
    engine.finish().await;
}
