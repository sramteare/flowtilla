//! LA4 fix run fc, items 4-6 (`logs/briefs/la4-fix-c-sleep-conv.md`): the wake
//! half of the sleep family. Python's `Service._wake_vram_check` asks
//! `vram.free_mib` per card and calls a card short only when that number is
//! known and below the need (`basalt @ 0db0a4faa, serve/service.py` 853-855);
//! THIS adapter books a card the free list omits as 0 MiB free - short - an
//! intentional divergence kept by the integrator's round-2 decision: refusing
//! a wake beats risking an OOM, and the `Backend` trait's free list has no
//! "unknown free" value. A failed `suspend.resume` and any WAKE answer but
//! its VRAM line take `asleep = False`, `_silent(why)` and `EngineDied`
//! (`serve/engine/process.py` P816-827) - and the wake keeps the engine
//! "waking" until the WAKE has answered, so no retry can find it "awake"
//! without the WAKE ever having been sent.
//!
//! Every await sits under [`bounded`] and every started child carries a
//! [`KillGuard`], as in `tests/basalt_la4_sleep.rs`.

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
use flowtilla_engine::generate::{GenRequest, GenStream, Lease, Prompt};
use flowtilla_engine::outcome::{EngineError, ShortCard};
use flowtilla_engine::process::tree;

/// The bound of every await.
const WAIT: Duration = Duration::from_secs(30);

/// The replica every test of this file names.
const REPLICA: u64 = 7;

/// The per-card footprint the injected reader measures after a SLEEP.
const FOOTPRINT: &[(u32, u64)] = &[(0, 900)];

/// One await under [`WAIT`]: a test that outlives it fails instead of hanging.
macro_rules! bounded {
    ($wait:expr) => {
        match tokio::time::timeout(WAIT, $wait).await {
            Ok(got) => got,
            Err(_elapsed) => panic!("the test stayed inside its bound"),
        }
    };
}

/// A scratch dir of one test under `logs/tmp/` (no `/tmp`; `logs/` is git-ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_la4_fix_fc_wake")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    match std::fs::create_dir_all(&dir) {
        Ok(()) => {}
        Err(e) => panic!("the scratch dir creates under logs/tmp: {e}"),
    }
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

/// The park check that always fits.
fn park_yes() -> flowtilla_engine::backend::ParkCheck {
    Box::new(|_| true)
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
    log: PathBuf,
    fake: FakeDriver,
    _guard: KillGuard,
}

impl Engine {
    /// Start the stub (extra `words` reach it after `--serve`), attach a session
    /// task, hand in the fake driver and the `[0 -> 900 MiB]` footprint reader.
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
        let ready = match bounded!(backend.start(&spec, Generation(1), report)) {
            Ok(ready) => ready,
            Err(e) => panic!("the stub reaches READY: {e:?}"),
        };
        let spawned = match seen.try_recv() {
            Ok(spawned) => spawned,
            Err(e) => panic!("on_spawn ran before start returned: {e:?}"),
        };
        let guard = KillGuard::new(spawned.pids[0]);
        let lines: Lines = match inbox.try_recv() {
            Ok(lines) => lines,
            Err(e) => panic!("the Lines were handed out: {e:?}"),
        };
        let sinks: flowtilla_engine::basalt::backend::session_task::SinkMaker =
            Arc::new(|_, _| Box::new(ByteSink::new()));
        match backend.spawn_session(lines, &ready, REPLICA, sinks) {
            Some(_) => {}
            None => panic!("the task attaches to the running process"),
        }
        Self {
            backend,
            log,
            fake,
            _guard: guard,
        }
    }

    /// A working fake driver (nothing refused, nothing called yet).
    async fn stub(name: &str, words: &[&str]) -> Self {
        Self::start(name, FakeDriver::new(), words).await
    }

    /// Park this engine (the fits check always fits).
    async fn park(&self) {
        match bounded!(self.backend.park(park_yes())) {
            Ok(ParkOutcome::Parked(_)) => {}
            other => panic!("a free run parks: {other:?}"),
        }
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
            bounded!(tokio::time::sleep(Duration::from_millis(10)));
        }
    }

    /// A request on this engine, as the backend answers it: on a running engine
    /// the stub streams one token per window, so the control lines stay busy for
    /// seconds after the first delta; on a sleeping one the gate of fix run fb2
    /// (item S2) ends it with `Asleep` before it touches the engine.
    async fn generate(&self, max_new: u32) -> Result<GenStream, flowtilla_engine::outcome::EngineError> {
        bounded!(self.backend.generate(
            Lease {
                replica: REPLICA,
                generation: 1,
            },
            GenRequest {
                input: Prompt::Tokens(vec![65, 66, 67]),
                ..GenRequest::text(String::new(), max_new)
            }
        ))
    }

    /// The engine ends and the exit is reported: the child is gone.
    async fn expect_exited(self) {
        let exit = bounded!(self.backend.exited());
        assert_eq!(exit.generation, Generation(1), "the exit of the started generation");
    }
}

/// A wake given free figures for SOME cards: a parked card the free list omits
/// books 0 MiB free and IS short. Python (`basalt @ 0db0a4faa,
/// serve/service.py` 853-855: `if free is not None and free < need`) reads an
/// unknown `vram.free_mib` as `None` and does NOT call it short; the stricter
/// booking here is an intentional divergence kept by the integrator's round-2
/// decision (refusing a wake beats risking an OOM, and the `Backend` trait's
/// free list has no "unknown free" value).
#[tokio::test]
async fn a_card_the_free_list_omits_counts_as_short() {
    let engine = Engine::stub("unknown-free", &[]).await;
    engine.park().await;
    // The parked card is 0; the free list names only card 1: card 0 books 0
    // free against its 900 MiB need, and the wake refuses naming it.
    match bounded!(engine.backend.wake(&[(1, 1000)])) {
        Err(EngineError::WakeBlocked { short }) => {
            assert_eq!(
                short,
                vec![ShortCard {
                    card: 0,
                    need_mib: 900,
                    free_mib: 0,
                    holders: vec![],
                }],
                "the un-named card is short at 0 MiB free"
            );
        }
        other => panic!("a card the free list omits counts as short: {other:?}"),
    }
    assert_eq!(
        engine.fake.calls(),
        vec!["suspend"],
        "the refusal never touched the driver"
    );
    // The engine is still parked: naming its card's room wakes it.
    match bounded!(engine.backend.wake(&[(0, 1000)])) {
        Ok(()) => {}
        Err(e) => panic!("the engine stayed parked and woke now: {e:?}"),
    }
    assert_eq!(engine.fake.calls(), vec!["suspend", "resume"], "the wake ran");
    engine.wait_log("WAKE").await;
    assert!(
        matches!(bounded!(engine.backend.unload()), Ok(())),
        "the awake engine unloads"
    );
    engine.expect_exited().await;
}

/// A failed `resume` is Python's P825-827: `asleep = False`, `_silent(why)`
/// and `EngineDied` - the sleep book is cleared BEFORE the answer, so a retry
/// finds "nothing to wake" instead of an engine forever believed asleep, and
/// the silent note is what the death reads as. Red: the book keeps `asleep`,
/// the retry answers `Died` forever, and no silent note is stored.
#[tokio::test]
async fn a_failed_resume_clears_the_sleep_and_goes_silent() {
    let fake = FakeDriver::new();
    let engine = Engine::start("resume-failed-clears", fake, &[]).await;
    engine.park().await;
    let why = "the driver could not restore the engine's GPU state";
    engine.fake.refuse_resume(why);
    match bounded!(engine.backend.wake(&[(0, 1000)])) {
        Err(EngineError::Died { note }) => assert_eq!(note, why, "EngineDied carries the driver's why"),
        other => panic!("the state cannot come back: {other:?}"),
    }
    assert_eq!(
        engine.backend.death_note().as_deref(),
        Some(why),
        "the server ended the engine and the death note says why (P826)"
    );
    match bounded!(engine.backend.wake(&[(0, 1000)])) {
        Ok(()) => {}
        Err(e) => panic!("a retry after the ended wake finds nothing to wake: {e:?}"),
    }
    engine.expect_exited().await;
}

/// A WAKE can no longer find the control lines busy (the fix run fc M8 scenario
/// needed the request-side gate to be missing, and its own words said that gate
/// "is a later run's wiring"): with the gate in place (fix run fb2 item S2 -
/// `generate_engine` ends a request of a sleeping engine with `Asleep` at once)
/// a request never reaches the sleeping engine's control lines, exactly as in
/// Python, whose FIFO and `sleep_lock` hold requests back across the wake
/// (P812, P788-805). This pins the new shape: the request answers `Asleep`
/// while the engine sleeps and none of it reaches the engine's stdin, and the
/// wake of the still-sleeping engine lands clean (resume, then WAKE).
#[tokio::test]
async fn a_request_of_a_sleeping_engine_never_busy_wakes_it() {
    let engine = Engine::stub("gate-before-wake", &[]).await;
    engine.park().await;
    match engine.generate(200).await {
        Err(EngineError::Asleep) => {}
        other => panic!("the gate ends a request of a sleeping engine with `Asleep`: {other:?}"),
    }
    engine.wait_log("SLEEP").await;
    let stdin = std::fs::read_to_string(&engine.log).unwrap_or_default();
    assert!(
        !stdin
            .lines()
            .any(|line| line.starts_with("GEN") || line.starts_with("PROMPT")),
        "the refused request never reached the engine's stdin: {stdin}"
    );
    match bounded!(engine.backend.wake(&[(0, 1000)])) {
        Ok(()) => {}
        Err(e) => panic!("the sleep the gate kept intact wakes clean: {e:?}"),
    }
    assert_eq!(engine.fake.calls(), vec!["suspend", "resume"], "resume, then WAKE");
    engine.wait_log("WAKE").await;
    assert!(
        matches!(bounded!(engine.backend.unload()), Ok(())),
        "the awake engine unloads"
    );
    engine.expect_exited().await;
}

/// A short card the free list DOES name still blocks: the fix must not lose
/// the refusal for a card whose measured free is below the need.
#[tokio::test]
async fn a_measured_short_card_still_blocks_the_wake() {
    let engine = Engine::stub("known-short", &[]).await;
    engine.park().await;
    match bounded!(engine.backend.wake(&[(0, 10), (1, 100_000)])) {
        Err(EngineError::WakeBlocked { short }) => {
            assert_eq!(short.len(), 1, "only the measured card is short");
            assert_eq!(short[0].card, 0, "and it is the known one");
        }
        other => panic!("10 MiB free cannot take back 900: {other:?}"),
    }
    assert_eq!(
        engine.fake.calls(),
        vec!["suspend"],
        "the refusal never touched the driver"
    );
    // The refusal touched nothing, the engine is still parked: naming card 0's
    // room wakes it now.
    match bounded!(engine.backend.wake(&[(0, 1000)])) {
        Ok(()) => {}
        Err(e) => panic!("the engine stayed parked and woke now: {e:?}"),
    }
    assert_eq!(engine.fake.calls(), vec!["suspend", "resume"]);
    assert!(
        matches!(bounded!(engine.backend.unload()), Ok(())),
        "the awake engine unloads"
    );
    engine.expect_exited().await;
}
