//! LA4 fix run fc, item 1 (S1/L14, `logs/briefs/la4-fix-c-sleep-conv.md`) and
//! the round-3 review item 7: Python holds `sleep_lock` across sleep, wake and
//! close (`basalt @ 0db0a4faa, serve/engine/process.py` P793, P812, P2196) and
//! the service holds its FIFO across a sleep (P788-805), so nothing ever runs
//! against a mid-sleep engine.
//! The Rust sleep must claim its state BEFORE the SLEEP command goes out, and a
//! second sleep, wake or close that arrives while one is in progress waits it
//! out (a watch, never a lock) instead of interleaving with it.
//!
//! Every await sits under [`bounded`] and every started child carries a
//! [`KillGuard`], as in `tests/basalt_la4_sleep.rs`.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, ParkCheck, ParkOutcome, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::lines::Lines;
use flowtilla_engine::basalt::backend::session_task::ByteSink;
use flowtilla_engine::basalt::backend::state::Bounds;
use flowtilla_engine::basalt::suspend::FakeDriver;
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
        .join("../../logs/tmp/basalt_la4_fix_fc_sleep")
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
fn park_yes() -> ParkCheck {
    Box::new(|_| true)
}

/// The lines that reached the engine's stdin log.
fn stdin_lines(path: &Path) -> Vec<String> {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .map(str::to_string)
        .collect()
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
    /// Start the stub, attach a session task, hand in the fake driver and the
    /// `[0 -> 900 MiB]` footprint reader.
    async fn stub(name: &str) -> Self {
        let dir = scratch(name);
        let log = dir.join("stdin.log");
        let all: Vec<String> = vec!["--log".to_string(), log.display().to_string()];
        let footprint: Vec<(u32, u64)> = FOOTPRINT.to_vec();
        let fake = FakeDriver::new();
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

    /// The engine ends and the exit is reported: the child is gone.
    async fn expect_exited(self) {
        let exit = bounded!(self.backend.exited());
        assert_eq!(exit.generation, Generation(1), "the exit of the started generation");
    }
}

/// A second park must wait for the first to finish rather than write its own
/// SLEEP while the first is between its SLEEP answer and the driver's suspend
/// (Python: one `sleep_lock`, P793; the FIFO, P788-805). When it lands the
/// engine already sleeps, so it answers the landed outcome WITHOUT a second
/// SLEEP (`serve/service.py` 884-889, the fix run fc review round 3). Red
/// (round 1): the second park answered `Busy` - and in the unguarded
/// interleaving its SLEEP reached the engine before the first park suspended.
#[tokio::test]
async fn a_second_park_waits_for_the_first() {
    let engine = Engine::stub("two-parks").await;
    let fits_b = Box::new(|_parked: flowtilla_engine::backend::Parked| {
        panic!("the waited second park found the engine asleep: it must ask no fits check")
    });
    // The first park is polled first: it claims and sends SLEEP, the second one
    // arrives while that is in flight.
    let (first, second) = tokio::join!(engine.backend.park(park_yes()), engine.backend.park(fits_b));
    for outcome in [first, second] {
        match outcome {
            Ok(ParkOutcome::Parked(_)) => {}
            other => panic!("both parks answered the landed outcome: {other:?}"),
        }
    }
    assert_eq!(
        engine.fake.calls(),
        vec!["suspend"],
        "the second park waited, found the engine asleep and froze nothing twice"
    );
    assert_eq!(
        stdin_lines(&engine.log)
            .iter()
            .filter(|line| line.as_str() == "SLEEP")
            .count(),
        1,
        "exactly one SLEEP: the second park never wrote a second one"
    );
    match bounded!(engine.backend.wake(&[(0, 1000)])) {
        Ok(()) => {}
        Err(e) => panic!("the shared sleep wakes: {e:?}"),
    }
    assert!(
        matches!(bounded!(engine.backend.unload()), Ok(())),
        "the awake engine unloads"
    );
    engine.expect_exited().await;
}

/// A sleep or park of an engine that ALREADY sleeps sends nothing: Python's
/// `Service.sleep` answers "asleep" without calling the engine when it already
/// sleeps (`basalt @ 0db0a4faa, serve/service.py` 884-889) and
/// `ProcessEngine.sleep` only ever sets `asleep` on success (P804). The fix run
/// fc review round 3. Red: the second park claims from `Asleep` and writes a
/// second SLEEP to the frozen engine (the ctl would then time out and mark a
/// still-suspended engine Awake).
#[tokio::test]
async fn a_second_park_of_an_asleep_engine_sends_nothing() {
    let engine = Engine::stub("asleep-twice").await;
    match bounded!(engine.backend.park(park_yes())) {
        Ok(ParkOutcome::Parked(_)) => {}
        other => panic!("the first park parked: {other:?}"),
    }
    // Already asleep: no SLEEP goes out, the engine stays asleep and the answer
    // is the landed outcome of the current kind (the trait has no "already
    // asleep" variant).
    match bounded!(engine.backend.park(park_yes())) {
        Ok(ParkOutcome::Parked(_)) => {}
        other => panic!("the second park answers already-asleep: {other:?}"),
    }
    match bounded!(engine.backend.sleep(park_yes())) {
        Ok(ParkOutcome::Slept) => {}
        other => panic!("the sleep of the sleeping answers Slept: {other:?}"),
    }
    assert_eq!(
        stdin_lines(&engine.log)
            .iter()
            .filter(|line| line.as_str() == "SLEEP")
            .count(),
        1,
        "exactly one SLEEP reached the engine"
    );
    assert_eq!(
        engine.fake.calls(),
        vec!["suspend"],
        "the engine was suspended once, not frozen a second time"
    );
    // The state stayed asleep: the wake that follows resumes and runs its WAKE.
    match bounded!(engine.backend.wake(&[(0, 1000)])) {
        Ok(()) => {}
        Err(e) => panic!("the still-asleep engine wakes: {e:?}"),
    }
    assert_eq!(engine.fake.calls(), vec!["suspend", "resume"], "the wake resumed");
    assert!(
        stdin_lines(&engine.log).iter().any(|line| line == "WAKE"),
        "the wake sent its WAKE"
    );
    assert!(
        matches!(bounded!(engine.backend.unload()), Ok(())),
        "the awake engine unloads"
    );
    engine.expect_exited().await;
}

/// A wake that arrives while a sleep is in flight waits for it and then wakes
/// what the sleep made (Python: the wake's `sleep_lock`, P812). Red: the wake
/// sees "not asleep", answers Ok and the driver never sees a `resume`.
#[tokio::test]
async fn a_wake_waits_for_a_sleep_in_flight() {
    let engine = Engine::stub("wake-over-sleep").await;
    // The park is polled first so the wake arrives mid-sleep.
    let (park, wake) = tokio::join!(engine.backend.park(park_yes()), engine.backend.wake(&[(0, 1000)]));
    match park {
        Ok(ParkOutcome::Parked(_)) => {}
        other => panic!("the park ran: {other:?}"),
    }
    match wake {
        Ok(()) => {}
        Err(e) => panic!("the waited wake woke the parked engine: {e:?}"),
    }
    assert_eq!(
        engine.fake.calls(),
        vec!["suspend", "resume"],
        "the wake waited for the sleep and then ran its resume"
    );
    assert!(
        stdin_lines(&engine.log).iter().any(|line| line == "WAKE"),
        "the waited wake sent its WAKE"
    );
    assert!(
        matches!(bounded!(engine.backend.unload()), Ok(())),
        "the awake engine unloads"
    );
    engine.expect_exited().await;
}

/// A close that arrives while a sleep is in flight waits for it, resumes the
/// parked engine and only then runs its QUIT ladder (Python: `close` under
/// `sleep_lock` too, P2196). Red: the close finds "not asleep", writes QUIT
/// mid-sleep and the engine dies without ever being resumed.
#[tokio::test]
async fn a_close_waits_for_a_sleep_in_flight() {
    let engine = Engine::stub("close-over-sleep").await;
    // The park is polled first so the close arrives mid-sleep.
    let (park, close) = tokio::join!(engine.backend.park(park_yes()), engine.backend.unload());
    match park {
        Ok(ParkOutcome::Parked(_)) => {}
        other => panic!("the park ran: {other:?}"),
    }
    assert!(matches!(close, Ok(())), "the waited close ends the engine: {close:?}");
    assert_eq!(
        engine.fake.calls(),
        vec!["suspend", "resume"],
        "the close resumed the parked engine before its ladder"
    );
    assert!(
        stdin_lines(&engine.log).iter().any(|line| line == "QUIT"),
        "the close ran its QUIT ladder"
    );
    engine.expect_exited().await;
}
