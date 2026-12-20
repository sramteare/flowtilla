//! LA4 run R4 (logs/briefs/la4-r4-sleep.md): the engine sleep family on the Basalt
//! backend - park/sleep (`SLEEP`, the fits check, `suspend` - P788-805),
//! `wake`/`wake_from_sleep` (VRAM check, `resume`, `WAKE` - P807-827), `evict` of a sleeping engine (P691-702), the
//! resume-before-QUIT of `unload` (P2196-2205), the `VRAM` command and its INFO update
//! (P778-781, P833-865) - over the `FakeDriver` and the sleep stub engine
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
use flowtilla_engine::generate::{GenEvent, GenRequest, GenStream, Lease, Prompt};
use flowtilla_engine::outcome::EngineError;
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
        .join("../../logs/tmp/basalt_la4_sleep")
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

    async fn generate(&self, max_new: u32) -> GenStream {
        bounded!(self.backend.generate(
            Lease {
                replica: REPLICA,
                generation: 1,
            },
            GenRequest::new(Prompt::Tokens(vec![65, 66, 67]), max_new)
        ))
        .expect("a lease of the running generation is taken")
    }

    /// The engine ends and the exit is reported: the child is gone.
    async fn expect_exited(self) {
        let exit = bounded!(self.backend.exited());
        assert_eq!(exit.generation, Generation(1), "the exit of the started generation");
    }
}

/// Park ok: `SLEEP` first (the fits check proves it: its line is in the engine's log and the
/// driver has heard nothing yet), then the driver's `suspend`, in that order; the outcome
/// carries the measurement and the `VRAM` line updated the INFO - and the `VRAM 50` command
/// before all of it applied its reserve.
#[tokio::test]
async fn park_sleeps_then_suspends_in_order() {
    let engine = Engine::stub("park-ok", &[]).await;
    bounded!(engine.backend.vram(Some(50))).expect("the reserve applies");
    assert_eq!(engine.backend.info().get("expert_slots").map(String::as_str), Some("2"));
    assert_eq!(
        engine.backend.info().get("vram_free_mib").map(String::as_str),
        Some("50")
    );
    let fake = engine.fake.clone();
    let log = engine.log.clone();
    let fits = Box::new(move |parked: flowtilla_engine::backend::Parked| {
        let seen = std::fs::read_to_string(&log).unwrap_or_default();
        assert!(
            seen.lines().any(|line| line == "SLEEP"),
            "SLEEP reached the engine before the fits check: {seen}"
        );
        assert!(
            fake.calls().is_empty(),
            "no driver call before the fits check: {:?}",
            fake.calls()
        );
        assert_eq!(
            parked.footprint_mib,
            FOOTPRINT.to_vec(),
            "fits is asked with the measurement"
        );
        true
    });
    let outcome = bounded!(engine.backend.park(fits)).expect("the park runs");
    let ParkOutcome::Parked(parked) = outcome else {
        panic!("a free run parks: {outcome:?}");
    };
    assert_eq!(parked.footprint_mib, FOOTPRINT.to_vec(), "the wake needs this back");
    assert!(parked.ram_mib.is_some(), "the sleeping process holds readable RAM");
    assert_eq!(
        engine.fake.calls(),
        vec!["suspend"],
        "SLEEP, then suspend - in that order"
    );
    engine.wait_log("SLEEP").await;
    assert_eq!(
        engine.backend.info().get("vram_free_mib").map(String::as_str),
        Some("900"),
        "the SLEEP line updated the INFO"
    );
    bounded!(engine.backend.wake(&[(0, 1000)])).expect("the free cards take the state back");
    assert_eq!(engine.fake.calls(), vec!["suspend", "resume"], "resume, then WAKE");
    engine.wait_log("WAKE").await;
    assert_eq!(
        engine.backend.info().get("expert_slots").map(String::as_str),
        Some("8"),
        "the WAKE line updated the INFO"
    );
    assert!(
        bounded!(engine.backend.unload()).is_ok(),
        "an awake engine unloads on QUIT"
    );
    engine.expect_exited().await;
    let _ = engine.dir;
}
/// The driver refuses the suspend: WAKE goes back out and the refusal's text is reported
/// (plant (a): WAKE after a refused suspend).
#[tokio::test]
async fn a_refused_suspend_wakes_the_engine() {
    let fake = FakeDriver::new();
    fake.refuse_suspend("no room in RAM");
    let engine = Engine::start("suspend-refused", fake, &[]).await;
    let error = bounded!(engine.backend.park(park_yes())).expect_err("the driver refused");
    assert_eq!(
        error,
        EngineError::Failed {
            status: None,
            kind: "engine_error".to_string(),
            message: "no room in RAM".to_string(),
        },
        "the driver's own text is reported"
    );
    engine.wait_log("SLEEP").await;
    engine.wait_log("WAKE").await;
    assert_eq!(
        engine.fake.calls(),
        vec!["suspend"],
        "the suspend was attempted and refused"
    );
    assert!(
        bounded!(engine.backend.unload()).is_ok(),
        "an awake engine unloads on QUIT"
    );
    engine.expect_exited().await;
}
/// A park while a request runs answers the retryable `Busy`: nothing reached the engine
/// or the driver; when the run ends, the park proceeds.
#[tokio::test]
async fn parking_while_a_request_runs_is_busy() {
    let engine = Engine::stub("park-busy", &[]).await;
    let mut stream = engine.generate(200).await;
    assert!(
        matches!(next_event(&mut stream).await, Some(GenEvent::Delta(_))),
        "the stub streams one token per window"
    );
    let outcome = bounded!(engine.backend.park(park_yes())).expect("a busy park answers its outcome");
    assert_eq!(
        outcome,
        ParkOutcome::Busy,
        "the FIFO holds the sleep back behind the run"
    );
    assert!(
        engine.fake.calls().is_empty(),
        "the refused park touched nothing: {:?}",
        engine.fake.calls()
    );
    assert!(
        !engine.stdin_log().lines().any(|line| line == "SLEEP"),
        "SLEEP was never written: {}",
        engine.stdin_log()
    );
    stream.cancel();
    while let Some(event) = next_event(&mut stream).await {
        if matches!(event, GenEvent::Done { .. }) {
            break;
        }
    }
    // The run's end frees the control lines; the retry then parks.
    let outcome = loop {
        let outcome = bounded!(engine.backend.park(park_yes())).expect("the park answers its outcome");
        if outcome == ParkOutcome::Busy {
            tokio::time::sleep(Duration::from_millis(25)).await;
            continue;
        }
        break outcome;
    };
    assert!(
        matches!(outcome, ParkOutcome::Parked(_)),
        "once the run ended the park ran: {outcome:?}"
    );
    engine.wait_log("SLEEP").await;
    assert_eq!(engine.fake.calls(), vec!["suspend"], "the driver saw one suspend");
    assert!(
        bounded!(engine.backend.unload()).is_ok(),
        "an awake engine unloads on QUIT"
    );
    engine.expect_exited().await;
}
/// A SLEEP the engine refuses with `ERR no` (`--refuse-sleep`) reports the engine's own
/// text and changes nothing: the driver never ran and the engine is awake as it was.
#[tokio::test]
async fn an_err_sleep_is_the_engines_own_refusal() {
    let engine = Engine::stub("err-sleep", &["--refuse-sleep"]).await;
    let error = bounded!(engine.backend.park(park_yes())).expect_err("the engine refused");
    assert_eq!(
        error,
        EngineError::Failed {
            status: None,
            kind: "engine_error".to_string(),
            message: "no".to_string(),
        },
        "the ERR line's text is the refusal"
    );
    assert!(
        engine.fake.calls().is_empty(),
        "the driver never ran: {:?}",
        engine.fake.calls()
    );
    engine.wait_log("SLEEP").await;
    assert!(
        !engine.stdin_log().lines().any(|line| line == "WAKE"),
        "no WAKE for a SLEEP that never happened"
    );
    bounded!(engine.backend.vram(Some(9))).expect("the engine is awake");
    assert!(
        bounded!(engine.backend.unload()).is_ok(),
        "an awake engine unloads on QUIT"
    );
    engine.expect_exited().await;
}

/// The stream's next event past the request's one `Counted` (TG1b-2): the engine's prompt
/// count goes out ahead of the first Delta, and what a test below reads is a Delta.
async fn next_event(stream: &mut flowtilla_engine::generate::GenStream) -> Option<GenEvent> {
    loop {
        let Ok(event) = tokio::time::timeout(std::time::Duration::from_secs(30), stream.next()).await else {
            return None;
        };
        if !matches!(event, Some(GenEvent::Counted { .. })) {
            return event;
        }
    }
}
