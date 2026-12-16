//! CC1 sleep slice B: the sleep family over the FLOWTILLA fake
//! (`tools/fakes/fake_vision.py`, the separate script the extractor preserves -
//! `VERSION: flowtilla-mv1b-vision-v2` now carries the sleep modes), through
//! the production `BasaltBackend` and a [`FakeDriver`]: the conformance
//! dry-run of the sleep protocol without a GPU, the same shape
//! `tests/basalt_la4_sleep.rs` runs over `tests/basalt_la4/sleep_engine.sh`.
//!
//! The fake's reply strings are the reference's own (the file's header cites
//! them): `SLEEP` -> `VRAM expert_slots=0 vram_free_mib=900`,
//! `WAKE` -> `VRAM expert_slots=8 vram_free_mib=100`,
//! `VRAM [mib]` -> `VRAM expert_slots=2 vram_free_mib=<mib|0>`, and the
//! modes `--refuse-sleep` (`ERR no`), `--frozen` (QUIT/TERM ignored after a
//! SLEEP, only a KILL ends it) and `--mute-sleep` (SLEEP read, never
//! answered) mirror `sleep_engine.sh`'s.
//!
//! Every await sits under [`bounded`] and every started child carries a
//! [`KillGuard`], as in `tests/basalt_la4_sleep.rs`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, ParkOutcome, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::lines::Lines;
use flowtilla_engine::basalt::backend::session_task::{ByteSink, SinkMaker};
use flowtilla_engine::basalt::backend::state::Bounds;
use flowtilla_engine::basalt::suspend::FakeDriver;
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::process::tree;

/// The bound of every await.
const WAIT: Duration = Duration::from_secs(30);

/// The replica every lease of this file names.
const REPLICA: u64 = 7;

/// The per-card footprint the injected reader measures after a SLEEP.
const FOOTPRINT: &[(u32, u64)] = &[(0, 900)];

/// The control-command bound of the mute test: far past every other await, so
/// the SLEEP's silence is the test's bound to give, never the backend's.
const CTL: Duration = Duration::from_secs(30);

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
        .join("../../logs/tmp/basalt_cc1_sleep_fake")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// The Flowtilla fake's launcher: a scratch-dir wrapper that runs
/// `tools/fakes/fake_vision.py` with the engine words after `--serve` (the
/// `basalt_mv1b_enc.rs` shape).
fn fake_path() -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tools/fakes/fake_vision.py")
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

/// The park's time bounds shrunk, as the LA4 sleep tests' (a frozen engine's
/// unload runs the full stop ladder; no test may wait on a production rung).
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

/// One running fake engine with its session task and its fake driver.
struct Engine {
    backend: BasaltBackend,
    log: PathBuf,
    fake: FakeDriver,
    pid: u32,
    _guard: KillGuard,
}

impl Engine {
    /// Start the fake (extra `words` reach it after `--serve`), attach a
    /// session task, and hand in the fake driver and the footprint reader.
    async fn start(name: &str, words: &[&str], ctl: Option<Duration>) -> Self {
        let dir = scratch(name);
        let log = dir.join("stdin.log");
        let fake = FakeDriver::new();
        let mut all: Vec<String> = words.iter().map(|word| (*word).to_string()).collect();
        all.extend(["--log".to_string(), log.display().to_string()]);
        let footprint: Vec<(u32, u64)> = FOOTPRINT.to_vec();
        let bin = dir.join("run_engine.sh");
        std::fs::write(&bin, format!("#!/bin/sh\nexec python3 \"{}\" \"$@\"\n", fake_path()))
            .expect("the wrapper script writes into the scratch dir");
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755))
                .expect("the wrapper script is executable");
        }
        let (backend, inbox) =
            BasaltBackend::new(bin.display().to_string(), dir.clone(), "engine", None, options(&dir));
        let mut backend = backend
            .with_bounds(bounds())
            .with_driver(Arc::new(fake.clone()))
            .with_parked_reader(Arc::new(move |_| footprint.clone()));
        if let Some(ctl) = ctl {
            backend = backend.with_ctl_timeout(ctl);
        }
        let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
        let report: SpawnReport = Box::new(move |spawned| {
            let _ = tx.send(spawned);
        });
        let spec = LaunchSpec::new("A", "/packs/A.basalt").with_engine_words(all);
        let ready = bounded!(backend.start(&spec, Generation(1), report)).expect("the fake reaches READY");
        let spawned = seen.try_recv().expect("on_spawn ran before start returned");
        let guard = KillGuard::new(spawned.pids[0]);
        assert_eq!(ready.slots, 0, "the fake runs as a solo engine");
        let lines: Lines = inbox.try_recv().expect("the Lines were handed out");
        let sinks: SinkMaker = Arc::new(|_, _| Box::new(ByteSink::new()));
        backend
            .spawn_session(lines, &ready, REPLICA, sinks)
            .expect("the task attaches to the running process");
        Self {
            backend,
            log,
            fake,
            pid: spawned.pids[0],
            _guard: guard,
        }
    }

    /// What the engine read on stdin, in order.
    fn stdin_log(&self) -> String {
        std::fs::read_to_string(&self.log).unwrap_or_default()
    }

    /// The engine ends and the exit is reported: the child is gone.
    async fn expect_exited(self) {
        let exit = bounded!(self.backend.exited());
        assert_eq!(exit.generation, Generation(1), "the exit of the started generation");
    }
}

/// The dry-run's heart (Python: `test_sleep.py::IdleSleep::test_sleeps_when_idle_and_the_next_request_wakes_it`'s
/// engine half, `SleepyEngine.sleep`/`wake` over the control commands): `SLEEP`
/// answered with the reference's VRAM line, the driver's `suspend` after it,
/// and `WAKE` answering the wake - the fake's strings parse exactly where the
/// real engine's do (`process.py:783-865`'s control commands).
#[tokio::test]
async fn sleep_and_wake_through_the_production_backend() {
    let engine = Engine::start("sleep-wake", &[], Some(CTL)).await;
    let outcome = bounded!(engine.backend.sleep(park_yes())).expect("the SLEEP fits and answers");
    assert!(
        matches!(outcome, ParkOutcome::Slept),
        "the fake's VRAM line answers the sleep: {outcome:?}"
    );
    assert_eq!(
        engine.fake.calls(),
        vec!["suspend"],
        "the driver suspended after the SLEEP"
    );
    engine.backend.wake_from_sleep().await.expect("the WAKE answers");
    assert_eq!(
        engine.fake.calls(),
        vec!["suspend", "resume"],
        "the driver resumed on the wake"
    );
    let log = engine.stdin_log();
    let sleep_at = log.lines().position(|line| line == "SLEEP");
    let wake_at = log.lines().position(|line| line == "WAKE");
    assert!(sleep_at.is_some(), "the engine read the SLEEP: {log}");
    assert!(wake_at.is_some(), "the engine read the WAKE: {log}");
    assert!(wake_at > sleep_at, "SLEEP before WAKE, in that order: {log}");
    bounded!(engine.backend.unload()).expect("the awake engine unloads on QUIT");
    engine.expect_exited().await;
}

/// `--refuse-sleep`: the fake's `ERR no` is the engine's own refusal - the
/// same shape `tests/basalt_la4_sleep.rs::an_err_sleep_is_the_engines_own_refusal`
/// pins over `sleep_engine.sh` - and the driver never runs.
#[tokio::test]
async fn a_refused_sleep_is_the_engines_own_refusal() {
    let engine = Engine::start("refuse-sleep", &["--refuse-sleep"], Some(CTL)).await;
    let error = bounded!(engine.backend.sleep(park_yes())).expect_err("the fake refused");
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
    assert!(
        engine.stdin_log().contains("SLEEP"),
        "the SLEEP reached the fake: {}",
        engine.stdin_log()
    );
    bounded!(engine.backend.unload()).expect("an awake engine unloads on QUIT");
    engine.expect_exited().await;
}

/// `--mute-sleep` with a short control bound: the SLEEP is read and never
/// answered, and the backend's control timeout retires it - the fake stands in
/// for the driver-frozen engine whose SLEEP goes silent (the LA4 fe2 fix's
/// shape, over the Flowtilla fake instead of `sleep_engine.sh`).
#[tokio::test]
async fn a_muted_sleep_times_out_on_the_control_bound() {
    let ctl = Duration::from_millis(300);
    let engine = Engine::start("mute-sleep", &["--mute-sleep"], Some(ctl)).await;
    let result = bounded!(engine.backend.sleep(park_yes()));
    assert!(
        matches!(
            &result,
            Err(EngineError::Died { note }) if note.contains("did not answer the SLEEP")
        ),
        "the silent SLEEP retires the engine on the control bound: {result:?}"
    );
    assert!(
        engine.stdin_log().contains("SLEEP"),
        "the SLEEP was read before the silence: {}",
        engine.stdin_log()
    );
    assert!(
        engine.fake.calls().is_empty(),
        "a silent SLEEP never reaches the driver: {:?}",
        engine.fake.calls()
    );
    // The retired engine's exit is reported: the control bound's death ends
    // the process, as the LA4 fe2 fix's abandoned sleep does.
    engine.expect_exited().await;
}

/// `--frozen` + a sleeping engine's unload: the close's resume-before-QUIT
/// ladder (`sleep_end.rs`'s `close_engine`, Python `process.py` P2192-2240) -
/// the resume is the DRIVER's call (no WAKE command: a frozen process cannot
/// run one), then the QUIT rung goes out and the frozen fake ignores it, the
/// TERM rung only logs, and the KILL ends it: a server shutdown over an
/// asleep engine ends the process without ever leaving it asleep-and-running.
#[tokio::test]
async fn a_frozen_engine_is_resumed_before_quit_and_dies_only_on_kill() {
    let engine = Engine::start("frozen", &["--frozen"], Some(CTL)).await;
    let outcome = bounded!(engine.backend.sleep(park_yes())).expect("the SLEEP answers");
    assert!(matches!(outcome, ParkOutcome::Slept), "{outcome:?}");
    let pid = engine.pid;
    let unloaded = bounded!(engine.backend.unload());
    assert!(
        matches!(unloaded, Ok(())),
        "the frozen engine's unload ends on the KILL rung: {unloaded:?}"
    );
    assert!(
        tree::identity(pid).is_none(),
        "the frozen engine is gone after the unload: pid {pid}"
    );
    assert!(
        engine.fake.calls().contains(&"resume"),
        "the close resumed through the driver before the ladder: {:?}",
        engine.fake.calls()
    );
    let log = engine.stdin_log();
    assert!(log.contains("QUIT"), "the QUIT rung went out: {log}");
    assert!(log.contains("TERM"), "the TERM rung went out: {log}");
    assert!(
        !log.lines().any(|line| line == "WAKE"),
        "the close sends no WAKE command - the resume is the driver's: {log}"
    );
}
