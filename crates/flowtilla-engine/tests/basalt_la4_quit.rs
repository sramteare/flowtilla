//! LA4 run R5b part 2: a slow QUIT is not killed when the disk tier is on
//! (`basalt @ 0db0a4faa, serve/engine/process.py` 87-88: `QUIT_S` /
//! `QUIT_DISK_S`, and the `quit_s` pick of P302). The stub
//! `tests/basalt_la4/slow_quit_engine.sh` sleeps `--quit-s` seconds between
//! the QUIT and its `SAVED`, and a SIGTERM only logs `TERM` - the shape of
//! the engine that writes its conversations before it ends.
//!
//! The QUIT rung under test comes from [`BasaltBackend::with_bounds`]; the
//! production rule that RAISES that rung to `QUIT_DISK_S` for a disk-tier
//! launch is [`Bounds::production`], already covered by the unit tests of
//! `state.rs` (`the_disk_tier_raises_the_quit_rung`,
//! `defaults_are_the_bounds_constants`).
//!
//! Every await sits under [`bounded`] and every child carries a
//! [`KillGuard`].

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::state::{Bounds, RunState};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::process::tree;

/// The bound of every await: the longest wait here is the 3 s QUIT rung.
const WAIT: Duration = Duration::from_secs(25);

/// One await under [`WAIT`]: a test that outlives it fails instead of hanging.
macro_rules! bounded {
    ($wait:expr) => {
        match tokio::time::timeout(WAIT, $wait).await {
            Ok(outcome) => outcome,
            Err(_) => panic!("the test stayed inside its bound"),
        }
    };
}

/// A scratch dir of one test under `logs/tmp/` (no `/tmp`; `logs/` is
/// git-ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_la4_quit")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap_or_else(|why| panic!("the scratch dir creates under logs/tmp: {why}"));
    dir
}

/// One of the engine stubs of `tests/basalt_la4/`, as the absolute
/// `engine_bin` a [`BasaltBackend`] is built with.
fn stub(name: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/basalt_la4")
        .join(name)
        .display()
        .to_string()
}

/// The server's own switches: nothing on, no vision.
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

/// The spawn report: the [`Spawned`] it was handed, as a channel the test
/// reads once `start` returns.
fn spawn_report() -> (SpawnReportIn, std::sync::mpsc::Receiver<Spawned>) {
    let (tx, rx) = std::sync::mpsc::channel();
    (SpawnReportIn(tx), rx)
}

struct SpawnReportIn(std::sync::mpsc::Sender<Spawned>);

impl SpawnReportIn {
    fn into_report(self) -> SpawnReport {
        Box::new(move |spawned| {
            let _ = self.0.send(spawned);
        })
    }
}

/// The drop guard every started child gets: an assertion failing below
/// still ends the child on unwind.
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

/// Waits until the stub's log holds `needle`, bounded 10 s: false when it
/// never arrived.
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

/// The state, polled until it is `Exited` (bounded 10 s): the last answer.
async fn wait_exited(backend: &BasaltBackend) -> RunState {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let state = backend.state();
        if matches!(state, RunState::Exited { .. }) {
            return state;
        }
        if tokio::time::Instant::now() >= deadline {
            return state;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// One running slow-QUIT stub with its log path and guard.
struct Engine {
    backend: BasaltBackend,
    log: PathBuf,
    _guard: KillGuard,
}

impl Engine {
    /// Start the stub with a 1 s save on QUIT, under `bounds`.
    async fn start(name: &str, bounds: Bounds) -> Self {
        let dir = scratch(name);
        let log = dir.join("stub.log");
        let words = vec![
            "--conversation-cache-disk-mib".to_string(),
            "100".to_string(),
            "--quit-s".to_string(),
            "1".to_string(),
            "--log".to_string(),
            log.display().to_string(),
        ];
        let opts = options(&dir);
        let (backend, _inbox) = BasaltBackend::new(stub("slow_quit_engine.sh"), dir, "engine", None, opts);
        let backend = backend.with_bounds(bounds);
        let (report, seen) = spawn_report();
        let spec = LaunchSpec::new("A", "/packs/A.basalt").with_engine_words(words);
        let _ready = bounded!(backend.start(&spec, Generation(1), report.into_report()))
            .unwrap_or_else(|why| panic!("the stub reaches READY: {why:?}"));
        let spawned = seen
            .try_recv()
            .unwrap_or_else(|why| panic!("on_spawn ran before start returned: {why}"));
        Self {
            backend,
            log,
            _guard: KillGuard::new(spawned.pids[0]),
        }
    }

    async fn unload(&self) -> Result<(), EngineError> {
        bounded!(self.backend.unload())
    }
}

/// A disk-tier launch whose QUIT takes 1 s under a 3 s rung: the save is
/// never cut - `unload` is Ok, the log has `SAVED` and no `TERM`, and the
/// child ended on its own with code 0.
#[tokio::test]
async fn a_slow_quit_inside_its_rung_saves_and_ends_clean() {
    let engine = Engine::start(
        "inside",
        Bounds {
            ready_s: Duration::from_secs(2),
            quit_s: Duration::from_secs(3),
            term_s: Duration::from_millis(300),
            kill_s: Duration::from_millis(300),
        },
    )
    .await;
    engine
        .unload()
        .await
        .unwrap_or_else(|why| panic!("the 3 s QUIT rung waits out the 1 s save: {why:?}"));
    match wait_exited(&engine.backend).await {
        RunState::Exited { exit, by_request } => {
            assert!(by_request, "the unload asked for this end");
            assert!(
                exit.note.contains("code 0"),
                "the save ended on its own with code 0: {}",
                exit.note
            );
        }
        other @ (RunState::Down | RunState::Starting { .. } | RunState::Forked { .. } | RunState::Running { .. }) => {
            panic!("the child ended after its save: {other:?}");
        }
    }
    let text = std::fs::read_to_string(&engine.log).unwrap_or_default();
    assert!(
        text.contains("SAVED"),
        "the save completed, its word is in the log: {text}"
    );
    assert!(
        !text.contains("TERM"),
        "a save inside its rung is never threatened: {text}"
    );
}

/// The same engine under a 0.3 s rung: the rung runs out and the ladder
/// reaches the TERM rung - the log has `TERM`. This is also the proof the
/// test above can fail.
#[tokio::test]
async fn a_quit_past_its_rung_reaches_the_term_rung() {
    let engine = Engine::start(
        "past",
        Bounds {
            ready_s: Duration::from_secs(2),
            quit_s: Duration::from_millis(300),
            term_s: Duration::from_secs(2),
            kill_s: Duration::from_millis(300),
        },
    )
    .await;
    let _ = engine.unload().await;
    assert!(
        bounded!(wait_contains(&engine.log, "TERM")),
        "the rung ran out and TERM reached the stub: {}",
        std::fs::read_to_string(&engine.log).unwrap_or_default()
    );
}
