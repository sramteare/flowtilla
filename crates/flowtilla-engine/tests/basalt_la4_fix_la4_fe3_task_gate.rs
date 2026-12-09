//! LA4 fix run fe3 (brief `logs/briefs/la4-fix-e3-task-gate.md`, DS re-check b NEW-1): the
//! session task must check the sleep book itself at the moment a core would start.
//! `generate_engine` answers `Asleep` from `SuspendBook::accepts_requests`
//! (`session_wiring.rs`), but that ask and `SuspendBook::claim_sleep` are not one step: a
//! request can pass the gate while the book is `Awake`, a sleep then claims, its `SLEEP` goes
//! out and its answer clears `Task::ctl_pending`, and only then does the session task take the
//! request - and start a core on the engine the driver is about to freeze.
//!
//! Python has no such window: the whole sleep, from the `SLEEP` command to `asleep = True`,
//! runs inside one `with self.sleep_lock:` (`basalt @ 0db0a4faa, serve/engine/process.py`
//! P788-805, `sleep_lock` at P793) and its docstring says "Caller holds the service FIFO and
//! the control lines" - a request either ran before the FIFO was taken or waits for the wake.
//! Here the session task is the one place every request and every control command passes
//! through in order, so it reads the SAME state the claim sets before it opens a core.
//!
//! The window is opened from the inside: the park's `fits` check is asked exactly between the
//! `SLEEP` answer (which cleared `ctl_pending`) and the driver's suspend, so the request
//! submitted from there is the one that passed the `generate_engine` gate before the claim.
//!
//! The stub is `tests/basalt_la4/sleep_engine.sh` with `--log` (it logs every stdin line it
//! read), `FakeDriver` and the attached session, as `tests/basalt_la4_fix_fc_sleep.rs` does.
//! Every await sits under [`tokio::time::timeout`] and every child carries a [`KillGuard`].

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, ParkCheck, ParkOutcome, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::lines::Lines;
use flowtilla_engine::basalt::backend::session_task::{ByteSink, SessionHandle, SessionRequest, SinkMaker};
use flowtilla_engine::basalt::backend::state::Bounds;
use flowtilla_engine::basalt::suspend::FakeDriver;
use flowtilla_engine::generate::{channel, GenEvent, GenRequest, GenStream, Prompt};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::process::tree;

/// The bound of every await.
const WAIT: Duration = Duration::from_secs(30);

/// The replica every test of this file names.
const REPLICA: u64 = 7;

/// The per-card footprint the injected reader measures after a `SLEEP`.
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
        .join("../../logs/tmp/basalt_la4_fix_la4_fe3_task_gate")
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

/// The lines that reached the engine's stdin log.
fn stdin_lines(path: &Path) -> Vec<String> {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .map(str::to_string)
        .collect()
}

/// The stdin lines AFTER the last `SLEEP`: what the engine got once its sleep was on its way.
fn after_sleep(lines: &[String]) -> &[String] {
    match lines.iter().rposition(|line| line == "SLEEP") {
        Some(at) => &lines[at + 1..],
        None => panic!("the sleep itself reached the engine: {lines:?}"),
    }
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

/// One running SOLO sleep-stub engine with its session task (kept as its [`SessionHandle`], so
/// the test can hand a request straight to the task) and its fake driver.
struct Engine {
    backend: BasaltBackend,
    handle: SessionHandle,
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
        let sinks: SinkMaker = Arc::new(|_, _| Box::new(ByteSink::new()));
        let Some(handle) = backend.spawn_session(lines, &ready, REPLICA, sinks) else {
            panic!("the task attaches to the running process");
        };
        Self {
            backend,
            handle,
            log,
            fake,
            _guard: guard,
        }
    }

    /// The stub is woken (a parked engine is ended through a resume), unloaded and gone.
    async fn finish(self) {
        match bounded!(self.backend.wake(&[(0, 1000)])) {
            Ok(()) => {}
            Err(e) => panic!("the parked engine wakes: {e:?}"),
        }
        match bounded!(self.backend.unload()) {
            Ok(()) => {}
            Err(e) => panic!("the awake engine unloads: {e:?}"),
        }
        let exit = bounded!(self.backend.exited());
        assert_eq!(exit.generation, Generation(1), "the exit of the started generation");
    }
}

/// The going-to-sleep window, opened from the inside: the park's `fits` check is asked between
/// the `SLEEP` answer - which took `ctl_pending` away - and the driver's suspend. Submitting a
/// request to the session task from there is exactly the request that passed the
/// `generate_engine` gate while the book still said `Awake`, before the claim flipped it.
fn fits_submitting(handle: SessionHandle, out: std::sync::mpsc::Sender<GenStream>) -> ParkCheck {
    Box::new(move |_parked| {
        let (stream, producer) = channel();
        let request = GenRequest {
            input: Prompt::Tokens(vec![65, 66, 67]),
            ..GenRequest::text(String::new(), 5)
        };
        if let Err(e) = handle.submit(SessionRequest { request, producer }) {
            panic!("the task of the live process takes the submit: {e}");
        }
        assert!(out.send(stream).is_ok(), "the test still waits for the stream");
        true
    })
}

/// DS re-check b NEW-1: the session task is the one place requests and control commands pass
/// through in order, so the sleep check belongs there, at the moment the core would start. A
/// request the task takes while the book is not `Awake` answers `EngineError::Asleep` - the same
/// answer the `generate_engine` gate gives - and never creates a core, so no `GEN` reaches the
/// engine the driver is about to freeze.
///
/// Red before the fix: `ctl_job` asks only `ctl_closed` and `ctl_pending`, both clear in this
/// window, so it starts a core and the `GEN` reaches the stub.
#[tokio::test]
async fn a_request_the_task_takes_after_the_claim_answers_asleep() {
    let engine = Engine::stub("task-gate").await;
    let (tx_stream, rx_stream) = std::sync::mpsc::channel::<GenStream>();
    let fits = fits_submitting(engine.handle.clone(), tx_stream);
    match bounded!(engine.backend.park(fits)) {
        Ok(ParkOutcome::Parked(_)) => {}
        other => panic!("the park landed: {other:?}"),
    }
    let mut stream = match rx_stream.try_recv() {
        Ok(stream) => stream,
        Err(e) => panic!("the `fits` check ran and handed the stream over: {e:?}"),
    };
    let first = bounded!(stream.next());
    match &first {
        Some(GenEvent::Error(EngineError::Asleep)) => {}
        other => panic!(
            "the task ends a request it takes over a claimed sleep with `Asleep` (never a core, \
             never a `GEN` to an engine going to sleep): {other:?}"
        ),
    }
    let lines = stdin_lines(&engine.log);
    for line in after_sleep(&lines) {
        assert!(
            !line.starts_with("GEN") && !line.starts_with("PROMPT"),
            "no run was written to the engine after its SLEEP: {lines:?}"
        );
    }
    assert_eq!(
        engine.fake.calls(),
        vec!["suspend"],
        "the sleep itself ran and nothing else touched the engine"
    );
    engine.finish().await;
}
