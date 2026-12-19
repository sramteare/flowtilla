//! LA4-FA2b: from the fork until READY the state reads as a load, never as
//! `Ready`. The owner thread publishes `RunState::Forked` at the fork - the pid
//! is known in the window (kill and `held_mib` see it), health answers
//! `Loading`, `generate` refuses as it does for `Starting`, a death in the
//! window still lands as `Exited` and is never covered over, and only the
//! after-READY step promotes to `Running`.
//!
//! Golden: `tests/data/basalt_la4_fa2b/golden.json` - the reference's real
//! `ProcessEngine` on this same stub: before READY `alive: false, loading:
//! true, proc_set: true`; after READY `alive: true, loading: false` (basalt @
//! 0db0a4faa serve/engine/process.py 311, 336, 440, 674-676).
//!
//! The start task is held INSIDE the fork window through the module's own
//! seam: `start` calls the `on_spawn` report synchronously between the fork
//! and the READY handshake, so the test's report closure blocks there and the
//! hold ends only when the test releases it - no sleep races a scheduler.
//! The window is known open from that same signal: the owner publishes
//! `Forked` before it answers the fork, so when `on_spawn` runs the state
//! already reads `Forked` and names the pid; the tests take the pid from the
//! report (`wait_entered`), never from the stub's pid file, which the stub
//! writes before the owner has published.
//!
//! Every await sits under [`tokio::time::timeout`] and the started child
//! carries a [`KillGuard`].

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::mpsc;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, Health, LaunchSpec, Ready, SpawnReport};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::state::{Bounds, RunState};
use flowtilla_engine::generate::{GenRequest, Lease, Prompt};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::process::tree;

/// The bound of every await: the slowest is the stub's 3 s pre-READY sleep
/// plus its stop ladder.
const WAIT: Duration = Duration::from_secs(30);

/// How long the stub sleeps before it answers READY: the golden's
/// `--ready-delay 3`, and the window the hold keeps open.
const READY_DELAY_S: u64 = 3;

macro_rules! bounded {
    ($wait:expr) => {
        match tokio::time::timeout(WAIT, $wait).await {
            Ok(got) => got,
            Err(_elapsed) => panic!("the test stayed inside its bound"),
        }
    };
}

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_la4_fa2b_fork_window")
        .join(name);
    if let Err(e) = std::fs::remove_dir_all(&dir) {
        assert!(e.kind() == std::io::ErrorKind::NotFound, "the scratch dir clears: {e}");
    }
    if let Err(e) = std::fs::create_dir_all(&dir) {
        panic!("the scratch dir creates under logs/tmp: {e}");
    }
    dir
}

fn stub_bin() -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/basalt_la4/slow_ready_engine.sh")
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

/// `ready_s` above the stub's 3 s sleep, the stop rungs shrunk for the unload.
fn bounds() -> Bounds {
    Bounds {
        ready_s: Duration::from_secs(20),
        quit_s: Duration::from_secs(1),
        term_s: Duration::from_secs(1),
        kill_s: Duration::from_secs(2),
    }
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

fn kill(pid: u32) {
    let status = Command::new("kill").args(["-9", &pid.to_string()]).status();
    match status {
        Ok(s) if s.success() => {}
        other => panic!("the child {pid} is killed: {other:?}"),
    }
}

/// Let the held start task through to the handshake.
fn release(release_tx: &mpsc::Sender<()>) {
    match release_tx.send(()) {
        Ok(()) => {}
        Err(e) => panic!("the release is taken: {e:?}"),
    }
}

/// The window is open: the `on_spawn` report runs only after the owner's fork
/// reply, and the owner publishes `Forked` before that reply, so the state
/// already reads `Forked` when this returns - the engine's pid, the tree's
/// first. The receive blocks on a blocking thread: the report closure holds
/// the start task until the test releases it.
async fn wait_entered(rx: mpsc::Receiver<u32>) -> u32 {
    match tokio::task::spawn_blocking(move || rx.recv()).await {
        Ok(Ok(pid)) => pid,
        Ok(Err(_e)) => panic!("the start never entered the fork window: the report's entered sender was dropped"),
        Err(e) => panic!("the entered signal is received on a blocking thread: {e:?}"),
    }
}

async fn wait_gone(pid: u32) -> bool {
    let started = std::time::Instant::now();
    while tree::identity(pid).is_some() {
        if started.elapsed() >= WAIT {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    true
}

/// The owner publishes `Exited` within its 100 ms reap tick: wait for it so
/// the release below never races the death note.
async fn wait_exited(backend: &BasaltBackend) -> bool {
    let started = std::time::Instant::now();
    while !matches!(backend.state(), RunState::Exited { .. }) {
        if started.elapsed() >= WAIT {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    true
}

/// The hold: the `on_spawn` report blocks the start task between the fork and
/// the READY handshake - the module's own synchronous seam, so the window is
/// held deterministically. The closure's first act is the entered signal: the
/// owner publishes `Forked` before it answers the fork, so by the time the
/// report runs the window is known open and the state already names the pid -
/// the test learns the pid from this signal, not from the stub's pid file
/// (which the stub writes before the owner has published). Returns the report,
/// the release sender and the entered receiver.
fn held_report() -> (SpawnReport, mpsc::Sender<()>, mpsc::Receiver<u32>) {
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let (entered_tx, entered_rx) = mpsc::channel::<u32>();
    let report: SpawnReport = Box::new(move |spawned| {
        match entered_tx.send(spawned.pids[0]) {
            Ok(()) => {}
            Err(e) => panic!("the test takes the entered signal: {e:?}"),
        }
        match release_rx.recv() {
            Ok(()) => {}
            Err(e) => panic!("the test releases the start: {e:?}"),
        }
    });
    (report, release_tx, entered_rx)
}

/// The held start: the backend, the release sender, the start task and the
/// entered receiver - the report's first act names the window open and the
/// engine's pid, the tree's first.
type HeldStart = (
    Arc<BasaltBackend>,
    mpsc::Sender<()>,
    tokio::task::JoinHandle<Result<Ready, EngineError>>,
    mpsc::Receiver<u32>,
);

/// Start the stub with the start task held in the fork window; returns the
/// backend, the release sender, the start task and the entered receiver. The
/// caller waits for the entered signal (`wait_entered`) to learn the child's
/// pid - the report closure names the window open the moment it runs.
fn held_backend(dir: &Path, pidfile: &Path) -> HeldStart {
    let words = vec![
        "--pid-file".to_string(),
        pidfile.display().to_string(),
        "--ready-delay".to_string(),
        READY_DELAY_S.to_string(),
    ];
    let (backend, _inbox) = BasaltBackend::new(stub_bin(), dir.to_path_buf(), "engine", None, options(dir));
    let backend = Arc::new(backend.with_bounds(bounds()));
    let (report, release_tx, entered_rx) = held_report();
    let starter = Arc::clone(&backend);
    let spec = LaunchSpec::new("A", "/packs/A.basalt").with_engine_words(words);
    let task = tokio::spawn(async move { starter.start(&spec, Generation(1), report).await });
    (backend, release_tx, task, entered_rx)
}

/// While the start task is held in the fork window the state reads as the
/// golden's before-READY snapshot: `alive: false` (health `Loading`, `generate`
/// refused), `loading: true`, `proc_set: true` (the pid is known: `held_mib`
/// measures it, the state names it). After the release the stub answers READY
/// and the state promotes to `Running` (the golden's `alive: true`).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_fork_window_reads_as_a_load() {
    let dir = scratch("held-window");
    let pidfile = dir.join("child.pid");
    let (backend, release_tx, task, entered_rx) = held_backend(&dir, &pidfile);
    let pid = bounded!(wait_entered(entered_rx));
    let _guard = KillGuard::new(pid);

    // The window is open: the owner published `Forked` at the fork, the start
    // task is held before the handshake. The pid the state names is the stub's.
    assert!(
        matches!(
            backend.state(),
            RunState::Forked { pid: named, generation, .. } if named == pid && generation == Generation(1)
        ),
        "the fork window is Forked naming the stub's pid: {:?}",
        backend.state()
    );
    assert_eq!(
        bounded!(backend.health()).unwrap_or_else(|e| panic!("health answers: {e:?}")),
        Health::Loading,
        "a process that has not answered READY is Loading, not Ready (the golden's alive: false, loading: true)"
    );
    let refused = bounded!(backend.generate(
        Lease {
            replica: 0,
            generation: 1,
        },
        GenRequest::new(Prompt::Tokens(vec![65, 66, 67]), 3),
    ));
    assert!(
        matches!(refused, Err(EngineError::Died { .. })),
        "generate refuses in the window as it does for Starting: {refused:?}"
    );
    assert!(
        backend.held_mib().is_some(),
        "the pid is known in the window: held_mib measures the forked child (the golden's proc_set: true)"
    );

    // The release: the stub answers READY (it is buffered or imminent), the
    // after-READY step promotes, and the state reads as the golden's
    // after-READY snapshot: `alive: true` (health `Ready`), `loading: false`.
    release(&release_tx);
    let ready = match bounded!(task) {
        Ok(Ok(ready)) => ready,
        Ok(Err(e)) => panic!("the stub reaches READY: {e:?}"),
        Err(e) => panic!("the start task ran: {e:?}"),
    };
    assert_eq!(ready.slots, 0, "the slow stub names no batch slots");
    assert_eq!(
        bounded!(backend.health()).unwrap_or_else(|e| panic!("health answers: {e:?}")),
        Health::Ready,
        "READY landed: the engine is Ready (the golden's alive: true, loading: false)"
    );
    assert!(
        matches!(
            backend.state(),
            RunState::Running { pid: named, generation, .. } if named == pid && generation == Generation(1)
        ),
        "the after-READY step promotes this generation to Running: {:?}",
        backend.state()
    );
    assert!(bounded!(backend.unload()).is_ok(), "QUIT ends the stub");
    assert!(wait_gone(pid).await, "the child is gone");
}

/// A death inside the held window (the child is killed before it can answer
/// READY): the owner's reap lands it as `Exited`, health `Failed`, and the
/// start answers an error - never `Running`/`Ready` afterwards.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_death_in_the_held_window_lands_exited() {
    let dir = scratch("death-in-window");
    let pidfile = dir.join("child.pid");
    let (backend, release_tx, task, entered_rx) = held_backend(&dir, &pidfile);
    let pid = bounded!(wait_entered(entered_rx));
    let _guard = KillGuard::new(pid);

    kill(pid);
    assert!(wait_exited(&backend).await, "the owner lands the death as Exited");

    // The release: the handshake finds the child gone and the start answers an
    // error. The state stays `Exited`: nothing in the start path covers it.
    release(&release_tx);
    let answer = bounded!(task);
    assert!(
        matches!(&answer, Ok(Err(_))),
        "the start answers an error for a child that died in the window: {answer:?}"
    );
    assert!(
        matches!(backend.state(), RunState::Exited { .. }),
        "the state stays Exited after the failed start: {:?}",
        backend.state()
    );
    assert!(
        matches!(
            bounded!(backend.health()).unwrap_or_else(|e| panic!("health answers: {e:?}")),
            Health::Failed(_)
        ),
        "health stays Failed after the failed start"
    );
}

/// A death inside the held window AFTER the stub's READY was already written
/// (the hold outlives the pre-READY sleep, so READY sits in the pipe buffer):
/// the release lets the handshake read it and reach the after-READY promotion,
/// and that promotion must never cover the `Exited` the owner published - the
/// state settles to `Exited` and stays, health `Failed`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_death_after_a_buffered_ready_is_never_covered() {
    let dir = scratch("ready-buffered-death");
    let pidfile = dir.join("child.pid");
    let (backend, release_tx, task, entered_rx) = held_backend(&dir, &pidfile);
    let pid = bounded!(wait_entered(entered_rx));
    let _guard = KillGuard::new(pid);

    // Past the stub's pre-READY sleep by a full second: its INFO and READY are
    // in the pipe buffer whatever the scheduler does, and the start task is
    // still held, so the handshake has not read them.
    tokio::time::sleep(Duration::from_secs(READY_DELAY_S + 1)).await;
    kill(pid);
    assert!(wait_exited(&backend).await, "the owner lands the death as Exited");

    release(&release_tx);
    let _answer = bounded!(task); // Ok or Err: the assertion is about the state
    assert!(
        matches!(backend.state(), RunState::Exited { .. }),
        "the after-READY promotion never covers the Exited of the window: {:?}",
        backend.state()
    );
    assert!(
        matches!(
            bounded!(backend.health()).unwrap_or_else(|e| panic!("health answers: {e:?}")),
            Health::Failed(_)
        ),
        "health stays Failed: the dead engine is never Ready"
    );
}
