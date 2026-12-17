//! B6 (the start-up race), at the Basalt backend: a start that fails with the
//! child still forked settles the child's end BEFORE it answers the failure, so
//! the router's immediate retry - a fresh `start` under a fresh generation, which
//! is what `swap::restart_load` now takes - claims a backend whose run state is
//! `Exited`/`Down` and never the `Starting`/`Forked` a `claim_start` refuses with
//! `EngineError::Start("already starting")`.
//!
//! The race this pins: `HandshakeFail::Died` (and the `NoContext`/`NoPipe`/
//! after-ready pump failures) used to return `Err` while the `StopOnDrop` guard
//! was still armed, handing the stop to the asynchronous owner thread. A retry
//! claiming inside that window met `Forked` and was refused - the retry spent its
//! last try on a refusal no engine saw, and a failed first launch killed the
//! server. The fix runs the bounded stop inline (as the `TimedOut` and
//! `zero_ready_failure` paths already did, and as Python's `restart` closes the
//! previous engine before it retries), so no armed/`Starting`/`Forked` state
//! remains when `start` returns `Err`.
//!
//! The stub fails its FIRST launch (it marks the scratch dir and exits before
//! READY - the `Died` shape the reproduction saw) and answers READY on every
//! later launch. Every await sits under [`tokio::time::timeout`] and the second
//! launch's child carries a [`KillGuard`].

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::state::{Bounds, RunState};
use flowtilla_engine::process::tree;

#[path = "basalt_la4/write_stub.rs"]
mod write_stub;

/// The bound of every await in this file.
const WAIT: Duration = Duration::from_secs(25);

macro_rules! bounded {
    ($wait:expr) => {
        tokio::time::timeout(WAIT, $wait)
            .await
            .expect("the test stayed inside its bound")
    };
}

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_b6_start_retry")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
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

/// Shrunken stop rungs: a failed start's child is ended without waiting a
/// production QUIT rung for it.
fn bounds() -> Bounds {
    Bounds {
        ready_s: Duration::from_secs(20),
        quit_s: Duration::from_millis(300),
        term_s: Duration::from_millis(300),
        kill_s: Duration::from_millis(500),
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

/// The spawn report: the pid tree and the generation, as a channel the test reads
/// once `start` comes back.
fn spawn_report() -> (SpawnReport, std::sync::mpsc::Receiver<Spawned>) {
    let (tx, rx) = std::sync::mpsc::channel();
    (
        Box::new(move |spawned| {
            let _ = tx.send(spawned);
        }),
        rx,
    )
}

/// The fail-once engine stub: the FIRST launch marks the scratch dir and exits
/// before READY (the `HandshakeFail::Died` shape - output closed, a trailing
/// `ERR`), every later launch answers READY and serves stdin until EOF (the
/// `slow_ready_engine` shape past its READY line).
fn failonce_stub(dir: &Path) -> String {
    let marker = dir.join("launched");
    let body = format!(
        r#"import os, sys, threading
marker = {marker:?}
if not os.path.exists(marker):
    with open(marker, "w") as f:
        f.write("1")
    print("ERR boom", flush=True)
    sys.exit(1)
print("INFO engine=failonce", flush=True)
print("READY 4096 stop", flush=True)
awake = threading.Event()
def reader():
    rd = sys.stdin.buffer
    while True:
        raw = rd.readline()
        if not raw:
            break
    awake.set()
threading.Thread(target=reader, daemon=True).start()
awake.wait(600)
"#,
        marker = marker.display().to_string(),
    );
    write_stub::write_stub(dir, "failonce.py", &body)
}

/// B6: a first start that died with its child forked leaves the run state ready
/// for a fresh-generation retry - not `Starting`/`Forked`, which `claim_start`
/// refuses with "already starting" - and the retry under a fresh generation
/// succeeds.
#[tokio::test]
async fn a_first_start_that_died_leaves_the_backend_ready_for_a_fresh_generation_retry() {
    let dir = scratch("retry-after-died");
    let bin = failonce_stub(&dir);
    let (backend, _inbox) = BasaltBackend::new(bin, dir.clone(), "engine", None, options(&dir));
    let backend = backend.with_bounds(bounds());
    let spec = LaunchSpec::new("A", "/packs/A.basalt");

    // The first launch fails: the stub marks the dir and exits before READY.
    let (report, seen) = spawn_report();
    let first = bounded!(backend.start(&spec, Generation(1), report));
    assert!(first.is_err(), "the first launch fails: {first:?}");
    if let Ok(spawned) = seen.try_recv() {
        let _guard = KillGuard::new(spawned.pids[0]);
    }

    // B6's catch: the failed start settled the child's end before it answered, so
    // the run state is NOT the `Starting`/`Forked` a retry's `claim_start` would
    // refuse with `EngineError::Start("already starting")`.
    let state = backend.state();
    assert!(
        !matches!(state, RunState::Starting { .. } | RunState::Forked { .. }),
        "the failed start left the backend in {state:?}; a fresh-generation retry \
         would meet \"already starting\" instead of claiming it"
    );

    // The retry under a FRESH generation claims the settled backend and succeeds.
    let (report, seen) = spawn_report();
    let second = bounded!(backend.start(&spec, Generation(2), report));
    let ready = second.unwrap_or_else(|e| {
        panic!(
            "{}",
            write_stub::start_failure(&e, &backend.state(), &dir.join("engine.log"))
        )
    });
    assert!(ready.max_context > 0, "the retry reached READY: {ready:?}");
    let spawned = seen.try_recv().expect("the retry reported its spawn");
    assert_eq!(
        spawned.generation,
        Generation(2),
        "the retry ran under the fresh generation: {spawned:?}"
    );
    let _guard = KillGuard::new(spawned.pids[0]);
    assert!(
        matches!(backend.state(), RunState::Running { .. }),
        "the retry left the backend running: {:?}",
        backend.state()
    );
}
