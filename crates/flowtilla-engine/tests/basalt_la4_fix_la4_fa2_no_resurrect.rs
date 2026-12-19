//! LA4 fix run fa2, round 2 (R2-1): a process that dies after READY must not be
//! resurrected by the lifecycle state writes `start.rs` makes. Both the post-fork
//! `Starting` and the `after_ready` `Running` used to be unconditional
//! `self.run.send(...)`, so either one can overwrite an `Exited` the owner thread
//! has already published and leave a dead engine reported Running/Ready.
//!
//! Python never resurrects: `alive()` (basalt @ 0db0a4faa, serve/engine/process.py
//! P674-677) is `proc is not None and not ended and proc.poll() is None` - a
//! process `poll()` reports dead is never alive whatever `ended` says. So both
//! transitions go through `send_if_modified`: `Running{gen} -> Starting` and
//! `Starting{gen} -> Running`, and a state that is neither (notably `Exited`) is
//! left alone.
//!
//! The stub answers `READY` with a good context and then dies (the reader's
//! terminate branch ends it without being asked). After the start returns - Ok or
//! Err, neither is the point - the backend must settle to `Exited` and STAY there:
//! the state must never go back to `Running` (health back to `Ready`) once the
//! process is gone. Every await is under [`tokio::time::timeout`] and the started
//! child carries a [`KillGuard`].

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, Health, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::state::{Bounds, RunState};
use flowtilla_engine::process::tree;

/// The bound of every await: the child's stop ladder plus the settle poll.
const WAIT: Duration = Duration::from_secs(30);

macro_rules! bounded {
    ($wait:expr) => {
        tokio::time::timeout(WAIT, $wait)
            .await
            .expect("the test stayed inside its bound")
    };
}

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_la4_fix_la4_fa2_no_resurrect")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

fn stub_bin() -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/basalt_la4/fatal_after_ready.sh")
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

/// Shrunk stop rungs: the fatal stub ignores QUIT (it sleeps behind it), so the
/// ladder reaches TERM quickly and the child is gone well inside the bound.
fn bounds() -> Bounds {
    Bounds {
        ready_s: Duration::from_secs(20),
        quit_s: Duration::from_millis(300),
        term_s: Duration::from_millis(500),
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

/// Poll until the backend's lifecycle state is `Exited` (the owner reaps the dead
/// child on its tick), bounded. Answers whether `Exited` was reached.
async fn wait_exited(backend: &BasaltBackend) -> bool {
    loop {
        if matches!(backend.state(), RunState::Exited { .. }) {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// A process that prints a good-context `READY` and then dies is reported
/// `Exited`, not Running/Ready, and STAYS `Exited`: a lifecycle state write made
/// by the start must never undo the death the owner thread published.
#[tokio::test]
async fn a_process_that_dies_after_ready_is_not_resurrected() {
    let dir = scratch("no-resurrect");
    let (backend, _inbox) = BasaltBackend::new(stub_bin(), dir.clone(), "engine", None, options(&dir));
    let backend = Arc::new(backend.with_bounds(bounds()));

    let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
    let report: SpawnReport = Box::new(move |spawned| {
        let _ = tx.send(spawned);
    });
    let spec = LaunchSpec::new("A", "/packs/A.basalt");
    let starter = Arc::clone(&backend);
    let task = tokio::spawn(async move { starter.start(&spec, Generation(1), report).await });

    // Ok or Err: the assertion is about the state once the child is gone, not the
    // start's verdict. Await the start under the bound, then keep a guard on the
    // engine pid for the rest of the test (it is very likely already dead).
    let _outcome = bounded!(task);
    let _guard = match seen.try_recv() {
        Ok(spawned) => spawned.pids.first().map(|&pid| KillGuard::new(pid)),
        Err(_) => None,
    };

    // The child dies on its own; the owner must publish `Exited` within its tick.
    assert!(
        bounded!(wait_exited(&backend)),
        "a child that died after READY must reach the `Exited` state"
    );

    // And it must STAY there: the start's `Running` publish must never overwrite
    // the death. Health follows - never `Ready` again once the process is gone.
    for _ in 0..10 {
        assert!(
            matches!(backend.state(), RunState::Exited { .. }),
            "a dead engine must not be resurrected to Running: {:?}",
            backend.state()
        );
        assert_ne!(
            bounded!(backend.health()).unwrap(),
            Health::Ready,
            "a dead engine must not report Ready"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}
