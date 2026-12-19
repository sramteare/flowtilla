//! LA4 fix run fa2, item 3 (la4a-M): a handshake that answers `READY 0` names no
//! usable context and must FAIL the start, ending the child - not report a Ready
//! engine. Python reads the context at process.py P399 and on `max_context <= 0`
//! runs the failed-start branch P409-435 (end the child, raise). The handshake
//! here keeps `READY 0` a parsable context, so `start.rs` rejects it after the
//! handshake.
//!
//! The stub stays alive after `READY 0` (serving stdin until EOF) so that, if the
//! `0` were wrongly accepted, the process would be left running - and the fix's
//! cleanup must end it.
//!
//! Every await sits under [`tokio::time::timeout`] and the child carries a
//! [`KillGuard`].

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, Health, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::state::{Bounds, RunState};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::process::tree;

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
        .join("../../logs/tmp/basalt_la4_fix_la4_fa2_zero_ready")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

fn stub_bin() -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/basalt_la4/zero_ready_engine.sh")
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

/// `READY 0` is a failed start: `start` answers a `Start` error, the child the
/// engine left running is ended, and health reports it Failed.
#[tokio::test]
async fn a_ready_with_zero_context_fails_the_start_and_ends_the_child() {
    let dir = scratch("zero-ready");
    let (backend, _inbox) = BasaltBackend::new(stub_bin(), dir.clone(), "engine", None, options(&dir));
    let backend = backend.with_bounds(bounds());
    let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
    let report: SpawnReport = Box::new(move |spawned| {
        let _ = tx.send(spawned);
    });
    let spec = LaunchSpec::new("A", "/packs/A.basalt");

    let outcome = bounded!(backend.start(&spec, Generation(1), report));
    let Err(error) = outcome else {
        panic!("READY 0 names no usable context and must fail the start, got Ok");
    };
    assert!(
        matches!(error, EngineError::Start(_)),
        "a zero context is a start failure, not {error:?}"
    );

    // `on_spawn` ran before the handshake, so the forked child is named; the fix
    // must have ended it.
    let spawned = seen.try_recv().expect("the child was reported before READY was read");
    let _guard = KillGuard::new(spawned.pids[0]);
    assert!(
        bounded!(wait_gone(spawned.pids[0])),
        "the child behind a `READY 0` is ended (scratch {})",
        dir.display()
    );
    assert!(
        matches!(backend.state(), RunState::Exited { .. }),
        "the engine is reported Exited after the failed start, not {:?}",
        backend.state()
    );
    assert!(
        matches!(bounded!(backend.health()).unwrap(), Health::Failed(_)),
        "health is Failed once the zero-context engine ended"
    );
}
