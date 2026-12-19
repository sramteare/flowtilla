//! LA4 fix run fa4 (H1): dropping a `BasaltBackend` must end the engine it owns.
//! The owner thread ends its child on the `Disconnected` arm of its command loop
//! only when EVERY `Sender<Command>` is gone, and the pump thread and the session
//! task's door each keep one (start.rs hands the pump a clone of the guard's
//! sender, `spawn_session` a door), so a dropped backend today leaves the child
//! running, unowned - holding its GPU memory until the router process exits.
//! Python never leaves an engine without an owner: its ends are `close` and
//! `discard` (basalt @ 0db0a4faa, serve/engine/process.py P2192-2213, P691-702),
//! and the process dies with the router anyway (the lifeline). A Rust value that
//! owns a process must end it when it is dropped.
//!
//! The shape: start a stub engine, take its pid from the `on_spawn` report, drop
//! the backend, then wait (bounded) for the pid to be gone. Red today: the child
//! outlives the backend for the whole window. The child carries a [`KillGuard`],
//! so even this test's own red run leaves nothing behind.
//!
//! Every await sits under [`tokio::time::timeout`].

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::process::tree;

/// The bound of the setup awaits (the start).
const WAIT: Duration = Duration::from_secs(30);
/// How long to wait for the dropped backend's child to be gone: a child nobody
/// owns stays alive the whole window (the red case), the stopped one is gone in
/// about a second (the stub answers QUIT).
const GONE_WAIT: Duration = Duration::from_secs(15);

macro_rules! bounded {
    ($wait:expr) => {
        tokio::time::timeout(WAIT, $wait)
            .await
            .expect("the test stayed inside its bound")
    };
}

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_la4_fix_la4_fa4_drop")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

fn stub_bin() -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/basalt_la4/stub_engine.sh")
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

/// Kills the pid on the way out while it still names the same process, so a red
/// run (or a failed assertion) leaves no unowned engine behind.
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

/// Polls `/proc` until the pid is gone (its `stat` line unreadable: no such
/// process). The caller bounds this wait with [`tokio::time::timeout`].
async fn poll_pid_gone(pid: u32) {
    while tree::identity(pid).is_some() {
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
}

/// Dropping the backend ends its engine: the owner thread takes the stop the
/// `Drop` hands it, runs the ladder, and the child's pid is gone inside the
/// window. A backend that leaves its child running keeps the pid alive until
/// the window retires (H1).
#[tokio::test]
async fn dropping_the_backend_ends_its_engine() {
    let dir = scratch("drop-ends-engine");
    let (backend, _inbox) = BasaltBackend::new(stub_bin(), dir.clone(), "engine", None, options(&dir));
    let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
    let report: SpawnReport = Box::new(move |spawned| {
        let _ = tx.send(spawned);
    });
    let spec = LaunchSpec::new("A", "/packs/A.basalt");
    bounded!(backend.start(&spec, Generation(1), report)).expect("the stub reaches READY");
    let spawned = seen.try_recv().expect("on_spawn ran before start returned");
    let pid = spawned.pids[0];
    let _guard = KillGuard::new(pid);

    drop(backend);

    let gone = tokio::time::timeout(GONE_WAIT, poll_pid_gone(pid)).await.is_ok();
    assert!(
        gone,
        "the engine of pid {pid} was still running {GONE_WAIT:?} after its backend was dropped: \
         the pump thread and the session task each keep a `Sender<Command>`, so the owner never \
         sees `Disconnected` and nobody ends the child the dropped backend owned (H1)",
    );
}
