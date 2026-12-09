//! LA4 fix run fe1 (brief `logs/briefs/la4-fix-e1-lines-after-running.md`, DS re-check b
//! NEW-2): `after_ready` handed the process's `Lines` into the inbox BEFORE the `STATS`
//! write and the `Running` publish, so a wiring task polling the `LinesInbox` could take
//! the queues while the state still said `Starting` - and [`BasaltBackend::spawn_session`]
//! answers `None` for any state but `Running`, so those `Lines` were dropped for good and
//! the healthy engine never got a session. In Python nothing can see the queues before the
//! process is live (`basalt @ 0db0a4faa, serve/engine/process.py` P441-491 run under the
//! start, and `self.ended = False` at P440 marks the process live before a queue exists).
//! The `Lines` now go out AFTER the `Running` publish.
//!
//! The `current_thread` flavor keeps the order deterministic: the test task polls the
//! inbox with `yield_now` hand-overs, so it stands at the head of the runtime's run queue
//! the first step after the `Lines` are put in - long before the STATS answer (an OS-thread
//! round trip through the owner's writer) can wake the start task up to the publish.
//!
//! Every await sits under [`tokio::time::timeout`] and the child carries a [`KillGuard`]
//! so a red run leaves no child behind.
//!
//! [`BasaltBackend::spawn_session`]: flowtilla_engine::basalt::backend::life::BasaltBackend::spawn_session

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::mpsc::TryRecvError;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, Ready, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::session_task::{ByteSink, SinkMaker};
use flowtilla_engine::basalt::backend::state::{Bounds, RunState};
use flowtilla_engine::generate::{GenEvent, GenRequest, Lease, Prompt};
use flowtilla_engine::process::tree;

/// The bound of every await in this file.
const WAIT: Duration = Duration::from_secs(25);

/// The replica every lease of this file names.
const REPLICA: u64 = 7;

macro_rules! bounded {
    ($wait:expr) => {
        tokio::time::timeout(WAIT, $wait)
            .await
            .expect("the test stayed inside its bound")
    };
}

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_la4_fix_la4_fe1_lines_after_running")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

fn stub_path() -> String {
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

fn bounds() -> Bounds {
    Bounds {
        ready_s: Duration::from_secs(10),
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

fn sinks() -> SinkMaker {
    Arc::new(|_, _| Box::new(ByteSink::new()))
}

/// NEW-2: the wiring task that takes the `Lines` out of the inbox must find the process
/// `Running`, so `spawn_session` attaches the session and a request of that generation
/// streams. Red takes the queues while the start task still awaits the `STATS` write - the
/// state says `Starting`, `spawn_session` answers `None`, and the `Lines` are gone.
#[tokio::test(flavor = "current_thread")]
async fn lines_arrive_only_after_running_is_published() {
    let dir = scratch("lines-after-running");
    let (backend, inbox) = BasaltBackend::new(stub_path(), dir.clone(), "engine", None, options(&dir));
    let backend = Arc::new(backend.with_bounds(bounds()));
    let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
    let report: SpawnReport = Box::new(move |spawned| {
        let _ = tx.send(spawned);
    });
    let spec = LaunchSpec::new("A", "/packs/A.basalt");
    let starter = Arc::clone(&backend);
    let start = tokio::spawn(async move { starter.start(&spec, Generation(1), report).await });

    // The wiring task: poll the inbox with a yield hand-over. On this one-threaded runtime
    // the test task stands at the head of the run queue the first step after the `Lines`
    // are put in - before the STATS answer can wake the start task up to the publish.
    let lines = bounded!(async {
        loop {
            match inbox.try_recv() {
                Ok(lines) => break lines,
                Err(TryRecvError::Empty) => tokio::task::yield_now().await,
                Err(TryRecvError::Disconnected) => panic!("the backend went away before it ever handed out Lines"),
            }
        }
    });

    // The process exists before its queues are taken: `on_spawn` ran at the fork, and the
    // KillGuard stands before any assert, so a red run leaves no child behind.
    let spawned = seen
        .try_recv()
        .expect("on_spawn ran long before the Lines were handed out");
    let _guard = KillGuard::new(spawned.pids[0]);

    // The moment the queues arrive, the wiring must be able to use them: Python's P440
    // live process - here a `Running` state - and a session task that owns the queues.
    assert!(
        matches!(backend.state(), RunState::Running { generation, .. } if generation.0 == 1),
        "the Lines must arrive only AFTER the `Running` publish (P440: the process is live from here)"
    );
    let ready = Ready {
        slots: 0,
        max_context: 4096,
        info: BTreeMap::new(),
        capabilities: None,
    };
    let _session = backend
        .spawn_session(lines, &ready, REPLICA, sinks())
        .expect("a poller taking the Lines must find Running and attach the session");

    // The start itself runs out (STATS written, `Running` published, guard handed over),
    // and a request on the session attached from the inbox streams over the stub.
    let _ready = bounded!(start)
        .expect("the start task ran to its answer")
        .expect("the stub reaches READY (generation 1)");
    let mut stream = bounded!(backend.generate(
        Lease {
            replica: REPLICA,
            generation: 1,
        },
        GenRequest {
            input: Prompt::Tokens(vec![65, 66, 67]),
            ..GenRequest::text(String::new(), 3)
        }
    ))
    .expect("a lease of the running generation is taken");
    let mut saw_delta = false;
    while let Some(event) = bounded!(stream.next()) {
        if matches!(event, GenEvent::Delta(_)) {
            saw_delta = true;
        }
        if matches!(event, GenEvent::Done { .. }) {
            break;
        }
    }
    assert!(saw_delta, "the session attached from the inbox Lines streams");
    bounded!(backend.unload()).expect("QUIT ends the stub");
    bounded!(backend.exited());
}
