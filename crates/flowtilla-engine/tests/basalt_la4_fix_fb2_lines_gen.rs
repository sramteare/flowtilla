//! LA4 fix run fb2 item 2 (M7, `logs/briefs/la4-fix-b2-session-wiring.md`): Python has ONE
//! `self.lines` per engine process - `restart` builds the queue set (P441-457, `self.lines` at
//! P442) under the generation it stamps at P478 (`self.gen = self.__dict__.get("gen", 0) + 1`),
//! so a line queue can never be read as another generation's. Rust `Lines` carried no generation,
//! so the wiring (`spawn_session`) attached whatever the inbox held - the queues of a start that
//! was dropped, or of the process before a restart - to the CURRENT generation, handing it a dead
//! task. `Lines` now carry the generation of their process and the wiring drops a stale set.
//!
//! Every await sits under [`tokio::time::timeout`] and every child carries a [`KillGuard`].

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::lines::Lines;
use flowtilla_engine::basalt::backend::session_task::{ByteSink, SinkMaker};
use flowtilla_engine::basalt::backend::state::Bounds;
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
        .join("../../logs/tmp/basalt_la4_fix_fb2_lines_gen")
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

/// M7: the `Lines` of the FIRST process must not become the task of the SECOND. The wiring
/// drops the stale set (`spawn_session` answers `None`), the live set still attaches, and a
/// request of the new generation streams over it.
#[tokio::test]
async fn stale_lines_never_own_the_live_generation() {
    let dir = scratch("stale-lines");
    let (backend, inbox) = BasaltBackend::new(stub_path(), dir.clone(), "engine", None, options(&dir));
    let backend = backend.with_bounds(bounds());
    let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
    let report: SpawnReport = Box::new(move |spawned| {
        let _ = tx.send(spawned);
    });
    let spec = LaunchSpec::new("A", "/packs/A.basalt");
    bounded!(backend.start(&spec, Generation(1), report)).expect("the stub reaches READY (generation 1)");
    let first = seen.try_recv().expect("on_spawn ran before start returned");
    let _guard1 = KillGuard::new(first.pids[0]);
    let stale: Lines = inbox.try_recv().expect("the first Lines were handed out");
    bounded!(backend.unload()).expect("QUIT ends the first stub");
    bounded!(backend.exited());

    let (tx2, seen2) = std::sync::mpsc::channel::<Spawned>();
    let report2: SpawnReport = Box::new(move |spawned| {
        let _ = tx2.send(spawned);
    });
    let ready2 =
        bounded!(backend.start(&spec, Generation(2), report2)).expect("the stub reaches READY again (generation 2)");
    let second = seen2.try_recv().expect("the new pid was reported");
    let _guard2 = KillGuard::new(second.pids[0]);
    let live: Lines = inbox.try_recv().expect("the second Lines were handed out");

    // The stale set (generation 1's queues, a process that is gone) is not the live process's:
    // the wiring drops it instead of handing generation 2 a task reading dead queues.
    assert!(
        backend.spawn_session(stale, &ready2, REPLICA, sinks()).is_none(),
        "Lines of a gone generation own no task of the live one (P441-457, P478)"
    );

    // The live set still attaches, and its process answers a request of generation 2.
    backend
        .spawn_session(live, &ready2, REPLICA, sinks())
        .expect("the live Lines attach to their own generation");
    let mut stream = bounded!(backend.generate(
        Lease {
            replica: REPLICA,
            generation: 2,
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
    assert!(saw_delta, "the task of the live Lines streams");
    bounded!(backend.unload()).expect("QUIT ends the second stub");
    bounded!(backend.exited());
}
