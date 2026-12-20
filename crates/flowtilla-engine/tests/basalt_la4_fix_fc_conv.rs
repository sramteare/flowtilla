//! LA4 fix run fc, item 3 (S4/L13, `logs/briefs/la4-fix-c-sleep-conv.md`):
//! the CONV figures' bookkeeping. Python's `__init__` - which every engine
//! process start re-runs (`basalt @ 0db0a4faa, serve/engine/process.py` P468) -
//! clears BOTH the figures (`conversation = {}`, P324) and the totals
//! (`conversation_totals = None`, P325); and `close` reaches its `conversation,
//! conversation_totals = ..., None` (P2240) whenever the process it was closing
//! is gone by the end - including one that died on its own, whose close skips
//! the ladder but still runs that `finally` (P2224).

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::conv::ConvFigures;
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::lines::Lines;
use flowtilla_engine::basalt::backend::session_task::ByteSink;
use flowtilla_engine::basalt::backend::state::{Bounds, RunState};
use flowtilla_engine::process::tree;

/// The bound of every await.
const WAIT: Duration = Duration::from_secs(30);

/// The replica every test of this file names.
const REPLICA: u64 = 7;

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
        .join("../../logs/tmp/basalt_la4_fix_fc_conv")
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
        .join("tests/basalt_la4/conv_engine.sh")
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

/// One running SOLO conv-stub engine with its session task attached.
struct Engine {
    backend: BasaltBackend,
    pid: u32,
    _guard: KillGuard,
}

impl Engine {
    async fn start(name: &str) -> Self {
        let dir = scratch(name);
        let (backend, inbox) = BasaltBackend::new(stub_path(), dir.clone(), "engine", None, options(&dir));
        let backend = backend.with_bounds(Bounds {
            ready_s: Duration::from_secs(10),
            quit_s: Duration::from_secs(1),
            term_s: Duration::from_secs(1),
            kill_s: Duration::from_secs(2),
        });
        let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
        let report: SpawnReport = Box::new(move |spawned| {
            let _ = tx.send(spawned);
        });
        let spec = LaunchSpec::new("A", "/packs/A.basalt");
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
        let sinks: flowtilla_engine::basalt::backend::session_task::SinkMaker =
            Arc::new(|_, _| Box::new(ByteSink::new()));
        match backend.spawn_session(lines, &ready, REPLICA, sinks) {
            Some(_) => {}
            None => panic!("the task attaches to the running process"),
        }
        Self {
            backend,
            pid: spawned.pids[0],
            _guard: guard,
        }
    }

    /// One `VRAM <n>` command: the stub answers it with its `CONV ` line, so
    /// this is the test's door for the CONV figures (as in `basalt_la4_conv.rs`).
    async fn trigger(&self, n: u64) {
        match bounded!(self.backend.vram(Some(n))) {
            Ok(()) => {}
            Err(e) => panic!("the stub answers the VRAM {n} command: {e:?}"),
        }
    }

    /// Both CONV lines of the stub: the park's figures and the restore's totals.
    async fn feed(&self) {
        self.trigger(1).await;
        self.trigger(2).await;
        for _ in 0..100 {
            if self.backend.conversation_totals().is_some() {
                return;
            }
            bounded!(tokio::time::sleep(Duration::from_millis(50)));
        }
        panic!("the CONV figures did not arrive");
    }

    /// The child is reaped and the state says `Exited`.
    async fn wait_exited(&self) {
        let started = std::time::Instant::now();
        loop {
            if matches!(self.backend.state(), RunState::Exited { .. }) {
                return;
            }
            assert!(started.elapsed() < WAIT, "the killed child never reached Exited");
            bounded!(tokio::time::sleep(Duration::from_millis(10)));
        }
    }
}

/// Python's `__init__` (P324-325) clears the figures AND the totals for every
/// new engine process; `new_process` must clear both, not only the totals.
/// Red: the old process's figures survive a spawn.
#[test]
fn a_new_process_starts_without_the_old_figures() {
    let mut figures = ConvFigures::default();
    figures.feed("CONV parked=6 bytes=13314398618 evictions=3");
    figures.feed("CONV parked=5 bytes=12000000000 evictions=1 restored=187342 restored_ms=912.3");
    assert!(!figures.conversation.is_empty(), "the fed figures are there");
    assert!(figures.totals.is_some(), "and the totals too");
    figures.new_process();
    assert!(
        figures.conversation.is_empty(),
        "a new engine process starts with `conversation = {{}}` (P324): {:?}",
        figures.conversation
    );
    assert!(figures.totals.is_none(), "and its totals fresh (P325)");
}

/// `close` of a process that died on its own still reaches the figures' reset
/// (P2224 makes the `finally` run for a dead process, P2240): the `Exited`
/// early return of `stop_engine` must clear, as Python's close clears once the
/// process is gone. Red: the early return skips the clear.
#[tokio::test]
async fn a_close_of_a_gone_process_clears_the_figures() {
    let engine = Engine::start("gone-clears").await;
    engine.feed().await;
    match Command::new("kill").args(["-9", &engine.pid.to_string()]).status() {
        Ok(_) => {}
        Err(e) => panic!("the test kills its own child: {e}"),
    }
    engine.wait_exited().await;
    match bounded!(engine.backend.unload()) {
        Ok(()) => {}
        Err(e) => panic!("the close of a gone process succeeds: {e:?}"),
    }
    assert!(
        engine.backend.conversation().is_empty(),
        "the gone process's figures are cleared (P2224, P2240)"
    );
    assert!(engine.backend.conversation_totals().is_none(), "and its totals");
}

/// The Ok path of the same close (the QUIT ladder ends the process) keeps
/// clearing - the fix must not lose Python's normal `close` reset.
#[tokio::test]
async fn a_clean_unload_clears_the_figures() {
    let engine = Engine::start("clean-clears").await;
    engine.feed().await;
    match bounded!(engine.backend.unload()) {
        Ok(()) => {}
        Err(e) => panic!("unload ends the stub: {e:?}"),
    }
    assert!(
        engine.backend.conversation().is_empty() && engine.backend.conversation_totals().is_none(),
        "the close clears what the process ends leave (P2240)"
    );
}
