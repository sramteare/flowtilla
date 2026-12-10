//! LA4 fix run fe2 item 2 (c NEW-2, `logs/briefs/la4-fix-e2-sleep-book-ends.md`): a
//! sleep or wake whose FUTURE is dropped mid-await must not leave the sleep book stuck.
//! Python cannot be left half-done like that: its `sleep` runs inside
//! `with self.sleep_lock:` (`basalt @ 0db0a4faa, serve/engine/process.py` P793) in the
//! calling thread, and a control command whose answer is never read RETIRES the engine
//! (`_vram_command`: `_retire(f"the {what} command timed out")` P848, and the
//! over-deadline branch P863-865) - so either the lock stays held (the server is not
//! serving) or the engine is ended. Here the sleep lock is the sleep book, the router's
//! op timeout drops the future, and a `CatchPanic` unwinds it: without the claim's
//! [`ClaimGuard`] the book stays `GoingToSleep` forever - every `generate` answers
//! `Asleep` and every later sleep, wake, evict and close waits in `wait_settled` for a
//! change that never comes, and the engine the abandoned SLEEP may have started runs on.
//!
//! The stub is `tests/basalt_la4/sleep_engine.sh` with `--mute-sleep`: it reads and
//! logs a SLEEP and never answers it, and the backend's control timeout is far longer
//! than the test's, so the sleep can only be abandoned. Every await sits under
//! [`tokio::time::timeout`] and the child carries a [`KillGuard`], as in
//! `tests/basalt_la4_fix_fc_sleep.rs`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, ParkCheck, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::lines::Lines;
use flowtilla_engine::basalt::backend::session_task::{ByteSink, SinkMaker};
use flowtilla_engine::basalt::backend::state::Bounds;
use flowtilla_engine::basalt::suspend::FakeDriver;
use flowtilla_engine::process::tree;

/// The bound of every await that must simply not hang.
const WAIT: Duration = Duration::from_secs(30);

/// How long the sleep may run before the test abandons it, as the router's op
/// timeout would: the mute stub answers nothing for [`CTL`].
const SLEEP_BOUND: Duration = Duration::from_millis(300);

/// The bound of the unload that must still answer after the abandoned sleep.
const UNLOAD_BOUND: Duration = Duration::from_secs(15);

/// The backend's own control-command bound, far past [`UNLOAD_BOUND`]: the SLEEP
/// is abandoned by the test, never by the control timeout.
const CTL: Duration = Duration::from_secs(30);

/// The replica every lease of this file names.
const REPLICA: u64 = 7;

/// The per-card footprint the injected reader measures after a SLEEP.
const FOOTPRINT: &[(u32, u64)] = &[(0, 900)];

macro_rules! bounded {
    ($wait:expr) => {
        tokio::time::timeout(WAIT, $wait)
            .await
            .expect("the test stayed inside its bound")
    };
}

/// A scratch dir of one test under `logs/tmp/` (no `/tmp`; `logs/` is git-ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_la4_fix_la4_fe2_abandoned_sleep")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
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

fn park_yes() -> ParkCheck {
    Box::new(|_| true)
}

fn sinks() -> SinkMaker {
    Arc::new(|_, _| Box::new(ByteSink::new()))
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

/// One running SOLO sleep-stub engine with its session task and its fake driver.
struct Engine {
    backend: BasaltBackend,
    log: PathBuf,
    pid: u32,
    _guard: KillGuard,
    _dir: PathBuf,
}

impl Engine {
    /// Start the stub (extra `words` reach it after the engine words) with the
    /// control bound `ctl`, attach a session task, hand in the fake driver and the
    /// `[0 -> 900 MiB]` footprint reader.
    async fn stub(name: &str, words: &[&str], ctl: Duration) -> Self {
        let dir = scratch(name);
        let log = dir.join("stdin.log");
        let mut all: Vec<String> = words.iter().map(|word| (*word).to_string()).collect();
        all.extend(["--log".to_string(), log.display().to_string()]);
        let footprint: Vec<(u32, u64)> = FOOTPRINT.to_vec();
        let (backend, inbox) = BasaltBackend::new(stub_path(), dir.clone(), "engine", None, options(&dir));
        let backend = backend
            .with_bounds(bounds())
            .with_ctl_timeout(ctl)
            .with_driver(Arc::new(FakeDriver::new()))
            .with_parked_reader(Arc::new(move |_| footprint.clone()));
        let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
        let report: SpawnReport = Box::new(move |spawned| {
            let _ = tx.send(spawned);
        });
        let spec = LaunchSpec::new("A", "/packs/A.basalt").with_engine_words(all);
        let ready = bounded!(backend.start(&spec, Generation(1), report)).expect("the stub reaches READY");
        let spawned = seen.try_recv().expect("on_spawn ran before start returned");
        let guard = KillGuard::new(spawned.pids[0]);
        assert_eq!(ready.slots, 0, "the sleep stub is a solo engine");
        let lines: Lines = inbox.try_recv().expect("the Lines were handed out");
        backend
            .spawn_session(lines, &ready, REPLICA, sinks())
            .expect("the task attaches to the running process");
        Self {
            backend,
            log,
            pid: spawned.pids[0],
            _guard: guard,
            _dir: dir,
        }
    }

    fn stdin_log(&self) -> String {
        std::fs::read_to_string(&self.log).unwrap_or_default()
    }
}

/// Waits (bounded) until the mute stub read and logged its SLEEP: from here the
/// sleep is a control command with no answer, and its future is abandoned.
async fn wait_muted_sleep(log: &Path) {
    bounded!({
        async {
            while !std::fs::read_to_string(log)
                .unwrap_or_default()
                .lines()
                .any(|line| line == "SLEEP")
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        }
    });
}

/// A sleep whose future is dropped while its SLEEP waits (the router's op timeout,
/// a `CatchPanic`) leaves neither a stuck book nor a running engine behind: the
/// unload answers within 15 s and the abandoned engine is gone. Red today: the book
/// stays `GoingToSleep`, so `close_engine` waits in `wait_settled` forever and the
/// timeout of the unload fires.
#[tokio::test]
async fn an_abandoned_sleep_still_ends_the_engine_and_settles_the_book() {
    let engine = Engine::stub("abandoned-sleep", &["--mute-sleep"], CTL).await;
    let abandoned = tokio::time::timeout(SLEEP_BOUND, engine.backend.sleep(park_yes())).await;
    assert!(
        abandoned.is_err(),
        "the mute stub answers no SLEEP, so the sleep is abandoned: {abandoned:?}"
    );
    let stdin = engine.stdin_log();
    assert!(
        stdin.lines().any(|line| line == "SLEEP"),
        "the SLEEP reached the engine before the future was dropped: {stdin}"
    );
    wait_muted_sleep(&engine.log).await;
    let unloaded = tokio::time::timeout(UNLOAD_BOUND, engine.backend.unload()).await;
    assert!(
        matches!(unloaded, Ok(Ok(()))),
        "the abandoned sleep may not strand the book: the unload answers within {} s: {unloaded:?}",
        UNLOAD_BOUND.as_secs()
    );
    let exit = bounded!(engine.backend.exited());
    assert_eq!(exit.generation, Generation(1), "the exit of the started generation");
    assert!(
        exit.note.contains("the sleep was abandoned before the engine answered"),
        "the abandoned sleep ended its engine itself: {}",
        exit.note
    );
    assert!(
        tree::identity(engine.pid).is_none(),
        "the abandoned sleep's engine is gone: pid {}",
        engine.pid
    );
}
