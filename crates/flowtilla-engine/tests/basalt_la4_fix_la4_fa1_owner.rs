//! LA4 fix run fa1 item 1 (H2, `logs/briefs/la4-fix-a1-owner.md`): a stdin write bigger than
//! the pipe must not strand the owner thread. Python never serialises an end behind a write:
//! `close` writes QUIT on the caller's thread and a failed write falls to `terminate()`
//! (basalt @ 0db0a4faa, serve/engine/process.py P2208-2213), and `_kill_silent`'s `proc.kill()`
//! (P2178) is a plain call that takes no writer lock. In `owner.rs` the `WriteLine` command ran
//! `write_all` on the owner thread itself: an engine that reads no stdin parks the whole thread
//! mid-write, so the stop ladder, the bare kill and the reap tick wait behind it forever.
//!
//! Both tests drive an engine stub that NEVER reads stdin: one `GENT`/`PROMPT` body over 1 MiB
//! fills the pipe (64 KiB) and parks the write. Then `unload` (the ladder) and the silent kill
//! (the bare KILL, from the session task's engine-silence watchdog) must still finish inside
//! their bounds. Every await sits under [`tokio::time::timeout`] and the child carries a
//! [`KillGuard`].

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::lines::Lines;
use flowtilla_engine::basalt::backend::session_task::{ByteSink, SilenceBounds, SinkMaker};
use flowtilla_engine::basalt::backend::state::{Bounds, RunState};
use flowtilla_engine::generate::{GenRequest, GenStream, Lease};
use flowtilla_engine::process::tree;

/// The bound of every await: the silent-kill test's watchdog fires seconds into the run
/// (the session task's own write waits are bounded), and the unload's ladder runs short rungs.
const WAIT: Duration = Duration::from_secs(30);
/// A prompt body well over 1 MiB: the pipe holds 64 KiB, so the write parks with 1 MiB+ of
/// the body still unwritten, exactly the brief's shape.
const BIG: usize = 2 * 1024 * 1024;
const REPLICA: u64 = 3;

macro_rules! bounded {
    ($wait:expr) => {
        tokio::time::timeout(WAIT, $wait)
            .await
            .expect("the test stayed inside its bound")
    };
}

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_la4_fix_la4_fa1_owner")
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

/// The engine stub, made at test time: it answers `INFO` and `READY` and then NEVER reads
/// stdin: the engine that lost step with the server, whose stdin fills up. `--slots 1`
/// makes it a batched engine (two requests can be live at once), and `text_prompt=1` lets
/// a text prompt go out as `PROMPT`/`GENT` raw bytes, so one body rides one stdin write.
fn blind_stub(dir: &Path, slots: &str) -> String {
    let path = dir.join("blind_engine.py");
    std::fs::write(
        &path,
        format!(
            "#!/usr/bin/env python3\n\
             import time\n\
             print('INFO engine=stub batch_slots={slots} text_prompt=1 slot_cache=1 continuous=1', flush=True)\n\
             print('READY 4096 stop', flush=True)\n\
             time.sleep(600)\n"
        ),
    )
    .expect("the stub script writes");
    std::fs::set_permissions(
        &path,
        <std::fs::Permissions as std::os::unix::fs::PermissionsExt>::from_mode(0o755),
    )
    .expect("the stub script is executable");
    path.display().to_string()
}

/// Test deadlines: a ready bound the stub beats at once, and a stop ladder short enough that
/// the TERM/KILL rungs (the stub reads no QUIT) answer well inside [`WAIT`].
fn short() -> Bounds {
    Bounds {
        ready_s: Duration::from_millis(250),
        quit_s: Duration::from_millis(150),
        term_s: Duration::from_millis(300),
        kill_s: Duration::from_millis(300),
    }
}

fn sinks() -> SinkMaker {
    Arc::new(|| Box::new(ByteSink::new()))
}

fn spawn_report() -> (SpawnReport, std::sync::mpsc::Receiver<Spawned>) {
    let (tx, rx) = std::sync::mpsc::channel();
    (
        Box::new(move |spawned| {
            let _ = tx.send(spawned);
        }),
        rx,
    )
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
    let proc = PathBuf::from(format!("/proc/{pid}"));
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while proc.exists() {
        if tokio::time::Instant::now() >= deadline {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    true
}

struct Engine {
    backend: BasaltBackend,
    _dir: PathBuf,
    _guard: KillGuard,
}

impl Engine {
    /// A batched engine that never reads stdin, with a session task on the named silence bounds.
    async fn start(name: &str, silence: SilenceBounds) -> Self {
        let dir = scratch(name);
        let (backend, inbox) = BasaltBackend::new(blind_stub(&dir, "1"), dir.clone(), "engine", None, options(&dir));
        let backend = backend.with_bounds(short());
        let (report, seen) = spawn_report();
        let spec =
            LaunchSpec::new("A", "/packs/A.basalt").with_engine_words(vec!["--slots".to_string(), "1".to_string()]);
        let ready = bounded!(backend.start(&spec, Generation(1), report))
            .expect("the stub reaches READY before anything is written to it");
        assert_eq!(ready.slots, 1);
        let spawned = seen.try_recv().expect("on_spawn ran before start returned");
        let guard = KillGuard::new(spawned.pids[0]);
        let lines: Lines = inbox.try_recv().expect("the Lines were handed out");
        backend
            .spawn_session_with(lines, &ready, REPLICA, sinks(), silence)
            .expect("the task attaches to the running process");
        Self {
            backend,
            _dir: dir,
            _guard: guard,
        }
    }

    async fn generate(&self, prompt: &str) -> GenStream {
        bounded!(self.backend.generate(
            Lease {
                replica: REPLICA,
                generation: 1,
            },
            GenRequest::text(prompt.to_string(), 32)
        ))
        .expect("a lease of the running generation is taken")
    }
}

/// Waits until the request's stdin write is parked: the session task hands the body over and
/// the pipe is full long before this returns, so the write is mid-flight on the write side.
async fn let_the_write_park() {
    tokio::time::sleep(Duration::from_millis(500)).await;
}

/// H2, the ladder: with a body over 1 MiB stuck in the engine's stdin, `unload` must still end
/// the engine inside its bounds. Buggy: the owner thread parks mid-`write_all`, the `Stop`
/// command waits behind it and the unload answers `TimedOut` with the child still running.
#[tokio::test]
async fn a_write_bigger_than_the_pipe_still_answers_the_unload() {
    let engine = Engine::start(
        "unload-blocked-write",
        SilenceBounds {
            first_token: Duration::from_secs(60),
            stall: Duration::from_secs(60),
            engine_silence_s: 0.0,
        },
    )
    .await;
    let _stream = engine.generate(&"x".repeat(BIG)).await;
    let_the_write_park().await;
    bounded!(engine.backend.unload()).expect("the unload must not wait behind the parked write");
    let RunState::Exited { exit, .. } = engine.backend.state() else {
        panic!("the unload published the exit: {:?}", engine.backend.state());
    };
    assert!(
        wait_gone(exit.pid).await,
        "the engine whose stdin was full is gone after the unload"
    );
}

/// H2, the bare kill: a second request's engine-silence watchdog asks for the silent kill
/// (`kill_silent`, the port of `_kill_silent` P2177-2179) while the first request's 2 MiB body
/// is parked in the stdin pipe. Buggy: the `Stop{bare}` command waits behind the owner's
/// `write_all` and the child is never killed. Fixed: the owner takes the kill the tick it
/// arrives, and only KILL ends this engine (it reads neither QUIT nor answers anything).
#[tokio::test]
async fn a_write_bigger_than_the_pipe_still_answers_the_silent_kill() {
    let engine = Engine::start(
        "silent-kill-blocked-write",
        SilenceBounds {
            first_token: Duration::from_secs(60),
            stall: Duration::from_secs(60),
            engine_silence_s: 0.5,
        },
    )
    .await;
    let _big = engine.generate(&"x".repeat(BIG)).await;
    let_the_write_park().await;
    let _small = engine.generate("ab").await;
    let started = std::time::Instant::now();
    let exit = bounded!(engine.backend.exited());
    assert_eq!(
        exit.generation,
        Generation(1),
        "the silent kill ended the started generation"
    );
    assert!(
        wait_gone(exit.pid).await,
        "the bare kill ended the engine whose stdin was full"
    );
    assert!(
        started.elapsed() < Duration::from_secs(20),
        "the silent kill answered inside its bounds, not after {:?}",
        started.elapsed()
    );
}
