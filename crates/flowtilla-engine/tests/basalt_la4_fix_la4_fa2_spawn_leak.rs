//! LA4 fix run fa2, item 1 (la4a-H1): a `start` future dropped while it waits
//! for the owner thread's spawn reply must still end the child that thread
//! forks. `StopOnDrop` used to be armed only after the spawn reply, so a start
//! cancelled at that await left the forked child running with its stdout dropped
//! and reported `Running` (basalt @ 0db0a4faa, serve/engine/process.py P347: the
//! child is owned the instant `self.proc = proc` lands, and every later path ends
//! it).
//!
//! The drop is made deterministic by driving the start future exactly ONE poll:
//! that poll runs `start_engine` up to its first await - the spawn-reply wait -
//! and parks there (the owner thread cannot have forked and replied within the
//! few microseconds of that synchronous run). Dropping the future at that park
//! point is the window the guard must cover.
//!
//! Every await sits under [`tokio::time::timeout`], and every child a leaked
//! start leaves behind is reaped by [`Cleanup`].

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::future::Future;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::task::Poll;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::state::Bounds;
use flowtilla_engine::process::tree;

/// The bound of every other await in this file.
const WAIT: Duration = Duration::from_secs(30);

/// How long to wait for a cancelled start's child to appear and then to go away:
/// a fixed stub that is never stopped stays alive the whole window (the red
/// case), a stopped one is gone in about a second.
const GONE_WAIT: Duration = Duration::from_secs(5);

/// Attempts per run: one is enough on a cold anchor, the rest guard a rare
/// scheduler hiccup that parks the future past the spawn reply.
const ATTEMPTS: usize = 3;

macro_rules! bounded {
    ($wait:expr) => {
        tokio::time::timeout(WAIT, $wait)
            .await
            .expect("the test stayed inside its bound")
    };
}

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_la4_fix_la4_fa2_spawn_leak")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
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

/// Shrunken stop rungs: the cancelled child is ended by TERM (the pre-READY stub
/// sleeps and never reads its stdin), so the ladder must not wait a production
/// QUIT rung for it.
fn bounds() -> Bounds {
    Bounds {
        ready_s: Duration::from_secs(20),
        quit_s: Duration::from_millis(300),
        term_s: Duration::from_millis(300),
        kill_s: Duration::from_millis(500),
    }
}

/// Ends every child id recorded here when the test unwinds, including on a failed
/// assertion: a leaked child from a broken build must not survive the test.
struct Cleanup {
    pids: Vec<u32>,
}

impl Cleanup {
    fn new() -> Self {
        Self { pids: Vec::new() }
    }
}

impl Drop for Cleanup {
    fn drop(&mut self) {
        for &pid in &self.pids {
            if tree::identity(pid).is_some() {
                let _ = Command::new("kill").args(["-9", &pid.to_string()]).status();
            }
        }
    }
}

/// Poll the stub's pid file until it names a child, then until that child is gone.
/// Answers whether the child came and went inside [`GONE_WAIT`].
async fn child_started_then_gone(pidfile: &Path) -> bool {
    let gone = |pid: u32| tree::identity(pid).is_none();
    let mut pid = 0;
    let mut seen = std::time::Instant::now();
    while pid == 0 {
        if let Ok(text) = std::fs::read_to_string(pidfile) {
            pid = text.trim().parse().unwrap_or(0);
        }
        if pid != 0 || seen.elapsed() >= GONE_WAIT {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    if pid == 0 {
        // No child was ever forked: there is nothing the fix could have left behind.
        return true;
    }
    seen = std::time::Instant::now();
    while !gone(pid) {
        if seen.elapsed() >= GONE_WAIT {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    true
}

/// One attempt: drive a start one poll (parking it at the spawn-reply await),
/// drop it, and answer whether the child that forked afterwards is gone.
async fn drop_a_start_midway(label: &str, cleanup: &mut Cleanup) -> bool {
    let dir = scratch(label);
    let pidfile = dir.join("child.pid");
    let words = vec![
        "--pid-file".to_string(),
        pidfile.display().to_string(),
        "--ready-delay".to_string(),
        "600".to_string(),
    ];
    let (backend, _inbox) = BasaltBackend::new(stub_bin(), dir.clone(), "engine", None, options(&dir));
    let backend = backend.with_bounds(bounds());
    let (tx, _seen) = std::sync::mpsc::channel::<Spawned>();
    let report: SpawnReport = Box::new(move |spawned| {
        let _ = tx.send(spawned);
    });
    let spec = LaunchSpec::new("A", "/packs/A.basalt").with_engine_words(words);
    {
        let fut = backend.start(&spec, Generation(1), report);
        tokio::pin!(fut);
        // A single poll drives the start to its first await - the spawn-reply
        // wait (the owner thread cannot have forked and replied within these few
        // microseconds, so the state is still `Starting`) - and parks there. The
        // future is dropped by the block's end, at that await; the backend lives
        // on, so the owner thread keeps the child it forked.
        bounded!(std::future::poll_fn(|cx| {
            let _ = fut.as_mut().poll(cx);
            Poll::Ready(())
        }));
    }
    // A child forked by the owner thread (if any) is now ours to reap.
    if let Ok(text) = tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            if let Ok(t) = std::fs::read_to_string(&pidfile) {
                break t;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    {
        if let Ok(pid) = text.trim().parse::<u32>() {
            cleanup.pids.push(pid);
        }
    }
    // Measure the child's fate with the backend STILL ALIVE: a backend that is
    // dropped hands its command sender away, the owner thread reads the channel
    // as disconnected and ends the child on its way out - so only a backend kept
    // live shows whether the cancelled start's own guard ended it.
    let gone = bounded!(child_started_then_gone(&pidfile));
    drop(backend);
    gone
}

/// A start future cancelled at the spawn-reply await ends the child its owner
/// forks: with the guard armed before that await, the `StopOnDrop` reaches the
/// owner thread and the child is gone. Without it, the owner thread keeps the
/// child it forked and the assertion sees it alive.
#[tokio::test]
async fn a_dropped_start_ends_the_child_it_forked() {
    let mut cleanup = Cleanup::new();
    let mut leaked = Vec::new();
    for attempt in 0..ATTEMPTS {
        let label = format!("leak{attempt}");
        if !drop_a_start_midway(&label, &mut cleanup).await {
            leaked.push(label);
        }
    }
    assert!(
        leaked.is_empty(),
        "a start cancelled during the spawn reply left its child running: {leaked:?}"
    );
}
