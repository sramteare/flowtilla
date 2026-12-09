//! LE2 run r4: the dropped `start` future must never leave a `Running` engine without a session
//! (`ServedBasalt::start_attached`, the `TAKE_WAIT`-bounded keeper round trip, r4 item 1).
//!
//! Sibling of `tests/basalt_le2_served.rs` (the 400-line rule split it out; same harness pattern,
//! the conformance fake of `tests/basalt_la4/engine.sh`, never edited).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::future::Future;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant};

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::session_task::ByteSink;
use flowtilla_engine::basalt::backend::state::RunState;
use flowtilla_engine::basalt::served::ServedBasalt;
use flowtilla_engine::generate::{GenEvent, GenRequest, GenStream, Lease, Prompt};
use flowtilla_engine::process::tree;

/// The bound of every await: the fake decodes one token per 20 ms (`fake_batch.py:20, 240`).
const WAIT: Duration = Duration::from_secs(30);

/// The bound of the by-hand poll loop (brief r4 item 2): past it the test panics.
const POLL_GIVE_UP: Duration = Duration::from_secs(10);

/// The pause between hand polls (brief r4 item 2).
const POLL_PAUSE: Duration = Duration::from_millis(5);

/// The replica every lease of this file names.
const REPLICA: u64 = 7;

/// One await under [`WAIT`]: a test that outlives it fails instead of hanging.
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
        .join("../../logs/tmp/basalt_le2_served")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// The conformance fake's path, the LA4 stub dir's wrapped `engine.sh`.
fn engine_bin() -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/basalt_la4")
        .join("engine.sh")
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

fn spec(words: &[String]) -> LaunchSpec {
    LaunchSpec::new("A", "/packs/A.basalt").with_engine_words(words.to_vec())
}

/// The test sink: one sink per request, the ids below 256 read as bytes of text.
fn sinks() -> flowtilla_engine::basalt::backend::session_task::SinkMaker {
    Arc::new(|_, _| Box::new(ByteSink::new()))
}

/// One tokens-prompt request (the fake tokenizes one id per byte, `fake_batch.py:36-47`).
fn request_cap(prompt: &str, max_new: u32) -> GenRequest {
    GenRequest {
        input: Prompt::Tokens(prompt.bytes().map(u32::from).collect()),
        ..GenRequest::text(String::new(), max_new)
    }
}

/// The drop guard that ends the child when an assertion below fails (`basalt_la4_solo.rs` 105-131).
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

/// Drains the stream to its end: `true` when the engine answered it whole (branch one of the
/// disjunction), `false` when it refused with the not-sent text (the no-session wound).
async fn answered(stream: &mut GenStream) -> bool {
    loop {
        match bounded!(stream.next()) {
            Some(GenEvent::Delta(_)) => {}
            Some(GenEvent::Done { .. }) => return true,
            Some(GenEvent::Error(error)) => {
                let note = format!("{error}");
                assert!(
                    !note.contains("exited") && !note.contains("died"),
                    "a dead engine refuses with the not-sent text, the wound here is the LIVE one: {note}"
                );
                assert!(
                    note.contains("not sent"),
                    "the only refusal this test tolerates is the no-session one: {note}"
                );
                return false;
            }
            None => panic!("the stream ended without the engine's end"),
        }
    }
}

/// Brief r4 item 2: poll `start` by hand with a no-op waker; the moment the wrapped backend says
/// `Running` (`life.rs` 178 `state()`) while the future is still Pending, DROP it - that is a
/// caller's timeout landing after the inner start. Afterwards the disjunction must hold: either a
/// generation-1 `generate` is answered (a session is attached) or the engine is not `Running`
/// any more (it was stopped) - never a `Running` engine with no session.
#[tokio::test]
async fn a_start_dropped_after_ready_never_leaves_an_engine_without_a_session() {
    let dir = scratch("dropped");
    let (backend, inbox) = BasaltBackend::new(engine_bin(), dir.clone(), "engine", None, options(&dir));
    let served = ServedBasalt::new(backend, inbox, REPLICA, sinks());

    let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
    let report: SpawnReport = Box::new(move |spawned| {
        let _ = tx.send(spawned);
    });
    let words = vec!["--log".to_string(), dir.join("stdin.log").display().to_string()];
    let launch = spec(&words);

    let mut start = Some(Box::pin(served.start(&launch, Generation(1), report)));
    let mut cx = Context::from_waker(Waker::noop());
    let started = Instant::now();
    let mut guards: Vec<KillGuard> = Vec::new();
    let completed = loop {
        // Every iteration first collects a forked child (review finding 5), so no exit path - the
        // give-up below, an `Err` start - leaves one unguarded.
        if let Ok(spawned) = seen.try_recv() {
            guards.push(KillGuard::new(spawned.pids[0]));
        }
        assert!(
            started.elapsed() < POLL_GIVE_UP,
            "the start neither completed nor let the test drop it inside {POLL_GIVE_UP:?}"
        );
        match start
            .as_mut()
            .expect("the future lives until its own end")
            .as_mut()
            .poll(&mut cx)
        {
            Poll::Ready(result) => {
                drop(start.take());
                if let Ok(spawned) = seen.try_recv() {
                    guards.push(KillGuard::new(spawned.pids[0]));
                }
                break Some(result.unwrap_or_else(|err| panic!("the fake's start answers Ok: {err:?}")));
            }
            Poll::Pending => {
                if matches!(served.backend().state(), RunState::Running { .. }) {
                    // The caller's timeout lands HERE: the engine runs, the future goes.
                    drop(start.take());
                    break None;
                }
                tokio::time::sleep(POLL_PAUSE).await;
            }
        }
    };
    if let Ok(spawned) = seen.try_recv() {
        guards.push(KillGuard::new(spawned.pids[0]));
    }

    let stream = tokio::time::timeout(
        WAIT,
        served.generate(
            Lease {
                replica: REPLICA,
                generation: 1,
            },
            request_cap("ab", 32),
        ),
    )
    .await;
    let answered_session = match stream {
        Err(hang) => panic!("the generate hung for {hang:?} - neither branch of the disjunction"),
        Ok(Ok(mut stream)) => answered(&mut stream).await,
        Ok(Err(err)) => {
            let note = err.to_string();
            assert!(
                note.contains("not sent") || note.contains("unavailable"),
                "the wound under test is a LIVE engine with no session: {err:?}"
            );
            false
        }
    };

    if answered_session {
        assert!(
            completed.is_some(),
            "branch one held: the start future ran to its Ready and its session answered a generate"
        );
        return;
    }
    assert!(
        completed.is_none(),
        "a completed start left no session: the attach itself is missing"
    );
    // Branch two: the engine must not be Running any more (the timeout stopped it, or the M1
    // guard of the wrapped start ended the dropped start). Bounded: a Running engine with no
    // session is exactly the wound.
    let waited = Instant::now();
    while matches!(served.backend().state(), RunState::Running { .. }) {
        assert!(
            waited.elapsed() < WAIT,
            "neither branch held: the generate was refused with no session AND the engine is still Running"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}
