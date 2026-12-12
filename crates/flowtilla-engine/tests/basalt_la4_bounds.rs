//! LA4 run R3b concern 3: the silence bounds. Each adapter bounds engine silence itself
//! (`docs/followups.md:102`); the session task holds every live request to the bounds of
//! [`SilenceBounds`] - production `FIRST_TOKEN_S`/`STREAM_STALL_S` (`bounds.rs`, no new
//! constants), a test injects seconds-long ones through `spawn_session_with`.
//!
//! A bound that runs out ends THAT request's stream with
//! [`GenEvent::Error(EngineError::TimedOut { op, after_s })`] - the `op` words the
//! `openai_child` path already uses (`stream.rs:792, 810`) - and hands the core
//! `Input::ConsumerLeft`, which stops and drains it as its phase says (P2133, P1849-1862).
//! The stub engine (`tests/basalt_la4/stub_engine.sh`) draws the two shapes:
//!
//! * `--silent` answers `READY` and nothing else - the before-the-first-token shape;
//! * `--one-token` (solo) answers one `T` line and then goes silent - the stall shape;
//!   its stdin log is what proves the core got the `STOP` its `close()` owes the engine.
//!
//! As in the other LA4 tests, every await sits under [`bounded`] and every child carries a
//! [`KillGuard`]; no test anywhere waits a real 300 s.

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
use flowtilla_engine::generate::{GenEvent, GenRequest, GenStream, Lease, Prompt};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::process::tree;

/// The bound of every await: the longest wait here is the injected 1 s bound plus the
/// engine's hand-offs.
const WAIT: Duration = Duration::from_secs(25);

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
        .join("../../logs/tmp/basalt_la4_bounds")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

fn stub_bin(which: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/basalt_la4")
        .join(which)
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

fn sinks() -> SinkMaker {
    Arc::new(|_, _| Box::new(ByteSink::new()))
}

/// One tokens-prompt request; the stub never needs more ids than the prompt letters.
fn request(prompt: &str, max_new: u32) -> GenRequest {
    GenRequest::new(Prompt::Tokens(prompt.bytes().map(u32::from).collect()), max_new)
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

/// One running stub engine whose session task was spawned with shrunk bounds.
struct Engine {
    backend: BasaltBackend,
    dir: PathBuf,
    log: PathBuf,
    _guard: KillGuard,
}

impl Engine {
    /// Start the stub with `words`, hand its [`Lines`] to a task bounded by `bounds`.
    async fn start(name: &str, words: &[&str], bounds: SilenceBounds) -> Self {
        let dir = scratch(name);
        let log = dir.join("stdin.log");
        let mut all: Vec<String> = words.iter().map(|word| (*word).to_string()).collect();
        all.extend(["--log".to_string(), log.display().to_string()]);
        let (backend, inbox) =
            BasaltBackend::new(stub_bin("stub_engine.sh"), dir.clone(), "engine", None, options(&dir));
        let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
        let report: SpawnReport = Box::new(move |spawned| {
            let _ = tx.send(spawned);
        });
        let ready = bounded!(backend.start(&spec(&all), Generation(1), report)).expect("the stub reaches READY");
        let spawned = seen.try_recv().expect("on_spawn ran before start returned");
        let guard = KillGuard::new(spawned.pids[0]);
        let lines: Lines = inbox.try_recv().expect("the Lines were handed out");
        let handle = backend
            .spawn_session_with(lines, &ready, REPLICA, sinks(), bounds)
            .expect("the task attaches to the running process");
        assert_eq!(handle.generation(), 1, "the task owns generation 1");
        Self {
            backend,
            dir,
            log,
            _guard: guard,
        }
    }

    /// The batched stub that answers `READY` and nothing else.
    async fn silent(name: &str) -> Self {
        Self::start(
            name,
            &["--slots", "2", "--silent"],
            SilenceBounds {
                first_token: Duration::from_secs(1),
                stall: Duration::from_secs(1),
                engine_silence_s: 300.0,
            },
        )
        .await
    }

    /// The solo stub that answers one `T` line and then goes silent.
    async fn one_token(name: &str) -> Self {
        Self::start(
            name,
            &["--one-token"],
            SilenceBounds {
                // Long enough that only the STALL bound can fire after the one token.
                first_token: Duration::from_secs(10),
                stall: Duration::from_secs(1),
                engine_silence_s: 300.0,
            },
        )
        .await
    }

    fn stdin_log(&self) -> String {
        std::fs::read_to_string(&self.log).unwrap_or_default()
    }

    /// Poll the stdin log until `wanted` is one of its lines, under [`WAIT`].
    async fn wait_log(&self, wanted: &str) -> String {
        let started = std::time::Instant::now();
        loop {
            let log = self.stdin_log();
            if log.lines().any(|line| line == wanted) {
                return log;
            }
            assert!(started.elapsed() < WAIT, "{wanted:?} never reached the engine: {log}");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    async fn generate(&self, prompt: &str) -> GenStream {
        bounded!(self.backend.generate(
            Lease {
                replica: REPLICA,
                generation: 1,
            },
            request(prompt, 32)
        ))
        .expect("a lease of the running generation is taken")
    }

    async fn unload(self) {
        assert!(
            bounded!(self.backend.unload()).is_ok(),
            "QUIT ends the child (the scratch dir {} keeps its log)",
            self.dir.display()
        );
    }
}

/// Read until the stream's terminal event, keeping the Deltas' text; panics on a `Done`.
async fn read_to_error(stream: &mut GenStream) -> (String, EngineError) {
    let mut text = String::new();
    loop {
        match next_event(stream).await {
            Some(GenEvent::Delta(delta)) => text.push_str(&delta.content),
            Some(GenEvent::Error(error)) => return (text, error),
            Some(GenEvent::Done { finish_reason, .. }) => {
                panic!("the silent engine ended the request on its own: {finish_reason:?}")
            }
            Some(GenEvent::Counted { .. }) => {}
            None => panic!("the stream ended without a terminal event"),
        }
    }
}

/// The before-the-first-token bound: the stub answers `READY` and then nothing, so the
/// request's run is cut exactly at the injected bound with the `first_token` word and its
/// seconds - the shape `openai_child/stream.rs:818-825` gives a head that never arrives.
/// The Error is the stream's last event; the channel stays open behind it until the core
/// has released the request, and an engine that answers nothing releases nothing (the
/// stall's `ConsumerLeft` went to the core either way - the solo shape of it, where the
/// core runs and therefore answers it with a `STOP`, is the next test's assertion).
#[tokio::test]
async fn a_run_without_first_token_is_cut_at_its_bound() {
    let engine = Engine::silent("first").await;
    let mut stream = engine.generate("ab").await;
    let (text, error) = read_to_error(&mut stream).await;
    assert!(text.is_empty(), "a silent engine delivered no Delta: {text:?}");
    assert_eq!(
        error,
        EngineError::TimedOut {
            op: "first_token",
            after_s: 1,
        },
        "TimedOut at the injected first-token bound"
    );
    engine.unload().await;
}

/// The stall bound: the solo stub answers one token and goes quiet; one second after that
/// token the stream ends with the `stream` word and the injected seconds
/// (`openai_child/stream.rs:810-813`), and the core - left as its consumer leaving - writes
/// the `STOP` its `finally` owes the engine (P2133) before it drains.
#[tokio::test]
async fn a_run_gone_quiet_is_cut_at_the_stall_bound() {
    let engine = Engine::one_token("stall").await;
    let mut stream = engine.generate("ab").await;
    match next_event(&mut stream).await {
        Some(GenEvent::Delta(delta)) => assert_eq!(delta.content, "A", "the stub's one T 65"),
        event => panic!("expected the one token, got {event:?}"),
    }
    let (text, error) = read_to_error(&mut stream).await;
    assert!(text.is_empty(), "nothing came after the one token: {text:?}");
    assert_eq!(
        error,
        EngineError::TimedOut {
            op: "stream",
            after_s: 1,
        },
        "TimedOut at the injected stall bound"
    );
    engine.wait_log("STOP").await;
    engine.unload().await;
}

/// The stream's next event past the request's one `Counted` (TG1b-2): the engine's prompt
/// count goes out ahead of the first Delta, and what a test below reads is a Delta.
async fn next_event(stream: &mut flowtilla_engine::generate::GenStream) -> Option<GenEvent> {
    loop {
        let Ok(event) = tokio::time::timeout(std::time::Duration::from_secs(30), stream.next()).await else {
            return None;
        };
        if !matches!(event, Some(GenEvent::Counted { .. })) {
            return event;
        }
    }
}
