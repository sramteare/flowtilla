//! LA4 run R7: the Rust backend's stdin bytes against Python's `ProcessEngine`.
//!
//! The five scenarios below send the same requests through [`BasaltBackend`] and through
//! Python's real `ProcessEngine` (basalt @ 0db0a4faa, serve/engine/process.py: `__init__`
//! 298, `generate` 2017, `generate_batched` 1417, `unload` 686), each over the conformance
//! fake behind `tests/basalt_la4/tee_engine.py`, which records every byte the engine's
//! stdin receives. The Python side's recordings are the committed golden files under
//! `tests/data/basalt_la4_stdin/`; every test compares its own recording with its golden
//! file byte for byte and shows both texts when they differ.
//!
//! The goldens are regenerated with (as in `serve/tests/test_parallel.py` 380-410, the fake
//! behind a `Popen` patch; `<basalt>` stands for a Basalt checkout):
//!
//! ```text
//! <basalt>/.venv/bin/python -I -B crates/flowtilla-engine/tests/basalt_la4/record_python.py <basalt>
//! ```
//!
//! As in `tests/basalt_la4_quit.rs`, every await sits under [`bounded`] and every started
//! child carries a [`KillGuard`]; `bounded!` and the fallible helpers panic instead of
//! `expect`, so this file needs no allow attribute.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::lines::Lines;
use flowtilla_engine::basalt::backend::session_task::{ByteSink, SinkMaker};
use flowtilla_engine::generate::{FinishReason, GenEvent, GenRequest, GenStream, Lease, Prompt, Sampling};
use flowtilla_engine::process::tree;

/// The bound of every await: the slowest case is the 50-token cancel run, capped by the
/// fake's ten-token reply at 20 ms per token.
const WAIT: Duration = Duration::from_secs(25);

/// The replica every lease of this file names.
const REPLICA: u64 = 7;

/// The prompt every scenario sends, as engine token ids.
const IDS: [u32; 3] = [1, 2, 3];

/// One await under [`WAIT`]: a test that outlives it fails instead of hanging.
macro_rules! bounded {
    ($wait:expr) => {
        match tokio::time::timeout(WAIT, $wait).await {
            Ok(outcome) => outcome,
            Err(_) => panic!("the test stayed inside its bound"),
        }
    };
}

/// A scratch dir of one test under `logs/tmp/` (no `/tmp`; `logs/` is git-ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_la4_stdin")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap_or_else(|why| panic!("the scratch dir creates under logs/tmp: {why}"));
    dir
}

/// The fake wrapped in the stdin recorder.
fn tee_bin() -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/basalt_la4/tee_engine.py")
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
fn sinks() -> SinkMaker {
    Arc::new(|_, _| Box::new(ByteSink::new()))
}

/// One [`IDS`]-prompt request with a named token cap and default sampling.
fn request(max_new: u32) -> GenRequest {
    GenRequest::new(Prompt::Tokens(IDS.to_vec()), max_new)
}

/// The `batch_sampling` request: the same values Python's scenario passes as its
/// `sampling` dict (`sampling_keys`, process.py:968).
fn sampling_request() -> GenRequest {
    GenRequest {
        sampling: Sampling {
            temperature: Some(0.7),
            top_p: Some(0.9),
            top_k: Some(20),
            seed: Some(7),
            ..Sampling::default()
        },
        ..request(4)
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

/// One running tee'd fake with its session task and the file the wrapper records.
struct Engine {
    backend: BasaltBackend,
    dir: PathBuf,
    rec: PathBuf,
    _guard: KillGuard,
}

impl Engine {
    /// Start the wrapper with `--record <rec>` and `words`, hand its [`Lines`] to a
    /// session task and attach that task. `slots` is what READY must open.
    async fn start(name: &str, slots: u32, words: &[&str]) -> Self {
        let dir = scratch(name);
        let rec = dir.join("stdin.bin");
        let mut all: Vec<String> = vec!["--record".to_string(), rec.display().to_string()];
        all.extend(words.iter().map(|word| (*word).to_string()));
        let (backend, inbox) = BasaltBackend::new(tee_bin(), dir.clone(), "engine", None, options(&dir));
        let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
        let report: SpawnReport = Box::new(move |spawned| {
            let _ = tx.send(spawned);
        });
        let ready = bounded!(backend.start(&spec(&all), Generation(1), report))
            .unwrap_or_else(|why| panic!("the tee'd fake reaches READY: {why:?}"));
        let spawned = seen
            .try_recv()
            .unwrap_or_else(|why| panic!("on_spawn ran before start returned: {why}"));
        let guard = KillGuard::new(spawned.pids[0]);
        assert_eq!(ready.slots, slots, "the scenario opens {slots} slot(s)");
        let lines: Lines = inbox
            .try_recv()
            .unwrap_or_else(|why| panic!("the Lines were handed out: {why}"));
        let handle = backend
            .spawn_session(lines, &ready, REPLICA, sinks())
            .unwrap_or_else(|| panic!("the task attaches to the running process"));
        assert_eq!(handle.generation(), 1, "the task owns generation 1");
        Self {
            backend,
            dir,
            rec,
            _guard: guard,
        }
    }

    /// Hand a request to the engine and take its stream.
    async fn generate(&self, req: GenRequest) -> GenStream {
        bounded!(self.backend.generate(
            Lease {
                replica: REPLICA,
                generation: 1,
            },
            req
        ))
        .unwrap_or_else(|why| panic!("a lease of the running generation is taken: {why:?}"))
    }

    async fn unload(&self) {
        assert!(
            bounded!(self.backend.unload()).is_ok(),
            "QUIT ends the wrapper (the scratch dir {} keeps its recording)",
            self.dir.display()
        );
    }

    /// Compare the recorded stdin bytes with the scenario's golden file, showing both.
    fn assert_stdin(&self, name: &str) {
        let got = std::fs::read(&self.rec).unwrap_or_else(|why| panic!("the recording is there: {why}"));
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/data/basalt_la4_stdin")
            .join(format!("{name}.txt"));
        let want = std::fs::read(&path).unwrap_or_else(|why| panic!("the golden file is there: {why}"));
        assert_eq!(
            got,
            want,
            "{name}: the stdin bytes differ\nrust wrote:\n{}\npython wrote:\n{}",
            String::from_utf8_lossy(&got),
            String::from_utf8_lossy(&want)
        );
    }
}

/// Read one stream to its end; the fake answers every plain request with its whole reply.
async fn collect(stream: &mut GenStream) -> FinishReason {
    loop {
        match next_event(stream).await {
            Some(GenEvent::Delta(_) | GenEvent::Counted { .. }) => {}
            Some(GenEvent::Done { finish_reason, .. }) => return finish_reason,
            Some(GenEvent::Error(error)) => panic!("the request failed: {error:?}"),
            None => panic!("the stream ended without the engine's end"),
        }
    }
}

/// The same request a Python `generate` reads to its end: the engine saw `GEN 4 1,2,3`
/// and a `QUIT`, and nothing between them. The four tokens the cap allows are not the
/// reply's end id, so the run ends `length` (`fake_batch.py:241`).
#[tokio::test]
async fn solo_one_writes_the_bytes_python_writes() {
    let engine = Engine::start("solo_one", 0, &[]).await;
    let mut stream = engine.generate(request(4)).await;
    assert_eq!(collect(&mut stream).await, FinishReason::Length);
    engine.unload().await;
    engine.assert_stdin("solo_one");
}

/// One request alone on a batched engine runs as the solo phase of the batched path:
/// its prompt held by `PROMPTI`, matched by `PMATCH`, run as `GEN 4 #1` and freed by
/// `PFREE` (process.py:1417 `generate_batched`).
#[tokio::test]
async fn batch_one_writes_the_bytes_python_writes() {
    let engine = Engine::start("batch_one", 2, &["--max-running", "2"]).await;
    let mut stream = engine.generate(request(4)).await;
    assert_eq!(collect(&mut stream).await, FinishReason::Length);
    engine.unload().await;
    engine.assert_stdin("batch_one");
}

/// Two requests in turn on a batched engine: each holds its prompt under its own handle
/// and frees it before the next one arrives.
#[tokio::test]
async fn batch_two_in_turn_writes_the_bytes_python_writes() {
    let engine = Engine::start("batch_two_in_turn", 2, &["--max-running", "2"]).await;
    let mut first = engine.generate(request(4)).await;
    assert_eq!(collect(&mut first).await, FinishReason::Length);
    let mut second = engine.generate(request(4)).await;
    assert_eq!(collect(&mut second).await, FinishReason::Length);
    engine.unload().await;
    engine.assert_stdin("batch_two_in_turn");
}

/// The sampling words travel on the `GEN` line in Python's key order: temperature,
/// `top_p`, `top_k`, seed (`sampling_keys`, process.py:968).
#[tokio::test]
async fn batch_sampling_writes_the_bytes_python_writes() {
    let engine = Engine::start("batch_sampling", 2, &["--max-running", "2"]).await;
    let mut stream = engine.generate(sampling_request()).await;
    assert_eq!(collect(&mut stream).await, FinishReason::Length);
    engine.unload().await;
    engine.assert_stdin("batch_sampling");
}

/// A cancel after the second token of a lone batched request: Python's early-leaving
/// consumer STOPs the run and drains it to the DONE before the `PFREE`
/// (process.py:2138-2163, the solo phase's stop and drain).
#[tokio::test]
async fn batch_cancel_writes_the_bytes_python_writes() {
    let engine = Engine::start("batch_cancel", 2, &["--max-running", "2"]).await;
    let mut stream = engine.generate(request(50)).await;
    for _ in 0..2 {
        assert!(
            matches!(next_event(&mut stream).await, Some(GenEvent::Delta(_))),
            "the fake answers the solo run one T token at a time"
        );
    }
    stream.cancel();
    let mut reason = None;
    while let Some(event) = next_event(&mut stream).await {
        match event {
            GenEvent::Delta(_) | GenEvent::Counted { .. } => {}
            GenEvent::Done { finish_reason, .. } => {
                reason = Some(finish_reason);
                break;
            }
            GenEvent::Error(error) => panic!("the request failed: {error:?}"),
        }
    }
    assert!(reason.is_some(), "the cancelled run still ended on its DONE");
    engine.unload().await;
    engine.assert_stdin("batch_cancel");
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
