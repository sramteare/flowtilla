//! LE2 run r1: `basalt::served` - the production wrapper that attaches a session task to a
//! started Basalt engine on every successful start, where today only tests do it
//! (`tests/basalt_la4_solo.rs` 156-180, `tests/basalt_la4_wake.rs` 133-156).
//!
//! Every test here goes through `ServedBasalt` and `Backend` methods only, with `ByteSink` as the
//! sink, over the LA4 stubs (used, never edited): the conformance fake
//! (`tests/basalt_la4/engine.sh`) and the sleep stub (`tests/basalt_la4/sleep_engine.sh`).
//! Every await sits under [`bounded`] and every started child carries a [`KillGuard`], as in
//! `tests/basalt_la4_solo.rs`.
//!
//! `stale_lines_are_skipped` (brief item 6) is SKIPPED: no stub leaves `Lines` behind a FAILED
//! start - the only hand-off is `start.rs` 372, on the path that answers `Ok` (fix run fe1), and
//! `err_before_ready.sh` dies before READY (no `Lines` ever built) while `fatal_after_ready.sh`
//! hands its `Lines` out on a start that answers `Ok` (`basalt_la4_life.rs`'s fatal test).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, ParkCheck, ParkOutcome, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::session_task::ByteSink;
use flowtilla_engine::basalt::backend::state::Bounds;
use flowtilla_engine::basalt::served::ServedBasalt;
use flowtilla_engine::basalt::suspend::FakeDriver;
use flowtilla_engine::generate::{FinishReason, GenEvent, GenRequest, GenStream, Lease, Prompt, Usage};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::process::tree;

/// The bound of every await: the fake decodes one token per 20 ms (`fake_batch.py:20, 240`) and
/// the sleep stub the same (`sleep_engine.sh`), so every stream here ends well inside it.
const WAIT: Duration = Duration::from_secs(30);

/// The replica every lease of this file names.
const REPLICA: u64 = 7;

/// The `NOT_SENT` text of `session_task.rs` 88, spelled out (it is `pub(super)`).
const NOT_SENT: &str = "the engine is unavailable; this request was not sent";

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

fn stub_path(which: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/basalt_la4")
        .join(which)
        .display()
        .to_string()
}

/// The conformance fake's path, the LA4 stub dir's wrapped `engine.sh`.
fn engine_bin() -> String {
    stub_path("engine.sh")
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

/// One tokens-prompt request: the prompt as the fake tokenizes it (one id per byte,
/// `fake_batch.py:36-47`), with the token cap named (the stubs stream `max_new` of them).
fn request_cap(prompt: &str, max_new: u32) -> GenRequest {
    GenRequest::new(Prompt::Tokens(prompt.bytes().map(u32::from).collect()), max_new)
}

/// The park's time bounds shrunk, as in `tests/basalt_la4_wake.rs` (no test waits a
/// production rung of the stop ladder).
fn bounds() -> Bounds {
    Bounds {
        ready_s: Duration::from_secs(10),
        quit_s: Duration::from_secs(1),
        term_s: Duration::from_secs(1),
        kill_s: Duration::from_secs(2),
    }
}

/// The RAM check that always fits.
fn park_yes() -> ParkCheck {
    Box::new(|_| true)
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

/// One `ServedBasalt` over one engine binary, plus its stdin log path.
struct Served {
    backend: ServedBasalt,
    log: PathBuf,
}

impl Served {
    /// Wrap a backend for `bin` (shaped by the caller's `build`) into a `ServedBasalt` on
    /// [`REPLICA`] and the [`sinks`] maker, over a fresh scratch dir.
    fn wrap(name: &str, bin: String, build: impl FnOnce(BasaltBackend) -> BasaltBackend) -> Self {
        let dir = scratch(name);
        let log = dir.join("stdin.log");
        let (backend, inbox) = BasaltBackend::new(bin, dir.clone(), "engine", None, options(&dir));
        Self {
            backend: ServedBasalt::new(build(backend), inbox, REPLICA, sinks()),
            log,
        }
    }

    /// The conformance fake as a solo engine (`SoloEngine::fake`, `basalt_la4_solo.rs` 142-144).
    fn fake(name: &str) -> Self {
        Self::wrap(name, engine_bin(), |backend| backend)
    }

    /// Start one generation through the `Backend` method, its `on_spawn` pid under a [`KillGuard`].
    async fn start(&self, generation: u64) -> (flowtilla_engine::backend::Ready, KillGuard) {
        let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
        let report: SpawnReport = Box::new(move |spawned| {
            let _ = tx.send(spawned);
        });
        let log = self.log.clone();
        let words = vec!["--log".to_string(), log.display().to_string()];
        let ready = bounded!(self.backend.start(&spec(&words), Generation(generation), report))
            .unwrap_or_else(|err| panic!("generation {generation} never answered `ServedBasalt` with READY: {err:?}"));
        let spawned = seen.try_recv().expect("on_spawn ran before start returned");
        let guard = KillGuard::new(spawned.pids[0]);
        assert_eq!(
            ready.slots, 0,
            "an INFO without batch_slots opens no slot (fake_batch.py:74)"
        );
        (ready, guard)
    }

    /// Hand a request of `generation` to the engine and take its stream, refusing a
    /// [`NOT_SENT`]-style refusal loudly (a `ServedBasalt` that never attached its session).
    async fn generate(&self, prompt: &str, max_new: u32, generation: u64) -> GenStream {
        match bounded!(self.backend.generate(
            Lease {
                replica: REPLICA,
                generation
            },
            request_cap(prompt, max_new)
        )) {
            Ok(stream) => stream,
            Err(err) => panic!("a lease of the running generation is taken, the answer was: {err}"),
        }
    }

    /// The engine was asked to end, and did.
    async fn unload(self) {
        assert!(bounded!(self.backend.unload()).is_ok(), "QUIT ends the stub");
    }
}

/// Read one stream to its end, keeping the deltas' text and their count; an `Error` event, or a
/// stream that ends without the engine's end, fails the test (`basalt_la4_solo.rs` 244-263).
async fn collect(stream: &mut GenStream) -> (String, usize, FinishReason, Usage) {
    let mut text = String::new();
    let mut deltas = 0;
    loop {
        match next_event(stream).await {
            Some(GenEvent::Delta(delta)) => {
                text.push_str(&delta.content);
                if !delta.content.is_empty() {
                    deltas += 1;
                }
            }
            Some(GenEvent::Done {
                finish_reason, usage, ..
            }) => return (text, deltas, finish_reason, usage),
            Some(GenEvent::Error(error)) => {
                let note = format!("{error}");
                assert!(!note.contains("not sent"), "the engine answered, no NOT_SENT: {note}");
                panic!("the request failed: {error:?}")
            }
            Some(GenEvent::Counted { .. }) => {}
            None => panic!("the stream ended without the engine's end"),
        }
    }
}

/// Waits until the stub's stdin log holds `wanted` as a line, under [`WAIT`].
async fn wait_log(log: &Path, wanted: &str) {
    let started = std::time::Instant::now();
    loop {
        let text = std::fs::read_to_string(log).unwrap_or_default();
        if text.lines().any(|line| line == wanted) {
            return;
        }
        assert!(started.elapsed() < WAIT, "{wanted:?} never reached the engine: {text}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// Brief test 1: `ServedBasalt::start` attaches the session task itself - a generate with a lease
/// of that generation and replica streams deltas and ends with a Done, never a `NOT_SENT` error.
#[tokio::test]
async fn a_started_engine_answers_a_generate() {
    let engine = Served::fake("generate");
    let (_ready, _guard) = engine.start(1).await;
    let mut stream = engine.generate("ab", 32, 1).await;
    let (text, deltas, finish, usage) = collect(&mut stream).await;
    assert_eq!(text, "ok, done.", "the fake's solo reply (fake_batch.py:82)");
    assert_eq!(deltas, 9, "one T line per text byte (fake_batch.py:238)");
    assert_eq!(finish, FinishReason::Stop, "the run ends on the end id");
    assert_eq!(
        usage,
        Usage {
            prompt_tokens: 2,
            completion_tokens: 10,
            ..Usage::default()
        },
        "DONE 10 2 5.0 200.0 stop 0 0 0"
    );
    engine.unload().await;
}

/// Brief test 2: as `basalt_la4_solo.rs`'s cancel test, through `ServedBasalt`: a cancel after the
/// third delta ends the stream with `FinishReason::Cancel` and no delta after it.
#[tokio::test]
async fn a_cancelled_generate_ends_with_cancel() {
    let engine = Served::fake("cancel");
    let (_ready, _guard) = engine.start(1).await;
    let mut stream = engine.generate("ab", 32, 1).await;
    let mut text = String::new();
    for _ in 0..3 {
        match next_event(&mut stream).await {
            Some(GenEvent::Delta(delta)) => text.push_str(&delta.content),
            other => panic!("expected one of the first three deltas, got {other:?}"),
        }
    }
    assert_eq!(text, "ok,", "three of the fake's T lines");
    stream.cancel();
    let mut deltas_after = 0;
    let reason = loop {
        match next_event(&mut stream).await {
            Some(GenEvent::Delta(_)) => deltas_after += 1,
            Some(GenEvent::Done { finish_reason, .. }) => break finish_reason,
            Some(GenEvent::Error(error)) => panic!("the request failed: {error:?}"),
            Some(GenEvent::Counted { .. }) => {}
            None => panic!("the stream ended without the engine's end"),
        }
    };
    assert_eq!(
        reason,
        FinishReason::Cancel,
        "the DONE after the STOP says cancel (fake_batch.py:241)"
    );
    assert_eq!(deltas_after, 0, "no Delta after the cancel (P2081-2082)");
    engine.unload().await;
}

/// Brief test 3: after `unload` the state is `Exited`, so the next `generate` is refused with the
/// backend's own death error (`session_wiring.rs` `generate_engine`), bounded - never a hang.
#[tokio::test]
async fn unload_then_a_generate_is_refused() {
    let engine = Served::fake("refused");
    let (_ready, _guard) = engine.start(1).await;
    bounded!(engine.backend.unload()).expect("QUIT ends the fake");
    let err = bounded!(engine.backend.generate(
        Lease {
            replica: REPLICA,
            generation: 1,
        },
        request_cap("ab", 32)
    ))
    .expect_err("an unloaded engine refuses the request instead of hanging");
    match &err {
        EngineError::Died { note } => assert_eq!(
            note, NOT_SENT,
            "the `Exited` state answers the backend's NOT_SENT (session_task.rs 88)"
        ),
        other @ (EngineError::Start(_)
        | EngineError::Stuck { .. }
        | EngineError::WakeBlocked { .. }
        | EngineError::Unsupported(_)
        | EngineError::Busy
        | EngineError::Asleep
        | EngineError::TimedOut { .. }
        | EngineError::ContextOverflow { .. }
        | EngineError::Failed { .. }) => panic!("a dead engine refuses with Died, got {other:?}"),
    }
}

/// Brief test 4: with the sleep stub and a fake driver (`basalt_la4_wake.rs`'s `Engine::start`):
/// `sleep`, `wake_from_sleep`, then a generate is answered - the same session task serves it
/// (`ServedBasalt` attaches one session on start; the sleep family only gates the request path):
/// `attached_sessions` stays 1 across the sleep and the wake (review finding 2).
#[tokio::test]
async fn sleep_then_wake_keeps_the_session() {
    let footprint: Vec<(u32, u64)> = vec![(0, 900)];
    let fake = FakeDriver::new();
    let engine = Served::wrap("sleep-wake", stub_path("sleep_engine.sh"), |backend| {
        backend
            .with_bounds(bounds())
            .with_driver(Arc::new(fake.clone()))
            .with_parked_reader(Arc::new(move |_| footprint.clone()))
    });
    let (_ready, _guard) = engine.start(1).await;
    let started = engine.backend.attached_sessions();
    assert_eq!(started, 1, "the start attached one session task");
    assert!(
        matches!(bounded!(engine.backend.sleep(park_yes())), Ok(ParkOutcome::Slept)),
        "the stub answers SLEEP with its VRAM line: the sleep is taken"
    );
    wait_log(&engine.log, "SLEEP").await;
    bounded!(engine.backend.wake_from_sleep()).expect("the stub answers WAKE with its VRAM line");
    wait_log(&engine.log, "WAKE").await;
    let mut stream = engine.generate("ab", 5, 1).await;
    let (text, deltas, finish, _) = collect(&mut stream).await;
    let woken = engine.backend.attached_sessions();
    assert_eq!(woken, 1, "the sleep and the wake attached no second session");
    assert_eq!(text, "ABCDE", "five stub tokens, ids 65 + n (sleep_engine.sh's stream)");
    assert_eq!(deltas, 5, "one Delta per T line");
    assert_eq!(
        finish,
        FinishReason::Stop,
        "the woken engine answered the request whole"
    );
    engine.unload().await;
}

/// Brief test 5: kill the gen-1 process (`kill -9` on the pid `on_spawn` reported, as the
/// `KillGuard` of the LA4 life tests does), await `exited()`, start generation 2 on the SAME
/// `ServedBasalt`: its generate (a generation-2 lease) is answered - the second start attached a
/// new session task, not only the first start ever.
#[tokio::test]
async fn a_restart_after_a_crash_attaches_a_new_session() {
    let engine = Served::fake("restart");
    let (_ready, guard) = engine.start(1).await;
    let pid = guard.pid;
    Command::new("kill")
        .args(["-9", &pid.to_string()])
        .status()
        .expect("kill -9 reaches the engine");
    let exit = bounded!(engine.backend.exited());
    assert_eq!(exit.generation, Generation(1), "the crashed process was generation 1");
    let (_ready2, _guard2) = engine.start(2).await;
    let mut stream = engine.generate("ab", 32, 2).await;
    let (text, _, finish, _) = collect(&mut stream).await;
    assert_eq!(
        text, "ok, done.",
        "the restarted engine answers over its NEW session task"
    );
    assert_eq!(finish, FinishReason::Stop);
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
