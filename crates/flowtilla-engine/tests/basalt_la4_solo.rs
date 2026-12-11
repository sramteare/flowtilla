//! LA4 run R3b concern 1: the SOLO engine (an `INFO` without `batch_slots`).
//!
//! `fake_batch.py` with no `--max-running` opens no slots: `slots` is 0
//! (`fake_batch.py:13`) and the `INFO` line carries neither `text_prompt` nor
//! `batch_slots` (both gated on `fit >= 2`, `fake_batch.py:74`). Python then
//! takes the inline solo path of `ProcessEngine.generate` (P2017-2033 selects
//! it, P2034-2163 runs it): one request at a time reading the control lines.
//! The session task mirrors that with a `SoloCore` per request, the next one
//! waiting on the queue while one lives.
//!
//! The numbers are the fake's own: `GEN 32 97,98` (the ids of `ab`, one per
//! byte, `fake_batch.py:36-47`) is answered by ten `T` lines - `reply()` says
//! `b"ok, done."` plus the end id 257 (`fake_batch.py:82`) - then one
//! `DONE {out} {len(ids)} {pm} {out*20.0} stop 0 0 0` with `pm = 5.0`
//! (`fake_batch.py:244-247`): usage 2 prompt / 10 generated, 5.0 `prompt_ms`,
//! 200.0 `decode_ms`. The stdin log (`fake_batch.py:189-190`) writes one
//! `GEN None <ids> <active>` line per solo run - no `PROMPT` hold, no `BGEN`.
//!
//! As in `tests/basalt_la4_gen.rs`, every await sits under [`bounded`] and
//! every started child carries a [`KillGuard`].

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
use flowtilla_engine::generate::{FinishReason, GenEvent, GenRequest, GenStream, Lease, Prompt, Usage};
use flowtilla_engine::process::tree;

/// The bound of every await: the fake decodes one token per 20 ms
/// (`fake_batch.py:20, 240`), so ten tokens plus the queue hand-offs end well inside it.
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
        .join("../../logs/tmp/basalt_la4_solo")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// The conformance fake, wrapped so the words after `--serve` reach it.
fn engine_bin() -> String {
    stub_path("engine.sh")
}

/// The R3b stub engine: logs every stdin line and does what its words ask
/// (`tests/basalt_la4/stub_engine.sh`).
fn stub_bin() -> String {
    stub_path("stub_engine.sh")
}

fn stub_path(which: &str) -> String {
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

/// The test sink: one sink per request, the ids below 256 read as bytes of text.
fn sinks() -> SinkMaker {
    Arc::new(|_, _| Box::new(ByteSink::new()))
}

/// One tokens-prompt request: the prompt as the fake tokenizes it (one id per byte,
/// `fake_batch.py:36-47`), with the token cap named - the fake answers its own ten tokens
/// however high the cap, the stub streams `max_new` of them
/// (`tests/basalt_la4/stub_engine.sh`).
fn request_cap(prompt: &str, max_new: u32) -> GenRequest {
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

/// One running SOLO engine with its session task.
struct SoloEngine {
    backend: BasaltBackend,
    dir: PathBuf,
    log: PathBuf,
    _guard: KillGuard,
}

impl SoloEngine {
    /// Start the fake with no `--max-running` (the solo `INFO`, `fake_batch.py:74`).
    async fn fake(name: &str) -> Self {
        Self::start(name, engine_bin(), &[]).await
    }

    /// Start the stub engine as a solo engine (its `--slots 0` `INFO`).
    async fn stub(name: &str, words: &[&str]) -> Self {
        Self::start(name, stub_bin(), words).await
    }

    /// Start a solo engine, hand its [`Lines`] to a session task and attach that task.
    async fn start(name: &str, bin: String, words: &[&str]) -> Self {
        let dir = scratch(name);
        let log = dir.join("stdin.log");
        let mut all: Vec<String> = words.iter().map(|word| (*word).to_string()).collect();
        all.extend(["--log".to_string(), log.display().to_string()]);
        let (backend, inbox) = BasaltBackend::new(bin, dir.clone(), "engine", None, options(&dir));
        let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
        let report: SpawnReport = Box::new(move |spawned| {
            let _ = tx.send(spawned);
        });
        let ready = bounded!(backend.start(&spec(&all), Generation(1), report)).expect("the fake reaches READY");
        let spawned = seen.try_recv().expect("on_spawn ran before start returned");
        let guard = KillGuard::new(spawned.pids[0]);
        assert_eq!(
            ready.slots, 0,
            "an INFO without batch_slots opens no slot (fake_batch.py:74)"
        );
        let lines: Lines = inbox.try_recv().expect("the Lines were handed out");
        assert!(lines.slots.is_empty(), "no slot queue for a solo engine");
        let handle = backend
            .spawn_session(lines, &ready, REPLICA, sinks())
            .expect("the task attaches to the running process");
        assert_eq!(handle.generation(), 1, "the task owns generation 1");
        Self {
            backend,
            dir,
            log,
            _guard: guard,
        }
    }

    /// What the engine was asked to run, one `<CMD> <slot> <ids> <active>` line per run
    /// (`fake_batch.py:189-190`).
    fn stdin_log(&self) -> String {
        std::fs::read_to_string(&self.log).unwrap_or_default()
    }

    /// Hand a request to the engine and take its stream.
    async fn generate(&self, prompt: &str) -> GenStream {
        self.generate_cap(prompt, 32).await
    }

    /// The same with the token cap named.
    async fn generate_cap(&self, prompt: &str, max_new: u32) -> GenStream {
        bounded!(self.backend.generate(
            Lease {
                replica: REPLICA,
                generation: 1,
            },
            request_cap(prompt, max_new)
        ))
        .expect("a lease of the running generation is taken")
    }

    /// Poll the engine's stdin log until `wanted` is one of its lines (the stub logs every
    /// line it reads), under [`WAIT`].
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

    async fn unload(self) {
        assert!(
            bounded!(self.backend.unload()).is_ok(),
            "QUIT ends the fake (the scratch dir {} keeps its log)",
            self.dir.display()
        );
    }
}

/// Read one stream to its end, keeping the deltas' text and their count.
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
            Some(GenEvent::Error(error)) => panic!("the request failed: {error:?}"),
            Some(GenEvent::Counted { .. }) => {}
            None => panic!("the stream ended without the engine's end"),
        }
    }
}

/// One request on the solo engine: `SoloCore::start` sends the `GEN` head on the control
/// channel (P2034-2047 - the fake's log line reads `GEN None 2 0`, its solo run,
/// `fake_batch.py:162-190`), the deltas spell the fake's reply and the end is the
/// `DONE 10 2 5.0 200.0 stop 0 0 0` of `fake_batch.py:247`.
#[tokio::test]
async fn one_request_on_a_solo_engine_answers_over_the_control_lines() {
    let engine = SoloEngine::fake("one").await;
    let mut stream = engine.generate("ab").await;
    let (text, deltas, finish, usage) = collect(&mut stream).await;
    assert_eq!(
        text, "ok, done.",
        "the fake's solo reply to a prompt that ends with nothing of it"
    );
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
    let log = engine.stdin_log();
    assert!(
        log.contains("GEN None 2 "),
        "the solo head went as GEN over the control lines: {log}"
    );
    assert!(!log.contains("BGEN"), "a solo engine takes no batch slot: {log}");
    engine.unload().await;
}

/// Two requests on the solo engine run one after the other (P2017-2033's inline path reads
/// the single control queue, so the second - submitted while the first still streams - starts
/// only after the first's `finally` saw its `DONE`): both get their own reply and the engine
/// saw exactly two `GEN` runs and no `BGEN`.
#[tokio::test]
async fn a_second_solo_request_waits_for_the_control_lines() {
    let engine = SoloEngine::fake("two").await;
    let mut first = engine.generate("ab").await;
    let mut second = engine.generate("cd").await;
    let (one, two) = tokio::join!(collect(&mut first), collect(&mut second));
    assert_eq!(one.0, "ok, done.", "the first request ran alone");
    assert_eq!(two.0, "ok, done.", "the second ran after the first ended");
    assert_eq!(one.2, FinishReason::Stop);
    assert_eq!(two.2, FinishReason::Stop);
    let log = engine.stdin_log();
    assert_eq!(
        log.lines().filter(|line| line.starts_with("GEN ")).count(),
        2,
        "both requests went over the control lines, one at a time: {log}"
    );
    assert!(!log.contains("BGEN"), "the solo engine never batches: {log}");
    engine.unload().await;
}

/// A solo cancel after the third delta (`la4-r3b` concern 2): the `Input::Cancel` reaches the
/// running `SoloCore`, whose `finally` STOP-and-drain runs at once (the cancel is polled between
/// tokens, P2073; the STOP is written in the `finally`, P2133-2139). The fake sees the STOP, breaks
/// its token loop and ends `DONE <out> 2 5.0 <out*20.0> cancel ...` (`fake_batch.py:234-247`), and
/// `cancel_seen` swallows every later `T` - no `Delta` (P2081-2082). `<out>` is not a fixed token:
/// it is at least the three deltas the client read (>= 3) and fewer than the whole ten-token reply
/// (`ok, done.` + end id, `fake_batch.py:82`), which only a never-STOPped run ends `DONE 10 ... stop`.
#[tokio::test]
async fn a_cancelled_solo_request_ends_on_the_stops_done() {
    let engine = SoloEngine::fake("cancel").await;
    let mut stream = engine.generate("ab").await;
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
    let (reason, usage) = loop {
        match next_event(&mut stream).await {
            Some(GenEvent::Delta(_)) => deltas_after += 1,
            Some(GenEvent::Done {
                finish_reason, usage, ..
            }) => break (finish_reason, usage),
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
    assert!(
        (3u32..10).contains(&usage.completion_tokens),
        "the STOP ends the fake between the deltas the client read and its whole reply: at least the \
         three read (>= 3), fewer than the ten-token reply `ok, done.` + end id (`fake_batch.py:82`), \
         which only a never-STOPped run ends `DONE 10 ... stop`; no fixed token (cancel polled between tokens P2073, STOP in finally P2133-2139)"
    );
    assert_eq!(deltas_after, 0, "no Delta after the cancel (P2081-2082)");
    engine.unload().await;
}

/// Dropping a solo stream delivers `Input::ConsumerLeft` at once - Python's `close()` raising
/// at the current yield (`serve/handler.py` L1108), which the LA3 solo core answers with the
/// `finally` STOP and drain (P2133): the stub logs the `STOP` line directly, its `DONE`
/// releases the request, and the next solo request runs (the inline path is one at a time,
/// P2034-2163).
#[tokio::test]
async fn a_dropped_solo_request_stops_the_engine_and_frees_it() {
    let engine = SoloEngine::stub("drop", &[]).await;
    let mut stream = engine.generate_cap("ab", 100).await;
    let state = stream.state().clone();
    for _ in 0..2 {
        assert!(
            matches!(next_event(&mut stream).await, Some(GenEvent::Delta(_))),
            "the stub streams T lines one per token"
        );
    }
    drop(stream);
    engine.wait_log("STOP").await;
    assert!(
        bounded!(state.wait_ended(Duration::from_secs(5))),
        "the drained DONE releases the request (GenState::ended)"
    );
    let mut second = engine.generate_cap("cd", 5).await;
    let (text, deltas, finish, _) = collect(&mut second).await;
    assert_eq!(text, "ABCDE", "five stub tokens, ids 65 + n (stub_engine.sh)");
    assert_eq!(deltas, 5, "one Delta per T line");
    assert_eq!(
        finish,
        FinishReason::Stop,
        "the free engine answered the next request whole"
    );
    // The wire of the inline path (P2034-2047): the head is a `GEN` carrying the ids, not
    // the batched conversation - a solo engine has no prompt cache to hold and no PMATCH.
    let log = engine.stdin_log();
    assert!(
        log.lines().any(|line| line == "GEN 100 97,98"),
        "the solo head is the inline GEN with the ids: {log}"
    );
    assert!(!log.contains("PROMPTI"), "no held-prompt hold on a solo engine: {log}");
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
