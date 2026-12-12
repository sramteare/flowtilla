//! LA4 run R3b concern 2, batched side: cancel and drop on a request that runs in a batch
//! slot.
//!
//! * cancel mid-`BT`-stream (conformance fake, `--max-running 2 --continuous`): the
//!   `Input::Cancel` reaches the `BatchCore`'s slot stream, which sends its one `BSTOP`
//!   (P1764-1766), stops yielding every later window's tokens (P1784-1788) and ends on the
//!   `BDONE ... cancel` the fake answers the `BSTOP` with (`fake_batch.py:146-151, 120-131`);
//! * drop mid-stream (`tests/basalt_la4/stub_engine.sh --slots 2`): `Input::ConsumerLeft`
//!   hands the slot to `_release_slot_when_done` (P1849-1862), whose `BSTOP` (P1200-1203)
//!   the stub logs, and the slot comes free for the next request (P1250).
//!
//! The fake's slot stream: the admission's run answers one `T`, one `DONE 1 ... length` and
//! `BADM <slot> 1`, then `BT <slot> ...` windows of `MULTI = 3` tokens per 20 ms
//! (`fake_batch.py:101-133, 231-261`). The stub streams one `BT` token per window and
//! answers its `BSTOP` with `BDONE <slot> <produced> cancel 1.0`.
//!
//! As in `tests/basalt_la4_gen.rs`, every await sits under [`bounded`] and every started
//! child carries a [`KillGuard`].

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
use flowtilla_engine::generate::{FinishReason, GenEvent, GenRequest, GenStream, Lease, Prompt};
use flowtilla_engine::process::tree;

/// The bound of every await: the slowest case is the stub's 200-token stream at 20 ms per
/// token plus the queue hand-offs.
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
        .join("../../logs/tmp/basalt_la4_cancel")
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

/// One tokens-prompt request with a named token cap.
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

/// One running TWO-SLOT engine with its session task.
struct Engine {
    backend: BasaltBackend,
    dir: PathBuf,
    log: PathBuf,
    _guard: KillGuard,
}

impl Engine {
    /// Start the child (`words` reach it after `--serve`), hand its [`Lines`] to a session
    /// task and attach that task. Both engines of this file open two slots.
    async fn start(name: &str, bin: &str, words: &[&str]) -> Self {
        let dir = scratch(name);
        let log = dir.join("stdin.log");
        let mut all: Vec<String> = words.iter().map(|word| (*word).to_string()).collect();
        all.extend(["--log".to_string(), log.display().to_string()]);
        let (backend, inbox) = BasaltBackend::new(bin.to_string(), dir.clone(), "engine", None, options(&dir));
        let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
        let report: SpawnReport = Box::new(move |spawned| {
            let _ = tx.send(spawned);
        });
        let ready = bounded!(backend.start(&spec(&all), Generation(1), report)).expect("the engine reaches READY");
        let spawned = seen.try_recv().expect("on_spawn ran before start returned");
        let guard = KillGuard::new(spawned.pids[0]);
        assert_eq!(ready.slots, 2, "both engines of this file open two slots");
        let lines: Lines = inbox.try_recv().expect("the Lines were handed out");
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

    /// The conformance fake: `--max-running 2 --continuous` (the batched slot stream,
    /// `fake_batch.py:74`).
    async fn fake(name: &str) -> Self {
        Self::start(name, &stub_path("engine.sh"), &["--max-running", "2", "--continuous"]).await
    }

    /// The stub engine as a two-slot batched engine.
    async fn stub(name: &str, words: &[&str]) -> Self {
        let mut all: Vec<&str> = vec!["--slots", "2"];
        all.extend(words);
        Self::start(name, &stub_path("stub_engine.sh"), &all).await
    }

    /// What the engine read on stdin: the stub logs every line it read
    /// (`tests/basalt_la4/stub_engine.sh`).
    fn stdin_log(&self) -> String {
        std::fs::read_to_string(&self.log).unwrap_or_default()
    }

    /// Poll the stdin log until some line starts with `prefix`, under [`WAIT`].
    async fn wait_log_prefix(&self, prefix: &str) -> String {
        let started = std::time::Instant::now();
        loop {
            let log = self.stdin_log();
            if log.lines().any(|line| line.starts_with(prefix)) {
                return log;
            }
            assert!(started.elapsed() < WAIT, "{prefix:?} never reached the engine: {log}");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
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

    async fn generate(&self, prompt: &str, max_new: u32) -> GenStream {
        bounded!(self.backend.generate(
            Lease {
                replica: REPLICA,
                generation: 1,
            },
            request(prompt, max_new)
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

/// Read one stream to its end, keeping the deltas' text and their count.
async fn collect(stream: &mut GenStream) -> (String, usize, FinishReason) {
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
            Some(GenEvent::Done { finish_reason, .. }) => return (text, deltas, finish_reason),
            Some(GenEvent::Error(error)) => panic!("the request failed: {error:?}"),
            Some(GenEvent::Counted { .. }) => {}
            None => panic!("the stream ended without the engine's end"),
        }
    }
}

/// A cancel in a batch slot's `BT`-stream: the slot stream sends its one `BSTOP` (P1765) and
/// swallows every later window (P1784-1788), and the `BDONE ... cancel` the fake answers the
/// `BSTOP` with (`fake_batch.py:146-151, 120-131`) ends the stream `Cancel`. At most the one
/// window already read before the cancel reached the core may still deliver Deltas; the
/// stream then ends and says nothing more.
#[tokio::test]
async fn a_cancel_in_a_slot_stream_ends_on_its_bstops_bdone() {
    let engine = Engine::fake("cancel").await;
    let mut first = engine.generate("ab", 32).await;
    let mut other = engine.generate("Xok, do", 32).await;
    let mut text = String::new();
    for _ in 0..3 {
        match next_event(&mut first).await {
            Some(GenEvent::Delta(delta)) => text.push_str(&delta.content),
            event => panic!("expected one of the first three deltas, got {event:?}"),
        }
    }
    first.cancel();
    let mut extra = 0;
    let reason = loop {
        match next_event(&mut first).await {
            Some(GenEvent::Delta(_)) => extra += 1,
            Some(GenEvent::Done { finish_reason, .. }) => break finish_reason,
            Some(GenEvent::Error(error)) => panic!("the request failed: {error:?}"),
            Some(GenEvent::Counted { .. }) => {}
            None => panic!("the stream ended without the engine's end"),
        }
    };
    assert_eq!(reason, FinishReason::Cancel, "BDONE ... cancel (fake_batch.py:121)");
    assert!(
        text.starts_with("ok,") && text.len() <= 4,
        "the Deltas are the admission's T and the one BT window in flight: {text:?}"
    );
    assert!(extra <= 1, "no window after the BSTOP is yielded (P1784-1788): {extra}");
    let (other_text, _, other_finish) = collect(&mut other).await;
    assert_eq!(
        other_text, "ne.",
        "the slot beside the cancelled request finished its own reply"
    );
    assert_eq!(other_finish, FinishReason::Stop);
    engine.unload().await;
}

/// A drop mid-`BT`-stream: `Input::ConsumerLeft` at once hands the slot to the release
/// (`batch_slot`'s arm, P1826-1838 -> P1849-1862), whose `BSTOP <slot>` (P1200-1203) the stub
/// logs; the slot's `BDONE` frees the slot (P1250) and the next request runs on it.
#[tokio::test]
async fn a_drop_in_a_slot_stream_sends_bstop_and_frees_the_slot() {
    let engine = Engine::stub("drop", &[]).await;
    let mut first = engine.generate("ab", 100).await;
    let mut other = engine.generate("Xok, do", 200).await;
    let state = first.state().clone();
    // The untouched slot's request is read the whole time: an unread stream would fill its
    // bounded token channel, and a full channel is a cancel (generate.rs:710-720) - not the
    // leaving this test is about.
    let other_task = tokio::spawn(async move { collect(&mut other).await });
    for _ in 0..2 {
        assert!(
            matches!(next_event(&mut first).await, Some(GenEvent::Delta(_))),
            "the stub streams one BT token per window"
        );
    }
    drop(first);
    engine.wait_log("BSTOP 0").await;
    assert!(
        bounded!(state.wait_ended(Duration::from_secs(5))),
        "the slot's BDONE releases the request (GenState::ended, P1854-P1861)"
    );
    // The slot came free: a following request runs on it - slot 0, because the other request
    // (cap 200 at 20 ms per token) holds slot 1 for seconds.
    let mut next = engine.generate("cd", 20).await;
    let (text, deltas, finish) = collect(&mut next).await;
    assert_eq!(deltas, 20, "the new request got the freed slot at once");
    assert_eq!(finish, FinishReason::Stop, "its own run ended on the cap");
    assert_eq!(text.chars().count(), 20);
    engine.wait_log_prefix("BGEN 0 20").await;
    let (other_text, _, other_finish) = bounded!(other_task).expect("the reader task ran");
    assert_eq!(other_finish, FinishReason::Stop, "the untouched slot finished its run");
    assert_eq!(other_text.chars().count(), 200);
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
