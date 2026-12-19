//! LE1 run r1: the sink hooks - the maker gets [`SinkFacts`], a sink can ask to stop the engine
//! through the client-cancel path, and the sink's `finish` decides the finish the request reports.
//!
//! Every test goes through `ServedBasalt` and the conformance fake (`tests/basalt_la4/engine.sh`),
//! the helpers copied from `tests/basalt_le2_served.rs`. Every await sits under [`bounded`] and
//! every started child carries a [`KillGuard`].

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::session_task::{ByteSink, SinkEnd, SinkFacts, SinkMaker, TokenSink};
use flowtilla_engine::basalt::served::ServedBasalt;
use flowtilla_engine::generate::{Delta, FinishReason, GenEvent, GenRequest, GenStream, Lease, Prompt, Usage};
use flowtilla_engine::process::tree;

/// The bound of every await: the fake decodes one token per 20 ms (`fake_batch.py:20, 240`).
const WAIT: Duration = Duration::from_secs(30);

/// The replica every lease of this file names.
const REPLICA: u64 = 7;

/// The fake's READY context: `ready = 4096` unless `--ready` says otherwise (`fake_batch.py:16`).
const FAKE_READY: u32 = 4096;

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
        .join("../../logs/tmp/basalt_le1_hooks")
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

/// One `ServedBasalt` over the conformance fake, built with the caller's sink maker.
struct Served {
    backend: ServedBasalt,
}

impl Served {
    fn fake(name: &str, sinks: SinkMaker) -> Self {
        let dir = scratch(name);
        let (backend, inbox) = BasaltBackend::new(engine_bin(), dir.clone(), "engine", None, options(&dir));
        Self {
            backend: ServedBasalt::new(backend, inbox, REPLICA, sinks),
        }
    }

    /// Start one generation through the `Backend` method, its `on_spawn` pid under a [`KillGuard`].
    async fn start(&self, generation: u64) -> KillGuard {
        let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
        let report: SpawnReport = Box::new(move |spawned| {
            let _ = tx.send(spawned);
        });
        bounded!(self.backend.start(&spec(&[]), Generation(generation), report))
            .unwrap_or_else(|err| panic!("generation {generation} never answered `ServedBasalt` with READY: {err:?}"));
        let spawned = seen.try_recv().expect("on_spawn ran before start returned");
        KillGuard::new(spawned.pids[0])
    }

    /// Hand a tokens-prompt request to the engine and take its stream.
    async fn generate(&self, ids: Vec<u32>, max_new: u32, generation: u64) -> GenStream {
        bounded!(self.backend.generate(
            Lease {
                replica: REPLICA,
                generation
            },
            GenRequest {
                input: Prompt::Tokens(ids),
                ..GenRequest::text(String::new(), max_new)
            }
        ))
        .unwrap_or_else(|err| panic!("a lease of the running generation is taken, the answer was: {err}"))
    }

    /// The engine was asked to end, and did.
    async fn unload(self) {
        assert!(bounded!(self.backend.unload()).is_ok(), "QUIT ends the stub");
    }
}

/// Read one stream to its end, counting EVERY `Delta` event it carries; an `Error` event or a
/// stream that ends without the engine's end fails the test.
async fn collect_all(stream: &mut GenStream) -> (usize, FinishReason, Usage) {
    let mut deltas = 0;
    loop {
        match next_event(stream).await {
            Some(GenEvent::Delta(_)) => deltas += 1,
            Some(GenEvent::Done {
                finish_reason, usage, ..
            }) => return (deltas, finish_reason, usage),
            Some(GenEvent::Error(error)) => panic!("the request failed: {error:?}"),
            Some(GenEvent::Counted { .. }) => {}
            None => panic!("the stream ended without the engine's end"),
        }
    }
}

/// The sink of test 2: empty deltas, `wants_stop` from its 3rd push on, and `finish` reports what
/// the engine said into a channel and answers `Stop` itself.
struct StopAfter3 {
    pushed: u32,
    engine_tx: Option<tokio::sync::mpsc::UnboundedSender<FinishReason>>,
}

impl TokenSink for StopAfter3 {
    fn push(&mut self, _id: u32, _logprobs: Option<flowtilla_engine::basalt::wire::Logprobs>) -> Delta {
        self.pushed += 1;
        Delta::default()
    }

    fn wants_stop(&self) -> bool {
        self.pushed >= 3
    }

    fn finish(&mut self, engine: FinishReason) -> SinkEnd {
        if let Some(tx) = self.engine_tx.take() {
            let _ = tx.send(engine);
        }
        SinkEnd {
            delta: Delta::default(),
            finish: FinishReason::Stop,
            reasoning_tokens: 0,
            stop_sequence: None,
            completion_tokens: None,
        }
    }
}

/// The sink of test 3: plain pushes, and `finish` answers `ToolCalls` whatever the engine said.
struct ToolCallsFinish;

impl TokenSink for ToolCallsFinish {
    fn push(&mut self, _id: u32, _logprobs: Option<flowtilla_engine::basalt::wire::Logprobs>) -> Delta {
        Delta::default()
    }

    fn finish(&mut self, _engine: FinishReason) -> SinkEnd {
        SinkEnd {
            delta: Delta::default(),
            finish: FinishReason::ToolCalls,
            reasoning_tokens: 0,
            stop_sequence: None,
            completion_tokens: None,
        }
    }
}

/// Brief test 1: the maker gets the engine's READY context and the prompt's token count.
#[tokio::test]
async fn the_maker_gets_the_engines_context_and_the_prompt_length() {
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<SinkFacts>();
    let maker: SinkMaker = Arc::new(move |_request: &GenRequest, facts: &SinkFacts| {
        let _ = tx.clone().send(facts.clone());
        Box::new(ByteSink::new())
    });
    let engine = Served::fake("maker-facts", maker);
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(vec![b'a'.into(), b'b'.into()], 32, 1).await;
    let facts = bounded!(rx.recv()).expect("the maker recorded its facts");
    assert_eq!(
        facts.max_context, FAKE_READY,
        "the maker gets the fake's READY context (fake_batch.py:16)"
    );
    assert_eq!(facts.prompt_len, 2, "a 2-id tokens prompt is 2 tokens long");
    let (deltas, finish, usage) = collect_all(&mut stream).await;
    assert_eq!(finish, FinishReason::Stop, "the reply runs whole");
    assert_eq!(
        deltas, 11,
        "ten T lines (the end id's Delta is the empty one, `fake_batch.py:238`) plus the sink's empty tail"
    );
    assert_eq!(
        usage,
        Usage {
            prompt_tokens: 2,
            completion_tokens: 10,
            cached_tokens: 0,
            ..Usage::default()
        },
        "the fake's DONE counts (DONE 10 2 ...)"
    );
    engine.unload().await;
}

/// Brief test 2: a sink that wants stop after its 3rd push ends the engine early: the stream ends
/// with `Done{Stop}` after fewer deltas than the fake's full 10-token reply, and `finish` was
/// called with the engine's own `Cancel`.
#[tokio::test]
async fn a_sink_that_wants_stop_ends_the_engine_early() {
    let (engine_tx, mut engine_rx) = tokio::sync::mpsc::unbounded_channel::<FinishReason>();
    let maker: SinkMaker = Arc::new(move |_request: &GenRequest, _facts: &SinkFacts| {
        Box::new(StopAfter3 {
            pushed: 0,
            engine_tx: Some(engine_tx.clone()),
        })
    });
    let engine = Served::fake("sink-wants-stop", maker);
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(vec![b'a'.into(), b'b'.into()], 32, 1).await;
    let (deltas, finish, _) = collect_all(&mut stream).await;
    assert!(
        (3..10).contains(&deltas),
        "the stop asks after the 3rd push and ends the run early, got {deltas} deltas"
    );
    assert_eq!(finish, FinishReason::Stop, "the sink's own finish answers Stop");
    let engine_finish = bounded!(engine_rx.recv()).expect("the sink's finish ran");
    assert_eq!(
        engine_finish,
        FinishReason::Cancel,
        "the stop reaches the engine through the client-cancel path (fake DONE says cancel)"
    );
    engine.unload().await;
}

/// The sink of the IR-1/IR-2 hook test: its `SinkEnd` names a reasoning count and a stop string.
struct EndReport;

impl TokenSink for EndReport {
    fn push(&mut self, _id: u32, _logprobs: Option<flowtilla_engine::basalt::wire::Logprobs>) -> Delta {
        Delta::default()
    }

    fn finish(&mut self, engine: FinishReason) -> SinkEnd {
        SinkEnd {
            delta: Delta::default(),
            finish: engine,
            reasoning_tokens: 7,
            stop_sequence: Some("X".to_string()),
            completion_tokens: None,
        }
    }
}

/// IR-1 / IR-2 r1: what the sink's `finish` puts in its `SinkEnd` reaches the request's `Done`
/// event: `usage.reasoning_tokens` carries the sink's count and `stop_sequence` the sink's string.
#[tokio::test]
async fn the_sinks_end_reaches_the_done_event() {
    let maker: SinkMaker = Arc::new(|_request: &GenRequest, _facts: &SinkFacts| Box::new(EndReport));
    let engine = Served::fake("sink-end-done", maker);
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(vec![b'a'.into(), b'b'.into()], 32, 1).await;
    let (reasoning, stop) = loop {
        match next_event(&mut stream).await {
            Some(GenEvent::Delta(_) | GenEvent::Counted { .. }) => {}
            Some(GenEvent::Done {
                usage, stop_sequence, ..
            }) => break (usage.reasoning_tokens, stop_sequence),
            Some(GenEvent::Error(error)) => panic!("the request failed: {error:?}"),
            None => panic!("the stream ended without the engine's end"),
        }
    };
    assert_eq!(
        reasoning, 7,
        "the sink's SinkEnd.reasoning_tokens rides on the Done's usage"
    );
    assert_eq!(stop.as_deref(), Some("X"), "the sink's stop_sequence rides on the Done");
    engine.unload().await;
}

/// The sink of r5 test 1: `wants_stop` from its 2nd push on, and `finish` releases a tail with
/// the content "TAIL".
struct StopAfter2Tail {
    pushed: u32,
}

impl TokenSink for StopAfter2Tail {
    fn push(&mut self, _id: u32, _logprobs: Option<flowtilla_engine::basalt::wire::Logprobs>) -> Delta {
        self.pushed += 1;
        Delta::default()
    }

    fn wants_stop(&self) -> bool {
        self.pushed >= 2
    }

    fn finish(&mut self, _engine: FinishReason) -> SinkEnd {
        SinkEnd {
            delta: Delta {
                content: "TAIL".to_string(),
                ..Delta::default()
            },
            finish: FinishReason::Stop,
            reasoning_tokens: 0,
            stop_sequence: None,
            completion_tokens: None,
        }
    }
}

/// r5 brief test 1: a sink stop keeps the sink's final text - the consumer's stream receives a
/// Delta containing "TAIL" before `Done`, and the engine was stopped early (fewer deltas than the
/// fake's full 10-token reply).
#[tokio::test]
async fn a_sink_stop_keeps_the_sinks_final_text() {
    let maker: SinkMaker = Arc::new(|_request: &GenRequest, _facts: &SinkFacts| Box::new(StopAfter2Tail { pushed: 0 }));
    let engine = Served::fake("sink-stop-final-text", maker);
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(vec![b'a'.into(), b'b'.into()], 32, 1).await;
    let mut got_tail = false;
    let mut deltas = 0;
    loop {
        match next_event(&mut stream).await {
            Some(GenEvent::Delta(delta)) => {
                deltas += 1;
                if delta.content.contains("TAIL") {
                    got_tail = true;
                }
            }
            Some(GenEvent::Done { .. }) => break,
            Some(GenEvent::Error(error)) => panic!("the request failed: {error:?}"),
            Some(GenEvent::Counted { .. }) => {}
            None => panic!("the stream ended without the engine's end"),
        }
    }
    assert!(
        got_tail,
        "a sink stop is not a client cancel: the sink's `finish` text reaches the consumer"
    );
    assert!(
        deltas < 10,
        "the stop ended the run before the fake's full 10-token reply, got {deltas} deltas"
    );
    engine.unload().await;
}

/// r5 brief test 2: a client cancel is unaffected - no `Delta` after the cancel is observed and
/// `Done` arrives.
#[tokio::test]
async fn a_client_cancel_still_drops_later_deltas() {
    let maker: SinkMaker = Arc::new(|_request: &GenRequest, _facts: &SinkFacts| Box::new(ByteSink::new()));
    let engine = Served::fake("client-cancel-drops", maker);
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(vec![b'a'.into(), b'b'.into()], 32, 1).await;
    for _ in 0..3 {
        match next_event(&mut stream).await {
            Some(GenEvent::Delta(_)) => {}
            other => panic!("expected one of the first three deltas, got {other:?}"),
        }
    }
    stream.cancel();
    let mut deltas_after = 0;
    loop {
        match next_event(&mut stream).await {
            Some(GenEvent::Delta(_)) => deltas_after += 1,
            Some(GenEvent::Done { .. }) => break,
            Some(GenEvent::Error(error)) => panic!("the request failed: {error:?}"),
            Some(GenEvent::Counted { .. }) => {}
            None => panic!("the stream ended without the engine's end"),
        }
    }
    assert_eq!(
        deltas_after, 0,
        "a client cancel still drops every later Delta (P2081-2082)"
    );
    engine.unload().await;
}

/// Brief test 3: the sink's `finish` decides the finish the request reports - `ToolCalls` even
/// though the engine's DONE said stop.
#[tokio::test]
async fn the_sinks_finish_reason_is_the_requests() {
    let maker: SinkMaker = Arc::new(|_request: &GenRequest, _facts: &SinkFacts| Box::new(ToolCallsFinish));
    let engine = Served::fake("sink-finish-reason", maker);
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(vec![b'a'.into(), b'b'.into()], 32, 1).await;
    let (_, finish, usage) = collect_all(&mut stream).await;
    assert_eq!(
        finish,
        FinishReason::ToolCalls,
        "the sink's finish is what the request reports, not the engine's stop"
    );
    assert_eq!(
        usage.completion_tokens, 10,
        "the engine ran the whole reply: it said stop (DONE 10 ... stop)"
    );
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
