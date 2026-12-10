//! IR-12: the Basalt session reads the sink's own n - `SinkEnd.completion_tokens`
//! overwrites the engine `DONE`'s `generated` on the request's `Done` usage, and
//! `None` keeps it. Driven through `ServedBasalt` and the conformance fake
//! (`tests/basalt_la4/engine.sh`), the helpers copied from
//! `tests/basalt_le1_hooks.rs`. Every await sits under [`bounded`] and every
//! started child carries a [`KillGuard`].
//!
//! The fake's reply to the prompt `"ok, don"` is `"e."` + id 257 (`reply()` at
//! `conformance/fake-engine/fake_batch.py` 79-85: `R = list(b"ok, done.") +
//! [257]`, the reply is `R[k:]` behind the prompt's overlap), 3 T lines whose
//! last is the end id - the `DONE` says `generated` 3 (`fake_batch.py` 240-246),
//! while Python's raw loop never counts that end token (S2494-2497).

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
use flowtilla_engine::basalt::wire::Logprobs;
use flowtilla_engine::generate::{Delta, FinishReason, GenEvent, GenRequest, GenStream, Lease, Prompt};
use flowtilla_engine::process::tree;

/// The fake's end id: `SPECIALS[1]` = `<|im_end|>` as `256 + 1` (the fake's
/// `tok()`, the same table as `flowtilla_models::byte_tok::SPECIALS`).
const FAKE_STOP_ID: u32 = 257;

/// The prompt the fake answers with `"e."` + the end id: 3 tokens, 3rd = 257.
fn prompt_ids() -> Vec<u32> {
    b"ok, don".iter().copied().map(u32::from).collect()
}

/// The bound of every await: the fake decodes one token per 20 ms (`fake_batch.py:20, 240`).
const WAIT: Duration = Duration::from_secs(30);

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
        .join("../../logs/tmp/basalt_ir12_usage")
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

    /// Hand a raw tokens-prompt request to the engine and take its stream.
    async fn generate_raw(&self, ids: Vec<u32>, max_new: u32, generation: u64) -> GenStream {
        let mut request = GenRequest::text(String::new(), max_new);
        request.input = Prompt::Tokens(ids);
        request.reasoning.raw = true;
        bounded!(self.backend.generate(
            Lease {
                replica: REPLICA,
                generation
            },
            request
        ))
        .unwrap_or_else(|err| panic!("a lease of the running generation is taken, the answer was: {err}"))
    }

    /// The engine was asked to end, and did.
    async fn unload(self) {
        assert!(bounded!(self.backend.unload()).is_ok(), "QUIT ends the stub");
    }
}

/// Read the stream to its `Done`, returning its `usage.completion_tokens`; an
/// `Error` event or a stream that ends without the engine's end fails the test.
async fn completion_tokens(stream: &mut GenStream) -> u32 {
    loop {
        match bounded!(stream.next()) {
            Some(GenEvent::Delta(_) | GenEvent::Counted { .. }) => {}
            Some(GenEvent::Done { usage, .. }) => return usage.completion_tokens,
            Some(GenEvent::Error(error)) => panic!("the request failed: {error:?}"),
            None => panic!("the stream ended without the engine's end"),
        }
    }
}

/// The sink of test 1: Python's raw count (S2494-2497) - every pushed id except
/// the stop id that ends the reply - reported as the sink's own n.
struct CountWithoutStopId {
    n: u32,
}

impl TokenSink for CountWithoutStopId {
    fn push(&mut self, id: u32, _logprobs: Option<Logprobs>) -> Delta {
        if id != FAKE_STOP_ID {
            self.n += 1; // S2494-2497: the end token breaks before `n += 1`.
        }
        Delta::default()
    }

    fn finish(&mut self, engine: FinishReason) -> SinkEnd {
        SinkEnd {
            delta: Delta::default(),
            finish: engine,
            reasoning_tokens: 0,
            stop_sequence: None,
            completion_tokens: Some(self.n),
        }
    }
}

/// IR-12: the session reads the sink's own n - a raw reply whose engine emitted
/// 3 tokens (the last the stop id) reports the sink's 2, not the `DONE`'s 3.
#[tokio::test]
async fn the_session_reports_the_sinks_own_n_over_the_engines_generated() {
    let maker: SinkMaker = Arc::new(|_request: &GenRequest, _facts: &SinkFacts| Box::new(CountWithoutStopId { n: 0 }));
    let engine = Served::fake("sink-n-over-generated", maker);
    let _guard = engine.start(1).await;
    let mut stream = engine.generate_raw(prompt_ids(), 32, 1).await;
    let n = completion_tokens(&mut stream).await;
    assert_eq!(
        n, 2,
        "the sink counted 2 of the fake's 3 tokens (the end id is not counted, S2494-2497)"
    );
    engine.unload().await;
}

/// IR-12: `None` keeps the engine's count - the `ByteSink` does not count, so
/// the `Done` carries the `DONE`'s `generated` 3 of the same 3-token reply.
#[tokio::test]
async fn a_sink_without_a_count_keeps_the_engines_generated() {
    let maker: SinkMaker = Arc::new(|_request: &GenRequest, _facts: &SinkFacts| Box::new(ByteSink::new()));
    let engine = Served::fake("none-keeps-generated", maker);
    let _guard = engine.start(1).await;
    let mut stream = engine.generate_raw(prompt_ids(), 32, 1).await;
    let n = completion_tokens(&mut stream).await;
    assert_eq!(
        n, 3,
        "the ByteSink's None completion_tokens keeps the engine's own count (DONE 3 ... stop)"
    );
    engine.unload().await;
}
