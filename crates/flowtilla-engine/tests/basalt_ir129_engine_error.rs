//! IR-1/2/9 run r2: an engine DONE whose `finish` says "error" or "room" ends the request as an
//! Error, never a Done. Python's service raises `EngineError` on those words (`basalt @ 0db0a4faa,
//! serve/service.py 2130-2137`); this file's helpers are the ones `tests/basalt_le1_hooks.rs` uses,
//! copied here so both files stay under 400 lines.
//!
//! The conformance fake (`conformance/fake-engine/fake_batch.py`) writes `fin` as "stop",
//! "cancel" or "length" only (line 245: `fin = "stop" if out and toks[out - 1] == 257 else
//! ("cancel" if stop.is_set() else "length")`) and has no option to write "error" or "room". Tests
//! 1 and 2 therefore live at the unit level in `session_map.rs`'s `mod tests`, where they check
//! `engine_end_error` (which `session_run_steps.rs::finish` uses to pick the Error path); this file
//! keeps the end-to-end "stop still ends as Done" regression.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::session_task::{ByteSink, SinkFacts, SinkMaker};
use flowtilla_engine::basalt::served::ServedBasalt;
use flowtilla_engine::generate::{FinishReason, GenEvent, GenRequest, GenStream, Lease, Prompt};
use flowtilla_engine::process::tree;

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
        .join("../../logs/tmp/basalt_ir129_engine_error")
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

/// The drop guard that ends the child when an assertion below fails (`basalt_le1_hooks.rs` 79-100).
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

/// Brief test 3: a DONE "stop" still ends as `Done` (unchanged). The fix routes only "error" and
/// "room" to the Error terminal, so a normal stop keeps the Done terminal.
#[tokio::test]
async fn a_done_stop_still_ends_as_done() {
    let maker: SinkMaker = Arc::new(|_request: &GenRequest, _facts: &SinkFacts| Box::new(ByteSink::new()));
    let engine = Served::fake("stop-still-done", maker);
    let _guard = engine.start(1).await;
    let mut stream = engine.generate(vec![b'a'.into(), b'b'.into()], 32, 1).await;
    let mut deltas = 0usize;
    let (finish, usage) = loop {
        match bounded!(stream.next()) {
            Some(GenEvent::Delta(_)) => deltas += 1,
            // IR-11: the count is not a reply token.
            Some(GenEvent::Counted { .. }) => {}
            Some(GenEvent::Done {
                finish_reason, usage, ..
            }) => break (finish_reason, usage),
            Some(GenEvent::Error(error)) => panic!("a DONE 'stop' must not become an Error terminal: {error:?}"),
            None => panic!("the stream ended without the engine's end"),
        }
    };
    assert_eq!(
        finish,
        FinishReason::Stop,
        "the fake's normal DONE says stop (fake_batch.py:245)"
    );
    assert_eq!(
        usage.completion_tokens, 10,
        "the fake ran the whole 10-token reply (DONE 10 ...)"
    );
    assert_eq!(
        deltas, 11,
        "ten T lines plus the sink's empty tail (`fake_batch.py:238`)"
    );
    engine.unload().await;
}
