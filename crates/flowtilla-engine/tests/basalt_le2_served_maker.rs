//! LE2 run r2: the per-request [`SinkMaker`] of `basalt::served` - the maker sees the request
//! it builds the sink for, and runs once per request.
//!
//! Sibling of `tests/basalt_le2_served.rs` (the 400-line rule split it out; same harness
//! pattern, the conformance fake of `tests/basalt_la4/engine.sh`, never edited).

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
use flowtilla_engine::generate::{GenEvent, GenRequest, GenStream, Lease, Prompt};
use flowtilla_engine::process::tree;

/// The bound of every await: the fake decodes one token per 20 ms (`fake_batch.py:20, 240`),
/// so every stream here ends well inside it.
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

/// One tokens-prompt request with the token cap named (`GenRequest.max_new`,
/// `src/generate.rs` 345).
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

/// Read one stream to its end, ignoring the text; an `Error` event, or a stream that ends
/// without the engine's end, fails the test.
async fn drain(stream: &mut GenStream) {
    loop {
        match bounded!(stream.next()) {
            Some(GenEvent::Delta(_)) => {}
            Some(GenEvent::Done { .. }) => return,
            Some(GenEvent::Error(error)) => panic!("the request failed: {error}"),
            None => panic!("the stream ended without the engine's end"),
        }
    }
}

/// Plant test (P1, P2): the maker is called exactly once per request, and the `&GenRequest` it
/// gets is that request's own - two generates with different `max_new` (`src/generate.rs` 345)
/// through `ServedBasalt` make the channel yield both values, in order and only those.
#[tokio::test]
async fn the_maker_sees_each_requests_own_request() {
    let dir = scratch("maker_own_request");
    let (seen_tx, seen) = std::sync::mpsc::channel::<u32>();
    let maker: SinkMaker = Arc::new(move |request: &GenRequest, _facts: &SinkFacts| {
        let _ = seen_tx.send(request.max_new);
        Box::new(ByteSink::new())
    });
    let (backend, inbox) = BasaltBackend::new(engine_bin(), dir.clone(), "engine", None, options(&dir));
    let served = ServedBasalt::new(backend, inbox, REPLICA, maker);
    let (spawn_tx, spawned) = std::sync::mpsc::channel::<Spawned>();
    let report: SpawnReport = Box::new(move |child| {
        let _ = spawn_tx.send(child);
    });
    let words = vec!["--log".to_string(), dir.join("stdin.log").display().to_string()];
    let started = bounded!(served.start(&spec(&words), Generation(1), report));
    // The guard first (review finding 4): a start that fails after the fork still leaves a child.
    let _guard = spawned.try_recv().ok().map(|child| KillGuard::new(child.pids[0]));
    let _ready = started.expect("the fake answers READY through the maker-wired `ServedBasalt`");
    let lease = Lease {
        replica: REPLICA,
        generation: 1,
    };
    // A request refused before its core (a message list: `spec_of` refuses it, session_map.rs ~79)
    // gets no sink: the maker must not run for it (review finding 3).
    let refused = GenRequest {
        input: Prompt::Messages(Vec::new()),
        ..GenRequest::text(String::new(), 7)
    };
    if let Ok(mut stream) = bounded!(served.generate(lease, refused)) {
        while let Some(event) = bounded!(stream.next()) {
            if matches!(event, GenEvent::Done { .. }) {
                panic!("a message-list request is refused, never answered");
            }
        }
    }
    let mut first = bounded!(served.generate(lease, request_cap("ab", 3))).expect("the first lease is taken");
    drain(&mut first).await;
    let mut second = bounded!(served.generate(lease, request_cap("cd", 5))).expect("the second lease is taken");
    drain(&mut second).await;
    assert_eq!(
        seen.try_recv(),
        Ok(3),
        "the first request's own `max_new` reached the maker"
    );
    assert_eq!(
        seen.try_recv(),
        Ok(5),
        "the second request's own `max_new` reached the maker"
    );
    assert!(bounded!(served.unload()).is_ok(), "QUIT ends the stub");
    // Checked after the unload (review finding 6): no teardown call of the maker either.
    assert!(
        seen.try_recv().is_err(),
        "the maker ran once per accepted request - not for the refused one, not at teardown"
    );
}
