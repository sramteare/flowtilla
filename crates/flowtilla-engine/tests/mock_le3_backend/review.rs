//! LE3 run r2 review-fix tests for `MockBackend` (sibling module of
//! `tests/mock_le3_backend.rs`, split out because the r1 file is at its
//! length bound): H1 at the engine level (`start` never reports a spawn),
//! M1 (the lease and the dead flag), L2 (`max_new` 0 is the rest of the
//! context) and L3 (`Ready::slots` reports the engine's batch). The
//! helpers are the parent's.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, SpawnReport};
use flowtilla_engine::generate::Prompt;
use flowtilla_engine::mock::MockOptions;
use flowtilla_engine::outcome::EngineError;

use super::{backend_for, base_req, ids, leaked_tok, lease, read_end, start, T};

/// H1: the mock has no process, so `start` never calls `on_spawn` at all:
/// an empty pid tree reads as a DEAD engine to the router (`engine_lives`,
/// `flowtilla-router/src/schedule/grant.rs` 200-202), so reporting
/// `pids: vec![]` would leave the replica ungrantable forever.
#[tokio::test]
async fn start_never_reports_a_spawn() {
    let b = backend_for("hello", MockOptions::default());
    let reports = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&reports);
    let report: SpawnReport = Box::new(move |_spawned| {
        counter.fetch_add(1, Ordering::SeqCst);
    });
    let ready = tokio::time::timeout(
        T,
        b.start(&LaunchSpec::new("mock", "/packs/mock.gguf"), Generation(3), report),
    )
    .await
    .expect("a process-less start waits on nothing")
    .expect("the mock starts");
    assert_eq!(ready.max_context, 32768, "the mock still answers Ready");
    assert_eq!(
        reports.load(Ordering::SeqCst),
        0,
        "a mock reports no spawn: there is no pid, and an empty tree is read as dead"
    );
}

/// M1: the backend checks the lease itself (`Backend::generate`,
/// `src/backend.rs` 614-620): a lease older than the generation the last
/// `start` put this engine under is refused - `Died` as
/// `FakeBackend::generate` refuses it (`src/fake.rs` 795-803).
#[tokio::test]
async fn a_lease_of_an_older_generation_is_refused() {
    let b = backend_for("hello", MockOptions::default());
    start(&b, 7).await;
    let outcome = tokio::time::timeout(T, b.generate(lease(5), base_req()))
        .await
        .expect("generate answers at once");
    match outcome {
        Err(EngineError::Died { note }) => assert!(
            note.contains("generation 5"),
            "the refusal names the older generation of the lease: {note}"
        ),
        Ok(_) => panic!("a stale lease is refused, not served"),
        Err(e) => panic!("a stale lease is refused as Died, not {e}"),
    }
}

/// M1: the dead flag is not decoration: a request after `unload` is
/// refused, as `FakeBackend::generate` refuses an engine that is not up
/// (`src/fake.rs` 792-794) - the same `Died`.
#[tokio::test]
async fn a_generate_after_unload_is_refused() {
    let b = backend_for("hello", MockOptions::default());
    start(&b, 1).await;
    tokio::time::timeout(T, b.unload())
        .await
        .expect("unload waits on nothing")
        .expect("the mock unloads");
    let outcome = tokio::time::timeout(T, b.generate(lease(1), base_req()))
        .await
        .expect("generate answers at once");
    match outcome {
        Err(EngineError::Died { note }) => {
            assert!(note.contains("unloaded"), "the refusal is the unload: {note}");
        }
        Ok(_) => panic!("a request after unload is refused, not served"),
        Err(e) => panic!("a stood-down engine is refused as Died, not {e}"),
    }
}

/// L2: `max_new` 0 is "the rest of the context" (`GenRequest::max_new`,
/// `src/generate.rs` 400-401), not "no cap": the engine stops at
/// `max_context - prompt_len`.
#[tokio::test]
async fn max_new_zero_generates_the_rest_of_the_context() {
    let tok = leaked_tok();
    let opts = MockOptions {
        max_context: 8,
        ..MockOptions::default()
    };
    let b = backend_for("the quick brown fox jumps over the lazy dog", opts);
    let mut req = base_req();
    req.input = Prompt::Tokens(ids(tok, "q"));
    req.max_new = 0;
    let mut stream = tokio::time::timeout(T, b.generate(lease(0), req))
        .await
        .expect("generate returns at once")
        .expect("the mock takes the capped request");
    let ended = read_end(&mut stream).await;
    let prompt_len = u32::try_from(ids(tok, "q").len()).unwrap();
    assert_eq!(
        ended.usage.completion_tokens,
        8 - prompt_len,
        "0 fills the rest of the context and no further: {:?}",
        ended.usage
    );
}

/// L3: `Ready::slots` reports the engine's batch: `MockOptions.batch` when
/// it is >= 2 (`basalt @ 0db0a4faa, serve/server.py` 714 reads the slot
/// line off `engine.batch`; `serve/engine/mock.py` 26 normalizes a batch
/// below 2 to no batch), and 1 for an engine without one - the readiness
/// minimum that is never 0 (`src/openai_child/backend.rs` 577-583).
#[tokio::test]
async fn slots_report_the_engines_batch() {
    let batched = backend_for(
        "hello",
        MockOptions {
            batch: 4,
            ..MockOptions::default()
        },
    )
    .with_slots(4);
    let ready = start(&batched, 1).await;
    assert_eq!(
        ready.slots, 4,
        "an engine with batch >= 2 reports the batch as its slot count"
    );
    let plain = backend_for("hello", MockOptions::default());
    let ready = start(&plain, 2).await;
    assert_eq!(ready.slots, 1, "an engine without a batch reports one slot");
}
