//! CC1 sleep slice B: the idle bounds end to end through the server - the
//! router's `Config` the `--idle-sleep`/`--idle-unload` start wires, the
//! actor's idle round on its deadline, and the fake engine's sleep/wake/unload
//! answers (no real GPU anywhere: `FakeBackend` stands for the engine, as the
//! Python's `SleepyEngine` does in `serve/tests/test_sleep.py`).
//!
//! Python: `serve/tests/test_sleep.py::IdleSleep::test_sleeps_when_idle_and_the_next_request_wakes_it`
//! (the sleep-then-wake shape) and the idle threads' bounds at
//! `serve/server.py:506-507` / `serve/service.py:938-1000`.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::fake::FakeBackend;
use flowtilla_router::api::Config;
use flowtilla_server::testing::TestServer;
use serde_json::{json, Value};

fn chat(model: &str) -> Value {
    json!({"model": model, "messages": [{"role": "user", "content": "hi"}]})
}

/// Wait, bounded, for `cond`: the idle round runs on the actor's deadline and
/// the engine's counters land from its effect tasks, so a test reads them
/// after a poll rather than after a sleep (the `chat.rs` shape).
async fn wait_for(mut cond: impl FnMut() -> bool) -> bool {
    for _ in 0..400 {
        if cond() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    cond()
}

/// The idle bound the tests wire: 1 s, the shortest the option carries - the
/// check period is `clamp(bound / 4, 1, 30)` = 1 s, so a sleep lands within a
/// couple of periods of the last request.
fn bound() -> Duration {
    Duration::from_secs(1)
}

/// Python: `test_sleep.py::IdleSleep::test_sleeps_when_idle_and_the_next_request_wakes_it`
/// (`serve/tests/test_sleep.py:80`): a model idle past its bound is put to
/// sleep - its VRAM released, its process kept - and the next request wakes it
/// with no swap.
#[tokio::test]
async fn idle_sleep_sleeps_the_model_and_the_next_request_wakes_it() {
    let backend = Arc::new(FakeBackend::builder("A").can_sleep(true).build());
    let dyn_backend: Arc<dyn flowtilla_router::api::ReplicaBackend> = backend.clone();
    let server = TestServer::start_with_router(
        &["A"],
        vec![dyn_backend],
        Some(Config {
            idle_sleep: Some(bound()),
            ..Config::default()
        }),
        |_| {},
    )
    .await
    .expect("server");
    server.raise().await.expect("the engine starts");

    // The request that stamps the idle bound (`last_request_at`, the grant's
    // stamp - rule T7).
    let (status, body) = server.post("/v1/chat/completions", chat("A")).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(backend.sleeps(), 0, "a request just ran: not idle yet");

    // The idle round puts it to sleep within a couple of periods.
    assert!(
        wait_for(|| backend.sleeps() >= 1 && backend.is_asleep()).await,
        "the idle sleep never reached the engine: sleeps={} asleep={}",
        backend.sleeps(),
        backend.is_asleep()
    );
    let pid_asleep = backend.pid();
    assert!(pid_asleep.is_some(), "sleep keeps the engine's process");

    // The next request wakes it - no swap, no restart (the Python's "the next
    // request wakes it", `serve/service.py`'s sleep answer).
    let (status, body) = server.post("/v1/chat/completions", chat("A")).await;
    assert_eq!(status, 200, "{body}");
    assert!(
        wait_for(|| backend.wakes() >= 1 && !backend.is_asleep()).await,
        "the waking request never woke the engine: wakes={}",
        backend.wakes()
    );
    assert_eq!(
        backend.pid(),
        pid_asleep,
        "the wake resumes the SAME engine process - nothing was ended"
    );
    assert_eq!(backend.starts(), 1, "no restart: the wake is not a load");
}

/// The idle unload's own path (rule F10's second thread,
/// `serve/service.py:991-1000`): idle past the unload bound, the engine is
/// ENDED - not slept - and the next request loads it again.
#[tokio::test]
async fn idle_unload_ends_the_model_and_the_next_request_reloads_it() {
    let backend = Arc::new(FakeBackend::builder("A").can_sleep(true).build());
    let dyn_backend: Arc<dyn flowtilla_router::api::ReplicaBackend> = backend.clone();
    let server = TestServer::start_with_router(
        &["A"],
        vec![dyn_backend],
        Some(Config {
            idle_unload: Some(bound()),
            ..Config::default()
        }),
        |_| {},
    )
    .await
    .expect("server");
    server.raise().await.expect("the engine starts");

    let (status, body) = server.post("/v1/chat/completions", chat("A")).await;
    assert_eq!(status, 200, "{body}");

    assert!(
        wait_for(|| backend.unloads() >= 1 && !backend.is_up()).await,
        "the idle unload never reached the engine: unloads={} up={}",
        backend.unloads(),
        backend.is_up()
    );
    assert_eq!(backend.sleeps(), 0, "the unload bound does not sleep first");

    // The next request loads the model again (a start, not a wake).
    let (status, body) = server.post("/v1/chat/completions", chat("A")).await;
    assert_eq!(status, 200, "{body}");
    assert!(
        wait_for(|| backend.starts() >= 2 && backend.is_up()).await,
        "the reloading request never started the engine: starts={}",
        backend.starts()
    );
}

/// CC1 #184 at the layer that exists (the design report's flag (a): no `#184`
/// stub exists in the repo, and the conversation-cache restore of
/// `tests/cc1_session_cache.rs` is the ENGINE RESTART's, a different thing):
/// a sleep must not end the engine - the process, its RAM state and with it
/// any in-engine conversation cache survive the sleep - so the sleep/wake pair
/// leaves `starts` at 1 and the same pid behind, and the wake resumes the one
/// process. The engine-level cache figures (`CONV restored=`) land with the
/// real driver's resume; what this build can prove is the seam they stand on.
#[tokio::test]
async fn a_sleep_keeps_the_engine_process_so_its_state_survives() {
    let backend = Arc::new(FakeBackend::builder("A").can_sleep(true).build());
    let dyn_backend: Arc<dyn flowtilla_router::api::ReplicaBackend> = backend.clone();
    let server = TestServer::start_with_router(
        &["A"],
        vec![dyn_backend],
        Some(Config {
            idle_sleep: Some(bound()),
            ..Config::default()
        }),
        |_| {},
    )
    .await
    .expect("server");
    server.raise().await.expect("the engine starts");

    let (status, body) = server.post("/v1/chat/completions", chat("A")).await;
    assert_eq!(status, 200, "{body}");
    let pid = backend.pid();

    assert!(wait_for(|| backend.sleeps() >= 1).await, "no idle sleep");
    assert!(backend.is_asleep(), "asleep: the VRAM is released, the process stands");
    assert!(backend.is_up(), "an asleep engine is not ended");
    assert_eq!(backend.starts(), 1, "the sleep did not restart it");
    assert_eq!(backend.unloads(), 0, "the sleep did not unload it");
    assert_eq!(backend.pid(), pid, "the same process stood the sleep");

    // The wake resumes the one process: no second start, the same pid.
    let (status, body) = server.post("/v1/chat/completions", chat("A")).await;
    assert_eq!(status, 200, "{body}");
    assert!(wait_for(|| backend.wakes() >= 1).await, "no wake");
    assert_eq!(backend.starts(), 1, "the wake did not start a new engine");
    assert_eq!(backend.pid(), pid, "the wake resumed the same process");
}

/// The bounds off: no idle round fires, however long the server waits (the
/// Python's `idle_sleep_s = 0` - `serve/service.py:967`'s falsy return). The
/// wait runs past two of the 1 s periods a bound would have beat at, so a
/// a bound wired wrong cannot hide inside the test's patience.
#[tokio::test]
async fn no_bounds_no_idle_round() {
    let backend = Arc::new(FakeBackend::builder("A").can_sleep(true).build());
    let dyn_backend: Arc<dyn flowtilla_router::api::ReplicaBackend> = backend.clone();
    let server = TestServer::start_with_router(&["A"], vec![dyn_backend], None, |_| {})
        .await
        .expect("server");
    server.raise().await.expect("the engine starts");
    let (status, body) = server.post("/v1/chat/completions", chat("A")).await;
    assert_eq!(status, 200, "{body}");
    // Past two of the periods a 1 s bound would have beaten at.
    tokio::time::sleep(Duration::from_millis(1500)).await;
    assert_eq!(backend.sleeps(), 0, "no bound: no idle sleep");
    assert_eq!(backend.unloads(), 0, "no bound: no idle unload");
}

/// The rounds keep beating while the engine sleeps, and each one finds it
/// asleep: no second sleep, no unload, no wake - the Python's thread asks
/// `sleep(idle_for=..)` every period and an asleep engine answers "asleep"
/// without touching it (`serve/service.py` L875-877).
#[tokio::test]
async fn the_rounds_while_asleep_ask_for_nothing() {
    let backend = Arc::new(FakeBackend::builder("A").can_sleep(true).build());
    let dyn_backend: Arc<dyn flowtilla_router::api::ReplicaBackend> = backend.clone();
    let server = TestServer::start_with_router(
        &["A"],
        vec![dyn_backend],
        Some(Config {
            idle_sleep: Some(bound()),
            ..Config::default()
        }),
        |_| {},
    )
    .await
    .expect("server");
    server.raise().await.expect("the engine starts");
    let (status, body) = server.post("/v1/chat/completions", chat("A")).await;
    assert_eq!(status, 200, "{body}");
    assert!(wait_for(|| backend.sleeps() >= 1).await, "the idle sleep never landed");
    let starts = backend.starts();
    let wakes = backend.wakes();
    let unloads = backend.unloads();
    // Three periods of rounds with the engine asleep: nothing else is asked.
    tokio::time::sleep(Duration::from_millis(3200)).await;
    assert_eq!(backend.sleeps(), 1, "one sleep, however many rounds beat");
    assert_eq!(backend.wakes(), wakes, "no wake without a request");
    assert_eq!(backend.unloads(), unloads, "the sleep bound asks no unload");
    assert_eq!(backend.starts(), starts, "no restart");
    assert!(backend.is_asleep(), "still asleep");
}

/// The server stops while a model sleeps (the review's LOW): the shutdown's
/// parked group ends the sleeping engine through the evict door - the actor's
/// `stop_engines` sends `Asleep` replicas to `evict_op`, the engine's
/// kill-where-it-sleeps end (Python's `discard`, `serve/engine/process.py`
/// P691-702) - so no asleep engine survives the server.
#[tokio::test]
async fn stopping_the_server_ends_a_sleeping_engine() {
    let backend = Arc::new(FakeBackend::builder("A").can_sleep(true).build());
    let dyn_backend: Arc<dyn flowtilla_router::api::ReplicaBackend> = backend.clone();
    let server = TestServer::start_with_router(
        &["A"],
        vec![dyn_backend],
        Some(Config {
            idle_sleep: Some(bound()),
            ..Config::default()
        }),
        |_| {},
    )
    .await
    .expect("server");
    server.raise().await.expect("the engine starts");
    let (status, body) = server.post("/v1/chat/completions", chat("A")).await;
    assert_eq!(status, 200, "{body}");
    assert!(wait_for(|| backend.sleeps() >= 1).await, "the idle sleep never landed");
    // The stop runs the actor's shutdown: the drain, then the engine groups.
    server.handle().stop().await.expect("the stop answers");
    assert!(
        backend.evicts() >= 1 || !backend.is_up(),
        "the shutdown did not end the sleeping engine: evicts={} up={}",
        backend.evicts(),
        backend.is_up()
    );
}
