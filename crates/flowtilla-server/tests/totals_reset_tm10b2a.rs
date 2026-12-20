//! TM10b-2a fix run S (lane A): the server side of the review fixes, driven
//! through a REAL router core (the `rigged` pattern of `records_tm8_tg1b2.rs`):
//! the forwarder's reset outcome reaches the core through
//! `RouterHandle::totals_reset_done`, so a FAILED file reset keeps the books
//! and the core's numbering together, a successful one starts both again, and
//! the next reset starts once the previous one is reported.
//!
//! The values come from `tests/data/totals_reset_tm10b2a/golden.json`,
//! recorded from the real reference (basalt @ 0db0a4faa) by that directory's
//! `gen.py`; nothing transferable is typed in here. The prompt-token counts
//! are the test rig's own (a scripted engine replays them), so the sums and
//! singles the file must hold are computed from them.

use std::collections::BTreeMap;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{
    Backend, Exit, Generation as EngineGeneration, LaunchSpec, ParkCheck, ParkOutcome, Ready, SpawnReport, Spawned,
};
use flowtilla_engine::capabilities::Capabilities;
use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::generate::{
    channel, FinishReason, GenEvent, GenRequest, GenStream, Lease as EngineLease, Timings, Usage,
};
use flowtilla_engine::outcome::EngineResult;
use flowtilla_hw::hardware::{CardReading, Snapshot};
use flowtilla_router::api::{Config, Hooks, ModelId, ReplicaBackend, Reply, RouterHandle, Setup, Views};
use flowtilla_server::routes::{app, ServerConfig};
use flowtilla_server::telemetry::live_input::{TotalsRegistry, TotalsSetup};
use flowtilla_server::telemetry::totals::CliPrices;
use serde_json::{json, Value};

/// The model the rig serves.
const MODEL: &str = "A";
/// The pid the rig's resident replica carries: the fake engine's, never a real
/// process.
const TEST_PID: u32 = 10_000;
/// The prompt-token count of each chat, in order: distinct counts, so a book
/// that lost one chat's add or kept a reset's zero is a different sum than the
/// one chat's add alone.
const PROMPTS: [u32; 5] = [10, 20, 30, 40, 50];
/// The bound every await carries. The core's sweep ends an unreported reset at
/// `TOTALS_RESET_DEADLINE` (120 s), so a bound below it makes a missing report
/// a test failure, never a slow pass; the bound is never what makes a read
/// succeed - the read's value is asserted after the wait.
const BOUND: Duration = Duration::from_secs(10);

/// The engine of the rig: the lifecycle rides a fake, `generate` replays the
/// events queued for it, one list per chat, in order (the `Scripted` pattern of
/// `records_tm8_tg1b2.rs`, with the list per chat chosen by a counter, so no
/// lock stands between the chats - they run one at a time anyway).
struct Scripted {
    inner: Arc<FakeBackend>,
    events: Arc<Vec<Vec<GenEvent>>>,
    next: AtomicUsize,
}

impl Backend for Scripted {
    fn start(
        &self,
        spec: &LaunchSpec,
        generation: EngineGeneration,
        on_spawn: SpawnReport,
    ) -> impl Future<Output = EngineResult<Ready>> + Send {
        self.inner.start(spec, generation, on_spawn)
    }

    fn unload(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.unload()
    }

    fn park(&self, fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        self.inner.park(fits)
    }

    fn wake(&self, free_mib: &[(u32, u64)]) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.wake(free_mib)
    }

    fn evict(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.evict()
    }

    fn sleep(&self, fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        self.inner.sleep(fits)
    }

    fn wake_from_sleep(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.wake_from_sleep()
    }

    fn vram(&self, reserve_mib: Option<u64>) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.vram(reserve_mib)
    }

    fn exited(&self) -> impl Future<Output = Exit> + Send {
        self.inner.exited()
    }

    fn generate(
        &self,
        _lease: EngineLease,
        _request: GenRequest,
    ) -> impl Future<Output = EngineResult<GenStream>> + Send {
        let index = self.next.fetch_add(1, Ordering::SeqCst);
        let events = self.events.get(index).cloned().unwrap_or_default();
        async move {
            let (stream, producer) = channel();
            tokio::spawn(async move {
                for event in &events {
                    match event {
                        GenEvent::Counted { prompt_tokens } => {
                            let _ = producer.counted(*prompt_tokens);
                        }
                        GenEvent::Delta(_) => {}
                        GenEvent::Done {
                            finish_reason,
                            usage,
                            timings,
                            stop_sequence,
                        } => producer.done_stopped(*finish_reason, *usage, *timings, stop_sequence.clone()),
                        GenEvent::Error(error) => producer.error(error.clone()),
                    }
                    tokio::task::yield_now().await;
                }
                producer.end();
            });
            Ok(stream)
        }
    }

    fn capabilities(&self) -> Capabilities {
        self.inner.capabilities()
    }

    fn death_note(&self) -> Option<String> {
        self.inner.death_note()
    }

    fn weights_bytes(&self) -> Option<u64> {
        self.inner.weights_bytes()
    }

    fn launch_fingerprint(&self) -> String {
        self.inner.launch_fingerprint()
    }
}

/// One card of the machine the router's books read: the rig's own reading.
fn snapshot() -> Snapshot {
    Snapshot {
        taken_at: std::time::Instant::now(),
        cards: vec![CardReading {
            nvml_index: 0,
            cuda_index: Some(0),
            total_mib: Some(24_576),
            free_mib: Some(20_000),
            processes: Some(Vec::new()),
        }],
        available_ram_mib: Some(65_536),
    }
}

/// The events one chat replays: the count, then the end that carries it (the
/// row's `prompt_tokens` is the count either way, so the book's `prompt` adds
/// the same number the rig's engine reports).
fn events_for(prompt: u32) -> Vec<GenEvent> {
    vec![
        GenEvent::Counted { prompt_tokens: prompt },
        GenEvent::Done {
            finish_reason: FinishReason::Stop,
            usage: Usage {
                prompt_tokens: prompt,
                completion_tokens: 7,
                cached_tokens: 0,
                reasoning_tokens: 0,
            },
            timings: Timings::default(),
            stop_sequence: None,
        },
    ]
}

/// The rig: a one-model server over the scripted engine with the totals
/// registry as the router's accounting hook and the router attached to the
/// registry, over a totals file under `CARGO_TARGET_TMPDIR` (the
/// `owner_rig` pattern of `tests/slots_live_tg1b2.rs`, as
/// `records_tm8_tg1b2.rs`'s `rigged`).
struct Rig {
    handle: RouterHandle,
    model: ModelId,
    app: axum::Router,
    registry: TotalsRegistry,
    totals: PathBuf,
}

async fn rigged(tag: &str, prompts: &[u32]) -> Rig {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("totals_reset_tm10b2a_{tag}"));
    match std::fs::remove_dir_all(&dir) {
        Ok(()) => {}
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => panic!("the old scratch dir is removed: {err}"),
    }
    match std::fs::create_dir_all(&dir) {
        Ok(()) => {}
        Err(err) => panic!("the scratch dir is made: {err}"),
    }
    let totals = dir.join("totals.json");
    let queue: Vec<Vec<GenEvent>> = prompts.iter().map(|prompt| events_for(*prompt)).collect();
    let backend = Arc::new(Scripted {
        inner: Arc::new(FakeBackend::builder(MODEL).build()),
        events: Arc::new(queue),
        next: AtomicUsize::new(0),
    });
    let names = vec![MODEL.to_string()];
    let given = match totals.to_str() {
        Some(text) => text.to_string(),
        None => panic!("the totals path is text"),
    };
    let start = TotalsRegistry::spawn(&TotalsSetup {
        given: Some(&given),
        config: None,
        models: &names,
        multi: false,
        reset: false,
        prices: CliPrices::default(),
        now: 0,
    });
    assert!(
        start.refusals.is_empty(),
        "the model is not refused: {:?}",
        start.refusals
    );
    let mut setup = Setup::new(Config::default());
    let (model, replica, generation) = setup.resident(MODEL, 0, TEST_PID);
    let handle = setup.spawn(
        BTreeMap::from([(replica, Arc::clone(&backend) as Arc<dyn ReplicaBackend>)]),
        None,
        Hooks {
            accounting: Arc::new(start.registry.clone()),
            ..Hooks::logging()
        },
    );
    match handle.hw(snapshot()) {
        Ok(()) => {}
        Err(err) => panic!("the reading reaches the actor: {err}"),
    }
    let report: SpawnReport = Box::new(|_spawned: Spawned| {});
    match Arc::clone(&backend)
        .start_op(
            LaunchSpec::new(MODEL, "/packs/A.basalt"),
            EngineGeneration(generation.0),
            report,
        )
        .await
    {
        Ok(_) => {}
        Err(err) => panic!("the engine stands up: {err}"),
    }
    start.registry.attach_router(handle.clone());
    let cfg = ServerConfig {
        models: vec![(model, MODEL.to_string())],
        control_wait: Duration::from_secs(5),
        ..ServerConfig::default()
    };
    let app = app(handle.clone(), cfg);
    Rig {
        handle,
        model,
        app,
        registry: start.registry,
        totals,
    }
}

/// The golden, read at run time: the real reference's recording
/// (basalt @ 0db0a4faa), produced by `tests/data/totals_reset_tm10b2a/gen.py`.
fn golden() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/totals_reset_tm10b2a/golden.json");
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(err) => panic!("the golden reads (run gen.py with BASALT_REF first): {err}"),
    };
    match serde_json::from_slice(&bytes) {
        Ok(value) => value,
        Err(err) => panic!("the golden parses: {err}"),
    }
}

/// One chat through the axum router, as the rig's test does: the next queued
/// events replay, the answer is 200.
async fn chat(rig: &Rig) {
    let body = json!({"model": MODEL, "messages": [{"role": "user", "content": "hi"}]});
    let req = match axum::http::Request::builder()
        .method(axum::http::Method::POST)
        .uri("http://127.0.0.1/v1/chat/completions")
        .header(axum::http::header::HOST, "127.0.0.1")
        .header(axum::http::header::CONTENT_TYPE, "application/json")
        .body(axum::body::Body::from(body.to_string()))
    {
        Ok(req) => req,
        Err(err) => panic!("the request builds: {err}"),
    };
    let answer = match tower::ServiceExt::oneshot(rig.app.clone(), req).await {
        Ok(answer) => answer,
        Err(err) => panic!("the app answers: {err}"),
    };
    let status = answer.status().as_u16();
    let bytes = match axum::body::to_bytes(answer.into_body(), 1 << 20).await {
        Ok(bytes) => bytes,
        Err(err) => panic!("the body reads: {err}"),
    };
    assert_eq!(status, 200, "the chat is answered: {}", String::from_utf8_lossy(&bytes));
}

/// One reset, exactly as the route does it: a ticket from the registry, the
/// core's `totals_reset`, and the answer awaited within [`BOUND`].
async fn reset(rig: &Rig) -> Result<Value, (u16, Value)> {
    let Some((ticket, answer)) = rig.registry.expect_reset(MODEL) else {
        panic!("the registry holds the model");
    };
    match rig.handle.totals_reset(rig.model, ticket) {
        Ok(()) => {}
        Err(err) => panic!("the core takes the reset: {err}"),
    }
    let Ok(inner) = tokio::time::timeout(BOUND, answer).await else {
        panic!("the reset of {MODEL} is not answered within {BOUND:?}");
    };
    match inner {
        Ok(answer) => answer,
        Err(err) => panic!("the ticket keeper dropped the reset's answer: {err}"),
    }
}

/// The golden's string at `keys`: the field names a string or the golden is
/// wrong - the tests read the golden at run time, so a missing field is a
/// failure, not a default.
fn text_at(golden: &Value, keys: &[&str]) -> String {
    let mut found = golden;
    for key in keys {
        found = &found[*key];
    }
    let Some(text) = found.as_str() else {
        panic!("the golden names a string at {keys:?}: {found}");
    };
    text.to_string()
}

/// The totals file's content, once it exists and parses.
fn read_totals(path: &Path) -> Option<Value> {
    let bytes = std::fs::read(path).ok()?;
    serde_json::from_slice(&bytes).ok()
}

/// The file's content once `want` holds on it, waited for within
/// 500 polls of 20 ms; the LAST content seen is returned, and the caller
/// asserts its exact value - the wait never turns an unconverged file into a
/// passing read.
async fn wait_totals(rig: &Rig, want: impl Fn(&Value) -> bool) -> Value {
    let mut last = None;
    for _ in 0..500 {
        if let Some(value) = read_totals(&rig.totals) {
            if want(&value) {
                return value;
            }
            last = Some(value);
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    match last {
        Some(value) => value,
        None => panic!("the totals file {} never appears", rig.totals.display()),
    }
}

/// The history row's id the core's numbering gives: `r_{number:04}`, the
/// spelling `RequestRecord::number`'s own doc names. The core's history is a
/// `VecDeque` in arrival order (Python's capped deque): the LAST row is the
/// newest chat's, its number once the core has accounted it - waited for within
/// [`BOUND`]; the caller asserts it equals the golden's.
async fn wait_last_row_id(rig: &Rig) -> String {
    for _ in 0..500 {
        let waiter = match rig.handle.views(Views::History(rig.model)) {
            Ok(waiter) => waiter,
            Err(err) => panic!("the view command: {err}"),
        };
        let reply = match waiter.await {
            Ok(reply) => reply,
            Err(err) => panic!("the actor answers: {err}"),
        };
        if let Reply::History(records) = reply {
            if let Some(number) = records.into_iter().last().and_then(|record| record.number) {
                return format!("r_{number:04}");
            }
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("the core's numbering reaches the last history row within {BOUND:?}");
}

/// A non-empty directory where the rename of the totals file lands makes the
/// rename raise (basalt @ 0db0a4faa serve/totals.py 97-105): the file reset
/// fails and the handler's outer arm answers the 500.
fn block_the_prev(totals: &Path) -> PathBuf {
    let prev = totals.with_file_name("totals.prev.json");
    match std::fs::create_dir_all(&prev).and_then(|()| std::fs::write(prev.join("blocker"), b"blocked")) {
        Ok(()) => {}
        Err(err) => panic!("the directory blocks the prev name: {err}"),
    }
    prev
}

/// a. A FAILED file reset leaves the books and the core together: the reset is
/// answered as a failure (the reference gave no answer at all - see the
/// golden's `rust_differs` - the port answers its own 500 shape), the book
/// keeps every chat's add (`prompt` is the sum over all chats so far), and the
/// next chat is numbered on the old count - the file's `requests` is the
/// core's number, the golden's row id.
#[tokio::test]
async fn a_failed_file_reset_keeps_the_books_and_the_core() {
    let golden = golden();
    let rig = rigged("failed", &PROMPTS[..4]).await;
    for _ in 0..3 {
        chat(&rig).await;
    }
    let after_three = &golden["after_three"];
    let three = wait_totals(&rig, |value| value["requests"] == after_three["requests"]).await;
    assert_eq!(
        three["requests"], after_three["requests"],
        "three chats are in the file: {three}"
    );
    let prev = block_the_prev(&rig.totals);
    let answer = reset(&rig).await;
    assert!(
        golden["failed_reset"]["status"].is_null(),
        "the golden records what the reference gave: no answer at all (its do_POST has no generic except)"
    );
    match answer {
        Err((_, body)) => {
            assert!(
                body["error"]["type"].is_string(),
                "the port answers the failure with its own 500 shape, not a drop: {body}"
            );
        }
        Ok(body) => panic!("the failed file reset is not an answer: {body}"),
    }
    chat(&rig).await;
    let sum: u64 = PROMPTS[..4].iter().map(|prompt| u64::from(*prompt)).sum();
    let four = wait_totals(&rig, |value| {
        value["requests"] == golden["after_failed_reset"]["requests"]
    })
    .await;
    assert_eq!(
        four["requests"], golden["after_failed_reset"]["requests"],
        "the failed reset changed no count: the file is {four}"
    );
    assert_eq!(
        four["prompt"],
        json!(sum),
        "the book kept every chat's add: the file is {four}"
    );
    assert_eq!(
        wait_last_row_id(&rig).await,
        text_at(&golden, &["after_failed_reset", "next_id"]),
        "the core numbers on the count the failed reset kept"
    );
    let _ = std::fs::remove_dir_all(&prev);
}

/// b. A SUCCESSFUL file reset starts the books and the core again: the answer
/// is the reference's 200 with its body's keys, and the next chat is the first
/// of the new count - the file's `requests` is 1 and its `prompt` is that one
/// chat's add alone, not the sum.
#[tokio::test]
async fn b_ok_reset_starts_the_books_and_the_core_again() {
    let golden = golden();
    let rig = rigged("ok", &PROMPTS).await;
    for _ in 0..3 {
        chat(&rig).await;
    }
    let prev = block_the_prev(&rig.totals);
    let failed = reset(&rig).await;
    assert!(failed.is_err(), "the blocked reset fails first: {failed:?}");
    chat(&rig).await;
    match std::fs::remove_dir_all(&prev) {
        Ok(()) => {}
        Err(err) => panic!("the directory is removed: {err}"),
    }
    let answer = reset(&rig).await;
    let body = match answer {
        Ok(body) => body,
        Err((status, body)) => panic!("the unblocked reset is answered: {status} {body}"),
    };
    assert_eq!(golden["ok_reset"]["status"], 200, "the reference answers 200");
    let Some(object) = body.as_object() else {
        panic!("the body is an object: {body}");
    };
    let mut keys: Vec<&String> = object.keys().collect();
    keys.sort();
    let want: Vec<String> = match serde_json::from_value(golden["ok_reset"]["body_keys"].clone()) {
        Ok(want) => want,
        Err(err) => panic!("the golden names the body's keys: {err}"),
    };
    assert_eq!(
        keys,
        want.iter().map(String::as_str).collect::<Vec<&str>>(),
        "the reset's body is the reference's: {body}"
    );
    chat(&rig).await;
    let one = wait_totals(&rig, |value| value["requests"] == golden["after_ok_reset"]["requests"]).await;
    assert_eq!(
        one["requests"], golden["after_ok_reset"]["requests"],
        "the successful reset restarted the count: the file is {one}"
    );
    assert_eq!(
        one["prompt"],
        json!(PROMPTS[4]),
        "the book is that one chat's add alone: the file is {one}"
    );
    assert_eq!(
        wait_last_row_id(&rig).await,
        text_at(&golden, &["after_ok_reset", "next_id"]),
        "the core restarts its numbering with the book"
    );
}

/// c. Two resets in a row are BOTH answered within the bound: the second
/// waits for the first's report to the core (`RouterHandle::totals_reset_done`),
/// and the forwarder's answer to the first rides after that report, so a
/// forwarder that never reports leaves the second to the core's 120 s sweep -
/// longer than the bound, and this test fails.
#[tokio::test]
async fn c_two_resets_in_a_row_are_both_answered() {
    let _golden = golden();
    let rig = rigged("twice", &PROMPTS[..1]).await;
    chat(&rig).await;
    let Some((first_ticket, first_answer)) = rig.registry.expect_reset(MODEL) else {
        panic!("the registry holds the model");
    };
    let Some((second_ticket, second_answer)) = rig.registry.expect_reset(MODEL) else {
        panic!("the registry holds the model");
    };
    match rig.handle.totals_reset(rig.model, first_ticket) {
        Ok(()) => {}
        Err(err) => panic!("the core takes the first reset: {err}"),
    }
    match rig.handle.totals_reset(rig.model, second_ticket) {
        Ok(()) => {}
        Err(err) => panic!("the core takes the second reset: {err}"),
    }
    let Ok(first) = tokio::time::timeout(BOUND, first_answer).await else {
        panic!("the first reset is not answered within {BOUND:?}");
    };
    assert!(first.is_ok(), "the first reset succeeds: {first:?}");
    let Ok(second) = tokio::time::timeout(BOUND, second_answer).await else {
        panic!("the second reset is not answered within {BOUND:?}");
    };
    assert!(second.is_ok(), "the second reset succeeds: {second:?}");
}
