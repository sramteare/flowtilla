//! LA4 run R6 (logs/briefs/la4-r6-silent-kill-answer-now.md) part 3: the side of the
//! trait the session task can answer - `slots()` - and the one it cannot yet -
//! `answer_now`.
//!
//! `slots` is the `/slots` view's read of the engine's batch state: the session task
//! owns the [`SlotBoard`], so `Backend::slots` asks it over its channel - rows for
//! every slot it opened, busy as the board holds it, the slot's context from the INFO.
//!
//! `answer_now` is the soft stop of ONE request (`/v1/answer_now`, the `stop_soon`
//! the engine's generate takes). [`Lease`] names a replica and a generation, never a
//! request - the request's own door in this server is its [`GenStream`] (dropping it
//! reaches the core as `ConsumerLeft`, cancelling as `Cancel`) - so there is no
//! request for the call to name: it keeps the trait's `Unsupported` answer, and this
//! file is where that says so in a test as well as in the report.
//!
//! Every await sits under [`bounded`] and every started child carries a [`KillGuard`].

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, SlotRow, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::lines::Lines;
use flowtilla_engine::basalt::backend::session_task::{ByteSink, SilenceBounds, SinkMaker};
use flowtilla_engine::basalt::backend::state::Bounds;
use flowtilla_engine::generate::{GenEvent, GenRequest, GenStream, Lease, Prompt};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::process::tree;

/// The bound of every await and of the board's answer.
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
        .join("../../logs/tmp/basalt_la4_side")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

fn stub_bin() -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/basalt_la4/stub_engine.sh")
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

fn sinks() -> SinkMaker {
    Arc::new(|_, _| Box::new(ByteSink::new()))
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

/// One running batched stub engine (two slots) with its session task attached.
struct Engine {
    backend: BasaltBackend,
    dir: PathBuf,
    _guard: KillGuard,
}

impl Engine {
    async fn start(name: &str) -> Self {
        let dir = scratch(name);
        let (backend, inbox) = BasaltBackend::new(stub_bin(), dir.clone(), "engine", None, options(&dir));
        let backend = backend.with_bounds(Bounds {
            ready_s: Duration::from_secs(10),
            quit_s: Duration::from_secs(1),
            term_s: Duration::from_secs(1),
            kill_s: Duration::from_secs(2),
        });
        let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
        let report: SpawnReport = Box::new(move |spawned| {
            let _ = tx.send(spawned);
        });
        let spec =
            LaunchSpec::new("A", "/packs/A.basalt").with_engine_words(["--slots", "2"].map(String::from).to_vec());
        let ready = bounded!(backend.start(&spec, Generation(1), report)).expect("the stub reaches READY");
        let spawned = seen.try_recv().expect("on_spawn ran before start returned");
        let guard = KillGuard::new(spawned.pids[0]);
        let lines: Lines = inbox.try_recv().expect("the Lines were handed out");
        backend
            .spawn_session_with(lines, &ready, REPLICA, sinks(), SilenceBounds::production())
            .expect("the task attaches to the running process");
        Self {
            backend,
            dir,
            _guard: guard,
        }
    }

    async fn generate(&self, cap: u32) -> GenStream {
        bounded!(self.backend.generate(
            Lease {
                replica: REPLICA,
                generation: 1,
            },
            GenRequest::new(Prompt::Tokens(vec![97, 98]), cap)
        ))
        .expect("a lease of the running generation is taken")
    }

    async fn slots(&self) -> Vec<SlotRow> {
        bounded!(self.backend.slots()).expect("the task answers its board")
    }
}

/// `slots()` of an idle engine: one row per slot the READY/INFO opened, nobody in
/// one, the context the INFO named, nothing read yet.
#[tokio::test]
async fn slots_answers_one_row_per_slot() {
    let engine = Engine::start("slots-idle").await;
    let rows = engine.slots().await;
    assert_eq!(rows.len(), 2, "the INFO opened two slots");
    assert!(rows.iter().all(|row| !row.busy), "an idle board is idle: {rows:?}");
    assert!(
        rows.iter().all(|row| row.n_ctx > 0),
        "the slots have a context: {rows:?}"
    );
    assert!(rows.iter().all(|row| row.n_past == 0), "nothing read yet: {rows:?}");
    let ids: Vec<u32> = rows.iter().map(|row| row.id).collect();
    assert_eq!(ids, vec![0, 1], "the rows are the slot numbers");
    let _ = engine.dir;
}

/// `slots()` over a live run: while a request streams, exactly one slot is busy -
/// and when its DONE came, the board is idle again.
#[tokio::test]
async fn slots_reports_the_slot_a_run_holds() {
    let engine = Engine::start("slots-live").await;
    // A long enough stream to catch the board mid-run: 200 tokens at the stub's
    // 0.02 s gap run for seconds.
    let mut stream = engine.generate(200).await;
    match next_event(&mut stream).await {
        Some(GenEvent::Delta(delta)) => assert!(!delta.content.is_empty(), "the run speaks"),
        event => panic!("expected a token, got {event:?}"),
    }
    let mut busy = 0;
    for _ in 0..100 {
        busy = engine.slots().await.iter().filter(|row| row.busy).count();
        if busy == 1 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(busy, 1, "the running request holds one slot");
    let mut end = None;
    for _ in 0..400 {
        match next_event(&mut stream).await {
            Some(GenEvent::Done { .. } | GenEvent::Error(_)) => {
                end = Some(true);
                break;
            }
            Some(_) => {}
            None => {
                end = Some(false);
                break;
            }
        }
    }
    assert!(end.is_some(), "the stream reached its terminal event");
    let idle = engine.slots().await;
    assert!(idle.iter().all(|row| !row.busy), "the DONE freed the slot: {idle:?}");
    let _ = engine.dir;
}

/// `answer_now` on a live request: the trait's soft stop names ONE request, and a
/// [`Lease`] names a replica and a generation only - the request has no name this
/// call could carry - so the honest answer stays `Unsupported` (see the run report;
/// the request's own soft stop is its `GenStream`).
#[tokio::test]
async fn answer_now_names_no_request_and_is_unsupported() {
    let engine = Engine::start("answer-now").await;
    let mut stream = engine.generate(200).await;
    match next_event(&mut stream).await {
        Some(GenEvent::Delta(_)) => {}
        event => panic!("expected a token, got {event:?}"),
    }
    let answer = bounded!(engine.backend.answer_now(Lease {
        replica: REPLICA,
        generation: 1,
    }))
    .expect_err("a Lease names no request to answer now");
    assert!(
        matches!(answer, EngineError::Unsupported(what) if what == "answer_now"),
        "expected Unsupported(answer_now), got {answer:?}"
    );
    let _ = engine.dir;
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
