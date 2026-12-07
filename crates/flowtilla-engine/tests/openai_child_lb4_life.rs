//! LB4 run (a): the lifecycle of the generic OpenAI-HTTP child backend
//! (`openai_child::backend`) — start, readiness, generation discipline, the
//! death of the child, unload, health and the drop path.
//!
//! Every test runs a real shell child (the process side) against the scripted
//! fake (`tests/fake_openai/fake.rs`, the HTTP side): the fake answers the
//! health probe on the port the launch was given, so readiness, wedging and
//! the loading-after-ready deadline are all driven by fake replies while the
//! pid, its log and its signals are all real. The profiles are test profiles
//! parsed by the one parser (`flowtilla_config::profile::parse_profiles`),
//! never a built-in, and the deadlines come from
//! [`OpenAiChildBackend::with_bounds`] so no test waits for a production
//! bound. No test touches port 8000 or 8013, and every await sits under
//! [`bounded`].

#![allow(clippy::unwrap_used, clippy::expect_used)]

// The shared fake also serves LB2/LB3; like them this binary uses every part of
// it (its recorded replies drive readiness, its data-plane routes prove what
// this run does NOT call), so nothing of it reads as dead code here.
#[path = "fake_openai/fake.rs"]
mod fake;

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use fake::{fixture, sse_steps, start, Resp, Route, Seen, Step};
use flowtilla_config::profile::{parse_profiles, EngineProfile};
use flowtilla_engine::backend::{Backend, Generation, Health, LaunchSpec};
use flowtilla_engine::openai_child::backend::{LifeBounds, OpenAiChildBackend};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::process::stop::StopBounds;
use serde_json::json;

/// The bound of every await in this file: the longest thing a test waits for
/// is a stop ladder of at most 1.5 s or a readiness deadline of 400 ms.
const WAIT: Duration = Duration::from_secs(25);

/// One await under [`WAIT`]: a test that outlives it fails instead of hanging.
macro_rules! bounded {
    ($wait:expr) => {
        tokio::time::timeout(WAIT, $wait)
            .await
            .expect("the test stayed inside its bound")
    };
}

/// A scratch dir of one test under `logs/tmp/` (the task rule: no `/tmp`, no
/// `/dev/null`; `logs/` is git-ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/openai_child_lb4")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// A test profile: `argv` verbatim, the health probe on `/health` with the
/// llama.cpp status pair (503 loading, 200 ready), one env pair that proves
/// the rendering reaches the child, and `signals` as the stop method.
fn profile(name: &str, argv: &[&str], sleep: bool) -> EngineProfile {
    let mut body = json!({
        "name": name,
        "argv": argv,
        "env": [["LB4_MARK", "kept"]],
        "health": {"path": "/health", "loading_status": [503], "ready_status": 200},
        "stop": "signals",
        "caps": {"tools": true, "grammar": false, "logprobs": true, "vision": false,
                 "prompt_cache": false, "multi_card": "one"},
    });
    if sleep {
        body["sleep"] = json!({"sleep_path": "/sleep", "wake_path": "/wake_up"});
    }
    parse_profiles("profiles", &json!([body]))
        .unwrap()
        .remove(name)
        .unwrap()
}

/// A launch of a fake at `port`: the port is the fake's, so the health probe
/// of the shell child answers from the fake.
fn spec(port: u16) -> LaunchSpec {
    LaunchSpec::new("m", "/m/x.gguf").with_port(Some(port))
}

/// Short deadlines: readiness, the readiness poll, one probe, the
/// loading-after-ready deadline and the stop ladder.
fn bounds(ready: Duration, loading_after_ready: Duration, term: Duration, kill: Duration) -> LifeBounds {
    LifeBounds {
        ready,
        poll: Duration::from_millis(20),
        probe: Duration::from_millis(500),
        loading_after_ready,
        stop: StopBounds { quit: None, term, kill },
    }
}

/// The spawn report: the [`Spawned`] it was handed, as a channel the test
/// reads once `start` returns.
fn spawn_report() -> (
    SpawnReportIn,
    std::sync::mpsc::Receiver<flowtilla_engine::backend::Spawned>,
) {
    let (tx, rx) = std::sync::mpsc::channel();
    (SpawnReportIn(tx), rx)
}

struct SpawnReportIn(std::sync::mpsc::Sender<flowtilla_engine::backend::Spawned>);

impl SpawnReportIn {
    fn into_report(self) -> flowtilla_engine::backend::SpawnReport {
        Box::new(move |spawned| {
            let _ = self.0.send(spawned);
        })
    }
}

/// True while `/proc/<pid>` says the process exists. A stopped child that was
/// never reaped would still be there as a zombie, so "gone" means gone.
fn alive(pid: u32) -> bool {
    Path::new(&format!("/proc/{pid}")).exists()
}

/// Waits until `/proc/<pid>` is gone, bounded: false when it never went.
async fn wait_gone(pid: u32) -> bool {
    let proc = PathBuf::from(format!("/proc/{pid}"));
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while proc.exists() {
        if tokio::time::Instant::now() >= deadline {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    true
}

/// Waits until `/proc/<pid>` appears, bounded: false when it never did.
async fn wait_seen(pid: u32) -> bool {
    let proc = PathBuf::from(format!("/proc/{pid}"));
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while !proc.exists() {
        if tokio::time::Instant::now() >= deadline {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    true
}

/// A reply of one status and no body.
fn reply(status: u16) -> Vec<Step> {
    vec![Step::Send(Resp {
        status,
        headers: Vec::new(),
        body: Vec::new(),
    })]
}

/// A reply of one recorded fixture: the shape llama.cpp really answers with
/// (`tests/data/openai_child/README.md`).
fn recorded(rel: &str) -> Vec<Step> {
    vec![Step::Send(fixture(rel))]
}

/// The health route that loads first: the recorded llama.cpp 503 twice, then
/// its recorded 200 for ever — the status pair the profile declares.
fn loading_then_ready() -> Vec<Route> {
    vec![Route::get(
        "/health",
        vec![
            recorded("llama_server/health_loading.resp"),
            recorded("llama_server/health_loading.resp"),
            recorded("llama_server/health_ok.resp"),
        ],
    )]
}

/// The health route that is ready at once and stays ready.
fn ready() -> Vec<Route> {
    vec![Route::get("/health", vec![recorded("llama_server/health_ok.resp")])]
}

/// The health route that never becomes ready.
fn wedged() -> Vec<Route> {
    vec![Route::get(
        "/health",
        vec![recorded("llama_server/health_loading.resp")],
    )]
}

/// One request the fake saw, as one line: every field of the record.
fn seen_line(r: &Seen) -> String {
    format!(
        "{} {}?{} {:?} {}",
        r.method,
        r.path,
        r.query,
        r.headers,
        String::from_utf8_lossy(&r.body)
    )
}

#[tokio::test]
async fn start_reaches_ready_and_reports_the_spawned_tree() {
    let fake = start(loading_then_ready());
    let dir = scratch("start_ready");
    let backend = OpenAiChildBackend::new(
        profile("lb4", &["sh", "-c", "sleep 600"], false),
        dir.clone(),
        "replica",
    )
    .with_bounds(bounds(
        Duration::from_secs(5),
        Duration::from_secs(60),
        Duration::from_millis(500),
        Duration::from_secs(2),
    ));
    let (report, seen) = spawn_report();

    let ready = bounded!(backend.start(&spec(fake.port), Generation(1), report.into_report()))
        .expect("the child reaches ready");
    assert_eq!(ready.slots, 1, "one slot until run (b) reads /slots");
    assert_eq!(ready.max_context, 0, "no context claim until run (b)");
    assert!(ready.info.is_empty());
    let caps = ready.capabilities.expect("the adapter reports its own capabilities");
    assert!(caps.can_unload && caps.tools && caps.logprobs && !caps.can_park && !caps.can_vram && !caps.can_sleep);

    let spawned = seen.try_recv().expect("start reported the spawn");
    assert_eq!(spawned.generation, Generation(1));
    assert_eq!(spawned.pids.first().copied(), Some(spawned.pids[0]));
    assert!(wait_seen(spawned.pids[0]).await, "the reported pid exists");
    assert_eq!(backend.death_note(), None, "a live child has no death note");
    assert_eq!(
        bounded!(backend.health()).expect("health of a live child"),
        Health::Ready
    );
    assert!(
        backend.launch_fingerprint().contains("LB4_MARK=kept"),
        "the rendered env is in the fingerprint"
    );
    assert!(backend.log_path().is_file(), "the child logs under the given dir");

    bounded!(backend.unload()).expect("unload ends the child");
    assert!(wait_gone(spawned.pids[0]).await, "the child is gone after unload");
}

#[tokio::test]
async fn a_child_that_exits_at_once_fails_the_start_with_its_death_note() {
    let fake = start(wedged());
    let dir = scratch("start_exits");
    let backend = OpenAiChildBackend::new(
        profile("lb4", &["sh", "-c", "echo boom >&2; exit 3"], false),
        dir.clone(),
        "replica",
    )
    .with_bounds(bounds(
        Duration::from_secs(10),
        Duration::from_secs(60),
        Duration::from_millis(500),
        Duration::from_secs(2),
    ));
    let (report, seen) = spawn_report();

    let error = bounded!(backend.start(&spec(fake.port), Generation(1), report.into_report()))
        .expect_err("a child that exits at once never becomes ready");
    let EngineError::Start(note) = error else {
        panic!("a start that lost its child is Start, got {error:?}");
    };
    assert!(note.contains("boom"), "the note carries the child's own line: {note}");
    assert!(note.contains("code 3"), "the note carries the exit status: {note}");
    assert_eq!(backend.death_note().as_deref(), Some(note.as_str()));
    assert!(
        seen.try_recv().is_ok(),
        "the spawn was still reported before the child died"
    );
    assert!(matches!(bounded!(backend.health()), Ok(Health::Failed(text)) if text.contains("boom")));
}

#[tokio::test]
async fn a_start_that_never_gets_ready_times_out_and_stops_its_child() {
    let fake = start(wedged());
    let dir = scratch("start_timeout");
    let backend = OpenAiChildBackend::new(
        profile("lb4", &["sh", "-c", "sleep 600"], false),
        dir.clone(),
        "replica",
    )
    .with_bounds(bounds(
        Duration::from_millis(300),
        Duration::from_secs(60),
        Duration::from_millis(500),
        Duration::from_secs(2),
    ));
    let (report, seen) = spawn_report();

    let error = bounded!(backend.start(&spec(fake.port), Generation(1), report.into_report()))
        .expect_err("an engine that never answers ready is not a start");
    assert!(
        matches!(error, EngineError::TimedOut { op, after_s } if op == "start" && after_s == 1),
        "the readiness bound is named with the operation: {error:?}"
    );
    let spawned = seen.try_recv().expect("the child was reported before the deadline");
    assert!(
        wait_gone(spawned.pids[0]).await,
        "the timed-out start stopped its child"
    );
    let exit = bounded!(backend.exited());
    assert_eq!(exit.pid, spawned.pids[0]);
    assert_eq!(exit.generation, Generation(1));
}

#[tokio::test]
async fn a_second_start_while_running_is_refused() {
    let fake = start(ready());
    let dir = scratch("second_start");
    let backend = OpenAiChildBackend::new(
        profile("lb4", &["sh", "-c", "sleep 600"], false),
        dir.clone(),
        "replica",
    )
    .with_bounds(bounds(
        Duration::from_secs(5),
        Duration::from_secs(60),
        Duration::from_millis(500),
        Duration::from_secs(2),
    ));
    let (first, first_seen) = spawn_report();
    let started =
        bounded!(backend.start(&spec(fake.port), Generation(1), first.into_report())).expect("the first start");
    assert_eq!(started.slots, 1);

    let (second, second_seen) = spawn_report();
    let error = bounded!(backend.start(&spec(fake.port), Generation(2), second.into_report()))
        .expect_err("a running backend never spawns a second process");
    let EngineError::Start(text) = error else {
        panic!("a second start is refused as Start, got {error:?}");
    };
    assert!(text.contains("already running"), "{text}");
    assert!(second_seen.try_recv().is_err(), "the refused start spawned nothing");

    let spawned = first_seen.try_recv().expect("one spawn happened");
    assert_eq!(bounded!(backend.unload()), Ok(()));
    assert!(wait_gone(spawned.pids[0]).await);
}

#[tokio::test]
async fn a_reused_generation_is_refused() {
    let fake = start(ready());
    let dir = scratch("generation");
    let backend = OpenAiChildBackend::new(
        profile("lb4", &["sh", "-c", "sleep 600"], false),
        dir.clone(),
        "replica",
    )
    .with_bounds(bounds(
        Duration::from_secs(5),
        Duration::from_secs(60),
        Duration::from_millis(500),
        Duration::from_secs(2),
    ));

    let (first, first_seen) = spawn_report();
    bounded!(backend.start(&spec(fake.port), Generation(7), first.into_report())).expect("generation 7 starts");
    let first_pid = first_seen.try_recv().expect("the spawn was reported").pids[0];
    assert_eq!(bounded!(backend.unload()), Ok(()));
    assert!(wait_gone(first_pid).await, "the first child is gone");

    let (again, again_seen) = spawn_report();
    let error = bounded!(backend.start(&spec(fake.port), Generation(7), again.into_report()))
        .expect_err("a generation is never used twice");
    let EngineError::Start(text) = error else {
        panic!("a reused generation is refused as Start, got {error:?}");
    };
    assert!(text.contains("generation 7 was already used"), "{text}");
    assert!(again_seen.try_recv().is_err(), "the refused generation spawned nothing");

    let (lower, _lower_seen) = spawn_report();
    assert!(
        bounded!(backend.start(&spec(fake.port), Generation(3), lower.into_report()))
            .expect_err("a generation below the last one is refused too")
            .to_string()
            .contains("was already used")
    );

    let (later, later_seen) = spawn_report();
    bounded!(backend.start(&spec(fake.port), Generation(8), later.into_report())).expect("the next generation starts");
    let next_pid = later_seen.try_recv().expect("the new child was reported").pids[0];
    assert_ne!(next_pid, first_pid, "a new generation is a new process");
    assert_eq!(bounded!(backend.unload()), Ok(()));
    assert!(wait_gone(next_pid).await);
}

#[tokio::test]
async fn exited_resolves_when_the_child_is_killed_from_outside() {
    let fake = start(ready());
    let dir = scratch("killed_outside");
    let backend = OpenAiChildBackend::new(
        profile("lb4", &["sh", "-c", "sleep 600"], false),
        dir.clone(),
        "replica",
    )
    .with_bounds(bounds(
        Duration::from_secs(5),
        Duration::from_secs(60),
        Duration::from_millis(500),
        Duration::from_secs(2),
    ));
    let (report, seen) = spawn_report();
    bounded!(backend.start(&spec(fake.port), Generation(4), report.into_report())).expect("the child starts");
    let pid = seen.try_recv().expect("the spawn was reported").pids[0];

    Command::new("kill")
        .args(["-9", &pid.to_string()])
        .status()
        .expect("kill the child from outside");

    let exit = bounded!(backend.exited());
    assert_eq!(exit.pid, pid);
    assert_eq!(exit.generation, Generation(4));
    assert!(
        exit.note.contains("SIGKILL"),
        "the note names the signal: {}",
        exit.note
    );
    assert!(wait_gone(pid).await, "the owner reaped what it owned");
    assert_eq!(backend.death_note(), Some(exit.note));
    assert!(
        matches!(bounded!(backend.health()), Ok(Health::Failed(_))),
        "a dead child is Failed health"
    );
}

#[tokio::test]
async fn unload_stops_the_child_and_leaves_its_death_note() {
    let fake = start(ready());
    let dir = scratch("unload");
    let backend = OpenAiChildBackend::new(
        profile("lb4", &["sh", "-c", "sleep 600"], false),
        dir.clone(),
        "replica",
    )
    .with_bounds(bounds(
        Duration::from_secs(5),
        Duration::from_secs(60),
        Duration::from_millis(500),
        Duration::from_secs(2),
    ));
    let (report, seen) = spawn_report();
    bounded!(backend.start(&spec(fake.port), Generation(2), report.into_report())).expect("the child starts");
    let pid = seen.try_recv().expect("the spawn was reported").pids[0];

    assert_eq!(bounded!(backend.unload()), Ok(()));
    let exit = bounded!(backend.exited());
    assert_eq!(exit.pid, pid, "the exit names the process that was stopped");
    assert!(wait_gone(pid).await, "the child is gone");
    let note = backend.death_note().expect("an ended child leaves a note");
    assert!(note.contains("the engine"), "the note is a death note: {note}");
    // Both endings of the ladder are a success, and nothing to stop is one too.
    assert_eq!(bounded!(backend.unload()), Ok(()), "unloading an ended engine is fine");
    assert_eq!(bounded!(backend.evict()), Ok(()), "evicting an ended engine is fine");
}

#[tokio::test]
async fn evict_stops_a_running_child() {
    let fake = start(ready());
    let dir = scratch("evict");
    let backend = OpenAiChildBackend::new(
        profile("lb4", &["sh", "-c", "sleep 600"], false),
        dir.clone(),
        "replica",
    )
    .with_bounds(bounds(
        Duration::from_secs(5),
        Duration::from_secs(60),
        Duration::from_millis(500),
        Duration::from_secs(2),
    ));
    let (report, seen) = spawn_report();
    bounded!(backend.start(&spec(fake.port), Generation(2), report.into_report())).expect("the child starts");
    let pid = seen.try_recv().expect("the spawn was reported").pids[0];

    assert_eq!(bounded!(backend.evict()), Ok(()));
    assert!(wait_gone(pid).await, "evict ended the process");
    assert!(backend.death_note().is_some());
}

#[tokio::test]
async fn a_child_that_ignores_term_is_killed() {
    let fake = start(ready());
    let dir = scratch("ignore_term");
    // TERM ignored, KILL not: the ladder's last rung is the answer, and the
    // short kill bound is what keeps the test out of the production 20 s.
    let backend = OpenAiChildBackend::new(
        profile("lb4", &["sh", "-c", "trap '' TERM; sleep 600"], false),
        dir.clone(),
        "replica",
    )
    .with_bounds(bounds(
        Duration::from_secs(5),
        Duration::from_secs(60),
        Duration::from_millis(200),
        Duration::from_secs(2),
    ));
    let (report, seen) = spawn_report();
    bounded!(backend.start(&spec(fake.port), Generation(1), report.into_report())).expect("the child starts");
    let pid = seen.try_recv().expect("the spawn was reported").pids[0];

    assert_eq!(bounded!(backend.unload()), Ok(()), "KILL ends what TERM could not");
    let exit = bounded!(backend.exited());
    assert!(exit.note.contains("SIGKILL"), "the ladder reached KILL: {}", exit.note);
    assert!(wait_gone(pid).await);
}

#[tokio::test]
async fn loading_after_ready_fails_only_past_its_bound() {
    // Ready for the first probe (the start's readiness), 503 for ever after:
    // a wedged engine, which answers 503 and not nothing (`SGLang` @ `30fd0df`,
    // srt/entrypoints/http_server.py:772-777).
    let fake = start(vec![Route::get("/health", vec![reply(200), reply(503)])]);
    let dir = scratch("loading_after_ready");
    let short = OpenAiChildBackend::new(profile("lb4", &["sh", "-c", "sleep 600"], false), dir.clone(), "short")
        .with_bounds(bounds(
            Duration::from_secs(5),
            Duration::from_millis(300),
            Duration::from_millis(500),
            Duration::from_secs(2),
        ));
    let (report, seen) = spawn_report();
    bounded!(short.start(&spec(fake.port), Generation(1), report.into_report())).expect("the engine becomes ready");
    let pid = seen.try_recv().expect("the spawn was reported").pids[0];

    // Inside the bound: still only loading.
    let early = bounded!(short.health()).expect("health of a live child");
    assert_eq!(early, Health::Loading, "a 503 right after ready is loading");

    // Past the bound: the same 503s mean a wedged engine.
    let mut failed = None;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while tokio::time::Instant::now() < deadline {
        if let Ok(Health::Failed(text)) = bounded!(short.health()) {
            failed = Some(text);
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let text = failed.expect("a ready engine that stops answering ready is failed");
    assert!(text.contains("not ready for"), "{text}");
    assert_eq!(bounded!(short.unload()), Ok(()));
    assert!(wait_gone(pid).await);

    // A fresh fake with the same one-ready-then-wedged script, and a loading
    // bound this test never reaches: loading only.
    let other_fake = start(vec![Route::get("/health", vec![reply(200), reply(503)])]);
    let never = OpenAiChildBackend::new(profile("lb4", &["sh", "-c", "sleep 600"], false), dir.clone(), "long")
        .with_bounds(bounds(
            Duration::from_secs(5),
            Duration::from_secs(600),
            Duration::from_millis(500),
            Duration::from_secs(2),
        ));
    let (report, seen) = spawn_report();
    bounded!(never.start(&spec(other_fake.port), Generation(1), report.into_report()))
        .expect("the engine becomes ready");
    let other = seen.try_recv().expect("the spawn was reported").pids[0];
    for _ in 0..4 {
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(
            bounded!(never.health()).expect("health of a live child"),
            Health::Loading
        );
    }
    assert_eq!(bounded!(never.unload()), Ok(()));
    assert!(wait_gone(other).await);
}

#[tokio::test]
async fn a_start_that_never_becomes_ready_leaves_the_state_not_running() {
    // The timed-out start ended its child, so the backend is free again: the
    // next generation starts a fresh process instead of refusing. The retry
    // gets a fake of its own, because a fake repeats its LAST answer for ever
    // and the first one is wedged.
    let fake = start(wedged());
    let dir = scratch("retry_after_timeout");
    let backend = OpenAiChildBackend::new(
        profile("lb4", &["sh", "-c", "sleep 600"], false),
        dir.clone(),
        "replica",
    )
    .with_bounds(bounds(
        Duration::from_millis(300),
        Duration::from_secs(60),
        Duration::from_millis(500),
        Duration::from_secs(2),
    ));
    let (first, first_seen) = spawn_report();
    assert!(matches!(
        bounded!(backend.start(&spec(fake.port), Generation(1), first.into_report())),
        Err(EngineError::TimedOut { .. })
    ));
    let dead = first_seen.try_recv().expect("the first child was reported").pids[0];
    assert!(wait_gone(dead).await);

    let second = start(ready());
    let (again, again_seen) = spawn_report();
    bounded!(backend.start(&spec(second.port), Generation(2), again.into_report())).expect("the retry starts");
    let live = again_seen.try_recv().expect("the retry was reported").pids[0];
    assert_eq!(bounded!(backend.unload()), Ok(()));
    assert!(wait_gone(live).await);
}

#[tokio::test]
async fn dropping_the_backend_stops_its_child() {
    let fake = start(ready());
    let dir = scratch("drop");
    let backend = OpenAiChildBackend::new(
        profile("lb4", &["sh", "-c", "sleep 600"], false),
        dir.clone(),
        "replica",
    )
    .with_bounds(bounds(
        Duration::from_secs(5),
        Duration::from_secs(60),
        Duration::from_millis(500),
        Duration::from_secs(2),
    ));
    let (report, seen) = spawn_report();
    bounded!(backend.start(&spec(fake.port), Generation(9), report.into_report())).expect("the child starts");
    let pid = seen.try_recv().expect("the spawn was reported").pids[0];
    assert!(alive(pid), "the child runs while its backend does");

    drop(backend);
    assert!(wait_gone(pid).await, "no child outlives its owner");
}

#[tokio::test]
async fn a_health_probe_that_stalls_or_hangs_up_keeps_the_child() {
    // A probe that gets nothing is "not answering yet", never a failure: the
    // connection stalls past the probe bound, then the engine hangs up, and
    // only then does it answer ready. The startup deadline, not the probe, is
    // what ends a readiness that never comes (`probe::health`).
    let fake = start(vec![Route::get(
        "/health",
        vec![
            vec![Step::Stall(Duration::from_millis(900))],
            vec![Step::Close],
            recorded("llama_server/health_ok.resp"),
        ],
    )]);
    let dir = scratch("probe_stalls");
    let backend = OpenAiChildBackend::new(
        profile("lb4", &["sh", "-c", "sleep 600"], false),
        dir.clone(),
        "replica",
    )
    .with_bounds(LifeBounds {
        ready: Duration::from_secs(10),
        poll: Duration::from_millis(20),
        probe: Duration::from_millis(200),
        loading_after_ready: Duration::from_secs(60),
        stop: StopBounds {
            quit: None,
            term: Duration::from_millis(500),
            kill: Duration::from_secs(2),
        },
    });
    let (report, seen) = spawn_report();
    bounded!(backend.start(&spec(fake.port), Generation(1), report.into_report()))
        .expect("a stalling engine still gets ready");
    let pid = seen.try_recv().expect("the spawn was reported").pids[0];
    assert!(alive(pid), "the stalls cost the engine nothing");
    assert_eq!(
        bounded!(backend.health()).expect("health of a live child"),
        Health::Ready
    );
    let calls = fake.requests();
    assert!(calls.len() >= 3, "the readiness poll kept going: {} calls", calls.len());
    assert!(
        calls.iter().all(|r| seen_line(r).starts_with("GET /health")),
        "{:?}",
        calls.iter().map(seen_line).collect::<Vec<_>>()
    );
    assert_eq!(bounded!(backend.unload()), Ok(()));
    assert!(wait_gone(pid).await);
}

#[tokio::test]
async fn the_lifecycle_never_touches_the_data_plane() {
    // Run (a) is the process only: the engine's generation, slots, metrics and
    // checkpoint calls are run (b)'s, so a lifecycle run must leave every
    // route but its own health probe untouched.
    let stream = fixture("llama_server/chat_stream_ok.sse");
    let fake = start(vec![
        Route::get("/health", vec![recorded("llama_server/health_ok.resp")]),
        Route::post("/v1/chat/completions", vec![sse_steps(&stream)]),
        Route::post("/sleep", vec![reply(200)]),
    ]);
    let dir = scratch("data_plane");
    let backend = OpenAiChildBackend::new(profile("lb4", &["sh", "-c", "sleep 600"], true), dir.clone(), "replica")
        .with_bounds(bounds(
            Duration::from_secs(5),
            Duration::from_secs(60),
            Duration::from_millis(500),
            Duration::from_secs(2),
        ));
    let (report, seen) = spawn_report();
    bounded!(backend.start(&spec(fake.port), Generation(1), report.into_report())).expect("the child starts");
    let pid = seen.try_recv().expect("the spawn was reported").pids[0];
    assert_eq!(
        bounded!(backend.health()).expect("health of a live child"),
        Health::Ready
    );
    assert_eq!(bounded!(backend.unload()), Ok(()));
    assert!(wait_gone(pid).await);

    let seen = fake.requests();
    assert!(!seen.is_empty(), "the health probe was called");
    for row in &seen {
        assert_eq!(
            (row.method.as_str(), row.path.as_str(), row.query.as_str()),
            ("GET", "/health", ""),
            "the lifecycle asked nothing but readiness: {}",
            seen_line(row)
        );
        assert!(
            row.body.is_empty(),
            "a health probe carries no body: {}",
            seen_line(row)
        );
    }
}

#[tokio::test]
async fn fingerprint_weights_and_capabilities_report_the_launch() {
    let fake = start(ready());
    let dir = scratch("fingerprint");
    let weights = dir.join("x.gguf");
    std::fs::write(&weights, vec![7u8; 1234]).expect("the weights file writes");
    let backend = OpenAiChildBackend::new(profile("lb4", &["sh", "-c", "sleep 600"], true), dir.clone(), "replica")
        .with_bounds(bounds(
            Duration::from_secs(5),
            Duration::from_secs(60),
            Duration::from_millis(500),
            Duration::from_secs(2),
        ));

    assert_eq!(backend.weights_bytes(), None, "no weights are known before a start");
    let before = backend.launch_fingerprint();
    assert!(before.contains("lb4") && before.contains("never started"), "{before}");
    let caps = backend.capabilities();
    assert!(
        caps.can_unload && caps.can_sleep,
        "signals end it, and the profile has a sleep"
    );
    assert!(!caps.can_park && !caps.can_vram, "run (a) neither parks nor reserves");
    assert!(
        caps.tools && caps.logprobs && !caps.vision,
        "the profile's caps, verbatim"
    );

    let (report, seen) = spawn_report();
    let mut launch = spec(fake.port);
    launch.model_path = weights.to_string_lossy().into_owned();
    bounded!(backend.start(&launch, Generation(1), report.into_report())).expect("the child starts");
    let pid = seen.try_recv().expect("the spawn was reported").pids[0];

    assert_eq!(backend.weights_bytes(), Some(1234), "the launch named the file");
    let after = backend.launch_fingerprint();
    assert!(
        after.contains("sh -c sleep 600") || after.contains("sleep 600"),
        "{after}"
    );
    assert!(after.contains("LB4_MARK=kept"), "{after}");
    assert!(after.contains("cwd inherited"), "the profile names no cwd: {after}");
    assert_ne!(before, after, "a start replaces the never-started fingerprint");
    assert_eq!(after, backend.launch_fingerprint(), "and it is stable");

    assert_eq!(bounded!(backend.unload()), Ok(()));
    assert!(wait_gone(pid).await);
    assert_eq!(backend.launch_fingerprint(), after, "it survives the child's end");
}

#[tokio::test]
async fn an_engine_that_answers_a_wrong_status_is_failed_health() {
    // A status that is neither ready nor loading is a broken engine: the
    // probe says so and the backend passes it on rather than waiting.
    let fake = start(vec![Route::get("/health", vec![reply(200), reply(500)])]);
    let dir = scratch("wrong_status");
    let backend = OpenAiChildBackend::new(
        profile("lb4", &["sh", "-c", "sleep 600"], false),
        dir.clone(),
        "replica",
    )
    .with_bounds(bounds(
        Duration::from_secs(5),
        Duration::from_secs(600),
        Duration::from_millis(500),
        Duration::from_secs(2),
    ));
    let (report, seen) = spawn_report();
    bounded!(backend.start(&spec(fake.port), Generation(1), report.into_report())).expect("the engine becomes ready");
    let pid = seen.try_recv().expect("the spawn was reported").pids[0];

    let health = bounded!(backend.health()).expect("a live child answers health");
    let Health::Failed(text) = health else {
        panic!("a 500 on the health path is a failed engine, got {health:?}");
    };
    assert!(text.contains("500"), "{text}");
    assert_eq!(bounded!(backend.unload()), Ok(()));
    assert!(wait_gone(pid).await);
}

#[tokio::test]
async fn a_reserved_port_and_a_bad_generation_are_refused_before_any_spawn() {
    let dir = scratch("reserved_port");
    let backend = OpenAiChildBackend::new(
        profile("lb4", &["sh", "-c", "sleep 600"], false),
        dir.clone(),
        "replica",
    )
    .with_bounds(bounds(
        Duration::from_secs(5),
        Duration::from_secs(60),
        Duration::from_millis(500),
        Duration::from_secs(2),
    ));
    let (report, seen) = spawn_report();
    let error = bounded!(backend.start(&spec(8000), Generation(1), report.into_report()))
        .expect_err("8000 is the router's own port");
    let EngineError::Start(text) = error else {
        panic!("a reserved port is refused as Start, got {error:?}");
    };
    assert!(text.contains("8000"), "{text}");
    assert!(seen.try_recv().is_err(), "a refused port spawned nothing");
    assert_eq!(
        bounded!(backend.health()).expect("nothing was started"),
        Health::Failed("not running".to_string())
    );

    let (zero, zero_seen) = spawn_report();
    let fake = start(ready());
    let error = bounded!(backend.start(&spec(fake.port), Generation(0), zero.into_report()))
        .expect_err("generation 0 is not a router generation");
    assert!(error.to_string().contains("was already used"), "{error}");
    assert!(zero_seen.try_recv().is_err());
}

#[tokio::test]
async fn slots_metrics_generate_and_sleep_stay_run_b() {
    let fake = start(ready());
    let dir = scratch("run_b_stubs");
    let backend = OpenAiChildBackend::new(profile("lb4", &["sh", "-c", "sleep 600"], true), dir.clone(), "replica")
        .with_bounds(bounds(
            Duration::from_secs(5),
            Duration::from_secs(60),
            Duration::from_millis(500),
            Duration::from_secs(2),
        ));
    let (report, seen) = spawn_report();
    bounded!(backend.start(&spec(fake.port), Generation(1), report.into_report())).expect("the child starts");
    let pid = seen.try_recv().expect("the spawn was reported").pids[0];

    assert!(matches!(bounded!(backend.slots()), Err(EngineError::Unsupported(op)) if op == "slots"));
    assert!(matches!(bounded!(backend.metrics()), Err(EngineError::Unsupported(op)) if op == "metrics"));
    assert!(matches!(bounded!(backend.sleep(Box::new(|_| true))), Err(EngineError::Unsupported(op)) if op == "sleep"));
    assert!(
        matches!(bounded!(backend.wake_from_sleep()), Err(EngineError::Unsupported(op)) if op == "wake_from_sleep")
    );
    assert!(matches!(bounded!(backend.park(Box::new(|_| true))), Err(EngineError::Unsupported(op)) if op == "park"));
    assert!(matches!(bounded!(backend.wake(&[])), Err(EngineError::Unsupported(op)) if op == "wake"));
    assert_eq!(bounded!(backend.unload()), Ok(()));
    assert!(wait_gone(pid).await);
}
