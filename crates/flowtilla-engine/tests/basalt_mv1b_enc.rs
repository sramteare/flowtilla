//! `MV1b` slice 5: the `ENC`/`ENCV` protocol over the Basalt pipe, end to end on a REAL fake
//! process (`tools/fakes/fake_vision.py`) behind `BasaltBackend` - no prompt, no GPU. Every test
//! starts the vision fake, attaches a session task, and drives the encode API the way slice 6's
//! media pipeline will (`Backend::encode_images` / `encode_video`), asserting the exact reply
//! payloads, the out bytes the engine wrote, the `ENC ERR` -> 400 mapping, the timeout -> retire
//! and the control-line serialization Python's `_encode` defines (process.py:905-965).
//!
//! The fake's reply strings mirror the Python reference's own fakes:
//! * `serve/tests/test_server.py` 1246: `ENC OK 64 8 8 12`, `ENC ERR cannot read the image /x`;
//! * `serve/tests/test_video.py` 185-191: `ENC ERR FFmpeg cannot open the video: ...`,
//!   `ENC OK 3 3 2 12 0.29999999999999999,1.5,2.3999999999999999`;
//! * `serve/tests/test_video.py` 182: the `VIDEO on FFmpeg 8 ...` start line.
//!
//! As in `tests/basalt_la4_gen.rs`, every await sits under [`bounded`] and every started child
//! carries a [`KillGuard`], so a failing assertion still ends it.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::lines::Lines;
use flowtilla_engine::basalt::backend::session_task::{ByteSink, EncodeOutcome, SessionHandle, SinkMaker};
use flowtilla_engine::generate::Lease;
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::process::tree;

/// The bound of every await: the slowest case is a muted encode that runs its whole (shrunk)
/// deadline before the task retires the engine.
const WAIT: Duration = Duration::from_secs(25);

/// The replica every lease of this file names.
const REPLICA: u64 = 7;

/// The generation every lease of this file names (one start per test).
const GEN: u64 = 1;

/// The encode bound a test shrinks to: Python's `ENC_TIMEOUT_S` is 300 s (process.py:903), far
/// too long for a test, so the timeout case runs this short one and the rest run it as their
/// (never-reached) bound.
const SHORT_TIMEOUT: Duration = Duration::from_millis(400);

/// A bound that never fires for the non-timeout cases.
const LONG_TIMEOUT: Duration = Duration::from_secs(20);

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
        .join("../../logs/tmp/basalt_mv1b_enc")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// The vision fake's launcher: a scratch-dir wrapper that runs `tools/fakes/fake_vision.py` with
/// the engine words after `--serve` (the same shape `tests/basalt_la4/engine.sh` uses for the
/// conformance fake).
fn engine_bin(dir: &Path) -> String {
    use std::os::unix::fs::PermissionsExt;
    let fake = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tools/fakes/fake_vision.py")
        .display()
        .to_string();
    let bin = dir.join("run_engine.sh");
    std::fs::write(&bin, format!("#!/bin/sh\nexec python3 \"{fake}\" \"$@\"\n"))
        .expect("the wrapper script writes into the scratch dir");
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).expect("the wrapper script is executable");
    bin.display().to_string()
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

/// The test sink: encode-only tests never run a request, so the maker is never called.
fn sinks() -> SinkMaker {
    Arc::new(|_, _| Box::new(ByteSink::new()))
}

fn spawn_report() -> (std::sync::mpsc::Sender<Spawned>, std::sync::mpsc::Receiver<Spawned>) {
    std::sync::mpsc::channel()
}

fn into_report(tx: std::sync::mpsc::Sender<Spawned>) -> SpawnReport {
    Box::new(move |spawned| {
        let _ = tx.send(spawned);
    })
}

/// The drop guard that ends the child when an assertion below fails (as `tests/basalt_la4_gen.rs`).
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

/// One running vision fake with its session task attached.
struct Engine {
    backend: BasaltBackend,
    dir: PathBuf,
    guard: KillGuard,
}

impl Engine {
    /// Start the vision fake with `mode_words`, hand its [`Lines`] to a session task and attach it.
    /// The fake's stdin is recorded to `<scratch>/stdin.log` for the wire assertions.
    async fn start(name: &str, mode_words: &[&str]) -> Self {
        let (engine, _handle) = Self::start_handle(name, mode_words).await;
        engine
    }

    /// [`Engine::start`] keeping the task's handle: the dropped-waiter and
    /// engine-EOF cases (fix 1) submit through `SessionHandle::encode` itself,
    /// the raw job seam the bridges ride.
    async fn start_handle(name: &str, mode_words: &[&str]) -> (Self, SessionHandle) {
        let dir = scratch(name);
        let bin = engine_bin(&dir);
        let (backend, inbox) = BasaltBackend::new(bin, dir.clone(), "engine", None, options(&dir));
        let (tx, seen) = spawn_report();
        let mut all: Vec<String> = mode_words.iter().map(|word| (*word).to_string()).collect();
        all.extend(["--log".to_string(), dir.join("stdin.log").display().to_string()]);
        let ready = bounded!(backend.start(&spec(&all), Generation(GEN), into_report(tx)))
            .unwrap_or_else(|err| panic!("the vision fake never answered READY: {err:?}"));
        let spawned = seen.try_recv().expect("on_spawn ran before start returned");
        let guard = KillGuard::new(spawned.pids[0]);
        let lines: Lines = inbox.try_recv().expect("the Lines were handed out");
        let handle = backend
            .spawn_session(lines, &ready, REPLICA, sinks())
            .expect("the task attaches to the running process");
        (Self { backend, dir, guard }, handle)
    }

    /// Kill the child now (fix 1's EOF case needs the engine gone under an
    /// in-flight encode - `unload` would end the queues politely).
    fn kill_now(&self) {
        let _ = Command::new("kill").args(["-9", &self.guard.pid.to_string()]).status();
    }

    fn lease() -> Lease {
        Lease {
            replica: REPLICA,
            generation: GEN,
        }
    }

    /// One image job: an input path (the fake never reads it) and the out path it writes.
    fn job(&self, i: usize) -> (PathBuf, PathBuf) {
        (
            self.dir.join(format!("img-{i}.img")),
            self.dir.join(format!("out-{i}.sve")),
        )
    }

    async fn encode_images(&self, count: usize, timeout: Duration) -> Result<Vec<String>, EngineError> {
        let jobs: Vec<(PathBuf, PathBuf)> = (0..count).map(|i| self.job(i)).collect();
        bounded!(self.backend.encode_images(Engine::lease(), &jobs, timeout))
    }

    async fn encode_video(&self, timeout: Duration) -> Result<String, EngineError> {
        bounded!(self.backend.encode_video(
            Engine::lease(),
            &self.dir.join("vid.mp4"),
            &self.dir.join("out-vid.sve"),
            "max_tokens=2048",
            timeout
        ))
    }

    /// The bytes the fake wrote to one out path.
    fn out_bytes(&self, i: usize) -> Vec<u8> {
        std::fs::read(self.job(i).1).unwrap_or_default()
    }

    /// The fake's stdin log (`--log`), one line per stdin line it received.
    fn stdin_log(&self) -> Vec<String> {
        let path = self.dir.join("stdin.log");
        std::fs::read_to_string(path)
            .unwrap_or_default()
            .lines()
            .filter(|line| !line.is_empty())
            .map(str::to_string)
            .collect()
    }
}

/// The happy path: every uncached image in ONE `ENC` line, one `ENC OK <n> <nx> <ny> <ms>` reply
/// per image in order, and the deterministic out bytes the engine wrote to each out path
/// (process.py:905-909, 947, 954).
#[tokio::test]
async fn one_enc_line_answers_one_ok_per_image_and_writes_the_out_bytes() {
    let engine = Engine::start("one_enc", &[]).await;
    let replies = engine
        .encode_images(3, LONG_TIMEOUT)
        .await
        .expect("three images answer");
    assert_eq!(replies, vec!["OK 7 2 2 5"; 3], "one OK payload per image, in order");
    for i in 0..3 {
        assert_eq!(
            engine.out_bytes(i),
            b"sve".to_vec(),
            "the engine wrote the out bytes for image {i}"
        );
    }
    let (img0, out0) = engine.job(0);
    let (img1, out1) = engine.job(1);
    let (img2, out2) = engine.job(2);
    let expected = format!(
        "ENC {} {} {} {} {} {}",
        img0.display(),
        out0.display(),
        img1.display(),
        out1.display(),
        img2.display(),
        out2.display()
    );
    let enc_lines: Vec<String> = engine
        .stdin_log()
        .into_iter()
        .filter(|line| line.starts_with("ENC "))
        .collect();
    assert_eq!(enc_lines.len(), 1, "every uncached image went in ONE ENC line");
    assert_eq!(enc_lines[0], expected, "the one ENC line carries all three pairs");
}

/// The video happy path: one `ENCV` line, its `OK <groups> <nx> <ny> <ms> <times>` payload, and
/// the out bytes (process.py:911-914).
#[tokio::test]
async fn one_encv_line_answers_the_video_rows_and_writes_the_out_bytes() {
    let engine = Engine::start("one_encv", &[]).await;
    let reply = engine.encode_video(LONG_TIMEOUT).await.expect("the video answers");
    assert_eq!(
        reply, "OK 3 3 2 12 0.29999999999999999,1.5,2.3999999999999999",
        "the video reply's payload"
    );
    assert_eq!(
        std::fs::read(engine.dir.join("out-vid.sve")).unwrap_or_default(),
        b"rows",
        "the engine wrote the video's out bytes"
    );
}

/// The `VIDEO on ...` start line is captured at the handshake (process.py:380, ready.rs).
#[tokio::test]
async fn the_video_start_line_is_captured() {
    let engine = Engine::start("video_line", &[]).await;
    assert_eq!(
        engine.backend.video().as_deref(),
        Some("on FFmpeg 8 (libavformat 62.3.100) from /lib/libavformat.so.62"),
        "the adapter kept the engine's VIDEO line"
    );
}

/// `ENC ERR <why>` aborts the batch as the 400 `invalid_request_error` Python raises its
/// `ValueError` as: "the image could not be read: {why}" (process.py:955-956).
#[tokio::test]
async fn an_enc_err_image_is_the_400_refusal() {
    let engine = Engine::start("enc_err", &["--enc-mode", "err"]).await;
    let (img0, _out0) = engine.job(0);
    let err = engine
        .encode_images(1, LONG_TIMEOUT)
        .await
        .expect_err("the engine refuses");
    if let EngineError::Failed { status, kind, message } = &err {
        assert_eq!(status, &Some(400), "a refusal is the client's 400");
        assert_eq!(kind.as_str(), "invalid_request_error", "the OpenAI error type");
        assert_eq!(
            message.as_str(),
            format!("the image could not be read: cannot read the image {}", img0.display()).as_str(),
            "the client text carries the engine's why"
        );
    } else {
        panic!("an ENC ERR is the 400 refusal, got {err:?}");
    }
}

/// A bare `ENC ERR` (no why) reads "the engine refused it" (process.py:956).
#[tokio::test]
async fn a_bare_enc_err_reads_the_engine_refused_it() {
    let engine = Engine::start("enc_refuse", &["--enc-mode", "refuse"]).await;
    let err = engine.encode_video(LONG_TIMEOUT).await.expect_err("the engine refuses");
    if let EngineError::Failed { message, .. } = &err {
        assert_eq!(
            message.as_str(),
            "the video could not be read: the engine refused it",
            "the empty why reads the default"
        );
    } else {
        panic!("an ENC ERR is the refusal, got {err:?}");
    }
}

/// A muted encode runs out its bound: the task retires the engine and the job answers the death
/// (process.py:919-929, 951-953). The engine is killed, so the next request restarts fresh.
#[tokio::test]
async fn a_muted_encode_times_out_and_retires_the_engine() {
    let engine = Engine::start("enc_timeout", &["--enc-mode", "mute"]).await;
    let err = engine
        .encode_images(1, SHORT_TIMEOUT)
        .await
        .expect_err("the muted engine never answers");
    if let EngineError::Died { note } = &err {
        assert!(
            note.contains("the engine did not answer the image command"),
            "the timeout is the encode's death: {note}"
        );
    } else {
        panic!("a timed-out encode is the engine's death, got {err:?}");
    }
    // The retire killed the child: the engine is no longer Running.
    let mut state = engine.backend.state();
    for _ in 0..100 {
        if !matches!(
            state,
            flowtilla_engine::basalt::backend::state::RunState::Running { .. }
        ) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
        state = engine.backend.state();
    }
    assert!(
        !matches!(
            state,
            flowtilla_engine::basalt::backend::state::RunState::Running { .. }
        ),
        "the retired engine is no longer running: {state:?}"
    );
}

/// A control command over an encode in flight answers the retryable `Busy`: Python's batch
/// `_encode` takes the `ctl` lock first, so a `VRAM` beside it is the busy the router retries for
/// (process.py:934-940).
#[tokio::test]
async fn a_vram_command_over_an_encode_in_flight_is_busy() {
    let engine = Arc::new(Engine::start("enc_busy", &["--enc-mode", "mute"]).await);
    // A muted encode with a bound long enough to still be in flight when the VRAM is asked.
    let jobs: Vec<(PathBuf, PathBuf)> = vec![engine.job(0)];
    let lease = Engine::lease();
    let backend = Arc::clone(&engine);
    let encode = tokio::spawn(async move {
        backend
            .backend
            .encode_images(lease, &jobs, Duration::from_secs(1))
            .await
    });
    // Let the encode reach the pipe (enc_pending set) before the VRAM is asked.
    tokio::time::sleep(Duration::from_millis(200)).await;
    let vram = bounded!(engine.backend.vram(Some(100)));
    assert!(
        matches!(vram, Err(EngineError::Busy)),
        "a VRAM over an encode in flight is the busy, got {vram:?}"
    );
    // The encode still runs out its bound and retires the engine.
    let err = bounded!(encode)
        .expect("the encode task joins")
        .expect_err("the mute times out");
    assert!(
        matches!(err, EngineError::Died { .. }),
        "the in-flight encode ends in its death: {err:?}"
    );
}

// --------------------------------------------- fix 1: the retire's alive semantics

/// Fix 1: a queued encode over a RETIRED engine answers the alive refusal at
/// once - the first job's timeout retires the engine (Python's `_retire` sets
/// `ended` BEFORE the kill, P921), and the job still waiting never writes to a
/// dead pipe ("the {what} command failed") nor earns the not-sent text:
/// `_encode` opens with the `alive()` check (P931-932), and the refusal is
/// "the engine is not running".
#[tokio::test]
async fn a_queued_encode_over_a_retired_engine_answers_the_alive_refusal() {
    let engine = Arc::new(Engine::start("enc_queued_retire", &["--enc-mode", "mute"]).await);
    let backend = Arc::clone(&engine);
    let lease = Engine::lease();
    let jobs0 = vec![engine.job(0)];
    let first = tokio::spawn(async move { backend.backend.encode_images(lease, &jobs0, SHORT_TIMEOUT).await });
    // Let the first reach the pipe (enc_pending) before the second arrives.
    tokio::time::sleep(Duration::from_millis(100)).await;
    let backend = Arc::clone(&engine);
    let jobs1 = vec![engine.job(1)];
    let queued = tokio::spawn(async move {
        let at = tokio::time::Instant::now();
        let answer = backend.backend.encode_images(lease, &jobs1, LONG_TIMEOUT).await;
        (at.elapsed(), answer)
    });
    let first_err = bounded!(first)
        .expect("the first task joins")
        .expect_err("the mute times out");
    if let EngineError::Died { note } = &first_err {
        assert!(
            note.contains("the engine did not answer the image command"),
            "the in-flight job ends in its own death: {note}"
        );
    } else {
        panic!("the in-flight encode is the death, got {first_err:?}");
    }
    let (elapsed, second) = bounded!(queued).expect("the queued task joins");
    match second {
        Err(EngineError::Died { note }) => assert_eq!(
            note, "the engine is not running",
            "the queued job answers the alive refusal"
        ),
        other => panic!("the queued encode is the alive refusal, got {other:?}"),
    }
    assert!(
        elapsed < Duration::from_secs(10),
        "the refusal came with the retire, not with the job's own 20 s bound: {elapsed:?}"
    );
}

/// Fix 1: the ENCV timeout names the video - Python's `_encode` texts carry
/// the job's noun ("the {what} command", process.py:951-953), and the mute
/// test's image proves the noun for images; the video's here.
#[tokio::test]
async fn an_encv_timeout_names_the_video() {
    let engine = Engine::start("encv_timeout", &["--enc-mode", "mute"]).await;
    let err = engine
        .encode_video(SHORT_TIMEOUT)
        .await
        .expect_err("the muted engine never answers");
    if let EngineError::Died { note } = &err {
        assert!(
            note.contains("the engine did not answer the video command"),
            "the video timeout names the video: {note}"
        );
    } else {
        panic!("the video timeout is the death, got {err:?}");
    }
}

/// Fix 1: a dropped waiter keeps the pipe clean - the encode job's receiver is
/// gone (the cache's thread died, the caller abandoned) and the task still
/// answers the job when the engine's reply lands (the send fails into nothing,
/// `SessionHandle::encode`'s contract), and the NEXT job is answered as ever.
#[tokio::test]
async fn a_dropped_waiter_keeps_the_pipe_clean() {
    let (engine, handle) = Engine::start_handle("dropped_waiter", &[]).await;
    let (img, out) = engine.job(0);
    let line = format!("ENC {} {}", img.display(), out.display());
    let answered = handle
        .encode(line, "image", 1, SHORT_TIMEOUT)
        .expect("the job reaches the task");
    // The waiter leaves; the job still runs.
    drop(answered);
    // The fake answered by now and the task sent into the void: the pipe stays
    // clean, and the second job - through the same handle - is answered.
    tokio::time::sleep(Duration::from_millis(300)).await;
    let (img2, out2) = engine.job(1);
    let line2 = format!("ENC {} {}", img2.display(), out2.display());
    let answered2 = handle
        .encode(line2, "image", 1, SHORT_TIMEOUT)
        .expect("the second job reaches the task");
    match bounded!(answered2) {
        Ok(EncodeOutcome::Lines(payloads)) => {
            assert_eq!(payloads.len(), 1, "the second job is answered as ever: {payloads:?}");
        }
        other => panic!("the dropped waiter cost the pipe nothing, got {other:?}"),
    }
    engine.backend.unload().await.expect("the engine unloads");
}

/// Fix 1: the in-flight encode over the engine's OWN death (the kill, not the
/// task's retire) answers "the engine ended" - Python's `_encode` over the
/// reader's `None` line (P952-953) - and the EOF retires the engine, so a job
/// submitted after it owes the alive refusal, not a write to the dead pipe.
#[tokio::test]
async fn the_engine_ended_answers_the_in_flight_encode() {
    // The fake sleeps out the delay, so the job is still in flight at the kill.
    let (engine, handle) = Engine::start_handle("engine_ended", &["--enc-mode", "timeout", "--enc-delay", "5"]).await;
    let (img, out) = engine.job(0);
    let line = format!("ENC {} {}", img.display(), out.display());
    let answered = handle
        .encode(line, "image", 1, LONG_TIMEOUT)
        .expect("the job reaches the task");
    tokio::time::sleep(Duration::from_millis(100)).await;
    engine.kill_now();
    match bounded!(answered) {
        Ok(EncodeOutcome::Dead(note)) => assert_eq!(note, "the engine ended"),
        other => panic!("the in-flight job answers the engine's end, got {other:?}"),
    }
}
