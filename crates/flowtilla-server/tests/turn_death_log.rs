//! The mid-request death line: a collected request whose engine goes
//! away mid-request answers 503 with the restart hint, and the server
//! says why - the error, the engine's death note and the log path - as
//! Python's `serve/service_load.py::ServiceLoad._say_died` does. The
//! rig is `tests/turn_ld0b_died_hint.rs`'s: a scripted engine over
//! `FakeBackend` whose process goes away after one token.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::future::Future;
use std::path::PathBuf;
use std::sync::Arc;

use axum::body::to_bytes;
use axum::response::Response;
use flowtilla_engine::backend::{
    Backend, Exit, Generation as EngineGeneration, LaunchSpec, ParkCheck, ParkOutcome, Ready, SpawnReport,
};
use flowtilla_engine::capabilities::Capabilities;
use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::generate::{channel, Delta, GenRequest, GenStream, Lease as EngineLease};
use flowtilla_engine::outcome::{EngineError, EngineResult};
use flowtilla_router::api::ReplicaBackend;
use flowtilla_server::testing::TestServer;
use serde_json::{json, Value};

/// The model every case names: the one a single-model server serves.
const MODEL: &str = "basalt";

/// The death note the engine's backend answers with.
const NOTE: &str = "the engine was killed by SIGKILL, last log line: basalt: out of memory";

/// The sentence a cut reply is answered with (`turn::LOST_REPLY`).
const LOST: &str = "the engine ended the reply without reporting its end";

/// A `tracing_subscriber::fmt` writer into a shared buffer, so the
/// test reads the server's lines back (the `metrics_tm10_live.rs`
/// pattern).
#[derive(Clone)]
struct Capture(std::sync::mpsc::SyncSender<Vec<u8>>);

impl std::io::Write for Capture {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0
            .try_send(buf.to_vec())
            .map_err(|_| std::io::Error::other("the capture channel is full or closed"))?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl tracing_subscriber::fmt::MakeWriter<'_> for Capture {
    type Writer = Capture;

    fn make_writer(&self) -> Capture {
        self.clone()
    }
}

/// The capture subscriber installed as this thread's default, and the
/// channel that reads the lines back. The guard must outlive the test.
fn capture() -> (tracing::subscriber::DefaultGuard, std::sync::mpsc::Receiver<Vec<u8>>) {
    let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(4096);
    let subscriber = tracing_subscriber::fmt()
        .json()
        .with_ansi(false)
        .with_writer(Capture(tx))
        .finish();
    let guard = tracing::subscriber::set_default(subscriber);
    (guard, rx)
}

/// The captured messages, in order, each as its JSON `fields.message`.
fn captured_messages(rx: &std::sync::mpsc::Receiver<Vec<u8>>) -> Vec<String> {
    let mut text = String::new();
    while let Ok(buf) = rx.try_recv() {
        text.push_str(&String::from_utf8_lossy(&buf));
    }
    text.lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .filter_map(|event| event["fields"]["message"].as_str().map(str::to_string))
        .collect()
}

/// How a `generate` ends: a cut reply with no `Done`, a death whose note
/// the backend's `death_note` also answers (so the client error already
/// contains the note), the same death after one token, or a live engine's
/// failure after one token.
#[derive(Clone, Copy)]
enum GoneMode {
    Lost,
    DiedWithNote,
    DiedMidReply,
    NonDeathMidReply,
}

/// The engine of the case: the lifecycle rides the fake behind it, and
/// `generate` writes one token and then goes away with no `Done`, unless
/// its [`GoneMode`] says otherwise.
struct Gone {
    inner: Arc<FakeBackend>,
    log_path: Option<PathBuf>,
    mode: GoneMode,
}

impl Backend for Gone {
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
        let mode = self.mode;
        std::future::ready({
            let (stream, producer) = channel();
            tokio::spawn(async move {
                match mode {
                    GoneMode::DiedWithNote => {
                        producer.error(EngineError::Died { note: NOTE.to_string() });
                    }
                    GoneMode::Lost => {
                        let _ = producer.delta(&Delta {
                            content: "o".to_string(),
                            ..Delta::default()
                        });
                        producer.end();
                    }
                    GoneMode::DiedMidReply => {
                        let _ = producer.delta(&Delta {
                            content: "o".to_string(),
                            ..Delta::default()
                        });
                        producer.error(EngineError::Died { note: NOTE.to_string() });
                    }
                    GoneMode::NonDeathMidReply => {
                        let _ = producer.delta(&Delta {
                            content: "o".to_string(),
                            ..Delta::default()
                        });
                        producer.error(EngineError::Failed {
                            status: Some(500),
                            kind: "server_error".to_string(),
                            message: "the engine failed the request".to_string(),
                        });
                    }
                }
            });
            Ok(stream)
        })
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

    fn log_path(&self) -> Option<PathBuf> {
        self.log_path.clone()
    }
}

/// An error that already contains the note still gets the restart
/// suffix: only the `: {note}` part is dropped.
#[tokio::test]
async fn a_mid_request_death_with_the_note_in_the_error_still_logs_the_suffix() {
    let (_guard, buffer) = capture();
    let engine = Arc::new(Gone {
        inner: Arc::new(FakeBackend::builder(MODEL).death_note(NOTE).build()),
        log_path: None,
        mode: GoneMode::DiedWithNote,
    });
    let server = TestServer::start(&[MODEL], vec![engine as Arc<dyn ReplicaBackend>])
        .await
        .expect("the server starts");
    server.raise().await.expect("the engines start");

    let request = server.build_post(
        "/v1/chat/completions",
        json!({"model": MODEL, "messages": [{"role": "user", "content": "Hi"}]})
            .to_string()
            .into_bytes(),
        &[],
    );
    let answer: Response = server.response(request).await;
    assert_eq!(answer.status().as_u16(), 503, "a died error is not a 200");

    let death_lines: Vec<String> = captured_messages(&buffer)
        .into_iter()
        .filter(|line| line.contains(NOTE))
        .collect();
    assert_eq!(
        death_lines.len(),
        1,
        "one death line for the one death: {death_lines:?}"
    );
    assert_eq!(
        death_lines[0],
        format!("[server] warning: {NOTE}; the next request restarts it (the next request restarts it)"),
        "the suffix is printed even though the error already carries the note"
    );
}

/// A collected request whose engine dies mid-request logs the death
/// line with the error and the note, and still answers 503 with the
/// restart hint.
#[tokio::test]
async fn a_mid_request_death_logs_the_error_and_the_note() {
    let (_guard, buffer) = capture();
    let log_path = PathBuf::from("/logs/basalt.log");
    let engine = Arc::new(Gone {
        inner: Arc::new(FakeBackend::builder(MODEL).death_note(NOTE).build()),
        log_path: Some(log_path.clone()),
        mode: GoneMode::Lost,
    });
    let server = TestServer::start(&[MODEL], vec![engine as Arc<dyn ReplicaBackend>])
        .await
        .expect("the server starts");
    server.raise().await.expect("the engines start");

    let request = server.build_post(
        "/v1/chat/completions",
        json!({"model": MODEL, "messages": [{"role": "user", "content": "Hi"}]})
            .to_string()
            .into_bytes(),
        &[],
    );
    let answer: Response = server.response(request).await;
    assert_eq!(answer.status().as_u16(), 503, "a cut reply is not a 200");
    let bytes = to_bytes(answer.into_body(), 1 << 20).await.expect("the body reads");
    assert!(
        String::from_utf8_lossy(&bytes).contains("; the next request restarts it"),
        "the client still gets the restart hint: {}",
        String::from_utf8_lossy(&bytes)
    );

    let death_lines: Vec<String> = captured_messages(&buffer)
        .into_iter()
        .filter(|line| line.contains(NOTE))
        .collect();
    assert_eq!(
        death_lines.len(),
        1,
        "one death line for the one death: {death_lines:?}"
    );
    assert_eq!(
        death_lines[0],
        format!(
            "[server] warning: {LOST}; the next request restarts it: {NOTE} (the next request restarts it, log {})",
            log_path.display()
        ),
        "the mid-request line is exact: prefix, error, note and log path"
    );
}

/// The contains-note case with a known log path: the suffix still
/// carries `, log {path}` inside the parentheses.
#[tokio::test]
async fn a_mid_request_death_with_the_note_in_the_error_and_a_log_path() {
    let (_guard, buffer) = capture();
    let log_path = PathBuf::from("/logs/basalt.log");
    let engine = Arc::new(Gone {
        inner: Arc::new(FakeBackend::builder(MODEL).death_note(NOTE).build()),
        log_path: Some(log_path.clone()),
        mode: GoneMode::DiedWithNote,
    });
    let server = TestServer::start(&[MODEL], vec![engine as Arc<dyn ReplicaBackend>])
        .await
        .expect("the server starts");
    server.raise().await.expect("the engines start");

    let request = server.build_post(
        "/v1/chat/completions",
        json!({"model": MODEL, "messages": [{"role": "user", "content": "Hi"}]})
            .to_string()
            .into_bytes(),
        &[],
    );
    let answer: Response = server.response(request).await;
    assert_eq!(answer.status().as_u16(), 503, "a died error is not a 200");

    let death_lines: Vec<String> = captured_messages(&buffer)
        .into_iter()
        .filter(|line| line.contains(NOTE))
        .collect();
    assert_eq!(death_lines.len(), 1, "one death line: {death_lines:?}");
    assert_eq!(
        death_lines[0],
        format!(
            "[server] warning: {NOTE}; the next request restarts it (the next request restarts it, log {})",
            log_path.display()
        ),
        "the suffix and the log path are printed inside the parentheses"
    );
}

/// A mid-request death with no death note still logs the restart suffix,
/// with no note part: Python's `_say_died` prints it either way.
#[tokio::test]
async fn a_mid_request_death_with_no_death_note_still_logs_the_suffix() {
    let (_guard, buffer) = capture();
    let engine = Arc::new(Gone {
        inner: Arc::new(FakeBackend::builder(MODEL).build()),
        log_path: None,
        mode: GoneMode::Lost,
    });
    let server = TestServer::start(&[MODEL], vec![engine as Arc<dyn ReplicaBackend>])
        .await
        .expect("the server starts");
    server.raise().await.expect("the engines start");

    let request = server.build_post(
        "/v1/chat/completions",
        json!({"model": MODEL, "messages": [{"role": "user", "content": "Hi"}]})
            .to_string()
            .into_bytes(),
        &[],
    );
    let answer: Response = server.response(request).await;
    assert_eq!(answer.status().as_u16(), 503, "a cut reply is not a 200");

    let death_lines: Vec<String> = captured_messages(&buffer)
        .into_iter()
        .filter(|line| line.starts_with(&format!("[server] warning: {LOST}")))
        .collect();
    assert_eq!(death_lines.len(), 1, "one death line: {death_lines:?}");
    assert_eq!(
        death_lines[0],
        format!("[server] warning: {LOST}; the next request restarts it (the next request restarts it)"),
        "the suffix is printed with no note part"
    );
}

/// The non-contains case with no known log path: the line omits
/// `, log {path}` entirely.
#[tokio::test]
async fn a_mid_request_death_without_a_log_path_omits_it() {
    let (_guard, buffer) = capture();
    let engine = Arc::new(Gone {
        inner: Arc::new(FakeBackend::builder(MODEL).death_note(NOTE).build()),
        log_path: None,
        mode: GoneMode::Lost,
    });
    let server = TestServer::start(&[MODEL], vec![engine as Arc<dyn ReplicaBackend>])
        .await
        .expect("the server starts");
    server.raise().await.expect("the engines start");

    let request = server.build_post(
        "/v1/chat/completions",
        json!({"model": MODEL, "messages": [{"role": "user", "content": "Hi"}]})
            .to_string()
            .into_bytes(),
        &[],
    );
    let answer: Response = server.response(request).await;
    assert_eq!(answer.status().as_u16(), 503, "a cut reply is not a 200");

    let death_lines: Vec<String> = captured_messages(&buffer)
        .into_iter()
        .filter(|line| line.contains(NOTE))
        .collect();
    assert_eq!(death_lines.len(), 1, "one death line: {death_lines:?}");
    assert_eq!(
        death_lines[0],
        format!("[server] warning: {LOST}; the next request restarts it: {NOTE} (the next request restarts it)"),
        "no log path is named when none is known"
    );
}

/// A streamed request whose engine dies after one token logs the
/// death line exactly once, before its error frame.
#[tokio::test]
async fn a_streamed_mid_reply_death_logs_the_death_line_once() {
    let (_guard, buffer) = capture();
    let log_path = PathBuf::from("/logs/basalt.log");
    let engine = Arc::new(Gone {
        inner: Arc::new(FakeBackend::builder(MODEL).death_note(NOTE).build()),
        log_path: Some(log_path.clone()),
        mode: GoneMode::DiedMidReply,
    });
    let server = TestServer::start(&[MODEL], vec![engine as Arc<dyn ReplicaBackend>])
        .await
        .expect("the server starts");
    server.raise().await.expect("the engines start");

    let request = server.build_post(
        "/v1/chat/completions",
        json!({"model": MODEL, "messages": [{"role": "user", "content": "Hi"}], "stream": true})
            .to_string()
            .into_bytes(),
        &[],
    );
    let answer: Response = server.response(request).await;
    assert_eq!(answer.status().as_u16(), 200, "a stream opens before the death");
    let bytes = to_bytes(answer.into_body(), 1 << 20).await.expect("the stream reads");
    assert!(
        String::from_utf8_lossy(&bytes).contains("the next request restarts it"),
        "the stream carries the death frame: {}",
        String::from_utf8_lossy(&bytes)
    );

    let death_lines: Vec<String> = captured_messages(&buffer)
        .into_iter()
        .filter(|line| line.contains(NOTE))
        .collect();
    assert_eq!(
        death_lines.len(),
        1,
        "one death line for the one death: {death_lines:?}"
    );
    assert_eq!(
        death_lines[0],
        format!(
            "[server] warning: {NOTE}; the next request restarts it (the next request restarts it, log {})",
            log_path.display()
        ),
        "the streamed death line is exact: prefix, error, suffix and log path"
    );
}

/// A streamed request that ends with no event at all is a lost reply,
/// a death as the collected `Read::Lost` is, and logs the same line.
#[tokio::test]
async fn a_streamed_lost_reply_logs_the_death_line_once() {
    let (_guard, buffer) = capture();
    let log_path = PathBuf::from("/logs/basalt.log");
    let engine = Arc::new(Gone {
        inner: Arc::new(FakeBackend::builder(MODEL).death_note(NOTE).build()),
        log_path: Some(log_path.clone()),
        mode: GoneMode::Lost,
    });
    let server = TestServer::start(&[MODEL], vec![engine as Arc<dyn ReplicaBackend>])
        .await
        .expect("the server starts");
    server.raise().await.expect("the engines start");

    let request = server.build_post(
        "/v1/chat/completions",
        json!({"model": MODEL, "messages": [{"role": "user", "content": "Hi"}], "stream": true})
            .to_string()
            .into_bytes(),
        &[],
    );
    let answer: Response = server.response(request).await;
    assert_eq!(answer.status().as_u16(), 200, "a stream opens before the reply is lost");
    let _ = to_bytes(answer.into_body(), 1 << 20).await.expect("the stream reads");

    let death_lines: Vec<String> = captured_messages(&buffer)
        .into_iter()
        .filter(|line| line.contains(NOTE))
        .collect();
    assert_eq!(
        death_lines.len(),
        1,
        "one death line for the one lost reply: {death_lines:?}"
    );
    assert_eq!(
        death_lines[0],
        format!(
            "[server] warning: {LOST}; the next request restarts it: {NOTE} (the next request restarts it, log {})",
            log_path.display()
        ),
        "the streamed lost-reply line matches the collected one"
    );
}

/// A streamed request cut by a live engine's failure, not a death,
/// logs no death line.
#[tokio::test]
async fn a_streamed_non_death_error_logs_no_death_line() {
    let (_guard, buffer) = capture();
    let engine = Arc::new(Gone {
        inner: Arc::new(FakeBackend::builder(MODEL).death_note(NOTE).build()),
        log_path: None,
        mode: GoneMode::NonDeathMidReply,
    });
    let server = TestServer::start(&[MODEL], vec![engine as Arc<dyn ReplicaBackend>])
        .await
        .expect("the server starts");
    server.raise().await.expect("the engines start");

    let request = server.build_post(
        "/v1/chat/completions",
        json!({"model": MODEL, "messages": [{"role": "user", "content": "Hi"}], "stream": true})
            .to_string()
            .into_bytes(),
        &[],
    );
    let answer: Response = server.response(request).await;
    assert_eq!(answer.status().as_u16(), 200, "a stream opens before the failure");
    let bytes = to_bytes(answer.into_body(), 1 << 20).await.expect("the stream reads");
    assert!(
        String::from_utf8_lossy(&bytes).contains("the engine failed the request"),
        "the stream carries the failure frame: {}",
        String::from_utf8_lossy(&bytes)
    );

    let warnings: Vec<String> = captured_messages(&buffer)
        .into_iter()
        .filter(|line| line.starts_with("[server] warning:"))
        .collect();
    assert_eq!(
        warnings,
        Vec::<String>::new(),
        "a non-death error logs no death line: {warnings:?}"
    );
}
