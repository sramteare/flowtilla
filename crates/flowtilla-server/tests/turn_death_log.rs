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

/// The engine of the case: the lifecycle rides the fake behind it, and
/// `generate` writes one token and then goes away with no `Done`. With
/// `error_with_note`, `generate` instead errors with a death whose note
/// the backend's `death_note` also answers, so the client error already
/// contains the note.
struct Gone {
    inner: Arc<FakeBackend>,
    log_path: Option<PathBuf>,
    error_with_note: bool,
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
        let error_with_note = self.error_with_note;
        std::future::ready({
            let (stream, producer) = channel();
            tokio::spawn(async move {
                if error_with_note {
                    producer.error(EngineError::Died { note: NOTE.to_string() });
                } else {
                    let _ = producer.delta(&Delta {
                        content: "o".to_string(),
                        ..Delta::default()
                    });
                    producer.end();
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
        error_with_note: true,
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
        error_with_note: false,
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
        error_with_note: true,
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
        error_with_note: false,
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
        error_with_note: false,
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
