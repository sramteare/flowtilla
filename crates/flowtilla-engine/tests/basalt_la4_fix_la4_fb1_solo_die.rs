//! LA4 fb1 F1 + F2 (logs/briefs/la4-fix-b1-session-life.md): the life of a queued
//! request when the engine dies. Python's `generate` refuses a request whose
//! engine is not alive with the not-sent `EngineDied` (basalt @ 0db0a4faa,
//! serve/engine/process.py P2020,2024), and the reader's `finally` marks the
//! engine ended (`self.ended = True`, P577) so the next `generate` sees it. So
//! when a solo engine dies with a request queued behind the running one: the
//! queued request must NOT be started on the dead engine (F1 - `pump_solo` must
//! leave it) and, at the loop's exit, whatever still waits - the queued solo
//! request, or a request still buffered on the request channel (F2) - ends with
//! the not-sent `Died`, never silent.
//!
//! Every await under [`bounded`], every child under a [`KillGuard`].

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::lines::Lines;
use flowtilla_engine::basalt::backend::session_task::{ByteSink, SilenceBounds, SinkMaker};
use flowtilla_engine::generate::{GenEvent, GenRequest, GenStream, Lease, Prompt};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::process::tree;

const WAIT: Duration = Duration::from_secs(25);
const REPLICA: u64 = 7;

macro_rules! bounded {
    ($wait:expr) => {
        tokio::time::timeout(WAIT, $wait)
            .await
            .expect("the test stayed inside its bound")
    };
}

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_la4_fix_la4_fb1")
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

/// Short first-token/stall bounds: with F1 unfixed the queued request is started
/// on the dead engine and runs out its first-token bound, so a short bound makes
/// that a quick (wrong) `TimedOut` instead of a hang - and the fixed path ends
/// the queued request at the loop's exit either way.
fn bounds() -> SilenceBounds {
    SilenceBounds {
        first_token: Duration::from_millis(500),
        stall: Duration::from_millis(500),
        engine_silence_s: 300.0,
    }
}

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

struct Engine {
    backend: BasaltBackend,
    dir: PathBuf,
    pid: u32,
    _guard: KillGuard,
}

impl Engine {
    async fn start(name: &str) -> Self {
        let dir = scratch(name);
        let log = dir.join("stdin.log");
        let words = vec![
            "--slots".to_string(),
            "0".to_string(),
            "--log".to_string(),
            log.display().to_string(),
        ];
        let (backend, inbox) = BasaltBackend::new(stub_bin(), dir.clone(), "engine", None, options(&dir));
        let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
        let report: SpawnReport = Box::new(move |spawned| {
            let _ = tx.send(spawned);
        });
        let spec = LaunchSpec::new("A", "/packs/A.basalt").with_engine_words(words);
        let ready = bounded!(backend.start(&spec, Generation(1), report)).expect("the stub reaches READY");
        let spawned = seen.try_recv().expect("on_spawn ran before start returned");
        let guard = KillGuard::new(spawned.pids[0]);
        assert_eq!(ready.slots, 0, "a solo engine");
        let lines: Lines = inbox.try_recv().expect("the Lines were handed out");
        backend
            .spawn_session_with(lines, &ready, REPLICA, sinks(), bounds())
            .expect("the task attaches to the running process");
        Self {
            backend,
            dir,
            pid: spawned.pids[0],
            _guard: guard,
        }
    }

    async fn generate(&self, prompt: &str, cap: u32) -> GenStream {
        bounded!(self.backend.generate(
            Lease {
                replica: REPLICA,
                generation: 1,
            },
            GenRequest::new(Prompt::Tokens(prompt.bytes().map(u32::from).collect()), cap)
        ))
        .expect("a lease of the running generation is taken")
    }

    /// End the engine where it stands: its stdout pipe closes, the reader's
    /// `finally` ends every queue (P574-583) - the engine has died.
    fn kill(&self) {
        let _ = Command::new("kill").args(["-9", &self.pid.to_string()]).status();
    }
}

/// Read a stream to its terminal event, draining deltas (a full producer channel
/// would be a cancel).
async fn terminal(stream: &mut GenStream) -> GenEvent {
    loop {
        match next_event(stream).await {
            Some(GenEvent::Delta(_)) => {}
            Some(event) => return event,
            None => panic!("the stream closed with no terminal event"),
        }
    }
}

fn died(event: GenEvent) -> EngineError {
    match event {
        GenEvent::Error(error) => error,
        other @ (GenEvent::Delta(_) | GenEvent::Done { .. } | GenEvent::Counted { .. }) => {
            panic!("expected the request to end in an error, got {other:?}")
        }
    }
}

/// A solo engine dies with one request queued behind the running one: the
/// running request dies mid-request, and the queued one was not sent - it is not
/// started on the dead engine (F1).
#[tokio::test]
async fn a_queued_solo_request_dies_not_sent_when_the_engine_ends() {
    let engine = Engine::start("queued").await;
    let mut running = engine.generate("ab", 1000).await;
    for _ in 0..2 {
        assert!(
            matches!(next_event(&mut running).await, Some(GenEvent::Delta(_))),
            "the running request streams"
        );
    }
    // Drain the running stream in the background so its producer channel never
    // fills (a full channel is a cancel) while the engine dies.
    let running_task = tokio::spawn(async move { terminal(&mut running).await });
    let mut queued = engine.generate("cd", 1000).await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    engine.kill();
    let running_error = died(bounded!(running_task).expect("the runner drained"));
    assert!(
        matches!(running_error, EngineError::Died { .. }),
        "the running request died mid-engine: {running_error:?}"
    );
    let queued_error = died(terminal(&mut queued).await);
    if let EngineError::Died { note } = &queued_error {
        assert!(
            note.contains("not sent"),
            "the queued request was not sent (P2024): {note}"
        );
    } else {
        panic!("the queued request must be not-sent, got {queued_error:?}");
    }
    let _ = engine.dir;
}

/// A burst of requests submitted while the solo engine streams, then the engine
/// dies: every one of them, queued or still buffered on the request channel,
/// ends with a terminal `Died` - none is left waiting on a stream that closes
/// silent (F2).
#[tokio::test]
async fn a_request_buffered_at_the_engines_end_ends_not_sent() {
    let engine = Engine::start("buffered").await;
    let mut first = engine.generate("ab", 1000).await;
    assert!(
        matches!(next_event(&mut first).await, Some(GenEvent::Delta(_))),
        "the first request streams"
    );
    let first_task = tokio::spawn(async move { terminal(&mut first).await });
    let mut second = engine.generate("cd", 1000).await;
    let mut third = engine.generate("ef", 1000).await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    engine.kill();
    for (name, event) in [
        ("first", bounded!(first_task).expect("the runner drained")),
        ("second", terminal(&mut second).await),
        ("third", terminal(&mut third).await),
    ] {
        let error = died(event);
        assert!(
            matches!(error, EngineError::Died { .. }),
            "{name} ended in a terminal error when the engine died: {error:?}"
        );
    }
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
