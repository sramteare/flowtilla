//! LA4 fb1 F7 (logs/briefs/la4-fix-b1-session-life.md): once the request channel
//! is closed the task must keep serving its live cores' clocks, not busy-loop on
//! the closed channel. Python reads a run's outputs on a BLOCKING `self.lines.get`
//! (basalt @ 0db0a4faa, serve/engine/process.py P505-510) and ends a run that says
//! nothing for `stream_stall_s` on its stall bound; a reader that gets its sentinel
//! ends in the pump `finally` and never re-polls the request queue (P574-583).
//!
//! The solo stub answers one token and then goes silent (no `DONE`), so a live core
//! waits on its stream-stall bound (engine silence disabled: only the bound can end
//! it). Since fix run fa4 a dropped backend ENDS its child, so the request channel is
//! closed with the backend alive instead: `attach_session` swaps the backend's watch
//! over to a DECOY task's handle (another channel), and dropping the returned handle
//! removes the last sender of the live task's channel - the request channel closes
//! while the engine and its control stream stay open. A task that then stops polling
//! the closed channel keeps the stall bound armed and the live stream ends `TimedOut`;
//! a task that busy-loops on the closed channel never reaches its clock branch, so the
//! bound never fires and the stream just hangs (caught by a bounded read, not a hang).
//!
//! Every await sits under [`tokio::time::timeout`] and the child carries a [`KillGuard`].

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::lines::Lines;
use flowtilla_engine::basalt::backend::session_task::{ByteSink, SessionHandle, SilenceBounds, SinkMaker};
use flowtilla_engine::generate::{GenEvent, GenRequest, GenStream, Lease, Prompt};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::process::tree;

/// The bound of the setup awaits (start, the one token): generous.
const WAIT: Duration = Duration::from_secs(25);
/// How long to wait for the live core's stall bound to fire after the request channel
/// closes. Well above the 700 ms stall, so only a bound the task never reaches (the busy
/// loop) runs it out.
const READ_WAIT: Duration = Duration::from_secs(4);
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
        .join("../../logs/tmp/basalt_la4_fix_la4_fb7")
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

/// The per-request bound kept well below the test's read: a first token has all of 10 s
/// (the stub's one token is near-instant), then a 700 ms stall ends the silent run. The
/// whole-engine silence is disabled (0 = wait forever), so ONLY the per-request stall
/// bound can end the stream, and the child is never killed for being silent.
fn silence_bounds() -> SilenceBounds {
    SilenceBounds {
        first_token: Duration::from_secs(10),
        stall: Duration::from_millis(700),
        engine_silence_s: 0.0,
    }
}

fn sinks() -> SinkMaker {
    Arc::new(|_, _| Box::new(ByteSink::new()))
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
    handle: Option<SessionHandle>,
    /// The decoy task's handle, swapped into the backend's watch by
    /// [`close_request_channel`](Self::close_request_channel).
    decoy: Option<SessionHandle>,
    dir: PathBuf,
    _guard: KillGuard,
    /// Ends the decoy child a pre-fa4 build leaves running (fa4's `Drop` stops it).
    _decoy_guard: KillGuard,
}

/// A `SessionHandle` of ANOTHER engine's session task. [`attach_session`] moves it into
/// the live backend's watch, so the live task's request channel loses its last watch
/// sender when the test drops its own handle - the channel closes while the live backend
/// (and its engine) stays alive, which since fa4 a dropped backend no longer allows.
/// The decoy engine is ended at once (its own `Drop`, guarded below); its handle and
/// channel outlive it.
///
/// [`attach_session`]: BasaltBackend::attach_session
async fn decoy_handle(name: &str) -> (SessionHandle, KillGuard) {
    let dir = scratch(&format!("{name}-decoy"));
    let (backend, inbox) = BasaltBackend::new(stub_bin(), dir.clone(), "decoy", None, options(&dir));
    let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
    let report: SpawnReport = Box::new(move |spawned| {
        let _ = tx.send(spawned);
    });
    let spec = LaunchSpec::new("D", "/packs/D.basalt");
    let ready = bounded!(backend.start(&spec, Generation(1), report)).expect("the decoy stub reaches READY");
    let spawned = seen.try_recv().expect("on_spawn ran before start returned");
    let guard = KillGuard::new(spawned.pids[0]);
    let lines: Lines = inbox.try_recv().expect("the decoy Lines were handed out");
    let handle = backend
        .spawn_session_with(lines, &ready, REPLICA, sinks(), silence_bounds())
        .expect("the decoy task attaches to its running process");
    drop(backend);
    (handle, guard)
}

impl Engine {
    /// A solo `--one-token` engine with a live session task under the stall-only
    /// bounds, plus the decoy handle the watch is swapped to when the request channel
    /// must close.
    async fn start(name: &str) -> Self {
        let dir = scratch(name);
        let log = dir.join("stdin.log");
        let all = vec![
            "--one-token".to_string(),
            "--log".to_string(),
            log.display().to_string(),
        ];
        let (backend, inbox) = BasaltBackend::new(stub_bin(), dir.clone(), "engine", None, options(&dir));
        let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
        let report: SpawnReport = Box::new(move |spawned| {
            let _ = tx.send(spawned);
        });
        let spec = LaunchSpec::new("A", "/packs/A.basalt").with_engine_words(all);
        let ready = bounded!(backend.start(&spec, Generation(1), report)).expect("the stub reaches READY");
        let spawned = seen.try_recv().expect("on_spawn ran before start returned");
        let guard = KillGuard::new(spawned.pids[0]);
        let lines: Lines = inbox.try_recv().expect("the Lines were handed out");
        let handle = backend
            .spawn_session_with(lines, &ready, REPLICA, sinks(), silence_bounds())
            .expect("the task attaches to the running process");
        let (decoy, decoy_guard) = decoy_handle(name).await;
        Self {
            backend,
            handle: Some(handle),
            decoy: Some(decoy),
            dir,
            _guard: guard,
            _decoy_guard: decoy_guard,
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

    /// Close the request channel while the engine, its control stream and its task stay
    /// alive: the watch is swapped to the decoy task's handle (another channel) and the
    /// returned handle is dropped, so every sender of the live task's request channel
    /// is gone. The live core must keep being served.
    fn close_request_channel(&mut self) {
        let decoy = self.decoy.take().expect("the decoy handle is still held");
        self.backend.attach_session(decoy);
        drop(self.handle.take());
    }
}

/// F7: with the request channel closed (every `SessionHandle` dropped) while the engine's
/// control stream is still open, the task must keep serving the live core - its stall
/// bound fires and the stream ends `TimedOut`. A task that busy-loops on the closed
/// channel never reaches its clock branch, so the bound never fires and the read runs out
/// its bound (the busy loop, not a hang).
#[tokio::test]
async fn a_closed_request_channel_keeps_serving_the_live_core() {
    let mut engine = Engine::start("closed-requests-live-core").await;
    let mut stream = engine.generate("ab", 32).await;
    match next_event(&mut stream).await {
        Some(GenEvent::Delta(delta)) => assert_eq!(delta.content, "A", "the stub's one T 65"),
        event => panic!("expected the one token, got {event:?}"),
    }
    engine.close_request_channel();

    let closed = std::time::Instant::now();
    match tokio::time::timeout(READ_WAIT, stream.next()).await {
        Ok(Some(GenEvent::Error(EngineError::TimedOut { .. }))) => {}
        Ok(Some(other)) => panic!("the live core's stall bound must end the stream, got {other:?}"),
        Ok(None) => panic!("the stream closed with no terminal event"),
        Err(elapsed) => panic!(
            "after the request channel closed the live core's 700 ms stall bound never fired \
             within {:?} ({elapsed:?}): the task busy-loops on the closed channel instead of \
             serving the core's clock (F7)",
            closed.elapsed()
        ),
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
