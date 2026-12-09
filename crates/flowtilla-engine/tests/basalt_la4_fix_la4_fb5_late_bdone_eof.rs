//! LA4 fb1 F5 (logs/briefs/la4-fix-b1-session-life.md): a control EOF must not
//! end a batch core that still reads its slot queue. Python's `_pump` `finally`
//! (basalt @ 0db0a4faa, serve/engine/process.py P574-583) puts `None` in EVERY
//! queue, and `slot_q` is one queue per slot (P558-560), so a slot reader ends
//! on its OWN slot's `None`: the stream reads `self.slot_q[slot]` (P1749), and
//! the control `None` (`Closed(Ctl)`) must not cut it short before the slot's
//! last `BT`/`BDONE`. The stub dumps a `BT` burst and its `BDONE` and exits, so
//! the control EOF reaches the core while its slot's `BDONE` is still to read.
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
use flowtilla_engine::basalt::backend::session_task::{ByteSink, SinkMaker};
use flowtilla_engine::generate::{FinishReason, GenEvent, GenRequest, GenStream, Lease, Prompt};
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
        .join("../../logs/tmp/basalt_la4_fix_la4_fb5")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

fn stub_bin() -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/basalt_la4/late_bdone_eof_engine.sh")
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
    _guard: KillGuard,
}

impl Engine {
    async fn start(name: &str) -> Self {
        let dir = scratch(name);
        let log = dir.join("stdin.log");
        let words = vec![
            "--bt".to_string(),
            "2000".to_string(),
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
        assert_eq!(ready.slots, 2, "the F5 stub opens two slots");
        let lines: Lines = inbox.try_recv().expect("the Lines were handed out");
        backend
            .spawn_session(lines, &ready, REPLICA, sinks())
            .expect("the task attaches to the running process");
        Self {
            backend,
            dir,
            _guard: guard,
        }
    }

    async fn generate(&self, prompt: &str, cap: u32) -> GenStream {
        bounded!(self.backend.generate(
            Lease {
                replica: REPLICA,
                generation: 1,
            },
            GenRequest {
                input: Prompt::Tokens(prompt.bytes().map(u32::from).collect()),
                ..GenRequest::text(String::new(), cap)
            }
        ))
        .expect("a lease of the running generation is taken")
    }
}

/// Read the stream to its terminal event, draining as it goes (a full producer
/// channel would be a cancel).
async fn drain(stream: &mut GenStream) -> Result<FinishReason, EngineError> {
    loop {
        match bounded!(stream.next()) {
            Some(GenEvent::Delta(_)) => {}
            Some(GenEvent::Done { finish_reason, .. }) => return Ok(finish_reason),
            Some(GenEvent::Error(error)) => return Err(error),
            None => panic!("the stream closed with no terminal event"),
        }
    }
}

/// The control EOF (`Closed(Ctl)`) must not end a core that reads its slot queue:
/// the run reads the slot's `BDONE` past the control EOF and ends on it (a
/// `Done`), not on the died control `None` (an `Error`). Python ends a slot
/// reader on its own queue's `None` (P574-583).
#[tokio::test]
async fn a_batch_core_reads_its_bdone_past_the_control_eof() {
    let engine = Engine::start("late-bdone-eof").await;
    let mut stream = engine.generate("ab", 8).await;
    let finish = drain(&mut stream).await;
    assert!(
        matches!(finish, Ok(FinishReason::Stop)),
        "the run ended on the slot's BDONE, not the control EOF: {finish:?}"
    );
    let _ = engine.dir;
}

/// F3: a request that reaches the task after the control EOF is not sent (P2020,
/// 2024) - it must not create a core or write GEN/PROMPT to a dead door. The
/// engine is gone once the burst run ended it, so a follow-up request ends with
/// a terminal `Died`, not a run on the dead door.
#[tokio::test]
async fn a_request_after_the_control_eof_is_not_sent() {
    let engine = Engine::start("after-eof").await;
    let mut stream = engine.generate("ab", 8).await;
    // Drain the burst run to its end; it exits the engine, so the control EOF
    // has arrived before this request is asked.
    let _ = drain(&mut stream).await;
    // A request asked after the engine is gone: not-sent, whether the task still
    // holds its request channel (the stream ends in a `Died`) or already closed
    // it (the submit answers `Died` at once).
    let asked = bounded!(engine.backend.generate(
        Lease {
            replica: REPLICA,
            generation: 1,
        },
        GenRequest {
            input: Prompt::Tokens(vec![99, 100]),
            ..GenRequest::text(String::new(), 8)
        }
    ));
    match asked {
        Err(EngineError::Died { note }) => assert!(!note.is_empty(), "not-sent at once: {note}"),
        Err(other) => panic!("the late request must die not-sent, got Err({other:?})"),
        Ok(mut late) => match drain(&mut late).await {
            Err(EngineError::Died { note }) => assert!(!note.is_empty(), "not-sent on the stream: {note}"),
            other => panic!("the late request must die not-sent, got {other:?}"),
        },
    }
    let _ = engine.dir;
}
