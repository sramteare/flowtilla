//! LA4 fb1 F4 (logs/briefs/la4-fix-b1-session-life.md): a stray control line
//! while a `VRAM`/`SLEEP`/`WAKE` command waits is read PAST and dropped, exactly
//! as Python's `_vram_command` does (basalt @ 0db0a4faa, serve/engine/process.py
//! P847-861): its loop takes `None` as death, `ERR` as the refusal and `VRAM ` as
//! the answer, and reads every other line into nothing (no `else`). Here the
//! stray `DONE` the stub prints before its `VRAM` answer must not wait in
//! `pending_ctl` for the next request to read as its own.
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
        .join("../../logs/tmp/basalt_la4_fix_la4_fb4")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

fn stub_bin() -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/basalt_la4/vram_stray_engine.sh")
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
        let words = ["--log".to_string(), log.display().to_string()];
        let (backend, inbox) = BasaltBackend::new(stub_bin(), dir.clone(), "engine", None, options(&dir));
        let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
        let report: SpawnReport = Box::new(move |spawned| {
            let _ = tx.send(spawned);
        });
        let spec = LaunchSpec::new("A", "/packs/A.basalt").with_engine_words(words.to_vec());
        let ready = bounded!(backend.start(&spec, Generation(1), report)).expect("the stub reaches READY");
        let spawned = seen.try_recv().expect("on_spawn ran before start returned");
        let guard = KillGuard::new(spawned.pids[0]);
        assert_eq!(ready.slots, 0, "the vram-stray stub is a solo engine");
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

async fn collect(stream: &mut GenStream) -> (String, usize, FinishReason) {
    let mut text = String::new();
    let mut deltas = 0;
    loop {
        match bounded!(stream.next()) {
            Some(GenEvent::Delta(delta)) => {
                text.push_str(&delta.content);
                if !delta.content.is_empty() {
                    deltas += 1;
                }
            }
            Some(GenEvent::Done { finish_reason, .. }) => return (text, deltas, finish_reason),
            Some(GenEvent::Error(error)) => panic!("the request failed: {error:?}"),
            None => panic!("the stream ended without the engine's end"),
        }
    }
}

/// A stray `DONE` printed before the `VRAM` answer is the command's own line to
/// read past (P856-861): it must not be left for the next request, which else
/// reads it as its reply and ends short. The follow-up request runs its five
/// tokens whole.
#[tokio::test]
async fn a_stray_line_while_vram_waits_is_dropped() {
    let engine = Engine::start("stray").await;
    bounded!(engine.backend.vram(40)).expect("the VRAM command answers through its stray line");
    let mut stream = engine.generate("ab", 5).await;
    let (text, deltas, finish) = collect(&mut stream).await;
    assert_eq!(
        text, "ABCDE",
        "the follow-up request runs whole: the stray DONE was not its reply"
    );
    assert_eq!(deltas, 5, "one Delta per T line");
    assert_eq!(finish, FinishReason::Stop);
    assert!(
        bounded!(engine.backend.unload()).is_ok(),
        "QUIT ends the stub (scratch {})",
        engine.dir.display()
    );
}
