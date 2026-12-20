//! LA4 run R3a: the session task and `Backend::generate` on a BATCHED engine
//! (`basalt::backend::session_task`) — one request answered, two concurrent requests on two
//! slots, four concurrent requests on two slots, and a lease the engine refuses before it is
//! touched.
//!
//! Every test runs a REAL child: `conformance/fake-engine/fake_batch.py` behind
//! `tests/basalt_la4/engine.sh` (`--max-running 2`, `--continuous` where the case needs the
//! batch admission, `--log` where the engine's stdin is asserted). The numbers below are the
//! fake's own:
//!
//! * its tokenizer is one id per UTF-8 byte (`fake_batch.py:36-47`), so the prompt `ab` is
//!   `[97, 98]`;
//! * `reply(ids)` answers `b"ok, done."` plus the end id 257, minus the longest start of that
//!   reply the prompt already ends with (`fake_batch.py:79-84`): `ab` -> `ok, done.` and
//!   `Xok, do` -> `ne.` (its last six ids are `ok, do`);
//! * the ids >= 256 are the specials and reach no text (`TokenSink`'s `ByteSink` rule);
//! * a solo run answers `T <id>` per token and one
//!   `DONE {out} {len(ids)} {prompt_ms} {decode_ms} {fin} 0 0 {reused}` with `prompt_ms=5.0` and
//!   `decode_ms = out * 0.02 * 1000` (`fake_batch.py:233-247`): ten tokens answer 200.0;
//! * a `BGEN` run answers ONE `T`, one `DONE 1 ...` and `BADM <slot> 1` and then decodes in
//!   windows of `MULTI=3` tokens as `BT <slot> ...`, ending `BDONE <slot> {produced} {fin} 1.0`
//!   (`fake_batch.py:101-133, 231-261`).
//!
//! As in `tests/basalt_la4_life.rs`, every await sits under [`bounded`] and every started child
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
use flowtilla_engine::basalt::backend::session_task::{ByteSink, SinkMaker};
use flowtilla_engine::generate::{FinishReason, GenEvent, GenRequest, GenStream, Lease, Prompt, Timings, Usage};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::process::tree;

/// The bound of every await: the slowest case is four requests through two slots of the fake,
/// which decodes three tokens per 20 ms window.
const WAIT: Duration = Duration::from_secs(25);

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
        .join("../../logs/tmp/basalt_la4_gen")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// The conformance fake, wrapped so the words after `--serve` reach it.
fn engine_bin() -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/basalt_la4/engine.sh")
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

/// The launch of one fake: `--max-running <slots>` and, where the test asks for it,
/// `--continuous` and `--log <path>` (the fake writes one `<CMD> <slot> <ids> <active>` line per
/// run it starts, `fake_batch.py:189-190`).
fn spec(words: &[String]) -> LaunchSpec {
    LaunchSpec::new("A", "/packs/A.basalt").with_engine_words(words.to_vec())
}

/// The test sink: one sink per request, the ids below 256 read as bytes of text.
fn sinks() -> SinkMaker {
    Arc::new(|_, _| Box::new(ByteSink::new()))
}

/// One request: its prompt as the fake tokenizes it (one id per byte, `fake_batch.py:36-47`) and
/// a cap far above the ten tokens the fake has to say.
fn request(prompt: &str) -> GenRequest {
    GenRequest::new(Prompt::Tokens(prompt.bytes().map(u32::from).collect()), 32)
}

/// The spawn report as a channel the test reads once `start` returns.
fn spawn_report() -> (std::sync::mpsc::Sender<Spawned>, std::sync::mpsc::Receiver<Spawned>) {
    std::sync::mpsc::channel()
}

fn into_report(tx: std::sync::mpsc::Sender<Spawned>) -> SpawnReport {
    Box::new(move |spawned| {
        let _ = tx.send(spawned);
    })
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

/// One running engine with its session task: the backend, the child's pid and the fake's stdin
/// log (`--log`), which stays empty while nothing was asked of the engine.
struct Engine {
    backend: BasaltBackend,
    dir: PathBuf,
    log: PathBuf,
    _guard: KillGuard,
}

impl Engine {
    /// Start the fake with `words`, hand its [`Lines`] to a session task and attach that task.
    async fn start(name: &str, words: &[&str]) -> Self {
        let dir = scratch(name);
        let log = dir.join("stdin.log");
        let mut all: Vec<String> = words.iter().map(|word| (*word).to_string()).collect();
        all.extend(["--log".to_string(), log.display().to_string()]);
        let (backend, inbox) = BasaltBackend::new(engine_bin(), dir.clone(), "engine", None, options(&dir));
        let (tx, seen) = spawn_report();
        let ready =
            bounded!(backend.start(&spec(&all), Generation(1), into_report(tx))).expect("the fake reaches READY");
        let spawned = seen.try_recv().expect("on_spawn ran before start returned");
        let guard = KillGuard::new(spawned.pids[0]);
        assert_eq!(ready.slots, 2, "INFO batch_slots=2 opens two slots");
        let lines: Lines = inbox.try_recv().expect("the Lines were handed out");
        assert_eq!(lines.slots.len(), 2, "one queue per batch slot");
        let handle = backend
            .spawn_session(lines, &ready, REPLICA, sinks())
            .expect("the task attaches to the running process");
        assert_eq!(handle.generation(), 1, "the task owns generation 1");
        Self {
            backend,
            dir,
            log,
            _guard: guard,
        }
    }

    /// What the engine was asked to run, one `<CMD> <slot> <ids> <active>` line per run.
    fn stdin_log(&self) -> String {
        std::fs::read_to_string(&self.log).unwrap_or_default()
    }

    /// Hand a request to the engine and take its stream.
    async fn generate(&self, prompt: &str) -> GenStream {
        bounded!(self.backend.generate(
            Lease {
                replica: REPLICA,
                generation: 1,
            },
            request(prompt)
        ))
        .expect("a lease of the running generation is taken")
    }

    async fn unload(self) {
        let dir = self.dir.clone();
        assert!(
            bounded!(self.backend.unload()).is_ok(),
            "QUIT ends the fake (the scratch dir {} keeps its log)",
            dir.display()
        );
    }
}

/// A request's whole answer: its text and what its end reported.
#[derive(Debug)]
struct Reply {
    text: String,
    finish: FinishReason,
    usage: Usage,
    timings: Timings,
}

/// Read one stream to its end, keeping the deltas' text.
async fn collect(stream: &mut GenStream) -> Reply {
    let mut text = String::new();
    loop {
        match bounded!(stream.next()) {
            Some(GenEvent::Delta(delta)) => text.push_str(&delta.content),
            Some(GenEvent::Done {
                finish_reason,
                usage,
                timings,
                ..
            }) => {
                return Reply {
                    text,
                    finish: finish_reason,
                    usage,
                    timings,
                }
            }
            Some(GenEvent::Error(error)) => panic!("the request failed: {error:?}"),
            Some(GenEvent::Counted { .. }) => {}
            None => panic!("the stream ended without the engine's end"),
        }
    }
}

/// One request on a batched engine that is alone: the solo run over the control lines, answered
/// as one `DONE` - the ten tokens of `ok, done.` (`fake_batch.py:82`), `prompt_tokens` 2 and
/// `generated` 10 with `prompt_ms 5.0` and `decode_ms 10 * 0.02 * 1000 = 200.0`
/// (`fake_batch.py:244-247`).
#[tokio::test]
async fn one_request_answers_what_the_fake_replies() {
    let engine = Engine::start("one", &["--max-running", "2"]).await;
    let mut stream = engine.generate("ab").await;
    let reply = collect(&mut stream).await;
    assert_eq!(
        reply.text, "ok, done.",
        "the fake's reply to a prompt that ends with nothing of it"
    );
    assert_eq!(reply.finish, FinishReason::Stop, "the run ends on the end id");
    assert_eq!(
        reply.usage,
        Usage {
            prompt_tokens: 2,
            completion_tokens: 10,
            ..Usage::default()
        },
        "DONE 10 2 5.0 200.0 stop 0 0 0"
    );
    assert_eq!(reply.timings.prompt_ms, 5.0, "the fake's prompt_ms");
    assert_eq!(reply.timings.generate_ms, 200.0, "ten tokens at STEP=0.02 s");
    engine.unload().await;
}

/// Two concurrent requests on a continuous engine: each gets its own reply, and the engine saw a
/// `BGEN` for each of its two slots (`fake_batch.py:190` writes `<CMD> <slot> ...` per run) -
/// proof that the second request was admitted to the OTHER slot while the first still ran.
#[tokio::test]
async fn two_concurrent_requests_run_on_two_slots() {
    let engine = Engine::start("two", &["--max-running", "2", "--continuous"]).await;
    let mut first = engine.generate("ab").await;
    let mut second = engine.generate("Xok, do").await;
    let (one, two) = tokio::join!(collect(&mut first), collect(&mut second));
    assert_eq!(one.text, "ok, done.", "the prompt that continues nothing");
    assert_eq!(two.text, "ne.", "the prompt that already ends with 'ok, do'");
    assert_eq!(one.finish, FinishReason::Stop);
    assert_eq!(two.finish, FinishReason::Stop);
    // `reply()` answers only what the prompt does not already end with (`fake_batch.py:83-84`):
    // ten ids for `ab`, and the last four of `ok, done.`+end for a prompt ending with `ok, do`.
    assert_eq!(one.usage.completion_tokens, 10, "BDONE 0 10 stop 1.0");
    assert_eq!(two.usage.completion_tokens, 4, "BDONE 1 4 stop 1.0");
    assert_eq!(one.usage.prompt_tokens, 2, "DONE 1 2 5.0 20.0 length");
    assert_eq!(two.usage.prompt_tokens, 7, "DONE 1 7 5.0 20.0 length");
    let log = engine.stdin_log();
    assert!(log.contains("BGEN 0 "), "the first run took slot 0: {log}");
    assert!(log.contains("BGEN 1 "), "the second took slot 1 beside it: {log}");
    engine.unload().await;
}

/// Four concurrent requests on two slots: all four complete, two of them after waiting for a
/// slot to end - the admission waits working end to end.
#[tokio::test]
async fn four_concurrent_requests_on_two_slots_all_complete() {
    let engine = Engine::start("four", &["--max-running", "2", "--continuous"]).await;
    let mut first = engine.generate("ab").await;
    let mut second = engine.generate("Xok, do").await;
    let mut third = engine.generate("cd").await;
    let mut fourth = engine.generate("Yok, do").await;
    let (one, two, three, four) = tokio::join!(
        collect(&mut first),
        collect(&mut second),
        collect(&mut third),
        collect(&mut fourth)
    );
    for (who, reply, text, tokens) in [
        ("first", &one, "ok, done.", 10),
        ("second", &two, "ne.", 4),
        ("third", &three, "ok, done.", 10),
        ("fourth", &four, "ne.", 4),
    ] {
        assert_eq!(reply.text, text, "{who} got its own reply");
        assert_eq!(reply.finish, FinishReason::Stop, "{who} ended on the end id");
        assert_eq!(
            u32::try_from(tokens).unwrap_or_default(),
            reply.usage.completion_tokens,
            "{who} decoded the rest of its own reply"
        );
    }
    engine.unload().await;
}

/// A lease the engine refuses BEFORE it is touched (`Backend::generate`'s doc): an older
/// generation, a generation it has not reached and another replica all answer `Died` with the
/// "not sent" words, and the fake's stdin log stays empty - no `GEN`, no `BGEN`, no `PROMPT`.
#[tokio::test]
async fn a_lease_of_another_generation_or_replica_never_reaches_the_engine() {
    let engine = Engine::start("lease", &["--max-running", "2"]).await;
    for lease in [
        Lease {
            replica: REPLICA,
            generation: 0,
        },
        Lease {
            replica: REPLICA,
            generation: 2,
        },
        Lease {
            replica: REPLICA + 1,
            generation: 1,
        },
    ] {
        let err = bounded!(engine.backend.generate(lease, request("ab")))
            .expect_err("a lease that is not this process's is refused");
        match err {
            EngineError::Died { note } => assert!(!note.is_empty(), "the refusal says why: {note}"),
            other @ (EngineError::Start(_)
            | EngineError::Stuck { .. }
            | EngineError::WakeBlocked { .. }
            | EngineError::Unsupported(_)
            | EngineError::Busy
            | EngineError::Asleep
            | EngineError::TimedOut { .. }
            | EngineError::ContextOverflow { .. }
            | EngineError::Failed { .. }) => panic!("a wrong lease is a Died, not {other:?}"),
        }
    }
    assert!(
        !engine.stdin_log().contains("GEN"),
        "the refused requests never reached the engine: {:?}",
        engine.stdin_log()
    );
    let mut stream = engine.generate("ab").await;
    assert_eq!(
        collect(&mut stream).await.text,
        "ok, done.",
        "the live lease still works"
    );
    engine.unload().await;
}
