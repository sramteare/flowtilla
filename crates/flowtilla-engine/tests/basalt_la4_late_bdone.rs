//! LA4 run R3b concern 4: a core outlives its `End` (the review follow-up).
//!
//! The slot release of a leaving consumer (`batch_release.rs`, P1189-P1265, P1852-P1862)
//! ends the REQUEST when its drain's `BDONE_WAIT_S` of 2.0 s (P1341) runs out - the `End`
//! of P1265/P1857-P1861 - but the CORE lives on in `SlotReleaseBg`, the background drain
//! (P1261-P1265), and only that drain's `BDONE` frees the slot (P1250 via P1263). The stub
//! engine with `--late-bdone 3.5` answers its `BSTOP` with the `BDONE` after 3.5 s, past
//! the 2.0 s: the stream ends at the two, the slot stays busy until the late `BDONE` frees
//! it, and only then does the waiting request run - on the released slot, which is what
//! the stub log of the `BGEN` lines proves.
//!
//! Every await under [`bounded`], every child under a [`KillGuard`], as in the other LA4
//! test files.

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

/// The bound of every await: the late `BDONE` at 3.5 s plus the 20-token run behind it.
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

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_la4_late_bdone")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

fn stub_bin(which: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/basalt_la4")
        .join(which)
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

fn spec(words: &[String]) -> LaunchSpec {
    LaunchSpec::new("A", "/packs/A.basalt").with_engine_words(words.to_vec())
}

fn sinks() -> SinkMaker {
    Arc::new(|_, _| Box::new(ByteSink::new()))
}

fn request(prompt: &str, max_new: u32) -> GenRequest {
    GenRequest::new(Prompt::Tokens(prompt.bytes().map(u32::from).collect()), max_new)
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

/// One running two-slot stub engine with its session task.
struct Engine {
    backend: BasaltBackend,
    dir: PathBuf,
    log: PathBuf,
    _guard: KillGuard,
}

impl Engine {
    async fn start(name: &str, words: &[&str]) -> Self {
        let dir = scratch(name);
        let log = dir.join("stdin.log");
        let mut all: Vec<String> = vec!["--slots".to_string(), "2".to_string()];
        all.extend(words.iter().map(|word| (*word).to_string()));
        all.extend(["--log".to_string(), log.display().to_string()]);
        let (backend, inbox) =
            BasaltBackend::new(stub_bin("stub_engine.sh"), dir.clone(), "engine", None, options(&dir));
        let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
        let report: SpawnReport = Box::new(move |spawned| {
            let _ = tx.send(spawned);
        });
        let ready = bounded!(backend.start(&spec(&all), Generation(1), report)).expect("the stub reaches READY");
        let spawned = seen.try_recv().expect("on_spawn ran before start returned");
        let guard = KillGuard::new(spawned.pids[0]);
        assert_eq!(ready.slots, 2, "this file's engine opens two slots");
        let lines: Lines = inbox.try_recv().expect("the Lines were handed out");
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

    fn stdin_log(&self) -> String {
        std::fs::read_to_string(&self.log).unwrap_or_default()
    }

    /// Poll the stdin log until exactly `want` of its lines start with `prefix`, under
    /// [`WAIT`]: the `BGEN <slot>` lines say which slot every run went to.
    async fn wait_bgens(&self, prefix: &str, want: usize) -> String {
        let started = std::time::Instant::now();
        loop {
            let log = self.stdin_log();
            let count = log.lines().filter(|line| line.starts_with(prefix)).count();
            if count == want {
                return log;
            }
            assert!(
                started.elapsed() < WAIT,
                "expected {want} lines starting with {prefix:?}, saw {count}: {log}"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    async fn generate(&self, prompt: &str, max_new: u32) -> GenStream {
        bounded!(self.backend.generate(
            Lease {
                replica: REPLICA,
                generation: 1,
            },
            request(prompt, max_new)
        ))
        .expect("a lease of the running generation is taken")
    }

    async fn unload(self) {
        assert!(
            bounded!(self.backend.unload()).is_ok(),
            "QUIT ends the child (the scratch dir {} keeps its log)",
            self.dir.display()
        );
    }
}

/// Read one stream to its end, keeping the count of its TEXT-carrying deltas (the empty
/// ones are keepalives and the sink's empty tail) and the finish.
async fn collect(stream: &mut GenStream) -> (usize, FinishReason) {
    let mut deltas = 0;
    loop {
        match next_event(stream).await {
            Some(GenEvent::Delta(delta)) => {
                if !delta.content.is_empty() {
                    deltas += 1;
                }
            }
            Some(GenEvent::Done { finish_reason, .. }) => return (deltas, finish_reason),
            Some(GenEvent::Error(error)) => panic!("the request failed: {error:?}"),
            Some(GenEvent::Counted { .. }) => {}
            None => panic!("the stream ended without the engine's end"),
        }
    }
}

/// A cancel then a drop in the slot phase: the cancel's `BSTOP` and the release's 2.0 s
/// `BDONE_WAIT_S` end the request at about 2.0 s (P1257, P1265, P1857-P1861) while its
/// core lives on in the background drain; the stub's `BDONE` at 3.5 s is what frees the
/// slot (P1263 via P1250), and only then does the request that waited for a slot run - on
/// THAT slot, with the other slot held by a request still streaming.
#[tokio::test]
async fn a_core_waits_for_the_late_bdone_before_the_slot_is_free() {
    let engine = Engine::start("late", &["--late-bdone", "3.5"]).await;
    let mut first = engine.generate("ab", 100).await;
    let mut other = engine.generate("Xok, do", 200).await;
    let state = first.state().clone();
    // Slot 1 holds its request for 200 tokens at 20 ms each - seconds - and it is read the
    // whole time so its own channel never fills (a full channel is a cancel).
    let other_task = tokio::spawn(async move { collect(&mut other).await });
    for _ in 0..2 {
        assert!(
            matches!(next_event(&mut first).await, Some(GenEvent::Delta(_))),
            "the stub streams one BT token per window"
        );
    }
    first.cancel();
    // Let the cancel reach the core before the leaving: the release of a request that was
    // cancelled too runs to `BDONE_WAIT_S` (P1257), and that wait is what this test times.
    tokio::time::sleep(Duration::from_millis(50)).await;
    let ended_at = std::time::Instant::now();
    drop(first);
    // The waiting third request: both slots are busy for seconds (slot 0's core drains in
    // the background, slot 1 streams), so it must see nothing at once...
    let mut next = engine.generate("cd", 20).await;
    assert!(
        bounded_ish(&mut next).await,
        "the slot stayed busy: nothing came for the waiting request"
    );
    assert!(
        bounded!(state.wait_ended(Duration::from_secs(10))),
        "the release's 2.0 s wait ends the request (P1265's `None`)"
    );
    let ended = ended_at.elapsed();
    assert!(
        ended > Duration::from_millis(1500) && ended < Duration::from_secs(3),
        "the End came at the 2.0 s BDONE_WAIT_S, not with the 3.5 s BDONE: {ended:?}"
    );
    // ...and it runs when the late BDONE frees the slot - on the RELEASED slot 0, not the
    // other one, which its own request still holds.
    let (deltas, finish) = collect(&mut next).await;
    assert_eq!(deltas, 20, "the waiting request ran to its cap");
    assert_eq!(finish, FinishReason::Stop);
    let log = engine.wait_bgens("BGEN 0 ", 2).await;
    assert_eq!(
        log.lines().filter(|line| line.starts_with("BGEN 1 ")).count(),
        1,
        "only the untouched request ran on slot 1: {log}"
    );
    let (other_deltas, other_finish) = bounded!(other_task).expect("the reader task ran");
    assert_eq!(other_deltas, 200, "the untouched slot finished its run");
    assert_eq!(other_finish, FinishReason::Stop);
    engine.unload().await;
}

/// A short bounded window on the waiting stream: `true` when the window passed with nothing
/// but the request's `Counted`. The held prompt is counted while the request still waits for a
/// slot (TG1b-2, the engine's `PROMPT <handle> <n>` reply), so a LEADING `Counted` is skipped and
/// the wait goes on; the deadline passing answers `true`; anything else - a Delta, an end, an
/// error, a Done - answers `false`.
async fn bounded_ish(stream: &mut GenStream) -> bool {
    let deadline = tokio::time::Instant::now() + Duration::from_millis(500);
    loop {
        let left = deadline.saturating_duration_since(tokio::time::Instant::now());
        match tokio::time::timeout(left, stream.next()).await {
            // the window passed: nothing but the request's own `Counted` came, or nothing at all
            Err(_) => return true,
            // a leading `Counted` is not the run's first word: the wait goes on to the deadline
            Ok(Some(GenEvent::Counted { .. })) => {}
            // a Delta, an end, an error or a Done: the window is broken
            Ok(_) => return false,
        }
    }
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
