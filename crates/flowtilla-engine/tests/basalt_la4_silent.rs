//! LA4 run R6 (logs/briefs/la4-r6-silent-kill-answer-now.md) parts 1 and 2: the silent
//! note and the bare kill.
//!
//! Python marks an engine it ends itself: `_mark_silent` stores
//! `silent_note = "the engine and the server lost step (engine_silence_s, 0 = wait forever)"`
//! (P2172) and `_kill_silent` KILLs at once (P2177-2179); a `FATAL_PREFIXES` line stores
//! `"unrecoverable verification failure: " + line[4:].strip()` (P546) and terminates. The
//! death note is the silent note when there is one (P629-630). Here the note lives in a slot
//! the backend and its owner thread share, both paths set it before the kill, and
//! `Backend::death_note` reads it.
//!
//! Part 2: `discard` (P691-702) kills a sleeping engine where it sleeps - `proc.kill()`, a
//! BARE KILL: a process the checkpoint driver froze reads neither QUIT nor TERM, and the
//! `--frozen` sleep stub plays exactly that shape (it logs a TERM instead of dying by one).
//!
//! Every await sits under [`bounded`] and every started child carries a [`KillGuard`], as in
//! `tests/basalt_la4_sleep.rs`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, ParkCheck, ParkOutcome, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::lines::Lines;
use flowtilla_engine::basalt::backend::session_task::{ByteSink, SilenceBounds, SinkMaker};
use flowtilla_engine::basalt::backend::state::Bounds;
use flowtilla_engine::basalt::suspend::FakeDriver;
use flowtilla_engine::generate::{GenEvent, GenRequest, GenStream, Lease, Prompt};
use flowtilla_engine::process::tree;

/// The bound of every await: the plant-mutated silence kill waits its full TERM rung
/// (10 s), the plant-mutated evict its full 30 s one.
const WAIT: Duration = Duration::from_secs(45);

/// The replica every lease of this file names.
const REPLICA: u64 = 7;

/// The exact `silent_note` of `_mark_silent` (P2172).
const LOST_STEP: &str = "the engine and the server lost step (engine_silence_s, 0 = wait forever)";

/// The exact `silent_note` of the `_pump` FATAL branch over this stub's line
/// `"ERR verify: timed out at layer 34"` (P546, P549).
const FATAL_NOTE: &str = "unrecoverable verification failure: verify: timed out at layer 34";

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
        .join("../../logs/tmp/basalt_la4_silent")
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

/// The stop ladder with the TERM rung set long: a kill that runs the ladder instead of
/// the bare KILL is visible as a wait of seconds.
fn bounds() -> Bounds {
    Bounds {
        ready_s: Duration::from_secs(10),
        quit_s: Duration::from_secs(1),
        term_s: Duration::from_secs(10),
        kill_s: Duration::from_secs(2),
    }
}

/// The same with the TERM rung at the brief's 30 s for the evict test.
fn bounds_long_term() -> Bounds {
    Bounds {
        term_s: Duration::from_secs(30),
        ..bounds()
    }
}

/// The task's per-request bounds kept far above the core's 1 s engine silence, so only
/// the core's own silence (`LOST_STEP`, P2165-2173) can end the run.
fn silence_bounds() -> SilenceBounds {
    SilenceBounds {
        first_token: Duration::from_secs(10),
        stall: Duration::from_secs(10),
        engine_silence_s: 1.0,
    }
}

fn sinks() -> SinkMaker {
    Arc::new(|_, _| Box::new(ByteSink::new()))
}

/// The park check that always fits.
fn park_yes() -> ParkCheck {
    Box::new(|_| true)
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

/// One running stub engine: `script` from `tests/basalt_la4/`, its stdin logged, with a
/// session task - skipped by [`Engine::start_without_session`] for the fatal test - and -
/// for the sleep shape - the fake checkpoint driver.
struct Engine {
    backend: BasaltBackend,
    dir: PathBuf,
    log: PathBuf,
    _guard: KillGuard,
}

impl Engine {
    async fn start(name: &str, script: &str, words: &[&str], bounds: Bounds, silence: SilenceBounds) -> Self {
        Self::started(name, script, words, bounds, silence, None).await
    }

    /// One running stub engine with no session task: the same start, minus the attach. Only
    /// [`the_fatal_line_is_the_death_note`] uses this - its stub prints READY and the fatal
    /// ERR at once, and when the backend ends the generation on the ERR before the attach
    /// runs, the attach is refused (the flake recorded in docs/followups.md, 2026-12-11,
    /// LA4-FA2b). The test asserts the exit and [`Backend::death_note`] only and never uses
    /// the session; every other engine here needs the task and starts with [`Engine::start`]
    /// or [`Engine::started`].
    async fn start_without_session(
        name: &str,
        script: &str,
        words: &[&str],
        bounds: Bounds,
        silence: SilenceBounds,
    ) -> Self {
        Self::started_inner(name, script, words, bounds, silence, None, false).await
    }

    async fn started(
        name: &str,
        script: &str,
        words: &[&str],
        bounds: Bounds,
        silence: SilenceBounds,
        driver: Option<FakeDriver>,
    ) -> Self {
        Self::started_inner(name, script, words, bounds, silence, driver, true).await
    }

    async fn started_inner(
        name: &str,
        script: &str,
        words: &[&str],
        bounds: Bounds,
        silence: SilenceBounds,
        driver: Option<FakeDriver>,
        attach: bool,
    ) -> Self {
        let dir = scratch(name);
        let log = dir.join("stdin.log");
        let mut all: Vec<String> = words.iter().map(|word| (*word).to_string()).collect();
        all.extend(["--log".to_string(), log.display().to_string()]);
        let (backend, inbox) = BasaltBackend::new(stub_bin(script), dir.clone(), "engine", None, options(&dir));
        let backend = match driver {
            None => backend.with_bounds(bounds),
            Some(fake) => backend.with_bounds(bounds).with_driver(Arc::new(fake)),
        };
        let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
        let report: SpawnReport = Box::new(move |spawned| {
            let _ = tx.send(spawned);
        });
        let spec = LaunchSpec::new("A", "/packs/A.basalt").with_engine_words(all);
        let ready = bounded!(backend.start(&spec, Generation(1), report)).expect("the stub reaches READY");
        let spawned = seen.try_recv().expect("on_spawn ran before start returned");
        let guard = KillGuard::new(spawned.pids[0]);
        if attach {
            let lines: Lines = inbox.try_recv().expect("the Lines were handed out");
            backend
                .spawn_session_with(lines, &ready, REPLICA, sinks(), silence)
                .expect("the task attaches to the running process");
        }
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
}

/// Part 1, the silent kill: the solo stub answers one token and goes quiet; the core hits
/// its 1 s engine silence (P2064-2071, 2148-2156) and the server ends the engine the way
/// `_silent` does - `proc.kill()`, at once, with the `LOST_STEP` note stored first (P2172).
/// The stub reads no QUIT and dies by no TERM, so only a kill that IS the bare KILL
/// answers well under the 10 s TERM rung - and the death note is the note, not the log tail.
#[tokio::test]
async fn a_silent_engine_is_killed_at_once_with_the_lost_step_note() {
    let engine = Engine::start(
        "silent-kill",
        "stub_engine.sh",
        &["--one-token", "--no-quit", "--ignore-term"],
        bounds(),
        silence_bounds(),
    )
    .await;
    let mut stream = engine.generate("ab", 32).await;
    match next_event(&mut stream).await {
        Some(GenEvent::Delta(delta)) => assert_eq!(delta.content, "A", "the stub's one T 65"),
        event => panic!("expected the one token, got {event:?}"),
    }
    let started = std::time::Instant::now();
    let exit = bounded!(engine.backend.exited());
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "the silence kill ended the engine at once, not down a QUIT/TERM ladder: {:?}",
        started.elapsed()
    );
    assert_eq!(exit.generation, Generation(1), "the started generation ended");
    assert_eq!(exit.note, LOST_STEP, "the exit carries the silent note (P629-630)");
    assert_eq!(
        engine.backend.death_note().as_deref(),
        Some(LOST_STEP),
        "death_note is the P2172 text"
    );
    let _ = engine.dir;
}

/// Part 1, the FATAL line: the `_pump` branch stores
/// `"unrecoverable verification failure: " + line[4:].strip()` (P546) and terminates - the
/// note is what the death note says, on the exit and from `death_note()`.
#[tokio::test]
async fn the_fatal_line_is_the_death_note() {
    let engine = Engine::start_without_session(
        "fatal-note",
        "fatal_after_ready.sh",
        &[],
        Bounds {
            term_s: Duration::from_secs(1),
            ..bounds()
        },
        SilenceBounds::production(),
    )
    .await;
    let exit = bounded!(engine.backend.exited());
    assert_eq!(exit.generation, Generation(1), "the fatal line ended it");
    assert_eq!(exit.note, FATAL_NOTE, "the exit carries the FATAL note (P546)");
    assert_eq!(
        engine.backend.death_note().as_deref(),
        Some(FATAL_NOTE),
        "death_note is the P546 text"
    );
    let _ = engine.dir;
}

/// Part 2, the bare kill of a sleeping engine: `discard` (P691-702) is `proc.kill()` at
/// once - no QUIT (it could never read it) and no TERM (it could never run it, and a TERM
/// left pending would kill whatever wakes it). The `--frozen` stub plays the driver-frozen
/// engine: it logs a TERM instead of dying by one, so the log proves what it was sent, and
/// the 30 s TERM rung proves nothing was waited on.
#[tokio::test]
async fn evict_kills_a_parked_engine_with_a_bare_kill() {
    let engine = Engine::started(
        "evict-frozen",
        "sleep_engine.sh",
        &["--frozen"],
        bounds_long_term(),
        SilenceBounds::production(),
        Some(FakeDriver::new()),
    )
    .await;
    let ParkOutcome::Parked(_) = bounded!(engine.backend.park(park_yes())).expect("the park runs") else {
        panic!("a free run parks");
    };
    let started = std::time::Instant::now();
    bounded!(engine.backend.evict()).expect("discard ends it where it sleeps");
    bounded!(engine.backend.exited());
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "the parked engine was gone well under the 30 s TERM rung: {:?}",
        started.elapsed()
    );
    let log = engine.stdin_log();
    assert!(log.lines().any(|line| line == "SLEEP"), "the park ran first: {log}");
    assert!(
        !log.lines().any(|line| line == "QUIT"),
        "no QUIT for an engine killed where it sleeps: {log}"
    );
    assert!(
        !log.lines().any(|line| line == "TERM"),
        "no TERM either - discard is a bare KILL (P691-702): {log}"
    );
    assert!(
        engine.backend.death_note().is_none(),
        "the server asked for this end - it is not a silent death"
    );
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
