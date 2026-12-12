//! ENGINE-FACTS P1: the Basalt backend publishes the engine facts it learns -
//! `max_context`, `known_ctx` and `batch` - on the watch [`Backend::live_facts`]
//! hands out, exactly where Python's `ProcessEngine` sets those three attributes
//! (basalt @ 0db0a4faa serve/engine/process.py P351 at the spawn, P399, P436 and
//! P447 after a READY with a context > 0).
//!
//! The goldens were measured on the real `ProcessEngine` with fake engines, as
//! `(max_context, known_ctx, batch)`:
//!
//! - G1 a lazy engine before any start, `--max-context 8192`: `(8192, 0, 0)`
//! - G2 after a start whose engine prints `INFO batch_slots=4` then
//!   `READY 4096`: `(4096, 4096, 4)`
//! - G3 then a restart whose engine prints `READY 0` (a failed start):
//!   `(0, 4096, 4)`
//! - G4 during a restart, after the spawn and before READY: `max_context` 0,
//!   `known_ctx` and `batch` still the previous start's
//!
//! G1 is covered twice: `new` alone seeds the default (T1), because it is handed
//! no argv (the launch argv arrives with each `LaunchSpec`), and
//! `with_configured_context` seeds the model's own `--max-context` before any
//! start (T6) - the figure Python's lazy engine already holds at P317. A start
//! still zeroes it at the claim (P351), so a failed FIRST start leaves the seed
//! gone (T7).
//!
//! `BasaltBackend::engine_bin` is fixed at `new`, and G3 and G4 are about figures
//! that SURVIVE a restart, so every start here goes through
//! `tests/data/engine_facts_p1/engine.sh`, which execs the stub named in a `mode`
//! file - the one next to it, or the one the launch named with `--facts-mode`.
//! [`Modes`] is that file, one per test in its own scratch dir, rewritten between
//! starts so two tests running at once never switch one under the other.
//!
//! Every await sits under [`tokio::time::timeout`] and the child carries a
//! [`KillGuard`].

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::mpsc::UnboundedReceiver;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, LiveFacts, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::state::{Bounds, RunState};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::process::tree;

const WAIT: Duration = Duration::from_secs(30);
/// The stub of golden G2: `INFO batch_slots=4` then `READY 4096`.
const SLOTTED: &str = "stub_engine.sh";
/// The stub of golden G3: `READY 0`, which is a failed start.
const ZERO_READY: &str = "zero_ready_engine.sh";
/// A `READY 4096` engine that takes `--ready-delay` seconds to answer: the
/// fork-to-READY window of golden G4. It prints `INFO engine=slow_ready` and
/// nothing else, so the `batch` it publishes at its own READY is 0 (P447's
/// `or 0`), not the previous start's 4.
const SLOW_READY: &str = "slow_ready_engine.sh";
/// The seconds [`SLOW_READY`] sleeps before answering - long enough to read the
/// window while the start is still in flight, short enough for the bound
/// (`bounds`' `ready_s` is 20 s).
const READY_DELAY_S: u32 = 15;

macro_rules! bounded {
    ($wait:expr) => {
        tokio::time::timeout(WAIT, $wait)
            .await
            .expect("the test stayed inside its bound")
    };
}

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_engine_facts_p1")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// The dispatch engine: one binary for every start of one backend, the stub it
/// execs named in the `mode` file next to it.
fn dispatch_bin() -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/engine_facts_p1/engine.sh")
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

fn bounds() -> Bounds {
    Bounds {
        ready_s: Duration::from_secs(20),
        quit_s: Duration::from_secs(1),
        term_s: Duration::from_secs(1),
        kill_s: Duration::from_secs(2),
    }
}

/// One launch spec: golden G2's model, the mode file the dispatch engine reads,
/// and the engine's own words.
fn spec(modes: &Modes, words: &[&str]) -> LaunchSpec {
    let mut engine_words = vec!["--facts-mode".to_string(), modes.path.display().to_string()];
    engine_words.extend(words.iter().map(ToString::to_string));
    LaunchSpec::new("A", "/packs/A.basalt").with_engine_words(engine_words)
}

/// A spawn report that parks every report where the test can await it: `on_spawn`
/// runs at the fork, before the handshake, so this is how a test learns the
/// child's pid while the start is still in flight.
fn spawn_report() -> (SpawnReport, UnboundedReceiver<Spawned>) {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let report: SpawnReport = Box::new(move |spawned: Spawned| {
        let _ = tx.send(spawned);
    });
    (report, rx)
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

async fn wait_gone(pid: u32) -> bool {
    let started = std::time::Instant::now();
    while tree::identity(pid).is_some() {
        if started.elapsed() >= WAIT {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    true
}

/// The `mode` file the dispatch engine reads: the name of the stub the next start
/// execs. It lives in the test's OWN scratch dir and every spec names it with
/// `--facts-mode`, so two tests running at once never switch one file under each
/// other - which matters because `BasaltBackend::engine_bin` is fixed at `new`
/// and G3 and G4 are about figures that SURVIVE a restart.
struct Modes {
    /// `<scratch>/mode`, named by every spec this test launches.
    path: PathBuf,
}

impl Modes {
    /// A mode file under `dir`, starting at the stub of golden G2.
    fn new(dir: &Path) -> Self {
        let modes = Self { path: dir.join("mode") };
        modes.set(SLOTTED);
        modes
    }

    /// Names the stub the next start execs.
    fn set(&self, stub: &str) {
        std::fs::write(&self.path, format!("{stub}\n")).expect("the mode file names the stub");
    }
}

/// A backend built by `new` ALONE publishes the default before any start:
/// `BasaltBackend::new` is handed no argv (the launch argv arrives with each
/// `LaunchSpec`), so there is no `--max-context` word to read here and the watch
/// starts at `(0, 0, 0)` - and it is the backend's OWN watch, not `None`. The
/// seed Python's lazy engine already holds at P317 arrives through
/// `with_configured_context` instead, which
/// [`a_configured_context_seeds_the_facts_before_any_start`] reads back.
#[tokio::test]
async fn a_backend_before_any_start_publishes_the_default() {
    let dir = scratch("t1-before-any-start");
    let (backend, _inbox) = BasaltBackend::new(dispatch_bin(), dir.clone(), "engine", None, options(&dir));
    let backend = backend.with_bounds(bounds());
    let Some(facts) = backend.live_facts() else {
        panic!("the Basalt backend publishes its live facts; it does not answer None");
    };
    assert_eq!(
        *facts.borrow(),
        LiveFacts {
            max_context: 0,
            known_ctx: 0,
            batch: 0
        },
        "no argv at `new`, so the figures are the default's; P317's seed arrives \
         through `with_configured_context` (P317)"
    );
}

/// G2: a READY with a context publishes that context TWICE - `max_context`
/// (P399) and `known_ctx` (P436) - and the `INFO batch_slots` figure as `batch`
/// (P447), the same INFO map [`Backend::engine_view`] shows, read once.
#[tokio::test]
async fn ready_publishes_the_context_twice_and_the_slots() {
    let dir = scratch("t2-ready");
    let modes = Modes::new(&dir);
    let (backend, _inbox) = BasaltBackend::new(dispatch_bin(), dir.clone(), "engine", None, options(&dir));
    let backend = backend.with_bounds(bounds());
    let facts = backend.live_facts().expect("the backend publishes its own watch");
    let (report, mut spawned) = spawn_report();

    let ready = bounded!(backend.start(&spec(&modes, &["--slots", "4"]), Generation(1), report))
        .expect("the start of a `READY 4096` engine succeeds");
    let spawned = bounded!(spawned.recv()).expect("the spawn was reported");
    let _guard = KillGuard::new(spawned.pids[0]);

    assert_eq!(
        *facts.borrow(),
        LiveFacts {
            max_context: 4096,
            known_ctx: 4096,
            batch: 4
        },
        "G2: P399 names the context, P436 keeps it as the known one, P447 reads the INFO slots"
    );
    assert_eq!(
        (ready.max_context, ready.slots),
        (4096, 4),
        "what the start answers is what the watch publishes"
    );
    bounded!(backend.unload()).expect("the engine ends");
}

/// G3: a restart whose engine answers `READY 0` fails the start. P351 has already
/// zeroed `max_context` at the claim, and neither P436 nor P447 ran again - so the
/// last working engine's `known_ctx` and `batch` are still there.
#[tokio::test]
async fn a_failed_restart_keeps_the_known_context_and_slots() {
    let dir = scratch("t3-failed-restart");
    let modes = Modes::new(&dir);
    let (backend, _inbox) = BasaltBackend::new(dispatch_bin(), dir.clone(), "engine", None, options(&dir));
    let backend = backend.with_bounds(bounds());
    let facts = backend.live_facts().expect("the backend publishes its own watch");

    let (report, mut spawned) = spawn_report();
    bounded!(backend.start(&spec(&modes, &["--slots", "4"]), Generation(1), report)).expect("the first start succeeds");
    let first = bounded!(spawned.recv()).expect("the first spawn was reported");
    let _guard1 = KillGuard::new(first.pids[0]);
    assert_eq!(
        *facts.borrow(),
        LiveFacts {
            max_context: 4096,
            known_ctx: 4096,
            batch: 4
        },
        "G2 before the restart"
    );

    bounded!(backend.unload()).expect("the first engine ends");
    bounded!(backend.exited());
    assert!(bounded!(wait_gone(first.pids[0])), "the first child is gone");

    modes.set(ZERO_READY);
    let (report, mut spawned) = spawn_report();
    let outcome = bounded!(backend.start(&spec(&modes, &[]), Generation(2), report));
    let Err(error) = outcome else {
        panic!("a `READY 0` engine names no usable context and must fail the start, got Ok");
    };
    assert!(
        matches!(error, EngineError::Start(_)),
        "a zero context is a start failure, not {error:?}"
    );
    let second = bounded!(spawned.recv()).expect("the failed start's child was reported");
    let _guard2 = KillGuard::new(second.pids[0]);
    assert!(
        bounded!(wait_gone(second.pids[0])),
        "the failed start ended the child it forked"
    );

    assert_eq!(
        *facts.borrow(),
        LiveFacts {
            max_context: 0,
            known_ctx: 4096,
            batch: 4
        },
        "G3: P351 zeroed max_context at the claim; P436 and P447 never ran again, so the \
         previous READY's figures survive a failed restart"
    );
}

/// G4: during a restart the context is never the predecessor's. P351 zeroes
/// `max_context` at the spawn, so from the fork until the READY the watch reads 0
/// while `known_ctx` and `batch` are still the previous start's - and the READY
/// then publishes the new engine's own figures.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_restart_reads_zero_context_until_ready() {
    let dir = scratch("t4-restart-window");
    let modes = Modes::new(&dir);
    let (backend, _inbox) = BasaltBackend::new(dispatch_bin(), dir.clone(), "engine", None, options(&dir));
    let backend = Arc::new(backend.with_bounds(bounds()));
    let facts = backend.live_facts().expect("the backend publishes its own watch");

    let (report, mut spawned) = spawn_report();
    let first = bounded!(backend.start(&spec(&modes, &["--slots", "4"]), Generation(1), report))
        .expect("the first start succeeds");
    let first_child = bounded!(spawned.recv()).expect("the first spawn was reported");
    let _guard1 = KillGuard::new(first_child.pids[0]);
    assert_eq!(
        *facts.borrow(),
        LiveFacts {
            max_context: 4096,
            known_ctx: 4096,
            batch: 4
        },
        "G2 before the restart"
    );
    assert_eq!(first.max_context, 4096, "the first start's own verdict");

    bounded!(backend.unload()).expect("the first engine ends");
    bounded!(backend.exited());
    assert!(bounded!(wait_gone(first_child.pids[0])), "the first child is gone");

    modes.set(SLOW_READY);
    let (report, mut spawned) = spawn_report();
    let delay = READY_DELAY_S.to_string();
    let held = spec(&modes, &["--ready-delay", delay.as_str()]);
    let starter = Arc::clone(&backend);
    let task = tokio::spawn(async move { starter.start(&held, Generation(2), report).await });

    let second = bounded!(spawned.recv()).expect("the spawn is reported before READY");
    let _guard2 = KillGuard::new(second.pids[0]);
    assert!(
        matches!(backend.state(), RunState::Forked { .. } | RunState::Starting { .. }),
        "the start is still in the fork-to-READY window, not {:?}",
        backend.state()
    );
    assert_eq!(
        *facts.borrow(),
        LiveFacts {
            max_context: 0,
            known_ctx: 4096,
            batch: 4
        },
        "G4: P351 zeroed max_context at the spawn; nothing ever resets known_ctx or batch"
    );

    let joined = bounded!(task).expect("the start task joins");
    let second_ready = joined.expect("the slow start succeeds");
    assert_eq!(
        *facts.borrow(),
        LiveFacts {
            max_context: 4096,
            known_ctx: 4096,
            batch: 0
        },
        "P399 and P436 publish the new READY's 4096 twice; P447 reads THIS engine's INFO, \
         and `slow_ready_engine.sh` prints no `batch_slots`, so `int(... or 0)` is 0"
    );
    assert_eq!(second_ready.slots, 0, "the start's own verdict agrees with the watch");
    bounded!(backend.unload()).expect("the second engine ends");
}

/// The watch is the BACKEND's own: the router takes it once, at booking, so a
/// receiver held before any engine exists must see the figures a later start
/// publishes - and a second call must hand out a receiver of the SAME watch, not
/// a fresh one per call.
#[tokio::test]
async fn the_watch_is_the_backends_own() {
    let dir = scratch("t5-own-watch");
    let modes = Modes::new(&dir);
    let (backend, _inbox) = BasaltBackend::new(dispatch_bin(), dir.clone(), "engine", None, options(&dir));
    let backend = backend.with_bounds(bounds());
    let mut booked = backend.live_facts().expect("the backend publishes its own watch");
    let mut later = backend.live_facts().expect("the backend publishes its own watch");
    let (report, mut spawned) = spawn_report();

    bounded!(backend.start(&spec(&modes, &["--slots", "4"]), Generation(1), report)).expect("the start succeeds");
    let child = bounded!(spawned.recv()).expect("the spawn was reported");
    let _guard = KillGuard::new(child.pids[0]);

    let expected = LiveFacts {
        max_context: 4096,
        known_ctx: 4096,
        batch: 4,
    };
    assert_eq!(
        *booked.borrow_and_update(),
        expected,
        "the watch booked before the start carries the READY figures"
    );
    assert_eq!(
        *later.borrow_and_update(),
        expected,
        "a second call hands out a receiver of the same watch"
    );
    bounded!(backend.unload()).expect("the engine ends");
}

/// G1: a backend seeded with the context its engine is configured with reads
/// `(8192, 0, 0)` BEFORE any start - Python's lazy engine holds `self.max_context`
/// off the `--max-context` word from the moment it is built
/// (basalt @ 0db0a4faa serve/engine/process.py P317), and `known_ctx` and `batch`
/// stay 0 because no engine has answered yet.
#[tokio::test]
async fn a_configured_context_seeds_the_facts_before_any_start() {
    let dir = scratch("t6-configured-context");
    let (backend, _inbox) = BasaltBackend::new(dispatch_bin(), dir.clone(), "engine", None, options(&dir));
    let backend = backend.with_bounds(bounds()).with_configured_context(8192);
    let Some(facts) = backend.live_facts() else {
        panic!("the Basalt backend publishes its live facts; it does not answer None");
    };
    assert_eq!(
        *facts.borrow(),
        LiveFacts {
            max_context: 8192,
            known_ctx: 0,
            batch: 0
        },
        "G1: the seed is the configured context, and nothing else is known yet (P317)"
    );
}

/// A start still zeroes `max_context` at the claim (P351), so a FAILED first
/// start - one whose engine answers `READY 0` - leaves the seed gone: `(0, 0, 0)`,
/// with no previous READY ever to keep (`known_ctx` and `batch` were 0 anyway).
#[tokio::test]
async fn a_failed_first_start_drops_the_seed() {
    let dir = scratch("t7-failed-first-start");
    let modes = Modes::new(&dir);
    modes.set(ZERO_READY);
    let (backend, _inbox) = BasaltBackend::new(dispatch_bin(), dir.clone(), "engine", None, options(&dir));
    let backend = backend.with_bounds(bounds()).with_configured_context(8192);
    let facts = backend.live_facts().expect("the backend publishes its own watch");
    assert_eq!(
        *facts.borrow(),
        LiveFacts {
            max_context: 8192,
            known_ctx: 0,
            batch: 0
        },
        "G1 before the start: the seed is there"
    );

    let (report, mut spawned) = spawn_report();
    let outcome = bounded!(backend.start(&spec(&modes, &[]), Generation(1), report));
    let Err(error) = outcome else {
        panic!("a `READY 0` engine names no usable context and must fail the start, got Ok");
    };
    assert!(
        matches!(error, EngineError::Start(_)),
        "a zero context is a start failure, not {error:?}"
    );
    let child = bounded!(spawned.recv()).expect("the failed start's child was reported");
    let _guard = KillGuard::new(child.pids[0]);
    assert!(
        bounded!(wait_gone(child.pids[0])),
        "the failed start ended the child it forked"
    );

    assert_eq!(
        *facts.borrow(),
        LiveFacts {
            max_context: 0,
            known_ctx: 0,
            batch: 0
        },
        "P351 zeroed the seed at the claim and no READY published anything after it"
    );
}
