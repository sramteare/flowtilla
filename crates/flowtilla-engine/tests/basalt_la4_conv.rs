//! LA4 run R5a (logs/briefs/la4-r5a-conv-figures.md): the conversation
//! cache's figures - every `ConvLine` and `Lifetime` test of
//! `serve/tests/test_console_figures.py` 25-127, over the conv stub engine
//! (`tests/basalt_la4/conv_engine.sh`, the FAKE of 46-57 adapted to the
//! control commands: `VRAM 1` speaks the park line, `VRAM 2` the restore
//! line, where the Python reads `PARK` / `PARK2`).
//!
//! The one test with a ported name but no ported difference:
//! `test_the_figures_come_the_same_without_a_log_file` - this backend always
//! keeps its engine log, so the Python's `log=None` variant is simply the
//! same start twice.
//!
//! No `unwrap` and no `expect` here: every fallible step answers through a
//! `match`. Every await sits under [`bounded`] and every started child
//! carries a [`KillGuard`], as in `tests/basalt_la4_side.rs`.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::conv::{conversation_facts, ConvTotals, ConvValue};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::lines::Lines;
use flowtilla_engine::basalt::backend::session_task::{ByteSink, SilenceBounds, SinkMaker};
use flowtilla_engine::basalt::backend::state::Bounds;
use flowtilla_engine::process::tree;

/// The bound of every await and of the figures' arrival.
const WAIT: Duration = Duration::from_secs(30);

/// The replica every lease of this file names.
const REPLICA: u64 = 7;

/// The park line of the Python test file (line 26).
const PARK: &str = "CONV parked=6 bytes=13314398618 evictions=3";

/// The restore line of the Python test file (line 27).
const RESTORE: &str = "CONV parked=5 bytes=12000000000 evictions=1 restored=187342 restored_ms=912.3";

/// One await under [`WAIT`]: a test that outlives it fails instead of hanging.
macro_rules! bounded {
    ($wait:expr) => {
        match tokio::time::timeout(WAIT, $wait).await {
            Ok(got) => got,
            Err(_elapsed) => panic!("the test stayed inside its bound"),
        }
    };
}

/// An `int()` figure.
fn i(value: i64) -> ConvValue {
    ConvValue::Int(value)
}

/// A `float()` figure.
fn f(value: f64) -> ConvValue {
    ConvValue::Float(value)
}

/// An expected fact list, in the dict's insertion order.
fn facts(words: &[(&str, ConvValue)]) -> Vec<(String, ConvValue)> {
    words.iter().map(|(key, value)| ((*key).to_string(), *value)).collect()
}

/// The park line's own three figures, as the stub speaks them.
fn parked() -> Vec<(String, ConvValue)> {
    facts(&[("parked", i(6)), ("bytes", i(13_314_398_618)), ("evictions", i(3))])
}

/// The merged figures after `PARK`, then the restore line: the park's keys
/// updated in place, the restore's appended (a Python dict's order).
fn merged() -> Vec<(String, ConvValue)> {
    facts(&[
        ("parked", i(5)),
        ("bytes", i(12_000_000_000)),
        ("evictions", i(1)),
        ("restored", i(187_342)),
        ("restored_ms", f(912.3)),
    ])
}

/// A scratch dir of one test under `logs/tmp/` (no `/tmp`; `logs/` is git-ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_la4_conv")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    match std::fs::create_dir_all(&dir) {
        Ok(()) => {}
        Err(e) => panic!("the scratch dir creates under logs/tmp: {e}"),
    }
    dir
}

fn stub_bin() -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/basalt_la4/conv_engine.sh")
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

/// One running SOLO conv-stub engine with its session task attached.
struct Engine {
    backend: BasaltBackend,
    dir: PathBuf,
    _guard: KillGuard,
}

impl Engine {
    async fn start(name: &str) -> Self {
        let dir = scratch(name);
        let (backend, inbox) = BasaltBackend::new(stub_bin(), dir.clone(), "engine", None, options(&dir));
        let backend = backend.with_bounds(Bounds {
            ready_s: Duration::from_secs(10),
            quit_s: Duration::from_secs(1),
            term_s: Duration::from_secs(1),
            kill_s: Duration::from_secs(2),
        });
        let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
        let report: SpawnReport = Box::new(move |spawned| {
            let _ = tx.send(spawned);
        });
        let spec = LaunchSpec::new("A", "/packs/A.basalt");
        let ready = match bounded!(backend.start(&spec, Generation(1), report)) {
            Ok(ready) => ready,
            Err(e) => panic!("the stub reaches READY: {e:?}"),
        };
        let spawned = match seen.try_recv() {
            Ok(spawned) => spawned,
            Err(e) => panic!("on_spawn ran before start returned: {e:?}"),
        };
        let guard = KillGuard::new(spawned.pids[0]);
        let lines: Lines = match inbox.try_recv() {
            Ok(lines) => lines,
            Err(e) => panic!("the Lines were handed out: {e:?}"),
        };
        if backend
            .spawn_session_with(lines, &ready, REPLICA, sinks(), SilenceBounds::production())
            .is_none()
        {
            panic!("the task attaches to the running process");
        }
        Self {
            backend,
            dir,
            _guard: guard,
        }
    }

    /// Python's `park`: the stub answers the trigger with the park line.
    async fn park(&self) {
        self.trigger(1).await;
    }

    /// Python's `PARK2`: the stub answers the trigger with the restore line.
    async fn park2(&self) {
        self.trigger(2).await;
    }

    /// One `VRAM <n>` command: the test's stdin door through the session task.
    async fn trigger(&self, n: u64) {
        match bounded!(self.backend.vram(Some(n))) {
            Ok(()) => {}
            Err(e) => panic!("the stub answers the VRAM {n} command: {e:?}"),
        }
    }

    /// Python's `wait`: the figures are the backend's own, so this polls
    /// them until they arrived or the rounds ran out.
    async fn wait(&self, want: Vec<(String, ConvValue)>) {
        for _ in 0..100 {
            if self.backend.conversation() == want {
                return;
            }
            bounded!(tokio::time::sleep(Duration::from_millis(50)));
        }
        panic!("the figures did not arrive: got {:?}", self.backend.conversation());
    }

    /// Python's `engine.unload()`.
    async fn unload(&self) {
        match bounded!(self.backend.unload()) {
            Ok(()) => {}
            Err(e) => panic!("unload ends the stub: {e:?}"),
        }
    }
}

/// The park line's figures: three ints, no totals.
#[test]
fn a_park_line() {
    assert_eq!(
        conversation_facts(PARK),
        facts(&[("parked", i(6)), ("bytes", i(13_314_398_618)), ("evictions", i(3))])
    );
}

/// The restore line's figures: four ints and the one `_ms` float.
#[test]
fn a_restore_line() {
    assert_eq!(
        conversation_facts(RESTORE),
        facts(&[
            ("parked", i(5)),
            ("bytes", i(12_000_000_000)),
            ("evictions", i(1)),
            ("restored", i(187_342)),
            ("restored_ms", f(912.3)),
        ])
    );
}

/// The line that also carries the refused count.
#[test]
fn a_line_with_the_refused_count() {
    assert_eq!(
        conversation_facts("CONV parked=0 bytes=0 evictions=0 refused=942"),
        facts(&[
            ("parked", i(0)),
            ("bytes", i(0)),
            ("evictions", i(0)),
            ("refused", i(942))
        ])
    );
}

/// A word whose value is not a number is skipped.
#[test]
fn a_word_that_is_not_a_number_is_skipped() {
    assert_eq!(conversation_facts("CONV parked=2 bytes=x"), facts(&[("parked", i(2))]));
}

/// A word table over Python's `conversation_facts`, the expected value read
/// off the printed answer of this command:
///
/// `(basalt @ 0db0a4faa) <basalt>/.venv/bin/python -I -B -c "import sys; sys.path.insert(0, '<basalt>'); from serve.engine.process import conversation_facts as f; print(f('CONV a=+5 b=1_000 c_ms=inf d=1.5 e= =3 f_ms=.5 a=7 g=_1 h_ms=1e3 i=5. j_ms=-.5 k=-7 l_ms=INF m=0x10 n_ms=_1 o=1__0 p=1_ q_ms=1.5e-3 r_ms=5 s_ms=INFINITY t=+0 u_ms=. v_ms=1.2.3 w_ms=1_e5 x_ms=9 y=zz z_ms=2 _ms=3'))"`
///
/// which printed: `{'a': 7, 'b': 1000, 'c_ms': inf, '': 3, 'f_ms': 0.5, 'h_ms': 1000.0, 'j_ms': -0.5, 'k': -7, 'l_ms': inf, 'q_ms': 0.0015, 'r_ms': 5.0, 's_ms': inf, 't': 0, 'x_ms': 9.0, 'z_ms': 2.0, '_ms': 3.0}`
#[test]
fn the_word_table() {
    let line = "CONV a=+5 b=1_000 c_ms=inf d=1.5 e= =3 f_ms=.5 a=7 g=_1 h_ms=1e3 i=5. j_ms=-.5 \
                k=-7 l_ms=INF m=0x10 n_ms=_1 o=1__0 p=1_ q_ms=1.5e-3 r_ms=5 s_ms=INFINITY t=+0 \
                u_ms=. v_ms=1.2.3 w_ms=1_e5 x_ms=9 y=zz z_ms=2 _ms=3";
    assert_eq!(
        conversation_facts(line),
        facts(&[
            ("a", i(7)),
            ("b", i(1000)),
            ("c_ms", f(f64::INFINITY)),
            ("", i(3)),
            ("f_ms", f(0.5)),
            ("h_ms", f(1000.0)),
            ("j_ms", f(-0.5)),
            ("k", i(-7)),
            ("l_ms", f(f64::INFINITY)),
            ("q_ms", f(0.0015)),
            ("r_ms", f(5.0)),
            ("s_ms", f(f64::INFINITY)),
            ("t", i(0)),
            ("x_ms", f(9.0)),
            ("z_ms", f(2.0)),
            ("_ms", f(3.0)),
        ])
    );
}

/// Python's `test_a_conv_line_feeds_the_figures_and_unloading_clears_them`:
/// empty at the start, the park's figures after the line, empty again after
/// the close (P2240).
#[tokio::test]
async fn a_conv_line_feeds_the_figures_and_unloading_clears_them() {
    let engine = Engine::start("feeds-and-clears").await;
    assert!(
        engine.backend.conversation().is_empty(),
        "a fresh engine has no figures"
    );
    engine.park().await;
    engine.wait(parked()).await;
    engine.unload().await;
    assert!(engine.backend.conversation().is_empty(), "unload clears them");
    let _ = engine.dir;
}

/// Python's `test_the_figures_come_the_same_without_a_log_file`: this backend
/// always keeps its engine log (no `log=None` start), so the variant IS the
/// same start - the figures arrive the same either way.
#[tokio::test]
async fn the_figures_come_the_same_without_a_log_file() {
    let engine = Engine::start("figures-no-log-file").await;
    engine.park().await;
    engine.wait(parked()).await;
    let _ = engine.dir;
}

/// Python's `test_a_restore_line_adds_to_the_park_figures`: the park's keys
/// updated by the restore line, the restore's own keys appended.
#[tokio::test]
async fn a_restore_line_adds_to_the_park_figures() {
    let engine = Engine::start("restore-adds").await;
    engine.park().await;
    engine.wait(parked()).await;
    engine.park2().await;
    engine.wait(merged()).await;
    let _ = engine.dir;
}

/// Python's `test_restore_totals_accumulate_without_double_counting_parks`:
/// the totals wait for the first restore, one park after it counts no
/// restore again, the second restore accumulates - and the close clears all.
#[tokio::test]
async fn restore_totals_accumulate_without_double_counting_parks() {
    let engine = Engine::start("totals-accumulate").await;
    assert_eq!(engine.backend.conversation_totals(), None, "no restore has come yet");
    engine.park().await;
    engine.wait(parked()).await;
    assert_eq!(engine.backend.conversation_totals(), None, "a park totals nothing");
    engine.park2().await;
    engine.wait(merged()).await;
    engine.park().await;
    engine
        .wait(facts(&[
            ("parked", i(6)),
            ("bytes", i(13_314_398_618)),
            ("evictions", i(3)),
            ("restored", i(187_342)),
            ("restored_ms", f(912.3)),
        ]))
        .await;
    let Some(first) = engine.backend.conversation_totals() else {
        panic!("the restore's totals are there")
    };
    let one = ConvTotals {
        restores: 1,
        restored_tokens: 187_342,
        restored_ms: 912.3,
    };
    assert_eq!(first, one);
    engine.park2().await;
    engine.wait(merged()).await;
    let Some(second) = engine.backend.conversation_totals() else {
        panic!("the totals are still there")
    };
    assert_eq!(second.restores, 2);
    assert_eq!(second.restored_tokens, 187_342 * 2);
    let doubled = (second.restored_ms - 912.3 * 2.0).abs();
    assert!(doubled < 1e-9, "the seconds accumulate: {second:?}");
    engine.unload().await;
    assert_eq!(engine.backend.conversation_totals(), None, "unload clears the totals");
    let _ = engine.dir;
}
