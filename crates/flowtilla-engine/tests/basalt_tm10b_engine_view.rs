//! TM10b-1 G1a: `BasaltBackend`'s own `engine_view` - the INFO words and the
//! conversation figures (logs/briefs/tm10b1-g1a.md).
//!
//! Python: the `/metrics` engine block spreads `ProcessEngine.info`
//! (basalt @ 0db0a4faa serve/service.py 1229-1235), `dict(engine.conversation)`
//! (service.py 1250) and `engine.conversation_totals` (service.py 1257-1262);
//! the figures are `{}` / `None` from each spawn (serve/engine/process.py
//! P322-325), merged per `CONV ` line (P532-535) and summed into
//! `conversation_totals` once a line carries `restored` (P536-541).
//!
//! The red: the trait's DEFAULT `engine_view` (crates/flowtilla-engine/src/
//! backend.rs) answers `Backend::engine_info()`'s `Unsupported` before the
//! first INFO word and carries no conversation figures at all - every test
//! here fails against it until `BasaltBackend` overrides `engine_view`.
//!
//! The harness is the construction half of `tests/basalt_la4_fix_fc_conv.rs`
//! (one running stub engine with its session task attached) and
//! `tests/basalt_tm9.rs` (the `ServedBasalt` side): every await sits under
//! [`bounded`], every started child carries a [`KillGuard`], and no test
//! unwraps (the workspace denies `unwrap`/`expect` outside tests' panic
//! helpers, and this file adds no allow). The stubs live in this file's data
//! dir (`tests/data/basalt_tm10b_engine_view/`); the VRAM numbers name the
//! `CONV ` lines the stub answers with, as in `tests/basalt_la4/conv_engine.sh`.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, EngineView, Generation, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::conv::ConvValue;
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::lines::Lines;
use flowtilla_engine::basalt::backend::session_task::{ByteSink, SinkMaker};
use flowtilla_engine::basalt::backend::state::RunState;
use flowtilla_engine::basalt::served::ServedBasalt;
use flowtilla_engine::process::tree;

/// The bound of every await.
const WAIT: Duration = Duration::from_secs(30);

/// The replica every test of this file names (`tests/basalt_tm9.rs`).
const REPLICA: u64 = 7;

/// One await under [`WAIT`]: a test that outlives it fails instead of hanging.
macro_rules! bounded {
    ($wait:expr) => {
        match tokio::time::timeout(WAIT, $wait).await {
            Ok(got) => got,
            Err(_elapsed) => panic!("the test outlived its bound of {} s", WAIT.as_secs()),
        }
    };
}

/// A scratch dir of one test under `logs/tmp/` (no `/tmp`; `logs/` is git-ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_tm10b_engine_view")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    match std::fs::create_dir_all(&dir) {
        Ok(()) => {}
        Err(e) => panic!("the scratch dir creates under logs/tmp: {e}"),
    }
    dir
}

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/basalt_tm10b_engine_view")
}

/// One of this run's own stub engines (`tests/data/basalt_tm10b_engine_view/`).
fn stub_path(which: &str) -> String {
    data_dir().join(which).display().to_string()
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

/// The test sink of the served harnesses (`tests/basalt_tm9.rs`).
fn plain_sinks() -> SinkMaker {
    Arc::new(|_, _| Box::new(ByteSink::new()))
}

/// The drop guard that ends the child when an assertion below fails
/// (`tests/basalt_la4_fix_fc_conv.rs`).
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

/// One running stub engine with its session task attached (the
/// `tests/basalt_la4_fix_fc_conv.rs` pattern: `start`, the [`Lines`] hand-off,
/// [`BasaltBackend::spawn_session`]).
struct Engine {
    backend: BasaltBackend,
    pid: u32,
    _guard: KillGuard,
}

impl Engine {
    /// Start `stub` (this run's own data dir), attach its session task.
    async fn start(name: &str, stub: &str) -> Self {
        let dir = scratch(name);
        let opts = options(&dir);
        let (backend, inbox) = BasaltBackend::new(stub_path(stub), dir, "engine", None, opts);
        let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
        let report: SpawnReport = Box::new(move |spawned| {
            let _ = tx.send(spawned);
        });
        let spec = LaunchSpec::new("A", "/packs/A.basalt");
        let ready = bounded!(backend.start(&spec, Generation(1), report))
            .unwrap_or_else(|err| panic!("the stub reaches READY: {err:?}"));
        let spawned = seen
            .try_recv()
            .unwrap_or_else(|err| panic!("on_spawn ran before start returned: {err}"));
        let guard = KillGuard::new(spawned.pids[0]);
        let lines: Lines = inbox
            .try_recv()
            .unwrap_or_else(|err| panic!("the Lines were handed out: {err}"));
        match backend.spawn_session(lines, &ready, REPLICA, plain_sinks()) {
            Some(_) => {}
            None => panic!("the task attaches to the running process"),
        }
        Self {
            backend,
            pid: spawned.pids[0],
            _guard: guard,
        }
    }

    /// One `VRAM <n>` command: the stub answers it with its `CONV ` line, so
    /// this is the test's door for the figures (as in `tests/basalt_la4_fix_fc_conv.rs`).
    async fn trigger(&self, n: u64) {
        bounded!(self.backend.vram(n)).unwrap_or_else(|err| panic!("the stub answers the VRAM {n} command: {err:?}"));
    }

    /// Wait for the backend's live figures to satisfy `property` (the figures
    /// arrive on the session task's clock; the wait only gives them time, the
    /// caller's assert is the property).
    async fn wait_figures(&self, property: impl Fn(&BasaltBackend) -> bool) {
        let started = std::time::Instant::now();
        while !property(&self.backend) {
            assert!(started.elapsed() < WAIT, "the figures never arrived");
            bounded!(tokio::time::sleep(Duration::from_millis(10)));
        }
    }

    /// The child is killed and the state says `Exited` (the owner thread sees
    /// the death; no close ladder runs, so nothing but a spawn can clear the
    /// figures before the next assertion).
    async fn kill_and_wait_exited(&self) {
        let _ = Command::new("kill").args(["-9", &self.pid.to_string()]).status();
        let started = std::time::Instant::now();
        while !matches!(self.backend.state(), RunState::Exited { .. }) {
            assert!(started.elapsed() < WAIT, "the killed child never reached Exited");
            bounded!(tokio::time::sleep(Duration::from_millis(10)));
        }
    }

    /// One more `start` over the dead process (Python's per-process reset,
    /// `serve/engine/process.py` P468): generation 2, its pid under a new
    /// [`KillGuard`] the caller holds.
    async fn respawn(&self) -> u32 {
        let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
        let report: SpawnReport = Box::new(move |spawned| {
            let _ = tx.send(spawned);
        });
        let spec = LaunchSpec::new("A", "/packs/A.basalt");
        bounded!(self.backend.start(&spec, Generation(2), report))
            .unwrap_or_else(|err| panic!("generation 2 reaches READY: {err:?}"));
        seen.try_recv()
            .unwrap_or_else(|err| panic!("on_spawn ran before start returned: {err}"))
            .pids[0]
    }

    /// The live figures, as `engine_view` answers them.
    async fn view(&self) -> EngineView {
        bounded!(self.backend.engine_view()).unwrap_or_else(|err| panic!("engine_view: {err:?}"))
    }
}

/// Before any INFO word the view is `Ok` with EMPTY figures: Python's `info` is
/// `{}` from each spawn (P323) and the conversation figures still show - the
/// `Unsupported` of [`Backend::engine_info`] (TM9's gate) does NOT reach the
/// view. Red: the default `engine_view` propagates that `Unsupported`.
#[tokio::test]
async fn before_any_info_word_the_view_is_ok_with_empty_figures() {
    let engine = Engine::start("no_info", "silent_engine.py").await;
    let view = engine.view().await;
    assert!(
        view.info.is_empty(),
        "no INFO word yet: Python's `info` is `{{}}` (P323), got {}",
        serde_json::to_string(&view.info).unwrap_or_else(|err| panic!("info serialises: {err}"))
    );
    assert!(view.conversation.is_empty(), "no CONV line yet: the figures are empty");
    assert_eq!(view.conversation_totals, None, "no restore came: the totals are None");
    assert_eq!(view.console_prom_totals, None, "no console port: the totals stay None");
    assert_eq!(
        view.prefill_tok_s_mean, None,
        "this run fills the rate later: it stays None"
    );
}

/// After INFO words the view's `info` is `engine_info()`'s map exactly: same
/// keys, same order, same values (the byte-for-byte text of both).
#[tokio::test]
async fn engine_view_info_equals_engine_info_after_info_words() {
    let engine = Engine::start("info", "view_engine.py").await;
    let info =
        bounded!(engine.backend.engine_info()).unwrap_or_else(|err| panic!("the start-up's INFO words: {err:?}"));
    let view = engine.view().await;
    assert!(
        !view.info.is_empty(),
        "the stub's INFO words arrived (an empty pair would compare equal otherwise)"
    );
    let got = serde_json::to_string(&view.info).unwrap_or_else(|err| panic!("info serialises: {err}"));
    let want = serde_json::to_string(&info).unwrap_or_else(|err| panic!("info serialises: {err}"));
    assert_eq!(got, want, "the view's `info` is `engine_info()`'s map, byte for byte");
}

/// After two CONV lines the view's `conversation` carries the keys in the order
/// they FIRST appeared, the second line's value for the key it overrides, ints
/// as JSON ints and floats as JSON floats (P532-535, service.py 1250).
#[tokio::test]
async fn engine_view_conversation_keeps_first_seen_order_and_types() {
    let engine = Engine::start("conv", "view_engine.py").await;
    engine.trigger(1).await;
    engine.trigger(2).await;
    engine.wait_figures(|backend| backend.conversation().len() == 5).await;
    let view = engine.view().await;
    let keys: Vec<&str> = view.conversation.keys().map(String::as_str).collect();
    assert_eq!(
        keys,
        ["parked", "bytes", "cache_ms", "evictions", "hits_ms"],
        "the keys in the order they first appeared (Python's dict order)"
    );
    let get = |key: &str| {
        view.conversation
            .get(key)
            .unwrap_or_else(|| panic!("the key {key} is in the map"))
            .clone()
    };
    let parked = get("parked");
    assert!(parked.is_i64(), "parked is a JSON int");
    assert_eq!(parked.as_i64(), Some(9), "the second line overrode parked (6 -> 9)");
    let bytes = get("bytes");
    assert!(bytes.is_i64(), "bytes is a JSON int");
    assert_eq!(bytes.as_i64(), Some(100), "bytes kept the first line's value");
    let cache_ms = get("cache_ms");
    assert!(cache_ms.is_f64(), "cache_ms is a JSON float");
    assert_eq!(cache_ms.as_f64(), Some(1.5), "cache_ms kept the first line's value");
    let evictions = get("evictions");
    assert!(evictions.is_i64(), "evictions is a JSON int");
    assert_eq!(evictions.as_i64(), Some(0), "evictions kept the first line's value");
    let hits_ms = get("hits_ms");
    assert!(hits_ms.is_f64(), "hits_ms is a JSON float");
    assert_eq!(hits_ms.as_f64(), Some(2.5), "the second line added hits_ms");
}

/// After a CONV line with `restored`: `conversation_totals` is the three keys
/// in order (`restores`, `restored_tokens`, `restored_ms`, P536-541) with the
/// summed values, and `restored_ms` serialises as a float even when 0 (`0.0`).
#[tokio::test]
async fn engine_view_conversation_totals_are_the_three_keys_in_order() {
    let engine = Engine::start("totals", "view_engine.py").await;
    engine.trigger(3).await;
    engine
        .wait_figures(|backend| backend.conversation_totals().is_some())
        .await;
    let view = engine.view().await;
    let totals = view
        .conversation_totals
        .unwrap_or_else(|| panic!("the totals arrived: the view carries them"));
    let keys: Vec<&str> = totals.keys().map(String::as_str).collect();
    assert_eq!(
        keys,
        ["restores", "restored_tokens", "restored_ms"],
        "the three keys in exactly that order (process.py P536-541)"
    );
    let get = |key: &str| {
        totals
            .get(key)
            .unwrap_or_else(|| panic!("the key {key} is in the totals"))
            .clone()
    };
    let restores = get("restores");
    assert!(restores.is_i64(), "restores is a JSON int");
    assert_eq!(restores.as_i64(), Some(1), "one line carried `restored`");
    let tokens = get("restored_tokens");
    assert!(tokens.is_i64(), "restored_tokens is a JSON int");
    assert_eq!(tokens.as_i64(), Some(7), "the line's restored tokens summed");
    let ms = get("restored_ms");
    assert!(ms.is_f64(), "restored_ms is a JSON float");
    assert_eq!(ms.as_f64(), Some(0.0), "the line's restored_ms summed");
    let text = serde_json::to_string(&totals).unwrap_or_else(|err| panic!("totals serialise: {err}"));
    assert_eq!(
        text, "{\"restores\":1,\"restored_tokens\":7,\"restored_ms\":0.0}",
        "a zero `restored_ms` still serialises as a float (`0.0`), in key order"
    );
}

/// Through `ServedBasalt` (the wrapper) the view is the backend's view: the
/// same figures, byte for byte (served.rs forwards `engine_view`; a default
/// body there would hide the backend's own figures).
#[tokio::test]
async fn engine_view_through_served_basalt_matches_the_backend() {
    let direct = Engine::start("served_direct", "view_engine.py").await;
    let dir = scratch("served_wrapper");
    let opts = options(&dir);
    let (backend, inbox) = BasaltBackend::new(stub_path("view_engine.py"), dir, "engine", None, opts);
    let served = ServedBasalt::new(backend, inbox, REPLICA, plain_sinks());
    let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
    let report: SpawnReport = Box::new(move |spawned| {
        let _ = tx.send(spawned);
    });
    let spec = LaunchSpec::new("A", "/packs/A.basalt");
    bounded!(served.start(&spec, Generation(1), report))
        .unwrap_or_else(|err| panic!("the stub reaches READY: {err:?}"));
    let spawned = seen
        .try_recv()
        .unwrap_or_else(|err| panic!("on_spawn ran before start returned: {err}"));
    let _guard = KillGuard::new(spawned.pids[0]);

    direct.trigger(1).await;
    direct.trigger(2).await;
    bounded!(served.vram(1)).unwrap_or_else(|err| panic!("the stub answers VRAM 1: {err:?}"));
    bounded!(served.vram(2)).unwrap_or_else(|err| panic!("the stub answers VRAM 2: {err:?}"));

    direct.wait_figures(|backend| backend.conversation().len() == 5).await;
    let started = std::time::Instant::now();
    let served_view = loop {
        let view = bounded!(served.engine_view()).unwrap_or_else(|err| panic!("the served view: {err:?}"));
        if view.conversation.len() == 5 {
            break view;
        }
        assert!(started.elapsed() < WAIT, "the served figures never arrived");
        bounded!(tokio::time::sleep(Duration::from_millis(10)));
    };

    let direct_view = direct.view().await;
    assert_eq!(
        direct_view.conversation.len(),
        5,
        "the direct figures arrived (an equal-but-empty pair would pass otherwise)"
    );
    assert_eq!(served_view, direct_view, "the wrapper answers the backend's figures");
}

/// After a respawn the figures are back to empty (`{}`, `None`): Python's
/// per-process reset re-runs on every start (`__init__`, P324-325, P468), so
/// the dead process's figures never reach the new one. The child dies on its
/// own (kill -9, no close ladder), so ONLY the spawn's reset can clear them.
#[tokio::test]
async fn engine_view_figures_are_reset_at_respawn() {
    let engine = Engine::start("respawn", "view_engine.py").await;
    engine.trigger(1).await;
    engine.trigger(3).await;
    engine
        .wait_figures(|backend| backend.conversation_totals().is_some() && backend.conversation().len() == 6)
        .await;
    let before = engine.view().await;
    assert!(!before.conversation.is_empty(), "the first process's figures are there");
    assert!(before.conversation_totals.is_some(), "and its totals too");

    engine.kill_and_wait_exited().await;
    let pid2 = engine.respawn().await;
    let _guard2 = KillGuard::new(pid2);

    let after = engine.view().await;
    assert!(
        after.conversation.is_empty(),
        "a new engine process starts with `conversation = {{}}` (P324): got {}",
        serde_json::to_string(&after.conversation).unwrap_or_else(|err| panic!("conv serialises: {err}"))
    );
    assert_eq!(
        after.conversation_totals, None,
        "and its totals fresh: `conversation_totals = None` (P325)"
    );
}

/// A float JSON cannot hold (infinite here) is kept out of the map as `null`
/// in its place: the brief's rule for NaN/infinite figures (the /metrics layer
/// carries such floats separately; nothing here invents that mechanism).
#[tokio::test]
async fn engine_view_writes_null_where_json_cannot_hold_a_float() {
    let engine = Engine::start("null_float", "view_engine.py").await;
    engine.trigger(1).await;
    engine.trigger(4).await;
    engine
        .wait_figures(|backend| {
            backend
                .conversation()
                .iter()
                .any(|(key, value)| key == "cache_ms" && matches!(value, ConvValue::Float(f) if !f.is_finite()))
        })
        .await;
    let view = engine.view().await;
    assert_eq!(
        view.conversation.get("cache_ms"),
        Some(&serde_json::Value::Null),
        "the infinite `cache_ms` is `null` in its place"
    );
}
