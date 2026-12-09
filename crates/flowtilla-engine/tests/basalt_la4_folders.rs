//! LA4 run R5b part 1: the folder half of `check_models`
//! (`basalt @ 0db0a4faa, serve/server.py` 526-541 - the alias half is
//! `flowtilla_config::schema::check_duplicate_aliases`, not this port).
//!
//! The three tests below mirror the three shapes of
//! `serve/tests/test_router.py` 1014-1017; the table then walks the
//! flag-word rules. EVERY expected answer here is the verbatim verdict of
//! the REAL Python `check_models`: `logs/runs/la4-r5b-oracle.py` runs it
//! (basalt @ 0db0a4faa, `.venv/bin/python -I -B`) on exactly these inputs
//! and printed them - what the Rust port produces is never the
//! expectation.
//!
//! Part 3 joins at the bottom: a disk-tier conversation folder deleted
//! while the router runs heals on the next load (the deliberate divergence
//! from `serve/engine/modelfile.py` 107, `folders::ensure_conversation_dir`).
//! These tests run the real stub behind [`BasaltBackend::start`]; every
//! await sits under [`bounded`] and every child carries a [`KillGuard`].

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::folders::{check_conversation_folders, ModelLaunches};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::process::tree;

/// One model of the config: its alias and the engine words of its
/// replicas.
fn model(alias: &str, replicas: Vec<Vec<String>>) -> ModelLaunches {
    ModelLaunches {
        alias: alias.to_string(),
        replicas,
    }
}

/// The engine words of a disk-tier conversation folder, in the order of
/// `test_router.py` 1014; `None` leaves the flag out.
fn words(budget: Option<&str>, dir: Option<&str>) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(budget) = budget {
        out.extend(["--conversation-cache-disk-mib".to_string(), budget.to_string()]);
    }
    if let Some(dir) = dir {
        out.extend(["--conversation-cache-dir".to_string(), dir.to_string()]);
    }
    out
}

/// `test_router.py` 1014-1016: two models on one folder - the exact text of
/// P541, the later alias first and the first-naming alias second.
#[test]
fn two_models_cannot_share_their_conversation_folder() {
    let shared = words(Some("100"), Some("/x"));
    let models = vec![model("A", vec![shared.clone()]), model("B", vec![shared])];
    assert_eq!(
        check_conversation_folders(&models),
        Err("--config: B and A share the conversation folder /x: give each its own".to_string())
    );
}

/// `test_router.py` 1017: the second model without engine words - the mock
/// engine's empty replica - names no folder and never clashes.
#[test]
fn a_model_without_engine_words_never_clashes() {
    let shared = words(Some("100"), Some("/x"));
    let models = vec![model("A", vec![shared]), model("B", vec![Vec::new()])];
    assert_eq!(check_conversation_folders(&models), Ok(()));
}

/// Both models without words (the same shapes on 1013, folder side): no
/// folder is named at all.
#[test]
fn models_without_words_name_no_folder() {
    let models = vec![model("A", vec![Vec::new()]), model("B", vec![Vec::new()])];
    assert_eq!(check_conversation_folders(&models), Ok(()));
}

/// One table row: the config and the verbatim answer the real
/// `check_models` gave it (logs/runs/la4-r5b-oracle.py, as printed).
struct Case {
    name: &'static str,
    models: Vec<ModelLaunches>,
    expected: Option<&'static str>,
}

/// The flag-word rules, each expected answer the oracle's own verdict:
/// the `"000"` STRING compare of P540 (the empty word is `"0"`), the
/// missing flag, the empty folder, one model's replicas sharing their
/// folder, a pool replica clashing with an earlier model, and a flag
/// given twice (the LAST word wins).
#[test]
fn the_flag_word_table() {
    let shared = words(Some("100"), Some("/x"));
    let mut twice = words(Some("100"), Some("/x"));
    twice.extend(["--conversation-cache-dir".to_string(), "/y".to_string()]);
    let cases = [
        Case {
            name: "000 counts (STRING compare)",
            models: vec![
                model("A", vec![words(Some("000"), Some("/x"))]),
                model("B", vec![words(Some("000"), Some("/x"))]),
            ],
            expected: Some("--config: B and A share the conversation folder /x: give each its own"),
        },
        Case {
            name: "empty budget is \"0\"",
            models: vec![
                model("A", vec![words(Some(""), Some("/x"))]),
                model("B", vec![words(Some(""), Some("/x"))]),
            ],
            expected: None,
        },
        Case {
            name: "missing budget",
            models: vec![
                model("A", vec![words(None, Some("/x"))]),
                model("B", vec![words(None, Some("/x"))]),
            ],
            expected: None,
        },
        Case {
            name: "missing dir",
            models: vec![
                model("A", vec![words(Some("100"), None)]),
                model("B", vec![words(Some("100"), None)]),
            ],
            expected: None,
        },
        Case {
            name: "empty dir",
            models: vec![
                model("A", vec![words(Some("100"), Some(""))]),
                model("B", vec![words(Some("100"), Some(""))]),
            ],
            expected: None,
        },
        Case {
            name: "two replicas of one model share their folder",
            models: vec![model("A", vec![shared.clone(), shared.clone()])],
            expected: None,
        },
        Case {
            name: "a pool's second replica clashes with an earlier model",
            models: vec![
                model("A", vec![shared]),
                model(
                    "B",
                    vec![words(Some("100"), Some("/y")), words(Some("100"), Some("/x"))],
                ),
            ],
            expected: Some("--config: B and A share the conversation folder /x: give each its own"),
        },
        Case {
            name: "the dir flag given twice: the last word wins",
            models: vec![
                model("A", vec![twice]),
                model("B", vec![words(Some("100"), Some("/y"))]),
            ],
            expected: Some("--config: B and A share the conversation folder /y: give each its own"),
        },
    ];
    for case in &cases {
        let got = check_conversation_folders(&case.models);
        match case.expected {
            None => assert_eq!(got, Ok(()), "{}", case.name),
            Some(text) => assert_eq!(got, Err(text.to_string()), "{}", case.name),
        }
    }
}

/// The bound of every part 3 await: the longest thing is the stub's READY.
const WAIT: Duration = Duration::from_secs(25);

/// One await under [`WAIT`]: a test that outlives it fails instead of
/// hanging.
macro_rules! bounded {
    ($wait:expr) => {
        match tokio::time::timeout(WAIT, $wait).await {
            Ok(outcome) => outcome,
            Err(_) => panic!("the test stayed inside its bound"),
        }
    };
}

/// A scratch dir of one test under `logs/tmp/` (no `/tmp`; `logs/` is
/// git-ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_la4_folders")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap_or_else(|why| panic!("the scratch dir creates under logs/tmp: {why}"));
    dir
}

/// One of the engine stubs of `tests/basalt_la4/`, as the absolute
/// `engine_bin` a [`BasaltBackend`] is built with.
fn stub_bin(name: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/basalt_la4")
        .join(name)
        .display()
        .to_string()
}

/// The server's own switches: nothing on, no vision.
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

/// The engine words of a disk-tier launch naming one conversation folder.
fn cache_words(conv: &Path) -> Vec<String> {
    vec![
        "--conversation-cache-disk-mib".to_string(),
        "100".to_string(),
        "--conversation-cache-dir".to_string(),
        conv.display().to_string(),
    ]
}

/// The spawn report: the [`Spawned`] it was handed, as a channel the test
/// reads once `start` returns.
fn spawn_report() -> (SpawnReportIn, std::sync::mpsc::Receiver<Spawned>) {
    let (tx, rx) = std::sync::mpsc::channel();
    (SpawnReportIn(tx), rx)
}

struct SpawnReportIn(std::sync::mpsc::Sender<Spawned>);

impl SpawnReportIn {
    fn into_report(self) -> SpawnReport {
        Box::new(move |spawned| {
            let _ = self.0.send(spawned);
        })
    }
}

/// The drop guard every started child gets: an assertion failing below
/// still ends the child on unwind.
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

/// Start the stub under `generation`, returning its spawn report.
async fn load(backend: &BasaltBackend, spec: &LaunchSpec, generation: u64) -> Spawned {
    let (report, seen) = spawn_report();
    bounded!(backend.start(spec, Generation(generation), report.into_report()))
        .unwrap_or_else(|why| panic!("the stub reaches READY (generation {generation}): {why:?}"));
    seen.try_recv()
        .unwrap_or_else(|why| panic!("on_spawn ran before start returned: {why}"))
}

/// One backend over the stub, logging to `<root>/m`.
fn backend(root: &Path) -> BasaltBackend {
    let opts = options(root);
    let (backend, _inbox) = BasaltBackend::new(stub_bin("stub_engine.sh"), root.join("m"), "engine", None, opts);
    backend
}

/// The part 3 shape: load, unload, delete `<root>/m` completely, load
/// again - the second load must succeed, and after it the log file and the
/// conversations folder exist with mode 0o700.
#[tokio::test]
async fn a_deleted_folder_heals_on_the_next_load() {
    let root = scratch("heal");
    let log_dir = root.join("m");
    let conv = log_dir.join("conversations");
    let backend = backend(&root);
    let spec = LaunchSpec::new("A", "/packs/A.basalt").with_engine_words(cache_words(&conv));
    let spawned = load(&backend, &spec, 1).await;
    let _guard = KillGuard::new(spawned.pids[0]);
    bounded!(backend.unload()).unwrap_or_else(|why| panic!("QUIT ends the stub: {why:?}"));
    std::fs::remove_dir_all(&log_dir).unwrap_or_else(|why| panic!("the deleted shape sets up: {why}"));
    let spawned = load(&backend, &spec, 2).await;
    let _guard = KillGuard::new(spawned.pids[0]);
    assert!(
        log_dir.join("engine.log").is_file(),
        "the log file is back after the delete"
    );
    let meta = std::fs::metadata(&conv).unwrap_or_else(|why| panic!("the conversations folder is back: {why}"));
    assert!(meta.is_dir(), "the healed path is a directory");
    assert_eq!(
        meta.permissions().mode() & 0o777,
        0o700,
        "the healed folder is created 0o700"
    );
    bounded!(backend.unload()).unwrap_or_else(|why| panic!("QUIT ends the stub: {why:?}"));
}

/// A folder that already exists is left exactly as it is: a load over a
/// 0o750 folder still finds it 0o750 - never chmod'ed.
#[tokio::test]
async fn an_existing_folder_keeps_its_mode() {
    let root = scratch("mode");
    let conv = root.join("m/conversations");
    std::fs::create_dir_all(&conv).unwrap_or_else(|why| panic!("the existing folder sets up: {why}"));
    std::fs::set_permissions(&conv, std::fs::Permissions::from_mode(0o750))
        .unwrap_or_else(|why| panic!("the 0o750 mode sets: {why}"));
    let backend = backend(&root);
    let spec = LaunchSpec::new("A", "/packs/A.basalt").with_engine_words(cache_words(&conv));
    let spawned = load(&backend, &spec, 1).await;
    let _guard = KillGuard::new(spawned.pids[0]);
    let meta = std::fs::metadata(&conv).unwrap_or_else(|why| panic!("the folder still stands: {why}"));
    assert_eq!(
        meta.permissions().mode() & 0o777,
        0o750,
        "an existing folder is never chmod'ed"
    );
    bounded!(backend.unload()).unwrap_or_else(|why| panic!("QUIT ends the stub: {why:?}"));
}

/// A FILE at the conversation path: the load fails with an error naming
/// the path, and the file is still there afterwards - never removed,
/// never replaced.
#[tokio::test]
async fn a_file_at_the_folder_path_refuses_the_load() {
    let root = scratch("file");
    let log_dir = root.join("m");
    let conv = log_dir.join("conversations");
    std::fs::create_dir_all(&log_dir).unwrap_or_else(|why| panic!("the file's dir sets up: {why}"));
    std::fs::write(&conv, b"not a folder").unwrap_or_else(|why| panic!("the file sets up: {why}"));
    let backend = backend(&root);
    let spec = LaunchSpec::new("A", "/packs/A.basalt").with_engine_words(cache_words(&conv));
    let (report, seen) = spawn_report();
    match bounded!(backend.start(&spec, Generation(1), report.into_report())) {
        Err(EngineError::Start(note)) => {
            assert!(
                note.contains(&conv.display().to_string()),
                "the error names the path: {note}"
            );
        }
        Err(other) => panic!("a file where the folder belongs is a Start error, not {other:?}"),
        Ok(_ready) => {
            if let Ok(spawned) = seen.try_recv() {
                let _guard = KillGuard::new(spawned.pids[0]);
            }
            panic!("a file where the folder belongs must end the start");
        }
    }
    assert!(conv.is_file(), "the file is still there: never removed, never replaced");
}
