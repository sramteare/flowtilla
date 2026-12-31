//! EU2 step A: the engine version gate at the READY handshake. The engine prints
//! its version in an `INFO ... engine=<version>` line before `READY` (BUILD.json
//! beside the binary seeds it when the word is absent); an engine newer than
//! every verified range (at or past the newest range's end, 0.13.0; 0.10.x is
//! inside the v010 range and accepted) fails the start with the gate's own
//! words - naming the reported version and the newest verified range - unless
//! the model set the `allow-unverified-engine` override, and its child is
//! ended as every other failed start's child is (the stub writes its pid to a
//! file, and the refusal tests pin the process is gone).
//!
//! The stub is a shell script in the test's own scratch dir (the shape
//! `tests/basalt_la4/zero_ready_engine.sh` and the B6 retry stubs write at run
//! time): it writes its pid, prints the INFO line it is given (or none), answers
//! `READY 4096 stop`, then serves stdin until killed - so a start that WRONGLY
//! refuses or wrongly accepts leaves a process the test can name and end.
//!
//! Every await sits under [`bounded`] and every started child carries a
//! [`KillGuard`], as in `tests/basalt_la4_fix_la4_fa2_zero_ready.rs`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::state::{Bounds, RunState};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::process::tree;

/// The bound of every await.
const WAIT: Duration = Duration::from_secs(30);

/// The refusal's exact words for an engine `0.13.0` on model `A` - the message
/// shape [`flowtilla_engine::basalt::backend::life::BasaltBackend`]'s gate answers,
/// pinned byte for byte.
const REFUSED_0_13_0: &str = "engine 0.13.0 is newer than every verified version (the newest verified range is 0.11.0 up to, not including, 0.13.0); set allow-unverified-engine: true on model A to run it anyway";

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
        .join("../../logs/tmp/basalt_version_gate")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// The stub engine: it writes its pid to `<dir>/pid`, prints `info` when the test
/// gave one (the `INFO ... engine=<version>` word or whatever stands in its
/// place), answers `READY 4096 stop`, then serves stdin until killed. `build`
/// writes the BUILD.json beside it (the seed the gate reads when no `engine=`
/// word arrived).
fn stub(dir: &Path, name: &str, info: Option<&str>, build: Option<&str>) -> String {
    let body = format!(
        r#"echo "$$" > "{pid}"
{info}
echo "READY 4096 stop"
cat > /dev/null
"#,
        pid = dir.join("pid").display(),
        info = match info {
            Some(line) => format!("echo \"{line}\""),
            None => String::new(),
        },
    );
    let bin = dir.join(format!("{name}.sh"));
    let tmp = dir.join(format!("{name}.sh.tmp"));
    std::fs::write(&tmp, format!("#!/bin/sh\n{body}")).expect("writing the stub");
    std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o755)).expect("chmod on the stub");
    std::fs::rename(&tmp, &bin).expect("renaming the stub into place");
    if let Some(build) = build {
        std::fs::write(dir.join("BUILD.json"), build).expect("writing the BUILD.json");
    }
    bin.display().to_string()
}

/// The pid the stub wrote to its scratch dir.
fn stub_pid(dir: &Path) -> u32 {
    let text = std::fs::read_to_string(dir.join("pid")).expect("the stub wrote its pid");
    text.trim().parse().expect("the pid file holds a number")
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

/// The stub process is gone: its pid answers nothing any more.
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

/// The start's `EngineError::Start` text, or a panic naming the outcome.
fn start_text<T>(outcome: &flowtilla_engine::outcome::EngineResult<T>) -> String {
    match outcome {
        Ok(_) => panic!("the start was refused, got Ok"),
        Err(EngineError::Start(text)) => text.clone(),
        Err(other) => panic!("the start failure is a version refusal, not {other:?}"),
    }
}

/// A newer engine (`INFO engine=0.13.0`) fails the start with the gate's exact
/// words - both versions and the model named - and its child is ended: the pid
/// the stub wrote is gone and the backend reports it Exited.
#[tokio::test]
async fn a_newer_engine_version_is_refused_at_the_handshake() {
    let dir = scratch("refused");
    let bin = stub(&dir, "gate", Some("INFO engine=0.13.0"), None);
    let (backend, _inbox) = BasaltBackend::new(bin, dir.clone(), "engine", None, options(&dir));
    let backend = backend.with_bounds(bounds());
    let spec = LaunchSpec::new("A", "/packs/A.basalt");
    let (tx, _seen) = std::sync::mpsc::channel::<Spawned>();
    let report: SpawnReport = Box::new(move |spawned| {
        let _ = tx.send(spawned);
    });

    let outcome = bounded!(backend.start(&spec, Generation(1), report));
    let pid = stub_pid(&dir);
    let _guard = KillGuard::new(pid);
    assert_eq!(start_text(&outcome), REFUSED_0_13_0);
    assert!(
        bounded!(wait_gone(pid)),
        "the refused engine's process is ended (scratch {})",
        dir.display()
    );
    assert!(
        matches!(backend.state(), RunState::Exited { .. }),
        "the refused engine is reported Exited, not {:?}",
        backend.state()
    );
}

/// The same newer engine with `allow-unverified-engine` on the model: the start
/// goes on (the override the refusal's words name).
#[tokio::test]
async fn a_newer_engine_version_starts_with_the_override() {
    let dir = scratch("override");
    let bin = stub(&dir, "gate", Some("INFO engine=0.13.0"), None);
    let (backend, _inbox) = BasaltBackend::new(bin, dir.clone(), "engine", None, options(&dir));
    let backend = backend.with_bounds(bounds()).with_allow_unverified_engine(true);
    let spec = LaunchSpec::new("A", "/packs/A.basalt");
    let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
    let report: SpawnReport = Box::new(move |spawned| {
        let _ = tx.send(spawned);
    });

    let outcome = bounded!(backend.start(&spec, Generation(1), report));
    let ready = outcome.unwrap_or_else(|e| panic!("the override lets the newer engine start: {e:?}"));
    assert!(ready.max_context > 0, "the handshake reached READY: {ready:?}");
    let spawned = seen.try_recv().expect("the child was reported");
    let _guard = KillGuard::new(spawned.pids[0]);
    assert!(
        matches!(backend.state(), RunState::Running { .. }),
        "the overridden engine runs, not {:?}",
        backend.state()
    );
}

/// The verified version itself (`INFO engine=0.10.0`): the start goes on, nothing
/// refused.
#[tokio::test]
async fn the_verified_engine_version_starts() {
    let dir = scratch("verified");
    let bin = stub(&dir, "gate", Some("INFO engine=0.10.0"), None);
    let (backend, _inbox) = BasaltBackend::new(bin, dir.clone(), "engine", None, options(&dir));
    let backend = backend.with_bounds(bounds());
    let spec = LaunchSpec::new("A", "/packs/A.basalt");
    let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
    let report: SpawnReport = Box::new(move |spawned| {
        let _ = tx.send(spawned);
    });

    let outcome = bounded!(backend.start(&spec, Generation(1), report));
    let ready = outcome.unwrap_or_else(|e| panic!("the verified engine starts: {e:?}"));
    assert!(ready.max_context > 0, "the handshake reached READY: {ready:?}");
    let spawned = seen.try_recv().expect("the child was reported");
    let _guard = KillGuard::new(spawned.pids[0]);
}

/// The 0.12.0 engine in the v011 range (`INFO engine=0.12.0`): the start goes on,
/// without the override.
#[tokio::test]
async fn a_0120_engine_starts_under_v011() {
    let dir = scratch("verified-0120");
    let bin = stub(&dir, "gate", Some("INFO engine=0.12.0"), None);
    let (backend, _inbox) = BasaltBackend::new(bin, dir.clone(), "engine", None, options(&dir));
    let backend = backend.with_bounds(bounds());
    let spec = LaunchSpec::new("A", "/packs/A.basalt");
    let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
    let report: SpawnReport = Box::new(move |spawned| {
        let _ = tx.send(spawned);
    });

    let outcome = bounded!(backend.start(&spec, Generation(1), report));
    let ready = outcome.unwrap_or_else(|e| panic!("the 0.12.0 engine starts under v011: {e:?}"));
    assert!(ready.max_context > 0, "the handshake reached READY: {ready:?}");
    let spawned = seen.try_recv().expect("the child was reported");
    let _guard = KillGuard::new(spawned.pids[0]);
}

/// An older version in the `v` form (`INFO engine=v0.7.2`): the start goes on.
#[tokio::test]
async fn an_older_v_prefixed_engine_version_starts() {
    let dir = scratch("older-v");
    let bin = stub(&dir, "gate", Some("INFO engine=v0.7.2"), None);
    let (backend, _inbox) = BasaltBackend::new(bin, dir.clone(), "engine", None, options(&dir));
    let backend = backend.with_bounds(bounds());
    let spec = LaunchSpec::new("A", "/packs/A.basalt");
    let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
    let report: SpawnReport = Box::new(move |spawned| {
        let _ = tx.send(spawned);
    });

    let outcome = bounded!(backend.start(&spec, Generation(1), report));
    let ready = outcome.unwrap_or_else(|e| panic!("the older engine starts: {e:?}"));
    assert!(ready.max_context > 0, "the handshake reached READY: {ready:?}");
    let spawned = seen.try_recv().expect("the child was reported");
    let _guard = KillGuard::new(spawned.pids[0]);
}

/// No `engine=` word and no BUILD.json beside the stub: the version is unknown,
/// the gate did not run, and the start goes on.
#[tokio::test]
async fn an_unknown_engine_version_starts() {
    let dir = scratch("unknown");
    let bin = stub(&dir, "gate", Some("INFO batch_slots=1"), None);
    let (backend, _inbox) = BasaltBackend::new(bin, dir.clone(), "engine", None, options(&dir));
    let backend = backend.with_bounds(bounds());
    let spec = LaunchSpec::new("A", "/packs/A.basalt");
    let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
    let report: SpawnReport = Box::new(move |spawned| {
        let _ = tx.send(spawned);
    });

    let outcome = bounded!(backend.start(&spec, Generation(1), report));
    let ready = outcome.unwrap_or_else(|e| panic!("the unknown version does not refuse: {e:?}"));
    assert!(ready.max_context > 0, "the handshake reached READY: {ready:?}");
    let spawned = seen.try_recv().expect("the child was reported");
    let _guard = KillGuard::new(spawned.pids[0]);
}

/// The BUILD.json beside the stub counts when no `engine=` word arrived: its
/// `0.13.0` is newer, so the start is refused with the gate's exact words and the
/// child is ended.
#[tokio::test]
async fn the_build_json_engine_version_counts() {
    let dir = scratch("build-json");
    let bin = stub(
        &dir,
        "gate",
        Some("INFO batch_slots=1"),
        Some(r#"{"version": "0.13.0"}"#),
    );
    let (backend, _inbox) = BasaltBackend::new(bin, dir.clone(), "engine", None, options(&dir));
    let backend = backend.with_bounds(bounds());
    let spec = LaunchSpec::new("A", "/packs/A.basalt");
    let (tx, _seen) = std::sync::mpsc::channel::<Spawned>();
    let report: SpawnReport = Box::new(move |spawned| {
        let _ = tx.send(spawned);
    });

    let outcome = bounded!(backend.start(&spec, Generation(1), report));
    let pid = stub_pid(&dir);
    let _guard = KillGuard::new(pid);
    assert_eq!(start_text(&outcome), REFUSED_0_13_0);
    assert!(
        bounded!(wait_gone(pid)),
        "the refused engine's process is ended (scratch {})",
        dir.display()
    );
}

/// The INFO word beats the BUILD.json seed: `0.13.0` beside the stub with
/// `INFO engine=0.10.0` is the verified version, and the start goes on.
#[tokio::test]
async fn the_info_engine_version_wins_over_build_json() {
    let dir = scratch("info-wins");
    let bin = stub(
        &dir,
        "gate",
        Some("INFO engine=0.10.0"),
        Some(r#"{"version": "0.13.0"}"#),
    );
    let (backend, _inbox) = BasaltBackend::new(bin, dir.clone(), "engine", None, options(&dir));
    let backend = backend.with_bounds(bounds());
    let spec = LaunchSpec::new("A", "/packs/A.basalt");
    let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
    let report: SpawnReport = Box::new(move |spawned| {
        let _ = tx.send(spawned);
    });

    let outcome = bounded!(backend.start(&spec, Generation(1), report));
    let ready = outcome.unwrap_or_else(|e| panic!("the INFO word wins and the engine starts: {e:?}"));
    assert!(ready.max_context > 0, "the handshake reached READY: {ready:?}");
    let spawned = seen.try_recv().expect("the child was reported");
    let _guard = KillGuard::new(spawned.pids[0]);
}
