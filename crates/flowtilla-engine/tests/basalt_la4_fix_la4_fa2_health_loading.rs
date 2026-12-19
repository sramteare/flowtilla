//! LA4 fix run fa2, item 2 (M4): `health` must answer `Loading` from the fork
//! until the READY handshake lands, not `Ready` at the fork. The owner thread
//! publishes `Running` the instant it forks (owner.rs P157, not editable here),
//! and `health_of` reads only the `RunState`, so `start.rs` reports `Starting`
//! (=Loading) for the fork-to-READY window and publishes `Running` (=Ready) only
//! once READY lands.
//!
//! Python: `ProcessEngine.alive()` (basalt @ 0db0a4faa, serve/engine/process.py
//! P674-677) is `proc is not None and not ended and proc.poll() is None`; `ended`
//! is set True at every start (P311) and cleared only at P440, after the READY
//! context check. So the engine is not alive - not Ready - between the fork and
//! READY.
//!
//! Every await sits under [`tokio::time::timeout`] and the started child carries
//! a [`KillGuard`].

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, Health, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::state::Bounds;
use flowtilla_engine::process::tree;

/// The bound of every await: the slowest is the stub's 3 s pre-READY sleep plus
/// its stop ladder.
const WAIT: Duration = Duration::from_secs(30);

/// How long the stub sleeps before it answers READY: health must be `Loading` for
/// the whole of it.
const READY_DELAY_S: f32 = 3.0;

macro_rules! bounded {
    ($wait:expr) => {
        tokio::time::timeout(WAIT, $wait)
            .await
            .expect("the test stayed inside its bound")
    };
}

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_la4_fix_la4_fa2_health")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

fn stub_bin() -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/basalt_la4/slow_ready_engine.sh")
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

/// `ready_s` above the stub's 3 s sleep, the stop rungs shrunk for the unload.
fn bounds() -> Bounds {
    Bounds {
        ready_s: Duration::from_secs(20),
        quit_s: Duration::from_secs(1),
        term_s: Duration::from_secs(1),
        kill_s: Duration::from_secs(2),
    }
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

async fn wait_pidfile(pidfile: &Path) -> u32 {
    loop {
        if let Ok(text) = std::fs::read_to_string(pidfile) {
            if let Ok(pid) = text.trim().parse::<u32>() {
                return pid;
            }
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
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

/// While the READY handshake is still in flight the child is `Loading`, not
/// `Ready`: health answers `Loading` for the whole slow-READY window and flips to
/// `Ready` only once `start` returns.
#[tokio::test]
async fn health_stays_loading_through_a_slow_ready() {
    let dir = scratch("slow-ready");
    let pidfile = dir.join("child.pid");
    let words = vec![
        "--pid-file".to_string(),
        pidfile.display().to_string(),
        "--ready-delay".to_string(),
        READY_DELAY_S.to_string(),
    ];
    let (backend, _inbox) = BasaltBackend::new(stub_bin(), dir.clone(), "engine", None, options(&dir));
    let backend = Arc::new(backend.with_bounds(bounds()));

    let (tx, _seen) = std::sync::mpsc::channel::<Spawned>();
    let report: SpawnReport = Box::new(move |spawned| {
        let _ = tx.send(spawned);
    });
    let spec = LaunchSpec::new("A", "/packs/A.basalt").with_engine_words(words);
    let starter = Arc::clone(&backend);
    let task = tokio::spawn(async move { starter.start(&spec, Generation(1), report).await });

    // The child is forked once its pid file appears, so the owner has published
    // `Running`; from here to READY health must be `Loading`, never `Ready`.
    let pid = bounded!(wait_pidfile(&pidfile));
    let _guard = KillGuard::new(pid);
    for _ in 0..8 {
        assert_eq!(
            bounded!(backend.health()).unwrap(),
            Health::Loading,
            "a process that has not answered READY is Loading, not Ready"
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }

    let ready = bounded!(task)
        .expect("the start task ran")
        .expect("the stub reaches READY");
    assert_eq!(ready.slots, 0, "the slow stub names no batch slots");
    assert_eq!(
        bounded!(backend.health()).unwrap(),
        Health::Ready,
        "READY landed: the engine is Ready"
    );

    assert!(bounded!(backend.unload()).is_ok(), "QUIT ends the stub");
    assert!(bounded!(wait_gone(pid)), "the child is gone");
}
