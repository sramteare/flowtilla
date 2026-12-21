#![allow(clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, SpawnReport, Spawned, TraceDump};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::lines::Lines;
use flowtilla_engine::basalt::backend::session_task::{ByteSink, SilenceBounds, SinkMaker};
use flowtilla_engine::basalt::backend::state::Bounds;
use flowtilla_engine::process::tree;

const REPLICA: u64 = 23;
const WAIT: Duration = Duration::from_secs(60);

macro_rules! bounded {
    ($wait:expr) => {
        tokio::time::timeout(WAIT, $wait)
            .await
            .expect("the real-engine test stayed inside its bound")
    };
}

fn real_env() -> Option<(String, String, u32)> {
    let engine = std::env::var_os("FLOWTILLA_REAL_ENGINE");
    let pack = std::env::var_os("FLOWTILLA_REAL_PACK");
    let gpu = std::env::var_os("FLOWTILLA_REAL_GPU");
    let (Some(engine), Some(pack), Some(gpu)) = (engine, pack, gpu) else {
        println!("skipped: FLOWTILLA_REAL_ENGINE, FLOWTILLA_REAL_PACK and FLOWTILLA_REAL_GPU must all be set");
        return None;
    };
    let gpu = match gpu.to_string_lossy().parse::<u32>() {
        Ok(gpu) => gpu,
        Err(error) => panic!("FLOWTILLA_REAL_GPU is not a card index: {error}"),
    };
    Some((
        engine.to_string_lossy().into_owned(),
        pack.to_string_lossy().into_owned(),
        gpu,
    ))
}

fn scratch() -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp/basalt_trace_real");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the real-trace scratch dir creates");
    dir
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

fn spawn_report() -> (SpawnReport, std::sync::mpsc::Receiver<Spawned>) {
    let (tx, rx) = std::sync::mpsc::channel();
    (
        Box::new(move |spawned| {
            let _ = tx.send(spawned);
        }),
        rx,
    )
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

#[tokio::test]
async fn real_engine_trace_writes_an_existing_dump() {
    let Some((engine, pack, gpu)) = real_env() else {
        return;
    };
    let dir = scratch();
    let (backend, inbox) = BasaltBackend::new(engine, dir.clone(), "engine", None, options(&dir));
    let backend = backend.with_bounds(Bounds {
        ready_s: WAIT,
        quit_s: Duration::from_secs(5),
        term_s: Duration::from_secs(5),
        kill_s: Duration::from_secs(5),
    });
    let spec = LaunchSpec::new("real-trace", pack)
        .with_cards(vec![gpu])
        .with_engine_words(vec!["--trace-ring".to_string(), "5".to_string()]);
    let (report, seen) = spawn_report();
    let ready = bounded!(backend.start(&spec, Generation(1), report)).expect("the real engine reaches READY");
    let spawned = seen.try_recv().expect("the real engine reported its spawn");
    let _guard = KillGuard::new(spawned.pids[0]);
    let lines: Lines = inbox.try_recv().expect("the real engine handed out its lines");
    backend
        .spawn_session_with(lines, &ready, REPLICA, sinks(), SilenceBounds::production())
        .expect("the real engine session attaches");
    let TraceDump { path } = bounded!(backend.trace()).expect("the real engine answers TRACE");
    assert!(
        Path::new(&path).is_file(),
        "the trace dump is not an existing file: {path}"
    );
    bounded!(backend.unload()).expect("the real engine stops cleanly");
}
