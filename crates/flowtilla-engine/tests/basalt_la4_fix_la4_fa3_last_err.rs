//! LA4 fix run fa3 item 2 (la4a-4 / M9, `logs/briefs/la4-fix-a3-stdout-log.md`): after READY the
//! pump must keep a trailing `ERR` line the way Python's `_pump` finally does -
//! `self.last_err = line[4:].strip()` (P577-578) - and hand it to the death note, which for a
//! non-signal end says "{status} after it reported: {`self.last_err`}" (P657-658). The port's pump
//! never kept it and the owner passed `last_err = None`, so "after it reported:" never appeared.
//!
//! Every await sits under [`tokio::time::timeout`] and the child carries a [`KillGuard`].

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::process::tree;

/// The bound of every await in this file.
const WAIT: Duration = Duration::from_secs(25);

macro_rules! bounded {
    ($wait:expr) => {
        tokio::time::timeout(WAIT, $wait)
            .await
            .expect("the test stayed inside its bound")
    };
}

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_la4_fix_la4_fa3_last_err")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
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

/// An inline engine stub, executable, as the absolute `engine_bin` a [`BasaltBackend`] starts.
fn stub_script(dir: &Path, name: &str, body: &str) -> String {
    let path = dir.join(name);
    std::fs::write(&path, format!("#!/usr/bin/env python3\n{body}")).expect("the stub script writes");
    std::fs::set_permissions(
        &path,
        <std::fs::Permissions as std::os::unix::fs::PermissionsExt>::from_mode(0o755),
    )
    .expect("the stub script is executable");
    path.display().to_string()
}

fn backend(bin: String, dir: &Path) -> BasaltBackend {
    BasaltBackend::new(bin, dir.to_path_buf(), "engine", None, options(dir)).0
}

/// The spawn report: the pid tree, as a channel the test reads once `start` comes back.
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

/// M9: an engine that reports an `ERR` and exits after READY is dead with its own words in the
/// death note: "after it reported: <the ERR's text>" (P657-658), not just its exit code.
#[tokio::test]
async fn the_death_note_keeps_the_trailing_err() {
    let dir = scratch("err-after-ready");
    let bin = stub_script(
        &dir,
        "err_after_ready.py",
        "import sys
print('INFO engine=stub batch_slots=1', flush=True)
print('READY 4096 stop', flush=True)
sys.stdin.readline()
print('ERR it died mid-run', flush=True)
sys.exit(3)
",
    );
    let backend = backend(bin, &dir);
    let (report, seen) = spawn_report();
    let _ready = bounded!(backend.start(&LaunchSpec::new("A", "/packs/A.basalt"), Generation(1), report))
        .expect("the stub reaches READY before its ERR");
    let spawned = seen.try_recv().expect("the pid was reported");
    let _guard = KillGuard::new(spawned.pids[0]);
    let exit = bounded!(backend.exited());
    assert_eq!(exit.pid, spawned.pids[0], "the exit of the started process");
    assert!(
        exit.note.contains("after it reported: it died mid-run"),
        "the death note keeps the trailing ERR as its own words, the note is: {:?}",
        exit.note
    );
}
