//! LA4 fix run fb2 item 1 (F6, `logs/briefs/la4-fix-b2-session-wiring.md`): `facts_of` must read
//! the slot context the way Python does - `int((self.info or {}).get("slot_context") or 0) or
//! self.max_context` (`basalt @ 0db0a4faa, serve/engine/process.py` P1660): the slot's OWN
//! context whenever it is above 0, the engine's only when the word is 0 or missing. The code had
//! `.max(max_context)`, which under `READY 262144` turns INFO `slot_context=65536` into 262144.
//!
//! The fact is observed through the trait's `slots()`: the session task stamps every
//! [`SlotRow`] with `facts.slot_context` (`session_run_ctl.rs`). The stub is a runtime-written
//! script (the fixed stubs carry no `slot_context` word) reporting
//! `READY 262144 stop` and a configurable `slot_context` word. Every await sits under
//! [`tokio::time::timeout`] and every child carries a [`KillGuard`].

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::lines::Lines;
use flowtilla_engine::basalt::backend::lines::LinesInbox;
use flowtilla_engine::basalt::backend::session_task::{ByteSink, SinkMaker};
use flowtilla_engine::basalt::backend::state::Bounds;
use flowtilla_engine::process::tree;

/// The bound of every await in this file.
const WAIT: Duration = Duration::from_secs(25);

/// The replica every lease of this file names.
const REPLICA: u64 = 7;

macro_rules! bounded {
    ($wait:expr) => {
        tokio::time::timeout(WAIT, $wait)
            .await
            .expect("the test stayed inside its bound")
    };
}

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_la4_fix_fb2_slot_context")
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

fn bounds() -> Bounds {
    Bounds {
        ready_s: Duration::from_secs(10),
        quit_s: Duration::from_secs(1),
        term_s: Duration::from_secs(1),
        kill_s: Duration::from_secs(2),
    }
}

/// The stub: two slots under `READY 262144`, the INFO's `slot_context` word exactly as the
/// test asks for it (absent with no argument), and a stdin loop so QUIT ends it.
fn stub(dir: &Path) -> String {
    let path = dir.join("slot_ctx_engine.py");
    std::fs::write(
        &path,
        r"#!/usr/bin/env python3
import os, sys
args = sys.argv[1:]
ctx = args[args.index('--slot-context') + 1] if '--slot-context' in args else None
info = 'INFO engine=slot-stub batch_slots=2 slot_cache=1 continuous=1'
if ctx is not None:
    info += f' slot_context={ctx}'
print(info, flush=True)
print('READY 262144 stop', flush=True)
for raw in sys.stdin.buffer:
    if raw.strip() == b'QUIT':
        os._exit(0)
",
    )
    .expect("the stub script writes");
    std::fs::set_permissions(
        &path,
        <std::fs::Permissions as std::os::unix::fs::PermissionsExt>::from_mode(0o755),
    )
    .expect("the stub script is executable");
    path.display().to_string()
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

/// One running two-slot stub with its session task attached, and the pid guard.
async fn start_one(dir: &Path, slot_context: Option<&str>) -> (BasaltBackend, LinesInbox, KillGuard) {
    let (backend, inbox) = BasaltBackend::new(stub(dir), dir.to_path_buf(), "engine", None, options(dir));
    let backend = backend.with_bounds(bounds());
    let (tx, seen) = std::sync::mpsc::channel::<Spawned>();
    let report: SpawnReport = Box::new(move |spawned| {
        let _ = tx.send(spawned);
    });
    let mut words: Vec<String> = Vec::new();
    if let Some(ctx) = slot_context {
        words.extend(["--slot-context".to_string(), ctx.to_string()]);
    }
    let spec = LaunchSpec::new("A", "/packs/A.basalt").with_engine_words(words);
    let ready = bounded!(backend.start(&spec, Generation(1), report)).expect("the stub reaches READY");
    let spawned = seen.try_recv().expect("on_spawn ran before start returned");
    let guard = KillGuard::new(spawned.pids[0]);
    let lines: Lines = inbox.try_recv().expect("the Lines were handed out");
    let sinks: SinkMaker = Arc::new(|| Box::new(ByteSink::new()));
    backend
        .spawn_session(lines, &ready, REPLICA, sinks)
        .expect("the task attaches to the running process");
    (backend, inbox, guard)
}

/// F6: INFO `slot_context=65536` under READY 262144 is the slot rows' context - the slot's
/// own word wins whenever it is above 0 (P1660). The `.max(max_context)` of the code answered
/// 262144 here.
#[tokio::test]
async fn the_slots_own_context_beats_the_engines_one() {
    let dir = scratch("own-context");
    let (backend, _inbox, _guard) = bounded!(start_one(&dir, Some("65536")));
    let rows = bounded!(backend.slots()).expect("the task answers its board");
    assert_eq!(rows.len(), 2, "the INFO opened two slots");
    for row in &rows {
        assert_eq!(
            row.n_ctx, 65536,
            "the slot's own 65536, not the engine's 262144 (P1660): {rows:?}"
        );
    }
    bounded!(backend.unload()).expect("QUIT ends the stub");
}

/// The fall-back half of P1660: `slot_context=0` and a missing word both give the engine's own
/// context (the READY 262144), never the 0.
#[tokio::test]
async fn a_zero_or_missing_slot_context_falls_back_to_the_engines() {
    for (name, word) in [("zero", Some("0")), ("missing", None)] {
        let dir = scratch(name);
        let (backend, _inbox, _guard) = bounded!(start_one(&dir, word));
        let rows = bounded!(backend.slots()).expect("the task answers its board");
        assert_eq!(rows.len(), 2, "the INFO opened two slots");
        for row in &rows {
            assert_eq!(
                row.n_ctx, 262_144,
                "the `or self.max_context` of P1660 for word {word:?}: {rows:?}"
            );
        }
        bounded!(backend.unload()).expect("QUIT ends the stub");
        bounded!(backend.exited());
    }
}
