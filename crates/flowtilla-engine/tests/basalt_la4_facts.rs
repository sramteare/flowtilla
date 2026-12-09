//! LA4 run R1b: the Backend facts of the Basalt engine-process backend — the
//! `rss_mib` parser, the Basalt death note (silent note, watchdog, `last_err`,
//! the `: error:` block, the last `basalt` line), `held_mib` reading `/proc`,
//! and `health` across start -> ready -> exit.
//!
//! The health test runs a real child (the R3b `stub_engine.sh`), the rest are
//! pure over a status-text / log-tail sample whose expected values come
//! straight from the Python formula (`serve/engine/process.py` P627-672,
//! P704-714). Every await sits under [`bounded`] and every started child
//! carries a [`KillGuard`] so a failing assertion still ends it.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use flowtilla_engine::backend::{Backend, Generation, Health, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::facts::{basalt_death_note, rss_mib};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::lines::LinesInbox;
use flowtilla_engine::basalt::backend::state::Bounds;
use flowtilla_engine::process::exit::ExitSummary;

/// The bound of every await: the longest wait is the stub's QUIT ladder.
const WAIT: Duration = Duration::from_secs(25);

/// One await under [`WAIT`]: a test that outlives it fails instead of hanging.
macro_rules! bounded {
    ($wait:expr) => {
        tokio::time::timeout(WAIT, $wait)
            .await
            .expect("the test stayed inside its bound")
    };
}

/// A scratch dir of one test under `logs/tmp/` (no `/tmp`; `logs/` is ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_la4_facts")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// One of the engine stubs of `tests/basalt_la4/`, as an absolute `engine_bin`.
fn stub(name: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/basalt_la4")
        .join(name)
        .display()
        .to_string()
}

/// The server's own switches: nothing on, no vision, cache in the scratch dir.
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

/// The spec of one engine: an unreadable pack path (the stub never looks) and
/// the words the stub reads.
fn spec(words: &[&str]) -> LaunchSpec {
    LaunchSpec::new("A", "/packs/A.basalt").with_engine_words(words.iter().map(|w| (*w).to_string()).collect())
}

/// Test deadlines short enough for the stubs.
fn short() -> Bounds {
    Bounds {
        ready_s: Duration::from_millis(400),
        quit_s: Duration::from_millis(150),
        term_s: Duration::from_millis(300),
        kill_s: Duration::from_millis(300),
    }
}

/// One backend over one stub with [`short`] bounds, and its [`LinesInbox`].
fn backend(stub_name: &str, dir: &Path) -> (BasaltBackend, LinesInbox) {
    let (backend, inbox) = BasaltBackend::new(stub(stub_name), dir.to_path_buf(), "engine", None, options(dir));
    (backend.with_bounds(short()), inbox)
}

/// The spawn report as a channel the test reads once `start` returns.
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

/// The drop guard every started child gets: a failing assertion still ends it,
/// only while the pid keeps its start-time identity.
struct KillGuard {
    pid: u32,
    identity: Option<(u64, u32)>,
}

impl KillGuard {
    fn new(pid: u32) -> Self {
        Self {
            pid,
            identity: flowtilla_engine::process::tree::identity(pid),
        }
    }
}

impl Drop for KillGuard {
    fn drop(&mut self) {
        if self
            .identity
            .is_some_and(|id| flowtilla_engine::process::tree::identity(self.pid) == Some(id))
        {
            let _ = Command::new("kill").args(["-9", &self.pid.to_string()]).status();
        }
    }
}

/// Waits until `/proc/<pid>` is gone, bounded 10 s: false when it never went.
async fn wait_gone(pid: u32) -> bool {
    let proc = PathBuf::from(format!("/proc/{pid}"));
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while proc.exists() {
        if tokio::time::Instant::now() >= deadline {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    true
}

/// `held_mib`'s formula (P708-714): `(RssAnon + RssShmem) >> 10`, `RssFile`
/// and the other lines ignored. The values are the ones the sample carries,
/// so a parser that drops `RssShmem` from the sum lands on a different number.
#[test]
fn rss_mib_adds_anon_and_shmem_in_kib() {
    let status = "\
Name:\tbasalt
VmPeak:\t  2000000 kB
VmRSS:\t   900000 kB
RssAnon:\t   700000 kB
RssShmem:\t   300000 kB
RssFile:\t       0 kB
";
    // (700000 + 300000) KiB >> 10 = 1000000 KiB / 1024 = 976 MiB.
    assert_eq!(rss_mib(status), Some(976));
}

/// Only one of the two keys present is not a measurement (`len(kb) == 2`).
#[test]
fn rss_mib_needs_both_anon_and_shmem() {
    let no_shmem = "RssAnon:\t   700000 kB\nRssFile:\t   200000 kB\n";
    let no_anon = "RssShmem:\t   300000 kB\nRssFile:\t   200000 kB\n";
    assert_eq!(rss_mib(no_shmem), None);
    assert_eq!(rss_mib(no_anon), None);
    // A value that will not parse is the Python's `ValueError`: no figure.
    assert_eq!(rss_mib("RssAnon:\t n/a kB\nRssShmem:\t 1 kB\n"), None);
    // The empty sum is 0 MiB, still a measurement when both keys read 0.
    assert_eq!(rss_mib("RssAnon:\t 0 kB\nRssShmem:\t 0 kB\n"), Some(0));
}

/// The silent note is the whole story: a FATAL line's `silent_note` outranks
/// the exit status and the log tail (P629-630).
#[test]
fn the_death_note_is_the_silent_note_first() {
    let exit = ExitSummary {
        code: Some(1),
        signal: None,
    };
    let tail = "ERR verify: timed out at layer 34\n";
    let silent = "unrecoverable verification failure: verify: timed out at layer 34";
    assert_eq!(basalt_death_note(Some(silent), tail, None, &exit), silent);
}

/// A non-signal end that left a trailing `ERR` reports it (P657-658).
#[test]
fn the_death_note_reports_the_last_err() {
    let exit = ExitSummary {
        code: Some(1),
        signal: None,
    };
    assert_eq!(
        basalt_death_note(None, "", Some("boom"), &exit),
        "the engine exited (code 1) after it reported: boom"
    );
    // A signal death does not: `rc < 0` skips the `last_err` branch.
    let killed = ExitSummary {
        code: None,
        signal: Some(9),
    };
    assert_eq!(
        basalt_death_note(None, "", Some("boom"), &killed),
        "the engine was killed by SIGKILL, nothing in its log"
    );
}

/// A clean QUIT with nothing in the log: just the status (P668-670).
#[test]
fn the_death_note_of_a_clean_quit() {
    let exit = ExitSummary {
        code: Some(0),
        signal: None,
    };
    assert_eq!(
        basalt_death_note(None, "", None, &exit),
        "the engine exited (code 0), nothing in its log"
    );
}

/// An `issue #29` line in the tail is the watchdog's doing (P640-646).
#[test]
fn the_death_note_names_the_watchdog() {
    let exit = ExitSummary {
        code: Some(1),
        signal: None,
    };
    let tail = "boot fine\nthe engine hit issue #29 on a stuck window\n";
    assert_eq!(
        basalt_death_note(None, tail, None, &exit),
        "the engine's watchdog stopped it: the engine hit issue #29 on a stuck window"
    );
}

/// The last `: error:` line and its indented block (P659-667); the stamp is
/// stripped and the block stops at the first line that is not indented.
#[test]
fn the_death_note_carries_the_error_block() {
    let exit = ExitSummary {
        code: Some(1),
        signal: None,
    };
    let tail = "basalt: error: cannot open the pack\n  missing shard 3\n  tried /packs/A.basalt\nnext line\n";
    assert_eq!(
        basalt_death_note(None, tail, None, &exit),
        "the engine exited (code 1), last error in its log: \
         basalt: error: cannot open the pack | missing shard 3 | tried /packs/A.basalt"
    );
}

/// No error block: the last `basalt` line, its stamp stripped (P668-670).
#[test]
fn the_death_note_ends_with_the_last_basalt_line() {
    let exit = ExitSummary {
        code: Some(0),
        signal: None,
    };
    let tail = "12-08 14:30:05 basalt generate: done\n";
    assert_eq!(
        basalt_death_note(None, tail, None, &exit),
        "the engine exited (code 0), last log line: basalt generate: done"
    );
}

/// `health` follows the process: `Loading` before READY, `Ready` while the
/// stub engine runs, `Failed` (the death note) after it ended.
#[tokio::test]
async fn health_across_start_ready_exit() {
    let dir = scratch("health");
    let (backend, _inbox) = backend("stub_engine.sh", &dir);
    // Before any start there is no engine to be ready: Loading, not Failed.
    assert_eq!(bounded!(backend.health()).unwrap(), Health::Loading);
    assert_eq!(backend.held_mib(), None, "no process holds nothing");

    let (report, seen) = spawn_report();
    let _ready =
        bounded!(backend.start(&spec(&[]), Generation(1), report.into_report())).expect("the stub reaches READY");
    let spawned = seen.try_recv().expect("the pid was reported");
    let _guard = KillGuard::new(spawned.pids[0]);

    assert_eq!(bounded!(backend.health()).unwrap(), Health::Ready, "the engine runs");
    assert!(
        backend.held_mib().is_some(),
        "the running engine's /proc status reads as a held figure"
    );

    bounded!(backend.unload()).expect("QUIT ends the stub");
    assert!(wait_gone(spawned.pids[0]).await, "the child is gone");
    // After the engine exited, health is Failed - never Ready again (plant (c)).
    let health = bounded!(backend.health()).unwrap();
    assert!(
        matches!(health, Health::Failed(_)),
        "Failed after it ended, not {health:?}"
    );
}
