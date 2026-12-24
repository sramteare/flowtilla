//! LB4 run (a): the lifecycle of the generic OpenAI-HTTP child backend
//! (`openai_child::backend`) — start, readiness, generation discipline, the
//! death of the child, unload, health and the drop path.
//!
//! Every test runs a real shell child (the process side) against the scripted
//! fake (`tests/fake_openai/fake.rs`, the HTTP side): the fake answers the
//! health probe on the port the launch was given, so readiness, wedging and
//! the loading-after-ready deadline are all driven by fake replies while the
//! pid, its log and its signals are all real. The profiles are test profiles
//! parsed by the one parser (`flowtilla_config::profile::parse_profiles`),
//! never a built-in, and the deadlines come from
//! [`OpenAiChildBackend::with_bounds`] so no test waits for a production
//! bound. No test touches port 8000 or 8013, and every await sits under
//! [`bounded`]. Every started child also carries a [`KillGuard`], so a
//! failing assertion still ends it (the unload on all paths, as a drop
//! guard), and each child is unloaded explicitly on the green path too.

#![allow(clippy::unwrap_used, clippy::expect_used)]

// The shared fake also serves LB2/LB3; like them this binary uses every part of
// it (its recorded replies drive readiness, its data-plane routes prove what
// this run does NOT call), so nothing of it reads as dead code here.
#[path = "fake_openai/fake.rs"]
mod fake;

use std::io;
use std::os::fd::OwnedFd;
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use fake::{fixture, sse_steps, start, Resp, Route, Seen, Step};
use flowtilla_config::profile::{parse_profiles, EngineProfile};
use flowtilla_engine::backend::{Backend, Generation, Health, LaunchSpec};
use flowtilla_engine::openai_child::backend::{LifeBounds, OpenAiChildBackend};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::process::signal;
use flowtilla_engine::process::stop::StopBounds;
use flowtilla_engine::process::tree;
use rustix::process::Signal;
use serde_json::json;

/// The bound of every await in this file: the longest thing a test waits for
/// is a stop ladder of at most 1.5 s or a readiness deadline of 400 ms.
const WAIT: Duration = Duration::from_secs(25);

/// One await under [`WAIT`]: a test that outlives it fails instead of hanging.
macro_rules! bounded {
    ($wait:expr) => {
        tokio::time::timeout(WAIT, $wait)
            .await
            .expect("the test stayed inside its bound")
    };
}

/// A scratch dir of one test under `logs/tmp/` (the task rule: no `/tmp`, no
/// `/dev/null`; `logs/` is git-ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/openai_child_lb4")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// A test profile: `argv` verbatim, the health probe on `/health` with the
/// llama.cpp status pair (503 loading, 200 ready), one env pair that proves
/// the rendering reaches the child, and `signals` as the stop method.
/// Wrap a shell child that stays alive (`sleep` in its script) so it owns the
/// picked pool port with a `socat` proxy to the fake at `{free_vram_mib}`:
/// owned readiness needs the port's listener inside the child tree. Scripts
/// that die before ready (no `sleep`) stay verbatim.
/// The proxy is a grandchild of the engine, so it gets its own parent-death
/// signal (`setpriv --pdeathsig KILL`): when only the root `sh` dies (a
/// `KillGuard` on unwind, or the `sh`'s own PDEATHSIG at process exit) the
/// socat dies with it instead of being reparented and outliving the test.
fn proxied_argv(argv: &[&str]) -> Vec<String> {
    if argv.len() >= 3 && argv[0] == "sh" && argv[1] == "-c" && argv[2].contains("sleep") {
        // A trailing foreground `sleep 600` is a child of `sh` here (dash does not exec it
        // behind a background job), so it gets its own parent-death signal too; background
        // member sleeps stay as written, for the tests of the stop's group kill.
        let body = match argv[2].strip_suffix("sleep 600") {
            Some(head) => format!("{head}setpriv --pdeathsig KILL sleep 600"),
            None => argv[2].to_string(),
        };
        let script = format!(
            "setpriv --pdeathsig KILL socat TCP-LISTEN:{{port}},bind=127.0.0.1,reuseaddr,fork TCP:127.0.0.1:{{free_vram_mib}} & {body}"
        );
        let mut out = vec![argv[0].to_string(), argv[1].to_string(), script];
        out.extend(argv[3..].iter().map(std::string::ToString::to_string));
        return out;
    }
    argv.iter().map(std::string::ToString::to_string).collect()
}

fn profile(name: &str, argv: &[&str], sleep: bool) -> EngineProfile {
    let argv = proxied_argv(argv);
    let mut body = json!({
        "name": name,
        "argv": argv,
        "env": [["LB4_MARK", "kept"]],
        "health": {"path": "/health", "loading_status": [503], "ready_status": 200},
        "stop": "signals",
        "caps": {"tools": true, "grammar": false, "logprobs": true, "vision": false,
                 "prompt_cache": false, "multi_card": "one"},
    });
    if sleep {
        body["sleep"] = json!({"sleep_path": "/sleep", "wake_path": "/wake_up"});
    }
    parse_profiles("profiles", &json!([body]))
        .unwrap()
        .remove(name)
        .unwrap()
}

/// A launch whose child owns a picked port proxying to a fake at `port`:
/// `free_vram_mib` carries the fake's port into the proxy script, and the
/// backend picks the child's own port (`{port}`).
fn spec(port: u16) -> LaunchSpec {
    LaunchSpec::new("m", "/m/x.gguf").with_free_vram_mib(vec![u64::from(port)])
}

/// Short deadlines: readiness, the readiness poll, one probe, the
/// loading-after-ready deadline and the stop ladder.
fn bounds(ready: Duration, loading_after_ready: Duration, term: Duration, kill: Duration) -> LifeBounds {
    LifeBounds {
        ready,
        poll: Duration::from_millis(20),
        probe: Duration::from_millis(500),
        loading_after_ready,
        // LB4 run (b) fields; run (a) drives no data plane, so these bounds
        // are never waited on here.
        stall: Duration::from_secs(2),
        first_token: Duration::from_secs(2),
        stop: StopBounds { quit: None, term, kill },
    }
}

/// The spawn report: the [`Spawned`] it was handed, as a channel the test
/// reads once `start` returns.
fn spawn_report() -> (
    SpawnReportIn,
    std::sync::mpsc::Receiver<flowtilla_engine::backend::Spawned>,
) {
    let (tx, rx) = std::sync::mpsc::channel();
    (SpawnReportIn(tx), rx)
}

struct SpawnReportIn(std::sync::mpsc::Sender<flowtilla_engine::backend::Spawned>);

impl SpawnReportIn {
    fn into_report(self) -> flowtilla_engine::backend::SpawnReport {
        Box::new(move |spawned| {
            let _ = self.0.send(spawned);
        })
    }
}

/// True while `/proc/<pid>` says the process exists. A stopped child that was
/// never reaped would still be there as a zombie, so "gone" means gone.
fn alive(pid: u32) -> bool {
    Path::new(&format!("/proc/{pid}")).exists()
}

/// The drop guard every started child gets: an assertion failing below still
/// ends the child on unwind (the unload on all paths, as a guard). On the
/// green path the pid is already gone and the signal through the pidfd just
/// fails harmlessly. Tests that end a child through the backend also exercise
/// the backend's own drop path (dropping the backend stops the child), so no
/// test that starts a child can leak one. The kill goes through the pidfd
/// opened at `new`, so a pid the kernel recycled is never reached - the
/// descriptor names the process it was opened for, not the number. The fd is
/// kept only when the start-time identity read before and after the open
/// agree (the same gate the engine uses for members), so the fd names the
/// process the test meant. `new` panics when the pid is not a process, when
/// the pidfd cannot be opened, or when the identity moved during the open:
/// a guard is never a silent no-op.
struct KillGuard {
    pid: u32,
    pidfd: OwnedFd,
}

impl KillGuard {
    fn new(pid: u32) -> Self {
        Self::new_with(pid, stat_of, signal::open)
    }

    /// `new` with the `/proc/<pid>/stat` reader and the pidfd opener as
    /// parameters, so a test can feed synthetic errors through the real gate
    /// instead of only through the helpers: every read goes through
    /// `gone_or_panic` (a transient error is never "gone"), the identity is
    /// parsed from the very text that was read, and the open retries.
    fn new_with(
        pid: u32,
        mut stat: impl FnMut(u32) -> io::Result<String>,
        open: impl FnMut(u32) -> io::Result<OwnedFd>,
    ) -> Self {
        let Some(before) = gone_or_panic(pid, stat(pid)) else {
            panic!("KillGuard: no process {pid} to guard (NotFound)");
        };
        let id = ident_of(pid, &before);
        let pidfd = open_retrying(pid, open)
            .unwrap_or_else(|e| panic!("KillGuard: pidfd_open({pid}) failed ({:?}): {e}", e.kind()));
        let Some(after) = gone_or_panic(pid, stat(pid)) else {
            panic!("KillGuard: process {pid} exited during pidfd_open");
        };
        assert_eq!(
            ident_of(pid, &after),
            id,
            "KillGuard: process {pid} changed during pidfd_open"
        );
        Self { pid, pidfd }
    }

    /// A guard for a child that may already be gone (a call that stops its
    /// own child before it returns): `None` ONLY on a real no-such-process
    /// (a missing `/proc/<pid>/stat`, or a pidfd open answered ESRCH), so a
    /// transient `/proc` read error never skips a live child; any other
    /// failure panics rather than return a guard that cannot kill.
    fn if_alive(pid: u32) -> Option<Self> {
        Self::if_alive_with(pid, stat_of, signal::open)
    }

    /// `if_alive` with the same reader parameters as [`KillGuard::new_with`].
    /// The identity read after the open comes from the SAME reader call that
    /// proves the process still there, so a child exiting in the window is a
    /// `None` (`NotFound`), never a panic about a vanished identity.
    fn if_alive_with(
        pid: u32,
        mut stat: impl FnMut(u32) -> io::Result<String>,
        open: impl FnMut(u32) -> io::Result<OwnedFd>,
    ) -> Option<Self> {
        let id = ident_of(pid, &gone_or_panic(pid, stat(pid))?);
        let pidfd = match open_retrying(pid, open) {
            Ok(fd) => fd,
            Err(e) if e.raw_os_error() == Some(3) => return None,
            Err(e) => panic!("KillGuard: pidfd_open({pid}) failed ({:?}): {e}", e.kind()),
        };
        let after = gone_or_panic(pid, stat(pid))?;
        assert_eq!(
            ident_of(pid, &after),
            id,
            "KillGuard: process {pid} changed during pidfd_open"
        );
        Some(Self { pid, pidfd })
    }
}

impl Drop for KillGuard {
    fn drop(&mut self) {
        let _ = signal::to_pidfd(&self.pidfd, Signal::KILL);
    }
}

/// The raw `/proc/<pid>/stat` line: `Err(NotFound)` only when the process is
/// gone for good - every other error is a transient read failure and must
/// never be read as "gone" (review F2).
fn stat_of(pid: u32) -> io::Result<String> {
    std::fs::read_to_string(format!("/proc/{pid}/stat"))
}

/// `signal::open` with the EINTR retry a raw syscall needs: at most 5 attempts
/// in all, returning the first success, the first non-Interrupted error, or
/// the last Interrupted error once the attempts are spent. The opener is a
/// parameter so the tests can feed synthetic errors.
fn open_retrying(pid: u32, mut open: impl FnMut(u32) -> io::Result<OwnedFd>) -> io::Result<OwnedFd> {
    let mut attempts = 1;
    loop {
        let err = match open(pid) {
            Ok(fd) => return Ok(fd),
            Err(err) => err,
        };
        if err.kind() != io::ErrorKind::Interrupted || attempts == 5 {
            return Err(err);
        }
        attempts += 1;
    }
}

/// The one "gone or panic" decision behind EVERY `/proc` read of the guard:
/// `None` for `NotFound` (no such process), a panic naming the pid for any
/// other read error (review F2), `Some(text)` for a line that was read.
fn gone_or_panic(pid: u32, res: io::Result<String>) -> Option<String> {
    match res {
        Err(e) if e.kind() == io::ErrorKind::NotFound => None,
        Err(e) => panic!("KillGuard: /proc/{pid}/stat unreadable ({:?}): {e}", e.kind()),
        Ok(text) => Some(text),
    }
}

/// The start-time identity of a line read through the guard's reader (parsed
/// by the engine's own `parse_identity` from that same text): a line the
/// parser rejects is a broken read, never a silently skipped process.
fn ident_of(pid: u32, text: &str) -> (u64, u32) {
    tree::parse_identity(text).unwrap_or_else(|| panic!("KillGuard: /proc/{pid}/stat unparsable"))
}

/// The `sh -c` body of a child that records its forked member: the shell
/// waits for the test's release file to appear, THEN forks a `sleep`, writes
/// the member's pid to `member_pid`, then waits on it — the shape of an
/// engine that forks a worker a moment after it starts, with the fork gated
/// on the test (the release file appears only after `start` returned, so the
/// member can never land in the spawn's tree read). A non-interactive `sh`
/// has no job control, so the `sleep` is NOT put into a group of its own: it
/// SHARES the leader's process group, which is what makes the leader's exit
/// KILL able to reach it.
fn member_argv(member_pid: &Path, release: &Path) -> String {
    format!(
        "until [ -f {} ]; do sleep 0.02; done; sleep 600 & echo $! > {}; wait",
        release.display(),
        member_pid.display()
    )
}

/// The member pid file `sh` writes a moment after the fork: wait (bounded
/// 5 s, 20 ms steps) until it exists AND parses as a pid, so a kill that
/// lands before the write cannot leave the later read looking at nothing.
async fn wait_member(path: &Path) -> u32 {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        if let Some(pid) = std::fs::read_to_string(path)
            .ok()
            .and_then(|text| text.trim().parse::<u32>().ok())
        {
            return pid;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "the member pid file {} never held a pid",
            path.display()
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// Bounded wait (10 s, 20 ms polls — a poll loop on the marker, not a sleep
/// that decides an outcome) until the TERM-trap marker of
/// [`a_child_that_ignores_term_is_killed`] exists AND reads non-empty: the
/// child writes it only after `trap '' TERM` has run, so the TERM the stop
/// ladder sends next is guaranteed to meet a child that ignores it.
async fn wait_trapped(path: &Path) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        if matches!(std::fs::read_to_string(path), Ok(text) if !text.is_empty()) {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "the TERM-trap marker {} never became non-empty",
            path.display()
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// Waits until `/proc/<pid>` is gone, bounded: false when it never went.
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

/// Waits until `/proc/<pid>` appears, bounded: false when it never did.
async fn wait_seen(pid: u32) -> bool {
    let proc = PathBuf::from(format!("/proc/{pid}"));
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while !proc.exists() {
        if tokio::time::Instant::now() >= deadline {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    true
}

/// A reply of one status and no body.
fn reply(status: u16) -> Vec<Step> {
    vec![Step::Send(Resp {
        status,
        headers: Vec::new(),
        body: Vec::new(),
    })]
}

/// A reply of one recorded fixture: the shape llama.cpp really answers with
/// (`tests/data/openai_child/README.md`).
fn recorded(rel: &str) -> Vec<Step> {
    vec![Step::Send(fixture(rel))]
}

/// The health route that loads first: the recorded llama.cpp 503 twice, then
/// its recorded 200 for ever — the status pair the profile declares.
fn loading_then_ready() -> Vec<Route> {
    vec![Route::get(
        "/health",
        vec![
            recorded("llama_server/health_loading.resp"),
            recorded("llama_server/health_loading.resp"),
            recorded("llama_server/health_ok.resp"),
        ],
    )]
}

/// The health route that is ready at once and stays ready.
fn ready() -> Vec<Route> {
    vec![Route::get("/health", vec![recorded("llama_server/health_ok.resp")])]
}

/// The health route that never becomes ready.
fn wedged() -> Vec<Route> {
    vec![Route::get(
        "/health",
        vec![recorded("llama_server/health_loading.resp")],
    )]
}

/// One request the fake saw, as one line: every field of the record.
fn seen_line(r: &Seen) -> String {
    format!(
        "{} {}?{} {:?} {}",
        r.method,
        r.path,
        r.query,
        r.headers,
        String::from_utf8_lossy(&r.body)
    )
}

#[tokio::test]
async fn start_reaches_ready_and_reports_the_spawned_tree() {
    let fake = start(loading_then_ready());
    let dir = scratch("start_ready");
    let backend = OpenAiChildBackend::new(
        profile("lb4", &["sh", "-c", "sleep 600"], false),
        dir.clone(),
        "replica",
    )
    .with_bounds(bounds(
        Duration::from_secs(5),
        Duration::from_secs(60),
        Duration::from_millis(500),
        Duration::from_secs(2),
    ));
    let (report, seen) = spawn_report();

    let ready = bounded!(backend.start(&spec(fake.port), Generation(1), report.into_report()))
        .expect("the child reaches ready");
    assert_eq!(ready.slots, 1, "one slot until run (b) reads /slots");
    assert_eq!(ready.max_context, 0, "no context claim until run (b)");
    assert!(ready.info.is_empty());
    let caps = ready.capabilities.expect("the adapter reports its own capabilities");
    assert!(caps.can_unload && !caps.can_park && !caps.can_vram && !caps.can_sleep);

    let spawned = seen.try_recv().expect("start reported the spawn");
    assert_eq!(spawned.generation, Generation(1));
    let root = spawned.pids.first().copied().expect("a reported tree has a root");
    assert!(root > 0, "the reported root pid is real: {root}");
    assert!(spawned.pids.contains(&root), "the tree contains its own root");
    let cmdline = std::fs::read(format!("/proc/{root}/cmdline")).unwrap_or_default();
    assert!(
        String::from_utf8_lossy(&cmdline).contains("sleep"),
        "the reported root pid is the process that was spawned: {:?}",
        String::from_utf8_lossy(&cmdline)
    );
    let _guard = KillGuard::new(root);
    assert!(wait_seen(root).await, "the reported pid exists");
    assert_eq!(backend.death_note(), None, "a live child has no death note");
    assert_eq!(
        bounded!(backend.health()).expect("health of a live child"),
        Health::Ready
    );
    assert!(
        backend.launch_fingerprint().contains("LB4_MARK=kept"),
        "the rendered env is in the fingerprint"
    );
    assert!(backend.log_path().is_file(), "the child logs under the given dir");

    bounded!(backend.unload()).expect("unload ends the child");
    assert!(wait_gone(spawned.pids[0]).await, "the child is gone after unload");
}

#[tokio::test]
async fn a_child_that_exits_at_once_fails_the_start_with_its_death_note() {
    let fake = start(wedged());
    let dir = scratch("start_exits");
    let backend = OpenAiChildBackend::new(
        profile("lb4", &["sh", "-c", "echo boom >&2; exit 3"], false),
        dir.clone(),
        "replica",
    )
    .with_bounds(bounds(
        Duration::from_secs(10),
        Duration::from_secs(60),
        Duration::from_millis(500),
        Duration::from_secs(2),
    ));
    let (report, seen) = spawn_report();

    let error = bounded!(backend.start(&spec(fake.port), Generation(1), report.into_report()))
        .expect_err("a child that exits at once never becomes ready");
    let EngineError::Start(note) = error else {
        panic!("a start that lost its child is Start, got {error:?}");
    };
    assert!(note.contains("boom"), "the note carries the child's own line: {note}");
    assert!(note.contains("code 3"), "the note carries the exit status: {note}");
    assert_eq!(backend.death_note().as_deref(), Some(note.as_str()));
    assert!(
        seen.try_recv().is_ok(),
        "the spawn was still reported before the child died"
    );
    assert!(matches!(bounded!(backend.health()), Ok(Health::Failed(text)) if text.contains("boom")));
}

#[tokio::test]
async fn a_start_that_never_gets_ready_times_out_and_stops_its_child() {
    let fake = start(wedged());
    let dir = scratch("start_timeout");
    let backend = OpenAiChildBackend::new(
        profile("lb4", &["sh", "-c", "sleep 600"], false),
        dir.clone(),
        "replica",
    )
    .with_bounds(bounds(
        Duration::from_millis(300),
        Duration::from_secs(60),
        Duration::from_millis(500),
        Duration::from_secs(2),
    ));
    let (report, seen) = spawn_report();

    let error = bounded!(backend.start(&spec(fake.port), Generation(1), report.into_report()))
        .expect_err("an engine that never answers ready is not a start");
    assert!(
        matches!(error, EngineError::TimedOut { op, after_s } if op == "start" && after_s == 1),
        "the readiness bound is named with the operation: {error:?}"
    );
    let spawned = seen.try_recv().expect("the child was reported before the deadline");
    // The timed-out start already stopped (and reaped) its child: the guard
    // answers for the child only if it is somehow still there.
    let _guard = KillGuard::if_alive(spawned.pids[0]);
    assert!(
        wait_gone(spawned.pids[0]).await,
        "the timed-out start stopped its child"
    );
    let exit = bounded!(backend.exited());
    assert_eq!(exit.pid, spawned.pids[0]);
    assert_eq!(exit.generation, Generation(1));
}

#[tokio::test]
async fn a_second_start_while_running_is_refused() {
    let fake = start(ready());
    let dir = scratch("second_start");
    let backend = OpenAiChildBackend::new(
        profile("lb4", &["sh", "-c", "sleep 600"], false),
        dir.clone(),
        "replica",
    )
    .with_bounds(bounds(
        Duration::from_secs(5),
        Duration::from_secs(60),
        Duration::from_millis(500),
        Duration::from_secs(2),
    ));
    let (first, first_seen) = spawn_report();
    let started =
        bounded!(backend.start(&spec(fake.port), Generation(1), first.into_report())).expect("the first start");
    assert_eq!(started.slots, 1);

    let (second, second_seen) = spawn_report();
    let error = bounded!(backend.start(&spec(fake.port), Generation(2), second.into_report()))
        .expect_err("a running backend never spawns a second process");
    let EngineError::Start(text) = error else {
        panic!("a second start is refused as Start, got {error:?}");
    };
    assert!(text.contains("already running"), "{text}");
    assert!(second_seen.try_recv().is_err(), "the refused start spawned nothing");

    let spawned = first_seen.try_recv().expect("one spawn happened");
    let _guard = KillGuard::new(spawned.pids[0]);
    assert_eq!(bounded!(backend.unload()), Ok(()));
    assert!(wait_gone(spawned.pids[0]).await);
}

#[tokio::test]
async fn a_reused_generation_is_refused() {
    let fake = start(ready());
    let dir = scratch("generation");
    let backend = OpenAiChildBackend::new(
        profile("lb4", &["sh", "-c", "sleep 600"], false),
        dir.clone(),
        "replica",
    )
    .with_bounds(bounds(
        Duration::from_secs(5),
        Duration::from_secs(60),
        Duration::from_millis(500),
        Duration::from_secs(2),
    ));

    let (first, first_seen) = spawn_report();
    bounded!(backend.start(&spec(fake.port), Generation(7), first.into_report())).expect("generation 7 starts");
    let first_pid = first_seen.try_recv().expect("the spawn was reported").pids[0];
    let _first_guard = KillGuard::new(first_pid);
    assert_eq!(bounded!(backend.unload()), Ok(()));
    assert!(wait_gone(first_pid).await, "the first child is gone");

    let (again, again_seen) = spawn_report();
    let error = bounded!(backend.start(&spec(fake.port), Generation(7), again.into_report()))
        .expect_err("a generation is never used twice");
    let EngineError::Start(text) = error else {
        panic!("a reused generation is refused as Start, got {error:?}");
    };
    assert!(text.contains("generation 7 was already used"), "{text}");
    assert!(again_seen.try_recv().is_err(), "the refused generation spawned nothing");

    let (lower, _lower_seen) = spawn_report();
    assert!(
        bounded!(backend.start(&spec(fake.port), Generation(3), lower.into_report()))
            .expect_err("a generation below the last one is refused too")
            .to_string()
            .contains("was already used")
    );

    let (later, later_seen) = spawn_report();
    bounded!(backend.start(&spec(fake.port), Generation(8), later.into_report())).expect("the next generation starts");
    let next_pid = later_seen.try_recv().expect("the new child was reported").pids[0];
    let _next_guard = KillGuard::new(next_pid);
    assert_ne!(next_pid, first_pid, "a new generation is a new process");
    assert_eq!(bounded!(backend.unload()), Ok(()));
    assert!(wait_gone(next_pid).await);
}

#[tokio::test]
async fn exited_resolves_when_the_child_is_killed_from_outside() {
    let fake = start(ready());
    let dir = scratch("killed_outside");
    let member = dir.join("member.pid");
    let release = dir.join("release.pid");
    let cmd = member_argv(&member, &release);
    let backend = OpenAiChildBackend::new(profile("lb4", &["sh", "-c", &cmd], false), dir.clone(), "replica")
        .with_bounds(bounds(
            Duration::from_secs(5),
            Duration::from_secs(60),
            Duration::from_millis(500),
            Duration::from_secs(2),
        ));
    let (report, seen) = spawn_report();
    bounded!(backend.start(&spec(fake.port), Generation(4), report.into_report())).expect("the child starts");
    let spawned = seen.try_recv().expect("the spawn was reported");
    let pid = spawned.pids[0];
    let guard = KillGuard::new(pid);
    std::fs::write(&release, b"").expect("the member fork is released");
    let member_pid = wait_member(&member).await;
    let _member_guard = KillGuard::new(member_pid);
    // The spawn report is the only pid snapshot the test can read: the member
    // was forked a moment after that read, so it is not in the tree the backend
    // handed back (later reap ticks refresh the owner thread's own snapshot,
    // which no test can read).
    assert!(
        !spawned.pids.contains(&member_pid),
        "the member was forked after the spawn's tree read: {:?} vs {member_pid}",
        spawned.pids
    );

    // KILL through the guard's verified pidfd, opened while the spawn report
    // still named a live child: a pid the kernel recycled is never reached.
    signal::to_pidfd(&guard.pidfd, Signal::KILL).expect("kill the child from outside");

    let exit = bounded!(backend.exited());
    assert_eq!(exit.pid, pid);
    assert_eq!(exit.generation, Generation(4));
    assert!(
        exit.note.contains("SIGKILL"),
        "the note names the signal: {}",
        exit.note
    );
    assert!(wait_gone(pid).await, "the owner reaped what it owned");
    assert_eq!(backend.death_note(), Some(exit.note));
    assert!(
        matches!(bounded!(backend.health()), Ok(Health::Failed(_))),
        "a dead child is Failed health"
    );
    assert!(
        wait_gone(member_pid).await,
        "the reaped leader's group KILL ends the member forked after the last tree read"
    );
}

#[tokio::test]
async fn unload_stops_the_child_and_reports_an_ordered_end() {
    let fake = start(ready());
    let dir = scratch("unload");
    let backend = OpenAiChildBackend::new(
        profile("lb4", &["sh", "-c", "sleep 600"], false),
        dir.clone(),
        "replica",
    )
    .with_bounds(bounds(
        Duration::from_secs(5),
        Duration::from_secs(60),
        Duration::from_millis(500),
        Duration::from_secs(2),
    ));
    let (report, seen) = spawn_report();
    bounded!(backend.start(&spec(fake.port), Generation(2), report.into_report())).expect("the child starts");
    let pid = seen.try_recv().expect("the spawn was reported").pids[0];
    let _guard = KillGuard::new(pid);

    assert_eq!(bounded!(backend.unload()), Ok(()));
    let exit = bounded!(backend.exited());
    assert_eq!(exit.pid, pid, "the exit names the process that was stopped");
    assert_eq!(exit.generation, Generation(2));
    assert!(
        exit.note.contains("killed by SIGTERM"),
        "the ladder's TERM rung ended it: {}",
        exit.note
    );
    assert!(wait_gone(pid).await, "the child is gone");
    // (F) an end the adapter asked for is not a death on its own: the note
    // belongs to `exited()`, `death_note()` answers None.
    assert_eq!(backend.death_note(), None, "an unload is not a death on its own");
    // Both endings of the ladder are a success, and nothing to stop is one too.
    assert_eq!(bounded!(backend.unload()), Ok(()), "unloading an ended engine is fine");
    assert_eq!(bounded!(backend.evict()), Ok(()), "evicting an ended engine is fine");
}

#[tokio::test]
async fn evict_stops_a_running_child() {
    let fake = start(ready());
    let dir = scratch("evict");
    let backend = OpenAiChildBackend::new(
        profile("lb4", &["sh", "-c", "sleep 600"], false),
        dir.clone(),
        "replica",
    )
    .with_bounds(bounds(
        Duration::from_secs(5),
        Duration::from_secs(60),
        Duration::from_millis(500),
        Duration::from_secs(2),
    ));
    let (report, seen) = spawn_report();
    bounded!(backend.start(&spec(fake.port), Generation(2), report.into_report())).expect("the child starts");
    let pid = seen.try_recv().expect("the spawn was reported").pids[0];
    let _guard = KillGuard::new(pid);

    assert_eq!(bounded!(backend.evict()), Ok(()));
    assert!(wait_gone(pid).await, "evict ended the process");
    assert_eq!(backend.death_note(), None, "an evict is an end on request, not a death");
}

#[tokio::test]
async fn a_child_that_ignores_term_is_killed() {
    let fake = start(ready());
    let dir = scratch("ignore_term");
    // TERM ignored, KILL not: the ladder's last rung is the answer, and the
    // short kill bound is what keeps the test out of the production 20 s.
    // The readiness `start` waits for is the FAKE's (it answers 200 on the
    // probe), not the child's: `start` can return before the shell has even
    // run its `trap '' TERM`, and a TERM that early kills the child — the
    // note then says SIGTERM, not SIGKILL (the flake under load). So the
    // child announces the trap instead: the marker is written only AFTER the
    // trap is installed, `exec` carries the ignored TERM into the `sleep`
    // (an ignored trap survives exec), and the test waits for the non-empty
    // marker before `unload`. The path is quoted for the shell.
    let trapped = dir.join("trapped");
    let cmd = format!("trap '' TERM; echo ready > '{}'; exec sleep 600", trapped.display());
    let backend = OpenAiChildBackend::new(profile("lb4", &["sh", "-c", &cmd], false), dir.clone(), "replica")
        .with_bounds(bounds(
            Duration::from_secs(5),
            Duration::from_secs(60),
            Duration::from_millis(200),
            Duration::from_secs(2),
        ));
    let (report, seen) = spawn_report();
    bounded!(backend.start(&spec(fake.port), Generation(1), report.into_report())).expect("the child starts");
    let pid = seen.try_recv().expect("the spawn was reported").pids[0];
    let _guard = KillGuard::new(pid);
    wait_trapped(&trapped).await;

    assert_eq!(bounded!(backend.unload()), Ok(()), "KILL ends what TERM could not");
    let exit = bounded!(backend.exited());
    assert!(exit.note.contains("SIGKILL"), "the ladder reached KILL: {}", exit.note);
    assert!(wait_gone(pid).await);
}

#[tokio::test]
async fn loading_after_ready_fails_only_past_its_bound() {
    // Ready for the first probe (the start's readiness), 503 for ever after:
    // a wedged engine, which answers 503 and not nothing (`SGLang` @ `30fd0df`,
    // srt/entrypoints/http_server.py:772-777). Both halves use their OWN
    // fake and their OWN bound, and the Failed side POLLS until it flips —
    // no fixed sleep next to a 300 ms bound decides the outcome.
    let dir = scratch("loading_after_ready");

    // Long bound (600 s, this test never reaches it): the same 503s are only
    // loading, deterministically — no race against the bound exists.
    let long_fake = start(vec![Route::get("/health", vec![reply(200), reply(503)])]);
    let long = OpenAiChildBackend::new(profile("lb4", &["sh", "-c", "sleep 600"], false), dir.clone(), "long")
        .with_bounds(bounds(
            Duration::from_secs(5),
            Duration::from_secs(600),
            Duration::from_millis(500),
            Duration::from_secs(2),
        ));
    let (report, seen) = spawn_report();
    bounded!(long.start(&spec(long_fake.port), Generation(1), report.into_report())).expect("the engine becomes ready");
    let long_pid = seen.try_recv().expect("the spawn was reported").pids[0];
    let _long_guard = KillGuard::new(long_pid);
    for _ in 0..4 {
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(
            bounded!(long.health()).expect("health of a live child"),
            Health::Loading,
            "a 503 inside a 600 s bound is loading"
        );
    }
    assert_eq!(bounded!(long.unload()), Ok(()));
    assert!(wait_gone(long_pid).await);

    // Short bound (300 ms) on a second backend and a fresh fake: polling
    // until Failed keeps scheduling out of the assertion; the 10 s polling
    // bound only says the flip must come soon after the 300 ms.
    let short_fake = start(vec![Route::get("/health", vec![reply(200), reply(503)])]);
    let short = OpenAiChildBackend::new(profile("lb4", &["sh", "-c", "sleep 600"], false), dir.clone(), "short")
        .with_bounds(bounds(
            Duration::from_secs(5),
            Duration::from_millis(300),
            Duration::from_millis(500),
            Duration::from_secs(2),
        ));
    let (report, seen) = spawn_report();
    bounded!(short.start(&spec(short_fake.port), Generation(1), report.into_report()))
        .expect("the engine becomes ready");
    let short_pid = seen.try_recv().expect("the spawn was reported").pids[0];
    let _short_guard = KillGuard::new(short_pid);
    let mut failed = None;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while tokio::time::Instant::now() < deadline {
        if let Ok(Health::Failed(text)) = bounded!(short.health()) {
            failed = Some(text);
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let text = failed.expect("a ready engine that stops answering ready is failed");
    assert!(text.contains("not ready for"), "{text}");
    assert_eq!(bounded!(short.unload()), Ok(()));
    assert!(wait_gone(short_pid).await);
}

#[tokio::test]
async fn a_start_that_never_becomes_ready_leaves_the_state_not_running() {
    // The timed-out start ended its child, so the backend is free again: the
    // next generation starts a fresh process instead of refusing. The retry
    // gets a fake of its own, because a fake repeats its LAST answer for ever
    // and the first one is wedged.
    let fake = start(wedged());
    let dir = scratch("retry_after_timeout");
    let backend = OpenAiChildBackend::new(
        profile("lb4", &["sh", "-c", "sleep 600"], false),
        dir.clone(),
        "replica",
    )
    .with_bounds(bounds(
        Duration::from_millis(300),
        Duration::from_secs(60),
        Duration::from_millis(500),
        Duration::from_secs(2),
    ));
    let (first, first_seen) = spawn_report();
    assert!(matches!(
        bounded!(backend.start(&spec(fake.port), Generation(1), first.into_report())),
        Err(EngineError::TimedOut { .. })
    ));
    let dead = first_seen.try_recv().expect("the first child was reported").pids[0];
    assert!(wait_gone(dead).await);

    let second = start(ready());
    let (again, again_seen) = spawn_report();
    bounded!(backend.start(&spec(second.port), Generation(2), again.into_report())).expect("the retry starts");
    let live = again_seen.try_recv().expect("the retry was reported").pids[0];
    let _live_guard = KillGuard::new(live);
    assert_eq!(bounded!(backend.unload()), Ok(()));
    assert!(wait_gone(live).await);
}

#[tokio::test]
async fn dropping_the_backend_stops_its_child() {
    let fake = start(ready());
    let dir = scratch("drop");
    let backend = OpenAiChildBackend::new(
        profile("lb4", &["sh", "-c", "sleep 600"], false),
        dir.clone(),
        "replica",
    )
    .with_bounds(bounds(
        Duration::from_secs(5),
        Duration::from_secs(60),
        Duration::from_millis(500),
        Duration::from_secs(2),
    ));
    let (report, seen) = spawn_report();
    bounded!(backend.start(&spec(fake.port), Generation(9), report.into_report())).expect("the child starts");
    let pid = seen.try_recv().expect("the spawn was reported").pids[0];
    let _guard = KillGuard::new(pid);
    assert!(alive(pid), "the child runs while its backend does");

    drop(backend);
    assert!(wait_gone(pid).await, "no child outlives its owner");
}

/// The pids of `pid`'s direct children whose comm is `socat`, from
/// `/proc/<pid>/task/<pid>/children`; empty once `pid` is gone.
fn socat_children(pid: u32) -> Vec<u32> {
    let text = std::fs::read_to_string(format!("/proc/{pid}/task/{pid}/children")).unwrap_or_default();
    text.split_whitespace()
        .filter_map(|word| word.parse::<u32>().ok())
        .filter(|kid| std::fs::read_to_string(format!("/proc/{kid}/comm")).is_ok_and(|comm| comm.trim() == "socat"))
        .collect()
}

/// The pids of `pid`'s direct children whose comm is `sleep`, from
/// `/proc/<pid>/task/<pid>/children`; empty once `pid` is gone.
fn sleep_children(pid: u32) -> Vec<u32> {
    let text = std::fs::read_to_string(format!("/proc/{pid}/task/{pid}/children")).unwrap_or_default();
    text.split_whitespace()
        .filter_map(|word| word.parse::<u32>().ok())
        .filter(|kid| std::fs::read_to_string(format!("/proc/{kid}/comm")).is_ok_and(|comm| comm.trim() == "sleep"))
        .collect()
}

/// A test that panics while its child runs leaves no loopback proxy behind:
/// the unwind's `KillGuard` ends the child's root `sh`, and the socat its
/// script forked is gone after the unwind too.
#[tokio::test]
async fn a_panicking_test_leaves_no_proxy_behind() {
    let fake = start(ready());
    let dir = scratch("panic_proxy");
    let backend = OpenAiChildBackend::new(
        profile("lb4", &["sh", "-c", "sleep 600"], false),
        dir.clone(),
        "replica",
    )
    .with_bounds(bounds(
        Duration::from_secs(5),
        Duration::from_secs(60),
        Duration::from_millis(500),
        Duration::from_secs(2),
    ));
    let (report, seen) = spawn_report();
    bounded!(backend.start(&spec(fake.port), Generation(11), report.into_report())).expect("the child starts");
    let root = seen.try_recv().expect("the spawn was reported").pids[0];
    let proxies = socat_children(root);
    assert_eq!(
        proxies.len(),
        1,
        "the child's script runs exactly one socat proxy: {proxies:?}"
    );
    let proxy = proxies[0];
    // Ends the proxy should the fix regress, so a red run leaks nothing either.
    let _proxy_guard = KillGuard::new(proxy);
    let unwound = std::thread::spawn(move || {
        let _guard = KillGuard::new(root);
        panic!("a test assertion fails while its child runs");
    })
    .join();
    assert!(unwound.is_err(), "the test body panicked");
    assert!(wait_gone(root).await, "the unwind's guard ended the child's root");
    assert!(
        wait_gone(proxy).await,
        "the socat proxy {proxy} outlived its panicking test"
    );
    drop(backend);
}

/// The env var that turns [`proxy_helper_holds_a_child_until_killed`] from an
/// ignored no-op into the helper run: the path it records `<root> <proxy>` in.
const PROXY_HELPER_OUT: &str = "LB4_PROXY_HELPER_OUT";

/// Helper of [`a_killed_test_process_leaves_no_proxy_behind`], run by it in a
/// child process: starts a proxied child, records the root `sh` and its socat
/// proxy, then holds the child until the parent test SIGKILLs this process.
/// Without [`PROXY_HELPER_OUT`] set it returns at once.
#[tokio::test]
#[ignore = "helper: a_killed_test_process_leaves_no_proxy_behind runs it in its own process"]
async fn proxy_helper_holds_a_child_until_killed() {
    let Ok(out) = std::env::var(PROXY_HELPER_OUT) else {
        return;
    };
    let fake = start(ready());
    let dir = scratch("proxy_helper");
    let backend = OpenAiChildBackend::new(
        profile("lb4", &["sh", "-c", "sleep 600"], false),
        dir.clone(),
        "replica",
    )
    .with_bounds(bounds(
        Duration::from_secs(5),
        Duration::from_secs(60),
        Duration::from_millis(500),
        Duration::from_secs(2),
    ));
    let (report, seen) = spawn_report();
    bounded!(backend.start(&spec(fake.port), Generation(12), report.into_report())).expect("the child starts");
    let root = seen.try_recv().expect("the spawn was reported").pids[0];
    let proxies = socat_children(root);
    assert_eq!(
        proxies.len(),
        1,
        "the child's script runs exactly one socat proxy: {proxies:?}"
    );
    let wait_sleep = std::time::Instant::now() + Duration::from_secs(5);
    let sleeps = loop {
        let sleeps = sleep_children(root);
        if !sleeps.is_empty() || std::time::Instant::now() >= wait_sleep {
            break sleeps;
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    assert_eq!(
        sleeps.len(),
        1,
        "the child's script runs exactly one foreground sleep: {sleeps:?}"
    );
    let partial = format!("{out}.part");
    std::fs::write(&partial, format!("{root} {} {}", proxies[0], sleeps[0])).expect("the helper records its pids");
    std::fs::rename(&partial, &out).expect("the helper publishes its pids");
    tokio::time::sleep(WAIT).await;
    drop(backend);
}

/// A test process that is killed outright (a nextest timeout, a SIGKILL)
/// runs no Drop and no stop ladder: the child's root `sh` dies by its own
/// PDEATHSIG, and the socat proxy must die with that `sh` instead of being
/// reparented to the user's systemd (`setpriv --pdeathsig KILL` in
/// [`proxied_argv`]).
/// The script's foreground `sleep 600` (a child of `sh` behind the proxy) must die with it too.
#[test]
fn a_killed_test_process_leaves_no_proxy_behind() {
    let dir = scratch("killed_proxy");
    let out = dir.join("pids.txt");
    let exe = std::env::current_exe().expect("the test binary's own path");
    let mut helper = Command::new(exe)
        .args([
            "--exact",
            "proxy_helper_holds_a_child_until_killed",
            "--ignored",
            "--nocapture",
        ])
        .env(PROXY_HELPER_OUT, &out)
        .spawn()
        .expect("the helper test process starts");
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    let text = loop {
        if let Ok(text) = std::fs::read_to_string(&out) {
            break text;
        }
        if std::time::Instant::now() >= deadline {
            let _ = helper.kill();
            let _ = helper.wait();
            panic!("the helper never recorded its pids in {}", out.display());
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    let pids: Vec<u32> = text
        .split_whitespace()
        .map(|word| word.parse().expect("a recorded pid is a number"))
        .collect();
    assert_eq!(pids.len(), 3, "the helper records `<root> <proxy> <sleep>`: {text:?}");
    let (root, proxy, sleep) = (pids[0], pids[1], pids[2]);
    // Ends what the kill leaves should the fix regress, so a red run leaks nothing.
    let _root_guard = KillGuard::if_alive(root);
    let _proxy_guard = KillGuard::if_alive(proxy);
    let _sleep_guard = KillGuard::if_alive(sleep);
    helper.kill().expect("the helper test process is SIGKILLed");
    let _ = helper.wait();
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while (alive(root) || alive(proxy) || alive(sleep)) && std::time::Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(
        !alive(root),
        "the child's root sh {root} outlived its killed test process"
    );
    assert!(
        !alive(proxy),
        "the socat proxy {proxy} outlived its killed test process"
    );
    assert!(
        !alive(sleep),
        "the fake engine's sleep {sleep} outlived its killed test process"
    );
}

#[tokio::test]
async fn a_health_probe_that_stalls_or_hangs_up_keeps_the_child() {
    // A probe that gets nothing is "not answering yet", never a failure: the
    // connection stalls past the probe bound, then the engine hangs up, and
    // only then does it answer ready. The startup deadline, not the probe, is
    // what ends a readiness that never comes (`probe::health`).
    let fake = start(vec![Route::get(
        "/health",
        vec![
            vec![Step::Stall(Duration::from_millis(900))],
            vec![Step::Close],
            recorded("llama_server/health_ok.resp"),
        ],
    )]);
    let dir = scratch("probe_stalls");
    let backend = OpenAiChildBackend::new(
        profile("lb4", &["sh", "-c", "sleep 600"], false),
        dir.clone(),
        "replica",
    )
    .with_bounds(LifeBounds {
        ready: Duration::from_secs(10),
        poll: Duration::from_millis(20),
        probe: Duration::from_millis(200),
        loading_after_ready: Duration::from_secs(60),
        stall: Duration::from_secs(2),
        first_token: Duration::from_secs(2),
        stop: StopBounds {
            quit: None,
            term: Duration::from_millis(500),
            kill: Duration::from_secs(2),
        },
    });
    let (report, seen) = spawn_report();
    bounded!(backend.start(&spec(fake.port), Generation(1), report.into_report()))
        .expect("a stalling engine still gets ready");
    let pid = seen.try_recv().expect("the spawn was reported").pids[0];
    let _guard = KillGuard::new(pid);
    assert!(alive(pid), "the stalls cost the engine nothing");
    assert_eq!(
        bounded!(backend.health()).expect("health of a live child"),
        Health::Ready
    );
    let calls = fake.requests();
    assert!(calls.len() >= 3, "the readiness poll kept going: {} calls", calls.len());
    assert!(
        calls.iter().all(|r| seen_line(r).starts_with("GET /health")),
        "{:?}",
        calls.iter().map(seen_line).collect::<Vec<_>>()
    );
    assert_eq!(bounded!(backend.unload()), Ok(()));
    assert!(wait_gone(pid).await);
}

#[tokio::test]
async fn the_lifecycle_never_touches_the_data_plane() {
    // Run (a) is the process only: the engine's generation, slots, metrics and
    // checkpoint calls are run (b)'s, so a lifecycle run must leave every
    // route but its own health probe untouched.
    let stream = fixture("llama_server/chat_stream_ok.sse");
    let fake = start(vec![
        Route::get("/health", vec![recorded("llama_server/health_ok.resp")]),
        Route::post("/v1/chat/completions", vec![sse_steps(&stream)]),
        Route::post("/sleep", vec![reply(200)]),
    ]);
    let dir = scratch("data_plane");
    let backend = OpenAiChildBackend::new(profile("lb4", &["sh", "-c", "sleep 600"], true), dir.clone(), "replica")
        .with_bounds(bounds(
            Duration::from_secs(5),
            Duration::from_secs(60),
            Duration::from_millis(500),
            Duration::from_secs(2),
        ));
    let (report, seen) = spawn_report();
    bounded!(backend.start(&spec(fake.port), Generation(1), report.into_report())).expect("the child starts");
    let pid = seen.try_recv().expect("the spawn was reported").pids[0];
    let _guard = KillGuard::new(pid);
    assert_eq!(
        bounded!(backend.health()).expect("health of a live child"),
        Health::Ready
    );
    assert_eq!(bounded!(backend.unload()), Ok(()));
    assert!(wait_gone(pid).await);

    let seen = fake.requests();
    assert!(!seen.is_empty(), "the health probe was called");
    for row in &seen {
        assert_eq!(
            (row.method.as_str(), row.path.as_str(), row.query.as_str()),
            ("GET", "/health", ""),
            "the lifecycle asked nothing but readiness: {}",
            seen_line(row)
        );
        assert!(
            row.body.is_empty(),
            "a health probe carries no body: {}",
            seen_line(row)
        );
    }
}

#[tokio::test]
async fn fingerprint_weights_and_capabilities_report_the_launch() {
    let fake = start(ready());
    let dir = scratch("fingerprint");
    let weights = dir.join("x.gguf");
    std::fs::write(&weights, vec![7u8; 1234]).expect("the weights file writes");
    let backend = OpenAiChildBackend::new(profile("lb4", &["sh", "-c", "sleep 600"], true), dir.clone(), "replica")
        .with_bounds(bounds(
            Duration::from_secs(5),
            Duration::from_secs(60),
            Duration::from_millis(500),
            Duration::from_secs(2),
        ));

    assert_eq!(backend.weights_bytes(), None, "no weights are known before a start");
    let before = backend.launch_fingerprint();
    assert!(before.contains("lb4") && before.contains("never started"), "{before}");
    let caps = backend.capabilities();
    assert!(
        caps.can_unload && caps.can_sleep,
        "signals end it, and the profile has a sleep"
    );
    assert!(!caps.can_park && !caps.can_vram, "run (a) neither parks nor reserves");

    let (report, seen) = spawn_report();
    let mut launch = spec(fake.port);
    launch.model_path = weights.to_string_lossy().into_owned();
    bounded!(backend.start(&launch, Generation(1), report.into_report())).expect("the child starts");
    let pid = seen.try_recv().expect("the spawn was reported").pids[0];
    let _guard = KillGuard::new(pid);

    assert_eq!(backend.weights_bytes(), Some(1234), "the launch named the file");
    let after = backend.launch_fingerprint();
    assert!(
        after.contains("sh -c sleep 600") || after.contains("sleep 600"),
        "{after}"
    );
    assert!(after.contains("LB4_MARK=kept"), "{after}");
    assert!(after.contains("cwd inherited"), "the profile names no cwd: {after}");
    assert_ne!(before, after, "a start replaces the never-started fingerprint");
    assert_eq!(after, backend.launch_fingerprint(), "and it is stable");

    assert_eq!(bounded!(backend.unload()), Ok(()));
    assert!(wait_gone(pid).await);
    assert_eq!(backend.launch_fingerprint(), after, "it survives the child's end");
}

#[tokio::test]
async fn an_engine_that_answers_a_wrong_status_is_failed_health() {
    // A status that is neither ready nor loading is a broken engine: the
    // probe says so and the backend passes it on rather than waiting.
    let fake = start(vec![Route::get("/health", vec![reply(200), reply(500)])]);
    let dir = scratch("wrong_status");
    let backend = OpenAiChildBackend::new(
        profile("lb4", &["sh", "-c", "sleep 600"], false),
        dir.clone(),
        "replica",
    )
    .with_bounds(bounds(
        Duration::from_secs(5),
        Duration::from_secs(600),
        Duration::from_millis(500),
        Duration::from_secs(2),
    ));
    let (report, seen) = spawn_report();
    bounded!(backend.start(&spec(fake.port), Generation(1), report.into_report())).expect("the engine becomes ready");
    let pid = seen.try_recv().expect("the spawn was reported").pids[0];
    let _guard = KillGuard::new(pid);

    let health = bounded!(backend.health()).expect("a live child answers health");
    let Health::Failed(text) = health else {
        panic!("a 500 on the health path is a failed engine, got {health:?}");
    };
    assert!(text.contains("500"), "{text}");
    assert_eq!(bounded!(backend.unload()), Ok(()));
    assert!(wait_gone(pid).await);
}

#[tokio::test]
async fn a_reserved_port_and_a_bad_generation_are_refused_before_any_spawn() {
    let dir = scratch("reserved_port");
    let backend = OpenAiChildBackend::new(
        profile("lb4", &["sh", "-c", "sleep 600"], false),
        dir.clone(),
        "replica",
    )
    .with_bounds(bounds(
        Duration::from_secs(5),
        Duration::from_secs(60),
        Duration::from_millis(500),
        Duration::from_secs(2),
    ));
    let (report, seen) = spawn_report();
    let reserved = LaunchSpec::new("m", "/m/x.gguf").with_port(Some(8000));
    let error = bounded!(backend.start(&reserved, Generation(1), report.into_report()))
        .expect_err("8000 is the router's own port");
    let EngineError::Start(text) = error else {
        panic!("a reserved port is refused as Start, got {error:?}");
    };
    assert!(text.contains("8000"), "{text}");
    assert!(seen.try_recv().is_err(), "a refused port spawned nothing");
    assert_eq!(
        bounded!(backend.health()).expect("nothing was started"),
        Health::Failed("not running".to_string())
    );

    let (zero, zero_seen) = spawn_report();
    let fake = start(ready());
    let error = bounded!(backend.start(&spec(fake.port), Generation(0), zero.into_report()))
        .expect_err("generation 0 is not a router generation");
    assert!(error.to_string().contains("was already used"), "{error}");
    assert!(zero_seen.try_recv().is_err());
}

/// What run (b) left UNSUPPORTED for this profile: the slot and metrics
/// endpoints it does not serve, and the park/wake pair it never drives (the
/// data plane itself — generate, sleep, wake, slots, metrics — is proven by
/// `tests/openai_child_lb4_data.rs`; the sleep/wake calls of a profile that
/// does name them reach the engine's port and take its answer).
#[tokio::test]
async fn slots_metrics_park_and_wake_stay_unsupported() {
    let fake = start(ready());
    let dir = scratch("run_b_stubs");
    let backend = OpenAiChildBackend::new(profile("lb4", &["sh", "-c", "sleep 600"], true), dir.clone(), "replica")
        .with_bounds(bounds(
            Duration::from_secs(5),
            Duration::from_secs(60),
            Duration::from_millis(500),
            Duration::from_secs(2),
        ));
    let (report, seen) = spawn_report();
    bounded!(backend.start(&spec(fake.port), Generation(1), report.into_report())).expect("the child starts");
    let pid = seen.try_recv().expect("the spawn was reported").pids[0];
    let _guard = KillGuard::new(pid);

    assert!(matches!(bounded!(backend.slots()), Err(EngineError::Unsupported(op)) if op == "slots"));
    assert!(matches!(bounded!(backend.metrics()), Err(EngineError::Unsupported(op)) if op == "metrics"));
    // Run (b): the sleep/wake calls of a profile that names them go to the
    // engine's port — this fake routes neither, and its 404 is the answer.
    assert!(matches!(
        bounded!(backend.sleep(Box::new(|_| true))),
        Err(EngineError::Failed { status: Some(404), .. })
    ));
    assert!(matches!(
        bounded!(backend.wake_from_sleep()),
        Err(EngineError::Failed { status: Some(404), .. })
    ));
    assert!(matches!(bounded!(backend.park(Box::new(|_| true))), Err(EngineError::Unsupported(op)) if op == "park"));
    assert!(matches!(bounded!(backend.wake(&[])), Err(EngineError::Unsupported(op)) if op == "wake"));
    assert_eq!(bounded!(backend.unload()), Ok(()));
    assert!(wait_gone(pid).await);
}

#[tokio::test]
async fn exited_reports_each_end_once_and_ignores_the_previous_process() {
    // (H1/D) A watcher armed BEFORE the restart's start() must not return the
    // old process's Exited: exited() reports a generation once and then waits
    // for the next process's end.
    let fake1 = start(ready());
    let dir = scratch("exited_per_generation");
    // One member pid file PER GENERATION: the leader writes it under its own
    // pid (`$$` differs between generation 1 and generation 2), so the read
    // after generation 2's kill can never look at a file that still holds
    // generation 1's member. The fork gate is per generation too: the shell
    // waits for `release.<its own pid>`, which each test writes only after
    // that generation's `start` returned.
    let member_of = |pid: u32| dir.join(format!("member.{pid}.pid"));
    let release_of = |pid: u32| dir.join(format!("release.{pid}.pid"));
    let cmd = format!(
        "until [ -f {}/release.$$.pid ]; do sleep 0.02; done; sleep 600 & echo $! > {}/member.$$.pid; wait",
        dir.display(),
        dir.display()
    );
    let backend = Arc::new(
        OpenAiChildBackend::new(profile("lb4", &["sh", "-c", &cmd], false), dir.clone(), "replica").with_bounds(
            bounds(
                Duration::from_secs(5),
                Duration::from_secs(60),
                Duration::from_millis(500),
                Duration::from_secs(2),
            ),
        ),
    );
    let (report, seen) = spawn_report();
    bounded!(backend.start(&spec(fake1.port), Generation(1), report.into_report())).expect("generation 1 starts");
    let spawned1 = seen.try_recv().expect("the first spawn was reported");
    let pid1 = spawned1.pids[0];
    let _guard1 = KillGuard::new(pid1);
    std::fs::write(release_of(pid1), b"").expect("generation 1's member fork is released");
    let member1 = wait_member(&member_of(pid1)).await;
    let _member_guard1 = KillGuard::new(member1);
    // Generation 1: the spawn report is the only pid snapshot the test can read
    // (later reap ticks refresh the owner thread's own snapshot, which no test
    // can read), and the member was forked after that read.
    assert!(
        !spawned1.pids.contains(&member1),
        "generation 1's member was forked after its tree read: {:?} vs {member1}",
        spawned1.pids
    );
    assert_eq!(bounded!(backend.unload()), Ok(()));
    let first = bounded!(backend.exited());
    assert_eq!(first.pid, pid1);
    assert_eq!(first.generation, Generation(1));
    assert!(wait_gone(member1).await, "generation 1's member died with its leader");

    // Arm the watcher first, on a task of its own, and let it POLL while the
    // old process's `Exited` is still the current state — that is the moment
    // it must refuse to answer — THEN start generation 2.
    let waiter = {
        let backend = Arc::clone(&backend);
        tokio::spawn(async move { backend.exited().await })
    };
    tokio::time::sleep(Duration::from_millis(50)).await;
    let fake2 = start(ready());
    let (report, seen) = spawn_report();
    bounded!(backend.start(&spec(fake2.port), Generation(2), report.into_report())).expect("generation 2 starts");
    let spawned2 = seen.try_recv().expect("the second spawn was reported");
    let pid2 = spawned2.pids[0];
    let guard2 = KillGuard::new(pid2);
    std::fs::write(release_of(pid2), b"").expect("generation 2's member fork is released");
    assert_ne!(pid2, pid1, "generation 2 is a new process");
    let member2 = wait_member(&member_of(pid2)).await;
    let _member_guard2 = KillGuard::new(member2);
    // Generation 2: same, its own spawn report is the only readable snapshot.
    assert!(
        !spawned2.pids.contains(&member2),
        "generation 2's member was forked after its tree read: {:?} vs {member2}",
        spawned2.pids
    );

    // KILL through generation 2's guard pidfd, never the bare number.
    signal::to_pidfd(&guard2.pidfd, Signal::KILL).expect("kill generation 2 from outside");
    let second = bounded!(waiter).expect("the watcher resolves");
    assert_eq!(second.pid, pid2, "the armed watcher waited for the new process");
    assert_eq!(second.generation, Generation(2));
    assert!(wait_gone(pid2).await);
    assert_eq!(
        backend.death_note(),
        Some(second.note),
        "killed from outside is a death on its own"
    );
    assert!(
        wait_gone(member2).await,
        "generation 2's own file holds generation 2's member: the group KILL \
         of the killed leader ends it too"
    );
}

#[tokio::test]
async fn a_start_cancelled_mid_readiness_leaves_no_child() {
    // (M1) Dropping the start future after the fork must stop the child:
    // the start guard hands the owner thread a Stop, so no engine runs
    // behind an abandoned start. The engine is wedged, so readiness never
    // comes and the future is genuinely dropped mid-poll.
    let fake = start(wedged());
    let dir = scratch("cancel_start");
    let backend = OpenAiChildBackend::new(
        profile("lb4", &["sh", "-c", "sleep 600"], false),
        dir.clone(),
        "replica",
    )
    .with_bounds(bounds(
        Duration::from_secs(10),
        Duration::from_secs(60),
        Duration::from_millis(500),
        Duration::from_millis(200),
    ));
    let (report, seen) = spawn_report();
    let launch = spec(fake.port);
    // Box::pin (not tokio::pin!): `drop` must drop the FUTURE itself — the
    // shadowed Pin wrapper would leave the future polling to the test's end.
    let mut future = Box::pin(backend.start(&launch, Generation(1), report.into_report()));
    let pid = loop {
        tokio::select! {
            done = &mut future => panic!("the wedged engine must not reach ready, got {done:?}"),
            () = tokio::time::sleep(Duration::from_millis(20)) => {
                if let Ok(spawned) = seen.try_recv() {
                    break spawned.pids[0];
                }
            }
        }
    };
    let _guard = KillGuard::new(pid);
    assert!(alive(pid), "the child runs while the start polls");

    drop(future);
    assert!(wait_gone(pid).await, "a dropped start left no child behind");
    let exit = bounded!(backend.exited());
    assert_eq!(exit.pid, pid);
    assert_eq!(exit.generation, Generation(1));
    assert_eq!(backend.death_note(), None, "the guard ended it on request");

    // The backend is free again: the next generation starts a fresh process.
    let second = start(ready());
    let (report, seen) = spawn_report();
    bounded!(backend.start(&spec(second.port), Generation(2), report.into_report()))
        .expect("a cancelled start frees the backend");
    let live = seen.try_recv().expect("the retry was reported").pids[0];
    let _live_guard = KillGuard::new(live);
    assert_eq!(bounded!(backend.unload()), Ok(()));
    assert!(wait_gone(live).await);
}

#[tokio::test]
async fn two_concurrent_starts_spawn_exactly_one_child() {
    // (M2) The start claim is atomic before any await: racing starts cannot
    // both pass a check-then-set, so exactly one of them forks.
    let fake = start(ready());
    let dir = scratch("concurrent_starts");
    let backend = OpenAiChildBackend::new(
        profile("lb4", &["sh", "-c", "sleep 600"], false),
        dir.clone(),
        "replica",
    )
    .with_bounds(bounds(
        Duration::from_secs(5),
        Duration::from_secs(60),
        Duration::from_millis(500),
        Duration::from_secs(2),
    ));
    let (first_report, first_seen) = spawn_report();
    let (second_report, second_seen) = spawn_report();
    let launch = spec(fake.port);
    let (first, second) = tokio::join!(
        backend.start(&launch, Generation(1), first_report.into_report()),
        backend.start(&launch, Generation(2), second_report.into_report()),
    );
    let mut started = 0;
    let mut refused = Vec::new();
    for outcome in [first, second] {
        match outcome {
            Ok(ready) => {
                assert_eq!(ready.slots, 1);
                started += 1;
            }
            Err(EngineError::Start(text)) => refused.push(text),
            Err(error) => panic!("the losing start is refused as Start, got {error:?}"),
        }
    }
    assert_eq!(started, 1, "exactly one start won the claim: {refused:?}");
    let text = refused.join(" + ");
    assert!(
        text.contains("already starting") || text.contains("already running"),
        "the loser names the claim: {text}"
    );
    let mut spawned = Vec::new();
    while let Ok(row) = first_seen.try_recv() {
        spawned.push(row);
    }
    while let Ok(row) = second_seen.try_recv() {
        spawned.push(row);
    }
    assert_eq!(spawned.len(), 1, "exactly one spawn happened: {spawned:?}");
    let pid = spawned[0].pids[0];
    let _guard = KillGuard::new(pid);
    assert_eq!(bounded!(backend.unload()), Ok(()));
    assert!(wait_gone(pid).await);
}

#[tokio::test]
async fn an_engine_survives_the_blocking_pools_idle_retirement() {
    // H2 REGRESSION, and this is why this test takes 12 s:
    // `PR_SET_PDEATHSIG` follows the THREAD that forked (`process/spawn.rs`,
    // the anchor-thread caveat — `serve/engine/lifeline.py` L9-13). While the
    // fork ran on tokio's blocking pool, that pool thread was retired after
    // ~10 s of idleness and the engine took its parent-death signal although
    // the router was alive. The owner is a dedicated std thread now, so an
    // engine idling for 12 s — past the pool's idle timeout, with no other
    // blocking work running — must still be up.
    let fake = start(ready());
    let dir = scratch("anchor_thread");
    let backend = OpenAiChildBackend::new(
        profile("lb4", &["sh", "-c", "sleep 600"], false),
        dir.clone(),
        "replica",
    )
    .with_bounds(bounds(
        Duration::from_secs(5),
        Duration::from_secs(600),
        Duration::from_millis(500),
        Duration::from_secs(2),
    ));
    let (report, seen) = spawn_report();
    bounded!(backend.start(&spec(fake.port), Generation(1), report.into_report())).expect("the child starts");
    let pid = seen.try_recv().expect("the spawn was reported").pids[0];
    let _guard = KillGuard::new(pid);

    tokio::time::sleep(Duration::from_secs(12)).await;

    assert!(alive(pid), "the engine outlived the blocking pool's idle retirement");
    assert_eq!(
        bounded!(backend.health()).expect("health after the long wait"),
        Health::Ready
    );
    assert_eq!(backend.death_note(), None, "nothing died on its own during the wait");
    assert_eq!(bounded!(backend.unload()), Ok(()));
    assert!(wait_gone(pid).await);
}

/// The guard of a test child, against pid reuse: the guard's pidfd names the
/// original child - the one the guard was made for - so when the kernel
/// recycles that number onto a fresh child and the guard's `pid` field names
/// the fresh child (the shape reuse leaves behind), the guard's `Drop` still
/// signals only the descriptor: the dead, reaped original. The fresh child
/// survives. The plant - killing by number in `Drop` - ends it.
#[test]
fn a_killguard_never_reaches_a_recycled_pid() {
    // The original: guarded (its pidfd opens at `new`), then killed and
    // reaped - the descriptor outlives the process, the number is freed.
    let mut original = Command::new("sleep")
        .arg("300")
        .spawn()
        .expect("the original child spawns");
    let original_pid = original.id();
    let mut guard = KillGuard::new(original_pid);
    // KILL through the guard's own verified pidfd, never the bare number.
    signal::to_pidfd(&guard.pidfd, Signal::KILL).expect("kill the original");
    assert_eq!(
        original.wait().expect("the original reaps").signal(),
        Some(9),
        "the original died on the test's KILL"
    );

    // The fresh child the kernel "recycles" the number onto: it carries its
    // own guard, so a failing assertion below leaks nothing.
    let mut fresh = Command::new("sleep")
        .arg("300")
        .spawn()
        .expect("the fresh child spawns");
    let fresh_pid = fresh.id();
    let _fresh_guard = KillGuard::new(fresh_pid);

    // The reuse itself: the guard's pid field now names the fresh child,
    // while its pidfd still names the reaped original.
    assert_eq!(guard.pid, original_pid, "the guard names the original");
    guard.pid = fresh_pid;
    drop(guard);

    // The fresh child is untouched: the descriptor path signals the dead
    // original and the recycled number is never signalled. `kill(2)` answers
    // before the target is observably dead, so the check is a bounded window:
    // the by-number plant shows up in it.
    assert!(
        tree::identity(fresh_pid).is_some(),
        "the fresh child {fresh_pid} is still there"
    );
    let grace_deadline = std::time::Instant::now() + Duration::from_secs(3);
    let mut exited = None;
    while std::time::Instant::now() < grace_deadline {
        match fresh.try_wait().expect("the fresh child answers try_wait") {
            None => std::thread::sleep(Duration::from_millis(20)),
            Some(status) => {
                exited = Some(status);
                break;
            }
        }
    }
    assert!(
        exited.is_none(),
        "the fresh child {fresh_pid} has not exited - the by-number plant ends it here"
    );

    // The dropped guard signalled ITS pidfd, which names the reaped
    // original. `_fresh_guard` holds the fresh child's own pidfd and only
    // acts here, at the end of the test.
    assert!(fresh.kill().is_ok(), "the fresh child is killed");
    assert!(fresh.wait().is_ok(), "the fresh child is reaped");
}

/// The other half of the guard: made for a LIVE child it really ends it -
/// `Drop` sends KILL through the verified pidfd and the child comes back
/// dead on signal 9. A guard that silently did nothing fails here.
#[test]
fn a_killguard_kills_its_live_child() {
    let mut child = Command::new("sleep").arg("300").spawn().expect("the child spawns");
    let guard = KillGuard::new(child.id());
    drop(guard);

    // Bounded so the test can never hang: still running at the deadline
    // means the guard did nothing.
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        match child.try_wait().expect("the child answers try_wait") {
            Some(status) => {
                assert_eq!(status.signal(), Some(9), "the child died on the guard's KILL");
                return;
            }
            None if std::time::Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                panic!("the guard left its live child running");
            }
            None => std::thread::sleep(Duration::from_millis(50)),
        }
    }
}

/// Review F1's retry: an EINTR from `pidfd_open` is retried, not panicked -
/// the opener answers Interrupted twice and the third (real) attempt opens
/// our own pidfd. A guard that failed on the first EINTR loses the child.
#[test]
fn open_retrying_retries_an_interrupted_open() {
    let mut calls = 0usize;
    let pidfd = open_retrying(std::process::id(), |pid| {
        calls += 1;
        if calls <= 2 {
            Err(io::Error::from(io::ErrorKind::Interrupted))
        } else {
            signal::open(pid)
        }
    })
    .expect("the third attempt opens the pidfd");
    drop(pidfd);
    assert_eq!(calls, 3, "the two Interrupted answers were retried");
}

/// The retry bound's other side: a real error is returned at once, never
/// retried - EMFILE after exactly one call.
#[test]
fn open_retrying_gives_up_on_a_real_error() {
    let mut calls = 0usize;
    let err = open_retrying(std::process::id(), |_| {
        calls += 1;
        Err(io::Error::from_raw_os_error(24))
    })
    .expect_err("EMFILE is not Interrupted, so it is returned as is");
    assert_eq!(err.raw_os_error(), Some(24), "the EMFILE rides through");
    assert_eq!(calls, 1, "a real error must not be retried");
}

/// The message of a caught panic payload: a `panic!` with formatting args
/// carries a `String`, a literal `panic!("text")` a `&'static str`; anything
/// else reads as no message (the `contains` asserts of the panic tests fail
/// then, never silently pass).
fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<String>() {
        return s.clone();
    }
    if let Some(s) = payload.downcast_ref::<&str>() {
        return (*s).to_string();
    }
    String::new()
}

/// Runs `run` under `catch_unwind(AssertUnwindSafe(..))` and returns
/// `Ok(value)` or `Err(message)` (the default hook still prints the caught
/// panic to stderr). The payload is downcast on the DEREFERENCED box,
/// `&*payload`: downcasting on `&payload` would ask the `Box` itself and
/// never match. The child stays owned by the test, which kills and waits it
/// on every path.
fn run_capturing_panic<T>(run: impl FnOnce() -> T) -> Result<T, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)).map_err(|p| panic_text(&*p))
}

/// Review F2 through `if_alive_with`: only `NotFound` means gone - a reader
/// that always answers `NotFound` on a LIVE child yields `None` and leaves the
/// child running (an opener failure would be read as the child's death by a
/// guard that swallowed the wrong errors).
#[test]
fn if_alive_reads_only_not_found_as_gone() {
    let mut child = Command::new("sleep").arg("300").spawn().expect("the child spawns");
    let guard = KillGuard::if_alive_with(
        child.id(),
        |_| Err(io::Error::from(io::ErrorKind::NotFound)),
        signal::open,
    );
    assert!(guard.is_none(), "NotFound is the only gone");
    assert!(
        matches!(child.try_wait(), Ok(None)),
        "the live child was left running - the guard never mistook a read error for its death"
    );
    let _ = child.kill();
    let _ = child.wait();
}

/// Review F2 through `if_alive_with`, the panic side: a transient read
/// failure is raised, not swallowed - the live child must not be skipped.
#[test]
fn if_alive_panics_on_a_transient_stat_error() {
    let mut child = Command::new("sleep").arg("300").spawn().expect("the child spawns");
    let pid = child.id();
    let outcome = run_capturing_panic(|| {
        KillGuard::if_alive_with(
            pid,
            |_| Err(io::Error::from(io::ErrorKind::PermissionDenied)),
            signal::open,
        )
    });
    let Err(msg) = outcome else {
        let _ = child.kill();
        let _ = child.wait();
        panic!("a PermissionDenied stat read must panic, not skip the live child");
    };
    assert!(msg.contains("unreadable"), "the panic names the read failure: {msg}");
    let _ = child.kill();
    let _ = child.wait();
}

/// `if_alive` on a child that exited and was reaped: its `/proc` entry is
/// gone for good, so there is nothing to leak and no guard is made. If one
/// were made anyway the pid could already be reused - the guard is FORGOTTEN
/// so its Drop never signals whatever process now carries the number.
#[test]
fn if_alive_of_a_reaped_child_is_none() {
    let mut child = Command::new("sleep").arg("300").spawn().expect("the child spawns");
    let pid = child.id();
    // The test owns this `Child` and has not waited on it, so the pid is
    // still its own until the `wait` below reaps it: `Child::kill` (the
    // same KILL the `kill -9` sent) can never reach a recycled pid here.
    child.kill().expect("kill the child");
    assert_eq!(
        child.wait().expect("the child reaps").signal(),
        Some(9),
        "the child died on the test's KILL"
    );
    if let Some(guard) = KillGuard::if_alive(pid) {
        std::mem::forget(guard);
        panic!("the reaped child {pid} is gone, so there is nothing to guard");
    }
}

/// A transient `/proc` read failure inside `new` panics ("unreadable")
/// instead of being read as "no process": a guard whose first read hit a
/// transient error would otherwise never be made for a live child. Through
/// `new_with`, so a call site reverted to `tree::identity` fails here.
#[test]
fn new_panics_on_a_transient_stat_error() {
    let mut child = Command::new("sleep").arg("300").spawn().expect("the child spawns");
    let pid = child.id();
    let outcome = run_capturing_panic(|| {
        KillGuard::new_with(
            pid,
            |_| Err(io::Error::from(io::ErrorKind::PermissionDenied)),
            signal::open,
        )
    });
    let Err(msg) = outcome else {
        let _ = child.kill();
        let _ = child.wait();
        panic!("a PermissionDenied stat read must panic, not read as gone");
    };
    assert!(msg.contains("unreadable"), "the panic names the read failure: {msg}");
    assert!(
        !msg.contains("no process"),
        "a transient failure is never read as gone: {msg}"
    );
    let _ = child.kill();
    let _ = child.wait();
}

/// `new` goes through `open_retrying`: an EINTR `pidfd_open` is retried, not
/// panicked, and the guard the third attempt produces really kills its child.
#[test]
fn new_retries_an_interrupted_open() {
    let mut child = Command::new("sleep").arg("300").spawn().expect("the child spawns");
    let pid = child.id();
    let mut calls = 0usize;
    let guard = KillGuard::new_with(pid, stat_of, |p| {
        calls += 1;
        if calls <= 2 {
            Err(io::Error::from(io::ErrorKind::Interrupted))
        } else {
            signal::open(p)
        }
    });
    assert_eq!(calls, 3, "the two Interrupted answers were retried");
    drop(guard);

    // Bounded so the test can never hang: still running at the deadline
    // means the guard did nothing.
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        match child.try_wait().expect("the child answers try_wait") {
            Some(status) => {
                assert_eq!(status.signal(), Some(9), "the child died on the retried guard's KILL");
                return;
            }
            None if std::time::Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                panic!("the retried guard left its live child running");
            }
            None => std::thread::sleep(Duration::from_millis(50)),
        }
    }
}

/// A pidfd open that fails for a real reason panics with the error: a guard
/// that could not open its descriptor would be a silent no-op.
#[test]
fn new_panics_with_the_open_error() {
    let mut child = Command::new("sleep").arg("300").spawn().expect("the child spawns");
    let pid = child.id();
    let outcome = run_capturing_panic(|| KillGuard::new_with(pid, stat_of, |_| Err(io::Error::from_raw_os_error(24))));
    let Err(msg) = outcome else {
        let _ = child.kill();
        let _ = child.wait();
        panic!("an EMFILE pidfd_open must panic, not guard");
    };
    assert!(msg.contains("os error 24"), "the panic carries the open error: {msg}");
    let _ = child.kill();
    let _ = child.wait();
}

/// `if_alive` on a LIVE child (the plain call site): a guard is made, and
/// dropping it ends the child on KILL through the verified pidfd.
#[test]
fn if_alive_of_a_live_child_guards_and_kills_it() {
    let mut child = Command::new("sleep").arg("300").spawn().expect("the child spawns");
    let guard = KillGuard::if_alive(child.id()).expect("a live child gets a guard");
    drop(guard);

    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        match child.try_wait().expect("the child answers try_wait") {
            Some(status) => {
                assert_eq!(status.signal(), Some(9), "the child died on the guard's KILL");
                return;
            }
            None if std::time::Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                panic!("the guard left its live child running");
            }
            None => std::thread::sleep(Duration::from_millis(50)),
        }
    }
}

/// The open's ESRCH (the child exited while `if_alive` was deciding): the
/// child is gone, so no guard is made - not a panic.
#[test]
fn if_alive_of_an_esrch_open_is_none() {
    let mut child = Command::new("sleep").arg("300").spawn().expect("the child spawns");
    let guard = KillGuard::if_alive_with(child.id(), stat_of, |_| Err(io::Error::from_raw_os_error(3)));
    assert!(
        guard.is_none(),
        "an ESRCH pidfd_open is an exit in the window, not a failure"
    );
    let _ = child.kill();
    let _ = child.wait();
}

/// A child exiting in the window between the identity read and the read that
/// follows the open: the second read answers `NotFound`, so `if_alive` returns
/// `None` - it must not re-read identity separately and panic "vanished".
#[test]
fn if_alive_of_a_child_exiting_in_the_window_is_none() {
    let mut child = Command::new("sleep").arg("300").spawn().expect("the child spawns");
    let pid = child.id();
    let mut calls = 0usize;
    let guard = KillGuard::if_alive_with(
        pid,
        |p| {
            calls += 1;
            if calls == 1 {
                stat_of(p)
            } else {
                Err(io::Error::from(io::ErrorKind::NotFound))
            }
        },
        signal::open,
    );
    assert!(
        guard.is_none(),
        "a NotFound after the open is an exit in the window, not a vanished panic"
    );
    let _ = child.kill();
    let _ = child.wait();
}
