//! BP2 (plan §6 P1: "child port choice (never 8000/8013, retry on
//! EADDRINUSE)"): the relaunch of a picked port the child died
//! address-in-use on, and the owned readiness of the port.
//!
//! Two behaviours are proven here, both in
//! `openai_child::backend`'s `start`:
//!
//! 1. RETRY — when the port was PICKED (`spec.port` was `None`) and the
//!    child ends before ready with a death note for which
//!    `process::port::is_address_in_use` is true, the failed child is
//!    already reaped by its owner thread, a FRESH port is picked, argv/env
//!    are re-rendered with it, the child is spawned again under the SAME
//!    generation, and `on_spawn` is reported again (`SpawnReport` is
//!    `FnMut` since the BP2 hook: the LAST call wins — the router's
//!    registry replaces a same-generation tree,
//!    `flowtilla-router` `registry::on_spawned`). At most three launches;
//!    after the third address-in-use death the `Start` error names every
//!    port tried. Only an address-in-use death retries: any other death, a
//!    fixed `spec.port`, a timeout and a stop fail exactly as before.
//!
//! 2. OWNED READINESS — a `Health::Ready` probe is the child's only after
//!    the port is proven ours: every LISTEN socket on the port (state `0A`
//!    in `/proc/net/tcp` and `tcp6`) must be held by the tree this start
//!    reported (`process::port::port_is_ours`, modelled on the conformance
//!    runner's `port_is_ours`, `flowtilla-conformance/src/runner.rs` — the
//!    LC4 DS fix for "a foreign listener on the chosen port is not the
//!    target"). A stranger answering keeps the poll going; the ready
//!    deadline still ends it.
//!
//! Harness: the one of `tests/openai_child_pr2_port.rs` and
//! `tests/openai_child_lb4_life.rs` — the scripted fake
//! (`tests/fake_openai/fake.rs`) for the HTTP side, a real child process
//! for the process side, test profiles from the one parser, deadlines from
//! [`OpenAiChildBackend::with_bounds`], every await under [`bounded`] and
//! every started child under a [`KillGuard`]. The readiness half needs the
//! child to answer on the port the BACKEND picked, so that child is `socat`
//! forwarding the picked port to the fake; a missing socat is a panic with
//! the install hint, never a skip. Each launch counts itself in a
//! test-owned counter file and records its RENDERED port, so the test knows
//! how many launches happened and which ports were tried. No test touches a
//! reserved port as a child port, and nothing binds 8000 or 8013.

#![allow(clippy::unwrap_used, clippy::expect_used)]

// The shared fake also serves LB2/LB3/LB4/PR2; like them this binary uses
// every part of it — the recorded health reply drives readiness, and the
// data-plane route proves what this run does NOT call — so nothing of it
// reads as dead code here.
#[path = "fake_openai/fake.rs"]
mod fake;

use std::io::{self, Write as _};
use std::net::TcpListener;
use std::os::fd::OwnedFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

use fake::{fixture, sse_steps, start, Route, Step};
use flowtilla_config::profile::{parse_profiles, EngineProfile};
use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::openai_child::backend::{LifeBounds, OpenAiChildBackend, RetryGap, RunState};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::process::port::RESERVED_PORTS;
use flowtilla_engine::process::signal;
use flowtilla_engine::process::stop::StopBounds;
use flowtilla_engine::process::tree;
use rustix::process::Signal;
use serde_json::json;

/// The bound of every await in this file: the longest thing a test waits for
/// is a readiness of at most 10 s (three launches and a socat bind) or a
/// stop ladder of at most 2.5 s.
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
/// `/dev/null`; `logs/` is git-ignored) — the one of
/// `tests/openai_child_pr2_port.rs`.
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/openai_child_bp2_retry")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// A test profile: `argv` verbatim, the health probe on `/health` with the
/// llama.cpp status pair, `signals` as the stop method — the one of
/// `tests/openai_child_pr2_port.rs`.
fn profile(name: &str, argv: &[&str]) -> EngineProfile {
    let body = json!({
        "name": name,
        "argv": argv,
        "env": [["BP2_MARK", "kept"]],
        "health": {"path": "/health", "loading_status": [503], "ready_status": 200},
        "stop": "signals",
        "caps": {"tools": true, "grammar": false, "logprobs": true, "vision": false,
                 "prompt_cache": false, "multi_card": "one"},
    });
    parse_profiles("profiles", &json!([body]))
        .unwrap()
        .remove(name)
        .unwrap()
}

/// Short deadlines: readiness, the readiness poll, one probe, the
/// loading-after-ready deadline and the stop ladder — the one of
/// `tests/openai_child_pr2_port.rs`.
fn bounds(ready: Duration) -> LifeBounds {
    LifeBounds {
        ready,
        poll: Duration::from_millis(20),
        probe: Duration::from_millis(500),
        loading_after_ready: Duration::from_secs(60),
        stall: Duration::from_secs(2),
        first_token: Duration::from_secs(2),
        stop: StopBounds {
            quit: None,
            term: Duration::from_millis(500),
            kill: Duration::from_secs(2),
        },
    }
}

/// The spawn reports: every [`Spawned`] the start reported, as a channel the
/// test reads once `start` returns. BP2 lets one start report MORE THAN ONCE
/// (the relaunch of a picked port), so the receiver keeps every report.
fn spawn_reports() -> (SpawnReportIn, std::sync::mpsc::Receiver<Spawned>) {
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

/// The drop guard every started child gets (the one of
/// `tests/openai_child_lb4_life.rs`): an assertion failing below still ends
/// the child on unwind, and the kill goes through the pidfd opened at `new`,
/// so a pid the kernel recycled is never reached. `if_alive` answers `None`
/// ONLY on a real no-such-process, for a child a call already stopped.
struct KillGuard {
    pidfd: OwnedFd,
}

impl KillGuard {
    fn new(pid: u32) -> Self {
        let Some(before) = gone_or_panic(pid, stat_of(pid)) else {
            panic!("KillGuard: no process {pid} to guard (NotFound)");
        };
        let id = ident_of(pid, &before);
        let pidfd = open_retrying(pid, signal::open)
            .unwrap_or_else(|e| panic!("KillGuard: pidfd_open({pid}) failed ({:?}): {e}", e.kind()));
        let Some(after) = gone_or_panic(pid, stat_of(pid)) else {
            panic!("KillGuard: process {pid} exited during pidfd_open");
        };
        assert_eq!(
            ident_of(pid, &after),
            id,
            "KillGuard: process {pid} changed during pidfd_open"
        );
        Self { pidfd }
    }

    fn if_alive(pid: u32) -> Option<Self> {
        let id = ident_of(pid, &gone_or_panic(pid, stat_of(pid))?);
        let pidfd = match open_retrying(pid, signal::open) {
            Ok(fd) => fd,
            Err(e) if e.raw_os_error() == Some(3) => return None,
            Err(e) => panic!("KillGuard: pidfd_open({pid}) failed ({:?}): {e}", e.kind()),
        };
        let after = gone_or_panic(pid, stat_of(pid))?;
        assert_eq!(
            ident_of(pid, &after),
            id,
            "KillGuard: process {pid} changed during pidfd_open"
        );
        Some(Self { pidfd })
    }
}

impl Drop for KillGuard {
    fn drop(&mut self) {
        let _ = signal::to_pidfd(&self.pidfd, Signal::KILL);
    }
}

/// The raw `/proc/<pid>/stat` line: `Err(NotFound)` only when the process is
/// gone for good — every other error is a transient read failure.
fn stat_of(pid: u32) -> io::Result<String> {
    std::fs::read_to_string(format!("/proc/{pid}/stat"))
}

/// `signal::open` with the EINTR retry a raw syscall needs: at most 5
/// attempts in all.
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

/// The one "gone or panic" decision behind every `/proc` read of the guard.
fn gone_or_panic(pid: u32, res: io::Result<String>) -> Option<String> {
    match res {
        Err(e) if e.kind() == io::ErrorKind::NotFound => None,
        Err(e) => panic!("KillGuard: /proc/{pid}/stat unreadable ({:?}): {e}", e.kind()),
        Ok(text) => Some(text),
    }
}

/// The start-time identity of a line read through the guard's reader.
fn ident_of(pid: u32, text: &str) -> (u64, u32) {
    tree::parse_identity(text).unwrap_or_else(|| panic!("KillGuard: /proc/{pid}/stat unparsable"))
}

/// True while `/proc/<pid>` says the process exists (the one of
/// `tests/openai_child_lb4_life.rs`).
fn alive(pid: u32) -> bool {
    Path::new(&format!("/proc/{pid}")).exists()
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

/// Waits (bounded, 20 ms steps) until `path` holds a non-empty text: what a
/// child writes about its own launch becomes observable without racing the
/// first read (the one of `tests/openai_child_pr2_port.rs`).
async fn wait_written(path: &Path) -> String {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        if let Ok(text) = std::fs::read_to_string(path) {
            if !text.is_empty() {
                return text;
            }
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "{} never held what the child was to write",
            path.display()
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// Waits (bounded) until `path` holds at least `count` lines, and answers
/// them: every launch of a retrying start appends its rendered port, so the
/// test reads the ports tried once the start is over.
async fn wait_lines(path: &Path, count: usize) -> Vec<String> {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let lines: Vec<String> = std::fs::read_to_string(path)
            .map(|text| text.lines().map(str::to_string).collect())
            .unwrap_or_default();
        if lines.len() >= count {
            return lines;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "{} never held {count} lines (it holds {})",
            path.display(),
            lines.len()
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// The number of lines the counter file holds: one per launch, so the test
/// counts the launches exactly.
fn launch_count(counter: &Path) -> usize {
    std::fs::read_to_string(counter)
        .unwrap_or_default()
        .lines()
        .filter(|line| !line.trim().is_empty())
        .count()
}

/// Every line of every log copy of the replica (`replica.log` and the
/// rotated `replica.log.1..3` the start rotation keeps): a retry's ONE line
/// is written before the next spawn rotates the log, so it may sit in any
/// copy by the time the test reads it.
fn log_lines(dir: &Path) -> Vec<String> {
    let mut lines = Vec::new();
    for suffix in ["", ".1", ".2", ".3"] {
        let path = dir.join(format!("replica.log{suffix}"));
        if let Ok(text) = std::fs::read_to_string(path) {
            lines.extend(text.lines().map(str::to_string));
        }
    }
    lines
}

/// True when some log line names BOTH ports: the retry's ONE line names the
/// port given up and the next one.
fn retry_line_names(dir: &Path, given_up: u16, next: u16) -> bool {
    log_lines(dir)
        .iter()
        .any(|line| line.contains(&given_up.to_string()) && line.contains(&next.to_string()))
}

/// True when some log line carries the retry's wording: T3's "no retry line"
/// reads this (the child's own `Address already in use` text does NOT match —
/// the retry line says "relaunching").
fn any_retry_line(dir: &Path) -> bool {
    log_lines(dir).iter().any(|line| line.contains("relaunching"))
}

/// The fake's routes: the health probe that is ready at once and stays
/// ready, plus the engine's own data-plane route a launch's readiness must
/// never touch (the convention of `tests/openai_child_pr2_port.rs`: the
/// recorded stream proves what the run does NOT call).
fn routes() -> Vec<Route> {
    let stream = fixture("llama_server/chat_stream_ok.sse");
    let mut streamed = sse_steps(&stream);
    streamed.push(Step::Close);
    vec![
        Route::get(
            "/health",
            vec![vec![Step::Send(fixture("llama_server/health_ok.resp"))]],
        ),
        Route::post(
            "/v1/chat/completions",
            vec![vec![Step::Stall(Duration::from_millis(50))], streamed],
        ),
    ]
}

/// One request the fake saw, as one line (the one of
/// `tests/openai_child_pr2_port.rs`).
fn seen_line(r: &fake::Seen) -> String {
    format!(
        "{} {}?{} {:?}",
        r.method,
        r.path,
        r.query,
        String::from_utf8_lossy(&r.body)
    )
}

/// socat forwards the picked port to the fake, so the readiness poll of a
/// launch the router gave NO port reaches the fake THROUGH the child. A
/// missing socat fails with its install hint — never a skip.
fn require_socat() {
    let answers = std::process::Command::new("socat")
        .arg("-V")
        .output()
        .is_ok_and(|out| out.status.success());
    assert!(
        answers,
        "socat is missing: install it with `apt install socat` or `dnf install socat` — \
         this test proves readiness on the picked port and never skips"
    );
}

/// T4's stranger: the TEST's own holder of the picked port — a listener
/// bound to `port` answering every request with a bare 200, in the TEST
/// process (not in the child). Its LISTEN socket is therefore provably
/// outside the child's tree, and the owned-readiness check must refuse it:
/// a stranger answering is not our readiness. The answers counter proves the
/// stranger DID answer before the deadline ended the start — without it the
/// test would pass vacuously on a port nothing answers.
struct Stranger {
    answers: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Stranger {
    fn start(port: u16) -> Self {
        let listener = TcpListener::bind(("127.0.0.1", port)).expect("the test binds the picked port");
        listener
            .set_nonblocking(true)
            .expect("the stranger's listener is nonblocking");
        let answers = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let spin = Arc::clone(&answers);
        let flag = Arc::clone(&stop);
        let thread = std::thread::spawn(move || {
            while !flag.load(Ordering::SeqCst) {
                let Ok((mut stream, _)) = listener.accept() else {
                    std::thread::sleep(Duration::from_millis(5));
                    continue;
                };
                spin.fetch_add(1, Ordering::SeqCst);
                // A bare 200: `probe::health` reads the status alone and
                // never a body.
                let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                let _ = stream.flush();
            }
        });
        Self {
            answers,
            stop,
            thread: Some(thread),
        }
    }

    fn answered(&self) -> usize {
        self.answers.load(Ordering::SeqCst)
    }
}

impl Drop for Stranger {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// T1/T5: the first launch records its rendered port, counts itself, writes
/// `bind: Address already in use` to stderr (the log's tail, so the death
/// note) and exits 1; the SECOND launch — the relaunch on the fresh port —
/// records its own port and `exec socat`s that port to the fake, which
/// answers `/health` 200. One script for both roles: the counter file is
/// what tells them apart.
fn relaunch_script(fake_port: u16) -> String {
    format!(
        "n=$(cat \"$0\" 2>/dev/null | wc -l); printf '%s\\n' x >> \"$0\"; \
         printf '%s\\n' \"{{port}}\" >> \"$1\"; \
         if [ \"$n\" -lt 1 ]; then echo \"bind: Address already in use\" >&2; exit 1; fi; \
         exec socat \"TCP-LISTEN:{{port}},bind=127.0.0.1,reuseaddr,fork\" \"TCP:127.0.0.1:{fake_port}\""
    )
}

/// T2: every launch counts itself, records its rendered port, writes the
/// address-in-use line and exits 1.
fn die_address_in_use_script() -> &'static str {
    "printf '%s\\n' x >> \"$0\"; printf '%s\\n' \"{port}\" >> \"$1\"; \
     echo \"bind: Address already in use\" >&2; exit 1"
}

/// T3: a launch that dies with ANOTHER text — the counter, then "model file
/// missing" on stderr, exit 3.
fn die_other_text_script() -> &'static str {
    "printf '%s\\n' x >> \"$0\"; echo \"model file missing\" >&2; exit 3"
}

/// T4: the child records its rendered port and `exec sleep 300`s — it NEVER
/// binds, so the port can only be answered by the stranger.
fn never_binds_script() -> &'static str {
    "printf '%s\\n' x >> \"$0\"; printf '%s\\n' \"{port}\" > \"$1\"; exec sleep 300"
}

/// T1: the first launch dies address-in-use; the relaunch on a FRESH port
/// reaches ready. `on_spawn` was called TWICE with different trees under the
/// SAME generation; the second tree's first pid is alive and the first is
/// gone (its owner reaped it before publishing the `Exited` this retried
/// from); and the ONE log line names both ports.
#[tokio::test]
async fn a_picked_port_taken_from_under_the_child_is_given_up_and_relaunched() {
    require_socat();
    let fake = start(routes());
    let dir = scratch("retry_one");
    let counter = dir.join("launches");
    let ports = dir.join("ports.txt");
    let counter_text = counter.to_string_lossy().into_owned();
    let ports_text = ports.to_string_lossy().into_owned();
    let script = relaunch_script(fake.port);
    let backend = OpenAiChildBackend::new(
        profile("bp2", &["sh", "-c", &script, &counter_text, &ports_text]),
        dir.clone(),
        "replica",
    )
    .with_bounds(bounds(Duration::from_secs(10)));

    // The actor's shape: a spec with NO port, so the backend picks it — the
    // only shape BP2's retry applies to.
    let spec = LaunchSpec::new("m", "/m/x.gguf");
    let (report, seen) = spawn_reports();
    let ready = bounded!(backend.start(&spec, Generation(1), report.into_report()))
        .expect("the relaunch on the fresh port reaches ready");
    assert_eq!(ready.slots, 1);

    // TWICE, different trees, ONE generation: the relaunch is the same
    // start, so `SpawnReport` (FnMut since the BP2 hook) is called again and
    // the LAST call wins.
    let first = seen.try_recv().expect("the first launch was reported");
    let second = seen.try_recv().expect("the relaunch was reported again");
    assert!(seen.try_recv().is_err(), "exactly two launches, so exactly two reports");
    assert_eq!(first.generation, Generation(1));
    assert_eq!(
        second.generation,
        Generation(1),
        "the relaunch is under the SAME generation"
    );
    assert_ne!(first.pids, second.pids, "the relaunch is a different tree");
    let pid1 = first.pids[0];
    let pid2 = second.pids[0];
    let guard = KillGuard::new(pid2);

    // The failed child is gone — reaped by its owner thread, which publishes
    // the `Exited` state only after the reap — and the relaunched child is
    // alive.
    assert!(wait_gone(pid1).await, "the address-in-use child is reaped and gone");
    assert!(alive(pid2), "the relaunched child is alive");

    // Both ports were tried, and they are distinct: the relaunch gets a
    // FRESH one.
    let lines = wait_lines(&ports, 2).await;
    let p1: u16 = lines[0].trim().parse().expect("the first launch recorded its port");
    let p2: u16 = lines[1].trim().parse().expect("the relaunch recorded its port");
    assert_ne!(p1, p2, "the relaunch gets a FRESH port");
    assert!(
        !RESERVED_PORTS.contains(&p1) && !RESERVED_PORTS.contains(&p2),
        "neither picked port is one a child may take: {p1}, {p2}"
    );
    assert_eq!(launch_count(&counter), 2, "exactly two launches happened");

    // The retry's ONE log line names the port given up and the next one.
    assert!(
        retry_line_names(&dir, p1, p2),
        "a log line names the port given up ({p1}) and the next ({p2}); the log holds: {:?}",
        log_lines(&dir)
    );

    // The readiness probes went THROUGH the relaunched child to the fake
    // (the fake saw them on the picked port's behalf), and nothing else was
    // touched.
    let calls = fake.requests();
    assert!(
        !calls.is_empty(),
        "the readiness probes went through the child to the fake"
    );
    assert!(
        calls.iter().all(|seen| seen.method == "GET" && seen.path == "/health"),
        "a readiness run touches nothing but its health probe: {:?}",
        calls.iter().map(seen_line).collect::<Vec<_>>()
    );
    // The probe went to the port the RELAUNCHED child was rendered with: the
    // `host` header is the address the backend probes (`probe::health` sets
    // it), and that is the fresh port, not the one given up.
    for seen in &calls {
        let host = seen
            .headers
            .iter()
            .find(|(name, _)| name == "host")
            .map(|(_, value)| value.as_str());
        assert_eq!(
            host,
            Some(format!("127.0.0.1:{p2}").as_str()),
            "the probe went to the fresh port the relaunched child renders"
        );
    }

    bounded!(backend.unload()).expect("unload ends the relaunched child");
    assert!(wait_gone(pid2).await, "the relaunched child is gone after unload");
    drop(guard);
}

/// T2: every launch dies address-in-use — after exactly THREE launches the
/// start fails with `Start` naming the three distinct ports tried, and never
/// a fourth launch (the P3 plant lets a fourth through, and this fails).
#[tokio::test]
async fn every_launch_dying_address_in_use_fails_the_start_naming_every_port_tried() {
    let fake = start(routes());
    let dir = scratch("retry_three");
    let counter = dir.join("launches");
    let ports = dir.join("ports.txt");
    let counter_text = counter.to_string_lossy().into_owned();
    let ports_text = ports.to_string_lossy().into_owned();
    let backend = OpenAiChildBackend::new(
        profile(
            "bp2",
            &["sh", "-c", die_address_in_use_script(), &counter_text, &ports_text],
        ),
        dir,
        "replica",
    )
    .with_bounds(bounds(Duration::from_secs(10)));

    let spec = LaunchSpec::new("m", "/m/x.gguf");
    let (report, seen) = spawn_reports();
    let error = bounded!(backend.start(&spec, Generation(1), report.into_report()))
        .expect_err("three address-in-use deaths fail the start");
    let EngineError::Start(note) = error else {
        panic!("a start that lost its child three times is Start, got {error:?}");
    };

    // Three DISTINCT ports, each named by the error.
    let lines = wait_lines(&ports, 3).await;
    let tried: Vec<u16> = lines
        .iter()
        .map(|line| line.trim().parse().expect("a launch recorded its port"))
        .collect();
    assert_eq!(tried.len(), 3, "three launches recorded three ports");
    assert_ne!(tried[0], tried[1], "the first retry picks a FRESH port");
    assert_ne!(tried[1], tried[2], "the second retry picks a FRESH port");
    assert_ne!(tried[0], tried[2], "every port tried is distinct");
    for port in &tried {
        assert!(
            note.contains(&port.to_string()),
            "the error names every port tried ({port}): {note}"
        );
    }

    // Exactly three launches — never a fourth.
    assert_eq!(
        launch_count(&counter),
        3,
        "exactly three launches: the bound is three, not four"
    );

    // Each launch was reported before it died (the spawn report precedes the
    // death), all under the one generation.
    let first = seen.try_recv().expect("the first launch was reported");
    let second = seen.try_recv().expect("the second launch was reported");
    let third = seen.try_recv().expect("the third launch was reported");
    assert!(seen.try_recv().is_err(), "no fourth launch, no fourth report");
    assert_eq!(first.generation, Generation(1));
    assert_eq!(second.generation, Generation(1));
    assert_eq!(third.generation, Generation(1));
    let _ = fake;
}

/// T3: a launch that dies with ANOTHER text ("model file missing", exit 3)
/// gets exactly ONE launch and the old error — only an address-in-use death
/// retries (the P2 plant retries on any death, and this fails).
#[tokio::test]
async fn a_death_that_is_not_address_in_use_never_retries() {
    let fake = start(routes());
    let dir = scratch("no_retry_other_death");
    let counter = dir.join("launches");
    let counter_text = counter.to_string_lossy().into_owned();
    let backend = OpenAiChildBackend::new(
        profile("bp2", &["sh", "-c", die_other_text_script(), &counter_text]),
        dir.clone(),
        "replica",
    )
    .with_bounds(bounds(Duration::from_secs(10)));

    let spec = LaunchSpec::new("m", "/m/x.gguf");
    let (report, seen) = spawn_reports();
    let error = bounded!(backend.start(&spec, Generation(1), report.into_report()))
        .expect_err("a child that dies with another text fails the start");
    let EngineError::Start(note) = error else {
        panic!("a start that lost its child is Start, got {error:?}");
    };
    // The OLD error: the death note, as before BP2.
    assert!(note.contains("model file missing"), "the death note: {note}");
    assert!(note.contains("code 3"), "the note carries the exit status: {note}");

    // Exactly ONE launch, reported once.
    assert_eq!(
        launch_count(&counter),
        1,
        "exactly one launch: another death never retries"
    );
    let only = seen.try_recv().expect("the one launch was reported");
    assert!(seen.try_recv().is_err(), "and it was reported once");
    assert_eq!(only.generation, Generation(1));

    // No retry line anywhere in the logs.
    assert!(
        !any_retry_line(&dir),
        "no retry line was written: {:?}",
        log_lines(&dir)
    );
    let _ = fake;
}

/// T4: the port is held by a STRANGER (the test's own 200-answering
/// listener) while the child never binds: the start never reports Ready —
/// with a short ready bound it ends `TimedOut`, and the child is stopped.
/// The owned-readiness check is what refuses the stranger (the P4 plant
/// skips it, and this start would answer Ready).
#[tokio::test]
async fn a_stranger_holding_the_picked_port_is_not_our_readiness() {
    let dir = scratch("stranger_port");
    let counter = dir.join("launches");
    let ports = dir.join("port.txt");
    let counter_text = counter.to_string_lossy().into_owned();
    let ports_text = ports.to_string_lossy().into_owned();
    let backend = Arc::new(
        OpenAiChildBackend::new(
            profile("bp2", &["sh", "-c", never_binds_script(), &counter_text, &ports_text]),
            dir.clone(),
            "replica",
        )
        .with_bounds(bounds(Duration::from_secs(2))),
    );

    // The start runs on a task of its own while the test watches the child
    // record its picked port and holds that port with the stranger.
    let task_backend = Arc::clone(&backend);
    let spec = LaunchSpec::new("m", "/m/x.gguf");
    let (report, seen) = spawn_reports();
    let start_task = tokio::spawn(async move { task_backend.start(&spec, Generation(1), report.into_report()).await });

    let text = wait_written(&ports).await;
    let port: u16 = text.trim().parse().expect("the child recorded its port");
    assert!(
        !RESERVED_PORTS.contains(&port),
        "the picked port is never one a child may take: {port}"
    );
    let stranger = Stranger::start(port);

    let error = bounded!(start_task)
        .expect("the start task did not panic")
        .expect_err("a stranger answering the port is not our readiness");
    let EngineError::TimedOut { op, after_s } = error else {
        panic!("the readiness deadline ends a start that never gets OUR ready, got {error:?}");
    };
    assert_eq!(op, "start");
    assert_eq!(after_s, 2, "the 2 s bound");

    // The child was reported, and the deadline stopped it.
    let spawned = seen.try_recv().expect("the child was reported before the deadline");
    let pid = spawned.pids[0];
    let guard = KillGuard::if_alive(pid);
    assert!(wait_gone(pid).await, "the timed-out start stopped its child");

    // The stranger DID answer: the probe reached it and was refused by the
    // ownership check — not by an empty port. Without an answer this test
    // would pass vacuously and the P4 plant would have nothing to skip.
    assert!(
        stranger.answered() >= 1,
        "the stranger answered the health probe (it answered {} times)",
        stranger.answered()
    );
    drop(guard);
}

/// T5 (registry): the router's `registry::on_spawned` REPLACES a
/// same-generation tree (`flowtilla-router` `registry.rs`:
/// `core.pids.insert(replica, pids)` — "A restart replaces the tree"), so
/// the backend's contract is that the LAST `on_spawn` of a start names the
/// tree the replica owns: the LIVE child. Driving the router's registry from
/// this crate is not possible (it is `flowtilla-router`'s); the
/// backend-level assertion is the one here: after a retried start, the last
/// report's root is the running child, and the dead first tree is gone.
#[tokio::test]
async fn the_last_on_spawn_tree_is_the_live_child() {
    require_socat();
    let fake = start(routes());
    let dir = scratch("last_tree_live");
    let counter = dir.join("launches");
    let ports = dir.join("ports.txt");
    let counter_text = counter.to_string_lossy().into_owned();
    let ports_text = ports.to_string_lossy().into_owned();
    let script = relaunch_script(fake.port);
    let backend = OpenAiChildBackend::new(
        profile("bp2", &["sh", "-c", &script, &counter_text, &ports_text]),
        dir.clone(),
        "replica",
    )
    .with_bounds(bounds(Duration::from_secs(10)));

    let spec = LaunchSpec::new("m", "/m/x.gguf");
    let (report, seen) = spawn_reports();
    bounded!(backend.start(&spec, Generation(1), report.into_report())).expect("the relaunch reaches ready");
    let first = seen.try_recv().expect("the first launch was reported");
    let second = seen.try_recv().expect("the relaunch was reported again");
    assert!(seen.try_recv().is_err(), "two launches, two reports");

    let RunState::Running { pid, generation, .. } = backend.state() else {
        panic!("the backend runs the relaunched child, got {:?}", backend.state());
    };
    assert_eq!(
        pid, second.pids[0],
        "the LAST on_spawn tree is the live child the replica owns"
    );
    assert_eq!(generation, Generation(1), "under the one generation");
    assert!(alive(pid), "the last tree's root is alive");
    let guard = KillGuard::new(pid);
    assert_ne!(pid, first.pids[0], "the dead first tree is not the live child");
    assert!(wait_gone(first.pids[0]).await, "the first tree is gone");

    bounded!(backend.unload()).expect("unload ends the child");
    assert!(wait_gone(pid).await);
    drop(guard);
    let _ = fake;
}

/// M2: the ready deadline belongs to the START, not to each launch. Every
/// launch sleeps ~0.9 s and then dies address-in-use on its picked port (the
/// T2 script pattern with a sleep before the death); with a ~1.5 s ready bound
/// the ONE deadline runs out while the relaunch is still asleep, so the start
/// fails `TimedOut` inside bound + 1 s — not with three fresh deadlines per
/// launch (~2.7 s) ending in the address-in-use `Start`.
#[tokio::test]
async fn the_ready_deadline_belongs_to_the_start_not_to_each_launch() {
    let dir = scratch("one_deadline");
    let counter = dir.join("launches");
    let ports = dir.join("ports.txt");
    let counter_text = counter.to_string_lossy().into_owned();
    let ports_text = ports.to_string_lossy().into_owned();
    let script = "printf '%s\\n' x >> \"$0\"; printf '%s\\n' \"{port}\" >> \"$1\"; \
                  sleep 0.9; echo \"bind: Address already in use\" >&2; exit 1";
    let backend = OpenAiChildBackend::new(
        profile("bp2", &["sh", "-c", script, &counter_text, &ports_text]),
        dir,
        "replica",
    )
    .with_bounds(bounds(Duration::from_millis(1500)));

    let spec = LaunchSpec::new("m", "/m/x.gguf");
    let (report, seen) = spawn_reports();
    let began = tokio::time::Instant::now();
    let error = bounded!(backend.start(&spec, Generation(1), report.into_report()))
        .expect_err("the ONE ready deadline ends a start whose relaunches never get ready");
    let elapsed = began.elapsed();
    let EngineError::TimedOut { op, after_s } = error else {
        panic!(
            "the start's OWN deadline ends the start — the relaunches do not restart the clock — got {error:?} after {elapsed:?}",
        );
    };
    assert_eq!(op, "start");
    assert_eq!(after_s, 2, "the 1.5 s bound rounds up to 2 s");
    assert!(
        elapsed < Duration::from_millis(2500),
        "the start failed at its ONE deadline ({elapsed:?}), inside bound + 1 s — \
         a fresh deadline per launch would have run ~2.7 s"
    );
    // The first launch happened and was reported: the start reached its fork
    // and the deadline — not a refusal — ended it.
    assert!(seen.try_recv().is_ok(), "the first launch was reported");
}

/// BP2 review HIGH: an intermediate address-in-use death is not the public
/// `RunState::Exited` stream. A watcher armed BEFORE the start (as the router
/// arms `exited()` for a Load) must not consume the first failed attempt; it
/// resolves only with the relaunched child's later death, under the same
/// generation.
#[tokio::test]
async fn a_watcher_armed_before_a_retry_reports_only_the_relaunches_death() {
    require_socat();
    let fake = start(routes());
    let dir = scratch("watcher_after_retry");
    let counter = dir.join("launches");
    let ports = dir.join("ports.txt");
    let counter_text = counter.to_string_lossy().into_owned();
    let ports_text = ports.to_string_lossy().into_owned();
    let script = relaunch_script(fake.port);
    let backend = Arc::new(
        OpenAiChildBackend::new(
            profile("bp2", &["sh", "-c", &script, &counter_text, &ports_text]),
            dir.clone(),
            "replica",
        )
        .with_bounds(bounds(Duration::from_secs(10))),
    );

    // The router's shape: the watcher is armed before the start runs. Let it
    // enter `exited()` first so it cannot miss the first attempt's death.
    let death_watcher = {
        let backend = Arc::clone(&backend);
        tokio::spawn(async move { backend.exited().await })
    };
    tokio::time::sleep(Duration::from_millis(20)).await;

    let spec = LaunchSpec::new("m", "/m/x.gguf");
    let (report, seen) = spawn_reports();
    bounded!(backend.start(&spec, Generation(1), report.into_report())).expect("the relaunch reaches ready");
    let first = seen.try_recv().expect("the first launch was reported");
    let second = seen.try_recv().expect("the relaunch was reported again");
    assert!(
        !death_watcher.is_finished(),
        "the intermediate death was not published to exited()"
    );

    let pid = second.pids[0];
    let guard = KillGuard::new(pid);
    assert!(wait_gone(first.pids[0]).await, "the failed first child is gone");
    signal::to_pidfd(&guard.pidfd, Signal::KILL).expect("kill the relaunched child from outside");

    let exit = bounded!(death_watcher).expect("the watcher task did not panic");
    assert_eq!(exit.pid, pid, "the watcher names the live relaunched child");
    assert_eq!(exit.generation, Generation(1), "under the same generation");
    assert!(exit.note.contains("SIGKILL"), "the later death note: {}", exit.note);
    assert!(wait_gone(pid).await, "the relaunched child is reaped");

    bounded!(backend.unload()).expect("unload of an ended engine is Ok");
    drop(guard);
    let _ = fake;
}

/// BP2 review MEDIUM (stop racing the re-claim): with the retry paused
/// deterministically after its re-claim and before its next spawn, an unload
/// in that gap cancels the relaunch — no second child is spawned, no retry
/// line is logged, and the start answers `Start`, never `Ready`.
#[tokio::test]
async fn an_unload_between_reclaim_and_relaunch_cancels_the_retry() {
    let dir = scratch("stop_between_reclaim_and_spawn");
    let counter = dir.join("launches");
    let ports = dir.join("ports.txt");
    let counter_text = counter.to_string_lossy().into_owned();
    let ports_text = ports.to_string_lossy().into_owned();
    let gap = Arc::new(RetryGap::new());
    let backend = Arc::new(
        OpenAiChildBackend::new(
            profile(
                "bp2",
                &["sh", "-c", die_address_in_use_script(), &counter_text, &ports_text],
            ),
            dir.clone(),
            "replica",
        )
        .with_bounds(bounds(Duration::from_secs(10)))
        .with_retry_gap(Arc::clone(&gap)),
    );

    let spec = LaunchSpec::new("m", "/m/x.gguf");
    let (report, seen) = spawn_reports();
    let task_backend = Arc::clone(&backend);
    let start_task = tokio::spawn(async move { task_backend.start(&spec, Generation(1), report.into_report()).await });

    bounded!(gap.reached());
    assert_eq!(
        launch_count(&counter),
        1,
        "the first launch died and the retry is paused in the gap"
    );
    assert_eq!(
        bounded!(backend.unload()),
        Ok(()),
        "an unload in the re-claim gap finds no live child and cancels the start"
    );
    gap.release();

    let error = bounded!(start_task)
        .expect("the start task did not panic")
        .expect_err("a stopped retry never relaunches ready");
    let EngineError::Start(note) = error else {
        panic!("a cancelled relaunch is Start, got {error:?}");
    };
    assert!(note.contains("stopped"), "the error says the start was stopped: {note}");
    assert_eq!(
        launch_count(&counter),
        1,
        "no second child was spawned after the unload"
    );
    let only = seen.try_recv().expect("the first launch was reported");
    assert_eq!(only.generation, Generation(1));
    assert!(
        seen.try_recv().is_err(),
        "the cancelled relaunch spawned no child to report"
    );
    assert!(
        !any_retry_line(&dir),
        "no retry line was written for the cancelled relaunch: {:?}",
        log_lines(&dir)
    );
    assert!(
        matches!(backend.state(), RunState::Exited { .. }),
        "the old attempt's Exited is the final state, got {:?}",
        backend.state()
    );
}

/// BP2 review MEDIUM (owned readiness on a fixed port): a fixed `spec.port`
/// held by a stranger (the test's own 200-answering listener, outside the
/// child's tree) never gives `Ready`; the start ends `TimedOut` and stops its
/// child.
#[tokio::test]
async fn a_stranger_on_a_fixed_port_is_not_our_readiness() {
    let port = flowtilla_engine::process::port::pick_port().expect("a free port to fix");
    assert!(!RESERVED_PORTS.contains(&port), "the fixed port is not reserved");
    let dir = scratch("stranger_fixed_port");
    let counter = dir.join("launches");
    let ports = dir.join("port.txt");
    let counter_text = counter.to_string_lossy().into_owned();
    let ports_text = ports.to_string_lossy().into_owned();
    let backend = Arc::new(
        OpenAiChildBackend::new(
            profile("bp2", &["sh", "-c", never_binds_script(), &counter_text, &ports_text]),
            dir.clone(),
            "replica",
        )
        .with_bounds(bounds(Duration::from_secs(2))),
    );

    let spec = LaunchSpec::new("m", "/m/x.gguf").with_port(Some(port));
    let (report, seen) = spawn_reports();
    let task_backend = Arc::clone(&backend);
    let start_task = tokio::spawn(async move { task_backend.start(&spec, Generation(1), report.into_report()).await });

    let recorded: u16 = wait_written(&ports)
        .await
        .trim()
        .parse()
        .expect("the child recorded its port");
    assert_eq!(recorded, port, "the fixed port is the rendered port");
    let stranger = Stranger::start(port);

    let error = bounded!(start_task)
        .expect("the start task did not panic")
        .expect_err("a stranger on the fixed port is not our readiness");
    let EngineError::TimedOut { op, after_s } = error else {
        panic!("the fixed-port stranger ends the start at the deadline, got {error:?}");
    };
    assert_eq!(op, "start");
    assert_eq!(after_s, 2, "the 2 s bound");
    assert!(
        stranger.answered() >= 1,
        "the stranger answered the probe (it answered {} times)",
        stranger.answered()
    );
    let spawned = seen.try_recv().expect("the child was reported before the deadline");
    let guard = KillGuard::if_alive(spawned.pids[0]);
    assert!(
        wait_gone(spawned.pids[0]).await,
        "the timed-out start stopped its child"
    );
    drop(guard);
}
