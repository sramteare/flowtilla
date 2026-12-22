//! PR p2/pr2-port: the port BEFORE the render. `plan_launch` used to render
//! the argv/env while `spec.port` was still `None`, so a launch that carries
//! `{port}` and no explicit port — which is every launch through the router's
//! actor, the actor never sets `LaunchSpec::port` — refused with
//! "{port}: the launch has no port yet; the router assigns it before
//! launching" (`profile.rs`). The fix settles the port FIRST (the given one
//! with the reserved-port refusal, else a picked one) and renders argv/env
//! from a copy of the spec carrying it, so the child and the readiness poll
//! name the SAME port — while the launch FINGERPRINT renders the spec's own
//! port (`0` for a portless spec), so the same profile and spec keep one
//! fingerprint across starts (`fingerprint_of`, `Backend::launch_fingerprint`
//! — the resident-reuse identity).
//!
//! Harness: the one of `tests/openai_child_lb4_life.rs` (LB4 run (a)) — the
//! scripted fake (`tests/fake_openai/fake.rs`) for the HTTP side, a real
//! child process for the process side, test profiles from the one parser,
//! deadlines from [`OpenAiChildBackend::with_bounds`], every await under
//! [`bounded`] and every started child under a [`KillGuard`]. The readiness
//! half needs the child to answer on the port the BACKEND picked, so that
//! child is `socat` forwarding the picked port to the fake; a missing socat
//! is a panic with the install hint, never a skip. No test touches a reserved
//! port as a child port (the refusal test only names it to a start that must
//! not spawn), and nothing binds 8000 or 8013.

#![allow(clippy::unwrap_used, clippy::expect_used)]

// The shared fake also serves LB2/LB3/LB4; like them this binary uses every
// part of it — the recorded health reply drives readiness, and the data-plane
// route proves what this run does NOT call — so nothing of it reads as dead
// code here.
#[path = "fake_openai/fake.rs"]
mod fake;

use std::io;
use std::os::fd::OwnedFd;
use std::path::{Path, PathBuf};
use std::time::Duration;

use fake::{fixture, sse_steps, start, Route, Seen, Step};
use flowtilla_config::profile::{parse_profiles, EngineProfile};
use flowtilla_engine::backend::{Backend, Generation, Health, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::openai_child::backend::{LifeBounds, OpenAiChildBackend};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::process::port::RESERVED_PORTS;
use flowtilla_engine::process::signal;
use flowtilla_engine::process::stop::StopBounds;
use flowtilla_engine::process::tree;
use rustix::process::Signal;
use serde_json::json;

/// The bound of every await in this file: the longest thing a test waits for
/// is a readiness of at most 10 s or a stop ladder of at most 2.5 s.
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
        .join("../../logs/tmp/openai_child_pr2_port")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// A test profile: `argv` verbatim, `env` as the given pairs, the health
/// probe on `/health` with the llama.cpp status pair, `signals` as the stop
/// method.
fn profile(name: &str, argv: &[&str], env: &[(&str, &str)]) -> EngineProfile {
    let pairs: Vec<[&str; 2]> = env.iter().map(|(k, v)| [*k, *v]).collect();
    let body = json!({
        "name": name,
        "argv": argv,
        "env": pairs,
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

/// The env every `{port}` profile carries: the mark proving the rendered env
/// reaches the launch, and a value that only renders when the port is settled
/// before the render.
fn port_env() -> Vec<(&'static str, &'static str)> {
    vec![("PR2_MARK", "kept"), ("PR2_PORT", "{port}")]
}

/// Short deadlines: readiness, the readiness poll, one probe, the
/// loading-after-ready deadline and the stop ladder.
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

/// The drop guard every started child gets (the one of
/// `tests/openai_child_lb4_life.rs`): an assertion failing below still ends
/// the child on unwind, and the kill goes through the pidfd opened at `new`,
/// so a pid the kernel recycled is never reached — the descriptor names the
/// process it was opened for, not the number. `new` panics when the pid is
/// not a process or the identity moved during the open: a guard is never a
/// silent no-op.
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
/// first read.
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

/// Waits (bounded) until `/proc/<pid>/cmdline` holds `needle`: the `sh -c`
/// child execs into its final program, so the argv the test is after can
/// appear a moment after the spawn report.
async fn wait_cmdline(pid: u32, needle: &str) -> String {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let raw = std::fs::read(format!("/proc/{pid}/cmdline")).unwrap_or_default();
        let text = String::from_utf8_lossy(&raw).replace('\0', " ");
        if text.contains(needle) {
            return text;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "the cmdline of {pid} never held {needle:?}: {text:?}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// The port out of the rendered listen spec `TCP-LISTEN:<port>,...`.
fn listen_port(listen: &str) -> u16 {
    let rest = listen
        .strip_prefix("TCP-LISTEN:")
        .unwrap_or_else(|| panic!("the child recorded no listen spec: {listen:?}"));
    let digits = rest.split(',').next().unwrap_or_default();
    digits
        .parse()
        .unwrap_or_else(|e| panic!("the listen spec holds no numeric port {digits:?}: {e}"))
}

/// Whether `n` occurs in `text` as a whole number: bounded on both sides by
/// a non-digit (or the string start/end). A bare `contains` is a substring
/// test and matches the digits inside a longer number (`3712` in `37120`,
/// or in `13712`), so it cannot prove a port never entered a text that also
/// holds other numbers.
fn contains_number(text: &str, n: u16) -> bool {
    let needle = n.to_string();
    let bytes = text.as_bytes();
    text.match_indices(needle.as_str()).any(|(start, _)| {
        let before = start == 0 || !bytes[start - 1].is_ascii_digit();
        let after = start + needle.len() == bytes.len() || !bytes[start + needle.len()].is_ascii_digit();
        before && after
    })
}

#[test]
fn contains_number_only_matches_whole_numbers() {
    assert!(contains_number("x:3712,", 3712));
    assert!(!contains_number("x:37120,", 3712));
    assert!(!contains_number("13712", 3712));
    assert!(contains_number("3712", 3712));
    assert!(contains_number(" 3712 ", 3712));
}

/// Single-shot health check: `start` has already proved readiness, so a
/// non-`Ready` answer here is a real failure (e.g. a stale owner clearing
/// the new owner's `ctl` and stopping its child), not a transient to poll
/// through.
async fn assert_ready(backend: &OpenAiChildBackend, what: &str) {
    assert_eq!(
        bounded!(backend.health()).expect(what),
        Health::Ready,
        "{what} did not read Ready on a single-shot check"
    );
}

/// The fake's routes: the health probe that is ready at once and stays
/// ready, plus the engine's own data-plane route a launch's readiness must
/// never touch — it answers with the recorded llama.cpp stream (after a
/// stall, and with a hang-up after the last chunk), so a stray generation
/// call would be recorded instead of passing unnoticed.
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

/// Every call the fake recorded must be a readiness probe of the launch on
/// `port`: the child answers on its picked port and forwards to the fake, so
/// the probes recorded ARE the poll's, and the `host` header of each one (the
/// backend sets it to the address it probes) names that very port — and a
/// readiness run touches no other route.
fn assert_health_probes_to(calls: &[Seen], port: u16) {
    assert!(
        !calls.is_empty(),
        "the readiness probes went through the child to the fake, the fake saw none"
    );
    assert!(
        calls.iter().all(|seen| seen.method == "GET" && seen.path == "/health"),
        "a readiness run touches nothing but its health probe: {:?}",
        calls.iter().map(seen_line).collect::<Vec<_>>()
    );
    for seen in calls {
        assert!(
            seen.query.is_empty() && seen.body.is_empty(),
            "a health probe carries no query and no body: {}",
            seen_line(seen)
        );
        let host = seen
            .headers
            .iter()
            .find(|(name, _)| name == "host")
            .map(|(_, value)| value.as_str());
        assert_eq!(
            host,
            Some(format!("127.0.0.1:{port}").as_str()),
            "the probe went to the port the child was rendered with"
        );
    }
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

#[tokio::test]
async fn two_portless_launches_render_their_picked_ports_and_share_one_fingerprint() {
    require_socat();
    let fake = start(routes());
    let dir = scratch("picked_port_ready");
    let port_file = dir.join("listen.txt");
    // $0 is the file, $1 the RENDERED listen spec: the child records the
    // argv it was actually given, then execs socat to serve that very port
    // towards the fake.
    let body = format!(
        "printf %s \"$1\" > \"$0\"; exec socat \"$1\" \"TCP:127.0.0.1:{}\"",
        fake.port
    );
    let listen = "TCP-LISTEN:{port},bind=127.0.0.1,reuseaddr,fork";
    let port_file_text = port_file.display().to_string();
    let backend = OpenAiChildBackend::new(
        profile("pr2", &["sh", "-c", &body, &port_file_text, listen], &port_env()),
        dir.clone(),
        "replica",
    )
    .with_bounds(bounds(Duration::from_secs(10)));

    // The actor's shape: a spec with NO port. Before the first fix this
    // start refused with "{port}: the launch has no port yet".
    let spec = LaunchSpec::new("m", "/m/x.gguf");

    // ---- The first portless start: readiness on the port it picked.
    let (report, seen) = spawn_report();
    let started = bounded!(backend.start(&spec, Generation(1), report.into_report()))
        .expect("a portless launch gets past planning and reaches ready");
    assert_eq!(started.slots, 1);
    let spawned = seen.try_recv().expect("the spawn was reported");
    let root = spawned.pids.first().copied().expect("a reported tree has a root");
    let _guard = KillGuard::new(root);

    // The rendered argv holds a numeric port, and it is not a reserved one.
    let port1 = listen_port(&wait_written(&port_file).await);
    assert!(
        !RESERVED_PORTS.contains(&port1),
        "the picked port is never one a child may take: {port1}"
    );
    // The readiness poll reached the fake THROUGH the child on that port.
    assert_health_probes_to(&fake.requests(), port1);
    // The child's own argv is the rendered one.
    let cmdline = wait_cmdline(root, &format!("TCP-LISTEN:{port1},")).await;
    assert!(
        cmdline.contains(&format!("TCP:127.0.0.1:{}", fake.port)),
        "the child forwards the picked port to the fake: {cmdline:?}"
    );
    assert_ready(&backend, "health of a live child").await;
    let fingerprint = backend.launch_fingerprint();

    bounded!(backend.unload()).expect("unload ends the child");
    assert!(wait_gone(root).await, "the child is gone after unload");

    // ---- The second portless start of the SAME profile and spec,
    // begun immediately after unload (no grace sleep: the stale-owner
    // `ctl` race this guards against is exactly what a sleep hides).
    std::fs::remove_file(&port_file).expect("the recorded listen resets for start two");
    let (report, seen) = spawn_report();
    bounded!(backend.start(&spec, Generation(2), report.into_report()))
        .expect("the second portless launch reaches ready too");
    let spawned = seen.try_recv().expect("the second spawn was reported");
    let root2 = spawned.pids.first().copied().expect("a reported tree has a root");
    let _guard2 = KillGuard::new(root2);
    let port2 = listen_port(&wait_written(&port_file).await);
    assert!(
        !RESERVED_PORTS.contains(&port2),
        "the second picked port is never a reserved one: {port2}"
    );
    assert_ne!(
        port1, port2,
        "the two starts must run on fresh picked ports for the shared fingerprint to prove anything"
    );

    // The fingerprint is the identity of the LAUNCH, not of one start: the
    // same profile and spec keep the SAME fingerprint across starts even
    // though the picked ports differ (`fingerprint_of`: "the same profile
    // and spec always render the same text"; `Backend::launch_fingerprint`:
    // a resident is reused only for a request whose launch matches).
    assert_eq!(
        backend.launch_fingerprint(),
        fingerprint,
        "one profile and spec, one fingerprint - across the picked ports {port1} and {port2}"
    );
    // `{port}` of the portless spec renders 0 into the fingerprint: "the
    // router named no port" - a number never bound, it only reaches the
    // fingerprint text. No picked port enters it.
    assert!(
        fingerprint.contains("TCP-LISTEN:0,") && fingerprint.contains("PR2_PORT=0"),
        "the fingerprint renders the spec's own port, and a portless spec says 0: {fingerprint}"
    );
    assert!(
        fingerprint.contains("PR2_MARK=kept"),
        "the rendered env is in the fingerprint: {fingerprint}"
    );
    assert!(
        !contains_number(&fingerprint, port1) && !contains_number(&fingerprint, port2),
        "no picked port enters the resident identity: {fingerprint}"
    );

    assert_ready(&backend, "health of the second child").await;
    bounded!(backend.unload()).expect("unload ends the second child");
    assert!(wait_gone(root2).await, "the second child is gone after unload");
}

#[tokio::test]
async fn a_launch_that_names_its_port_still_renders_that_very_port() {
    require_socat();
    let fake = start(routes());
    let dir = scratch("given_port");
    let port_file = dir.join("given.txt");
    let fixed = flowtilla_engine::process::port::pick_port().expect("a free fixed port");
    // $0 is the RENDERED fixed port, $1 the file it is recorded into; the
    // child's socat owns the fixed port and forwards it to the fake.
    let body = format!(
        "printf %s \"$0\" > \"$1\"; setpriv --pdeathsig KILL socat TCP-LISTEN:$0,bind=127.0.0.1,reuseaddr,fork TCP:127.0.0.1:{} & setpriv --pdeathsig KILL sleep 600",
        fake.port
    );
    let port_file_text = port_file.display().to_string();
    let backend = OpenAiChildBackend::new(
        profile("pr2", &["sh", "-c", &body, "{port}", &port_file_text], &port_env()),
        dir.clone(),
        "replica",
    )
    .with_bounds(bounds(Duration::from_secs(5)));
    let (report, seen) = spawn_report();

    let spec = LaunchSpec::new("m", "/m/x.gguf").with_port(Some(fixed));
    bounded!(backend.start(&spec, Generation(1), report.into_report()))
        .expect("a launch that names its port keeps working");
    let spawned = seen.try_recv().expect("the spawn was reported");
    let root = spawned.pids[0];
    let _guard = KillGuard::new(root);

    let given = wait_written(&port_file).await;
    assert_eq!(
        given.parse::<u16>().expect("the child recorded a numeric port"),
        fixed,
        "the given port is the rendered port"
    );
    let fingerprint = backend.launch_fingerprint();
    assert!(
        fingerprint.contains(&format!("PR2_PORT={fixed}")),
        "the fingerprint keeps the given port too: {fingerprint}"
    );
    let cmdline = wait_cmdline(root, &fixed.to_string()).await;
    assert!(cmdline.contains("sleep"), "the child is the spawned one: {cmdline:?}");

    bounded!(backend.unload()).expect("unload ends the child");
    assert!(wait_gone(root).await, "the child is gone after unload");
}

#[tokio::test]
async fn a_reserved_port_is_still_refused_before_anything_is_spawned() {
    for reserved in RESERVED_PORTS {
        let dir = scratch(&format!("reserved_{reserved}"));
        let backend = OpenAiChildBackend::new(
            profile(
                "pr2",
                &["sh", "-c", "setpriv --pdeathsig KILL sleep 600"],
                &[("PR2_MARK", "kept")],
            ),
            dir,
            "replica",
        )
        .with_bounds(bounds(Duration::from_secs(5)));
        let (report, seen) = spawn_report();

        let spec = LaunchSpec::new("m", "/m/x.gguf").with_port(Some(reserved));
        let error = bounded!(backend.start(&spec, Generation(1), report.into_report()))
            .expect_err("a child never takes a reserved port");
        let EngineError::Start(note) = error else {
            panic!("a reserved port is refused as Start, got {error:?}");
        };
        assert!(note.contains("reserved"), "{note}");
        assert!(seen.try_recv().is_err(), "the refused start spawned nothing");
    }
}

#[tokio::test]
async fn unload_then_immediate_restart_keeps_the_new_child_alive() {
    // Regression guard for the stale-owner `ctl` race: the first owner's
    // `clear_ctl` after unload must not wipe the new owner's registration.
    // Unload, then start again IMMEDIATELY (no sleep), five times in a row:
    // the new child must still be Ready and alive 300 ms after readiness.
    // This only narrows the race window and catches the old ordering
    // probabilistically: it has no hook to force the window between the
    // old owner's clear and the new owner's registration, so a green run
    // here does not prove the window is closed.
    require_socat();
    let fake = start(routes());
    let dir = scratch("immediate_restart");
    let port_file = dir.join("listen.txt");
    let body = format!(
        "printf %s \"$1\" > \"$0\"; exec socat \"$1\" \"TCP:127.0.0.1:{}\"",
        fake.port
    );
    let listen = "TCP-LISTEN:{port},bind=127.0.0.1,reuseaddr,fork";
    let port_file_text = port_file.display().to_string();
    let backend = OpenAiChildBackend::new(
        profile("pr2", &["sh", "-c", &body, &port_file_text, listen], &port_env()),
        dir.clone(),
        "replica",
    )
    .with_bounds(bounds(Duration::from_secs(10)));
    let spec = LaunchSpec::new("m", "/m/x.gguf");

    let (report, seen) = spawn_report();
    bounded!(backend.start(&spec, Generation(1), report.into_report())).expect("the first launch reaches ready");
    let spawned = seen.try_recv().expect("the spawn was reported");
    let mut root = spawned.pids.first().copied().expect("a reported tree has a root");
    let mut guard = KillGuard::new(root);
    assert_ready(&backend, "health of the first child").await;

    for round in 2..=6u32 {
        bounded!(backend.unload()).expect("unload ends the child");
        assert!(wait_gone(root).await, "the child is gone after unload");
        drop(guard);
        // Start again IMMEDIATELY: no sleep between unload and start.
        if port_file.exists() {
            std::fs::remove_file(&port_file).expect("the recorded listen resets");
        }
        let (report, seen) = spawn_report();
        bounded!(backend.start(&spec, Generation(u64::from(round)), report.into_report()))
            .expect("the immediate restart reaches ready");
        let spawned = seen.try_recv().expect("the restart spawn was reported");
        root = spawned.pids.first().copied().expect("a reported tree has a root");
        guard = KillGuard::new(root);
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert!(
            Path::new(&format!("/proc/{root}")).exists(),
            "the restarted child {root} is still alive 300 ms after readiness (round {round})"
        );
        assert_ready(&backend, "health of the restarted child").await;
    }

    bounded!(backend.unload()).expect("the final unload ends the child");
    assert!(wait_gone(root).await, "the last child is gone after unload");
}
