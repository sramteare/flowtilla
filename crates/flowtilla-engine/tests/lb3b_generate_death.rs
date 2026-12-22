//! `LB3b` (`DeepSeek` ds-lb3b E1): a generate whose child DIES mid-request is a
//! death, not a transport error.
//!
//! Since `LB3b` a `Failed` with no status answers 500, so a child that dies
//! while a generate is in flight must not come out of the stream client as
//! `EngineError::Failed` with `kind: "stream"` / `"transport"`: Python answers
//! a death with `EngineDied` — 503 plus the restart hint (basalt @ 0db0a4faa
//! serve/handler.py 876-877). The sleep/wake paths already map the probe's
//! error through the supervisor's exit; the generate path must do the same
//! (`openai_child::stream::forward_with_death` + `error_or_death`).
//!
//! The live child's early stream end stays exactly as the stream client
//! reports it — a `Failed` with no status — because the process lives and
//! answers the next request; that is the 500 path of the `LB3b` ruling.
//!
//! Same harness as `tests/openai_child_lb4_data.rs` (whose
//! `a_wake_whose_child_dies_mid_the_call_is_died` this mirrors for generate):
//! a real shell child for the process side, the scripted fake
//! (`tests/fake_openai/fake.rs`) answering on the launch's port, deadlines
//! through [`OpenAiChildBackend::with_bounds`], every await under [`bounded`]
//! and every started child under a `KillGuard`.

// (the helpers below carry no unwrap or expect: the file needs no allow)

#[path = "fake_openai/fake.rs"]
mod fake;

use std::io;
use std::os::fd::OwnedFd;
use std::path::PathBuf;
use std::time::Duration;

use fake::{fixture, load, sse_steps, start, Route, Step};
use flowtilla_config::profile::{parse_profiles, EngineProfile};
use flowtilla_engine::backend::{Backend, Generation, LaunchSpec};
use flowtilla_engine::generate::{ChatMessage, ContentPart, GenEvent, GenRequest, Lease, Prompt, Role};
use flowtilla_engine::openai_child::backend::{LifeBounds, OpenAiChildBackend};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::process::signal;
use flowtilla_engine::process::stop::StopBounds;
use flowtilla_engine::process::tree;
use rustix::process::Signal;
use serde_json::{json, Value};

/// The bound of every await in this file.
const WAIT: Duration = Duration::from_secs(25);

/// One await under [`WAIT`]: a test that outlives it fails instead of hanging.
macro_rules! bounded {
    ($wait:expr) => {
        match tokio::time::timeout(WAIT, $wait).await {
            Ok(v) => v,
            Err(_) => panic!("the test stayed inside its bound"),
        }
    };
}

/// A scratch dir of one test under `logs/tmp/` (the task rule: no `/tmp`, no
/// `/dev/null`; `logs/` is git-ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/lb3b_generate_death")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    if let Err(e) = std::fs::create_dir_all(&dir) {
        panic!("the scratch dir creates under logs/tmp: {e}");
    }
    dir
}

/// A test profile: `argv` verbatim, the llama.cpp health pair on `/health`.
/// Wrap a shell child that stays alive (`sleep` in its script) so it owns the
/// picked pool port with a `socat` proxy to the fake at `{free_vram_mib}`:
/// owned readiness needs the port's listener inside the child tree. Scripts
/// that die before ready (no `sleep`) stay verbatim.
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

fn profile(name: &str, argv: &[&str], extra: &Value) -> EngineProfile {
    let argv = proxied_argv(argv);
    let mut body = json!({
        "name": name,
        "argv": argv,
        "env": [["LB3BD_MARK", "kept"]],
        "health": {"path": "/health", "loading_status": [503], "ready_status": 200},
        "stop": "signals",
        "caps": {"tools": true, "grammar": false, "logprobs": true, "vision": false,
                 "prompt_cache": false, "multi_card": "one"},
    });
    if let Some(map) = extra.as_object() {
        for (key, value) in map {
            body[key] = value.clone();
        }
    }
    let mut map = match parse_profiles("profiles", &json!([body])) {
        Ok(m) => m,
        Err(e) => panic!("the test profile parses: {e}"),
    };
    match map.remove(name) {
        Some(p) => p,
        None => panic!("the test profile carries {name}"),
    }
}

/// A launch whose child owns a picked port proxying to a fake at `port`:
/// `free_vram_mib` carries the fake's port into the proxy script, and the
/// backend picks the child's own port (`{port}`).
fn spec(port: u16) -> LaunchSpec {
    LaunchSpec::new("m", "/m/x.gguf").with_free_vram_mib(vec![u64::from(port)])
}

/// Short deadlines; `stall` is the stream bound, `first_token` the head bound.
fn bounds(stall: Duration, first_token: Duration) -> LifeBounds {
    LifeBounds {
        ready: Duration::from_secs(5),
        poll: Duration::from_millis(20),
        probe: Duration::from_millis(500),
        loading_after_ready: Duration::from_secs(60),
        stall,
        first_token,
        stop: StopBounds {
            quit: None,
            term: Duration::from_millis(500),
            kill: Duration::from_secs(2),
        },
    }
}

/// The spawn report: the `Spawned` it was handed, as a channel the test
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

/// The drop guard every started child gets: a failing assertion below still
/// ends the child on unwind. The kill goes through the pidfd opened at `new`,
/// so a pid the kernel recycled is never reached.
struct KillGuard {
    pid: u32,
    pidfd: OwnedFd,
}

impl KillGuard {
    fn new(pid: u32) -> Self {
        Self::new_with(pid, stat_of, signal::open)
    }

    /// `new` with the `/proc/<pid>/stat` reader and the pidfd opener as
    /// parameters, as in `tests/openai_child_lb4_data.rs`.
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
}

impl Drop for KillGuard {
    fn drop(&mut self) {
        let _ = signal::to_pidfd(&self.pidfd, Signal::KILL);
    }
}

impl KillGuard {
    /// The guarded pid: the number the verified pidfd names.
    fn pid(&self) -> u32 {
        self.pid
    }
}

/// The raw `/proc/<pid>/stat` line: `Err(NotFound)` only when the process is
/// gone for good.
fn stat_of(pid: u32) -> io::Result<String> {
    std::fs::read_to_string(format!("/proc/{pid}/stat"))
}

/// `signal::open` with the EINTR retry a raw syscall needs: at most 5 attempts.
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

/// The start-time identity of a guard read, parsed by the engine's own parser.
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

/// The fake's log as one line per request.
fn seen_list(rs: &[fake::Seen]) -> String {
    rs.iter()
        .map(|r| format!("{} {}?{}", r.method, r.path, r.query))
        .collect::<Vec<_>>()
        .join(", ")
}

/// The health route that is ready at once and stays ready.
fn ready() -> Vec<Route> {
    vec![Route::get(
        "/health",
        vec![vec![Step::Send(fixture("llama_server/health_ok.resp"))]],
    )]
}

/// A lease for the generation `start` was given.
fn lease(generation: u64) -> Lease {
    Lease { replica: 0, generation }
}

/// The chat request of a generate.
fn chat_req() -> GenRequest {
    GenRequest::new(
        Prompt::Messages(vec![ChatMessage::new(
            Role::User,
            vec![ContentPart::Text("hi".to_string())],
        )]),
        16,
    )
}

/// Reads the stream to its terminal event.
async fn collect_until_terminal(stream: &mut flowtilla_engine::generate::GenStream) -> Vec<GenEvent> {
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        let terminal = matches!(event, GenEvent::Done { .. } | GenEvent::Error(_));
        events.push(event);
        if terminal {
            break;
        }
    }
    events
}

/// The stream's error, if it ended with one.
fn terminal_error(events: &[GenEvent]) -> Option<EngineError> {
    events.iter().find_map(|e| match e {
        GenEvent::Error(err) => Some(err.clone()),
        GenEvent::Delta(_) | GenEvent::Counted { .. } | GenEvent::Done { .. } => None,
    })
}

/// Starts a backend (generation 1) on `routes`' fake port and waits for
/// ready; returns the fake, the backend and the child's pid.
async fn started(
    name: &str,
    argv: &[&str],
    extra: &Value,
    routes: Vec<Route>,
    bounds: LifeBounds,
    test: &str,
) -> (fake::Fake, OpenAiChildBackend, u32) {
    let fake = start(routes);
    let dir = scratch(test);
    let backend = OpenAiChildBackend::new(profile(name, argv, extra), dir, "replica").with_bounds(bounds);
    let (report, seen) = spawn_report();
    let launch = spec(fake.port);
    if let Err(e) = bounded!(backend.start(&launch, Generation(1), report.into_report())) {
        panic!("the child reaches ready: {e}");
    }
    let spawned = match seen.try_recv() {
        Ok(s) => s,
        Err(e) => panic!("the spawn was reported: {e:?}"),
    };
    (fake, backend, spawned.pids[0])
}

/// A generate whose child dies DURING the request is `Died` with the death
/// note, not the `Failed` the dying leaves behind: the fake closes the
/// connection the chat POST arrived on and the child is killed the moment the
/// fake sees the request — before the owner thread's reap tick could have
/// noticed. The stream client waits the reap window for the death and ends
/// the stream with it (basalt @ 0db0a4faa serve/handler.py 876-877: a death
/// answers 503 with the restart hint, and since `LB3b` a status-less `Failed`
/// would answer 500).
#[tokio::test]
async fn a_generate_whose_child_dies_mid_the_call_is_died() {
    let run = async {
        let mut routes = ready();
        // The stall first: the request stays in flight while the test notices
        // the POST and kills the child; then the fake closes the connection.
        routes.push(Route::post(
            "/v1/chat/completions",
            vec![vec![Step::Stall(Duration::from_millis(200)), Step::Close]],
        ));
        let (fake, backend, pid) = started(
            "lb3bd",
            &["sh", "-c", "sleep 600"],
            &Value::Null,
            routes,
            bounds(Duration::from_secs(10), Duration::from_secs(10)),
            "generate_dies_mid_call",
        )
        .await;
        let guard = KillGuard::new(pid);
        let mut stream = match bounded!(backend.generate(lease(1), chat_req())) {
            Ok(s) => s,
            Err(e) => panic!("a running engine takes the request: {e}"),
        };
        // Polled, not awaited: the kill has to land while the POST is in
        // flight, so the stream and the fake's log are driven together.
        let mut events = Vec::new();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        loop {
            if fake
                .requests()
                .iter()
                .any(|r| r.method == "POST" && r.path == "/v1/chat/completions")
            {
                break;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "the fake never saw the chat POST: {}",
                seen_list(&fake.requests())
            );
            tokio::select! {
                _got = stream.next() => panic!("the stream ended before its child could be killed"),
                () = tokio::time::sleep(Duration::from_millis(5)) => {}
            }
        }
        // KILL through the guard's verified pidfd, never the bare number.
        if let Err(e) = signal::to_pidfd(&guard.pidfd, Signal::KILL) {
            panic!("kill the child while its generate is in flight: {e:?}");
        }
        let seen = fake.requests();
        let Some(post) = seen
            .iter()
            .find(|r| r.method == "POST" && r.path == "/v1/chat/completions")
        else {
            panic!("the fake never logged the chat POST: {}", seen_list(&seen));
        };
        assert!(!post.body.is_empty(), "the chat POST carries its JSON body");
        assert!(
            post.headers
                .contains(&("content-type".to_string(), "application/json".to_string())),
            "the chat POST carries its JSON type: {}",
            seen_list(std::slice::from_ref(post))
        );
        events.extend(bounded!(collect_until_terminal(&mut stream)));
        match terminal_error(&events) {
            Some(EngineError::Died { note }) => assert!(
                note.contains(&guard.pid().to_string())
                    || note.contains("SIGKILL")
                    || note.contains("signal")
                    || note.contains("exit"),
                "a death during the generate outranks the transport error: {note}"
            ),
            Some(other) => panic!("the death must not answer as a {other}"),
            None => panic!("the stream ended without an error"),
        }
        assert!(wait_gone(pid).await, "the child is gone");
        assert!(
            bounded!(stream.wait_ended(Duration::from_secs(5))),
            "the engine released the request"
        );
        let _ = fake;
    };
    bounded!(run);
}

/// A LIVE child that ends its 200 stream before `data: [DONE]` with no
/// `finish_reason` keeps the stream client's own answer: a `Failed` with no
/// status ("the stream ended before it finished") — the 500 path of the
/// `LB3b` ruling. The process stays up, so the death window runs out and
/// nothing is claimed about it.
#[tokio::test]
async fn a_generate_whose_live_child_ends_the_stream_early_stays_failed() {
    let run = async {
        let mut routes = ready();
        // The recorded run-(b) stream cut short after its first chunk: no
        // `finish_reason` and no `data: [DONE]` — the fake terminates the
        // chunked body after the steps, so the client reads a clean early EOF.
        let mut steps = sse_steps(&load(
            &PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/data/openai_child_lb4/llama_server/chat_stream_ok.sse"),
        ));
        steps.truncate(2);
        routes.push(Route::post("/v1/chat/completions", vec![steps]));
        let (_fake, backend, pid) = started(
            "lb3bd",
            &["sh", "-c", "sleep 600"],
            &Value::Null,
            routes,
            bounds(Duration::from_secs(10), Duration::from_secs(10)),
            "generate_live_early_end",
        )
        .await;
        let _guard = KillGuard::new(pid);
        let mut stream = match bounded!(backend.generate(lease(1), chat_req())) {
            Ok(s) => s,
            Err(e) => panic!("a running engine takes the request: {e}"),
        };
        let events = bounded!(collect_until_terminal(&mut stream));
        match terminal_error(&events) {
            Some(EngineError::Failed { status, kind, message }) => {
                assert_eq!(status, None, "an early end of a live child has no HTTP status");
                assert_eq!(kind, "stream", "the stream client's own kind: {message}");
                assert!(
                    message.contains("the stream ended before it finished"),
                    "the stream client's own words: {message}"
                );
            }
            Some(other) => panic!("a live child's early stream end is a death's shape: {other}"),
            None => panic!("the stream ended without an error"),
        }
        if let Err(e) = bounded!(backend.unload()) {
            panic!("unload ends the child: {e}");
        }
        assert!(wait_gone(pid).await, "the child is gone");
    };
    bounded!(run);
}
