//! LB4 run (b): the data plane of the generic OpenAI-HTTP child backend
//! (`openai_child::backend`) — `generate` with its lease rules, the
//! checkpoint sleep/wake, the `/slots` + `/metrics` reads, the slot facts
//! `Ready` carries, and the launch's working directory. The run (b) review's
//! rules are covered here too: a process that dies DURING a wake is that death
//! (not the transport error it left), a timed-out sleep wakes the engine back
//! up, a start dropped during the readiness slot read stops its child, and
//! `Ready.slots` is never 0.
//!
//! Same harness as `tests/openai_child_lb4_life.rs` (run (a), not edited
//! here): a real shell child for the process side, the scripted fake
//! (`tests/fake_openai/fake.rs`) answering on the launch's port for the HTTP
//! side. Test profiles are parsed by the one parser, deadlines come from
//! [`OpenAiChildBackend::with_bounds`], every await sits under [`bounded`]
//! and every started child carries a [`KillGuard`]. The fixtures live under
//! `tests/data/openai_child_lb4/` (run (b)'s own copies; the header rules of
//! `tests/data/openai_child/README.md` hold there too).

#![allow(clippy::unwrap_used, clippy::expect_used)]

// The shared fake also serves LB2/LB3/LB4a; like them this binary uses every
// part of it, so nothing of it reads as dead code here.
#[path = "fake_openai/fake.rs"]
mod fake;

use std::io;
use std::os::fd::OwnedFd;
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use fake::{fixture, load, sse_steps, start, Resp, Route, Seen, Step};
use flowtilla_config::profile::{parse_profiles, EngineProfile};
use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, Parked, SlotRow};
use flowtilla_engine::generate::{
    ChatMessage, ContentPart, FinishReason, GenEvent, GenRequest, Lease, Prompt, Role, Usage,
};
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
        tokio::time::timeout(WAIT, $wait)
            .await
            .expect("the test stayed inside its bound")
    };
}

/// A scratch dir of one test under `logs/tmp/` (the task rule: no `/tmp`, no
/// `/dev/null`; `logs/` is git-ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/openai_child_lb4_data")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// A test profile: `argv` verbatim, the llama.cpp health pair on `/health`,
/// and whatever `extra` adds (`sleep`, `slots`, `metrics`, `cwd`).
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
        "env": [["LB4D_MARK", "kept"]],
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
    parse_profiles("profiles", &json!([body]))
        .unwrap()
        .remove(name)
        .unwrap()
}

/// A vLLM-shaped checkpoint sleep: the sleep call carries its level and its
/// wait mode in the query (vLLM @ 2ee805b1f, `sleep` takes `level` and
/// `mode=wait`), the wake call is `/wake_up`.
fn sleep_calls() -> Value {
    json!({"sleep_path": "/sleep?level=1&mode=wait", "wake_path": "/wake_up"})
}

/// The llama.cpp payload endpoints.
fn endpoints() -> Value {
    json!({
        "slots": {"path": "/slots", "format": "llama_server_json"},
        "metrics": {"path": "/metrics", "format": "prometheus_text"},
    })
}

/// A launch whose child owns a picked port proxying to a fake at `port`:
/// `free_vram_mib` carries the fake's port into the proxy script, and the
/// backend picks the child's own port (`{port}`).
fn spec(port: u16) -> LaunchSpec {
    LaunchSpec::new("m", "/m/x.gguf").with_free_vram_mib(vec![u64::from(port)])
}

/// Short deadlines; `stall` is the stream/sleep bound, `first_token` the
/// head/wake bound (LB4 run (b) fields).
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
/// so a pid the kernel recycled is never reached - the descriptor names the
/// process it was opened for, not the number. The fd is kept only when the
/// start-time identity read before and after the open agree (the same gate
/// the engine uses for members), so the fd names the process the test meant.
/// `new` panics when the pid is not a process, when the pidfd cannot be
/// opened, or when the identity moved during the open: a guard is never a
/// silent no-op.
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

/// The fake's log as one line per request (`Seen` prints no `Debug`).
fn seen_list(rs: &[Seen]) -> String {
    rs.iter()
        .map(|r| format!("{} {}?{}", r.method, r.path, r.query))
        .collect::<Vec<_>>()
        .join(", ")
}

/// A reply of one status and no body.
fn reply(status: u16) -> Vec<Step> {
    vec![Step::Send(Resp {
        status,
        headers: Vec::new(),
        body: Vec::new(),
    })]
}

/// One recorded run (b) fixture: `tests/data/openai_child_lb4/<rel>`, read
/// through the fake's own loader (the `# unverified:`/`# source:` header
/// rules included).
fn recorded(rel: &str) -> Vec<Step> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/openai_child_lb4")
        .join(rel);
    vec![Step::Send(load(&path))]
}

/// The health route that is ready at once and stays ready.
fn ready() -> Vec<Route> {
    vec![Route::get("/health", vec![recorded("llama_server/health_ok.resp")])]
}

/// A lease for the generation `start` was given.
fn lease(generation: u64) -> Lease {
    Lease { replica: 0, generation }
}

/// A chat request whose served-name assertion reads back the JSON body.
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

fn content_of(events: &[GenEvent]) -> String {
    events
        .iter()
        .map(|e| match e {
            GenEvent::Delta(d) => d.content.clone(),
            GenEvent::Done { .. } | GenEvent::Error(_) | GenEvent::Counted { .. } => String::new(),
        })
        .collect()
}

/// Starts a backend (generation 1, alias `alias`) on `routes`' fake port
/// and waits for ready; returns the fake, the backend and the child's pid.
async fn started(
    name: &str,
    argv: &[&str],
    extra: &Value,
    routes: Vec<Route>,
    bounds: LifeBounds,
    alias: Option<&str>,
    test: &str,
) -> (fake::Fake, OpenAiChildBackend, u32) {
    let (fake, backend, spawned) = started_spawned(name, argv, extra, routes, bounds, alias, test).await;
    (fake, backend, spawned.pids[0])
}

/// `started`, and instead of the root pid the whole `Spawned` the backend
/// reported: the pid tree it read right after the spawn, which is the only
/// snapshot a test can read.
async fn started_spawned(
    name: &str,
    argv: &[&str],
    extra: &Value,
    routes: Vec<Route>,
    bounds: LifeBounds,
    alias: Option<&str>,
    test: &str,
) -> (fake::Fake, OpenAiChildBackend, flowtilla_engine::backend::Spawned) {
    let fake = start(routes);
    let dir = scratch(test);
    let backend = OpenAiChildBackend::new(profile(name, argv, extra), dir, "replica").with_bounds(bounds);
    let (report, seen) = spawn_report();
    let mut launch = spec(fake.port);
    launch.alias = alias.map(str::to_string);
    bounded!(backend.start(&launch, Generation(1), report.into_report())).expect("the child reaches ready");
    let spawned = seen.try_recv().expect("the spawn was reported");
    (fake, backend, spawned)
}

/// A live child, a ready fake and a request inside the bounds of the test:
/// the recorded llama.cpp stream reaches `Done` with the fixture's usage,
/// and the POST names the served model — the launch's `--alias`, kept from
/// the spec.
#[tokio::test]
async fn generate_streams_the_recorded_reply_to_done() {
    let run = async {
        let mut routes = ready();
        routes.push(Route::post(
            "/v1/chat/completions",
            vec![sse_steps(&load(
                &Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("tests/data/openai_child_lb4/llama_server/chat_stream_ok.sse"),
            ))],
        ));
        let (fake, backend, pid) = started(
            "lb4d",
            &["sh", "-c", "sleep 600"],
            &Value::Null,
            routes,
            bounds(Duration::from_secs(10), Duration::from_secs(10)),
            Some("srv"),
            "generate_ok",
        )
        .await;
        let _guard = KillGuard::new(pid);
        let mut stream = bounded!(backend.generate(lease(1), chat_req())).expect("a running engine takes the request");
        let events = collect_until_terminal(&mut stream).await;
        assert_eq!(content_of(&events), "Hello!", "the deltas in order");
        match events.last().expect("a terminal event") {
            GenEvent::Done {
                finish_reason, usage, ..
            } => {
                assert_eq!(*finish_reason, FinishReason::Stop);
                assert_eq!(
                    *usage,
                    Usage {
                        prompt_tokens: 12,
                        completion_tokens: 4,
                        ..Usage::default()
                    },
                    "the fixture's usage on the Done"
                );
            }
            GenEvent::Error(e) => panic!("the stream errored: {e}"),
            GenEvent::Delta(_) => panic!("a delta last"),
            GenEvent::Counted { .. } => panic!("a counted last"),
        }
        assert!(
            stream.wait_ended(Duration::from_secs(5)).await,
            "the engine released the request"
        );
        let seen = fake.requests();
        let post = seen
            .iter()
            .find(|r| r.method == "POST" && r.path == "/v1/chat/completions")
            .expect("the fake saw the chat POST");
        let body: Value = serde_json::from_slice(&post.body).expect("the POST body is JSON");
        assert_eq!(body["model"], "srv", "the launch's --alias is the served model name");
        assert!(
            post.headers
                .contains(&("content-type".to_string(), "application/json".to_string())),
            "the chat POST carries its JSON type: {}",
            seen_list(std::slice::from_ref(post))
        );
        bounded!(backend.unload()).expect("unload ends the child");
        assert!(wait_gone(pid).await, "the child is gone");
    };
    bounded!(run);
}

/// The lease rules (LB4 run b): a lease of an OLDER generation names a
/// launch the engine has left, a NEWER one a process that does not exist —
/// both `Died`, in `FakeBackend`'s words.
#[tokio::test]
async fn a_lease_of_another_generation_is_died() {
    let run = async {
        let (fake, backend, pid) = started(
            "lb4d",
            &["sh", "-c", "sleep 600"],
            &Value::Null,
            ready(),
            bounds(Duration::from_secs(10), Duration::from_secs(10)),
            None,
            "lease_gen",
        )
        .await;
        let _guard = KillGuard::new(pid);
        let err = bounded!(backend.generate(lease(0), chat_req())).expect_err("an older lease is refused");
        assert!(
            matches!(&err, EngineError::Died { note }
                     if note.contains("generation 0, which this engine has left: it runs 1")),
            "an older lease is Died in FakeBackend's words: {err:?}"
        );
        let err = bounded!(backend.generate(lease(2), chat_req())).expect_err("a newer lease is refused too");
        assert!(
            matches!(&err, EngineError::Died { note } if note.contains("generation 2")),
            "a newer lease names the lease it refused: {err:?}"
        );
        // Neither lease reached the engine's port as a request.
        assert!(
            fake.requests().iter().all(|r| r.path != "/v1/chat/completions"),
            "a refused lease never opens a stream: {}",
            seen_list(&fake.requests())
        );
        bounded!(backend.unload()).expect("unload ends the child");
        assert!(wait_gone(pid).await, "the child is gone");
    };
    bounded!(run);
}

/// No process, no stream: `generate` on a backend that never started is
/// `Died` with the note "not running".
#[tokio::test]
async fn generate_without_a_process_is_died() {
    let run = async {
        let dir = scratch("generate_down");
        let backend = OpenAiChildBackend::new(
            profile("lb4d", &["sh", "-c", "sleep 600"], &Value::Null),
            dir,
            "replica",
        )
        .with_bounds(bounds(Duration::from_secs(2), Duration::from_secs(2)));
        let err = bounded!(backend.generate(lease(1), chat_req())).expect_err("nothing runs here");
        assert!(
            matches!(&err, EngineError::Died { note } if note == "not running"),
            "no process answers Died/not running: {err:?}"
        );
    };
    bounded!(run);
}

/// Dropping the [`GenStream`] mid-stall cancels: the closed producer raises
/// the cancel the forwarder polls between frames, the request is released,
/// and forward's return drops the connection to the engine — the fake's
/// stalled script never finishes and the same fake goes on to serve the
/// next request on a fresh connection.
#[tokio::test]
async fn dropping_the_stream_mid_stall_cancels_and_ends_the_connection() {
    let run = async {
        let mut routes = ready();
        // The second request gets a short live stream: proof the fake
        // serves on after the first connection was ended.
        let mut second = sse_steps(&load(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/openai_child_lb4/llama_server/chat_stream_ok.sse"),
        ));
        second.push(Step::Close);
        routes.push(Route::post(
            "/v1/chat/completions",
            vec![
                vec![
                    Step::SseHead(200),
                    Step::Chunk(b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n".to_vec()),
                    Step::Stall(Duration::from_secs(20)),
                    Step::Chunk(b"data: [DONE]\n\n".to_vec()),
                ],
                second,
            ],
        ));
        let (fake, backend, pid) = started(
            "lb4d",
            &["sh", "-c", "sleep 600"],
            &Value::Null,
            routes,
            bounds(Duration::from_secs(25), Duration::from_secs(10)),
            None,
            "generate_cancel",
        )
        .await;
        let _guard = KillGuard::new(pid);
        let stream = bounded!(backend.generate(lease(1), chat_req())).expect("the first request is taken");
        let state = stream.state().clone();
        // Let the first delta arrive, then let the consumer go mid-stall.
        tokio::time::sleep(Duration::from_millis(200)).await;
        drop(stream);
        // The release comes when forward notices the cancel and returns —
        // and its return is what closes the connection (the socket lives on
        // that task). The fake's stalled thread then dies on its next write
        // to the ended socket; its 20 s stall outlives the test, which the
        // fake's own Drop ends.
        assert!(
            state.wait_ended(Duration::from_secs(5)).await,
            "the engine released the cancelled request"
        );
        let first: Vec<Seen> = fake
            .requests()
            .iter()
            .filter(|r| r.path == "/v1/chat/completions")
            .cloned()
            .collect();
        assert_eq!(first.len(), 1, "exactly one chat request was in flight");
        // And the fake serves the next request whole on a fresh connection.
        let mut stream = bounded!(backend.generate(lease(1), chat_req())).expect("the second request is taken");
        let events = collect_until_terminal(&mut stream).await;
        assert_eq!(
            content_of(&events),
            "Hello!",
            "the fake serves on after the ended connection"
        );
        bounded!(backend.unload()).expect("unload ends the child");
        assert!(wait_gone(pid).await, "the child is gone");
    };
    bounded!(run);
}

/// `sleep` asks the RAM check FIRST: a refusal changes nothing and no
/// request reaches the engine's `/sleep` (and the empty measurement says so
/// — the generic engine reports no RAM figure).
#[tokio::test]
async fn sleep_with_no_room_refuses_before_any_request() {
    let run = async {
        let mut routes = ready();
        routes.push(Route::post("/sleep", vec![reply(200)]));
        let (fake, backend, pid) = started(
            "lb4d",
            &["sh", "-c", "sleep 600"],
            &json!({"sleep": sleep_calls()}),
            routes,
            bounds(Duration::from_secs(10), Duration::from_secs(10)),
            None,
            "sleep_refused",
        )
        .await;
        let _guard = KillGuard::new(pid);
        // The workspace bans Mutex even in tests: the check's answer is a plain
        // atomic set inside the (one-shot) `fits` closure.
        let fitted_empty = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let sink = Arc::clone(&fitted_empty);
        let fits = Box::new(move |parked: Parked| {
            sink.store(
                parked
                    == Parked {
                        ram_mib: None,
                        footprint_mib: Vec::new(),
                    },
                std::sync::atomic::Ordering::SeqCst,
            );
            false
        });
        let outcome = bounded!(backend.sleep(fits)).expect("a refusal is an outcome, not an error");
        assert_eq!(outcome, flowtilla_engine::backend::ParkOutcome::Refused);
        assert!(
            fitted_empty.load(std::sync::atomic::Ordering::SeqCst),
            "fits was asked once with the empty measurement: no RAM figure, no footprint"
        );
        assert!(
            fake.requests().iter().all(|r| r.path != "/sleep"),
            "a refused sleep never calls the engine: {}",
            seen_list(&fake.requests())
        );
        bounded!(backend.unload()).expect("unload ends the child");
        assert!(wait_gone(pid).await, "the child is gone");
    };
    bounded!(run);
}

/// `sleep` with room POSTs the profile's vLLM-shaped call —
/// `/sleep?level=1&mode=wait` — and answers `Slept`.
#[tokio::test]
async fn sleep_calls_the_vllm_style_endpoint_and_sleeps() {
    let run = async {
        let mut routes = ready();
        routes.push(Route::post("/sleep", vec![reply(200)]));
        let (fake, backend, pid) = started(
            "lb4d",
            &["sh", "-c", "sleep 600"],
            &json!({"sleep": sleep_calls()}),
            routes,
            bounds(Duration::from_secs(10), Duration::from_secs(10)),
            None,
            "sleep_ok",
        )
        .await;
        let _guard = KillGuard::new(pid);
        let fits = Box::new(|_parked: Parked| true);
        let outcome = bounded!(backend.sleep(fits)).expect("the sleep call answered 200");
        assert_eq!(outcome, flowtilla_engine::backend::ParkOutcome::Slept);
        let calls = fake.requests();
        let call = calls
            .iter()
            .find(|r| r.method == "POST" && r.path == "/sleep")
            .expect("the fake saw the sleep POST");
        assert_eq!(
            call.query, "level=1&mode=wait",
            "the vLLM sleep call as the profile writes it"
        );
        bounded!(backend.unload()).expect("unload ends the child");
        assert!(wait_gone(pid).await, "the child is gone");
    };
    bounded!(run);
}

/// A `sleep` that runs out its bound leaves no engine that falls asleep LATER:
/// with `mode=wait` the engine lets its running requests finish after the
/// client hung up and puts the weights away then (`vLLM` 0.33.0,
/// `vllm/entrypoints/serve/dev/sleep/api_router.py` — the disconnect does not
/// cancel the sleep), so the adapter wakes the engine once more before it
/// answers, and the answer is a `Failed` naming BOTH the timeout and what the
/// recovery did (`EngineError::TimedOut` is fixed-shape and cannot carry that).
#[tokio::test]
async fn a_timed_out_sleep_wakes_the_engine_again_and_says_so() {
    let run = async {
        let mut routes = ready();
        // The engine takes the sleep POST and answers nothing within the
        // (short) stall bound: the client gives up while the engine drains.
        routes.push(Route::post("/sleep", vec![vec![Step::Stall(Duration::from_secs(30))]]));
        routes.push(Route::post("/wake_up", vec![reply(200)]));
        let (fake, backend, pid) = started(
            "lb4d",
            &["sh", "-c", "sleep 600"],
            &json!({"sleep": sleep_calls()}),
            routes,
            // 200 ms is the sleep's bound; the recovery wake runs on twice the
            // probe bound, which `bounds()` gives 500 ms.
            bounds(Duration::from_millis(200), Duration::from_secs(10)),
            None,
            "sleep_timeout",
        )
        .await;
        let _guard = KillGuard::new(pid);
        let err = bounded!(backend.sleep(Box::new(|_parked: Parked| true)))
            .expect_err("a sleep that never answers is an error");
        let message = match &err {
            EngineError::Failed { status, kind, message } => {
                assert_eq!(*status, None, "a timed-out sleep carries no engine status");
                assert_eq!(kind, "sleep", "it stays a sleep failure: {err:?}");
                message.clone()
            }
            EngineError::Start(_)
            | EngineError::Died { .. }
            | EngineError::Stuck { .. }
            | EngineError::WakeBlocked { .. }
            | EngineError::Unsupported(_)
            | EngineError::Busy
            | EngineError::Asleep
            | EngineError::ContextOverflow { .. }
            | EngineError::TimedOut { .. } => {
                panic!("a timed-out sleep is Failed/sleep naming its recovery, got {err:?}")
            }
        };
        assert!(
            message.contains("sleep timed out") && message.contains("woken again"),
            "the message names the timeout and the wake that undid it: {message}"
        );
        let calls = fake.requests();
        let slept = calls
            .iter()
            .position(|r| r.method == "POST" && r.path == "/sleep")
            .expect("the fake saw the sleep POST");
        let wakes: Vec<usize> = calls
            .iter()
            .enumerate()
            .filter(|(_, r)| r.method == "POST" && r.path == "/wake_up")
            .map(|(i, _)| i)
            .collect();
        assert_eq!(wakes.len(), 1, "the recovery wake goes out exactly once");
        assert!(
            wakes[0] > slept,
            "the wake follows the stalled sleep: {}",
            seen_list(&calls)
        );
        // The engine stands awake again: the plain wake call still answers 200.
        bounded!(backend.wake_from_sleep()).expect("the engine is awake after the recovery");
        bounded!(backend.unload()).expect("unload ends the child");
        assert!(wait_gone(pid).await, "the child is gone");
    };
    bounded!(run);
}

/// `wake_from_sleep` POSTs the profile's wake call; a 200 is `Ok`.
#[tokio::test]
async fn wake_calls_the_wake_endpoint() {
    let run = async {
        let mut routes = ready();
        routes.push(Route::post("/wake_up", vec![reply(200)]));
        let (fake, backend, pid) = started(
            "lb4d",
            &["sh", "-c", "sleep 600"],
            &json!({"sleep": sleep_calls()}),
            routes,
            bounds(Duration::from_secs(10), Duration::from_secs(10)),
            None,
            "wake_ok",
        )
        .await;
        let _guard = KillGuard::new(pid);
        bounded!(backend.wake_from_sleep()).expect("the wake answered 200");
        assert!(
            fake.requests()
                .iter()
                .any(|r| r.method == "POST" && r.path == "/wake_up"),
            "the fake saw the wake POST: {}",
            seen_list(&fake.requests())
        );
        bounded!(backend.unload()).expect("unload ends the child");
        assert!(wait_gone(pid).await, "the child is gone");
    };
    bounded!(run);
}

/// A wake the engine refuses (500) while its process lives is the probe's
/// own `Failed` with the status — NEVER `WakeBlocked`, which only a VRAM-room
/// refusal on a wake path may give.
#[tokio::test]
async fn a_refused_wake_is_failed_never_wake_blocked() {
    let run = async {
        let mut routes = ready();
        routes.push(Route::post("/wake_up", vec![reply(500)]));
        let (_fake, backend, pid) = started(
            "lb4d",
            &["sh", "-c", "sleep 600"],
            &json!({"sleep": sleep_calls()}),
            routes,
            bounds(Duration::from_secs(10), Duration::from_secs(10)),
            None,
            "wake_refused",
        )
        .await;
        let _guard = KillGuard::new(pid);
        let err = bounded!(backend.wake_from_sleep()).expect_err("a 500 wake is an error");
        assert!(
            matches!(&err, EngineError::Failed { status: Some(500), .. }),
            "a refused wake is the probe's Failed with the engine's status: {err:?}"
        );
        assert!(
            !matches!(err, EngineError::WakeBlocked { .. }),
            "WakeBlocked is a VRAM-room refusal only"
        );
        bounded!(backend.unload()).expect("unload ends the child");
        assert!(wait_gone(pid).await, "the child is gone");
    };
    bounded!(run);
}

/// A wake of a child that died is `Died` with the death note — never a
/// `Failed` for the port that went quiet with it (the fake still answers
/// `/health`, so only the process supervisor can tell that the child is
/// gone, and the wake asks it first).
#[tokio::test]
async fn a_wake_after_the_child_died_is_died() {
    let run = async {
        let mut routes = ready();
        routes.push(Route::post("/wake_up", vec![reply(200)]));
        let member = scratch("wake_dead").join("member.pid");
        let release = member.with_file_name("release.pid");
        let cmd = member_argv(&member, &release);
        let (fake, backend, spawned) = started_spawned(
            "lb4d",
            &["sh", "-c", &cmd],
            &json!({"sleep": sleep_calls()}),
            routes,
            bounds(Duration::from_secs(10), Duration::from_secs(10)),
            None,
            "wake_dead",
        )
        .await;
        let pid = spawned.pids[0];
        // The guard opens its pidfd from the spawn report, while the child
        // is certainly alive and ours; the KILL below goes through it.
        let guard = KillGuard::new(pid);
        std::fs::write(&release, b"").expect("the member fork is released");
        let member_pid = wait_member(&member).await;
        let _member_guard = KillGuard::new(member_pid);
        // The spawn report is the only pid snapshot the test can read: the
        // member was forked a moment after that read, so it is not in the tree
        // the backend handed back (later reap ticks refresh the owner thread's
        // own snapshot, which no test can read).
        assert!(
            !spawned.pids.contains(&member_pid),
            "the member was forked after the spawn's tree read: {:?} vs {member_pid}",
            spawned.pids
        );
        let killed = signal::to_pidfd(&guard.pidfd, Signal::KILL);
        assert!(killed.is_ok(), "kill -9 the child");
        assert!(wait_gone(pid).await, "the child is gone");
        // The owner thread notices the death on its reap tick; wait, bounded,
        // until the state carries the death note.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        while backend.death_note().is_none() && tokio::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(
            backend.death_note().is_some(),
            "the backend never reported the child's death"
        );
        let err = bounded!(backend.wake_from_sleep()).expect_err("a dead child is not woken");
        assert!(
            matches!(&err, EngineError::Died { note }
                     if note.contains(&pid.to_string())
                         || note.contains("SIGKILL")
                         || note.contains("signal")
                         || note.contains("exit")),
            "a wake after death is Died with the death note: {err:?}"
        );
        assert!(
            fake.requests().iter().all(|r| r.path != "/wake_up"),
            "the dead child's port is never woken: {}",
            seen_list(&fake.requests())
        );
        assert!(
            wait_gone(member_pid).await,
            "the reaped leader's group KILL ends the member forked after the last tree read"
        );
    };
    bounded!(run);
}

/// A wake whose process dies DURING the call is `Died`, not the transport
/// error the dying left behind: the fake closes the connection the wake POST
/// arrived on (a port that dies mid-answer breaks the client exactly like a
/// dying engine does) and the child is killed the moment the fake sees the
/// request — before the owner thread's 100 ms reap tick could have noticed.
/// The wake waits the reap window (3 ticks) for the death and reports it.
#[tokio::test]
async fn a_wake_whose_child_dies_mid_the_call_is_died() {
    let run = async {
        let mut routes = ready();
        routes.push(Route::post("/wake_up", vec![vec![Step::Close]]));
        let member = scratch("wake_dies_mid_call").join("member.pid");
        let release = member.with_file_name("release.pid");
        let cmd = member_argv(&member, &release);
        let (fake, backend, spawned) = started_spawned(
            "lb4d",
            &["sh", "-c", &cmd],
            &json!({"sleep": sleep_calls()}),
            routes,
            bounds(Duration::from_secs(10), Duration::from_secs(10)),
            None,
            "wake_dies_mid_call",
        )
        .await;
        let pid = spawned.pids[0];
        // The guard opens its pidfd from the spawn report, while the child
        // is certainly alive and ours; the KILL below goes through it.
        let guard = KillGuard::new(pid);
        std::fs::write(&release, b"").expect("the member fork is released");
        let member_pid = wait_member(&member).await;
        let _member_guard = KillGuard::new(member_pid);
        // The spawn report is the only pid snapshot the test can read: the
        // member was forked a moment after that read, so it is not in the tree
        // the backend handed back (later reap ticks refresh the owner thread's
        // own snapshot, which no test can read).
        assert!(
            !spawned.pids.contains(&member_pid),
            "the member was forked after the spawn's tree read: {:?} vs {member_pid}",
            spawned.pids
        );
        // Polled, not awaited: the kill has to land while the POST is in
        // flight, so the wake and the fake's log are driven together.
        let mut wake = Box::pin(backend.wake_from_sleep());
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        loop {
            if fake
                .requests()
                .iter()
                .any(|r| r.method == "POST" && r.path == "/wake_up")
            {
                break;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "the fake never saw the wake POST: {}",
                seen_list(&fake.requests())
            );
            tokio::select! {
                done = &mut wake => panic!("the wake ended before its child could be killed: {done:?}"),
                () = tokio::time::sleep(Duration::from_millis(5)) => {}
            }
        }
        // KILL through the guard's verified pidfd, never the bare number.
        signal::to_pidfd(&guard.pidfd, Signal::KILL).expect("kill the child while its wake is in flight");
        let err = bounded!(wake).expect_err("a wake that died through is an error");
        assert!(
            matches!(&err, EngineError::Died { note }
                     if note.contains(&pid.to_string())
                         || note.contains("SIGKILL")
                         || note.contains("signal")
                         || note.contains("exit")),
            "a death during the wake outranks the transport error: {err:?}"
        );
        assert!(wait_gone(pid).await, "the child is gone");
        assert!(
            wait_gone(member_pid).await,
            "the group KILL before the reap ends the member that outlived its leader"
        );
        let _ = fake;
    };
    bounded!(run);
}

/// `slots` and `metrics` replay the engine's own payloads while the child
/// runs; without a process they answer `Died`.
#[tokio::test]
async fn slots_and_metrics_replay_the_fixtures() {
    let run = async {
        let mut routes = ready();
        routes.push(Route::get("/slots", vec![recorded("llama_server/slots.resp")]));
        routes.push(Route::get("/metrics", vec![recorded("llama_server/metrics.resp")]));
        let (fake, backend, pid) = started(
            "lb4d",
            &["sh", "-c", "sleep 600"],
            &endpoints(),
            routes,
            bounds(Duration::from_secs(10), Duration::from_secs(10)),
            None,
            "slots_metrics",
        )
        .await;
        let _guard = KillGuard::new(pid);
        // Run (b)'s fixture copies must not drift from the recorded originals.
        assert_eq!(
            load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/openai_child_lb4/llama_server/slots.resp"))
                .body,
            fixture("llama_server/slots.resp").body,
            "the slots copy matches the original"
        );
        assert_eq!(
            load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/openai_child_lb4/llama_server/metrics.resp"))
                .body,
            fixture("llama_server/metrics.resp").body,
            "the metrics copy matches the original"
        );
        let rows = bounded!(backend.slots()).expect("the slots read answers 200");
        assert_eq!(rows.len(), 2, "one row per slot the fixture opened");
        assert_eq!(
            rows[0],
            SlotRow {
                id: 0,
                busy: true,
                n_ctx: 16384,
                n_past: 120,
                owner: None,
                live: flowtilla_engine::backend::SlotLive::default(),
            },
            "the busy slot as parsed"
        );
        assert_eq!(
            rows[1],
            SlotRow {
                id: 1,
                busy: false,
                n_ctx: 16384,
                n_past: 0,
                owner: None,
                live: flowtilla_engine::backend::SlotLive::default(),
            },
            "the idle slot prints no context"
        );
        let metrics = bounded!(backend.metrics()).expect("the metrics read answers 200");
        // The llama scrape: its total stands (the parser subtracts only the
        // vLLM/SGLang cache-hit counters, never llama's own — metrics.rs),
        // 6789 predicted, 1 processing, no KV fraction in this scrape.
        assert_eq!(metrics.prompt_tokens_total, 12345);
        assert_eq!(metrics.generated_tokens_total, 6789);
        assert_eq!(metrics.requests_processing, 1);
        assert_eq!(metrics.kv_used_frac, None);
        bounded!(backend.unload()).expect("unload ends the child");
        assert!(wait_gone(pid).await, "the child is gone");
        let err = bounded!(backend.slots()).expect_err("no process, no slots");
        assert!(
            matches!(err, EngineError::Died { .. }),
            "slots without a process is Died: {err:?}"
        );
        let err = bounded!(backend.metrics()).expect_err("no process, no metrics");
        assert!(
            matches!(err, EngineError::Died { .. }),
            "metrics without a process is Died: {err:?}"
        );
        let _ = fake;
    };
    bounded!(run);
}

/// A profile that serves no `/slots` answers `Unsupported` — but only after
/// the state said the process lives (a dead child is `Died`, above).
#[tokio::test]
async fn slots_without_an_endpoint_is_unsupported() {
    let run = async {
        let (_fake, backend, pid) = started(
            "lb4d",
            &["sh", "-c", "sleep 600"],
            &Value::Null,
            ready(),
            bounds(Duration::from_secs(10), Duration::from_secs(10)),
            None,
            "slots_missing",
        )
        .await;
        let _guard = KillGuard::new(pid);
        let err = bounded!(backend.slots()).expect_err("the profile serves no slots");
        assert!(
            matches!(err, EngineError::Unsupported("slots")),
            "no endpoint is Unsupported: {err:?}"
        );
        let err = bounded!(backend.metrics()).expect_err("the profile serves no metrics");
        assert!(
            matches!(err, EngineError::Unsupported("metrics")),
            "no endpoint is Unsupported: {err:?}"
        );
        assert!(!backend.capabilities().can_park, "parking stays unsupported");
        bounded!(backend.unload()).expect("unload ends the child");
        assert!(wait_gone(pid).await, "the child is gone");
    };
    bounded!(run);
}

/// The slot facts of `Ready`: with a `/slots` endpoint the readiness read
/// once gives the row count and the largest `n_ctx`; without one `Ready`
/// keeps the minimum 1 slot and no context claim.
#[tokio::test]
async fn ready_carries_the_slot_facts_of_the_engine() {
    let run = async {
        let mut routes = ready();
        routes.push(Route::get("/slots", vec![recorded("llama_server/slots.resp")]));
        let fake = start(routes);
        let dir = scratch("ready_facts");
        let backend = OpenAiChildBackend::new(
            profile("lb4d", &["sh", "-c", "sleep 600"], &endpoints()),
            dir,
            "replica",
        )
        .with_bounds(bounds(Duration::from_secs(10), Duration::from_secs(10)));
        let (report, seen) = spawn_report();
        let ready = bounded!(backend.start(&spec(fake.port), Generation(1), report.into_report()))
            .expect("the child reaches ready");
        let pid = seen.try_recv().expect("the spawn was reported").pids[0];
        let _guard = KillGuard::new(pid);
        assert_eq!(ready.slots, 2, "one Ready slot per /slots row");
        assert_eq!(ready.max_context, 16384, "the largest n_ctx of the rows");
        let slots_calls = fake.requests().iter().filter(|r| r.path == "/slots").count();
        assert_eq!(slots_calls, 1, "the facts are read once at readiness");
        bounded!(backend.unload()).expect("unload ends the child");
        assert!(wait_gone(pid).await, "the child is gone");

        // The other half: a profile that serves no `/slots` at all (vLLM,
        // SGLang) reaches readiness on the minimum — 1 slot, no context claim —
        // without ever reading the endpoint. The 1 is a readiness minimum, not a
        // concurrency limit; those engines batch continuously.
        let bare = OpenAiChildBackend::new(
            profile("lb4d", &["sh", "-c", "sleep 600"], &Value::Null),
            scratch("ready_facts_bare"),
            "replica",
        )
        .with_bounds(bounds(Duration::from_secs(10), Duration::from_secs(10)));
        let (bare_report, bare_seen) = spawn_report();
        let ready = bounded!(bare.start(&spec(fake.port), Generation(1), bare_report.into_report()))
            .expect("the child of a profile without /slots reaches ready");
        let bare_pid = bare_seen.try_recv().expect("the spawn was reported").pids[0];
        let _bare_guard = KillGuard::new(bare_pid);
        assert_eq!(ready.slots, 1, "no slot table means the readiness minimum");
        assert_eq!(ready.max_context, 0, "and no context claim");
        assert_eq!(
            fake.requests().iter().filter(|r| r.path == "/slots").count(),
            1,
            "a profile with no /slots endpoint reads none: {}",
            seen_list(&fake.requests())
        );
        bounded!(bare.unload()).expect("unload ends the child");
        assert!(wait_gone(bare_pid).await, "the child is gone");
    };
    bounded!(run);
}

/// `Ready.slots` is never 0: an engine that answers `/slots` with an EMPTY
/// array — a well-formed payload from an engine whose slots are not open yet
/// (an engine answering while it reloads, say) — must not read as a replica
/// that can hold nothing. The payload is written here rather than recorded: no
/// engine was caught returning it, and the readiness rule is what is tested.
#[tokio::test]
async fn an_empty_slot_table_still_starts_the_replica_with_one_slot() {
    let run = async {
        let mut routes = ready();
        routes.push(Route::get(
            "/slots",
            vec![vec![Step::Send(Resp {
                status: 200,
                headers: Vec::new(),
                body: b"[]".to_vec(),
            })]],
        ));
        let fake = start(routes);
        let backend = OpenAiChildBackend::new(
            profile("lb4d", &["sh", "-c", "sleep 600"], &endpoints()),
            scratch("ready_zero_slots"),
            "replica",
        )
        .with_bounds(bounds(Duration::from_secs(10), Duration::from_secs(10)));
        let (report, seen) = spawn_report();
        let ready = bounded!(backend.start(&spec(fake.port), Generation(1), report.into_report()))
            .expect("an empty slot table does not fail the readiness");
        let pid = seen.try_recv().expect("the spawn was reported").pids[0];
        let _guard = KillGuard::new(pid);
        assert_eq!(ready.slots, 1, "an empty table still gives one slot");
        assert_eq!(ready.max_context, 0, "and no context claim");
        assert_eq!(
            fake.requests().iter().filter(|r| r.path == "/slots").count(),
            1,
            "the empty table is what the readiness read: {}",
            seen_list(&fake.requests())
        );
        bounded!(backend.unload()).expect("unload ends the child");
        assert!(wait_gone(pid).await, "the child is gone");
        let _ = fake;
    };
    bounded!(run);
}

/// (M1) A start future dropped DURING the readiness `/slots` read still stops
/// its child: the start guard is handed over only when the readiness result is
/// returned, so the slot read — the last await of `start` — is still covered.
#[tokio::test]
async fn a_start_cancelled_during_the_slots_read_stops_its_child() {
    let run = async {
        let mut routes = ready();
        // The slot table answers long after the test gives up on the start, so
        // the future is genuinely dropped inside that read.
        routes.push(Route::get(
            "/slots",
            vec![vec![
                Step::Stall(Duration::from_secs(20)),
                Step::Send(Resp {
                    status: 200,
                    headers: Vec::new(),
                    body: b"[]".to_vec(),
                }),
            ]],
        ));
        let fake = start(routes);
        let backend = OpenAiChildBackend::new(
            profile("lb4d", &["sh", "-c", "sleep 600"], &endpoints()),
            scratch("cancel_during_slots"),
            "replica",
        )
        .with_bounds(LifeBounds {
            probe: Duration::from_secs(30),
            ..bounds(Duration::from_secs(10), Duration::from_secs(10))
        });
        let (report, seen) = spawn_report();
        let launch = spec(fake.port);
        let mut future = Box::pin(backend.start(&launch, Generation(1), report.into_report()));
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        loop {
            if fake.requests().iter().any(|r| r.path == "/slots") {
                break;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "readiness never read /slots: {}",
                seen_list(&fake.requests())
            );
            tokio::select! {
                done = &mut future => panic!("the stalled /slots read must keep the start busy: {done:?}"),
                () = tokio::time::sleep(Duration::from_millis(20)) => {}
            }
        }
        let pid = seen.try_recv().expect("the spawn was reported").pids[0];
        let _guard = KillGuard::new(pid);
        drop(future);
        assert!(
            wait_gone(pid).await,
            "a start dropped during the slots read left its child behind"
        );
        let exit = bounded!(backend.exited());
        assert_eq!(exit.pid, pid);
        assert_eq!(exit.generation, Generation(1));
        assert_eq!(backend.death_note(), None, "the guard ended it on request");
        let _ = fake;
    };
    bounded!(run);
}

/// The launch's working directory (LB4 H1): the profile's `cwd` reaches the
/// spawn and the child starts there — the scripted child prints its `pwd`
/// into the replica log.
#[tokio::test]
async fn the_child_starts_in_the_profiles_cwd() {
    let run = async {
        let mut routes = ready();
        routes.push(Route::post("/v1/chat/completions", vec![reply(200)]));
        let work = scratch("cwd").join("checkout");
        std::fs::create_dir_all(&work).expect("the workdir creates under logs/tmp");
        // Hand the child the resolved path: `pwd` and the fingerprint then
        // read exactly the same text the assertion wants.
        let work = std::fs::canonicalize(&work).expect("the workdir canonicalizes");
        let (fake, backend, pid) = started(
            "lb4d",
            &["sh", "-c", "pwd; sleep 600"],
            &json!({"cwd": work.to_str().expect("utf-8 path")}),
            routes,
            bounds(Duration::from_secs(10), Duration::from_secs(10)),
            None,
            "cwd_child",
        )
        .await;
        let _guard = KillGuard::new(pid);
        let want = work.clone();
        let log_path = backend.log_path();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        let log = loop {
            let text = std::fs::read_to_string(&log_path).unwrap_or_default();
            if text.contains(want.to_str().expect("utf-8 path")) || tokio::time::Instant::now() >= deadline {
                break text;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        };
        assert!(
            log.trim_start()
                .lines()
                .next()
                .is_some_and(|first| first.trim() == want.to_string_lossy().as_ref()),
            "the child's pwd is the profile's cwd: {log}"
        );
        assert!(
            backend
                .launch_fingerprint()
                .contains(want.to_str().expect("utf-8 path")),
            "the cwd is part of the launch fingerprint"
        );
        bounded!(backend.unload()).expect("unload ends the child");
        assert!(wait_gone(pid).await, "the child is gone");
        let _ = fake;
    };
    bounded!(run);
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
