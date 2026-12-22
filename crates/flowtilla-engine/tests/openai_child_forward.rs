#[path = "fake_openai/fake.rs"]
mod fake;

use std::io;
use std::os::fd::OwnedFd;
use std::path::PathBuf;
use std::time::Duration;

use fake::{fixture, sse_steps, start, Route, Step};
use flowtilla_config::profile::{parse_profiles, EngineProfile};
use flowtilla_engine::backend::{Backend, Generation, LaunchSpec};
use flowtilla_engine::generate::Lease;
use flowtilla_engine::openai_child::backend::{LifeBounds, OpenAiChildBackend};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::process::signal;
use flowtilla_engine::process::stop::StopBounds;
use flowtilla_engine::process::tree;
use rustix::process::Signal;
use serde_json::{json, Value};

const WAIT: Duration = Duration::from_secs(25);

macro_rules! bounded {
    ($wait:expr) => {
        match tokio::time::timeout(WAIT, $wait).await {
            Ok(v) => v,
            Err(_) => panic!("the test stayed inside its bound"),
        }
    };
}

fn scratch(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/openai_child_forward")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    if let Err(e) = std::fs::create_dir_all(&dir) {
        panic!("the scratch dir creates under logs/tmp: {e}");
    }
    dir
}

fn proxied_argv(argv: &[&str]) -> Vec<String> {
    if argv.len() >= 3 && argv[0] == "sh" && argv[1] == "-c" && argv[2].contains("sleep") {
        let script = format!(
            "setpriv --pdeathsig KILL socat TCP-LISTEN:{{port}},bind=127.0.0.1,reuseaddr,fork TCP:127.0.0.1:{{free_vram_mib}} & {}",
            argv[2]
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

fn spec(port: u16) -> LaunchSpec {
    LaunchSpec::new("m", "/m/x.gguf").with_free_vram_mib(vec![u64::from(port)])
}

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

struct KillGuard {
    pid: u32,
    pidfd: OwnedFd,
}

impl KillGuard {
    fn new(pid: u32) -> Self {
        Self::new_with(pid, stat_of, signal::open)
    }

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
    fn pid(&self) -> u32 {
        self.pid
    }
}

fn stat_of(pid: u32) -> io::Result<String> {
    std::fs::read_to_string(format!("/proc/{pid}/stat"))
}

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

fn gone_or_panic(pid: u32, res: io::Result<String>) -> Option<String> {
    match res {
        Err(e) if e.kind() == io::ErrorKind::NotFound => None,
        Err(e) => panic!("KillGuard: /proc/{pid}/stat unreadable ({:?}): {e}", e.kind()),
        Ok(text) => Some(text),
    }
}

fn ident_of(pid: u32, text: &str) -> (u64, u32) {
    tree::parse_identity(text).unwrap_or_else(|| panic!("KillGuard: /proc/{pid}/stat unparsable"))
}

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

fn seen_list(rs: &[fake::Seen]) -> String {
    rs.iter()
        .map(|r| format!("{} {}?{}", r.method, r.path, r.query))
        .collect::<Vec<_>>()
        .join(", ")
}

fn ready() -> Vec<Route> {
    vec![Route::get(
        "/health",
        vec![vec![Step::Send(fixture("llama_server/health_ok.resp"))]],
    )]
}

fn lease(generation: u64) -> Lease {
    Lease { replica: 0, generation }
}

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

fn json_response(status: u16, body: Vec<u8>) -> fake::Resp {
    let mut response = fixture("llama_server/health_ok.resp");
    response.status = status;
    response.body = body;
    response
}

#[tokio::test]
async fn forward_passes_the_child_reply_through() {
    let run = async {
        let reply_body = br#"{"object":"list","data":[{"embedding":[0.25,-0.5]}]}"#.to_vec();
        let request_body = br#"{"model":"client","input":["hello"]}"#.to_vec();
        let mut routes = ready();
        routes.push(Route::post(
            "/v1/embeddings",
            vec![vec![Step::Send(json_response(200, reply_body.clone()))]],
        ));
        let (fake, backend, pid) = started(
            "forwardbd",
            &["sh", "-c", "sleep 600"],
            &Value::Null,
            routes,
            bounds(Duration::from_secs(10), Duration::from_secs(10)),
            "forward_reply",
        )
        .await;
        let _guard = KillGuard::new(pid);
        let forwarded = match bounded!(backend.forward(lease(1), "/v1/embeddings", "application/json", request_body,)) {
            Ok(f) => f,
            Err(e) => panic!("the forward succeeds: {e}"),
        };
        let seen = fake.requests();
        let post = seen.iter().find(|r| r.method == "POST" && r.path == "/v1/embeddings");
        let sent_model = post
            .and_then(|r| serde_json::from_slice::<Value>(&r.body).ok())
            .and_then(|value| value.get("model").cloned());
        assert_eq!(
            (
                forwarded.status,
                forwarded.body,
                post.map(|r| (
                    r.method.clone(),
                    r.path.clone(),
                    r.headers
                        .contains(&("content-type".to_string(), "application/json".to_string(),)),
                )),
                sent_model,
            ),
            (
                200,
                reply_body,
                Some(("POST".to_string(), "/v1/embeddings".to_string(), true)),
                Some(json!("m")),
            ),
            "the child saw: {}",
            seen_list(&seen)
        );
        let _ = bounded!(backend.unload());
        let _ = wait_gone(pid).await;
    };
    bounded!(run);
}

#[tokio::test]
async fn forward_hands_back_the_child_content_type() {
    let run = async {
        let mut response = json_response(200, b"hello".to_vec());
        response.headers = vec![("content-type".to_string(), "text/plain; charset=utf-8".to_string())];
        let mut routes = ready();
        routes.push(Route::post("/v1/embeddings", vec![vec![Step::Send(response)]]));
        let (_fake, backend, pid) = started(
            "forwardbd",
            &["sh", "-c", "sleep 600"],
            &Value::Null,
            routes,
            bounds(Duration::from_secs(10), Duration::from_secs(10)),
            "forward_content_type",
        )
        .await;
        let _guard = KillGuard::new(pid);
        let forwarded = match bounded!(backend.forward(lease(1), "/v1/embeddings", "application/json", b"{}".to_vec(),))
        {
            Ok(f) => f,
            Err(e) => panic!("the forward succeeds: {e}"),
        };
        assert_eq!(forwarded.content_type, Some("text/plain; charset=utf-8".into()));
        assert_eq!(forwarded.body, b"hello".to_vec());
        let _ = bounded!(backend.unload());
        let _ = wait_gone(pid).await;
    };
    bounded!(run);
}

#[tokio::test]
async fn forward_waits_the_service_timeout_not_the_stall_bound() {
    let run = async {
        let mut routes = ready();
        routes.push(Route::post(
            "/v1/embeddings",
            vec![vec![
                Step::Stall(Duration::from_secs(2)),
                Step::Send(json_response(200, b"{}".to_vec())),
            ]],
        ));
        let (_fake, backend, pid) = started(
            "forwardbd",
            &["sh", "-c", "sleep 600"],
            &json!({"service_timeout_s": 10}),
            routes,
            bounds(Duration::from_secs(1), Duration::from_secs(10)),
            "forward_service_timeout",
        )
        .await;
        let _guard = KillGuard::new(pid);
        let forwarded = match bounded!(backend.forward(lease(1), "/v1/embeddings", "application/json", b"{}".to_vec(),))
        {
            Ok(f) => f,
            Err(e) => panic!("the forward succeeds: {e}"),
        };
        assert_eq!(forwarded.status, 200);
        let _ = bounded!(backend.unload());
        let _ = wait_gone(pid).await;
    };
    bounded!(run);
}

#[tokio::test]
async fn forward_times_out_at_the_service_timeout() {
    let run = async {
        let mut routes = ready();
        routes.push(Route::post(
            "/v1/embeddings",
            vec![vec![
                Step::Stall(Duration::from_secs(4)),
                Step::Send(json_response(200, b"{}".to_vec())),
            ]],
        ));
        let (_fake, backend, pid) = started(
            "forwardbd",
            &["sh", "-c", "sleep 600"],
            &json!({"service_timeout_s": 1}),
            routes,
            bounds(Duration::from_secs(30), Duration::from_secs(30)),
            "forward_service_timeout_exceeded",
        )
        .await;
        let _guard = KillGuard::new(pid);
        match bounded!(backend.forward(lease(1), "/v1/embeddings", "application/json", b"{}".to_vec(),)) {
            Err(EngineError::TimedOut { op, after_s }) => {
                assert_eq!(op, "forward");
                assert_eq!(after_s, 1);
            }
            _ => panic!("the forward did not time out at the service timeout"),
        }
        let _ = bounded!(backend.unload());
        let _ = wait_gone(pid).await;
    };
    bounded!(run);
}

#[tokio::test]
async fn forward_keeps_a_non_json_body_unchanged() {
    let run = async {
        let reply_body = br#"{"object":"list","data":[]}"#.to_vec();
        let request_body = b"plain text\x00\xff".to_vec();
        let mut routes = ready();
        routes.push(Route::post(
            "/v1/embeddings",
            vec![vec![Step::Send(json_response(200, reply_body.clone()))]],
        ));
        let (fake, backend, pid) = started(
            "forwardbd",
            &["sh", "-c", "sleep 600"],
            &Value::Null,
            routes,
            bounds(Duration::from_secs(10), Duration::from_secs(10)),
            "forward_non_json",
        )
        .await;
        let _guard = KillGuard::new(pid);
        let forwarded = match bounded!(backend.forward(lease(1), "/v1/embeddings", "text/plain", request_body.clone()))
        {
            Ok(f) => f,
            Err(e) => panic!("the forward succeeds: {e}"),
        };
        let seen = fake.requests();
        let post = seen.iter().find(|r| r.method == "POST" && r.path == "/v1/embeddings");
        assert_eq!(
            (forwarded.status, forwarded.body, post.map(|r| r.body.clone())),
            (200, reply_body, Some(request_body)),
            "the child saw: {}",
            seen_list(&seen)
        );
        let _ = bounded!(backend.unload());
        let _ = wait_gone(pid).await;
    };
    bounded!(run);
}

#[tokio::test]
async fn forward_passes_a_reply_larger_than_four_mib() {
    let run = async {
        let padding = "x".repeat(5 * 1024 * 1024);
        let reply_body = match serde_json::to_vec(&json!({
            "object": "list",
            "data": [],
            "padding": padding,
        })) {
            Ok(body) => body,
            Err(e) => panic!("the large reply body serializes: {e}"),
        };
        let mut routes = ready();
        routes.push(Route::post(
            "/v1/embeddings",
            vec![vec![Step::Send(json_response(200, reply_body.clone()))]],
        ));
        let (fake, backend, pid) = started(
            "forwardbd",
            &["sh", "-c", "sleep 600"],
            &Value::Null,
            routes,
            bounds(Duration::from_secs(10), Duration::from_secs(10)),
            "forward_large_reply",
        )
        .await;
        let _guard = KillGuard::new(pid);
        let forwarded = match bounded!(backend.forward(
            lease(1),
            "/v1/embeddings",
            "application/json",
            br#"{"model":"client","input":["hello"]}"#.to_vec(),
        )) {
            Ok(f) => f,
            Err(e) => panic!("the forward succeeds: {e}"),
        };
        assert!(
            forwarded.status == 200 && forwarded.body == reply_body,
            "the 5 MiB reply comes back whole"
        );
        let _ = fake;
        let _ = bounded!(backend.unload());
        let _ = wait_gone(pid).await;
    };
    bounded!(run);
}

#[tokio::test]
async fn forward_passes_a_child_error_status_through() {
    let run = async {
        let reply_body = br#"{"error":{"message":"bad input"}}"#.to_vec();
        let request_body = br#"{"model":"m","input":["hello"]}"#.to_vec();
        let mut routes = ready();
        routes.push(Route::post(
            "/v1/embeddings",
            vec![vec![Step::Send(json_response(400, reply_body.clone()))]],
        ));
        let (fake, backend, pid) = started(
            "forwardbd",
            &["sh", "-c", "sleep 600"],
            &Value::Null,
            routes,
            bounds(Duration::from_secs(10), Duration::from_secs(10)),
            "forward_error_status",
        )
        .await;
        let _guard = KillGuard::new(pid);
        let forwarded = match bounded!(backend.forward(lease(1), "/v1/embeddings", "application/json", request_body,)) {
            Ok(f) => f,
            Err(e) => panic!("a non-200 child reply is passed through, not an EngineError: {e}"),
        };
        assert_eq!((forwarded.status, forwarded.body), (400, reply_body));
        let _ = fake;
        let _ = bounded!(backend.unload());
        let _ = wait_gone(pid).await;
    };
    bounded!(run);
}

#[tokio::test]
async fn forward_with_a_stale_lease_is_died() {
    let run = async {
        let reply_body = br#"{"object":"list","data":[]}"#.to_vec();
        let mut routes = ready();
        routes.push(Route::post(
            "/v1/embeddings",
            vec![vec![Step::Send(json_response(200, reply_body))]],
        ));
        let (fake, backend, pid) = started(
            "forwardbd",
            &["sh", "-c", "sleep 600"],
            &Value::Null,
            routes,
            bounds(Duration::from_secs(10), Duration::from_secs(10)),
            "forward_stale_lease",
        )
        .await;
        let _guard = KillGuard::new(pid);
        let result = bounded!(backend.forward(
            lease(2),
            "/v1/embeddings",
            "application/json",
            br#"{"model":"m","input":["hello"]}"#.to_vec(),
        ));
        match result {
            Err(EngineError::Died { note }) => assert_eq!(
                note,
                "the request's lease names generation 2, which this engine has not reached: it runs 1"
            ),
            other => panic!("a stale lease is Died: {other:?}"),
        }
        let _ = fake;
        let _ = bounded!(backend.unload());
        let _ = wait_gone(pid).await;
    };
    bounded!(run);
}

#[tokio::test]
async fn forward_whose_child_dies_mid_call_is_died_with_its_note() {
    let run = async {
        let mut routes = ready();
        let response = json_response(200, br#"{"object":"list","data":[]}"#.to_vec());
        let mut steps = sse_steps(&response);
        steps.push(Step::Stall(Duration::from_millis(200)));
        steps.push(Step::Close);
        routes.push(Route::post("/v1/embeddings", vec![steps]));
        let (fake, backend, pid) = started(
            "forwardbd",
            &["sh", "-c", "sleep 600"],
            &Value::Null,
            routes,
            bounds(Duration::from_secs(10), Duration::from_secs(10)),
            "forward_dies_mid_call",
        )
        .await;
        let guard = KillGuard::new(pid);
        let call = backend.forward(
            lease(1),
            "/v1/embeddings",
            "application/json",
            br#"{"model":"m","input":["hello"]}"#.to_vec(),
        );
        tokio::pin!(call);
        loop {
            if fake
                .requests()
                .iter()
                .any(|r| r.method == "POST" && r.path == "/v1/embeddings")
            {
                break;
            }
            tokio::select! {
                result = &mut call => panic!("the forward ended before the child could be killed: {result:?}"),
                () = tokio::time::sleep(Duration::from_millis(5)) => {}
            }
        }
        if let Err(e) = signal::to_pidfd(&guard.pidfd, Signal::KILL) {
            panic!("kill the child while its forward is in flight: {e:?}");
        }
        let result = bounded!(&mut call);
        match result {
            Err(EngineError::Died { note }) => assert!(
                note.contains(&guard.pid().to_string())
                    || note.contains("SIGKILL")
                    || note.contains("signal")
                    || note.contains("exit"),
                "a death during the forward outranks the transport error: {note}"
            ),
            other => panic!("the death must not answer as {other:?}"),
        }
        let _ = wait_gone(pid).await;
        let _ = fake;
    };
    bounded!(run);
}
