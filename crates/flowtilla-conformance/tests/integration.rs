//! End-to-end tests: drive the `flowtilla-conformance` binary against a tiny
//! fake HTTP server — run BY THE TARGET, so the target's process tree owns the
//! port it answers on — and check that it records, normalizes and compares
//! results.
// A test may unwrap: the servers and files it uses are its own, and a failure is a bug in the test.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

fn harness() -> &'static str {
    env!("CARGO_BIN_EXE_flowtilla-conformance")
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap()
}

fn scratch(name: &str) -> PathBuf {
    let dir = repo_root()
        .join("logs/tmp")
        .join(format!("itest-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_json(path: &Path, text: &str) {
    std::fs::write(path, text).unwrap();
}

fn read_json(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The fake target server. It binds the port the harness expands into the
/// target's `{port}` argument ITSELF, so the LISTEN socket on the port sits
/// in the target's process tree: a listener held by the TEST instead — the
/// shape this file used before — is exactly the foreign server the runner's
/// port-ownership check must reject, because `free_port` releases the port
/// between choosing it and the target binding it. Variant A is the
/// reference; variant B's answers carry the three planted changes: one JSON
/// field value, one SSE event's text and one tracked header value.
const FAKE_SERVER_PY: &str = r#"
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

port = int(sys.argv[1])
variant = sys.argv[2]

MODELS_BODY = '{"object":"list","data":[{"id":"chatcmpl-abcdef","object":"model","created":1700000000}]}'
NOT_FOUND_BODY = '{"error":{"message":"not found"}}'

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, fmt, *args):
        pass

    def respond(self, status, content_type, body, retry_after=None):
        data = body.encode("utf-8")
        self.send_response(status)
        self.send_header("content-type", content_type)
        if retry_after is not None:
            self.send_header("retry-after", retry_after)
        self.send_header("content-length", str(len(data)))
        self.send_header("connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def reply(self):
        length = int(self.headers.get("content-length") or 0)
        if length > 0:
            self.rfile.read(length)
        if self.command == "GET" and self.path == "/health":
            self.respond(200, "application/json", '{"status":"ok"}')
        elif self.command == "GET" and self.path == "/v1/models":
            self.respond(200, "application/json", MODELS_BODY)
        elif self.command == "GET" and self.path == "/self/models":
            count = "1" if variant == "A" else "2"
            self.respond(200, "application/json", '{"note":"self-test","count":' + count + '}')
        elif self.command == "POST" and self.path == "/self/chat":
            hello = "A" if variant == "A" else "B"
            self.respond(200, "text/event-stream", "data: one\n\ndata: hello " + hello + "\n\n")
        elif self.command == "GET" and self.path == "/self/header":
            self.respond(200, "application/json", '{"ok":true}', "7" + variant)
        else:
            self.respond(404, "application/json", NOT_FOUND_BODY)

    do_GET = reply
    do_POST = reply

ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
"#;

/// python3 is a test dependency: the fake targets are stdlib `http.server`
/// scripts, so a missing python3 fails with its install hint — never a skip.
fn require_python3() {
    let answers = Command::new("python3")
        .args(["-c", "import http.server"])
        .output()
        .is_ok_and(|out| out.status.success());
    assert!(
        answers,
        "python3 is missing: install it (apt install python3 / dnf install python3) - \
         the conformance tests run a stdlib fake server as their target and never skip"
    );
}

/// A `targets.json` entry running the fake server: `python3` in the scratch
/// dir, bound to the harness-announced port, serving `variant`.
fn fake_target(variant: &str, cwd: &Path) -> Value {
    json!({
        "cmd": ["python3", "fake_server.py", "{port}", variant],
        "cwd": cwd.display().to_string(),
        "env": {},
    })
}

struct Run {
    status: ExitStatus,
    stdout: String,
}

fn run_harness(args: &[&str], scratch_dir: &Path, tag: &str) -> Run {
    run_harness_env(args, scratch_dir, tag, &[])
}

/// Runs the harness binary to completion and collects its stdout (stderr
/// goes to `<tag>.stderr` in `scratch_dir`). Whether a scenario finds a
/// server on its port is decided by the TARGET alone now: a fake-serving
/// target binds the port from its own tree, a crashing or sleeping target
/// leaves the port unanswered and is recorded as `did_not_start`.
/// `extra_env` is added to the harness environment (e.g. the health-wait
/// test seam).
fn run_harness_env(args: &[&str], scratch_dir: &Path, tag: &str, extra_env: &[(&str, &str)]) -> Run {
    let stderr_path = scratch_dir.join(format!("{tag}.stderr"));
    let stderr = std::fs::File::create(&stderr_path).unwrap();
    let mut command = Command::new(harness());
    command
        .args(args)
        .current_dir(repo_root())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::from(stderr));
    for (key, value) in extra_env {
        command.env(key, value);
    }
    let mut child = command.spawn().expect("cannot start flowtilla-conformance");
    let mut stdout = child.stdout.take().expect("piped stdout");
    let mut collected = String::new();
    stdout.read_to_string(&mut collected).unwrap();
    Run {
        status: child.wait().unwrap(),
        stdout: collected,
    }
}

/// The FOREIGN listener: binds `port` and keeps the LISTEN socket held by
/// THIS test process — the server that `free_port`'s TOCTOU window can park
/// on the port while the real target never binds. It answers `/health` with
/// a 200 and everything else with 200 `{}`, one request per connection.
/// The listener lives for the rest of the test process; the thread never
/// returns until the process exits.
fn start_foreign_server(port: u16) {
    let listener = TcpListener::bind(("127.0.0.1", port))
        .unwrap_or_else(|e| panic!("cannot bind the foreign server on {port}: {e}"));
    std::thread::spawn(move || {
        let mut head = Vec::new();
        let mut byte = [0u8; 1];
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            head.clear();
            while !head.ends_with(b"\r\n\r\n") {
                if stream.read(&mut byte).unwrap_or(0) == 0 {
                    break;
                }
                head.push(byte[0]);
                if head.len() > 65536 {
                    break;
                }
            }
            let request_line = String::from_utf8_lossy(&head)
                .lines()
                .next()
                .unwrap_or_default()
                .to_string();
            let body = if request_line.split_whitespace().nth(1) == Some("/health") {
                r#"{"status":"ok"}"#
            } else {
                "{}"
            };
            let _ = stream.write_all(
                format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                )
                .as_bytes(),
            );
            let _ = stream.flush();
        }
    });
}

/// The `port` word of the harness's `<id>: port <N>` announcement.
fn announced_port(line: &str) -> Option<u16> {
    let mut words = line.split_whitespace();
    while let Some(word) = words.next() {
        if word == "port" {
            return words.next().and_then(|w| w.parse().ok());
        }
    }
    None
}

/// Like [`run_harness_env`], but STREAMS the harness's stdout: every port
/// the harness announces is taken over, before the harness gets its next
/// /health poll, by a foreign server thread of THIS process.
fn run_harness_takeover_ports(args: &[&str], scratch_dir: &Path, tag: &str, extra_env: &[(&str, &str)]) -> Run {
    let stderr = std::fs::File::create(scratch_dir.join(format!("{tag}.stderr"))).unwrap();
    let mut command = Command::new(harness());
    command
        .args(args)
        .current_dir(repo_root())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::from(stderr));
    for (key, value) in extra_env {
        command.env(key, value);
    }
    let mut child = command.spawn().expect("cannot start flowtilla-conformance");
    let stdout = child.stdout.take().expect("piped stdout");
    let mut reader = BufReader::new(stdout);
    let mut collected = String::new();
    let mut line = String::new();
    loop {
        line.clear();
        if reader.read_line(&mut line).unwrap() == 0 {
            break;
        }
        collected.push_str(&line);
        if let Some(port) = announced_port(&line) {
            start_foreign_server(port);
        }
    }
    Run {
        status: child.wait().unwrap(),
        stdout: collected,
    }
}

/// CLI args of `record` for `target`, without the shared path args.
fn record_args(target: &str, golden_dir: &Path, reference: &str) -> Vec<String> {
    vec![
        "record".to_string(),
        "--target".to_string(),
        target.to_string(),
        "--golden-dir".to_string(),
        golden_dir.display().to_string(),
        "--reference".to_string(),
        reference.to_string(),
    ]
}

fn as_args(args: &[String]) -> Vec<&str> {
    args.iter().map(String::as_str).collect()
}

/// A scratch fixture: scenarios dir with `scenarios`, a targets file and empty
/// normalize rules; returns the root, the scenarios dir and the shared CLI
/// args. Also writes the fake server script the `fake_target` entries run.
fn setup(tag: &str, scenarios: &[(&str, &str)], targets: &Value) -> (PathBuf, PathBuf, Vec<String>) {
    let root = scratch(tag);
    std::fs::write(root.join("fake_server.py"), FAKE_SERVER_PY).unwrap();
    let scenarios_dir = root.join("scenarios");
    std::fs::create_dir_all(&scenarios_dir).unwrap();
    for (file, text) in scenarios {
        write_json(&scenarios_dir.join(file), text);
    }
    let targets_path = root.join("targets.json");
    write_json(&targets_path, &targets.to_string());
    let normalize = root.join("normalize.json");
    write_json(&normalize, r#"{"id_patterns": [], "mask_keys": []}"#);
    let shared = vec![
        "--scenarios-dir".to_string(),
        scenarios_dir.display().to_string(),
        "--targets".to_string(),
        targets_path.display().to_string(),
        "--normalize".to_string(),
        normalize.display().to_string(),
    ];
    (root, scenarios_dir, shared)
}

/// Every file under `dir` as (relative path, bytes), sorted — two identical
/// snapshots of a dir are byte-identical trees.
fn tree_bytes(dir: &Path) -> Vec<(String, Vec<u8>)> {
    let mut files = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(current) = stack.pop() {
        for entry in std::fs::read_dir(&current).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                stack.push(path);
            } else {
                let rel = path.strip_prefix(dir).unwrap().display().to_string();
                files.push((rel, std::fs::read(&path).unwrap()));
            }
        }
    }
    files.sort();
    files
}

fn compare(dir_a: &Path, dir_b: &Path, scenarios_dir: &Path) -> Run {
    let output = Command::new(harness())
        .args(["compare"])
        .arg(dir_a)
        .arg(dir_b)
        .arg("--scenarios-dir")
        .arg(scenarios_dir)
        .output()
        .unwrap();
    Run {
        status: output.status,
        stdout: String::from_utf8_lossy(&output.stdout).to_string(),
    }
}

#[test]
fn run_records_normalized_results_and_compare_diffs_them() {
    require_python3();
    let root = scratch("main");
    let scenarios = root.join("scenarios");
    std::fs::create_dir_all(&scenarios).unwrap();
    write_json(
        &scenarios.join("001-models.json"),
        r#"{"name": "001-models", "steps": [{"method": "GET", "path": "/v1/models"}]}"#,
    );
    write_json(
        &scenarios.join("002-not-found.json"),
        r#"{"name": "002-not-found", "steps": [{"method": "GET", "path": "/v1/nope"}]}"#,
    );
    std::fs::write(root.join("fake_server.py"), FAKE_SERVER_PY).unwrap();
    let targets = root.join("targets.json");
    write_json(&targets, &json!({"fake": fake_target("A", &root)}).to_string());
    let normalize = root.join("normalize.json");
    write_json(
        &normalize,
        r#"{"id_patterns": ["^chatcmpl-[0-9a-f]+$"], "mask_keys": ["created"]}"#,
    );

    let shared = [
        "--scenarios-dir".to_string(),
        scenarios.display().to_string(),
        "--targets".to_string(),
        targets.display().to_string(),
        "--normalize".to_string(),
        normalize.display().to_string(),
    ];
    let shared: Vec<&str> = shared.iter().map(String::as_str).collect();

    let out_a = root.join("out-a");
    let run_a = run_harness(
        &["run", "--target", "fake", "--out", out_a.to_str().unwrap()]
            .into_iter()
            .chain(shared.iter().copied())
            .collect::<Vec<_>>(),
        &root,
        "run-a",
    );
    assert!(run_a.status.success(), "{}", run_a.stdout);

    let recorded = read_json(&out_a.join("001-models.json"));
    assert_eq!(recorded["steps"][0]["status"], json!(200));
    assert_eq!(recorded["steps"][0]["body"]["data"][0]["id"], json!("<id:1>"));
    assert_eq!(
        recorded["steps"][0]["body"]["data"][0]["created"],
        json!("<masked:number>")
    );
    assert_eq!(
        recorded["steps"][0]["headers"]["content-type"],
        json!("application/json")
    );

    let raw = read_json(&out_a.join("001-models.raw.json"));
    assert_eq!(raw["steps"][0]["body"]["data"][0]["id"], json!("chatcmpl-abcdef"));
    assert_eq!(raw["steps"][0]["body"]["data"][0]["created"], json!(1_700_000_000));

    let not_found = read_json(&out_a.join("002-not-found.json"));
    assert_eq!(not_found["steps"][0]["status"], json!(404));
    assert_eq!(not_found["steps"][0]["body"]["error"]["message"], json!("not found"));

    let out_b = root.join("out-b");
    let run_b = run_harness(
        &["run", "--target", "fake", "--out", out_b.to_str().unwrap()]
            .into_iter()
            .chain(shared.iter().copied())
            .collect::<Vec<_>>(),
        &root,
        "run-b",
    );
    assert!(run_b.status.success(), "{}", run_b.stdout);

    let same = compare(&out_a, &out_b, &scenarios);
    assert!(same.status.success(), "{}", same.stdout);
    assert!(same.stdout.ends_with("2 scenarios, 0 differ\n"), "{}", same.stdout);

    let golden = root.join("golden");
    let golden_cmd = record_args("fake", &golden, "basalt-test @ 0db0a4fa");
    let mut record_line = as_args(&golden_cmd);
    record_line.extend(shared.iter().copied());
    let recorded_golden = run_harness(&record_line, &root, "record");
    assert!(recorded_golden.status.success(), "{}", recorded_golden.stdout);
    assert!(golden.join("fake/001-models.json").is_file());
    assert!(golden.join("fake/002-not-found.json").is_file());

    let changed = out_b.join("001-models.json");
    let mut value = read_json(&changed);
    value["steps"][0]["status"] = json!(500);
    write_json(&changed, &serde_json::to_string_pretty(&value).unwrap());

    let differs = compare(&out_a, &out_b, &scenarios);
    assert_eq!(differs.status.code(), Some(1), "{}", differs.stdout);
    assert!(
        differs.stdout.contains("001-models /steps/0/status: 200 != 500"),
        "{}",
        differs.stdout
    );
    assert!(
        differs.stdout.ends_with("2 scenarios, 1 differ\n"),
        "{}",
        differs.stdout
    );
}

/// The pids this test started, read from the pid files its own target script
/// wrote; the Drop kills exactly those pids and nothing else, but only while
/// still armed: once the test has confirmed the pids are gone, the cleanup
/// must be `disarm`ed, or a recycled pid could get killed away from its new,
/// unrelated owner.
struct PidCleanup {
    pids: Vec<i32>,
    armed: bool,
}

impl PidCleanup {
    fn disarm(&mut self) {
        self.armed = false;
        self.pids.clear();
    }
}

impl Drop for PidCleanup {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        for pid in self.pids.drain(..) {
            if let Some(pid) = rustix::process::Pid::from_raw(pid) {
                let _ = rustix::process::kill_process(pid, rustix::process::Signal::KILL);
            }
        }
    }
}

fn read_pid_file(path: &Path) -> i32 {
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        if let Ok(text) = std::fs::read_to_string(path) {
            if let Ok(pid) = text.trim().parse::<i32>() {
                return pid;
            }
        }
        assert!(Instant::now() < deadline, "no pid in {}", path.display());
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn wait_for_harness_exit(harness: &mut std::process::Child) -> ExitStatus {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Some(status) = harness.try_wait().unwrap() {
            return status;
        }
        assert!(
            Instant::now() < deadline,
            "the harness did not exit within 10 s of SIGTERM"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn wait_gone_from_proc(pids: &[i32]) {
    for pid in pids {
        let path = format!("/proc/{pid}");
        let deadline = Instant::now() + Duration::from_secs(5);
        while std::path::Path::new(&path).exists() {
            assert!(
                Instant::now() < deadline,
                "pid {pid} is still in /proc 5 s after the harness exited"
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}

/// No live process may keep a cwd at or below `dir` once the test's last
/// harness run has exited: an orphaned target server would leak out of the
/// test. Reads every `/proc/<pid>/cwd` link; unreadable ones belong to other
/// users and can never name this scratch dir.
fn assert_no_process_cwds_in(dir: &Path) {
    for entry in std::fs::read_dir("/proc").unwrap() {
        let Ok(entry) = entry else { continue };
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if name.is_empty() || !name.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        let Ok(cwd) = std::fs::read_link(format!("/proc/{name}/cwd")) else {
            continue;
        };
        assert!(
            !cwd.starts_with(dir),
            "process {name} still has its cwd under {}",
            dir.display()
        );
    }
}

#[test]
fn a_terminated_harness_takes_its_server_group_with_it() {
    let root = scratch("sigterm");
    let scenarios = root.join("scenarios");
    std::fs::create_dir_all(&scenarios).unwrap();
    write_json(
        &scenarios.join("001-stub.json"),
        r#"{"name": "001-stub", "steps": [{"method": "GET", "path": "/v1/models"}]}"#,
    );
    // A server that never answers /health: it records its own pid, starts a
    // `sleep 300` in the same process group, records that pid, and waits.
    let script = "echo $$ > server.pid; sleep 300 & echo $! > sleep.pid; wait";
    let targets = root.join("targets.json");
    write_json(
        &targets,
        &json!({
            "sleeper": {
                "cmd": ["sh", "-c", script],
                "cwd": root.display().to_string(),
                "env": {},
            }
        })
        .to_string(),
    );
    let normalize = root.join("normalize.json");
    write_json(&normalize, r#"{"id_patterns": [], "mask_keys": []}"#);

    let out = root.join("out");
    let stderr_file = std::fs::File::create(root.join("harness.stderr")).unwrap();
    let mut harness = Command::new(harness())
        .args([
            "run",
            "--target",
            "sleeper",
            "--out",
            out.to_str().unwrap(),
            "--scenarios-dir",
            scenarios.to_str().unwrap(),
            "--targets",
            targets.to_str().unwrap(),
            "--normalize",
            normalize.to_str().unwrap(),
        ])
        .current_dir(repo_root())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::from(stderr_file))
        .spawn()
        .expect("cannot start flowtilla-conformance");

    let server_pid = read_pid_file(&root.join("server.pid"));
    let sleep_pid = read_pid_file(&root.join("sleep.pid"));
    let mut cleanup = PidCleanup {
        pids: vec![server_pid, sleep_pid],
        armed: true,
    };

    let harness_pid = i32::try_from(harness.id()).unwrap();
    let harness_pid = rustix::process::Pid::from_raw(harness_pid).unwrap();
    rustix::process::kill_process(harness_pid, rustix::process::Signal::TERM).unwrap();

    let status = wait_for_harness_exit(&mut harness);
    assert_eq!(status.code(), Some(130), "the harness must exit with 130 after SIGTERM");

    wait_gone_from_proc(&[server_pid, sleep_pid]);
    cleanup.disarm();
    assert_no_process_cwds_in(&root.canonicalize().unwrap());
}

#[test]
fn a_stale_result_file_is_replaced_by_the_next_run() {
    require_python3();
    // `setup` re-creates the same scratch dir for this tag, so pre-computing
    // it here is how the targets learn a cwd that holds the fake server.
    let root_dir = scratch("stale-run");
    let (root, scenarios, shared) = setup(
        "stale-run",
        &[(
            "001-models.json",
            r#"{"name": "001-models", "steps": [{"method": "GET", "path": "/v1/models"}]}"#,
        )],
        &json!({"fake": fake_target("A", &root_dir)}),
    );
    let shared: Vec<&str> = shared.iter().map(String::as_str).collect();
    let out = root.join("out");
    std::fs::create_dir_all(&out).unwrap();
    write_json(&out.join("001-models.json"), r#"{"stale": true}"#);
    std::fs::write(out.join("001-models.raw.json"), "stale, not json").unwrap();
    std::fs::write(out.join("001-models.server.log"), "stale log line\n").unwrap();

    let run = run_harness(
        &["run", "--target", "fake", "--out", out.to_str().unwrap()]
            .into_iter()
            .chain(shared.iter().copied())
            .collect::<Vec<_>>(),
        &root,
        "run-stale",
    );
    assert!(run.status.success(), "{}", run.stdout);

    let recorded = read_json(&out.join("001-models.json"));
    assert!(recorded.get("stale").is_none(), "{recorded}");
    assert_eq!(recorded["steps"][0]["status"], json!(200));
    let raw = read_json(&out.join("001-models.raw.json"));
    assert_eq!(raw["steps"][0]["status"], json!(200));
    let log = std::fs::read_to_string(out.join("001-models.server.log")).unwrap();
    assert!(!log.contains("stale log line"), "{log}");
    let same = compare(&out, &out, &scenarios);
    assert!(same.status.success(), "{}", same.stdout);
}

#[test]
fn a_run_clears_stale_results_of_scenarios_it_did_not_select() {
    require_python3();
    let root_dir = scratch("stale-unselected");
    let (root, scenarios, shared) = setup(
        "stale-unselected",
        &[
            (
                "001-models.json",
                r#"{"name": "001-models", "steps": [{"method": "GET", "path": "/v1/models"}]}"#,
            ),
            (
                "002-notfound.json",
                r#"{"name": "002-notfound", "steps": [{"method": "GET", "path": "/v1/nope"}]}"#,
            ),
        ],
        &json!({"fake": fake_target("A", &root_dir)}),
    );
    let shared: Vec<&str> = shared.iter().map(String::as_str).collect();
    let out = root.join("out");
    std::fs::create_dir_all(&out).unwrap();
    // An older run left results for 002-notfound; this run selects only
    // 001-models, so those files must be gone afterwards, not compared as if
    // they were current.
    write_json(&out.join("002-notfound.json"), r#"{"stale": true}"#);
    std::fs::write(out.join("002-notfound.raw.json"), "stale, not json").unwrap();
    std::fs::write(out.join("002-notfound.server.log"), "stale log line\n").unwrap();

    let run = run_harness(
        &[
            "run",
            "--target",
            "fake",
            "--out",
            out.to_str().unwrap(),
            "--scenario",
            "001-models",
        ]
        .into_iter()
        .chain(shared.iter().copied())
        .collect::<Vec<_>>(),
        &root,
        "run-unselected",
    );
    assert!(run.status.success(), "{}", run.stdout);
    assert!(run.stdout.contains("1 scenarios, 0 failed"), "{}", run.stdout);
    assert_eq!(
        read_json(&out.join("001-models.json"))["steps"][0]["status"],
        json!(200)
    );
    for suffix in [".json", ".raw.json", ".server.log"] {
        assert!(
            !out.join(format!("002-notfound{suffix}")).exists(),
            "the stale 002-notfound{suffix} survived the run"
        );
    }

    let diffs = compare(&out, &out, &scenarios);
    assert_eq!(diffs.status.code(), Some(1), "{}", diffs.stdout);
    assert!(diffs.stdout.contains("002-notfound: missing on A"), "{}", diffs.stdout);
    assert!(diffs.stdout.contains("002-notfound: missing on B"), "{}", diffs.stdout);
}

#[test]
fn a_failing_record_leaves_the_previous_goldens_untouched() {
    let (root, _scenarios, shared) = setup(
        "record-fail",
        &[(
            "001-x.json",
            r#"{"name": "001-x", "steps": [{"method": "GET", "path": "/v1/models"}]}"#,
        )],
        &json!({"crasher": {"cmd": ["sh", "-c", "exit 3"], "cwd": ".", "env": {}}}),
    );
    let shared: Vec<&str> = shared.iter().map(String::as_str).collect();
    let golden = root.join("golden");
    let previous_dir = golden.join("crasher");
    std::fs::create_dir_all(&previous_dir).unwrap();
    let previous = r#"{"steps":[{"status": 200, "body": "previous golden"}]}"#;
    write_json(&previous_dir.join("001-x.json"), previous);
    let before = tree_bytes(&previous_dir);

    let crasher_cmd = record_args("crasher", &golden, "basalt-test @ 0db0a4fa");
    let mut record_line = as_args(&crasher_cmd);
    record_line.extend(shared.iter().copied());
    let record = run_harness(&record_line, &root, "record-fail");
    assert_eq!(record.status.code(), Some(1), "{}", record.stdout);
    assert!(
        record.stdout.contains("at least one scenario failed"),
        "{}",
        record.stdout
    );
    assert_eq!(tree_bytes(&previous_dir), before, "the old goldens changed");
    assert_eq!(
        read_json(&previous_dir.join("001-x.json"))["steps"][0]["body"],
        json!("previous golden")
    );
    assert!(golden.join("crasher.new").is_dir(), "the staging dir was not kept");
    assert_eq!(
        read_json(&golden.join("crasher.new/001-x.json"))["error"]["kind"],
        json!("did_not_start")
    );
    assert!(
        !golden.join("crasher.old").exists(),
        "no .old may exist after a failed record"
    );
}

#[test]
fn record_restores_goldens_parked_by_an_interrupted_swap() {
    let (root, _scenarios, shared) = setup(
        "record-swap-recovery",
        &[(
            "001-x.json",
            r#"{"name": "001-x", "steps": [{"method": "GET", "path": "/v1/models"}]}"#,
        )],
        &json!({"crasher": {"cmd": ["sh", "-c", "exit 3"], "cwd": ".", "env": {}}}),
    );
    let shared: Vec<&str> = shared.iter().map(String::as_str).collect();
    let golden = root.join("golden");
    // The previous goldens parked in `<target>.old` with no `<target>`: the
    // staged dir is gone (consumed or cleaned), so only the parked set can
    // be put back. The kill-between-the-renames state WITH the staged dir
    // still present is the next test's.
    let parked = golden.join("crasher.old");
    std::fs::create_dir_all(&parked).unwrap();
    std::fs::write(parked.join("001-x.json"), b"parked golden bytes\n").unwrap();
    std::fs::write(parked.join("001-x.raw.json"), b"parked raw bytes\n").unwrap();
    let parked_before = tree_bytes(&parked);
    assert!(!golden.join("crasher").exists());
    assert!(!golden.join("crasher.new").exists());

    // A record that fails outright (the target never starts), so no swap
    // happens - but the goldens parked by the interrupted swap must not be
    // deleted as stale on the way in.
    let crasher_cmd = record_args("crasher", &golden, "basalt-test @ 0db0a4fa");
    let mut record_line = as_args(&crasher_cmd);
    record_line.extend(shared.iter().copied());
    let record = run_harness(&record_line, &root, "record-swap-recovery");
    assert_eq!(record.status.code(), Some(1), "{}", record.stdout);
    assert!(
        record.stdout.contains("at least one scenario failed"),
        "{}",
        record.stdout
    );
    assert!(
        golden.join("crasher").is_dir(),
        "the goldens parked in crasher.old were not restored: {}",
        record.stdout
    );
    assert_eq!(
        tree_bytes(&golden.join("crasher")),
        parked_before,
        "the restored goldens differ from the parked ones"
    );
    assert!(
        !golden.join("crasher.old").exists(),
        "crasher.old must be gone once it was restored"
    );
    assert_eq!(
        count_exact_line(
            &record.stdout,
            &restore_line(&golden.join("crasher.old"), &golden.join("crasher"))
        ),
        1,
        "the restore of the interrupted swap was not announced exactly once: {}",
        record.stdout
    );
}

/// The exact stdout line `record` prints when it restores a parked `.old`.
fn restore_line(old: &Path, golden: &Path) -> String {
    format!(
        "record: restored the goldens of an interrupted swap from {} to {}",
        old.display(),
        golden.display()
    )
}

/// The exact stdout line `record` prints when it finishes a swap killed
/// between its two renames by promoting the staged `.new`.
fn finish_line(staging: &Path, golden: &Path) -> String {
    format!(
        "record: finished the interrupted swap: promoted {} to {}",
        staging.display(),
        golden.display()
    )
}

/// How many stdout lines are exactly `line`.
fn count_exact_line(stdout: &str, line: &str) -> usize {
    stdout.lines().filter(|text| *text == line).count()
}

#[test]
fn record_finishes_the_interrupted_swap_from_the_staged_dir() {
    let (root, _scenarios, shared) = setup(
        "record-swap-finish",
        &[(
            "001-x.json",
            r#"{"name": "001-x", "steps": [{"method": "GET", "path": "/v1/models"}]}"#,
        )],
        &json!({"crasher": {"cmd": ["sh", "-c", "exit 3"], "cwd": ".", "env": {}}}),
    );
    let shared: Vec<&str> = shared.iter().map(String::as_str).collect();
    let golden = root.join("golden");
    // The exact state of a SIGKILL landing between the two renames of
    // `swap_golden`: no `<target>`, the previous goldens parked in
    // `<target>.old`, and — because the kill came BEFORE the second rename —
    // the COMPLETE new recording still staged in `<target>.new`. The staged
    // set is good, so `record` must FINISH the swap instead of resurrecting
    // the stale `.old` and then deleting the good staging as stale.
    let parked = golden.join("crasher.old");
    std::fs::create_dir_all(&parked).unwrap();
    std::fs::write(parked.join("payload"), b"old bytes\n").unwrap();
    let staged = golden.join("crasher.new");
    std::fs::create_dir_all(&staged).unwrap();
    std::fs::write(staged.join("payload"), b"new bytes\n").unwrap();
    let staged_before = tree_bytes(&staged);
    assert!(!golden.join("crasher").exists());

    let crasher_cmd = record_args("crasher", &golden, "basalt-test @ 0db0a4fa");
    let mut record_line = as_args(&crasher_cmd);
    record_line.extend(shared.iter().copied());
    let record = run_harness(&record_line, &root, "record-swap-finish");
    assert_eq!(record.status.code(), Some(1), "{}", record.stdout);
    assert_eq!(
        tree_bytes(&golden.join("crasher")),
        staged_before,
        "the staged recording of the interrupted swap must be promoted, not the parked .old: {}",
        record.stdout
    );
    assert!(
        !golden.join("crasher.old").exists(),
        "the stale .old must be gone once the swap was finished: {}",
        record.stdout
    );
    assert_eq!(
        count_exact_line(&record.stdout, &finish_line(&staged, &golden.join("crasher"))),
        1,
        "the finished swap was not announced exactly once: {}",
        record.stdout
    );
    assert_eq!(
        count_exact_line(&record.stdout, &restore_line(&parked, &golden.join("crasher"))),
        0,
        "the stale .old must not be announced as restored: {}",
        record.stdout
    );
    // What remains in `<target>.new` now is THIS failing record's own fresh
    // staging, kept for inspection like any failed record's — never the
    // promoted "new bytes" payload again.
    assert_eq!(
        read_json(&golden.join("crasher.new/001-x.json"))["error"]["kind"],
        json!("did_not_start")
    );
}

#[test]
fn record_keeps_an_existing_golden_and_only_clears_stale_swap_dirs() {
    let (root, _scenarios, shared) = setup(
        "record-swap-stale",
        &[(
            "001-x.json",
            r#"{"name": "001-x", "steps": [{"method": "GET", "path": "/v1/models"}]}"#,
        )],
        &json!({"crasher": {"cmd": ["sh", "-c", "exit 3"], "cwd": ".", "env": {}}}),
    );
    let shared: Vec<&str> = shared.iter().map(String::as_str).collect();
    let golden = root.join("golden");
    // A present `golden` means any `.old` is merely stale (the swap
    // finished): the golden stays untouched, the cleanup deletes the
    // leftovers, and no swap-recovery line is printed.
    let current = golden.join("crasher");
    std::fs::create_dir_all(&current).unwrap();
    std::fs::write(current.join("payload"), b"current bytes\n").unwrap();
    let stale_old = golden.join("crasher.old");
    std::fs::create_dir_all(&stale_old).unwrap();
    std::fs::write(stale_old.join("payload"), b"stale parked bytes\n").unwrap();
    let before = tree_bytes(&current);

    let crasher_cmd = record_args("crasher", &golden, "basalt-test @ 0db0a4fa");
    let mut record_line = as_args(&crasher_cmd);
    record_line.extend(shared.iter().copied());
    let record = run_harness(&record_line, &root, "record-swap-stale");
    assert_eq!(record.status.code(), Some(1), "{}", record.stdout);
    assert_eq!(tree_bytes(&current), before, "a present golden must not be touched");
    assert!(!golden.join("crasher.old").exists(), "the stale .old must be cleaned");
    assert!(
        !record.stdout.contains("restored") && !record.stdout.contains("finished"),
        "no swap-recovery line with a present golden: {}",
        record.stdout
    );
}

#[test]
fn record_restores_the_parked_goldens_and_a_later_successful_record_swaps_them_out() {
    require_python3();
    let root_dir = scratch("record-swap-after-restore");
    let (root, _scenarios, shared) = setup(
        "record-swap-after-restore",
        &[(
            "001-x.json",
            r#"{"name": "001-x", "steps": [{"method": "GET", "path": "/v1/models"}]}"#,
        )],
        &json!({"fake": fake_target("A", &root_dir)}),
    );
    let shared: Vec<&str> = shared.iter().map(String::as_str).collect();
    let golden = root.join("golden");
    // Parked `.old` and no golden: the record first restores the parked
    // set (so the run below swaps THAT out, not nothing), then records
    // successfully and swaps the new recording in.
    let parked = golden.join("fake.old");
    std::fs::create_dir_all(&parked).unwrap();
    std::fs::write(parked.join("001-x.json"), b"parked golden bytes\n").unwrap();
    assert!(!golden.join("fake").exists());

    let fake_cmd = record_args("fake", &golden, "basalt-test @ 0db0a4fa");
    let mut record_line = as_args(&fake_cmd);
    record_line.extend(shared.iter().copied());
    let record = run_harness(&record_line, &root, "record-swap-then-swap");
    assert_eq!(record.status.code(), Some(0), "{}", record.stdout);
    assert_eq!(
        count_exact_line(&record.stdout, &restore_line(&parked, &golden.join("fake"))),
        1,
        "the restore of the parked goldens was not announced exactly once: {}",
        record.stdout
    );
    let recorded = read_json(&golden.join("fake/001-x.json"));
    assert_eq!(recorded["steps"][0]["status"], json!(200), "{recorded}");
    assert!(
        tree_bytes(&golden)
            .iter()
            .all(|(name, _)| !name.contains(".old") && !name.contains(".new")),
        "no swap leftovers may survive next to or inside the golden"
    );
    assert!(!golden.join("fake.old").exists(), "the restored .old must be gone");
    assert!(!golden.join("fake.new").exists(), "a successful swap leaves no .new");
}

#[test]
fn record_stamps_the_reference_and_compare_ignores_it() {
    require_python3();
    let root_dir = scratch("reference");
    let (root, scenarios, shared) = setup(
        "reference",
        &[(
            "001-models.json",
            r#"{"name": "001-models", "steps": [{"method": "GET", "path": "/v1/models"}]}"#,
        )],
        &json!({"fake": fake_target("A", &root_dir)}),
    );
    let shared: Vec<&str> = shared.iter().map(String::as_str).collect();
    let out = root.join("out");
    let run = run_harness(
        &["run", "--target", "fake", "--out", out.to_str().unwrap()]
            .into_iter()
            .chain(shared.iter().copied())
            .collect::<Vec<_>>(),
        &root,
        "run-ref",
    );
    assert!(run.status.success(), "{}", run.stdout);
    let norm = read_json(&out.join("001-models.json"));
    assert!(norm.get("_reference").is_none(), "{norm}");
    let raw = read_json(&out.join("001-models.raw.json"));
    assert!(raw.get("_reference").is_none(), "{raw}");

    let golden = root.join("golden");
    let ref_cmd = record_args("fake", &golden, "basalt-live-main @ 0db0a4faa");
    let mut record_line = as_args(&ref_cmd);
    record_line.extend(shared.iter().copied());
    let record = run_harness(&record_line, &root, "record-ref");
    assert!(record.status.success(), "{}", record.stdout);
    let norm = read_json(&golden.join("fake/001-models.json"));
    assert_eq!(norm["_reference"], json!("basalt-live-main @ 0db0a4faa"));
    let raw = read_json(&golden.join("fake/001-models.raw.json"));
    assert_eq!(raw["_reference"], json!("basalt-live-main @ 0db0a4faa"));

    let same = compare(&golden.join("fake"), &out, &scenarios);
    assert!(same.status.success(), "{}", same.stdout);
    assert!(same.stdout.ends_with("1 scenarios, 0 differ\n"), "{}", same.stdout);
}

#[test]
fn record_refuses_path_like_references() {
    require_python3();
    let root_dir = scratch("ref-reject");
    let (root, _scenarios, shared) = setup(
        "ref-reject",
        &[(
            "001-x.json",
            r#"{"name": "001-x", "steps": [{"method": "GET", "path": "/v1/models"}]}"#,
        )],
        &json!({"fake": fake_target("A", &root_dir)}),
    );
    let shared: Vec<&str> = shared.iter().map(String::as_str).collect();
    let golden = root.join("golden");
    for (index, bad) in ["/home/u/checkout/tree", "~/tree", "/srv/basalt-main"]
        .iter()
        .enumerate()
    {
        let tag = format!("reject-{index}");
        let bad_cmd = record_args("fake", &golden, bad);
        let mut record_line = as_args(&bad_cmd);
        record_line.extend(shared.iter().copied());
        let record = run_harness(&record_line, &root, &tag);
        assert_eq!(record.status.code(), Some(2), "{bad}: {}", record.stdout);
        let stderr = std::fs::read_to_string(root.join(format!("{tag}.stderr"))).unwrap();
        assert!(stderr.contains("--reference"), "{bad}: {stderr}");
    }
    assert!(!golden.join("fake").exists());
    assert!(!golden.join("fake.new").exists());
}

/// Copy a whole directory tree (the recorded goldens) to a fresh path.
fn copy_dir_all(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let path = entry.unwrap().path();
        let dest = to.join(path.file_name().unwrap());
        if path.is_dir() {
            copy_dir_all(&path, &dest);
        } else {
            std::fs::copy(&path, &dest).unwrap();
        }
    }
}

/// The self-test's three scenarios: one JSON GET, one SSE POST and one that
/// checks a (tracked) header value. `fake-a` and `fake-b` run the fake
/// server bound to the harness-announced port, each from the target's own
/// process tree, serving that target's variant.
fn self_test_setup(tag: &str) -> (PathBuf, PathBuf, Vec<String>) {
    // The targets run with this scratch root as their cwd, so an orphaned
    // server left by a harness is visible to `assert_no_process_cwds_in`.
    let cwd = scratch(tag);
    setup(
        tag,
        &[
            (
                "01-json.json",
                r#"{"name": "01-json", "steps": [{"method": "GET", "path": "/self/models"}]}"#,
            ),
            (
                "02-sse.json",
                r#"{"name": "02-sse", "steps": [{"method": "POST", "path": "/self/chat", "headers": {"content-type": "application/json"}, "body": {"prompt": "self-test"}}]}"#,
            ),
            (
                "03-header.json",
                r#"{"name": "03-header", "steps": [{"method": "GET", "path": "/self/header", "headers": {"x-self-test": "on"}}]}"#,
            ),
        ],
        &json!({
            "fake-a": fake_target("A", &cwd),
            "fake-b": fake_target("B", &cwd),
        }),
    )
}

#[test]
fn self_test_records_variant_a_and_finds_three_planted_changes_in_b() {
    require_python3();
    let (root, scenarios, shared) = self_test_setup("self-test");
    let shared: Vec<&str> = shared.iter().map(String::as_str).collect();

    let golden = root.join("golden");
    let record_cmd = record_args("fake-a", &golden, "self-test @ A");
    let mut record_line = as_args(&record_cmd);
    record_line.extend(shared.iter().copied());
    let recorded = run_harness(&record_line, &root, "record-a");
    assert!(recorded.status.success(), "{}", recorded.stdout);
    for file in ["01-json.json", "02-sse.json", "03-header.json"] {
        assert!(golden.join("fake-a").join(file).is_file(), "no golden {file}");
    }

    let out_b = root.join("out-b");
    let run_b = run_harness(
        &["run", "--target", "fake-b", "--out", out_b.to_str().unwrap()]
            .into_iter()
            .chain(shared.iter().copied())
            .collect::<Vec<_>>(),
        &root,
        "run-b",
    );
    assert!(run_b.status.success(), "{}", run_b.stdout);
    let diffs = compare(&golden.join("fake-a"), &out_b, &scenarios);
    assert_eq!(diffs.status.code(), Some(1), "{}", diffs.stdout);
    for pointer in [
        "01-json /steps/0/body/count",
        "02-sse /steps/0/body/1/data",
        "03-header /steps/0/headers/retry-after",
    ] {
        assert!(
            diffs.stdout.contains(pointer),
            "{pointer} not named in:\n{}",
            diffs.stdout
        );
    }
    assert!(diffs.stdout.ends_with("3 scenarios, 3 differ\n"), "{}", diffs.stdout);

    let out_a = root.join("out-a");
    let run_a = run_harness(
        &["run", "--target", "fake-a", "--out", out_a.to_str().unwrap()]
            .into_iter()
            .chain(shared.iter().copied())
            .collect::<Vec<_>>(),
        &root,
        "run-a",
    );
    assert!(run_a.status.success(), "{}", run_a.stdout);
    let same = compare(&golden.join("fake-a"), &out_a, &scenarios);
    assert!(same.status.success(), "{}", same.stdout);
    assert!(same.stdout.ends_with("3 scenarios, 0 differ\n"), "{}", same.stdout);
    assert_no_process_cwds_in(&root.canonicalize().unwrap());
}

#[test]
fn self_test_fails_on_a_planted_golden() {
    require_python3();
    let (root, scenarios, shared) = self_test_setup("planted-golden");
    let shared: Vec<&str> = shared.iter().map(String::as_str).collect();

    let golden = root.join("golden");
    let record_cmd = record_args("fake-a", &golden, "self-test @ A");
    let mut record_line = as_args(&record_cmd);
    record_line.extend(shared.iter().copied());
    let recorded = run_harness(&record_line, &root, "record-a");
    assert!(recorded.status.success(), "{}", recorded.stdout);

    let out = root.join("out");
    let run = run_harness(
        &["run", "--target", "fake-a", "--out", out.to_str().unwrap()]
            .into_iter()
            .chain(shared.iter().copied())
            .collect::<Vec<_>>(),
        &root,
        "run-a",
    );
    assert!(run.status.success(), "{}", run.stdout);

    let planted = root.join("golden-copy");
    copy_dir_all(&golden.join("fake-a"), &planted);
    let edited = planted.join("01-json.json");
    let mut value = read_json(&edited);
    value["steps"][0]["body"]["count"] = json!(99);
    write_json(&edited, &serde_json::to_string_pretty(&value).unwrap());

    let diffs = compare(&planted, &out, &scenarios);
    assert_eq!(diffs.status.code(), Some(1), "{}", diffs.stdout);
    assert!(
        diffs.stdout.contains("01-json /steps/0/body/count: 99 != 1"),
        "{}",
        diffs.stdout
    );
    assert!(diffs.stdout.ends_with("3 scenarios, 1 differ\n"), "{}", diffs.stdout);
    println!("planted golden: {}", diffs.stdout.trim_end());
    assert_no_process_cwds_in(&root.canonicalize().unwrap());
}

#[test]
fn a_server_that_never_answers_health_is_recorded_as_did_not_start() {
    // The target runs in the test's scratch root so an orphan of this test is
    // visible to `assert_no_process_cwds_in` below.
    let cwd = scratch("no-health").display().to_string();
    let (root, scenarios, shared) = setup(
        "no-health",
        &[(
            "01-json.json",
            r#"{"name": "01-json", "steps": [{"method": "GET", "path": "/self/models"}]}"#,
        )],
        &json!({"sleepy": {"cmd": ["/bin/sleep", "120"], "cwd": cwd, "env": {}}}),
    );
    let shared: Vec<&str> = shared.iter().map(String::as_str).collect();
    let out = root.join("out");
    let run = run_harness_env(
        &["run", "--target", "sleepy", "--out", out.to_str().unwrap()]
            .into_iter()
            .chain(shared.iter().copied())
            .collect::<Vec<_>>(),
        &root,
        "run-nohealth",
        &[("FLOWTILLA_CONFORMANCE_HEALTH_WAIT_MS", "1500")],
    );
    assert_eq!(
        run.status.code(),
        Some(1),
        "a failed scenario must exit 1: {}",
        run.stdout
    );
    let expected = json!({"error": {"kind": "did_not_start", "exit": null}});
    assert_eq!(read_json(&out.join("01-json.json")), expected);
    assert_eq!(read_json(&out.join("01-json.raw.json")), expected);

    let diffs = compare(&out, &out, &scenarios);
    assert_eq!(diffs.status.code(), Some(1), "{}", diffs.stdout);
    assert!(
        diffs.stdout.contains("01-json: harness error on A: did_not_start"),
        "{}",
        diffs.stdout
    );
    assert!(
        diffs.stdout.contains("01-json: harness error on B: did_not_start"),
        "{}",
        diffs.stdout
    );
    assert!(diffs.stdout.ends_with("1 scenarios, 1 differ\n"), "{}", diffs.stdout);
    assert_no_process_cwds_in(&root.canonicalize().unwrap());
}

#[test]
fn a_foreign_listener_on_the_announced_port_is_recorded_as_port_taken() {
    // The end-to-end shape of the `free_port` TOCTOU: the target stays
    // ALIVE and never binds (so `still_ours` says ours the whole time),
    // while a foreign LISTEN socket — held by THIS test process — answers
    // /health and every step on the announced port. The runner must notice
    // that no LISTEN socket on the port belongs to the target's process
    // tree, retry once and then record `port_taken`; the foreign answers
    // must never be recorded as the target's steps.
    let root_dir = scratch("foreign-port");
    let (root, _scenarios, shared) = setup(
        "foreign-port",
        &[(
            "01-json.json",
            r#"{"name": "01-json", "steps": [{"method": "GET", "path": "/self/models"}]}"#,
        )],
        &json!({"sleeper": {"cmd": ["/bin/sleep", "600"], "cwd": root_dir.display().to_string(), "env": {}}}),
    );
    let shared: Vec<&str> = shared.iter().map(String::as_str).collect();
    let out = root.join("out");
    let run = run_harness_takeover_ports(
        &["run", "--target", "sleeper", "--out", out.to_str().unwrap()]
            .into_iter()
            .chain(shared.iter().copied())
            .collect::<Vec<_>>(),
        &root,
        "run-foreign",
        &[("FLOWTILLA_CONFORMANCE_HEALTH_WAIT_MS", "5000")],
    );
    assert!(
        !run.status.success(),
        "a port_taken scenario must not exit 0: {}",
        run.stdout
    );
    assert_eq!(
        run.stdout.matches(": port ").count(),
        2,
        "the foreign port must be retried exactly once: {}",
        run.stdout
    );
    let expected = json!({"error": {"kind": "port_taken"}});
    assert_eq!(
        read_json(&out.join("01-json.json")),
        expected,
        "no foreign answer may be recorded as a step"
    );
    assert_eq!(read_json(&out.join("01-json.raw.json")), expected);
    let stderr = std::fs::read_to_string(root.join("run-foreign.stderr")).unwrap();
    assert!(
        stderr.contains("no LISTEN socket on that port belongs to our live server process"),
        "the foreign-port diagnosis is missing from stderr:\n{stderr}"
    );
    assert_no_process_cwds_in(&root.canonicalize().unwrap());
}
