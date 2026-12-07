//! End-to-end tests: drive the `flowtilla-conformance` binary against a tiny
//! fake HTTP server and check that it records, normalizes and compares results.
// A test may unwrap: the servers and files it uses are its own, and a failure is a bug in the test.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

const MODELS_BODY: &str =
    r#"{"object":"list","data":[{"id":"chatcmpl-abcdef","object":"model","created":1700000000}]}"#;
const HEALTH_BODY: &str = r#"{"status":"ok"}"#;
const NOT_FOUND_BODY: &str = r#"{"error":{"message":"not found"}}"#;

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

fn start_fake_server(port: u16) -> JoinHandle<()> {
    std::thread::spawn(move || {
        let listener = TcpListener::bind(("127.0.0.1", port)).unwrap_or_else(|e| {
            panic!("cannot bind the fake server on {port}: {e}");
        });
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let _ = serve(&mut stream);
        }
    })
}

fn serve(stream: &mut TcpStream) -> std::io::Result<()> {
    let mut head = Vec::new();
    let mut byte = [0u8; 1];
    while !head.ends_with(b"\r\n\r\n") {
        if stream.read(&mut byte)? == 0 {
            return Ok(());
        }
        head.push(byte[0]);
        if head.len() > 65536 {
            return Ok(());
        }
    }
    let text = String::from_utf8_lossy(&head).to_string();
    let mut words = text.lines().next().unwrap_or_default().split_whitespace();
    let method = words.next().unwrap_or_default().to_string();
    let path = words.next().unwrap_or_default().to_string();
    let (status, body) = match (method.as_str(), path.as_str()) {
        ("GET", "/health") => ("200 OK", HEALTH_BODY.to_string()),
        ("GET", "/v1/models") => ("200 OK", MODELS_BODY.to_string()),
        _ => ("404 Not Found", NOT_FOUND_BODY.to_string()),
    };
    write!(
        stream,
        "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
        body.len()
    )?;
    stream.flush()?;
    let _ = stream.shutdown(Shutdown::Both);
    Ok(())
}

struct Run {
    status: ExitStatus,
    stdout: String,
}

fn run_harness(args: &[&str], scratch_dir: &Path, tag: &str) -> Run {
    run_harness_served(args, scratch_dir, tag, true)
}

/// When `fake_ports` is false the announced ports stay unanswered, so targets
/// that exit are recorded as `did_not_start` instead of racing a fake server.
fn run_harness_served(args: &[&str], scratch_dir: &Path, tag: &str, fake_ports: bool) -> Run {
    let stderr_path = scratch_dir.join(format!("{tag}.stderr"));
    let stderr = std::fs::File::create(&stderr_path).unwrap();
    let mut child = Command::new(harness())
        .args(args)
        .current_dir(repo_root())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::from(stderr))
        .spawn()
        .expect("cannot start flowtilla-conformance");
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
        if fake_ports {
            if let Some(port) = announced_port(&line) {
                start_fake_server(port);
            }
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

fn announced_port(line: &str) -> Option<u16> {
    let mut words = line.split_whitespace();
    while let Some(word) = words.next() {
        if word == "port" {
            return words.next().and_then(|w| w.parse().ok());
        }
    }
    None
}

/// A scratch fixture: scenarios dir with `scenarios`, a targets file and empty
/// normalize rules; returns the root, the scenarios dir and the shared CLI args.
fn setup(
    tag: &str,
    scenarios: &[(&str, &str)],
    targets: &Value,
) -> (PathBuf, PathBuf, Vec<String>) {
    let root = scratch(tag);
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
    let targets = root.join("targets.json");
    write_json(
        &targets,
        r#"{"fake": {"cmd": ["/bin/sleep", "120"], "cwd": ".", "env": {}}}"#,
    );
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
/// wrote; the Drop kills exactly those pids and nothing else.
struct PidCleanup {
    pids: Vec<i32>,
}

impl Drop for PidCleanup {
    fn drop(&mut self) {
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
        assert!(Instant::now() < deadline, "the harness did not exit within 10 s of SIGTERM");
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn wait_gone_from_proc(pids: &[i32]) {
    for pid in pids {
        let path = format!("/proc/{pid}");
        let deadline = Instant::now() + Duration::from_secs(5);
        while std::path::Path::new(&path).exists() {
            assert!(Instant::now() < deadline, "pid {pid} is still in /proc 5 s after the harness exited");
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}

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
        assert!(cwd != dir, "process {name} still has its cwd in {}", dir.display());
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
    let _cleanup = PidCleanup {
        pids: vec![server_pid, sleep_pid],
    };

    let harness_pid = i32::try_from(harness.id()).unwrap();
    let harness_pid = rustix::process::Pid::from_raw(harness_pid).unwrap();
    rustix::process::kill_process(harness_pid, rustix::process::Signal::TERM).unwrap();

    let status = wait_for_harness_exit(&mut harness);
    assert_eq!(status.code(), Some(130), "the harness must exit with 130 after SIGTERM");

    wait_gone_from_proc(&[server_pid, sleep_pid]);
    assert_no_process_cwds_in(&root.canonicalize().unwrap());
}

#[test]
fn a_stale_result_file_is_replaced_by_the_next_run() {
    let (root, scenarios, shared) = setup(
        "stale-run",
        &[(
            "001-models.json",
            r#"{"name": "001-models", "steps": [{"method": "GET", "path": "/v1/models"}]}"#,
        )],
        &json!({"fake": {"cmd": ["/bin/sleep", "120"], "cwd": ".", "env": {}}}),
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
    let record = run_harness_served(&record_line, &root, "record-fail", false);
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
    assert!(!golden.join("crasher.old").exists(), "no .old may exist after a failed record");
}

#[test]
fn record_stamps_the_reference_and_compare_ignores_it() {
    let (root, scenarios, shared) = setup(
        "reference",
        &[(
            "001-models.json",
            r#"{"name": "001-models", "steps": [{"method": "GET", "path": "/v1/models"}]}"#,
        )],
        &json!({"fake": {"cmd": ["/bin/sleep", "120"], "cwd": ".", "env": {}}}),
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
    let (root, _scenarios, shared) = setup(
        "ref-reject",
        &[(
            "001-x.json",
            r#"{"name": "001-x", "steps": [{"method": "GET", "path": "/v1/models"}]}"#,
        )],
        &json!({"fake": {"cmd": ["/bin/sleep", "120"], "cwd": ".", "env": {}}}),
    );
    let shared: Vec<&str> = shared.iter().map(String::as_str).collect();
    let golden = root.join("golden");
    for (index, bad) in ["/home/u/checkout/tree", "~/tree", "/srv/basalt-main"].iter().enumerate() {
        let tag = format!("reject-{index}");
        let bad_cmd = record_args("fake", &golden, bad);
        let mut record_line = as_args(&bad_cmd);
        record_line.extend(shared.iter().copied());
        let record = run_harness_served(&record_line, &root, &tag, false);
        assert_eq!(record.status.code(), Some(2), "{bad}: {}", record.stdout);
        let stderr = std::fs::read_to_string(root.join(format!("{tag}.stderr"))).unwrap();
        assert!(stderr.contains("--reference"), "{bad}: {stderr}");
    }
    assert!(!golden.join("fake").exists());
    assert!(!golden.join("fake.new").exists());
}
