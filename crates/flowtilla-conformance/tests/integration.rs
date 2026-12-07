//! End-to-end tests: drive the `flowtilla-conformance` binary against a tiny
//! fake HTTP server and check that it records, normalizes and compares results.
// A test may unwrap: the servers and files it uses are its own, and a failure is a bug in the test.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::thread::JoinHandle;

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
        if let Some(port) = announced_port(&line) {
            start_fake_server(port);
        }
    }
    Run {
        status: child.wait().unwrap(),
        stdout: collected,
    }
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

fn compare(dir_a: &Path, dir_b: &Path) -> Run {
    let output = Command::new(harness())
        .args(["compare"])
        .arg(dir_a)
        .arg(dir_b)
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

    let same = compare(&out_a, &out_b);
    assert!(same.status.success(), "{}", same.stdout);
    assert!(same.stdout.ends_with("2 scenarios, 0 differ\n"), "{}", same.stdout);

    let golden = root.join("golden");
    let recorded_golden = run_harness(
        &["record", "--target", "fake", "--golden-dir", golden.to_str().unwrap()]
            .into_iter()
            .chain(shared.iter().copied())
            .collect::<Vec<_>>(),
        &root,
        "record",
    );
    assert!(recorded_golden.status.success(), "{}", recorded_golden.stdout);
    assert!(golden.join("fake/001-models.json").is_file());
    assert!(golden.join("fake/002-not-found.json").is_file());

    let changed = out_b.join("001-models.json");
    let mut value = read_json(&changed);
    value["steps"][0]["status"] = json!(500);
    write_json(&changed, &serde_json::to_string_pretty(&value).unwrap());

    let differs = compare(&out_a, &out_b);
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
