//! The port-race tests of the conformance runner's scenario loop (the
//! 2026-12-11 race): `free_port` drops the port before the target binds it,
//! so a foreign gate can take it in between - the target then dies refusing
//! its bind and the runner must retry on a fresh port, bounded. T3: the
//! scenario's first port is pre-bound by the test (the foreign owner, in the
//! flesh) and the scenario passes on the retry, with the retry line printed.
//! T4: a scenario whose server ALWAYS exits with the in-use text fails after
//! exactly the bound of attempts with today's error kind.
//!
//! The harness runs as the binary (its stdout is the evidence), the fake
//! target is a stdlib `http.server` script (a missing python3 fails the test
//! by name, never skips). No `/tmp`: every file lives under `logs/tmp/`.
//! This file carries no lint allow of its own, so no `unwrap`/`expect`
//! appears in it: every fallible step names its failure.

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};

use serde_json::{json, Value};

/// `result`'s value or a panic naming `what`: this file carries no lint
/// allow, so every fallible step says its failure itself.
fn or_panic<T, E: std::fmt::Display>(what: &str, result: std::result::Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(err) => panic!("{what}: {err}"),
    }
}

fn harness() -> &'static str {
    env!("CARGO_BIN_EXE_flowtilla-conformance")
}

fn repo_root() -> PathBuf {
    or_panic(
        "the repo root canonicalizes",
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize(),
    )
}

fn scratch(name: &str) -> PathBuf {
    or_panic(
        "the scratch dir creates",
        fs::create_dir_all(
            repo_root()
                .join("logs/tmp")
                .join(format!("itest-{}-{name}", std::process::id())),
        ),
    );
    repo_root()
        .join("logs/tmp")
        .join(format!("itest-{}-{name}", std::process::id()))
}

/// The fake target server. It binds the port the harness expands into the
/// target's `{port}` argument ITSELF, so the LISTEN socket on the port sits
/// in the target's process tree; on a taken port its bind raises the Python
/// `OSError: [Errno 98] Address already in use` to stderr - the log the
/// runner's retry reads - and exits 1. The runner owns retries; the fake
/// never retries.
const RACE_FAKE_PY: &str = r#"
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

port = int(sys.argv[1])

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, fmt, *args):
        pass

    def reply(self):
        body = b'{"status":"ok"}'
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_GET = reply

ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
"#;

/// python3 is a test dependency: the fake target is a stdlib `http.server`
/// script, so a missing python3 fails with its install hint - never a skip.
fn require_python3() {
    let answers = Command::new("python3")
        .args(["-c", "import http.server"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success());
    assert!(
        answers,
        "python3 is missing: install it (apt install python3 / dnf install python3) - \
         the port-race tests run a stdlib fake server as their target and never skip"
    );
}

/// The path as a CLI argument (the scratch paths are utf-8).
fn path_arg(path: &Path) -> &str {
    match path.to_str() {
        Some(text) => text,
        None => panic!("the path {} is not utf-8", path.display()),
    }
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

/// Every port the harness announced, in order: the `<id>: port <N>` lines
/// and nothing else (the taken-port retry lines also carry a port word, but
/// they are not announcements).
fn announced_ports(stdout: &str) -> Vec<u16> {
    stdout
        .lines()
        .filter_map(|line| {
            let mut words = line.split_whitespace();
            words.next()?; // the scenario id
            if words.next()? != "port" {
                return None;
            }
            let port = words.next()?;
            if words.next().is_some() {
                return None;
            }
            port.parse().ok()
        })
        .collect()
}

/// The FOREIGN owner of the race, in the flesh: bind `port` and HOLD the
/// LISTEN socket (the thread lives for the rest of the test process),
/// answering every request 503 - the port is taken, so the target's own bind
/// is refused, and `/health` never answers 200 on it.
fn hold_port_with_a_refusal(port: u16) {
    let listener = match TcpListener::bind(("127.0.0.1", port)) {
        Ok(listener) => listener,
        Err(err) => panic!("the foreign holder binds {port}: {err}"),
    };
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let answer = b"HTTP/1.1 503 Service Unavailable\r\ncontent-length: 0\r\nconnection: close\r\n\r\n";
            let _ = stream.write_all(answer);
            let _ = stream.flush();
        }
    });
}

struct Run {
    status: ExitStatus,
    stdout: String,
    /// The first port the harness announced when `take_first` was set - the
    /// port this test took over; `None` otherwise.
    took_port: Option<u16>,
}

/// Runs the harness binary to completion and collects its stdout (stderr goes
/// to `<tag>.stderr` in `scratch_dir`). With `take_first`, the FIRST port the
/// harness announces is taken over by a foreign holder of this test process
/// before the harness's target gets to bind it - the race, in the flesh.
fn run_harness(args: &[&str], scratch_dir: &Path, tag: &str, take_first: bool) -> Run {
    let stderr = or_panic(
        "the stderr file creates",
        fs::File::create(scratch_dir.join(format!("{tag}.stderr"))),
    );
    let mut command = Command::new(harness());
    command
        .args(args)
        .current_dir(repo_root())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::from(stderr));
    let mut child = or_panic("the harness spawns", command.spawn());
    let Some(stdout) = child.stdout.take() else {
        panic!("piped stdout");
    };
    let mut reader = BufReader::new(stdout);
    let mut collected = String::new();
    let mut line = String::new();
    let mut took_port = None;
    loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(err) => panic!("the harness stdout reads: {err}"),
        }
        collected.push_str(&line);
        if take_first && took_port.is_none() {
            if let Some(port) = announced_port(&line) {
                hold_port_with_a_refusal(port);
                took_port = Some(port);
            }
        }
    }
    Run {
        status: or_panic("the harness exits", child.wait()),
        stdout: collected,
        took_port,
    }
}

/// A scratch fixture: scenarios dir with one `GET /health` scenario, a
/// targets file and empty normalize rules; returns the root and the shared
/// CLI args. Also writes the fake server script the `race` target runs.
fn setup(tag: &str, scenario_name: &str, targets: &Value) -> (PathBuf, Vec<String>) {
    let root = scratch(tag);
    or_panic(
        "the fake server writes",
        fs::write(root.join("fake_server.py"), RACE_FAKE_PY),
    );
    let scenarios_dir = root.join("scenarios");
    or_panic("the scenarios dir creates", fs::create_dir_all(&scenarios_dir));
    let scenario = json!({"name": scenario_name, "steps": [{"method": "GET", "path": "/health"}]});
    or_panic(
        "the scenario writes",
        fs::write(
            scenarios_dir.join(format!("{scenario_name}.json")),
            scenario.to_string(),
        ),
    );
    let targets_path = root.join("targets.json");
    or_panic("the targets file writes", fs::write(&targets_path, targets.to_string()));
    let normalize = root.join("normalize.json");
    or_panic(
        "the normalize rules write",
        fs::write(&normalize, r#"{"id_patterns": [], "mask_keys": []}"#),
    );
    let shared = vec![
        "--scenarios-dir".to_string(),
        scenarios_dir.display().to_string(),
        "--targets".to_string(),
        targets_path.display().to_string(),
        "--normalize".to_string(),
        normalize.display().to_string(),
    ];
    (root, shared)
}

fn read_json(path: &Path) -> Value {
    let text = or_panic(&format!("{} reads", path.display()), fs::read_to_string(path));
    or_panic(&format!("{} parses", path.display()), serde_json::from_str(&text))
}

/// (T3) The scenario's first port is pre-bound by the test: the target dies
/// refusing its bind (`Address already in use` in its log), the runner
/// retries on a fresh port, the scenario passes on the retry, and the retry
/// line is printed.
#[test]
fn a_scenario_whose_first_port_is_taken_passes_on_a_retry() {
    require_python3();
    // `setup` re-creates the same scratch dir for this tag, so pre-computing
    // it here is how the target learns a cwd that holds the fake server. The
    // half-second sleep puts the target's bind far behind the test's take-
    // over of the announced port, so the race is decided before it starts.
    let root_dir = scratch("port-race-t3");
    let (root, shared) = setup(
        "port-race-t3",
        "01-race",
        &json!({
            "race": {
                "cmd": ["sh", "-c", "sleep 0.3; exec python3 fake_server.py \"$0\"", "{port}"],
                "cwd": root_dir.display().to_string(),
                "env": {},
            }
        }),
    );
    let shared: Vec<&str> = shared.iter().map(String::as_str).collect();
    let out = root.join("out");
    let run = run_harness(
        &["run", "--target", "race", "--out", path_arg(&out)]
            .into_iter()
            .chain(shared.iter().copied())
            .collect::<Vec<_>>(),
        &root,
        "run-t3",
        true,
    );
    assert!(run.status.success(), "{}", run.stdout);
    assert!(
        run.stdout.contains("1 scenarios, 0 failed"),
        "the scenario must pass on the retry: {}",
        run.stdout
    );
    let Some(first) = run.took_port else {
        panic!("the harness never announced a port: {}", run.stdout);
    };
    let retry_line = format!("01-race: port {first} was taken before the server bound it; retrying on a fresh port");
    assert!(
        run.stdout.contains(&retry_line),
        "the taken-port retry line is missing: {}",
        run.stdout
    );
    let announced = announced_ports(&run.stdout);
    assert_eq!(
        announced.len(),
        2,
        "the scenario must have run on the taken port and the retry: {}",
        run.stdout
    );
    let second = match announced.get(1) {
        Some(port) => *port,
        None => panic!("the second announcement is missing: {}", run.stdout),
    };
    assert_ne!(second, first, "the retry must be on a fresh port");
    let recorded = read_json(&out.join("01-race.json"));
    assert!(
        recorded.get("error").is_none(),
        "the scenario must pass on the retry: {recorded}"
    );
    assert_eq!(recorded["steps"][0]["status"], json!(200), "{recorded}");
}

/// (T4) A scenario whose server ALWAYS exits with the in-use text fails
/// after exactly the bound of attempts (four) with today's error kind:
/// `did_not_start` with the exit code.
#[test]
fn a_scenario_whose_server_always_refuses_the_port_fails_after_four_attempts() {
    let root_dir = scratch("port-race-t4");
    // One line per spawn: the test counts the attempts.
    let marker = root_dir.join("spawns.log");
    let _ = fs::remove_file(&marker);
    let (root, shared) = setup(
        "port-race-t4",
        "01-refused",
        &json!({
            "refuser": {
                "cmd": ["sh", "-c", format!(
                    "echo hit >> {}; echo \"OSError: [Errno 98] Address already in use\" >&2; exit 1",
                    marker.display()
                )],
                "cwd": root_dir.display().to_string(),
                "env": {},
            }
        }),
    );
    let shared: Vec<&str> = shared.iter().map(String::as_str).collect();
    let out = root.join("out");
    let run = run_harness(
        &["run", "--target", "refuser", "--out", path_arg(&out)]
            .into_iter()
            .chain(shared.iter().copied())
            .collect::<Vec<_>>(),
        &root,
        "run-t4",
        false,
    );
    assert_eq!(
        run.status.code(),
        Some(1),
        "a failed scenario must exit 1: {}",
        run.stdout
    );
    let lines = or_panic("the spawn log reads", fs::read_to_string(&marker));
    assert_eq!(
        lines.lines().count(),
        4,
        "exactly four attempts, no more and no fewer: {lines}"
    );
    let retries = run
        .stdout
        .lines()
        .filter(|line| line.ends_with("was taken before the server bound it; retrying on a fresh port"))
        .count();
    assert_eq!(retries, 3, "three retries between the four attempts: {}", run.stdout);
    assert_eq!(
        announced_ports(&run.stdout).len(),
        4,
        "four announced ports: {}",
        run.stdout
    );
    let expected = json!({"error": {"kind": "did_not_start", "exit": 1}});
    assert_eq!(read_json(&out.join("01-refused.json")), expected, "{}", run.stdout);
    assert_eq!(read_json(&out.join("01-refused.raw.json")), expected);
}
