//! TM13 (lane F), layer 2: a LIVE `/metrics` capture of the real Python
//! reference against a LIVE Flowtilla, parsed by `llm-stats`' own code and
//! diffed field by field.
//!
//! Layer 1 (`tool_gate_telemetry.rs`) diffs fixtures Python already produced.
//! Layer 2 runs two LIVE servers and captures what each actually answers on
//! `/metrics`, in the deterministic state the corpus and the tool gate pin (one
//! loaded model, alias `m`, no requests):
//!
//!   * Flowtilla is booted here the way `tool_gate.rs` boots it - the real
//!     binary over the scripted fake behind a `socat` forwarder, one eager model,
//!     alias `m`, no requests;
//!   * the Python reference is started by `tests/tool_gate_telemetry/drive_live.py`
//!     the way `tools/live_routes_fixtures.py` starts one - a `ProcessEngine`
//!     over `conformance/fake-engine/fake_batch.py` behind a patched
//!     `subprocess.Popen`, a real `Service`, `serve(svc, port=0)`.
//!
//! The driver reads both `/metrics` bodies over real HTTP, parses each with
//! `llm-stats`' own functions over the five families (counters, records, load,
//! live, engine) and diffs them with the type-aware `eq` imported from the
//! layer-1 driver, and writes one JSON verdict. This test reads that verdict and
//! fails on any diff its `known_gaps` does not name: the host and harness
//! differences the two servers cannot share (the card numbers and the hardware
//! figures of the machine each runs on, the engine facts each fake reports, the
//! console and conversation figures the registry lacks) are named there, each
//! with the item that closes it - never a silent pass.
//!
//! `$BASALT_REF` or `$FLOWTILLA_TOOLS_DIR` unset: the test prints the standard
//! skip line and passes, as `tool_gate.rs` does. It never runs by default.
//!
//! Linux only: the boot rig's tree guard reads `/proc`, and `socat` is required.

#![cfg(target_os = "linux")]

#[path = "support/boot_port.rs"]
mod boot_port;
#[path = "../../flowtilla-engine/tests/fake_openai/fake.rs"]
mod fake;

use std::fs;
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use fake::{load, sse_steps, start, Resp, Route, Step};
use serde_json::{json, Value};

/// The whole test's budget, from the boot to the end of its teardown: one
/// deadline under nextest's 120 s, so the `Boot`'s drop always runs.
const TEST_BUDGET: Duration = Duration::from_secs(100);
/// The bound of the server's `/health` reaching 200 and of the model showing
/// loaded.
const BOOT_WAIT: Duration = Duration::from_secs(30);
/// The finished requests the driver puts through both servers before the second
/// capture, so counters and records are non-zero on both sides.
const REQUESTS: u32 = 2;
/// The standard skip lines (the Q13 rule, as `tool_gate.rs`'s): printed, never
/// a silent pass.
const SKIP_TOOLS: &str = "skipped: FLOWTILLA_TOOLS_DIR is not set";
const SKIP_REF: &str = "skipped: BASALT_REF is not set";
/// The model alias both servers carry, matching the corpus and the tool gate.
const MODEL: &str = "m";

/// A `Result` or a `panic!` naming `what`: the workspace denies
/// `clippy::unwrap_used` and `clippy::expect_used`, and this file carries no
/// `#[allow]`, so every fallible step goes through here and says what failed.
fn settled<T>(result: Result<T, impl std::fmt::Display>, what: &str) -> T {
    match result {
        Ok(value) => value,
        Err(err) => panic!("{what}: {err}"),
    }
}

/// The repo root, from this crate's manifest (`CARGO_MANIFEST_DIR` is the
/// server crate).
fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The fake's fixture files live in the engine crate; the path is composed here
/// and read by `fake::load`, the boot tests' own shape.
fn engine_fixture(rel: &str) -> Resp {
    let path = repo_root()
        .join("crates/flowtilla-engine/tests/data/openai_child/llama_server")
        .join(rel);
    load(&path)
}

/// The fake `/health` answers the profile's probe: first 503 (loading), then
/// 200 (ready) - the boot tests' `health_route`, unchanged.
fn health_route() -> Route {
    let loading = vec![Step::Send(engine_fixture("health_loading.resp"))];
    let ready = vec![Step::Send(engine_fixture("health_ok.resp"))];
    Route::get("/health", vec![loading, ready])
}

/// A scratch dir of this test under `logs/tmp/` (the task rule: no `/tmp`;
/// `logs/` is git-ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = repo_root().join("logs/tmp/tm13-live").join(name);
    let _ = fs::remove_dir_all(&dir);
    settled(fs::create_dir_all(&dir), "the scratch dir creates under logs/tmp");
    dir
}

/// `socat` is required for the boot rig: a PATH search names it, a missing one
/// is a failure, never a skip (as `tool_gate.rs`'s `require_socat`). The shared
/// fake's unused streaming half stays referenced so no part reads dead.
fn require_socat() {
    let found = std::env::var_os("PATH")
        .into_iter()
        .flat_map(|path| std::env::split_paths(&path).collect::<Vec<_>>())
        .map(|dir| dir.join("socat"))
        .any(|candidate| {
            fs::metadata(&candidate).is_ok_and(|meta| meta.is_file() && meta.permissions().mode() & 0o111 != 0)
        });
    assert!(
        found,
        "socat is required for the live telemetry gate: install it (apt install socat)"
    );
    // The shared fake is copied whole into this test binary and this file
    // scripts none of its streaming half, so the parts it does not reach are
    // referenced here and no part of the fake reads dead - the reason
    // `tool_gate.rs`'s `require_socat` keeps them alive the same way.
    let _ = (
        fake::fixture,
        fake::sse_steps,
        Route::post,
        Step::Stall(Duration::ZERO),
        Step::Close,
        fake::Fake::requests,
    );
    let seen = fake::Seen {
        method: String::new(),
        path: String::new(),
        query: String::new(),
        headers: Vec::new(),
        body: Vec::new(),
    };
    let _ = (seen.method, seen.path, seen.query, seen.headers, seen.body);
}

/// The one-profile, one-model `--config` the binary boots on: the profile's
/// child is a loopback-only `socat` forwarder from the port the launcher hands
/// `{port}` to the fake's port, and the health pair is the llama.cpp statuses.
/// The model carries the alias `m`, so the state matches the corpus and the tool
/// gate (one loaded model, alias `m`, no requests).
fn write_config(dir: &Path, fake_port: u16) -> PathBuf {
    let config = json!({
        "version": 2,
        "server": {},
        "engine": {},
        "profiles": [{
            "name": "fakechild",
            "argv": ["socat",
                     "TCP-LISTEN:{port},bind=127.0.0.1,reuseaddr,fork",
                     format!("TCP:127.0.0.1:{fake_port}")],
            "env": [],
            "health": {"path": "/health", "loading_status": [503], "ready_status": 200},
            "stop": "signals",
            "caps": {"tools": false, "grammar": false, "logprobs": false,
                     "vision": false, "prompt_cache": false, "multi_card": "one"},
        }],
        "models": [{"model": "m.gguf", "alias": MODEL,
                    "backend": "openai_child", "profile": "fakechild"}],
    });
    let path = dir.join("config.json");
    let text = settled(serde_json::to_string_pretty(&config), "the config is valid JSON");
    settled(fs::write(&path, text), "the config file writes");
    path
}

/// The last bytes of one of the binary's log files, for every assertion message.
fn tail(path: &Path) -> String {
    let raw = fs::read(path).unwrap_or_default();
    let from = raw.len().saturating_sub(2000);
    String::from_utf8_lossy(&raw[from..]).into_owned()
}

/// The pids whose parent is `pid`, read from `/proc` (the processes our child
/// spawns are ours to end; nobody else's is ever signalled).
fn children_of(pid: u32) -> Vec<u32> {
    let mut kids = Vec::new();
    let Ok(entries) = fs::read_dir("/proc") else {
        return kids;
    };
    for entry in entries.flatten() {
        let Ok(candidate) = entry.file_name().to_string_lossy().parse::<u32>() else {
            continue;
        };
        if ppid_of(candidate) == Some(pid) {
            kids.push(candidate);
        }
    }
    kids
}

/// The parent pid of `pid` from its `/proc` stat line (the field after the
/// state, behind the comm's closing parenthesis).
fn ppid_of(pid: u32) -> Option<u32> {
    let stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let after_comm = &stat[stat.rfind(')')? + 1..];
    let mut fields = after_comm.split_whitespace();
    let _state = fields.next()?;
    fields.next()?.parse().ok()
}

/// True when `/proc/<pid>/cmdline` names `socat`.
fn is_socat(pid: u32) -> bool {
    fs::read(format!("/proc/{pid}/cmdline")).is_ok_and(|raw| {
        raw.split(|b| *b == 0)
            .next()
            .is_some_and(|word| word.ends_with(b"socat"))
    })
}

/// Every live `socat` forwarding to `fake_port`: its argv carries the fake's
/// port, which this test run alone knows - so a match is always this test's own
/// child or a child it failed to end.
fn socats_forwarding(fake_port: u16) -> Vec<u32> {
    let needle = format!("TCP:127.0.0.1:{fake_port}");
    let mut found = Vec::new();
    let Ok(entries) = fs::read_dir("/proc") else {
        return found;
    };
    for entry in entries.flatten() {
        let Ok(pid) = entry.file_name().to_string_lossy().parse::<u32>() else {
            continue;
        };
        if let Ok(raw) = fs::read(format!("/proc/{pid}/cmdline")) {
            let text = String::from_utf8_lossy(&raw);
            if text.contains(&needle) && text.contains("socat") {
                found.push(pid);
            }
        }
    }
    found
}

/// The started binary: the child this test owns, its port, the fake's port and
/// its two log files. Its `Drop` is the last guard: the server's `socat`
/// forwarders and the server itself are ended (SIGKILL on the pids read from our
/// own child's process tree and on every stray forwarding to this test's fake
/// port), so a red test still leaks no process. The Python driver and the
/// reference it starts are the driver's to end - the driver stops the reference
/// in its own `finally` before it exits.
struct Boot {
    child: Child,
    port: u16,
    fake_port: u16,
    out_log: PathBuf,
    err_log: PathBuf,
}

impl Boot {
    /// Spawn the built `flowtilla` on a free loopback port over this test's
    /// config, with `XDG_CACHE_HOME` and `RUST_LOG` set and both streams
    /// redirected into files in the scratch dir.
    fn start(dir: &Path, fake_port: u16) -> Self {
        let config = write_config(dir, fake_port);
        let cache = dir.join("cache");
        settled(fs::create_dir_all(&cache), "the cache dir creates");
        let out_log = dir.join("flowtilla.out.log");
        let err_log = dir.join("flowtilla.err.log");
        let (child, port) = boot_port::spawn_on_fresh_port(
            |port| {
                let out = settled(fs::File::create(&out_log), "the stdout log opens");
                let err = settled(fs::File::create(&err_log), "the stderr log opens");
                let child = settled(
                    Command::new(env!("CARGO_BIN_EXE_flowtilla"))
                        .arg("--config")
                        .arg(&config)
                        .arg("--host")
                        .arg("127.0.0.1")
                        .arg("--port")
                        .arg(port.to_string())
                        .current_dir(dir)
                        .env("XDG_CACHE_HOME", &cache)
                        .env("RUST_LOG", "info")
                        .stdout(Stdio::from(out))
                        .stderr(Stdio::from(err))
                        .spawn(),
                    "the flowtilla binary spawns",
                );
                boot_port::Spawned {
                    child,
                    err_log: err_log.clone(),
                }
            },
            boot_port::fresh_ports(),
        );
        Self {
            child,
            port,
            fake_port,
            out_log,
            err_log,
        }
    }

    /// The tails of both logs, for an assertion message.
    fn tails(&self) -> String {
        format!(
            "stdout tail:\n{}\nstderr tail:\n{}",
            tail(&self.out_log),
            tail(&self.err_log)
        )
    }
}

impl Drop for Boot {
    fn drop(&mut self) {
        let pid = self.child.id();
        for kid in children_of(pid) {
            if is_socat(kid) {
                let _ = Command::new("kill").args(["-9", &kid.to_string()]).status();
            }
        }
        for stray in socats_forwarding(self.fake_port) {
            let _ = Command::new("kill").args(["-9", &stray.to_string()]).status();
        }
        let running = self.child.try_wait().ok().flatten().is_none();
        if running {
            let _ = Command::new("kill").args(["-9", &pid.to_string()]).status();
        }
        let _ = self.child.wait();
    }
}

/// Poll `GET /metrics` until the model's row reads `loaded` (the eager load has
/// finished), the tool gate's `wait_loaded`, over a raw socket (this crate's
/// dev-dependencies hold no HTTP client).
fn wait_loaded(boot: &mut Boot, deadline: Instant) {
    loop {
        let exited = settled(boot.child.try_wait(), "try_wait the flowtilla child");
        if let Some(status) = exited {
            panic!(
                "flowtilla exited with {status} before the model loaded: {}",
                boot.tails()
            );
        }
        let body = raw_get(boot.port, "/metrics", deadline);
        if body.windows(8).any(|w| w == b"\"loaded\"") {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "GET /metrics never showed the model loaded within {} s: {}",
            BOOT_WAIT.as_secs(),
            boot.tails()
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// One raw HTTP/1.1 GET of `path` on `port`, read until EOF or the deadline,
/// bounded like the tool gate's `answer`: a refused connect or an expired
/// deadline is an empty answer, not a panic.
fn raw_get(port: u16, path: &str, deadline: Instant) -> Vec<u8> {
    use std::io::{Read, Write};
    use std::net::TcpStream;
    // The shortest bound one socket call may take: a sub-millisecond deadline is
    // expired, never a zero timeval (which on Linux means no timeout).
    let min_bound = Duration::from_millis(1);
    let left = || {
        let d = deadline.saturating_duration_since(Instant::now());
        (d >= min_bound).then_some(d)
    };
    let Some(bound) = left() else {
        return Vec::new();
    };
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    let Ok(mut socket) = TcpStream::connect_timeout(&addr, bound) else {
        return Vec::new();
    };
    let req = format!(
        "GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nUser-Agent: tm13-live\r\n\
         Accept: */*\r\nConnection: close\r\n\r\n"
    );
    if socket.write_all(req.as_bytes()).is_err() {
        return Vec::new();
    }
    let mut data: Vec<u8> = Vec::new();
    let mut buf = [0_u8; 8192];
    while let Some(bound) = left() {
        if socket.set_read_timeout(Some(bound)).is_err() {
            break;
        }
        match socket.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => data.extend_from_slice(&buf[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock || e.kind() == std::io::ErrorKind::TimedOut => break,
            Err(e) => panic!("the answer reads: {e}"),
        }
    }
    data
}

/// Run the live driver bounded, as `tool_gate.rs` does: its streams go to files
/// (no pipe can fill), the child is polled against `within`, and on the deadline
/// it is killed and reaped and the test fails naming the bound.
fn run_driver(
    basalt_ref: &Path,
    tools_dir: &Path,
    dir: &Path,
    port: u16,
    requests: u32,
    within: Duration,
) -> (ExitStatus, String, String) {
    let driver = repo_root().join("tests/tool_gate_telemetry/drive_live.py");
    let python = basalt_ref.join(".venv/bin/python");
    let out_path = dir.join("driver.out");
    let err_path = dir.join("driver.err");
    let verdict_path = dir.join("verdict.json");
    let scratch_dir = dir.join("captures");
    let out = settled(fs::File::create(&out_path), "the driver's stdout file opens");
    let err = settled(fs::File::create(&err_path), "the driver's stderr file opens");
    let mut cmd = Command::new(&python);
    cmd.arg("-I")
        .arg(&driver)
        .arg("--tools-dir")
        .arg(tools_dir)
        .arg("--flowtilla-port")
        .arg(port.to_string())
        .arg("--requests")
        .arg(requests.to_string())
        .arg("--scratch")
        .arg(&scratch_dir)
        .arg("--out")
        .arg(&verdict_path)
        .current_dir(repo_root())
        .stdout(Stdio::from(out))
        .stderr(Stdio::from(err));
    let mut child = settled(cmd.spawn(), "the reference's python runs the live driver");
    let deadline = Instant::now() + within;
    let status = loop {
        let waited = settled(child.try_wait(), "try_wait the driver");
        if let Some(status) = waited {
            break status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!(
                "drive_live.py did not finish within {} s and was killed: stderr:\n{}",
                within.as_secs(),
                fs::read_to_string(&err_path).unwrap_or_default()
            );
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    (
        status,
        fs::read_to_string(&out_path).unwrap_or_default(),
        fs::read_to_string(&err_path).unwrap_or_default(),
    )
}

/// The verdict the driver writes: one JSON object with the per-state diffs and
/// errors. A missing file or a malformed object is a harness error naming it.
fn verdict_of(dir: &Path) -> Value {
    let path = dir.join("verdict.json");
    let text = settled(fs::read_to_string(&path), "the verdict file reads");
    settled(serde_json::from_str(&text), "the verdict is one JSON object")
}

/// One diff entry as a line naming state, model, family and field, with both
/// values; a malformed entry is reported whole.
fn diff_line(diff: &Value) -> String {
    let field = |key: &str| diff.get(key).and_then(Value::as_str).map(str::to_string);
    let show = |key: &str| diff.get(key).map_or_else(String::new, Value::to_string);
    match (field("case"), field("model"), field("family"), field("field")) {
        (Some(case), Some(model), Some(family), Some(field)) => format!(
            "{case}: {model}: {family}.{field}: python {p}, flowtilla {f}",
            p = show("python"),
            f = show("flowtilla")
        ),
        _ => format!("a malformed diff entry: {diff:?}"),
    }
}

/// The known gaps: each names a `(state, family, field)` the two live servers
/// cannot share, with the item that closes it. Loaded from the JSON file beside
/// the driver; a malformed entry is a harness error naming it.
fn known_gaps() -> Vec<(String, String, String, String)> {
    let path = repo_root().join("tests/tool_gate_telemetry/live_gaps.json");
    let text = settled(fs::read_to_string(&path), "the live gaps file reads");
    let value: Value = settled(serde_json::from_str(&text), "the live gaps file is one JSON object");
    let entries = value
        .get("gaps")
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("the live gaps file carries a gaps list"));
    entries
        .iter()
        .map(|gap| {
            let text = |key: &str| {
                gap.get(key)
                    .and_then(Value::as_str)
                    .unwrap_or_else(|| panic!("a known_gaps entry has no string {key}: {gap}"))
                    .to_string()
            };
            (text("state"), text("family"), text("field"), text("closes"))
        })
        .collect()
}

/// The opt-in gate: boot Flowtilla, run the live driver (which boots the Python
/// reference, captures both `/metrics`, parses and diffs them), and fail on any
/// diff the `known_gaps` do not name.
#[test]
fn live_python_and_flowtilla_metrics_agree() {
    let tools_dir = match std::env::var("FLOWTILLA_TOOLS_DIR") {
        Ok(dir) if !dir.trim().is_empty() => PathBuf::from(dir),
        _ => {
            println!("{SKIP_TOOLS}");
            return;
        }
    };
    let basalt_ref = match std::env::var("BASALT_REF") {
        Ok(ref_dir) if !ref_dir.trim().is_empty() => PathBuf::from(ref_dir),
        _ => {
            println!("{SKIP_REF}");
            return;
        }
    };
    let python = basalt_ref.join(".venv/bin/python");
    assert!(
        python.is_file(),
        "BASALT_REF={basalt_ref:?} has no .venv/bin/python: point it at the reference checkout"
    );
    require_socat();
    let started = Instant::now();
    let deadline = started + TEST_BUDGET;
    let dir = scratch("live");
    // The fake serves the health pair for the eager load and one chat route, so
    // the driver can finish a request on Flowtilla too (the after-requests state).
    let chat = sse_steps(&engine_fixture("chat_stream_ok.sse"));
    let fake = start(vec![health_route(), Route::post("/v1/chat/completions", vec![chat])]);
    let mut boot = Boot::start(&dir, fake.port);
    wait_loaded(&mut boot, started + BOOT_WAIT);
    println!(
        "flowtilla is up on port {} (booted in {:?})",
        boot.port,
        started.elapsed()
    );

    let within = deadline.saturating_duration_since(Instant::now());
    let (status, stdout, stderr) = run_driver(&basalt_ref, &tools_dir, &dir, boot.port, REQUESTS, within);
    assert!(
        status.success(),
        "drive_live.py exited with {status:?}, not 0:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    let verdict = verdict_of(&dir);
    println!("the driver answered:\n{stdout}");

    let gaps = known_gaps();
    let captured = verdict
        .get("states")
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("the verdict carries a states list"));
    assert!(!captured.is_empty(), "the driver compared no state");
    let mut failures: Vec<String> = Vec::new();
    let mut named: Vec<String> = Vec::new();
    for state in captured {
        let state_name = state.get("state").and_then(Value::as_str).unwrap_or("?");
        for error in state
            .get("errors")
            .and_then(Value::as_array)
            .map_or(&[][..], Vec::as_slice)
        {
            failures.push(format!("driver error in {state_name}: {error}"));
        }
        for diff in state
            .get("diffs")
            .and_then(Value::as_array)
            .map_or(&[][..], Vec::as_slice)
        {
            let family = diff.get("family").and_then(Value::as_str).unwrap_or("");
            let field = diff.get("field").and_then(Value::as_str).unwrap_or("");
            let hit = gaps
                .iter()
                .any(|(g_state, g_family, g_field, _)| g_state == state_name && g_family == family && g_field == field);
            if hit {
                named.push(diff_line(diff));
            } else {
                failures.push(diff_line(diff));
            }
        }
    }
    for line in &named {
        println!("named host gap: {line}");
    }
    if !failures.is_empty() {
        eprintln!(
            "the live telemetry gate found {} difference(s) not allowed by known_gaps:\n{}",
            failures.len(),
            failures.join("\n")
        );
    }
    assert!(
        failures.is_empty(),
        "the live telemetry gate found {} difference(s) not allowed by known_gaps:\n{}",
        failures.len(),
        failures.join("\n")
    );
    println!(
        "the live telemetry gate passed: {} named host gap(s), no other difference ({:?})",
        named.len(),
        started.elapsed()
    );
}
