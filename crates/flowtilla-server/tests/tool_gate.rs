//! Task TG1c: the tool compatibility gate (plan §10.2): the operator tools'
//! OWN parsing against a running Flowtilla, compared with Python Basalt's.
//!
//! The gate reads `$FLOWTILLA_TOOLS_DIR` (the integrator exports it in the
//! trial gate); unset or empty it prints the skip line and passes. Set, it
//! boots `flowtilla` the way `boot_openai_child.rs` does - the scripted fake
//! behind a `socat` forwarder, the eager load visible in `/metrics` - runs
//! `tests/tool_gate/drive.py` against its port and compares the parsed fields
//! with `tests/tool_gate/golden/flowtilla_vs_python.json`. The tool is read
//! from the tools dir at run time only; it is never vendored (the gate's
//! README: `tests/tool_gate/README.md`).
//!
//! The golden's `known_gaps` lists the fields Flowtilla is known to differ on
//! today, each with the plan item that closes it. A gap that now matches
//! fails, so the list shrinks as the items land; an unpinned golden value
//! (`null`, "needs a Python capture") is not compared.
//!
//! The rules of the run are the boot tests': no `/tmp` (every file lives under
//! `logs/tmp/tool-gate`), free ports from binding `127.0.0.1:0`, every wait
//! bounded, a signal only ever to this test's own process tree (the test
//! process is a child subreaper, `support/proc_guard.rs`, and the `Boot`'s
//! `Drop` kills and reaps that tree - no pid list, no scan by name), and
//! `socat` required - a missing one fails by name, never skips.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

#[path = "../../flowtilla-engine/tests/fake_openai/fake.rs"]
mod fake;
#[path = "support/proc_guard.rs"]
mod proc_guard;

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use fake::{load, start, Resp, Route, Step};
use proc_guard::{become_subreaper, descendants, end_tree, own_pid, REAP_WAIT};
use serde_json::{json, Value};

/// The bound of waiting for the binary to boot (`/health` 200) and of waiting
/// for it to exit after our own SIGTERM.
const BOOT_WAIT: Duration = Duration::from_secs(30);
/// The bound of the eager load becoming visible (`/metrics` says `loaded`).
const LOAD_WAIT: Duration = Duration::from_secs(30);
/// The bound of one raw socket read: no request of the gate may go quiet for
/// longer than the server's own queue beat plus the fake's answer.
const READ_WAIT: Duration = Duration::from_secs(20);

/// The repo root's `tests/tool_gate/`: the driver and the golden live beside
/// each other, outside every crate (`CARGO_MANIFEST_DIR` is the server crate).
fn gate_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/tool_gate")
}

/// The fake's fixtures live in the engine crate; `fake::fixture` would resolve
/// them under this crate's `tests/data`, which holds none of them, so the path
/// is composed here and read by `fake::load` - the boot tests' own shape.
fn engine_fixture(rel: &str) -> Resp {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../crates/flowtilla-engine/tests/data/openai_child/llama_server")
        .join(rel);
    load(&path)
}

/// The fake `/health` answers the profile's probe: first 503 (loading), then
/// 200 (ready) - the boot tests' `health_route`, unchanged. The profile
/// carries no `slots`/`metrics`/`sleep` endpoint, so `/health` is all the
/// child backend ever asks of the fake: the gate sends no request of its own.
fn health_route() -> Route {
    let loading = vec![Step::Send(engine_fixture("health_loading.resp"))];
    let ready = vec![Step::Send(engine_fixture("health_ok.resp"))];
    Route::get("/health", vec![loading, ready])
}

/// A scratch dir of the gate under `logs/tmp/` (the task rule: no `/tmp`, no
/// `/dev/null`; `logs/` is git-ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/tool-gate")
        .join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// `socat` is required for the gate: a PATH search names it, a missing one is
/// a failure, never a skip. The fake's `fixture` helper resolves against this
/// crate's `tests/data`, which holds none of the fake's fixtures, so it stays
/// referenced here and no part of the shared fake reads dead.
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
        "socat is required for the tool gate: install it (apt install socat)"
    );
    // The parts of the shared fake this gate does not drive stay referenced
    // so no part of it reads dead in this binary: the gate sends no request
    // of its own, where the boot tests drive the chat routes and read the
    // seen-request log - so the SSE steps, the reserve's POST shape, the
    // stream's late steps and the request record's shape are all kept here.
    let _ = (
        fake::fixture,
        fake::sse_steps,
        Route::post,
        Step::Stall(Duration::from_secs(0)),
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

/// A free port on loopback, taken by binding `0` (never 8000, never 8013).
fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a free loopback port");
    listener.local_addr().expect("the bound address").port()
}

/// The one-profile, one-model `--config` the binary boots on: the profile's
/// child is a loopback-only `socat` forwarder from the port the launcher hands
/// `{port}` to the fake's port, the health pair is the llama.cpp statuses, and
/// the caps are all off - the boot tests' `write_config`, unchanged, so the
/// golden's state (one loaded model, alias `m`, no requests) is the state the
/// tool parses. Paths in the file resolve against the file's dir, so `m.gguf`
/// names `<scratch>/m.gguf` (the fake never sees the path).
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
        "models": [{"model": "m.gguf", "alias": "m",
                    "backend": "openai_child", "profile": "fakechild"}],
    });
    let path = dir.join("config.json");
    let text = serde_json::to_string_pretty(&config).expect("the config is valid JSON");
    fs::write(&path, text).expect("the config file writes");
    path
}

/// The last bytes of one of the binary's log files, for every assertion
/// message: a refused start-up is visible in the test failure itself.
fn tail(path: &Path) -> String {
    let raw = fs::read(path).unwrap_or_default();
    let from = raw.len().saturating_sub(2000);
    String::from_utf8_lossy(&raw[from..]).into_owned()
}

/// The grace the stopped server's engine `socat` may take to leave this test's
/// tree (the stop ladder, plus forked forwarders closing with their
/// connections).
const SOCAT_GRACE: Duration = Duration::from_secs(20);

/// The live processes of this test's own tree: every descendant of the test
/// process ([`descendants`]) but a zombie, which has ended and only waits to
/// be reaped (`/proc/<pid>/stat` state `Z`, or `X` while it goes away).
fn live_tree() -> Vec<u32> {
    descendants(own_pid())
        .into_iter()
        .filter(|pid| {
            // Only an ended process reads as not live: its stat is gone
            // (`NotFound`) or the read raced its exit (`ESRCH`). Any other
            // read error is no answer, so it fails the test instead of hiding
            // a live process (proc_guard's `ppid_in` rule).
            match fs::read_to_string(format!("/proc/{pid}/stat")) {
                Ok(stat) => stat
                    .rfind(')')
                    .and_then(|end| stat[end + 1..].split_whitespace().next())
                    .is_some_and(|state| state != "Z" && state != "X"),
                Err(err)
                    if err.kind() == std::io::ErrorKind::NotFound
                        || err.raw_os_error() == Some(rustix::io::Errno::SRCH.raw_os_error()) =>
                {
                    false
                }
                Err(err) => panic!("/proc/{pid}/stat cannot be read: {err}"),
            }
        })
        .collect()
}

/// The end-of-test orphan check: once the server has stopped and the fake
/// ended, no live process is left in this test's own tree within
/// [`SOCAT_GRACE`]. The test process is a child subreaper ([`Boot::start`]),
/// so an engine the server failed to end is still ours to see here, whatever
/// its parent was; nothing outside our tree is looked at.
fn assert_tree_ended() {
    let deadline = Instant::now() + SOCAT_GRACE;
    let left = loop {
        let left = live_tree();
        if left.is_empty() || Instant::now() >= deadline {
            break left;
        }
        std::thread::sleep(Duration::from_millis(200));
    };
    assert!(
        left.is_empty(),
        "processes {left:?} of this test's own tree are still alive {} s after the server stopped",
        SOCAT_GRACE.as_secs()
    );
}

/// The started binary: the child we own, its port and its two log files. Its
/// `Drop` is the last guard: it kills and reaps this test's whole process tree
/// (`proc_guard::end_tree`), so a red test still leaks no process and never
/// touches another test's.
struct Boot {
    child: Child,
    port: u16,
    out_log: PathBuf,
    err_log: PathBuf,
}

impl Boot {
    /// Spawn the built `flowtilla` on a free loopback port over this test's
    /// config, with `XDG_CACHE_HOME` and `RUST_LOG` set and both streams
    /// redirected into files in the scratch dir.
    fn start(dir: &Path, fake_port: u16) -> Self {
        // Before the spawn: every process the server starts, and every orphan
        // of one, stays in this test's own tree for `Drop`'s `end_tree`.
        become_subreaper();
        let config = write_config(dir, fake_port);
        let port = free_port();
        let cache = dir.join("cache");
        fs::create_dir_all(&cache).expect("the cache dir creates");
        let out_log = dir.join("flowtilla.out.log");
        let err_log = dir.join("flowtilla.err.log");
        let out = fs::File::create(&out_log).expect("the stdout log opens");
        let err = fs::File::create(&err_log).expect("the stderr log opens");
        let child = Command::new(env!("CARGO_BIN_EXE_flowtilla"))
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
            .spawn()
            .expect("the flowtilla binary spawns");
        Self {
            child,
            port,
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
        // The whole tree of THIS test process, whatever state the server is
        // in: nextest runs each test in its own process, and the Boot's start
        // made it a child subreaper, so the server, its engine socat and every
        // orphan of theirs are in it. `end_tree` SIGKILLs and reaps it until
        // none is left - no recorded list, no scan by name, and nothing
        // outside our own tree is ever signalled (ds-tg1c MEDIUM) - and a tree
        // it cannot end within `REAP_WAIT` fails the test.
        end_tree(REAP_WAIT);
        // `end_tree` reaped our child as well; this only settles std's handle.
        let _ = self.child.try_wait();
    }
}

/// One hand-written HTTP/1.1 GET with `Connection: close`: the server crate's
/// dev-dependencies hold no HTTP client and none is added (the driver below
/// is the only client, and it is Python's).
fn get_request(path: &str) -> Vec<u8> {
    format!(
        "GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nUser-Agent: tg1c-tool-gate\r\n\
         Accept: */*\r\nConnection: close\r\n\r\n"
    )
    .into_bytes()
}

/// Send `req` on a fresh socket and read the answer until EOF or the per-read
/// [`READ_WAIT`] ends it. A refused connect is an empty answer, not a panic:
/// the health poll starts before the binary has bound its port.
fn answer(port: u16, req: &[u8]) -> Vec<u8> {
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    let Ok(mut socket) = TcpStream::connect_timeout(&addr, READ_WAIT) else {
        return Vec::new();
    };
    socket.set_read_timeout(Some(READ_WAIT)).expect("the read bound stands");
    socket
        .set_write_timeout(Some(READ_WAIT))
        .expect("the write bound stands");
    socket.write_all(req).expect("the request is written");
    let mut data: Vec<u8> = Vec::new();
    let mut buf = [0_u8; 8192];
    loop {
        match socket.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => data.extend_from_slice(&buf[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock || e.kind() == std::io::ErrorKind::TimedOut => {
                break;
            }
            Err(e) => panic!("the answer reads: {e}"),
        }
    }
    data
}

/// The status code of an answer's status line.
fn status_of(answer: &[u8]) -> Option<u16> {
    let first_line = String::from_utf8_lossy(answer).lines().next()?.to_owned();
    let mut words = first_line.split(' ');
    let version = words.next()?;
    version.starts_with("HTTP/").then(|| words.next()?.parse().ok())?
}

/// The bytes after the header block.
fn payload_of(answer: &[u8]) -> Vec<u8> {
    match answer.windows(4).position(|window| window == b"\r\n\r\n") {
        Some(n) => answer[n + 4..].to_vec(),
        None => Vec::new(),
    }
}

/// Poll `GET /health` until it answers 200: the server only leaves the
/// start-up 503 once its registration has shown a model - here the eager load
/// having run. A binary that died is said so with its log tails.
fn wait_health(boot: &mut Boot) {
    let deadline = Instant::now() + BOOT_WAIT;
    loop {
        let exited = boot.child.try_wait().expect("try_wait the flowtilla child");
        assert!(
            exited.is_none(),
            "flowtilla exited with {exited:?} before /health was 200: {}",
            boot.tails()
        );
        let status = status_of(&answer(boot.port, &get_request("/health")));
        if status == Some(200) {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "GET /health never answered 200 within {} s (last: {status:?}): {}",
            BOOT_WAIT.as_secs(),
            boot.tails()
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// Poll `GET /metrics` until the model's row reads `loaded` (the core's
/// `model_statuses` figure, rule R5.6): the eager load has finished, and the
/// golden's state (one loaded model, no requests) is the state the tool
/// parses.
fn wait_loaded(boot: &mut Boot) {
    let deadline = Instant::now() + LOAD_WAIT;
    loop {
        let exited = boot.child.try_wait().expect("try_wait the flowtilla child");
        assert!(
            exited.is_none(),
            "flowtilla exited with {exited:?} before the model loaded: {}",
            boot.tails()
        );
        let body = answer(boot.port, &get_request("/metrics"));
        if payload_of(&body)
            .windows(b"\"loaded\"".len())
            .any(|w| w == b"\"loaded\"")
        {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "GET /metrics never showed the model loaded within {} s (last body: {}): {}",
            LOAD_WAIT.as_secs(),
            String::from_utf8_lossy(&payload_of(&body)),
            boot.tails()
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// The test's own SIGTERM to the flowtilla child it still owns (never reaped:
/// the pid can only be ours), then the bounded wait for its exit.
fn stop_and_wait(boot: &mut Boot) -> ExitStatus {
    let pid = boot.child.id();
    if let Some(status) = boot.child.try_wait().expect("try_wait the flowtilla child") {
        return status;
    }
    Command::new("kill")
        .args(["-TERM", &pid.to_string()])
        .status()
        .expect("kill TERM on our own child");
    let deadline = Instant::now() + BOOT_WAIT;
    loop {
        if let Some(status) = boot.child.try_wait().expect("try_wait the flowtilla child") {
            return status;
        }
        assert!(
            Instant::now() < deadline,
            "flowtilla did not exit within {} s of our SIGTERM: {}",
            BOOT_WAIT.as_secs(),
            boot.tails()
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// The comparison rule: two integers compare exactly (ds-tg1c LOW 2: through
/// `f64` two counters above 2^53 that differ would read as equal); any other
/// pair of numbers compares by value (Python's `0` and `0.0` are the same
/// figure to the tool's parsers - the bits comparison keeps the lint-clean, no
/// float `-`); objects key by key, arrays element by element; everything else
/// is Rust's own equality.
fn values_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => {
            if let (Some(p), Some(q)) = (x.as_i64(), y.as_i64()) {
                p == q
            } else if let (Some(p), Some(q)) = (x.as_u64(), y.as_u64()) {
                p == q
            } else {
                x.as_f64().map(f64::to_bits) == y.as_f64().map(f64::to_bits)
            }
        }
        (Value::Array(xs), Value::Array(ys)) => {
            xs.len() == ys.len() && xs.iter().zip(ys).all(|(x, y)| values_equal(x, y))
        }
        (Value::Object(xs), Value::Object(ys)) => {
            xs.len() == ys.len() && xs.iter().all(|(k, v)| ys.get(k).is_some_and(|w| values_equal(v, w)))
        }
        _ => a == b,
    }
}

/// The `{"error": "<type>: <msg>"}` the driver records for a field that
/// raised; `None` for any other value (a parsed field is never this shape:
/// the tool's four parsers yield a string, a pair, a card map or a counter
/// map, and the driver's `info` yields `model`/`ctx`).
fn error_of(value: &Value) -> Option<&str> {
    value
        .as_object()
        .filter(|fields| fields.len() == 1)
        .and_then(|fields| fields.get("error"))
        .and_then(Value::as_str)
}

/// One field's comparison, with the golden's `known_gaps` rules: a gap that
/// now matches fails, so the list shrinks as the closing items land; an
/// unpinned golden value (`null`, "needs a Python capture") is not compared;
/// and a difference outside `known_gaps` fails. Every line names the field
/// and both values.
fn check(
    failures: &mut Vec<String>,
    gaps: &BTreeMap<&str, &Value>,
    path: &str,
    got: &Value,
    want: &Value,
    err: Option<&str>,
) {
    if let Some(gap) = gaps.get(path) {
        let closes = gap.get("closes").and_then(Value::as_str).unwrap_or("an unplanned item");
        if want.is_null() {
            println!("skip   {path}: the golden pins no Python value (needs a Python capture; closes: {closes})");
        } else if let Some(msg) = err {
            println!("gap    {path}: the driver recorded an error ({msg}); python={want} (closes: {closes})");
        } else if values_equal(got, want) {
            failures.push(format!(
                "known_gaps field {path} now matches (python={want}, flowtilla={got}): \
                 the item that closes it ({closes}) has landed - shrink known_gaps"
            ));
        } else {
            println!("gap    {path}: flowtilla={got}, python={want} (closes: {closes})");
        }
        return;
    }
    if let Some(msg) = err {
        failures.push(format!("driver error at {path}: {msg}"));
    } else if values_equal(got, want) {
        println!("match  {path}: {got}");
    } else {
        failures.push(format!(
            "field {path} differs and is not in known_gaps: flowtilla={got}, python={want}"
        ));
    }
}

/// The gate: boot Flowtilla over the fake, run the tools' own parsing against
/// it, and compare every parsed field with Python Basalt's golden.
#[test]
fn tool_gate() {
    let tools_dir = match std::env::var("FLOWTILLA_TOOLS_DIR") {
        Ok(dir) if !dir.trim().is_empty() => PathBuf::from(dir),
        _ => {
            println!("skipped: FLOWTILLA_TOOLS_DIR is not set");
            return;
        }
    };
    require_socat();
    let started = Instant::now();
    let dir = scratch("tool_gate");
    let fake = start(vec![health_route()]);
    let mut boot = Boot::start(&dir, fake.port);
    wait_health(&mut boot);
    wait_loaded(&mut boot);
    println!(
        "flowtilla is up on port {} (booted in {:?})",
        boot.port,
        started.elapsed()
    );

    // The driver: the tool's own parsing, run with `python3 -I` against the
    // port; the tool file is read from the tools dir, never copied.
    let driver = gate_dir().join("drive.py");
    let driver_out = Command::new("python3")
        .arg("-I")
        .arg(&driver)
        .arg("--tools-dir")
        .arg(&tools_dir)
        .arg("--port")
        .arg(boot.port.to_string())
        .current_dir(&dir)
        .output()
        .expect("python3 runs the tool gate driver");
    let stdout = String::from_utf8_lossy(&driver_out.stdout).into_owned();
    assert!(
        driver_out.status.success(),
        "drive.py exited with {:?}, not 0:\nstdout:\n{stdout}\nstderr:\n{}",
        driver_out.status,
        String::from_utf8_lossy(&driver_out.stderr)
    );
    let got: Value = serde_json::from_str(&stdout)
        .unwrap_or_else(|e| panic!("drive.py's answer is not one JSON object ({e}):\n{stdout}"));
    println!("the tools parsed:\n{stdout}");

    // The golden: Python Basalt's parsed values for the same state, with the
    // known gaps each carrying the plan item that closes it.
    let golden_path = gate_dir().join("golden/flowtilla_vs_python.json");
    let golden: Value = serde_json::from_str(&fs::read_to_string(&golden_path).expect("the golden file reads"))
        .unwrap_or_else(|e| panic!("{} is not valid JSON: {e}", golden_path.display()));
    let fields = golden
        .get("fields")
        .and_then(Value::as_object)
        .expect("the golden holds a fields object");
    let gaps: BTreeMap<&str, &Value> = golden
        .get("known_gaps")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|gap| gap.get("field").and_then(Value::as_str).map(|f| (f, gap)))
        .collect();
    assert!(!gaps.is_empty(), "the golden's known_gaps is empty or malformed");

    let null = Value::Null;
    let info = got.get("info").unwrap_or(&null);
    let mut failures: Vec<String> = Vec::new();
    check(
        &mut failures,
        &gaps,
        "engine",
        got.get("engine").unwrap_or(&null),
        &fields["engine"],
        error_of(got.get("engine").unwrap_or(&null)),
    );
    check(
        &mut failures,
        &gaps,
        "info.model",
        info.get("model").unwrap_or(&null),
        &fields["info"]["model"],
        error_of(info),
    );
    check(
        &mut failures,
        &gaps,
        "info.ctx",
        info.get("ctx").unwrap_or(&null),
        &fields["info"]["ctx"],
        error_of(info),
    );
    check(
        &mut failures,
        &gaps,
        "cards",
        got.get("cards").unwrap_or(&null),
        &fields["cards"],
        error_of(got.get("cards").unwrap_or(&null)),
    );
    check(
        &mut failures,
        &gaps,
        "counters",
        got.get("counters").unwrap_or(&null),
        &fields["counters"],
        error_of(got.get("counters").unwrap_or(&null)),
    );

    // The end: our own SIGTERM to the child we own, the clean exit, then the
    // fake ends and no live process is left in this test's own tree.
    let status = stop_and_wait(&mut boot);
    assert!(
        status.success(),
        "flowtilla ended by our SIGTERM with {status}, not success: {}",
        boot.tails()
    );
    fake.kill();
    drop(fake);
    assert_tree_ended();

    assert!(
        failures.is_empty(),
        "the tool gate found {} difference(s) not allowed by known_gaps:\n{}",
        failures.len(),
        failures.join("\n")
    );
    println!(
        "the tool gate passed: every field matches or stands in known_gaps ({:?})",
        started.elapsed()
    );
}

/// ds-tg1c LOW 2: two integers compare exactly, so counters above 2^53 that
/// differ never read as a match; an integer and a float still compare by
/// value, as the tool's parsers read Python's `0` and `0.0` alike.
#[test]
fn numbers_compare_exactly_and_ints_equal_floats_by_value() {
    assert!(
        !values_equal(&json!(9_007_199_254_740_993_u64), &json!(9_007_199_254_740_992_u64)),
        "two different integers above 2^53 read as equal"
    );
    assert!(
        !values_equal(&json!(-9_007_199_254_740_993_i64), &json!(-9_007_199_254_740_992_i64)),
        "two different negative integers below -2^53 read as equal"
    );
    assert!(
        values_equal(&json!(0), &json!(0.0)),
        "0 and 0.0 are one figure to the tool"
    );
    assert!(values_equal(&json!(7), &json!(7)), "an integer equals itself");
}
