//! TM10b-2b-1 (lane F): the four live routes in the STARTED `flowtilla`
//! binary - the merge rule's proof that a server-reachable feature is shown
//! working in the running server, through what the running server exposes, by
//! a test that fails when the feature is reachable only from tests.
//!
//! `live_routes_tm10b2b.rs` drives the routes in process, so it is green on a
//! tree whose `main.rs` never mounts them. These tests boot the built binary
//! (`env!("CARGO_BIN_EXE_flowtilla")`) and read the RUNNING process over HTTP:
//! `main.rs` builds the log ring, mounts `logs::router` and `monitor::router`
//! through `routes::app`, and tails each model's engine log, so a binary that
//! never mounts them answers 404 on all four paths.
//!
//! Python: `basalt @ 0db0a4faa serve/handler.py` 505-513 and 543-548,
//! `serve/api/logs.py`, `serve/monitor.py` 325-341, `serve/server.py`
//! 481-485 (the engine-log tail) and 608-611 (the `"srv"` tee).
//!
//! THE RIG is `telemetry_boot_tm10b_bin.rs`'s, copied: the same fake
//! (`flowtilla-engine`'s `tests/fake_openai/fake.rs`, shared through `#[path]`),
//! the same one-profile `--config` whose child is a real `socat` forwarder from
//! the port the launcher hands `{port}` to the fake's port, the built binary
//! spawned with its stdout and stderr in files, plain hand-written HTTP/1.1
//! (`Connection: close`) as the only client, the shared port-race helper
//! (`support/boot_port.rs`), and the same `Drop` guard, so a red test leaks no
//! process.
//!
//! ONE ADAPTATION, named: the rig's child is `socat`, which writes nothing to
//! its own stdout, and the child's log is where its stdout and stderr land
//! (`process/spawn.rs` 336-342, 366-375). The config's argv therefore echoes one
//! line before it `exec`s socat - the line stands for the engine's own log line,
//! which is what `serve/server.py` 481-485 tails into the ring as `eng`. Every
//! other part of the rig is untouched: the same fake, the same forwarder, the
//! same health pair.
//!
//! The rules of the run are the boot rig's: no `/tmp` (every file lives under
//! `logs/tmp/tm10b2b2b-bin/<test name>`), no port 8000/8013 (free ports come
//! from binding `127.0.0.1:0`), every wait bounded, and a signal only ever goes
//! to the `flowtilla` child this test spawned itself or to the processes that
//! child spawned. `socat` is required: a missing one fails the test by name,
//! never skips.
//!
//! Linux only: the rig's no-orphan guards read `/proc`, which no other OS has.

#![cfg(target_os = "linux")]

#[path = "support/boot_port.rs"]
mod boot_port;
#[path = "../../flowtilla-engine/tests/fake_openai/fake.rs"]
mod fake;

use std::fmt::Write as _;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::Duration;

use fake::{load, start, Resp, Route, Step};
use serde_json::{json, Value};

/// The bound of waiting for the binary to boot (`/health` 200), of the eager
/// load's readiness probe, and of waiting for it to exit after our own SIGTERM.
const BOOT_WAIT: Duration = Duration::from_secs(30);
/// The bound of one raw socket read.
const READ_WAIT: Duration = Duration::from_secs(20);
/// The bound of the wait for the tail to carry the child's log line.
const TAIL_WAIT: Duration = Duration::from_secs(30);
/// The poll inside that bound.
const POLL: Duration = Duration::from_millis(100);
/// The model's name: the config's one entry gives no `alias`, so the name is the
/// model file's own and the fake never sees the path.
const MODEL: &str = "tm10b2b2b.gguf";
/// The line the child writes to its log before it forwards: what the engine's
/// own log line stands for, and what the tail carries into the ring as `eng`.
const CHILD_LINE: &str = "tm10b2b2b child log line";
/// The load bar the child writes ahead of it: `serve/server.py` 484's `skip`
/// drops exactly these (`load_progress` answers `Some`), so the ring must NOT
/// carry it while it carries [`CHILD_LINE`].
const CHILD_BAR: &str = "basalt load: weights 1 4";

/// The env var the profile hands the engine child, so the `socat` it execs
/// carries this test's own marker in `/proc/<pid>/environ`.
const MARK_VAR: &str = "TM10B2B_TEST_MARK";

/// This test's marker: the test process's pid (nextest runs one test per
/// process) and the fake's port, so no other run's proxy carries it.
fn test_mark(fake_port: u16) -> String {
    format!("tm10b2b-{}-{fake_port}", std::process::id())
}

/// A `Result` or a `panic!` naming `what`: the workspace denies
/// `clippy::unwrap_used` and `clippy::expect_used`, so every fallible step of
/// this rig goes through here and says what failed.
fn settled<T>(result: Result<T, impl std::fmt::Display>, what: &str) -> T {
    match result {
        Ok(value) => value,
        Err(err) => panic!("{what}: {err}"),
    }
}

/// The fake's fixture files live in the engine crate; `fake::fixture` would
/// resolve them under this crate's `tests/data`, which holds none of them, so
/// the path is composed here and read by `fake::load`.
fn engine_fixture(rel: &str) -> Resp {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../crates/flowtilla-engine/tests/data/openai_child/llama_server")
        .join(rel);
    load(&path)
}

/// The fake `/health` answers the profile's probe: first 503 (loading), then
/// 200 (ready), exactly as the LB4 tests script `loading_status`/`ready_status`
/// for the child's readiness.
fn health_route() -> Route {
    let loading = vec![Step::Send(engine_fixture("health_loading.resp"))];
    let ready = vec![Step::Send(engine_fixture("health_ok.resp"))];
    Route::get("/health", vec![loading, ready])
}

/// A scratch dir of one test under `logs/tmp/` (the task rule: no `/tmp`, no
/// `/dev/null`; `logs/` is git-ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/tm10b2b2b-bin")
        .join(name);
    let _ = fs::remove_dir_all(&dir);
    settled(fs::create_dir_all(&dir), "the scratch dir creates under logs/tmp");
    dir
}

/// `socat` is required for the boot tests: a PATH search names it, a missing
/// one is a failure, never a skip.
///
/// The shared fake is copied whole into this test binary and this file scripts
/// none of its streaming half, so the parts it does not reach are referenced
/// here and no part of the fake reads dead in this binary - the reason the
/// copied rig's `require_socat` keeps `fixture` and `sse_steps` alive the same
/// way.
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
        "socat is required for the boot tests: install it (apt install socat)"
    );
    let _ = fake::fixture;
    let _ = fake::sse_steps;
    let _ = Route::post;
    let _ = Step::Stall(Duration::ZERO);
    let _ = Step::Close;
}

/// The one-profile, one-model `--config` the binary boots on: the profile's
/// child writes one line to its log and then forwards, through a loopback-only
/// `socat` from the port the launcher hands `{port}` to the fake's port, and the
/// health pair is the llama.cpp statuses. Paths in the file resolve against the
/// file's dir, so `tm10b2b2b.gguf` names `<scratch>/tm10b2b2b.gguf` (the fake
/// never sees the path). The entry gives no `alias`: the model's name is its
/// file's name, which is also the log file's stem.
fn write_config(dir: &Path, fake_port: u16) -> PathBuf {
    let config = json!({
        "version": 2,
        "server": {},
        "engine": {},
        "profiles": [{
            "name": "fakechild",
            "argv": ["/bin/sh", "-c",
                     format!("printf '{CHILD_BAR}\\n{CHILD_LINE}\\n'; exec socat TCP-LISTEN:{{port}},bind=127.0.0.1,reuseaddr,fork TCP:127.0.0.1:{fake_port}")],
            "env": [[MARK_VAR, test_mark(fake_port)]],
            "health": {"path": "/health", "loading_status": [503], "ready_status": 200},
            "stop": "signals",
            "caps": {"tools": false, "grammar": false, "logprobs": false,
                     "vision": false, "prompt_cache": false, "multi_card": "one"},
        }],
        "models": [{"model": MODEL,
                    "backend": "openai_child", "profile": "fakechild"}],
    });
    let path = dir.join("config.json");
    let text = settled(serde_json::to_string_pretty(&config), "the config is valid JSON");
    settled(fs::write(&path, text), "the config file writes");
    path
}

/// The last bytes of one of the binary's log files, for every assertion
/// message: a refused start-up is visible in the test failure itself.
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

/// Every live `socat` that is this test's own: its argv names `socat` and its
/// environment carries this test's marker ([`MARK_VAR`] = [`test_mark`]). A
/// port alone is not enough - the fake's port is ephemeral, and another run's
/// proxy may forward to the same number - so a foreign socat is never reported
/// as a leak of this test nor signalled by its `Drop`.
fn our_socats(fake_port: u16) -> Vec<u32> {
    let entry = format!("{MARK_VAR}={}", test_mark(fake_port));
    let mut found = Vec::new();
    let Ok(entries) = fs::read_dir("/proc") else {
        return found;
    };
    for dir in entries.flatten() {
        let Ok(pid) = dir.file_name().to_string_lossy().parse::<u32>() else {
            continue;
        };
        if !is_socat(pid) {
            continue;
        }
        if let Ok(raw) = fs::read(format!("/proc/{pid}/environ")) {
            if raw.split(|b| *b == 0).any(|word| word == entry.as_bytes()) {
                found.push(pid);
            }
        }
    }
    found
}

/// The started binary: the child we own, its port, the fake's port and its two
/// log files. Its `Drop` is the last guard: an assertion failing mid-test ends
/// the `flowtilla` child and the forwarders it spawned (SIGKILL on the pids read
/// from our own child's process tree and on every stray socat carrying this
/// test's marker), so a red test still leaks no process.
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
    /// redirected into files in the scratch dir. `api_key` is the server's
    /// key, passed as the binary's `--api-key`; empty leaves the flag out -
    /// the keyless server, and `--api-key ""` is a refused start-up
    /// (`startup/mod.rs` 103-113).
    fn start(dir: &Path, fake_port: u16, api_key: &str) -> Self {
        let config = write_config(dir, fake_port);
        let cache = dir.join("cache");
        settled(fs::create_dir_all(&cache), "the cache dir creates");
        let out_log = dir.join("flowtilla.out.log");
        let err_log = dir.join("flowtilla.err.log");
        // The port race of 2026-12-11: a free port is dropped before the
        // child binds it, so a concurrent gate can take it in between - the
        // helper retries a candidate the child refuses as taken.
        let (child, port) = boot_port::spawn_on_fresh_port(
            |port| {
                let out = settled(fs::File::create(&out_log), "the stdout log opens");
                let err = settled(fs::File::create(&err_log), "the stderr log opens");
                let mut command = Command::new(env!("CARGO_BIN_EXE_flowtilla"));
                command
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
                    .stderr(Stdio::from(err));
                if !api_key.is_empty() {
                    command.arg("--api-key").arg(api_key);
                }
                let child = settled(command.spawn(), "the flowtilla binary spawns");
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
        for stray in our_socats(self.fake_port) {
            let _ = Command::new("kill").args(["-9", &stray.to_string()]).status();
        }
        let running = self.child.try_wait().is_ok_and(|status| status.is_none());
        if running {
            let _ = Command::new("kill").args(["-9", &pid.to_string()]).status();
        }
        let _ = self.child.wait();
    }
}

/// One hand-written HTTP/1.1 request with `Connection: close`.
fn request(method: &str, port: u16, path: &str, headers: &[(&str, &str)], body: &[u8]) -> Vec<u8> {
    let mut raw = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUser-Agent: tm10b2b2b-bin-test\r\nAccept: */*\r\nConnection: close\r\n"
    )
    .into_bytes();
    for (name, value) in headers {
        raw.extend_from_slice(format!("{name}: {value}\r\n").as_bytes());
    }
    if !body.is_empty() {
        raw.extend_from_slice(format!("Content-Length: {}\r\n", body.len()).as_bytes());
    }
    raw.extend_from_slice(b"\r\n");
    raw.extend_from_slice(body);
    raw
}

/// Send `req` on a fresh socket and read the answer until EOF or until the
/// per-read [`READ_WAIT`] ends it. A refused connect is an empty answer, not a
/// panic: the health poll starts before the binary has bound its port. The
/// blocking socket lives on the blocking pool; the whole call is bounded by the
/// timeout it sets on itself.
async fn raw(port: u16, req: Vec<u8>) -> Vec<u8> {
    settled(
        tokio::task::spawn_blocking(move || {
            let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
            let Ok(mut socket) = TcpStream::connect_timeout(&addr, READ_WAIT) else {
                return Vec::new();
            };
            settled(socket.set_read_timeout(Some(READ_WAIT)), "the read bound stands");
            settled(socket.set_write_timeout(Some(READ_WAIT)), "the write bound stands");
            settled(socket.write_all(&req), "the request is written");
            let mut data: Vec<u8> = Vec::new();
            let mut buf = [0_u8; 8192];
            loop {
                match socket.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => data.extend_from_slice(&buf[..n]),
                    Err(e)
                        if e.kind() == std::io::ErrorKind::WouldBlock || e.kind() == std::io::ErrorKind::TimedOut =>
                    {
                        break;
                    }
                    Err(e) => panic!("the answer reads: {e}"),
                }
            }
            data
        })
        .await,
        "the blocking socket read ends",
    )
}

/// The status code of an answer's status line.
fn status_of(answer: &[u8]) -> Option<u16> {
    let first_line = String::from_utf8_lossy(answer).lines().next()?.to_owned();
    let mut words = first_line.split(' ');
    let version = words.next()?;
    version.starts_with("HTTP/").then(|| words.next()?.parse().ok())?
}

/// The body of an answer: everything past its head.
fn body_of(answer: &[u8]) -> String {
    let head_end = answer
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .map_or(answer.len(), |at| at + 4);
    String::from_utf8_lossy(&answer[head_end..]).into_owned()
}

/// The body of an answer as JSON, or a `panic!` naming it.
fn json_of(answer: &[u8]) -> Value {
    let text = body_of(answer);
    settled(
        serde_json::from_str::<Value>(&text),
        &format!("the answer's body is JSON: {text}"),
    )
}

/// The first SSE frame of an answer: the head, then the chunked body one chunk
/// at a time until the payload holds a frame, then close. The frame is
/// `event: logs\ndata: <json>\n\n` (`serve/api/logs.py` 30).
async fn first_frame(port: u16, path: &str) -> (u16, String) {
    let path = path.to_owned();
    settled(
        tokio::task::spawn_blocking(move || {
            let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
            let socket = settled(
                TcpStream::connect_timeout(&addr, READ_WAIT),
                "the server on the port is reached",
            );
            settled(socket.set_read_timeout(Some(READ_WAIT)), "the read bound stands");
            let mut reader = BufReader::new(socket);
            settled(
                reader.get_mut().write_all(
                    format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAccept: */*\r\n\r\n").as_bytes(),
                ),
                "the request is written",
            );
            let mut head = String::new();
            loop {
                let read = settled(reader.read_line(&mut head), "the head reads");
                assert_ne!(read, 0, "the server closed before a head: {head:?}");
                if head.ends_with("\r\n\r\n") {
                    break;
                }
            }
            let status = head
                .lines()
                .next()
                .and_then(|line| line.split(' ').nth(1))
                .and_then(|code| code.parse().ok())
                .unwrap_or(0);
            let mut payload: Vec<u8> = Vec::new();
            loop {
                let mut line = String::new();
                let read = settled(reader.read_line(&mut line), "a chunk size reads");
                assert_ne!(read, 0, "the stream ended before its first frame: {head:?}");
                let size = settled(
                    usize::from_str_radix(line.trim(), 16),
                    &format!("the chunk size {:?} is hex", line.trim()),
                );
                assert_ne!(size, 0, "the stream ended before its first frame");
                let mut buf = vec![0_u8; size];
                settled(reader.read_exact(&mut buf), "the chunk's bytes read");
                let mut crlf = [0_u8; 2];
                settled(reader.read_exact(&mut crlf), "the chunk's CRLF reads");
                payload.extend_from_slice(&buf);
                if let Some(at) = payload.windows(2).position(|window| window == b"\n\n") {
                    return (status, String::from_utf8_lossy(&payload[..at + 2]).into_owned());
                }
            }
        })
        .await,
        "the blocking stream read ends",
    )
}

/// Poll `GET /health` until it answers 200: the server only leaves the
/// start-up 503 once its registration has shown a model, which for this
/// non-lazy config is the eager first load having run. A binary that died is
/// said so with its log tails.
async fn wait_health(boot: &mut Boot) {
    let deadline = tokio::time::Instant::now() + BOOT_WAIT;
    loop {
        let exited = settled(boot.child.try_wait(), "try_wait the flowtilla child");
        assert!(
            exited.is_none(),
            "flowtilla exited with {exited:?} before /health was 200: {}",
            boot.tails()
        );
        let answer = raw(boot.port, request("GET", boot.port, "/health", &[], &[])).await;
        let status = status_of(&answer);
        if status == Some(200) {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "GET /health never answered 200 within {} s (last: {status:?}): {}",
            BOOT_WAIT.as_secs(),
            boot.tails()
        );
        tokio::time::sleep(POLL).await;
    }
}

/// The test's own SIGTERM to the flowtilla child it still owns (never reaped:
/// the pid can only be ours), then the bounded wait for its exit.
async fn stop_and_wait(boot: &mut Boot) -> ExitStatus {
    let pid = boot.child.id();
    if let Some(status) = settled(boot.child.try_wait(), "try_wait the flowtilla child") {
        return status;
    }
    settled(
        Command::new("kill").args(["-TERM", &pid.to_string()]).status(),
        "kill TERM on our own child",
    );
    let deadline = tokio::time::Instant::now() + BOOT_WAIT;
    loop {
        if let Some(status) = settled(boot.child.try_wait(), "try_wait the flowtilla child") {
            return status;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "flowtilla did not exit within {} s of our SIGTERM: {}",
            BOOT_WAIT.as_secs(),
            boot.tails()
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

/// The test's end: SIGTERM the flowtilla child and wait (bounded) for the
/// clean exit, end the fake, then the two no-orphan checks - the fake's port is
/// bindable again, and no `socat` carrying this test's marker is left alive.
async fn finish(boot: &mut Boot, fake: fake::Fake) {
    let fake_port = fake.port;
    let status = stop_and_wait(boot).await;
    assert!(
        status.success(),
        "flowtilla ended by our SIGTERM with {status}, not success: {}",
        boot.tails()
    );
    fake.kill();
    drop(fake);
    let probe = TcpListener::bind(("127.0.0.1", fake_port));
    assert!(
        probe.is_ok(),
        "the fake's port {fake_port} is still bound after the fake ended: {}",
        boot.tails()
    );
    drop(probe);
    let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
    let left = loop {
        let left = our_socats(fake_port);
        if left.is_empty() || tokio::time::Instant::now() >= deadline {
            break left;
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    };
    assert!(
        left.is_empty(),
        "socat processes {left:?} still forward to the fake's port {fake_port}"
    );
}

/// Every request the fake recorded, as one line each, for an assertion message.
fn seen_lines(seen: &[fake::Seen]) -> Vec<String> {
    seen.iter()
        .map(|s| {
            format!(
                "{} {}?{} {} headers, {} body bytes",
                s.method,
                s.path,
                s.query,
                s.headers.len(),
                s.body.len()
            )
        })
        .collect()
}

/// Boot the rig once for one test: the fake, the binary, the `/health` wait.
/// The scratch dir comes back with it: the child's log is `<dir>/logs/<name>.log`.
/// `api_key` is the server's key (empty: the keyless server).
async fn booted(name: &str, api_key: &str) -> (Boot, fake::Fake, PathBuf) {
    require_socat();
    let dir = scratch(name);
    let fake = start(vec![health_route()]);
    let mut boot = Boot::start(&dir, fake.port, api_key);
    wait_health(&mut boot).await;
    (boot, fake, dir)
}

/// `GET /api/logs` is mounted in the started binary: 200, and the ring carries
/// the server's own `[ready]` line as `srv` - the `"srv"` tee of
/// `serve/server.py` 609-611, which `main.rs` wires through
/// `TracingLogLayer` into the ring the route reads.
#[tokio::test(flavor = "multi_thread")]
async fn the_started_binary_serves_api_logs() {
    let (mut boot, fake, _dir) = booted("the_started_binary_serves_api_logs", "").await;
    let answer = raw(boot.port, request("GET", boot.port, "/api/logs", &[], &[])).await;
    assert_eq!(
        status_of(&answer),
        Some(200),
        "GET /api/logs is not 200: {}",
        boot.tails()
    );
    let body = json_of(&answer);
    let lines = body["lines"]
        .as_array()
        .unwrap_or_else(|| panic!("the answer carries lines: {body}"));
    let ready: Vec<&str> = lines
        .iter()
        .filter(|line| line["src"].as_str() == Some("srv"))
        .filter_map(|line| line["msg"].as_str())
        .filter(|msg| msg.starts_with("ready http://"))
        .collect();
    assert!(
        !ready.is_empty(),
        "the ring carries no `srv` line starting \"ready http://\" ({} lines: {}): {}",
        lines.len(),
        body,
        boot.tails()
    );
    finish(&mut boot, fake).await;
}

/// `GET /api/logs/stream` is mounted in the started binary: an `event: logs`
/// frame off the wire, the SSE head of `serve/api/logs.py` 24-31.
#[tokio::test(flavor = "multi_thread")]
async fn the_started_binary_serves_the_log_stream() {
    let (mut boot, fake, _dir) = booted("the_started_binary_serves_the_log_stream", "").await;
    let (status, frame) = first_frame(boot.port, "/api/logs/stream").await;
    assert_eq!(status, 200, "the stream's status: {}", boot.tails());
    assert!(
        frame.starts_with("event: logs\ndata: ") && frame.ends_with("\n\n"),
        "the first frame is not one `event: logs` with one data line: {frame:?}"
    );
    let json = &frame["event: logs\ndata: ".len()..frame.len() - 2];
    let data: Value = settled(serde_json::from_str(json), &format!("the frame's data is JSON: {json}"));
    assert!(
        data["last"].as_u64().is_some_and(|last| last >= 1),
        "the frame's snapshot carries the ring's lines: {data}"
    );
    finish(&mut boot, fake).await;
}

/// `GET /api/monitor` is mounted in the started binary: 200 with the monitor's
/// answer over the one configured model - no request served, nothing in flight,
/// and `RECORDS` of capacity (`serve/monitor.py` 341: `RECORDS * len(services)`,
/// `RECORDS` = 100 at `serve/monitor.py` 15).
///
/// The brief's step 4b wrote `capacity: 200`; the reference answers 100 for a
/// server of ONE model, which is what this rig boots, so the golden's figure is
/// what is asserted here and the 200 is reported as not reproducible.
#[tokio::test(flavor = "multi_thread")]
async fn the_started_binary_serves_api_monitor() {
    let (mut boot, fake, _dir) = booted("the_started_binary_serves_api_monitor", "").await;
    let answer = raw(boot.port, request("GET", boot.port, "/api/monitor", &[], &[])).await;
    assert_eq!(
        status_of(&answer),
        Some(200),
        "GET /api/monitor is not 200: {}",
        boot.tails()
    );
    let body = json_of(&answer);
    assert_eq!(
        body,
        json!({"requests": [], "in_flight": 0, "capacity": 100}),
        "GET /api/monitor is not the monitor's answer over one model: {}",
        boot.tails()
    );
    finish(&mut boot, fake).await;
}

/// `POST /api/monitor/clear` is mounted in the started binary and answers the
/// gate it is behind: a same-origin JSON body clears the finished requests and
/// leaves the in-flight ones (`serve/handler.py` 626-632).
#[tokio::test(flavor = "multi_thread")]
async fn the_started_binary_clears_the_monitor() {
    let (mut boot, fake, _dir) = booted("the_started_binary_clears_the_monitor", "").await;
    let origin = format!("http://127.0.0.1:{}", boot.port);
    let answer = raw(
        boot.port,
        request(
            "POST",
            boot.port,
            "/api/monitor/clear",
            &[("Content-Type", "application/json"), ("Origin", origin.as_str())],
            b"{}",
        ),
    )
    .await;
    assert_eq!(
        status_of(&answer),
        Some(200),
        "POST /api/monitor/clear is not 200: {}",
        boot.tails()
    );
    assert_eq!(
        json_of(&answer),
        json!({"remaining": 0}),
        "POST /api/monitor/clear is not the clear's answer: {}",
        boot.tails()
    );
    finish(&mut boot, fake).await;
}

/// The engine-log tail is wired in the started binary: after the eager load the
/// child's log line reaches `/api/logs` as an `eng` line, and the load bar the
/// child wrote ahead of it does NOT
/// (`serve/server.py` 481-485 tails `cfg["log"]` into the ring as `eng` with the
/// `skip` of 484, and `main.rs` spawns one tail per model at
/// `<log_dir>/<name>.log`).
#[tokio::test(flavor = "multi_thread")]
async fn the_started_binary_tails_the_child_log() {
    let (mut boot, fake, dir) = booted("the_started_binary_tails_the_child_log", "").await;
    let deadline = tokio::time::Instant::now() + TAIL_WAIT;
    let body = loop {
        let answer = raw(boot.port, request("GET", boot.port, "/api/logs", &[], &[])).await;
        let body = json_of(&answer);
        let lines: Vec<Value> = body["lines"].as_array().cloned().unwrap_or_default();
        if lines
            .iter()
            .any(|line| line["src"].as_str() == Some("eng") && line["msg"].as_str() == Some(CHILD_LINE))
        {
            break body;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "the child's log line never reached /api/logs within {} s ({} lines: {}), and the fake saw {}: {}",
            TAIL_WAIT.as_secs(),
            lines.len(),
            body,
            seen_lines(&fake.requests()).join(", "),
            boot.tails()
        );
        tokio::time::sleep(POLL).await;
    };
    // The line came from the child's own log file, not from the server: the
    // file the tail follows is `<log_dir>/<name>.log`, and `log_dir` is the
    // `logs` directory beside the ledger (`main.rs` 246-250), which is
    // `$XDG_CACHE_HOME/flowtilla` here (`startup/hooks.rs` 219-222).
    let log = dir.join("cache/flowtilla/logs").join(format!("{MODEL}.log"));
    assert!(
        fs::read_to_string(&log).is_ok_and(|text| text.contains(CHILD_LINE)),
        "the child's log {} does not carry the line",
        log.display()
    );
    // The bar the child wrote ahead of it is dropped by the tail's skip, so the
    // ring carries the ordinary line and not the bar. Both lines went in one
    // write, so the tail read them in one pass: once the ordinary line is in the
    // ring the bar has been through the skip already.
    let lines: Vec<Value> = body["lines"].as_array().cloned().unwrap_or_default();
    let bars: Vec<&Value> = lines
        .iter()
        .filter(|line| line["src"].as_str() == Some("eng") && line["msg"].as_str() == Some(CHILD_BAR))
        .collect();
    assert!(
        bars.is_empty(),
        "the tail's skip let the load bar {:?} into the ring: {}",
        CHILD_BAR,
        boot.tails()
    );
    finish(&mut boot, fake).await;
}

/// The goldens document: the real Python's answers, generated by
/// `tools/live_routes_fixtures.py` and never edited by hand.
const GOLDENS: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/data/live_routes_tm10b2b/goldens.json"
);

/// The K1-logs golden's body: the 401 a keyed server answers a log request
/// without the key (`serve/handler.py` 453-462 `_authorized` at 543-548).
fn k1_golden_body() -> Value {
    let text = settled(fs::read_to_string(GOLDENS), "the goldens read");
    let doc: Value = settled(serde_json::from_str(&text), "the goldens are JSON");
    let steps = doc["steps"]
        .as_array()
        .unwrap_or_else(|| panic!("the goldens carry steps"));
    let step = steps
        .iter()
        .find(|step| step["case"].as_str() == Some("K1-logs") && step["kind"].as_str() == Some("request"))
        .unwrap_or_else(|| panic!("the goldens carry the K1-logs case"));
    step["body"].clone()
}

/// One string as Python's `json.dumps(value, ensure_ascii=False)` writes it:
/// the quote and the backslash escaped, the control characters as their short
/// forms or `\uXXXX`, everything else as it stands.
fn py_string(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if u32::from(c) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// A golden value as the response's text: `json.dumps(value,
/// ensure_ascii=False)` with the default separators - the object's own key
/// order (`serde_json` keeps it in this build), one space after every `:` and
/// `,`, `serde_json`'s own rendering for the numbers the figures carry. This is
/// the `py_dumps` the routes answer with, read off the golden here so the
/// assertion is the golden's bytes and not the route's code.
fn py_text(value: &Value) -> String {
    match value {
        Value::Object(map) => {
            let parts: Vec<String> = map
                .iter()
                .map(|(key, val)| format!("{}: {}", py_string(key), py_text(val)))
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
        Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(py_text).collect();
            format!("[{}]", parts.join(", "))
        }
        Value::String(text) => py_string(text),
        Value::Number(number) => number.to_string(),
        Value::Bool(flag) => flag.to_string(),
        Value::Null => "null".to_string(),
    }
}

/// The answer to one request on a path that may answer a STREAM: the status,
/// and the whole body when the server ends the answer itself - a gate's JSON
/// 401 answers with `Connection: close` and the read runs to its EOF. A
/// streaming answer (a 200 the server keeps open) is cut short instead: the
/// socket drops, the test fails on the status, and no read ever waits out a
/// stream.
async fn gated_answer(port: u16, req: Vec<u8>) -> (Option<u16>, Vec<u8>) {
    settled(
        tokio::task::spawn_blocking(move || {
            let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
            let mut socket = settled(
                TcpStream::connect_timeout(&addr, READ_WAIT),
                "the server on the port is reached",
            );
            settled(socket.set_read_timeout(Some(READ_WAIT)), "the read bound stands");
            settled(socket.set_write_timeout(Some(READ_WAIT)), "the write bound stands");
            settled(socket.write_all(&req), "the request is written");
            let mut head: Vec<u8> = Vec::new();
            let mut buf = [0_u8; 8192];
            let head_end = loop {
                let n = settled(socket.read(&mut buf), "the head reads");
                if n == 0 {
                    break None;
                }
                head.extend_from_slice(&buf[..n]);
                if let Some(at) = head.windows(4).position(|window| window == b"\r\n\r\n") {
                    break Some(at + 4);
                }
            };
            let Some(head_end) = head_end else {
                return (None, Vec::new());
            };
            let status = status_of(&head[..head_end]);
            let mut body = head[head_end..].to_vec();
            if status == Some(401) {
                // The gate's answer: the server ends it, so the rest reads to
                // EOF (the bound ends it as a FAILURE, never as a success).
                loop {
                    match socket.read(&mut buf) {
                        Ok(0) => break,
                        Ok(n) => body.extend_from_slice(&buf[..n]),
                        Err(e)
                            if e.kind() == std::io::ErrorKind::WouldBlock
                                || e.kind() == std::io::ErrorKind::TimedOut =>
                        {
                            break;
                        }
                        Err(e) => panic!("the answer reads: {e}"),
                    }
                }
            }
            (status, body)
        })
        .await,
        "the blocking socket read ends",
    )
}

/// The key gate of the log and monitor routes in the STARTED binary: the
/// Python gates the two log routes itself (`serve/handler.py` 543-548:
/// `if self._authorized(): ...`, `_authorized` at 453-462 answering the 401
/// `{"error": {"type": "authentication_error", "message": "missing or wrong
/// API key"}}`), and the monitor route the same (505-513). The binary is booted
/// WITH a key (`--api-key`, the binary's only door to it): without the key
/// every one of the three routes answers the K1 golden's body byte for byte,
/// and the right key - `Authorization: Bearer` - reaches `GET /api/logs`.
#[tokio::test(flavor = "multi_thread")]
async fn the_started_binary_answers_the_key_gate_on_the_log_and_monitor_routes() {
    let key = "tm10b2b2b-key";
    let (mut boot, fake, _dir) = booted(
        "the_started_binary_answers_the_key_gate_on_the_log_and_monitor_routes",
        key,
    )
    .await;
    let want = py_text(&k1_golden_body()).into_bytes();
    for path in ["/api/logs", "/api/logs/stream", "/api/monitor"] {
        let (status, body) = gated_answer(boot.port, request("GET", boot.port, path, &[], &[])).await;
        assert_eq!(
            status,
            Some(401),
            "GET {path} without the key is not the 401: {}",
            boot.tails()
        );
        assert_eq!(
            body,
            want,
            "GET {path} without the key does not answer the K1 body byte for byte: {}",
            boot.tails()
        );
    }
    let bearer = format!("Bearer {key}");
    let answer = raw(
        boot.port,
        request(
            "GET",
            boot.port,
            "/api/logs",
            &[("Authorization", bearer.as_str())],
            &[],
        ),
    )
    .await;
    assert_eq!(
        status_of(&answer),
        Some(200),
        "GET /api/logs with the key is not 200: {}",
        boot.tails()
    );
    let body = json_of(&answer);
    assert!(
        body["lines"].as_array().is_some(),
        "the keyed GET /api/logs does not carry the ring's lines: {body}"
    );
    finish(&mut boot, fake).await;
}

/// A `socat` that another run left forwarding to the very port this test's
/// fake drew is not this test's: [`our_socats`] matches the test's env marker,
/// not the port, so a foreign proxy on the same port neither fails the
/// no-orphan check nor is killed by `Drop`. A socat that does carry the
/// marker is found.
#[test]
fn a_foreign_socat_on_the_fake_port_is_not_this_tests() {
    require_socat();
    let fake = settled(TcpListener::bind(("127.0.0.1", 0)), "a fake port binds");
    let fake_port = settled(fake.local_addr(), "the fake port reads").port();
    let spawn = |marked: bool| {
        let listen = settled(TcpListener::bind(("127.0.0.1", 0)), "a listen port binds");
        let port = settled(listen.local_addr(), "the listen port reads").port();
        drop(listen);
        let mut command = Command::new("socat");
        command
            .arg(format!("TCP-LISTEN:{port},bind=127.0.0.1,reuseaddr,fork"))
            .arg(format!("TCP:127.0.0.1:{fake_port}"))
            .env_remove(MARK_VAR)
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        if marked {
            command.env(MARK_VAR, test_mark(fake_port));
        }
        settled(command.spawn(), "a socat spawns")
    };
    let mut foreign = spawn(false);
    let mut ours = spawn(true);
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while !(is_socat(foreign.id()) && is_socat(ours.id())) && std::time::Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(20));
    }
    let found = our_socats(fake_port);
    let _ = foreign.kill();
    let _ = ours.kill();
    let _ = foreign.wait();
    let _ = ours.wait();
    drop(fake);
    assert!(
        !found.contains(&foreign.id()),
        "a foreign socat {} forwarding to the fake's port {fake_port} was taken for this test's: {found:?}",
        foreign.id()
    );
    assert!(
        found.contains(&ours.id()),
        "the socat {} carrying this test's marker was not found: {found:?}",
        ours.id()
    );
}
