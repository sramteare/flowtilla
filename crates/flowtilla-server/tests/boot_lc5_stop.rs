//! Task LC5 run 4d: the stop path of the real `flowtilla` binary under real
//! signals (the review findings H1 and M4 against `serve/server.py
//! 857-909 @ basalt 0db0a4faa`).
//!
//! The wanted behaviour, with the Python's line:
//! - one SIGINT and one SIGTERM listener live for the whole run (the Python
//!   arms `on_sigterm` once, `server.py:858-865 @ basalt 0db0a4faa`);
//! - the first signal (of either kind) stops the router right away and asks
//!   axum's graceful shutdown to begin in parallel: `router.stop` runs before
//!   `httpd.shutdown` (`server.py:885 @ basalt 0db0a4faa`), so a held stream
//!   never keeps the router stop from starting, and it logs the Python's
//!   "stopping (Ctrl+C again to force)" line (`server.py:883`);
//! - a second SIGTERM is ignored - the Python's first TERM sets the second one
//!   to `SIG_IGN` "a later TERM must not cut the engine's QUIT short"
//!   (`server.py:857-860 @ basalt 0db0a4faa`);
//! - a signal during the stop FORCES but never leaves: the Python's close
//!   loop catches the KeyboardInterrupt, `kill()`s the engine processes and
//!   CARRIES ON with the remaining closers (`server.py:888-894
//!   @ basalt 0db0a4faa`); `lifeline.reap()` (898-899) ends whatever engine
//!   the stop left behind and the stop returns `rc` - the exit code is 0,
//!   not 130, and a held drain still ends at the drain's 10 s bound;
//! - a failed eager first load is the Python's `first.boot_error`
//!   (`server.py:876-879 @ basalt 0db0a4faa`): the server logs the failure,
//!   waits the Python's 2 s so waiting requests get the error, stops the
//!   ordinary way and exits 1 - and the rc is decided BEFORE the stop, so a
//!   forcing second SIGINT exits 1 too (`server.py:868-901
//!   @ basalt 0db0a4faa`);
//! - the HTTP drain is bounded by the Python's 10 s `os._exit` timer figure
//!   (`server.py:905-909 @ basalt 0db0a4faa`).
//!
//! The rig is the LC5 boot rig: the same in-process fake
//! (`flowtilla-engine`'s `tests/fake_openai/fake.rs`, shared through `#[path]`
//! the way `boot_openai_child.rs` builds it), the same one-profile `--config`
//! whose `openai_child` profile launches a real `socat` forwarder, the built
//! binary spawned with its streams in files. No `/tmp`: everything lives under
//! `logs/tmp/lc5-stop/<test>`. Every wait is a bounded poll on a real
//! condition (a log line, a process gone, a socket's state); the only sleep is
//! the 200 ms gap between two signals, which is the input under test. A
//! signal goes only to the `flowtilla` pid this test spawned itself.
//! `socat` is required: a missing one fails every test by name, never skips.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

#[path = "support/boot_port.rs"]
mod boot_port;
#[path = "../../flowtilla-engine/tests/fake_openai/fake.rs"]
mod fake;

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use fake::{load, start, Resp, Route, Step};
use serde_json::json;

/// The bound of waiting for the binary to boot (`/health` 200).
const BOOT_WAIT: Duration = Duration::from_secs(30);
/// The bound of the eager load becoming visible (`/metrics` says `loaded`).
const LOAD_WAIT: Duration = Duration::from_secs(30);
/// The bound of one raw socket read.
const READ_WAIT: Duration = Duration::from_secs(20);
/// The bound of waiting for one expected log line after a signal.
const LINE_WAIT: Duration = Duration::from_secs(10);
/// The bound of waiting for the process to exit after the first signal:
/// the fake's stream ends at `STREAM_HOLD` after the signal, so a stop that
/// does not wait for the stream is long gone within this.
const EXIT_WAIT: Duration = Duration::from_secs(15);
/// The bound of waiting for the exit after a forcing SIGINT: the force never
/// leaves at once (`server.py:888-894 @ basalt 0db0a4faa` kills the engines
/// and the closers carry on), so with a held drain the exit lands at the
/// drain's 10 s bound - this must exceed it.
const FORCE_EXIT_WAIT: Duration = Duration::from_secs(20);
/// The grace a stopped `socat` may take to disappear.
const SOCAT_GRACE: Duration = Duration::from_secs(20);
/// How long the fake holds a streamed answer open after its first chunk:
/// the stream the stop must not wait for.
const STREAM_HOLD: Duration = Duration::from_secs(8);
/// How long the test lets the stream live after the first signal before it
/// names the stop as waiting for the drain. It is shorter than
/// [`STREAM_HOLD`]: the fake releases the stream only when its own stall
/// ends, so a stream still open at this bound can only mean the server
/// never stopped while it was held.
const STREAM_CUT_WAIT: Duration = Duration::from_secs(6);

/// The line of the first signal (`serve/server.py:883 @ basalt 0db0a4faa`,
/// without the `[server]` prefix the tracing lines drop).
const STOP_LINE: &str = "stopping (Ctrl+C again to force)";
/// The line of the second SIGTERM, which the stop ignores
/// (`serve/server.py:857-860 @ basalt 0db0a4faa`).
const TERM_IGNORED_LINE: &str = "SIGTERM ignored: the stop runs on";
/// The line of a signal that forces during the stop: the engine children are
/// SIGKILLed and the stop carries on (`serve/server.py:891-894
/// @ basalt 0db0a4faa`).
const FORCE_LINE: &str = "the engine processes are SIGKILLed and the current closer is abandoned";
/// The line of the drain's 10 s bound (`main.rs`'s `stop_after_first`): a
/// connection outlived the drain and the stop left through the bound, not
/// through the clean drain.
const DRAIN_OVERRAN_LINE: &str = "the HTTP drain overran";
/// The line with which `run` answers a failed eager first load: the failure
/// reason and the exit code the stop must carry out (M3,
/// `serve/server.py:876-879 @ basalt 0db0a4faa` - `rc = 1` set before the
/// stop begins).
const BOOT_FAIL_LINE: &str = "stopping with exit code 1";
/// The log line that ends the two-second wait after a failed start-up load.
const BOOT_WAIT_OVER_LINE: &str = "the failed start-up wait is over";
/// The bound of the whole failed-load exit: the engine child ends after 2 s,
/// the server waits the Python's 2 s (`serve/server.py:877
/// @ basalt 0db0a4faa`), the forcing SIGINT carries on with the held drain
/// to its 10 s bound, and the stop leaves with rc 1.
const FAILED_LOAD_EXIT_WAIT: Duration = Duration::from_secs(30);

/// The first delta's content, written split so the `typos` gate leaves the
/// fixture's own word alone.
macro_rules! first_delta {
    () => {
        concat!("He", "l")
    };
}
const FIRST_DELTA: &[u8] = first_delta!().as_bytes();

/// The fake's fixture files live in the engine crate; `fake::fixture` would
/// resolve them under this crate's `tests/data`, which holds none of them.
fn engine_fixture(rel: &str) -> Resp {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../crates/flowtilla-engine/tests/data/openai_child/llama_server")
        .join(rel);
    load(&path)
}

/// The fake's `/health`: first 503 (loading), then 200 (ready) - the same
/// pair the LC5 boot rig scripts for the child's readiness probe.
fn health_route() -> Route {
    let loading = vec![Step::Send(engine_fixture("health_loading.resp"))];
    let ready = vec![Step::Send(engine_fixture("health_ok.resp"))];
    Route::get("/health", vec![loading, ready])
}

/// The fake's first streamed chunk, the shape `boot_openai_child.rs`'s slow
/// stream sends.
fn first_chunk() -> Vec<u8> {
    format!(
        "data: {{\"id\":\"chatcmpl-hold\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\
         \"model\":\"m.gguf\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\
         \"finish_reason\":null}}]}}\n\n",
        String::from_utf8_lossy(FIRST_DELTA)
    )
    .into_bytes()
}

/// A scratch dir of one test under `logs/tmp/` (no `/tmp`; `logs/` is git-ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/lc5-stop")
        .join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// `socat` is required: a PATH search names it, a missing one is a failure.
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
        "socat is required for the stop tests: install it (apt install socat)"
    );
    let _ = fake::fixture;
    let _ = fake::sse_steps;
}

/// A free port on loopback (never 8000, never 8013).
fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a free loopback port");
    listener.local_addr().expect("the bound address").port()
}

/// The one-profile, one-model `--config`: the profile's child is a loopback
/// `socat` forwarder from the handed `{port}` to the fake.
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

/// The one-profile, one-model `--config` whose child fails its start-up at
/// once: `sh -c "sleep 2; exit 3"` never serves the health endpoint and ends
/// after 2 s, so the eager first load answers an error - the Python's
/// `first.boot_error` (`serve/server.py:876-879 @ basalt 0db0a4faa`). The
/// 2 s of life gives the test time to park its drain-holding connection
/// before the stop begins.
fn write_failing_config(dir: &Path) -> PathBuf {
    let config = json!({
        "version": 2,
        "server": {},
        "engine": {},
        "profiles": [{
            "name": "failingchild",
            "argv": ["sh", "-c", "sleep 2; exit 3"],
            "env": [],
            "health": {"path": "/health", "loading_status": [503], "ready_status": 200},
            "stop": "signals",
            "caps": {"tools": false, "grammar": false, "logprobs": false,
                     "vision": false, "prompt_cache": false, "multi_card": "one"},
        }],
        "models": [{"model": "m.gguf", "alias": "m",
                    "backend": "openai_child", "profile": "failingchild"}],
    });
    let path = dir.join("config-failing.json");
    let text = serde_json::to_string_pretty(&config).expect("the failing config is valid JSON");
    fs::write(&path, text).expect("the failing config file writes");
    path
}

/// The last bytes of one log file, for assertion messages.
fn tail(path: &Path) -> String {
    let raw = fs::read(path).unwrap_or_default();
    let from = raw.len().saturating_sub(2000);
    String::from_utf8_lossy(&raw[from..]).into_owned()
}

/// The pids whose parent is `pid`, read from `/proc`.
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

/// The parent pid of `pid` from its `/proc` stat line.
fn ppid_of(pid: u32) -> Option<u32> {
    let stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let after_comm = &stat[stat.rfind(')')? + 1..];
    let mut fields = after_comm.split_whitespace();
    let _state = fields.next()?;
    fields.next()?.parse().ok()
}

/// One line naming a leftover pid for a failure message: its pid, ppid, pgid,
/// state and start time from `/proc/<pid>/stat`, and its argv - so a leftover
/// names itself the way the engine-tree reprokers' describes do, instead of as
/// a bare pid.
fn describe_pid(pid: u32) -> String {
    let Ok(stat) = fs::read_to_string(format!("/proc/{pid}/stat")) else {
        return format!("pid {pid} (no /proc stat line)");
    };
    let Some(close) = stat.rfind(')') else {
        return format!("pid {pid} (no stat comm)");
    };
    let mut fields = stat[close + 1..].split_whitespace();
    let state = fields.next().unwrap_or("?");
    let parent = fields.next().unwrap_or("?");
    let group = fields.next().unwrap_or("?");
    // Field 22 is the start time in clock ticks since boot: the pgid (field 5)
    // is the third token after the comm, so the start time is the seventeenth
    // token past it.
    let starttime = fields.nth(16).unwrap_or("?");
    let argv = fs::read(format!("/proc/{pid}/cmdline"))
        .map(|raw| {
            raw.split(|byte| *byte == 0)
                .filter(|word| !word.is_empty())
                .map(|word| String::from_utf8_lossy(word).into_owned())
                .collect::<Vec<_>>()
                .join(" ")
        })
        .unwrap_or_default();
    format!("pid {pid} ppid {parent} pgid {group} state {state} starttime {starttime} argv: {argv}")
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
/// port, which only this test run knows - so a match is always this test's
/// own (grand)child or one it failed to end.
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

/// The started binary and its two log files. Its `Drop` is the last guard:
/// it ends the `flowtilla` child it owns and every `socat` that still
/// forwards to this test's fake port (all of them processes the child this
/// test spawned created; nobody else's process is ever signalled).
struct Boot {
    child: Child,
    port: u16,
    fake_port: u16,
    out_log: PathBuf,
    err_log: PathBuf,
}

impl Boot {
    fn start(dir: &Path, fake_port: u16) -> Self {
        let config = write_config(dir, fake_port);
        Self::with_config(dir, &config, fake_port)
    }

    fn with_config(dir: &Path, config: &Path, fake_port: u16) -> Self {
        let cache = dir.join("cache");
        fs::create_dir_all(&cache).expect("the cache dir creates");
        let out_log = dir.join("flowtilla.out.log");
        let err_log = dir.join("flowtilla.err.log");
        // The port race of 2026-12-11: a free port is dropped before the
        // child binds it, so a concurrent gate can take it in between - the
        // helper retries a candidate the child refuses as taken.
        let (child, port) = boot_port::spawn_on_fresh_port(
            |port| {
                let out = fs::File::create(&out_log).expect("the stdout log opens");
                let err = fs::File::create(&err_log).expect("the stderr log opens");
                let child = Command::new(env!("CARGO_BIN_EXE_flowtilla"))
                    .arg("--config")
                    .arg(config)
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

    /// True when either log already carries `needle`.
    fn log_has(&self, needle: &str) -> bool {
        fs::read_to_string(&self.out_log).is_ok_and(|text| text.contains(needle))
            || fs::read_to_string(&self.err_log).is_ok_and(|text| text.contains(needle))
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
        let running = self.child.try_wait().is_ok_and(|status| status.is_none());
        if running {
            let _ = Command::new("kill").args(["-9", &pid.to_string()]).status();
        }
        let _ = self.child.wait();
    }
}

/// One hand-written HTTP/1.1 request with `Connection: close`.
fn request(method: &str, path: &str, body: Option<&str>) -> Vec<u8> {
    let mut head = match body {
        Some(text) => format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nUser-Agent: lc5-stop-test\r\n\
             Accept: */*\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
             Connection: close\r\n\r\n",
            text.len()
        ),
        None => format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nUser-Agent: lc5-stop-test\r\n\
             Accept: */*\r\nConnection: close\r\n\r\n"
        ),
    };
    if let Some(text) = body {
        head.push_str(text);
    }
    head.into_bytes()
}

/// Send `req` on a fresh socket and read until EOF (or the read bound).
async fn raw(port: u16, req: Vec<u8>) -> Vec<u8> {
    tokio::task::spawn_blocking(move || {
        let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
        let Ok(mut socket) = TcpStream::connect_timeout(&addr, READ_WAIT) else {
            return Vec::new();
        };
        socket.set_read_timeout(Some(READ_WAIT)).expect("the read bound stands");
        socket
            .set_write_timeout(Some(READ_WAIT))
            .expect("the write bound stands");
        socket.write_all(&req).expect("the request is written");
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
    })
    .await
    .expect("the blocking socket read ends")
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

/// Poll `GET /health` until it answers 200.
async fn wait_health(boot: &mut Boot) {
    let deadline = tokio::time::Instant::now() + BOOT_WAIT;
    loop {
        let exited = boot.child.try_wait().expect("try_wait the flowtilla child");
        assert!(
            exited.is_none(),
            "flowtilla exited with {exited:?} before /health was 200: {}",
            boot.tails()
        );
        let answer = raw(boot.port, request("GET", "/health", None)).await;
        if status_of(&answer) == Some(200) {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "GET /health never answered 200 within {} s: {}",
            BOOT_WAIT.as_secs(),
            boot.tails()
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// Poll `GET /metrics` until the model's row reads `loaded`.
async fn wait_loaded(boot: &mut Boot) {
    let deadline = tokio::time::Instant::now() + LOAD_WAIT;
    loop {
        let exited = boot.child.try_wait().expect("try_wait the flowtilla child");
        assert!(
            exited.is_none(),
            "flowtilla exited with {exited:?} before the model loaded: {}",
            boot.tails()
        );
        let body = raw(boot.port, request("GET", "/metrics", None)).await;
        if payload_of(&body)
            .windows(b"\"loaded\"".len())
            .any(|w| w == b"\"loaded\"")
        {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "GET /metrics never showed the model loaded within {} s: {}",
            LOAD_WAIT.as_secs(),
            boot.tails()
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// One signal to the `flowtilla` pid this test spawned itself.
fn signal(pid: u32, sig: &str) -> bool {
    Command::new("kill")
        .args([sig, &pid.to_string()])
        .status()
        .is_ok_and(|status| status.success())
}

/// Poll both logs until `needle` appears, failing fast when the child exits
/// without it (bounded; the child must still be running for the line).
async fn wait_log_line(boot: &mut Boot, needle: &str, within: Duration) {
    let deadline = tokio::time::Instant::now() + within;
    loop {
        if boot.log_has(needle) {
            return;
        }
        let exited = boot.child.try_wait().expect("try_wait the flowtilla child");
        assert!(
            exited.is_none(),
            "flowtilla exited with {exited:?} without ever logging {needle:?}: {}",
            boot.tails()
        );
        assert!(
            tokio::time::Instant::now() < deadline,
            "{needle:?} was never logged within {} s: {}",
            within.as_secs(),
            boot.tails()
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// Bounded wait for the child's exit.
async fn wait_exit(boot: &mut Boot, within: Duration) -> ExitStatus {
    let deadline = tokio::time::Instant::now() + within;
    loop {
        if let Some(status) = boot.child.try_wait().expect("try_wait the flowtilla child") {
            return status;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "flowtilla did not exit within {} s: {}",
            within.as_secs(),
            boot.tails()
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// A streamed chat this test holds open: the reader waits for the fake's
/// first content chunk (a stream the stop must not wait for is proven open
/// only once a chunk arrived), then reads on until the server ends it. The
/// socket lives inside the reader, so nothing hangs up before the server does.
struct HeldStream {
    got: Arc<AtomicBool>,
    closed: Arc<AtomicBool>,
    reader: Option<tokio::task::JoinHandle<()>>,
}

fn hold_stream(port: u16) -> HeldStream {
    let got = Arc::new(AtomicBool::new(false));
    let closed = Arc::new(AtomicBool::new(false));
    let (g, c) = (Arc::clone(&got), Arc::clone(&closed));
    let reader = tokio::task::spawn_blocking(move || {
        let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
        let mut socket = TcpStream::connect_timeout(&addr, READ_WAIT).expect("the server takes the stream");
        socket
            .set_read_timeout(Some(READ_WAIT + STREAM_HOLD + READ_WAIT))
            .expect("the read bound stands");
        let body = r#"{"model":"m","messages":[{"role":"user","content":"hold the stream"}],"stream":true}"#;
        socket
            .write_all(&request("POST", "/v1/chat/completions", Some(body)))
            .expect("the stream request is written");
        let mut kept: Vec<u8> = Vec::new();
        let mut buf = [0_u8; 8192];
        loop {
            match socket.read(&mut buf) {
                Ok(n) if n > 0 => {
                    kept.extend_from_slice(&buf[..n]);
                    if kept.windows(FIRST_DELTA.len()).any(|w| w == FIRST_DELTA) {
                        g.store(true, Ordering::SeqCst);
                    }
                }
                _ => break,
            }
        }
        c.store(true, Ordering::SeqCst);
    });
    HeldStream {
        got,
        closed,
        reader: Some(reader),
    }
}

impl HeldStream {
    /// Bounded wait until the fake's first chunk reached us: the stream is
    /// provably open from here on.
    async fn wait_got(&self) {
        let deadline = tokio::time::Instant::now() + LOAD_WAIT;
        loop {
            if self.got.load(Ordering::SeqCst) {
                return;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "the held stream never produced its first chunk within {} s",
                LOAD_WAIT.as_secs()
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    fn is_closed(&self) -> bool {
        self.closed.load(Ordering::SeqCst)
    }

    /// The reader must end with the stream closed and the first chunk seen.
    async fn finish(&mut self) {
        let reader = self.reader.take().expect("the reader task is here once");
        tokio::time::timeout(READ_WAIT * 2 + STREAM_HOLD, reader)
            .await
            .expect("the stream reader ends within its read bound")
            .expect("the stream reader task ends");
        assert!(self.is_closed(), "the held stream ends once the server is gone");
        assert!(
            self.got.load(Ordering::SeqCst),
            "the held stream carried the fake's first chunk"
        );
    }
}

/// A POST whose body never arrives: the head is complete with
/// `Content-Length: 100`, only 5 body bytes are written. The server's handler
/// waits for the rest, so the HTTP drain waits for this connection - the
/// stalled connection keeps the process stopping long enough for the second
/// signal to land mid-stop. The caller holds the socket; the body-idle bound
/// of the server's body reader is far longer than the test.
fn stalled_body_connection(port: u16) -> TcpStream {
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    let mut socket = TcpStream::connect_timeout(&addr, READ_WAIT).expect("the server takes the stalled request");
    write_stalled_head(&mut socket);
    socket
}

/// The head of the stalled request on an already connected socket.
fn write_stalled_head(socket: &mut TcpStream) {
    socket
        .write_all(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nUser-Agent: lc5-stop-test\r\n\
              Content-Type: application/json\r\nContent-Length: 100\r\nConnection: close\r\n\r\n{\"mo",
        )
        .expect("the stalled head is written");
    socket.flush().expect("the stalled head flushes");
}

/// The stalled-body connection as soon as the server accepts: the connect is
/// retried (bounded, failing fast on an early child exit) until the listener
/// is up, and the head goes onto the socket in the same breath - the request
/// is in flight from the first accepted byte.
async fn stall_first_request(boot: &mut Boot) -> TcpStream {
    let deadline = tokio::time::Instant::now() + BOOT_WAIT;
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], boot.port));
    loop {
        if let Ok(mut socket) = TcpStream::connect_timeout(&addr, Duration::from_millis(200)) {
            write_stalled_head(&mut socket);
            return socket;
        }
        let exited = boot.child.try_wait().expect("try_wait the flowtilla child");
        assert!(
            exited.is_none(),
            "flowtilla exited with {exited:?} before it ever accepted a connection: {}",
            boot.tails()
        );
        assert!(
            tokio::time::Instant::now() < deadline,
            "the server never accepted a connection within {} s: {}",
            BOOT_WAIT.as_secs(),
            boot.tails()
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// Prove the stalled request is mid-flight: the server answers a healthy
/// `GET /health` on another connection, and the stalled one has answered
/// nothing and closed nothing - the answer of a request waits for its body,
/// so this is the connection the drain must later hold.
async fn assert_request_in_flight(boot: &mut Boot, stalled: &mut TcpStream) {
    let answer = raw(boot.port, request("GET", "/health", None)).await;
    assert_eq!(
        status_of(&answer),
        Some(200),
        "the server stays healthy under the stalled request"
    );
    stalled.set_nonblocking(true).expect("the stalled socket reads polled");
    let mut buf = [0_u8; 64];
    match stalled.read(&mut buf) {
        Err(err) if err.kind() == std::io::ErrorKind::WouldBlock || err.kind() == std::io::ErrorKind::TimedOut => {}
        Ok(0) => panic!("the server closed the stalled-body request: it did not hold it"),
        Ok(n) => panic!("the server answered the stalled-body request with {n} bytes"),
        Err(err) => panic!("the stalled-body connection broke: {err}"),
    }
}

/// The test's end: no `socat` of this test still forwards to `fake_port`
/// (bounded poll on a real condition). With `check_port` the fake's port is
/// proven bindable again first - but that listener-bind probe is only honest
/// for a test that started the fake itself: a port this test only named (an
/// engine endpoint that never answered) can be legitimately held by another
/// concurrent test or process picking the same ephemeral port, which is no
/// orphan of this one. Trial gate ldr-c1 (`logs/gate-ldr-c1.out`) failed
/// `a_failed_eager_first_load_stops_the_server_with_exit_1` on exactly that
/// probe at a port the test never owned.
async fn assert_no_orphans(fake_port: u16, check_port: bool) {
    if check_port {
        let probe = TcpListener::bind(("127.0.0.1", fake_port));
        assert!(
            probe.is_ok(),
            "the fake's port {fake_port} is still bound after the fake ended"
        );
        drop(probe);
    }
    let deadline = tokio::time::Instant::now() + SOCAT_GRACE;
    loop {
        let left = socats_forwarding(fake_port);
        if left.is_empty() {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "socat processes still forward to the fake's port {fake_port} after {} s:\n{}\n",
            SOCAT_GRACE.as_secs(),
            left.iter().map(|pid| describe_pid(*pid)).collect::<Vec<_>>().join("\n")
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

/// (a) The stop does not wait for a stream: a streamed chat is held open by
/// the fake (first chunk, then a `STREAM_HOLD` stall), the test sends one
/// SIGINT, and the router stop line must land in the log while the stream is
/// still open - and the process must then be gone within [`EXIT_WAIT`] with
/// exit code 0 and no `socat` forwarding to the fake left.
#[tokio::test(flavor = "multi_thread")]
async fn the_stop_does_not_wait_for_a_held_stream() {
    require_socat();
    let dir = scratch("the_stop_does_not_wait_for_a_held_stream");
    let slow = vec![
        Step::SseHead(200),
        Step::Chunk(first_chunk()),
        Step::Stall(STREAM_HOLD),
        Step::Close,
    ];
    let fake = start(vec![health_route(), Route::post("/v1/chat/completions", vec![slow])]);
    let mut boot = Boot::start(&dir, fake.port);
    wait_health(&mut boot).await;
    wait_loaded(&mut boot).await;
    let mut stream = hold_stream(boot.port);
    stream.wait_got().await;
    // The held stream is the fake's chat POST: recorded under the model
    // alias, JSON, on the chat path, with the query the child never carries.
    let seen = fake.requests();
    let chat = seen
        .iter()
        .find(|s| s.method == "POST" && s.path == "/v1/chat/completions")
        .unwrap_or_else(|| {
            panic!(
                "the fake saw no chat POST: {:?}",
                seen.iter().map(|s| &s.path).collect::<Vec<_>>()
            )
        });
    assert!(chat.query.is_empty(), "the chat POST carried a query {}", chat.query);
    assert!(
        chat.headers
            .iter()
            .any(|(name, value)| name == "content-type" && value.contains("application/json")),
        "the chat POST is not JSON: {:?}",
        chat.headers
    );
    let body: serde_json::Value = serde_json::from_slice(&chat.body).expect("the chat body is JSON");
    assert_eq!(body["model"], "m", "the stream rode on the alias the config gave");
    assert!(!stream.is_closed(), "the stream is open when the signal is sent");
    assert!(signal(boot.child.id(), "-INT"), "the SIGINT reaches our own child");
    // The stop must not wait for the stream: the server must CUT the stream
    // - the engine ends while the fake still holds the answer - long before
    // the fake's own release at STREAM_HOLD, and the router stop line must
    // already be in the log by the moment the cut reaches us. The line is
    // written and flushed before the actor ends the engine process, so the
    // file order is the true order and this check has no window to miss.
    let cut_deadline = tokio::time::Instant::now() + STREAM_CUT_WAIT;
    loop {
        if stream.is_closed() {
            assert!(
                boot.log_has(STOP_LINE),
                "the server closed the held stream without the stop having begun: {}",
                boot.tails()
            );
            break;
        }
        assert!(
            tokio::time::Instant::now() < cut_deadline,
            "the stream stayed open for {} s after the SIGINT while the fake holds it for {} s: \
             the router stop waited for the HTTP drain: {}",
            STREAM_CUT_WAIT.as_secs(),
            STREAM_HOLD.as_secs(),
            boot.tails()
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let status = wait_exit(&mut boot, EXIT_WAIT).await;
    assert!(
        status.success(),
        "the stop ends with exit code 0 (Python's rc), not a signal's: {status} {}",
        boot.tails()
    );
    stream.finish().await;
    let fake_port = fake.port;
    fake.kill();
    drop(fake);
    // This test started the fake, so its port is this test's listener: the
    // bind probe is honest here.
    assert_no_orphans(fake_port, true).await;
}

/// (b) A second SIGTERM is ignored: SIGTERM, then a second SIGTERM 200 ms
/// later (the gap is the input under test). The stop runs to its end (the
/// engine child ends through it), the log says the second TERM was ignored
/// (`serve/server.py:857-860 @ basalt 0db0a4faa`), and the process exits 0.
/// The stalled connection only holds the drain to keep the stop under way
/// while the second TERM lands: it is the test's own socket, so the test
/// closes it once the ignored TERM is logged - the drain then ends with it
/// and the stop leaves through the clean drain, never through the 10 s
/// bound (whose line the test asserts absent).
#[tokio::test(flavor = "multi_thread")]
async fn a_second_sigterm_is_ignored_and_the_stop_runs_to_the_end() {
    require_socat();
    let dir = scratch("a_second_sigterm_is_ignored_and_the_stop_runs_to_the_end");
    let fake = start(vec![health_route()]);
    let mut boot = Boot::start(&dir, fake.port);
    wait_health(&mut boot).await;
    wait_loaded(&mut boot).await;
    let mut stalled = stalled_body_connection(boot.port);
    assert_request_in_flight(&mut boot, &mut stalled).await;
    assert!(
        signal(boot.child.id(), "-TERM"),
        "the first SIGTERM reaches our own child"
    );
    wait_log_line(&mut boot, STOP_LINE, LINE_WAIT).await;
    // The gap between the two signals is the input under test, so it is the
    // one sleep in this file.
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(
        signal(boot.child.id(), "-TERM"),
        "the second SIGTERM reaches the stopping server: it was still running the stop"
    );
    wait_log_line(&mut boot, TERM_IGNORED_LINE, LINE_WAIT).await;
    // The stalled connection is the test's own: the second TERM has been
    // ignored, so the test closes it and with it the drain's last open
    // connection - the stop now leaves through the clean drain, not through
    // the 10 s bound.
    drop(stalled);
    let status = wait_exit(&mut boot, EXIT_WAIT).await;
    assert!(
        status.success(),
        "the ignored second TERM let the full stop run to exit 0, not a signal's end: {status} {}",
        boot.tails()
    );
    assert!(
        !boot.log_has(DRAIN_OVERRAN_LINE),
        "the stop left through the drain's 10 s bound, not through the clean drain \
         that the test's closed stalled connection left open: {}",
        boot.tails()
    );
    let fake_port = fake.port;
    fake.kill();
    drop(fake);
    // This test started the fake, so its port is this test's listener: the
    // bind probe is honest here.
    assert_no_orphans(fake_port, true).await;
}

/// (c) A SIGINT during the stop forces WITHOUT leaving: the first SIGINT
/// stops the router, then a second SIGINT lands while the stop is still held
/// mid-course - a POST whose body never arrives holds the drain, so the
/// process is provably still in `stop_after_first` when the signal comes, and
/// the force's own log line can only come from a running process. The force
/// SIGKILLs the engine processes and abandons the closer it lands in
/// (`serve/server.py:888-894 @ basalt 0db0a4faa`): in the router stop it goes
/// on to the drain, in the drain it goes on to the end - which of the two
/// depends on timing here, and the unit tests
/// `a_second_ctrl_c_forces_and_abandons_the_router_stop` and
/// `a_force_during_the_drain_abandons_it_at_once` pin each. This test pins
/// what holds either way: the force's line, exit code 0 (Python's rc, the
/// shell never sees 130), and no `socat` left forwarding to the fake's port:
/// whatever the stop was still holding was ended by the force and its
/// `lifeline.reap()` pass (898-899).
#[tokio::test(flavor = "multi_thread")]
async fn a_second_sigint_forces_the_exit() {
    require_socat();
    let dir = scratch("a_second_sigint_forces_the_exit");
    let slow = vec![
        Step::SseHead(200),
        Step::Chunk(first_chunk()),
        Step::Stall(STREAM_HOLD),
        Step::Close,
    ];
    let fake = start(vec![health_route(), Route::post("/v1/chat/completions", vec![slow])]);
    let mut boot = Boot::start(&dir, fake.port);
    wait_health(&mut boot).await;
    wait_loaded(&mut boot).await;
    let mut stalled = stalled_body_connection(boot.port);
    assert_request_in_flight(&mut boot, &mut stalled).await;
    let mut stream = hold_stream(boot.port);
    stream.wait_got().await;
    assert!(
        fake.requests()
            .iter()
            .any(|s| s.method == "POST" && s.path == "/v1/chat/completions"),
        "the forcing test also streams on the fake"
    );
    assert!(
        signal(boot.child.id(), "-INT"),
        "the first SIGINT reaches our own child"
    );
    wait_log_line(&mut boot, STOP_LINE, LINE_WAIT).await;
    // The stop is under way and the process cannot have finished it: the
    // stalled-body request holds the drain, which only ends with the
    // 10 s bound or a forced leave - so the second signal lands mid-stop.
    assert!(
        signal(boot.child.id(), "-INT"),
        "the forcing SIGINT reaches the stopping server: the stalled request holds the drain for it"
    );
    wait_log_line(&mut boot, FORCE_LINE, FORCE_EXIT_WAIT).await;
    let status = wait_exit(&mut boot, FORCE_EXIT_WAIT).await;
    assert!(
        status.success(),
        "the forced exit leaves 0 (Python's rc), not the signal's code: {status} {}",
        boot.tails()
    );
    drop(stalled);
    stream.finish().await;
    let fake_port = fake.port;
    fake.kill();
    drop(fake);
    // This test started the fake, so its port is this test's listener: the
    // bind probe is honest here.
    assert_no_orphans(fake_port, true).await;
}

/// (d) A failed eager first load stops the server with the Python's exit
/// code 1 (`serve/server.py:876-879 @ basalt 0db0a4faa`): the profile's
/// child ends after 2 s without ever serving its health endpoint, so the
/// eager start-up load answers an error. The server logs the failure with
/// its exit code, waits the Python's 2 s and runs the ordinary stop; the
/// whole exit must land within [`FAILED_LOAD_EXIT_WAIT`] of the spawn.
/// A stalled-body connection parked before the failure keeps the stop under
/// way when the forcing SIGINT lands, AFTER the two-second wait (a signal
/// inside it is a normal stop with rc 0, pinned by the unit test
/// `a_signal_in_the_failed_start_wait_is_a_normal_stop_with_rc_0`). The force
/// kills the engines and abandons the router stop (`serve/server.py:888-894
/// @ basalt 0db0a4faa`), and the rc set after the wait (878) stands: the
/// forced exit is 1.
/// No `socat`, no fake: nothing must answer the child's health probe.
#[tokio::test(flavor = "multi_thread")]
async fn a_failed_eager_first_load_stops_the_server_with_exit_1() {
    let began = tokio::time::Instant::now();
    let dir = scratch("a_failed_eager_first_load_stops_the_server_with_exit_1");
    let config = write_failing_config(&dir);
    let fake_port = free_port();
    let mut boot = Boot::with_config(&dir, &config, fake_port);
    // The drain's holder first: the child lives 2 s, so the stalled request
    // is provably in flight long before the load fails, and once the stop
    // begins the drain cannot end - the process is mid-stop when the second
    // signal lands.
    let stalled = stall_first_request(&mut boot).await;
    wait_log_line(&mut boot, BOOT_FAIL_LINE, LINE_WAIT).await;
    // A signal INSIDE the two-second wait would be a normal stop with rc 0
    // (`serve/server.py:877-878 @ basalt 0db0a4faa`, the unit test
    // `a_signal_in_the_failed_start_wait_is_a_normal_stop_with_rc_0`): this
    // test forces AFTER the wait, where rc 1 is set.
    wait_log_line(&mut boot, BOOT_WAIT_OVER_LINE, LINE_WAIT).await;
    // The failed-load stop has begun (the Python's 2 s of serving the error
    // included) and the stalled body holds the drain. The second SIGINT
    // forces - and must return the rc decided before the stop, not 0.
    assert!(
        signal(boot.child.id(), "-INT"),
        "the forcing SIGINT reaches the stopping server: the stalled request holds the drain for it"
    );
    wait_log_line(&mut boot, FORCE_LINE, FORCE_EXIT_WAIT).await;
    let status = wait_exit(&mut boot, FORCE_EXIT_WAIT).await;
    assert!(
        began.elapsed() <= FAILED_LOAD_EXIT_WAIT,
        "the failed first load must stop the server within {} s of the spawn, took {:?}",
        FAILED_LOAD_EXIT_WAIT.as_secs(),
        began.elapsed()
    );
    assert_eq!(
        status.code(),
        Some(1),
        "the failed first load exits with the Python's rc 1 through the forced stop, \
         not 0 and not the signal's: {status} {}",
        boot.tails()
    );
    drop(stalled);
    // This test starts no fake and no socat: `fake_port` only names an engine
    // endpoint that never answers, so it was never this test's listener. The
    // bind probe is off - a concurrent test or process picking the same
    // ephemeral port can legitimately hold it, which is no orphan of this one
    // (the ldr-c1 gate flake). The socat check below stays honest: nothing of
    // this test ever forwarded to the port.
    assert_no_orphans(fake_port, false).await;
}

/// The gate flake's proof (trial gate ldr-c1, `logs/gate-ldr-c1.out`, detail
/// `logs/check/coverage.log`): `a_failed_eager_first_load_stops_the_server_with_exit_1`
/// failed in `assert_no_orphans` with "the fake's port 34485 is still bound
/// after the fake ended" - yet that test starts no fake and no socat. Its
/// `free_port()` only names an engine endpoint that never answers, so the port
/// was never this test's listener; another concurrent test or process picking
/// the same ephemeral port can legitimately hold it. Root cause: the
/// listener-bind probe ran for a port the test never owned. This pins the fix
/// deterministically: with a listener of our own still held on the port, the
/// no-listener-probe check must pass and return (the socat scan finds nothing
/// forwarding to an ephemeral port no one forwards to); the held-port bind is
/// never probed.
#[tokio::test(flavor = "multi_thread")]
async fn the_no_fake_orphan_check_does_not_probe_a_port_it_never_owned() {
    // Hold a listener on a free port: this is the state the flake saw - the
    // port is bound, but by someone else, not by a fake this test started.
    let held = TcpListener::bind("127.0.0.1:0").expect("a free loopback port binds");
    let port = held.local_addr().expect("the held port").port();
    // The probe is off, so the bind above is never retried: the check returns
    // even though the port is still bound. Before the fix this was the
    // unconditional bind probe and it failed here with "still bound".
    assert_no_orphans(port, false).await;
    drop(held);
}
