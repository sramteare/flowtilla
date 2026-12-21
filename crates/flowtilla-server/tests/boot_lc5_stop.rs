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
//! signal goes only to the `flowtilla` pid this test spawned itself, and the
//! end of every test ends only this test's own process tree: the test process
//! is a child subreaper (`support/proc_guard.rs`, one test per process under
//! nextest) and the `Boot`'s `Drop` kills and reaps that tree - no pid list,
//! no sweep by port or name.
//! `socat` is required: a missing one fails every test by name, never skips.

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

use std::collections::HashSet;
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
use proc_guard::{become_subreaper, descendants, end_tree, own_pid, REAP_WAIT};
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
/// The bound of one failed-load log-line wait: 30 s, not [`LINE_WAIT`]'s 10 s.
/// The test cannot wait on the server's exit and then read the line out of it:
/// the stalled request holds the HTTP drain, so the server cannot leave until
/// this test sends the forcing SIGINT, and that may only go after the
/// wait-over line (`rc = 1` is set after the two-second wait,
/// `serve/server.py:878 @ basalt 0db0a4faa`). [`LINE_WAIT`]'s 10 s failed twice
/// on 2026-12-10 under a full parallel run - a slow host must take longer, not
/// fail.
const FAILED_LOAD_LINE_WAIT: Duration = Duration::from_secs(30);
/// The budget of the whole failed-load test, from the spawn to the end of its
/// teardown: ONE deadline, 100 s under nextest's 120 s termination
/// (`.config/nextest.toml`: 4 periods of 30 s). The run itself takes about
/// 16 s - the engine child ends after 2 s, the server waits the Python's 2 s
/// (`serve/server.py:877 @ basalt 0db0a4faa`), the forcing SIGINT carries on
/// with the held drain to its 10 s bound - and the rest is the headroom a slow
/// host under a full parallel run needs. The teardown is inside it
/// (ds-bp1-r6 HIGH: a deadline that ended at the exit left the orphan check's
/// 20 s and the drop's 10 s reap outside, so a slow run reached ~130 s and
/// nextest killed it before the drop): the waits up to the exit get the budget
/// less [`SOCAT_GRACE`] and `proc_guard::REAP_WAIT`, the orphan check what is
/// left of it less the reap's share, and the Boot's drop keeps `REAP_WAIT`
/// for its `end_tree`. Each log-line wait caps at [`FAILED_LOAD_LINE_WAIT`].
const FAILED_LOAD_BUDGET: Duration = Duration::from_secs(100);

// The waits before the teardown must keep a share of the budget.
const _: () = assert!(FAILED_LOAD_BUDGET.as_secs() > SOCAT_GRACE.as_secs() + REAP_WAIT.as_secs());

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
            // a live process (ds-bp1-r6 LOW 3, proc_guard's `ppid_in` rule).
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

/// The started binary and its two log files. Its `Drop` is the last guard:
/// it kills and reaps this test's whole process tree
/// (`proc_guard::end_tree`), so a red test still leaks no process and never
/// touches another test's.
///
/// `port` is 0 until [`wait_bound_port`] has read the port the child bound out
/// of its `ready` line: the child is spawned with `--port 0`, the OS picks the
/// number at the bind, and the line is the only place it is written down.
struct Boot {
    child: Child,
    port: u16,
    out_log: PathBuf,
    err_log: PathBuf,
}

impl Boot {
    fn start(dir: &Path, fake_port: u16) -> Self {
        let config = write_config(dir, fake_port);
        Self::with_config(dir, &config)
    }

    fn with_config(dir: &Path, config: &Path) -> Self {
        Self::spawn(dir, config, 0)
    }

    /// The spawn itself. The last argument is the `--port` word: `0` asks the
    /// OS for a free port at the bind (every test but the refused-port one,
    /// which hands a port it holds itself).
    fn spawn(dir: &Path, config: &Path, port: u16) -> Self {
        // Before the spawn: every process the server starts, and every orphan
        // of one, stays in this test's own tree for `Drop`'s `reap_tree`.
        become_subreaper();
        let cache = dir.join("cache");
        fs::create_dir_all(&cache).expect("the cache dir creates");
        let out_log = dir.join("flowtilla.out.log");
        let err_log = dir.join("flowtilla.err.log");
        let out = fs::File::create(&out_log).expect("the stdout log opens");
        let err = fs::File::create(&err_log).expect("the stderr log opens");
        let child = Command::new(env!("CARGO_BIN_EXE_flowtilla"))
            .arg("--config")
            .arg(config)
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(port.to_string())
            // the router stop path, as Python's: no graceful-stop drain (tests/graceful_stop_bin.rs covers the drain)
            .arg("--stop-drain-s")
            .arg("0")
            .current_dir(dir)
            .env("XDG_CACHE_HOME", &cache)
            .env("RUST_LOG", "info")
            .stdout(Stdio::from(out))
            .stderr(Stdio::from(err))
            .spawn()
            .expect("the flowtilla binary spawns");
        Self {
            child,
            port: 0,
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
        // The whole tree of THIS test process, whatever state the server is
        // in: nextest runs each test in its own process, and the Boot's start
        // made it a child subreaper, so the server, its engine socat and every
        // orphan of theirs are in it. `end_tree` SIGKILLs and reaps it until
        // none is left - no recorded list, no port sweep, and nothing outside
        // our own tree is ever signalled - and a tree it cannot end within
        // `REAP_WAIT` fails the test (only logged if it already fails).
        end_tree(REAP_WAIT);
        // `end_tree` reaped our child as well; this only settles std's handle.
        let _ = self.child.try_wait();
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

/// The port of the `ready http://127.0.0.1:<port>/v1` line a log carries, or
/// `None`: the digits between the host and `/v1`. A parsed `0` is no port, so
/// it counts as no line - a binary naming the port it was asked for instead of
/// the one it bound says nothing a test can connect to.
fn ready_port(log: &str) -> Option<u16> {
    let (_, after_host) = log.rsplit_once("ready http://127.0.0.1:")?;
    let (digits, _) = after_host.split_once('/')?;
    let port: u16 = digits.parse().ok()?;
    (port != 0).then_some(port)
}

/// Poll both logs until the child's `ready` line names the port it bound: the
/// child is spawned with `--port 0`, so the OS picks the number at the bind and
/// that line is the only place it is written down. The failure shape is
/// [`wait_health`]'s - an exited child is said with its log tails, and the wait
/// is bounded by [`BOOT_WAIT`]. Returns at once once [`Boot::port`] is set.
async fn wait_bound_port(boot: &mut Boot) {
    if boot.port != 0 {
        return;
    }
    let deadline = tokio::time::Instant::now() + BOOT_WAIT;
    loop {
        let out = fs::read_to_string(&boot.out_log).unwrap_or_default();
        let err = fs::read_to_string(&boot.err_log).unwrap_or_default();
        if let Some(port) = ready_port(&out).or_else(|| ready_port(&err)) {
            boot.port = port;
            return;
        }
        let exited = boot.child.try_wait().expect("try_wait the flowtilla child");
        assert!(
            exited.is_none(),
            "flowtilla exited with {exited:?} before it named the port it bound: {}",
            boot.tails()
        );
        assert!(
            tokio::time::Instant::now() < deadline,
            "the bound port was never logged within {} s: {}",
            BOOT_WAIT.as_secs(),
            boot.tails()
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// Poll `GET /health` until it answers 200.
async fn wait_health(boot: &mut Boot) {
    wait_bound_port(boot).await;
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
    wait_bound_port(boot).await;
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
    wait_bound_port(boot).await;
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

/// The bound of waiting for the fake's own listening socket to close.
const FAKE_CLOSED_WAIT: Duration = Duration::from_secs(5);

/// The socket inodes of every LISTEN (`0A`) socket on `port`, read from
/// `/proc/net/tcp` and `/proc/net/tcp6`. Copied from the conformance runner's
/// `listen_inodes_on_port` (lines 365-400 of
/// `crates/flowtilla-conformance/src/runner.rs`), which reads the same figure
/// for the same question; this file copies it instead of reaching into another
/// crate's private module. A file or a line that cannot be parsed contributes
/// nothing.
fn listen_inodes(port: u16) -> HashSet<u64> {
    let mut inodes = HashSet::new();
    for path in ["/proc/net/tcp", "/proc/net/tcp6"] {
        let Ok(text) = fs::read_to_string(path) else {
            continue;
        };
        for line in text.lines().skip(1) {
            // `sl local_address rem_address st tx_queue:rx_queue tr:tm->when
            //  retrnsmt uid timeout inode ...`: the state sits at field 3, the
            // local address (hex `ADDR:PORT`) at 1, the inode at 9.
            let fields: Vec<&str> = line.split_whitespace().collect();
            if fields.len() < 10 || fields[3] != "0A" {
                continue;
            }
            let Some(hex_port) = fields[1].rsplit(':').next() else {
                continue;
            };
            let Ok(line_port) = u16::from_str_radix(hex_port, 16) else {
                continue;
            };
            if line_port != port {
                continue;
            }
            if let Ok(inode) = fields[9].parse::<u64>() {
                if inode != 0 {
                    inodes.insert(inode);
                }
            }
        }
    }
    inodes
}

/// The socket inodes of every fd of THIS process (`socket:[<inode>]` under
/// `/proc/self/fd`): the self-only half of the conformance runner's
/// `tree_socket_inodes` (`crates/flowtilla-conformance/src/runner.rs:446-472`),
/// which walks a whole process tree. The fake is an in-process server, so its
/// listener is one of our own fds and no foreign pid is ever read.
fn own_socket_inodes() -> HashSet<u64> {
    let mut inodes = HashSet::new();
    let Ok(fds) = fs::read_dir("/proc/self/fd") else {
        return inodes;
    };
    for fd in fds.flatten() {
        let Ok(link) = fs::read_link(fd.path()) else {
            continue;
        };
        let target = link.to_string_lossy();
        let Some(rest) = target.strip_prefix("socket:[") else {
            continue;
        };
        if let Some(digits) = rest.strip_suffix(']') {
            if let Ok(inode) = digits.parse::<u64>() {
                inodes.insert(inode);
            }
        }
    }
    inodes
}

/// The fake's own listening socket: the LISTEN inodes on its port that are
/// ALSO this process's fds. Taken while the fake is alive, right after
/// `start`, so a test that cannot see the fake's listener fails there and not
/// at the end of the run.
fn fake_listeners(port: u16) -> HashSet<u64> {
    let ours = own_socket_inodes();
    let inodes: HashSet<u64> = listen_inodes(port)
        .into_iter()
        .filter(|inode| ours.contains(inode))
        .collect();
    assert!(
        !inodes.is_empty(),
        "the fake's port {port} has no LISTEN socket among this process's fds"
    );
    inodes
}

/// The fake's own listening socket is closed: none of the inodes recorded
/// while it was alive is among this process's fds any more (bounded poll).
async fn wait_fake_socket_closed(fake_inodes: &HashSet<u64>) {
    let deadline = tokio::time::Instant::now() + FAKE_CLOSED_WAIT;
    loop {
        let ours = own_socket_inodes();
        let left: Vec<u64> = fake_inodes
            .iter()
            .copied()
            .filter(|inode| ours.contains(inode))
            .collect();
        if left.is_empty() {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "the fake's own listening sockets {left:?} are still open {} s after it ended",
            FAKE_CLOSED_WAIT.as_secs()
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// The test's end: the fake's own listening socket is closed and no live
/// process is left in this test's own tree (bounded polls on real
/// conditions). The test process is a child subreaper ([`Boot::spawn`]), so an
/// engine the server failed to end - or a forwarder that engine forked - is
/// still ours to see here, whatever its parent was; nothing outside our tree is
/// looked at, so another test's processes never count (ds-bp1-a: the old check
/// matched `socat`s by the fake's port number, which another test may hold once
/// our fake has ended).
///
/// `fake_inodes` are what [`fake_listeners`] recorded while the fake was alive.
/// The first check used to bind the fake's port NUMBER again here, and with 30+
/// boot tests in parallel another test can hold that number: the bind then
/// fails although our fake is long gone (integrator 2026-12-10, lane D's
/// workspace run - `a_failed_eager_first_load_stops_the_server_with_exit_1`
/// answered "the fake's port 41637 is still bound after the fake ended" and
/// passed 4/4 on the re-run). The fake is an in-process server, so the
/// property worth waiting on is the socket's and not the number's.
async fn assert_no_orphans(fake_inodes: &HashSet<u64>) {
    assert_no_orphans_within(fake_inodes, SOCAT_GRACE).await;
}

/// [`assert_no_orphans`] with its own bound for the tree to empty: the
/// failed-load test hands it what is left of its one budget.
async fn assert_no_orphans_within(fake_inodes: &HashSet<u64>, within: Duration) {
    wait_fake_socket_closed(fake_inodes).await;
    let deadline = tokio::time::Instant::now() + within;
    loop {
        let left = live_tree();
        if left.is_empty() {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "processes {left:?} of this test's own tree are still alive {} s after the server stopped",
            within.as_secs()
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
    let fake_inodes = fake_listeners(fake.port);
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
    fake.kill();
    drop(fake);
    assert_no_orphans(&fake_inodes).await;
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
    let fake_inodes = fake_listeners(fake.port);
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
    fake.kill();
    drop(fake);
    assert_no_orphans(&fake_inodes).await;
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
    let fake_inodes = fake_listeners(fake.port);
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
    fake.kill();
    drop(fake);
    assert_no_orphans(&fake_inodes).await;
}

/// (d) A failed eager first load stops the server with the Python's exit
/// code 1 (`serve/server.py:876-879 @ basalt 0db0a4faa`): the profile's
/// child ends after 2 s without ever serving its health endpoint, so the
/// eager start-up load answers an error. The server logs the failure with
/// its exit code, waits the Python's 2 s and runs the ordinary stop; the
/// whole run, its teardown included, must land within [`FAILED_LOAD_BUDGET`]
/// of the spawn: one deadline every wait in it draws on.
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
    let deadline = tokio::time::Instant::now() + FAILED_LOAD_BUDGET;
    // The waits up to the exit draw on the budget less the teardown's share
    // (the orphan check's SOCAT_GRACE and the drop's REAP_WAIT).
    let waits_end = deadline - SOCAT_GRACE - REAP_WAIT;
    let left = || waits_end.saturating_duration_since(tokio::time::Instant::now());
    let line_left = || FAILED_LOAD_LINE_WAIT.min(left());
    let dir = scratch("a_failed_eager_first_load_stops_the_server_with_exit_1");
    let config = write_failing_config(&dir);
    let mut boot = Boot::with_config(&dir, &config);
    // The drain's holder first: the child lives 2 s, so the stalled request
    // is provably in flight long before the load fails, and once the stop
    // begins the drain cannot end - the process is mid-stop when the second
    // signal lands.
    let stalled = tokio::time::timeout(left(), stall_first_request(&mut boot))
        .await
        .expect("the stalled request is in flight within the failed-load budget");
    wait_log_line(&mut boot, BOOT_FAIL_LINE, line_left()).await;
    // A signal INSIDE the two-second wait would be a normal stop with rc 0
    // (`serve/server.py:877-878 @ basalt 0db0a4faa`, the unit test
    // `a_signal_in_the_failed_start_wait_is_a_normal_stop_with_rc_0`): this
    // test forces AFTER the wait, where rc 1 is set.
    wait_log_line(&mut boot, BOOT_WAIT_OVER_LINE, line_left()).await;
    // The failed-load stop has begun (the Python's 2 s of serving the error
    // included) and the stalled body holds the drain. The second SIGINT
    // forces - and must return the rc decided before the stop, not 0.
    assert!(
        signal(boot.child.id(), "-INT"),
        "the forcing SIGINT reaches the stopping server: the stalled request holds the drain for it"
    );
    wait_log_line(&mut boot, FORCE_LINE, line_left()).await;
    let status = wait_exit(&mut boot, left()).await;
    assert_eq!(
        status.code(),
        Some(1),
        "the failed first load exits with the Python's rc 1 through the forced stop, \
         not 0 and not the signal's: {status} {}",
        boot.tails()
    );
    drop(stalled);
    // No fake in this test, so there is no fake socket to wait closed for:
    // the tree check is the whole orphan check.
    // What is left of the budget, less the drop's reap: the Boot's drop then
    // runs its `end_tree(REAP_WAIT)` inside the budget too.
    let teardown = deadline
        .saturating_duration_since(tokio::time::Instant::now())
        .saturating_sub(REAP_WAIT);
    assert_no_orphans_within(&HashSet::new(), teardown).await;
}

/// The `ready` line's port as tracing writes it: the digits between the host
/// and `/v1`, a log without the line, and a `0` - which is no port and must
/// read as none, or a test would connect to a port nothing bound.
#[test]
fn ready_port_reads_the_port_the_ready_line_names() {
    assert_eq!(
        ready_port("2026-12-10T12:00:00.000000Z  INFO flowtilla: ready http://127.0.0.1:41234/v1"),
        Some(41234)
    );
    assert_eq!(
        ready_port("2026-12-10T12:00:00.000000Z  INFO flowtilla: no NVML; running without card readings"),
        None
    );
    assert_eq!(
        ready_port("2026-12-10T12:00:00.000000Z  INFO flowtilla: ready http://127.0.0.1:0/v1"),
        None
    );
}

/// (e) The port this test holds is refused, and `--port 0` still boots beside
/// it - the flake the PK1b trial showed on phase1 b176ea9, where
/// `the_stop_does_not_wait_for_a_held_stream` died with "flowtilla exited with
/// 512 before /health was 200 ... port 36923 is in use". The old rig picked a
/// free port, let its listener go and handed the number to the child, so with
/// 30+ boot tests in parallel another process could take it in between. Here
/// the collision is forced and held for the whole run: the child asked for the
/// held number is refused with the Python's exit code 2 and its own line, and
/// the child asked for `0` boots, loads and serves `/health` on the port its
/// `ready` line names.
#[tokio::test(flavor = "multi_thread")]
async fn a_taken_port_is_refused_and_port_zero_still_boots() {
    require_socat();
    let dir = scratch("a_taken_port_is_refused_and_port_zero_still_boots");
    let fake = start(vec![health_route()]);
    let fake_inodes = fake_listeners(fake.port);
    // The held port: bound here, let go only once the test is done with it.
    let held = TcpListener::bind("127.0.0.1:0").expect("a free loopback port");
    let taken = held.local_addr().expect("the held address").port();
    let config = write_config(&dir, fake.port);
    // (i) the number is taken: the refusal lands before anything starts.
    let mut refused = Boot::spawn(&dir, &config, taken);
    let status = wait_exit(&mut refused, BOOT_WAIT).await;
    assert_eq!(
        status.code(),
        Some(2),
        "a taken port is refused with the Python's exit code 2, not {status}: {}",
        refused.tails()
    );
    assert!(
        refused.log_has(&format!("port {taken} is in use")),
        "the refusal does not name the taken port {taken}: {}",
        refused.tails()
    );
    drop(refused);
    // (ii) the same port still held: `--port 0` boots on the port the OS picks.
    let mut boot = Boot::start(&dir, fake.port);
    wait_health(&mut boot).await;
    wait_loaded(&mut boot).await;
    assert_ne!(boot.port, taken, "the server bound the port this test holds");
    let answer = raw(boot.port, request("GET", "/health", None)).await;
    assert_eq!(
        status_of(&answer),
        Some(200),
        "the server serves /health on the port it reported ({}): {}",
        boot.port,
        boot.tails()
    );
    // The server is ended the way a real stop ends it - one SIGTERM to the pid
    // this test spawned - so the orphan check below sees what a stopped server
    // leaves behind and not a forwarder this test left running.
    assert!(signal(boot.child.id(), "-TERM"), "the SIGTERM reaches our own child");
    let stopped = wait_exit(&mut boot, EXIT_WAIT).await;
    assert!(
        stopped.success(),
        "the port-zero server stops cleanly: {stopped} {}",
        boot.tails()
    );
    fake.kill();
    drop(fake);
    drop(held);
    assert_no_orphans(&fake_inodes).await;
}

/// The helper pair sees a listening socket of this process and stops seeing it
/// once the listener is dropped: the property the end-of-test check now waits
/// on, proven on a socket of the test's own instead of the fake's.
#[test]
fn the_listen_inodes_are_ours_and_go_with_the_listener() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a loopback listener");
    let port = listener.local_addr().expect("the listener's address").port();
    let ours = own_socket_inodes();
    let found: HashSet<u64> = listen_inodes(port)
        .into_iter()
        .filter(|inode| ours.contains(inode))
        .collect();
    assert!(
        !found.is_empty(),
        "the listener on {port} is not among this process's fds"
    );
    drop(listener);
    let left: Vec<u64> = found
        .into_iter()
        .filter(|inode| own_socket_inodes().contains(inode))
        .collect();
    assert!(
        left.is_empty(),
        "the dropped listener's sockets {left:?} are still open"
    );
}
