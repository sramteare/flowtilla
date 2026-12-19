//! Task LB5 (plan row LB5): the boot test of the real `flowtilla` binary whose
//! `openai_child` profile's argv carries `{alias}` — the shape `llama-server`
//! launches with (`--alias NAME`), and the one the real-GPU smoke hit: nothing
//! filled the alias, `render_argv` refused `{alias}`, and the start-up load
//! could never launch the child.
//!
//! The rig is the LC5 boot rig (`boot_openai_child.rs`, `boot_lc5_stop.rs`):
//! the same in-process fake (`flowtilla-engine`'s `tests/fake_openai/fake.rs`,
//! shared through `#[path]`), the same one-profile `--config` whose child is a
//! real `socat` forwarder from the port the launcher hands `{port}` to the
//! fake's port, the built binary spawned with its stdout/stderr in files, and
//! plain hand-written HTTP/1.1 (`Connection: close`) as the only client.
//!
//! The one word this test adds to the rig is `-lp{alias}` in the profile's
//! argv: socat's own option for the program name it logs under, which a
//! forwarder takes and never uses — so the alias lands in the child's own
//! `/proc/<pid>/cmdline`, where the test reads it back. The model entry gives
//! NO `alias`, so the model's name is its file's name and the only word the
//! child can be told to serve under is the one the backend fills at launch.
//!
//! The config is NOT `--lazy`: the eager start-up load has to render
//! `{alias}` before the model reads `loaded`, which is exactly the path the
//! real-GPU smoke failed on.
//!
//! The rules of the run are the boot rig's: no `/tmp` (every file lives under
//! `logs/tmp/lb5-boot-alias/<test name>`), no port 8000/8013 (free ports come
//! from binding `127.0.0.1:0`), every wait bounded, and only this test's own
//! process tree is ever signalled: the test process is a child subreaper
//! (`support/proc_guard.rs`, one test per process under nextest), and the
//! `Boot`'s `Drop` kills and reaps that tree - no pid list, no sweep by port
//! or name. The test ends by ending its own `flowtilla`
//! child with SIGTERM and asserting the fake's listening socket is closed and
//! no live process is left in its tree.
//!
//! `socat` is required: a missing one fails the test by name, never skips.

#![allow(clippy::doc_markdown, clippy::expect_used, clippy::unwrap_used)]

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
use std::time::Duration;

use fake::{load, start, Resp, Route, Step};
use proc_guard::{become_subreaper, descendants, end_tree, own_pid, REAP_WAIT};
use serde_json::json;

/// The bound of waiting for the binary to boot (`/health` 200) and of waiting
/// for it to exit after our own SIGTERM.
const BOOT_WAIT: Duration = Duration::from_secs(30);
/// The bound of the eager load becoming visible (`/metrics` says `loaded`).
const LOAD_WAIT: Duration = Duration::from_secs(30);
/// The bound of one raw socket read.
const READ_WAIT: Duration = Duration::from_secs(20);
/// The grace a stopped `socat` may take to disappear (the stop ladder, plus
/// forked forwarders closing with the dropped connections).
const SOCAT_GRACE: Duration = Duration::from_secs(20);

/// The model's name, which is also the word `{alias}` has to render: the entry
/// gives no `alias`, so the name is the model file's own.
const MODEL: &str = "lb5.gguf";
/// The argv word the rendered alias has to land in: socat's program name for
/// its own logging, which a forwarder takes and ignores.
const ALIAS_WORD: &str = "-lplb5.gguf";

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
        .join("../../logs/tmp/lb5-boot-alias")
        .join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// `socat` is required for the boot tests: a PATH search names it, a missing
/// one is a failure, never a skip.
///
/// The shared fake is copied whole into this test binary and this file scripts
/// none of its streaming half (a held stream is another test's subject), so the
/// parts it does not reach are referenced here and no part of the fake reads
/// dead in this binary - the reason `boot_lc5_stop.rs`'s `require_socat` keeps
/// `fixture` and `sse_steps` alive the same way.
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
/// child is a loopback-only `socat` forwarder from the port the launcher hands
/// `{port}` to the fake's port, carrying the model's served name as socat's own
/// `-lp` word — the `{alias}` this test is about — and the health pair is the
/// llama.cpp statuses. Paths in the file resolve against the file's dir, so
/// `lb5.gguf` names `<scratch>/lb5.gguf` (the fake never sees the path). The
/// entry gives NO `alias`: the model's name is its file's name, so the only
/// word `{alias}` can render is the one the backend fills at launch.
fn write_config(dir: &Path, fake_port: u16) -> PathBuf {
    let config = json!({
        "version": 2,
        "server": {},
        "engine": {},
        "profiles": [{
            "name": "fakechild",
            "argv": ["socat",
                     "-lp{alias}",
                     "TCP-LISTEN:{port},bind=127.0.0.1,reuseaddr,fork",
                     format!("TCP:127.0.0.1:{fake_port}")],
            "env": [],
            "health": {"path": "/health", "loading_status": [503], "ready_status": 200},
            "stop": "signals",
            "caps": {"tools": false, "grammar": false, "logprobs": false,
                     "vision": false, "prompt_cache": false, "multi_card": "one"},
        }],
        "models": [{"model": MODEL,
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

/// The pids whose parent is `pid`, read from `/proc/<pid>/stat`: only read, to
/// find the child that carries the alias (`Drop` ends the whole tree).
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

/// The NUL-separated argv words of `/proc/<pid>/cmdline`, empty when the
/// process is already gone.
fn cmdline_of(pid: u32) -> Vec<String> {
    fs::read(format!("/proc/{pid}/cmdline"))
        .unwrap_or_default()
        .split(|byte| *byte == 0)
        .filter(|word| !word.is_empty())
        .map(|word| String::from_utf8_lossy(word).into_owned())
        .collect()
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

/// The end-of-test orphan check: once the server has stopped (and the fake
/// ended), no live process is left in this test's own tree within
/// [`SOCAT_GRACE`]. The test process is a child subreaper ([`Boot::start`]),
/// so an engine the server failed to end - or a forwarder that engine forked -
/// is still ours to see here, whatever its parent was; nothing outside our
/// tree is looked at, so another test's processes never count (ds-bp1: the old
/// check matched `socat`s by the fake's port number, which another test may
/// hold once our fake has ended).
async fn assert_tree_ended() {
    let deadline = tokio::time::Instant::now() + SOCAT_GRACE;
    let left = loop {
        let left = live_tree();
        if left.is_empty() || tokio::time::Instant::now() >= deadline {
            break left;
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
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
///
/// `port` is 0 until [`wait_bound_port`] has read the port the child bound out
/// of its `ready` line: the child is spawned with `--port 0`, the OS picks the
/// number at the bind, and that line is the only place it is written down.
struct Boot {
    child: Child,
    port: u16,
    out_log: PathBuf,
    err_log: PathBuf,
}

impl Boot {
    /// Spawn the built `flowtilla` on a port the OS picks (`--port 0`) over this
    /// test's config, with `XDG_CACHE_HOME` and `RUST_LOG` set and both streams
    /// redirected into files in the scratch dir.
    fn start(dir: &Path, fake_port: u16) -> Self {
        // Before the spawn: every process the server starts, and every orphan
        // of one, stays in this test's own tree for `Drop`'s `reap_tree`.
        become_subreaper();
        let config = write_config(dir, fake_port);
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
fn request(method: &str, path: &str) -> Vec<u8> {
    format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nUser-Agent: lb5-alias-test\r\n\
         Accept: */*\r\nConnection: close\r\n\r\n"
    )
    .into_bytes()
}

/// Send `req` on a fresh socket and read the answer until EOF or until the
/// per-read [`READ_WAIT`] ends it. A refused connect is an empty answer, not a
/// panic: the health poll starts before the binary has bound its port. The
/// blocking socket lives on the blocking pool; the whole call is bounded by the
/// timeout it sets on itself.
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

/// Poll `GET /health` until it answers 200: the server only leaves the
/// start-up 503 once its registration has shown a model - for a non-lazy
/// config that is the eager first load having run. A binary that died is said
/// so with its log tails, which is where a refused `{alias}` shows up.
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
        let answer = raw(boot.port, request("GET", "/health")).await;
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
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// Poll `GET /metrics` until the model's row reads `loaded` (the core's
/// `model_statuses` figure, rule R5.6): the eager load has finished.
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
        let body = raw(boot.port, request("GET", "/metrics")).await;
        if payload_of(&body)
            .windows(b"\"loaded\"".len())
            .any(|w| w == b"\"loaded\"")
        {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "GET /metrics never showed the model loaded within {} s (last body: {}): {}",
            LOAD_WAIT.as_secs(),
            String::from_utf8_lossy(&payload_of(&body)),
            boot.tails()
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// The test's own SIGTERM to the flowtilla child it still owns (never reaped:
/// the pid can only be ours), then the bounded wait for its exit.
async fn stop_and_wait(boot: &mut Boot) -> ExitStatus {
    let pid = boot.child.id();
    if let Some(status) = boot.child.try_wait().expect("try_wait the flowtilla child") {
        return status;
    }
    Command::new("kill")
        .args(["-TERM", &pid.to_string()])
        .status()
        .expect("kill TERM on our own child");
    let deadline = tokio::time::Instant::now() + BOOT_WAIT;
    loop {
        if let Some(status) = boot.child.try_wait().expect("try_wait the flowtilla child") {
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

/// The test's end: SIGTERM the flowtilla child and wait (bounded) for the
/// clean exit, end the fake, then the two no-orphan checks - the fake's own
/// listening socket is closed, and no live process is left in this test's own
/// tree ([`assert_tree_ended`]).
///
/// `fake_inodes` are what [`fake_listeners`] recorded while the fake was alive.
/// The first check used to bind the fake's port NUMBER again here, and with 30+
/// boot tests in parallel another test can hold that number: the bind then
/// fails although our fake is long gone (integrator 2026-12-10, lane D's
/// workspace run - the same check failed on a port another test had taken). The
/// fake is an in-process server, so the property worth waiting on is the
/// socket's and not the number's.
async fn finish(boot: &mut Boot, fake: fake::Fake, fake_inodes: &HashSet<u64>) {
    let status = stop_and_wait(boot).await;
    assert!(
        status.success(),
        "flowtilla ended by our SIGTERM with {status}, not success: {}",
        boot.tails()
    );
    fake.kill();
    drop(fake);
    wait_fake_socket_closed(fake_inodes).await;
    assert_tree_ended().await;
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

/// The eager start-up load of a profile whose argv carries `{alias}` launches
/// the child and reaches `loaded`: the backend fills the alias where it fills
/// the port (the model's name, the entry giving no `alias`), socat takes the
/// rendered word as its own `-lp` program name and ignores it, and the child's
/// `/proc/<pid>/cmdline` reads back the model's name where `{alias}` was.
///
/// Today this fails before the child ever runs: `plan_launch` filled only the
/// port, `render_argv` refused `{alias}` ("the launch has no alias yet; the
/// router assigns it before launching"), the start-up load answered that
/// refusal and the binary exited 1 - which is what `wait_health`'s own assert
/// reports, with the log tails.
#[tokio::test(flavor = "multi_thread")]
async fn the_eager_load_renders_the_alias_the_backend_fills() {
    require_socat();
    let started = std::time::Instant::now();
    let dir = scratch("the_eager_load_renders_the_alias_the_backend_fills");
    let fake = start(vec![health_route()]);
    let fake_inodes = fake_listeners(fake.port);
    let mut boot = Boot::start(&dir, fake.port);
    wait_health(&mut boot).await;
    wait_loaded(&mut boot).await;
    // The child itself: its argv is the rendered profile, so the alias the
    // backend filled is a word on its command line.
    let pid = boot.child.id();
    let kids = children_of(pid);
    let cmdlines: Vec<(u32, Vec<String>)> = kids.iter().map(|kid| (*kid, cmdline_of(*kid))).collect();
    let carried = cmdlines
        .iter()
        .any(|(_, words)| words.iter().any(|word| word == ALIAS_WORD));
    assert!(
        carried,
        "no child of the flowtilla process {pid} carries {ALIAS_WORD} - the model is {MODEL} \
         and the profile's argv asks for `-lp{{alias}}`: {:?} {}",
        cmdlines,
        boot.tails()
    );
    // The forwarder really carried the child's traffic: the fake saw the
    // readiness probe the backend polled it with.
    let seen = fake.requests();
    assert!(
        seen.iter().any(|s| s.method == "GET" && s.path == "/health"),
        "the fake saw no health probe of the child through the forwarder: {:?}",
        seen_lines(&seen)
    );
    finish(&mut boot, fake, &fake_inodes).await;
    eprintln!(
        "the_eager_load_renders_the_alias_the_backend_fills finished in {:?}",
        started.elapsed()
    );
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
