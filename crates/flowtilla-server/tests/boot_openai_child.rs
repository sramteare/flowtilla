//! Task LC5 run 4c: the boot tests of the real `flowtilla` binary on the HTTP
//! fake (plan §6 LC5: "flowtilla boots on ... the HTTP fake; load, stream,
//! cancel, unload").
//!
//! Every test starts its own scripted fake (`flowtilla-engine`'s
//! `tests/fake_openai/fake.rs`), writes its own one-profile `--config` whose
//! `openai_child` profile launches a real `socat` forwarder
//! (`TCP-LISTEN:{port} -> TCP:<fake>`), spawns the built `flowtilla` binary on
//! a free port with its stdout/stderr in files, and drives it over plain
//! HTTP/1.1 (`Connection: close`) written by hand: the server crate's
//! dev-dependencies hold no HTTP client and none is added.
//!
//! The rules of the run: no `/tmp` (every file lives under
//! `logs/tmp/lc5-boot-<test name>`), no port 8000/8013 (free ports come from
//! binding `127.0.0.1:0`), every wait bounded, and only this test's own
//! process tree is ever signalled: the test process is a child subreaper
//! (`support/proc_guard.rs`, one test per process under nextest), and the
//! `Boot`'s `Drop` kills and reaps that tree - no pid list, no sweep by port
//! or name. Each test ends by ending its own `flowtilla` child with SIGTERM
//! and asserting the fake's listening socket is closed and no live process is
//! left in its tree.
//!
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
use std::time::Duration;

use fake::{load, sse_steps, start, Fake, Resp, Route, Step};
use proc_guard::{become_subreaper, descendants, end_tree, own_pid, reap_tree, REAP_WAIT};
use serde_json::json;

/// The bound of waiting for the binary to boot (`/health` 200) and of waiting
/// for it to exit after our own SIGTERM.
const BOOT_WAIT: Duration = Duration::from_secs(30);
/// The bound of the eager load becoming visible (`/metrics` says `loaded`).
const LOAD_WAIT: Duration = Duration::from_secs(30);
/// The bound of one raw socket read: no request of these tests may go quiet
/// for longer than the server's own queue beat plus the fake's answer.
const READ_WAIT: Duration = Duration::from_secs(20);
/// The grace a stopped `socat` may take to disappear (the stop ladder, plus
/// forked forwarders closing with the dropped connections).
const SOCAT_GRACE: Duration = Duration::from_secs(20);

/// The first delta's content of the recorded fixture stream (`chat_stream_ok`),
/// written split so the `typos` gate leaves the fixture's own word alone.
macro_rules! first_delta {
    () => {
        concat!("He", "l")
    };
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
/// for the child's readiness. The profile carries no `slots`/`metrics`/`sleep`
/// endpoint, so `/health` and `/v1/chat/completions` are all the child backend
/// ever asks of the fake (`openai_child/probe.rs`, `openai_child/backend.rs`).
fn health_route() -> Route {
    let loading = vec![Step::Send(engine_fixture("health_loading.resp"))];
    let ready = vec![Step::Send(engine_fixture("health_ok.resp"))];
    Route::get("/health", vec![loading, ready])
}

/// A scratch dir of one test under `logs/tmp/` (the task rule: no `/tmp`, no
/// `/dev/null`; `logs/` is git-ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/lc5-boot")
        .join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// `socat` is required for the boot tests: a PATH search names it, a missing
/// one is a failure, never a skip. The fake's `fixture` helper resolves
/// against this crate's `tests/data`, which holds none of the fake's fixtures,
/// so it stays referenced here and no part of the shared fake reads dead.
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
}

/// The one-profile, one-model `--config` the binary boots on: the profile's
/// child is a loopback-only `socat` forwarder from the port the launcher hands
/// `{port}` to the fake's port, the health pair is the llama.cpp statuses, and
/// the caps are all off. Paths in the file resolve against the file's dir, so
/// `m.gguf` names `<scratch>/m.gguf` (the fake never sees the path).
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

/// The B6 fail-once engine script (the reproduction's `engine.sh`, made
/// self-contained): the FIRST launch touches the marker and exits 3 before it
/// serves anything - the start-up race's failed first launch - and every later
/// launch forwards the port the launcher handed to the fake. The port arrives as
/// `$1` (the config's argv renders `{port}` into it); the marker is the scratch
/// dir's own, so each run of the test starts with no marker.
fn write_failonce_engine(dir: &Path, fake_port: u16) -> PathBuf {
    let script = dir.join("engine.sh");
    let marker = dir.join("launched");
    let text = format!(
        "#!/bin/sh\n\
         # The first launch fails before it serves; every later launch forwards.\n\
         if [ ! -f \"{marker}\" ]; then\n\
         \x20 touch \"{marker}\"\n\
         \x20 exit 3\n\
         fi\n\
         exec socat TCP-LISTEN:$1,bind=127.0.0.1,reuseaddr,fork TCP:127.0.0.1:{fake_port}\n",
        marker = marker.display(),
        fake_port = fake_port,
    );
    fs::write(&script, text).expect("the engine script writes");
    script
}

/// The one-profile, one-model `--config` the fail-once boot test starts on: the
/// profile's child is the fail-once script (the first launch exits 3, every later
/// launch forwards `{port}` to the fake), the health pair is the llama.cpp
/// statuses, and the caps are all off. The script path is absolute (the scratch
/// dir's own), so it resolves whatever the config's dir is.
fn write_failonce_config(dir: &Path, fake_port: u16) -> PathBuf {
    let script = write_failonce_engine(dir, fake_port);
    let config = json!({
        "version": 2,
        "server": {},
        "engine": {},
        "profiles": [{
            "name": "failonce",
            "argv": ["sh", script.display().to_string(), "{port}"],
            "env": [],
            "health": {"path": "/health", "loading_status": [503], "ready_status": 200},
            "stop": "signals",
            "caps": {"tools": false, "grammar": false, "logprobs": false,
                     "vision": false, "prompt_cache": false, "multi_card": "one"},
        }],
        "models": [{"model": "m.gguf", "alias": "m",
                    "backend": "openai_child", "profile": "failonce"}],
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
        let config = write_config(dir, fake_port);
        Self::spawn(dir, &config)
    }

    /// Spawn the built `flowtilla` on `--port 0` over the caller's config: the
    /// B6 fail-once test writes its own.
    fn spawn(dir: &Path, config: &Path) -> Self {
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

/// One hand-written HTTP/1.1 request with `Connection: close`; POSTs carry
/// the JSON body with its `Content-Length`.
fn request(method: &str, path: &str, body: Option<&str>) -> Vec<u8> {
    let mut head = match body {
        Some(text) => format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nUser-Agent: lc5-boot-test\r\n\
             Accept: */*\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
             Connection: close\r\n\r\n",
            text.len()
        ),
        None => format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nUser-Agent: lc5-boot-test\r\n\
             Accept: */*\r\nConnection: close\r\n\r\n"
        ),
    };
    if let Some(text) = body {
        head.push_str(text);
    }
    head.into_bytes()
}

/// Send `req` on a fresh socket and read the answer until EOF, until
/// `stop_at` appears in what was read (the stream cases: the socket is closed
/// the moment the marker lands, which is the client hanging up), or until the
/// per-read [`READ_WAIT`] ends it. A refused connect is an empty answer, not
/// a panic: the health poll starts before the binary has bound its port. The
/// blocking socket lives on the blocking pool; the whole call is bounded by
/// the timeout it sets on itself.
async fn raw(port: u16, req: Vec<u8>, stop_at: Option<Vec<u8>>) -> Vec<u8> {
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
                Ok(n) => {
                    data.extend_from_slice(&buf[..n]);
                    if let Some(needle) = &stop_at {
                        if !needle.is_empty() && data.windows(needle.len()).any(|w| w == needle) {
                            break;
                        }
                    }
                }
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
/// so with its log tails.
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
        let answer = raw(boot.port, request("GET", "/health", None), None).await;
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
        let body = raw(boot.port, request("GET", "/metrics", None), None).await;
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

/// The test's own SIGTERM to the flowtilla child it still owns (never
/// reaped: the pid can only be ours), then the bounded wait for its exit.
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
async fn finish(boot: &mut Boot, fake: Fake, fake_inodes: &HashSet<u64>) {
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

/// The streamed chat POST, read up to `stop_at` (the first `data:` of the
/// slow stream) or to `[DONE]` (the full one).
async fn chat_stream(boot: &Boot, body: &str, stop_at: &[u8]) -> Vec<u8> {
    raw(
        boot.port,
        request("POST", "/v1/chat/completions", Some(body)),
        Some(stop_at.to_vec()),
    )
    .await
}

/// (a) The binary boots on the fake, the no-`--lazy` config eager-loads the
/// model, and a streamed chat rides the SSE through `socat` to the fake and
/// back: the answer carries the fake's chunk contents and `[DONE]`, and the
/// fake itself recorded the chat POST - under the model alias `m` (the
/// launch spec the server was given), `application/json`, on the chat path.
#[tokio::test(flavor = "multi_thread")]
async fn boots_loads_and_streams() {
    require_socat();
    let started = std::time::Instant::now();
    let dir = scratch("boots_loads_and_streams");
    let chat = sse_steps(&engine_fixture("chat_stream_ok.sse"));
    let fake = start(vec![health_route(), Route::post("/v1/chat/completions", vec![chat])]);
    let fake_inodes = fake_listeners(fake.port);
    let mut boot = Boot::start(&dir, fake.port);
    wait_health(&mut boot).await;
    wait_loaded(&mut boot).await;
    let answer = chat_stream(
        &boot,
        r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true}"#,
        b"[DONE]",
    )
    .await;
    let text = String::from_utf8_lossy(&answer).into_owned();
    assert_eq!(status_of(&answer), Some(200), "the streamed chat answered: {text}");
    assert!(text.contains("text/event-stream"), "the answer is SSE: {text}");
    assert!(
        text.contains(first_delta!()) && text.contains("lo"),
        "the fake's chunks ride the stream: {text}"
    );
    let seen = fake.requests();
    let paths: Vec<String> = seen.iter().map(|s| format!("{} {}", s.method, s.path)).collect();
    let chat_seen = seen
        .iter()
        .find(|s| s.method == "POST" && s.path == "/v1/chat/completions")
        .unwrap_or_else(|| panic!("the fake saw no chat POST, only {paths:?}: {}", boot.tails()));
    assert!(
        chat_seen.query.is_empty(),
        "the chat POST carried a query {}: {}",
        chat_seen.query,
        boot.tails()
    );
    let headers: Vec<String> = chat_seen
        .headers
        .iter()
        .map(|(name, value)| format!("{name}: {value}"))
        .collect();
    assert!(
        chat_seen
            .headers
            .iter()
            .any(|(name, value)| name == "content-type" && value.contains("application/json")),
        "the chat POST is not JSON: {headers:?}"
    );
    let body: serde_json::Value = serde_json::from_slice(&chat_seen.body).expect("the chat body is JSON");
    assert_eq!(
        body["model"],
        "m",
        "the child was served the model {} and not the alias the config gave: {}",
        body["model"],
        boot.tails()
    );
    finish(&mut boot, fake, &fake_inodes).await;
    eprintln!("boots_loads_and_streams finished in {:?}", started.elapsed());
}

/// (b) A cancelled stream leaves the server serving: the fake's first answer
/// trickles (one chunk, then a stall, then a close), the client reads the
/// first `data:` and hangs up, and the next request - a plain, non-streamed
/// chat - completes normally within its bound, with the whole answer.
#[tokio::test(flavor = "multi_thread")]
async fn a_cancelled_stream_leaves_the_server_serving() {
    require_socat();
    let started = std::time::Instant::now();
    let dir = scratch("a_cancelled_stream_leaves_the_server_serving");
    let first_chunk = concat!(
        "data: {\"id\":\"chatcmpl-slow\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,",
        "\"model\":\"m.gguf\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"",
        first_delta!(),
        "\"},",
        "\"finish_reason\":null}]}\n\n"
    );
    let slow = vec![
        Step::SseHead(200),
        Step::Chunk(first_chunk.as_bytes().to_vec()),
        Step::Stall(Duration::from_secs(1)),
        Step::Close,
    ];
    let fast = sse_steps(&engine_fixture("chat_stream_ok.sse"));
    let fake = start(vec![
        health_route(),
        Route::post("/v1/chat/completions", vec![slow, fast]),
    ]);
    let fake_inodes = fake_listeners(fake.port);
    let mut boot = Boot::start(&dir, fake.port);
    wait_health(&mut boot).await;
    wait_loaded(&mut boot).await;
    // The answer opens with the server's own empty role chunk; the read ends
    // at the fake's first content chunk, before the fake's stall reaches its
    // close, and the socket is dropped here: the client hangs up mid-stream.
    let first = chat_stream(
        &boot,
        r#"{"model":"m","messages":[{"role":"user","content":"slow one"}],"stream":true}"#,
        first_delta!().as_bytes(),
    )
    .await;
    let first_text = String::from_utf8_lossy(&first).into_owned();
    assert!(
        first_text.contains(first_delta!()) && !first_text.contains("[DONE]"),
        "the first stream opened with the slow chunk and was cut by us: {first_text}"
    );
    drop(first);
    let body = raw(
        boot.port,
        request(
            "POST",
            "/v1/chat/completions",
            Some(r#"{"model":"m","messages":[{"role":"user","content":"again"}]}"#),
        ),
        None,
    )
    .await;
    let text = String::from_utf8_lossy(&body).into_owned();
    assert_eq!(
        status_of(&body),
        Some(200),
        "the second request after the cancel: {text}"
    );
    assert!(text.contains("Hello!"), "the second answer is the full text: {text}");
    finish(&mut boot, fake, &fake_inodes).await;
    eprintln!(
        "a_cancelled_stream_leaves_the_server_serving finished in {:?}",
        started.elapsed()
    );
}

/// (c) Unload ends the child and stop is clean: after the eager load and one
/// completed stream, `POST /v1/unload` for the model answers `unloaded`; no
/// `socat` child of the flowtilla process we own survives it; and the SIGTERM
/// we send to OUR child ends it with status 0.
///
/// The stream before the unload is load-bearing, not decoration: the eager
/// start-up load is a `Preload`, and a granted `Preload` turn runs on its
/// engine until it leaves (morning-questions Q11's default (a), `may_end`'s
/// `turn_runs_on`), so on this tree a model that was only preloaded answers
/// every `/v1/unload` with 409 `model_busy`. A completed request turn leaves
/// (T11) and frees the engine, exactly the shape that was streamed on a live
/// Python router before an unload.
#[tokio::test(flavor = "multi_thread")]
async fn unload_ends_the_child_and_stop_is_clean() {
    require_socat();
    let started = std::time::Instant::now();
    let dir = scratch("unload_ends_the_child_and_stop_is_clean");
    let chat = sse_steps(&engine_fixture("chat_stream_ok.sse"));
    let fake = start(vec![health_route(), Route::post("/v1/chat/completions", vec![chat])]);
    let fake_inodes = fake_listeners(fake.port);
    let mut boot = Boot::start(&dir, fake.port);
    wait_health(&mut boot).await;
    wait_loaded(&mut boot).await;
    let streamed = chat_stream(
        &boot,
        r#"{"model":"m","messages":[{"role":"user","content":"free the engine"}],"stream":true}"#,
        b"[DONE]",
    )
    .await;
    assert!(
        String::from_utf8_lossy(&streamed).contains("[DONE]"),
        "the stream that frees the engine for the unload: {}",
        boot.tails()
    );
    // The unload: a `model_busy` 409 right behind the stream means the core
    // still ends the turn, so the POST is retried under a bound; any other
    // answer than the 200 `unloaded` is the failure.
    let deadline = tokio::time::Instant::now() + LOAD_WAIT;
    let body = loop {
        let answer = raw(boot.port, request("POST", "/v1/unload", Some(r#"{"model":"m"}"#)), None).await;
        if status_of(&answer) == Some(409) {
            assert!(
                tokio::time::Instant::now() < deadline,
                "the /v1/unload stayed model_busy within {} s: {} {}",
                LOAD_WAIT.as_secs(),
                String::from_utf8_lossy(&answer),
                boot.tails()
            );
            tokio::time::sleep(Duration::from_millis(100)).await;
        } else {
            break answer;
        }
    };
    let text = String::from_utf8_lossy(&body).into_owned();
    assert_eq!(
        status_of(&body),
        Some(200),
        "the /v1/unload answer: {text} {}",
        boot.tails()
    );
    assert!(text.contains("unloaded"), "the /v1/unload answer: {text}");
    // After the unload the server is the only live process of this test's
    // tree: the socat it launched, and any forwarder that socat forked (which
    // the unload would orphan into this subreaper's tree, not out of it), are
    // gone.
    let pid = boot.child.id();
    let deadline = tokio::time::Instant::now() + LOAD_WAIT;
    let others = loop {
        let others: Vec<u32> = live_tree().into_iter().filter(|live| *live != pid).collect();
        if others.is_empty() || tokio::time::Instant::now() >= deadline {
            break others;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    };
    assert!(
        others.is_empty(),
        "processes {others:?} besides the flowtilla child {pid} are still alive after /v1/unload: {}",
        boot.tails()
    );
    let status = stop_and_wait(&mut boot).await;
    assert!(
        status.success(),
        "flowtilla exited by our SIGTERM with {status}, not 0: {}",
        boot.tails()
    );
    finish(&mut boot, fake, &fake_inodes).await;
    eprintln!(
        "unload_ends_the_child_and_stop_is_clean finished in {:?}",
        started.elapsed()
    );
}

/// A `Boot` dropped while its server runs - the path of every red test -
/// leaves no process of this test's tree alive: `Drop` kills and reaps the
/// server, its engine `socat` and anything they forked, with no stop asked
/// for and no port or name looked up (the ds-bp1 findings: the old `Drop`
/// read the child's children once and swept by the fake's port number, which
/// another test may hold by then).
#[tokio::test(flavor = "multi_thread")]
async fn a_dropped_boot_leaves_no_live_process_in_the_tree() {
    require_socat();
    let dir = scratch("a_dropped_boot_leaves_no_live_process_in_the_tree");
    let fake = start(vec![health_route()]);
    let mut boot = Boot::start(&dir, fake.port);
    wait_health(&mut boot).await;
    wait_loaded(&mut boot).await;
    let pid = boot.child.id();
    let before = live_tree();
    assert!(
        before.contains(&pid) && before.len() >= 2,
        "the running server {pid} and its engine are live in this test's tree before the drop: {before:?} {}",
        boot.tails()
    );
    // The drop runs inside `catch_unwind`: a drop that cannot end the tree
    // panics (`end_tree`), and the test must still end its tree itself before
    // it says so - code after a panicking drop would never run (ds-bp1-r6
    // LOW 2).
    let dropped = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(boot)));
    let left = live_tree();
    let unreaped = descendants(own_pid());
    let cleanup = reap_tree(REAP_WAIT);
    assert!(
        dropped.is_ok(),
        "the Boot's drop could not end the tree (its panic is above)"
    );
    assert!(cleanup.is_ok(), "the test's own cleanup reap: {cleanup:?}");
    assert!(
        left.is_empty(),
        "processes {left:?} of this test's tree outlived the Boot's drop"
    );
    assert!(
        unreaped.is_empty(),
        "the drop reaped every process of this test's tree, zombies included: {unreaped:?}"
    );
    fake.kill();
}

/// B6 (the start-up race): a fake engine that fails its FIRST launch once and
/// succeeds on the retry ends with the server up. The first launch exits 3 before
/// it serves anything; the eager start-up load retries it - the `Loading` pid the
/// spawn left is the evidence the engine had a process, on a fresh generation the
/// backend has not spent - the second launch forwards to the fake and answers
/// ready, and the server serves on instead of exiting 1.
///
/// Before the fix the first failure was fatal: the actor's `ProcessExited` report
/// could take the pid tree out of the books before the op's failure was handled,
/// the retry was dropped for want of "a process to retry on", the model's row read
/// `failed`, and the eager load stopped the server with the Python's exit code 1
/// (the reproduction's "the eager start-up load failed ... stopping with exit code
/// 1"). `wait_health`/`wait_loaded` fail loudly if the binary exits first.
#[tokio::test(flavor = "multi_thread")]
async fn a_first_launch_that_fails_once_is_retried_and_the_server_comes_up() {
    require_socat();
    let started = std::time::Instant::now();
    let dir = scratch("a_first_launch_that_fails_once_is_retried_and_the_server_comes_up");
    let chat = sse_steps(&engine_fixture("chat_stream_ok.sse"));
    let fake = start(vec![health_route(), Route::post("/v1/chat/completions", vec![chat])]);
    let fake_inodes = fake_listeners(fake.port);
    let config = write_failonce_config(&dir, fake.port);
    let mut boot = Boot::spawn(&dir, &config);
    // The server comes up despite the failed first launch: the retry lands and the
    // model loads. A binary that died on the first failure fails here, naming its
    // log tails.
    wait_health(&mut boot).await;
    wait_loaded(&mut boot).await;
    // And it really serves: a streamed chat rides the SSE through the retried
    // engine's socat forwarder to the fake and back.
    let answer = chat_stream(
        &boot,
        r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true}"#,
        b"[DONE]",
    )
    .await;
    let text = String::from_utf8_lossy(&answer).into_owned();
    assert_eq!(status_of(&answer), Some(200), "the streamed chat answered: {text}");
    assert!(text.contains("[DONE]"), "the stream completed: {text}");
    finish(&mut boot, fake, &fake_inodes).await;
    eprintln!(
        "a_first_launch_that_fails_once_is_retried_and_the_server_comes_up finished in {:?}",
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
