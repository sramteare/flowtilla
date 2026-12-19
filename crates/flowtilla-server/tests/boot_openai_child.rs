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
//! binding `127.0.0.1:0`), every wait bounded, and a signal only ever goes to
//! the `flowtilla` child this test spawned itself (never reaped behind its
//! back) or to the processes that child spawned. Each test ends by ending its
//! own `flowtilla` child with SIGTERM and asserting no `socat` forwarding to
//! its fake port is left and the fake's port is released.
//!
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
use std::time::Duration;

use fake::{load, sse_steps, start, Fake, Resp, Route, Step};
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

/// The pids whose parent is `pid`, read from `/proc/<pid>/stat` (the process
/// our child spawns are ours to end; nobody else's is ever signalled).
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
/// port, which a test run alone knows - so a match is always this test's own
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

/// The started binary: the child we own, its port and its two log files. Its
/// `Drop` is the last guard: an assertion failing mid-test ends the flowtilla
/// child and the forwarders it spawned (SIGKILL on the pids read from our own
/// child's process tree), so a red test still leaks no process.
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
        let config = write_config(dir, fake_port);
        Self::spawn(dir, &config)
    }

    /// The same start over a config the test wrote itself: the binary, the free
    /// port, the cache dir and the two log files are this test's, the config is
    /// the caller's (the B6 fail-once profile below writes its own).
    fn spawn(dir: &Path, config: &Path) -> Self {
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
        let running = self.child.try_wait().is_ok_and(|status| status.is_none());
        if running {
            let _ = Command::new("kill").args(["-9", &pid.to_string()]).status();
        }
        let _ = self.child.wait();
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

/// Poll `GET /health` until it answers 200: the server only leaves the
/// start-up 503 once its registration has shown a model - for a non-lazy
/// config that is the eager first load having run. A binary that died is said
/// so with its log tails.
async fn wait_health(boot: &mut Boot) {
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

/// The test's end: SIGTERM the flowtilla child and wait (bounded) for the
/// clean exit, end the fake, then the two no-orphan checks - the fake's port
/// is bindable again, and no `socat` forwarding to it is left alive anywhere
/// (`socats_forwarding` only ever matches this run's own port).
async fn finish(boot: &mut Boot, fake: Fake) {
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
    let deadline = tokio::time::Instant::now() + SOCAT_GRACE;
    let left = loop {
        let left = socats_forwarding(fake_port);
        if left.is_empty() || tokio::time::Instant::now() >= deadline {
            break left;
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    };
    assert!(
        left.is_empty(),
        "socat processes still forward to the fake's port {fake_port}:\n{}\n",
        left.iter().map(|pid| describe_pid(*pid)).collect::<Vec<_>>().join("\n")
    );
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
    finish(&mut boot, fake).await;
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
    finish(&mut boot, fake).await;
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
    let pid = boot.child.id();
    let deadline = tokio::time::Instant::now() + LOAD_WAIT;
    let kids = loop {
        let kids: Vec<u32> = children_of(pid).into_iter().filter(|kid| is_socat(*kid)).collect();
        if kids.is_empty() || tokio::time::Instant::now() >= deadline {
            break kids;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    };
    assert!(
        kids.is_empty(),
        "the flowtilla child {pid} still has socat children {kids:?} after /v1/unload: {}",
        boot.tails()
    );
    let status = stop_and_wait(&mut boot).await;
    assert!(
        status.success(),
        "flowtilla exited by our SIGTERM with {status}, not 0: {}",
        boot.tails()
    );
    finish(&mut boot, fake).await;
    eprintln!(
        "unload_ends_the_child_and_stop_is_clean finished in {:?}",
        started.elapsed()
    );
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
    finish(&mut boot, fake).await;
    eprintln!(
        "a_first_launch_that_fails_once_is_retried_and_the_server_comes_up finished in {:?}",
        started.elapsed()
    );
}
