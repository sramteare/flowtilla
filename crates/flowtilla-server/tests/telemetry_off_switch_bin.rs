//! TM12 T1 (lane E): the boot-time telemetry OFF switch in the STARTED
//! `flowtilla` binary - the measurement switch that exists only for TM12's
//! overhead record: with `FLOWTILLA_TELEMETRY=off` the server boots without
//! telemetry, and everything that is NOT telemetry must answer exactly as the
//! ON server answers it.
//!
//! `live_routes_tm10b2b_bin.rs` proves the live routes are mounted in the
//! started binary; this file proves the other half of the switch: that with
//! the exact word `off` they are not (and neither are the sampler, the hub,
//! the monitor rings nor the engine-log tails), that the boot says so exactly
//! once on stderr, and that no other value turns it off.
//!
//! Python: `basalt @ 0db0a4faa serve/server.py` 816 - Python has NO off
//! switch: the sampler starts unconditionally at server start. This is
//! Flowtilla-only: a measurement switch used only by TM12's overhead record
//! (docs/cutover/telemetry-overhead.md), documented in `main.rs` as
//! `rust_differs`, not in `--help` and not a CLI flag.
//!
//! THE RIG is `live_routes_tm10b2b_bin.rs`'s, copied: the same fake
//! (`flowtilla-engine`'s `tests/fake_openai/fake.rs`, shared through `#[path]`),
//! the same one-profile `--config` whose child is a real `socat` forwarder from
//! the port the launcher hands `{port}` to the fake's port, the built binary
//! spawned with its stdout and stderr in files, plain hand-written HTTP/1.1
//! (`Connection: close`) as the only client, the shared port-race helper
//! (`support/boot_port.rs`), and the same `Drop` guard, so a red test leaks no
//! process. ONE ADAPTATION, named: the fake also answers
//! `/v1/chat/completions` with the recorded `chat_stream_ok.sse` fixture, as
//! `boot_openai_child.rs` scripts it, because the same-answer test sends one
//! non-streamed chat request - the backend always asks the engine with
//! `"stream": true` (`openai_child/stream.rs` 783), so a non-streamed client's
//! collect rides that SSE and the server answers the one `chat.completion`
//! body below.
//!
//! The rules of the run are the boot rig's: no `/tmp` (every file lives under
//! `logs/tmp/tm12-off-bin/<test name>`), no port 8000/8013 (free ports come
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

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::Duration;

use fake::{load, sse_steps, start, Resp, Route, Step};
use serde_json::{json, Value};

/// The bound of waiting for the binary to boot (`/health` 200) and of waiting
/// for it to exit after our own SIGTERM.
const BOOT_WAIT: Duration = Duration::from_secs(30);
/// The bound of one raw socket read.
const READ_WAIT: Duration = Duration::from_secs(20);
/// The poll inside those bounds.
const POLL: Duration = Duration::from_millis(100);
/// The model's name: the config's one entry gives no `alias`, so the name is
/// the model file's own, and the fake never sees the path.
const MODEL: &str = "tm12off.gguf";
/// The line the child writes to its log before it forwards: the rig's child is
/// `socat`, which writes nothing to its own stdout, and the child's log is
/// where its stdout and stderr land (`process/spawn.rs` 336-342, 366-375).
const CHILD_LINE: &str = "tm12off child log line";
/// The load bar the child writes ahead of it: the tail's skip drops exactly
/// these (`load_progress` answers `Some`).
const CHILD_BAR: &str = "basalt load: weights 1 4";
/// The boot warning's fixed phrase: the one line the OFF boot says, naming
/// what does not run and is not served; the tests count this phrase on stderr.
const WARN_PHRASE: &str = "telemetry OFF (FLOWTILLA_TELEMETRY=off)";
/// The one non-streamed chat POST the same-answer test sends: the model the
/// config names, one user message, `stream: false`. The flag is the client's
/// only: the backend asks the engine with `"stream": true` and collects the
/// stream into the one body.
fn chat_request() -> String {
    format!(r#"{{"model":"{MODEL}","messages":[{{"role":"user","content":"hi"}}],"stream":false}}"#)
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

/// The fake's chat answer: the recorded `chat_stream_ok.sse` fixture, as
/// `boot_openai_child.rs` scripts it. Its usage chunk carries the `timings`
/// figures the collected body ends with.
fn chat_route() -> Route {
    Route::post(
        "/v1/chat/completions",
        vec![sse_steps(&engine_fixture("chat_stream_ok.sse"))],
    )
}

/// A scratch dir of one test under `logs/tmp/` (the task rule: no `/tmp`, no
/// `/dev/null`; `logs/` is git-ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/tm12-off-bin")
        .join(name);
    let _ = fs::remove_dir_all(&dir);
    settled(fs::create_dir_all(&dir), "the scratch dir creates under logs/tmp");
    dir
}

/// `socat` is required for the boot tests: a PATH search names it, a missing
/// one is a failure, never a skip.
///
/// The shared fake is copied whole into this test binary and this file scripts
/// none of its streaming half beyond [`chat_route`], so the parts it does not
/// reach are referenced here and no part of the fake reads dead in this
/// binary - the reason the copied rig's `require_socat` keeps `fixture` alive
/// the same way.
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
/// file's dir, so `tm12off.gguf` names `<scratch>/tm12off.gguf` (the fake never
/// sees the path). The entry gives no `alias`: the model's name is its file's
/// name, which is also the log file's stem.
fn write_config(dir: &Path, fake_port: u16) -> PathBuf {
    let config = json!({
        "version": 2,
        "server": {},
        "engine": {},
        "profiles": [{
            "name": "fakechild",
            "argv": ["/bin/sh", "-c",
                     format!("printf '{CHILD_BAR}\\n{CHILD_LINE}\\n'; exec socat TCP-LISTEN:{{port}},bind=127.0.0.1,reuseaddr,fork TCP:127.0.0.1:{fake_port}")],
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

/// The started binary: the child we own, its port, the fake's port and its two
/// log files. Its `Drop` is the last guard: an assertion failing mid-test ends
/// the `flowtilla` child and the forwarders it spawned (SIGKILL on the pids read
/// from our own child's process tree and on every stray forwarding to this
/// test's fake port), so a red test still leaks no process.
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
    /// (`startup/mod.rs` 103-113). `telemetry` is the `FLOWTILLA_TELEMETRY`
    /// value the child sees: `None` REMOVES the variable (the ON default -
    /// the switch reads it once at boot, `main.rs`'s `telemetry_switch_off`),
    /// `Some(value)` sets it to exactly that value.
    fn start(dir: &Path, fake_port: u16, api_key: &str, telemetry: Option<&str>) -> Self {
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
                match telemetry {
                    Some(value) => {
                        command.env("FLOWTILLA_TELEMETRY", value);
                    }
                    None => {
                        command.env_remove("FLOWTILLA_TELEMETRY");
                    }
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
fn request(method: &str, port: u16, path: &str, headers: &[(&str, &str)], body: &[u8]) -> Vec<u8> {
    let mut raw = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUser-Agent: tm12-off-bin-test\r\nAccept: */*\r\nConnection: close\r\n"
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
/// bindable again, and no `socat` forwarding to it is left alive anywhere.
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
        let left = socats_forwarding(fake_port);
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

/// Boot the rig once for one test: the fake (the health pair plus the chat
/// fixture), the binary with `telemetry` as its `FLOWTILLA_TELEMETRY` value,
/// and the `/health` wait. The scratch dir comes back with it. `api_key` is
/// the server's key (empty: the keyless server).
async fn booted(name: &str, api_key: &str, telemetry: Option<&str>) -> (Boot, fake::Fake, PathBuf) {
    require_socat();
    let dir = scratch(name);
    let fake = start(vec![health_route(), chat_route()]);
    let mut boot = Boot::start(&dir, fake.port, api_key, telemetry);
    wait_health(&mut boot).await;
    (boot, fake, dir)
}

/// One boot with `telemetry` (`None`: the variable unset, the ON default), one
/// non-streamed chat POST of [`chat_request`], and the 200 answer's body as
/// JSON plus the boot's stderr. The body is asserted to BE the fixture's
/// collected answer - the `chat.completion` object and the joined content - so
/// a same-answer comparison below is never two error bodies passing as equal.
/// The stderr lets the caller confirm the boot's mode (the OFF warning line).
async fn chat_body(name: &str, telemetry: Option<&str>) -> (Value, String) {
    let (mut boot, fake, _dir) = booted(name, "", telemetry).await;
    let answer = raw(
        boot.port,
        request(
            "POST",
            boot.port,
            "/v1/chat/completions",
            &[("Content-Type", "application/json")],
            chat_request().as_bytes(),
        ),
    )
    .await;
    assert_eq!(
        status_of(&answer),
        Some(200),
        "the non-streamed chat did not answer 200: {}",
        boot.tails()
    );
    let body = json_of(&answer);
    assert_eq!(
        body["object"],
        json!("chat.completion"),
        "the chat body is not a chat.completion: {body}: {}",
        boot.tails()
    );
    assert_eq!(
        body["choices"][0]["message"]["content"],
        json!("Hello!"),
        "the chat body does not carry the fixture's joined content: {body}: {}",
        boot.tails()
    );
    // The ask really rode through socat to the fake: one chat POST, JSON, no
    // query, and the engine's own view of it is a JSON object - the request
    // handling the switch must not change is the handling that reached here.
    let seen = fake.requests();
    let chat_seen = seen
        .iter()
        .find(|s| s.method == "POST" && s.path == "/v1/chat/completions")
        .unwrap_or_else(|| panic!("the fake saw no chat POST: {}", boot.tails()));
    assert!(
        chat_seen.query.is_empty(),
        "the chat POST carried a query {}: {}",
        chat_seen.query,
        boot.tails()
    );
    assert!(
        chat_seen
            .headers
            .iter()
            .any(|(name, value)| name == "content-type" && value.contains("application/json")),
        "the chat POST is not JSON: {:?}: {}",
        chat_seen.headers,
        boot.tails()
    );
    let ask: Value = settled(
        serde_json::from_slice(&chat_seen.body),
        "the engine's chat body is JSON",
    );
    assert!(
        ask.is_object(),
        "the engine's chat body is not an object: {ask}: {}",
        boot.tails()
    );
    finish(&mut boot, fake).await;
    let err = settled(fs::read_to_string(&boot.err_log), "the stderr log reads");
    (body, err)
}

/// The body without the per-request fields that always differ, NAMED here:
/// - `id`: the answer's own `chatcmpl-` id, a per-boot turn counter
///   (`routes/turn.rs`'s `answer_meta` through `ChatFormat::id`),
/// - `created`: the second the answer was made - the server's clock at the
///   answer, not the fixture's figure (`routes/turn.rs`'s `answer_meta`).
///
/// `timings` is NOT removed: it is the fixture's fixed figures passed through
/// the SSE usage chunk (`chat_stream_ok.sse`, read by `openai_child/stream.rs`'s
/// `timings_of`), so it does not differ between boots and is COMPARED - removing
/// it would only weaken rule 3.
fn without_per_request_fields(body: &Value) -> Value {
    let mut value = body.clone();
    if let Some(object) = value.as_object_mut() {
        object.remove("id");
        object.remove("created");
    }
    value
}

/// The same chat answer with telemetry ON and OFF: boot ON (the variable
/// unset), send [`chat_request`], keep the response body; boot again with
/// `FLOWTILLA_TELEMETRY=off`, send the same request; the two bodies are equal
/// after [`without_per_request_fields`] removes the per-request fields that
/// always differ (`id`, `created` - named there; `timings` is compared, not
/// removed). Rule 3 of the switch: OFF changes NOTHING except telemetry.
#[tokio::test(flavor = "multi_thread")]
async fn a_chat_answers_the_same_with_telemetry_on_and_off() {
    let (on, on_err) = chat_body("tm12_chat_same_on", None).await;
    let (off, _off_err) = chat_body("tm12_chat_same_off", Some("off")).await;
    let on_warn = on_err.matches(WARN_PHRASE).count();
    assert_eq!(
        on_warn, 0,
        "the ON boot (FLOWTILLA_TELEMETRY unset) said the OFF warning line {on_warn} time(s), so it is not ON:\n{on_err}"
    );
    assert_eq!(
        without_per_request_fields(&on),
        without_per_request_fields(&off),
        "the chat answer differs with telemetry off:\non:  {on}\noff: {off}"
    );
}

/// The thread name the hub runs under, as `/proc/<pid>/task/*/comm` shows it:
/// Linux cuts a thread name to 15 bytes, so `telemetry/mod.rs`'s
/// `flowtilla-telemetry` reads `flowtilla-telem`. The hub holds the monitor
/// rings.
const HUB_THREAD: &str = "flowtilla-telem";
/// The hardware sampler's thread, cut the same way: `telemetry/hw.rs`'s
/// `flowtilla-hw-sampler` reads `flowtilla-hw-sa`.
const SAMPLER_THREAD: &str = "flowtilla-hw-sa";
/// Every thread the sampler runs (`flowtilla-hw-sampler`, `-read`, `-static`)
/// starts with this.
const HW_THREAD_PREFIX: &str = "flowtilla-hw-";

/// The names of the live threads of `pid`, from `/proc/<pid>/task/*/comm`
/// (cut to 15 bytes, see [`HUB_THREAD`]); empty when the process is gone.
fn thread_names(pid: u32) -> Vec<String> {
    let Ok(entries) = fs::read_dir(format!("/proc/{pid}/task")) else {
        return Vec::new();
    };
    entries
        .flatten()
        .filter_map(|entry| fs::read_to_string(entry.path().join("comm")).ok())
        .map(|name| name.trim_end().to_owned())
        .collect()
}

/// The control of the observation below: an ON boot (the variable unset) runs
/// the hub thread and the hardware sampler thread, so their absence in the OFF
/// boot is a finding and not a blind spot of [`thread_names`].
#[tokio::test(flavor = "multi_thread")]
async fn telemetry_on_runs_the_hub_and_sampler_threads() {
    let (mut boot, fake, _dir) = booted("tm12_on_threads", "", None).await;
    let threads = thread_names(boot.child.id());
    assert!(
        threads.iter().any(|name| name == HUB_THREAD),
        "an ON boot runs no {HUB_THREAD} thread: {threads:?}: {}",
        boot.tails()
    );
    assert!(
        threads.iter().any(|name| name == SAMPLER_THREAD),
        "an ON boot runs no {SAMPLER_THREAD} thread: {threads:?}: {}",
        boot.tails()
    );
    finish(&mut boot, fake).await;
}

/// The OFF boot says so exactly once and serves no live route: stderr carries
/// the warning line exactly once; the four live routes (`/api/logs`,
/// `/api/logs/stream`, `/api/monitor`, `/api/monitor/clear`) answer what
/// a `None` `LiveRoutes` field answers - the routes are unmounted (`routes::app`
/// mounts them only `if let Some`), so the fallback's 404
/// `{"error": {"message": "not found"}}` is the answer.
#[tokio::test(flavor = "multi_thread")]
async fn telemetry_off_says_so_once_and_serves_no_live_routes() {
    let (mut boot, fake, _dir) = booted("tm12_off_warn_and_404", "", Some("off")).await;
    let err = settled(fs::read_to_string(&boot.err_log), "the stderr log reads");
    let count = err.matches(WARN_PHRASE).count();
    assert_eq!(
        count,
        1,
        "the warning line is not on stderr exactly once ({count}): {}",
        boot.tails()
    );
    for (method, path) in [
        ("GET", "/api/logs"),
        ("GET", "/api/monitor"),
        ("GET", "/api/logs/stream"),
        ("POST", "/api/monitor/clear"),
    ] {
        let answer = raw(boot.port, request(method, boot.port, path, &[], &[])).await;
        assert_eq!(
            status_of(&answer),
            Some(404),
            "{method} {path} with telemetry off is not the None field's 404: {}",
            boot.tails()
        );
        assert_eq!(
            json_of(&answer),
            json!({"error": {"message": "not found"}}),
            "{method} {path} with telemetry off is not the fallback's not-found body: {}",
            boot.tails()
        );
    }
    // What the warning claims: no hub (it holds the monitor rings) and no
    // sampler run. The engine-log tails are tokio tasks on the blocking pool
    // and leave no thread of their own to see; they start in the same
    // `wire_live_routes` call the OFF boot skips.
    let threads = thread_names(boot.child.id());
    assert!(
        !threads
            .iter()
            .any(|name| name == HUB_THREAD || name.starts_with(HW_THREAD_PREFIX)),
        "an OFF boot still runs a telemetry thread: {threads:?}: {}",
        boot.tails()
    );
    finish(&mut boot, fake).await;
}

/// Only the exact word turns it off: with `FLOWTILLA_TELEMETRY=OFF`, with
/// `0`, and with the empty value `FLOWTILLA_TELEMETRY=` (rule 1: any value
/// other than the exact `off` means ON) there is no warning line, and
/// `/api/monitor` answers as it does ON - 200 with the monitor's answer over
/// the one configured model (`capacity: 100` = `RECORDS` for one model, as
/// `live_routes_tm10b2b_bin.rs`'s monitor test asserts).
#[tokio::test(flavor = "multi_thread")]
async fn only_the_exact_word_off_turns_it_off() {
    for value in ["OFF", "0", ""] {
        let (mut boot, fake, _dir) = booted(&format!("tm12_not_off_{value}"), "", Some(value)).await;
        let err = settled(fs::read_to_string(&boot.err_log), "the stderr log reads");
        assert_eq!(
            err.matches(WARN_PHRASE).count(),
            0,
            "FLOWTILLA_TELEMETRY={value} turned telemetry off: {}",
            boot.tails()
        );
        let answer = raw(boot.port, request("GET", boot.port, "/api/monitor", &[], &[])).await;
        assert_eq!(
            status_of(&answer),
            Some(200),
            "GET /api/monitor with FLOWTILLA_TELEMETRY={value} is not 200: {}",
            boot.tails()
        );
        assert_eq!(
            json_of(&answer),
            json!({"requests": [], "in_flight": 0, "capacity": 100}),
            "GET /api/monitor with FLOWTILLA_TELEMETRY={value} is not the ON answer: {}",
            boot.tails()
        );
        finish(&mut boot, fake).await;
    }
}
