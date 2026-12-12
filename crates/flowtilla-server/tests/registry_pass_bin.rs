//! Hand-off H2 (lane E): ONE real-binary test of the mixed start-up
//! registration pass - one model is refused alone and the other serves
//! (`basalt @ 0db0a4faa, serve/server.py:783-790, 838-841`: a `ModelError`
//! files that slot failed and the loop `continue`s, so the rest of the books
//! still bind and serve).
//!
//! H7 (lane E) adds two more tests on the same harness: the eager first load
//! standing on slot 0 alone
//! (`a_refused_first_model_leaves_the_second_serving`: a refused FIRST model
//! leaves the second serving), and the whole start giving up with rc 2
//! (`every_model_refused_exits_2`).
//!
//! The harness is the one `boot_openai_child.rs` uses: its own scripted fake
//! (`flowtilla-engine`'s `tests/fake_openai/fake.rs`), its own one-profile
//! `--config` whose `openai_child` profile launches a real `socat` forwarder
//! (`TCP-LISTEN:{port} -> TCP:<fake>`), the built `flowtilla` binary spawned on
//! a free loopback port with both streams in files, plain HTTP/1.1
//! (`Connection: close`) written by hand, and a SIGTERM at the end that only
//! ever goes to the child this test spawned.
//!
//! The config carries two models: the `openai_child` entry the boot test uses,
//! on the fake that answers a chat, and a Basalt entry with no engine binary -
//! the entry `main.rs`'s own
//! `a_basalt_entry_without_engine_bin_is_refused_naming_the_model` refuses -
//! under the alias `b`. The rules of the run: no `/tmp` (every file lives under
//! `logs/tmp/registry-pass-<test name>`), no fixed port (free ports come from
//! binding `127.0.0.1:0`), every wait bounded, and `socat` is required: a
//! missing one fails the test by name, never skips.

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

use fake::{sse_steps, start, Fake, Resp, Route, Step};
use serde_json::json;

/// The bound of waiting for the binary to boot (`/health` 200), of the mixed
/// start-up rows to show, and of waiting for it to exit after our own SIGTERM.
const BOOT_WAIT: Duration = Duration::from_secs(30);
/// The bound of one raw socket read: no request of this test may go quiet for
/// longer than the server's own queue beat plus the fake's answer.
const READ_WAIT: Duration = Duration::from_secs(20);
/// The grace a stopped `socat` may take to disappear (the stop ladder, plus
/// forked forwarders closing with the dropped connections).
const SOCAT_GRACE: Duration = Duration::from_secs(20);
/// The alias of the Basalt entry with no engine binary: the slot the start-up
/// pass refuses and `/v1/models` lists as a failed placeholder row.
const REFUSED_ALIAS: &str = "b";
/// The alias of the H7 refused-FIRST test's first model: the Basalt entry with
/// no engine binary in slot 0 - the slot the eager start-up load stands on.
const REFUSED_FIRST_ALIAS: &str = "bad";
/// The hold of the refused-FIRST test: the child must STAY running this long
/// after the chat answered. A start whose eager load stands on the refused
/// slot 0 ends with the boot error's wait well inside it (the Python's
/// `serve/server.py:876-879` two seconds), and only a start whose eager load
/// never started serves through the whole hold.
const HOLD: Duration = Duration::from_secs(5);

/// The fake's fixture files live in the engine crate; `fake::fixture` would
/// resolve them under this crate's `tests/data`, which holds none of them, so
/// the path is composed here and read by `fake::load`.
fn engine_fixture(rel: &str) -> Resp {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../crates/flowtilla-engine/tests/data/openai_child/llama_server")
        .join(rel);
    fake::load(&path)
}

/// The fake `/health` answers the profile's probe: first 503 (loading), then
/// 200 (ready), exactly as the boot test scripts it for the child's readiness.
fn health_route() -> Route {
    let loading = vec![Step::Send(engine_fixture("health_loading.resp"))];
    let ready = vec![Step::Send(engine_fixture("health_ok.resp"))];
    Route::get("/health", vec![loading, ready])
}

/// A scratch dir of this test under `logs/tmp/` (the task rule: no `/tmp`, no
/// `/dev/null`; `logs/` is git-ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp")
        .join(format!("registry-pass-{name}"));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// `socat` is required for the real-binary test: a PATH search names it, a
/// missing one is a failure, never a skip. The fake's `fixture` helper resolves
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
        "socat is required for the real-binary test: install it (apt install socat)"
    );
    let _ = fake::fixture;
    let _ = Step::Stall(Duration::ZERO);
    let _ = Step::Close;
}

/// Every field of one request the fake recorded, for an assertion message: the
/// forwarder's traffic is visible in the failure itself.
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

/// The two models the mixed start-up test boots on: the boot test's
/// `openai_child` entry on the `socat` forwarder to this test's fake, and a
/// Basalt entry with no engine binary at all, which the start-up pass refuses
/// on its own (`main.rs`'s
/// `a_basalt_entry_without_engine_bin_is_refused_naming_the_model` refuses the
/// same entry).
fn two_models() -> serde_json::Value {
    json!([
        {"model": "m.gguf", "alias": "m",
         "backend": "openai_child", "profile": "fakechild"},
        {"model": "packs/ghost.basalt", "alias": REFUSED_ALIAS,
         "backend": "basalt"},
    ])
}

/// The H7 refused-FIRST test's models: the Basalt entry with no engine binary
/// FIRST - slot 0, the slot the eager start-up load stands on - and the
/// `openai_child` entry on the fake second. Paths in the file resolve against
/// the file's dir, so `m.gguf` names `<scratch>/m.gguf` (the fake never sees
/// the path).
fn refused_first_models() -> serde_json::Value {
    json!([
        {"model": "packs/bad.basalt", "alias": REFUSED_FIRST_ALIAS,
         "backend": "basalt"},
        {"model": "m.gguf", "alias": "m",
         "backend": "openai_child", "profile": "fakechild"},
    ])
}

/// The H7 all-refused test's models: two Basalt entries with no engine binary
/// at all, so no model passes its checks and the whole start gives up.
fn all_refused_models() -> serde_json::Value {
    json!([
        {"model": "packs/bad1.basalt", "alias": "bad1", "backend": "basalt"},
        {"model": "packs/bad2.basalt", "alias": "bad2", "backend": "basalt"},
    ])
}

/// The H8 refuse-name test's models: the serving `openai_child` entry first
/// and a Basalt entry with no engine binary under a WHITESPACE-ONLY alias -
/// the one alias the build's two name readings disagree on. The merged
/// settings keep a whitespace alias as written (`startup::slot_entries`), so
/// the SLOT is named `" "`; the config file's own schema reads a whitespace
/// alias as empty, so the BOOKED name falls back to the model file's name,
/// `ghost.basalt`. A command-line `--alias` cannot stand in for the split:
/// this build refuses `--alias` given with `--config`
/// (`flowtilla-config`'s `reject_model_cli_with_config`).
fn whitespace_alias_models() -> serde_json::Value {
    json!([
        {"model": "m.gguf", "alias": "m",
         "backend": "openai_child", "profile": "fakechild"},
        {"model": "packs/ghost.basalt", "alias": " ", "backend": "basalt"},
    ])
}

/// M1 (prep 2, lane E)'s models: two entries whose model files carry the SAME
/// file name - `m.gguf` in two different subdirs - and NO alias, which the
/// config allows (`check_duplicate_aliases` reads the explicit `--alias` words
/// only), so both slots are named `m.gguf`. The FIRST is the Basalt entry with
/// no engine binary - refused on its own, like the existing refused model -
/// and the second the `openai_child` entry on the fake. Paths in the file
/// resolve against the file's dir; neither file exists and the fake never sees
/// a path.
fn two_models_one_file_name() -> serde_json::Value {
    json!([
        {"model": "packs/a/m.gguf", "backend": "basalt"},
        {"model": "packs/b/m.gguf",
         "backend": "openai_child", "profile": "fakechild"},
    ])
}

/// The `--config` file with these models, in the order given, over the boot
/// test's one-profile `socat` forwarder when `fake_port` stands - an
/// all-refused config stands without one, no model ever launching a child.
fn write_config(dir: &Path, fake_port: Option<u16>, models: &serde_json::Value) -> PathBuf {
    let profiles = match fake_port {
        Some(fake_port) => json!([{
            "name": "fakechild",
            "argv": ["socat",
                     "TCP-LISTEN:{port},bind=127.0.0.1,reuseaddr,fork",
                     format!("TCP:127.0.0.1:{fake_port}")],
            "env": [],
            "health": {"path": "/health", "loading_status": [503], "ready_status": 200},
            "stop": "signals",
            "caps": {"tools": false, "grammar": false, "logprobs": false,
                     "vision": false, "prompt_cache": false, "multi_card": "one"},
        }]),
        None => json!([]),
    };
    let config = json!({
        "version": 2,
        "server": {},
        "engine": {},
        "profiles": profiles,
        "models": models,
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

/// True when `/proc/<pid>/cmdline` names `socat`.
fn is_socat(pid: u32) -> bool {
    fs::read(format!("/proc/{pid}/cmdline")).is_ok_and(|raw| {
        raw.split(|b| *b == 0)
            .next()
            .is_some_and(|word| word.ends_with(b"socat"))
    })
}

/// Every live `socat` forwarding to `fake_port`: its argv carries the fake's
/// port, which this test alone knows - so a match is always this test's own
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
    /// Spawn the built `flowtilla` on a free loopback port over the two-model
    /// config, with `XDG_CACHE_HOME` and `RUST_LOG` set and both streams
    /// redirected into files in the scratch dir.
    fn start(dir: &Path, fake_port: u16) -> Self {
        let config = write_config(dir, Some(fake_port), &two_models());
        Self::start_with(dir, &config)
    }

    /// Spawn the built `flowtilla` on a free loopback port over this config
    /// file, with `XDG_CACHE_HOME` and `RUST_LOG` set and both streams
    /// redirected into files in the scratch dir.
    fn start_with(dir: &Path, config: &PathBuf) -> Self {
        let cache = dir.join("cache");
        fs::create_dir_all(&cache).expect("the cache dir creates");
        let out_log = dir.join("flowtilla.out.log");
        let err_log = dir.join("flowtilla.err.log");
        // The port race: a free port is dropped before the child binds it, so a
        // concurrent gate can take it in between - the helper retries a
        // candidate the child refuses as taken.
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

/// One hand-written HTTP/1.1 request with `Connection: close`; POSTs carry the
/// JSON body with its `Content-Length`.
fn request(method: &str, path: &str, body: Option<&str>) -> Vec<u8> {
    let mut head = match body {
        Some(text) => format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nUser-Agent: h2-registry-test\r\n\
             Accept: */*\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
             Connection: close\r\n\r\n",
            text.len()
        ),
        None => format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nUser-Agent: h2-registry-test\r\n\
             Accept: */*\r\nConnection: close\r\n\r\n"
        ),
    };
    if let Some(text) = body {
        head.push_str(text);
    }
    head.into_bytes()
}

/// Send `req` on a fresh socket and read the answer until EOF or until the
/// per-read [`READ_WAIT`] ends it. A refused connect is an empty answer, not a
/// panic: the health poll starts before the binary has bound its port. The
/// blocking socket lives on the blocking pool.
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
/// start-up 503 once its registration has shown a model. A binary that died -
/// the whole start ended by one refused model, say - is said so with its log
/// tails.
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

/// Poll `GET /v1/models` until it lists the served model and a row for the
/// refused alias, and hand back the whole body: the refused model is left out
/// of the serving set but still listed as a placeholder row
/// (`basalt @ 0db0a4faa, serve/startup.py:112-117`).
async fn wait_models(boot: &mut Boot) -> serde_json::Value {
    let deadline = tokio::time::Instant::now() + BOOT_WAIT;
    loop {
        let exited = boot.child.try_wait().expect("try_wait the flowtilla child");
        assert!(
            exited.is_none(),
            "flowtilla exited with {exited:?} before /v1/models listed both rows: {}",
            boot.tails()
        );
        let answer = raw(boot.port, request("GET", "/v1/models", None), None).await;
        if status_of(&answer) == Some(200) {
            if let Ok(value) = serde_json::from_slice::<serde_json::Value>(&payload_of(&answer)) {
                let rows = value
                    .get("data")
                    .and_then(|data| data.as_array())
                    .map(Vec::as_slice)
                    .unwrap_or_default();
                let served = rows.iter().any(|row| row["id"] == "m" || row["id"] == "m.gguf");
                let refused = rows
                    .iter()
                    .any(|row| row["id"] == REFUSED_ALIAS && row["status"]["value"] == "failed");
                if served && refused {
                    return value;
                }
            }
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "GET /v1/models never listed the served model and a failed row for '{REFUSED_ALIAS}' \
             within {} s (last body: {}): {}",
            BOOT_WAIT.as_secs(),
            String::from_utf8_lossy(&payload_of(&answer)),
            boot.tails()
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// The refused row's own reason, as `/v1/models` carries it
/// (`"status": {"value": "failed", "error": <why>}`).
fn refused_reason(models: &serde_json::Value) -> String {
    let rows = models
        .get("data")
        .and_then(|data| data.as_array())
        .unwrap_or_else(|| panic!("GET /v1/models carries no data array: {models}"));
    let row = rows
        .iter()
        .find(|row| row["id"] == REFUSED_ALIAS)
        .unwrap_or_else(|| panic!("GET /v1/models carries no row for '{REFUSED_ALIAS}': {models}"));
    assert_eq!(
        row["status"]["value"], "failed",
        "the refused model's row is not failed: {row}"
    );
    match row["status"]["error"].as_str() {
        Some(text) => text.to_owned(),
        None => panic!("the refused model's row carries no error text: {row}"),
    }
}

/// Poll the binary's stderr until it carries the refuse line
/// (`startup::refuse_line`: `[server] error: model '<name>': <why>`) with the
/// same reason `/v1/models` gives, and hand back the whole stderr.
async fn wait_refuse_line(boot: &Boot, why: &str) -> String {
    let needle = format!("[server] error: model '{REFUSED_ALIAS}': {why}");
    wait_stderr(&boot.err_log, &needle).await
}

/// Poll the binary's stderr log until it carries `needle`, and hand back the
/// whole stderr: a refused start-up is visible in the test failure itself.
async fn wait_stderr(err_log: &Path, needle: &str) -> String {
    let deadline = tokio::time::Instant::now() + BOOT_WAIT;
    loop {
        let text = fs::read_to_string(err_log).unwrap_or_default();
        if text.contains(needle) {
            return text;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "stderr never carried {needle:?} within {} s: {text}",
            BOOT_WAIT.as_secs()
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

/// The test's end: SIGTERM the flowtilla child and wait (bounded) for the
/// clean exit, end the fake, then the two no-orphan checks - the fake's port is
/// bindable again, and no `socat` forwarding to it is left alive anywhere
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
        "socat processes {left:?} still forward to the fake's port {fake_port}"
    );
}

/// The `flowtilla` child on `port` over `config`: the built binary, the
/// config, the loopback host and port, `XDG_CACHE_HOME` and `RUST_LOG` set,
/// both streams redirected into files in the scratch dir - the spawn of [`Boot`]
/// in its own words, so the H7 all-refused test can spawn through
/// [`boot_port::spawn_on_fresh_port`] itself and stand its probe threads on
/// the port from the spawn on.
fn spawn_child(dir: &Path, config: &Path, port: u16) -> Child {
    let cache = dir.join("cache");
    fs::create_dir_all(&cache).expect("the cache dir creates");
    let out = fs::File::create(dir.join("flowtilla.out.log")).expect("the stdout log opens");
    let err = fs::File::create(dir.join("flowtilla.err.log")).expect("the stderr log opens");
    Command::new(env!("CARGO_BIN_EXE_flowtilla"))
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
        .expect("the flowtilla binary spawns")
}

/// The H7 all-refused test's probe thread: the child's listener lives only the
/// few milliseconds between its bind and the give-up's stop opening the drain,
/// and [`boot_port`]'s ready-line watch hands the child back AFTER the ready
/// line - a probe started only once the child is back would miss the whole
/// window. The thread probes its candidate port from the spawn on, until the
/// stop flag stands, and records the FIRST answer it reads under this port's
/// own flag: an answer of a FOREIGN listener on an abandoned candidate can
/// never stand for the final child's port. A refused connect, a read timeout
/// or a reset on the way out (the child ending mid-request) are all no answer,
/// never a panic: the thread races the child's own exit.
fn spawn_probe_thread(port: u16, answered: Arc<AtomicBool>, stop: Arc<AtomicBool>) {
    std::thread::spawn(move || {
        let req = request("GET", "/health", None);
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while !stop.load(Ordering::Relaxed) && std::time::Instant::now() < deadline {
            let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
            let Ok(mut socket) = TcpStream::connect_timeout(&addr, Duration::from_millis(50)) else {
                continue;
            };
            let _ = socket.set_read_timeout(Some(Duration::from_millis(50)));
            let _ = socket.set_write_timeout(Some(Duration::from_millis(50)));
            let _ = socket.write_all(&req);
            let mut data: Vec<u8> = Vec::new();
            let mut buf = [0_u8; 4096];
            while let Ok(n) = socket.read(&mut buf) {
                if n == 0 {
                    break;
                }
                data.extend_from_slice(&buf[..n]);
            }
            if status_of(&data).is_some() {
                answered.store(true, Ordering::Relaxed);
            }
        }
    });
}

/// The H7 refused-FIRST test's wait: the SECOND model's chat answers 200
/// within [`BOOT_WAIT`] - its on-demand load rides the first chat, no eager
/// load standing on the refused slot 0 - and a child that ended first is said
/// so with its log tails.
async fn wait_chat_200(boot: &mut Boot) {
    let deadline = tokio::time::Instant::now() + BOOT_WAIT;
    loop {
        let exited = boot.child.try_wait().expect("try_wait the flowtilla child");
        assert!(
            exited.is_none(),
            "flowtilla exited with {exited:?} before the chat answered 200: {}",
            boot.tails()
        );
        let answer = raw(
            boot.port,
            request(
                "POST",
                "/v1/chat/completions",
                Some(r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true}"#),
            ),
            Some(b"[DONE]".to_vec()),
        )
        .await;
        let status = status_of(&answer);
        if status == Some(200) {
            let text = String::from_utf8_lossy(&answer).into_owned();
            assert!(text.contains("[DONE]"), "the chat's stream ran to its end: {text}");
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "the chat never answered 200 within {} s (last: {status:?}): {}",
            BOOT_WAIT.as_secs(),
            boot.tails()
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// The H7 refused-FIRST test's hold: the child must STAY running for [`HOLD`]
/// after the chat answered. A start whose eager load stands on the refused
/// slot 0 ends with the boot error's wait well inside the hold (the Python's
/// `serve/server.py:876-879` two seconds), and only a start whose eager load
/// never started serves through the whole hold. A child that ends inside it is
/// said so with its exit, the hold's elapsed and the log tails.
async fn hold_running(boot: &mut Boot) {
    let started = std::time::Instant::now();
    loop {
        if let Some(status) = boot.child.try_wait().expect("try_wait the flowtilla child") {
            panic!(
                "flowtilla ended with {status} {:?} into the {} s hold, before our SIGTERM: {}",
                started.elapsed(),
                HOLD.as_secs(),
                boot.tails()
            );
        }
        if started.elapsed() >= HOLD {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

/// The mixed start: the Basalt entry with no engine bin is refused on its own
/// and left out of the serving set, the `openai_child` model serves - the
/// binary binds, `/health` answers, `/v1/models` lists the served model and a
/// failed placeholder row for `b` carrying the reason stderr names, a chat to
/// the served model answers 200, a chat to the REFUSED model answers the
/// refusal's 503 (`b did not start: <why>`, `serve/router.py` 731-733 with
/// `serve/handler.py` 874-875), `/v1/models` lists each configured model's id
/// EXACTLY ONCE, and the process is alive until our SIGTERM ends it with a
/// clean exit.
#[tokio::test(flavor = "multi_thread")]
async fn a_refused_model_is_left_out_while_the_other_serves() {
    require_socat();
    let started = std::time::Instant::now();
    let dir = scratch("a_refused_model_is_left_out_while_the_other_serves");
    let chat = sse_steps(&engine_fixture("chat_stream_ok.sse"));
    let fake = start(vec![health_route(), Route::post("/v1/chat/completions", vec![chat])]);
    let mut boot = Boot::start(&dir, fake.port);

    wait_health(&mut boot).await;
    let models = wait_models(&mut boot).await;
    let why = refused_reason(&models);
    assert!(
        !why.is_empty(),
        "the refused model's row carries an empty error: {models}"
    );

    let answer = raw(
        boot.port,
        request(
            "POST",
            "/v1/chat/completions",
            Some(r#"{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true}"#),
        ),
        Some(b"[DONE]".to_vec()),
    )
    .await;
    let text = String::from_utf8_lossy(&answer).into_owned();
    assert_eq!(
        status_of(&answer),
        Some(200),
        "the served model's chat answered: {text}"
    );
    assert!(text.contains("[DONE]"), "the chat's stream ran to its end: {text}");

    // The REFUSED model's own chat answers the refusal's 503
    // (`serve/router.py` 731-733 `ModelUnavailable(f"{slot.name} did not
    // start: {slot.error}")`, `serve/handler.py` 874-875 -> 503 server_error):
    // the slot failed at start-up, so the name never joins the books and
    // answers its failure instead.
    let refused_answer = raw(
        boot.port,
        request(
            "POST",
            "/v1/chat/completions",
            Some(r#"{"model":"b","messages":[{"role":"user","content":"hi"}],"stream":true}"#),
        ),
        None,
    )
    .await;
    let refused_text = String::from_utf8_lossy(&refused_answer).into_owned();
    assert_eq!(
        status_of(&refused_answer),
        Some(503),
        "the refused model's chat answered 503: {refused_text}"
    );
    let refused_body: serde_json::Value = serde_json::from_slice(&payload_of(&refused_answer))
        .unwrap_or_else(|err| panic!("the refused chat's body is JSON ({err}): {refused_text}"));
    assert_eq!(
        refused_body["error"]["type"], "server_error",
        "the refusal carries the server_error type: {refused_body}"
    );
    assert_eq!(
        refused_body["error"]["message"],
        format!("{REFUSED_ALIAS} did not start: {why}"),
        "the refusal's message, as the router's own (`serve/router.py` 731-733)"
    );

    // `/v1/models` lists each configured model's id EXACTLY ONCE: one slot per
    // configured model, and the staged booking's ids ARE the slots' - no second
    // ModelId per name leaves a duplicate row.
    let rows = models
        .get("data")
        .and_then(|data| data.as_array())
        .unwrap_or_else(|| panic!("GET /v1/models carries no data array: {models}"));
    assert_eq!(rows.len(), 2, "two configured models, two rows: {models}");
    let served_rows = rows
        .iter()
        .filter(|row| row["id"] == "m" || row["id"] == "m.gguf")
        .count();
    assert_eq!(served_rows, 1, "the served model's id stands exactly once: {models}");
    let refused_rows = rows.iter().filter(|row| row["id"] == REFUSED_ALIAS).count();
    assert_eq!(refused_rows, 1, "the refused model's id stands exactly once: {models}");

    let stderr = wait_refuse_line(&boot, &why).await;
    assert!(
        stderr.contains(&format!("[server] error: model '{REFUSED_ALIAS}': ")),
        "stderr carries no refuse line for '{REFUSED_ALIAS}': {stderr}"
    );

    // H8 (lane E), LOW: the `[ready]` line stands in stderr BEFORE the
    // register pass's first refuse line - the Python prints `[ready]`
    // (`serve/server.py:691-692 @ basalt 0db0a4faa`) and only THEN starts
    // the register thread (`:853`), so no refuse line can print first.
    let ready_at = stderr
        .find("ready http://")
        .unwrap_or_else(|| panic!("stderr carries no ready line: {stderr}"));
    let refuse_at = stderr
        .find("[server] error: model")
        .unwrap_or_else(|| panic!("stderr carries no refuse line: {stderr}"));
    assert!(
        ready_at < refuse_at,
        "the ready line must stand before the first refuse line: {stderr}"
    );

    assert!(
        boot.child.try_wait().expect("try_wait the flowtilla child").is_none(),
        "flowtilla was not still running before our SIGTERM: {}",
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
    finish(&mut boot, fake).await;
    eprintln!(
        "a_refused_model_is_left_out_while_the_other_serves finished in {:?}",
        started.elapsed()
    );
}

/// H7 (lane E), HIGH 1: the eager first load stands on slot 0 alone, and a
/// REFUSED slot 0 starts no load at all. A config `[bad, good]` without
/// `--lazy` - the Basalt entry with no engine binary FIRST (slot 0), the
/// `openai_child` model on the fake second - keeps serving: the good model
/// answers a chat 200 within a bounded wait, the process stays running through
/// the [`HOLD`] hold and before our SIGTERM and exits 0 after it, and stderr
/// carries the refuse line for `bad`. The eager load must NOT stand on the
/// refused slot 0 - that start ends with the boot error's rc 1 after the
/// ~2 s wait (`serve/server.py:876-879`), well inside the hold; the load
/// stands on the FIRST configured model's own check, which here failed, so no
/// load starts at all and the second serves.
#[tokio::test(flavor = "multi_thread")]
async fn a_refused_first_model_leaves_the_second_serving() {
    require_socat();
    let started = std::time::Instant::now();
    let dir = scratch("a_refused_first_model_leaves_the_second_serving");
    let chat = sse_steps(&engine_fixture("chat_stream_ok.sse"));
    let fake = start(vec![health_route(), Route::post("/v1/chat/completions", vec![chat])]);
    let config = write_config(&dir, Some(fake.port), &refused_first_models());
    let mut boot = Boot::start_with(&dir, &config);

    wait_chat_200(&mut boot).await;

    let stderr = wait_stderr(
        &boot.err_log,
        &format!("[server] error: model '{REFUSED_FIRST_ALIAS}': "),
    )
    .await;
    assert!(
        stderr.contains(&format!("[server] error: model '{REFUSED_FIRST_ALIAS}': ")),
        "stderr carries no refuse line for '{REFUSED_FIRST_ALIAS}': {stderr}"
    );

    hold_running(&mut boot).await;

    assert!(
        boot.child.try_wait().expect("try_wait the flowtilla child").is_none(),
        "flowtilla was not still running before our SIGTERM: {}",
        boot.tails()
    );
    finish(&mut boot, fake).await;
    eprintln!(
        "a_refused_first_model_leaves_the_second_serving finished in {:?}",
        started.elapsed()
    );
}

/// H7 (lane E), HIGH 2: every model refused gives rc 2, not rc 1. A config
/// `[bad1, bad2]` without `--lazy` - both Basalt entries with no engine binary
/// - ends the whole start with the registration's give-up: the process exits
/// with code 2 within a bounded wait, stderr carries the give-up line, and the
/// port answered at least once before the exit. The probe threads stand on the
/// port from the spawn on - the listener lives only the few milliseconds
/// between the bind and the give-up's stop, and the ready-line watch hands the
/// child back after the ready line - and the fatal arm must be checked BEFORE
/// the eager-failed arm in `first_of`, or the refused models' eager failure
/// would win the tie and decide rc 1.
#[tokio::test(flavor = "multi_thread")]
async fn every_model_refused_exits_2() {
    let started = std::time::Instant::now();
    let dir = scratch("every_model_refused_exits_2");
    let config = write_config(&dir, None, &all_refused_models());
    let err_log = dir.join("flowtilla.err.log");
    let stop = Arc::new(AtomicBool::new(false));
    // One answered flag per candidate port: an answer of a FOREIGN listener on
    // an abandoned candidate can never stand for the final child's port.
    let mut probed: Vec<(u16, Arc<AtomicBool>)> = Vec::new();
    let (mut child, port) = boot_port::spawn_on_fresh_port(
        |port| {
            let answered = Arc::new(AtomicBool::new(false));
            spawn_probe_thread(port, Arc::clone(&answered), Arc::clone(&stop));
            probed.push((port, answered));
            boot_port::Spawned {
                child: spawn_child(&dir, &config, port),
                err_log: err_log.clone(),
            }
        },
        boot_port::fresh_ports(),
    );

    // The exit: bounded by [`BOOT_WAIT`], the code the give-up decides.
    let deadline = tokio::time::Instant::now() + BOOT_WAIT;
    let status = loop {
        if let Some(status) = child.try_wait().expect("try_wait the flowtilla child") {
            break status;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "flowtilla never exited within {} s: {}",
            BOOT_WAIT.as_secs(),
            tail(&err_log)
        );
        tokio::time::sleep(Duration::from_millis(2)).await;
    };
    assert_eq!(
        status.code(),
        Some(2),
        "the all-refused start must exit 2, not {status}: {}",
        tail(&err_log)
    );

    // The port answered at least once before the exit: the final child's own
    // flag, read after the end - the thread probed the whole life.
    let (_, answered) = probed
        .iter()
        .find(|(probed_port, _)| *probed_port == port)
        .expect("every candidate port has its probe");
    assert!(
        answered.load(Ordering::Relaxed),
        "the port never answered before the exit: {}",
        tail(&err_log)
    );
    stop.store(true, Ordering::Relaxed);

    let stderr = wait_stderr(&err_log, "[server] error: no model passed its checks").await;
    assert!(
        stderr.contains("[server] error: no model passed its checks"),
        "stderr carries no give-up line: {stderr}"
    );
    eprintln!("every_model_refused_exits_2 finished in {:?}", started.elapsed());
}

/// H8 (lane E), MEDIUM: the refuse line names the model by its SLOT's name -
/// the `startup::slot_entries` entry for that index, the merged settings'
/// reading - and never the booked entry's own name, which the config file's
/// schema reads with a whitespace alias counting as empty where the merged
/// settings keep it as written. [`whitespace_alias_models`] is the split's
/// config: the refused slot is named `" "` and its booked name is
/// `ghost.basalt`, so the refuse line carries `model ' ': ` and does not
/// carry the booked name quoted, while the start keeps serving.
#[tokio::test(flavor = "multi_thread")]
async fn the_refuse_line_names_the_slot_not_the_spec() {
    require_socat();
    let started = std::time::Instant::now();
    let dir = scratch("the_refuse_line_names_the_slot_not_the_spec");
    let chat = sse_steps(&engine_fixture("chat_stream_ok.sse"));
    let fake = start(vec![health_route(), Route::post("/v1/chat/completions", vec![chat])]);
    let config = write_config(&dir, Some(fake.port), &whitespace_alias_models());
    let mut boot = Boot::start_with(&dir, &config);

    wait_health(&mut boot).await;

    let stderr = wait_stderr(&boot.err_log, "[server] error: model ' ': ").await;
    let line = stderr
        .lines()
        .find(|line| line.contains("[server] error: model ' ': "))
        .unwrap_or_else(|| panic!("stderr carries no refuse line naming the slot ' ': {stderr}"));
    assert!(
        !line.contains("'ghost.basalt'"),
        "the refuse line names the booked spec name, not the slot's: {line}"
    );

    assert!(
        boot.child.try_wait().expect("try_wait the flowtilla child").is_none(),
        "flowtilla was not still running before our SIGTERM: {}",
        boot.tails()
    );
    finish(&mut boot, fake).await;
    eprintln!(
        "the_refuse_line_names_the_slot_not_the_spec finished in {:?}",
        started.elapsed()
    );
}

/// M1 (prep 2, lane E), MEDIUM: [`two_models_one_file_name`] - two entries
/// whose model files carry the SAME file name in two different subdirs and no
/// alias, the first refused (the Basalt entry with no engine binary) and the
/// second good (the `openai_child` entry on the fake), NOT `--lazy`. Both
/// slots are named `m.gguf`, and `/v1/models` must read each slot's OWN state
/// (`Router.models`, `serve/router.py` 756-762): once the good one serves,
/// exactly one row stands failed - the refused slot's, carrying its reason -
/// and one row stands at the serving slot's own, a held row carrying no error
/// of the refused slot's. A row decided by `view.outcome_of(&slot.name)` - the
/// FIRST slot answering to the shared name - would answer the refused slot's
/// FAILED on BOTH rows, listing the refused model as ready (here: the serving
/// one as failed), and the wait below would run out its bound.
#[tokio::test(flavor = "multi_thread")]
async fn two_models_with_one_file_name_list_their_own_states() {
    require_socat();
    let started = std::time::Instant::now();
    let dir = scratch("two_models_with_one_file_name_list_their_own_states");
    let fake = start(vec![health_route()]);
    let config = write_config(&dir, Some(fake.port), &two_models_one_file_name());
    let mut boot = Boot::start_with(&dir, &config);

    // The published state settles: the refused slot's row FAILED with its
    // reason and the serving slot's row its own held row. Under the name
    // lookup (`outcome_of`, the FIRST slot answering to the shared name) both
    // rows would answer the refused slot's FAILED and this wait would run out
    // its bound with the last body below.
    let deadline = tokio::time::Instant::now() + BOOT_WAIT;
    let models = loop {
        let exited = boot.child.try_wait().expect("try_wait the flowtilla child");
        assert!(
            exited.is_none(),
            "flowtilla exited with {exited:?} before /v1/models listed the two rows' own states: {}",
            boot.tails()
        );
        let answer = raw(boot.port, request("GET", "/v1/models", None), None).await;
        if status_of(&answer) == Some(200) {
            if let Ok(value) = serde_json::from_slice::<serde_json::Value>(&payload_of(&answer)) {
                let rows = value
                    .get("data")
                    .and_then(|data| data.as_array())
                    .map(Vec::as_slice)
                    .unwrap_or_default();
                let failed = rows.iter().filter(|row| row["status"]["value"] == "failed").count();
                let held = rows
                    .iter()
                    .filter(|row| row["status"]["value"] != "failed" && row["status"]["value"] != "starting")
                    .count();
                if rows.len() == 2 && failed == 1 && held == 1 {
                    break value;
                }
            }
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "GET /v1/models never listed one failed row and one row of the serving slot's own \
             within {} s (last body: {}): {}",
            BOOT_WAIT.as_secs(),
            String::from_utf8_lossy(&payload_of(&answer)),
            boot.tails()
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    };

    let rows = models
        .get("data")
        .and_then(|data| data.as_array())
        .unwrap_or_else(|| panic!("GET /v1/models carries no data array: {models}"));
    assert_eq!(rows.len(), 2, "two configured models, two rows: {models}");
    for row in rows {
        assert_eq!(
            row["id"], "m.gguf",
            "both slots answer to the shared model file name: {models}"
        );
    }
    let failed: Vec<&serde_json::Value> = rows.iter().filter(|row| row["status"]["value"] == "failed").collect();
    assert_eq!(failed.len(), 1, "exactly one row failed - the refused slot's: {models}");
    match failed[0]["status"]["error"].as_str() {
        Some(text) => assert!(!text.is_empty(), "the refused row carries an empty error: {models}"),
        None => panic!("the refused row carries no error text: {models}"),
    }
    let held: Vec<&serde_json::Value> = rows.iter().filter(|row| row["status"]["value"] != "failed").collect();
    assert_eq!(
        held.len(),
        1,
        "exactly one row stands at the serving slot's own: {models}"
    );
    assert!(
        held[0]["status"].get("error").is_none(),
        "the serving slot's row carries no error of the refused slot's: {models}"
    );

    assert!(
        boot.child.try_wait().expect("try_wait the flowtilla child").is_none(),
        "flowtilla was not still running before our SIGTERM: {}",
        boot.tails()
    );
    finish(&mut boot, fake).await;
    eprintln!(
        "two_models_with_one_file_name_list_their_own_states finished in {:?}",
        started.elapsed()
    );
}
