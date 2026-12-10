//! Task TG1d (plan §10.2 item 2, MVP table's TG1 row, lane B/C): the process
//! identity of `llm-serve`.
//!
//! `llm-serve` recognises a server by argv[0]'s basename (`basalt` or
//! `llama-server`), so Flowtilla is launched through `tools/flowtilla-as-basalt`
//! with argv[0] set to `basalt` and the tools work unchanged (integrator
//! decision (a)). The real executable stays `flowtilla`: `llm-serve`'s
//! `gpu_holders` matches `/proc/<pid>/exe`, so the server is never counted as
//! a GPU holder.
//!
//! The rules of the run are the LC5 boot tests' (`boot_openai_child.rs`,
//! copied there from the same guardrails): no `/tmp` (scratch under
//! `logs/tmp/tg1d-identity/`), free ports from binding `127.0.0.1:0` (never
//! 8000/8013), every wait bounded, signals only to pids this test read from
//! `/proc` for its own session - never `pkill`, never by name. `socat` is
//! required; a missing one fails by name, never skips.
//!
//! The identity facts these tests pin, per plan §10.2 item 2:
//! - no Flowtilla CLI flag or subcommand NAME contains `--serve`
//!   (`identity_no_server_flag_is_named_serve`; `llm-serve`'s `do_status`
//!   reads a `*basalt*--serve*` ps line as an ENGINE line of a Python
//!   `python -m serve.server`);
//! - booted through the launcher: `/proc/<pid>/cmdline`'s argv[0] basename is
//!   `basalt`, no argument contains `--serve`, and `/proc/<pid>/exe`'s
//!   basename is `flowtilla` (`identity_booted_as_basalt_process`, plus the
//!   optional `$FLOWTILLA_TOOLS_DIR/llm-serve --ports` check);
//! - the launcher refuses `--serve*` and `--mock-engine` (`llm-serve`'s
//!   `is_server_listener` excludes `--mock-engine`) with exit 2 and nothing
//!   started (`identity_launcher_refuses_serve_and_mock_engine`);
//! - `/props`' `model_path` (`identity_props_model_path_gap`, a gap test -
//!   see its comment);
//! - a TERM to the server's whole session - the way `llm-serve`'s
//!   `stop_session` signals `pkill -TERM -s <sid>`, here built from
//!   `/proc/<pid>/stat` session fields - ends flowtilla and its engine child
//!   and leaves nothing of the session (`identity_session_term_ends_server_and_engine`).

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

#[path = "../../flowtilla-engine/tests/fake_openai/fake.rs"]
mod fake;

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use fake::{load, start, Fake, Resp, Route, Step};
use flowtilla_config::cli::parse_server_cli;
use serde_json::json;

/// The bound of waiting for the binary to boot (`/health` 200, model
/// `loaded`) and of waiting for the session to empty after the session TERM.
const BOOT_WAIT: Duration = Duration::from_secs(30);
/// The bound of one raw socket read.
const READ_WAIT: Duration = Duration::from_secs(20);
/// The grace a stopped `socat` may take to disappear (the stop ladder plus
/// forked forwarders closing with the dropped connections).
const SOCAT_GRACE: Duration = Duration::from_secs(20);

/// The fake's fixtures live in the engine crate (`boot_openai_child.rs`'s
/// same resolution).
fn engine_fixture(rel: &str) -> Resp {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../crates/flowtilla-engine/tests/data/openai_child/llama_server")
        .join(rel);
    load(&path)
}

/// The fake `/health` answers: 503 once (loading), then 200 (ready).
fn health_route() -> Route {
    let loading = vec![Step::Send(engine_fixture("health_loading.resp"))];
    let ready = vec![Step::Send(engine_fixture("health_ok.resp"))];
    Route::get("/health", vec![loading, ready])
}

/// A scratch dir of one test under `logs/tmp/` (no `/tmp`; `logs/` is
/// git-ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/tg1d-identity")
        .join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// A required PATH program: a missing one is a failure, never a skip. The
/// fake's `fixture` helper stays referenced so the shared fake reads alive
/// here as it does in `boot_openai_child.rs`.
fn require_program(name: &str, hint: &str) {
    let found = std::env::var_os("PATH")
        .into_iter()
        .flat_map(|path| std::env::split_paths(&path).collect::<Vec<_>>())
        .map(|dir| dir.join(name))
        .any(|candidate| {
            fs::metadata(&candidate).is_ok_and(|meta| meta.is_file() && meta.permissions().mode() & 0o111 != 0)
        });
    assert!(found, "{name} is required for the TG1d identity tests: {hint}");
    // The shared fake is written for the LC5 boot tests, which drive more of
    // it than these tests do; keep it all alive exactly as that file keeps
    // `fake::fixture` referenced.
    let _ = (
        fake::fixture,
        fake::sse_steps,
        Route::post,
        Step::Send,
        Step::SseHead,
        Step::Chunk,
        Step::Stall,
        Step::Close,
    );
}

/// A free port on loopback (never 8000, never 8013).
fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a free loopback port");
    listener.local_addr().expect("the bound address").port()
}

/// The one-profile `--config` of `boot_openai_child.rs`: the child is a
/// loopback `socat` from the port the launcher hands `{port}` to the fake.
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
    fs::write(
        &path,
        serde_json::to_string_pretty(&config).expect("the config is valid JSON"),
    )
    .expect("the config file writes");
    path
}

/// The repo's launcher under test.
fn launcher_path() -> PathBuf {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tools/flowtilla-as-basalt")
        .canonicalize()
        .expect("tools/flowtilla-as-basalt exists");
    assert!(
        fs::metadata(&path).is_ok_and(|meta| meta.permissions().mode() & 0o111 != 0),
        "the launcher {} is executable",
        path.display()
    );
    path
}

fn tail(path: &Path) -> String {
    let raw = fs::read(path).unwrap_or_default();
    let from = raw.len().saturating_sub(2000);
    String::from_utf8_lossy(&raw[from..]).into_owned()
}

/// `/proc/<pid>/cmdline` split at the NULs (the trailing empty word dropped).
fn proc_cmdline(pid: u32) -> Option<Vec<String>> {
    let raw = fs::read(format!("/proc/{pid}/cmdline")).ok()?;
    let mut words: Vec<String> = raw
        .split(|b| *b == 0)
        .map(|w| String::from_utf8_lossy(w).into_owned())
        .collect();
    if words.last().is_some_and(String::is_empty) {
        words.pop();
    }
    Some(words)
}

/// The basename of `/proc/<pid>/exe`'s target (the REAL executable).
fn proc_exe_basename(pid: u32) -> Option<String> {
    let exe = fs::read_link(format!("/proc/{pid}/exe")).ok()?;
    Some(exe.file_name()?.to_string_lossy().into_owned())
}

/// The session id of `pid` from `/proc/<pid>/stat` (the 4th field behind the
/// comm: state, ppid, pgrp, session).
fn sid_of(pid: u32) -> Option<u32> {
    let stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let after_comm = &stat[stat.rfind(')')? + 1..];
    let mut fields = after_comm.split_whitespace();
    let _state = fields.next()?;
    let _ppid = fields.next()?;
    let _pgrp = fields.next()?;
    fields.next()?.parse().ok()
}

/// Every live pid whose session is `sid`, read from `/proc/*/stat` (this is
/// `pkill -s <sid>`'s own scan - the rules of this run never call `pkill`,
/// so the session is enumerated here and signalled pid by pid).
fn session_pids(sid: u32) -> Vec<u32> {
    let mut found = Vec::new();
    let Ok(entries) = fs::read_dir("/proc") else {
        return found;
    };
    for entry in entries.flatten() {
        let Ok(pid) = entry.file_name().to_string_lossy().parse::<u32>() else {
            continue;
        };
        if sid_of(pid) == Some(sid) {
            found.push(pid);
        }
    }
    found
}

/// The pid of the `basalt`-named server whose argv carries `--port <port>`.
fn find_server_pid(port: u16) -> Option<u32> {
    let needle = port.to_string();
    let entries = fs::read_dir("/proc").ok()?;
    for entry in entries.flatten() {
        let Ok(pid) = entry.file_name().to_string_lossy().parse::<u32>() else {
            continue;
        };
        let Some(words) = proc_cmdline(pid) else { continue };
        let Some(first) = words.first() else { continue };
        if Path::new(first).file_name().is_some_and(|name| name == "basalt")
            && words.windows(2).any(|w| w[0] == "--port" && w[1] == needle)
        {
            return Some(pid);
        }
    }
    None
}

/// The pids whose parent is `pid` (our own children, from `/proc`).
fn children_of(pid: u32) -> Vec<u32> {
    let mut kids = Vec::new();
    let Ok(entries) = fs::read_dir("/proc") else {
        return kids;
    };
    for entry in entries.flatten() {
        let Ok(candidate) = entry.file_name().to_string_lossy().parse::<u32>() else {
            continue;
        };
        let Ok(stat) = fs::read_to_string(format!("/proc/{candidate}/stat")) else {
            continue;
        };
        let Some(close) = stat.rfind(')') else { continue };
        let Some(parent) = stat[close + 1..].split_whitespace().nth(1) else {
            continue;
        };
        if parent.parse::<u32>() == Ok(pid) {
            kids.push(candidate);
        }
    }
    kids
}

/// True when `/proc/<pid>/cmdline` names `socat`.
fn is_socat(pid: u32) -> bool {
    proc_cmdline(pid).is_some_and(|words| words.first().is_some_and(|w| w.ends_with("socat")))
}

/// Every live `socat` forwarding to `fake_port` (this run's own port, so a
/// match is always this test's own child or one it failed to end).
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

/// A signal by pid (never by name, never `pkill`), through the same `kill`
/// the LC5 boot tests use.
fn signal(sig: &str, pid: u32) {
    let _ = Command::new("kill").args([sig, &pid.to_string()]).status();
}

/// The server booted through the launcher: the child we spawned (the
/// launcher, which `exec`s into flowtilla; `setsid`ed in the session test),
/// the flowtilla pid, and whether that pid is the child we reap.
struct Boot {
    child: Child,
    /// the flowtilla pid (the child's own pid without `setsid`; found under
    /// `/proc` by `--port` with `setsid`, which may fork).
    pid: u32,
    /// true when `child` IS the flowtilla process and we reap it.
    owns: bool,
    port: u16,
    out_log: PathBuf,
    err_log: PathBuf,
}

impl Boot {
    /// Spawn the launcher on the built `flowtilla` with the LC5 boot config.
    /// `with_setsid` runs it under `setsid`, so the launcher (then flowtilla)
    /// leads its own session, the way `llm-serve` launches servers.
    fn start(dir: &Path, fake_port: u16, with_setsid: bool) -> Self {
        let config = write_config(dir, fake_port);
        let port = free_port();
        let cache = dir.join("cache");
        fs::create_dir_all(&cache).expect("the cache dir creates");
        let out_log = dir.join("flowtilla.out.log");
        let err_log = dir.join("flowtilla.err.log");
        let out = fs::File::create(&out_log).expect("the stdout log opens");
        let err = fs::File::create(&err_log).expect("the stderr log opens");
        let mut cmd = if with_setsid {
            let mut c = Command::new("setsid");
            c.arg(launcher_path());
            c
        } else {
            Command::new(launcher_path())
        };
        let child = cmd
            .arg(env!("CARGO_BIN_EXE_flowtilla"))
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
            .expect("the launcher spawns");
        let boot = Self {
            child,
            pid: 0,
            owns: !with_setsid,
            port,
            out_log,
            err_log,
        };
        boot.find_pid(with_setsid)
    }

    /// Find the flowtilla pid: the exec'd child is the launcher's own pid
    /// (wait for the `exec` to have replaced the script's argv[0]); under
    /// `setsid` the pid can be the grandchild's, so find it by argv[0]
    /// `basalt` with our `--port`.
    fn find_pid(mut self, with_setsid: bool) -> Self {
        let deadline = std::time::Instant::now() + BOOT_WAIT;
        loop {
            if with_setsid {
                if let Some(pid) = find_server_pid(self.port) {
                    self.pid = pid;
                    self.owns = self.child.id() == pid;
                    return self;
                }
            } else if proc_cmdline(self.child.id()).is_some_and(|words| {
                words
                    .first()
                    .is_some_and(|w| Path::new(w.as_str()).file_name().is_some_and(|n| n == "basalt"))
            }) {
                self.pid = self.child.id();
                return self;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "no flowtilla named basalt on port {} appeared within {} s: {}",
                self.port,
                BOOT_WAIT.as_secs(),
                self.tails()
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    }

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
        if self.pid != 0 {
            for kid in children_of(self.pid) {
                if is_socat(kid) {
                    signal("-9", kid);
                }
            }
            if !self.owns {
                for pid in session_pids(sid_of(self.pid).unwrap_or(0)) {
                    signal("-9", pid);
                }
            }
        }
        let running = self.child.try_wait().is_ok_and(|status| status.is_none());
        if running {
            signal("-9", self.child.id());
        }
        let _ = self.child.wait();
    }
}

/// One hand-written HTTP/1.1 request with `Connection: close`.
fn request(method: &str, path: &str) -> Vec<u8> {
    format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nUser-Agent: tg1d-identity\r\n\
         Accept: */*\r\nConnection: close\r\n\r\n"
    )
    .into_bytes()
}

/// Send `req` on a fresh socket, read to EOF or `stop_at`, bounded.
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

fn status_of(answer: &[u8]) -> Option<u16> {
    let first_line = String::from_utf8_lossy(answer).lines().next()?.to_owned();
    let mut words = first_line.split(' ');
    let version = words.next()?;
    version.starts_with("HTTP/").then(|| words.next()?.parse().ok())?
}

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
        if boot.owns {
            let exited = boot.child.try_wait().expect("try_wait the flowtilla child");
            assert!(
                exited.is_none(),
                "flowtilla exited with {exited:?} before /health was 200: {}",
                boot.tails()
            );
        }
        let answer = raw(boot.port, request("GET", "/health")).await;
        if status_of(&answer) == Some(200) {
            return;
        }
        assert!(
            Path::new(&format!("/proc/{}", boot.pid)).exists(),
            "the flowtilla process {} died before /health was 200: {}",
            boot.pid,
            boot.tails()
        );
        assert!(
            tokio::time::Instant::now() < deadline,
            "GET /health never answered 200 within {} s: {}",
            BOOT_WAIT.as_secs(),
            boot.tails()
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// Poll `GET /metrics` until the model's row reads `loaded` (the eager load
/// has finished and its `socat` child is alive).
async fn wait_loaded(boot: &mut Boot) {
    let deadline = tokio::time::Instant::now() + BOOT_WAIT;
    loop {
        let body = raw(boot.port, request("GET", "/metrics")).await;
        if payload_of(&body)
            .windows(b"\"loaded\"".len())
            .any(|w| w == b"\"loaded\"")
        {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "GET /metrics never showed the model loaded within {} s: {}",
            BOOT_WAIT.as_secs(),
            boot.tails()
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// Stop the server (our own SIGTERM to the pid we found), wait for it to
/// end, end the fake, then the LC5 no-orphan checks.
async fn finish(boot: &mut Boot, fake: Fake) {
    let fake_port = fake.port;
    if boot.owns && boot.child.try_wait().expect("try_wait").is_none() {
        signal("-TERM", boot.pid);
    }
    if boot.owns {
        let deadline = tokio::time::Instant::now() + BOOT_WAIT;
        loop {
            if let Some(status) = boot.child.try_wait().expect("try_wait the flowtilla child") {
                assert!(
                    status.success(),
                    "flowtilla ended by our SIGTERM with {status}, not success: {}",
                    boot.tails()
                );
                break;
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
    fake.kill();
    drop(fake);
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

/// (a) No Flowtilla CLI flag or subcommand NAME contains `--serve`.
///
/// The source of truth is the parser's OWN flag table: the long options of
/// the `ServerArgs` clap `Parser` (`cli.rs` 16-51), which `cli.rs`'s
/// `long_options()` reads off `ServerArgs::command()` and
/// `parse_server_cli()` consumes - the same table decides which words are
/// the server's own and which pass through to the engine. `flowtilla
/// --help` prints NO table in this build (a `--help` word is not one of the
/// `ServerArgs` longs, so `keep_known` drops it before clap and the binary
/// dies on the missing `--config`), so the table is probed through the
/// public `parse_server_cli` instead: a table name comes back as a
/// server word (`--serve` would too), a name outside the table comes back
/// as an engine word. The table's names are the fields' long forms listed
/// at the bottom of this test's expectations; the whole universe of names
/// the binary may carry as its own options is this table (the binary parses
/// nothing else), and every `serve*` candidate below is shown to be NOT in
/// it. There are no subcommands: `ServerArgs` is a plain `Parser`, and the
/// probe shows any bare word is refused (`unexpected '<word>'`), so no
/// subcommand of any name - serve included - exists.
#[test]
fn identity_no_server_flag_is_named_serve() {
    // The names of the parser's own long options, one per `ServerArgs`
    // field (cli.rs 16-51) in field order.
    let table: &[&str] = &[
        "port",
        "host",
        "config",
        "co-resident",
        "outside-mib",
        "model-cache-mib",
        "ram-reserve-mib",
        "max-running",
        "mock-engine",
        "api-key",
        "api-key-file",
    ];
    // A `--serve` substring in a `--name` flag form needs the name to start
    // with `serve`.
    for name in table {
        assert!(
            !format!("--{name}").contains("--serve"),
            "the server flag --{name} carries the substring --serve (llm-serve's do_status would read a basalt --serve ps line as an ENGINE line)"
        );
    }
    // Every table name is the parser's own: it lands in `server_words`
    // (a switch given an explicit value is the parser's own refusal naming
    // the flag - also a proof the name is in the table).
    for name in table {
        let flag = format!("--{name}");
        let probe = format!("--{name}=1");
        match parse_server_cli(&[probe]) {
            Ok(parsed) => assert!(
                parsed.server_words.iter().any(|w| w == &flag),
                "--{name} is a ServerArgs field but parse_server_cli did not keep it as a server word"
            ),
            Err(err) => assert!(
                err.contains("ignored explicit argument"),
                "--{name} is a switch of the table; its only legal refusal is the explicit-argument one, got: {err}"
            ),
        }
    }
    // No `serve*` name is the parser's own: every one passes through as an
    // engine word (so it can never appear in a `flowtilla ... --serve` ps
    // line through the server's own options, only as an engine word - the
    // launcher refuses those outright, see test (c)).
    for name in [
        "serve",
        "server",
        "serve-model",
        "serve-models",
        "serve-x",
        "served",
        "serverless",
    ] {
        let flag = format!("--{name}");
        let parsed = parse_server_cli(&[format!("--{name}=x")])
            .unwrap_or_else(|err| panic!("--{name} must pass through as an engine word, refusal: {err}"));
        assert!(
            !parsed.server_words.iter().any(|w| w == &flag),
            "--{name} is NOT allowed to be a Flowtilla server flag"
        );
        assert!(
            parsed.engine_words.iter().any(|w| w == &flag),
            "--{name} is neither a server flag nor an engine pass-through word: {parsed:?}"
        );
    }
    // No subcommands: any bare first word is refused as `unexpected`, so
    // `serve` is not a subcommand either.
    for word in ["serve", "server", "run"] {
        let err = parse_server_cli(&[word.to_string()]).expect_err("a bare word is no subcommand of flowtilla");
        assert!(err.contains("unexpected"), "the bare word {word:?}: {err}");
    }
}

/// (b) Booted through the launcher on the HTTP fake: `/proc/<pid>/cmdline`'s
/// argv[0] basename is `basalt`, no argument contains `--serve`, and
/// `/proc/<pid>/exe`'s basename is `flowtilla` (`llm-serve`'s `gpu_holders`
/// matches `/proc/<pid>/exe`, so the server stays no GPU holder). With
/// `FLOWTILLA_TOOLS_DIR` set, `llm-serve --ports` must list the booted port;
/// unset, that ONE check prints its skip.
#[tokio::test(flavor = "multi_thread")]
async fn identity_booted_as_basalt_process() {
    require_program("socat", "install it (apt install socat)");
    let dir = scratch("booted_as_basalt");
    let fake = start(vec![health_route()]);
    let mut boot = Boot::start(&dir, fake.port, false);
    wait_health(&mut boot).await;
    wait_loaded(&mut boot).await;
    // The fake really served the child's health probes (the LC5 fake's own
    // recording API, read field by field).
    let seen = fake.requests();
    let probe = seen
        .iter()
        .find(|s| s.method == "GET" && s.path == "/health")
        .unwrap_or_else(|| {
            panic!(
                "the fake saw no GET /health, only {} probes: {}",
                seen.len(),
                boot.tails()
            )
        });
    assert!(
        probe.query.is_empty(),
        "the health probe carries a query {}",
        probe.query
    );
    assert!(probe.body.is_empty(), "the health probe carries a body");
    assert!(
        probe.headers.iter().any(|(name, _)| name == "host"),
        "the health probe has no Host header"
    );
    let words = proc_cmdline(boot.pid).expect("the server's /proc cmdline reads");
    let argv0 = words.first().expect("the cmdline carries argv[0]");
    assert_eq!(
        Path::new(argv0.as_str()).file_name(),
        Some(std::ffi::OsStr::new("basalt")),
        "argv[0] of the booted server is {argv0:?}, not basalt (llm-serve's is_server_listener matches only basalt/llama-server): {}",
        boot.tails()
    );
    for word in &words {
        assert!(
            !word.contains("--serve"),
            "the booted cmdline carries {word:?} with --serve; llm-serve's do_status would read the basalt --serve ps line as an ENGINE line"
        );
    }
    assert_eq!(
        proc_exe_basename(boot.pid).as_deref(),
        Some("flowtilla"),
        "/proc/{}/exe is not the flowtilla binary",
        boot.pid
    );
    // The optional real-tool check: only when the operator's tools dir is
    // given; unset skips THIS check only (never the identity asserts).
    match std::env::var("FLOWTILLA_TOOLS_DIR") {
        Ok(tools_dir) => {
            let llm_serve = Path::new(&tools_dir).join("llm-serve");
            let out = Command::new("timeout")
                .args(["60"])
                .arg(&llm_serve)
                .arg("--ports")
                .output()
                .unwrap_or_else(|e| panic!("running {}: {e}", llm_serve.display()));
            let text = format!(
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            assert!(
                text.split_whitespace()
                    .any(|word| word == boot.port.to_string() || word == format!(":{}", boot.port)),
                "llm-serve --ports did not list the booted port {}:\n{text}",
                boot.port
            );
        }
        Err(_) => eprintln!("skipped: FLOWTILLA_TOOLS_DIR is not set"),
    }
    finish(&mut boot, fake).await;
}

/// (c) The launcher refuses a `--serve-x` argument and a `--mock-engine`
/// argument (llm-serve's `is_server_listener` excludes `--mock-engine`) with
/// exit 2 and a one-line reason, and starts nothing.
#[test]
fn identity_launcher_refuses_serve_and_mock_engine() {
    let dir = scratch("refuses_args");
    let marker = dir.join("marker");
    let fake_bin = dir.join("fake-flowtilla");
    fs::write(&fake_bin, format!("#!/bin/sh\necho started > {}\n", marker.display())).expect("the fake binary writes");
    fs::set_permissions(&fake_bin, fs::Permissions::from_mode(0o755)).expect("the fake binary is executable");
    for refused in ["--serve-x", "--mock-engine"] {
        let out = Command::new(launcher_path())
            .arg(&fake_bin)
            .arg(refused)
            .output()
            .expect("the launcher runs");
        assert_eq!(
            out.status.code(),
            Some(2),
            "the launcher must refuse {refused} with exit 2, got {:?}: {}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        );
        let reason = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(
            reason.lines().count() == 1 && reason.contains(refused),
            "the refusal of {refused} is a one-line reason naming it, got: {reason:?}"
        );
        assert!(
            !marker.exists(),
            "the launcher exec'd the flowtilla binary despite refusing {refused}"
        );
    }
}

/// (d) The GAP test: `/props` does not answer `model_path` yet in this
/// build.
///
/// Plan §10.2 item 2 lists `/props` (`model_path`, `model_alias`) among the
/// fields `llm-serve`/`llm-stats` read, and `routes/mod.rs`'s `engine_facts`
/// default says "LC5 fills it" - the LC5 wiring of the engine facts into
/// `ServerConfig` (plan §6's phase-2 LC5 row: `server/{main,lib}.rs`, the
/// MVP table's TG1 row depends on it) is what lands it. `main.rs` fills no
/// `engine_facts` on this tree, so `/props` answers only the router's own
/// books (`status.rs`'s facts-less body) and the field is ABSENT. When the
/// LC5 wiring lands, rename and extend this test to assert the answer
/// equals the engine child's `--model` argument byte for byte, read from
/// the child's `/proc/<pid>/cmdline` (the openai_child profile renders
/// `{model_path}` into the child's argv). It is a failure, never a skip.
#[tokio::test(flavor = "multi_thread")]
async fn identity_props_model_path_gap() {
    require_program("socat", "install it (apt install socat)");
    let dir = scratch("props_gap");
    let fake = start(vec![health_route()]);
    let mut boot = Boot::start(&dir, fake.port, false);
    wait_health(&mut boot).await;
    wait_loaded(&mut boot).await;
    let answer = raw(boot.port, request("GET", "/props")).await;
    assert_eq!(status_of(&answer), Some(200), "GET /props: {}", boot.tails());
    let body: serde_json::Value = serde_json::from_slice(&payload_of(&answer)).expect("the /props body is JSON");
    assert_eq!(body["model_alias"], "m", "the /props body: {body}");
    assert!(
        body.get("model_path").is_none(),
        "/props answers model_path = {} on a build whose engine facts are not wired yet: \
         the LC5 wiring (plan §6 LC5 row, fills routes/mod.rs's engine_facts) landed - \
         extend this test to compare the value with the engine child's --model argument \
         byte for byte instead of pinning the gap",
        body["model_path"]
    );
    finish(&mut boot, fake).await;
}

/// (e) A TERM to the server's WHOLE session ends flowtilla and its engine
/// child (the `socat` here) within the stop bound and leaves nothing of the
/// session - the way `llm-serve`'s `stop_session` signals `pkill -TERM -s
/// <sid>`, reproduced by pid from `/proc/<pid>/stat` (never `pkill`, never
/// by name). The server is launched under `setsid` so it leads the session,
/// exactly as `llm-serve`'s stop_pidfile comment records ("setsid at launch:
/// pgid == sid").
#[tokio::test(flavor = "multi_thread")]
async fn identity_session_term_ends_server_and_engine() {
    require_program("socat", "install it (apt install socat)");
    require_program("setsid", "util-linux's setsid launches the session");
    let dir = scratch("session_term");
    let fake = start(vec![health_route()]);
    let mut boot = Boot::start(&dir, fake.port, true);
    wait_health(&mut boot).await;
    wait_loaded(&mut boot).await;
    let sid = sid_of(boot.pid).expect("the server has a session");
    assert_eq!(sid, boot.pid, "the setsid launch left the server leading no session");
    let engine = socats_forwarding(fake.port);
    assert!(
        engine.iter().all(|pid| session_pids(sid).contains(pid)),
        "the engine socat {engine:?} is not inside the server's session {sid}"
    );
    assert!(!engine.is_empty(), "the loaded model runs no socat engine child");
    // The session TERM, pid by pid from /proc (stop_session's `pkill -TERM
    // -s <sid>` without pkill).
    let members = session_pids(sid);
    assert!(
        members.contains(&boot.pid),
        "the server is not a member of its own session"
    );
    for pid in &members {
        signal("-TERM", *pid);
    }
    // The stop bound: every member gone (ours reaped by us, the forked
    // grandchild by its reparent).
    let deadline = tokio::time::Instant::now() + BOOT_WAIT;
    let left = loop {
        if boot.owns {
            let _ = boot.child.try_wait();
        }
        let left: Vec<u32> = session_pids(sid)
            .into_iter()
            .filter(|pid| proc_cmdline(*pid).is_some())
            .collect();
        if left.is_empty() || tokio::time::Instant::now() >= deadline {
            break left;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    };
    assert!(
        left.is_empty(),
        "session {sid} still holds {left:?} {} s after the session TERM: {}",
        BOOT_WAIT.as_secs(),
        boot.tails()
    );
    assert!(
        !Path::new(&format!("/proc/{}", boot.pid)).exists(),
        "flowtilla {} outlived the session TERM",
        boot.pid
    );
    let fake_port = fake.port;
    fake.kill();
    drop(fake);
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
        "socat processes {left:?} outlived the session TERM of the server session {sid}"
    );
}
