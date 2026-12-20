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
//! - `/props`' `model_path` equals the engine child's `--model` argument byte
//!   for byte, read from the child's `/proc/<pid>/cmdline`
//!   (`identity_props_model_path`);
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

#[path = "support/boot_port.rs"]
mod boot_port;
#[path = "../../flowtilla-engine/tests/fake_openai/fake.rs"]
mod fake;
#[path = "support/proc_guard.rs"]
mod proc_guard;

use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::os::unix::fs::PermissionsExt as _;
use std::os::unix::process::ExitStatusExt as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use fake::{load, start, Fake, Resp, Route, Step};
use flowtilla_config::cli::parse_server_cli;
use proc_guard::{become_subreaper, descendants, end_tree, own_pid, parents_in, ppid_of, reap_tree, REAP_WAIT};
use serde_json::json;

/// The bound of waiting for the binary to boot (`/health` 200, model
/// `loaded`) and of waiting for the session to empty after the session TERM.
const BOOT_WAIT: Duration = Duration::from_secs(30);
/// The bound of one raw socket read.
const READ_WAIT: Duration = Duration::from_secs(20);
/// The grace a stopped `socat` may take to disappear (the stop ladder plus
/// forked forwarders closing with the dropped connections).
const SOCAT_GRACE: Duration = Duration::from_secs(20);
/// The bound of the Drop liveness poll in
/// `drop_never_signals_outside_the_test_tree`: a SIGKILLed stranger ends
/// within milliseconds of the signal, a never-signalled `sleep 60` never
/// ends, so the poll separates the two with room to spare.
const DROP_PROBE_WAIT: Duration = Duration::from_secs(5);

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

/// The PATH program `name`: the first executable file of that name on PATH.
fn which(name: &str) -> Option<PathBuf> {
    std::env::var_os("PATH")
        .into_iter()
        .flat_map(|path| std::env::split_paths(&path).collect::<Vec<_>>())
        .map(|dir| dir.join(name))
        .find(|candidate| {
            fs::metadata(candidate).is_ok_and(|meta| meta.is_file() && meta.permissions().mode() & 0o111 != 0)
        })
}

/// A required PATH program: a missing one is a failure, never a skip. The
/// fake's `fixture` helper stays referenced so the shared fake reads alive
/// here as it does in `boot_openai_child.rs`.
fn require_program(name: &str, hint: &str) {
    assert!(
        which(name).is_some(),
        "{name} is required for the TG1d identity tests: {hint}"
    );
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

/// The one-profile `--config` of `boot_openai_child.rs`, with the profile's argv
/// carrying `--model {model_path}` the way a real `openai_child` launch does
/// (`llama_server.json`'s `--model {model_path}`): the child is a loopback
/// `socat` from the port the launcher hands `{port}` to the fake, wrapped in
/// `bash -c` so the model words stay in the child's OWN `/proc/<pid>/cmdline`
/// (an `exec` would replace them, and `socat` itself refuses any word but its
/// two addresses) - `bash -c '<socat> & wait'` keeps the wrapper's argv intact,
/// the stop ladder's process-group signal still ends the `socat` with it (the
/// fork stays in the group), and when the ladder ends the `socat` the wrapper's
/// `wait` returns and the wrapper exits by itself. `identity_props_model_path`
/// reads the `--model` word from the child's cmdline and compares it with
/// `/props`.
fn write_config(dir: &Path, fake_port: u16) -> PathBuf {
    let config = json!({
        "version": 2,
        "server": {},
        "engine": {},
        "profiles": [{
            "name": "fakechild",
            "argv": ["bash", "-c",
                     format!("socat TCP-LISTEN:{{port}},bind=127.0.0.1,reuseaddr,fork \
                              TCP:127.0.0.1:{fake_port} & wait"),
                     "--model", "{model_path}"],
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

/// The target of `/proc/<pid>/exe` (the REAL executable), canonicalized so
/// it compares equal to the test's own binary path.
fn proc_exe(pid: u32) -> Option<PathBuf> {
    let exe = fs::read_link(format!("/proc/{pid}/exe")).ok()?;
    exe.canonicalize().ok()
}

/// The canonical path of the test's own flowtilla binary
/// (`CARGO_BIN_EXE_flowtilla`).
fn own_binary_exe() -> Option<PathBuf> {
    Path::new(env!("CARGO_BIN_EXE_flowtilla")).canonicalize().ok()
}

/// The canonical executables a Flowtilla server session may hold: the test's
/// own flowtilla binary and the engine program (socat).
fn session_exes() -> (Option<PathBuf>, Option<PathBuf>) {
    (
        own_binary_exe(),
        which("socat").and_then(|path| path.canonicalize().ok()),
    )
}

/// True when `/proc/<pid>/exe` is one of `exes`: the filter the session
/// TERM applies, so a signal never reaches a session member that is not
/// one of ours.
fn exe_is_one_of(pid: u32, exes: &(Option<PathBuf>, Option<PathBuf>)) -> bool {
    let Some(exe) = proc_exe(pid) else {
        return false;
    };
    Some(&exe) == exes.0.as_ref() || Some(&exe) == exes.1.as_ref()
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

/// The pid of the `basalt`-named server whose argv carries `--port <port>`
/// AND whose `/proc/<pid>/exe` is the test's own flowtilla binary: argv[0]
/// alone can be forged or stale, the exe is the real identity (the same one
/// `llm-serve`'s `gpu_holders` matches).
fn find_server_pid(port: u16) -> Option<u32> {
    let needle = port.to_string();
    let own_exe = own_binary_exe()?;
    let entries = fs::read_dir("/proc").ok()?;
    for entry in entries.flatten() {
        let Ok(pid) = entry.file_name().to_string_lossy().parse::<u32>() else {
            continue;
        };
        let Some(words) = proc_cmdline(pid) else { continue };
        let Some(first) = words.first() else { continue };
        if Path::new(first).file_name().is_some_and(|name| name == "basalt")
            && words.windows(2).any(|w| w[0] == "--port" && w[1] == needle)
            && proc_exe(pid).is_some_and(|exe| exe == own_exe)
        {
            return Some(pid);
        }
    }
    None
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

/// A session member still LIVE: its `/proc/<pid>/stat` names a state that is
/// neither `Z` (zombie: ended, only awaiting its parent's reap) nor `X` (going
/// away), and the stat itself reads. The zombie is the session test's own
/// late-comer: the engine `socat`'s fork for a health probe that ends AFTER
/// its parent ended - reparented to this test process (the subreaper), which
/// reaps it only at Drop - and a zombie is no longer a member holding the
/// session, the same reading `tool_gate.rs`'s `live_tree` gives (ds-tg1d-r8:
/// `ENOENT`/`ESRCH` only count as ended; any other read error is an error,
/// never "ended").
fn live_in_session(pid: u32) -> bool {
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
        Self::start_with_path(dir, fake_port, with_setsid, None)
    }

    /// `start` with the server's `PATH` replaced by `path`. The engine is
    /// spawned through `setpriv --pdeathsig TERM` only when `setpriv` is on
    /// the server's PATH; a PATH without it takes the documented bare-argv
    /// path (one `NO_PDEATHSIG_WARNING`, the start never fails for it), so an
    /// early server death really orphans the engine socat - the orphan the
    /// tree-reaping Drop must end. Used by the early-server-death test;
    /// every other boot passes `None` and keeps the inherited PATH.
    fn start_with_path(dir: &Path, fake_port: u16, with_setsid: bool, path: Option<&Path>) -> Self {
        // This test process becomes a child subreaper BEFORE the server
        // spawns, so every orphan of the server stays in our tree for Drop.
        become_subreaper();
        let config = write_config(dir, fake_port);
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
                let mut cmd = if with_setsid {
                    let mut c = Command::new("setsid");
                    c.arg(launcher_path());
                    c
                } else {
                    Command::new(launcher_path())
                };
                if let Some(path) = path {
                    cmd.env("PATH", path);
                }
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
                boot_port::Spawned {
                    child,
                    err_log: err_log.clone(),
                }
            },
            boot_port::fresh_ports(),
        );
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

/// Every live process whose argv[0] is `mark` (a zombie's cmdline is empty,
/// so a dead one never matches).
fn marked(mark: &str) -> Vec<u32> {
    let mut found = Vec::new();
    let Ok(entries) = fs::read_dir("/proc") else {
        return found;
    };
    for entry in entries.flatten() {
        let Ok(pid) = entry.file_name().to_string_lossy().parse::<u32>() else {
            continue;
        };
        if proc_cmdline(pid).is_some_and(|words| words.first().is_some_and(|w| w.as_str() == mark)) {
            found.push(pid);
        }
    }
    found
}

/// The one process marked `mark`, waited for up to `BOOT_WAIT`.
fn wait_marked(mark: &str) -> u32 {
    let deadline = std::time::Instant::now() + BOOT_WAIT;
    loop {
        if let [pid] = marked(mark)[..] {
            return pid;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "no process marked {mark} appeared within {} s",
            BOOT_WAIT.as_secs()
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Drop's tree rule as a unit check: Drop reaps only THIS test process's
/// own tree, never a process outside it. The stranger is a `sleep` orphaned
/// BEFORE this process became a subreaper, so it reparented outside our tree
/// (to init or an outer subreaper); its argv[0] is a marker naming this
/// process. The Boot under check carries the stranger's pid as its server pid
/// and an already-reaped child: Drop must leave the stranger running.
#[test]
fn drop_never_signals_outside_the_test_tree() {
    require_program("bash", "bash's exec -a names the stranger");
    let dir = scratch("drop_outside_tree");
    let out_log = dir.join("stranger.out.log");
    let err_log = dir.join("stranger.err.log");
    fs::write(&out_log, "").expect("the out log writes");
    fs::write(&err_log, "").expect("the err log writes");
    let mark = format!("tg1d-stranger-{}", own_pid());
    let mut parent = Command::new("bash")
        .args(["-c", "exec -a \"$1\" sleep 60 & exit 0", "bash", &mark])
        .spawn()
        .expect("the stranger's parent spawns");
    parent.wait().expect("the stranger's parent exits");
    let stranger = wait_marked(&mark);
    assert!(
        !descendants(own_pid()).contains(&stranger),
        "the stranger {stranger} is still in our tree: it must be orphaned outside it for this check to bite"
    );
    become_subreaper();
    let true_bin = which("true").expect("coreutils' true is on PATH");
    let mut reaped = Command::new(true_bin).spawn().expect("the reaped child spawns");
    reaped.wait().expect("the reaped child exits");
    let boot = Boot {
        child: reaped,
        pid: stranger,
        owns: false,
        port: 0,
        out_log,
        err_log,
    };
    drop(boot);
    let deadline = std::time::Instant::now() + DROP_PROBE_WAIT;
    let alive = loop {
        let alive = marked(&mark).contains(&stranger);
        if !alive || std::time::Instant::now() >= deadline {
            break alive;
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    // Our own clean-up: the marked stranger, by pid.
    signal("-9", stranger);
    assert!(
        alive,
        "Drop signalled the stranger {stranger}, which is outside the test's tree"
    );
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
/// The sources of truth are the TWO tables `parse_server_cli` consumes: the
/// long options of the `ServerArgs` clap `Parser` (`cli.rs` 17-51, which
/// `cli.rs`'s `long_options()` reads off `ServerArgs::command()`), and the
/// config-file option names of `schema::server_option` (`schema.rs` 84ff),
/// which `parse_server_cli` also treats as the server's own (cli.rs ~182).
/// Neither table is enumerable from the test: `flowtilla-server` does not
/// depend on `clap` and `flowtilla-config` does not re-export it, so
/// `ServerArgs::command().get_arguments()` is out of reach, and
/// `schema::server_option` is a private `match` whose only public face is
/// the per-name `schema::is_server_option` - there is NO public list or
/// enumeration of the schema names. The names below are therefore READ off
/// those two sources (the `ServerArgs` fields in field order; every arm of
/// `server_option`'s match) and pinned back to the public API: the clap
/// table through `parse_server_cli`'s `server_words`, the schema table
/// through `schema::is_server_option` and through `parse_server_cli` (every
/// schema name is consumed by the server, never passed through as an engine
/// word). When a source gains a name, these lists must gain it too - the
/// `--serve` assertion below is what a new `serve*` name trips first.
/// `flowtilla --help` prints NO table in this build (a `--help` word is not
/// one of the `ServerArgs` longs, so `keep_known` drops it before clap and
/// the binary dies on the missing `--config`), so both tables are probed
/// through the public `parse_server_cli` instead: a table name is kept as
/// the server's own (`--serve` would be too), a name outside both comes
/// back as an engine word. There are no subcommands: `ServerArgs` is a
/// plain `Parser`, and the probe shows any bare word is refused
/// (`unexpected '<word>'`), so no subcommand of any name - serve included -
/// exists.
#[test]
fn identity_no_server_flag_is_named_serve() {
    // The `ServerArgs` fields' long forms (cli.rs 17-51), in field order.
    let clap_table: &[&str] = &[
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
    // Every name `schema::server_option` accepts (schema.rs 85-148), read
    // off its match arms: the switches, the `--no-` bool opts, the
    // repeatables (Append) and the single-value options. No public list or
    // enumeration of these exists (only the per-name `is_server_option`).
    let schema_table: &[&str] = &[
        // OptKind::Switch
        "co-resident",
        "debug",
        "fit-max-tokens",
        "force-call-on-reopen",
        "image-remote-only",
        "lazy",
        "mock-engine",
        "open",
        "request-lines",
        "totals-reset",
        // OptKind::BoolOpt
        "grammar",
        "kv-pool",
        "no-grammar",
        "no-kv-pool",
        // OptKind::Append
        "allowed-host",
        "cors-origin",
        "image-dir",
        "image-url-host",
        "script",
        // OptKind::Value
        "alias",
        "answer-room",
        "api-key",
        "api-key-file",
        "cost-cache-hit",
        "cost-cache-write",
        "cost-in",
        "cost-out",
        "dynatemp-exponent",
        "dynatemp-max",
        "dynatemp-min",
        "engine-bin",
        "frequency-penalty",
        "gbnf-grammar",
        "gpu",
        "gpu-mode",
        "gpu-share",
        "host",
        "idle-sleep",
        "idle-unload",
        "max-payload-mib",
        "max-running",
        "min-free-vram-mib",
        "min-p",
        "model",
        "model-cache-mib",
        "more-samplers",
        "outside-mib",
        "penalty-last-n",
        "port",
        "presence-penalty",
        "reasoning-budget-tokens",
        "reasoning-effort",
        "repetition-penalty",
        "seed",
        "session-headers",
        "smoothing-curve",
        "smoothing-factor",
        "temperature",
        "thinking-loop-tokens",
        "tokenizer",
        "top-a",
        "top-k",
        "top-p",
        "totals-file",
        "tfs",
        "typical",
        "video-max-tokens",
        "vision",
        "xtc-probability",
        "xtc-threshold",
    ];
    // A `--serve` substring in a `--name` flag form needs the name to start
    // with `serve`: asserted over EVERY name of BOTH sources first, so a new
    // `serve*` name in either table trips here whatever else it does.
    for name in clap_table.iter().chain(schema_table.iter()) {
        assert!(
            !format!("--{name}").contains("--serve"),
            "the server flag --{name} carries the substring --serve (llm-serve's do_status would read a basalt --serve ps line as an ENGINE line)"
        );
    }
    // Every schema name is one the public API agrees is the server's own.
    for name in schema_table {
        assert!(
            flowtilla_config::schema::is_server_option(name),
            "--{name} is in the test's schema table but schema::is_server_option refuses it: schema.rs's server_option changed - update the table read off it"
        );
    }
    // Every clap name is the parser's own: it lands in `server_words`
    // (a switch given an explicit value is the parser's own refusal naming
    // the flag - also a proof the name is in the table).
    for name in clap_table {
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
    // Every schema name is the server's own to `parse_server_cli` too: a
    // switch refuses the explicit value (the same argparse refusal, in the
    // schema's own option forms), a value option is consumed - and NONE of
    // them ever passes through as an engine word. The passthrough check
    // compares `engine_words` against the EXACT probe word (`--name=1`) and
    // against the flag form (`--name`): `split_engine_extras` (cli.rs
    // 346-363) splits a passed-through `--name=1` into `--name` + `1` (the
    // serve* probe below asserts that split form), so both forms are checked
    // - the exact probe word catches a parser that echoes the word unsplit.
    for name in schema_table {
        let flag = format!("--{name}");
        let probe = format!("--{name}=1");
        match parse_server_cli(std::slice::from_ref(&probe)) {
            Ok(parsed) => assert!(
                !parsed.engine_words.iter().any(|w| w == &probe || w == &flag),
                "--{name} is a schema option but parse_server_cli passed it through as an engine word: {:?}",
                parsed.engine_words
            ),
            Err(err) => assert!(
                err.contains("ignored explicit argument"),
                "--{name} is a switch of the schema; its only legal refusal is the explicit-argument one, got: {err}"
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

/// The server's direct child whose `/proc/<pid>/cmdline` carries `--model` -
/// the engine child of the loaded model (the config's profile renders
/// `--model {model_path}` into the child's argv, `write_config`). Its pid and
/// the cmdline's words; `None` when no child of the server carries the word.
fn engine_model_child(server: u32) -> Option<(u32, Vec<String>)> {
    let entries = fs::read_dir("/proc").ok()?;
    for entry in entries.flatten() {
        let Ok(pid) = entry.file_name().to_string_lossy().parse::<u32>() else {
            continue;
        };
        if ppid_of(pid) != Some(server) {
            continue;
        }
        let Some(words) = proc_cmdline(pid) else { continue };
        if words.iter().any(|word| word == "--model") {
            return Some((pid, words));
        }
    }
    None
}

/// (d) `/props`' `model_path` is the engine child's `--model` argument byte for
/// byte (plan §10.2 item 2: the field `llm-serve`/`llm-stats` read; Python's
/// `serve/handler.py` 971-973 answers `svc.engine.model_path` - the engine's
/// own `--model` word, `serve/engine/process.py` 300
/// `flag_value(args, "--model")`). The config's `openai_child` profile carries
/// `--model {model_path}` the way a real launch does (`write_config`, the
/// `llama_server` profile's own `--model {model_path}`): the word the router
/// rendered into the child's `/proc/<pid>/cmdline` - the profile's argv filled
/// from `LaunchSpec::model_path`, the model file's resolved path - and the word
/// the static engine facts answer for the model are the same bytes. It is a
/// failure, never a skip.
#[tokio::test(flavor = "multi_thread")]
async fn identity_props_model_path() {
    require_program("socat", "install it (apt install socat)");
    let dir = scratch("props_model_path");
    let fake = start(vec![health_route()]);
    let mut boot = Boot::start(&dir, fake.port, false);
    wait_health(&mut boot).await;
    wait_loaded(&mut boot).await;
    let answer = raw(boot.port, request("GET", "/props")).await;
    assert_eq!(status_of(&answer), Some(200), "GET /props: {}", boot.tails());
    let body: serde_json::Value = serde_json::from_slice(&payload_of(&answer)).expect("the /props body is JSON");
    assert_eq!(body["model_alias"], "m", "the /props body: {body}");
    let given = body
        .get("model_path")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_else(|| panic!("/props answers no model_path for the booted model: {body}"));
    let (pid, words) = engine_model_child(boot.pid).unwrap_or_else(|| {
        panic!(
            "the server {} runs no engine child whose cmdline carries --model: {}",
            boot.pid,
            boot.tails()
        )
    });
    let at = words
        .iter()
        .position(|word| word == "--model")
        .expect("the child's cmdline carries --model (engine_model_child matched on it)");
    let launched = words
        .get(at + 1)
        .unwrap_or_else(|| panic!("the child {pid}'s --model carries no value: {words:?}"));
    assert_eq!(
        given, launched,
        "/props' model_path is not the engine child's --model byte for byte \
         (/props: {given:?}, child {pid} cmdline: {words:?})"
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
    // -s <sid>` without pkill), filtered by exe: only members whose `/proc/<pid>/exe` is
    // the test's flowtilla binary or the engine program (socat) are signalled.
    let members = session_pids(sid);
    assert!(
        members.contains(&boot.pid),
        "the server is not a member of its own session"
    );
    let exes = session_exes();
    for pid in &members {
        if exe_is_one_of(*pid, &exes) {
            signal("-TERM", *pid);
        }
    }
    // The stop bound: every member gone (ours reaped by us, the forked
    // grandchild by its reparent) - a zombie is gone ([`live_in_session`]:
    // the engine `socat`'s late fork ends after its parent and waits for the
    // subreaper's reap, which Drop runs).
    let deadline = tokio::time::Instant::now() + BOOT_WAIT;
    let left = loop {
        if boot.owns {
            let _ = boot.child.try_wait();
        }
        let left: Vec<u32> = session_pids(sid)
            .into_iter()
            .filter(|pid| live_in_session(*pid))
            .collect();
        if left.is_empty() || tokio::time::Instant::now() >= deadline {
            break left;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    };
    assert!(
        left.is_empty(),
        "session {sid} still holds {left:?} {} s after the session TERM \
         (each: pid, parent, exe, cmdline {:?}): {}",
        BOOT_WAIT.as_secs(),
        left.iter()
            .map(|pid| (*pid, ppid_of(*pid), proc_exe_basename(*pid), proc_cmdline(*pid)))
            .collect::<Vec<_>>(),
        boot.tails()
    );
    // The loop above breaks on a session with no LIVE member, and a zombie
    // is no live member (`live_in_session`) - but a zombie still has a
    // `/proc/<pid>` entry until its parent reaps it, and the loop's
    // `try_wait` runs BEFORE its scan, so a server that exits between the
    // two leaves the loop broken on a zombie nobody has reaped yet. Reap
    // (bounded) before judging the pid gone: a server still alive here
    // keeps `/proc/<pid>` and fails below, as it should.
    let reap_deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        if boot.owns {
            let _ = boot.child.try_wait();
        }
        if !Path::new(&format!("/proc/{}", boot.pid)).exists() || std::time::Instant::now() >= reap_deadline {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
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

/// The subreaper rule as a unit check: a grandchild orphaned by its
/// parent's exit reparents to THIS test process (not init), so `reap_tree`
/// ends it.
#[test]
fn reap_tree_ends_a_reparented_grandchild() {
    let mark = format!("tg1d-orphan-{}", own_pid());
    become_subreaper();
    let mut parent = Command::new("bash")
        .args(["-c", "exec -a \"$1\" sleep 60 & exit 0", "bash", &mark])
        .spawn()
        .expect("the orphan's parent spawns");
    parent.wait().expect("the orphan's parent exits");
    let orphan = wait_marked(&mark);
    assert_eq!(
        ppid_of(orphan),
        Some(own_pid()),
        "the orphan {orphan} did not reparent to the subreaper test process"
    );
    reap_tree(REAP_WAIT).expect("reap_tree ends the whole tree");
    assert!(
        marked(&mark).is_empty(),
        "the reparented orphan {orphan} outlived reap_tree"
    );
}

/// A process spawned AFTER its parent died (the late-socat case): the outer
/// shell exits at once, and its backgrounded subshell spawns the marked
/// `sleep` 0.3 s later as ITS child - a grandchild of ours. `reap_tree` still
/// ends it: the subshell reparented to us, and once a pass kills it, the
/// sleep reparents to us for the next pass.
#[test]
fn reap_tree_ends_a_process_spawned_after_its_parent_died() {
    let mark = format!("tg1d-late-{}", own_pid());
    become_subreaper();
    let mut outer = Command::new("bash")
        .args([
            "-c",
            "( sleep 0.3; exec -a \"$1\" sleep 60 & wait ) & exit 0",
            "bash",
            &mark,
        ])
        .spawn()
        .expect("the outer shell spawns");
    outer.wait().expect("the outer shell exits");
    let late = wait_marked(&mark);
    assert_ne!(
        ppid_of(late),
        Some(own_pid()),
        "the late sleep {late} must be a grandchild (its subshell's child) for this check to bite"
    );
    reap_tree(REAP_WAIT).expect("reap_tree ends the whole tree");
    assert!(
        marked(&mark).is_empty(),
        "the late-spawned process {late} outlived reap_tree"
    );
}

/// The grandchild rig of the two `end_tree` checks below: a marked `sleep`
/// whose parent shell stays alive, so one reap pass kills only the shell and
/// the `sleep` reparents to us for the NEXT pass - a zero bound ends the reap
/// with it still alive.
fn hold_a_grandchild(mark: &str) -> (Child, u32) {
    become_subreaper();
    let shell = Command::new("bash")
        .args(["-c", "exec -a \"$1\" sleep 60 & wait", "bash", mark])
        .spawn()
        .expect("the grandchild's shell spawns");
    let grandchild = wait_marked(mark);
    (shell, grandchild)
}

/// ds-tg1d-r6 MEDIUM: a tree the drop cannot end fails the test. A zero
/// bound leaves the reparented grandchild alive after the one pass, and
/// `end_tree` must panic naming it, not only log.
#[test]
fn end_tree_fails_the_test_when_the_tree_outlives_the_bound() {
    let mark = format!("tg1d-bound-{}", own_pid());
    let (mut shell, grandchild) = hold_a_grandchild(&mark);
    let caught = std::panic::catch_unwind(|| end_tree(Duration::ZERO));
    reap_tree(REAP_WAIT).expect("the cleanup reap ends the whole tree");
    let _ = shell.wait();
    let payload = caught.expect_err("end_tree returned although the grandchild outlived its zero bound");
    let message = payload.downcast_ref::<String>().cloned().unwrap_or_default();
    assert!(
        message.contains(&format!("{grandchild} (sleep,")),
        "the panic names the grandchild left: {message:?}"
    );
}

/// The env flag that turns `end_tree_aborts_on_a_leak_while_panicking` into
/// its own child scenario.
const ABORT_CHILD: &str = "TG1D_END_TREE_ABORT_CHILD";

/// ds-tg1d-r7 MEDIUM 2: while the test is already panicking, a tree the drop
/// cannot end aborts the process - a `should_panic` or `catch_unwind` test
/// must not pass with a leaked tree. The scenario runs in a CHILD test process
/// (this binary again, `--exact` this test with the env flag): a guard whose
/// drop calls `end_tree` with a zero bound while a held grandchild lives, and
/// a panic that `catch_unwind` catches. The child must die by SIGABRT, its
/// stderr carrying the first failure's own message and the leaked `sleep`.
#[test]
fn end_tree_aborts_on_a_leak_while_panicking() {
    struct EndsOnDrop;
    impl Drop for EndsOnDrop {
        fn drop(&mut self) {
            end_tree(Duration::ZERO);
        }
    }
    if std::env::var_os(ABORT_CHILD).is_some() {
        let mark = format!("tg1d-abort-{}", own_pid());
        let (_shell, _grandchild) = hold_a_grandchild(&mark);
        let _ = std::panic::catch_unwind(|| {
            let _guard = EndsOnDrop;
            panic!("the first failure");
        });
        // Reached only when `end_tree` did not abort: the child then passes,
        // and the parent below fails on its exit status.
        return;
    }
    become_subreaper();
    let exe = std::env::current_exe().expect("the test binary's own path");
    let out = Command::new(exe)
        .args([
            "--exact",
            "end_tree_aborts_on_a_leak_while_panicking",
            "--nocapture",
            "--test-threads",
            "1",
        ])
        .env(ABORT_CHILD, "1")
        .output()
        .expect("the test binary runs as a child");
    reap_tree(REAP_WAIT).expect("the cleanup reap ends the whole tree");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.signal(),
        Some(6),
        "the child must die by SIGABRT, not {}: {stderr}",
        out.status
    );
    assert!(
        stderr.contains("the first failure"),
        "the child's stderr lost the first failure's message: {stderr}"
    );
    assert!(
        stderr.contains("(sleep, parent"),
        "the child's stderr does not name the leaked sleep: {stderr}"
    );
}

/// ds-tg1d-r6 LOW 3: a process table that cannot be listed is an error,
/// never an empty table that would read as "the tree is gone".
#[test]
fn an_unlistable_process_table_is_an_error_not_an_empty_tree() {
    let missing = Path::new("/proc/self/no-such-table");
    assert!(
        parents_in(missing).is_err(),
        "listing {} answered a table instead of the error",
        missing.display()
    );
}

/// ds-tg1d-r7 MEDIUM 1: a stat that cannot be read for any reason but the
/// process having ended is an error, never "ended". A fake process table:
/// pid 7 has a readable stat, pid 8 has none (it ended), and then pid 9's
/// `stat` is a directory (EISDIR) - which must fail the whole snapshot.
#[test]
fn an_unreadable_stat_is_an_error_not_an_ended_process() {
    let table = scratch("unreadable_stat");
    fs::create_dir_all(table.join("7")).expect("pid 7's dir creates");
    fs::write(table.join("7").join("stat"), "7 (sleep) S 1 7 7 0").expect("pid 7's stat writes");
    fs::create_dir_all(table.join("8")).expect("pid 8's dir creates");
    let listed = parents_in(&table).expect("a table of a live and an ended process lists");
    assert_eq!(listed.get(&7), Some(&1), "pid 7's parent: {listed:?}");
    assert!(!listed.contains_key(&8), "the ended pid 8 is listed: {listed:?}");
    fs::create_dir_all(table.join("9").join("stat")).expect("pid 9's unreadable stat creates");
    let err = parents_in(&table).expect_err("pid 9's unreadable stat read as an ended process");
    assert_ne!(
        err.kind(),
        std::io::ErrorKind::NotFound,
        "the error is the read failure, not an ended process: {err}"
    );
}

/// ds-tg1d-r8 MEDIUM 2: a parent that exits right after forking leaves its
/// child to be reparented to us while `end_tree` runs - a snapshot taken
/// mid-reparent may not link it. The tree counts as empty only on an empty
/// snapshot AND the kernel's `ECHILD`, so no sleeper may outlive `end_tree`.
///
/// The positive control (ds-tg1d-r9 MEDIUM): every round first sees the
/// marked sleeper alive in our tree, then lets its parent exit through a go
/// file. Even rounds wait until the sleeper is reparented to us before
/// `end_tree`, so the reparent path is certainly exercised; odd rounds call
/// `end_tree` at once, which mostly ends the sleeper while its parent is
/// still ours and only sometimes meets the reparent mid-way. No sleeper may
/// survive any round. The closing count restates the even rounds' own
/// assert: it names the path the test exists for, it cannot fail alone.
///
/// Every round ends its tree through [`RoundEnd`] even when an assert fails
/// first (review MEDIUM, TG1d r10), and the parent's wait for its go file is
/// bounded (3000 tries of 10 ms, then `exit 3`), so a failed round leaves no
/// bash forking `sleep` forever and no 60 s sleeper behind.
#[test]
fn end_tree_leaves_no_child_of_a_parent_that_exits_right_after_forking() {
    become_subreaper();
    let dir = scratch("fork_race");
    let mut reparented_rounds = 0;
    for round in 0..50 {
        let mark = format!("tg1d-race-{}-{round}", own_pid());
        let go = dir.join(format!("go-{round}")).to_string_lossy().into_owned();
        let round_end = RoundEnd;
        let mut parent = Command::new("bash")
            .args([
                "-c",
                "(exec -a \"$1\" sleep 60) & n=0; while [ ! -e \"$2\" ]; do n=$((n + 1)); [ \"$n\" -ge 3000 ] && exit 3; sleep 0.01; done; exit 0",
                "bash",
                &mark,
                &go,
            ])
            .spawn()
            .expect("the forking parent spawns");
        let sleeper = wait_marked(&mark);
        assert!(
            descendants(own_pid()).contains(&sleeper),
            "round {round}: the sleeper {sleeper} is not in our tree before its parent exits"
        );
        fs::write(&go, b"go").expect("the go file writes");
        if round % 2 == 0 {
            let deadline = std::time::Instant::now() + BOOT_WAIT;
            while ppid_of(sleeper) != Some(own_pid()) {
                assert!(
                    std::time::Instant::now() < deadline,
                    "round {round}: the sleeper {sleeper} was never reparented to us"
                );
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        if ppid_of(sleeper) == Some(own_pid()) {
            reparented_rounds += 1;
        }
        drop(round_end);
        let _ = parent.wait();
        let left = marked(&mark);
        assert!(left.is_empty(), "round {round}: the sleeper {left:?} outlived end_tree");
    }
    assert!(
        reparented_rounds >= 1,
        "no round ran end_tree with the sleeper reparented to us: the path was never exercised"
    );
}

/// Ends this test's tree when dropped: at the end of a fork-race round, and
/// on the unwind of an assert that failed before it (`end_tree` reports a
/// leak by panicking, or by aborting while the test already panics).
struct RoundEnd;

impl Drop for RoundEnd {
    fn drop(&mut self) {
        end_tree(REAP_WAIT);
    }
}

/// The one-test-per-process guard: outside nextest's process-per-test mode
/// `proc_guard` refuses. This test runs ANOTHER test of this binary as a
/// plain libtest child with `NEXTEST_EXECUTION_MODE` removed: that test must
/// fail on the guard's message before it spawns anything.
#[test]
fn proc_guard_refuses_outside_process_per_test() {
    let exe = std::env::current_exe().expect("the test binary's own path");
    let out = Command::new(exe)
        .args([
            "--exact",
            "reap_tree_ends_a_reparented_grandchild",
            "--test-threads",
            "1",
        ])
        .env_remove("NEXTEST_EXECUTION_MODE")
        .output()
        .expect("the test binary runs as a child");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        !out.status.success() && text.contains("proc_guard needs one test per process"),
        "the guard did not refuse outside process-per-test: {}\n{text}",
        out.status
    );
}

/// DeepSeek's MEDIUM on TG1d: a run whose server died early must not orphan
/// the engine socat. This test kills and reaps the server itself before the
/// Boot drops, on a PATH without `setpriv` (no PDEATHSIG): the socat is then
/// an orphan, reparented to this subreaper test process, and Drop's
/// `reap_tree` must end it.
#[tokio::test(flavor = "multi_thread")]
async fn identity_drop_kills_the_orphaned_engine_of_an_early_server_death() {
    require_program("socat", "install it (apt install socat)");
    let dir = scratch("early_server_death");
    let fake = start(vec![health_route()]);
    // The server's PATH: `socat` and `bash` (the launcher's shebang needs it)
    // but NOT `setpriv`, so the engine spawns on the bare-argv path WITHOUT
    // `--pdeathsig TERM`. With setpriv on PATH the kernel would end the socat
    // with the server (PDEATHSIG) and the orphan this test pins would never
    // be observable on this box.
    let server_path = dir.join("server_path");
    fs::create_dir_all(&server_path).expect("the server PATH dir creates");
    for tool in ["socat", "bash"] {
        let target = which(tool).unwrap_or_else(|| panic!("{tool} is on PATH"));
        std::os::unix::fs::symlink(&target, server_path.join(tool)).expect("the {tool} symlink creates");
    }
    let mut boot = Boot::start_with_path(&dir, fake.port, false, Some(&server_path));
    wait_health(&mut boot).await;
    wait_loaded(&mut boot).await;
    let engine = socats_forwarding(fake.port);
    assert!(
        !engine.is_empty(),
        "the loaded model runs no socat engine child: {}",
        boot.tails()
    );
    // The early server death: our own SIGKILL to the server, then reap it, so
    // its pid is free and a drop-time discovery (the old rule) finds nothing.
    signal("-9", boot.pid);
    let deadline = tokio::time::Instant::now() + BOOT_WAIT;
    loop {
        if boot.child.try_wait().expect("try_wait the flowtilla child").is_some() {
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "the SIGKILLed server did not exit within {} s: {}",
            BOOT_WAIT.as_secs(),
            boot.tails()
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    drop(boot);
    // Drop killed AND reaped the test's whole tree: nothing is left in it,
    // not even a zombie of an engine that leads its own process group.
    let tree = descendants(own_pid());
    assert!(tree.is_empty(), "the test's tree still holds {tree:?} after Drop");
    // Every noted socat gone within 5 s, polled from /proc: a live process is
    // NOT gone; a zombie (state Z, already dead) or an absent /proc entry is.
    let gone = |pid: u32| -> bool {
        let Ok(stat) = fs::read_to_string(format!("/proc/{pid}/stat")) else {
            return true;
        };
        let Some(close) = stat.rfind(')') else { return true };
        stat[close + 1..].split_whitespace().next() == Some("Z")
    };
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    let left = loop {
        // The pre-kill snapshot AND every socat still forwarding to the fake's
        // port (the fake still holds it): an engine spawned after the snapshot
        // is checked too.
        let mut left: Vec<u32> = engine.iter().copied().filter(|pid| !gone(*pid)).collect();
        for pid in socats_forwarding(fake.port) {
            if !gone(pid) && !left.contains(&pid) {
                left.push(pid);
            }
        }
        if left.is_empty() || tokio::time::Instant::now() >= deadline {
            break left;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    };
    assert!(
        left.is_empty(),
        "the engine socat {left:?} outlived the server that died early: Drop must reap the test's whole tree"
    );
    fake.kill();
    drop(fake);
}

/// DeepSeek MEDIUM on TG1d (round 5): an engine spawned while the load never
/// finishes must not outlive the run. The fake engine stays loading (its
/// `/health` answers 503 every time), so `wait_loaded` never sees `loaded` and
/// fails after its bound; the run is in its own task, so the failure drops the
/// Boot there. The server's PATH has no `setpriv`, so no PDEATHSIG ends the
/// socat with the server: only Drop's `reap_tree` of the test's own tree can.
/// Flowtilla's own ready bound is 900 s, so it does not end the socat first.
#[tokio::test(flavor = "multi_thread")]
async fn identity_drop_kills_the_engine_of_a_load_that_never_finishes() {
    require_program("socat", "install it (apt install socat)");
    let dir = scratch("load_never_finishes");
    let loading = vec![Step::Send(engine_fixture("health_loading.resp"))];
    let fake = start(vec![Route::get("/health", vec![loading])]);
    let server_path = dir.join("server_path");
    fs::create_dir_all(&server_path).expect("the server PATH dir creates");
    for tool in ["socat", "bash"] {
        let target = which(tool).unwrap_or_else(|| panic!("{tool} is on PATH"));
        std::os::unix::fs::symlink(&target, server_path.join(tool)).expect("a tool symlink creates");
    }
    let fake_port = fake.port;
    let run = tokio::spawn(async move {
        let mut boot = Boot::start_with_path(&dir, fake_port, false, Some(&server_path));
        wait_loaded(&mut boot).await;
    });
    let outcome = run.await;
    // Drop killed AND reaped the test's whole tree: nothing is left in it.
    let tree = descendants(own_pid());
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    let left = loop {
        let left = socats_forwarding(fake.port);
        if left.is_empty() || tokio::time::Instant::now() >= deadline {
            break left;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    };
    fake.kill();
    drop(fake);
    assert!(tree.is_empty(), "the test's tree still holds {tree:?} after Drop");
    assert!(
        outcome.is_err(),
        "the load never finished, so wait_loaded must fail its bound"
    );
    assert!(
        left.is_empty(),
        "the engine socat {left:?} outlived a load that never finished: Drop must reap the test's whole tree"
    );
}
