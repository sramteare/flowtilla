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
#[path = "support/proc_guard.rs"]
mod proc_guard;

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use fake::{load, start, Fake, Resp, Route, Step};
use flowtilla_config::cli::parse_server_cli;
use proc_guard::{record_children, signal_if_same, Recorded};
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
/// `drop_signals_nothing_when_session_sid_absent`: a SIGKILLed stranger ends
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

/// True when `/proc/<pid>/exe` is one of `exes`: the filter both
/// `record_engine` and the session TERM apply, so a signal never
/// reaches a session member that is not one of ours.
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
    /// The session id recorded ONCE at boot, right after the pid was found
    /// and verified, and only when `sid == pid` (the setsid'd server leads
    /// its own session). `None` when no such session was confirmed: then
    /// `record_engine` records NO session member - never a drop-time
    /// `sid_of`, which would record session 0 (the kernel threads) once the
    /// server died and a stranger's whole session once the pid was reused.
    session_sid: Option<u32>,
    /// The engine processes recorded WHILE the server was alive (right after
    /// `wait_health` and again right after `wait_loaded` succeed): each a pid
    /// plus its `/proc/<pid>/stat` start time, appended with no duplicates.
    /// `Drop` signals only these, re-checking the start time, whatever state
    /// the server is in - the drop-time discovery (children_of / session_pids
    /// walked and signalled at drop) is gone, because it found its targets
    /// only while the server was still alive to point at them, and a
    /// discover-then-kill in one step can hit a reused pid.
    recorded: Vec<Recorded>,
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
    /// recorded-list Drop must end. Used by the early-server-death test;
    /// every other boot passes `None` and keeps the inherited PATH.
    fn start_with_path(dir: &Path, fake_port: u16, with_setsid: bool, path: Option<&Path>) -> Self {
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
        let boot = Self {
            child,
            pid: 0,
            owns: !with_setsid,
            session_sid: None,
            recorded: Vec::new(),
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
                    self.record_session();
                    return self;
                }
            } else if proc_cmdline(self.child.id()).is_some_and(|words| {
                words
                    .first()
                    .is_some_and(|w| Path::new(w.as_str()).file_name().is_some_and(|n| n == "basalt"))
            }) {
                self.pid = self.child.id();
                self.record_session();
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

    /// Record the session id ONCE, right after the pid was found and
    /// verified, and only when the pid leads its own session (`sid == pid`,
    /// the setsid'd server's mark). Anything else records `None`, and
    /// `Drop`'s session cleanup then signals nothing at all.
    fn record_session(&mut self) {
        if sid_of(self.pid) == Some(self.pid) {
            self.session_sid = Some(self.pid);
        }
    }

    /// Record the engine processes WHILE the server is ALIVE: its `socat`
    /// engine children, and - for the setsid case whose session was confirmed
    /// at boot - the recorded session's members whose exe is one of ours. Each
    /// is recorded as pid + start time and appended to `recorded` with no
    /// duplicates, so a later `Drop` can signal exactly what the record still
    /// matches instead of discovering targets at drop time.
    fn record_engine(&mut self) {
        // Only while the server is provably the same live process: our own
        // unreaped child (`owns`), or - the setsid case - a pid that still
        // leads the session recorded at boot. Otherwise its pid may be a
        // stranger's, and nothing is recorded.
        let alive = if self.owns {
            self.child.try_wait().is_ok_and(|status| status.is_none())
        } else {
            self.session_sid.is_some_and(|sid| sid_of(self.pid) == Some(sid))
        };
        if !alive {
            return;
        }
        let mut fresh = record_children(self.pid, is_socat);
        if let Some(sid) = self.session_sid {
            let exes = session_exes();
            for pid in session_pids(sid) {
                if pid != self.pid && exe_is_one_of(pid, &exes) {
                    if let Some(rec) = proc_guard::record(pid) {
                        fresh.push(rec);
                    }
                }
            }
        }
        for rec in fresh {
            if !self.recorded.iter().any(|old| old.pid == rec.pid) {
                self.recorded.push(rec);
            }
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
        // The recorded engine processes, whatever state the server is in: each
        // signal re-checks the recorded start time, so a reused pid is never
        // signalled. The record was made WHILE the server was alive, so this
        // still ends the engine socat when the server died early and was
        // already reaped - the case the old discover-then-kill-at-drop-time
        // skipped (children_of of a reaped server finds nothing), orphaning it.
        for rec in &self.recorded {
            signal_if_same(rec, "-9");
        }
        // The server itself, while it is still OUR unreaped child: once reaped
        // its pid is free for reuse and nothing is signalled by it.
        let running = self.child.try_wait().is_ok_and(|status| status.is_none());
        if running {
            signal("-9", self.child.id());
        }
        let _ = self.child.wait();
    }
}

/// Drop's safety rule as a unit check: a Boot whose session sid was NEVER
/// recorded signals NOTHING of any session at drop - in particular not the
/// drop-time `sid_of(pid)` session. The stranger is a setsid'd `sleep` that
/// leads its own session (asserted below), standing in for a server whose
/// boot never confirmed a session: a drop-time `sid_of` lookup would signal
/// its whole session, the recorded-sid rule says signal nothing when the sid
/// was never recorded, so the stranger must still be alive after the Boot
/// drops.
#[test]
fn drop_signals_nothing_when_session_sid_absent() {
    require_program("setsid", "util-linux's setsid launches the stranger's session");
    let dir = scratch("drop_no_sid");
    let out_log = dir.join("stranger.out.log");
    let err_log = dir.join("stranger.err.log");
    fs::write(&out_log, "").expect("the out log writes");
    fs::write(&err_log, "").expect("the err log writes");
    // The stranger: setsid'd, so it leads its own session; `sleep 60`
    // outlives the Boot and the check.
    let mut stranger = Command::new("setsid")
        .args(["sleep", "60"])
        .spawn()
        .expect("the stranger spawns");
    let deadline = std::time::Instant::now() + BOOT_WAIT;
    loop {
        if proc_cmdline(stranger.id()).is_some_and(|words| {
            words
                .first()
                .is_some_and(|w| Path::new(w.as_str()).file_name().is_some_and(|n| n == "sleep"))
        }) {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the setsid'd stranger never appeared as `sleep` within {} s",
            BOOT_WAIT.as_secs()
        );
        std::thread::sleep(Duration::from_millis(50));
    }
    assert_eq!(
        sid_of(stranger.id()),
        Some(stranger.id()),
        "the stranger must lead its own session for this check to bite"
    );
    // A quick-exiting child: Boot's `child`, already reaped when the Boot
    // drops, so Drop's own-child branch has nothing to signal either.
    let true_bin = which("true").expect("coreutils' true is on PATH");
    let mut reaped = Command::new(true_bin).spawn().expect("the reaped child spawns");
    reaped.wait().expect("the reaped child exits");
    // The Boot under check: the stranger's pid, the session sid NEVER
    // recorded, the recorded engine list EMPTY - so Drop has nothing to
    // signal (it looks only at `recorded` and the child) and the stranger
    // must survive.
    let boot = Boot {
        child: reaped,
        pid: stranger.id(),
        owns: false,
        session_sid: None,
        recorded: Vec::new(),
        port: 0,
        out_log,
        err_log,
    };
    drop(boot);
    // The rule: nothing was signalled - the stranger leads its session and
    // must still be running (a drop-time `sid_of` would have SIGKILLed it).
    // A SIGKILLed child lingers as a ZOMBIE for a moment before waitpid can
    // reap it, so the liveness probe is a BOUNDED POLL of the reap check,
    // not a single shot: under the rule the stranger (`sleep 60`) never
    // ends and the poll runs to its bound; under a drop-time session
    // signal the stranger ends within milliseconds and the poll catches it.
    let deadline = std::time::Instant::now() + DROP_PROBE_WAIT;
    let ended = loop {
        let status = stranger.try_wait().expect("try_wait the stranger");
        if status.is_some() || std::time::Instant::now() >= deadline {
            break status;
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    assert!(
        ended.is_none(),
        "Drop signalled the stranger's session although no session sid was recorded: the stranger ended with {ended:?}"
    );
    // Our own clean-up: the stranger is ours to end (a pid we spawned, by
    // pid, never by name).
    signal("-9", stranger.id());
    let _ = stranger.wait();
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
        // Record on EVERY poll, not only on success: whatever the server has
        // spawned so far is recorded before any assert below can fail.
        boot.record_engine();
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
            // The server is alive and answering: record its engine socat now,
            // while the child list is unambiguously its own.
            boot.record_engine();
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
        // Record on EVERY poll, not only on success: an engine spawned while
        // the load never finishes is recorded before the bound's assert fails.
        boot.record_engine();
        let body = raw(boot.port, request("GET", "/metrics")).await;
        if payload_of(&body)
            .windows(b"\"loaded\"".len())
            .any(|w| w == b"\"loaded\"")
        {
            // The model is loaded and its socat child is alive: record again,
            // appending any pid not already recorded.
            boot.record_engine();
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
    // -s <sid>` without pkill), filtered exactly as `record_engine` filters
    // the session members it records: only members whose `/proc/<pid>/exe` is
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

/// The proc_guard rule as a unit check: `signal_if_same` signals ONLY while
/// the pid's start time still equals the recorded one. The sleeper is a
/// `sleep 30` this test owns: a `Recorded` whose start is one tick off (the
/// pid-reuse case) must be refused and the sleeper must survive, and the
/// real record signals the still-same sleeper, which then ends (reaped here).
#[test]
fn proc_guard_signals_only_the_recorded_start_time() {
    let dir = scratch("proc_guard");
    let out_log = dir.join("sleeper.out.log");
    let mut sleeper = Command::new("sleep")
        .arg("30")
        .stdout(fs::File::create(&out_log).expect("the sleeper's stdout opens"))
        .spawn()
        .expect("the sleeper spawns");
    let rec = proc_guard::record(sleeper.id()).expect("the live sleeper records");
    let reused = proc_guard::Recorded {
        pid: rec.pid,
        start: rec.start + 1,
    };
    assert!(
        !proc_guard::signal_if_same(&reused, "-9"),
        "signal_if_same signalled a pid whose start time no longer matches the record"
    );
    let state = |pid: u32| -> Option<String> {
        let stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
        let after_comm = &stat[stat.rfind(')')? + 1..];
        after_comm.split_whitespace().next().map(str::to_owned)
    };
    assert_ne!(
        state(sleeper.id()).as_deref(),
        Some("Z"),
        "the stale-record signal ended the sleeper {}: signal_if_same must compare the start time",
        sleeper.id()
    );
    assert!(
        proc_guard::signal_if_same(&rec, "-9"),
        "signal_if_same refused the real record of the still-same sleeper"
    );
    sleeper.wait().expect("the signalled sleeper is reaped");
}

/// DeepSeek's MEDIUM on TG1d: a run whose server died early must not orphan
/// the engine socat. The Boot records the server's socat children WHILE the
/// server is alive (right after `wait_health` succeeds and again right after
/// `wait_loaded` succeeds), and Drop signals exactly what still matches the
/// record, whatever state the server is in. This test kills and reaps the
/// server itself before the Boot drops: the old Drop discovered its kill
/// targets AT DROP TIME (children_of the server, skipped once the server was
/// reaped) and left the socat running.
#[tokio::test(flavor = "multi_thread")]
async fn identity_drop_kills_the_recorded_engine_of_an_early_server_death() {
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
        "the engine socat {left:?} outlived the server that died early: Drop must signal what the record still matches"
    );
    fake.kill();
    drop(fake);
}

/// DeepSeek MEDIUM on TG1d (round 5): an engine spawned while the load never
/// finishes must not outlive the run. The fake engine stays loading (its
/// `/health` answers 503 every time), so `wait_loaded` never sees `loaded` and
/// fails after its bound; the run is in its own task, so the failure drops the
/// Boot there. `wait_health` is NOT called: only the per-poll record of
/// `wait_loaded` can catch the socat. The server's PATH has no `setpriv`, so
/// no PDEATHSIG ends the socat with the server: only Drop's record can.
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
    assert!(
        outcome.is_err(),
        "the load never finished, so wait_loaded must fail its bound"
    );
    assert!(
        left.is_empty(),
        "the engine socat {left:?} outlived a load that never finished: Drop must signal what the polls recorded"
    );
}
