//! TM10b-1 (lane E): the boot hook of the REAL `flowtilla` binary - the merge
//! rule's proof (user, 2026-12-11) that a server-reachable feature is shown
//! working in the started server, through what the running server exposes, by a
//! test that fails when the feature is reachable only from tests.
//!
//! `telemetry_boot_tm10b.rs` drives the boot hook in process, so it is green on
//! a tree whose `main.rs` never calls it. This test boots the built binary
//! (`env!("CARGO_BIN_EXE_flowtilla")`) and reads the RUNNING process's threads:
//! `main.rs` starts `telemetry::TelemetryBoot::start` after its last start-up
//! refusal, the hub thread is named `flowtilla-telemetry`, the sampler it starts
//! is named `flowtilla-hw-sampler`, and Linux shows each thread's name, cut to
//! 15 bytes, in `/proc/<pid>/task/<tid>/comm`. Both truncated names are
//! therefore the proof that the started server runs the hub and the sampler: a
//! binary that never boots them has no such threads and this test fails.
//!
//! THE TWO NAMES ARE TYPED HERE, NOT REACHED FROM THE CRATE: the hub's
//! `THREAD_NAME` (`crates/flowtilla-server/src/telemetry/mod.rs`) and the
//! sampler's `SAMPLER_THREAD` (`crates/flowtilla-server/src/telemetry/hw.rs`)
//! are private `const`s, and this item changes neither file, so this test
//! carries its own copy of both strings and cuts them to the kernel's bound
//! through [`kernel_comm`] the same way the kernel does. A rename inside the
//! crate leaves this test red, which is the point: what it proves is the running
//! binary's thread names.
//!
//! The rig is `boot_lb5_alias.rs`'s - the simplest test on this tree that boots
//! the real binary over the in-process HTTP fake (`boot_openai_child.rs` is the
//! same rig carrying the streaming half, `tg1d_identity.rs` adds the
//! process-tree guards this test does not need): the same fake
//! (`flowtilla-engine`'s `tests/fake_openai/fake.rs`, shared through `#[path]`),
//! the same one-profile `--config` whose child is a real `socat` forwarder from
//! the port the launcher hands `{port}` to the fake's port, the built binary
//! spawned with its stdout and stderr in files, plain hand-written HTTP/1.1
//! (`Connection: close`) as the only client, the shared port-race helper
//! (`support/boot_port.rs`: no fixed port, neither of the two reserved ones, and
//! a candidate the child refuses as taken is retried), and the same `Drop`
//! guard, so a red test leaks no process - it ends the `flowtilla` child and the
//! `socat` forwarders that child spawned.
//!
//! What this test drops of that rig is everything about the model: no alias word
//! and no `/metrics` load wait. The `/health` poll runs to its 200, which is the
//! bound asked for, and the two threads are up before the eager load does; the
//! one thing kept of the load is its readiness probe crossing the forwarder,
//! polled to its own bound, because it is the rig's proof and not the subject.
//!
//! The rules of the run are the boot rig's: no `/tmp` (every file lives under
//! `logs/tmp/tm10b1-bin/<test name>`), no port 8000/8013 (free ports come from
//! binding `127.0.0.1:0`), every wait bounded, and a signal only ever goes to
//! the `flowtilla` child this test spawned itself (never reaped behind its back)
//! or to the processes that child spawned. The test ends by ending its own
//! `flowtilla` child with SIGTERM and asserting that it exited, that no `socat`
//! forwarding to its fake port is left and that the fake's port is released.
//!
//! `socat` is required: a missing one fails the test by name, never skips, as
//! the copied rig's `require_socat` does.
//!
//! Linux only: the proof is `/proc/<pid>/task/<tid>/comm`, which no other OS
//! has. Off Linux this file is no test at all.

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

use fake::{load, start, Resp, Route, Step};
use serde_json::json;

/// The bound of waiting for the binary to boot (`/health` 200) and of waiting
/// for it to exit after our own SIGTERM.
const BOOT_WAIT: Duration = Duration::from_secs(30);
/// The bound of one raw socket read.
const READ_WAIT: Duration = Duration::from_secs(20);
/// The bound of the eager load's readiness probe reaching the fake through the
/// forwarder: the load runs after the two threads are up, so this is the rig's
/// own proof, not the subject of the test.
const LOAD_WAIT: Duration = Duration::from_secs(30);
/// The grace a stopped `socat` may take to disappear (the stop ladder, plus
/// forked forwarders closing with the dropped connections).
const SOCAT_GRACE: Duration = Duration::from_secs(20);
/// The bound of the poll for the two thread names: the hub and the sampler start
/// right after `main.rs`'s last start-up refusal, so a binary that reaches
/// `/health` 200 shows both within a moment - and one that does not boot the
/// hook never does.
const THREAD_WAIT: Duration = Duration::from_secs(5);
/// The poll gap inside that bound.
const POLL: Duration = Duration::from_millis(50);
/// How many bytes of a thread name the kernel keeps: `comm` holds
/// `TASK_COMM_LEN` (16) bytes and the last of them is the NUL, so a longer name
/// is cut to 15.
const COMM_BYTES: usize = 15;
/// The hub thread's name: the private `THREAD_NAME` of
/// `crates/flowtilla-server/src/telemetry/mod.rs`, typed here because the
/// constant is not reachable from outside the crate and this item changes no
/// source file.
const HUB_THREAD: &str = "flowtilla-telemetry";
/// The sampler thread's name: the private `SAMPLER_THREAD` of
/// `crates/flowtilla-server/src/telemetry/hw.rs`, typed here for the same
/// reason.
const SAMPLER_THREAD: &str = "flowtilla-hw-sampler";
/// The model's name: the config's one entry gives no `alias`, so the name is the
/// model file's own and the fake never sees the path.
const MODEL: &str = "tm10b1.gguf";

/// A `Result` or a `panic!` naming `what`: the workspace denies
/// `clippy::unwrap_used` and `clippy::expect_used`
/// (`Cargo.toml`'s `[workspace.lints.clippy]`), so every fallible step of this
/// rig goes through here and says what failed.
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

/// A scratch dir of one test under `logs/tmp/` (the task rule: no `/tmp`, no
/// `/dev/null`; `logs/` is git-ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/tm10b1-bin")
        .join(name);
    let _ = fs::remove_dir_all(&dir);
    settled(fs::create_dir_all(&dir), "the scratch dir creates under logs/tmp");
    dir
}

/// `socat` is required for the boot tests: a PATH search names it, a missing
/// one is a failure, never a skip.
///
/// The shared fake is copied whole into this test binary and this file scripts
/// none of its streaming half, so the parts it does not reach are referenced
/// here and no part of the fake reads dead in this binary - the reason
/// `boot_lb5_alias.rs`'s `require_socat` keeps `fixture` and `sse_steps` alive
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
/// child is a loopback-only `socat` forwarder from the port the launcher hands
/// `{port}` to the fake's port, and the health pair is the llama.cpp statuses.
/// Paths in the file resolve against the file's dir, so `tm10b1.gguf` names
/// `<scratch>/tm10b1.gguf` (the fake never sees the path). The entry gives no
/// `alias`: the model's name is its file's name.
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

/// A thread name the way the kernel keeps it in `comm`: the first
/// [`COMM_BYTES`] bytes and nothing of the rest.
fn kernel_comm(name: &str) -> String {
    let bytes = name.as_bytes();
    let kept = bytes.len().min(COMM_BYTES);
    String::from_utf8_lossy(&bytes[..kept]).into_owned()
}

/// Every thread name of `pid` as the kernel keeps it, read from
/// `/proc/<pid>/task/<tid>/comm`; empty when the process is already gone or its
/// task dir cannot be read.
fn thread_comms(pid: u32) -> Vec<String> {
    let Ok(tasks) = fs::read_dir(format!("/proc/{pid}/task")) else {
        return Vec::new();
    };
    let mut names = Vec::new();
    for task in tasks.flatten() {
        if let Ok(comm) = fs::read_to_string(task.path().join("comm")) {
            names.push(comm.trim_end().to_owned());
        }
    }
    names
}

/// The started binary: the child we own, its port, the fake's port and its two
/// log files. Its `Drop` is the last guard: an assertion failing mid-test ends
/// the flowtilla child and the forwarders it spawned (SIGKILL on the pids read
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
    /// redirected into files in the scratch dir.
    fn start(dir: &Path, fake_port: u16) -> Self {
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
                let child = settled(
                    Command::new(env!("CARGO_BIN_EXE_flowtilla"))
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
                        .spawn(),
                    "the flowtilla binary spawns",
                );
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
fn request(method: &str, path: &str) -> Vec<u8> {
    format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nUser-Agent: tm10b1-bin-test\r\n\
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

/// The thread names of the running binary, read every [`POLL`] until both
/// `hub` and `sampler` (the two names cut by [`kernel_comm`]) are there or
/// [`THREAD_WAIT`] runs out. What it answers is the LAST list it read, so a
/// bound that ran out still leaves the caller's own assertions naming what was
/// missing.
async fn poll_threads(boot: &mut Boot, hub: &str, sampler: &str) -> Vec<String> {
    let until = tokio::time::Instant::now() + THREAD_WAIT;
    loop {
        let last = thread_comms(boot.child.id());
        if last.iter().any(|comm| *comm == hub) && last.iter().any(|comm| *comm == sampler) {
            return last;
        }
        if tokio::time::Instant::now() >= until {
            return last;
        }
        tokio::time::sleep(POLL).await;
    }
}

/// Poll the fake's request log every [`POLL`] until it carries the readiness
/// probe of the child, or [`LOAD_WAIT`] runs out: the forwarder between the two
/// is proved only by a request that really crossed it, and the probe is the
/// eager load's, which runs after the two threads are up.
async fn poll_probed(fake: &fake::Fake) -> Vec<fake::Seen> {
    let deadline = tokio::time::Instant::now() + LOAD_WAIT;
    loop {
        let seen = fake.requests();
        if seen.iter().any(|s| s.method == "GET" && s.path == "/health") {
            return seen;
        }
        if tokio::time::Instant::now() >= deadline {
            return seen;
        }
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
/// bindable again, and no `socat` forwarding to it is left alive anywhere
/// (`socats_forwarding` only ever matches this run's own port).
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

/// The running binary's process table carries both threads of the boot hook:
/// the hub and the sampler it starts, each as the kernel cuts the name to 15
/// bytes in `/proc/<pid>/task/<tid>/comm`. `main.rs` starts them after its last
/// start-up refusal, so a binary that answers `/health` 200 has both running -
/// and one that never boots the hook has neither, which is what plant P4 of
/// `crates/flowtilla-server/tests/data/telemetry_boot_tm10b/plants.sh` removes.
///
/// The in-process `telemetry_boot_tm10b.rs` cases are green on that planted
/// tree too: they call the hook themselves. Only this test reads the started
/// server, which is the merge rule's ask.
#[tokio::test(flavor = "multi_thread")]
async fn the_running_binary_runs_the_telemetry_hub_and_the_hw_sampler() {
    require_socat();
    let started = std::time::Instant::now();
    let name = "the_running_binary_runs_the_telemetry_hub_and_the_hw_sampler";
    let dir = scratch(name);
    let fake = start(vec![health_route()]);
    let mut boot = Boot::start(&dir, fake.port);
    wait_health(&mut boot).await;
    let pid = boot.child.id();
    let hub = kernel_comm(HUB_THREAD);
    let sampler = kernel_comm(SAMPLER_THREAD);
    assert!(
        HUB_THREAD.len() > COMM_BYTES && SAMPLER_THREAD.len() > COMM_BYTES,
        "both names are longer than the kernel's {COMM_BYTES}-byte bound: `comm` keeps \
         {hub} and {sampler}, never the whole names, and this test proves the cut"
    );
    let comms = poll_threads(&mut boot, &hub, &sampler).await;
    assert!(
        comms.contains(&hub),
        "the running binary {pid} shows no {hub} thread in /proc/{pid}/task/*/comm \
         ({} threads: {comms:?}): {}",
        comms.len(),
        boot.tails()
    );
    assert!(
        comms.contains(&sampler),
        "the running binary {pid} shows no {sampler} thread in /proc/{pid}/task/*/comm \
         ({} threads: {comms:?}): {}",
        comms.len(),
        boot.tails()
    );
    // The forwarder really carried the child's traffic: the fake saw the
    // readiness probe the backend polled it with.
    let seen = poll_probed(&fake).await;
    assert!(
        seen.iter().any(|s| s.method == "GET" && s.path == "/health"),
        "the fake saw no health probe of the child through the forwarder within {} s: {}",
        LOAD_WAIT.as_secs(),
        seen_lines(&seen).join(", ")
    );
    finish(&mut boot, fake).await;
    eprintln!("{name} finished in {:?}", started.elapsed());
}
