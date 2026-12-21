//! Reprokers for "an engine's process tree outlives flowtilla's stop" - the
//! flakes FLAKE-BOOT-OPENAI-CANCEL and FLAKE-BOOT-OPENAI-UNLOAD (a `socat`
//! forwarder still alive 20 s after flowtilla exited cleanly; it reproduced
//! only under load, and every test here makes the case without load).
//!
//! Flowtilla's rule (plan section 6 P1, `crates/flowtilla-engine/src/process/stop.rs`
//! and `spawn.rs`'s `Supervised::reap`/`Drop`): when flowtilla stops an
//! engine - an unload, or the server's own stop on `SIGTERM` - every process
//! of the engine's tree ends: the leader, every member of its process group,
//! and every descendant. The Python reference is the parity floor only (basalt
//! @ `0db0a4faa`): it gives the child its own process group and
//! `PR_SET_PDEATHSIG` = `SIGKILL` from an anchor thread, and its stop signals
//! only the direct child.
//!
//! The rig is `boot_openai_child.rs`'s: the real flowtilla binary, an
//! `openai_child` profile whose child is a scripted `sh -c` that ends in
//! `exec socat TCP-LISTEN:{port},bind=127.0.0.1,reuseaddr,fork
//! TCP:127.0.0.1:<fake>` (the leader is `socat`, and the health checks pass
//! through it to the in-process fake), booted through
//! `tests/support/boot_port.rs`. Every extra tree member the script starts
//! carries a UNIQUE marker in its argv (`sleep 600.<test number><random
//! digits>`); the marker is handed to the script through the profile's `env`
//! (`ETS_MARKER`) so the literal appears only in the exec'd member's argv, not
//! in the script text the shell carries. A leftover is found by that marker in
//! `/proc/*/cmdline`, ignoring zombies (state `Z`), and only those are killed
//! (the `Boot` drop guard); no `pkill`, never by name. Every test: boot, wait
//! ready, make the case, stop flowtilla (`SIGTERM`, bounded wait for the clean
//! exit) or unload the model (the route `boot_openai_child.rs` uses), then
//! assert within 5 s that nothing of the tree is alive - the failure names
//! every leftover's pid, ppid and pgid from `/proc/<pid>/stat`.
//!
//! `socat` is required: a missing one fails every test by name, never skips.

#[path = "support/boot_port.rs"]
mod boot_port;
#[path = "../../flowtilla-engine/tests/fake_openai/fake.rs"]
mod fake;

use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use fake::{load, start, Resp, Route, Step};
use serde_json::json;

/// The bound of waiting for the binary to boot (`/health` 200) and of waiting
/// for it to exit after our own `SIGTERM` (the stop of R1/R3/R4 is fast: the
/// leader `socat` ends on `TERM` at once).
const BOOT_WAIT: Duration = Duration::from_secs(30);
/// The bound of the eager load becoming visible (`/metrics` says `loaded`) and
/// of the unload's `model_busy` retries.
const LOAD_WAIT: Duration = Duration::from_secs(30);
/// The bound of one raw socket read.
const READ_WAIT: Duration = Duration::from_secs(20);
/// The bound of waiting for the script's marker process to appear: R1's child
/// execs its `sleep 600.1...` 2 s after the spawn, so the stop must not begin
/// before the TERM-ignoring member is really there.
const MARKER_WAIT: Duration = Duration::from_secs(10);
/// The bound of the leftover assertion: the tree must be gone within 5 s of
/// the stop (the flake left its `socat` alive 20 s and more).
const LEFTOVER_WAIT: Duration = Duration::from_secs(5);
/// The bound of the wait for the W1-unload child's TERM trap to fire: the
/// trap runs during the stop ladder's TERM rung and the unload answer comes
/// after the ladder, so the trap's file is there before `unload_model`
/// answers; the wait is the premise's proof, bounded.
const TRAP_FILE_WAIT: Duration = Duration::from_secs(10);
/// The bound of waiting for flowtilla's exit in R2: its leader ignores `TERM`,
/// so the stop ladder's `TERM` rung alone runs its full 20 s bound before the
/// `KILL` rung ends the tree.
const R2_EXIT_WAIT: Duration = Duration::from_secs(60);
/// How long the fake holds R4's streamed answer open after its first chunk:
/// the per-connection `socat` child must be alive at the stop.
const STREAM_HOLD: Duration = Duration::from_secs(30);

/// The fake's fixture files live in the engine crate; `fake::fixture` would
/// resolve them under this crate's `tests/data`, which holds none of them, so
/// the path is composed here and read by `fake::load` (the same resolution
/// `boot_openai_child.rs` uses).
fn engine_fixture(rel: &str) -> Resp {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../crates/flowtilla-engine/tests/data/openai_child/llama_server")
        .join(rel);
    load(&path)
}

/// The fake `/health` answers the profile's probe: first 503 (loading), then
/// 200 (ready), exactly as the boot tests script it.
fn health_route() -> Route {
    let loading = vec![Step::Send(engine_fixture("health_loading.resp"))];
    let ready = vec![Step::Send(engine_fixture("health_ok.resp"))];
    Route::get("/health", vec![loading, ready])
}

/// One SSE chunk of a streamed answer carrying `content`, the shape the boot
/// tests' fixture streams carry.
fn chat_chunk(content: &str) -> Step {
    let data = format!(
        "data: {{\"id\":\"ets-chat\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\
         \"model\":\"m.gguf\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{content}\"}},\
         \"finish_reason\":null}}]}}\n\n"
    );
    Step::Chunk(data.into_bytes())
}

/// The stream's closing chunk.
fn chat_done() -> Step {
    Step::Chunk(b"data: [DONE]\n\n".to_vec())
}

/// A scratch dir of one test under `logs/tmp/` (the task rule: no `/tmp`, no
/// `/dev/null`; `logs/` is git-ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/engine-tree-stop")
        .join(name);
    let _ = fs::remove_dir_all(&dir);
    if let Err(e) = fs::create_dir_all(&dir) {
        panic!("the scratch dir creates under logs/tmp: {e}");
    }
    dir
}

/// The PATH program `name`: a missing one is a failure by name, never a skip
/// (the same rule `boot_openai_child.rs` makes of `socat`).
fn require_program(name: &str) {
    let found = std::env::var_os("PATH")
        .into_iter()
        .flat_map(|path| std::env::split_paths(&path).collect::<Vec<_>>())
        .map(|dir| dir.join(name))
        .any(|candidate| {
            fs::metadata(&candidate).is_ok_and(|meta| meta.is_file() && meta.permissions().mode() & 0o111 != 0)
        });
    assert!(found, "{name} is required for these tests: install it");
    let _ = fake::fixture;
    let _ = fake::sse_steps;
}

/// The unique digits of this run's markers: the process clock's nanoseconds,
/// so two runs (or two lanes) never share a marker.
fn marker_digits() -> String {
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    format!("{:06}", nanos % 1_000_000)
}

/// The argv of `pid` as words (NUL-separated, empties dropped), or `None` when
/// it cannot be read.
fn proc_cmdline(pid: u32) -> Option<Vec<String>> {
    let raw = fs::read(format!("/proc/{pid}/cmdline")).ok()?;
    Some(
        raw.split(|b| *b == 0)
            .filter(|word| !word.is_empty())
            .map(|word| String::from_utf8_lossy(word).into_owned())
            .collect(),
    )
}

/// `(state, ppid, pgid)` from `/proc/<pid>/stat`: the fields behind the comm's
/// closing parenthesis (the comm may hold spaces and parentheses, so the last
/// `)` anchors the split).
fn stat_fields(target: u32) -> Option<(char, u32, u32)> {
    let stat = fs::read_to_string(format!("/proc/{target}/stat")).ok()?;
    let after_comm = &stat[stat.rfind(')')? + 1..];
    let mut fields = after_comm.split_whitespace();
    let state = fields.next()?.chars().next()?;
    Some((state, fields.next()?.parse().ok()?, fields.next()?.parse().ok()?))
}

/// One child as seen by a single `/proc` scan: everything a failure message
/// needs, read at the same moment the child was found.
struct ChildRec {
    pid: u32,
    ppid: u32,
    pgid: u32,
    state: char,
    argv: String,
}

/// The outcome of ONE pass over `/proc`: the children found, the numeric
/// entries whose stat could not be read (the process went or was unreadable,
/// so its ppid is unknown), and the error when `/proc` could not be listed at
/// all - a failed listing must never look like "no child".
struct ChildScan {
    children: Vec<ChildRec>,
    vanished: usize,
    read_dir_error: Option<String>,
}

/// EVERY pid whose `/proc/<pid>/stat` ppid field is `parent`, with its state,
/// group and argv captured in the same pass: the full scan with no early
/// return, so a failure message names every child as the scan saw it instead
/// of re-reading `/proc` afterwards.
fn children_of(parent: u32) -> ChildScan {
    let entries = match fs::read_dir("/proc") {
        Ok(entries) => entries,
        Err(err) => {
            return ChildScan {
                children: Vec::new(),
                vanished: 0,
                read_dir_error: Some(err.to_string()),
            };
        }
    };
    let mut scan = ChildScan {
        children: Vec::new(),
        vanished: 0,
        read_dir_error: None,
    };
    for entry in entries.flatten() {
        let Ok(candidate) = entry.file_name().to_string_lossy().parse::<u32>() else {
            continue;
        };
        let Some(stats) = stat_fields(candidate) else {
            scan.vanished += 1;
            continue;
        };
        if stats.1 != parent {
            continue;
        }
        let argv = proc_cmdline(candidate).map_or_else(|| "<cmdline unreadable>".to_string(), |words| words.join(" "));
        scan.children.push(ChildRec {
            pid: candidate,
            ppid: stats.1,
            pgid: stats.2,
            state: stats.0,
            argv,
        });
    }
    scan
}

/// One line naming a pid for a failure message: its pid, ppid and pgid (from
/// `/proc/<pid>/stat`) and its argv.
fn describe(target: u32) -> String {
    let cmdline = proc_cmdline(target).map_or_else(|| "<cmdline unreadable>".to_string(), |words| words.join(" "));
    match stat_fields(target) {
        Some((state, parent, group)) => {
            format!("pid {target} ppid {parent} pgid {group} state {state} argv: {cmdline}")
        }
        None => format!("pid {target} (no /proc stat line) argv: {cmdline}"),
    }
}

/// Every non-zombie process whose argv carries `marker`: the leftovers of one
/// of these tests (the marker is unique to the run that started them).
fn alive_carrying(marker: &str) -> Vec<u32> {
    let mut found = Vec::new();
    let Ok(entries) = fs::read_dir("/proc") else {
        return found;
    };
    for entry in entries.flatten() {
        let Ok(pid) = entry.file_name().to_string_lossy().parse::<u32>() else {
            continue;
        };
        let Some((state, _, _)) = stat_fields(pid) else {
            continue;
        };
        if state == 'Z' {
            continue;
        }
        let Some(words) = proc_cmdline(pid) else {
            continue;
        };
        if words.iter().any(|word| word.contains(marker)) {
            found.push(pid);
        }
    }
    found.sort_unstable();
    found
}

/// The non-zombie processes carrying any of `markers`, deduplicated.
fn leftovers(markers: &[String]) -> Vec<u32> {
    let mut all: Vec<u32> = Vec::new();
    for marker in markers {
        all.extend(alive_carrying(marker));
    }
    all.sort_unstable();
    all.dedup();
    all
}

/// Every live `socat` forwarding to `fake_port`: its argv carries the fake's
/// port, which this run alone knows - so a match is always this test's own
/// child or a child it failed to end (the same reading `boot_openai_child.rs`
/// makes).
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

/// The live child of `parent` whose argv carries `marker`: R2's leader is the
/// shell itself (a direct child of flowtilla) and its cmdline carries the
/// script's own unique marker.
fn child_with_marker(parent: u32, marker: &str) -> Option<u32> {
    let Ok(entries) = fs::read_dir("/proc") else {
        return None;
    };
    for entry in entries.flatten() {
        let Ok(candidate) = entry.file_name().to_string_lossy().parse::<u32>() else {
            continue;
        };
        let Some((state, found_parent, _)) = stat_fields(candidate) else {
            continue;
        };
        if state == 'Z' || found_parent != parent {
            continue;
        }
        let Some(words) = proc_cmdline(candidate) else {
            continue;
        };
        if words.iter().any(|word| word.contains(marker)) {
            return Some(candidate);
        }
    }
    None
}

/// SIGKILL one pid by number: only ever a pid this test found by its own
/// marker or by its own fake's port, or the flowtilla child it recorded.
fn kill_pid(pid: u32) {
    let _ = Command::new("kill").args(["-9", &pid.to_string()]).status();
}

/// The started binary: the child we own, its port, its two log files and this
/// test's unique markers. Its `Drop` is the last guard: an assertion failing
/// mid-test ends the flowtilla child and every process carrying this test's
/// markers or forwarding to this test's fake port, so a red test still leaks
/// no process.
struct Boot {
    child: Child,
    port: u16,
    fake_port: u16,
    out_log: PathBuf,
    err_log: PathBuf,
    markers: Vec<String>,
}

impl Boot {
    /// Spawn the built `flowtilla` on a free loopback port over this test's
    /// config: the profile's child is `sh -c <script>` with the profile's `env`
    /// pairs, the same spawn the boot tests use (`boot_port`'s fresh-port
    /// retry), both streams in files in the scratch dir.
    fn start(dir: &Path, script: &str, env: &[(&str, &str)], fake_port: u16, markers: Vec<String>) -> Self {
        let config = write_config(dir, script, env);
        Self::start_with_config(dir, &config, fake_port, markers)
    }

    /// The same spawn over a config the caller wrote itself: the two-engine
    /// test's config holds two profiles and two models, a shape
    /// [`write_config`] (one profile, one model) does not make.
    fn start_with_config(dir: &Path, config: &Path, fake_port: u16, markers: Vec<String>) -> Self {
        let cache = dir.join("cache");
        if let Err(e) = fs::create_dir_all(&cache) {
            panic!("the cache dir creates: {e}");
        }
        let out_log = dir.join("flowtilla.out.log");
        let err_log = dir.join("flowtilla.err.log");
        let (child, port) = boot_port::spawn_on_fresh_port(
            |port| {
                let out = fs::File::create(&out_log);
                let out = match out {
                    Ok(file) => file,
                    Err(e) => panic!("the stdout log opens: {e}"),
                };
                let err = fs::File::create(&err_log);
                let err = match err {
                    Ok(file) => file,
                    Err(e) => panic!("the stderr log opens: {e}"),
                };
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
                    .spawn();
                let child = match child {
                    Ok(child) => child,
                    Err(e) => panic!("the flowtilla binary spawns: {e}"),
                };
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
            markers,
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
        // Only processes this test started: the ones carrying its markers
        // (found by the marker, never by name), the socats forwarding to its
        // fake's port (a port this run alone knows), and the flowtilla child
        // itself (the recorded `Child`).
        for pid in leftovers(&self.markers) {
            kill_pid(pid);
        }
        for pid in socats_forwarding(self.fake_port) {
            kill_pid(pid);
        }
        let pid = self.child.id();
        let running = self.child.try_wait().is_ok_and(|status| status.is_none());
        if running {
            kill_pid(pid);
        }
        let _ = self.child.wait();
    }
}

/// The last bytes of one log file, for assertion messages.
fn tail(path: &Path) -> String {
    let raw = fs::read(path).unwrap_or_default();
    let from = raw.len().saturating_sub(2000);
    String::from_utf8_lossy(&raw[from..]).into_owned()
}

/// The one-profile, one-model `--config`: the profile's child is
/// `sh -c <script>` (the script ends in the `socat` forwarder to the fake), the
/// health pair is the llama.cpp statuses, the caps are all off. The script's
/// `{port}` renders from the launch's port; its `$ETS_MARKER` comes from the
/// `env` pair, so the marker text never sits in the script itself.
fn write_config(dir: &Path, script: &str, env: &[(&str, &str)]) -> PathBuf {
    let env_pairs: Vec<(String, String)> = env
        .iter()
        .map(|(name, value)| ((*name).to_string(), (*value).to_string()))
        .collect();
    let config = json!({
        "version": 2,
        "server": {},
        "engine": {},
        "profiles": [{
            "name": "fakechild",
            "argv": ["sh", "-c", script],
            "env": env_pairs,
            "health": {"path": "/health", "loading_status": [503], "ready_status": 200},
            "stop": "signals",
            "caps": {"tools": false, "grammar": false, "logprobs": false,
                     "vision": false, "prompt_cache": false, "multi_card": "one"},
        }],
        "models": [{"model": "m.gguf", "alias": "m",
                    "backend": "openai_child", "profile": "fakechild"}],
    });
    let path = dir.join("config.json");
    let text = serde_json::to_string_pretty(&config);
    let text = match text {
        Ok(text) => text,
        Err(e) => panic!("the config is valid JSON: {e}"),
    };
    if let Err(e) = fs::write(&path, text) {
        panic!("the config file writes: {e}");
    }
    path
}

/// The two-profile, two-model `--config` of the two-engine test: each model
/// gets its OWN profile - its own script, its own `env` pairs, its own launch
/// and with it its own `{port}` (the router picks a free one per engine) -
/// the health pair and the caps as [`write_config`] shapes them. The two
/// models sit on their OWN cards (`"gpu": "0"` and `"gpu": "1"` - no card
/// makes a model conflict with every other, and a clash swaps the resident
/// out) under `co-resident`, the server setting that loads a model whose
/// cards are free BESIDE the residents instead of swapping one out.
fn write_two_model_config(
    dir: &Path,
    script1: &str,
    env1: &[(&str, &str)],
    script2: &str,
    env2: &[(&str, &str)],
) -> PathBuf {
    let profile = |name: &str, script: &str, env: &[(&str, &str)]| {
        let env_pairs: Vec<(String, String)> = env.iter().map(|(n, v)| ((*n).to_string(), (*v).to_string())).collect();
        json!({
            "name": name,
            "argv": ["sh", "-c", script],
            "env": env_pairs,
            "health": {"path": "/health", "loading_status": [503], "ready_status": 200},
            "stop": "signals",
            "caps": {"tools": false, "grammar": false, "logprobs": false,
                     "vision": false, "prompt_cache": false, "multi_card": "one"},
        })
    };
    let config = json!({
        "version": 2,
        "server": {"co-resident": true},
        "engine": {},
        "profiles": [profile("fakechild1", script1, env1), profile("fakechild2", script2, env2)],
        "models": [
            {"model": "m1.gguf", "alias": "m1", "gpu": "0",
             "backend": "openai_child", "profile": "fakechild1"},
            {"model": "m2.gguf", "alias": "m2", "gpu": "1",
             "backend": "openai_child", "profile": "fakechild2"},
        ],
    });
    let path = dir.join("config.json");
    let text = serde_json::to_string_pretty(&config);
    let text = match text {
        Ok(text) => text,
        Err(e) => panic!("the config is valid JSON: {e}"),
    };
    if let Err(e) = fs::write(&path, text) {
        panic!("the config file writes: {e}");
    }
    path
}

/// One hand-written HTTP/1.1 request with `Connection: close`; POSTs carry
/// the JSON body with its `Content-Length`.
fn request(method: &str, path: &str, body: Option<&str>) -> Vec<u8> {
    let mut head = match body {
        Some(text) => format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nUser-Agent: engine-tree-stop-test\r\n\
             Accept: */*\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
             Connection: close\r\n\r\n",
            text.len()
        ),
        None => format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nUser-Agent: engine-tree-stop-test\r\n\
             Accept: */*\r\nConnection: close\r\n\r\n"
        ),
    };
    if let Some(text) = body {
        head.push_str(text);
    }
    head.into_bytes()
}

/// Send `req` on a fresh socket and read until EOF, until `stop_at` appears in
/// what was read, or until the per-read [`READ_WAIT`] ends it. A refused
/// connect is an empty answer, not a panic: the health poll starts before the
/// binary has bound its port.
async fn raw(port: u16, req: Vec<u8>, stop_at: Option<Vec<u8>>) -> Vec<u8> {
    let joined = tokio::task::spawn_blocking(move || {
        let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
        let Ok(mut socket) = TcpStream::connect_timeout(&addr, READ_WAIT) else {
            return Vec::new();
        };
        if let Err(e) = socket.set_read_timeout(Some(READ_WAIT)) {
            panic!("the read bound stands: {e}");
        }
        if let Err(e) = socket.set_write_timeout(Some(READ_WAIT)) {
            panic!("the write bound stands: {e}");
        }
        if let Err(e) = socket.write_all(&req) {
            panic!("the request is written: {e}");
        }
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
    .await;
    match joined {
        Ok(data) => data,
        Err(e) => panic!("the blocking socket read ends: {e}"),
    }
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

/// The non-blocking poll of the flowtilla child, panicking with its io error
/// instead of unwrapping.
fn try_wait_or_panic(child: &mut Child) -> Option<ExitStatus> {
    match child.try_wait() {
        Ok(status) => status,
        Err(e) => panic!("try_wait the flowtilla child: {e}"),
    }
}

/// Poll `GET /health` until it answers 200.
async fn wait_health(boot: &mut Boot) {
    let deadline = tokio::time::Instant::now() + BOOT_WAIT;
    loop {
        let exited = try_wait_or_panic(&mut boot.child);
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

/// Poll `GET /metrics` until the model's row reads `loaded`: the eager load
/// has finished.
async fn wait_loaded(boot: &mut Boot) {
    let deadline = tokio::time::Instant::now() + LOAD_WAIT;
    loop {
        let exited = try_wait_or_panic(&mut boot.child);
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

/// One signal to the `flowtilla` pid this test spawned itself.
fn signal(pid: u32, sig: &str) -> bool {
    Command::new("kill")
        .args([sig, &pid.to_string()])
        .status()
        .is_ok_and(|status| status.success())
}

/// The test's own `SIGTERM` to the flowtilla child it still owns (never reaped:
/// the pid can only be ours), then the bounded wait for its exit.
async fn stop_and_wait(boot: &mut Boot, within: Duration) -> ExitStatus {
    let pid = boot.child.id();
    if let Some(status) = try_wait_or_panic(&mut boot.child) {
        return status;
    }
    assert!(signal(pid, "-TERM"), "the SIGTERM reaches our own child");
    let deadline = tokio::time::Instant::now() + within;
    loop {
        if let Some(status) = try_wait_or_panic(&mut boot.child) {
            return status;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "flowtilla did not exit within {} s of our SIGTERM: {}",
            within.as_secs(),
            boot.tails()
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

/// Load the named model ahead of a request: `POST /v1/load {"model": N}`, the
/// 200 `loaded` answer asserted. Only the FIRST model loads eagerly (`main.rs`
/// step k), so the two-engine test loads the second itself.
async fn load_model(boot: &mut Boot, model: &str) {
    let deadline = tokio::time::Instant::now() + LOAD_WAIT;
    let body_json = format!(r#"{{"model":"{model}"}}"#);
    let body = loop {
        let answer = raw(boot.port, request("POST", "/v1/load", Some(&body_json)), None).await;
        if status_of(&answer) == Some(409) {
            assert!(
                tokio::time::Instant::now() < deadline,
                "the /v1/load stayed busy within {} s: {} {}",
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
        "the /v1/load answer: {text} {}",
        boot.tails()
    );
    assert!(text.contains("loaded"), "the /v1/load answer: {text}");
}

/// The unload route `boot_openai_child.rs` uses: `POST /v1/unload` for
/// `model`, retried under a bound while the core answers `model_busy` 409, and
/// the 200 `unloaded` answer asserted.
async fn unload_model(boot: &mut Boot, model: &str) {
    let deadline = tokio::time::Instant::now() + LOAD_WAIT;
    let body_json = format!(r#"{{"model":"{model}"}}"#);
    let body = loop {
        let answer = raw(boot.port, request("POST", "/v1/unload", Some(&body_json)), None).await;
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
}

/// One completed streamed chat on `model`: the turn that leaves the engine (a
/// model that was only preloaded answers every `/v1/unload` with 409
/// `model_busy`, the rule `boot_openai_child.rs`'s unload test documents),
/// read to `[DONE]`.
async fn chat_complete(boot: &Boot, model: &str, content: &str) {
    let body = json!({
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "stream": true,
    })
    .to_string();
    let answer = raw(
        boot.port,
        request("POST", "/v1/chat/completions", Some(&body)),
        Some(b"[DONE]".to_vec()),
    )
    .await;
    let text = String::from_utf8_lossy(&answer).into_owned();
    assert_eq!(status_of(&answer), Some(200), "the chat that frees the engine: {text}");
    assert!(text.contains("[DONE]"), "the chat ran to [DONE]: {text}");
}

/// R4's held stream: a streamed chat request whose first chunk arrived and
/// whose socket the test keeps open (the fake stalls the answer after the
/// chunk, so the per-connection `socat` child is alive the whole time). The
/// connect, the write and the read to `needle` run on the blocking pool; the
/// socket comes back to the caller, still open.
async fn open_held_stream(port: u16, needle: Vec<u8>) -> TcpStream {
    let body = json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hold the stream"}],
        "stream": true,
    })
    .to_string();
    let joined = tokio::task::spawn_blocking(move || {
        let req = request("POST", "/v1/chat/completions", Some(&body));
        let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
        let mut socket = match TcpStream::connect_timeout(&addr, READ_WAIT) {
            Ok(socket) => socket,
            Err(e) => panic!("the held stream connects to the server: {e}"),
        };
        if let Err(e) = socket.set_read_timeout(Some(READ_WAIT)) {
            panic!("the held stream's read bound stands: {e}");
        }
        if let Err(e) = socket.write_all(&req) {
            panic!("the held stream's request is written: {e}");
        }
        let mut data: Vec<u8> = Vec::new();
        let mut buf = [0_u8; 8192];
        loop {
            match socket.read(&mut buf) {
                Ok(0) => panic!("the server closed the held stream before its first chunk"),
                Ok(n) => {
                    data.extend_from_slice(&buf[..n]);
                    if !needle.is_empty() && data.windows(needle.len()).any(|w| w == needle) {
                        break;
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock || e.kind() == std::io::ErrorKind::TimedOut => {
                    panic!("the held stream never produced its first chunk");
                }
                Err(e) => panic!("the held stream reads: {e}"),
            }
        }
        socket
    })
    .await;
    match joined {
        Ok(socket) => socket,
        Err(e) => panic!("the held stream's connect and first read end: {e}"),
    }
}

/// Wait (bounded) until a non-zombie process carrying `marker` exists: the
/// stop must not begin before the scripted tree member is really there.
async fn wait_for_marker(marker: &str) {
    let deadline = tokio::time::Instant::now() + MARKER_WAIT;
    loop {
        if !alive_carrying(marker).is_empty() {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "the marker process `{marker}` never appeared within {} s",
            MARKER_WAIT.as_secs()
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// Wait (bounded) until `path` exists: the W1-unload child's TERM trap creates
/// it as its first word, so its appearance proves the trap ran - and with it
/// that the `setsid` grandchild was started.
async fn wait_for_file(path: &Path) {
    let deadline = tokio::time::Instant::now() + TRAP_FILE_WAIT;
    loop {
        if path.exists() {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "the TERM trap file {} never appeared within {} s",
            path.display(),
            TRAP_FILE_WAIT.as_secs()
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

/// Assert within [`LEFTOVER_WAIT`] that no non-zombie process carrying any of
/// `markers` is alive; the failure names every leftover's pid, ppid and pgid.
async fn assert_no_leftovers(markers: &[String], context: &str) {
    let deadline = tokio::time::Instant::now() + LEFTOVER_WAIT;
    loop {
        let left = leftovers(markers);
        if left.is_empty() {
            return;
        }
        if tokio::time::Instant::now() >= deadline {
            let lines: Vec<String> = left.iter().map(|pid| describe(*pid)).collect();
            panic!(
                "{context}: {} engine-tree process(es) still alive {} s after the stop:\n{}\n",
                left.len(),
                LEFTOVER_WAIT.as_secs(),
                lines.join("\n")
            );
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// Assert within [`LEFTOVER_WAIT`] that no `socat` forwarding to `fake_port`
/// is left alive; the failure names every leftover's pid, ppid and pgid.
async fn assert_no_socats(fake_port: u16, context: &str) {
    let deadline = tokio::time::Instant::now() + LEFTOVER_WAIT;
    loop {
        let left = socats_forwarding(fake_port);
        if left.is_empty() {
            return;
        }
        if tokio::time::Instant::now() >= deadline {
            let lines: Vec<String> = left.iter().map(|pid| describe(*pid)).collect();
            panic!(
                "{context}: {} socat process(es) still forwarding to the fake's port {} {} s after the stop:\n{}\n",
                left.len(),
                fake_port,
                LEFTOVER_WAIT.as_secs(),
                lines.join("\n")
            );
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// `(state, starttime)` from `/proc/<pid>/stat`: the state proves the process
/// is not a zombie, the start time proves the pid is still the SAME process -
/// a recycled number has a new start time. The start time is field 22 (clock
/// ticks since boot), the twentieth token past the comm: state, ppid, pgrp,
/// session, ...
fn state_and_start(target: u32) -> Option<(char, u64)> {
    let text = fs::read_to_string(format!("/proc/{target}/stat")).ok()?;
    let after_comm = &text[text.rfind(')')? + 1..];
    let mut fields = after_comm.split_whitespace();
    let state = fields.next()?.chars().next()?;
    // After the state (field 3), field 22 - the start time - is 19 tokens
    // on: `nth(18)`, not `nth(19)` (that is field 23, vsize).
    let starttime: u64 = fields.nth(18)?.parse().ok()?;
    Some((state, starttime))
}

/// [`state_and_start`] reads field 22 of `/proc/<pid>/stat`, the start time
/// (review on f95c11f: `nth(19)` read field 23, vsize, so the two-engines
/// test compared memory sizes). The check indexes the fields after the comm
/// as a list - field `k` at index `k - 3`, so field 22 at 19 - rather than
/// walking the reader's iterator.
#[test]
fn state_and_start_reads_the_start_time_field() {
    let me = std::process::id();
    let Some((state, start)) = state_and_start(me) else {
        panic!("this test's own stat line reads");
    };
    let text = match fs::read_to_string(format!("/proc/{me}/stat")) {
        Ok(text) => text,
        Err(e) => panic!("this test's own stat line opens: {e}"),
    };
    let Some(close) = text.rfind(')') else {
        panic!("the stat line carries its comm: {text}");
    };
    let fields: Vec<&str> = text[close + 1..].split_whitespace().collect();
    let expected = start.to_string();
    assert_eq!(
        fields.get(19).copied(),
        Some(expected.as_str()),
        "the start time read must be field 22 (index 19); field 23 (vsize) reads {:?}",
        fields.get(20)
    );
    assert_ne!(state, 'Z', "this test's own process is no zombie");
}

/// Assert `pid` still stands as the process it was: its stat line reads a
/// state that is not `Z` and its start time is `starttime` - the same pid,
/// never a recycled number.
fn assert_still_standing(pid: u32, starttime: u64, what: &str, boot: &Boot) {
    match state_and_start(pid) {
        Some((state, start)) if state != 'Z' && start == starttime => {}
        Some((state, start)) => panic!(
            "{what}: pid {pid} is not standing (state {state}, start time {start}, expected {starttime}): {}",
            boot.tails()
        ),
        None => panic!("{what}: pid {pid} has no stat line any more: {}", boot.tails()),
    }
}

/// Poll `GET /metrics` until BOTH models read `loaded`: the quoted `"loaded"`
/// matches a loaded row's value and nothing else (`"unloaded"` carries no
/// quote before `loaded`), so the count of them is the count of loaded
/// models.
async fn wait_both_loaded(boot: &mut Boot) {
    let deadline = tokio::time::Instant::now() + LOAD_WAIT;
    loop {
        let exited = try_wait_or_panic(&mut boot.child);
        assert!(
            exited.is_none(),
            "flowtilla exited with {exited:?} before both models loaded: {}",
            boot.tails()
        );
        let body = raw(boot.port, request("GET", "/metrics", None), None).await;
        let text = String::from_utf8_lossy(&payload_of(&body)).into_owned();
        let loaded = text.matches("\"loaded\"").count();
        if loaded >= 2 {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "GET /metrics never showed BOTH models loaded within {} s (loaded rows: {loaded}, body: {text}): {}",
            LOAD_WAIT.as_secs(),
            boot.tails()
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// Wait (bounded) until a non-zombie direct child of `parent` carries
/// `marker`, answering its pid: the reparented worker of one of the two
/// engines - its birther subshell exited, so the server (the child subreaper)
/// holds it while its engine still serves.
async fn wait_for_child_with_marker(parent: u32, marker: &str, context: &str) -> u32 {
    let deadline = tokio::time::Instant::now() + MARKER_WAIT;
    loop {
        if let Some(pid) = child_with_marker(parent, marker) {
            return pid;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "{context}: no child of {parent} carrying `{marker}` appeared within {} s",
            MARKER_WAIT.as_secs()
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// R2's end: within [`LEFTOVER_WAIT`], nothing of the engine tree is alive -
/// no process carrying any of `markers` (the TERM-ignoring child and the
/// leader's script marker), the recorded leader pid gone or a zombie (a zombie
/// holds nothing), and no `socat` forwarding to the fake's port. The failure
/// names every leftover's pid, ppid and pgid.
async fn assert_tree_gone(leader: u32, markers: &[String], fake_port: u16, context: &str) {
    let deadline = tokio::time::Instant::now() + LEFTOVER_WAIT;
    loop {
        let left = leftovers(markers);
        let leader_gone = match stat_fields(leader) {
            None => true,
            Some((state, _, _)) => state == 'Z',
        };
        let socats = socats_forwarding(fake_port);
        if left.is_empty() && leader_gone && socats.is_empty() {
            return;
        }
        if tokio::time::Instant::now() >= deadline {
            let mut lines: Vec<String> = left.iter().map(|pid| describe(*pid)).collect();
            if !leader_gone {
                lines.push(describe(leader));
            }
            lines.extend(socats.iter().map(|pid| describe(*pid)));
            panic!(
                "{context}: the engine tree outlived flowtilla's stop ({} s):\n{}\n",
                LEFTOVER_WAIT.as_secs(),
                lines.join("\n")
            );
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// R1: a TERM-ignoring child forked AFTER the spawn-time tree read, in the
/// leader's group - the script backgrounds `(sleep 2; trap '' TERM; exec sleep
/// 600.1...) &` before `exec socat`, so at the stop the child is a live
/// in-group member that ignores `TERM` (the group signal cannot end it; only
/// the `KILL` rung can). The test waits for the marker process to exist, stops
/// flowtilla with `SIGTERM`, and asserts the child is gone within 5 s.
#[tokio::test(flavor = "multi_thread")]
async fn r1_late_in_group_child_ends_with_sigterm_stop() {
    require_program("socat");
    let dir = scratch("r1_late_in_group_child_ends_with_sigterm_stop");
    let fake = start(vec![health_route()]);
    let fake_port = fake.port;
    let digits = marker_digits();
    let marker = format!("600.1{digits}");
    let script = format!(
        "(sleep 2; trap '' TERM; exec sleep 600.1$ETS_MARKER) &\n\
         exec socat TCP-LISTEN:{{port}},bind=127.0.0.1,reuseaddr,fork TCP:127.0.0.1:{fake_port}\n"
    );
    let env = [("ETS_MARKER", digits.as_str())];
    let mut boot = Boot::start(&dir, &script, &env, fake_port, vec![marker.clone()]);
    wait_health(&mut boot).await;
    wait_loaded(&mut boot).await;
    wait_for_marker(&marker).await;
    let status = stop_and_wait(&mut boot, BOOT_WAIT).await;
    assert!(
        status.success(),
        "flowtilla ended by our SIGTERM with {status}, not success: {}",
        boot.tails()
    );
    assert_no_leftovers(&[marker], "R1 (SIGTERM stop, late in-group child)").await;
    fake.kill();
    drop(fake);
}

/// R1u: the same late TERM-ignoring in-group child, ended by an unload instead
/// of the server's stop: one completed chat frees the engine (a preload-only
/// engine answers `model_busy`), `/v1/unload` answers `unloaded`, and the
/// marker child is gone within 5 s.
#[tokio::test(flavor = "multi_thread")]
async fn r1u_late_in_group_child_ends_with_unload() {
    require_program("socat");
    let dir = scratch("r1u_late_in_group_child_ends_with_unload");
    let chat = vec![Step::SseHead(200), chat_chunk("ok"), chat_done()];
    let fake = start(vec![health_route(), Route::post("/v1/chat/completions", vec![chat])]);
    let fake_port = fake.port;
    let digits = marker_digits();
    let marker = format!("600.1{digits}");
    let script = format!(
        "(sleep 2; trap '' TERM; exec sleep 600.1$ETS_MARKER) &\n\
         exec socat TCP-LISTEN:{{port}},bind=127.0.0.1,reuseaddr,fork TCP:127.0.0.1:{fake_port}\n"
    );
    let env = [("ETS_MARKER", digits.as_str())];
    let mut boot = Boot::start(&dir, &script, &env, fake_port, vec![marker.clone()]);
    wait_health(&mut boot).await;
    wait_loaded(&mut boot).await;
    wait_for_marker(&marker).await;
    chat_complete(&boot, "m", "free the engine").await;
    unload_model(&mut boot, "m").await;
    assert_no_leftovers(&[marker], "R1u (unload, late in-group child)").await;
    let status = stop_and_wait(&mut boot, BOOT_WAIT).await;
    assert!(
        status.success(),
        "flowtilla ended by our SIGTERM with {status}, not success: {}",
        boot.tails()
    );
    fake.kill();
    drop(fake);
}

/// R2: the server exits while the engine is still stopping - the leader is the
/// shell itself (`trap '' TERM`, `socat` a background child, `wait` keeps it
/// alive) and an in-group child ignores `TERM` too, so the stop ladder's
/// `TERM` rung runs its full bound before the `KILL` rung. One `SIGTERM` to
/// flowtilla, the bounded wait for its clean exit, then nothing of the tree -
/// leader, TERM-ignoring child, socats - is alive.
#[tokio::test(flavor = "multi_thread")]
async fn r2_stop_completes_with_the_leader_ignoring_term() {
    require_program("socat");
    let dir = scratch("r2_stop_completes_with_the_leader_ignoring_term");
    let fake = start(vec![health_route()]);
    let fake_port = fake.port;
    let digits = marker_digits();
    let marker = format!("600.2{digits}");
    let script_marker = format!("ets-r2-{digits}");
    let script = format!(
        "# {script_marker}\n\
         trap '' TERM\n\
         (trap '' TERM; exec sleep 600.2$ETS_MARKER) &\n\
         socat TCP-LISTEN:{{port}},bind=127.0.0.1,reuseaddr,fork TCP:127.0.0.1:{fake_port} &\n\
         wait\n"
    );
    let env = [("ETS_MARKER", digits.as_str())];
    let mut boot = Boot::start(
        &dir,
        &script,
        &env,
        fake_port,
        vec![marker.clone(), script_marker.clone()],
    );
    wait_health(&mut boot).await;
    wait_loaded(&mut boot).await;
    wait_for_marker(&marker).await;
    // The leader is the shell itself: a direct child of flowtilla carrying the
    // script's own unique marker (its cmdline is the whole script).
    let Some(leader) = child_with_marker(boot.child.id(), &script_marker) else {
        panic!(
            "the engine leader (the shell, `{script_marker}`) is no child of flowtilla: {}",
            boot.tails()
        );
    };
    let status = stop_and_wait(&mut boot, R2_EXIT_WAIT).await;
    assert!(
        status.success(),
        "flowtilla ended by our SIGTERM with {status}, not success: {}",
        boot.tails()
    );
    assert_tree_gone(leader, &[marker, script_marker], fake_port, "R2 (leader ignores TERM)").await;
    fake.kill();
    drop(fake);
}

/// R3: a child that leaves the group - `setsid sleep 600.3... &` before the
/// exec, so the member is in a session and group of its own and no group
/// signal can reach it; only the pid tree's snapshot does. Stop flowtilla with
/// `SIGTERM` and assert the child is gone within 5 s.
#[tokio::test(flavor = "multi_thread")]
async fn r3_child_that_left_the_group_ends_with_the_stop() {
    require_program("socat");
    require_program("setsid");
    let dir = scratch("r3_child_that_left_the_group_ends_with_the_stop");
    let fake = start(vec![health_route()]);
    let fake_port = fake.port;
    let digits = marker_digits();
    let marker = format!("600.3{digits}");
    let script = format!(
        "setsid sleep 600.3$ETS_MARKER &\n\
         exec socat TCP-LISTEN:{{port}},bind=127.0.0.1,reuseaddr,fork TCP:127.0.0.1:{fake_port}\n"
    );
    let env = [("ETS_MARKER", digits.as_str())];
    let mut boot = Boot::start(&dir, &script, &env, fake_port, vec![marker.clone()]);
    wait_health(&mut boot).await;
    wait_loaded(&mut boot).await;
    wait_for_marker(&marker).await;
    let status = stop_and_wait(&mut boot, BOOT_WAIT).await;
    assert!(
        status.success(),
        "flowtilla ended by our SIGTERM with {status}, not success: {}",
        boot.tails()
    );
    assert_no_leftovers(&[marker], "R3 (SIGTERM stop, child that left the group)").await;
    fake.kill();
    drop(fake);
}

/// R4: a per-connection `socat` child alive at the stop - one streamed request
/// to the fake is held open (the fake stalls its answer after the first
/// chunk) while flowtilla is stopped, so socat's forked forwarder for that
/// connection is in the engine's tree at the stop. After the clean exit, no
/// `socat` forwarding to this fake's port survives (5 s).
#[tokio::test(flavor = "multi_thread")]
async fn r4_per_connection_socat_child_ends_with_the_stop() {
    require_program("socat");
    let dir = scratch("r4_per_connection_socat_child_ends_with_the_stop");
    let slow = vec![
        Step::SseHead(200),
        chat_chunk("held"),
        Step::Stall(STREAM_HOLD),
        Step::Close,
    ];
    let fake = start(vec![health_route(), Route::post("/v1/chat/completions", vec![slow])]);
    let fake_port = fake.port;
    let script = format!("exec socat TCP-LISTEN:{{port}},bind=127.0.0.1,reuseaddr,fork TCP:127.0.0.1:{fake_port}\n");
    let mut boot = Boot::start(&dir, &script, &[], fake_port, Vec::new());
    wait_health(&mut boot).await;
    wait_loaded(&mut boot).await;
    // The held stream: the first chunk arrived, so the request rode through
    // socat to the fake and the fake's forwarder for it is alive. The fake's
    // record of the chat POST proves it: under the model alias `m`, JSON, on
    // the chat path, with no query (the same reading `boot_openai_child.rs`
    // makes of its recorded chat).
    let held = open_held_stream(boot.port, b"held".to_vec()).await;
    let seen = fake.requests();
    let chat = seen
        .iter()
        .find(|s| s.method == "POST" && s.path == "/v1/chat/completions");
    let Some(chat) = chat else {
        let paths: Vec<String> = seen.iter().map(|s| format!("{} {}", s.method, s.path)).collect();
        panic!("the fake saw no chat POST, only {paths:?}: {}", boot.tails());
    };
    assert!(chat.query.is_empty(), "the chat POST carried a query {}", chat.query);
    assert!(
        chat.headers
            .iter()
            .any(|(name, value)| name == "content-type" && value.contains("application/json")),
        "the chat POST is not JSON: {:?}",
        chat.headers
    );
    let body: serde_json::Value = match serde_json::from_slice(&chat.body) {
        Ok(body) => body,
        Err(e) => panic!("the chat body is JSON: {e}"),
    };
    assert_eq!(body["model"], "m", "the stream rode on the alias the config gave");
    let status = stop_and_wait(&mut boot, BOOT_WAIT).await;
    assert!(
        status.success(),
        "flowtilla ended by our SIGTERM with {status}, not success: {}",
        boot.tails()
    );
    // The assertion comes before the fake is killed: a stuck forwarder that
    // only exits when its upstream closes would then be hidden by the cleanup.
    assert_no_socats(fake_port, "R4 (per-connection socat child)").await;
    drop(held);
    fake.kill();
    drop(fake);
}

/// W1-unload (the engine-tree reaper's window): the child that orphans at its
/// death. A child with a TERM trap starts a TERM-ignoring grandchild with
/// `setsid` - a new session, so no group signal reaches it - and exits. The
/// grandchild is born after the last tree read, so it is in no snapshot, and
/// when the child dies it reparents to flowtilla (the child subreaper). Unload
/// the model; within 5 s no process carrying the test's marker is alive.
/// Before the sweep this test FAILS: the subreaper mark alone reparents the
/// grandchild to flowtilla, which never reaps it, and it outlives the stop.
#[tokio::test(flavor = "multi_thread")]
async fn w1u_child_orphans_a_setsid_worker_on_term_and_the_stop_ends_it() {
    require_program("socat");
    require_program("setsid");
    let dir = scratch("w1u_child_orphans_a_setsid_worker_on_term_and_the_stop_ends_it");
    let chat = vec![Step::SseHead(200), chat_chunk("ok"), chat_done()];
    let fake = start(vec![health_route(), Route::post("/v1/chat/completions", vec![chat])]);
    let fake_port = fake.port;
    let digits = marker_digits();
    let marker = format!("600.1{digits}");
    // The child: a TERM trap that proves it ran (the trap file), starts the
    // TERM-ignoring `setsid` grandchild in the background, and exits. The
    // grandchild's argv carries the unique marker; its environment carries
    // flowtilla's engine marker, inherited from the profile's child.
    let script = format!(
        "( trap ': > \"$ETS_SCRATCH/w1un\"; setsid sh -c \"trap \\\"\\\" TERM; exec sleep 600.1$ETS_MARKER\" & exit 0' TERM\n\
         while :; do sleep 0.2; done ) &\n\
         exec socat TCP-LISTEN:{{port}},bind=127.0.0.1,reuseaddr,fork TCP:127.0.0.1:{fake_port}\n"
    );
    let scratch_str = dir.to_string_lossy().into_owned();
    let env = [("ETS_MARKER", digits.as_str()), ("ETS_SCRATCH", scratch_str.as_str())];
    let mut boot = Boot::start(&dir, &script, &env, fake_port, vec![marker.clone()]);
    wait_health(&mut boot).await;
    wait_loaded(&mut boot).await;
    chat_complete(&boot, "m", "free the engine").await;
    unload_model(&mut boot, "m").await;
    // The premise: the child's TERM trap ran (the file is its first word), so
    // the setsid grandchild was started.
    wait_for_file(&dir.join("w1un")).await;
    assert_no_leftovers(
        &[marker],
        "W1-unload (TERM orphan, setsid grandchild born after the last tree read)",
    )
    .await;
    let status = stop_and_wait(&mut boot, BOOT_WAIT).await;
    assert!(
        status.success(),
        "flowtilla ended by our SIGTERM with {status}, not success: {}",
        boot.tails()
    );
    fake.kill();
    drop(fake);
}

/// W1-stop (the engine-tree reaper's window): the birth that no tree ever saw.
/// The leader double-forks its birthing child - `( setsid sh -c '<loop>' & exit
/// 0 ) &` - so the middle subshell exits and the birther REPARENTS to flowtilla
/// (the child subreaper), out of the engine's tree: no tree read of the leader
/// ever sees it or its offspring, and the stop's kill paths (the leader's
/// pidfd, its group, the snapshot members) never reach them. The birther - its
/// own session, ignoring TERM - keeps starting TERM-ignoring `setsid`
/// grandchildren, one every 100 ms, each `sleep 600.<marker>`, capped at 600,
/// so some are ALWAYS born after the last tree read (the tree is re-read every
/// 250 ms while the leader lives, and these births are in no tree at all).
/// SIGTERM flowtilla; after its exit, within 5 s, nothing with the marker is
/// alive. Before the sweep this test FAILS: the hook alone reparents the
/// birther and its grandchildren to flowtilla, which never reaps them, and they
/// outlive it. The digits are inline in the script (not via `ETS_MARKER`) so the
/// birther's own cmdline carries the marker and this test's drop guard ends it
/// too - it outlives the leader, so a marker scan that only matched the
/// exec'd grandchildren would leak it.
#[tokio::test(flavor = "multi_thread")]
async fn w1_stop_setsid_grandchildren_born_after_the_last_tree_read_end_with_the_server() {
    require_program("socat");
    require_program("setsid");
    let dir = scratch("w1_stop_setsid_grandchildren_born_after_the_last_tree_read_end_with_the_server");
    let fake = start(vec![health_route()]);
    let fake_port = fake.port;
    let digits = marker_digits();
    let marker = format!("600.2{digits}");
    // The double-fork: the middle subshell `( ... & exit 0 ) &` exits at once,
    // reparenting the birther to flowtilla. The birther (its own session,
    // ignoring TERM) births a TERM-ignoring `setsid` grandchild every 100 ms -
    // the inner `sh` traps TERM so the `exec`ed `sleep` keeps it ignored. The
    // digits are inline so the birther's cmdline carries the marker (see the
    // doc above).
    let script = format!(
        "( setsid sh -c 'trap \"\" TERM\n\
         i=0\n\
         while [ $i -lt 600 ]; do\n\
         setsid sh -c \"trap \\\"\\\" TERM; exec sleep 600.2{digits}\" &\n\
         i=$((i+1))\n\
         sleep 0.1\n\
         done' & exit 0 ) &\n\
         exec socat TCP-LISTEN:{{port}},bind=127.0.0.1,reuseaddr,fork TCP:127.0.0.1:{fake_port}\n"
    );
    let mut boot = Boot::start(&dir, &script, &[], fake_port, vec![marker.clone()]);
    wait_health(&mut boot).await;
    wait_loaded(&mut boot).await;
    // The premise: the birthing child is running and its first grandchild is
    // alive, so more are being born while the stop begins.
    wait_for_marker(&marker).await;
    let status = stop_and_wait(&mut boot, BOOT_WAIT).await;
    assert!(
        status.success(),
        "flowtilla ended by our SIGTERM with {status}, not success: {}",
        boot.tails()
    );
    assert_no_leftovers(
        &[marker],
        "W1-stop (SIGTERM stop, setsid grandchildren born after the last tree read)",
    )
    .await;
    fake.kill();
    drop(fake);
}

/// P-a, the parity floor: the `openai_child` profile's command runs in a
/// process group of its own, not flowtilla's. Basalt gives the engine its own
/// group (`serve/engine/lifeline.py` L10-11 @ 0db0a4faa), and flowtilla's
/// spawn does the same - `CommandExt::process_group(0)` (`spawn.rs`) - so the
/// leader is its group's leader and its group id is its own pid. The stop
/// ladder signals the engine's GROUP to end its workers, and that signal is
/// the engine's only if the engine owns its group: a group id shared with
/// flowtilla would put the server's own processes in the blast radius. The
/// leader is flowtilla's direct child (the profile's command, `socat` after
/// its `exec`); this reads its group id from `/proc/<pid>/stat` and compares
/// it with flowtilla's.
#[tokio::test(flavor = "multi_thread")]
async fn pa_the_engine_command_runs_in_a_process_group_of_its_own() {
    require_program("socat");
    let dir = scratch("pa_the_engine_command_runs_in_a_process_group_of_its_own");
    let fake = start(vec![health_route()]);
    let fake_port = fake.port;
    let script = format!("exec socat TCP-LISTEN:{{port}},bind=127.0.0.1,reuseaddr,fork TCP:127.0.0.1:{fake_port}\n");
    let mut boot = Boot::start(&dir, &script, &[], fake_port, Vec::new());
    wait_health(&mut boot).await;
    let scan = children_of(boot.child.id());
    let leader = if let [only] = scan.children.as_slice() {
        only.pid
    } else {
        let listing = match &scan.read_dir_error {
            Some(err) => format!("could not read /proc: {err}"),
            None if scan.children.is_empty() => "no direct child at all".to_string(),
            None => scan
                .children
                .iter()
                .map(|rec| {
                    format!(
                        "pid {} ppid {} pgid {} state {} argv: {}",
                        rec.pid, rec.ppid, rec.pgid, rec.state, rec.argv
                    )
                })
                .collect::<Vec<_>>()
                .join("; "),
        };
        let vanished = if scan.vanished > 0 {
            format!("; vanished during the scan: {}", scan.vanished)
        } else {
            String::new()
        };
        panic!(
            "the engine leader is flowtilla's one direct child: {} direct child(ren){vanished} - {}: flowtilla itself: {} - tails: {}",
            scan.children.len(),
            listing,
            describe(boot.child.id()),
            boot.tails()
        )
    };
    let Some((_, _, leader_pgid)) = stat_fields(leader) else {
        panic!("the engine leader has a stat line");
    };
    let Some((_, _, server_pgid)) = stat_fields(boot.child.id()) else {
        panic!("flowtilla has a stat line");
    };
    assert_eq!(
        leader_pgid, leader,
        "the engine command is its own process group's leader (process_group(0)): its PGID {leader_pgid} should be its own pid {leader}"
    );
    assert_ne!(
        leader_pgid, server_pgid,
        "the engine command's group ({leader_pgid}) must be its own, not flowtilla's ({server_pgid}): the stop ladder's group signal ends the engine's workers only if the engine owns its group (the parity floor, basalt lifeline.py L10-11)"
    );
    let status = stop_and_wait(&mut boot, BOOT_WAIT).await;
    assert!(
        status.success(),
        "flowtilla ended by our SIGTERM with {status}, not success: {}",
        boot.tails()
    );
    fake.kill();
    drop(fake);
}

/// M2 - the two-engine proof: one engine's end leaves another LIVE engine's
/// tree alone. Two openai-child models, each with its OWN profile - and with
/// it its own launch port, the router picking a free one per engine - and a
/// double-forked child worker carrying a unique argv tag
/// (`sleep 600.<n><digits>`): the worker's birther subshell exits at once, so
/// the worker REPARENTS to flowtilla (the child subreaper) while its engine
/// still serves - the documented orphan-on-purpose shape. Unload model 1: its
/// tree is gone (its end-of-engine sweep ends ITS marker's orphans, the ladder
/// ends its leader); wait one and a half Gone ticks (the tick is 2 s); model
/// 2's worker AND leader stand (same pids, start times unchanged, state not
/// `Z`) and model 2 still answers a chat. Then stop: nothing of either
/// remains. This is the real-binary proof that the engine scope is the exact
/// marker and not a prefix: a `starts_with` here ends model 2's reparented
/// worker for model 1's end, and the standing assertion fails.
#[tokio::test(flavor = "multi_thread")]
async fn two_engines_one_end_leaves_the_other_alone() {
    require_program("socat");
    let dir = scratch("two_engines_one_end_leaves_the_other_alone");
    let chat = vec![Step::SseHead(200), chat_chunk("ok"), chat_done()];
    let fake = start(vec![health_route(), Route::post("/v1/chat/completions", vec![chat])]);
    let fake_port = fake.port;
    let digits = marker_digits();
    let tag1 = format!("600.1{digits}");
    let tag2 = format!("600.2{digits}");
    let script_marker1 = format!("ets-two-m1-{digits}");
    let script_marker2 = format!("ets-two-m2-{digits}");
    // Each script: the double-forked tagged worker (`( sleep 600.<n>$ETS_MARKER & )`
    // - the subshell exits at once, so the sleep reparents to flowtilla), the
    // socat forwarder in the background, and `wait` so the shell itself stays
    // the leader (its cmdline carries the script's unique marker). The digits
    // ride in `ETS_MARKER` ONLY: the leader's cmdline carries the UNEXPANDED
    // `600.<n>$ETS_MARKER`, so the tag `600.<n><digits>` matches the worker's
    // argv and the leader's script text never.
    let script1 = format!(
        "# {script_marker1}\n\
         ( sleep 600.1$ETS_MARKER & )\n\
         socat TCP-LISTEN:{{port}},bind=127.0.0.1,reuseaddr,fork TCP:127.0.0.1:{fake_port} &\n\
         wait\n"
    );
    let script2 = format!(
        "# {script_marker2}\n\
         ( sleep 600.2$ETS_MARKER & )\n\
         socat TCP-LISTEN:{{port}},bind=127.0.0.1,reuseaddr,fork TCP:127.0.0.1:{fake_port} &\n\
         wait\n"
    );
    let env = [("ETS_MARKER", digits.as_str())];
    let config = write_two_model_config(&dir, &script1, &env, &script2, &env);
    let markers = vec![
        tag1.clone(),
        tag2.clone(),
        script_marker1.clone(),
        script_marker2.clone(),
    ];
    let mut boot = Boot::start_with_config(&dir, &config, fake_port, markers.clone());
    wait_health(&mut boot).await;
    // Only the first model loads eagerly (`main.rs` step k): load the second.
    load_model(&mut boot, "m2").await;
    wait_both_loaded(&mut boot).await;
    wait_for_marker(&tag1).await;
    wait_for_marker(&tag2).await;
    // The premise: both workers reparented to flowtilla (their birthers are
    // gone; the server holds them while the engines serve).
    let server = boot.child.id();
    let _worker1 = wait_for_child_with_marker(server, &tag1, "two engines: model 1's worker").await;
    let worker2 = wait_for_child_with_marker(server, &tag2, "two engines: model 2's worker").await;
    let Some(leader2) = child_with_marker(server, &script_marker2) else {
        panic!(
            "model 2's leader (the shell, `{script_marker2}`) is no child of flowtilla: {}",
            boot.tails()
        );
    };
    let Some((_, wstart2)) = state_and_start(worker2) else {
        panic!("model 2's worker has a stat line");
    };
    let Some((_, lstart2)) = state_and_start(leader2) else {
        panic!("model 2's leader has a stat line");
    };
    // Free model 1 (a chat leaves the engine) and unload it.
    chat_complete(&boot, "m1", "free the first engine").await;
    unload_model(&mut boot, "m1").await;
    // Model 1's tree is gone: the ladder ended its leader, and its
    // end-of-engine sweep ended its marker's orphans.
    assert_no_leftovers(
        &[tag1.clone(), script_marker1.clone()],
        "two engines: model 1's tree after its unload",
    )
    .await;
    // One and a half Gone ticks (the tick is 2 s): the periodic sweep ran at
    // least once over model 2's reparented worker - and left it, its engine
    // having ended nowhere.
    tokio::time::sleep(Duration::from_secs(3)).await;
    // Model 2 stands: the worker and the leader are the same pids they were
    // (start times unchanged, state not `Z`).
    assert_still_standing(worker2, wstart2, "two engines: model 2's worker", &boot);
    assert_still_standing(leader2, lstart2, "two engines: model 2's leader", &boot);
    // Model 2 still answers a chat.
    chat_complete(&boot, "m2", "the second engine still serves").await;
    // The stop: nothing of either remains.
    let status = stop_and_wait(&mut boot, BOOT_WAIT).await;
    assert!(
        status.success(),
        "flowtilla ended by our SIGTERM with {status}, not success: {}",
        boot.tails()
    );
    assert_no_leftovers(&markers, "two engines: after the stop").await;
    assert_no_socats(fake_port, "two engines: after the stop").await;
    fake.kill();
    drop(fake);
}
