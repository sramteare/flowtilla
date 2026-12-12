use std::net::TcpListener;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::{json, Map, Value};
use ureq::{http, Agent};

use crate::live;
use crate::normalize::{self, Normalizer};
use crate::scenario::{self, Loaded, Step};
use crate::sse;
use crate::target::{self, Target};

const TRACKED_HEADERS: [&str; 6] = [
    "content-type",
    "retry-after",
    "allow",
    "cache-control",
    "x-accel-buffering",
    "location",
];
const RESERVED_PORTS: [u16; 2] = [8000, 8013];
/// Default health-wait budget; see [`health_wait`] for the test seam.
const HEALTH_WAIT: Duration = Duration::from_secs(60);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(60);
const HEALTH_POLL: Duration = Duration::from_millis(100);
const STOP_WAIT: Duration = Duration::from_secs(5);
const STOP_POLL: Duration = Duration::from_millis(50);
const LOG_TAIL_LINES: usize = 20;
const STEP_DEADLINE: Duration = Duration::from_secs(120);
const BODY_CAP: u64 = 64 * 1024 * 1024;
/// The most spawn attempts one scenario gets: the `port_taken` retry and the
/// taken-port retry share this bound. The taken-port retry is the port race
/// of 2026-12-11: [`free_port`] drops the port before the child binds it, so
/// a foreign gate can take it in between and the child exits refusing its
/// bind - the scenario then retries on a fresh port.
const MAX_ATTEMPTS: u32 = 4;
/// The bind-refusal texts a taken port leaves in the server log, the real
/// forms only, one per engine family: the Python/socat `Address already in
/// use` and its `Errno 98`, the Rust `is in use (--port` (flowtilla's own
/// bind-first refusal, `port <N> is in use (--port <N>)`), the Node
/// `EADDRINUSE`. A bare `is in use` matches nothing here: a target that says
/// `device is in use` did not find its port taken.
const TAKEN_PORT_LINES: [&str; 4] = ["Address already in use", "Errno 98", "is in use (--port", "EADDRINUSE"];

#[derive(Clone, Copy)]
struct Bounds {
    step_deadline: Duration,
    body_cap: u64,
}

pub struct Options {
    pub target: String,
    pub out: PathBuf,
    pub scenarios_dir: PathBuf,
    pub targets: PathBuf,
    pub normalize: PathBuf,
    pub only: Vec<String>,
    /// `record` only: a tree+commit label stamped into every result as the
    /// top-level `_reference` key. `run` keeps this `None` and stamps nothing.
    pub reference: Option<String>,
}

/// A spawned target server plus the bookkeeping that guarantees its process
/// group is taken down and its live-registry slot freed, even if the run is
/// abandoned by a panic or an early `?` return.
struct Server {
    child: Child,
    reaped: bool,
    slot: Option<usize>,
}

impl Server {
    fn pgid(&self) -> Option<rustix::process::Pid> {
        i32::try_from(self.child.id())
            .ok()
            .and_then(rustix::process::Pid::from_raw)
    }
}

impl std::ops::Deref for Server {
    type Target = Child;

    fn deref(&self) -> &Child {
        &self.child
    }
}

impl std::ops::DerefMut for Server {
    fn deref_mut(&mut self) -> &mut Child {
        &mut self.child
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        stop(self);
    }
}

/// Install the process-wide SIGINT/SIGTERM/SIGHUP guard that takes down every
/// server group the harness started and has not reaped. Call it once at the
/// start of the `run`/`record` subcommands (never `compare`); it is a no-op
/// once installed, returns only once the handlers are actually registered
/// (or building them failed, warned on stderr), so a signal arriving after
/// this returns can never hit the default action.
pub fn install_signal_guard() {
    live::install_signal_thread();
}

/// After a shutdown signal the guard thread owns the process exit (130): park
/// this thread so a normal-run exit code cannot be returned in its place. The
/// guard thread cannot fail after it has set the flag, so this never hangs for
/// longer than the guard's own TERM grace period plus `exit`.
pub fn halt_if_signal_received() {
    while live::signaled() {
        std::thread::sleep(Duration::from_secs(3600));
    }
}

/// True once the shutdown guard has caught SIGINT/SIGTERM/SIGHUP and the
/// process is on its way out with 130. Exposed (like
/// [`install_signal_guard`]) for the binary: `record` must refuse to swap a
/// possibly-partial recorded set into the goldens while shutting down.
#[must_use]
pub fn shutting_down() -> bool {
    live::signaled()
}

/// The `name` field of every scenario in `scenarios_dir`, sorted — exactly the
/// file stems `run` writes (`<name>.json`). An empty selection is an error.
///
/// # Errors
///
/// Returns an error when the scenarios cannot be loaded or the selection is
/// empty.
pub fn scenario_names(scenarios_dir: &Path) -> Result<Vec<String>, String> {
    let all = scenario::load_dir(scenarios_dir)?;
    let selected = scenario::select(&all, &[])?;
    let mut names: Vec<String> = selected.iter().map(|loaded| loaded.scenario.name.clone()).collect();
    names.sort();
    Ok(names)
}

/// Runs every selected scenario against the named target and writes the raw and
/// normalized results under `out`. At its start it removes the result files of
/// every scenario in the scenarios dir from `out`, so no older result of a
/// scenario that is not (or no longer) run can survive into a comparison. The
/// exit code is the number of scenarios that failed, clamped to 0 or 1.
/// Scenarios the run never started (because a shutdown signal stopped it)
/// count as failed, so a run cut short is never exit 0.
///
/// # Errors
///
/// Returns an error when the targets file, the normalize rules or the scenarios
/// cannot be loaded, when the output directory cannot be created, or when a
/// result file cannot be written.
pub fn run(opts: &Options) -> Result<i32, String> {
    run_with_shutdown_check(opts, live::signaled)
}

/// The body of [`run`] with the shutdown check behind a seam (like
/// [`spawn_with`]): production passes `live::signaled`; a test can stop the
/// run before any scenario starts without setting the process-wide flag
/// (tests run in parallel threads and other tests spawn).
fn run_with_shutdown_check(opts: &Options, shutting_down: fn() -> bool) -> Result<i32, String> {
    let targets = target::load(&opts.targets)?;
    let target = targets
        .get(&opts.target)
        .ok_or_else(|| format!("no such target: {}", opts.target))?;
    let rules = normalize::load_rules(&opts.normalize)?;
    let normalizer = Normalizer::new(&rules);
    let all = scenario::load_dir(&opts.scenarios_dir)?;
    let selected = scenario::select(&all, &opts.only)?;
    std::fs::create_dir_all(&opts.out).map_err(|e| format!("cannot create {}: {e}", opts.out.display()))?;

    // Clear the stale results of EVERY scenario the scenarios dir holds —
    // not just the selected ones — so a `--scenario X` run, or a run that
    // stops early, cannot leave an older `<name>.json` of another scenario in
    // the out dir for `compare` to mistake for a current result.
    for loaded in &all {
        clean_stale(&opts.out, &loaded.scenario.name)?;
    }

    let bounds = Bounds {
        step_deadline: STEP_DEADLINE,
        body_cap: BODY_CAP,
    };
    let agent = agent(&bounds);
    let mut failed = 0usize;
    let mut not_started = 0usize;
    for (index, loaded) in selected.iter().enumerate() {
        if shutting_down() {
            not_started = selected.len() - index;
            println!(
                "shutting down: not starting {} of {} scenarios",
                not_started,
                selected.len()
            );
            break;
        }
        if !run_scenario(
            &agent,
            &normalizer,
            target,
            &opts.out,
            loaded,
            bounds,
            opts.reference.as_deref(),
        )? {
            failed += 1;
        }
    }
    let failed = failed + not_started;
    println!("{} scenarios, {} failed", selected.len(), failed);
    Ok(i32::from(failed != 0))
}

fn run_scenario(
    agent: &Agent,
    normalizer: &Normalizer,
    target: &Target,
    out: &Path,
    loaded: &Loaded,
    bounds: Bounds,
    reference: Option<&str>,
) -> Result<bool, String> {
    let id = loaded.scenario.name.as_str();
    clean_stale(out, id)?;
    let log_path = out.join(format!("{id}.server.log"));
    let mut outcome: Option<(Value, bool)> = None;
    for attempt in 0..MAX_ATTEMPTS {
        let port = free_port()?;
        println!("{id}: port {port}");
        let mut server = match spawn(target, port, &loaded.scenario.server_args, &log_path) {
            Ok(server) => server,
            Err(e) => {
                println!("{id}: spawn failed: {e}");
                outcome = Some((json!({"error": {"kind": "spawn_failed"}}), false));
                break;
            }
        };

        let result = match wait_health(agent, port, &server, &log_path) {
            Ok(()) => {
                // `still_ours` only proves our child is alive: while a slow-
                // binding child is still starting, `free_port`'s window lets
                // a FOREIGN listener own the port and answer /health, so the
                // port itself is checked too, before and after the steps.
                let alive_before = still_ours(&server);
                let port_before = port_is_ours(port, &server);
                let ours_before = alive_before && port_before;
                let steps = if ours_before {
                    run_steps(agent, port, &loaded.scenario.steps, bounds, id)
                } else {
                    Vec::new()
                };
                // A foreign server may have taken the port while our steps
                // ran: our child can still be failing its bind at the first
                // /health 200, so `still_ours` and the port ownership are
                // re-checked AFTER the steps and the steps are discarded
                // when either no longer holds by then.
                let alive_after = still_ours(&server);
                let ours_after = alive_after && port_is_ours(port, &server);
                if steps_are_ours(ours_before, ours_after) {
                    let ok = !steps.iter().any(|step| step.get("error").is_some());
                    if ok {
                        println!("{id}: ok ({} steps)", steps.len());
                    }
                    (json!({"steps": steps}), ok)
                } else {
                    if !alive_before {
                        eprintln!(
                            "{id}: /health on port {port} answered 200 but our server process {} has exited; another process owns the port",
                            server.id()
                        );
                    } else if !port_before {
                        eprintln!(
                            "{id}: /health on port {port} answered 200 but no LISTEN socket on that port belongs to our live server process {}; another process owns the port",
                            server.id()
                        );
                    } else if !alive_after {
                        eprintln!(
                            "{id}: our server process {} exited while its steps ran on port {port}; the recorded steps may belong to another process on the port",
                            server.id()
                        );
                    } else {
                        eprintln!(
                            "{id}: the LISTEN sockets on port {port} stopped belonging to our live server process {} while its steps ran; the recorded steps may belong to another process on the port",
                            server.id()
                        );
                    }
                    stop(&mut server);
                    if attempt == 0 {
                        continue;
                    }
                    (json!({"error": {"kind": "port_taken"}}), false)
                }
            }
            Err((error, text)) => {
                if attempt + 1 < MAX_ATTEMPTS && exited_before_health_with_a_taken_port(&error, &log_path) {
                    // The port race of 2026-12-11: the child exited because
                    // its bind was refused - a foreign gate took the port
                    // between `free_port`'s drop and the child's own bind -
                    // so the scenario retries on a fresh port.
                    println!("{id}: port {port} was taken before the server bound it; retrying on a fresh port");
                    stop(&mut server);
                    continue;
                }
                println!("{id}: {text}");
                (json!({"error": error}), false)
            }
        };

        stop(&mut server);
        outcome = Some(result);
        break;
    }
    let (value, ok) = match outcome {
        Some(result) => result,
        None => (json!({"error": {"kind": "port_taken"}}), false),
    };
    write_results(out, id, &value, normalizer, reference)?;
    Ok(ok)
}

/// Did [`wait_health`] report that the child exited before health? Its
/// exited error names the exit code; the never-answered timeout's error
/// carries `null`.
fn exited_before_health(error: &Value) -> bool {
    error.get("kind").and_then(Value::as_str) == Some("did_not_start")
        && error.get("exit").is_some_and(|exit| !exit.is_null())
}

/// Does the server log carry one of [`TAKEN_PORT_LINES`]: the child's own
/// bind was refused because the port was taken.
fn log_names_a_taken_port(log_path: &Path) -> bool {
    let Ok(text) = std::fs::read_to_string(log_path) else {
        return false;
    };
    TAKEN_PORT_LINES.iter().any(|line| text.contains(line))
}

/// The scenario loop's taken-port retry condition: the child exited before
/// health AND its log names a taken port.
fn exited_before_health_with_a_taken_port(error: &Value, log_path: &Path) -> bool {
    exited_before_health(error) && log_names_a_taken_port(log_path)
}

/// Remove a scenario's previous result files from the out dir before running
/// it, so a stale `<name>.json` from an earlier run can never survive into a
/// comparison. A file that is simply absent is not an error.
fn clean_stale(out: &Path, id: &str) -> Result<(), String> {
    for suffix in [".json", ".raw.json", ".server.log"] {
        let path = out.join(format!("{id}{suffix}"));
        match std::fs::remove_file(&path) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(format!("cannot remove {}: {e}", path.display())),
        }
    }
    Ok(())
}

/// Has the server's leader exited, and with what code? `None` code mirrors
/// `ExitStatus::code()` for a death by signal.
#[derive(Clone, Copy)]
struct ExitStatusish {
    code: Option<i32>,
}

/// Has the leader process exited, and with what code? Uses `waitid` with
/// `NOWAIT` so the answer does NOT reap: the leader stays a zombie, which
/// keeps its pid — the process group id — allocated and impossible to
/// recycle while group members still live. The leader is reaped in exactly
/// one place, at the end of [`stop`]. `Ok(None)` (no state change yet) and
/// `Err` (already reaped elsewhere) both report "did not exit"; every caller
/// that then reaps bounds the wait itself.
fn leader_exited(child: &Child) -> Option<ExitStatusish> {
    let pid = i32::try_from(child.id())
        .ok()
        .and_then(rustix::process::Pid::from_raw)?;
    let options = rustix::process::WaitIdOptions::EXITED
        | rustix::process::WaitIdOptions::NOWAIT
        | rustix::process::WaitIdOptions::NOHANG;
    match rustix::process::waitid(rustix::process::WaitId::Pid(pid), options) {
        Ok(Some(status)) => Some(ExitStatusish {
            code: status.exit_status(),
        }),
        Ok(None) | Err(_) => None,
    }
}

fn still_ours(child: &Child) -> bool {
    leader_exited(child).is_none()
}

/// The steps count only when the port was ours BEFORE and is still ours
/// AFTER them (the caller combines [`still_ours`] with [`port_is_ours`]): a
/// child that exited, or a LISTEN socket that moved to another process, in
/// between means a foreign server may have owned the port for all or part of
/// the steps, so they are discarded and the scenario is treated as
/// `port_taken` (with the existing retry).
fn steps_are_ours(ours_before: bool, ours_after: bool) -> bool {
    ours_before && ours_after
}

/// The socket inodes of every LISTEN (`0A`) socket on `port`, read from
/// `/proc/net/tcp` and `/proc/net/tcp6`. A file or a line that cannot be
/// parsed contributes nothing: an unseen LISTEN socket can only ever make
/// [`port_is_ours`] answer "not ours", which the retry then surfaces.
fn listen_inodes_on_port(port: u16) -> std::collections::HashSet<u64> {
    let mut inodes = std::collections::HashSet::new();
    for path in ["/proc/net/tcp", "/proc/net/tcp6"] {
        let Ok(text) = std::fs::read_to_string(path) else {
            continue;
        };
        for line in text.lines().skip(1) {
            // `sl local_address rem_address st tx_queue:rx_queue tr:tm->when
            //  retrnsmt uid timeout inode ...` — the state sits at field 3,
            // the local address (hex `ADDR:PORT`) at 1, the inode at 9.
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

/// The parent pid of `pid`, from `/proc/<pid>/stat`. The comm field is
/// parenthesized and may contain spaces or parens, so the fields after the
/// LAST `)` are state, ppid, pgrp, ...
fn ppid_of(pid: u32) -> Option<u32> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let (_, rest) = stat.rsplit_once(')')?;
    let mut fields = rest.split_whitespace();
    fields.next()?; // state
    fields.next()?.parse::<u32>().ok()
}

/// `root` and its descendants: one scan of `/proc/<pid>/stat` builds a
/// ppid→children map, then a BFS walks the tree. A process that exits or
/// appears mid-scan only ever shrinks the visible tree, which keeps
/// [`port_is_ours`] conservative; a pid recycled into a cycle cannot loop
/// the BFS because a pid is enqueued only on its first insert.
fn process_tree(root: u32) -> std::collections::HashSet<u32> {
    let mut children: std::collections::BTreeMap<u32, Vec<u32>> = std::collections::BTreeMap::new();
    if let Ok(entries) = std::fs::read_dir("/proc") {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(pid) = name.to_str().and_then(|text| text.parse::<u32>().ok()) else {
                continue;
            };
            if let Some(ppid) = ppid_of(pid) {
                children.entry(ppid).or_default().push(pid);
            }
        }
    }
    let mut pids = std::collections::HashSet::new();
    pids.insert(root);
    let mut queue = vec![root];
    while let Some(pid) = queue.pop() {
        if let Some(kids) = children.get(&pid) {
            for &kid in kids {
                if pids.insert(kid) {
                    queue.push(kid);
                }
            }
        }
    }
    pids
}

/// The inodes of every `socket:[<inode>]` target among the fds of the
/// process tree of `root`. A pid whose `/proc/<pid>/fd` cannot be read (it
/// exited, or it is not ours to read) contributes nothing: its sockets are
/// treated as NOT held, so a tree whose fds are invisible can only lose the
/// ownership check, never win it unproven.
fn tree_socket_inodes(root: u32) -> std::collections::HashSet<u64> {
    let mut inodes = std::collections::HashSet::new();
    for pid in process_tree(root) {
        let Ok(fds) = std::fs::read_dir(format!("/proc/{pid}/fd")) else {
            continue;
        };
        for fd in fds.flatten() {
            let Ok(link) = std::fs::read_link(fd.path()) else {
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
    }
    inodes
}

/// Is every LISTEN socket on `port` held by `child`'s process tree, and is
/// there at least one?
///
/// `free_port` binds `:0`, reads the number and DROPS the listener, so
/// between that drop and the child's own bind another local process can
/// take the port. `still_ours` cannot see that while a slow-starting child
/// (the Python reference takes seconds to bind) is still alive: the foreign
/// listener answers `/health` and every step, and they get recorded as the
/// target's. The `/proc` evidence closes the window: the LISTEN inodes of
/// the port ([`listen_inodes_on_port`]) must all sit in the `socket:[...]`
/// fds of the tree ([`tree_socket_inodes`]) — nothing listening means not
/// ours (an inode our tree holds cannot be proven), and any LISTEN inode
/// outside the tree means a foreign listener shares the port.
fn port_is_ours(port: u16, child: &Child) -> bool {
    let listen = listen_inodes_on_port(port);
    if listen.is_empty() {
        return false;
    }
    tree_socket_inodes(child.id()).is_superset(&listen)
}

fn agent(bounds: &Bounds) -> Agent {
    let config = ureq::config::Config::builder()
        .http_status_as_error(false)
        // `max_redirects(0)` (ureq 3.6.0, config.rs): no redirect is ever
        // followed and the 3xx itself is always returned, so a step records
        // the redirect's own status, headers and body.
        .max_redirects(0)
        .timeout_global(Some(bounds.step_deadline))
        .timeout_connect(Some(REQUEST_TIMEOUT))
        .timeout_recv_response(Some(REQUEST_TIMEOUT))
        .timeout_send_body(Some(REQUEST_TIMEOUT))
        .timeout_per_read(Some(REQUEST_TIMEOUT))
        .timeout_per_write(Some(REQUEST_TIMEOUT))
        .build();
    Agent::new_with_config(config)
}

fn free_port() -> Result<u16, String> {
    for _ in 0..100 {
        let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| format!("cannot bind a free port: {e}"))?;
        let port = listener
            .local_addr()
            .map_err(|e| format!("cannot read the local address: {e}"))?
            .port();
        drop(listener);
        if !RESERVED_PORTS.contains(&port) {
            return Ok(port);
        }
    }
    Err("cannot find a free port".to_string())
}

fn spawn(target: &Target, port: u16, server_args: &[String], log_path: &Path) -> Result<Server, String> {
    spawn_with(target, port, server_args, log_path, live::signaled)
}

/// The body of [`spawn`] with the shutdown check behind a seam: production
/// passes `live::signaled`; a test can drive the check without setting the
/// process-wide flag (tests run in parallel threads and other tests spawn).
fn spawn_with(
    target: &Target,
    port: u16,
    server_args: &[String],
    log_path: &Path,
    shutting_down: fn() -> bool,
) -> Result<Server, String> {
    let argv = target::expand(&target.cmd, port, server_args);
    let Some(program) = argv.first() else {
        return Err("target cmd is empty".to_string());
    };
    let log = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(log_path)
        .map_err(|e| format!("cannot create {}: {e}", log_path.display()))?;
    let stdout = log.try_clone().map_err(|e| format!("cannot clone the log file: {e}"))?;
    let stderr = log.try_clone().map_err(|e| format!("cannot clone the log file: {e}"))?;
    let cwd = if target.cwd.is_empty() {
        Path::new(".")
    } else {
        Path::new(&target.cwd)
    };
    let mut command = Command::new(program);
    command
        .args(&argv[1..])
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::from(stdout))
        .stderr(Stdio::from(stderr))
        .process_group(0);
    for (key, value) in &target.env {
        command.env(key, value);
    }
    let child = command.spawn().map_err(|e| format!("cannot start {program}: {e}"))?;
    let mut server = Server {
        child,
        reaped: false,
        slot: None,
    };
    // The child was started with `process_group(0)`, so its pid is its process
    // group id; register that pgid before anyone can wait on the child. If the
    // live table is full the harness refuses to run this server.
    if let Ok(pgid) = i32::try_from(server.child.id()) {
        server.slot = live::register(pgid);
    }
    // The signal guard may have started its TERM/KILL sweeps between our
    // port choice and this registration, so a child spawned now could
    // outlive the sweep. With the `SeqCst` pairing in `live`, either the
    // sweep already sees this slot or the flag is visible here; on the flag,
    // take this child down at once instead of handing it out.
    if shutting_down() {
        eprintln!("cannot start {program}: shutting down");
        stop(&mut server);
        return Err("shutting down".to_string());
    }
    if server.slot.is_none() {
        eprintln!("cannot start {program}: the live process-group table is full; refusing to run this server");
        stop(&mut server);
        return Err("live process-group table is full".to_string());
    }
    Ok(server)
}

/// How long `wait_health` polls for a 200 from `/health` before giving up:
/// [`HEALTH_WAIT`] by default. `FLOWTILLA_CONFORMANCE_HEALTH_WAIT_MS` is a
/// test seam only: it sets the wait in milliseconds so an integration test can
/// watch a never-healthy server time out without waiting a minute. A value
/// that is not a plain number leaves the default in place.
fn health_wait() -> Duration {
    std::env::var("FLOWTILLA_CONFORMANCE_HEALTH_WAIT_MS")
        .ok()
        .and_then(|text| text.parse::<u64>().ok())
        .map_or(HEALTH_WAIT, Duration::from_millis)
}

fn wait_health(agent: &Agent, port: u16, child: &Child, log_path: &Path) -> Result<(), (Value, String)> {
    let url = format!("http://127.0.0.1:{port}/health");
    let wait = health_wait();
    let deadline = Instant::now() + wait;
    loop {
        // Non-reaping check: an exited leader is reported by `leader_exited`
        // but left a zombie so `stop` can still signal its whole group.
        if let Some(exit) = leader_exited(child) {
            return Err((
                json!({"kind": "did_not_start", "exit": exit.code}),
                format!(
                    "server did not start: process exited with code {:?}{}",
                    exit.code,
                    log_tail(log_path)
                ),
            ));
        }
        if let Ok(response) = agent.get(&url).call() {
            if response.status().as_u16() == 200 {
                return Ok(());
            }
        }
        if Instant::now() >= deadline {
            return Err((
                json!({"kind": "did_not_start", "exit": null}),
                format!(
                    "server did not start: no 200 from {url} within {}ms{}",
                    wait.as_millis(),
                    log_tail(log_path)
                ),
            ));
        }
        std::thread::sleep(HEALTH_POLL);
    }
}

fn log_tail(log_path: &Path) -> String {
    let Ok(text) = std::fs::read_to_string(log_path) else {
        return String::new();
    };
    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() {
        return String::new();
    }
    let start = lines.len().saturating_sub(LOG_TAIL_LINES);
    format!(
        "\n--- last {} log lines ---\n{}",
        lines.len() - start,
        lines[start..].join("\n")
    )
}

fn run_steps(agent: &Agent, port: u16, steps: &[Step], bounds: Bounds, id: &str) -> Vec<Value> {
    steps
        .iter()
        .enumerate()
        .map(|(index, step)| run_step(agent, port, step, bounds, id, index))
        .collect()
}

fn run_step(agent: &Agent, port: u16, step: &Step, bounds: Bounds, id: &str, index: usize) -> Value {
    let url = format!("http://127.0.0.1:{port}{}", step.path);
    let body: Option<Vec<u8>> = match (&step.body, &step.raw_body) {
        (Some(value), None) => match serde_json::to_vec(value) {
            Ok(bytes) => Some(bytes),
            Err(e) => {
                eprintln!("{id}: step {index} cannot encode the body: {e}");
                return json!({"error": {"kind": "bad_step"}});
            }
        },
        (None, Some(raw)) => Some(raw.as_bytes().to_vec()),
        (None, None) => None,
        (Some(_), Some(_)) => {
            eprintln!("{id}: step {index} has both body and raw_body");
            return json!({"error": {"kind": "bad_step"}});
        }
    };

    let mut builder = http::Request::builder().method(step.method.as_str()).uri(&url);
    for (name, value) in &step.headers {
        builder = builder.header(name.as_str(), value.as_str());
    }
    let response = match body {
        Some(bytes) => match builder.body(bytes) {
            Ok(request) => agent.run(request),
            Err(e) => {
                eprintln!("{id}: step {index} cannot build the request: {e}");
                return json!({"error": {"kind": "bad_step"}});
            }
        },
        None => match builder.body(()) {
            Ok(request) => agent.run(request),
            Err(e) => {
                eprintln!("{id}: step {index} cannot build the request: {e}");
                return json!({"error": {"kind": "bad_step"}});
            }
        },
    };
    let response = match response {
        Ok(response) => response,
        Err(e @ ureq::Error::Timeout(_)) => {
            eprintln!("{id}: step {index} hit the step deadline: {e}");
            return json!({"error": {"kind": "step_timeout"}});
        }
        Err(e) => {
            eprintln!("{id}: step {index} request failed: {e}");
            return json!({"error": {"kind": "request_failed"}});
        }
    };

    let status = response.status().as_u16();
    let headers = tracked_headers(response.headers());
    let content_type = headers
        .get("content-type")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let text = match response.into_body().with_config().limit(bounds.body_cap).read_to_vec() {
        Ok(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
        Err(e) => {
            eprintln!("{id}: step {index} cannot read the body: {e}");
            let kind = if matches!(e, ureq::Error::Timeout(_)) {
                "step_timeout"
            } else if matches!(e, ureq::Error::BodyExceedsLimit(_)) {
                "body_too_large"
            } else {
                "body_read_failed"
            };
            return json!({
                "status": status,
                "headers": Value::Object(headers),
                "error": {"kind": kind}
            });
        }
    };

    let body_value = if content_type.starts_with("text/event-stream") {
        Value::Array(sse::parse(&text))
    } else if content_type.starts_with("application/json") {
        serde_json::from_str(&text).unwrap_or_else(|_| json!({"text": text}))
    } else {
        json!({"text": text})
    };

    let mut recorded = Map::new();
    recorded.insert("status".to_string(), json!(status));
    if !headers.is_empty() {
        recorded.insert("headers".to_string(), Value::Object(headers));
    }
    recorded.insert("body".to_string(), body_value);
    Value::Object(recorded)
}

fn tracked_headers(headers: &http::HeaderMap) -> Map<String, Value> {
    let mut out = Map::new();
    for name in TRACKED_HEADERS {
        let values: Vec<&http::HeaderValue> = headers.get_all(name).iter().collect();
        if let Some(joined) = join_header_values(&values) {
            out.insert(name.to_string(), json!(joined));
        }
    }
    out
}

fn join_header_values(values: &[&http::HeaderValue]) -> Option<String> {
    if values.is_empty() {
        return None;
    }
    let parts: Vec<String> = values
        .iter()
        .map(|value| value.to_str().unwrap_or("<non-utf8>").to_string())
        .collect();
    Some(parts.join(", "))
}

/// Takes the server's process group down and reaps the child, returning how
/// many signals it sent.
///
/// The invariant of this whole file: the leader is reaped in exactly ONE
/// place, the `child.wait()` at the end of this function. Every other
/// "has it exited?" question — in `wait_health`, in `still_ours`, and in the
/// waits below — is answered by `leader_exited`, the non-reaping `waitid`
/// with `NOWAIT`, so an exited leader stays a zombie until this one wait.
/// A zombie leader keeps its pid — the process group id — allocated, so a
/// group id can never be recycled under a slot that is still registered, and
/// a group signal here can only ever reach survivors of THIS group.
///
/// Hence the group KILL is unconditional: members of the group may outlive
/// the leader (a `sh` wrapper's child, an engine worker) and the leader
/// exiting tells us nothing about them. Once `reaped` is set the group is
/// never signalled again: a repeat `stop`, including the one from `Drop`,
/// sends nothing and returns 0.
fn stop(server: &mut Server) -> i32 {
    if server.reaped {
        return 0;
    }
    // The child was started with `process_group(0)`, so its pid is also the id
    // of its own process group; signalling the group takes the whole tree down.
    // A child pid always fits in an `i32` and is positive, so both conversions
    // below succeed; if they ever did not there is no group to signal and we
    // just fall through to the waits. A group that has already exited is not
    // an error here, so the kill results are only counted, never propagated.
    let mut sent = 0i32;
    if let Some(pgid) = server.pgid() {
        if rustix::process::kill_process_group(pgid, rustix::process::Signal::TERM).is_ok() {
            sent += 1;
        }
    }
    // Let the leader take the TERM itself; the group's stubborn survivors are
    // the KILL's job below, so this wait is only about the leader.
    poll_leader_exited(&server.child, STOP_WAIT);
    // Unconditional group KILL. The zombie leader keeps the pgid valid, so
    // this cannot hit a recycled pgid and reaches exactly this group's members
    // that outlived the leader or ignored the TERM.
    if let Some(pgid) = server.pgid() {
        if rustix::process::kill_process_group(pgid, rustix::process::Signal::KILL).is_ok() {
            sent += 1;
        }
    }
    // Reap here — the one and only reap. `wait` returns at once when the
    // leader already exited; if it is somehow still alive after the KILL
    // (e.g. no pgid could be derived to signal it), bound the wait by
    // polling the non-reaping check before handing `wait` the child.
    if !poll_leader_exited(&server.child, STOP_WAIT) {
        eprintln!("warning: process {} did not exit", server.child.id());
        return sent;
    }
    let _ = server.child.wait();
    mark_reaped(server);
    sent
}

/// Polls the non-reaping [`leader_exited`] until the leader reports exited
/// (it stays a zombie — this never reaps) or the timeout passes.
fn poll_leader_exited(child: &Child, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        if leader_exited(child).is_some() {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(STOP_POLL);
    }
}

/// Mark the child as reaped and release its live-registry slot before
/// returning. Invariant: a slot is released only after its group was sent
/// `KILL` and its leader reaped (both at the end of `stop`), so a registered slot
/// always names a group that is either still alive or a zombie-leader group
/// whose pgid cannot have been recycled.
fn mark_reaped(server: &mut Server) {
    server.reaped = true;
    if let Some(slot) = server.slot.take() {
        live::release(slot);
    }
}

fn write_results(
    out: &Path,
    id: &str,
    value: &Value,
    normalizer: &Normalizer,
    reference: Option<&str>,
) -> Result<(), String> {
    let raw_path = out.join(format!("{id}.raw.json"));
    let normalized_path = out.join(format!("{id}.json"));
    let raw_value = with_reference(value.clone(), reference);
    let raw =
        serde_json::to_string_pretty(&raw_value).map_err(|e| format!("cannot encode {}: {e}", raw_path.display()))?;
    std::fs::write(&raw_path, format!("{raw}\n")).map_err(|e| format!("cannot write {}: {e}", raw_path.display()))?;
    let norm = with_reference(normalizer.normalize(value), reference);
    let text =
        serde_json::to_string_pretty(&norm).map_err(|e| format!("cannot encode {}: {e}", normalized_path.display()))?;
    std::fs::write(&normalized_path, format!("{text}\n"))
        .map_err(|e| format!("cannot write {}: {e}", normalized_path.display()))?;
    Ok(())
}

/// Stamp the `_reference` header key into a result object. A reference is only
/// ever set by `record`; `run` passes `None` and the value stays untouched.
fn with_reference(mut value: Value, reference: Option<&str>) -> Value {
    if let (Some(text), Some(map)) = (reference, value.as_object_mut()) {
        map.insert("_reference".to_string(), json!(text));
    }
    value
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::io::{Read, Write};
    use std::net::TcpStream;

    use super::*;

    fn get_step(path: &str) -> Step {
        Step {
            method: "GET".to_string(),
            path: path.to_string(),
            headers: BTreeMap::new(),
            body: None,
            raw_body: None,
        }
    }

    fn read_request_head(stream: &mut TcpStream) -> std::io::Result<()> {
        let mut head = Vec::new();
        let mut byte = [0u8; 1];
        while !head.ends_with(b"\r\n\r\n") {
            if stream.read(&mut byte)? == 0 {
                return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "client closed"));
            }
            head.push(byte[0]);
            if head.len() > 65536 {
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "head too long"));
            }
        }
        Ok(())
    }

    #[test]
    fn a_step_that_hits_the_deadline_records_step_timeout() -> Result<(), Box<dyn std::error::Error>> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let port = listener.local_addr()?.port();
        let server = std::thread::spawn(move || {
            let Ok((mut stream, _)) = listener.accept() else { return };
            if read_request_head(&mut stream).is_err() {
                return;
            }
            if stream
                .write_all(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n")
                .and_then(|()| stream.flush())
                .is_err()
            {
                return;
            }
            for _ in 0..40 {
                if stream.write_all(b":").and_then(|()| stream.flush()).is_err() {
                    return;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        });
        let bounds = Bounds {
            step_deadline: Duration::from_secs(1),
            body_cap: BODY_CAP,
        };
        let started = Instant::now();
        let recorded = run_step(&agent(&bounds), port, &get_step("/"), bounds, "trickle", 0);
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "the step took {:?}, the deadline did not bound it",
            started.elapsed()
        );
        assert_eq!(recorded["error"]["kind"], json!("step_timeout"));
        assert_eq!(recorded["status"], json!(200));
        assert_eq!(recorded["headers"]["content-type"], json!("text/event-stream"));
        let _ = server.join();
        Ok(())
    }

    #[test]
    fn a_body_over_the_cap_records_body_too_large() -> Result<(), Box<dyn std::error::Error>> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let port = listener.local_addr()?.port();
        let server = std::thread::spawn(move || {
            let Ok((mut stream, _)) = listener.accept() else { return };
            if read_request_head(&mut stream).is_err() {
                return;
            }
            let body = [b'x'; 1025];
            let _ = stream
                .write_all(
                    format!("HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ncontent-length: {}\r\nconnection: close\r\n\r\n", body.len())
                        .as_bytes(),
                )
                .and_then(|()| stream.write_all(&body))
                .and_then(|()| stream.flush());
        });
        let bounds = Bounds {
            step_deadline: Duration::from_secs(30),
            body_cap: 1024,
        };
        let recorded = run_step(&agent(&bounds), port, &get_step("/"), bounds, "cap", 0);
        assert_eq!(recorded["error"]["kind"], json!("body_too_large"));
        assert_eq!(recorded["status"], json!(200));
        let _ = server.join();
        Ok(())
    }

    #[test]
    fn a_refused_step_records_exactly_request_failed() -> Result<(), Box<dyn std::error::Error>> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let port = listener.local_addr()?.port();
        drop(listener);
        let bounds = Bounds {
            step_deadline: Duration::from_secs(10),
            body_cap: BODY_CAP,
        };
        let recorded = run_step(&agent(&bounds), port, &get_step("/"), bounds, "refused", 0);
        assert_eq!(recorded, json!({"error": {"kind": "request_failed"}}));
        Ok(())
    }

    #[test]
    fn a_redirect_is_recorded_as_the_redirect_itself() -> Result<(), Box<dyn std::error::Error>> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let port = listener.local_addr()?.port();
        let server = std::thread::spawn(move || {
            let Ok((mut stream, _)) = listener.accept() else { return };
            if read_request_head(&mut stream).is_err() {
                return;
            }
            let body = "redirecting";
            let _ = stream
                .write_all(
                    format!(
                        "HTTP/1.1 302 Found\r\nlocation: /other\r\ncontent-type: text/plain\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                        body.len()
                    )
                    .as_bytes(),
                )
                .and_then(|()| stream.flush());
        });
        let bounds = Bounds {
            step_deadline: Duration::from_secs(10),
            body_cap: BODY_CAP,
        };
        let recorded = run_step(&agent(&bounds), port, &get_step("/"), bounds, "redirect", 0);
        assert_eq!(
            recorded,
            json!({
                "status": 302,
                "headers": {"content-type": "text/plain", "location": "/other"},
                "body": {"text": "redirecting"},
            }),
            "the 3xx must be recorded as itself, not followed"
        );
        let _ = server.join();
        Ok(())
    }

    /// `/proc/<pid>/stat` field 3 must read `Z`: the non-reaping checks
    /// `still_ours`/`leader_exited` have to leave an exited leader a zombie,
    /// otherwise its pgid could be recycled while its group is signalled.
    fn assert_proc_state_zombie(pid: u32) -> Result<(), Box<dyn std::error::Error>> {
        let stat = std::fs::read_to_string(format!("/proc/{pid}/stat"))?;
        // The comm field is parenthesized and may contain spaces or parens,
        // so the state char follows the last ')'.
        let (_, rest) = stat.rsplit_once(')').ok_or("malformed /proc stat")?;
        let state = rest.trim_start().chars().next().ok_or("no state field")?;
        assert_eq!(state, 'Z', "process {pid} is in state {state}, expected Z");
        Ok(())
    }

    #[test]
    fn still_ours_follows_the_child_process() -> Result<(), Box<dyn std::error::Error>> {
        let exited = Command::new("sh").arg("-c").arg("exit 0").spawn()?;
        let deadline = Instant::now() + Duration::from_secs(5);
        while still_ours(&exited) {
            if Instant::now() >= deadline {
                return Err("the sh child never exited".into());
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(!still_ours(&exited));
        // The check answered without reaping: the leader is still a zombie.
        assert_proc_state_zombie(exited.id())?;

        let mut sleeping = Command::new("sleep").arg("5").spawn()?;
        assert!(still_ours(&sleeping));
        sleeping.kill()?;
        sleeping.wait()?;
        Ok(())
    }

    #[test]
    fn steps_are_kept_only_while_the_child_lived_through_them() {
        assert!(steps_are_ours(true, true));
        assert!(
            !steps_are_ours(true, false),
            "a child gone by the end of the steps must void them (the port may have belonged to a foreign server)"
        );
        assert!(!steps_are_ours(false, true));
        assert!(!steps_are_ours(false, false));
    }

    /// Binds `127.0.0.1:0` and KEEPS the listener, skipping the reserved
    /// ports; the caller holds the LISTEN socket for as long as it needs it.
    fn held_free_listener() -> Result<TcpListener, String> {
        for _ in 0..100 {
            let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| format!("cannot bind a free port: {e}"))?;
            let port = listener
                .local_addr()
                .map_err(|e| format!("cannot read the local address: {e}"))?
                .port();
            if !RESERVED_PORTS.contains(&port) {
                return Ok(listener);
            }
        }
        Err("cannot find a free port".to_string())
    }

    #[test]
    fn a_foreign_listener_on_the_port_is_not_ours() -> Result<(), Box<dyn std::error::Error>> {
        // The `free_port` TOCTOU in the flesh: the test process holds the
        // LISTEN socket on the port (the "foreign server" that would answer
        // /health and every step) while the child is a live `sleep` that
        // never binds. `still_ours` says true here, so only the port
        // ownership check can tell the answers on the port are not the
        // target's.
        let listener = held_free_listener()?;
        let port = listener.local_addr()?.port();
        let mut child = Command::new("sleep").arg("30").spawn()?;
        let ours = port_is_ours(port, &child);
        child.kill()?;
        child.wait()?;
        assert!(
            !ours,
            "the LISTEN socket on port {port} is held by the test process, not by the child's tree"
        );
        Ok(())
    }

    /// python3 is a test dependency: the listening child is stdlib
    /// `http.server`, so a missing python3 fails with its install hint —
    /// never a skip.
    fn require_python3() {
        let answers = Command::new("python3")
            .args(["-c", "import http.server"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|status| status.success());
        assert!(
            answers,
            "python3 is missing: install it (apt install python3 / dnf install python3) - \
             the conformance tests run a stdlib fake server as their target and never skip"
        );
    }

    #[test]
    fn a_child_that_really_listens_owns_the_port() -> Result<(), Box<dyn std::error::Error>> {
        // Positive counterpart in the shape of the real flow: the port is
        // released first and the child binds it only after a moment
        // (`python3 -m http.server`, like the slow Python reference), so the
        // check must report the port as ours once the child holds it.
        require_python3();
        let port = free_port()?;
        let mut child = Command::new("python3")
            .args(["-m", "http.server", &port.to_string(), "--bind", "127.0.0.1"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?;
        let ours = {
            let deadline = Instant::now() + Duration::from_secs(15);
            loop {
                if port_is_ours(port, &child) {
                    break true;
                }
                if leader_exited(&child).is_some() {
                    break false;
                }
                if Instant::now() >= deadline {
                    break false;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        };
        let _ = child.kill();
        let _ = child.wait();
        assert!(
            ours,
            "the child bound 127.0.0.1:{port} yet the port was not reported as ours"
        );
        Ok(())
    }

    #[test]
    fn stop_kills_a_group_member_that_outlived_the_leader() -> Result<(), Box<dyn std::error::Error>> {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../logs/tmp")
            .join(format!("runner-test-{}-stop-member", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let member_file = dir.join("member.pid");
        let _ = std::fs::remove_file(&member_file);
        // The leader `sh` ignores TERM (the trap is inherited as SIG_IGN by
        // the backgrounded member too) and exits on its own after ~1 s; the
        // member survives the TERM and may only be taken down by the
        // unconditional group KILL in `stop`.
        let child = Command::new("sh")
            .arg("-c")
            .arg(format!(
                "trap '' TERM; sleep 300 & echo $! > {}; exec sleep 1",
                member_file.display()
            ))
            .process_group(0)
            .spawn()?;
        let member = {
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                if let Ok(text) = std::fs::read_to_string(&member_file) {
                    if let Ok(pid) = text.trim().parse::<i32>() {
                        break pid;
                    }
                }
                if Instant::now() >= deadline {
                    return Err("the target never wrote its member pid file".into());
                }
                std::thread::sleep(Duration::from_millis(20));
            }
        };
        let mut server = Server {
            child,
            reaped: false,
            slot: None,
        };
        let sent = stop(&mut server);
        assert!(sent >= 2, "stop sent {sent} signals, expected TERM and KILL");
        assert!(server.reaped, "stop must reap the exited leader");

        let proc_path = format!("/proc/{member}");
        let gone = Instant::now() + Duration::from_secs(2);
        while std::path::Path::new(&proc_path).exists() {
            if Instant::now() >= gone {
                let _ = Command::new("kill").args(["-KILL", &member.to_string()]).status();
                return Err(format!("member process {member} survived the stop").into());
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        Ok(())
    }

    #[test]
    fn stop_on_an_exited_leader_still_kills_the_group_and_reaps() -> Result<(), Box<dyn std::error::Error>> {
        let child = Command::new("sh").arg("-c").arg("exit 0").process_group(0).spawn()?;
        let pid = child.id();
        let mut server = Server {
            child,
            reaped: false,
            slot: None,
        };
        // Let the leader exit; `leader_exited` may observe it but must not
        // reap it.
        let deadline = Instant::now() + Duration::from_secs(5);
        let exit = loop {
            if let Some(exit) = leader_exited(&server.child) {
                break exit;
            }
            if Instant::now() >= deadline {
                return Err("the sh leader never exited".into());
            }
            std::thread::sleep(Duration::from_millis(20));
        };
        assert_eq!(exit.code, Some(0), "unexpected exit code from leader_exited");
        assert_proc_state_zombie(pid)?;

        let sent = stop(&mut server);
        assert!(
            sent >= 2,
            "stop sent {sent} signals, expected TERM and KILL even for an exited leader"
        );
        assert!(server.reaped, "stop must reap an already exited leader");
        assert_eq!(stop(&mut server), 0, "a stop after the reap sends nothing");
        Ok(())
    }

    #[test]
    fn clean_stale_removes_the_previous_result_files_of_one_scenario() -> Result<(), Box<dyn std::error::Error>> {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../logs/tmp")
            .join(format!("runner-test-{}-clean-stale", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join("001-models.json"), "stale")?;
        std::fs::write(dir.join("001-models.raw.json"), "stale")?;
        std::fs::write(dir.join("001-models.server.log"), "stale")?;
        std::fs::write(dir.join("002-other.json"), "keep")?;

        clean_stale(&dir, "001-models")?;
        assert!(!dir.join("001-models.json").exists());
        assert!(!dir.join("001-models.raw.json").exists());
        assert!(!dir.join("001-models.server.log").exists());
        assert!(dir.join("002-other.json").exists());
        clean_stale(&dir, "001-models")?;
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn spawn_with_shutting_down_stops_the_child_at_once() -> Result<(), Box<dyn std::error::Error>> {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../logs/tmp")
            .join(format!("runner-test-{}-spawn-shutdown", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let pid_file = dir.join("spawn.pid");
        let _ = std::fs::remove_file(&pid_file);
        let target = Target {
            cmd: vec![
                "sh".to_string(),
                "-c".to_string(),
                format!("echo $$ > {}; sleep 30", pid_file.display()),
            ],
            cwd: dir.display().to_string(),
            env: BTreeMap::new(),
        };
        let port = free_port()?;
        // Always reports "shutting down"; it waits first so the child has
        // written its pid file, which is what proves the stop below really
        // took it down.
        let shutting_down = || {
            std::thread::sleep(Duration::from_millis(300));
            true
        };
        let result = spawn_with(&target, port, &[], &dir.join("spawn.log"), shutting_down);
        let Err(err) = result else {
            return Err("spawn_with must return Err once shutdown starts".into());
        };
        assert_eq!(err, "shutting down");

        let read_pid = |deadline: Instant| -> Result<i32, Box<dyn std::error::Error>> {
            loop {
                if let Ok(text) = std::fs::read_to_string(&pid_file) {
                    if let Ok(pid) = text.trim().parse::<i32>() {
                        return Ok(pid);
                    }
                }
                if Instant::now() >= deadline {
                    return Err("the target never wrote its pid file".into());
                }
                std::thread::sleep(Duration::from_millis(20));
            }
        };
        let pid = read_pid(Instant::now() + Duration::from_secs(5))?;
        let proc_path = format!("/proc/{pid}");
        let gone = Instant::now() + Duration::from_secs(2);
        while std::path::Path::new(&proc_path).exists() {
            if Instant::now() >= gone {
                let _ = std::process::Command::new("kill")
                    .args(["-KILL", &pid.to_string()])
                    .status();
                return Err(format!("process {pid} survived the shutdown stop").into());
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        Ok(())
    }

    #[test]
    fn a_run_cut_short_before_any_scenario_never_reports_success() -> Result<(), Box<dyn std::error::Error>> {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../logs/tmp")
            .join(format!("runner-test-{}-cut-short", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let scenarios_dir = dir.join("scenarios");
        std::fs::create_dir_all(&scenarios_dir)?;
        std::fs::write(
            scenarios_dir.join("001-a.json"),
            r#"{"name": "001-a", "steps": [{"method": "GET", "path": "/x"}]}"#,
        )?;
        std::fs::write(
            scenarios_dir.join("002-b.json"),
            r#"{"name": "002-b", "steps": [{"method": "GET", "path": "/x"}]}"#,
        )?;
        let targets = dir.join("targets.json");
        std::fs::write(
            &targets,
            r#"{"crasher": {"cmd": ["sh", "-c", "exit 3"], "cwd": ".", "env": {}}}"#,
        )?;
        let normalize = dir.join("normalize.json");
        std::fs::write(&normalize, r#"{"id_patterns": [], "mask_keys": []}"#)?;
        let out = dir.join("out");
        let opts = Options {
            target: "crasher".to_string(),
            out: out.clone(),
            scenarios_dir,
            targets,
            normalize,
            only: Vec::new(),
            reference: None,
        };
        // The seam always reports "shutting down": the run starts no scenario
        // at all, so every selected scenario is a scenario that did not pass.
        let code = run_with_shutdown_check(&opts, || true)?;
        assert_eq!(code, 1, "a run that started no scenario must not report success");
        assert!(!out.join("001-a.json").exists(), "no scenario was run");
        assert!(!out.join("002-b.json").exists(), "no scenario was run");
        // Without the signal the same run finishes both (both crash, still 1,
        // but the results are written — the seam alone cut the first run short).
        let code = run_with_shutdown_check(&opts, || false)?;
        assert_eq!(code, 1);
        assert!(out.join("001-a.json").exists());
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn dropping_an_unstopped_server_takes_the_group_down() -> Result<(), Box<dyn std::error::Error>> {
        let child = Command::new("sleep").arg("30").process_group(0).spawn()?;
        let pid = child.id();
        let proc_path = format!("/proc/{pid}");
        assert!(
            std::path::Path::new(&proc_path).exists(),
            "the sleep child never started"
        );
        let server = Server {
            child,
            reaped: false,
            slot: None,
        };
        drop(server);
        let leaked = std::path::Path::new(&proc_path).exists();
        if leaked {
            let _ = Command::new("kill").args(["-KILL", &pid.to_string()]).status();
        }
        assert!(!leaked, "process {pid} outlived the guard drop");
        Ok(())
    }

    #[test]
    fn stop_after_the_reap_sends_no_more_signals() -> Result<(), Box<dyn std::error::Error>> {
        let child = Command::new("sleep").arg("30").process_group(0).spawn()?;
        let mut server = Server {
            child,
            reaped: false,
            slot: None,
        };
        let first = stop(&mut server);
        assert!(first >= 1, "the first stop sent {first} signals, expected at least one");
        assert!(server.reaped, "stop should mark the child as reaped");
        let second = stop(&mut server);
        assert_eq!(second, 0, "a second stop must not signal a reaped group again");
        Ok(())
    }

    #[test]
    fn tracked_headers_join_values_in_order_and_mark_non_utf8() -> Result<(), Box<dyn std::error::Error>> {
        let a = http::HeaderValue::from_str("a")?;
        let b = http::HeaderValue::from_str("b")?;
        assert_eq!(join_header_values(&[&a, &b]), Some("a, b".to_string()));
        let bad = http::HeaderValue::from_bytes(&[0xff])?;
        assert_eq!(join_header_values(&[&bad]), Some("<non-utf8>".to_string()));
        assert_eq!(join_header_values(&[]), None);

        let mut map = http::HeaderMap::new();
        map.append("content-type", http::HeaderValue::from_str("a")?);
        map.append("content-type", http::HeaderValue::from_str("b")?);
        map.append("allow", http::HeaderValue::from_bytes(&[0xff])?);
        let out = tracked_headers(&map);
        assert_eq!(out.get("content-type"), Some(&json!("a, b")));
        assert_eq!(out.get("allow"), Some(&json!("<non-utf8>")));
        assert!(out.get("retry-after").is_none());
        assert!(tracked_headers(&http::HeaderMap::new()).is_empty());
        Ok(())
    }
}
