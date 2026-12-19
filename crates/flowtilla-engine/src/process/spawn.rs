//! The spawn: the adapters build the argv; the supervisor runs it - a new
//! process group, the parent-death signal, `CUDA_VISIBLE_DEVICES` from the
//! cards in CUDA order, stdout+stderr to the per-replica log file - unless
//! [`SpawnRequest::stdout`] asks for a piped stdout, which the caller reads
//! while stderr still goes to the log.
//!
//! Python: `ProcessEngine.__init__` (`serve/engine/process.py` L297-366:
//! the log rotated at start (L336-337) and opened append (L338),
//! `CUDA_VISIBLE_DEVICES` read from the spawn env (L343-344), the child
//! through `lifeline.popen` with the caller's env (L352-354)), and
//! `lifeline.popen` / `_child_setup` (`serve/engine/lifeline.py` L71-82,
//! L126-134: the child's own process group and `PR_SET_PDEATHSIG`, every
//! start made from one long-lived anchor thread).
//!
//! The Rust differs from the Python in two named places:
//! - the parent-death signal is the `setpriv --pdeathsig TERM --` prefix in
//!   front of the argv (plan §6 P1) instead of a pre-exec function; when
//!   `setpriv` is missing, the child spawns without it and the handle
//!   carries one warning - the start never fails for it (plan §6 P1);
//! - the process group is std's `CommandExt::process_group(0)`: the child
//!   gets its own group, so a terminal Ctrl+C reaches the server only
//!   (`docs/design.md` §5.1 "Process guard").
//!
//! The anchor thread is the supervisor's own, not the adapter's: every
//! `Command::spawn` runs on one thread that lives as long as the process
//! ([`SPAWN_ANCHOR`]), because `PR_SET_PDEATHSIG` is armed per *thread* and
//! fires when the thread that forked exits, not when the process does
//! (`man prctl`; review B2). `docs/design.md` §5.1 "Process guard" says the
//! same of the Python: "the Python forks from a long-lived anchor thread
//! because PDEATHSIG fires on the *thread's* exit, and tokio's blocking
//! threads come and go, so the spawn must happen on one dedicated long-lived
//! thread here too." Callers never fork anywhere else.
//!
//! The env the child gets is the parent's plus the caller's words plus
//! `CUDA_VISIBLE_DEVICES` when cards are chosen (`docs/design.md` §5.1:
//! "the parent's, plus `CUDA_DEVICE_ORDER=PCI_BUS_ID` and
//! `CUDA_VISIBLE_DEVICES=<cards>` when cards are chosen"): the supervisor
//! sets only the latter, from `cuda_order` - the caller maps the card
//! numbering first, since the supervisor reads no hardware (plan §3).
//! `CUDA_DEVICE_ORDER` rides in the caller's `env` when an engine needs it
//! (the Python's vision sidecar sets it, `serve/engine/vision.py:814`).
//! A request that sets `CUDA_VISIBLE_DEVICES` in its `env` *and* names cards
//! is refused rather than resolved by precedence (review B13): two answers
//! to one question, and the silent winner is the one nobody looked at.

use std::ffi::OsString;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, ExitStatus, Stdio};
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use rustix::fd::OwnedFd;
use rustix::io::Errno;
use rustix::process::{waitid, Pid, Signal, WaitId, WaitIdOptions};

use crate::process::tree;
use crate::process::{deadline, logs, registry, signal};

/// How long a bounded wait checks the child between polls: every wait has a
/// bound (plan §7.5), and a poll every 25 ms keeps them without a thread.
const WAIT_POLL: Duration = Duration::from_millis(25);

/// How often the pid snapshot is refreshed while the leader runs (review
/// R3, R4). [`Supervised::reap`] is the liveness poll and runs every
/// [`WAIT_POLL`]; a tree read every poll would be a /proc walk every 25 ms,
/// and a snapshot that is stale misses a worker forked a moment ago.
const TREE_REFRESH: Duration = Duration::from_millis(250);

/// How long the QUIT rung's write may block before the ladder gives up on it
/// and falls to TERM (review B6).
///
/// A pipe that already holds more than its buffer unread never becomes
/// writable, so an unbounded `write_all` keeps the ladder from ever reaching
/// TERM: a wedged engine holding a large prompt body would hold the card for
/// as long as the write blocks. Five seconds is long enough for an engine
/// that is merely busy and short enough that the rung cannot stall a stop.
const QUIT_WRITE: Duration = Duration::from_secs(5);

/// How long a dropped handle waits for its KILL to reap the child (review
/// B7). KILL is immediate unless the kernel cannot run the process at all
/// (uninterruptible I/O), and a `Drop` that never answers would hang
/// whichever thread dropped the handle.
const DROP_REAP: Duration = Duration::from_secs(1);

/// The env name the cards become, and the one a request must not carry
/// alongside them (review B13).
const CUDA_VISIBLE_DEVICES: &str = "CUDA_VISIBLE_DEVICES";

/// The one warning of a start without `setpriv` (plan §6 P1: "if `setpriv`
/// is missing, spawn without it and log one warning - never fail the start
/// for it").
pub const NO_PDEATHSIG_WARNING: &str = "setpriv is not on the PATH: the engine spawns without the \
     parent-death signal, so it will not be ended automatically if the router dies";

/// What the spawn needs from the caller: the argv (the adapter builds it -
/// plan §6 P1: "the adapters build argv; the supervisor runs it"), the
/// environment to add, the cards in CUDA order and the log's home.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpawnRequest {
    /// The argv to run: `argv[0]` is the program, the rest its arguments.
    pub argv: Vec<String>,
    /// Environment variables to add to (or override in) the parent's: the
    /// supervisor adds `CUDA_VISIBLE_DEVICES` on top (plan §6 P1: "plus the
    /// caller's env"). The Python passes the caller's env through as given
    /// (`process.py` L354).
    ///
    /// `PATH` here is the PATH the child is spawned with, so it is also the
    /// PATH [`setpriv_path`] resolves against (review B13). `CUDA_VISIBLE_DEVICES`
    /// is refused when `cuda_order` names cards too (review B13).
    pub env: Vec<(String, String)>,
    /// The CUDA indices the cards map to, in the cards' order:
    /// [`LaunchSpec::card_index`](crate::backend::LaunchSpec::card_index)
    /// says which numbering `cards` uses, and an Nvml-numbered launch comes
    /// with the caller's mapping - the supervisor reads no hardware (plan
    /// §3, §6 P1). Empty: no `CUDA_VISIBLE_DEVICES`, the engine chooses
    /// (`docs/design.md` §5.1: "when cards are chosen").
    pub cuda_order: Vec<u32>,
    /// The directory the per-replica log file goes under, created when it
    /// is missing; the file is `<log_dir>/<log_name>.log` (plan §6 P1: "a
    /// per-replica log file under a caller-given dir").
    pub log_dir: PathBuf,
    /// The replica's name: the log file's stem.
    pub log_name: String,
    /// Whether the child gets a stdin the caller can write: Basalt's engine
    /// reads commands on it (`docs/design.md` §5.2), the generic HTTP child
    /// has none (plan §6 P1).
    pub stdin: Stdin,
    /// Whether the child's stdout is the log (the default, every adapter
    /// today) or a pipe the caller reads through
    /// [`Supervised::take_stdout`]; stderr goes to the log either way
    /// (`process.py` L353-355, where Basalt's stdout is `PIPE`).
    pub stdout: Stdout,
    /// The working directory the child starts in, `None` = inherit the
    /// router's (plan §6 P1 spawned without one; Maya runs `python maya.py`
    /// from its checkout, so its profile names the directory —
    /// `docs/design.md` §5.6, the config profile's `cwd`). A directory that
    /// does not exist is refused by [`spawn`] before the fork, as its own
    /// io error naming the path.
    pub cwd: Option<PathBuf>,
}

impl SpawnRequest {
    /// A request for `argv` logging to `<log_dir>/<log_name>.log`, no extra
    /// env, no cards and a null stdin: the generic HTTP child's shape.
    #[must_use]
    pub fn new(argv: Vec<String>, log_dir: PathBuf, log_name: impl Into<String>) -> Self {
        Self {
            argv,
            env: Vec::new(),
            cuda_order: Vec::new(),
            log_dir,
            log_name: log_name.into(),
            stdin: Stdin::Null,
            stdout: Stdout::default(),
            cwd: None,
        }
    }
}

/// The child's stdin: piped for an engine that reads commands, null for one
/// that does not.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Stdin {
    /// The child's stdin is a pipe the caller holds
    /// ([`Supervised::stdin_mut`]); the stop ladder's QUIT rung writes
    /// `QUIT\n` and closes it (`process.py` L2201-2203).
    Piped,
    /// The child's stdin is the null device: nothing to write, the QUIT
    /// rung has nothing to do.
    #[default]
    Null,
}

/// The child's stdout: to the log (the default, every adapter today) or a
/// pipe the caller reads (Basalt speaks its protocol on stdout,
/// `process.py` L353-355); stderr goes to the log either way.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Stdout {
    /// The child's stdout is the log file, exactly as today.
    #[default]
    Log,
    /// The child's stdout is a pipe the caller reads through
    /// [`Supervised::take_stdout`]; stderr still goes to the log.
    Piped,
}

/// One spawn request: the `Command` to run and the channel its `Child` comes
/// back on.
struct SpawnJob {
    command: Command,
    reply: Sender<io::Result<Child>>,
}

/// The anchor's request channel, or the error of the thread that never
/// started. Held for the whole process, so the anchor's receive loop never
/// ends and its thread never exits (review B2).
static SPAWN_ANCHOR: OnceLock<Result<Sender<SpawnJob>, io::Error>> = OnceLock::new();

/// The argv with the parent-death-signal prefix: `setpriv --pdeathsig TERM
/// --` in front of the launch (util-linux; plan §6 P1). `setpriv` execs the
/// program in its own place, so the child's pid is the program's, and the
/// group and the log are the program's too.
#[must_use]
pub fn pdeathsig_argv(argv: &[String]) -> Vec<String> {
    prefixed(Path::new("setpriv"), argv)
}

/// [`pdeathsig_argv`] with `setpriv` at `program`: the launch argv with the
/// parent-death-signal prefix, for a program [`setpriv_path`] resolved once
/// against the PATH the child is spawned with (review B13).
#[must_use]
pub fn pdeathsig_argv_with(program: &Path, argv: &[String]) -> Vec<String> {
    prefixed(program, argv)
}

/// `setpriv --pdeathsig TERM --` in front of `argv`, `setpriv` at `program`.
fn prefixed(program: &Path, argv: &[String]) -> Vec<String> {
    let mut full = Vec::with_capacity(argv.len() + 4);
    full.push(program.to_string_lossy().into_owned());
    full.push("--pdeathsig".to_string());
    full.push("TERM".to_string());
    full.push("--".to_string());
    full.extend(argv.iter().cloned());
    full
}

/// True when `setpriv` is on the PATH the parent spawns with: the check
/// [`setpriv_path`] makes with no caller env of its own.
#[must_use]
pub fn setpriv_available() -> bool {
    setpriv_path(&[]).is_some()
}

/// `setpriv` resolved to a path the child can exec without a PATH of its own.
///
/// Review B13: the check read the router's PATH while `Command::new` resolves
/// a program that carries no slash against the *child's* PATH, so a request
/// whose `env` sets a PATH without `/usr/bin` failed the start with "setpriv:
/// not found" instead of falling back to the bare argv. The lookup and the
/// exec now read one PATH - `env`'s `PATH` when the caller sets one, the
/// parent's otherwise - and the answer is absolute, so neither a relative
/// PATH entry nor a cwd the child does not have can break it.
///
/// `None` when `setpriv` is not there: the start then runs the bare argv and
/// carries [`NO_PDEATHSIG_WARNING`] (plan §6 P1: "if `setpriv` is missing,
/// spawn without it and log one warning - never fail the start for it").
///
/// The check reads the file's mode bits and runs nothing: the supervisor
/// decides before it spawns.
#[must_use]
pub fn setpriv_path(env: &[(String, String)]) -> Option<PathBuf> {
    let paths = effective_path(env)?;
    std::env::split_paths(&paths)
        .map(|dir| absolute_dir(&dir).join("setpriv"))
        .find(|candidate| is_executable_file(candidate))
}

/// The start's argv and warnings: the [`pdeathsig_argv`] prefix when
/// `setpriv` is present, the bare argv with one warning when it is not
/// (plan §6 P1: "if `setpriv` is missing, spawn without it and log one
/// warning - never fail the start for it").
#[must_use]
pub fn start_argv(argv: &[String], setpriv: bool) -> (Vec<String>, Vec<String>) {
    start_argv_with(argv, setpriv.then_some(Path::new("setpriv")))
}

/// [`start_argv`] with `setpriv` at `program`, resolved by
/// [`setpriv_path`] rather than looked up on the PATH at exec time.
#[must_use]
pub fn start_argv_with(argv: &[String], program: Option<&Path>) -> (Vec<String>, Vec<String>) {
    match program {
        Some(program) => (prefixed(program, argv), Vec::new()),
        None => (argv.to_vec(), vec![NO_PDEATHSIG_WARNING.to_string()]),
    }
}

/// Runs the launch (plan §6 P1): the log rotated at start, the child in a
/// new process group with the parent-death signal, `CUDA_VISIBLE_DEVICES`
/// from `cuda_order`, stdout+stderr to `<log_dir>/<log_name>.log`.
///
/// The fork itself runs on the anchor thread ([`SPAWN_ANCHOR`]), never on the
/// caller's: `spawn` blocks, so an adapter reaches it through
/// `tokio::task::spawn_blocking`, whose pool threads retire after about 10 s
/// idle, and `PR_SET_PDEATHSIG` would then end the engine with the thread
/// (review B2; `docs/design.md` §5.1 "Process guard").
///
/// Python: `ProcessEngine.__init__`'s spawn half (`process.py` L336-366).
///
/// # Errors
/// An empty argv, `cuda_order` and the request's `env` both answering
/// `CUDA_VISIBLE_DEVICES`, the log directory or file refused, the anchor
/// thread unavailable, or the child could not be started (the Python's
/// `EngineStartError`, `process.py` L357-365).
pub fn spawn(req: &SpawnRequest) -> io::Result<Supervised> {
    if req.argv.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "the argv is empty: nothing to run",
        ));
    }
    if let Some(cwd) = &req.cwd {
        // Checked BEFORE the fork: a missing directory is this spawn's own io
        // error naming the path (a `Command::current_dir` that fails surfaces
        // as an error from `spawn()` too, but with the failing syscall's
        // words, not the path the caller should have fixed). A path that IS
        // there but is no directory (a file passed for Maya's checkout) is
        // refused as `NotADirectory`, so the two mistakes read differently.
        if !cwd.is_dir() {
            let (kind, note) = if cwd.exists() {
                (io::ErrorKind::NotADirectory, "is not a directory")
            } else {
                (io::ErrorKind::NotFound, "does not exist")
            };
            return Err(io::Error::new(
                kind,
                format!("the child's working directory {} {note}", cwd.display()),
            ));
        }
    }
    // Review B13: one question, one answer. The supervisor sets
    // `CUDA_VISIBLE_DEVICES` from the cards; a request that also carries it
    // in its `env` is refused instead of having one silently win.
    if !req.cuda_order.is_empty() && req.env.iter().any(|(key, _)| key == CUDA_VISIBLE_DEVICES) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "the request names cards and sets CUDA_VISIBLE_DEVICES in its env: the supervisor \
             sets it from the cards, so the request must leave it out",
        ));
    }
    fs::create_dir_all(&req.log_dir)?;
    let log_path = req.log_dir.join(format!("{}.log", req.log_name));
    logs::rotate_at_start(&log_path)?;
    // The Python opens the log append after rotating it (process.py
    // L336-338); the child's stdout and stderr both land there. The append
    // is what makes [`logs::rotate_running`] safe while the child holds the
    // file: its next write lands at the end of whatever is left.
    let log = OpenOptions::new().create(true).append(true).open(&log_path)?;

    let (argv, warnings) = start_argv_with(&req.argv, setpriv_path(&req.env).as_deref());
    let marker = crate::process::reaper::next_engine_marker();
    let mut command = Command::new(&argv[0]);
    command.args(&argv[1..]);
    if let Some(cwd) = &req.cwd {
        // Existence was checked above; this is where it reaches the child.
        command.current_dir(cwd);
    }
    for (key, value) in &req.env {
        command.env(key, value);
    }
    if !req.cuda_order.is_empty() {
        // The cards in CUDA order, comma-joined: the value the engine's
        // CUDA runtime reads (process.py L343-344 reads it back the same
        // way).
        let visible = req.cuda_order.iter().map(u32::to_string).collect::<Vec<_>>().join(",");
        command.env(CUDA_VISIBLE_DEVICES, visible);
    }
    command
        .stdin(match req.stdin {
            Stdin::Piped => Stdio::piped(),
            Stdin::Null => Stdio::null(),
        })
        // The log default dups the log into stdout and stderr: the two dups
        // share one open file description, so the child's stdout and stderr
        // interleave in the log as one writer would. The piped stdout takes
        // nothing from the log - stderr still lands there, and the caller
        // reads the pipe through [`Supervised::take_stdout`].
        .stdout(match req.stdout {
            Stdout::Log => Stdio::from(log.try_clone()?),
            Stdout::Piped => Stdio::piped(),
        })
        .stderr(Stdio::from(log))
        // The engine instance's tree marker (`process::reaper`): inherited by
        // every descendant, so the orphan sweep reaps this tree and nothing else.
        .env(crate::process::reaper::ENGINE_MARKER_VAR, &marker)
        // The child's own process group (docs/design.md §5.1): the stop
        // ladder signals the group, and a terminal Ctrl+C reaches the
        // server only.
        .process_group(0);

    let mut child = spawn_on_anchor(command)?;
    let pid = child.id();
    let stdin = child.stdin.take();
    // The piped stdout when [`SpawnRequest::stdout`] asked for one; `None`
    // when the stdout went to the log, whose descriptor the child holds.
    let stdout = child.stdout.take();
    // The descriptor pinned to the leader, opened while it is certainly alive
    // (review R3): from here on the ladder can signal the leader without
    // trusting its number. A kernel that refuses `pidfd_open` leaves it
    // `None`, and the ladder then signals the leader by pid only while it is
    // unreaped.
    let leader = signal::open(pid).ok();
    // The pid tree as it stands now, the seed of the snapshot the ladder and
    // [`Drop`](Supervised::drop) signal (review R3, R4). The engine forks its
    // workers a moment after it starts, so [`Supervised::refresh_tree`] and
    // the throttled [`Supervised::observe`] fill this in.
    let members = tree::read_members(pid).unwrap_or_default();
    // LC5-F1, rule 2 (integrator decision 2026-12-10): the registry takes the
    // engine BEFORE `spawn` returns to its caller - a dup of the leader pin
    // and the member snapshot - so the forced stop and `KillTree` act on
    // exactly the engines the supervisor spawned. Rule 4: an engine that
    // registers after a `kill_all` began is SIGKILLed at registration and the
    // registration answers so; the spawn then reaps the child it already
    // ended within a bound and answers the stopping error.
    let registry_pin = signal::open(pid).ok();
    // The fallback's record of engine leaders (review round 3): taken while
    // the child is certainly unreaped, dropped by the reap that frees it.
    registry::record_leader(pid);
    // The leader's "reaped" flag, shared with its registry entry: every reap
    // of this leader sets it under the reap/kill gate
    // ([`registry::gated_reap`], review M1), so the registry never signals
    // the leader's number or group after the reap.
    let gate_reaped: registry::Reaped = Arc::new(AtomicBool::new(false));
    if registry::register(pid, registry_pin, members.clone(), Arc::clone(&gate_reaped)).is_err() {
        let until = deadline(Instant::now(), DROP_REAP);
        loop {
            match registry::gated_reap(pid, &gate_reaped, || child.try_wait()) {
                Ok(Some(_)) | Err(_) => break,
                Ok(None) => {}
            }
            if Instant::now() >= until {
                break;
            }
            std::thread::sleep(WAIT_POLL);
        }
        return Err(io::Error::other(format!(
            "the server is stopping: the engine {pid} registered after the forced kill \
             began and was ended at registration"
        )));
    }
    Ok(Supervised {
        pid,
        marker,
        child,
        stdin,
        stdout,
        log_path,
        warnings,
        reaped: None,
        gate_reaped,
        group_killed_on_exit: false,
        leader,
        members,
        observed: None,
    })
}

/// The anchor's loop: every job's `Command` is spawned here, on the one
/// thread that lives as long as the process, and its `Child` goes back over
/// the job's reply channel. The loop ends only when every sender is gone,
/// and the one sender lives in [`SPAWN_ANCHOR`], so it does not end.
fn anchor(jobs: Receiver<SpawnJob>) {
    for mut job in jobs {
        let _ = job.reply.send(job.command.spawn());
    }
}

/// Starts the anchor: one named thread, blocked on its request channel for
/// the lifetime of the process.
fn start_anchor() -> Result<Sender<SpawnJob>, io::Error> {
    let (sender, jobs) = mpsc::channel::<SpawnJob>();
    std::thread::Builder::new()
        .name("flowtilla-spawn".to_string())
        .spawn(move || anchor(jobs))
        .map_err(|e| io::Error::other(format!("the spawn anchor thread could not start: {e}")))?;
    Ok(sender)
}

/// The anchor's request channel, starting the anchor thread on first use.
///
/// # Errors
/// The anchor thread could not be started. The answer is cached with the
/// channel: a process that cannot start one thread cannot start engines
/// either, and every later spawn answers the same.
fn spawn_anchor() -> io::Result<&'static Sender<SpawnJob>> {
    SPAWN_ANCHOR
        .get_or_init(start_anchor)
        .as_ref()
        .map_err(|e| io::Error::other(e.to_string()))
}

/// The launch on the anchor thread: the `Command` crosses to the one thread
/// that lives as long as the process, is spawned there, and the `Child`
/// crosses back (review B2). Forking anywhere else would arm
/// `PR_SET_PDEATHSIG` on that thread, and the engine would end with it.
///
/// # Errors
/// The anchor thread could not be started or is gone, or the anchor could
/// not run the `Command` (the Python's `EngineStartError`, `process.py`
/// L357-365).
fn spawn_on_anchor(command: Command) -> io::Result<Child> {
    let (reply, answered) = mpsc::channel();
    spawn_anchor()?
        .send(SpawnJob { command, reply })
        .map_err(|e| io::Error::other(format!("the spawn anchor is gone: {e}")))?;
    answered
        .recv()
        .map_err(|e| io::Error::other(format!("the spawn anchor answered nothing: {e}")))?
        .map_err(|e| io::Error::other(format!("the engine could not be started: {e}")))
}

/// The running engine: the pid, the child, its stdin (when piped), its
/// stdout pipe (when piped), the log file's path and the warnings of the
/// start.
///
/// The handle owns the child until it is reaped: the adapter stops it
/// through [`stop`](crate::process::stop) before dropping it, as the Python
/// closes the engine before a restart (`process.py` L722). A handle that is
/// dropped anyway - an adapter's `?` early return, a panic, a start that
/// fails after the spawn such as a READY timeout - does not leave the engine
/// running: [`Drop`](Supervised::drop) ends its group and reaps it (review
/// B7), the Python's lifeline plus `close()` in a `finally` covering the
/// same paths.
///
/// The handle also carries what makes that cleanup safe to run late (review
/// R3, R4): a pidfd pinned to the leader, and the pid tree as last seen while
/// the leader was alive, each member with the start time that proves its pid.
/// Once the leader is reaped its workers reparent, the tree cannot be read
/// again, and the leader's pid and group id may belong to a stranger.
#[derive(Debug)]
pub struct Supervised {
    pid: u32,
    /// This engine instance's tree marker (`process::reaper::next_engine_marker`).
    marker: String,
    child: Child,
    stdin: Option<ChildStdin>,
    /// The child's stdout pipe, held until the caller takes it
    /// ([`Supervised::take_stdout`]); `None` when the stdout went to the log.
    stdout: Option<ChildStdout>,
    log_path: PathBuf,
    warnings: Vec<String>,
    reaped: Option<ExitStatus>,
    /// The leader's "reaped" flag its registry entry shares: set under the
    /// reap/kill gate by every reap of the leader ([`registry::gated_reap`],
    /// review M1).
    gate_reaped: registry::Reaped,
    /// Set by [`Supervised::reap`] when the group `KILL` it sent at the
    /// leader's exit reached a process other than the leader: the group
    /// outlived it, so the stop ladder answers
    /// [`Killed`](crate::process::stop::StopOutcome::Killed). A KILL the
    /// kernel refused (EPERM) leaves the flag false and the stop answers by
    /// its own liveness reading (review E2). Members that left the group
    /// are not what this flag is about (review F1): the exit `KILL` goes to
    /// the group only, and the stop ladder's own rungs end them.
    group_killed_on_exit: bool,
    /// The descriptor pinned to the leader at spawn, when the kernel gave one
    /// (review R3).
    leader: Option<OwnedFd>,
    /// The pid tree as last seen, each member with the start time that proves
    /// its pid (review R3).
    members: Vec<tree::Member>,
    /// When the tree was last read, for the throttle of [`Supervised::observe`].
    observed: Option<Instant>,
}

impl Supervised {
    /// The child's pid. Its process group id is the same number: the spawn
    /// put the child in a group of its own (`process_group(0)`).
    ///
    /// The number is the engine's only while the leader has not been reaped;
    /// after that the kernel may have handed it to a stranger, and the
    /// supervisor signals through the pidfd and the verified snapshot instead
    /// (review R3).
    #[must_use]
    pub fn pid(&self) -> u32 {
        self.pid
    }

    /// This engine instance's tree marker: the value of
    /// [`crate::process::reaper::ENGINE_MARKER_VAR`] its whole tree carries.
    #[must_use]
    pub fn marker(&self) -> &str {
        &self.marker
    }

    /// The per-replica log file's path.
    #[must_use]
    pub fn log_path(&self) -> &Path {
        &self.log_path
    }

    /// The start's warnings: one line when `setpriv` was missing (plan §6
    /// P1), empty otherwise. The adapter logs them - the engine crate
    /// carries no logging dependency of its own.
    #[must_use]
    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }

    /// The child's stdin while it is open: Basalt's engine reads commands
    /// on it (`docs/design.md` §5.2); `None` for a null stdin or after the
    /// stop ladder's QUIT rung closed it.
    #[must_use]
    pub fn stdin_mut(&mut self) -> Option<&mut ChildStdin> {
        self.stdin.as_mut()
    }

    /// The child's stdout pipe, taken out to read: the caller of a
    /// [`Stdout::Piped`] spawn speaks the engine's protocol over it
    /// (`process.py` L353-355, where Basalt's stdout is a pipe). `None` for
    /// the [`Stdout::Log`] default - the child holds the log's descriptor -
    /// and once it has been taken. The stderr of either shape is in the log.
    #[must_use]
    pub fn take_stdout(&mut self) -> Option<ChildStdout> {
        self.stdout.take()
    }

    /// The pid tree as last seen while the leader was alive, plus the
    /// members the exit scan harvested at the leader's exit (review
    /// E2-SNAP): the members the stop ladder and
    /// [`Drop`](Supervised::drop) signal, each verified by its start time
    /// before a signal goes to it (review R3).
    #[must_use]
    pub fn members(&self) -> &[tree::Member] {
        &self.members
    }

    /// True when the group `KILL` [`Supervised::reap`] sent at the leader's
    /// exit reached its process group: a member other than the leader was
    /// still in it, the KILL answered Ok, and the member was ended with the
    /// leader, so the stop ladder answers
    /// [`Killed`](crate::process::stop::StopOutcome::Killed) - the TERM
    /// grace belonged to the leader, and what outlived it was orphans the
    /// group `KILL` ended (review LB4, decision A). A KILL the kernel
    /// refused (EPERM) leaves the flag false, and the stop answers by its
    /// own liveness reading: `Stuck` while a member remains (review E2).
    /// Members that left the group with `setsid` are not what this flag is
    /// about (review F1): the exit `KILL` goes to the group only, and the
    /// stop ladder's own rungs end them.
    #[must_use]
    pub fn group_killed_on_exit(&self) -> bool {
        self.group_killed_on_exit
    }

    /// Read the pid tree into the snapshot now, however recently it was read:
    /// the stop ladder needs it before its first signal, because once the
    /// leader is reaped its workers reparent and the tree cannot be read
    /// again (review B1, R3).
    pub fn refresh_tree(&mut self) {
        self.observed = Some(Instant::now());
        self.merge_tree();
    }

    /// The same read, throttled to [`TREE_REFRESH`]: [`Supervised::reap`] is
    /// the liveness poll and runs every [`WAIT_POLL`].
    fn observe(&mut self) {
        let now = Instant::now();
        if self
            .observed
            .is_some_and(|then| now.duration_since(then) < TREE_REFRESH)
        {
            return;
        }
        self.observed = Some(now);
        self.merge_tree();
    }

    /// Merge a fresh tree read into the snapshot, and drop the members that
    /// are gone for good (review F3-1).
    ///
    /// A member the fresh read did not return stays: a pid the kernel recycled
    /// is a different [`tree::Member`], and the old one is what the ladder
    /// verifies against. What does **not** stay is a member whose process is
    /// gone for good - its `/proc` entry missing, or its number now carrying a
    /// stranger's start time ([`tree::gone_for_good`]). The snapshot only ever
    /// grew before, and since review F3 every member it holds pins a
    /// descriptor: a JIT burst (`gcc`, `cc1`, `as`, `ld` - each caught by one
    /// 250 ms refresh) would be recorded once and held for the whole life of
    /// the handle, and with the default 1024 soft `RLIMIT_NOFILE` enough
    /// residents together exhaust the router's descriptors - `accept` fails,
    /// and a later `pidfd_open` fails and silently falls back to by-number
    /// signalling. Dropping the member is what releases the descriptor.
    ///
    /// A zombie is kept, and so is a member whose `/proc` read fails for a
    /// reason other than "no such process": both still pin their process
    /// group, and a read that merely failed is no evidence of absence.
    ///
    /// Nothing is read once the leader is reaped: its pid is free from that
    /// moment, so `read_members(self.pid)` would read whatever process the
    /// kernel gave that number next, and its tree, with valid start times of
    /// their own - and the ladder and `Drop` would then signal a stranger
    /// (re-check N1). The snapshot taken while the leader was alive (or a
    /// zombie, whose pid cannot be reused) is the last word on the engine, so
    /// neither the merge nor the prune runs after the reap.
    fn merge_tree(&mut self) {
        if self.leader_reaped() {
            return;
        }
        // The prune rides on a read that answered: when the tree could not be
        // read at all, /proc is not in a state any member's absence can be
        // judged from, and dropping the snapshot would lose the last word on
        // the engine's workers.
        let Ok(more) = tree::read_members(self.pid) else {
            return;
        };
        for member in more {
            if !self.members.contains(&member) {
                self.members.push(member);
            }
        }
        self.members.retain(|member| !tree::gone_for_good(member));
        // LC5-F1, rule 2 (integrator decision 2026-12-10): the registry's
        // copy of the tree follows the handle's - every refresh sends the
        // merged snapshot, so a kill after this point reaches the workers the
        // read found. The send is best-effort: an unreachable owner leaves the
        // registry to its rule-5 fallback.
        registry::update(self.pid, self.members.clone());
    }

    /// True once the leader's number is no longer the engine's: the handle
    /// has a status, or the shared flag says a reap under the reap/kill gate
    /// took it or failed (ECHILD: not ours to wait for, its number free) -
    /// review round 2. Nothing is read or sent by the number after that.
    fn leader_reaped(&self) -> bool {
        self.reaped.is_some() || self.gate_reaped.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// One rung's signal to the engine, through [`signal::rung`]: its pure
    /// target decision (plan P1-F1) sends a non-KILL signal to the group alone
    /// while the group is ours (plus the setsid members), and after the reap
    /// to the leader's pidfd plus the other members; KILL keeps the leader,
    /// the group and every snapshot member (review R3, R7). Answers the pids
    /// that refused.
    pub(crate) fn rung(&self, signal: Signal) -> Vec<u32> {
        signal::rung(
            self.leader.as_ref(),
            self.pid,
            self.leader_reaped(),
            &self.members,
            signal,
        )
    }

    /// The exit status when the child has ended, `None` while it runs: the
    /// non-blocking poll, cached once answered - the stop ladder and the
    /// adapter's liveness check both read it, and a waited-for child is
    /// never polled again.
    ///
    /// The poll is also where the pid snapshot is kept fresh while the leader
    /// runs (review R3, R4): once the leader is reaped the tree cannot be
    /// read again, and the workers the ladder and `Drop` signal are the ones
    /// in this snapshot.
    ///
    /// A leader found dead gets its whole process group `KILL`ed **before**
    /// the reap: a `waitid` with `EXITED | NOWAIT | NOHANG` reports the exit
    /// without reaping it, so the zombie leader still pins the pid - and
    /// with it the group id - and the group `KILL` at that moment reaches
    /// only our group, exactly as while the leader runs. This is wanted
    /// because a forked worker outliving its leader is an orphan holding the
    /// VRAM, and because the kernel reparents a dead leader's children at
    /// its exit, not at its reap: a worker forked after the last tree read
    /// is in no snapshot and no later read could find it - only the group
    /// signal reaches it. The scan before the `KILL` harvests the group's
    /// members into the snapshot (review E2-SNAP): a worker the ppid walk
    /// can never find again - double-forked after the last read,
    /// reparented, the group still pinned - is recorded while the zombie
    /// pins the group, so `gone()`, the ladder's rungs and `Drop` all see
    /// it, and a `KILL` refused with EPERM leaves them the verified record
    /// to end it with. The `KILL` goes to the GROUP and nothing else
    /// (review F1): a member that left the group with `setsid` is not
    /// signalled here - it gets the stop ladder's TERM and KILL rungs and
    /// their bounds, as the ladder's own docs promise (review B1) - and the
    /// leader, a zombie by now, answers no signal anyway. Before the `KILL`
    /// the poll records whether the group held a process other than the
    /// leader ([`Supervised::group_killed_on_exit`]), so the stop ladder
    /// answers `Killed` for an engine whose group outlived its leader - and
    /// only when the group held one and the `KILL` answered Ok: a KILL
    /// refused with EPERM left the group alive, the flag would claim an end
    /// the signal never made, and the stop then answers by its own liveness
    /// reading (`Stuck` while a member remains, review E2). The callers
    /// (the stop ladder, the `openai_child` owner thread, the liveness
    /// poll) all get this through the same poll - `Drop` ends the group
    /// itself and waits with a plain `try_wait`. `try_wait` runs only on
    /// the answers that may reap: after the `KILL` when the `waitid`
    /// reported the exit, and as the plain `try_wait` fallback on `ECHILD`
    /// or on a pid no `Pid` can hold - the child is no longer ours to wait
    /// for, and `try_wait` fails the same way and reports the error. A
    /// `waitid` that fails with any other error answers `None` - "not
    /// known to have exited yet" - and the next poll retries the `waitid`
    /// path: the leader is never reaped blind, with no exit scan and no
    /// group `KILL` before the reap (review R3-REM-1). When the `waitid`
    /// answers that the leader still runs, the poll answers `None`
    /// **without** `try_wait`: a leader that dies between the two syscalls
    /// would be reaped with no `KILL` at all, and the next poll does the
    /// `KILL` before it reaps.
    ///
    /// What still escapes this `KILL`: a worker that left the leader's
    /// group **after** the last tree read (`setsid`, or a group of its own)
    /// belongs to a group the signal never reaches, and the harvest holds
    /// only the group's members, so nothing here ends it - the follow-up is
    /// `docs/followups.md` (R5: a subreaper or a cgroup per replica).
    ///
    /// # Errors
    /// The waitpid the poll performs fails.
    pub fn reap(&mut self) -> io::Result<Option<ExitStatus>> {
        if let Some(status) = self.reaped {
            return Ok(Some(status));
        }
        self.observe();
        // Has the leader exited without being reaped? `NOWAIT` leaves the
        // zombie in place so its pid keeps pinning the group id, `NOHANG`
        // keeps the poll non-blocking.
        let waitid = i32::try_from(self.pid).ok().and_then(Pid::from_raw).map(|target| {
            let options = WaitIdOptions::EXITED | WaitIdOptions::NOWAIT | WaitIdOptions::NOHANG;
            waitid(WaitId::Pid(target), options)
        });
        match waitid {
            // Still running: answer `None` without `try_wait`, so a leader
            // dying right after this syscall cannot slip through the reap
            // un-KILLed. The next poll finds the zombie and does KILL-first.
            Some(Ok(None)) => return Ok(None),
            Some(Ok(Some(_))) => {
                // The group still holds someone other than the leader: the
                // KILL below ends it with the leader, and the ladder must
                // answer Killed, not Exited (decision A: the TERM grace
                // belonged to the leader). The scan runs only here, on the
                // exit path, never while the leader runs - and before the
                // KILL: after it the members are zombies the scan skips.
                let found = group_holds_members(self.pid);
                let holds = !found.is_empty();
                // The scan harvests the group's members into the snapshot
                // (review E2-SNAP): a worker no tree read can ever find
                // again - double-forked after the last read, reparented,
                // group still pinned - is recorded while the zombie pins
                // the group, so `gone()`, the ladder's rungs and `Drop` all
                // see it, and a KILL refused (EPERM) leaves them the
                // verified record to end it with. Before the KILL: the
                // record is taken while the member is certainly alive.
                for member in found {
                    if !self.members.contains(&member) {
                        self.members.push(member);
                    }
                }
                // The KILL goes to the GROUP only (review F1): the zombie
                // leader still pins the pgid, so `-pgid` is the engine's and
                // reaches only it. A member that left the group with
                // `setsid` is NOT signalled here - it gets the stop ladder's
                // TERM and KILL rungs and their bounds, as the ladder's own
                // docs promise (review B1) - and the leader, a zombie by now,
                // answers no signal anyway.
                let killed = signal::to_group(self.pid, Signal::KILL).is_ok();
                // The flag is the stop ladder's whole claim that the group
                // was ended at the leader's exit (decision A), so it is set
                // only when the group held a member other than the leader
                // AND the KILL reached it (review E2): a KILL refused with
                // EPERM left the group alive, and the flag would claim an
                // end the signal never made. The stop then answers by its
                // own liveness reading: `Stuck` while a member remains
                // (review R7).
                if holds && killed {
                    self.group_killed_on_exit = true;
                }
            }
            // A failed `waitid` that is not ECHILD answers `None` - not
            // known to have exited yet - so the next poll retries the
            // `waitid` path (review R3-REM-1): a blind `try_wait` would
            // reap the leader with no exit scan and no group `KILL`, and
            // no group signal is sent after the reap any more, so an
            // in-group worker the snapshot never saw would get no signal
            // at all.
            Some(Err(errno)) if !waitid_falls_through(errno) => return Ok(None),
            // A failed `waitid` on ECHILD - the child is no longer ours to
            // wait for, and `try_wait` fails the same way and reports the
            // error - or a pid the kernel gave us that no `Pid` can hold,
            // falls back to the plain `try_wait` the poll was.
            Some(Err(_)) | None => {}
        }
        // The reap runs under the reap/kill gate and sets the leader's flag
        // there (review M1): a registry kill queued at this moment either
        // signals before the reap or sees the flag and sends nothing by the
        // number - never a group signal after the reap.
        let status = match registry::gated_reap(self.pid, &self.gate_reaped, || self.child.try_wait()) {
            Ok(status) => status,
            Err(err) => {
                // Not ours to wait for any more: the entry goes too, and the
                // engine counts as ENDED (review H1): no handle waits for it
                // now, so the `Gone` sweep may end what its tree left.
                registry::deregister(self.pid);
                crate::process::reaper::note_engine_ended(&self.marker);
                return Err(err);
            }
        };
        self.reaped = status;
        // LC5-F1, rule 2 (integrator decision 2026-12-10): once reaped - its
        // exit scan and group `KILL` above have run - the registry need not
        // carry the engine any more and it leaves `live_leaders`. A leader
        // still running (the ECHILD fallback's `None`) stays registered.
        if status.is_some() {
            registry::deregister(self.pid);
            // The engine has ENDED (review H1): its marker joins the reaper's
            // ended set, so the `Gone` sweep may end the orphans its tree
            // left - and only those.
            crate::process::reaper::note_engine_ended(&self.marker);
        }
        Ok(status)
    }

    /// Waits for the child up to `bound`, answering its status, or `None`
    /// while it still runs. The wait is a poll of [`Supervised::reap`] at
    /// [`WAIT_POLL`] steps: every wait has a bound (plan §7.5), and no
    /// thread is needed for it.
    ///
    /// This sleeps the calling thread for up to `bound`. An async caller
    /// (`Backend::unload` is a future) runs the stop ladder through
    /// [`stop_async`](crate::process::stop::stop_async) instead of calling
    /// the ladder here (review B8).
    ///
    /// # Errors
    /// As [`Supervised::reap`].
    pub fn wait_bounded(&mut self, bound: Duration) -> io::Result<Option<ExitStatus>> {
        let until = deadline(Instant::now(), bound);
        loop {
            if let Some(status) = self.reap()? {
                return Ok(Some(status));
            }
            if Instant::now() >= until {
                return Ok(None);
            }
            std::thread::sleep(WAIT_POLL);
        }
    }

    /// The QUIT rung's write: `QUIT\n` to the child's stdin, then closed -
    /// "the engine must see EOF before shutdown" (`process.py` L2201-2203).
    /// True when the write happened; false when the child has no stdin (the
    /// generic HTTP child), the pipe is already broken (the engine died
    /// first - the ladder falls to TERM, as the Python's `except OSError`
    /// at L2205-2206 does), or the write did not finish inside [`QUIT_WRITE`]
    /// (review B6: a pipe that already holds more than its buffer unread
    /// never becomes writable, and an unbounded write would keep the ladder
    /// from ever reaching TERM).
    ///
    /// The write runs on a thread of its own so the bound stays a bound. A
    /// thread still blocked when the bound expires is left to it: joining
    /// would put the unbounded wait back on the ladder. It ends when the
    /// ladder's KILL closes the engine's end of the pipe.
    pub fn write_quit(&mut self) -> bool {
        let Some(mut stdin) = self.stdin.take() else {
            return false;
        };
        let (done, answered) = mpsc::channel();
        std::thread::spawn(move || {
            let written = stdin.write_all(b"QUIT\n").and_then(|()| stdin.flush()).is_ok();
            // The drop of `stdin` closes it: the EOF the engine waits for.
            drop(stdin);
            let _ = done.send(written);
        });
        matches!(answered.recv_timeout(QUIT_WRITE), Ok(true))
    }
}

impl Drop for Supervised {
    /// The best-effort end of an engine its caller never stopped (review
    /// B7): the same signals the ladder sends - the leader through its pidfd,
    /// the group only while the group is still the engine's, and every
    /// snapshot member whose start time still matches ([`Supervised::rung`],
    /// review R3) - then a bounded reap. An adapter that returns early, a `?`
    /// after the spawn or a start that fails on the READY wait would otherwise
    /// leave the engine and its forked workers holding the cards while the
    /// router believes the replica is gone; the Python's lifeline plus
    /// `close()` in a `finally` (`serve/engine/lifeline.py`, `process.py`)
    /// covers the same paths.
    ///
    /// A leader that is already reaped is **not** a reason to stop (review
    /// R4): its forked workers may still hold the VRAM, and once they
    /// reparent the tree cannot be read again - the snapshot is the only
    /// record of them. ESRCH is harmless: a member that is already gone is
    /// the answer the cleanup wants.
    fn drop(&mut self) {
        self.refresh_tree();
        let _ = self.rung(Signal::KILL);
        // LC5-F1, rule 2 (integrator decision 2026-12-10): the handle's own
        // cleanup has just signalled the engine, so the registry need not
        // carry it any more - the bounded reap below ends it, and the forced
        // stop no longer has an engine of the supervisor's to find here.
        registry::deregister(self.pid);
        let until = deadline(Instant::now(), DROP_REAP);
        loop {
            match registry::gated_reap(self.pid, &self.gate_reaped, || self.child.try_wait()) {
                Ok(Some(status)) => {
                    self.reaped = Some(status);
                    // The engine has ENDED (review H1): its marker joins the
                    // reaper's ended set, so the `Gone` sweep may end the
                    // orphans its tree left - and only those.
                    crate::process::reaper::note_engine_ended(&self.marker);
                    return;
                }
                // Gone from the process table already: nothing to reap. The
                // engine has ENDED all the same (review H1).
                Err(_) => {
                    crate::process::reaper::note_engine_ended(&self.marker);
                    return;
                }
                Ok(None) => {}
            }
            if Instant::now() >= until {
                // The bounded reap ran out (a KILLed engine still tearing
                // down): the handle is going and deregistered, so nothing
                // waits for the leader any more. Its marker counts as ENDED
                // (review H1), so the `Gone` sweep reaps the leader once it
                // exits and ends its tree's orphans; no status is stolen,
                // since no one is left to read it.
                crate::process::reaper::note_engine_ended(&self.marker);
                return;
            }
            std::thread::sleep(WAIT_POLL);
        }
    }
}

/// What a failed `waitid` in [`Supervised::reap`] means for the plain
/// `try_wait` fallback: `true` only on `ECHILD` - the child is no longer
/// ours to wait for, and `try_wait` fails the same way, so the error is
/// reported through it. Every other error (`EINTR`, or a failure that says
/// nothing about the child's state) answers "not known to have exited
/// yet": the next poll retries the `waitid` path, and the leader is never
/// reaped blind - with no exit scan and no group `KILL` before the reap,
/// and no group signal sent after it any more (review R3-REM-1).
fn waitid_falls_through(errno: Errno) -> bool {
    errno == Errno::CHILD
}

/// The live members of `pid`'s process group that the scan finds, each with
/// the start time that proves its pid: the scan [`Supervised::reap`] runs
/// once on the leader's exit path, before its group `KILL`, while the zombie
/// leader still pins the group id. Only the leader's own group answers: a
/// group id the zombie still pins cannot be entered by a stranger (a new
/// leader cannot be made in a group whose leader has exited), so whoever is
/// in it is a member of this engine. A zombie is skipped - a dead task holds
/// no VRAM and a `KILL` cannot reach it any more, so it is not a member the
/// exit `KILL` ended - but a `Z` leader whose threads still run is a member
/// (review E3): the process holds VRAM and the group `KILL` reaches it, so
/// the tree's own liveness reading decides, not the leader's state alone.
///
/// The members are what the exit path harvests into the snapshot (review
/// E2-SNAP): a worker that double-forked after the last tree read is
/// reparented, the ppid walk never finds it again, and the group `KILL` at
/// the leader's exit is the only signal that reaches it - so the scan
/// records what it finds while the zombie still pins the group, each with
/// the descriptor pinned to it ([`tree::record_member`], review F3), and a
/// `KILL` refused (EPERM) leaves the ladder and `Drop` the verified record
/// to end it with.
fn group_holds_members(pid: u32) -> Vec<tree::Member> {
    let mut found = Vec::new();
    let Ok(entries) = fs::read_dir("/proc") else {
        return found;
    };
    for entry in entries.flatten() {
        let entry_pid = entry.file_name().to_string_lossy().parse::<u32>();
        let Ok(entry_pid) = entry_pid else {
            continue;
        };
        if entry_pid == pid {
            continue;
        }
        let Ok(stat) = fs::read_to_string(entry.path().join("stat")) else {
            continue;
        };
        // The pgid check first: the tree's liveness reading may walk the
        // task directory (a `Z` leader, review E3), and only a member of
        // this engine's group pays for it.
        let Some((starttime, group)) = tree::parse_identity(&stat).filter(|(_, group)| *group == pid) else {
            continue;
        };
        if tree::alive_in(entry_pid, &stat) {
            if let Some(member) = tree::record_member(entry_pid, starttime, group) {
                found.push(member);
            }
        }
    }
    found
}

/// The PATH the child is spawned with: `env`'s `PATH` when the caller sets
/// one (std applies `env` over the parent's, the last word winning), the
/// parent's otherwise.
fn effective_path(env: &[(String, String)]) -> Option<OsString> {
    let mut paths = std::env::var_os("PATH");
    for (key, value) in env {
        if key == "PATH" {
            paths = Some(OsString::from(value));
        }
    }
    paths
}

/// `dir` made absolute: an empty PATH entry means the current directory, and
/// a relative one is resolved against the caller's, so the answer never
/// depends on a cwd the child may not have.
fn absolute_dir(dir: &Path) -> PathBuf {
    if dir.as_os_str().is_empty() {
        return PathBuf::from(".");
    }
    if dir.is_absolute() {
        return dir.to_path_buf();
    }
    std::env::current_dir().map_or_else(|_| dir.to_path_buf(), |cwd| cwd.join(dir))
}

/// True when `candidate` is an executable file: the PATH check of
/// [`setpriv_path`].
fn is_executable_file(candidate: &Path) -> bool {
    fs::metadata(candidate).is_ok_and(|meta| meta.is_file() && is_executable(&meta))
}

/// True when `meta` carries any execute bit.
fn is_executable(meta: &fs::Metadata) -> bool {
    use std::os::unix::fs::PermissionsExt;
    meta.permissions().mode() & 0o111 != 0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Review R3-REM-1: the fallback a failed `waitid` gets in
    /// [`Supervised::reap`] is decided by the errno alone. `ECHILD` says
    /// the child is no longer ours to wait for - the plain `try_wait`
    /// fails the same way and reports the error - so the poll falls
    /// through to it. Every other error answers "not known to have exited
    /// yet" and the next poll retries the `waitid` path: a blind
    /// `try_wait` would reap the leader with no exit scan and no group
    /// `KILL`, and no group signal is sent after the reap any more.
    #[test]
    fn a_failed_waitid_falls_through_to_the_reap_only_on_echild() {
        assert!(
            waitid_falls_through(Errno::CHILD),
            "ECHILD: the child is not ours to wait for any more, and try_wait fails the same way"
        );
        assert!(
            !waitid_falls_through(Errno::INTR),
            "EINTR: not known to have exited yet - the next poll retries the waitid"
        );
        assert!(
            !waitid_falls_through(Errno::INVAL),
            "EINVAL: not known to have exited yet - the next poll retries the waitid"
        );
    }

    /// Review M (round 2): once the shared "reaped" flag is set - a reap
    /// under the gate that failed (ECHILD) sets it without a status - the
    /// handle must treat the leader's number as no longer the engine's: no
    /// tree read by that number. The stand-in leader forks a worker 0.5 s
    /// after the flag is set; a refresh after that must not take it in.
    #[test]
    fn a_set_reaped_flag_stops_the_tree_read_by_number() {
        use std::sync::atomic::Ordering;
        let dir = std::env::temp_dir().join(format!("lc5f1-flag-{}", std::process::id()));
        let req = SpawnRequest::new(
            vec!["sh".into(), "-c".into(), "sleep 0.5; sleep 30 & wait".into()],
            dir.clone(),
            "flag.log",
        );
        let mut handle = match spawn(&req) {
            Ok(handle) => handle,
            Err(e) => panic!("the stand-in spawns: {e}"),
        };
        let pids = |handle: &Supervised| handle.members().iter().map(|member| member.pid).collect::<Vec<u32>>();
        let before = pids(&handle);
        handle.gate_reaped.store(true, Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(1200));
        handle.refresh_tree();
        let flagged = pids(&handle);
        // Cleared before the drop, so `Drop` still ends the whole group.
        handle.gate_reaped.store(false, Ordering::SeqCst);
        handle.refresh_tree();
        let control = pids(&handle);
        drop(handle);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            control.iter().any(|pid| !before.contains(pid)),
            "the control read finds the late worker once the flag is clear: {before:?} -> {control:?}"
        );
        assert!(
            flagged.iter().all(|pid| before.contains(pid)),
            "a tree read by number ran with the reaped flag set: {before:?} -> {flagged:?}"
        );
    }
}
