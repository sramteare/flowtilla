//! The spawn: the adapters build the argv; the supervisor runs it - a new
//! process group, the parent-death signal, `CUDA_VISIBLE_DEVICES` from the
//! cards in CUDA order, stdout+stderr to the per-replica log file.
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
//! The anchor-thread caveat stays: `PR_SET_PDEATHSIG` follows the thread that
//! forked, so the adapter should spawn from a long-lived task, as the
//! Python's anchor thread does (`serve/engine/lifeline.py` L9-13, L37-57).
//!
//! The env the child gets is the parent's plus the caller's words plus
//! `CUDA_VISIBLE_DEVICES` when cards are chosen (`docs/design.md` §5.1:
//! "the parent's, plus `CUDA_DEVICE_ORDER=PCI_BUS_ID` and
//! `CUDA_VISIBLE_DEVICES=<cards>` when cards are chosen"): the supervisor
//! sets only the latter, from `cuda_order` - the caller maps the card
//! numbering first, since the supervisor reads no hardware (plan §3).
//! `CUDA_DEVICE_ORDER` rides in the caller's `env` when an engine needs it
//! (the Python's vision sidecar sets it, `serve/engine/vision.py:814`).

use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use crate::process::logs;

/// How long a bounded wait checks the child between polls: every wait has a
/// bound (plan §7.5), and a poll every 25 ms keeps them without a thread.
const WAIT_POLL: Duration = Duration::from_millis(25);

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

/// The argv with the parent-death-signal prefix: `setpriv --pdeathsig TERM
/// --` in front of the launch (util-linux; plan §6 P1). `setpriv` execs the
/// program in its own place, so the child's pid is the program's, and the
/// group and the log are the program's too.
#[must_use]
pub fn pdeathsig_argv(argv: &[String]) -> Vec<String> {
    let mut full = Vec::with_capacity(argv.len() + 4);
    full.push("setpriv".to_string());
    full.push("--pdeathsig".to_string());
    full.push("TERM".to_string());
    full.push("--".to_string());
    full.extend(argv.iter().cloned());
    full
}

/// True when `setpriv` is on the PATH: an executable file named `setpriv`
/// in one of the PATH directories. The check reads the file's mode bits and
/// runs nothing: the supervisor decides before it spawns.
#[must_use]
pub fn setpriv_available() -> bool {
    let Some(paths) = std::env::var_os("PATH") else {
        return false;
    };
    std::env::split_paths(&paths)
        .any(|dir| fs::metadata(dir.join("setpriv")).is_ok_and(|meta| meta.is_file() && is_executable(&meta)))
}

/// The start's argv and warnings: the [`pdeathsig_argv`] prefix when
/// `setpriv` is present, the bare argv with one warning when it is not
/// (plan §6 P1: "if `setpriv` is missing, spawn without it and log one
/// warning - never fail the start for it").
#[must_use]
pub fn start_argv(argv: &[String], setpriv: bool) -> (Vec<String>, Vec<String>) {
    if setpriv {
        (pdeathsig_argv(argv), Vec::new())
    } else {
        (argv.to_vec(), vec![NO_PDEATHSIG_WARNING.to_string()])
    }
}

/// Runs the launch (plan §6 P1): the log rotated at start, the child in a
/// new process group with the parent-death signal, `CUDA_VISIBLE_DEVICES`
/// from `cuda_order`, stdout+stderr to `<log_dir>/<log_name>.log`.
///
/// Python: `ProcessEngine.__init__`'s spawn half (`process.py` L336-366).
///
/// # Errors
/// An empty argv, the log directory or file refused, or the child could not
/// be started (the Python's `EngineStartError`, `process.py` L357-365).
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
    fs::create_dir_all(&req.log_dir)?;
    let log_path = req.log_dir.join(format!("{}.log", req.log_name));
    logs::rotate_at_start(&log_path)?;
    // The Python opens the log append after rotating it (process.py
    // L336-338); the child's stdout and stderr both land there.
    let log = OpenOptions::new().create(true).append(true).open(&log_path)?;

    let (argv, warnings) = start_argv(&req.argv, setpriv_available());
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
        command.env("CUDA_VISIBLE_DEVICES", visible);
    }
    command
        .stdin(match req.stdin {
            Stdin::Piped => Stdio::piped(),
            Stdin::Null => Stdio::null(),
        })
        // The two dups share one open file description, so the child's
        // stdout and stderr interleave in the log as one writer would.
        .stdout(Stdio::from(log.try_clone()?))
        .stderr(Stdio::from(log))
        // The child's own process group (docs/design.md §5.1): the stop
        // ladder signals the group, and a terminal Ctrl+C reaches the
        // server only.
        .process_group(0);

    let mut child = command.spawn()?;
    let pid = child.id();
    let stdin = child.stdin.take();
    Ok(Supervised {
        pid,
        child,
        stdin,
        log_path,
        warnings,
        reaped: None,
    })
}

/// The running engine: the pid, the child, its stdin (when piped), the log
/// file's path and the warnings of the start.
///
/// The handle owns the child until it is reaped: the adapter stops it
/// through [`stop`](crate::process::stop) before dropping it, as the Python
/// closes the engine before a restart (`process.py` L722).
#[derive(Debug)]
pub struct Supervised {
    pid: u32,
    child: Child,
    stdin: Option<ChildStdin>,
    log_path: PathBuf,
    warnings: Vec<String>,
    reaped: Option<ExitStatus>,
}

impl Supervised {
    /// The child's pid. Its process group id is the same number: the spawn
    /// put the child in a group of its own (`process_group(0)`).
    #[must_use]
    pub fn pid(&self) -> u32 {
        self.pid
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

    /// The exit status when the child has ended, `None` while it runs: the
    /// non-blocking poll, cached once answered - the stop ladder and the
    /// adapter's liveness check both read it, and a waited-for child is
    /// never polled again.
    ///
    /// # Errors
    /// The waitpid the poll performs fails.
    pub fn reap(&mut self) -> io::Result<Option<ExitStatus>> {
        if let Some(status) = self.reaped {
            return Ok(Some(status));
        }
        let status = self.child.try_wait()?;
        self.reaped = status;
        Ok(status)
    }

    /// Waits for the child up to `bound`, answering its status, or `None`
    /// while it still runs. The wait is a poll of [`Supervised::reap`] at
    /// [`WAIT_POLL`] steps: every wait has a bound (plan §7.5), and no
    /// thread is needed for it.
    ///
    /// # Errors
    /// As [`Supervised::reap`].
    pub fn wait_bounded(&mut self, bound: Duration) -> io::Result<Option<ExitStatus>> {
        let deadline = Instant::now() + bound;
        loop {
            if let Some(status) = self.reap()? {
                return Ok(Some(status));
            }
            if Instant::now() >= deadline {
                return Ok(None);
            }
            std::thread::sleep(WAIT_POLL);
        }
    }

    /// The QUIT rung's write: `QUIT\n` to the child's stdin, then closed -
    /// "the engine must see EOF before shutdown" (`process.py` L2201-2203).
    /// True when the write happened; false when the child has no stdin (the
    /// generic HTTP child) or the pipe is already broken (the engine died
    /// first - the ladder falls to TERM, as the Python's `except OSError`
    /// at L2205-2206 does).
    pub fn write_quit(&mut self) -> bool {
        let Some(mut stdin) = self.stdin.take() else {
            return false;
        };
        let written = stdin.write_all(b"QUIT\n").and_then(|()| stdin.flush()).is_ok();
        // The drop of `stdin` closes it: the EOF the engine waits for.
        written
    }
}

/// True when `meta` carries any execute bit: the PATH check of
/// [`setpriv_available`].
fn is_executable(meta: &fs::Metadata) -> bool {
    use std::os::unix::fs::PermissionsExt;
    meta.permissions().mode() & 0o111 != 0
}
