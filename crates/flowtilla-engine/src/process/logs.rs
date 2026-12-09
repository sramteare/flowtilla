//! The per-replica engine log: the start rotation, the running cap and the
//! death note read from the log's tail.
//!
//! Python: `ProcessEngine._rotate_log` (`serve/engine/process.py` L599-604:
//! the log is renamed to `<log>.1` when it passes the size limit, called at
//! start, L336-337), `ProcessEngine.death_note` (L625-670: "What is known of
//! why the engine ended: its exit code or signal and its last error line,
//! never a guess" - the status of `_format_exit_status` (L606-620), then the
//! error lines of the tail or the last log line, "nothing in its log" when
//! the tail is empty) and the tail read itself (L631-639: the last bytes of
//! the log, `decode("utf-8", "replace")`).
//!
//! The plan extends the Python in two ways (plan §6 P1): the start rotation
//! keeps N = 3 old copies (`name.log.1..3`) instead of one, and the log is
//! capped while running - the Python rotates at start only.
//!
//! The two rotations are not the same operation, and the difference is the
//! child's open descriptor. [`rotate`] is a rename chain: it moves the
//! directory entry, not the inode, so it is right for the start rotation -
//! no child holds the log yet - and wrong for the running cap, where the
//! child holds the file opened append (`process.py` L338, L352-354) and
//! would go on writing to the renamed copy forever while `name.log` went
//! missing under the death note (review B3). [`rotate_running`] is the
//! copy-then-truncate rotation for that case, the trade `logrotate`'s
//! `copytruncate` makes.

use std::fs;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use rustix::process::Signal;

use crate::process::exit::ExitSummary;

/// The old copies the start rotation keeps: `name.log.1` (the previous run)
/// up to `name.log.3` (plan §6 P1: "keep N=3 old copies").
pub const KEEP_COPIES: usize = 3;

/// The byte size the running cap rotates at: a log that passes it is
/// rotated at the next cap check (plan §6 P1: "default 64 MiB").
pub const ROTATE_MAX_BYTES: u64 = 64 << 20;

/// The last lines a death note carries (plan §6 P1: "default 20").
pub const DEATH_NOTE_LINES: usize = 20;

/// How many tail bytes [`read_tail`] reads: enough for the last
/// [`DEATH_NOTE_LINES`] ordinary lines of any log; the pure [`death_note`]
/// takes the bytes as given and keeps the last [`DEATH_NOTE_LINES`] of them.
pub const TAIL_READ_BYTES: u64 = 64 << 10;

/// One rotation step: `name.log.2` -> `name.log.3`, `name.log.1` ->
/// `name.log.2`, `name.log` -> `name.log.1`, dropping whatever falls off
/// the end. A missing or empty `path` rotates nothing - the Python's size
/// test (`process.py` L601) - and a copy that is already gone is skipped.
///
/// # Errors
/// The filesystem refuses a rename or the log's size cannot be read.
pub fn rotate(path: &Path, keep: usize) -> io::Result<()> {
    if file_len(path)? == 0 {
        return Ok(());
    }
    // Oldest copy first, so `.2 -> .3` runs before `.1 -> .2`.
    for n in (1..keep).rev() {
        let from = copy_path(path, n);
        let to = copy_path(path, n + 1);
        match fs::rename(&from, &to) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
    }
    fs::rename(path, copy_path(path, 1))?;
    Ok(())
}

/// The start rotation (plan §6 P1: "rotated at start"): the Python rotates
/// the log when the engine starts (`process.py` L336-337); this keeps
/// [`KEEP_COPIES`] old copies.
///
/// # Errors
/// As [`rotate`].
pub fn rotate_at_start(path: &Path) -> io::Result<()> {
    rotate(path, KEEP_COPIES)
}

/// True when `size` passes the cap: the Python's `>=` test
/// (`process.py` L601).
#[must_use]
pub fn passes_cap(size: u64, max_bytes: u64) -> bool {
    size >= max_bytes
}

/// The running cap's rename half, for a log no running child holds: rotates
/// `path` when it passes `max_bytes`, answering whether it did. A missing
/// file is size 0 and never rotates.
///
/// A child that is already writing must not have its log renamed under it:
/// the rename moves the directory entry and not the inode, so the child goes
/// on writing to `path.1` without bound, `path` no longer exists, every later
/// cap check reads size 0 and never rotates again, and the death note reads
/// the missing `name.log` and answers "nothing in its log" (review B3). Use
/// [`rotate_running`] for that; this is the start rotation's shape, kept for
/// a log the supervisor itself owns.
///
/// # Errors
/// The log's size cannot be read, or the rotation is refused.
pub fn rotate_if_over(path: &Path, max_bytes: u64) -> io::Result<bool> {
    if passes_cap(file_len(path)?, max_bytes) {
        rotate(path, KEEP_COPIES)?;
        Ok(true)
    } else {
        Ok(false)
    }
}

/// The running cap of a log a running child holds (plan §6 P1: "capped while
/// running"): shifts the old copies, copies `path` to `path.1` and truncates
/// `path` to zero, answering whether it rotated. A missing file is size 0 and
/// never rotates.
///
/// The spawn hands the child the log's descriptor opened append
/// (`process.py` L338, L352-354), so this is copy-then-truncate rather than
/// the rename of [`rotate`]: the descriptor keeps pointing at a file that
/// still exists, and because it is opened append the child's next write lands
/// at 0 and the log starts over (review B3). The cap therefore caps: `name.log`
/// is back under `max_bytes` after the rotation and it is there for the death
/// note.
///
/// The trade is the one `logrotate`'s `copytruncate` makes, and it is a real
/// one: the truncate is to **zero**, so a byte the child writes between the
/// copy and the truncate is lost. Truncating to the length copied instead
/// would keep exactly the bytes the copy just took, so `name.log` would never
/// shrink - the cap would free nothing and every rotation would duplicate the
/// whole file (review R1). Losing a line at the cap is the cheaper of the
/// two.
///
/// # Errors
/// The log's size cannot be read, a copy is refused, or the log cannot be
/// truncated.
pub fn rotate_running(path: &Path, max_bytes: u64) -> io::Result<bool> {
    if !passes_cap(file_len(path)?, max_bytes) {
        return Ok(false);
    }
    // Oldest copy first, so `.2 -> .3` runs before `.1 -> .2`.
    for n in (1..KEEP_COPIES).rev() {
        let from = copy_path(path, n);
        let to = copy_path(path, n + 1);
        match fs::rename(&from, &to) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
    }
    copy_file(path, &copy_path(path, 1))?;
    // Truncate to zero, not to the length copied: those bytes are the ones
    // just copied, so keeping them leaves `name.log` the size it was and the
    // cap frees nothing (review R1). The child writes with O_APPEND, so its
    // next write lands at 0.
    fs::OpenOptions::new().write(true).open(path)?.set_len(0)?;
    Ok(true)
}

/// `from` copied to `to`, `to` created or truncated: the bytes copied.
fn copy_file(from: &Path, to: &Path) -> io::Result<u64> {
    let mut reader = fs::File::open(from)?;
    let mut writer = fs::File::create(to)?;
    io::copy(&mut reader, &mut writer)
}

/// The status line of a death note: Python `_format_exit_status`
/// (`process.py` L606-620) - the exit code, the signal that killed the
/// process, or no status at all. The Python's Windows NT crash codes
/// (L588-596, L616-619) have no counterpart: Linux only (plan §1).
#[must_use]
pub fn status_line(exit: &ExitSummary) -> String {
    match (exit.code, exit.signal) {
        // Python L620: f"the engine exited (code {rc})".
        (Some(code), _) => format!("the engine exited (code {code})"),
        // Python L613: f"the engine was killed by {signal.Signals(-rc).name}",
        // the number when the name is unknown (L615).
        (None, Some(sig)) => format!("the engine was killed by {}", signal_name(sig)),
        // Python L610: "the engine ended (no exit status)".
        (None, None) => "the engine ended (no exit status)".to_string(),
    }
}

/// The death note (plan §6 P1: "the last K lines (default 20) of the log"):
/// the status line of [`status_line`] plus the last [`DEATH_NOTE_LINES`]
/// lines of the log tail, the shape of the Python's `death_note`
/// (`process.py` L625-670) - the status, then what the log's tail says, and
/// "nothing in its log" (L670) when the tail is empty. A pure function over
/// the file's tail bytes: invalid UTF-8 becomes replacement characters, as
/// the Python's `decode("utf-8", "replace")` does (L639).
#[must_use]
pub fn death_note(exit: &ExitSummary, tail: &[u8]) -> String {
    let status = status_line(exit);
    let text = String::from_utf8_lossy(tail);
    let lines: Vec<&str> = text.lines().collect();
    let take = lines.len().min(DEATH_NOTE_LINES);
    if take == 0 {
        return format!("{status}, nothing in its log");
    }
    let mut note = format!(
        "{status}, last {take} log {}:",
        if take == 1 { "line" } else { "lines" }
    );
    for line in &lines[lines.len() - take..] {
        note.push('\n');
        note.push_str(line);
    }
    note
}

/// Reads the last [`TAIL_READ_BYTES`] of `path` (the Python reads 4096
/// bytes from the end, `process.py` L631-639; this reads more so 20
/// ordinary lines always fit). A missing or unreadable file answers an
/// empty tail: the death note never fails, as the Python's
/// `except (OSError, TypeError): pass` does (L640-641).
#[must_use]
pub fn read_tail(path: &Path) -> Vec<u8> {
    let Ok(mut file) = fs::File::open(path) else {
        return Vec::new();
    };
    let Ok(size) = file.seek(SeekFrom::End(0)) else {
        return Vec::new();
    };
    let start = size.saturating_sub(TAIL_READ_BYTES);
    if file.seek(SeekFrom::Start(start)).is_err() {
        return Vec::new();
    }
    let mut tail = Vec::new();
    if file.read_to_end(&mut tail).is_err() {
        return Vec::new();
    }
    tail
}

/// The death note of a process that ended: [`read_tail`] of `path` into
/// [`death_note`]. Never fails, as the Python's `death_note` does not.
#[must_use]
pub fn death_note_of(path: &Path, exit: &ExitSummary) -> String {
    death_note(exit, &read_tail(path))
}

/// The name Python's `signal.Signals(-rc).name` would answer (L613): the
/// signal's number is the fallback when it is not one of these (L615). The
/// numbers come from rustix's constants, never hand-written.
fn signal_name(signal: i32) -> String {
    const NAMED: &[(Signal, &str)] = &[
        (Signal::HUP, "SIGHUP"),
        (Signal::INT, "SIGINT"),
        (Signal::QUIT, "SIGQUIT"),
        (Signal::ILL, "SIGILL"),
        (Signal::TRAP, "SIGTRAP"),
        (Signal::ABORT, "SIGABRT"),
        (Signal::BUS, "SIGBUS"),
        (Signal::FPE, "SIGFPE"),
        (Signal::KILL, "SIGKILL"),
        (Signal::SEGV, "SIGSEGV"),
        (Signal::USR1, "SIGUSR1"),
        (Signal::USR2, "SIGUSR2"),
        (Signal::PIPE, "SIGPIPE"),
        (Signal::ALARM, "SIGALRM"),
        (Signal::TERM, "SIGTERM"),
        (Signal::CHILD, "SIGCHLD"),
        (Signal::CONT, "SIGCONT"),
        (Signal::STOP, "SIGSTOP"),
        (Signal::TSTP, "SIGTSTP"),
        (Signal::TTIN, "SIGTTIN"),
        (Signal::TTOU, "SIGTTOU"),
        (Signal::URG, "SIGURG"),
        (Signal::XCPU, "SIGXCPU"),
        (Signal::XFSZ, "SIGXFSZ"),
        (Signal::VTALARM, "SIGVTALRM"),
        (Signal::PROF, "SIGPROF"),
        (Signal::WINCH, "SIGWINCH"),
        (Signal::IO, "SIGIO"),
        (Signal::POWER, "SIGPWR"),
        (Signal::SYS, "SIGSYS"),
    ];
    for (known, name) in NAMED {
        if known.as_raw() == signal {
            return (*name).to_string();
        }
    }
    format!("signal {signal}")
}

/// The length of `path`, 0 when it does not exist; another failure is the
/// caller's (a permission problem is not "no file").
fn file_len(path: &Path) -> io::Result<u64> {
    match fs::metadata(path) {
        Ok(meta) => Ok(meta.len()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(0),
        Err(e) => Err(e),
    }
}

/// `name.log.<n>`: the nth old copy of the log (`.1` the newest).
fn copy_path(log: &Path, n: usize) -> PathBuf {
    let mut name = log.as_os_str().to_os_string();
    name.push(format!(".{n}"));
    PathBuf::from(name)
}
