//! Backend facts for [`BasaltBackend`]: the health state, held memory
//! (`held_mib`), the Basalt death note, and the launch fingerprint /
//! capabilities / weights size the trait reports alongside them.
//!
//! This module ports the reporting half of Python's `ProcessEngine`
//! (`serve/engine/process.py`): `death_note` (P627-672), the `alive` /
//! health transitions (P674) and `held_mib` (P704-714), plus the silent
//! marks that feed the death note (the `silent_note` of `_mark_silent`,
//! P2165-2181, and the pump's `FATAL_PREFIXES` branch, P546-553).
//!
//! The Basalt death note is built on top of [`crate::process::logs`]: the
//! status line is [`crate::process::logs::status_line`] (Python's
//! `_format_exit_status`, P606-620) and the log tail is read with
//! [`crate::process::logs::read_tail`], so [`basalt_death_note`] layers the
//! silent note, the "issue #29" watchdog line, the reader's trailing `ERR`
//! (`last_err`, `reader::ReaderState::on_eof`) and the `: error:` block from
//! the log in Python's exact order and wording (P627-672).
//!
//! `launch_fingerprint`, `capabilities` and `weights_bytes` already follow
//! the `openai_child` backend and are implemented on `BasaltBackend` in
//! [`life`](super::life); the health and held-memory reports are the free
//! [`health_of`] and [`held_mib_of`] here (free, not methods: the owner thread
//! reads the death note through this module too, and a method block would tie
//! it back into a module cycle).

use std::path::Path;

use crate::backend::Health;
use crate::process::exit::ExitSummary;
use crate::process::logs::{read_tail, status_line};

use super::state::RunState;

/// The server's per-engine-line stamp (`serve/util/loglevel.py`
/// `STAMP` against `STAMP_FORMAT` `"%m-%d %H:%M:%S "`): `MM-DD HH:MM:SS ` -
/// two digits, `-`, two digits, a space, then `HH:MM:SS` and a trailing
/// space. The engine log the death note reads is stamped with it.
const STAMP_LEN: usize = 15;

/// `serve/util/loglevel.py::unstamp`: the line without the time the server
/// put before it in `engine.log`; a line without one comes back as it is.
/// A plain prefix test on the fixed `MM-DD HH:MM:SS ` shape (the Python's
/// `STAMP.match`), so the digits-only positions are checked by hand rather
/// than by a regex crate.
fn unstamp(line: &str) -> &str {
    let b = line.as_bytes();
    let digit = |i: usize| b[i].is_ascii_digit();
    let stamped = b.len() >= STAMP_LEN
        && digit(0)
        && digit(1)
        && b[2] == b'-'
        && digit(3)
        && digit(4)
        && b[5] == b' '
        && digit(6)
        && digit(7)
        && b[8] == b':'
        && digit(9)
        && digit(10)
        && b[11] == b':'
        && digit(12)
        && digit(13)
        && b[14] == b' ';
    if stamped {
        &line[STAMP_LEN..]
    } else {
        line
    }
}

/// The engine's running health, the trait's [`crate::backend::Backend::health`]
/// report and the port of Python's `ProcessEngine.alive` (P674) plus the
/// READY read: `Loading` before READY (`Down` before any start, `Starting`
/// while a start is in flight), `Ready` while the engine runs, and
/// `Failed` with the death note after it ended.
///
/// The Python's second half of `alive` ("its reader is open") is folded into
/// `Running` here: the reader closing is what makes the owner publish
/// `Exited`, so a `Running` state is a reader that has not closed (the reader
/// EOF that the owner has not reaped yet is an unobservable reap-tick window,
/// never a state a caller can name).
#[must_use]
pub fn health_of(state: &RunState) -> Health {
    match state {
        RunState::Running { .. } => Health::Ready,
        RunState::Exited { exit, .. } => Health::Failed(exit.note.clone()),
        RunState::Starting { .. } | RunState::Forked { .. } | RunState::Down => Health::Loading,
    }
}

/// `ProcessEngine.held_mib` (P704-714) for the process whose state is held:
/// `RssAnon` + `RssShmem` of `/proc/<pid>/status`, in MiB, `None` when no
/// process is named by the state or that file is unreadable. The CODE reads
/// `/proc` (that is the port): this only opens the one file, never a command
/// on it. The pid is read from `Running` AND `Forked`: Python's `held_mib`
/// needs only `self.proc` (its `except` catches the `AttributeError` of
/// `None`, P712), not READY - the fork-to-READY window already names the
/// process (LA4-FA2b). R4's park measures with it before it holds the
/// engine's state.
#[must_use]
pub fn held_mib_of(state: &RunState) -> Option<u64> {
    let pid = match state {
        RunState::Running { pid, .. } | RunState::Forked { pid, .. } => *pid,
        RunState::Down | RunState::Starting { .. } | RunState::Exited { .. } => return None,
    };
    let text = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    rss_mib(&text)
}

/// The MiB figure of `held_mib`'s `/proc/<pid>/status` text (P708-714):
/// `RssAnon` and `RssShmem` are the two lines the sum takes; each value is
/// `int(v.split()[0])` - the first word after the colon, in KiB. Both keys
/// must be present (`len(kb) == 2`) and both values must parse, or the
/// Python's `except` answers `None` (a missing key or a bad value is not a
/// measurement). The KiB sum becomes MiB by `>> 10`.
#[must_use]
pub fn rss_mib(status_text: &str) -> Option<u64> {
    let mut anon: Option<u64> = None;
    let mut shmem: Option<u64> = None;
    for line in status_text.lines() {
        // `line.partition(":")`: a line without a colon has the whole line as
        // its key, which is not one of the two the sum wants, so it is
        // skipped (never a parse failure).
        let Some((key, rest)) = line.split_once(':') else {
            continue;
        };
        if key != "RssAnon" && key != "RssShmem" {
            continue;
        }
        // `int(v.split()[0])`: no leading word is an `IndexError`, an
        // unparsable one a `ValueError` - both the Python catches as `None`,
        // so both end the whole figure here.
        let word = rest.split_whitespace().next()?;
        let value = word.parse::<u64>().ok()?;
        if key == "RssAnon" {
            anon = Some(value);
        } else {
            shmem = Some(value);
        }
    }
    // `len(kb) == 2`: both keys present, else the dict is short and Python
    // answers `None`. Sum first, then `>> 10`: summing the MiB of each part
    // would floor away sub-MiB remainders the Python keeps.
    let sum = anon?.checked_add(shmem?)?;
    Some(sum >> 10)
}

/// `ProcessEngine.death_note` (P627-672) for the inputs the backend knows at
/// the end: `silent_note` (set by a `KillEngine` from a core or a
/// `FATAL_PREFIXES` line), the `last_err` of the reader's trailing `ERR`
/// (`reader::ReaderState::on_eof`), the process's `exit` status, and the log
/// `tail`. Order and wording exactly as Python's:
///
/// 1. the silent note wins outright (the server ended it, P629-630);
/// 2. an `issue #29` line in the tail is the watchdog's doing (P640-646);
/// 3. a non-signal end that left a trailing `ERR` reports it (P657-658);
/// 4. else the last `: error:` / `ERR` line and its indented block
///    (P659-667);
/// 5. else the last `basalt` line, or "nothing in its log" (P668-670).
#[must_use]
pub fn basalt_death_note(silent_note: Option<&str>, tail: &str, last_err: Option<&str>, exit: &ExitSummary) -> String {
    // P629-630: "the server ended it" - the silent note is the whole story.
    if let Some(silent) = silent_note {
        return silent.to_string();
    }
    let lines: Vec<&str> = tail.lines().collect();
    // P640-646: a watchdog line, taken from the raw (stamped) tail.
    for line in lines.iter().rev() {
        if line.contains("issue #29") {
            return format!("the engine's watchdog stopped it: {}", line.trim());
        }
    }
    let status = status_line(exit);
    // P657-658: only a non-signal end (an exit code, or no status at all)
    // "after it reported" the last `ERR`; a signal death does not.
    if exit.signal.is_none() {
        if let Some(err) = last_err {
            if !err.is_empty() {
                return format!("{status} after it reported: {err}");
            }
        }
    }
    let raw: Vec<&str> = lines.iter().map(|&line| unstamp(line)).collect();
    // P659-667: the last error line and the indented block under it.
    if let Some(idx) = (0..raw.len())
        .rev()
        .find(|&i| raw[i].contains(": error: ") || raw[i].trim_start().starts_with("ERR"))
    {
        let mut block = vec![raw[idx].trim()];
        for &next in &raw[idx + 1..] {
            if (next.starts_with("  ") || next.starts_with('\t')) && !next.trim().is_empty() {
                block.push(next.trim());
            } else {
                break;
            }
        }
        return format!("{status}, last error in its log: {}", block.join(" | "));
    }
    // P668-670: the last `basalt` line, else nothing.
    let last = raw
        .iter()
        .map(|line| line.trim())
        .rev()
        .find(|line| line.starts_with("basalt"))
        .unwrap_or("");
    if last.is_empty() {
        format!("{status}, nothing in its log")
    } else {
        format!("{status}, last log line: {last}")
    }
}

/// [`basalt_death_note`] reading the log tail from `log_path` (the Python's
/// own `open(self.log_path)`): the IO half that turns the backend's end into
/// the note the trait reports.
#[must_use]
pub fn death_note_of(log_path: &Path, exit: &ExitSummary, silent_note: Option<&str>, last_err: Option<&str>) -> String {
    let tail = read_tail(log_path);
    basalt_death_note(silent_note, &String::from_utf8_lossy(&tail), last_err, exit)
}

/// The note the `_pump` FATAL branch stores before it terminates:
/// `"unrecoverable verification failure: " + line[4:].strip()` (P546, P549) -
/// the FATAL line's own text after its `ERR `/`FATA` header, the way the
/// branch strips it.
#[must_use]
pub fn fatal_note(line: &str) -> String {
    let after = line.chars().skip(4).collect::<String>();
    format!("unrecoverable verification failure: {}", after.trim())
}
