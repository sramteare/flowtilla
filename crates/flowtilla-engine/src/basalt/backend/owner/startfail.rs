//! The engine log's writer and reader halves of a failed start, ported from
//! `serve/engine/process.py` and `serve/engine/progress.py`
//! (`basalt @ 0db0a4faa`): the unparsed stdout line that goes to the log
//! (`log_unparsed`, P141-149) and the start failure's words read back from
//! that log (`engine_error` P507-510 and `start_errors` P513-523,
//! `start_last_line` P37-55 and `start_failure_hint` P19-34 of
//! `serve/engine/progress.py`, used at process.py P431-435).
//!
//! It lives beside [`owner`](super) because the owner thread is the log's
//! other writer: the pump hands its unparsed lines to this thread (the pump
//! thread holds no log path), and they all land in one append-mode file.

use std::io::Write;
use std::path::Path;

/// `serve/util/loglevel.py` `STAMP_FORMAT` `"%m-%d %H:%M:%S "` as the fixed
/// `MM-DD HH:MM:SS ` length the server stamps every engine line it writes
/// into `engine.log` (the same shape `facts.rs` unstamps for the death
/// note; this module's own copy, that one is private).
const STAMP_LEN: usize = 15;

/// The levels of [`engine_line`], the three of `serve/util/loglevel.py`
/// (P20) this reader tells apart.
const INFO: u8 = 0;
const WARN: u8 = 1;
const ERR: u8 = 2;

/// progress.py P15-16: the draft-head failure this hint knows, and its
/// advice when the log states no more.
const DRAFT_HEAD_FAIL: &str = "the draft head does not fit";
const DRAFT_HEAD_HINT: &str = "free VRAM, or run without the drafter (--spec 0)";

/// `serve/util/loglevel.py::unstamp` (P29-32): the line without the time
/// the server put before it; a line without one comes back as it is. The
/// `STAMP` regex shape - `MM-DD HH:MM:SS ` - as two-digit pairs and the
/// separators between them (`facts.rs` matches the same shape position by
/// position for the death note; that helper is private).
fn unstamp(line: &str) -> &str {
    let b = line.as_bytes();
    let two = |i: usize| b.len() > i + 1 && b[i].is_ascii_digit() && b[i + 1].is_ascii_digit();
    let at = |i: usize, c: u8| b.get(i) == Some(&c);
    let stamped = two(0)
        && at(2, b'-')
        && two(3)
        && at(5, b' ')
        && two(6)
        && at(8, b':')
        && two(9)
        && at(11, b':')
        && two(12)
        && at(14, b' ');
    if stamped {
        &line[STAMP_LEN..]
    } else {
        line
    }
}

/// `serve/util/loglevel.py::EngineLine` (P35-38): the parts of an engine
/// log line - its tag, its level, its message without the tag and marker.
struct Parsed<'a> {
    tag: &'a str,
    level: u8,
    text: &'a str,
}

/// `serve/util/loglevel.py::engine_line` (P41-50) without the regex: the
/// two shapes are `LEGACY` `basalt warning: <text>` / `basalt error: <text>`
/// and `ENGINE` `basalt[-xx][ word]*: [warning|error: ]<text>`. The tag can
/// hold no colon, so the first `:` of the line ends it, and everything
/// after `": "` is the optional level marker and the message.
fn engine_line(line: &str) -> Option<Parsed<'_>> {
    let line = unstamp(line);
    if let Some(text) = line.strip_prefix("basalt warning: ") {
        return Some(Parsed {
            tag: "basalt",
            level: WARN,
            text,
        });
    }
    if let Some(text) = line.strip_prefix("basalt error: ") {
        return Some(Parsed {
            tag: "basalt",
            level: ERR,
            text,
        });
    }
    let colon = line.find(':')?;
    if !line[colon + 1..].starts_with(' ') || !tag_ok(&line[..colon]) {
        return None;
    }
    let rest = &line[colon + 2..];
    let (level, text) = match rest.strip_prefix("warning: ") {
        Some(text) => (WARN, text),
        None => match rest.strip_prefix("error: ") {
            Some(text) => (ERR, text),
            None => (INFO, rest),
        },
    };
    Some(Parsed {
        tag: &line[..colon],
        level,
        text,
    })
}

/// The `ENGINE` tag shape `basalt(?:-[a-z]+)?(?: [\w-]+)*` (loglevel.py
/// P22): `basalt`, one optional lowercase-hyphen suffix, then space-
/// separated words of word-chars and dashes.
fn tag_ok(tag: &str) -> bool {
    let Some(rest) = tag.strip_prefix("basalt") else {
        return false;
    };
    let mut rest = rest;
    if let Some(suf) = rest.strip_prefix('-') {
        let cut = suf.find(|c: char| !c.is_ascii_lowercase()).unwrap_or(suf.len());
        if cut == 0 {
            return false;
        }
        rest = &suf[cut..];
    }
    while !rest.is_empty() {
        let Some(word) = rest.strip_prefix(' ') else {
            return false;
        };
        let end = word.find(' ').unwrap_or(word.len());
        let word = &word[..end];
        if word.is_empty() || !word.chars().all(|c| c.is_alphanumeric() || c == '_' || c == '-') {
            return false;
        }
        rest = &word[word.len()..];
    }
    true
}

/// progress.py `start_errors` (P513-523) over its `engine_error` (P507-510):
/// the engine's error lines this start wrote to its log, deduplicated in
/// order (the `dict.fromkeys` of process.py P432), as the words the start
/// failure is made of.
fn start_errors(content: &str) -> Vec<String> {
    let mut seen: Vec<String> = Vec::new();
    for line in content.lines() {
        if let Some(e) = engine_line(unstamp(line.trim())) {
            let text = e.text.trim();
            if e.level == ERR && !text.is_empty() && !seen.iter().any(|x| x == text) {
                seen.push(text.to_string());
            }
        }
    }
    seen
}

/// progress.py `start_last_line` (P37-55): the last meaningful log line of
/// this start without its prefix - warnings skipped, plain lines as they
/// stand, engine lines by their text; `""` when none. The 64 KiB tail and
/// its dropped half-line are the Python's (its `log_start` of this port is
/// 0, see `start_error_text`).
fn start_last_line(content: &str) -> Option<String> {
    const TAIL: usize = 64 * 1024;
    let bytes = content.as_bytes();
    let (tail, cut) = if bytes.len() > TAIL {
        let mut start = bytes.len() - TAIL;
        while start < bytes.len() && !content.is_char_boundary(start) {
            start += 1;
        }
        (&content[start..], true)
    } else {
        (content, false)
    };
    let mut lines: Vec<&str> = tail.lines().collect();
    if cut && !lines.is_empty() {
        lines.remove(0);
    }
    for line in lines.iter().rev() {
        let x = unstamp(line.trim());
        if x.is_empty() {
            continue;
        }
        match engine_line(x) {
            None => return Some(x.to_string()),
            Some(e) if e.level != WARN => return Some(e.text.to_string()),
            Some(_) => {}
        }
    }
    None
}

/// progress.py `start_failure_hint` (P19-34): the MTP draft-head advice,
/// `""` for every other failure. The text is appended after the reason
/// (process.py P435).
fn start_failure_hint(content: &str) -> String {
    if !content.contains(DRAFT_HEAD_FAIL) {
        return String::new();
    }
    let said: Vec<&str> = content
        .lines()
        .filter_map(|x| engine_line(x.trim()))
        .filter(|e| e.tag == "basalt mtp" && (e.text.contains("draft head over") || e.text.contains("hint:")))
        .map(|e| e.text)
        .collect();
    let said = if said.is_empty() {
        format!("Hint: {DRAFT_HEAD_HINT}")
    } else {
        said.join(" ")
    };
    format!(". mtp: {DRAFT_HEAD_FAIL}. {said}")
}

/// process.py P431-435: the words of a start that died before READY -
/// `"; "` over the distinct engine error lines, else the log's last
/// meaningful line, else the reader's trailing `ERR` (a port fallback: the
/// Python reads only the log here - see the run's report), else the bare
/// default - plus `start_failure_hint`. The port has no per-start log
/// offset, so the whole (rotate-at-start) log is read where the Python
/// reads from `log_start`; `start_last_line` caps at its tail either way.
pub(crate) fn start_error_text(log_path: &Path, last_err: Option<&str>) -> String {
    let content = std::fs::read(log_path).map_or(String::new(), |bytes| String::from_utf8_lossy(&bytes).into_owned());
    let errors = start_errors(&content);
    let mut reason = if errors.is_empty() {
        start_last_line(&content)
            .or_else(|| last_err.map(str::to_string))
            .unwrap_or_else(|| "the engine exited before it was ready".to_string())
    } else {
        errors.join("; ")
    };
    reason.push_str(&start_failure_hint(&content));
    reason
}

/// `log_unparsed` (process.py P141-149): "Write an engine stdout line the
/// server does not parse to the engine log, as it came" - the line as the
/// `engine_line` framing left it, plus the newline the Python adds when the
/// line has none (P146). The predicate is
/// [`super::super::reader::logged_unparsed`]; a log that cannot be written
/// is passed over exactly like Python's `except (OSError, ValueError)`
/// (P148 - the log is gone, the engine is being replaced).
pub(crate) fn append_unparsed(log_path: &Path, line: &str) {
    let Ok(mut log) = std::fs::OpenOptions::new().create(true).append(true).open(log_path) else {
        return;
    };
    let _ = log.write_all(line.as_bytes());
    if !line.ends_with('\n') {
        let _ = log.write_all(b"\n");
    }
    let _ = log.flush();
}

/// The lines the READY handshake collected with `logged_unparsed` (the
/// `_ready_pump` half of P502-503), appended when the start comes back,
/// whatever it says. The handshake thread holds no log path and the pump
/// thread starts only after READY, so the port writes them here, once, in
/// read order - before the failed start reads its words back from the log.
pub(crate) fn flush_unparsed(log_path: &Path, lines: &[String]) {
    for line in lines {
        append_unparsed(log_path, line);
    }
}
