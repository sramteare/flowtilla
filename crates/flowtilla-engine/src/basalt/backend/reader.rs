//! Where each engine stdout line goes: a pure port of `serve/engine/process.py`
//! `_pump` (process.py:513-583).  One line in, its destination out - no I/O, no
//! tasks, no threads.
//!
//! The Python re-checks `self.proc is proc` before touching shared state
//! (process.py:524, 528, 532, 543, 547, 558, 565, 575) so a killed engine's
//! pump cannot mark its successor; a pure router has no successor to guard
//! against, so those guards and the terminate/queue puts are the caller's
//! (the backend glue), and what is left is `route`, the progress and slot-end
//! stamps, and the EOF fold in [`ReaderState`].
//!
//! Line numbers below are process.py lines as read with
//! basalt @ 0db0a4faa, `serve/engine/process.py` 513-590.

use crate::basalt::wire;

/// `serve/engine/console.py:23` `LINES`, imported as `CONSOLE_LINES` (process.py:60).
const CONSOLE_LINES: [&str; 3] = ["XSLOT ", "XMAP ", "XGAP "];

/// `PROTOCOL_LINES` (process.py:137-138): the prefixes `log_unparsed` never logs.
/// `WAIT ` is from basalt v0.12.0 `serve/engine/process_lines.py::PROTOCOL_LINES`.
const PROTOCOL_LINES: [&str; 30] = [
    wire::AUTO_FLAGS,
    "INFO ",
    "CONV ",
    "READY",
    "T ",
    "P ",
    "PP ",
    "PL ",
    "PT ",
    "RESUME ",
    "REUSED ",
    "DONE",
    "ERR",
    "PROMPT ",
    "PMATCH ",
    "BADM ",
    "BWAIT ",
    "WAIT ",
    "BT ",
    "BP ",
    "BDONE ",
    "YIELDED ",
    "VRAM ",
    "TRACE ",
    "CACHE ",
    "ENC ",
    "VIDEO ",
    "XSLOT ",
    "XMAP ",
    "XGAP ",
];

/// Where a single engine stdout line belongs.  The queue puts and the
/// terminate on `Fatal` (process.py:546-557) are the caller's; `route` only
/// names the destination.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Dest {
    /// `auto flags: ` (process.py:521-522): printed once before READY, never a reply line.
    Drop,
    /// `INFO ` (process.py:523-526): the facts as `info_facts` reads them
    /// (process.py:109-115), values kept as strings as [`wire::facts`] writes them.
    Info(Vec<(String, String)>),
    /// A console line, `XSLOT `/`XMAP `/`XGAP ` (process.py:527-530).
    Console,
    /// `CONV ` (process.py:531-541).
    Conv,
    /// `TRACE ` (process.py:542-545).
    Trace,
    /// The `CACHE CLEAR` answer (`serve/engine/process_run.py::EngineRun.read_output`).
    Cache,
    /// `WAIT ` (basalt v0.12.0 `serve/engine/process_run.py::EngineRun.read_output`):
    /// the scheduler's heartbeat while a slot
    /// waits for KV room. No queue; it stamps `batch_progress` whether or not the engine is batched.
    Wait,
    /// A `FATAL_PREFIXES` line (process.py:546-554): the reader stops -
    /// terminate, publish EOF, never the trailing `DONE`.
    Fatal,
    /// `PROMPT ` (process.py:555-557): the prompt queue.
    Prompt,
    /// A batch slot's own queue, `BT `/`BP `/`BDONE ` with a usable index
    /// (process.py:560-568).
    Slot(usize),
    /// An `ENC OK `/`ENC ERR ` line (`MV1b` slice 5): the encode waiter's own
    /// queue. Python's `_pump` puts these in `self.lines` (process.py:571) and
    /// its service FIFO guarantees only the encode caller reads them - it holds
    /// the FIFO and the control lines across `_encode` (process.py:930-965).
    /// Rust has no FIFO to hold, so the replies get a queue of their own: they
    /// can never land in `pending_ctl`, be dropped by the `ctl_pending` rule
    /// (`session_run_ctl.rs`) or reach a request's core.
    Enc,
    /// Everything else: the control queue (process.py:571).
    Ctl,
}

/// One line's destination and the two side effects `_pump` stamps while
/// routing it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Routed {
    /// Where the line goes.
    pub dest: Dest,
    /// `self.batch_progress = time.monotonic()` (process.py:558-559): stamped
    /// for every line that gets past the `PROMPT ` check while the engine is
    /// batched (`slot_q` non-empty).
    pub progress: bool,
    /// `self.slot_ends += 1` (process.py:563-567): set for a `BDONE ` line
    /// that reached its slot.
    pub slot_end: bool,
}

/// `_pump`'s per-line body (process.py:519-571) in Python's statement order.
/// `line` is one framed line as it comes off stdout; [`wire::unframe`] applies
/// `engine_line` (process.py:104-106).  `batch_slots` is `len(slot_q)`: 0
/// means the engine runs solo, so `slot_q` is false and nothing stamps or
/// routes to a slot (process.py:558, 560).
#[must_use]
pub fn route(line: &str, batch_slots: usize) -> Routed {
    let s = wire::unframe(line);
    let plain = |dest| Routed {
        dest,
        progress: false,
        slot_end: false,
    };
    if s.starts_with(wire::AUTO_FLAGS) {
        return plain(Dest::Drop);
    }
    if s.starts_with("INFO ") {
        return plain(Dest::Info(wire::facts(s)));
    }
    if CONSOLE_LINES.iter().any(|p| s.starts_with(p)) {
        return plain(Dest::Console);
    }
    if s.starts_with("CONV ") {
        return plain(Dest::Conv);
    }
    if s.starts_with("TRACE ") {
        return plain(Dest::Trace);
    }
    if s.starts_with("CACHE ") {
        return plain(Dest::Cache);
    }
    if wire::FATAL_PREFIXES.iter().any(|p| s.starts_with(p)) {
        return plain(Dest::Fatal);
    }
    if s.starts_with("PROMPT ") {
        return plain(Dest::Prompt);
    }
    // basalt v0.12.0 serve/engine/process_run.py::EngineRun.read_output:
    // `if line.startswith("WAIT "): self.batch_progress = time.monotonic();
    // continue` - before the slot routing, into no queue, stamped even when the engine runs solo.
    if s.starts_with("WAIT ") {
        return Routed {
            dest: Dest::Wait,
            progress: true,
            slot_end: false,
        };
    }
    let progress = batch_slots > 0;
    // `MV1b` slice 5: the encode replies get their own queue (the `Dest::Enc`
    // doc): Python routes them to `self.lines` (process.py:571) behind its FIFO,
    // the progress stamp of every line past the `PROMPT ` check applies to them
    // as ever (process.py:558-559), and the batch-slot check above never matches
    // them (`BT `/`BP `/`BDONE ` heads only). Fix 1: the space is the payload's
    // DELIMITER, not part of the head - a bare `ENC OK` (a truncated reply) goes
    // to the encode queue like the rest, where its parse answers nothing and the
    // line is dropped, exactly as Python's `_encode` read loop reads past a line
    // that is neither reply (P948-962); sending it to `pending_ctl` instead
    // would hand it to the next request's core as a control line.
    if s.starts_with("ENC OK") || s.starts_with("ENC ERR") {
        return Routed {
            dest: Dest::Enc,
            progress,
            slot_end: false,
        };
    }
    if batch_slots > 0 && (s.starts_with("BT ") || s.starts_with("BP ") || s.starts_with("BDONE ")) {
        if let Some(slot) = slot_index(s, batch_slots) {
            return Routed {
                dest: Dest::Slot(slot),
                progress,
                slot_end: s.starts_with("BDONE "),
            };
        }
    }
    Routed {
        dest: Dest::Ctl,
        progress,
        slot_end: false,
    }
}

/// `slot_q[int(line.split()[1])]` (process.py:562) resolved against `slot_q`.
/// A missing field is Python's `IndexError`, an unparsable word its
/// `ValueError` - both let the line fall through, so `None`.  Python indexes
/// lists from the end with negatives: `slot_q[-k]` is the k-th last slot and
/// only `|idx| >= len(slot_q)` raises; an index over `i64` bounds is out of
/// range either way, where Python grows its int and still raises
/// `IndexError`.
fn slot_index(line: &str, batch_slots: usize) -> Option<usize> {
    let word = *wire::py_split(line).get(1)?;
    let idx = py_int(word)?;
    let count = i64::try_from(batch_slots).unwrap_or(i64::MAX);
    if idx < 0 {
        usize::try_from(count.checked_add(idx)?).ok()
    } else if idx < count {
        usize::try_from(idx).ok()
    } else {
        None
    }
}

/// Python's `int(s)` for the spellings an engine writes: one optional sign,
/// ASCII digits, and single underscores only between two digits (`int("1_0")`
/// is 10, `int("_1")`, `int("1_")`, `int("1__0")` and a digit run over
/// `i64` bounds raise or are out of range, which `slot_index` treats the
/// same as a fall-through.  A private port mirroring `wire.rs`'s private
/// helper, written here because that one is not `pub`.
fn py_int(word: &str) -> Option<i64> {
    let negative = word.starts_with('-');
    let digits = word.strip_prefix(['-', '+']).unwrap_or(word);
    let mut after_digit = false;
    for c in digits.chars() {
        after_digit = match c {
            '_' => {
                if !after_digit {
                    return None;
                }
                false
            }
            '0'..='9' => true,
            _ => return None,
        };
    }
    if !after_digit {
        return None;
    }
    let plain: String = digits.chars().filter(|&c| c != '_').collect();
    let value = plain.parse::<i64>().ok()?;
    if negative {
        value.checked_neg()
    } else {
        Some(value)
    }
}

/// What `_pump`'s `finally` (process.py:574-583) knows at EOF: the last line
/// read, remembered only in the shape EOF needs it (a trailing `ERR`), and
/// whether the output closed.
#[derive(Clone, Debug, Default)]
pub struct ReaderState {
    last_line_err: Option<String>,
    ended: bool,
}

impl ReaderState {
    /// Note one line as it was read (`engine_line`d, process.py:519).  Like
    /// Python's `line` variable (process.py:518) each line replaces the last,
    /// so only a trailing `ERR` survives: `self.last_err = line[4:].strip()`
    /// when the last line starts with `ERR` (process.py:577-578).
    pub fn note_line(&mut self, line: &str) {
        let s = wire::unframe(line);
        self.last_line_err = s
            .starts_with("ERR")
            .then(|| s.chars().skip(4).collect::<String>().trim().to_string());
    }

    /// EOF: `self.ended = True` (process.py:576) and the answer to
    /// "why did it exit" - the trailing `ERR` line's text, `None` when the
    /// last line read was no `ERR` or there was no line at all
    /// (process.py:575-578).
    #[must_use]
    pub fn on_eof(&mut self) -> Option<String> {
        self.ended = true;
        self.last_line_err.clone()
    }

    /// Whether output closed.
    #[must_use]
    pub fn ended(&self) -> bool {
        self.ended
    }
}

/// `log_unparsed`'s predicate (process.py:143): an engine line goes to the
/// engine log unless it starts with a `PROTOCOL_LINES` prefix or strips to
/// nothing.  The `hasattr(log, "write")` half is the log object's business.
#[must_use]
pub fn logged_unparsed(line: &str) -> bool {
    let s = wire::unframe(line);
    PROTOCOL_LINES.iter().all(|p| !s.starts_with(p)) && !s.trim().is_empty()
}

/// EU2 step B: whether an unparsed line's FIRST whitespace-separated word looks like a protocol
/// word this router does not know - upper-case letters, digits and underscore only, at least three
/// of them, nothing else in the word (`ENCM 3 ok`, `SVM1 x`, `PMATCH2 1`, `ABC_1`; not `CUDA:`,
/// `Loading model`, `WARNING: x`, `ab`, `""`, `Ab3`).  A new engine's protocol word is the shape a
/// missed engine change takes on the wire; [`logged_unparsed`] says the line is the engine's to
/// say, this says which of them are words of a protocol.  [`not_understood`] asks it of a
/// first word, after the known-word check, and counts one `unknown_word` per such line.
#[must_use]
pub fn unknown_protocol_word(line: &str) -> bool {
    let Some(word) = line.split_whitespace().next() else {
        return false;
    };
    let mut chars = word.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_ascii_uppercase() {
        return false;
    }
    let mut len = 1;
    for c in chars {
        if !(c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_') {
            return false;
        }
        len += 1;
    }
    len >= 3
}

/// EU2 fix 2: what a line that is not understood is. `Malformed` - a known
/// protocol word whose reply [`wire::EngineLine::parse`] refuses (`Other`, or
/// a `Pmatch` with an `Err` entry); `UnknownWord` - a first word of the
/// protocol-word shape that no known word matches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NotUnderstood {
    /// A known word, a reply that does not read.
    Malformed,
    /// A word of protocol shape, known to no word.
    UnknownWord,
}

/// EU2 fix 2: classify one engine line as not understood, or `None` when it
/// is understood (or is not the engine's protocol at all). The first
/// whitespace-separated word of the unframed line decides, by whole-word
/// equality against the known words - never by prefix, so `DONE_EXTRA`
/// is not `DONE` and `READY2` is not `READY`. A known word counts only
/// when `parse` refuses it (`Other`) or yields a `Pmatch` with an `Err` entry;
/// tolerated parses (`P`, `RESUME`, `BP 0`) are understood. Otherwise a
/// first word of the [`unknown_protocol_word`] shape is an unknown word,
/// except `CUDA`, engine chatter of that shape. The caller counts the
/// result once per line, in the one place for its phase.
#[must_use]
pub fn not_understood(line: &str) -> Option<NotUnderstood> {
    not_understood_with(line, true)
}

/// [`not_understood`] under a wire profile: on a profile without the
/// `PMATCH` `:turn` form (`pmatch_turn` false), an entry ending `:turn` is
/// malformed, as any `Err` entry is.
#[must_use]
pub fn not_understood_with(line: &str, pmatch_turn: bool) -> Option<NotUnderstood> {
    let s = wire::unframe(line);
    // basalt v0.12.0 serve/engine/process_run.py::EngineRun.read_output reads no field of a `WAIT ` heartbeat:
    // any such line is understood.
    // `route` swallows it (`Dest::Wait`), so it never reaches `EngineLine::parse` or a session; a bare `WAIT`
    // (no fields) still goes on below as the known word whose reply does not read.
    if s.starts_with("WAIT ") {
        return None;
    }
    let word = s.split_whitespace().next()?;
    let known = PROTOCOL_LINES
        .iter()
        .chain(CONSOLE_LINES.iter())
        .any(|p| p.trim_end() == word)
        || wire::AUTO_FLAGS.trim_end() == word;
    if known {
        // A `Pmatch` is malformed when ANY entry is `Err`, even past the batch the
        // session would read: that is a wire fact, not the session's meet.
        let parsed = wire::EngineLine::parse(s);
        let malformed = matches!(parsed, wire::EngineLine::Other(_))
            || matches!(&parsed, wire::EngineLine::Pmatch { entries, .. }
                if entries.iter().any(Result::is_err)
                    || (!pmatch_turn && entries.iter().any(|entry| entry.as_ref().is_ok_and(|e| e.turn))));
        return malformed.then_some(NotUnderstood::Malformed);
    }
    if word != "CUDA" && unknown_protocol_word(word) {
        return Some(NotUnderstood::UnknownWord);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::{not_understood, unknown_protocol_word, NotUnderstood};

    /// EU2 step B: the first-word predicate, on every shape the brief names.
    #[test]
    fn not_understood_first_word_predicate() {
        for line in ["ENCM 3 ok", "SVM1 x", "PMATCH2 1", "ABC_1", "ENCM", "  PMATCH 7 3:4"] {
            assert!(unknown_protocol_word(line), "{line:?} is a protocol word");
        }
        for line in [
            "CUDA:",
            "Loading model",
            "WARNING: x",
            "ab",
            "",
            "Ab3",
            "a",
            "AB",
            "EN-CM 1",
            "EN CM 1",
        ] {
            assert!(!unknown_protocol_word(line), "{line:?} is not a protocol word");
        }
    }

    #[test]
    fn not_understood_malformed_known_words() {
        for line in [
            "INFO",
            "PROMPT",
            "PMATCH",
            "ENC",
            "VRAM",
            "PMATCH 1 3:4:turnX",
            "PROMPT x",
            "BDONE 0 x",
            "BT 0 x",
            "BP x 1 0.5",
            "BADM 0 x",
            "BWAIT x",
            "DONE x",
            "READY x",
            "  BDONE 0 x",
            "PMATCH x 1:2",
            "T",
            "  PMATCH 1 3:4:turnX",
        ] {
            assert_eq!(
                not_understood(line),
                Some(NotUnderstood::Malformed),
                "{line:?} is malformed"
            );
        }
    }

    #[test]
    fn not_understood_wait_is_understood() {
        for line in ["WAIT 0 5", "WAIT x"] {
            assert_eq!(not_understood(line), None, "{line:?} is understood");
        }
        assert_eq!(not_understood("WAIT"), Some(NotUnderstood::Malformed));
    }

    #[test]
    fn not_understood_unknown_words() {
        for line in [
            "DONE_EXTRA 1",
            "ERR_NEW x",
            "READY2 foo",
            "ENCM 3 ok",
            "SVM1 x",
            "PMATCH2 1",
        ] {
            assert_eq!(
                not_understood(line),
                Some(NotUnderstood::UnknownWord),
                "{line:?} is an unknown protocol word"
            );
        }
    }

    #[test]
    fn not_understood_none_for_chatter_and_valid_lines() {
        for line in [
            "CUDA error: x",
            "Loading model",
            "",
            "  ",
            "PMATCH 1 3:4 5:6:turn",
            "DONE 5 100 1.5 2.0 stop",
            "READY 4096",
            "ERR context_kv_room",
            "XSLOT 0 8 3 100 50 20 1.5",
            "INFO engine=stub batch_slots=2",
            "BDONE 0 1 stop 1.0",
            "BT 0 1 2",
            "P 1 x",
            "RESUME x",
            "BP 0",
            "ERR boom",
            "auto flags: --x 1",
        ] {
            assert_eq!(not_understood(line), None, "{line:?} is not not-understood");
        }
        assert_eq!(not_understood("ENCM"), Some(NotUnderstood::UnknownWord));
        // parse is not trimmed: a leading-whitespace INFO is refused as Other.
        assert_eq!(not_understood("  INFO engine=stub"), Some(NotUnderstood::Malformed));
    }

    /// A `:turn` entry is understood on a `:turn` profile and malformed on one
    /// without it; a plain entry is understood on both.
    #[test]
    fn not_understood_with_turn_profile() {
        use super::not_understood_with;
        assert_eq!(not_understood_with("PMATCH 1 3:4:turn", true), None);
        assert_eq!(
            not_understood_with("PMATCH 1 3:4:turn", false),
            Some(NotUnderstood::Malformed)
        );
        assert_eq!(not_understood_with("PMATCH 1 3:4", false), None);
    }
}
