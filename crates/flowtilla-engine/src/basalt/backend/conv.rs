//! Conversation-cache figures for CONV lines.
//!
//! Pure port of the Python `ProcessEngine` bookkeeping in
//! `serve/engine/process.py`: `conversation_facts` (91-101), the CONV
//! reader branch (532-541), the per-spawn reset (`__init__`'s P324-325,
//! re-run by every process start, P468) and the close reset (2240).

use std::sync::Arc;

use tokio::sync::watch;

/// The cell the backend shares its [`ConvFigures`] through: a `watch` sender
/// in an `Arc` (the workspace bans locks - plan §7 - and `SuspendBook`'s
/// `figures` is this same pattern): `send_modify` updates in place and
/// answers synchronously, `borrow` reads a clone.
pub type ConvFiguresCell = Arc<watch::Sender<ConvFigures>>;

/// A fresh cell for one fresh backend: empty figures in a `watch` channel,
/// its receiver dropped (`send_modify` and `borrow` work from the sender).
#[must_use]
pub fn new_cell() -> ConvFiguresCell {
    Arc::new(watch::channel(ConvFigures::default()).0)
}

/// One figure value of a `CONV` line: a plain key parsed as Python `int()`,
/// a key ending in `_ms` parsed as Python `float()`.
///
/// Documented divergences from Python: an int beyond `i64` is skipped
/// (Python's int is unbounded), and non-ASCII digits are not accepted
/// (Python's `int()`/`float()` also read e.g. full-width digits).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ConvValue {
    /// A plain key's `int(v)`.
    Int(i64),
    /// An `_ms` key's `float(v)`.
    Float(f64),
}

/// Python's `conversation_totals` dict: what the `restored` lines summed up
/// since the current engine process was spawned.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ConvTotals {
    /// `restores`: one per line that carried `restored`.
    pub restores: u64,
    /// `restored_tokens`: their `restored` tokens summed.
    pub restored_tokens: i64,
    /// `restored_ms`: their `restored_ms` summed.
    pub restored_ms: f64,
}

/// What `ProcessEngine` keeps of the engine's `CONV ` lines: the cache's
/// latest figures and, once a restore came, their running totals.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ConvFigures {
    /// `self.conversation`: the merged facts, one entry per key, in the
    /// order the keys first appeared (a Python dict's order).
    pub conversation: Vec<(String, ConvValue)>,
    /// `self.conversation_totals`: `None` until the first `restored` line
    /// of the current process.
    pub totals: Option<ConvTotals>,
}

impl ConvFigures {
    /// The CONV branch of `_pump` (P532-541) exactly: merge the line's facts
    /// into `conversation`; when `restored` is among them, add one restore,
    /// its `restored` tokens and its `restored_ms` (0.0 when it is absent).
    pub fn feed(&mut self, line: &str) {
        let facts = conversation_facts(line);
        for (key, value) in &facts {
            match self.conversation.iter_mut().find(|(held, _)| held == key) {
                Some(slot) => slot.1 = *value,
                None => self.conversation.push((key.clone(), *value)),
            }
        }
        if facts.iter().any(|(key, _)| key == "restored") {
            let mut totals = self.totals.unwrap_or_default();
            totals.restores += 1;
            if let Some((_, ConvValue::Int(tokens))) = facts.iter().find(|(key, _)| key == "restored") {
                totals.restored_tokens += tokens;
            }
            // Python's `float(facts.get("restored_ms") or 0.0)`: an absent
            // (or zero) figure adds nothing. A `restored_ms` that is there
            // was parsed as float, so the Int arm cannot be reached.
            let ms = match facts.iter().find(|(key, _)| key == "restored_ms") {
                Some((_, ConvValue::Float(ms))) => *ms,
                Some((_, ConvValue::Int(_))) | None => 0.0,
            };
            totals.restored_ms += ms;
            self.totals = Some(totals);
        }
    }

    /// The close reset (P2240): `conversation` back to empty and the totals
    /// back to `None`.
    pub fn clear(&mut self) {
        self.conversation.clear();
        self.totals = None;
    }

    /// The per-spawn reset: a new engine process starts its figures AND its
    /// restore totals fresh - Python's `__init__`, which every engine process
    /// start re-runs (P468), sets `conversation = {}` (P324) as well as
    /// `conversation_totals = None` (P325).
    pub fn new_process(&mut self) {
        self.conversation.clear();
        self.totals = None;
    }
}

/// `conversation_facts` (P91-101): the words after the first, split on
/// whitespace; a key and value split at the first `=`; a key ending in
/// `_ms` parsed as Python `float()`, any other key as Python `int()`; a
/// word that does not parse is skipped; a key seen twice keeps its first
/// position and its last value, as a Python dict does.
#[must_use]
pub fn conversation_facts(line: &str) -> Vec<(String, ConvValue)> {
    let mut facts: Vec<(String, ConvValue)> = Vec::new();
    for word in line.split_whitespace().skip(1) {
        let (key, value) = word.split_once('=').unwrap_or((word, ""));
        let parsed = if key.ends_with("_ms") {
            python_float(value).map(ConvValue::Float)
        } else {
            python_int(value).map(ConvValue::Int)
        };
        if let Some(value) = parsed {
            match facts.iter_mut().find(|(held, _)| held == key) {
                Some(slot) => slot.1 = value,
                None => facts.push((key.to_string(), value)),
            }
        }
    }
    facts
}

/// Python's `int()` on one already-split word: an optional leading `+`/`-`,
/// ASCII digits with single underscores between digits (`1_000`, but not
/// `_1`, `1_` or `1__0`). An int beyond `i64` is the documented skip.
fn python_int(word: &str) -> Option<i64> {
    let signed = word.starts_with(['+', '-']);
    let body = if signed { &word[1..] } else { word };
    if !valid_digits(body.as_bytes()) {
        return None;
    }
    let plain = body.replace('_', "");
    let text = if signed {
        let sign = &word[..1];
        format!("{sign}{plain}")
    } else {
        plain
    };
    text.parse::<i64>().ok()
}

/// Python's `float()` on one already-split word: `inf`/`infinity`/`nan` with
/// an optional sign, case-insensitive; else an optional sign, digits with
/// underscores and at most one `.`, an optional `e`-exponent - at least one
/// digit somewhere (`.5`, `5.` and `1e3` are Python's, `.` and `1e` are not).
fn python_float(word: &str) -> Option<f64> {
    let negative = word.starts_with('-');
    let body = if word.starts_with(['+', '-']) { &word[1..] } else { word };
    let lower = body.to_ascii_lowercase();
    if lower == "inf" || lower == "infinity" {
        return Some(if negative { f64::NEG_INFINITY } else { f64::INFINITY });
    }
    if lower == "nan" {
        return Some(f64::NAN);
    }
    if !valid_decimal(body.as_bytes()) {
        return None;
    }
    let plain: String = body.chars().filter(|&c| c != '_').collect();
    let text = if negative { format!("-{plain}") } else { plain };
    text.parse::<f64>().ok()
}

/// One run of ASCII digits with single underscores between digits (`1`,
/// `1_000`); empty and misplaced-underscore runs are Python's `ValueError`.
fn valid_digits(bytes: &[u8]) -> bool {
    let mut i = 0;
    let mut digits = 0;
    digits_run(bytes, &mut i, &mut digits) && digits > 0
}

/// The same run for one section of a float, consuming it and counting its
/// digits; the float's integer and exponent sections differ in what an empty
/// run means, so they check the count themselves.
fn digits_run(bytes: &[u8], i: &mut usize, digits: &mut usize) -> bool {
    let mut after_digit = false;
    while *i < bytes.len() {
        if bytes[*i].is_ascii_digit() {
            *digits += 1;
            after_digit = true;
            *i += 1;
        } else if bytes[*i] == b'_' {
            if !after_digit {
                return false;
            }
            after_digit = false;
            *i += 1;
        } else {
            break;
        }
    }
    after_digit
}

/// Python's float grammar on the sign- and inf/nan-free remainder:
/// `[digits][.digits][e[+-]digits]` with at least one digit, the underscores
/// of [`digits_run`], and nothing left over.
fn valid_decimal(bytes: &[u8]) -> bool {
    let mut i = 0;
    let mut digits = 0;
    if bytes.first().is_some_and(u8::is_ascii_digit) && !digits_run(bytes, &mut i, &mut digits) {
        return false;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        if bytes.get(i).is_some_and(|&c| c.is_ascii_digit() || c == b'_') && !digits_run(bytes, &mut i, &mut digits) {
            return false;
        }
    }
    if digits == 0 {
        return false;
    }
    if i < bytes.len() && (bytes[i] | 0x20) == b'e' {
        i += 1;
        if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
            i += 1;
        }
        let mut exp_digits = 0;
        if !digits_run(bytes, &mut i, &mut exp_digits) || exp_digits == 0 {
            return false;
        }
    }
    i == bytes.len()
}
