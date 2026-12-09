//! The per-session usage tally across engine runs (design `logs/briefs/DESIGN-session-core.md`, "tally.rs"):
//! `last`, `read_ms`, the carried draft counts and the first run's reuse (process.py:750-766, 1287-1343).
//!
//! Python keeps `self.last` and `self.read_ms` on the `ProcessEngine`, engine-wide; a batch request that ran in
//! several engine runs reads whatever the last parse left, wherever it came from.  The design's "shared state"
//! trap says: here they are per session.
//!
//! Python's `_note_first_reused` and `_carry_run` compare `last is not last0` — object identity: did this
//! request's run parse a `DONE`/`BDONE` of its own since it started?  A `Last` is a value here, so the identity
//! is modelled by the [`Tally::done_parsed`] flag: set by every parsed `DONE`/`BDONE`, cleared at a run's start
//! by [`Tally::run_started`] (process.py:1302, 1321, 1331).

use super::super::wire::Last;

/// One session's tally: the engine's `self.last` plus the request's carry across runs (process.py:1287-1343).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tally {
    /// `self.last` (process.py:752-766, 1278-1286), as [`super::super::wire::parse_done`] and
    /// [`super::super::wire::bdone_last`] wrote it.
    pub last: Last,
    /// `self.read_ms` (process.py:751): the sum of the `prompt_ms` of every `DONE` this session parsed.
    pub read_ms: f64,
    /// The `carry` list `[drafts_accepted, drafts_offered, windows]` of a multi-run request (process.py:1287).
    pub carry: [i64; 3],
    /// The `first` list of a multi-run request: the first run's `reused` (process.py:1319-1324).
    pub first: Option<i64>,
    /// "this session parsed a `DONE`/`BDONE` since the current run started" — Python's `last is not last0`
    /// (process.py:1302, 1321, 1331).
    updated: bool,
}

impl Tally {
    /// A `DONE` arrived (via [`super::super::wire::parse_done`]): it replaces `last` and its `prompt_ms` joins
    /// `read_ms` (process.py:751-754).  A malformed line never reaches this: Python's `read_ms` moves before
    /// `self.last`, wire.rs answers [`super::super::wire::WireError`] with neither moved.
    pub fn note_done(&mut self, last: Last) {
        self.read_ms += last.prompt_ms.unwrap_or(0.0);
        self.last = last;
        self.updated = true;
    }

    /// A `BDONE` arrived (via [`super::super::wire::bdone_last`]): it replaces `last`; a BDONE says nothing
    /// about the prompt read, so `read_ms` does not move (process.py:1278-1286).
    pub fn note_bdone(&mut self, last: Last) {
        self.last = last;
        self.updated = true;
    }

    /// A new engine run of this request began: Python's `last0` is the `last` of this moment, and until a
    /// `DONE`/`BDONE` parses, `last is last0` (process.py:1302, 1321, 1331).
    pub fn run_started(&mut self) {
        self.updated = false;
    }

    /// Did this session's run parse a `DONE`/`BDONE` of its own?  Python's `last is not last0`, as a flag
    /// (process.py:1321, 1331).
    #[must_use]
    pub fn done_parsed(&self) -> bool {
        self.updated
    }

    /// `_note_first_reused` (process.py:1319-1324): keep the reused-prefix count of the request's first engine
    /// run — later runs find their own prompt in the slot, which is not an earlier cache.  Python's
    /// `isinstance(last, dict)` guard is this type's `reused: Option`; its `last is not last0` is
    /// [`Tally::done_parsed`].
    pub fn note_first_reused(&mut self) {
        if self.first.is_none() && self.updated {
            if let Some(reused) = self.last.reused {
                self.first = Some(reused);
            }
        }
    }

    /// `_carry_run` (process.py:1326-1343): after an engine run — keep the first run's reuse and, at the
    /// request's last run, report that reuse and the prompt-read time of all its runs beside the last run's
    /// counts, then carry the draft counts.  (`is_final` is Python's `final` — Rust reserves that word.)
    pub fn carry_run(&mut self, is_final: bool) {
        self.note_first_reused();
        if is_final && self.updated {
            if let Some(first) = self.first {
                self.last.reused = Some(first);
            }
            if self.read_ms > 0.0 {
                self.last.prompt_ms = Some(self.read_ms);
            }
            self.first = None;
        }
        carry_drafts(&mut self.carry, &mut self.last, is_final);
    }
}

/// `_carry_drafts` (process.py:1287-1307): the run just read adds its draft counts and windows to `carry`; at
/// the request's last run `carry` joins them into `last` and resets.  A run without those keys adds nothing and
/// is added to nothing (the `is not None` guards, process.py:1292-1293).  (`is_final` is Python's `final` —
/// Rust reserves that word.)
pub fn carry_drafts(carry: &mut [i64; 3], last: &mut Last, is_final: bool) {
    if is_final {
        if let (Some(acc), Some(off)) = (last.drafts_accepted, last.drafts_offered) {
            last.drafts_accepted = Some(acc + carry[0]);
            last.drafts_offered = Some(off + carry[1]);
        }
        if let Some(win) = last.windows {
            last.windows = Some(win + carry[2]);
        }
        *carry = [0, 0, 0];
    } else {
        if let (Some(acc), Some(off)) = (last.drafts_accepted, last.drafts_offered) {
            carry[0] += acc;
            carry[1] += off;
        }
        if let Some(win) = last.windows {
            carry[2] += win;
        }
    }
}
