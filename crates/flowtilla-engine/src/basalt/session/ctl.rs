//! The control-line runner every batch run uses: a port of `_control` (P1070-1164)
//! (design `logs/briefs/DESIGN-session-core.md`, "ctl.rs"; `_drain_control` is [`drain`](super::drain)).
//!
//! [`CtlRun`] is the `while True` loop of `_control` as a state machine: every point where the
//! Python suspends — a line off the control stream, a poll timeout, the cancel and `stop_soon`
//! events — is an [`Input`] to [`CtlRun::step`], which answers with the [`CtlEvent`]s the
//! generator yielded (`None` heartbeats and `False` tokens map to [`CtlEvent::Heartbeat`] and
//! [`CtlEvent::Token`]) or the [`CtlEnd`] it returned or raised.  The STOP rules are exactly
//! Python's: `stop_soon` in solo mode (P1080-1082), cancel at a poll (P1102-1104 — an
//! [`Input::Cancel`] *is* that poll, the event is polled within 0.5 s), cancel or `stop_when`
//! at a `T` (P1103-1105) and cancel at `PP`/`PL` (P1119-1121, 1126-1128); the STOP goes once.
//! The `T` that carries a stop is still yielded (P1101-1106: `on_token` runs before the check),
//! which is the batch half of invariant 2 — at most that one T, the engine writing nothing more
//! after the STOP.
//!
//! Python's `idle()` (P1094) has no caller in part A and nothing to do here, so it becomes an
//! output the caller acts on: [`CtlEvent::Idle`] on a [`Input::Tick`] with no line, emitted only
//! when the run was created `idle`.  Silence runs from `max(heard, batch_progress)`
//! (P1083-1086) — the board's `progress_at`, through [`Allowance::expired`]; `allow == 0` waits
//! forever.  Python's `_batch_timeout` kills the engine and raises `EngineSilent`, so the silent
//! end is [`CtlEnd::Silent`]: the caller ends the request with it plus [`KillEngine`], no STOP,
//! no drain, and no PFREE (the killed engine fails the `finally`'s `alive()` check, P1436).
//!
//! [`Input::Eof`] maps `line is None` (P1099-1100: `raise self._died()`); a malformed
//! `PP`/`PL`/`BADM`/`BWAIT` reaches the run as [`EngineLine::Other`] whose prefix Python still
//! dispatches on, so those prefixes are re-checked there (a malformed `DONE`/`T`/`ERR`-family
//! line Python raises on mid-loop is treated as quiet noise, the crate's standing deviation).
//! A pre-set `cancel` acts as Python's would — at the first poll or `T`/`PP`/`PL` line, not at
//! the loop top, where only `stop_soon` is checked.

use super::super::wire::{EngineErr, EngineLine as L, Logprobs};
use super::allow::Allowance;
use super::tally::Tally;
use super::{last_of_done, Input as I, Now, ReadNote, SlotBoard};

/// Why the engine goes when a batch wait ends silent: `_mark_silent`'s note (P2171-2172).
pub const LOST_STEP: &str = "the engine and the server lost step (engine_silence_s, 0 = wait forever)";

/// The silent control read: `_batch_timeout(proc, "the engine stopped answering a batch
/// admission or solo run")` (P1131-1133) with its `; the server ended the engine` suffix (P1068).
pub const CTL_SILENT: &str = "the engine stopped answering a batch admission or solo run; the server ended the engine";

/// The consumer's three events: Python's polled `threading.Event`s `cancel` and `stop_soon`,
/// and the generator close - Python raises `GeneratorExit` at the next suspension, the glue
/// records it here to end the request at the same place.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PollEvents {
    pub cancel: bool,
    pub stop_soon: bool,
    pub left: bool,
}

/// What one input to [`CtlRun::step`] produced that did not end the read.
#[derive(Clone, Debug, PartialEq)]
pub enum CtlEvent {
    /// The one `STOP` this read may send (P1081, 1104, 1120, 1127).
    Stop,
    /// One token with the `P` line that preceded it, if any (P1096-1106).
    Token { id: i64, logprobs: Option<Logprobs> },
    /// The 10 s heartbeat of a quiet poll, and what a `PP`/`PL` always yields (P1094-1095, 1121, 1128).
    Heartbeat,
    /// A read-progress note of a `PP`/`PL` line (the `_note_read`/`_note_live` of P1110, 1124).
    Progress(ReadNote),
    /// Python's `idle()` call (P1094): a poll that saw no line, for the caller to act on.
    Idle,
    /// `YIELDED <slot> <read>` after a BYIELD — noted, the read goes on (P1151-1153).
    Yielded { slot: i64, read: i64 },
}

/// How the control read ended: what `_control` returned or raised.
#[derive(Clone, Debug, PartialEq)]
pub enum CtlEnd {
    /// `DONE` in solo mode (P1155-1157); its fields went into the caller's tally.
    Done,
    /// `BADM <slot> <code>` (P1146-1150): `cont` for codes 1 and 2, `no_token_yet` for code 2.
    Badm { cont: bool, no_token_yet: bool },
    /// `BWAIT <slot>`: no KV room now, nothing ran (P1142-1144).
    Bwait,
    /// `ERR` (P1154-1156): `ctl_erred` went true and no DONE follows — no STOP, no drain.
    Err(EngineErr),
    /// The silence allowance ran out (P1083-1086): the engine is doomed.
    Silent,
    /// The engine died mid-read (`line is None`, P1099-1100).
    Died,
}

/// One `_control` read over the control lines (P1070-1164).
#[derive(Clone, Debug)]
pub struct CtlRun {
    /// `_ctl_mode == "solo"`: DONE ends the read and `stop_soon` sends the STOP (P1080, 1155-1157).
    solo: bool,
    /// Whether this read has an `idle()` to run at a quiet poll (P1094).
    wants_idle: bool,
    allow: Allowance,
    /// `stopped`: the STOP has gone, and only one ever goes (P1078).
    stopped: bool,
    /// The polled `cancel`/`stop_soon` events (P1080, 1102, 1103).
    events: PollEvents,
    /// `lp`: the `P` line of the next `T` line (P1086, 1101).
    lp: Option<Logprobs>,
    /// The `CtlEnd` once returned: the read is mute after it, and `_ctl_erred` is its `ERR`
    /// or its timeout (P1133, 1155).
    end: Option<CtlEnd>,
    /// The `batch_progress` of the last step.  Only the board's live value decides the expiry;
    /// the snapshot keeps `deadline()` honest — the board's `progress_at` never moves back, so
    /// the snapshot is never later than the real expiry (invariant 5).
    progress_at: Option<Now>,
}

impl CtlRun {
    /// The read starts at `now` with `prompt_len` (the `size()` of P1077 as `prompt_len`) sizing
    /// the first allowance.  The events may already be set — Python finds the flags set at its
    /// loop top, where `stop_soon` sends the STOP at once (P1080-1082) and cancel waits for the
    /// first poll or line.  The initial control events, if any, come back too.
    #[must_use]
    pub fn new(
        solo: bool,
        silence_s: f64,
        prompt_len: i64,
        now: Now,
        idle: bool,
        flags: PollEvents,
    ) -> (Self, Vec<CtlEvent>) {
        let mut run = Self {
            solo,
            wants_idle: idle,
            allow: Allowance::control(silence_s, prompt_len, now),
            stopped: false,
            events: flags,
            lp: None,
            end: None,
            progress_at: None,
        };
        let mut events = Vec::new();
        if flags.stop_soon && solo {
            run.send_stop(&mut events);
        }
        (run, events)
    }

    /// Feed one input.  `stop_when` is the solo run's `others()` (P1526-1528), read at the `T`
    /// lines like Python calls it; the board gives the live `batch_progress` and the waiting
    /// count.  `Some(end)` ends the read; after it the run is mute.
    pub fn step(
        &mut self,
        now: Now,
        input: I,
        board: &SlotBoard,
        stop_when: &dyn Fn(&SlotBoard) -> bool,
        tally: &mut Tally,
        events: &mut Vec<CtlEvent>,
    ) -> Option<CtlEnd> {
        if self.end.is_some() {
            return None;
        }
        self.progress_at = board.progress_at;
        match input {
            I::StopSoon => {
                self.events.stop_soon = true;
                if self.solo {
                    self.send_stop(events); // P1080-1082, the poll sees the flag set
                }
                None
            }
            I::Cancel => {
                self.events.cancel = true;
                self.send_stop(events); // the poll that saw the cancel event (P1102-1104)
                None
            }
            I::Tick => self.on_tick(now, events),
            I::Eof => Some(self.finish(CtlEnd::Died)), // `line is None` (P1099-1100)
            I::Ctl(line) => self.on_line(now, line, board, stop_when, tally, events),
            // the control read reads none of these; a consumer close ends the run through the
            // caller's finally, and a stray slot or prompt line is not even noise
            I::Slot(_) | I::Prompt(_) | I::BoardChanged | I::ConsumerLeft => None,
        }
    }

    /// The earliest of the silence expiry and the next heartbeat; `None` only once the read
    /// ended — the heartbeat always comes (invariant 5: never later than the real expiry).
    #[must_use]
    pub fn deadline(&self) -> Option<Now> {
        if self.end.is_some() {
            return None;
        }
        [self.allow.deadline(self.progress_at), Some(self.allow.beat_deadline())]
            .into_iter()
            .flatten()
            .min()
    }

    /// Whether the read ended (its `CtlEnd` was returned).
    #[must_use]
    pub fn finished(&self) -> bool {
        self.end.is_some()
    }

    /// `_ctl_erred` (P1133, 1155): the ERR or the timeout that ended it.
    #[must_use]
    pub fn ctl_erred(&self) -> bool {
        matches!(self.end, Some(CtlEnd::Err(_) | CtlEnd::Silent))
    }

    /// The poll timeout of P1088-1095, in Python's order: the expiry raise, the cancel STOP,
    /// `idle()`, the 10 s heartbeat.
    fn on_tick(&mut self, now: Now, events: &mut Vec<CtlEvent>) -> Option<CtlEnd> {
        if self.allow.expired(now, self.progress_at) {
            return Some(self.finish(CtlEnd::Silent)); // the timeout sets _ctl_erred too (P1133)
        }
        self.send_stop_if_cancel(events); // P1102-1104
        if self.wants_idle {
            events.push(CtlEvent::Idle); // P1094
        }
        if self.allow.beat_due(now) {
            self.allow.beat(now);
            events.push(CtlEvent::Heartbeat); // P1094-1095
        }
        None
    }

    /// One line off the control stream (P1092-1157).  Every line counts as output: `heard` and
    /// the heartbeat move, `P` and `RESUME` included (P1092).
    fn on_line(
        &mut self,
        now: Now,
        line: L,
        board: &SlotBoard,
        stop_when: &dyn Fn(&SlotBoard) -> bool,
        tally: &mut Tally,
        events: &mut Vec<CtlEvent>,
    ) -> Option<CtlEnd> {
        self.allow.heard(now);
        match line {
            L::Logprobs(lp) => {
                self.lp = lp; // the P line of the next T (P1101)
                None
            }
            L::Token(id) => {
                self.allow.on_token(); // the answer began (P1102)
                if self.stop_needed(board, stop_when) {
                    self.send_stop(events); // P1103-1105
                }
                events.push(CtlEvent::Token {
                    id,
                    logprobs: self.lp.take(),
                }); // the T that carried the stop is still yielded
                None
            }
            L::Pp { read, total, ms, tok_s } => {
                self.allow.on_pp(read, tok_s.unwrap_or(0.0)); // P1107-1117
                self.send_stop_if_cancel(events); // stop during the read, not after the first token (P1119-1121)
                events.push(CtlEvent::Progress(ReadNote::Read { read, total, ms }));
                events.push(CtlEvent::Heartbeat); // P1121
                None
            }
            L::Pl {
                position, total, ms, ..
            } => {
                self.send_stop_if_cancel(events); // P1126-1128
                events.push(CtlEvent::Progress(ReadNote::Read {
                    read: position,
                    total,
                    ms,
                }));
                events.push(CtlEvent::Heartbeat); // P1128
                None
            }
            L::Resume(Some(n)) => {
                self.allow.on_resume(n); // P1139-1143; no yield
                None
            }
            L::Done(done) => {
                tally.note_done(last_of_done(&done)); // `_parse_done` (P1145)
                if self.solo {
                    return Some(self.finish(CtlEnd::Done)); // P1155-1157
                }
                None // a batch admission reads a DONE it is not of (the first token's run) and goes on
            }
            L::Badm { code, .. } => {
                // P1146-1150: 1 continues with the token sent, 2 continues with none yet, 0 is done
                Some(self.finish(CtlEnd::Badm {
                    cont: code == 1 || code == 2,
                    no_token_yet: code == 2,
                }))
            }
            L::Bwait(_) => Some(self.finish(CtlEnd::Bwait)), // P1142-1144
            L::Yielded { slot, read } => {
                events.push(CtlEvent::Yielded { slot, read }); // noted; the read goes on (P1151-1153)
                None
            }
            L::Err(err) => Some(self.finish(CtlEnd::Err(err))), // it refused and is idle: no DONE follows (P1154-1156)
            L::Other(s) => self.on_other(&s, events),
            // the loop has no branch for these (P1157's fallthrough), and a PROMPT or PMATCH
            // reply belongs to another wait; enumerated in the wire's inverse order
            L::Reused(_)
            | L::Xgap(_)
            | L::Xmap(_)
            | L::Xslot(_)
            | L::Conv(_)
            | L::EncErr(_)
            | L::EncOk(_)
            | L::Cache(_)
            | L::TraceErr(_)
            | L::TraceOk(_)
            | L::Vram(_)
            | L::Pmatch { .. }
            | L::PromptErr(_)
            | L::PromptHandle { .. }
            | L::Bdone(_)
            | L::Bp { .. }
            | L::Bt { .. }
            | L::AutoFlags(_)
            | L::Video { .. }
            | L::Info(_)
            | L::Ready { .. }
            | L::Pt { .. }
            | L::Resume(None) => None,
        }
    }

    /// Python dispatches `BADM`/`BWAIT`/`PP`/`PL` on the line's prefix even when the fields do
    /// not parse (the wire then says [`EngineLine::Other`]): a malformed `BADM`/`BWAIT` still
    /// ends the read, and a malformed `PP`/`PL` still checks the cancel and beats (P1112-1128,
    /// 1135-1144).  A malformed `YIELDED` stays the noise Python ignores it as (P1151-1153).
    fn on_other(&mut self, s: &str, events: &mut Vec<CtlEvent>) -> Option<CtlEnd> {
        if s.starts_with("BADM ") {
            return Some(self.finish(CtlEnd::Badm {
                cont: false,
                no_token_yet: false,
            })); // its words are no codes Python would read
        }
        if s.starts_with("BWAIT ") {
            return Some(self.finish(CtlEnd::Bwait));
        }
        if s.starts_with("PP ") || s.starts_with("PL ") {
            self.send_stop_if_cancel(events);
            events.push(CtlEvent::Heartbeat); // the yield None the branch still reaches
        }
        None
    }

    fn stop_needed(&self, board: &SlotBoard, stop_when: &dyn Fn(&SlotBoard) -> bool) -> bool {
        !self.stopped && (self.events.cancel || stop_when(board)) // P1103-1105
    }

    fn send_stop_if_cancel(&mut self, events: &mut Vec<CtlEvent>) {
        if self.events.cancel {
            self.send_stop(events);
        }
    }

    /// `_send("STOP")` behind `not stopped` — the one STOP of this read (P1078-1082).
    fn send_stop(&mut self, events: &mut Vec<CtlEvent>) {
        if !self.stopped {
            self.stopped = true;
            events.push(CtlEvent::Stop);
        }
    }

    fn finish(&mut self, end: CtlEnd) -> CtlEnd {
        self.end = Some(end.clone());
        end
    }
}
