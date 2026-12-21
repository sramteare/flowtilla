//! The slot release of the `finally` (P1847-1862) with `_release_slot_when_done`
//! (P1189-1265).  `phase == "slot"` is reached when a consumer leaves during the slot
//! stream (`batch_slot`) or the 5b2 admit drain answers `BADM <slot> 1|2`
//! (`batch_end::step_final_drain`): `end_run` stamps `slot_used` (P1848), `_hold(slot, 0)`
//! (P1850) and forms the `stream` figure (P1851); `enter_slot_release` runs
//! `_release_slot_when_done`: it sends `BSTOP` (P1200-P1203) and drains the slot's lines to
//! its `BDONE` ("done", P1237-P1239), EOF ("gone", P1231-P1233) or the silence kill
//! ("gone", P1223-P1226) - with the cancel set, the drain instead runs out after
//! `BDONE_WAIT_S` (P1257, P1341: 2.0 s) as "wait" (P1240).  Every ending ends the request
//! `Done` with the tally's `last` (P1854-P1861): "done" reads the `BDONE` into it and
//! carries the run final (P1855-P1856), "gone"/"wait" drop the draft keys the earlier DONE
//! left - they are not this request's - and zero the carry (P1857-P1861).  Python's
//! background drain - the `threading.Thread` of P1261-P1265, started on "wait" - is the
//! `SlotReleaseBg` state: the request's `End` went at the "wait", and this state drains to
//! `BDONE`/EOF/silence and frees the slot (P1242-P1252); `finished()` waits for it, and
//! invariant 1's exactly-one-End already holds.

use super::super::wire::{Bdone, EngineLine as L};
use super::batch::{plus, BatchCore};
use super::batch_back::{BatchState, Drain, SlotRelease};
use super::batch_slot::{bstop, last_of_bdone};
use super::ctl::LOST_STEP;
use super::{End, Input as I, Now, Output, SlotBoard};

/// `BDONE_WAIT_S` (P1341): a leaving consumer waits this long for its slot's `BDONE`.
const BDONE_WAIT_S: f64 = 2.0;

impl BatchCore {
    /// `_release_slot_when_done` P1189-P1207 as entered by `end_run` (P1852-P1853):
    /// `BSTOP` the slot (P1200-P1203, Python's swallowed `EngineDied` is LA4's dead-pipe
    /// news) and open the drain with `tail = stream or 0` (P1207).  The drain's shape
    /// (P1254-P1257): with the cancel unset it runs without end until the cancel stops it
    /// (`stop_ev`, P1255); with the cancel set it runs to `now + wait_s` (P1257) -
    /// `wait_s` is `BDONE_WAIT_S` here (P1852), so `wait_s > 0` always holds.  The
    /// engine-`starting` and `born != gen` guards (P1195-P1197) return `None` at once in
    /// Python; the engine generation is not modelled (run 4 report), so it never holds.
    pub(super) fn enter_slot_release(
        &mut self,
        slot: usize,
        stream: Option<i64>,
        now: Now,
        board: &mut SlotBoard,
        out: &mut Vec<Output>,
    ) {
        out.push(bstop(slot)); // P1200-P1203
        self.state = BatchState::SlotRelease(SlotRelease {
            slot,
            stream,
            tail: stream.unwrap_or(0), // P1207
            heard: now,                // P1206
            until: if self.events.cancel {
                Some(plus(now, BDONE_WAIT_S)) // P1257
            } else {
                None // P1254-P1255: no end, the cancel stops it
            },
        });
        // Replay lines buffered before the BADM (see `slot_early`) through the
        // release drain itself. Stop feeding once the drain has ended (a replayed
        // BDONE): what is left is dropped, and the buffer is empty either way.
        while let Some(line) = self.slot_early.pop_front() {
            if !matches!(self.state, BatchState::SlotRelease(_)) {
                continue;
            }
            self.step_slot_release(now, &I::Slot(line), board, out);
        }
    }

    /// One input to the request's drain (P1209-P1240, the `stop_ev` being the cancel of
    /// P1255); every ending ends the request here (P1854-P1861) - on "wait" the drain
    /// itself lives on as `SlotReleaseBg` (P1261-P1265).
    pub(super) fn step_slot_release(&mut self, now: Now, input: &I, board: &mut SlotBoard, out: &mut Vec<Output>) {
        let BatchState::SlotRelease(l) = &self.state else {
            return;
        };
        let mut r = *l;
        if matches!(input, I::Cancel) {
            self.events.cancel = true; // `cancel()` sets the request's flag: the `stop_ev` of P1214-P1215 and P1248's read at the free
        }
        let stop_ev = r.until.is_none(); // P1255: the drain that runs without end is stopped by the cancel
        match self.drain_slot(&mut r, now, input, stop_ev, out) {
            Drain::More => self.state = BatchState::SlotRelease(r),
            Drain::Done(fields) => {
                // P1258-P1259: "done" -> `free(fields)`, then the finally has its fields.
                self.free_slot(&r, Some(&fields), board);
                self.tally.note_bdone(last_of_bdone(&self.tally.last, &fields)); // P1855
                self.tally.carry_run(true); // P1856
                let last = self.tally.last.clone();
                // P1436 sends the PFREE: the `BDONE` says the engine lives.
                self.finish_run(End::Done { last }, true, out);
            }
            Drain::Gone => {
                // P1258-P1259: "gone" -> `free(None)`; the finally's `else` (P1857-P1861)
                // drops the other run's draft counts.  The engine is gone: no PFREE
                // (P1436's `alive()`), as on every silent and EOF end.
                self.free_slot(&r, None, board);
                self.drop_draft_counts();
                let last = self.tally.last.clone();
                self.finish_run(End::Done { last }, false, out);
            }
            Drain::Wait => {
                // P1258 with "wait" is the `threading.Thread` of P1261-P1265: the request
                // gets the `None` (P1265) and ends now - P1857-P1861 - while the drain
                // continues without end in the background, where it frees the slot.
                self.drop_draft_counts();
                let last = self.tally.last.clone();
                self.ctl = None;
                // P1436 sends the PFREE: the wait end sees the engine alive.
                self.pfree_send(true, out);
                out.push(Output::End(End::Done { last }));
                // P1262: the background `drain(float("inf"))` has NO end - the expired
                // `until` of this drain must not wake up as its end (fix 1).
                r.until = None;
                self.state = BatchState::SlotReleaseBg(r);
            }
        }
    }

    /// One input to the background drain - Python's `wait()` (P1261-P1263): P1262's
    /// `drain(inf)` with no `stop_ev` (a cancel says nothing here) and no end (the
    /// entry clears `until`); its "done"/"gone" free the slot (P1259 via P1263) and end
    /// the core.  The request's `End` and `PFREE` went at the "wait"; this state emits
    /// nothing but the silence kill's `KillEngine` (P1224: the poll of P1218-P1219
    /// watches the silence with or without an end - the background drain can kill).
    pub(super) fn step_slot_release_bg(&mut self, now: Now, input: &I, board: &mut SlotBoard, out: &mut Vec<Output>) {
        let BatchState::SlotReleaseBg(l) = &self.state else {
            return;
        };
        let mut r = *l;
        if matches!(input, I::Cancel) {
            self.events.cancel = true; // the flag stands, P1248 reads it at the free - only its WATCH is off here (P1262)
        }
        // P1262: `drain(inf, stop_ev=None)` - no end (the entry cleared `until`) and no
        // `stop_ev`, so the cancel says nothing here.
        match self.drain_slot(&mut r, now, input, false, out) {
            Drain::More => self.state = BatchState::SlotReleaseBg(r),
            Drain::Done(fields) => {
                self.free_slot(&r, Some(&fields), board); // P1263: `free(fields)`
                self.state = BatchState::Ended;
            }
            Drain::Gone => {
                self.free_slot(&r, None, board); // P1263: `free(None)` after the tail 0
                self.state = BatchState::Ended;
            }
            Drain::Wait => unreachable!(
                "P1262's drain has neither an end (`until` cleared at the entry) nor a `stop_ev` (this call's `false`)"
            ),
        }
    }

    /// The loop body of `drain` (P1209-P1240) for one input - the event input stands in
    /// for the poll that reads it (the `CtlRun` convention): the `stop_ev` check first
    /// (P1214-P1215), the slot's lines move `heard` (P1234), a `BT` joins its ids to the
    /// tail (P1235-P1236), the `BDONE` ends "done" (P1237-P1239), EOF ends "gone" with
    /// tail 0 (P1231-P1233) and the silence expiry kills the engine and ends "gone"
    /// (P1223-P1226): every poll waits at most to `heard + silence` (P1218-P1219), with
    /// or without an end.  The caller's `stop_ev` is the cancel of the no-end drain
    /// (P1255); a drain with an `end` (P1211) expires it as "wait" (P1240) only while
    /// its instant is not later than the silence (Python's poll times out at the sooner
    /// one, the tie to the silence).  The `slot_q`-swapped / `starting` check
    /// (P1212-P1213) is not modelled, and the died-while-polling check (P1227-P1229) is
    /// the `I::Eof` the glue delivers.
    fn drain_slot(&self, r: &mut SlotRelease, now: Now, input: &I, stop_ev: bool, out: &mut Vec<Output>) -> Drain {
        let silence = if self.facts.silence_s > 0.0 {
            Some(plus(r.heard, self.facts.silence_s))
        } else {
            None
        };
        match input {
            I::Cancel if stop_ev => Drain::Wait, // P1214-P1215: the `stop_ev`
            I::Eof => {
                r.tail = 0; // P1231-P1232: `line is None`
                Drain::Gone
            }
            I::Slot(line) => {
                r.heard = now; // P1234
                               // The three prefixes Python reads (P1235/P1237) as an `if let` chain;
                               // every other line of the queue is read and passed (P1234's `heard`).
                if let L::Bt { ids, .. } = line {
                    r.tail += i64::try_from(ids.len()).unwrap_or(i64::MAX); // P1235-P1236
                    Drain::More
                } else if let L::Bdone(fields) = line {
                    Drain::Done(fields.clone()) // P1237-P1239
                } else {
                    Drain::More // the fallthrough line says nothing here
                }
            }
            I::Tick => {
                if silence.is_some_and(|s| now.0 >= s.0) && r.until.is_none_or(|u| silence <= Some(u)) {
                    out.push(Output::KillEngine {
                        reason: LOST_STEP.to_string(),
                    }); // P1224: `_batch_timeout` - the engine goes
                    r.tail = 0; // P1225
                    Drain::Gone // P1226
                } else if r.until.is_some_and(|u| now.0 >= u.0) {
                    Drain::Wait // P1211/P1240: the `while` ran out
                } else {
                    Drain::More // P1230: the poll's timeout with nothing to say
                }
            }
            // A cancel with the drain of P1257 (no `stop_ev`) and the lines of other
            // channels say nothing: the poll passes them (P1230).
            I::Cancel | I::Ctl(_) | I::Prompt(_) | I::StopSoon | I::BoardChanged | I::ConsumerLeft => Drain::More,
        }
    }

    /// `free(fields)` (P1242-P1252): `_note_bdone`'s draft counts (P1246-P1247), then the
    /// `_hold` of P1249 - Python passes `cancelled` (P1248: the cancel at the moment of
    /// the free), and the count is `tail - 1` only while `stream` and `tail` both hold,
    /// else `0` - and the slot goes free (P1250-P1251).  The `slot_q`-swapped / `starting`
    /// guard of P1244 is not modelled.
    fn free_slot(&mut self, r: &SlotRelease, fields: Option<&Bdone>, board: &mut SlotBoard) {
        if let Some(b) = fields {
            if let Some(d) = board.drafts.get_mut(r.slot) {
                *d = (b.accepted, b.offered); // P1247: `_note_bdone` (P1267-P1270)
            }
        }
        let cancelled = self.events.cancel; // P1248
        let held = if r.stream.unwrap_or(0) != 0 && r.tail != 0 {
            r.tail - 1 // P1249: `tail[0] - 1 if stream and tail[0]`
        } else {
            0
        };
        board.hold(r.slot, held, cancelled);
        board.busy[r.slot] = false; // P1250: the `slot_cv` wake is the glue's
    }

    /// P1857-P1861: the `BDONE` is still to come - `drafts_accepted`, `drafts_offered` and
    /// `windows` are popped from `last` (the counts of the DONE before it are not this
    /// request's) and the carry zeroes.  Python's `isinstance(self.last, dict)` guard
    /// always holds for this `Last` type; popping keys the engine never wrote is a no-op.
    fn drop_draft_counts(&mut self) {
        self.tally.last.drafts_accepted = None;
        self.tally.last.drafts_offered = None;
        self.tally.last.windows = None;
        self.tally.carry = [0, 0, 0]; // P1861
    }
}
