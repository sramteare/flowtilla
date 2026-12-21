//! The slot stream of `phase == "slot"` (LA3 run 6a): `BADM`'s `cont` hands the claimed slot
//! to the stream (P1745-1751, the seam `batch_admit_send::after_admit_ctl`) and the loop
//! P1752-1818 reads this slot's lines until its `BDONE`: the `stop_soon` BSTOP at the loop
//! top (P1753-1755), the quiet poll's silent end, cancel BSTOP and 10 s heartbeat
//! (P1760-1770), the EOF (P1771-1774), the `BP` logprob queue (P1775-1777), the `BT` windows
//! with their cancel arm and the go-solo rule (P1778-1793) and the `BDONE` with its hold,
//! carry and solo return (P1794-1818).
//!
//! The engine's generation is not modelled (run 4 report): P1809's `self.gen == slot_gen`
//! always holds, so the stamp-and-free of P1810-1813 has no guard.  Python reads the slot's
//! lines off `self.slot_q[slot]` (P1749); here they arrive as [`Input::Slot`] and the glue's
//! demux owns the queue.  A consumer that leaves DURING the stream (P1826-1838, run 6b)
//! sends no STOP and drains nothing: `end_run` stamps and holds the slot and
//! `_release_slot_when_done` (P1849-1862, `batch_release`) takes it over.

use std::time::Duration;

use super::super::wire::{Bdone, Command, EngineLine as L, Last};
use super::allow::HEARTBEAT_S;
use super::batch::BatchCore;
use super::batch_back::{AttachBack, BatchState, Phase, SlotLocals};
use super::ctl::LOST_STEP;
use super::{End, Input as I, Now, Output, SessionError, SlotBoard};

/// `_batch_timeout(proc, f"the engine stopped answering batch slot {slot}")` (P1763) with its
/// `; the server ended the engine` suffix (P1068).
fn slot_silent(slot: usize) -> String {
    format!("the engine stopped answering batch slot {slot}; the server ended the engine")
}

/// `BSTOP <slot>` (P1754, P1765, P1786, P1792); the release sends its own (P1201).
pub(super) fn bstop(slot: usize) -> Output {
    Output::Send(Command::BStop {
        slot: i64::try_from(slot).unwrap_or(i64::MAX),
    })
}

/// `_bdone_last` (P1272-1286) over the wire's parsed [`Bdone`]: `drafts_accepted`,
/// `drafts_offered`, `windows`, `hits`, `lookups` and `offloaded` are dropped and put back
/// only behind their own gates - which is exactly what `wire::bdone` kept of the line - then
/// `finish` and `decode_ms` come from `f[3]` and `f[4]` and `generated` from `f[2]`, `prior`'s
/// when that field was no digit.  The untouched keys (`prompt_tokens`, `reused`,
/// `prompt_ms`, ...) stay as `prior` had them.  The release (run 6b) re-uses it at
/// P1855.
pub(super) fn last_of_bdone(prior: &Last, b: &Bdone) -> Last {
    let mut last = prior.clone();
    last.drafts_accepted = b.accepted;
    last.drafts_offered = b.offered;
    last.windows = b.windows;
    last.hits = b.hits;
    last.lookups = b.lookups;
    last.offloaded = b.offloaded;
    last.finish = Some(b.finish.clone());
    last.decode_ms = Some(b.decode_ms);
    if b.generated.is_some() {
        last.generated = b.generated;
    }
    last
}

impl BatchCore {
    /// P1734-1751: the `BADM`'s `cont` end of the admission try and the opening of the
    /// stream.  The try's `finally` and the release of the control lines run first - the
    /// stream reads the slot's own lines, not the control lines - then `gen0` marks where
    /// the slot's windows begin and the loop top runs before the first poll.
    pub(super) fn enter_slot_stream(&mut self, notok: bool, now: Now, board: &mut SlotBoard, out: &mut Vec<Output>) {
        // P1734-1739: the admission try is over.  The ticket was spent with the claim
        // (P1610-1611); the place leaves the room line, but its id stays in `place` for a
        // later ask (P1593's `room_may_ask` enters it again).
        if let Some(ticket) = self.ticket.take() {
            board.admission.leave(ticket); // P1735-1736
        }
        if let Some(place) = self.place {
            board.admission.room_leave(place); // P1738
        }
        self.in_admit_try = None;
        self.release_lines(board); // P1740-P1741
                                   // P1745-P1746: `notok` is the `BADM`'s code 2 (`_ctl_result[2]`, P1153): the
                                   // admission's token is in `out` (drained at P1727-1730) only when it came already.
        let out_len = i64::try_from(self.out.len()).unwrap_or(i64::MAX);
        let gen0 = if notok { out_len } else { out_len - 1 }; // P1746
        let mut s = SlotLocals {
            slot: self.admit_slot.unwrap_or(usize::MAX), // the claim of P1607; P1749's `q` is the glue's
            gen0,
            // Python's `stop_sent` is request-wide (P1488); the state resets it with the
            // stream - a stream re-entered later may send a second `BSTOP` (run 6a report).
            stop_sent: false,
            going_solo: false,   // P1747
            slot_lp: Vec::new(), // P1748
            heard: now,          // P1750-P1751: the silence figure is `facts.silence_s`
            beat: now,
        };
        // P1752-1755: the loop top before the first poll: a pre-set `stop_soon` BSTOPs.
        s.stop_sent = self.stream_loop_top(&s, out);
        self.state = BatchState::SlotStream(s);
        // finding 1's entry rule: a close kept from a no-yield state lands at the stream's
        // first yield (P1769) - the phase-`slot` hand to the release. Today no path reaches
        // this entry with `events.left` set (AdmitRead acts on ConsumerLeft at once); the
        // check is the guard. It runs before the replay: `generator_exit` in phase Slot ends
        // the run and its release (`enter_slot_release`, batch_release.rs) replays
        // `slot_early` itself, so the buffered lines go to the release drain, not to a
        // stream whose consumer left.
        if self.events.left {
            self.generator_exit(now, board, out);
        }
        // Replay the lines that beat the BADM, in order, through the stream itself:
        // the stream reads the same queue
        // (`serve/engine/process_batch.py::EngineBatch._generate_batched`). Stop feeding
        // once the stream has ended (a replayed BDONE): what is left is dropped, and the
        // buffer is empty either way.
        while let Some(line) = self.slot_early.pop_front() {
            if !matches!(self.state, BatchState::SlotStream(_)) {
                continue;
            }
            self.step_slot_stream(now, I::Slot(line), board, out);
        }
    }

    /// One input of the stream loop P1752-1818: the events on the Python's poll arms, the
    /// slot's lines in the loop's dispatch order, and the loop top before the next poll.
    pub(super) fn step_slot_stream(&mut self, now: Now, input: I, board: &mut SlotBoard, out: &mut Vec<Output>) {
        let BatchState::SlotStream(l) = &mut self.state else {
            return;
        };
        let mut s = SlotLocals {
            slot: l.slot,
            gen0: l.gen0,
            stop_sent: l.stop_sent,
            going_solo: l.going_solo,
            slot_lp: std::mem::take(&mut l.slot_lp), // P1748's list, carried between steps
            heard: l.heard,
            beat: l.beat,
        };
        match input {
            I::Cancel => {
                // the poll that saw the cancel event (P1764-1766; `CtlRun`'s convention:
                // an event input IS the 0.5 s poll that reads the flag).
                self.events.cancel = true;
                if !s.stop_sent {
                    out.push(bstop(s.slot)); // P1765
                    s.stop_sent = true; // P1766
                }
            }
            I::StopSoon => self.events.stop_soon = true, // the loop top below sends the BSTOP (P1753)
            I::Tick => {
                if self.quiet_poll(&mut s, now, board, out) {
                    return; // the silent end (P1761-1763)
                }
            }
            I::Eof => {
                // `line is None` (P1772-1774): `phase = "none"`, `_died()`.
                self.phase = Phase::None; // P1773
                self.end_run(End::Error(SessionError::Died), false, true, now, board, out); // P1774
                return;
            }
            I::ConsumerLeft => {
                // `GeneratorExit` at the stream's yield (P1769, P1789) runs the outer finally
                // through the ONE rule: `phase == "slot"` sends no STOP and drains nothing
                // (P1826-P1838), the finally's P1849-P1852 holds the slot and
                // `_release_slot_when_done` (P1852-P1862, `batch_release`) takes it over -
                // the `End` waits for the slot (P1854-P1861).
                self.events.left = true;
                self.generator_exit(now, board, out);
                return;
            }
            I::Slot(line) => {
                s.heard = now; // P1771: every line moves the silence window...
                s.beat = now; // ...and the heartbeat
                              // P1775/P1778/P1794 dispatch on the three prefixes and everything else is
                              // read and passed (P1818's fallthrough): a `slot_q` line is dispatched by
                              // prefix only, so no other line's shape says anything more here.  A
                              // malformed prefixed line is the wire's `Other`, whose mid-loop `ValueError`
                              // in Python is the crate's standing quiet noise.
                if let L::Bp { logprobs, .. } = line {
                    s.slot_lp.push(logprobs); // P1775-P1777
                } else if let L::Bt { ids, .. } = line {
                    self.window(&ids, &mut s, board, out); // P1778-P1793
                } else if let L::Bdone(b) = line {
                    self.bdone_in_stream(&b, &s, now, board, out); // P1794-P1818
                    return;
                }
            }
            I::Ctl(_) | I::Prompt(_) | I::BoardChanged => {} // the stream reads the slot's lines only
        }
        s.stop_sent = self.stream_loop_top(&s, out); // P1752-P1755, before the next poll
        self.state = BatchState::SlotStream(s);
    }

    /// P1760-1770: the poll that saw no line - the silence from `max(heard, batch_progress)`
    /// ends the engine, else the cancel BSTOP, else the 10 s heartbeat.  `true` is the
    /// silent end: the loop is over.
    fn quiet_poll(&mut self, s: &mut SlotLocals, now: Now, board: &mut SlotBoard, out: &mut Vec<Output>) -> bool {
        let base = board.progress_at.map_or(s.heard, |p| p.max(s.heard)); // P1757, P1761
        let silence = self.facts.silence_s;
        if silence > 0.0 && now.0 >= base.0 + Duration::from_secs_f64(silence) {
            // P1761-1763: `phase = "none"` and `_batch_timeout`: the engine goes.
            self.phase = Phase::None; // P1762
            out.push(Output::KillEngine {
                reason: LOST_STEP.to_string(),
            });
            self.silent_end(slot_silent(s.slot), now, board, out); // P1763
            return true;
        }
        if self.events.cancel && !s.stop_sent {
            out.push(bstop(s.slot)); // P1764-P1766
            s.stop_sent = true;
        }
        if now.0 >= s.beat.0 + Duration::from_secs_f64(HEARTBEAT_S) {
            s.beat = now; // P1768
            out.push(Output::Heartbeat); // P1769: `yield None`
        }
        false
    }

    /// P1778-1793: one `BT` window: its count, the `BP` logprobs by position, the token loop
    /// with the cancel arm, and the go-solo rule behind the window.
    fn window(&mut self, ids: &[i64], s: &mut SlotLocals, board: &mut SlotBoard, out: &mut Vec<Output>) {
        // P1779: `_count_window(len(line.split()) - 2)` - the counter the glue's status
        // reads (`window_stats`, P244-250); see the `windows` field.
        self.windows.0 += 1;
        self.windows.1 += i64::try_from(ids.len()).unwrap_or(i64::MAX);
        // P1780: the kept picks collected so far belong to this window.
        let lps = std::mem::take(&mut s.slot_lp);
        for (k, t) in ids.iter().enumerate() {
            let lp = lps.get(k).cloned().flatten(); // P1782: `lps[k] if k < len(lps) else None`
            self.out.push(*t); // P1783
            if self.events.cancel {
                // P1784-P1788: the BSTOP once; the token stays in `out` and is not yielded.
                if !s.stop_sent {
                    out.push(bstop(s.slot)); // P1786
                    s.stop_sent = true; // P1787
                }
                continue; // P1788
            }
            out.push(Output::Token { id: *t, logprobs: lp }); // P1789
        }
        // P1790-P1793: alone in the slot with room left: stop the engine's feeding and
        // continue solo after the windows under way.
        let left = self.spec.max_new - i64::try_from(self.out.len()).unwrap_or(i64::MAX); // P1791
        if !s.going_solo
            && !s.stop_sent
            && !self.events.cancel
            && board.may_go_solo(left, self.solo_again, self.spec.embeddings.is_some(), &self.facts)
        {
            out.push(bstop(s.slot)); // P1792
            s.going_solo = true; // P1793
        }
    }

    /// P1794-1818: the `BDONE` ends the stream - the slot's hold, the notes and the carry,
    /// then the solo return (P1803-1817) or the `return` (P1818).
    fn bdone_in_stream(&mut self, b: &Bdone, s: &SlotLocals, now: Now, board: &mut SlotBoard, out: &mut Vec<Output>) {
        self.phase = Phase::None; // P1795: the engine is done with the request
                                  // P1797 `_note_bdone` (P1267-1270): the slot's own draft counts, the glue's status
                                  // table; Python's wall stamp beside them is the glue's clock (run 6a report).
        if let Some(d) = board.drafts.get_mut(s.slot) {
            *d = (b.accepted, b.offered);
        }
        self.tally.note_bdone(last_of_bdone(&self.tally.last, b)); // P1798, P1272-1286
                                                                   // P1800-P1801: the slot holds the prompt and every token fed - all but the last,
                                                                   // counted from `gen0`; Python DOES pass `cancelled`.
        let out_len = i64::try_from(self.out.len()).unwrap_or(i64::MAX);
        let held = if out_len > s.gen0 {
            self.size() + out_len - s.gen0 - 1
        } else {
            0
        };
        board.hold(s.slot, held, self.events.cancel); // P1800
        self.note(s.slot, board); // P1802
        self.stamp_slot(s.slot, board); // P478: this request's next pass looks for its conversation here
                                        // P1803-P1805: alone and stopped by the BSTOP, with room and no end in sight.
        let again = s.going_solo
            && b.finish == "cancel" // `f[3:4] == ["cancel"]`
            && !self.events.cancel
            && out_len < self.spec.max_new
            && !(self.out.last().is_some_and(|t| self.facts.eos_ids.contains(t)))
            && !self.events.stop_soon;
        self.tally.carry_run(!again); // P1806
        if again {
            // P1809-P1814: the slot is stamped and freed (`gen == slot_gen` always holds -
            // the engine generation is not modelled, run 4 report); the `slot_cv` wake is
            // the glue's.
            board.used[s.slot] = now.0.as_secs_f64(); // P1810
            board.busy[s.slot] = false; // P1811-P1813
            self.admit_slot = None; // P1814: `slot = None` (`gen0` dies with the state)
            self.extra = self.out.clone(); // P1815
            self.left = self.spec.max_new - out_len; // P1815
            self.solo_again += 1; // P1816
                                  // P1817 `break`: the loop top of P1496 takes the control lines again (they
                                  // went at P1740) and re-attaches before the alone decision (P1497-P1502).
            self.attach_back = AttachBack::Solo;
            self.enter_wait_ctl(now, None, board, out);
            return;
        }
        // P1818 `return`: the finally's housekeeping; `phase == "none"` frees the slot
        // (P1863-P1865) and the carried `last` ends the request done.
        let last = self.tally.last.clone();
        self.end_run(End::Done { last }, true, true, now, board, out);
    }

    /// P1752-P1755: the stream's loop top, run before every poll: a set `stop_soon` sends
    /// the one `BSTOP` while the stream has sent none and has not gone solo (the windows
    /// under way still come, then the `BDONE`).  Returns the moved `stop_sent`.
    fn stream_loop_top(&self, s: &SlotLocals, out: &mut Vec<Output>) -> bool {
        if s.stop_sent || s.going_solo || !self.events.stop_soon {
            return s.stop_sent;
        }
        out.push(bstop(s.slot)); // P1754
        true // P1755
    }
}
