//! The admission send and its control read (LA3 run 5b1).
//!
//! Port of BASALT `serve/engine/process.py` P1659-1744: `send_admission` replaces the
//! placeholder in `batch_admit.rs`, covering the room check (P1660-1667), the `BGEN`/`BGenI`
//! send with the hold (P1670-1675), the control read with `ask_yield` (P1681-1694), the
//! `BWAIT` ending with its room wait and prompt re-hold (P1695-1723), the `BADM` ending
//! (P1724-1733) and the end of the admission try (P1734-1744, the `finally` and the release
//! housekeeping run by `end_run`).  The `continue`s of P1723 and P1732 return to the slot
//! wait's `while True` through [`BatchCore::resume_admit_loop`]; the run 5a files hold the
//! loop's other halves.  What P1745+ does with the slot stream - the `phase == "slot"` run -
//! is run 6: `after_admit_ctl` hands `cont` to `batch_slot::enter_slot_stream` (run 6a) and
//! the outer finally's admit drain (P1830-1834) ends in `batch_end`'s
//! [`BatchCore::step_final_drain`].

use std::time::Duration;

use super::super::wire::{Command, EngineLine as L, Ids};
use super::allow::HEARTBEAT_S;
use super::batch::BatchCore;
use super::batch_admit::hold_prompt_command;
use super::batch_back::{BatchState, Phase};
use super::batch_solo::YIELDS_MAX;
use super::ctl::{CtlEnd, CtlEvent, CtlRun, CTL_SILENT, LOST_STEP};
use super::{End, Input as I, Now, Output, SessionError, SlotBoard};

/// `SLOT_MARGIN` (P77): tokens the engine keeps free in a slot's context beyond prompt and
/// answer.
const SLOT_MARGIN: i64 = 8;

/// `self.slot_cv.wait(timeout=1.0)` (P1711): one poll of the room wait.
pub(super) const ROOM_WAIT_POLL_S: f64 = 1.0;

impl BatchCore {
    /// Hold a slot line that reached this core before the state that reads the
    /// slot: only a `BT`/`BP`/`BDONE` for this core's `admit_slot` waits in
    /// `slot_early` (Python's `slot_q[slot]`,
    /// `serve/engine/process_run.py::EngineRun.read_output`); every
    /// other line is dropped as before.
    pub(super) fn buffer_early_slot(&mut self, line: L) {
        let Some(slot) = self.admit_slot else {
            return;
        };
        let line_slot = match &line {
            L::Bt { slot: s, .. } | L::Bp { slot: s, .. } => Some(*s),
            L::Bdone(b) => Some(b.slot),
            L::Ready { .. }
            | L::Info(_)
            | L::Video { .. }
            | L::AutoFlags(_)
            | L::Pt { .. }
            | L::Pp { .. }
            | L::Pl { .. }
            | L::Resume(_)
            | L::Logprobs(_)
            | L::Token(_)
            | L::Done(_)
            | L::Badm { .. }
            | L::Bwait(_)
            | L::Yielded { .. }
            | L::PromptHandle { .. }
            | L::PromptErr(_)
            | L::Pmatch { .. }
            | L::Vram(_)
            | L::TraceOk(_)
            | L::TraceErr(_)
            | L::EncOk(_)
            | L::EncErr(_)
            | L::Conv(_)
            | L::Xslot(_)
            | L::Xmap(_)
            | L::Xgap(_)
            | L::Reused(_)
            | L::Err(_)
            | L::Other(_) => None,
        };
        if line_slot == Some(i64::try_from(slot).unwrap_or(i64::MAX)) {
            self.slot_early.push_back(line);
        }
    }

    /// P1660-1679: the admission of the claimed slot.  The slot's KV room is checked first:
    /// a request with tokens already out carries them and ends, one with none is refused as
    /// exceeding the context; then the room clamps `left`, another waiting request asks for
    /// `more=1`, and the `BGEN`/`BGenI` head goes out with the held-prompt `ref()` (P1473).
    /// The slot is held empty (the admission overwrites it), `phase` becomes `admit` and the
    /// control read opens with `ask_yield` as its idle callback (P1687).
    pub(super) fn send_admission(&mut self, now: Now, board: &mut SlotBoard, out: &mut Vec<Output>) {
        // P1660: the engine's `slot_context`, else READY's `max_context`.
        let slot_ctx = match self.facts.slot_context {
            Some(c) if c != 0 => c,
            _ => self.facts.max_context,
        };
        let room = slot_ctx - self.size() - SLOT_MARGIN; // P1661
        if self.left < 1 || room < 1 {
            // P1662-1665: tokens are already out, or nothing is left to ask for: the run's
            // counts are carried and the request ends done.
            if !self.out.is_empty() || self.left < 1 {
                self.tally.carry_run(true);
                let last = self.tally.last.clone();
                self.end_run(End::Done { last }, true, true, now, board, out);
                return;
            }
            // P1666: `raise room_error(size(), slot_ctx)` (prompt.py:16-20) - the slot's
            // context leaves no room to answer, and requests are never truncated. A
            // `ContextOverflow` (max_new None, as `room_error` carries none), so every
            // route answers 400 `invalid_request_error` with Python's text and
            // Messages words it with `anthropic_text`.
            let message = super::text_prompt::room_error_text(self.size(), slot_ctx);
            self.end_run(
                End::Error(SessionError::ContextOverflow {
                    prompt: self.size(),
                    context: slot_ctx,
                    max_new: None,
                    message: message.clone(),
                    raw: message,
                }),
                true,
                true,
                now,
                board,
                out,
            );
            return;
        }
        self.left = self.left.min(room); // P1667: the slot's room
                                         // P1668-1669: the slot's line queue being drained before the send is
                                         // `slot_early`'s: lines buffered before this send are cleared below.
                                         // P1670-1671: another request waits to be admitted: the engine waits for it before
                                         // its next round (`BGEN more=1`).
        let more = board.waiting > 0;
        let slot = i64::try_from(self.admit_slot.unwrap_or(usize::MAX)).unwrap_or(i64::MAX);
        let ids = Ids::Held {
            handle: self.handle,
            extra: self.extra.clone(),
        }; // the `ref()` of P1674 (P1473-1474)
        let cmd = match &self.spec.embeddings {
            None => Command::BGen {
                slot,
                max_new: self.left,
                keys: self.gen_keys(),
                more,
                ids,
            },
            Some(e) => Command::BGenI {
                slot,
                max_new: self.left,
                keys: self.gen_keys(),
                more,
                embeddings: e.clone(),
                ids,
            },
        };
        // Python drains the slot's queue right before every BGEN
        // (`serve/engine/process_batch.py::EngineBatch._generate_batched`), including the
        // re-send after a BWAIT: a line buffered before this send is gone.
        self.slot_early.clear();
        out.push(Output::Send(cmd)); // P1672-1674
        if let Some(s) = self.admit_slot {
            board.hold(s, 0, false); // P1675: `_hold(slot, 0)`, the keyword default `cancelled=False` (P1867)
        }
        self.phase = Phase::Admit; // P1676
                                   // P1677-1678: `_ctl_mode` is the new batch-mode read, `_ctl_result` its empty slate
                                   // and `_ctl_erred` the fresh read's own end state (`ctl.rs`); only `_yielded` is a
                                   // core field to clear here.
        self.yielded = None;
        let (ctl, events) = CtlRun::new(
            false,
            self.facts.silence_s,
            self.size(), // P1687: `prompt_len=size()`
            now,
            true, // P1687: `idle=ask_yield`
            self.events,
        );
        self.ctl = Some(ctl);
        self.state = BatchState::AdmitRead { asked: false }; // P1679
        self.on_admit_ctl_events(events, board, out);
        // finding 1's entry rule: a close kept from a no-yield state lands at the read's first
        // yield (P1691, P1694) - the phase-`admit` STOP and drain.
        if self.events.left {
            self.generator_exit(now, board, out);
        }
    }

    /// P1681-1686: `ask_yield` - a shorter request waits: the read gives way at its next
    /// chunk boundary.  Once per admission (`asked`), with a media-capable or medialess read
    /// (`can_yield()`, P1467-1468), under `YIELDS_MAX`, and with a much shorter prompt
    /// waiting and a free slot (`_shorter_waiting(size())`, the keyword default `free=1` of
    /// P1410).
    fn ask_yield(&mut self, board: &SlotBoard, out: &mut Vec<Output>) {
        let BatchState::AdmitRead { asked } = self.state else {
            return;
        };
        let can_yield = self.spec.embeddings.is_none() || self.facts.batch.prefill_yield_media;
        if asked || !can_yield || self.yields >= YIELDS_MAX || !board.shorter_waiting(self.size(), 1) {
            return;
        }
        if let Some(slot) = self.admit_slot {
            out.push(Output::Send(Command::BYield {
                slot: i64::try_from(slot).unwrap_or(i64::MAX),
            })); // P1685
            self.state = BatchState::AdmitRead { asked: true }; // P1686
        }
    }

    /// What the generator did with each `_control` yield (P1687-1694): tokens go through the
    /// `pending` buffer into `out` and out, and every heartbeat (`x is None`) runs
    /// `ask_yield()` before its `yield None`.  The idle callback runs inside the read at
    /// every quiet poll (P1098-1099), where `asked` keeps it once per admission too.
    fn on_admit_ctl_events(&mut self, events: Vec<CtlEvent>, board: &SlotBoard, out: &mut Vec<Output>) {
        for ev in events {
            match ev {
                CtlEvent::Stop => out.push(Output::Send(Command::Stop)),
                CtlEvent::Token { id, logprobs } => {
                    self.pending.push((id, logprobs)); // on_token -> pending.append (P1687 via P1112)
                    self.drain_pending(out); // P1688-1691
                }
                CtlEvent::Heartbeat => {
                    self.ask_yield(board, out); // P1692-1693: the `if x is None` arm
                    out.push(Output::Heartbeat); // P1694
                }
                CtlEvent::Progress(note) => out.push(Output::Progress(note)),
                CtlEvent::Idle => self.ask_yield(board, out), // P1098-1099
                CtlEvent::Yielded { slot, read } => self.yielded = Some((slot, read)), // P1155-1158
            }
        }
    }

    /// One input during the admission read: forward it to the read, then act on its end the
    /// way the caller reads `_ctl_result` (P1695-1744).
    pub(super) fn step_admit_read(&mut self, now: Now, input: I, board: &mut SlotBoard, out: &mut Vec<Output>) {
        match input {
            I::Cancel => self.events.cancel = true,
            I::StopSoon => self.events.stop_soon = true,
            I::ConsumerLeft => {
                // the `GeneratorExit` raised at the read's yield (P1691, P1694) runs the outer
                // finally with `phase == "admit"`: the ONE rule - STOP and drain to the
                // `BADM`/`BWAIT` (P1831-P1832); `step_final_drain` reads the drain's end:
                // `BADM 1|2` releases the slot (P1833-P1834, P1849-P1852).
                self.events.left = true;
                self.generator_exit(now, board, out);
                return;
            }
            // Slot lines before the BADM wait for the stream (see `slot_early`):
            // buffer this slot's, drop the rest, then let the read see a no-op.
            I::Slot(ref line) => self.buffer_early_slot(line.clone()),
            I::Ctl(_) | I::Prompt(_) | I::Eof | I::Tick | I::BoardChanged => {}
        }
        let Some(mut ctl) = self.ctl.take() else { return };
        let mut events = Vec::new();
        // P1687 passes no `stop_when`: the default `None` of P1070 sends no stop of its own,
        // only a cancel does (P1114).
        let end = ctl.step(now, input, board, &|_| false, &mut self.tally, &mut events);
        self.ctl = Some(ctl);
        self.on_admit_ctl_events(events, board, out);
        match end {
            // P1162-1164: a batch-mode read does not end on DONE - `CtlRun` ends it only for
            // the solo read, so no batch admission returns this; `None`: the read goes on.
            None | Some(CtlEnd::Done) => {}
            Some(CtlEnd::Bwait) => self.after_bwait(now, board, out),
            Some(CtlEnd::Badm { cont, no_token_yet }) => {
                self.after_admit_ctl(cont, no_token_yet, now, board, out);
            }
            // P1159-1161: `raise request_err(...)` out of the read.
            Some(CtlEnd::Err(err)) => self.ctl_err_end(&err, now, board, out),
            // P1092-1094: the silence allowance ran out: the engine is doomed.
            Some(CtlEnd::Silent) => {
                out.push(Output::KillEngine {
                    reason: LOST_STEP.to_string(),
                });
                self.silent_end(CTL_SILENT.to_string(), now, board, out);
            }
            // P1105-1106: `line is None` raises EngineDied.
            Some(CtlEnd::Died) => self.end_run(End::Error(SessionError::Died), false, true, now, board, out),
        }
    }

    /// P1695-1706: `BWAIT` - no KV room for it now, nothing ran: the slot goes back, the
    /// place keeps its stamp in the room line and the request waits for a slot end.  Nothing
    /// goes out to a line here.  A close kept from a no-yield stretch lands on this wait's
    /// entry (finding 1): the part B `finally` gives the place back (P1734-P1738).
    fn after_bwait(&mut self, now: Now, board: &mut SlotBoard, out: &mut Vec<Output>) {
        self.phase = Phase::None; // P1697
        let place = self.place.unwrap_or(0); // taken at the first take-control (P1489)
        board.admission.room_refused(place, board.slot_ends); // P1699-1700
        if let Some(slot) = self.admit_slot.take() {
            // P1701, P1703: `slot_busy[slot] = False`, `slot = None` (the `slot_cv` wake is
            // the glue's).
            if slot < board.busy.len() {
                board.busy[slot] = false;
            }
        }
        self.ctl = None;
        self.release_lines(board); // P1704-P1705
        self.state = BatchState::RoomWait { beat: now, poll: now }; // P1706-1711
        if self.events.left {
            self.generator_exit(now, board, out); // the entry rule of finding 1
        }
    }

    /// The room wait (P1707-1723).  Python wakes on a slot change or the 1 s poll and reads
    /// the cancel at the loop top before the room question (P1707, P1709); the two wakes are
    /// [`I::BoardChanged`] and [`I::Tick`], and the flags land where Python would see them.
    pub(super) fn step_room_wait(&mut self, now: Now, input: &I, board: &mut SlotBoard, out: &mut Vec<Output>) {
        let BatchState::RoomWait { mut beat, .. } = self.state else {
            return;
        };
        match input {
            I::Cancel => self.events.cancel = true, // the loop top of the next wake (P1707)
            I::StopSoon => self.events.stop_soon = true,
            I::ConsumerLeft => {
                // finding 1: the room wait suspends at the heartbeat `yield None` P1714 and its
                // loop top (P1707) reads only `cancel` - the close ends the request AT ONCE;
                // the P1720-P1721 `PFREE` + re-`PROMPT` path never runs.
                self.events.left = true;
                self.generator_exit(now, board, out);
            }
            I::Eof => {
                // the glue ends the core on a dead engine; the re-hold's `PROMPT` write would
                // raise EngineDied (P1897-1898): a dead engine gets no PFREE.
                self.end_run(End::Error(SessionError::Died), false, true, now, board, out);
            }
            I::BoardChanged | I::Tick => {
                if self.events.cancel {
                    // P1715-1716: the wait woke into a cancel: `return` through the try's
                    // `finally` (P1734-1739, in `end_run`), which gives the place back.
                    let last = self.tally.last.clone();
                    self.end_run(End::Done { last }, true, true, now, board, out);
                    return;
                }
                let place = self.place.unwrap_or(0);
                let idle = !board.busy.iter().any(|&busy| busy);
                if board.admission.room_may_ask(place, board.slot_ends, idle) {
                    // P1709-1710: the ask is due - leave the room wait.
                    self.leave_room_wait(now, out);
                    return;
                }
                if now.0 >= beat.0 + Duration::from_secs_f64(HEARTBEAT_S) {
                    // P1712-1714: the 10 s beat, checked after a wake that did not leave.
                    beat = now; // P1713
                    out.push(Output::Heartbeat); // P1714
                }
                self.state = BatchState::RoomWait {
                    beat,
                    poll: now, // the next `slot_cv.wait(timeout=1.0)` window (P1711)
                };
            }
            I::Ctl(_) | I::Slot(_) | I::Prompt(_) => {}
        }
    }

    /// P1717-1723: the room wait is over and the prompt is held again before the request
    /// asks again - the engine holds a bounded number of prompts and newer requests' may
    /// have pushed this one out while it waited.  The engine's generation is not modelled
    /// (run 4 report), so P1717's `held["gen"] == self.gen` always holds.
    fn leave_room_wait(&mut self, now: Now, out: &mut Vec<Output>) {
        out.push(Output::Send(Command::PFree { handle: self.handle })); // P1720
        out.push(Output::Send(hold_prompt_command(&self.spec))); // P1721
        self.state = BatchState::Rehold { since: now };
    }

    /// P1724-1745: `BADM` ended the read.  The reuse note and `cont` come from the read's
    /// result, `phase` follows it, and the last tokens leave `pending`.  A request that gave
    /// way in its slot (P1731) returns to the loop top, which finds the slot still claimed
    /// and runs the give-way re-ask; every other `BADM` breaks the loop, and the try's
    /// `finally` (P1734-1739) with P1740-1744 run in `end_run`'s housekeeping: `!cont`
    /// carries the run's counts and ends done, `cont` opens the slot stream -
    /// `enter_slot_stream` (P1745-1751) runs the same housekeeping and takes over.
    fn after_admit_ctl(
        &mut self,
        cont: bool,
        no_token_yet: bool,
        now: Now,
        board: &mut SlotBoard,
        out: &mut Vec<Output>,
    ) {
        self.tally.note_first_reused(); // P1724
        self.ctl = None;
        self.phase = if cont { Phase::Slot } else { Phase::None }; // P1726
        self.drain_pending(out); // P1727-1730
        let gave_way = self.yielded.is_some_and(|(slot, _)| {
            self.admit_slot
                .is_some_and(|s| slot == i64::try_from(s).unwrap_or(i64::MAX))
        });
        if !cont && gave_way && !self.events.cancel {
            // P1731-1732: gave way: retry after the shorter request - `continue` with the
            // slot still claimed.
            self.resume_admit_loop(now, board, out);
            return;
        }
        if !cont {
            // P1733-1744: the `break`, the `finally`, the release and the carry, then `return`.
            self.tally.carry_run(true); // P1743
            let last = self.tally.last.clone();
            self.end_run(End::Done { last }, true, true, now, board, out); // P1744
            return;
        }
        // P1745+: with `cont` the slot stream takes over in this slot (run 6a); `notok` is
        // the `BADM`'s code 2 (P1745).
        self.enter_slot_stream(no_token_yet, now, board, out);
    }
}
