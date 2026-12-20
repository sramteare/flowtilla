//! The solo half of the batch core (part A continued): the alone decision (P1491-1508), the
//! solo run over the [`CtlRun`] (P1510-1550), its BYIELD rule (P1536-1548) and the after-DONE
//! housekeeping (P1555-1583) (design `logs/briefs/DESIGN-session-core.md`).
//!
//! The [`CtlRun`] yields what Python's `_control` generator yielded: tokens go through the
//! `pending` buffer into `out` and out as [`Output::Token`], and every heartbeat runs the
//! give-way rule before its [`Output::Heartbeat`] (the `if x is None` arm, P1535-1548).  After
//! DONE it is exactly Python: note the first reused, hand a yielded read's reserved slot to the
//! run or release it, and then either finish — cancel, soft stop, `left <= 0`, a
//! stop/length/error `finish` or an EOS token — or continue in a slot, which is part B:
//! `continue_in_slot` is the named seam run 5 replaces.

use super::super::wire::{Command, Ids};
use super::batch::BatchCore;
use super::batch_back::{BatchState, Phase};
use super::ctl::{CtlEnd, CtlEvent, CtlRun, CTL_SILENT, LOST_STEP};
use super::{End, Input as I, Now, Output, SessionError, SlotBoard};

/// `YIELDS_MAX` (P1343): times one prompt read may give way to a shorter waiting one.
pub(super) const YIELDS_MAX: i64 = 2;

impl BatchCore {
    /// The alone decision (P1491-1520) and the solo head it sends.  A lone request is alone
    /// only when no slot is busy, nobody waits, the engine is not continuous and (it runs a
    /// solo anywhere or is not slot-0-locked); with `solo_any_slot` the run may sit in the slot
    /// holding the longest start, claimed and held empty first.  Not alone, or nothing left to
    /// run: the admission — part B.
    pub(super) fn enter_solo(&mut self, now: Now, board: &mut SlotBoard, out: &mut Vec<Output>) {
        self.solo_slot = None;
        let any_slot = self.facts.info.solo_any_slot;
        let mut alone = board.busy.iter().all(|busy| !*busy)
            && board.waiting == 0
            && (any_slot || !self.facts.info.slot0_solo)
            && !self.facts.batch.continuous; // P1499-1503
        if alone && self.left > 1 && any_slot {
            // P1504-1508: the slot holding the longest start, else a free one; claiming it
            // parks the run's KV there (`reserved_gen` is the glue's generation business).
            let meet = self.meets(board);
            let prefer = board.slot_hint(self.last_slot, self.gen);
            match board.pick_slot(
                &meet,
                self.size(),
                self.spec.session.as_deref(),
                self.spec.pin_session,
                prefer,
            ) {
                None => alone = false,
                Some(s) => {
                    if let Some(note) = board.slot_choice_note(s, &meet, self.size(), self.spec.session.as_deref()) {
                        out.push(Output::Note(note));
                    }
                    board.busy[s] = true;
                    board.claim_slot(s, self.spec.session.clone(), None);
                    self.solo_slot = Some(s);
                    self.reserved = Some(s);
                }
            }
        }
        if !(alone && self.left > 1) {
            self.continue_in_slot(now, false, board, out); // the admission of P1584+ is part B
            return;
        }
        // P1510-1520: `GEN|GENI|SGEN|SGENI <left><gen_keys()>[ <embeddings>] <ref>`.
        let keys = self.gen_keys();
        let ids = Ids::Held {
            handle: self.handle,
            extra: self.extra.clone(),
        };
        let slot = i64::try_from(self.solo_slot.unwrap_or(usize::MAX)).unwrap_or(i64::MAX);
        let cmd = match (self.solo_slot, self.spec.embeddings.as_ref()) {
            (Some(_), None) => Command::SGen {
                slot,
                max_new: self.left,
                keys,
                ids,
            },
            (Some(_), Some(e)) => Command::SGenI {
                slot,
                max_new: self.left,
                keys,
                embeddings: e.clone(),
                ids,
            },
            (None, None) => Command::Gen {
                max_new: self.left,
                keys,
                ids,
            },
            (None, Some(e)) => Command::GenI {
                max_new: self.left,
                keys,
                embeddings: e.clone(),
                ids,
            },
        };
        out.push(Output::Send(cmd));
        self.run0 = self.out.len();
        self.run_size = self.size(); // P1518
        self.yield_sent = false;
        self.yielded = None; // self._yielded = None (P1524)
        if let Some(s) = self.solo_slot {
            board.hold(s, 0, false); // the run overwrites what the slot held (P1519)
        }
        self.phase = Phase::Solo; // P1531: the engine is reading a solo run
        let (ctl, events) = CtlRun::new(
            true,
            self.facts.silence_s,
            self.size(),
            now,
            false, // no idle(): the solo run passes none (P1532-1534)
            self.events,
        );
        self.ctl = Some(ctl);
        self.state = BatchState::SoloRun; // P1523
        self.on_ctl_events(events, board, out); // a pre-set stop_soon STOPs at the loop top (P1080-1082)
        if self.events.left {
            // finding 1's entry rule: a close kept from a no-yield state (P1883-P1914,
            // P1921-P1938) lands at the solo read's first yield (P1542, P1556): STOP, drain.
            self.generator_exit(now, board, out);
        }
    }

    /// One input during the solo run: forward it to the read, then act on its end.
    pub(super) fn step_solo_run(&mut self, now: Now, input: I, board: &mut SlotBoard, out: &mut Vec<Output>) {
        match input {
            I::Cancel => self.events.cancel = true,
            I::StopSoon => self.events.stop_soon = true,
            I::ConsumerLeft => {
                // `GeneratorExit` at the solo read's yield (P1542, P1556) runs the outer
                // finally's solo arm through the ONE rule (P1827-P1829): STOP - whatever else
                // already sent one - and drain to the DONE; the drained DONE becomes `last`.
                self.events.left = true;
                self.generator_exit(now, board, out);
                return;
            }
            I::Ctl(_) | I::Slot(_) | I::Prompt(_) | I::Eof | I::Tick | I::BoardChanged => {}
        }
        let Some(mut ctl) = self.ctl.take() else { return };
        let mut events = Vec::new();
        let stop_when = |b: &SlotBoard| b.waiting > 0; // others(): a waiting request moves this one into a slot (P1526-1528)
        let end = ctl.step(now, input, board, &stop_when, &mut self.tally, &mut events);
        self.ctl = Some(ctl);
        self.on_ctl_events(events, board, out);
        match end {
            None => {}
            Some(CtlEnd::Done) => self.finish_solo_run(now, board, out),
            // admission answers a solo run should not see; both decide part B
            Some(CtlEnd::Badm { .. } | CtlEnd::Bwait) => self.continue_in_slot(now, false, board, out),
            Some(CtlEnd::Err(err)) => self.ctl_err_end(&err, now, board, out),
            Some(CtlEnd::Silent) => {
                out.push(Output::KillEngine {
                    reason: LOST_STEP.to_string(),
                });
                self.silent_end(CTL_SILENT.to_string(), now, board, out);
            }
            Some(CtlEnd::Died) => self.end_run(End::Error(SessionError::Died), false, true, now, board, out),
        }
    }

    /// What the generator did with each `_control` yield (P1529-1548).
    fn on_ctl_events(&mut self, events: Vec<CtlEvent>, board: &mut SlotBoard, out: &mut Vec<Output>) {
        for ev in events {
            match ev {
                CtlEvent::Stop => out.push(Output::Send(Command::Stop)),
                CtlEvent::Token { id, logprobs } => {
                    self.pending.push((id, logprobs)); // on_token -> pending.append (P1529 via P1102)
                    self.drain_pending(out); // `while pending` (P1530-1532)
                }
                CtlEvent::Heartbeat => {
                    self.give_way(board, out); // the BYIELD rule, before the `yield None` (P1535-1547)
                    out.push(Output::Heartbeat); // P1548
                }
                CtlEvent::Progress(note) => out.push(Output::Progress(note)),
                CtlEvent::Idle => {} // the solo run has no idle() (P1532-1534)
                CtlEvent::Yielded { slot, read } => self.yielded = Some((slot, read)),
            }
        }
    }

    /// `while pending: pop, out.append, yield` (P1530-1532, P1559-1561).
    pub(super) fn drain_pending(&mut self, out: &mut Vec<Output>) {
        for (id, logprobs) in self.pending.drain(..) {
            self.out.push(id);
            out.push(Output::Token { id, logprobs });
        }
    }

    /// The give-way rule of a heartbeat (P1536-1548): once per run, before the first token,
    /// with a media-capable or medialess read, under [`YIELDS_MAX`], with a much shorter
    /// prompt waiting and room — park the read in a slot and `BYIELD` it.
    fn give_way(&mut self, board: &mut SlotBoard, out: &mut Vec<Output>) {
        // can_yield() (P1462): BYIELD needs a media prefill only when there is one.
        let can_yield = self.spec.embeddings.is_none() || self.facts.batch.prefill_yield_media;
        if self.yield_sent || !self.out.is_empty() || !can_yield || self.yields >= YIELDS_MAX {
            return;
        }
        let free = if self.solo_slot.is_none() { 2 } else { 1 }; // two slots when it holds none yet, else one (P1539)
        if !board.shorter_waiting(self.size(), free) {
            return;
        }
        if self.solo_slot.is_none() {
            let meet = self.meets(board);
            // the yield pick (P190) passes no `prefer`: the partial read parks, not resumes
            if let Some(s) = board.pick_slot(
                &meet,
                self.size(),
                self.spec.session.as_deref(),
                self.spec.pin_session,
                None,
            ) {
                if let Some(note) = board.slot_choice_note(s, &meet, self.size(), self.spec.session.as_deref()) {
                    out.push(Output::Note(note));
                }
                // the slot the partial read will wait in (P1540-1544)
                board.busy[s] = true;
                board.claim_slot(s, self.spec.session.clone(), None);
                self.reserved = Some(s);
            }
        }
        if let Some(s) = self.reserved {
            // a solo run in a slot parks its read in that slot (P1545-1547)
            out.push(Output::Send(Command::BYield {
                slot: i64::try_from(s).unwrap_or(i64::MAX),
            }));
            self.yield_sent = true;
        }
    }

    /// After DONE (P1555-1583): the reuse note, the yielded/reserved handling, then finish or
    /// continue.  The engine is done with the request either way (`phase = "none"`, P1555).
    pub(super) fn finish_solo_run(&mut self, now: Now, board: &mut SlotBoard, out: &mut Vec<Output>) {
        self.phase = Phase::None; // P1557: the DONE was read, the engine is done with the request
        self.tally.note_first_reused(); // P1558
        self.drain_pending(out); // P1557-1559 (empty unless a yield was interrupted)
        if let Some((yielded_slot, _)) = self.yielded {
            // P1560-1562: the read gave way in the reserved slot: the run continues in it — part B.
            if self.reserved == Some(usize::try_from(yielded_slot).unwrap_or(usize::MAX)) {
                self.admit_slot = self.reserved.take(); // P1560 `slot, reserved = reserved, None`
                self.continue_in_slot(now, true, board, out); // the handed-off slot: no extra (P1562)
                return;
            }
        }
        if let Some(reserved) = self.reserved.take() {
            // P1563-1570: it did not give way — the slot kept the run's prompt and tokens,
            // and the reservation is released.  `slot_used` is stamped with the core's `Now`
            // seconds (no wall clock here; the pick's LRU reads it relatively).
            let gen_len = i64::try_from(self.out.len() - self.run0).unwrap_or(i64::MAX);
            board.solo_kept(
                self.solo_slot,
                self.run_size,
                gen_len,
                self.events.cancel,
                now.0.as_secs_f64(),
            );
            if let Some(s) = self.solo_slot {
                self.note(s, board);
                self.stamp_slot(s, board); // P215: the solo-in-slot pass ended here
            }
            if reserved < board.busy.len() {
                board.busy[reserved] = false; // the room waiters wake via the engine task
            }
        }
        // P1571-1576: finish, or continue in a batch slot.
        let finish = self.tally.last.finish.clone();
        self.left = self.spec.max_new - i64::try_from(self.out.len()).unwrap_or(i64::MAX);
        let soft = self.events.stop_soon;
        let on_eos = self.out.last().is_some_and(|t| self.facts.eos_ids.contains(t));
        if self.events.cancel
            || soft
            || self.left <= 0
            || matches!(finish.as_deref(), Some("stop" | "length" | "error"))
            || on_eos
        {
            self.tally.carry_run(true); // P1573
            self.end_run(
                End::Done {
                    last: self.tally.last.clone(),
                },
                true,
                true,
                now,
                board,
                out,
            );
            return;
        }
        self.tally.carry_run(false); // P1577
        self.continue_in_slot(now, false, board, out);
    }

    /// `extra = list(out)` (P1583), then P1584-1630: continue the request in a batch slot —
    /// run 5a's slot wait ([`batch_admit`](super::batch_admit)) hands from here.  The BADM
    /// exchange (P1660+) is run 5b's: it ends the session with the error naming it, with the
    /// ends' normal `finally` housekeeping (P1826-1867, P1436-1441) like any other end.  The
    /// request that already has a slot (P1633-1659) first runs the claim's tail: a handed-off
    /// read arrives with `admit_slot` set and `yielded` noted (P1564), which the tail routes
    /// into the give-way re-ask (P1643).
    pub(super) fn continue_in_slot(
        &mut self,
        now: Now,
        handed_off: bool,
        board: &mut SlotBoard,
        out: &mut Vec<Output>,
    ) {
        if !handed_off {
            self.extra = self.out.clone(); // P1583 inside `if slot is None` (P1571): the slot handoff carries nothing
        }
        self.enter_admit(now, handed_off, board, out); // P1584-1630
    }
}
