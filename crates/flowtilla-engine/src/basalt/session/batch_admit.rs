//! The slot wait of batch part B: `continue_in_slot`'s `if slot is None` (P1586-1630; design
//! `logs/briefs/DESIGN-session-core.md`).  The request has its held prompt, its `place` and
//! the after-run tally; now it waits for a slot.
//!
//! One turn of Python's `while True` (P1590) is one entry into [`BatchState::AdmitTop`], and
//! every entry suspends or ends within the same step: an idle slot whose epoch moved since the
//! `PMATCH` snapshot asks for a refresh (P1591-1595, carried out at P1626-1630), the KV-room
//! line grants or refuses the ask for a place in the free-slot line (P1596-1602), and a ticket
//! whose turn came over a free slot claims it (P1603-1612).  The claim's send - the BADM
//! exchange - is run 5b's [`BatchCore::send_admission`]; a turn without a claim gives the
//! control lines back (P1614-1621) - never wait for a slot holding them (P1616-1617) - and
//! waits for a board change or the 10 s cap (P1622), where a remembered cancel ends the
//! request through the ends' housekeeping (P1623-1625).  The part B try's `finally`
//! (P1734-1739), run by `end_run` on every way out of it, gives the ticket and the place
//! back; inside the loop only the refused ask (P1600-1602) and the claim (P1610) leave the
//! lines early.  A refresh takes the control lines again when the
//! wait gave them back (P1626-1630) and re-attaches: the `PMATCH` reply loops to the top
//! (P1632, routed by [`AttachBack::Admit`] in `batch_meet.rs`).  The tail after the loop
//! (P1633-1659) is this file's too: a request that waited for its slot takes the lines
//! again, one that gave way re-asks behind the waiting line, and both reach the placeholder
//! send with the lines held and the slot claimed.

use super::batch::{BatchCore, BatchState};
use super::batch_back::AttachBack;
use super::{End, Input as I, Now, Output, SessionError, SlotBoard};

/// `self.slot_cv.wait(timeout=10.0)` (P1622): the cap of one wait for a free slot.
pub(super) const SLOT_WAIT_S: f64 = 10.0;

impl BatchCore {
    /// `yields` (P1343): the BYIELDs this request has made - the give-way (P1647) counts them.
    #[must_use]
    pub fn yields(&self) -> i64 {
        self.yields
    }

    /// Enter the wait (P1583-1585): `ticket = None`, then the loop.  A handed-off read already
    /// HAS its slot (P1560) and gave way in it (P1564), so it skips the wait entirely - into
    /// the claim's tail (P1633-1659), which the give-way re-ask (P1643) always is.
    pub(super) fn enter_admit(&mut self, now: Now, handed_off: bool, board: &mut SlotBoard, out: &mut Vec<Output>) {
        self.attach_back = AttachBack::Admit; // P1584: from here an `attach` reply loops the wait, not the solo path
        self.in_admit_try = Some(now); // P1584: the try is open - its `finally` (P1734-1739) runs at every end
        self.ticket = None; // P1583
        if handed_off {
            self.after_slot_claim(now, board, out); // P1586 false: the wait is only for a request without a slot
            return;
        }
        self.state = BatchState::AdmitTop; // P1585 `while True`
        self.on_admit_top(now, board, out);
    }

    /// Whether the part B try (P1584-1733) is open: its `finally` (P1734-1739) gives the
    /// ticket and the place back at every `end_run` - and never for a request that did not
    /// enter part B.
    #[must_use]
    pub(super) fn is_admit(&self) -> bool {
        self.in_admit_try.is_some()
    }

    /// One turn of the loop top (P1591-1622).  Every path leaves the state suspended
    /// (`WaitCtl`, `Matching`, `AdmitWait`) or ended: `AdmitTop` is never observed between
    /// steps, so the core's `step` never delivers an input here.
    pub(super) fn on_admit_top(&mut self, now: Now, board: &mut SlotBoard, out: &mut Vec<Output>) {
        // P1591-1630: an idle slot this prompt holds (`held > 0`) whose epoch moved since the
        // `PMATCH` snapshot - what the slots cover is stale.  The refresh re-attaches, taking
        // the control lines first when the wait gave them back (P1626-1630).  A refresh is
        // always `stale` in `attach`'s sense, so it always sends the `PMATCH`.
        let refresh = (0..board.batch)
            .any(|b| !board.busy[b] && board.held[b] > 0 && self.epoch.get(b).is_none_or(|&e| e != board.epoch[b]));
        if refresh {
            if self.holding {
                self.attach(now, board, out); // P1631 `attach()` of the refresh turn
            } else {
                self.enter_wait_ctl(now, None, board, out); // P1627 `_take_control`; its take calls `attach`
            }
            return;
        }
        // P1596-1602: a request not yet entitled to ask for room holds no place in the slot
        // line; the entitlement takes the ticket, the refusal gives it back.  `place` was taken
        // at the first take-control (P1489), which always precedes any slot wait.
        let place = self.place.unwrap_or(0);
        let idle = !board.busy.iter().any(|&busy| busy);
        if board.admission.room_may_ask(place, board.slot_ends, idle) {
            if self.ticket.is_none() {
                self.ticket = Some(board.admission.join()); // P1598-1599
            }
        } else if let Some(ticket) = self.ticket.take() {
            board.admission.leave(ticket); // P1600-1602
        }
        // P1603-1612: the oldest ticket takes a free slot; the ticket is spent with the claim.
        // `slot_gen = self.gen` (P1609) is the glue's generation business (batch.rs).
        let chosen = board.pick_slot(
            &self.meets(board),
            self.size(),
            self.spec.session.as_deref(),
            self.spec.pin_session,
        );
        if let (Some(ticket), Some(slot)) = (self.ticket, chosen) {
            if board.admission.may_go(ticket) {
                board.busy[slot] = true; // P1607
                board.claim_slot(slot, self.spec.session.clone(), None); // P1608
                self.admit_slot = Some(slot);
                board.admission.leave(ticket); // P1610-1611
                self.ticket = None;
                // P1612-1613: the `break` to the claim's tail (P1633-1659).
                self.after_slot_claim(now, board, out);
                return;
            }
        }
        // P1614-1621 (`slot = None`): no claim.  Never wait for a slot holding the control
        // lines: a read that gave way waits in its slot for them, and only its end frees that
        // slot.  The raw lock release (P1619 `self.ctl.release()`), not `_release_control`:
        // P1618 carries the `admitting` drop, and the holder name stays, as Python's leaves it.
        if self.holding {
            board.admitting = (board.admitting - 1).max(0); // P1618
            board.ctl_free = true; // P1619; the waiters wake via the engine task (P1621)
            self.holding = false;
        }
        // P1622: `slot_cv.wait(timeout=10.0)` - a board change or the cap wakes the loop top.
        self.state = BatchState::AdmitWait { beat: now };
    }

    /// The wait for a free slot (P1614-1625).  Python wakes on a slot change or the timeout
    /// and reads the cancel right after the wait; the two wakes are [`I::BoardChanged`] and
    /// [`I::Tick`], and the flags land where Python would see them at that check.
    pub(super) fn step_admit_wait(&mut self, now: Now, input: &I, board: &mut SlotBoard, out: &mut Vec<Output>) {
        match input {
            I::BoardChanged | I::Tick => {
                if self.events.cancel {
                    // P1623-1625: the wait woke into a cancel - `return` through the housekeeping;
                    // the part B `finally` (P1734-1739, in `end_run`) gives the ticket and the
                    // place back.
                    let last = self.tally.last.clone();
                    self.end_run(End::Done { last }, true, true, now, board, out);
                    return;
                }
                self.state = BatchState::AdmitTop; // the `while True` top
                self.on_admit_top(now, board, out);
            }
            I::Cancel => self.events.cancel = true,
            I::StopSoon => self.events.stop_soon = true,
            I::ConsumerLeft => self.events.left = true, // lands at the generator's next suspension
            I::Eof => {
                // The engine died: Python would raise at the next send or drain, and the glue
                // ends the core here (batch.rs) - like the take-control's `alive()` raise
                // (P1355-1357), a dead engine gets no PFREE.
                self.end_run(End::Error(SessionError::Died), false, true, now, board, out);
            }
            I::Ctl(_) | I::Slot(_) | I::Prompt(_) => {}
        }
    }

    /// P1633-1659: the tail of the loop's pass, with the slot claimed or handed over.  The
    /// lines first (P1633-1638), then the give-way re-ask (P1643-1652), then the admission
    /// send: only a request that waited lacks the lines, and only a read that gave way has
    /// `yielded` set - the claim while holding and a handoff that never yielded go straight on.
    pub(super) fn after_slot_claim(&mut self, now: Now, board: &mut SlotBoard, out: &mut Vec<Output>) {
        if !self.holding {
            self.waited_for_slot(now, board, out); // P1633-1642
            return;
        }
        if self.yielded.is_some() {
            self.gave_way(now, board, out); // P1643-1659
            return;
        }
        self.send_admission(now, board, out); // P1660+: the lines held and the slot claimed (run 5b's send)
    }

    /// P1633-1642: the wait gave the control lines back (P1614-1621) - take them again through
    /// the waiting line (`after_epoch` is `None` here, P1634-1637); the take's `attach` (P1638)
    /// lands back on this tail at the give-way check.  Engine generation is not modelled
    /// (run 4 report): P1638-1642's `slot_gen != born` never holds, so the `attach` match is
    /// never forced and the re-pick has no code.
    pub(super) fn waited_for_slot(&mut self, now: Now, board: &mut SlotBoard, out: &mut Vec<Output>) {
        self.attach_back = AttachBack::ClaimTail; // P1638: after the `attach` the tail continues at P1643
        self.enter_wait_ctl(now, None, board, out); // P1634 `_take_control`; its take calls `attach`
    }

    /// P1643-1659: the read gave way in this slot, so the waiting requests go first: the
    /// parked read is held again (P1644), the slot noted, `yielded` spent and counted
    /// (P1645-1647), the lines given back (P1648-1649) - and taken again only past the
    /// `ctl_epoch` read right after the release (P1650-1652).  The take's `attach` (P1656)
    /// reaches the admission send.  Engine generation is not modelled (run 4 report):
    /// P1656-1659's `slot_gen != born` never holds.
    pub(super) fn gave_way(&mut self, now: Now, board: &mut SlotBoard, out: &mut Vec<Output>) {
        let Some((_slot, read)) = self.yielded else {
            self.send_admission(now, board, out); // the caller's P1643 check keeps this a formality
            return;
        };
        if let Some(slot) = self.admit_slot {
            // P1644 `_hold(slot, yielded[1])` passes no `cancelled`: the keyword default
            // `cancelled=False` (P1867-1873) applies, whatever the request's own cancel says.
            board.hold(slot, read, false);
            self.note(slot, board); // P1645
        }
        self.yielded = None; // P1646
        self.yields += 1; // P1647
        board.release_control(self.spec.session.as_deref()); // P1648 `_release_control`
        self.holding = false; // P1649
        let after_epoch = board.ctl_epoch; // P1650-1651: the epoch read right after the release
        self.attach_back = AttachBack::Admission; // P1656: after the `attach` the admission send
        self.enter_wait_ctl(now, Some(after_epoch), board, out); // P1652 `_take_control(after_epoch=ctl_epoch)`
    }

    /// The claimed slot's next move: the BADM/BWAIT admission (P1660+, part B continued) is
    /// run 5b's port.  Until it lands the session ends with the error naming the run: every
    /// arrival comes through the claim's tail (P1633-1659) with the lines held and the slot
    /// claimed, and `end_run`'s housekeeping (P1826-1867) gives the ticket and the place back
    /// (P1734-1739) and frees the slot with it (P1863-1866).
    pub(super) fn send_admission(&mut self, now: Now, board: &mut SlotBoard, out: &mut Vec<Output>) {
        let why = "the batch admission send is not ported yet (LA3 run 5b)";
        self.end_run(
            End::Error(SessionError::Engine {
                message: why.to_string(),
                raw: why.to_string(),
            }),
            true,
            true,
            now,
            board,
            out,
        );
    }
}
