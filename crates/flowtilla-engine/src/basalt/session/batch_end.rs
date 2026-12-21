//! The ends of the batch core (part A): the consumer-left `finally` (P1845-1867), the meet
//! notes (P1466-1470) and the housekeeping every end shares — release the lines (P1861-1862),
//! `PFREE` the held prompt (P1436-1441), then the end
//! (design `logs/briefs/DESIGN-session-core.md`).

use std::time::Duration;

use super::super::wire::{Command, EngineErr, EngineLine};
use super::allow::HEARTBEAT_S;
use super::batch::BatchCore;
use super::batch_back::{BatchState, DrainFor, Phase};
use super::drain::{DrainCtl, DrainEnd};
use super::err_kind::classify_err;
use super::{raw_err_text, End, Input as I, Now, Output, SessionError, SlotBoard, TakeResult};

impl BatchCore {
    /// The consumer's close, ONE rule (finding 1): `gen.close()` raises `GeneratorExit` AT the
    /// `yield` the generator stands on, and the `finally` P1819-P1864 runs from that point by
    /// `phase`: a `none` phase drains nothing (P1826) and takes the plain end (P1839-P1864),
    /// `solo` STOPs and drains to the `DONE` (P1827-P1829), `admit` STOPs and drains to the
    /// `BADM`/`BWAIT` (P1830-P1832), and `slot` hands the slot to `_release_slot_when_done`
    /// through `end_run`'s P1849-P1852 arm.  The yields it can land on: the take loop's
    /// heartbeat P1377, the room wait's heartbeat P1714, the admission read's P1691/P1694, the
    /// solo run's P1542/P1556/P1562 and the slot stream's P1769/P1789 (the slot wait of
    /// P1586-P1630 has no `yield None`: its blocking `slot_cv.wait` P1622 is the state the
    /// brief counts as suspended).  A close remembered from a no-yield stretch
    /// (`_hold_prompt` P1883-P1914, `_meet` P1921-P1938, the re-hold) lands the same way on
    /// ENTERING the next yield state, where the entry points call this too.
    pub(super) fn generator_exit(&mut self, now: Now, board: &mut SlotBoard, out: &mut Vec<Output>) {
        match self.phase {
            Phase::None => {
                self.leave_wait_ctl(board); // P1379-P1382: `_take_control`'s `finally` leaves the line
                let last = self.tally.last.clone();
                self.end_run(End::Done { last }, true, true, now, board, out);
            }
            Phase::Solo => {
                out.push(Output::Send(Command::Stop)); // P1828: STOP - whatever else already sent one
                self.ctl = None;
                self.state = BatchState::DrainCtl {
                    drain: DrainCtl::new(&["DONE"], self.facts.silence_s, now), // P1829
                    drain_for: DrainFor::Solo,                                  // P1827
                };
            }
            Phase::Admit => {
                out.push(Output::Send(Command::Stop)); // P1831
                self.ctl = None;
                self.state = BatchState::DrainCtl {
                    drain: DrainCtl::new(&["BADM", "BWAIT"], self.facts.silence_s, now), // P1832
                    drain_for: DrainFor::Admit,
                };
            }
            Phase::Slot => {
                // P1826: the slot drains nothing; `end_run` stamps, holds and releases (P1847-P1852).
                let last = self.tally.last.clone();
                self.end_run(End::Done { last }, true, true, now, board, out);
            }
        }
    }

    /// The consumer-left finally (P1819-1836 with the housekeeping of P1839-1865): the solo
    /// drain's line (a `DONE`, or an `ERR`/EOF ending the wait quietly) becomes `last` and
    /// the request ends done; the admit drain's `BADM <slot> 1|2` gives the held slot to the
    /// slot stream instead (P1833-1834) and every other drained line carries the run
    /// (P1835-1836).  The swallowed silence kills the carry, as Python's
    /// `except EngineDied: pass` does (P1837-1838).
    pub(super) fn step_final_drain(&mut self, now: Now, input: I, board: &mut SlotBoard, out: &mut Vec<Output>) {
        // `cancel` is an Event that STAYS set (finding 2): the drain itself passes it (P1230),
        // but the end that follows reads it - `_release_slot_when_done(cancel=cancel)` P1852
        // with its P1254-P1257 drain and P1248 free, and `_solo_kept(..., cancelled=...)` P1843.
        if matches!(input, I::Cancel) {
            self.events.cancel = true;
        }
        // An admit drain (phase `admit`) leaves the slot's lines in `slot_early`
        // for the release the drained BADM opens, as in AdmitRead; a solo drain
        // has no slot stream to read them.
        if matches!(
            self.state,
            BatchState::DrainCtl {
                drain_for: DrainFor::Admit,
                ..
            }
        ) {
            if let I::Slot(line) = &input {
                self.buffer_early_slot(line.clone());
            }
        }
        let (end, drain_for) = match &mut self.state {
            BatchState::DrainCtl { drain, drain_for } => (drain.step(now, input, &mut self.tally), *drain_for),
            BatchState::Holding { .. }
            | BatchState::WaitCtl { .. }
            | BatchState::Matching { .. }
            | BatchState::SoloRun
            | BatchState::AdmitRead { .. }
            | BatchState::SlotStream(..)
            | BatchState::RoomWait { .. }
            | BatchState::Rehold { .. }
            | BatchState::AdmitTop
            | BatchState::AdmitWait { .. }
            | BatchState::SlotRelease(..)
            | BatchState::SlotReleaseBg(..)
            | BatchState::Ended => return,
        };
        match end {
            None => {}
            Some(DrainEnd::Line(line))
                if drain_for == DrainFor::Admit && matches!(line, EngineLine::Badm { code: 1 | 2, .. }) =>
            {
                // P1833-1834: the drained `BADM <slot> 1|2` says the admission continues:
                // `phase = "slot"`, so P1835-1836 carries NOTHING - the slot is held empty
                // and `_release_slot_when_done` takes it over (P1849-1852, run 6b): the
                // `end_run` below starts the release and this `End` is Python's
                // fallthrough, P1854-P1861 recomputes it from the release's fields.
                self.phase = Phase::Slot; // P1834
                let last = self.tally.last.clone();
                self.end_run(End::Done { last }, true, true, now, board, out);
            }
            Some(DrainEnd::Line(_) | DrainEnd::Err(_)) => {
                // the line that ends either drain: `drained and phase != "slot"`, so the run
                // is carried (P1835-1836) and the end is `Done` with the drain's `last`.
                self.tally.carry_run(true);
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
            }
            Some(DrainEnd::Eof) => {
                self.tally.carry_run(true);
                self.end_run(
                    End::Done {
                        last: self.tally.last.clone(),
                    },
                    false,
                    true,
                    now,
                    board,
                    out,
                );
            }
            Some(DrainEnd::Silent) => {
                out.push(Output::KillEngine {
                    reason: super::ctl::LOST_STEP.to_string(),
                });
                self.end_run(
                    End::Done {
                        last: self.tally.last.clone(),
                    },
                    false,
                    true,
                    now,
                    board,
                    out,
                );
            }
        }
    }

    /// `stamp_slot(stamps, slot)` (process_slots.py:408-412): this pass ended in `slot`
    /// (the `_hold` just moved its epoch), so the request's next pass looks for its
    /// conversation there. Python's `stamps` is the request's dict; here the stamp
    /// lives on the core and the glue carries it into the next pass's spec.
    pub(super) fn stamp_slot(&mut self, slot: usize, board: &SlotBoard) {
        if let Some(stamp) = board.stamp_slot(slot, self.gen) {
            self.last_slot = Some(stamp);
        }
    }

    /// `note(slot)` (P1466-1468): the slot now holds a start of the prompt — its own run's
    /// tokens — at its current epoch.
    pub(super) fn note(&mut self, slot: usize, board: &SlotBoard) {
        let (Some(&m), Some(&e)) = (board.held.get(slot), board.epoch.get(slot)) else {
            return;
        };
        let want = board.batch.max(slot + 1);
        if self.meet.len() < want {
            self.meet.resize(want, super::SlotMatch::default());
        }
        if self.epoch.len() < want {
            self.epoch.resize(want, 0);
        }
        if let (Some(slot_meet), Some(slot_epoch)) = (self.meet.get_mut(slot), self.epoch.get_mut(slot)) {
            slot_meet.matched = m; // the folded `:turn` flag is not `note`'s to touch
            *slot_epoch = e;
        }
    }

    /// `meets()` (P1469-1470): what each slot still covers of the prompt — nothing once its
    /// epoch moved.
    pub(super) fn meets(&self, board: &SlotBoard) -> Vec<super::SlotMatch> {
        (0..board.batch)
            .map(|b| {
                let m = self.meet.get(b).copied().unwrap_or_default();
                let e = self.epoch.get(b).copied().unwrap_or(0);
                if e == board.epoch.get(b).copied().unwrap_or(0) {
                    m
                } else {
                    super::SlotMatch::default()
                }
            })
            .collect()
    }

    /// The lines go back: `SlotBoard::release_control` (P1389-P1393) releases unconditionally
    /// because Python only calls it while holding; the guard here keeps a core from freeing
    /// lines another core holds.
    pub(super) fn release_lines(&mut self, board: &mut SlotBoard) {
        if self.holding {
            board.release_control();
            self.holding = false;
        }
    }

    /// The ends after a run: the `_generate_batched` finally releases the lines (P1861-1862),
    /// frees a `reserved` slot that the after-DONE housekeeping did not hand on or free
    /// (P1855-1860), and `generate_batched`'s finally PFREEs the held prompt (P1436-1441).
    /// `phase == "slot"` (P1849-1853) ends nothing: it stamps, holds and hands the slot to
    /// `_release_slot_when_done` (`batch_release`), which ends the request when the slot
    /// is released: `end_run`'s `end` and `pfree` arguments are not used on this path -
    /// P1854-P1861 recomputes the end from the release's fields and P1436's `alive()` is
    /// the release's ending (the `BDONE` and the wait end live, the gone end does not).
    pub(super) fn end_run(
        &mut self,
        end: End,
        pfree: bool,
        release: bool,
        now: Now,
        board: &mut SlotBoard,
        out: &mut Vec<Output>,
    ) {
        if self.is_admit() {
            // P1734-1739: EVERY way out of the part B try runs its `finally`: the ticket goes
            // back to the free-slot line if it is still held, the place to the room line.
            // The engine task's `slot_cv.notify_all()` of P1739 is the glue's wake.  The
            // admission's `break` (P1733) reaches the same end through this housekeeping.
            if let Some(ticket) = self.ticket.take() {
                board.admission.leave(ticket); // P1735-1736
            }
            if let Some(place) = self.place.take() {
                board.admission.room_leave(place); // P1738
            }
            self.in_admit_try = None;
        }
        if release {
            self.release_lines(board); // P1736, P1861
        }
        if let Some(reserved) = self.reserved.take() {
            // P1855-1860, on EVERY end of the generator: the reserved slot goes free, with
            // `_solo_kept` only when it is the solo slot (P1856-1857).  The give-way handoff
            // cleared `reserved` before continuing (P1560-1562), so a run that parked its read
            // and continues in it keeps its slot; the after-DONE housekeeping (P1563-1570)
            // cleared it too, so this fires at most once.  The `gen == reserved_gen` guard is
            // LA4's glue: a restart ends or restarts the core, so it holds here.
            if self.solo_slot == Some(reserved) {
                let gen_len = i64::try_from(self.out.len() - self.run0).unwrap_or(i64::MAX);
                board.solo_kept(
                    self.solo_slot,
                    self.run_size,
                    gen_len,
                    self.events.cancel,
                    now.0.as_secs_f64(),
                );
            }
            if reserved < board.busy.len() {
                board.busy[reserved] = false; // P1858-1859: the room waiters wake via the engine task
            }
        }
        if let Some(slot) = self.admit_slot.take() {
            // P1847-1865: the slot this request claimed (or was handed at P1560) is stamped;
            // `phase == "slot"` hands it on to `_release_slot_when_done` (run 6b), every
            // other end frees it.  The `gen == slot_gen` guard is the glue's.
            if slot < board.busy.len() {
                board.used[slot] = now.0.as_secs_f64(); // P1848 (`time.time()`: the core's `Now` seconds)
                if self.phase == Phase::Slot {
                    // P1849-P1853: the slot stream's handover - `_hold(slot, 0)` with
                    // Python's default `cancelled=False`, the P1851 `stream` figure and
                    // `_release_slot_when_done`.  `gen0` is the stream's local: a release
                    // reached from `SlotStream` has it (the consumer left mid-stream), the
                    // admit drain never set it (`None`).  The passed `end` is Python's
                    // fallthrough: P1854-P1861 recomputes it when the release ends.
                    board.hold(slot, 0, false); // P1850
                    let gen0 = if let BatchState::SlotStream(l) = &self.state {
                        Some(l.gen0)
                    } else {
                        None // the admit drain's release: P1851's `gen0 is None`
                    };
                    let out_len = i64::try_from(self.out.len()).unwrap_or(i64::MAX);
                    let stream = gen0.filter(|g| out_len > *g).map(|g| self.size() + out_len - g); // P1851
                    self.enter_slot_release(slot, stream, now, board, out);
                    return;
                }
                board.busy[slot] = false; // P1863-1865
            }
        }
        self.finish_run(end, pfree, out);
    }

    /// The end of every end: the runner goes, the held prompt is `PFREE`d while the
    /// engine lives (P1436-P1441) and the one `End` goes out (invariant 1).  The slot
    /// release reaches it through `free_slot`/`pfree_send`/`finish_run` (`batch_release`),
    /// not through `end_run`.
    pub(super) fn finish_run(&mut self, end: End, pfree: bool, out: &mut Vec<Output>) {
        self.state = BatchState::Ended;
        self.ctl = None;
        self.pfree_send(pfree, out);
        out.push(Output::End(end));
    }

    /// The `PFREE <handle>` of P1436-P1441: the held prompt goes back while the engine is
    /// alive - a silent or EOF end passes `pfree = false` (the killed engine fails the
    /// `alive()` of P1436).
    pub(super) fn pfree_send(&mut self, pfree: bool, out: &mut Vec<Output>) {
        if pfree && self.held_ok {
            out.push(Output::Send(Command::PFree { handle: self.handle }));
        }
    }

    /// Python's `request_err` raising out of the run: no STOP, no drain, but the lines go back
    /// and a live engine still gets the PFREE (P1154-1156, P1861, P1436).
    pub(super) fn ctl_err_end(&mut self, err: &EngineErr, now: Now, board: &mut SlotBoard, out: &mut Vec<Output>) {
        // Python's control path raises `request_err(line[4:].strip())` with
        // no `shown`: a coded context ERR is the request's (the kv_room
        // wording included), never explained here.
        let raw = raw_err_text(err);
        let end = classify_err(err, &raw, None);
        self.end_run(End::Error(end), true, true, now, board, out);
    }

    /// A silent end: the kill note went out before the call (Python kills inside
    /// `_batch_timeout`), no PFREE (the killed engine fails the finally's `alive()`, P1436).
    pub(super) fn silent_end(&mut self, why: String, now: Now, board: &mut SlotBoard, out: &mut Vec<Output>) {
        self.end_run(End::Error(SessionError::Silent(why)), false, true, now, board, out);
    }

    /// The held-prompt wait for the lines (P1345-1387): the take at the loop top, the stored
    /// flags only when no take came (P1355-1377), the 10 s heartbeat, and the ends of the
    /// wait - each of them the finally's housekeeping with no run ever sent.
    pub(super) fn step_wait_ctl(&mut self, now: Now, input: &I, board: &mut SlotBoard, out: &mut Vec<Output>) {
        match input {
            I::Cancel => {
                // the poll sees it at the loop top: a free take still wins (P1361-1369), the
                // remembered flag closes the request only when no take came (P1373-1374) -
                // no run ever started, so End(Done) and no run command; the finally still
                // PFREEs the held prompt (P1436-1441).
                self.events.cancel = true;
                self.on_wait_ctl_top(now, board, out);
            }
            I::Eof => {
                // `_take_control`'s alive() raise (P1355-1357): the request was not sent.
                self.leave_wait_ctl(board);
                self.end_run(End::Error(SessionError::Died), false, true, now, board, out);
            }
            I::ConsumerLeft => {
                // the close is `GeneratorExit` at the heartbeat yield P1377 - NOW, not at some
                // later loop top: the take loop never checks it (P1373-P1374 checks only
                // `cancel`), so no take is tried first (P1359-P1369 are what a running loop
                // does, and a closed generator does not run them again).
                self.events.left = true;
                self.generator_exit(now, board, out);
            }
            I::Tick => {
                self.on_wait_ctl_top(now, board, out); // the take first, the flags after a turn without one (P1355-1377)
                if let BatchState::WaitCtl { beat, .. } = &mut self.state {
                    if now.0 >= beat.0 + Duration::from_secs_f64(HEARTBEAT_S) {
                        *beat = now;
                        out.push(Output::Heartbeat); // P1375-1377
                    }
                }
            }
            I::BoardChanged => self.try_hold_ctl(now, board, out),
            I::StopSoon => self.events.stop_soon = true,
            I::Ctl(_) | I::Slot(_) | I::Prompt(_) => {}
        }
    }

    /// One turn at the lines (P1360-1366); taken means attached (P1480-1492).
    pub(super) fn try_hold_ctl(&mut self, now: Now, board: &mut SlotBoard, out: &mut Vec<Output>) {
        let (ticket, after_epoch) = match self.state {
            BatchState::WaitCtl {
                ticket, after_epoch, ..
            } => (ticket, after_epoch),
            BatchState::Holding { .. }
            | BatchState::Matching { .. }
            | BatchState::SoloRun
            | BatchState::AdmitRead { .. }
            | BatchState::SlotStream(..)
            | BatchState::RoomWait { .. }
            | BatchState::Rehold { .. }
            | BatchState::DrainCtl { .. }
            | BatchState::AdmitTop
            | BatchState::AdmitWait { .. }
            | BatchState::SlotRelease(..)
            | BatchState::SlotReleaseBg(..)
            | BatchState::Ended => return,
        };
        if board.try_take(ticket, after_epoch, true) == TakeResult::Taken {
            self.holding = true; // P1480
            if self.place.is_none() {
                self.place = Some(board.admission.arrive()); // P1489: once per request, right after the first take
            }
            match self.attach_back {
                // P1638/P1656: the claim's tail and the give-way re-ask take with
                // `attach(match=slot_gen != born)`; no engine restart is modelled (run 4
                // report), the match never holds, and P1459's re-`_meet` stays unasked -
                // the tail continues without a `PMATCH`.
                super::batch_back::AttachBack::ClaimTail | super::batch_back::AttachBack::Admission => {
                    self.after_attach(now, board, out);
                }
                // P1495/P1502/P1630: the part A takes and the refresh attach() do meet.
                super::batch_back::AttachBack::Solo | super::batch_back::AttachBack::Admit => {
                    self.attach(now, board, out);
                }
            }
        }
    }
}
