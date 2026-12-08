//! The control-line invariant checks of the batch property oracle (`prop_oracle.rs`,
//! continued under the file-size rule): what one step must or must not answer, per the
//! P-lines cited in each message - the control-line endings (P1078-P1156) and the solo
//! read's accounting (P1563-P1570, P1644).  The slot-line and board checks live in
//! [`super::prop_slot`].  [`Ctx`] carries the step's observations so the checks stay small.

use flowtilla_engine::basalt::session::{Input, Now, SlotBoard};
use flowtilla_engine::basalt::wire::{Command, EngineLine};

use super::prop_oracle::{plus, tag, Ph, Sess, Str};

/// The run command the step sent, if any: it re-holds its slot at 0 at the send (P1675).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum RunSend {
    None,
    Solo,
    Batch,
}

/// One step as the checks see it: the session's BEFORE picture and the step's counts.
/// Sizes never come from here: the accounting uses the oracle's own `Sess::osz()`.
pub(crate) struct Ctx<'a> {
    pub i: usize,
    pub prev: Ph,
    pub now: Now,
    pub board: &'a SlotBoard,
    pub n_end: usize,
    pub n_bstop: usize,
    pub stop_out: bool,
    pub run: RunSend,
    /// a `KillEngine` or a silent `End` went: the step spoke the silence (invariant 5).
    pub silent_out: bool,
}

/// The slot a run command names (`GEN` names none).
pub(crate) fn gen_slot(c: &Command) -> Option<usize> {
    let (Command::SGen { slot, .. }
    | Command::SGenI { slot, .. }
    | Command::BGen { slot, .. }
    | Command::BGenI { slot, .. }) = c
    else {
        return None;
    };
    usize::try_from(*slot).ok()
}

pub(crate) fn owns(board: &SlotBoard, sl: usize, me: &str) -> bool {
    board.busy.get(sl).copied().unwrap_or(false) && board.owner.get(sl).is_some_and(|o| o.as_deref() == Some(me))
}

/// What one control-channel line makes of the phase, and what it must end (P1078-P1156,
/// P1563-P1570, P1695-P1733, P1826-P1836); it also moves the windows the lines feed.
pub(crate) fn check_ctl_line(s: &mut Sess, c: &Ctx<'_>, input: &Input) -> Result<(), String> {
    let (i, prev, now, n_end) = (c.i, c.prev, c.now, c.n_end);
    check_admit_ctl(s, c, input)?;
    if matches!(input, Input::Ctl(EngineLine::Done(_))) {
        if prev == Ph::DrainSolo && n_end == 0 {
            return Err(tag(
                i,
                prev,
                now,
                "the solo drain's DONE did not end the request (P1829)",
            ));
        }
        if prev == Ph::Solo {
            check_solo_done(s, c)?; // unless a Send moves it on: finish, re-attach or admit
        }
    }
    if let Input::Ctl(EngineLine::Yielded { slot, read }) = input {
        if matches!(prev, Ph::Solo | Ph::Admit) {
            s.yield_slot = usize::try_from(*slot).ok(); // noted (P1524, P1151-P1153)
            s.yield_read = Some(*read); // the read figure the hand-off holds (P1644)
        }
    }
    if matches!(input, Input::Ctl(EngineLine::Pmatch { .. })) && prev == Ph::Match {
        s.ph = Ph::Ctl; // the alone decision or the wait, wherever the Sends land
    }
    if matches!(input, Input::Ctl(EngineLine::Err(_)))
        && matches!(prev, Ph::Solo | Ph::Admit | Ph::Match | Ph::DrainSolo | Ph::DrainAdmit)
        && n_end == 0
    {
        return Err(tag(i, prev, now, "the ERR did not end the read (P1154-P1156)"));
    }
    if matches!(input, Input::Eof) {
        if prev == Ph::Bg {
            s.ph = Ph::Ended; // the background drain's "gone" (P1263)
        } else if prev != Ph::Ended && n_end == 0 {
            return Err(tag(i, prev, now, "the EOF did not end the request"));
        }
    }
    if let Input::Prompt(EngineLine::PromptHandle { handle, n }) = input {
        s.handle = *handle;
        s.prompt_n = *n; // the fake's `PROMPT <h> <n>` (fb.py:53): the `n` of P1471
        if prev == Ph::Hold {
            s.ph = Ph::Ctl;
        }
    }
    if matches!(input, Input::Prompt(EngineLine::PromptErr(_))) && prev == Ph::Hold && n_end == 0 {
        return Err(tag(
            i,
            prev,
            now,
            "the refused hold did not end the request (P1905-P1915)",
        ));
    }
    // the windows every read moves with its channel's lines (P1092, P1186, P1771, P1234)
    if matches!(input, Input::Ctl(_) | Input::Prompt(_)) {
        if matches!(prev, Ph::Solo | Ph::Admit) {
            if let Some(a) = s.allow.as_mut() {
                a.heard(now);
                if let Input::Ctl(line) = input {
                    if let EngineLine::Token(_) = line {
                        a.on_token();
                    }
                    if let EngineLine::Pp { read, tok_s, .. } = line {
                        a.on_pp(*read, tok_s.unwrap_or(0.0));
                    }
                    if let EngineLine::Resume(Some(n)) = line {
                        a.on_resume(*n);
                    }
                }
            }
        } else if matches!(prev, Ph::Match | Ph::DrainSolo | Ph::DrainAdmit) {
            s.heard = now;
        }
    }
    Ok(())
}

/// The admission read's and its drain's answer to `BADM` and `BWAIT` (P1695-P1744,
/// P1830-P1836): the stream hand-over, the gave-way retry and the release hand-over.
fn check_admit_ctl(s: &mut Sess, c: &Ctx<'_>, input: &Input) -> Result<(), String> {
    let (i, prev, now, board, n_end) = (c.i, c.prev, c.now, c.board, c.n_end);
    if let Input::Ctl(EngineLine::Badm { code, slot }) = input {
        let cont = *code == 1 || *code == 2;
        if prev == Ph::Admit {
            if s.slot != usize::try_from(*slot).ok() {
                return Err(tag(
                    i,
                    prev,
                    now,
                    &format!("the BADM names slot {slot}, the claim was {:?}", s.slot),
                ));
            }
            if cont {
                if !board.ctl_free {
                    return Err(tag(i, prev, now, "the stream handover kept the control lines (P1740)"));
                }
                s.gen0 = s.out_len() - i64::from(*code == 1); // P1746: `notok` is code 2
                s.str = Str::default();
                // P1753-P1766: the stream loop top already spent its BSTOP on the
                // cancel/stop_soon flag the hand-over step carried.
                s.str.stream_stop = c.n_bstop > 0;
                s.heard = now;
                s.ph = Ph::Stream;
            } else if n_end == 0 {
                // P1731-P1732: only a read that gave way in its own slot retries
                // without ending, the slot still claimed; else P1733-P1744 ends.
                let gave_way = s.yield_slot.is_some() && s.yield_slot == s.slot;
                if !gave_way || s.ev.cancel {
                    return Err(tag(i, prev, now, "the BADM 0 did not end the admission (P1733-P1744)"));
                }
                s.rst.stop_sent = false; // the retry opens a fresh read (P1731)
                s.allow = None;
                s.ph = Ph::Ctl; // back into the wait loop, the slot still claimed
            } else if s.slot.is_some_and(|sl| board.busy[sl]) {
                return Err(tag(i, prev, now, "the BADM 0 left the slot busy (P1863-P1865)"));
            }
        } else if prev == Ph::DrainAdmit {
            if cont {
                drain_handover(s, c)?;
            } else if n_end == 0 {
                return Err(tag(
                    i,
                    prev,
                    now,
                    "the admit drain's BADM 0 did not end the request (P1835-P1836)",
                ));
            }
        }
    }
    if matches!(input, Input::Ctl(EngineLine::Bwait(_))) {
        if prev == Ph::Admit {
            // plant (ae) target: P1701-P1703 hands the claimed slot back, P1704 the lines.
            if s.slot.is_some_and(|sl| board.busy[sl]) {
                return Err(tag(
                    i,
                    prev,
                    now,
                    &format!("the BWAIT left slot {:?} busy (P1701-P1703)", s.slot),
                ));
            }
            if !board.ctl_free {
                return Err(tag(i, prev, now, "the BWAIT kept the control lines (P1704)"));
            }
            s.slot = None;
            s.ph = Ph::Ctl;
        } else if prev == Ph::DrainAdmit && n_end == 0 {
            return Err(tag(
                i,
                prev,
                now,
                "the admit drain's BWAIT did not end the request (P1835-P1836)",
            ));
        }
    }
    Ok(())
}

/// P1833-P1834 + P1849-P1852: the drained `BADM 1|2` hands the claimed slot to the
/// release: held empty, BSTOP out, no End yet, the lines free.
fn drain_handover(s: &mut Sess, c: &Ctx<'_>) -> Result<(), String> {
    let (i, prev, now, board) = (c.i, c.prev, c.now, c.board);
    let sl = s
        .slot
        .ok_or_else(|| tag(i, prev, now, "the admit drain claims no slot"))?;
    if board.held.get(sl).copied() != Some(0) {
        return Err(tag(
            i,
            prev,
            now,
            "the drained BADM 1|2 handover did not hold the slot empty (P1850)",
        ));
    }
    if c.n_bstop == 0 {
        return Err(tag(
            i,
            prev,
            now,
            "the drained BADM 1|2 sent no release BSTOP (P1849-P1852, P1200)",
        ));
    }
    if c.n_end > 0 {
        return Err(tag(
            i,
            prev,
            now,
            "the drained BADM 1|2 ended at once (P1854: the End waits for the slot)",
        ));
    }
    if !board.ctl_free {
        return Err(tag(i, prev, now, "the drained handover kept the control lines (P1740)"));
    }
    s.stream_n = 0; // P1851: the admit drain's `gen0 is None`
    s.tail = 0;
    s.heard = now;
    s.until = if s.ev.cancel { Some(plus(now, 2.0)) } else { None }; // P1257
    s.ph = Ph::Release;
    Ok(())
}

/// The solo read's `DONE`: the slot keeps the conversation the run left (P1563-P1570,
/// P1875-P1881), or the gave-way read's figure (P1644).
fn check_solo_done(s: &mut Sess, c: &Ctx<'_>) -> Result<(), String> {
    let (i, prev, now, board) = (c.i, c.prev, c.now, c.board);
    let Some(sl) = s.slot else {
        s.ph = Ph::Ctl; // a `GEN` read holds no slot
        return Ok(());
    };
    if !s.rst.solo_slot {
        s.ph = Ph::Ctl;
        return Ok(());
    }
    if c.run != RunSend::None {
        // the DONE opened a fresh run on the slot: its send already re-held it at 0 (P1675).
        s.ph = Ph::Ctl;
        return Ok(());
    }
    if s.yield_slot == Some(sl) {
        // P1644: the handed-off slot holds the read figure the `YIELDED <slot> <read>` named.
        let want = s
            .yield_read
            .ok_or_else(|| tag(i, prev, now, "the YIELDED line named no read figure (P1644)"))?;
        if board.held.get(sl).copied() != Some(want) {
            return Err(tag(
                i,
                prev,
                now,
                &format!(
                    "the handed-off slot holds {:?}, the YIELDED read is {want} (P1644)",
                    board.held.get(sl)
                ),
            ));
        }
    } else {
        // P1563-P1570 + P1875-P1881: prompt plus every token fed but the last.
        let gl = i64::try_from(s.yielded - s.run0).unwrap_or(0);
        let want = if gl > 0 { s.run_size + gl - 1 } else { 0 };
        if board.held.get(sl).copied() != Some(want) {
            return Err(tag(
                i,
                prev,
                now,
                &format!(
                    "the solo run left slot {sl} holding {:?}, oracle {want} (P1875-P1881)",
                    board.held.get(sl)
                ),
            ));
        }
        if board.busy[sl] {
            return Err(tag(
                i,
                prev,
                now,
                "the finished solo run's reserved slot stayed busy (P1858-P1859)",
            ));
        }
        if board.cancelled[sl] != s.ev.cancel {
            return Err(tag(i, prev, now, "the solo_kept cancel flag disagrees (P1565, P1878)"));
        }
    }
    s.ph = Ph::Ctl; // unless a Send moves it on: finish, re-attach or admit
    Ok(())
}
