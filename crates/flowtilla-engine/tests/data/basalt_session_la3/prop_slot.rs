//! The slot-channel and end-of-step invariant checks (`prop_invar.rs`, continued under
//! the file-size rule): the stream and release `BDONE` accounting (P1778-P1818,
//! P1234-P1250), the silence windows (invariant 5) and the one-owner tables
//! (P1480, P1488, P1607, P1672-P1675).

use flowtilla_engine::basalt::session::{Input, SlotBoard};
use flowtilla_engine::basalt::wire::{Command, EngineLine};

use super::prop_invar::{gen_slot, owns, Ctx, RunSend};
use super::prop_oracle::{tag, Ph, Sess};

/// The slot-channel line's accounting: the cancelled window's dropped tokens and the two
/// `BDONE` holds (P1778-P1818 in the stream, P1234-P1250 in a release).
pub(crate) fn check_slot_line(s: &mut Sess, c: &Ctx<'_>, input: &Input) -> Result<(), String> {
    let (i, prev, now, board, n_end) = (c.i, c.prev, c.now, c.board, c.n_end);
    let Input::Slot(line) = input else { return Ok(()) };
    // the phases that do not read the slot's queue pass the line (P1818)
    if prev == Ph::Stream {
        s.heard = now; // P1771
        if let EngineLine::Bt { ids, .. } = line {
            if s.ev.cancel {
                s.dropped += ids.len(); // P1783-P1788
            }
        }
        if let EngineLine::Bdone(b) = line {
            let sl = s.slot.ok_or_else(|| tag(i, prev, now, "the stream claims no slot"))?;
            if usize::try_from(b.slot).ok() != Some(sl) {
                return Err(tag(i, prev, now, "a BDONE for another slot than the stream's (P1749)"));
            }
            if c.run == RunSend::Solo {
                return Ok(()); // P1803-P1817: the solo hand-back re-holds the slot at 0
            }
            if n_end == 0 {
                return Err(tag(i, prev, now, "the stream's BDONE did not end the request (P1818)"));
            }
            // P1797-P1801: prompt plus every token fed from `gen0`, but the last - with
            // the oracle's own `size()` (P1471: the fake's PROMPT `n` plus the tokens the
            // oracle counted into the conversation), never the core's.
            let ol = s.out_len();
            let want = if ol > s.gen0 { s.osz() + ol - s.gen0 - 1 } else { 0 };
            if board.held[sl] != want {
                return Err(tag(
                    i,
                    prev,
                    now,
                    &format!(
                        "the BDONE left slot {sl} holding {}, oracle {want} (P1800)",
                        board.held[sl]
                    ),
                ));
            }
            if board.cancelled[sl] != s.ev.cancel {
                return Err(tag(
                    i,
                    prev,
                    now,
                    "the BDONE hold's cancel flag disagrees (P1800 passes it)",
                ));
            }
            if board.busy[sl] {
                return Err(tag(
                    i,
                    prev,
                    now,
                    "the BDONE left the slot busy (P1811-P1813, P1863-P1865)",
                ));
            }
            s.slot = None;
        }
    } else if matches!(prev, Ph::Release | Ph::Bg) {
        s.heard = now; // P1234
        if let EngineLine::Bt { ids, .. } = line {
            s.tail += i64::try_from(ids.len()).unwrap_or(0); // P1235-P1236
        }
        if matches!(line, EngineLine::Bdone(_)) {
            let sl = s.slot.ok_or_else(|| tag(i, prev, now, "the release holds no slot"))?;
            let want = if s.stream_n != 0 && s.tail != 0 { s.tail - 1 } else { 0 }; // P1249
            if board.held[sl] != want {
                return Err(tag(
                    i,
                    prev,
                    now,
                    &format!("the released slot holds {}, oracle {want} (P1249)", board.held[sl]),
                ));
            }
            if board.cancelled[sl] != s.ev.cancel {
                return Err(tag(i, prev, now, "the release free's cancel flag disagrees (P1248)"));
            }
            if board.busy[sl] {
                return Err(tag(i, prev, now, "the release left the slot busy (P1250)"));
            }
            if prev == Ph::Release && n_end == 0 {
                return Err(tag(
                    i,
                    prev,
                    now,
                    "the release's BDONE did not end the request (P1854-P1856)",
                ));
            }
            if prev == Ph::Bg {
                s.ph = Ph::Ended; // the background drain is over (P1263)
            }
            s.slot = None;
        }
    }
    Ok(())
}

/// Invariant 5: the silent end only ever fires on a poll, never before the window, and
/// the poll that finds the window expired must not stay silent (P1083-P1086, P1761,
/// P1180-P1182, P1902-P1907, P1218-P1226).
pub(crate) fn check_silence(s: &Sess, silence: f64, c: &Ctx<'_>, input: &Input) -> Result<(), String> {
    let (i, prev, now) = (c.i, c.prev, c.now);
    if c.silent_out {
        if !matches!(input, Input::Tick) {
            return Err(tag(
                i,
                prev,
                now,
                "the silent end fired on a non-Tick step (only the poll times out)",
            ));
        }
        let exp = s.exp(silence, c.board.progress_at);
        if exp.is_none_or(|e| now < e) {
            return Err(tag(
                i,
                prev,
                now,
                "the silent end came before its window expired (invariant 5)",
            ));
        }
    }
    if matches!(input, Input::Tick) && !matches!(prev, Ph::Ctl | Ph::Ended) {
        let exp = s.exp(silence, c.board.progress_at);
        if exp.is_some_and(|e| now >= e) {
            // the release's `until` end fires without the kill (P1211, P1240)
            let fired = if prev == Ph::Release {
                c.silent_out || c.n_end > 0
            } else {
                c.silent_out
            };
            if !fired {
                return Err(tag(
                    i,
                    prev,
                    now,
                    "the window expired and the poll said nothing (invariant 5)",
                ));
            }
        }
    }
    Ok(())
}

/// Where each Send had the right to go: the control lines, the claimed slot, the own
/// handle (P1480, P1488, P1607, P1672-P1675, P1436).
pub(crate) fn check_sends(s: &Sess, c: &Ctx<'_>, sends: &[&Command]) -> Result<(), String> {
    let (i, prev, now, board) = (c.i, c.prev, c.now, c.board);
    let me = s.name.as_str();
    for cmd in sends {
        if matches!(
            cmd,
            Command::PMatch { .. }
                | Command::Gen { .. }
                | Command::GenI { .. }
                | Command::SGen { .. }
                | Command::SGenI { .. }
                | Command::BGen { .. }
                | Command::BGenI { .. }
        ) && board.ctl_holder.as_deref() != Some(me)
        {
            return Err(tag(
                i,
                prev,
                now,
                &format!("{cmd:?} sent without the control lines (P1480)"),
            ));
        }
        if let Some(sl) = gen_slot(cmd) {
            if !owns(board, sl, me) {
                return Err(tag(
                    i,
                    prev,
                    now,
                    &format!("{cmd:?} names a slot this session does not own (P1488, P1607)"),
                ));
            }
            let holds_empty = matches!(
                cmd,
                Command::SGen { .. } | Command::SGenI { .. } | Command::BGen { .. } | Command::BGenI { .. }
            );
            if holds_empty && board.held.get(sl).copied() != Some(0) {
                return Err(tag(
                    i,
                    prev,
                    now,
                    &format!("the run did not hold slot {sl} empty at the send (P1519, P1675)"),
                ));
            }
        }
        if let Command::BStop { slot } | Command::BYield { slot } = cmd {
            if !usize::try_from(*slot).is_ok_and(|sl| owns(board, sl, me)) {
                return Err(tag(
                    i,
                    prev,
                    now,
                    &format!("{cmd:?} names a slot this session does not own (P1488)"),
                ));
            }
        }
        if let Command::PFree { handle } = cmd {
            if *handle != s.handle {
                return Err(tag(i, prev, now, "PFREE names another request's handle (P1436)"));
            }
        }
    }
    Ok(())
}

/// Invariant 4: one owner per slot and per control line, and nothing an ended session
/// still holds - the background drain (P1261-P1265) excepted, which ends with the slot
/// still claimed and frees it later.
pub(crate) fn check_board(sess: &[Sess], board: &SlotBoard) -> Result<(), String> {
    for o in sess {
        if o.ends > 0 && o.ph != Ph::Bg {
            for (b, busy) in board.busy.iter().enumerate() {
                if *busy
                    && board
                        .owner
                        .get(b)
                        .is_some_and(|ow| ow.as_deref() == Some(o.name.as_str()))
                {
                    return Err(format!(
                        "{} finished while it still owns busy slot {b} (invariant 4)",
                        o.name
                    ));
                }
            }
        }
    }
    if !board.ctl_free {
        let held_live = board
            .ctl_holder
            .as_deref()
            .is_some_and(|h| sess.iter().any(|o| o.name == h && o.ends == 0));
        if !held_live {
            return Err(format!(
                "the control lines stay held past a live holder ({} waited) (invariant 4, P1390-P1394)",
                board.ctl_holder.as_deref().unwrap_or("<none>")
            ));
        }
    }
    Ok(())
}
