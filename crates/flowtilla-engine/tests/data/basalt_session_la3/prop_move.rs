//! The shadow's moves and the event inputs' answers (`prop_oracle.rs`, continued under
//! the file-size rule): the phase follows the Sends, and the cancel, stop-soon and
//! consumer-leave polls answer in their own step (P1080-P1082, P1102-P1104, P1200-P1203,
//! P1214-P1215, P1753-P1766, P1826-P1838).

use flowtilla_engine::basalt::session::allow::Allowance;
use flowtilla_engine::basalt::session::Input;
use flowtilla_engine::basalt::wire::{Command, EngineLine};

use super::prop_invar::Ctx;
use super::prop_oracle::{plus, tag, Ph, Sess, Str};

/// Fold the step's Cancel/StopSoon into the standing flags: these are Events - once set they
/// STAY set, whatever phase the request is in, the consumer-left drains included.  Nothing
/// in P1826-P1838's finally clears them, and the end that follows the drains READS them:
/// `_solo_kept(..., cancelled=cancel.is_set())` (P1843) and `_release_slot_when_done` with
/// `cancel=cancel` (P1852) - its 2 s `until` (P1257) and the `cancelled=` free (P1248).
pub(crate) fn note_flags(s: &mut Sess, input: &Input) {
    if matches!(input, Input::Cancel) {
        s.ev.cancel = true;
    }
    if matches!(input, Input::StopSoon) {
        s.ev.stop_soon = true;
    }
}

/// The event inputs' synchronous answers (in the steps that model the Python poll): the
/// cancel and stop-soon polls (P1080-P1082, P1102-P1104, P1753-P1766) and the release's
/// `stop_ev` (P1214-P1215, P1255); the consumer's leave is [`check_leave`].
pub(crate) fn check_events(s: &mut Sess, c: &Ctx<'_>, input: &Input) -> Result<(), String> {
    let (i, prev, now, n_end) = (c.i, c.prev, c.now, c.n_end);
    if matches!(input, Input::ConsumerLeft) {
        return check_leave(s, c);
    }
    if matches!(input, Input::Cancel) {
        if matches!(prev, Ph::Solo | Ph::Admit) {
            if !s.rst.stop_sent && !c.stop_out {
                return Err(tag(i, prev, now, "the cancel poll sent no STOP (P1102-P1104)"));
            }
            if c.stop_out {
                s.rst.stop_sent = true;
            }
        } else if prev == Ph::Stream {
            if !s.str.stream_stop && c.n_bstop == 0 && n_end == 0 {
                return Err(tag(i, prev, now, "the cancel poll sent no BSTOP (P1764-P1766)"));
            }
        } else if prev == Ph::Release {
            // P1214-P1215 with the no-end drain's `stop_ev`; the drain of P1257 only
            // keeps its flag (P1262 says the BG drain hears nothing).
            if s.until.is_none() && n_end == 0 {
                return Err(tag(
                    i,
                    prev,
                    now,
                    "the cancel stopped the no-end drain and it said nothing (P1214-P1215)",
                ));
            }
            if s.until.is_some() && n_end > 0 {
                return Err(tag(
                    i,
                    prev,
                    now,
                    "the cancel ended the drain that ran to its `until` (P1255-P1257)",
                ));
            }
        }
    }
    if matches!(input, Input::StopSoon) {
        if prev == Ph::Solo && !s.rst.stop_sent && !c.stop_out {
            return Err(tag(i, prev, now, "the stop_soon poll sent no STOP (P1080-P1082)"));
        }
        if prev == Ph::Stream && !s.str.stream_stop && !s.str.going && c.n_bstop == 0 {
            return Err(tag(i, prev, now, "the stop_soon loop top sent no BSTOP (P1753-P1755)"));
        }
    }
    Ok(())
}

/// The consumer's leave (P1826-P1838): the two read phases drain behind a STOP, the
/// stream hands its slot to the release that ends the request later.
fn check_leave(s: &mut Sess, c: &Ctx<'_>) -> Result<(), String> {
    let (i, prev, now, board, n_bstop, n_end, stop_out) = (c.i, c.prev, c.now, c.board, c.n_bstop, c.n_end, c.stop_out);
    if prev == Ph::Ctl {
        // The take loop suspends at its heartbeat (P1377), the slot wait at the blocking
        // `slot_cv.wait` (P1622) and the room wait at its heartbeat (P1714) - all with
        // `phase == "none"` (P1697, P1733): the close drains nothing (P1826) and the
        // housekeeping (P1839-P1864) ends the request ON this step, with no take, claim
        // or BGEN after it (the r6e rule).
        if n_end == 0 {
            return Err(tag(
                i,
                prev,
                now,
                "the ConsumerLeft in the control wait did not end the request on its step (r6e rule; P1377/P1622/P1714, `phase none` P1826, P1839-P1864)",
            ));
        }
    } else if matches!(prev, Ph::Hold | Ph::Match) {
        // `_hold_prompt` (P1883-P1914) and `_meet` (P1921-P1938) run with no yield: the
        // close is only remembered here and lands on ENTERING the next yield state -
        // checked by `check_close_entry` when the reply arrives.
        s.pending_close = true;
    } else if prev == Ph::Solo {
        if !stop_out {
            return Err(tag(
                i,
                prev,
                now,
                "the consumer left the solo read and no STOP went (P1828)",
            ));
        }
        if n_bstop > 0 {
            return Err(tag(i, prev, now, "the solo leave touched a slot (P1827-P1829)"));
        }
        s.ph = Ph::DrainSolo;
        s.heard = now; // the drain read counts its window from the leave (P1829)
    } else if prev == Ph::Admit {
        if !stop_out {
            return Err(tag(
                i,
                prev,
                now,
                "the consumer left the admission read and no STOP went (P1831)",
            ));
        }
        s.ph = Ph::DrainAdmit;
        s.heard = now; // the drain read counts its window from the leave (P1832)
    } else if prev == Ph::Stream {
        // `end_run` holds the slot at 0 (P1850), the release's BSTOP goes (P1200-P1203)
        // and the End waits for the slot (P1854-P1861).
        let sl = s.slot.ok_or_else(|| tag(i, prev, now, "the stream claims no slot"))?;
        if n_end > 0 {
            return Err(tag(
                i,
                prev,
                now,
                "the stream leave ended the request at once (P1852-P1861)",
            ));
        }
        if n_bstop == 0 {
            return Err(tag(
                i,
                prev,
                now,
                "the stream leave sent no release BSTOP (P1200-P1203)",
            ));
        }
        if board.held[sl] != 0 || !board.busy[sl] {
            return Err(tag(
                i,
                prev,
                now,
                &format!(
                    "the stream leave handed slot {sl} held {}, busy {} (P1850)",
                    board.held[sl], board.busy[sl]
                ),
            ));
        }
        let ol = s.out_len();
        s.stream_n = if ol > s.gen0 { s.osz() + ol - s.gen0 } else { 0 }; // P1851, size P1471
        s.tail = s.stream_n; // P1207
        s.heard = now; // P1206
        s.until = if s.ev.cancel { Some(plus(now, 2.0)) } else { None }; // P1254-P1257
        s.ph = Ph::Release;
    }
    Ok(())
}

/// The close remembered in `Hold`/`Match` (see [`check_leave`]) lands on ENTERING the next
/// yield state (the r6e rule): the `PROMPT <handle>` reply hands the request to the take
/// loop, which suspends at its heartbeat (P1377), and the `PMATCH` reply decides in
/// `_meet`'s stretch, whose next yield is that same loop's.  `gen.close()` raises
/// `GeneratorExit` at that first yield: `phase` is still `"none"` so the finally drains
/// nothing (P1826) and the housekeeping ends the request on the reply step (P1839-P1864)
/// - before any take, claim or BGEN (tests (a)-(d) of `logs/briefs/la3-r6e-consumer-left.md`).
pub(crate) fn check_close_entry(s: &mut Sess, c: &Ctx<'_>, input: &Input, sends: &[&Command]) -> Result<(), String> {
    if !s.pending_close {
        return Ok(());
    }
    if c.n_end > 0 {
        s.pending_close = false; // the request ended on this step (an ERR ends too, P1154-P1156)
        return Ok(());
    }
    let reply_lands = (c.prev == Ph::Hold && matches!(input, Input::Prompt(EngineLine::PromptHandle { .. })))
        || (c.prev == Ph::Match && matches!(input, Input::Ctl(EngineLine::Pmatch { .. })));
    if !reply_lands {
        return Ok(());
    }
    if let Some(cmd) = sends.iter().find(|x| {
        matches!(
            x,
            Command::PMatch { .. }
                | Command::Gen { .. }
                | Command::GenI { .. }
                | Command::SGen { .. }
                | Command::SGenI { .. }
                | Command::BGen { .. }
                | Command::BGenI { .. }
        )
    }) {
        return Err(tag(
            c.i,
            c.prev,
            c.now,
            &format!("{cmd:?} on the step the remembered close must end on - no take, no claim, no BGEN after a ConsumerLeft (r6e rule; GeneratorExit at the heartbeat P1377, nothing to drain P1826)"),
        ));
    }
    Err(tag(
        c.i,
        c.prev,
        c.now,
        "the close remembered in the hold/match did not end the request on entering the next yield state (r6e rule; GeneratorExit at the heartbeat P1377, `phase none` drains nothing P1826, the end housekeeping P1839-P1864)",
    ))
}

/// The shadow moves with what the core sent (in the order the reads hand over).
pub(crate) fn move_shadow(
    s: &mut Sess,
    silence: f64,
    c: &Ctx<'_>,
    input: &Input,
    sends: &[&Command],
    finished: bool,
) -> Result<(), String> {
    let (i, prev, now) = (c.i, c.prev, c.now);
    if c.n_end > 0 {
        s.ph = if finished { Ph::Ended } else { Ph::Bg };
        if s.ph == Ph::Bg {
            s.heard = now; // P1261: the background drain's window starts here
        }
    } else if c.silent_out && prev == Ph::Bg {
        s.ph = Ph::Ended; // P1224-P1226: the background drain's silence kill frees the slot
    } else if let Some(cmd) = sends
        .iter()
        .find(|x| matches!(x, Command::BGen { .. } | Command::BGenI { .. }))
    {
        s.slot = super::prop_invar::gen_slot(cmd);
        s.ph = Ph::Admit;
        s.rst.stop_sent = false;
        s.str = Str::default();
        s.yield_slot = None;
        // the solo run that ends and continues into a batch slot carries its tokens as
        // P1582 `extra = list(out)`; the give-way hand-over does NOT (its `continue` at
        // P1733 keeps `extra` and the `YIELDED` read figure holds the slot).
        s.ctl_tok_after_cancel = 0; // a fresh read carries at most its one cancel T (P1113-P1116)
        if prev == Ph::Solo
            && matches!(input, Input::Ctl(EngineLine::Done(_)))
            && !(s.yield_slot.is_some() && s.yield_slot == s.slot)
        {
            s.extra_len = s.out_len();
        }
        let sz = s.osz(); // P1687: prompt_len = size() (P1471), the oracle's own
        s.allow = Some(Allowance::control(silence, sz, now));
    } else if let Some(cmd) = sends.iter().find(|x| {
        matches!(
            x,
            Command::Gen { .. } | Command::GenI { .. } | Command::SGen { .. } | Command::SGenI { .. }
        )
    }) {
        s.slot = super::prop_invar::gen_slot(cmd); // GEN names no slot
        s.rst.solo_slot = s.slot.is_some();
        s.ph = Ph::Solo;
        s.rst.stop_sent = false;
        s.str = Str::default();
        s.yield_slot = None;
        // the going-solo hand-back re-opens the read with the tokens the stream generated:
        // P1815 `extra, left = list(out), ...`.
        s.ctl_tok_after_cancel = 0; // a fresh read carries at most its one cancel T (P1113-P1116)
        if prev == Ph::Stream && matches!(input, Input::Slot(EngineLine::Bdone(_))) {
            s.extra_len = s.out_len();
        }
        s.run_size = s.osz(); // P1518: run_size = size() (P1471), the oracle's own
        let sz = s.osz();
        s.allow = Some(Allowance::control(silence, sz, now)); // P1532: prompt_len = size()
        if s.ev.stop_soon && !c.stop_out {
            // P1080-P1082: the read's loop top finds the flag set and sends the STOP at once.
            return Err(tag(
                i,
                prev,
                now,
                "the stop_soon flag opened the read without its STOP (P1080-P1082)",
            ));
        }
    } else if sends.iter().any(|x| matches!(x, Command::PMatch { .. })) {
        s.ph = Ph::Match;
        s.heard = now;
    } else if sends
        .iter()
        .any(|x| matches!(x, Command::PromptI { .. } | Command::Prompt { .. }))
    {
        s.ph = Ph::Hold; // the room wait's re-hold (P1721)
        s.since = now;
    }
    if c.stop_out && matches!(s.ph, Ph::Solo | Ph::Admit) {
        s.rst.stop_sent = true;
    }
    if prev == Ph::Stream && c.n_bstop > 0 && !matches!(input, Input::ConsumerLeft) {
        // the release's own BSTOP (P1200) rides the ConsumerLeft step and is not this count.
        if c.n_bstop > 1 {
            return Err(tag(i, prev, now, "two BSTOPs in one stream step (P1766, P1787)"));
        }
        if s.ev.cancel || s.ev.stop_soon || s.str.stream_stop {
            if s.str.stream_stop {
                return Err(tag(i, prev, now, "the stream sent its stop BSTOP twice (P1766, P1787)"));
            }
            s.str.stream_stop = true; // P1765, P1786, P1754
        } else {
            if s.str.going {
                return Err(tag(i, prev, now, "the go-solo BSTOP went twice (P1790-P1793)"));
            }
            s.str.going = true; // P1792: switch to solo behind the window under way
        }
    }
    Ok(())
}
