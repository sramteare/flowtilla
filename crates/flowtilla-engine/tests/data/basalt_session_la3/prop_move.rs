//! The shadow's moves and the event inputs' answers (`prop_oracle.rs`, continued under
//! the file-size rule): the phase follows the Sends, and the cancel, stop-soon and
//! consumer-leave polls answer in their own step (P1080-P1082, P1102-P1104, P1200-P1203,
//! P1214-P1215, P1753-P1766, P1826-P1838).

use flowtilla_engine::basalt::session::allow::Allowance;
use flowtilla_engine::basalt::session::Input;
use flowtilla_engine::basalt::wire::Command;

use super::prop_invar::Ctx;
use super::prop_oracle::{plus, tag, Ph, Sess, Str};

/// Fold the step's Cancel/StopSoon into the standing flags: P1226 and `drain.rs:105` say
/// the consumer-left drain hears neither, every other state records the flag on its step.
pub(crate) fn note_flags(s: &mut Sess, prev: Ph, input: &Input) {
    if matches!(prev, Ph::DrainSolo | Ph::DrainAdmit) {
        return;
    }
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
    let (i, prev, now, board, size, n_bstop, n_end, stop_out) =
        (c.i, c.prev, c.now, c.board, c.size, c.n_bstop, c.n_end, c.stop_out);
    if prev == Ph::Solo {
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
        s.stream_n = if ol > s.gen0 { size + ol - s.gen0 } else { 0 }; // P1851
        s.tail = s.stream_n; // P1207
        s.heard = now; // P1206
        s.until = if s.ev.cancel { Some(plus(now, 2.0)) } else { None }; // P1254-P1257
        s.ph = Ph::Release;
    }
    Ok(())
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
        s.allow = Some(Allowance::control(silence, c.size, now)); // P1687: prompt_len = size()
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
        s.run_size = c.size; // P1518
        s.run0 = s.yielded;
        s.allow = Some(Allowance::control(silence, c.size, now)); // P1532: prompt_len = size()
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
