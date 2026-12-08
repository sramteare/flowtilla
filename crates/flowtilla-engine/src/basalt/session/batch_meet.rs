//! The `attach`/`_meet` half of the batch core (part A continued): the `PMATCH` of P1452-1460
//! and its reply drain (P1916-1938) (design `logs/briefs/DESIGN-session-core.md`).

use super::super::wire::{Command, EngineLine as L};
use super::batch::BatchCore;
use super::batch_back::{AttachBack, BatchState};
use super::ctl::LOST_STEP;
use super::drain::{drain_silent, DrainCtl, DrainEnd};
use super::{End, Input as I, Now, Output, SessionError, SlotBoard};

impl BatchCore {
    /// `attach` (P1452-1460): this engine's prompt, and what its slots cover of it.  The first
    /// attach always matches (`meet` is empty); a re-attach follows the epoch rule.
    pub(super) fn attach(&mut self, now: Now, board: &mut SlotBoard, out: &mut Vec<Output>) {
        let snap_epoch = board.epoch.clone();
        let stale = self.meet.is_empty() || self.epoch != board.epoch;
        if !stale {
            self.after_attach(now, board, out); // nothing stale: `attach` falls through, no `_meet`
            return;
        }
        out.push(Output::Send(Command::PMatch { handle: self.handle })); // `_meet`'s _send (P1921)
        self.state = BatchState::Matching {
            drain: DrainCtl::new(&["PMATCH"], self.facts.silence_s, now),
            snap_epoch,
        };
    }

    /// Where `attach` lands once it is done (P1452-1460): the reply's route and the no-meet
    /// fall-through are ONE continuation - the alone decision (P1491), the wait's loop top
    /// (P1632), the claim's tail at the give-way check (P1638-1643, `batch_admit`) or the
    /// admission send (P1656, P1660+).
    pub(super) fn after_attach(&mut self, now: Now, board: &mut SlotBoard, out: &mut Vec<Output>) {
        match self.attach_back {
            AttachBack::Solo => self.enter_solo(now, board, out),
            AttachBack::Admit => {
                // P1632: inside the slot wait the refresh `attach` loops to the
                // wait's top (batch_admit), not to the alone decision.
                self.state = BatchState::AdmitTop;
                self.on_admit_top(now, board, out);
            }
            AttachBack::ClaimTail => self.after_slot_claim(now, board, out), // P1638: the tail continues at P1643
            AttachBack::Admission => self.send_admission(now, board, out),   // P1656: the admission send
        }
    }

    /// The `_meet` reply drain (P1925-1938): `apply_pmatch` reads the match and corrects the
    /// idle slots' held counts; a malformed reply is the `EngineError` Python raises.  The
    /// `EngineLine` kept no raw text for a `PMATCH` whose pairs did not parse, so that error
    /// names the rebuilt `PMATCH <handle>` instead of Python's untouched line.
    pub(super) fn step_matching(&mut self, now: Now, input: I, board: &mut SlotBoard, out: &mut Vec<Output>) {
        match input {
            I::Cancel => self.events.cancel = true,
            I::StopSoon => self.events.stop_soon = true,
            I::Ctl(_) | I::Slot(_) | I::Prompt(_) | I::Eof | I::Tick | I::BoardChanged => {}
            I::ConsumerLeft => self.events.left = true,
            // the close lands at the generator's NEXT suspension, not the signal: the drain is
            // not interrupted, and `on_meet_reply` ends with the finally's housekeeping.
        }
        let (end, snap_epoch) = match &mut self.state {
            BatchState::Matching { drain, snap_epoch } => (drain.step(now, input, &mut self.tally), snap_epoch.clone()),
            // Nothing reads a `_meet` reply: the states of one request that has no control
            // lines - the release and the ended core first, then the running states.
            BatchState::SlotRelease(..)
            | BatchState::SlotReleaseBg(..)
            | BatchState::Ended
            | BatchState::Holding { .. }
            | BatchState::WaitCtl { .. }
            | BatchState::SoloRun
            | BatchState::AdmitRead { .. }
            | BatchState::SlotStream(..)
            | BatchState::RoomWait { .. }
            | BatchState::Rehold { .. }
            | BatchState::DrainCtl { .. }
            | BatchState::AdmitTop
            | BatchState::AdmitWait { .. } => return,
        };
        match end {
            None => {}
            Some(DrainEnd::Line(line)) => self.on_meet_reply(line, snap_epoch, now, board, out),
            Some(DrainEnd::Err(err)) => self.ctl_err_end(err, now, board, out), // `_meet` raises request_err (P1927-1928)
            Some(DrainEnd::Silent) => {
                out.push(Output::KillEngine {
                    reason: LOST_STEP.to_string(),
                });
                self.silent_end(drain_silent(&["PMATCH"]), now, board, out);
            }
            Some(DrainEnd::Eof) => {
                // `line is None`: `_meet` raises EngineDied (P1925-1926).
                self.end_run(End::Error(SessionError::Died), false, true, now, board, out);
            }
        }
    }

    /// The line the `_meet` drain ended on: its pairs go to `apply_pmatch` (P1929-1938) and the
    /// epochs of the snapshot become `epoch` (P1458); an unparsable reply is the `EngineError`
    /// of P1930-1932.
    fn on_meet_reply(&mut self, line: L, snap_epoch: Vec<i64>, now: Now, board: &mut SlotBoard, out: &mut Vec<Output>) {
        match line {
            L::Pmatch { handle, pairs } => {
                let reply = match pairs {
                    Some(ps) => {
                        let fields = pmatch_fields(handle, &ps);
                        board.apply_pmatch(&fields, board.batch)
                    }
                    None => Err(format!(
                        "the engine's reply to a prompt was not understood: PMATCH {handle}"
                    )),
                };
                match reply {
                    Ok(meet) => {
                        self.meet = meet;
                        self.epoch = snap_epoch; // P1458: the epochs of the snapshot
                        if self.events.left {
                            // `_meet` returned; the `GeneratorExit` raised there runs the
                            // finally: release the lines, PFREE the held prompt, close (P1861,
                            // P1436) - the alone decision is never reached.
                            let last = self.tally.last.clone();
                            self.end_run(End::Done { last }, true, true, now, board, out);
                            return;
                        }
                        self.after_attach(now, board, out);
                    }
                    Err(why) => self.end_run(
                        End::Error(SessionError::Engine {
                            message: why,
                            raw: format!("PMATCH {handle}"),
                        }),
                        true,
                        true,
                        now,
                        board,
                        out,
                    ),
                }
            }
            L::Other(s) => {
                // the drain returned a `PMATCH`-prefixed line the wire would not parse: the
                // raw text survives only in `Other`, which carries Python's own line.
                let message = format!("the engine's reply to a prompt was not understood: {s}");
                self.end_run(
                    End::Error(SessionError::Engine { message, raw: s }),
                    true,
                    true,
                    now,
                    board,
                    out,
                );
            }
            // only a PMATCH (or an unparsable one) ends a PMATCH drain; the control-stream
            // kinds are enumerated from the engine's own reply order
            L::Logprobs(_)
            | L::Token(_)
            | L::Pp { .. }
            | L::Pl { .. }
            | L::Pt { .. }
            | L::Resume(_)
            | L::Ready { .. }
            | L::Info(_)
            | L::Video { .. }
            | L::AutoFlags(_)
            | L::Bdone(_)
            | L::Bp { .. }
            | L::Bt { .. }
            | L::Bwait(_)
            | L::Badm { .. }
            | L::Done(_)
            | L::Yielded { .. }
            | L::Vram(_)
            | L::Xgap(_)
            | L::Xmap(_)
            | L::Xslot(_)
            | L::Reused(_)
            | L::Conv(_)
            | L::EncErr(_)
            | L::EncOk(_)
            | L::TraceErr(_)
            | L::TraceOk(_)
            | L::PromptHandle { .. }
            | L::PromptErr(_)
            | L::Err(_) => {}
        }
    }
}

/// The `PMATCH <handle> <match>:<held> ...` words the board's `_meet` reply half parses,
/// rebuilt from the wire's already-validated pairs: the same words, single spaces.
fn pmatch_fields(handle: i64, pairs: &[(i64, i64)]) -> Vec<String> {
    let mut fields = vec!["PMATCH".to_string(), handle.to_string()];
    fields.extend(pairs.iter().map(|(m, h)| format!("{m}:{h}")));
    fields
}
