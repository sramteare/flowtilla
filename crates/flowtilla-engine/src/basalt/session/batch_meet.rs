//! The `attach`/`_meet` half of the batch core (part A continued): the `PMATCH` of P1452-1460
//! and its reply drain (P1916-1938) (design `logs/briefs/DESIGN-session-core.md`).

use super::super::wire::{Command, EngineLine as L};
use super::batch::BatchCore;
use super::batch_back::{AttachBack, BatchState};
use super::ctl::LOST_STEP;
use super::drain::{drain_silent, DrainCtl, DrainEnd};
use super::{End, Input as I, Now, Output, SessionError, SlotBoard, NOT_UNDERSTOOD};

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
    /// idle slots' held counts; a malformed reply is the `EngineError` Python raises, named
    /// with the reply's whole line (`EngineLine::Pmatch` carries it as `raw`).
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

    /// The line the `_meet` drain ended on: its pairs go to `apply_pmatch` (process_slots.py:326-338)
    /// and the epochs of the snapshot become `epoch` (P1458); an unparsable reply is the
    /// `EngineError` of process_slots.py:324-325.  The `turns` of the reply are stored with `meet`
    /// (process_batch.py:64-70): a match of the latest turn belongs to this prompt and epoch only.
    fn on_meet_reply(&mut self, line: L, snap_epoch: Vec<i64>, now: Now, board: &mut SlotBoard, out: &mut Vec<Output>) {
        match line {
            L::Pmatch {
                handle,
                pairs,
                turns,
                raw,
            } => {
                let reply = match pairs {
                    Some(ps) => {
                        let fields = pmatch_fields(handle, &ps, &turns);
                        board.apply_pmatch(&fields, board.batch)
                    }
                    None => Err(format!("{NOT_UNDERSTOOD}: {raw}")),
                };
                match reply {
                    Ok((meet, turns)) => {
                        self.meet = meet;
                        self.turns = turns;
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
                        End::Error(SessionError::Engine { message: why, raw }),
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
                let message = format!("{NOT_UNDERSTOOD}: {s}");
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

/// The `PMATCH <handle> <match>:<held>[:turn] ...` words the board's `_meet` reply half parses,
/// rebuilt from the wire's already-validated pairs and turn positions: the same words, single
/// spaces, `:turn` on the positions `turns` lists (process_slots.py:326-330).
fn pmatch_fields(handle: i64, pairs: &[(i64, i64)], turns: &[usize]) -> Vec<String> {
    let mut fields = vec!["PMATCH".to_string(), handle.to_string()];
    fields.extend(pairs.iter().enumerate().map(|(b, (m, h))| {
        if turns.contains(&b) {
            format!("{m}:{h}:turn")
        } else {
            format!("{m}:{h}")
        }
    }));
    fields
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::super::{BatchFacts, EngineFacts, InfoFacts, Prompt, SessionSpec};
    use super::*;

    fn now(secs: u64) -> Now {
        Now(Duration::from_secs(secs))
    }

    /// The `:turn` round-trip (process_slots.py:316-338, process_batch.py:64-70): the wire's
    /// pairs and turn positions come back out of `apply_pmatch` through the rebuilt `PMATCH`
    /// words, the core stores the reply's turns with its `meet`, and the solo pick - which reads
    /// `self.turns` - claims the session's slot the reply lists.
    #[test]
    fn the_reply_turn_rides_the_rebuilt_words_into_the_board() {
        let parsed = L::parse("PMATCH 7 300:900:turn 0:0");
        let L::Pmatch {
            handle,
            pairs: Some(pairs),
            turns,
            ..
        } = &parsed
        else {
            panic!("the wire must parse the reply as a PMATCH with pairs");
        };
        // the rebuild: `:turn` comes back on the listed positions, the same words the line carried
        let fields = pmatch_fields(*handle, pairs, turns);
        assert_eq!(
            fields,
            vec![
                "PMATCH".to_string(),
                "7".to_string(),
                "300:900:turn".to_string(),
                "0:0".to_string()
            ]
        );
        // ...and `apply_pmatch` reads them back: the match, the turns, the idle held correction
        let mut board = SlotBoard::new(2);
        board.held[0] = 9;
        board.held[1] = 9;
        let Ok((meet, read_turns)) = board.apply_pmatch(&fields, 2) else {
            panic!("apply_pmatch must read the rebuilt words")
        };
        assert_eq!(meet, vec![300, 0]);
        assert_eq!(read_turns, *turns);
        assert_eq!(board.held, vec![900, 0]);

        // the whole `on_meet_reply` path: the turns ride into the core with the meet, and the
        // solo pick then claims the session's own turn slot
        let spec = SessionSpec {
            prompt: Prompt::Ids(vec![1, 2, 3]),
            max_new: 5,
            keys: String::new(),
            embeddings: None,
            session: Some("A".to_string()),
            pin_session: false,
        };
        let facts = EngineFacts {
            can_stop: false,
            silence_s: 300.0,
            info: InfoFacts {
                solo_any_slot: true,
                ..InfoFacts::default()
            },
            eos_ids: Vec::new(),
            max_context: 4096,
            known_ctx: 4096,
            batch: BatchFacts {
                continuous: false,
                slot_cache: true,
                prefill_yield_media: false,
            },
            slot_context: None,
        };
        let (mut core, _start) = BatchCore::start(&spec, &facts, now(1));
        core.n = 1000; // the reply's match is part of the prompt: 300 < size 1000
        let mut board = SlotBoard::new(2);
        board.owner[0] = Some("A".to_string()); // the session owns slot 0
        board.held[0] = 900; // the engine's count outgrows the match: only the turn keeps it
        let snap = board.epoch.clone();
        let mut out = Vec::new();
        core.on_meet_reply(parsed, snap.clone(), now(2), &mut board, &mut out);
        assert_eq!(core.meet, vec![300, 0]);
        assert_eq!(core.turns, vec![0]);
        assert_eq!(core.epoch, snap); // P1458: the epochs of the snapshot

        // the pick read the reply's turns: the session's own slot 0 (held 900
        // against the match 300) is claimed for the run, not an unowned slot
        // (process_slots.py:345-404)
        assert_eq!(core.solo_slot, Some(0));
        assert!(board.busy[0]);
        assert!(out
            .iter()
            .any(|o| matches!(o, Output::Send(Command::SGen { slot, .. }) if *slot == 0)));
    }

    /// EU2 fix 1 item 2: a PMATCH whose pairs do not read ends the request
    /// with the engine's whole line, not the rebuilt `PMATCH <handle>` -
    /// `3:4:turnX` is the evidence, and the log (`session_run_passes`)
    /// prints `raw` beside the message.
    #[test]
    fn a_malformed_pmatch_error_keeps_the_whole_line_as_raw() {
        let spec = SessionSpec {
            prompt: Prompt::Ids(vec![1, 2, 3]),
            max_new: 5,
            keys: String::new(),
            embeddings: None,
            session: Some("A".to_string()),
            pin_session: false,
        };
        let facts = EngineFacts {
            can_stop: false,
            silence_s: 300.0,
            info: InfoFacts {
                solo_any_slot: true,
                ..InfoFacts::default()
            },
            eos_ids: Vec::new(),
            max_context: 4096,
            known_ctx: 4096,
            batch: BatchFacts {
                continuous: false,
                slot_cache: true,
                prefill_yield_media: false,
            },
            slot_context: None,
        };
        let (mut core, _start) = BatchCore::start(&spec, &facts, now(1));
        let mut board = SlotBoard::new(2);
        let snap = board.epoch.clone();
        let mut out = Vec::new();
        core.on_meet_reply(L::parse("PMATCH 1 3:4:turnX"), snap, now(2), &mut board, &mut out);
        let Some(Output::End(End::Error(SessionError::Engine { message, raw }))) = out.into_iter().next() else {
            panic!("a malformed PMATCH must end the request with an engine error");
        };
        assert!(raw.contains("3:4:turnX"), "raw keeps the whole line: {raw:?}");
        assert_eq!(raw, "PMATCH 1 3:4:turnX");
        assert!(
            message.contains("3:4:turnX"),
            "message keeps the whole line: {message:?}"
        );
    }
}
