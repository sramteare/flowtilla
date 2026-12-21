//! The batch session core, part A: the held prompt through the solo run (P1417-1582) (design
//! `logs/briefs/DESIGN-session-core.md`, "admit.rs"; this lane names it `batch.rs`, with the
//! solo run in `batch_solo.rs`).
//!
//! [`BatchCore::start`] is `_hold_prompt` (P1883-1898): the prompt goes to the engine once, as
//! `PROMPT <bytes><header_words>` + body for a text prompt or `PROMPTI[ img] <ids>` for ids,
//! and the core waits for the reply.  The reply settles a text prompt's `max_new`
//! (prompt.py:100-111, P1428-1434, [`super::text_prompt::settle`]): cut to the room the
//! context leaves when clipping, refused with the server's words when it does not fit - an
//! ids prompt keeps the `max_new` it was given.  Then come the control lines through the board's
//! fairness (`enter_waiting`/`try_take`, P1345-1387), the `attach` PMATCH (P1452-1460) and the
//! alone decision (P1491-1508); the solo run proper, its BYIELD rule and the after-DONE
//! housekeeping are in [`batch_solo`](super::batch_solo).  Continuing in a slot (P1584+) is
//! part B: run 5a ports its slot wait, P1586-1630 ([`batch_admit`](super::batch_admit)) and
//! run 5b1 the admission send through the end of the admission try, P1660-1744
//! ([`batch_admit_send`](super::batch_admit_send)); the slot stream from P1745 is run 6's and
//! ends the session naming it, with the `finally` housekeeping (P1826-1867, P1436-1441)
//! every end after a hold gets anyway.
//!
//! Every suspension of the Python generator is a state here: each `yield from
//! self._take_control`, `_control` loop and `_hold_prompt` reply wait resumes on the [`Input`]
//! Python would have been woken by.  Python's locals are the core's fields (`out`, `pending`,
//! `left`, `extra`, `meet`, `turns`, `epoch`, the handle, `holding`, `solo_slot`, `reserved`, `run0`,
//! `run_size`, `yields`, `yielded`, and `carry`/`first`/`last0`/`read_ms` through the
//! [`Tally`]); run 5a's slot wait adds its locals `ticket`, `place`, the claimed `slot`
//! (`admit_slot`) and the `attach` reply's routing [`AttachBack`].  Part B's rest (its generation,
//! `gen0`, `solo_again`, `stop_sent`) arrive with the code that reads them, an unused
//! private field being a build error this crate may not `#[allow]`.  The engine generation
//! (`born`, `held["gen"]`) is not modelled: a restart is LA4's glue, which ends or restarts
//! the core instead — so the `finally`'s `gen == born` releases always hold, a `PFREE` is due
//! after a successful hold on a live engine, and the drain's `born` guard is EOF-only.

use std::time::Duration;

use super::super::wire::Logprobs;
use super::allow::HEARTBEAT_S;
use super::batch_admit::SLOT_WAIT_S;
use super::batch_admit_send::ROOM_WAIT_POLL_S;
use super::batch_back::{prompt_reply, AttachBack, BatchState, Phase, PromptReply};
use super::ctl::{CtlRun, PollEvents, LOST_STEP};
use super::tally::Tally;
use super::text_prompt;
use super::{
    Core, End, EngineFacts, Input as I, Now, Output, Prompt, SessionError, SessionSpec, SlotBoard, NOT_UNDERSTOOD,
};

/// The held prompt said nothing for `silence_s`: `_hold_prompt`'s `_batch_timeout`
/// (P1905-1906) with the `; the server ended the engine` suffix (P1068).
pub(super) const PROMPT_SILENT: &str = "the engine did not answer the held prompt; the server ended the engine";

/// One batch request, from the held prompt through its solo runs (part A).
#[derive(Clone, Debug)]
pub struct BatchCore {
    pub(super) facts: EngineFacts,
    pub(super) spec: SessionSpec,
    pub(super) state: BatchState,
    /// The solo run's or the admission read's control read, live in `SoloRun` and `AdmitRead`.
    pub(super) ctl: Option<CtlRun>,
    pub(super) tally: Tally,
    /// `out`: every token this request yielded (P1445).
    pub(super) out: Vec<i64>,
    /// `pending`: tokens the read took that the generator has not yielded yet (P1446) — the
    /// solo loop drains it after every `_control` yield, so it is empty between steps.
    pub(super) pending: Vec<(i64, Option<Logprobs>)>,
    /// `left`: the tokens still allowed (P1447).
    pub(super) left: i64,
    /// `extra`: what the held prompt plus this request's earlier runs already produced (P1448).
    pub(super) extra: Vec<i64>,
    /// `meet`: per slot, the prompt tokens its idle conversation covers (P1449), with the
    /// `:turn` flag folded into each slot's value (`process_batch.py:59`): a match of the
    /// latest turn belongs to this prompt and epoch only; `note(slot)` updates the match
    /// but does not touch the turn flag.
    pub(super) meet: Vec<super::SlotMatch>,
    /// `epoch`: the slot epochs `meet` was read at; a moved epoch means "covers nothing" (P1449, P1470).
    pub(super) epoch: Vec<i64>,
    /// `held["handle"]` (P1430); meaningless until `held_ok`.
    pub(super) handle: i64,
    /// Whether `_hold_prompt` returned — what decides the `finally`'s `PFREE` (P1436).
    pub(super) held_ok: bool,
    /// `n`: the engine's prompt-token count from the reply (P1428) — the `gprompt` figure and
    /// `size()`'s base.
    pub(super) n: i64,
    /// `holding`: the control lines are this request's (P1480).
    pub(super) holding: bool,
    pub(super) solo_slot: Option<usize>,
    /// `reserved`: the slot claimed for the run or the parked read, released at the end
    /// (P1505, P1855-1860).
    pub(super) reserved: Option<usize>,
    pub(super) run0: usize,
    pub(super) run_size: i64,
    /// `yields`: BYIELDs this request made, capped by `YIELDS_MAX` (P1343, P1490); run 5 counts them.
    pub(super) yields: i64,
    /// `self._yielded`: the `YIELDED <slot> <read>` of the run that just ended (P1524).
    pub(super) yielded: Option<(i64, i64)>,
    /// `yield_sent`: one BYIELD per run (P1518).
    pub(super) yield_sent: bool,
    /// `ticket`: the place in the free-slot line of the slot wait (P1583, `batch_admit`).
    pub(super) ticket: Option<u64>,
    /// `place`: the place in the line for KV room, taken at the first take-control (P1489).
    pub(super) place: Option<u64>,
    /// The part B try is open, stamped at its entry: its `finally` (P1734-1739), run by
    /// `end_run`, gives the ticket and the place back on every way out of it (`batch_admit`).
    pub(super) in_admit_try: Option<Now>,
    /// `phase` (P1487): what the engine is doing with the request; the ends read it (P1847-1864).
    pub(super) phase: Phase,
    /// Slot lines (`BT`/`BP`/`BDONE`) for `admit_slot` that reached this core after the
    /// `BGEN` went out but before the state that reads the slot (`SlotStream` /
    /// `SlotRelease`). Python's reader puts every slot line in that slot's queue
    /// (`serve/engine/process_run.py::EngineRun.read_output`), the admission drains the
    /// slot queue right before every `BGEN`
    /// (`serve/engine/process_batch.py::EngineBatch._generate_batched`), and the stream
    /// reads the same queue
    /// (`serve/engine/process_batch.py::EngineBatch._generate_batched`): a line arriving
    /// before `BADM` waits in the queue and
    /// is read by the stream. This buffer is the Rust queue for that window; it is
    /// cleared at every `BGEN` (the drain) and replayed, in order, on entering the
    /// reading state.
    pub(super) slot_early: std::collections::VecDeque<super::super::wire::EngineLine>,
    /// `slot`: the slot this request claimed or was handed (P1607, P1560); its end frees it
    /// (P1863-1866, `end_run`).
    pub(super) admit_slot: Option<usize>,
    /// Where an `attach` reply lands ([`AttachBack`], `batch_admit`): alone decision, wait
    /// loop top, claim's tail or admission send (P1491, P1632, P1638, P1656).
    pub(super) attach_back: AttachBack,
    /// The polled `cancel`/`stop_soon` events (Python's `cancel.is_set()`, `stop_soon.is_set()`).
    pub(super) events: PollEvents,
    /// `solo_again` (P1490): times this request returned from a slot to the solo path,
    /// capped by `SOLO_AGAIN_MAX` inside `_may_go_solo` (P1401, P1816).
    pub(super) solo_again: i64,
    /// `_count_window`/`window_stats` (P244-250, P1779): the slot windows and their tokens
    /// this request read.  Python's counter is the glue's status figure
    /// (`service.py`'s `run_windows`), never a session-core output (run 6a report).
    pub windows: (i64, i64),
    /// `stamps["last_slot"]` (process_slots.py:408-412): the previous pass's stamp from
    /// the spec, refreshed at this pass's end in a slot; the solo/admission picks pass
    /// [`SlotBoard::slot_hint`] over it as `prefer`, compared against [`BatchCore::gen`].
    pub(super) last_slot: Option<super::SlotStamp>,
    /// The engine's current generation (process.py: bumped on a restart, with
    /// `slot_epoch` reset): [`EngineFacts::generation`] of the task that built
    /// this core. `stamp_slot` writes it and `slot_hint` compares against it,
    /// so a stamp from a previous engine generation is void.
    pub(super) gen: i64,
}

impl BatchCore {
    /// `_hold_prompt`'s send (P1883-1898): ids go as `PROMPTI[ img] <ids>`, a text prompt as
    /// `PROMPT <bytes><header_words>` with the body on the next line.  A text prompt's
    /// `settle` (P1428-1434) runs on the reply's count, not on the send: `spec.max_new` goes
    /// in as the request gave it and [`BatchCore::step_holding`] settles it there.
    #[must_use]
    pub fn start(spec: &SessionSpec, facts: &EngineFacts, now: Now) -> (Self, Vec<Output>) {
        let cmd = super::batch_admit::hold_prompt_command(spec);
        let core = Self {
            facts: facts.clone(),
            spec: spec.clone(),
            state: BatchState::Holding { since: now },
            ctl: None,
            tally: Tally::default(),
            out: Vec::new(),
            pending: Vec::new(),
            left: spec.max_new,
            extra: Vec::new(),
            meet: Vec::new(),
            epoch: Vec::new(),
            handle: 0,
            held_ok: false,
            n: 0,
            holding: false,
            solo_slot: None,
            reserved: None,
            run0: 0,
            run_size: 0,
            yields: 0,
            yielded: None,
            yield_sent: false,
            ticket: None,
            place: None,
            in_admit_try: None,
            phase: Phase::None,
            slot_early: std::collections::VecDeque::new(),
            admit_slot: None,
            attach_back: AttachBack::Solo,
            events: PollEvents::default(),
            solo_again: 0,   // P1490
            windows: (0, 0), // P1427 `_reset_windows`
            last_slot: spec.last_slot,
            gen: facts.generation,
        };
        (core, vec![Output::Send(cmd)])
    }

    /// `gen_keys()` (P1464-1465) over the tokens generated so far: a run that continues after
    /// tokens came tells the grammar where the prompt ends — at `n`, the engine's PROMPT
    /// count, never `size()`, and after the whole key string (the design's gprompt trap).
    #[must_use]
    pub fn gen_keys(&self) -> String {
        self.gen_keys_with(&self.out)
    }

    /// The same with `out` handed in: the Python closure reads the generator's `out`, which in
    /// a port test is not this core's (a continued request's second run has one).
    #[must_use]
    pub fn gen_keys_with(&self, out: &[i64]) -> String {
        let mut keys = self.spec.keys.clone();
        if !out.is_empty() && self.spec.keys.contains(" grammar=") && !self.spec.keys.contains(" gprompt=") {
            keys.push_str(" gprompt=");
            keys.push_str(&self.n.to_string());
        }
        keys
    }

    /// `size()` (P1461): what the runs of this request name by handle.
    #[must_use]
    pub fn size(&self) -> i64 {
        self.n + i64::try_from(self.extra.len()).unwrap_or(i64::MAX)
    }

    /// `n` (P1428): the engine's prompt-token count of the PROMPT reply, the `gprompt` figure.
    #[must_use]
    pub fn prompt_len(&self) -> i64 {
        self.n
    }
}

impl Core for BatchCore {
    fn step(&mut self, now: Now, input: I, board: &mut SlotBoard, out: &mut Vec<Output>) {
        match self.state {
            BatchState::Holding { since } => self.step_holding(now, input, since, board, out),
            BatchState::WaitCtl { .. } => self.step_wait_ctl(now, &input, board, out),
            BatchState::Matching { .. } => self.step_matching(now, input, board, out),
            BatchState::SoloRun => self.step_solo_run(now, input, board, out),
            BatchState::AdmitRead { .. } => self.step_admit_read(now, input, board, out),
            BatchState::SlotStream(..) => self.step_slot_stream(now, input, board, out),
            BatchState::SlotRelease(..) => self.step_slot_release(now, &input, board, out),
            BatchState::SlotReleaseBg(..) => self.step_slot_release_bg(now, &input, board, out),
            BatchState::RoomWait { .. } => self.step_room_wait(now, &input, board, out),
            BatchState::Rehold { since } => self.step_rehold(now, input, since, board, out),
            BatchState::DrainCtl { .. } => self.step_final_drain(now, input, board, out),
            // `AdmitTop` is never observed between steps: one entry turns the wait loop and
            // suspends (batch_admit), so only the ended core has nothing to do here.
            BatchState::Ended | BatchState::AdmitTop => {}
            BatchState::AdmitWait { .. } => self.step_admit_wait(now, &input, board, out),
        }
    }

    /// The earliest wake the current state wants: the prompt-reply window, the waiting
    /// heartbeat, the control read or a drain window (invariant 5: never later).
    fn deadline(&self) -> Option<Now> {
        match &self.state {
            // `AdmitTop` waits for nothing: one entry turns the wait loop and suspends.
            BatchState::Ended | BatchState::AdmitTop => None,
            BatchState::Holding { since } | BatchState::Rehold { since } => {
                if self.facts.silence_s > 0.0 {
                    Some(plus(*since, self.facts.silence_s))
                } else {
                    None
                }
            }
            BatchState::WaitCtl { beat, .. } => Some(plus(*beat, HEARTBEAT_S)),
            BatchState::Matching { drain, .. } | BatchState::DrainCtl { drain, .. } => drain.deadline(),
            BatchState::SoloRun | BatchState::AdmitRead { .. } => self.ctl.as_ref().and_then(CtlRun::deadline),
            // the stream's quiet poll (P1757-P1759): the silence expiry (never later than
            // P1761's `max(heard, batch_progress) + silence`, which only moves back) and
            // the heartbeat (P1767); the 0.5 s poll itself is event delivery, as in `ctl`.
            BatchState::SlotStream(l) => {
                let hb = plus(l.beat, HEARTBEAT_S);
                if self.facts.silence_s > 0.0 {
                    Some(plus(l.heard, self.facts.silence_s).min(hb))
                } else {
                    Some(hb)
                }
            }
            BatchState::AdmitWait { beat } => Some(plus(*beat, SLOT_WAIT_S)), // P1622's 10 s cap
            BatchState::RoomWait { poll, .. } => Some(plus(*poll, ROOM_WAIT_POLL_S)), // P1711's 1 s poll
            // the release's drain (P1209-P1240): the P1218-P1219 silence cap and, when the
            // drain runs against the set cancel, its P1257 end `until` (the P1255
            // no-cancel drain has no end - the cancel or the silence stops it).
            BatchState::SlotRelease(r) => {
                let silence = if self.facts.silence_s > 0.0 {
                    Some(plus(r.heard, self.facts.silence_s))
                } else {
                    None
                };
                match (silence, r.until) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (a, b) => a.or(b),
                }
            }
            // the background drain (P1261-P1263): P1262's `drain(inf)` with no `stop_ev`,
            // so the silence cap (P1218-P1219) is the only wake.
            BatchState::SlotReleaseBg(r) => {
                if self.facts.silence_s > 0.0 {
                    Some(plus(r.heard, self.facts.silence_s))
                } else {
                    None
                }
            }
        }
    }

    fn finished(&self) -> bool {
        matches!(self.state, BatchState::Ended)
    }

    fn last_slot(&self) -> Option<super::SlotStamp> {
        self.last_slot
    }

    /// `_count_window`/`window_stats` (P244-250, P1779): this request's slot windows and the
    /// tokens they delivered - the figure the glue snapshots at every delivered token (TG1b-2).
    fn window_stats(&self) -> (i64, i64) {
        self.windows
    }
}

impl BatchCore {
    /// A held prompt's `PROMPT ERR` as `request_err(err, shown)` reads it (P1905-1907,
    /// P1913-1915), shared by [`BatchCore::step_holding`] and the room wait's re-hold
    /// (`step_rehold`, process.py 1721): `request_err` (`process_lines.py` 155-167)
    /// over `split_err` (errors.py:8-20) - a coded context ERR is the
    /// request's (`context_kv_room` worded as a prompt over the context,
    /// `context_overflow` / `context_no_room` with their fields as a
    /// `ContextOverflow`), a `REQUEST_ERRS` message is the request's fault,
    /// anything else the engine's - and a text prompt's coded context ERR is
    /// shown in the server's words (`PromptText.explain`, prompt.py 151-164),
    /// which also sets `n`. Any other error - and every error of an ids prompt
    /// - keeps the stripped message. Answers the `SessionError` Python raises.
    pub(super) fn explained(&mut self, err: &str) -> SessionError {
        let shown = match &self.spec.prompt {
            Prompt::Text(_) => {
                let (shown, n) = text_prompt::explain(err);
                if let Some(n) = n {
                    self.n = n;
                }
                Some(shown)
            }
            Prompt::Ids(_) => None,
        };
        super::err_kind::classify_raw(err, shown.as_deref())
    }

    /// The held-prompt reply wait (P1902-1914).  A cancel is only remembered: Python checks it
    /// nowhere in this stretch.  A consumer close has no yield to land on here either
    /// (P1883-P1914 runs synchronously): it is remembered and acts when the core enters the
    /// next yield state (the take loop, P1377 - see [`BatchCore::enter_wait_ctl`]).
    fn step_holding(&mut self, now: Now, input: I, since: Now, board: &mut SlotBoard, out: &mut Vec<Output>) {
        match input {
            I::Prompt(line) => match prompt_reply(line) {
                PromptReply::Handle { handle, n } => {
                    self.handle = handle;
                    self.held_ok = true;
                    self.n = n;
                    // `settle` (P1428-1434): the engine counted the prompt, so a text prompt's
                    // answer cap is settled now - cut to the room the context leaves when
                    // clipping, refused with the server's words when it does not fit.  An ids
                    // prompt keeps its `max_new` as it is.  The refusal ends the request before
                    // the count goes out (a refusal the count finds is an error with no count,
                    // TG1b-2): no `Output::Counted`, no take loop - and the finally still PFREEs
                    // the held prompt (P1436-P1441), which `finish_run` sends.
                    if let Prompt::Text(t) = &self.spec.prompt {
                        let clip = t.clip;
                        match text_prompt::settle(n, self.spec.max_new, self.facts.max_context, clip) {
                            Ok(m) => {
                                self.spec.max_new = m;
                                self.left = m;
                            }
                            Err(refusal) => {
                                // Python's `settle` raises `room_error` /
                                // `overflow_error` - a `ContextOverflow` with
                                // the counts, not a plain `Request`.
                                self.finish_run(
                                    End::Error(SessionError::ContextOverflow {
                                        prompt: refusal.prompt,
                                        context: refusal.context,
                                        max_new: refusal.max_new,
                                        message: refusal.message.clone(),
                                        raw: refusal.message,
                                    }),
                                    true,
                                    out,
                                );
                                return;
                            }
                        }
                    }
                    // The reply counts the prompt (P1896-1905), and the count is the prompt's own
                    // count alone (TG1b-2). Before the take loop's outputs, so the count reaches the
                    // producer ahead of the request's first Delta.
                    out.push(Output::Counted { n });
                    self.enter_wait_ctl(now, None, board, out); // P1481
                }
                PromptReply::Err(err) => {
                    // `request_err(err, shown)` (P1905-1907, P1913-1915) with `split_err`
                    // (errors.py:8-20): the code prefix is stripped first, and the
                    // classification and the message use the stripped message;
                    // only `raw` keeps the unsplit text (as `err_of` does, wire.rs).  A text
                    // prompt's coded context ERR is shown in the server's words
                    // (`PromptText.explain`, prompt.py 151-164), which also sets `n`; any
                    // other error - and every error of an ids prompt - keeps the stripped
                    // message, `shown` being None there.  No hold ever completed: the finally
                    // never saw a handle, so no PFREE, nothing to release.
                    let end = self.explained(&err);
                    self.state = BatchState::Ended;
                    out.push(Output::End(End::Error(end)));
                }
                PromptReply::Unreadable(s) => {
                    // `int(f[1]), int(f[2])` refused: EngineError (P1911-1914), before the hold.
                    let message = format!("{NOT_UNDERSTOOD}: {s}");
                    self.state = BatchState::Ended;
                    out.push(Output::End(End::Error(SessionError::Engine { message, raw: s })));
                }
                // the prompt queue carries no such line (P515-560, `prompt_reply`)
                PromptReply::None => {}
            },
            I::Tick => {
                if self.facts.silence_s > 0.0 && now.0 >= since.0 + Duration::from_secs_f64(self.facts.silence_s) {
                    self.state = BatchState::Ended;
                    out.push(Output::End(End::Error(SessionError::Silent(PROMPT_SILENT.to_string()))));
                    out.push(Output::KillEngine {
                        reason: LOST_STEP.to_string(),
                    });
                }
            }
            I::Eof => {
                // `line is None` (P1908-1909): EngineDied before the finally's alive().
                self.state = BatchState::Ended;
                out.push(Output::End(End::Error(SessionError::Died)));
            }
            I::Cancel => self.events.cancel = true,
            I::StopSoon => self.events.stop_soon = true,
            // P1883-P1914 has no `yield`: the close cannot land here, it is kept for the
            // entry of the next yield state (finding 1).
            I::ConsumerLeft => self.events.left = true,
            I::Ctl(_) | I::Slot(_) | I::BoardChanged => {}
        }
    }

    /// `_take_control` (P1345-1387): join the line and try once at once (Python's first
    /// `acquire(timeout=0.5)` precedes any wait), then retry on a board change or a poll tick,
    /// heartbeating every 10 s while waiting.  The give-way re-ask passes the `ctl_epoch` it
    /// left the lines at (P1652); the takes before it pass `None`.
    pub(super) fn enter_wait_ctl(
        &mut self,
        now: Now,
        after_epoch: Option<i64>,
        board: &mut SlotBoard,
        out: &mut Vec<Output>,
    ) {
        // A close remembered from a no-yield stretch (`_hold_prompt` P1883-P1914, the re-hold)
        // lands at this state's first yield - and the take loop's ONLY yield is the heartbeat
        // P1377, which never takes the lines: the entry ends the request before the first take
        // at P1359-P1369.
        if self.events.left {
            self.generator_exit(now, board, out);
            return;
        }
        let ticket = board.enter_waiting(self.spec.session.clone(), self.size());
        self.state = BatchState::WaitCtl {
            ticket,
            after_epoch,
            beat: now,
        };
        self.on_wait_ctl_top(now, board, out);
    }

    /// One turn of the take loop (P1355-1377): the turn tries the lines FIRST - a free take
    /// wins even with a remembered cancel (P1361-1369) - and only a turn that did not take
    /// the lines checks the stored flag, closing the request with `return False`
    /// (P1373-1374).  The check is the CANCEL and nothing else (finding 1): the consumer's
    /// close is not a flag this loop reads - it is a `GeneratorExit` raised at the heartbeat
    /// yield P1377, and [`BatchCore::generator_exit`] is what acts on it.  The direct
    /// `Cancel` arm lands on this loop top; the direct `ConsumerLeft` arm does not.
    pub(super) fn on_wait_ctl_top(&mut self, now: Now, board: &mut SlotBoard, out: &mut Vec<Output>) {
        self.try_hold_ctl(now, board, out); // P1359-1369: the lines come before the flag
        if matches!(self.state, BatchState::WaitCtl { .. }) && self.events.cancel {
            self.leave_wait_ctl(board);
            let last = self.tally.last.clone();
            self.end_run(End::Done { last }, true, true, now, board, out); // P1373-1374: `return False`
        }
    }

    pub(super) fn leave_wait_ctl(&mut self, board: &mut SlotBoard) {
        if let BatchState::WaitCtl { ticket, .. } = self.state {
            board.leave_waiting(ticket);
        }
    }
}

/// `Now` plus seconds, spelled out (allow.rs's convention for Python's float seconds).
pub(super) fn plus(now: Now, secs: f64) -> Now {
    Now(now.0 + Duration::from_secs_f64(secs))
}
